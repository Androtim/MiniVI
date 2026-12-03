//! Host command allocator retention (`VICTORY_KEEP_HOST_BUFFERS`) and
//! periodic trim policy (`VICTORY_ALLOCATOR_TRIM` / `VICTORY_ALLOCATOR_TRIM_S`).

use super::*;

// Allocator trim: memory stack by skornuta (skornuta/victory-memory-stack 57fb136, GPL-3.0),
// patches 13 and 17.
// Host buffer retention (`VICTORY_KEEP_HOST_BUFFERS`): adapted from
// `lobomfz/VIctory-xmem` PR #332 (`0e8e798`, GPL-3.0).

/// Parses `VICTORY_ALLOCATOR_TRIM` / `VICTORY_ALLOCATOR_TRIM_S` (default on at
/// `30 s`, clamped `5..=3600`; `VICTORY_ALLOCATOR_TRIM=0` disables).
pub(super) fn parse_allocator_trim(toggle: Option<&str>, secs: Option<&str>) -> Option<u64> {
    if toggle.is_some_and(|v| v.trim() == "0") {
        return None;
    }
    Some(secs.and_then(|v| v.trim().parse().ok()).unwrap_or(30u64).clamp(5, 3600))
}

/// Whether host command allocators are rotated periodically (default on at `30 s`;
/// `VICTORY_ALLOCATOR_TRIM=0` disables), and after how many seconds. A D3D12 command
/// allocator retains peak recording memory for its lifetime, so rotating idle/reset
/// allocators (`VICTORY_ALLOCATOR_TRIM_S`, `5..=3600`, default `30`) bounds private
/// commit growth across long sessions and scene loads.
pub(crate) fn allocator_trim() -> Option<u64> {
    static S: OnceLock<Option<u64>> = OnceLock::new();
    *S.get_or_init(|| {
        parse_allocator_trim(
            std::env::var("VICTORY_ALLOCATOR_TRIM").ok().as_deref(),
            std::env::var("VICTORY_ALLOCATOR_TRIM_S").ok().as_deref(),
        )
    })
}

/// Since the start: host list allocators and prelude allocators taken anew
/// ([`allocator_trim`]).
pub(crate) static ALLOCATOR_TRIMS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Remakes for age skipped while [`keep_host_buffers`] is active and memory is
/// within budget (lists' allocators, preludes' allocators).
static ALLOCATOR_KEPT: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether an allocator made `age_ms` ago is remade at reset for age (`>= trim_ms`),
/// unless `VICTORY_KEEP_HOST_BUFFERS=1` (`keep`) and neither GPU memory nor host
/// RAM is constrained (`constrained == false`).
pub(super) fn remake_for_age(age_ms: u64, trim_ms: u64, keep: bool, constrained: bool) -> bool {
    age_ms >= trim_ms && (!keep || constrained)
}

/// Whether host lists' and preludes' command allocators (and idle lists) stay
/// warm rather than being remade/dropped for age while GPU and host RAM are
/// within budget (`VICTORY_KEEP_HOST_BUFFERS=1`; off by default).
pub(crate) fn keep_host_buffers() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_KEEP_HOST_BUFFERS");
        if on {
            tracing::info!(
                on,
                "host command memory kept while under budget (VICTORY_KEEP_HOST_BUFFERS)"
            );
        }
        on
    })
}

/// Returns `true` when host RAM is pressured or local/shared DXGI video memory
/// has reached budget, so `VICTORY_KEEP_HOST_BUFFERS` falls back to age trimming.
pub(super) fn host_buffers_constrained(video_memory: Option<[u64; 4]>, ram_pressured: bool) -> bool {
    if ram_pressured {
        return true;
    }
    video_memory.is_some_and(|[budget, used, shared_budget, shared_used]| {
        (budget != 0 && used >= budget) || (shared_budget != 0 && shared_used >= shared_budget)
    })
}

/// Whether GPU VRAM/shared memory or host RAM was constrained at most 100 ms ago.
pub(crate) fn card_over_budget_lately() -> bool {
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let tenth = now_ms() / 100 + 1;
    let last = LAST.load(Ordering::Relaxed);
    if last >> 1 == tenth {
        return last & 1 != 0;
    }
    let over = host_buffers_constrained(
        host().and_then(|h| h.video_memory()),
        crate::residency::pressured(),
    );
    LAST.store((tenth << 1) | u64::from(over), Ordering::Relaxed);
    over
}

/// With [`allocator_trim`]: `allocator`, made at `made`, is replaced by a
/// new one if it is old enough (unless `VICTORY_KEEP_HOST_BUFFERS=1` keeps it
/// under budget), and the old one is retired. Whether it was replaced (the new
/// one needs no reset). To be called only where the allocator's last commands
/// have run.
pub(super) fn allocator_refresh(
    allocator: &mut ID3D12CommandAllocator,
    made: &mut u64,
    count: &std::sync::atomic::AtomicU64,
) -> bool {
    let Some(secs) = allocator_trim() else {
        return false;
    };
    let trim_ms = secs * 1000;
    let now = now_ms();
    let age = now.saturating_sub(*made);
    if age < trim_ms {
        return false;
    }
    let keep = keep_host_buffers();
    if !remake_for_age(age, trim_ms, keep, keep && card_over_budget_lately()) {
        *made = now;
        let preludes = std::ptr::eq(count, &ALLOCATOR_TRIMS[1]);
        ALLOCATOR_KEPT[usize::from(preludes)].fetch_add(1, Ordering::Relaxed);
        return false;
    }
    let Some(host) = host() else {
        return false;
    };
    // SAFETY: plain object creation.
    let fresh: windows::core::Result<ID3D12CommandAllocator> =
        unsafe { host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) };
    match fresh {
        Ok(fresh) => {
            retire(std::mem::replace(allocator, fresh));
            *made = now;
            count.fetch_add(1, Ordering::Relaxed);
            true
        }
        Err(_) => {
            // No new one now: the old one serves on, and is asked again later.
            *made = now;
            false
        }
    }
}

const COMMAND_COUNTS: usize = 7;

/// Per-second rates of host command allocator lifecycle events between snapshots.
fn command_memory_rates(
    before: &[u64; COMMAND_COUNTS],
    now: &[u64; COMMAND_COUNTS],
    secs: f64,
) -> [f64; COMMAND_COUNTS] {
    std::array::from_fn(|i| now[i].saturating_sub(before[i]) as f64 / secs.max(1e-3))
}

fn command_counts() -> [u64; COMMAND_COUNTS] {
    let l = |a: &std::sync::atomic::AtomicU64| a.load(Ordering::Relaxed);
    [
        l(&LISTS[0]),
        l(&LISTS[1]),
        l(&ALLOCATOR_TRIMS[0]),
        l(&ALLOCATOR_TRIMS[1]),
        l(&LISTS_GONE),
        l(&PRELUDES_GONE),
        l(&ALLOCATOR_KEPT[0]) + l(&ALLOCATOR_KEPT[1]),
    ]
}

/// Logs [`command_memory_rates`] once per frame-meter interval when
/// `VICTORY_KEEP_HOST_BUFFERS` is active.
pub(super) fn command_memory_line() {
    static LAST: Mutex<Option<(std::time::Instant, [u64; COMMAND_COUNTS])>> = Mutex::new(None);
    let now = command_counts();
    let at = std::time::Instant::now();
    let before = LAST
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .replace((at, now));
    let Some((then, before)) = before else {
        return;
    };
    if !keep_host_buffers() {
        return;
    }
    let rates = command_memory_rates(&before, &now, at.duration_since(then).as_secs_f64());
    let [lists, pre, aged, aged_pre, gone, pre_gone, kept] = rates;
    let made = lists + pre + aged + aged_pre;
    let let_go = aged + aged_pre + gone + pre_gone;
    tracing::info!(
        "host command allocators a second: made {made:.1} (new host lists {lists:.1}, new preludes {pre:.1}, \
         remade for age {:.1}), let go {let_go:.1} (remade for age {:.1}, host lists dropped {gone:.1}, \
         preludes let go {pre_gone:.1}); remakes for age skipped {kept:.1} (VICTORY_KEEP_HOST_BUFFERS on)",
        aged + aged_pre,
        aged + aged_pre,
    );
}

#[cfg(test)]
mod keep_tests {
    use super::{COMMAND_COUNTS, command_memory_rates, host_buffers_constrained, remake_for_age};

    const AGE: u64 = 30_000;
    const GIB: u64 = 1 << 30;

    #[test]
    fn young_allocators_are_kept_either_way() {
        for keep in [false, true] {
            for constrained in [false, true] {
                assert!(!remake_for_age(AGE - 1, AGE, keep, constrained));
                assert!(!remake_for_age(0, AGE, keep, constrained));
            }
        }
    }

    #[test]
    fn old_allocators_are_remade_without_the_switch() {
        assert!(remake_for_age(AGE, AGE, false, false));
        assert!(remake_for_age(AGE * 10, AGE, false, true));
    }

    #[test]
    fn with_the_switch_old_allocators_stay_within_budget_and_ram_headroom() {
        assert!(!remake_for_age(AGE, AGE, true, false));
        assert!(!remake_for_age(u64::MAX, AGE, true, false));
        assert!(remake_for_age(AGE, AGE, true, true));
    }

    #[test]
    fn constrained_check_covers_local_vram_shared_vram_and_host_ram_pressure() {
        assert!(!host_buffers_constrained(
            Some([8 * GIB, 6 * GIB, 8 * GIB, 2 * GIB]),
            false
        ));
        assert!(!host_buffers_constrained(None, false));
        assert!(host_buffers_constrained(
            Some([8 * GIB, 8 * GIB, 8 * GIB, 2 * GIB]),
            false
        ));
        assert!(host_buffers_constrained(
            Some([8 * GIB, 6 * GIB, 8 * GIB, 8 * GIB]),
            false
        ));
        assert!(host_buffers_constrained(
            Some([8 * GIB, 4 * GIB, 8 * GIB, GIB]),
            true
        ));
        assert!(host_buffers_constrained(None, true));
    }

    #[test]
    fn rates_are_differences_a_second() {
        let before = [10, 0, 5, 1, 100, 0, 7];
        let now = [20, 0, 5, 3, 160, 0, 7];
        let r = command_memory_rates(&before, &now, 2.0);
        assert_eq!(r, [5.0, 0.0, 0.0, 1.0, 30.0, 0.0, 0.0]);
        let r = command_memory_rates(&now, &before, 1.0);
        assert!(r.iter().all(|&v| v >= 0.0));
        assert_eq!(r.len(), COMMAND_COUNTS);
    }
}
