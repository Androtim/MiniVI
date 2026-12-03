//! Periodic background idle-memory sweeping (`VICTORY_SWEEP_ASYNC=1`: off the submit thread)
//! and submission retirement lag tuning (`VICTORY_BURY_LAG`, `VICTORY_LANDED_LAG`).

use super::*;

/// Parses `VICTORY_SWEEP_ASYNC` (default off; `"1"` runs off the submit thread).
fn parse_sweep_async(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| v.trim() == "1")
}

pub(super) fn sweep_async_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_sweep_async(std::env::var("VICTORY_SWEEP_ASYNC").ok().as_deref()))
}

/// Once a second, runs idle-memory sweeping on the submit thread (or off it
/// when `VICTORY_SWEEP_ASYNC=1`)
/// (copies of windows of title memory, staging buffers, host copies of
/// textures the title fills, empty pool blocks, and spare chunks).
/// `VICTORY_SWEEP=0` keeps everything; `VICTORY_SWEEP_ASYNC=1` runs off-thread.
pub(super) fn trigger_sweep() {
    // The in-place probe and census, if asked for (`VICTORY_INPLACE_PROBE`).
    crate::inplace::tick();
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_SWEEP").is_none_or(|v| v != "0")) {
        return;
    }
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last.saturating_add(1000)
        || LAST
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    if !sweep_async_on() {
        sweep_once();
        return;
    }
    type WorkerSignal = std::sync::Arc<(Mutex<bool>, std::sync::Condvar)>;
    static WORKER: OnceLock<Option<WorkerSignal>> = OnceLock::new();
    let signal = WORKER.get_or_init(|| {
        let pair = std::sync::Arc::new((Mutex::new(false), std::sync::Condvar::new()));
        let worker_pair = pair.clone();
        let spawned = std::thread::Builder::new().name("victory-sweep".into()).spawn(move || {
            #[cfg(windows)]
            // SAFETY: sets this background sweep thread's own scheduling priority below normal.
            unsafe {
                use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
                SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
            }
            let (lock, cv) = &*worker_pair;
            loop {
                {
                    let mut pending = lock.lock().unwrap_or_else(|e| e.into_inner());
                    while !*pending {
                        pending = cv.wait(pending).unwrap_or_else(|e| e.into_inner());
                    }
                    *pending = false;
                }
                if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(sweep_once)) {
                    let msg = payload
                        .downcast_ref::<&str>()
                        .copied()
                        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                        .unwrap_or("non-string panic payload");
                    tracing::warn!(error = msg, "victory-sweep iteration panicked");
                }
            }
        });
        match spawned {
            Ok(_) => Some(pair),
            Err(e) => {
                tracing::warn!(error = %e, "could not spawn victory-sweep thread; falling back to inline sweep");
                None
            }
        }
    });
    match signal {
        Some(pair) => {
            let (lock, cv) = &**pair;
            if let Ok(mut pending) = lock.try_lock() {
                *pending = true;
                cv.notify_one();
            }
        }
        None => sweep_once(),
    }
}

static PRESSURE_TRIMS: Mutex<Vec<fn(bool)>> = Mutex::new(Vec::new());

/// Registers an external cache trim callback invoked by [`sweep_once`]
/// whenever host commit/RAM is pressured (`critical == true` requests an
/// aggressive drain). Duplicate function pointers are ignored.
pub(crate) fn register_pressure_trim(cb: fn(bool)) {
    let mut cbs = PRESSURE_TRIMS.lock().unwrap_or_else(|e| e.into_inner());
    if !cbs.iter().any(|&existing| std::ptr::fn_addr_eq(existing, cb)) {
        cbs.push(cb);
    }
}

fn run_pressure_trims(critical: bool) {
    let cbs: Vec<fn(bool)> = PRESSURE_TRIMS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    for cb in cbs {
        cb(critical);
    }
}

fn small_vram_pressured(video: Option<[u64; 4]>) -> bool {
    video.is_some_and(|[budget, used, ..]| {
        budget > 0 && (budget >> 20) <= 7_500 && u128::from(used) * 100 >= u128::from(budget) * 82
    })
}

fn sweep_once() {
    #[cfg(feature = "diagnostics")]
    crate::book::check();
    crate::residency::refresh();
    let pressured = crate::residency::pressured();
    let critical = crate::residency::critical_commit();
    if pressured {
        trim_spare_chunks_with(critical);
        send::trim_under_pressure(critical);
        crate::shadow::trim_snapshot_pool(critical);
        crate::list::trim_on_pressure(critical);
        trim_preludes_on_pressure(critical);
        crate::hwrt::trim_on_pressure(critical);
        run_pressure_trims(critical);
    }
    crate::list::trim_stale_idle();
    uav_pool::sweep_uav_spare();
    let video = host().and_then(|h| {
        if let Some(adapter) = h.adapter.as_ref() {
            crate::residency::reserve_vram(adapter);
        }
        h.video_memory()
    });
    crate::ahead::trim_buffer_pools(pressured || small_vram_pressured(video), critical);
    crate::pool::room(video);
    crate::pipeline::trim_library();
    crate::drivercache::trim();
    crate::pipeline::trim_shader_bytecode(pressured, critical);
    crate::shadow::let_go_idle();
    crate::texture::let_go_idle();
    crate::resource::let_go_idle();
}

fn parse_bury_lag(raw: Option<&str>) -> u64 {
    raw.and_then(|v| v.trim().parse().ok()).unwrap_or(16)
}

/// How many submissions later than it could (the last one that may use it
/// has finished) an object let go is dropped, and a host list that has run
/// is reset: the device losses of the night of 2026-11-25 were page faults in
/// memory nothing of ours named any more, at no command in particular. Objects
/// let go while nothing runs wait as well: lists recorded and not yet sent may
/// name them. `VICTORY_BURY_LAG=0`: not.
pub(crate) fn bury_lag() -> u64 {
    static LAG: OnceLock<u64> = OnceLock::new();
    *LAG.get_or_init(|| parse_bury_lag(std::env::var("VICTORY_BURY_LAG").ok().as_deref()))
}

fn parse_landed_lag(raw: Option<&str>, bury_lag: u64) -> usize {
    raw.and_then(|v| v.trim().parse().ok())
        .unwrap_or(0usize)
        .min(bury_lag as usize)
}

/// Completed submissions held in `line.landed` before `list::recycle_landed`
/// resets their `HostList`s and returns them to the idle pool. Defaults to `0`
/// now that `HostList::take_held` retires all GPU-referenced state through
/// `bury_lag` (override with `VICTORY_LANDED_LAG`).
pub(super) fn landed_lag() -> usize {
    static LAG: OnceLock<usize> = OnceLock::new();
    *LAG.get_or_init(|| parse_landed_lag(std::env::var("VICTORY_LANDED_LAG").ok().as_deref(), bury_lag()))
}

#[cfg(test)]
mod tests {
    use super::{
        parse_bury_lag, parse_landed_lag, parse_sweep_async, register_pressure_trim,
        run_pressure_trims, small_vram_pressured,
    };

    #[test]
    fn sweep_async_defaults_off_and_honors_one_override() {
        assert!(!parse_sweep_async(None));
        assert!(!parse_sweep_async(Some("")));
        assert!(!parse_sweep_async(Some("0")));
        assert!(!parse_sweep_async(Some(" 0 ")));
        assert!(parse_sweep_async(Some("1")));
        assert!(parse_sweep_async(Some(" 1 ")));
    }

    #[test]
    fn bury_and_landed_lag_defaults_and_clamping() {
        assert_eq!(parse_bury_lag(None), 16);
        assert_eq!(parse_bury_lag(Some("32")), 32);
        assert_eq!(parse_bury_lag(Some("bad")), 16);
        assert_eq!(parse_landed_lag(None, 16), 0);
        assert_eq!(parse_landed_lag(Some("12"), 16), 12);
        assert_eq!(parse_landed_lag(Some("24"), 16), 16);
        assert_eq!(parse_landed_lag(Some("8"), 4), 4);
    }

    #[test]
    fn pressure_trim_callbacks_deduplicate_and_receive_critical_flag() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NORMAL: AtomicUsize = AtomicUsize::new(0);
        static CRITICAL: AtomicUsize = AtomicUsize::new(0);

        fn record(critical: bool) {
            if critical {
                CRITICAL.fetch_add(1, Ordering::Relaxed);
            } else {
                NORMAL.fetch_add(1, Ordering::Relaxed);
            }
        }

        let n0 = NORMAL.load(Ordering::Relaxed);
        let c0 = CRITICAL.load(Ordering::Relaxed);
        register_pressure_trim(record);
        register_pressure_trim(record);

        run_pressure_trims(false);
        assert_eq!(NORMAL.load(Ordering::Relaxed), n0 + 1);
        assert_eq!(CRITICAL.load(Ordering::Relaxed), c0);

        run_pressure_trims(true);
        assert_eq!(NORMAL.load(Ordering::Relaxed), n0 + 1);
        assert_eq!(CRITICAL.load(Ordering::Relaxed), c0 + 1);
    }

    #[test]
    fn small_vram_pressure_triggers_at_82_percent_for_8gb_gpus() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        assert!(!small_vram_pressured(None));
        assert!(!small_vram_pressured(Some([6000 * MIB, 4900 * MIB, 0, 0])));
        assert!(small_vram_pressured(Some([6000 * MIB, 4920 * MIB, 0, 0])));
        assert!(!small_vram_pressured(Some([16 * GIB, 16 * GIB * 90 / 100, 0, 0])));
    }
}
