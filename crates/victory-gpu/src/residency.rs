//! Host-memory admission for speculative texture work and reusable upload storage.
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
static PRESSURED: AtomicBool = AtomicBool::new(false);
static HEADROOM: AtomicU64 = AtomicU64::new(u64::MAX);

pub(crate) fn memory_status() -> Option<MEMORYSTATUSEX> {
    // SAFETY: the API initializes the fields of a correctly sized structure.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status)
}

pub(crate) fn physical_free() -> u64 {
    memory_status().map_or(0, |s| s.ullAvailPhys)
}

// The texture sweep may run for seconds inside a single submitted frame.
static NEXT_COMMIT_SAMPLE: AtomicU64 = AtomicU64::new(0);
static AVAILABLE_COMMIT: AtomicU64 = AtomicU64::new(u64::MAX);
static AVAILABLE_PHYS: AtomicU64 = AtomicU64::new(u64::MAX);
static RETRY_UPLOAD_AT: AtomicU64 = AtomicU64::new(0);

pub(crate) fn allocation_error(error: &windows::core::Error) {
    if error.code() == windows::Win32::Foundation::E_OUTOFMEMORY {
        RETRY_UPLOAD_AT.fetch_max(crate::host::coarse_ms().saturating_add(500), Ordering::Relaxed);
    }
}

thread_local! {
    static STAGING_DEFERRED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn note_staging_deferred() {
    STAGING_DEFERRED.set(true);
}

pub(crate) fn take_staging_deferred() -> bool {
    STAGING_DEFERRED.replace(false)
}

pub(crate) fn upload_refused() -> bool {
    crate::host::coarse_ms() < RETRY_UPLOAD_AT.load(Ordering::Relaxed)
}

fn sample_commit(now: u64) -> u64 {
    let next = NEXT_COMMIT_SAMPLE.load(Ordering::Relaxed);
    if now >= next
        && NEXT_COMMIT_SAMPLE
            .compare_exchange(next, now.saturating_add(32), Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        && let Some(status) = memory_status()
    {
        AVAILABLE_COMMIT.store(status.ullAvailPageFile, Ordering::Relaxed);
        AVAILABLE_PHYS.store(status.ullAvailPhys, Ordering::Relaxed);
    }
    AVAILABLE_COMMIT.load(Ordering::Relaxed)
}

fn floor_mb(name: &str, default_mb: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(default_mb)
        << 20
}

fn phys_floor() -> u64 {
    static FLOOR: OnceLock<u64> = OnceLock::new();
    *FLOOR.get_or_init(|| floor_mb("VICTORY_TEX_PARK_PHYS_FLOOR_MB", 1024))
}

fn commit_floor() -> u64 {
    static FLOOR: OnceLock<u64> = OnceLock::new();
    *FLOOR.get_or_init(|| floor_mb("VICTORY_TEX_PARK_COMMIT_FLOOR_MB", 2048))
}

/// Shared host-RAM and commit headroom remaining above safety floors and DXGI shared budget reserve.
///
/// Adapted cleanly from `TrustNo1/Darner` commit `b010323` (GPL-3.0): physical RAM and commit
/// floors continuously clamp new shared/staging growth to what remains above them rather than only
/// acting as a binary gate once already below the floor.
pub(crate) fn shared_headroom(
    memory: Option<[u64; 4]>,
    phys_free: Option<u64>,
    phys_floor: u64,
    commit_free: Option<u64>,
    commit_floor: u64,
    critical: bool,
) -> u64 {
    if critical {
        return 0;
    }
    let mut headroom = u64::MAX;
    if phys_floor > 0
        && let Some(free) = phys_free
    {
        headroom = headroom.min(free.saturating_sub(phys_floor));
    }
    if commit_floor > 0
        && let Some(free) = commit_free
    {
        headroom = headroom.min(free.saturating_sub(commit_floor));
    }
    if let Some([_, _, shared_budget, shared_used]) = memory
        && shared_budget > 0
    {
        let reserve = (shared_budget / 5).min(3_072 * MIB);
        let cap = shared_budget.saturating_sub(reserve);
        headroom = headroom.min(cap.saturating_sub(shared_used));
    }
    headroom
}

/// Live staging growth headroom (bytes) under current host RAM, OS commit, and DXGI shared budget.
pub(crate) fn staging_headroom(memory: Option<[u64; 4]>) -> u64 {
    let now = crate::host::coarse_ms();
    let commit = sample_commit(now);
    let phys = AVAILABLE_PHYS.load(Ordering::Relaxed);
    let phys_free = (phys != u64::MAX).then_some(phys);
    let commit_free = (commit != u64::MAX).then_some(commit);
    shared_headroom(memory, phys_free, phys_floor(), commit_free, commit_floor(), critical_commit())
}

fn has_upload_reserve(commit: u64, bake: bool) -> bool {
    // Keep a protective floor against Rust/game OOM aborts without starving
    // bindless world textures or one-shot ped decoration bakes when steady-state
    // commit headroom sits in the 1-4 GiB range on 32 GiB hosts.
    commit >= if bake { 256 * MIB } else { 512 * MIB }
}

fn has_growth_reserve(commit: u64, bake: bool) -> bool {
    // Growing a fresh 64 MiB upload block for speculative bindless prefetch
    // requires more headroom than reusing slices already committed inside the
    // staging pool.
    commit >= if bake { 256 * MIB } else { 1024 * MIB }
}

/// Leave commit for game allocations and submissions already in flight while
/// still letting bindless textures and one-shot material bakes upload.
pub(crate) fn admit_texture_pass(bake: bool) -> bool {
    let now = crate::host::coarse_ms();
    if now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) {
        return false;
    }
    has_upload_reserve(sample_commit(now), bake)
}

/// Whether the staging allocator may commit a brand-new OS upload buffer
/// (reusing existing free ranges in already-committed pool blocks stays open
/// whenever `admit_texture_pass` is true).
pub(crate) fn allow_staging_growth(bake: bool) -> bool {
    let now = crate::host::coarse_ms();
    if now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) {
        return false;
    }
    let commit = sample_commit(now);
    if !has_growth_reserve(commit, bake) {
        return false;
    }
    if bake {
        return true;
    }
    let phys = AVAILABLE_PHYS.load(Ordering::Relaxed);
    let phys_free = (phys != u64::MAX).then_some(phys);
    let commit_free = (commit != u64::MAX).then_some(commit);
    shared_headroom(None, phys_free, phys_floor(), commit_free, commit_floor(), false) >= 64 * MIB
}

pub(crate) fn limited_host_ram() -> bool {
    static LIMITED: OnceLock<bool> = OnceLock::new();
    *LIMITED.get_or_init(|| memory_status().is_some_and(|s| s.ullTotalPhys <= 32 * GIB))
}

/// Hosts with `<= 18 GiB` total physical RAM (e.g. 16 GiB PCs) that need tighter
/// pool caps and earlier memory-pressure trimming to avoid Windows paging stalls.
pub(crate) fn tiny_host_ram() -> bool {
    static TINY: OnceLock<bool> = OnceLock::new();
    *TINY.get_or_init(|| memory_status().is_some_and(|s| s.ullTotalPhys <= 18 * GIB))
}

fn next_pressure(was: bool, physical: u64, commit: u64, tiny: bool) -> bool {
    if tiny {
        if was {
            physical < (9 * GIB) / 2 || commit < 8 * GIB
        } else {
            physical <= 3 * GIB || commit <= 6 * GIB
        }
    } else if was {
        physical < 5 * GIB || commit < 6 * GIB
    } else {
        physical <= 3 * GIB || commit <= 4 * GIB
    }
}

/// Called by the once-per-second submission sweep. A failed sample keeps the last good state.
pub(crate) fn refresh() {
    crate::trim::start();
    let Some(status) = memory_status() else { return };
    let (physical, commit) = (status.ullAvailPhys, status.ullAvailPageFile);
    HEADROOM.store(physical.min(commit), Ordering::Relaxed);
    let was = pressured();
    let pressure = next_pressure(was, physical, commit, tiny_host_ram());
    if pressure != was {
        PRESSURED.store(pressure, Ordering::Relaxed);
        if pressure {
            tracing::warn!(
                pid = std::process::id(),
                frame = crate::frame::current(),
                physical_free_mib = physical >> 20,
                available_commit_mib = commit >> 20,
                buffer_mirror_span_mib = crate::shadow::live_span_bytes() >> 20,
                texture_staging_mib = crate::texture::live_staging_bytes() >> 20,
                spare_scratch_mib = crate::host::ALIVE[4].load(Ordering::Relaxed) >> 20,
                game_filled_gpu_texture_mib = crate::resource::KINDS[1].load(Ordering::Relaxed) >> 20,
                "host memory pressure: limiting texture prefetch and idle upload storage"
            );
        } else {
            tracing::info!(physical_free_mib = physical >> 20, available_commit_mib = commit >> 20, "host memory pressure cleared");
        }
    }
}

pub(crate) fn headroom() -> Option<u64> {
    let bytes = HEADROOM.load(Ordering::Relaxed);
    (bytes != u64::MAX).then_some(bytes)
}

pub(crate) fn pressured() -> bool {
    PRESSURED.load(Ordering::Relaxed)
}

/// True when OS commit headroom is critically low (< 1.5 GiB) or an allocation
/// just failed with `E_OUTOFMEMORY`, requiring emergency throttling.
pub(crate) fn critical_commit() -> bool {
    let now = crate::host::coarse_ms();
    now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) || sample_commit(now) < 1536 * MIB
}

/// A soft per-frame admission limit. A single texture can cross it. The
/// queue retains unserved slots so they can be retried on later frames.
pub(crate) fn prefetch_limit(bytes: u64, pressure: bool, critical: bool, limited: bool, staging: u64) -> u64 {
    if critical {
        bytes.min(16 << 20)
    } else if pressure || (limited && staging >= GIB) {
        bytes.min(64 << 20)
    } else {
        bytes
    }
}

fn parse_vram_reserve(val: Option<&std::ffi::OsStr>) -> bool {
    val.is_none_or(|v| v != "0")
}

/// Whether the process reserves the local VRAM segment Windows offers via
/// `IDXGIAdapter3::SetVideoMemoryReservation` (`VICTORY_VRAM_RESERVE=0` disables).
pub(crate) fn vram_reserve_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_vram_reserve(std::env::var_os("VICTORY_VRAM_RESERVE").as_deref()))
}

/// Target local VRAM reservation in bytes, or `None` when the current
/// reservation is already within 64 MiB of `available` and does not exceed it.
fn reservation_target(available: u64, current: u64) -> Option<u64> {
    if available == 0 {
        return None;
    }
    if current == 0 || current > available || available.abs_diff(current) >= 64 * MIB {
        Some(available)
    } else {
        None
    }
}

#[cfg(windows)]
static RESERVED_VRAM: AtomicU64 = AtomicU64::new(0);

/// Reserves up to `AvailableForReservation` on the local DXGI VRAM segment so WDDM
/// prioritizes this process's active working set (`VICTORY_VRAM_RESERVE=0` disables).
#[cfg(windows)]
pub(crate) fn reserve_vram(adapter: &windows::Win32::Graphics::Dxgi::IDXGIAdapter3) -> Option<u64> {
    if !vram_reserve_on() {
        return None;
    }
    use windows::Win32::Graphics::Dxgi::{DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO};
    let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    // SAFETY: plain DXGI query on a live adapter.
    unsafe { adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info) }.ok()?;
    let Some(want) = reservation_target(info.AvailableForReservation, info.CurrentReservation) else {
        return Some(info.CurrentReservation);
    };
    // SAFETY: `want <= info.AvailableForReservation` on a live adapter.
    match unsafe { adapter.SetVideoMemoryReservation(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, want) } {
        Ok(()) => {
            let prev = RESERVED_VRAM.swap(want, Ordering::Relaxed);
            if prev == 0 || prev.abs_diff(want) >= 256 * MIB {
                tracing::info!(
                    reserved_mb = want >> 20,
                    budget_mb = info.Budget >> 20,
                    "reserved local video memory (VICTORY_VRAM_RESERVE)"
                );
            }
            Some(want)
        }
        Err(e) => {
            static WARNED: OnceLock<()> = OnceLock::new();
            WARNED.get_or_init(|| {
                tracing::warn!(error = %e, want_mb = want >> 20, "could not reserve local video memory");
            });
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bake_and_lookahead_leave_room_for_live_game_allocations() {
        for (commit, bake, lookahead, growth) in [
            (128 * MIB, false, false, false),
            (256 * MIB, true, false, false),
            (512 * MIB, true, true, false),
            (768 * MIB, true, true, false),
            (1024 * MIB, true, true, true),
        ] {
            assert_eq!(has_upload_reserve(commit, true), bake);
            assert_eq!(has_upload_reserve(commit, false), lookahead);
            assert_eq!(has_growth_reserve(commit, false), growth);
        }
    }

    #[test]
    fn either_constraint_enters_pressure_and_both_must_recover() {
        assert!(next_pressure(false, 12 * GIB, 4 * GIB, false));
        assert!(next_pressure(false, 3 * GIB, 16 * GIB, false));
        assert!(next_pressure(true, 4 * GIB, 7 * GIB, false));
        assert!(next_pressure(true, 6 * GIB, 5 * GIB, false));
        assert!(!next_pressure(true, 5 * GIB, 6 * GIB, false));
        assert!(!next_pressure(false, 4 * GIB, 5 * GIB, false));
        // <= 18 GiB (16 GB) hosts trigger commit pressure earlier while keeping
        // physical recovery reachable (~4.5 GiB free) during gameplay.
        assert!(next_pressure(false, 3 * GIB, 10 * GIB, true));
        assert!(next_pressure(false, 8 * GIB, 6 * GIB, true));
        assert!(!next_pressure(false, 4 * GIB, 7 * GIB, true));
        assert!(next_pressure(true, 4 * GIB, 9 * GIB, true));
        assert!(next_pressure(true, 5 * GIB, 7 * GIB, true));
        assert!(!next_pressure(true, (9 * GIB) / 2, 8 * GIB, true));
    }

    #[test]
    fn prefetch_respects_existing_budgets_and_resumes_after_recovery() {
        assert_eq!(prefetch_limit(512 << 20, false, false, true, GIB), 64 << 20);
        assert_eq!(prefetch_limit(512 << 20, false, false, true, GIB - 1), 512 << 20);
        assert_eq!(prefetch_limit(512 << 20, false, false, false, 2 * GIB), 512 << 20);
        assert_eq!(prefetch_limit(0, true, true, false, 0), 0);
        assert_eq!(prefetch_limit(8 << 20, true, true, false, 0), 8 << 20);
        assert_eq!(prefetch_limit(512 << 20, true, false, false, 0), 64 << 20);
        assert_eq!(prefetch_limit(512 << 20, true, true, false, 0), 16 << 20);
        assert_eq!(prefetch_limit(192 << 20, false, false, false, 0), 192 << 20);
    }

    #[test]
    fn vram_reserve_defaults_on_and_tracks_delta() {
        use std::ffi::OsStr;
        assert!(parse_vram_reserve(None));
        assert!(parse_vram_reserve(Some(OsStr::new("1"))));
        assert!(!parse_vram_reserve(Some(OsStr::new("0"))));

        assert_eq!(reservation_target(0, 0), None);
        assert_eq!(reservation_target(4096 * MIB, 0), Some(4096 * MIB));
        assert_eq!(reservation_target(4096 * MIB, 4050 * MIB), None);
        assert_eq!(reservation_target(4096 * MIB, 4200 * MIB), Some(4096 * MIB));
        assert_eq!(reservation_target(4096 * MIB, 3900 * MIB), Some(4096 * MIB));
    }

    #[test]
    fn shared_headroom_caps_growth_continuously_above_ram_and_commit_floors() {
        // Healthy 32 GB host with 15,167 MB shared budget (3,033 MB 20% reserve -> cap 12,134 MB)
        // and 8,600 MB shared used: headroom = 3,534 MB.
        let healthy = Some([22_162 * MIB, 18_766 * MIB, 15_167 * MIB, 8_600 * MIB]);
        let expected_cap = 15_167 * MIB - (15_167 * MIB) / 5 - 8_600 * MIB;
        assert_eq!(
            shared_headroom(healthy, Some(8_000 * MIB), 1_024 * MIB, Some(8_000 * MIB), 2_048 * MIB, false),
            expected_cap,
        );
        // Physical RAM 2,000 MB (> 1,024 MB floor): clamped to 976 MB left above floor, not 3.5 GB.
        assert_eq!(
            shared_headroom(healthy, Some(2_000 * MIB), 1_024 * MIB, Some(8_000 * MIB), 2_048 * MIB, false),
            (2_000 - 1_024) * MIB,
        );
        // Instant commit 3,000 MB (> 2,048 MB floor): clamped to 952 MB above commit floor.
        assert_eq!(
            shared_headroom(healthy, Some(8_000 * MIB), 1_024 * MIB, Some(3_000 * MIB), 2_048 * MIB, false),
            (3_000 - 2_048) * MIB,
        );
        // A floor of 0 turns that cap off.
        assert_eq!(
            shared_headroom(healthy, Some(500 * MIB), 0, Some(500 * MIB), 0, false),
            expected_cap,
        );
        // Critical commit always returns 0.
        assert_eq!(
            shared_headroom(healthy, Some(8_000 * MIB), 1_024 * MIB, Some(8_000 * MIB), 2_048 * MIB, true),
            0,
        );
    }
}
