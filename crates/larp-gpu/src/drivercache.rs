//! Working-set trim for the NVIDIA shader cache (`MEM_MAPPED` views of
//! `\nvidia\dxcache\`). Ported from DropItLikeItsHot (`drivercache.rs`,
//! GPL-3.0-or-later).
//!
//! At startup the driver maps multi-gigabyte shader cache files into the
//! process address space and reads large portions of them; `VirtualUnlock`
//! on unlocked file-backed views releases clean pages to the OS standby
//! list without altering backing files, keeping soft faults fast while
//! reclaiming working-set pages.
//!
//! - `LARP_DRIVER_CACHE_TRIM`: scan interval in seconds (`0` disables,
//!   default [`DEFAULT_EVERY`] = 60).
//! - `LARP_DRIVER_CACHE_PRESSURE_MB`: available physical RAM threshold in MiB
//!   below which previously trimmed views are trimmed again (`0` disables,
//!   default [`DEFAULT_LOW_MB`] = 3072).

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex, Once};
use std::time::Duration;

const DEFAULT_EVERY: u64 = 60;
/// Scans after which newly discovered views are logged as mapped late.
const LOOKS: u32 = 5;
/// Available memory threshold under which views are re-trimmed, in MiB.
const DEFAULT_LOW_MB: u64 = 3072;
/// `VirtualUnlock` chunk size to avoid holding the working-set lock for long.
const PIECE: usize = 64 << 20;

/// Seconds between scans, 0 for disabled.
fn every() -> u64 {
    std::env::var("LARP_DRIVER_CACHE_TRIM")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(DEFAULT_EVERY)
}

/// `LARP_DRIVER_CACHE_PRESSURE_MB`: available MiB under which every view is
/// trimmed again at each scan, 0 for never.
fn low_mb() -> u64 {
    std::env::var("LARP_DRIVER_CACHE_PRESSURE_MB")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(DEFAULT_LOW_MB)
}

/// Whether views should be trimmed again due to low available RAM.
fn short_of_memory(available: u64, low_mb: u64) -> bool {
    low_mb != 0 && available < (low_mb << 20)
}

/// Whether a mapped file path belongs to the NVIDIA DXCache directory.
fn is_driver_cache(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    lower.contains("\\nvidia\\dxcache\\") || lower.contains("\\nvidia\\perdriverversion\\dxcache\\")
}

/// Generation counter + condvar waking the trimmer thread immediately on [`trim_now`].
static WAKE: (Mutex<u64>, Condvar) = (Mutex::new(0), Condvar::new());
static STARTED_TRIM: AtomicBool = AtomicBool::new(false);

fn wait_for_cycle(seen: &mut u64, timeout: Duration) {
    let guard = WAKE.0.lock().unwrap_or_else(|e| e.into_inner());
    let (guard, _) = WAKE
        .1
        .wait_timeout_while(guard, timeout, |g| *g == *seen)
        .unwrap_or_else(|e| e.into_inner());
    *seen = *guard;
}

/// Wakes the driver cache trimmer thread so it scans and trims dead DXCache
/// working-set pages immediately (e.g. when menu pipeline warmup finishes)
/// instead of waiting for the next periodic scan. Never blocks the caller.
pub(crate) fn trim_now() {
    if !STARTED_TRIM.load(Ordering::Acquire) {
        return;
    }
    let mut epoch = WAKE.0.lock().unwrap_or_else(|e| e.into_inner());
    *epoch = epoch.wrapping_add(1);
    WAKE.1.notify_all();
}

/// Starts the background trim thread once when `LARP_DRIVER_CACHE_TRIM != 0`.
pub(crate) fn second() {
    static STARTED: Once = Once::new();
    STARTED.call_once(|| {
        let every = every();
        if every == 0 {
            tracing::info!("driver shader cache: left in the working set (LARP_DRIVER_CACHE_TRIM=0)");
            return;
        }
        STARTED_TRIM.store(true, Ordering::Release);
        let _ = std::thread::Builder::new()
            .name("larp driver cache trim".into())
            .spawn(move || run(every));
    });
}

fn run(every: u64) {
    let low_mb = low_mb();
    let mut done: Vec<usize> = Vec::new();
    let mut looks = 0u32;
    let mut seen = *WAKE.0.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        wait_for_cycle(&mut seen, Duration::from_secs(every));
        looks = looks.saturating_add(1);
        let found = find();
        let views = fresh(found.clone(), &done);
        let available = crate::host::available_physical_ram().unwrap_or(u64::MAX);
        let under_pressure = short_of_memory(available, low_mb);
        let (target_views, again) = if under_pressure && !done.is_empty() {
            (found, true)
        } else {
            (views, false)
        };
        if !target_views.is_empty() {
            let before = working_set();
            for &(base, len) in &target_views {
                take_out(base, len, Duration::from_millis(2));
                if !done.contains(&base) {
                    done.push(base);
                }
            }
            let after = working_set();
            let mb = |b: u64| b >> 20;
            let total_mb = mb(target_views.iter().map(|v| v.1 as u64).sum());
            if again {
                tracing::info!(
                    "driver shader cache: the PC has {} MB available (under LARP_DRIVER_CACHE_PRESSURE_MB {low_mb}): {} views of {} MB taken out of the working set again; the working set {} -> {} MB",
                    mb(available),
                    target_views.len(),
                    total_mb,
                    mb(before),
                    mb(after),
                );
            } else {
                tracing::info!(
                    "driver shader cache: {} views of {} MB taken out of the working set once{}; the working set {} -> {} MB",
                    target_views.len(),
                    total_mb,
                    if looks > LOOKS { " (mapped late)" } else { "" },
                    mb(before),
                    mb(after),
                );
            }
        }
    }
}

/// The views of `found` whose base is not among those trimmed already.
fn fresh(found: Vec<(usize, usize)>, done: &[usize]) -> Vec<(usize, usize)> {
    found.into_iter().filter(|v| !done.contains(&v.0)).collect()
}

/// Enumerates committed `MEM_MAPPED` views belonging to `\nvidia\dxcache\`.
fn find() -> Vec<(usize, usize)> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery};
    use windows_sys::Win32::System::ProcessStatus::K32GetMappedFileNameW;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut at = 0usize;
    let mut buf = [0u16; 512];
    let mut last_alloc: Option<(usize, bool)> = None;
    let process = unsafe { GetCurrentProcess() };

    loop {
        // SAFETY: plain zeroed MBI filled in by VirtualQuery.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: valid out pointer of exact struct size.
        if unsafe { VirtualQuery(at as *const c_void, &mut m, size_of_val(&m)) } == 0 {
            break;
        }
        let base = m.BaseAddress as usize;
        if m.State == MEM_COMMIT && m.Type == MEM_MAPPED && m.RegionSize > 0 {
            let alloc = m.AllocationBase as usize;
            let matched = match last_alloc {
                Some((prev_alloc, prev_match)) if prev_alloc == alloc => prev_match,
                _ => {
                    // SAFETY: queries mapped filename for a live MEM_MAPPED region.
                    let chars = unsafe {
                        K32GetMappedFileNameW(process, m.BaseAddress, buf.as_mut_ptr(), buf.len() as u32)
                    } as usize;
                    let is_match = if chars > 0 {
                        let path = String::from_utf16_lossy(&buf[..chars.min(buf.len())]);
                        is_driver_cache(&path)
                    } else {
                        false
                    };
                    last_alloc = Some((alloc, is_match));
                    is_match
                }
            };
            if matched {
                if let Some(prev) = out.last_mut()
                    && prev.0.saturating_add(prev.1) == base
                {
                    prev.1 = prev.1.saturating_add(m.RegionSize);
                } else {
                    out.push((base, m.RegionSize));
                }
            }
        }
        match base.checked_add(m.RegionSize) {
            Some(next) if next > at => at = next,
            _ => break,
        }
    }
    out
}

/// Calls `VirtualUnlock` in [`PIECE`] (64 MiB) chunks with pauses so page
/// faults on other threads never wait long on the working-set lock.
fn take_out(base: usize, len: usize, pause: Duration) {
    use windows_sys::Win32::System::Memory::VirtualUnlock;

    let mut offset = 0usize;
    while offset < len {
        let chunk = (len - offset).min(PIECE);
        // SAFETY: VirtualUnlock on unlocked file-mapped views gently moves clean pages
        // to the standby list without failing or corrupting mapped data.
        unsafe { VirtualUnlock((base + offset) as *const c_void, chunk) };
        offset += chunk;
        if offset < len && !pause.is_zero() {
            std::thread::sleep(pause);
        }
    }
}

/// Current process working set size in bytes.
fn working_set() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: current process handle and properly sized output struct.
    if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } != 0 {
        c.WorkingSetSize as u64
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_view_is_taken_out_once() {
        let found = vec![(0x1000_0000, 8 << 30), (0x9000_0000, 2 << 30)];
        assert_eq!(fresh(found.clone(), &[]), found);
        assert_eq!(
            fresh(found.clone(), &[0x1000_0000]),
            vec![(0x9000_0000, 2 << 30)]
        );
        assert!(fresh(found, &[0x1000_0000, 0x9000_0000]).is_empty());
    }

    #[test]
    fn views_are_taken_out_again_only_when_short() {
        assert!(short_of_memory(2 << 30, 3072));
        assert!(!short_of_memory(4 << 30, 3072));
        assert!(!short_of_memory(0, 0));
    }

    #[test]
    fn names_the_driver_cache() {
        assert!(is_driver_cache(
            r"\Device\HarddiskVolume3\Users\player\AppData\Local\NVIDIA\DXCache\a0b1c2d3.nvph"
        ));
        assert!(is_driver_cache(
            r"\Device\HarddiskVolume3\Users\player\AppData\LocalLow\NVIDIA\PerDriverVersion\DXCache\a0b1c2d3.bin"
        ));
        assert!(!is_driver_cache(r"\Device\HarddiskVolume3\Windows\System32\d3d12.dll"));
        assert!(!is_driver_cache(r"\Device\HarddiskVolume3\Users\player\AppData\Local\NVIDIA\GLCache\foo.bin"));
    }

    #[test]
    fn trim_now_wakes_wait_cycle_without_waiting_full_interval() {
        STARTED_TRIM.store(true, Ordering::Release);
        let mut seen = *WAKE.0.lock().unwrap_or_else(|e| e.into_inner());
        trim_now();
        let began = std::time::Instant::now();
        wait_for_cycle(&mut seen, Duration::from_secs(10));
        assert!(began.elapsed() < Duration::from_secs(2), "trim_now did not wake waiter immediately");
    }
}
