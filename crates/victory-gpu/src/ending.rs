//! Bounded process termination so the GPU driver can flush its shader disk cache.
//!
//! Calling `TerminateProcess` directly tears down the process immediately without
//! DLL detach or `atexit` destructors, preventing host graphics drivers from
//! committing newly compiled shaders to disk. Calling `ExitProcess` runs loader
//! shutdown and driver teardown, but third-party libraries (such as upscaler DLLs
//! or a wedged device) can occasionally hang during `DLL_PROCESS_DETACH`.
//!
//! Spawning a tiny detached `victory reap <pid> <ms>` watcher right before saving
//! the pipeline library and calling `ExitProcess` bounds both steps cleanly: normal
//! exits flush driver caches promptly, while stalled teardowns are reaped after
//! `VICTORY_EXIT_WAIT_MS` (default 15 s; `0` = immediate `TerminateProcess`).

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use windows_sys::Win32::Foundation::{CloseHandle, WAIT_TIMEOUT};
use windows_sys::Win32::System::Threading::{
    CREATE_NO_WINDOW, CreateProcessW, DETACHED_PROCESS, ExitProcess, GetCurrentProcess, GetCurrentProcessId,
    GetCurrentThreadId, OpenProcess, PROCESS_INFORMATION, PROCESS_SYNCHRONIZE, PROCESS_TERMINATE, STARTUPINFOW,
    TerminateProcess, WaitForSingleObject,
};

/// Set once [`end_process`] begins so background threads (such as the
/// presenting thread) stop recreating swap chains or calling into Streamline.
static ENDING: AtomicBool = AtomicBool::new(false);

/// Windows thread ID of the first thread to enter [`end_process`] (`0` while
/// no teardown is in flight). Serializes concurrent callers so a second thread
/// cannot invoke `ExitProcess` while the owner is mid-`slShutdown()`, and lets
/// same-thread re-entry (e.g. a GPU failure during `settle_now`) terminate
/// immediately instead of self-deadlocking.
static ENDING_THREAD: AtomicU32 = AtomicU32::new(0);

/// Outcome of claiming single-owner teardown in [`end_process`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EndClaim {
    /// This thread is the first caller and owns teardown.
    Owner,
    /// This thread re-entered [`end_process`] while already owning teardown.
    SameThreadReentry,
    /// Another thread already owns teardown; park so it finishes cleanly.
    OtherThreadOwns,
}

fn claim_ending_thread(slot: &AtomicU32, tid: u32) -> EndClaim {
    match slot.compare_exchange(0, tid, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => EndClaim::Owner,
        Err(owner) if owner == tid => EndClaim::SameThreadReentry,
        Err(_) => EndClaim::OtherThreadOwns,
    }
}

/// Decides whether [`end_process`] should run clean teardown (`shutdown_for_exit`
/// + `ExitProcess`) vs immediate `TerminateProcess`.
///
/// Abnormal/fatal exit codes (`code > 255`, such as `DXGI_ERROR_DEVICE_REMOVED`
/// `0x887A_0005`), an already-removed D3D12 device, or `VICTORY_EXIT_WAIT_MS=0`
/// skip `shutdown_for_exit()` and `ExitProcess` to avoid lock deadlocks and
/// `DLL_PROCESS_DETACH` crashes while preserving the exact exit code.
fn should_use_clean_exit(code: u32, device_healthy: bool, wait_ms: u32) -> bool {
    wait_ms > 0 && code <= 255 && device_healthy
}

/// Whether process teardown via [`end_process`] has begun.
#[inline]
pub(crate) fn is_ending() -> bool {
    ENDING.load(Ordering::Acquire)
}

/// Parses `VICTORY_EXIT_WAIT_MS` (default `15_000`; `0` disables the reaper and
/// exits immediately via `TerminateProcess`).
fn parse_exit_wait_ms(raw: Option<&str>) -> u32 {
    raw.and_then(|v| v.trim().parse().ok()).unwrap_or(15_000)
}

fn exit_wait_ms() -> u32 {
    parse_exit_wait_ms(std::env::var("VICTORY_EXIT_WAIT_MS").ok().as_deref())
}

/// Parses `["reap", "<pid>", "<ms>"]` arguments passed to the helper process.
fn parse_reap_args(args: &[String]) -> Option<(u32, u32)> {
    if args.len() != 3 || args[0] != "reap" {
        return None;
    }
    Some((args[1].parse::<u32>().ok()?, args[2].parse::<u32>().ok()?))
}

/// Starts `victory reap <this pid> <ms>`, returning whether the child launched.
fn start_reaper(ms: u32) -> bool {
    let Ok(exe) = std::env::current_exe() else { return false };
    // SAFETY: queries the current process ID.
    let pid = unsafe { GetCurrentProcessId() };
    let line = format!("\"{}\" reap {pid} {ms}", exe.display());
    let mut line: Vec<u16> = line.encode_utf16().chain(Some(0)).collect();
    // SAFETY: `si` and `pi` are zeroed POD structs; `line` is a writable NUL-terminated UTF-16 buffer.
    unsafe {
        let mut si: STARTUPINFOW = std::mem::zeroed();
        si.cb = std::mem::size_of::<STARTUPINFOW>() as u32;
        let mut pi: PROCESS_INFORMATION = std::mem::zeroed();
        let ok = CreateProcessW(
            std::ptr::null(),
            line.as_mut_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            0,
            DETACHED_PROCESS | CREATE_NO_WINDOW,
            std::ptr::null(),
            std::ptr::null(),
            &si,
            &mut pi,
        );
        if ok == 0 {
            return false;
        }
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
    }
    true
}

/// Ends this process with `code`, letting the host driver flush its shader cache
/// on clean/restart exits (`code <= 255` with a healthy D3D12 device):
/// serializes concurrent callers via `ENDING_THREAD`, starts a detached reaper
/// watcher first (unless `VICTORY_EXIT_WAIT_MS=0`), saves the pipeline library
/// if `save` is set, shuts down Streamline cleanly (turning off frame generation,
/// dropping the proxied swap chain, and calling `slShutdown`) so
/// `DLL_PROCESS_DETACH` never releases NGX features against an already-destroyed
/// DLSS-G instance manager, and runs `ExitProcess(code)`.
///
/// On abnormal/fatal exits (`code > 255`, such as `DXGI_ERROR_DEVICE_REMOVED`,
/// or when the D3D12 device is already removed), skips `shutdown_for_exit()` and
/// `ExitProcess` and calls `TerminateProcess(GetCurrentProcess(), code)` right
/// after `save_pipeline_cache()` so held GPU locks cannot deadlock and the exact
/// exit code is preserved.
pub fn end_process(code: u32, save: bool) -> ! {
    ENDING.store(true, Ordering::Release);
    // SAFETY: queries the current Windows thread ID (always non-zero).
    let tid = unsafe { GetCurrentThreadId() }.max(1);
    match claim_ending_thread(&ENDING_THREAD, tid) {
        EndClaim::Owner => {}
        EndClaim::SameThreadReentry => {
            tracing::warn!(
                code = format_args!("{code:#x}"),
                tid,
                "re-entrant end_process on teardown thread; terminating immediately"
            );
            // SAFETY: terminates our own process immediately to avoid self-deadlock.
            unsafe { TerminateProcess(GetCurrentProcess(), code) };
            unreachable!("the process has ended")
        }
        EndClaim::OtherThreadOwns => loop {
            std::thread::park();
        },
    }
    // SAFETY: plain D3D12 device status query when a host device exists.
    let device_healthy = !crate::host::host_made()
        .is_some_and(|h| unsafe { h.device.GetDeviceRemovedReason() }.is_err());
    let ms = exit_wait_ms();
    let clean_exit = should_use_clean_exit(code, device_healthy, ms);
    let reaped = clean_exit && start_reaper(ms);
    if save {
        crate::pipeline::save_pipeline_cache();
    }
    if reaped {
        crate::streamline::shutdown_for_exit();
        tracing::info!(code, ms, "ending process with bounded driver teardown");
        // SAFETY: terminates this process cleanly while the external reaper enforces `ms`.
        unsafe { ExitProcess(code) }
    }
    if !clean_exit && ms > 0 {
        tracing::warn!(
            code = format_args!("{code:#x}"),
            device_healthy,
            "ending process immediately via TerminateProcess (skipping Streamline/ExitProcess teardown)"
        );
    }
    // SAFETY: terminates our own process immediately.
    unsafe { TerminateProcess(GetCurrentProcess(), code) };
    unreachable!("the process has ended")
}

/// Handles `victory reap <pid> <ms>`: waits up to `ms` for `pid` to exit and forces
/// termination on timeout. Returns `true` when invoked in reaper mode so `main` exits.
pub fn reap_from_args() -> bool {
    let args: Vec<String> = std::env::args().skip(1).take(4).collect();
    if args.first().map(String::as_str) != Some("reap") {
        return false;
    }
    let Some((pid, ms)) = parse_reap_args(&args) else { return true };
    // SAFETY: opens `pid` with synchronize and terminate access, waits once, and closes the handle.
    unsafe {
        let h = OpenProcess(PROCESS_SYNCHRONIZE | PROCESS_TERMINATE, 0, pid);
        if h.is_null() {
            return true;
        }
        if WaitForSingleObject(h, ms) == WAIT_TIMEOUT {
            TerminateProcess(h, 1);
        }
        CloseHandle(h);
    }
    true
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicU32;

    use super::{
        EndClaim, claim_ending_thread, is_ending, parse_exit_wait_ms, parse_reap_args, should_use_clean_exit,
    };

    #[test]
    fn is_ending_starts_false() {
        assert!(!is_ending());
    }

    #[test]
    fn exit_wait_ms_parser_handles_default_zero_and_invalid() {
        assert_eq!(parse_exit_wait_ms(None), 15_000);
        assert_eq!(parse_exit_wait_ms(Some("0")), 0);
        assert_eq!(parse_exit_wait_ms(Some(" 4500 ")), 4500);
        assert_eq!(parse_exit_wait_ms(Some("invalid")), 15_000);
    }

    #[test]
    fn reap_args_parser_requires_three_valid_tokens() {
        let s = |v: &[&str]| v.iter().map(|&x| x.to_owned()).collect::<Vec<_>>();
        assert_eq!(parse_reap_args(&s(&["reap", "1234", "15000"])), Some((1234, 15000)));
        assert_eq!(parse_reap_args(&s(&["play"])), None);
        assert_eq!(parse_reap_args(&s(&["reap", "1234"])), None);
        assert_eq!(parse_reap_args(&s(&["reap", "bad", "10"])), None);
        assert_eq!(parse_reap_args(&s(&["reap", "1234", "10", "extra"])), None);
    }

    #[test]
    fn exit_mode_selects_clean_for_healthy_normal_and_restart_and_immediate_for_fatal_or_removed() {
        // Normal exit (0) and restart exit (75) with healthy device and non-zero wait use clean teardown.
        assert!(should_use_clean_exit(0, true, 15_000));
        assert!(should_use_clean_exit(75, true, 15_000));
        assert!(should_use_clean_exit(255, true, 1));
        // Wait = 0 always forces immediate TerminateProcess.
        assert!(!should_use_clean_exit(0, true, 0));
        assert!(!should_use_clean_exit(75, true, 0));
        // Fatal / HRESULT exit codes (> 255, e.g. DXGI_ERROR_DEVICE_REMOVED) skip Streamline + ExitProcess.
        assert!(!should_use_clean_exit(256, true, 15_000));
        assert!(!should_use_clean_exit(0x887A_0005, true, 15_000));
        assert!(!should_use_clean_exit(0x887A_0005, false, 15_000));
        // Removed D3D12 device skips Streamline + ExitProcess even for clean exit codes.
        assert!(!should_use_clean_exit(0, false, 15_000));
        assert!(!should_use_clean_exit(75, false, 15_000));
    }

    #[test]
    fn ending_thread_claim_enforces_single_owner_and_detects_reentry() {
        let slot = AtomicU32::new(0);
        // First thread wins ownership.
        assert_eq!(claim_ending_thread(&slot, 1001), EndClaim::Owner);
        // Another thread sees that a different thread owns teardown.
        assert_eq!(claim_ending_thread(&slot, 2002), EndClaim::OtherThreadOwns);
        // Same thread re-entering teardown is detected for immediate termination.
        assert_eq!(claim_ending_thread(&slot, 1001), EndClaim::SameThreadReentry);
        // Ownership remains unchanged.
        assert_eq!(claim_ending_thread(&slot, 3003), EndClaim::OtherThreadOwns);
    }
}
