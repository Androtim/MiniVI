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

use std::sync::atomic::{AtomicBool, Ordering};

use windows_sys::Win32::Foundation::{CloseHandle, WAIT_TIMEOUT};
use windows_sys::Win32::System::Threading::{
    CREATE_NO_WINDOW, CreateProcessW, DETACHED_PROCESS, ExitProcess, GetCurrentProcess, GetCurrentProcessId,
    OpenProcess, PROCESS_INFORMATION, PROCESS_SYNCHRONIZE, PROCESS_TERMINATE, STARTUPINFOW, TerminateProcess,
    WaitForSingleObject,
};

/// Set once [`end_process`] begins so background threads (such as the
/// presenting thread) stop recreating swap chains or calling into Streamline.
static ENDING: AtomicBool = AtomicBool::new(false);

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

/// Ends this process with `code`, letting the host driver flush its shader cache:
/// starts a detached reaper watcher first (unless `VICTORY_EXIT_WAIT_MS=0`), saves
/// the pipeline library if `save` is set, shuts down Streamline cleanly (turning off
/// frame generation, dropping the proxied swap chain, and calling `slShutdown`) so
/// `DLL_PROCESS_DETACH` never releases NGX features against an already-destroyed
/// DLSS-G instance manager, and runs `ExitProcess(code)`.
pub fn end_process(code: u32, save: bool) -> ! {
    ENDING.store(true, Ordering::Release);
    let ms = exit_wait_ms();
    let reaped = ms > 0 && start_reaper(ms);
    if save {
        crate::pipeline::save_pipeline_cache();
    }
    if reaped {
        crate::streamline::shutdown_for_exit();
        tracing::info!(code, ms, "ending process with bounded driver teardown");
        // SAFETY: terminates this process cleanly while the external reaper enforces `ms`.
        unsafe { ExitProcess(code) }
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
    use super::{is_ending, parse_exit_wait_ms, parse_reap_args};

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
}
