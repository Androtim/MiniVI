//! Opt-in compatibility hooks for known title builds.
//!
//! Only per-build offsets and short byte signatures live here (clean-room policy:
//! nothing of the title itself). Every hook checks the build's hash and the
//! exact bytes it replaces, and does nothing otherwise.

#[cfg(windows)]
use crate::frame_rate::Patched;

/// First 16 hex digits of the BLAKE3 of the supported retail title build.
#[cfg(any(windows, test))]
pub(crate) const SUPPORTED_RETAIL_BUILD: &str = "b99f876b74d4a77f";

/// Environment variable that turns the watchdog hook on.
#[allow(dead_code)]
pub(crate) const NO_WATCHDOG_ENV: &str = "VICTORY_NO_WATCHDOG";

/// Whether `VICTORY_NO_WATCHDOG` asks to disarm the title's hang watchdog
/// (`VICTORY_NO_WATCHDOG=1`; unset or `0` leaves it untouched).
#[allow(dead_code)]
pub(crate) fn watchdog_requested(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| v != "0")
}

/// Environment variable that toggles replacing the known debug `int3` assertion.
#[allow(dead_code)]
pub(crate) const NOP_ASSERT_EXIT_ENV: &str = "VICTORY_NOP_ASSERT_EXIT";

/// Whether `VICTORY_NOP_ASSERT_EXIT` asks to replace the known debug `int3`
/// assertion before the common exit with a `nop` (enabled by default; `=0`
/// leaves it untouched).
#[allow(dead_code)]
pub(crate) fn assert_exit_enabled(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_none_or(|v| v != "0")
}

#[cfg(any(windows, test))]
struct PatchSite {
    at: usize,
    #[cfg_attr(not(windows), allow(dead_code))]
    what: &'static str,
    bytes: &'static [u8],
    replacement: &'static [u8],
}

/// The title's watchdog thread ends the process on purpose when its main
/// thread has not advanced for about 30 one-second ticks. Two places do it:
/// the handler it calls (`mov dword ptr [0], imm32`) and, when the handler
/// returns or is unset, a fallback right after the call (`mov dword ptr [0],
/// 0; int3`). Jumping over the whole block returns the loop to its normal
/// path; the first patch makes the handler harmless if something else calls it.
#[cfg(any(windows, test))]
const WATCHDOG: &[PatchSite] = &[
    PatchSite {
        at: 0x2215c27,
        what: "watchdog: skip the call and the fallback fault",
        // mov rax, [rip + disp32] (the handler pointer)
        bytes: &[0x48, 0x8B, 0x05, 0x1A, 0x07, 0xFA, 0x04],
        // jmp +0x18 (to the loop's normal continuation), then NOPs
        replacement: &[0xEB, 0x18, 0x90, 0x90, 0x90, 0x90, 0x90],
    },
    PatchSite {
        at: 0x23cf683,
        what: "watchdog: handler's deliberate fault",
        bytes: &[0xC7, 0x04, 0x25, 0, 0, 0, 0, 0x21, 0xD4, 0x8B, 0x4D],
        // an eleven-byte NOP
        replacement: &[0x66, 0x66, 0x2E, 0x0F, 0x1F, 0x84, 0, 0, 0, 0, 0],
    },
];

/// A debug assertion (`int3` at `+0x4dcbc9d`) between a jump back and a
/// jump to the function's common exit can fire during play on some host
/// OS/driver setups (`0x80000003`) and terminate the process. Replacing
/// the `int3` byte with `nop` lets execution fall through to the common
/// exit.
#[cfg(any(windows, test))]
const ASSERT_EXIT: &[PatchSite] = &[PatchSite {
    at: 0x4dcbc97,
    what: "debug assertion (int3) before common exit",
    // mov eax, [rsp+2Ch]; jmp -0x1d; int3; jmp exit
    bytes: &[0x8b, 0x44, 0x24, 0x2c, 0xeb, 0xe3, 0xcc, 0xeb, 0xea],
    replacement: &[0x8b, 0x44, 0x24, 0x2c, 0xeb, 0xe3, 0x90, 0xeb, 0xea],
}];

#[cfg(windows)]
unsafe fn write_site(base: usize, size: usize, site: &PatchSite) -> Patched {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let len = site.bytes.len();
    if len != site.replacement.len() {
        return Patched::Failed("replacement length differs");
    }
    if base.checked_add(site.at).is_none() || site.at.checked_add(len).is_none_or(|end| end > size)
    {
        return Patched::Failed("outside the image");
    }
    let at = base + site.at;
    // SAFETY: `at..at + len` is inside the mapped image (checked above).
    let there = unsafe { std::slice::from_raw_parts(at as *const u8, len) };
    if there != site.bytes {
        return Patched::Differs;
    }
    let mut old = 0;
    // SAFETY: `at..at + len` lies inside the mapped image and no title thread is running yet.
    unsafe {
        if VirtualProtect(at as *const _, len, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return Patched::Failed("Windows would not make it writable");
        }
        std::ptr::copy_nonoverlapping(site.replacement.as_ptr(), at as *mut u8, len);
        VirtualProtect(at as *const _, len, old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), at as *const _, len);
    }
    Patched::Done
}

#[cfg(windows)]
unsafe fn apply_sites(base: usize, size: usize, hash: &blake3::Hash, sites: &[PatchSite]) -> usize {
    if !hash.to_hex().starts_with(SUPPORTED_RETAIL_BUILD) {
        return 0;
    }
    sites
        .iter()
        .filter(|entry| {
            // SAFETY: forwarded from this function's contract.
            let status = unsafe { write_site(base, size, entry) };
            match status {
                Patched::Done => {
                    tracing::info!(what = entry.what, "hook applied");
                    true
                }
                Patched::Differs => {
                    tracing::warn!(
                        what = entry.what,
                        "hook skipped: the bytes are not the expected ones"
                    );
                    false
                }
                Patched::Failed(why) => {
                    tracing::warn!(what = entry.what, why, "hook failed");
                    false
                }
            }
        })
        .count()
}

/// Applies the watchdog patches whose bytes match. Returns how many applied.
///
/// # Safety
/// `base` is the mapped image of `size` bytes whose original BLAKE3 is `hash`,
/// and no title code is running yet.
#[cfg(windows)]
pub(crate) unsafe fn disarm_watchdog(base: usize, size: usize, hash: &blake3::Hash) -> usize {
    // SAFETY: forwarded from this function's contract.
    unsafe { apply_sites(base, size, hash, WATCHDOG) }
}

/// Replaces the known debug `int3` assertion before the function's common exit
/// with `nop` when its signature matches. Returns how many sites applied.
///
/// # Safety
/// `base` is the mapped image of `size` bytes whose original BLAKE3 is `hash`,
/// and no title code is running yet.
#[cfg(windows)]
pub(crate) unsafe fn nop_assert_exit(base: usize, size: usize, hash: &blake3::Hash) -> usize {
    // SAFETY: forwarded from this function's contract.
    unsafe { apply_sites(base, size, hash, ASSERT_EXIT) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn watchdog_flag_parses_explicitly() {
        use std::ffi::OsStr;
        assert!(!watchdog_requested(None));
        assert!(!watchdog_requested(Some(OsStr::new("0"))));
        assert!(watchdog_requested(Some(OsStr::new("1"))));
    }

    #[test]
    fn assert_exit_flag_defaults_on_and_honors_zero() {
        use std::ffi::OsStr;
        assert!(assert_exit_enabled(None));
        assert!(assert_exit_enabled(Some(OsStr::new("1"))));
        assert!(!assert_exit_enabled(Some(OsStr::new("0"))));
    }

    #[test]
    fn watchdog_patches_preserve_instruction_lengths() {
        assert_eq!(WATCHDOG.len(), 2);
        for entry in WATCHDOG {
            assert!(!entry.bytes.is_empty());
            assert_eq!(entry.replacement.len(), entry.bytes.len());
        }
    }

    #[test]
    fn assert_exit_patch_only_nops_int3_byte() {
        assert_eq!(ASSERT_EXIT.len(), 1);
        let site = &ASSERT_EXIT[0];
        assert_eq!(site.bytes.len(), 9);
        assert_eq!(site.replacement.len(), 9);
        assert_eq!(site.bytes[6], 0xCC);
        assert_eq!(site.replacement[6], 0x90);
        for i in (0..site.bytes.len()).filter(|&i| i != 6) {
            assert_eq!(site.replacement[i], site.bytes[i], "byte {i} must stay identical");
        }
    }

    #[cfg(windows)]
    #[test]
    fn unknown_build_skips_watchdog_hooks() {
        let other = blake3::hash(b"other-build");
        // SAFETY: unknown hash returns before touching `base`.
        assert_eq!(unsafe { disarm_watchdog(0, 0, &other) }, 0);
        // SAFETY: unknown hash returns before touching `base`.
        assert_eq!(unsafe { nop_assert_exit(0, 0, &other) }, 0);
    }

    #[cfg(not(windows))]
    #[test]
    fn unknown_build_prefix_does_not_match() {
        let other = blake3::hash(b"other-build");
        assert!(!other.to_hex().starts_with(SUPPORTED_RETAIL_BUILD));
    }
}
