//! The title's own calls that pin its threads to processors and that turn the
//! scheduler's priority boost off for its process, bound to ours
//! (`VICTORY_TITLE_FREE`, on unless `0`): its threads then run on any of the
//! processors the process may use, and keep the boost when they are woken.
//!
//! The title pins each of its threads to one processor (a mask of one
//! processor from its first frames on), as on the console's seven cores,
//! where here they share the PC's processors with the layer's own pools (the
//! submitting thread, the list translators, the storage workers): a woken
//! thread waited for its own processor while others stood idle ("woken, not
//! running yet", 6 to 10 ms of the chain each present came out of in a busy
//! crowded area). And it turns the boost of woken threads off for the whole
//! process, the layer's threads with it.
//!
//! After bigboss22869's fork (commits 4c41be4f3 and 07d08694e) and
//! trustno1-coder/VIctory-NVIDIA pull request 2803; measured in our fork
//! inside runs with `VICTORY_AB` (the frame's median
//! 2.4 +- 0.5 ms shorter on 32 logical processors, 2.7 +- 1.5 held to 12).
//!
//! `VICTORY_TITLE_FREE=0`: the title's calls go to the system as they are, as
//! before. Diagnostics builds can switch it while the title runs
//! (`VICTORY_AB=<seconds>,VICTORY_TITLE_FREE`): the title's pins and its word
//! on the boost are then set again at each turn.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn SetThreadAffinityMask(thread: *mut c_void, mask: usize) -> usize;
    fn SetThreadGroupAffinity(thread: *mut c_void, affinity: *const GroupAffinity, previous: *mut GroupAffinity) -> i32;
    fn SetProcessPriorityBoost(process: *mut c_void, disable: i32) -> i32;
    fn GetProcessAffinityMask(process: *mut c_void, process_mask: *mut usize, system_mask: *mut usize) -> i32;
    fn GetCurrentProcess() -> *mut c_void;
    fn GetThreadId(thread: *mut c_void) -> u32;
    fn OpenThread(access: u32, inherit: i32, id: u32) -> *mut c_void;
    fn CloseHandle(handle: *mut c_void) -> i32;
}

/// `THREAD_SET_INFORMATION | THREAD_QUERY_INFORMATION`.
const THREAD_SET_QUERY: u32 = 0x0020 | 0x0040;

/// `GROUP_AFFINITY`.
#[repr(C)]
#[derive(Clone, Copy)]
struct GroupAffinity {
    mask: usize,
    group: u16,
    _reserved: [u16; 3],
}

/// Whether the title's threads run on any of the processors the process may
/// use and keep the boost when woken (`VICTORY_TITLE_FREE`, on unless `0`;
/// diagnostics builds: `VICTORY_AB` can turn it).
fn free() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = victory_gpu::switched("VICTORY_TITLE_FREE") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TITLE_FREE").is_none_or(|v| v != "0"))
}

/// Whether [`free`] may be on in this run: the title's calls are bound to
/// ours only then (`VICTORY_TITLE_FREE=0` outside a run that turns it: the
/// system's own functions, as before).
fn bound() -> bool {
    #[cfg(feature = "diagnostics")]
    if victory_gpu::switched("VICTORY_TITLE_FREE").is_some() {
        return true;
    }
    free()
}

/// The processors the title's threads asked for, by thread (for a run that
/// turns [`free`]: they are set again when it turns).
static PINS: Mutex<Vec<(u32, usize)>> = Mutex::new(Vec::new());

/// The title's last word on the process's boost (1: off), or -1: none.
static BOOST_OFF: AtomicI32 = AtomicI32::new(-1);

/// The processors the process may run on now, if that can be read.
fn process_mask() -> Option<usize> {
    let (mut process, mut system) = (0usize, 0usize);
    // SAFETY: our own process; two words to write.
    let ok = unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut process, &mut system) };
    (ok != 0 && process != 0).then_some(process)
}

/// The mask a thread the title pins to `asked` is given: with [`free`] every
/// processor of the process (`process`), else what it asked (also when the
/// process's own mask could not be read).
fn freed(asked: usize, process: Option<usize>, free: bool) -> usize {
    match process {
        Some(all) if free => all,
        _ => asked,
    }
}

/// Notes the title's pin of `thread` to `mask` and gives what to set now.
fn pinned(thread: *mut c_void, mask: usize) -> usize {
    static SAID: AtomicBool = AtomicBool::new(false);
    // SAFETY: the title's thread handle (a pseudo handle is the caller's own).
    let id = unsafe { GetThreadId(thread) };
    if id != 0 {
        let mut pins = PINS.lock().unwrap_or_else(|e| e.into_inner());
        pins.retain(|p| p.0 != id);
        pins.push((id, mask));
    }
    watch_turns();
    let free = free();
    let given = freed(mask, process_mask(), free);
    if free && !SAID.swap(true, Relaxed) {
        tracing::info!(
            "processors: the title pinned a thread to mask {mask:#x}; its threads run on {given:#x}, every processor of \
             the process (VICTORY_TITLE_FREE=0: as it asks)"
        );
    }
    given
}

/// In a run that turns [`free`] (diagnostics builds): a thread of ours that
/// sets the title's pins and its word on the boost again when it turns,
/// looked at every 100 ms.
fn watch_turns() {
    #[cfg(feature = "diagnostics")]
    {
        static STARTED: std::sync::Once = std::sync::Once::new();
        if victory_gpu::switched("VICTORY_TITLE_FREE").is_none() {
            return;
        }
        STARTED.call_once(|| {
            let _ = std::thread::Builder::new().name("victory-title-free".into()).spawn(|| {
                let mut was = free();
                loop {
                    std::thread::sleep(std::time::Duration::from_millis(100));
                    let now = free();
                    if now == was {
                        continue;
                    }
                    was = now;
                    let all = process_mask();
                    let mut pins = PINS.lock().unwrap_or_else(|e| e.into_inner());
                    pins.retain(|&(id, mask)| {
                        // SAFETY: a thread of this process by its id; closed below.
                        let handle = unsafe { OpenThread(THREAD_SET_QUERY, 0, id) };
                        if handle.is_null() {
                            return false;
                        }
                        // SAFETY: the handle just opened.
                        unsafe {
                            SetThreadAffinityMask(handle, freed(mask, all, now));
                            CloseHandle(handle);
                        }
                        true
                    });
                    drop(pins);
                    let off = BOOST_OFF.load(Relaxed);
                    if off >= 0 {
                        // SAFETY: our own process.
                        unsafe { SetProcessPriorityBoost(GetCurrentProcess(), if now { 0 } else { off }) };
                    }
                }
            });
        });
    }
}

extern "system" fn set_thread_affinity_mask(thread: *mut c_void, asked: usize) -> usize {
    let mask = pinned(thread, asked);
    // SAFETY: the title's thread handle, with the mask [`free`] says.
    unsafe { SetThreadAffinityMask(thread, mask) }
}

extern "system" fn set_thread_group_affinity(thread: *mut c_void, affinity: *const GroupAffinity, previous: *mut GroupAffinity) -> i32 {
    if affinity.is_null() {
        // SAFETY: the title's arguments as they are.
        return unsafe { SetThreadGroupAffinity(thread, affinity, previous) };
    }
    // SAFETY: the title passes a `GROUP_AFFINITY` to read.
    let mut asked = unsafe { affinity.read_unaligned() };
    // (A mask of 0 is the whole group already.)
    if asked.group == 0 && asked.mask != 0 {
        asked.mask = pinned(thread, asked.mask);
    }
    // SAFETY: our copy of the title's structure, its output as it gave it.
    unsafe { SetThreadGroupAffinity(thread, &asked, previous) }
}

extern "system" fn set_process_priority_boost(process: *mut c_void, disable: i32) -> i32 {
    BOOST_OFF.store(i32::from(disable != 0), Relaxed);
    watch_turns();
    let disable = if free() { 0 } else { disable };
    // SAFETY: the title's process handle, the boost as [`free`] says.
    unsafe { SetProcessPriorityBoost(process, disable) }
}

/// What a title import of `name` is bound to instead of the system's
/// function, while [`free`] may be on.
pub(crate) fn import(name: &str) -> Option<usize> {
    if !bound() {
        return None;
    }
    Some(match name {
        "SetThreadAffinityMask" => set_thread_affinity_mask as *const () as usize,
        "SetThreadGroupAffinity" => set_thread_group_affinity as *const () as usize,
        "SetProcessPriorityBoost" => set_process_priority_boost as *const () as usize,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Freed, a pinned thread gets every processor of the process; not
    /// freed, or with the process's mask unknown, what the title asked.
    #[test]
    fn a_pinned_thread_gets_the_whole_process_when_freed() {
        assert_eq!(freed(0b100, Some(0xffff), true), 0xffff);
        assert_eq!(freed(0b100, Some(0xffff), false), 0b100);
        assert_eq!(freed(0b100, None, true), 0b100);
    }

    /// `GROUP_AFFINITY` as Windows lays it out.
    #[test]
    fn group_affinity_has_the_systems_layout() {
        assert_eq!(size_of::<GroupAffinity>(), if cfg!(target_pointer_width = "64") { 16 } else { 12 });
        assert_eq!(std::mem::offset_of!(GroupAffinity, group), size_of::<usize>());
    }

    /// Only the three calls are bound, and to functions of ours.
    #[test]
    fn only_the_pinning_and_boost_calls_are_bound() {
        if !bound() {
            return;
        }
        for name in ["SetThreadAffinityMask", "SetThreadGroupAffinity", "SetProcessPriorityBoost"] {
            assert!(import(name).is_some_and(|at| at != 0), "{name}");
        }
        for name in ["SetProcessAffinityMask", "SetThreadPriority", "SetThreadIdealProcessor"] {
            assert_eq!(import(name), None, "{name}");
        }
    }
}
