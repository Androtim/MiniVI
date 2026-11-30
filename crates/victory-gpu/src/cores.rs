//! Which processors our own threads run on, where a processor has two kinds
//! of cores. `cpu_sets` and `keep_on_fast_cores` are fxceless/victory-fork's
//! (`framelog.rs`, commit 0b0074e0, GPL-3.0-or-later, as this).

/// Enumerates all group-0 CPU set records via `GetSystemCpuSetInformation`.
fn group0_cpu_sets<T>(mut map: impl FnMut(&windows_sys::Win32::System::SystemInformation::SYSTEM_CPU_SET_INFORMATION_0_0) -> T) -> Vec<T> {
    use windows_sys::Win32::System::SystemInformation::{GetSystemCpuSetInformation, SYSTEM_CPU_SET_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut bytes = 0u32;
    // SAFETY: a size query, then the call into a buffer of that size.
    unsafe { GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut bytes, GetCurrentProcess(), 0) };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: as above; the buffer holds `bytes` bytes, aligned for the records.
    let ok = unsafe { GetSystemCpuSetInformation(buffer.as_mut_ptr().cast(), bytes, &mut bytes, GetCurrentProcess(), 0) };
    let mut sets = Vec::new();
    let mut at = 0usize;
    while ok != 0 && at + size_of::<SYSTEM_CPU_SET_INFORMATION>() <= bytes as usize {
        // SAFETY: a record inside the buffer; each says its own size.
        let info = unsafe { &*(buffer.as_ptr().cast::<u8>().add(at).cast::<SYSTEM_CPU_SET_INFORMATION>()) };
        if info.Size == 0 {
            break;
        }
        // SAFETY: the record's type is CpuSet (the only one there is).
        let set = unsafe { &info.Anonymous.CpuSet };
        if set.Group == 0 {
            sets.push(map(set));
        }
        at += info.Size as usize;
    }
    sets
}

/// The system's processor sets of group 0: each one's id and its efficiency
/// class (higher is faster).
fn cpu_sets() -> Vec<(u32, u8)> {
    group0_cpu_sets(|set| (set.Id, set.EfficiencyClass))
}

/// The sets of the fastest class, if there are slower ones too.
fn fast_of(sets: &[(u32, u8)]) -> Vec<u32> {
    let best = sets.iter().map(|c| c.1).max().unwrap_or(0);
    let fast: Vec<u32> = sets.iter().filter(|c| c.1 == best).map(|c| c.0).collect();
    if fast.len() == sets.len() { Vec::new() } else { fast }
}

/// `VICTORY_FAST_CORES`: 0: no thread asks; 1: the threads a frame waits for
/// one by one; 2 (the default): the threads they share their work with too;
/// 3: those that work beside the rest as well (lists translated, descriptors
/// made): more threads by then than the fast cores run at a time, while the
/// slow ones stood idle.
fn stage() -> u32 {
    static STAGE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *STAGE.get_or_init(|| std::env::var("VICTORY_FAST_CORES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2))
}

/// Asks the system to run the calling thread, which a frame waits for, on
/// the fast cores only, where the processor has two kinds. That fork's submit
/// thread was found on a slow one in 1,529 looks of 24,021. (A selection of
/// processors is a preference the scheduler keeps unless nothing of it is
/// free.) The title's threads are not asked for.
pub(crate) fn keep_on_fast_cores(what: &str) {
    ask(what, 1);
}

/// [`keep_on_fast_cores`] for one of the threads a submission's preparing or
/// a landing shares its work with.
pub(crate) fn keep_helper_on_fast_cores(what: &str) {
    ask(what, 2);
}

/// [`keep_on_fast_cores`] for one of many threads whose work is ahead of what
/// a frame waits for.
pub(crate) fn keep_many_on_fast_cores(what: &str) {
    ask(what, 3);
}

/// The priority our own threads that a frame waits for, and those they share
/// their work with, run at (`VICTORY_HELPER_PRIORITY=<n>`, a thread priority
/// from -2 to 2; not given: as made, normal, the submitting thread above
/// normal). A frame's timeline in the first gameplay area (run timeline,
/// 2026-11-26) had such threads woken and not running yet for 4-11 ms of its
/// chain: the listing threads up to 5.4 ms at a time, while the title's own
/// workers held every processor.
fn helper_priority() -> Option<i32> {
    static PRIORITY: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
    *PRIORITY.get_or_init(|| {
        std::env::var("VICTORY_HELPER_PRIORITY").ok().and_then(|v| v.trim().parse::<i32>().ok()).map(|p| p.clamp(-2, 2))
    })
}

fn ask(what: &str, from: u32) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, SetThreadSelectedCpuSets};
    if let Some(priority) = helper_priority() {
        // SAFETY: this thread's own priority.
        let set = unsafe { SetThreadPriority(GetCurrentThread(), priority) } != 0;
        tracing::debug!(what, priority, set, "the thread's priority (VICTORY_HELPER_PRIORITY)");
    }
    if let Some(own) = own_cpus() {
        // SAFETY: our own thread and a list of the system's own set ids.
        let ok = unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), own.as_ptr(), own.len() as u32) };
        if ok == 0 {
            tracing::warn!(what, error = %std::io::Error::last_os_error(), "the thread could not be kept on VICTORY_OWN_CPUS");
        }
        return;
    }
    if stage() < from {
        return;
    }
    static FAST: std::sync::OnceLock<(Vec<u32>, usize)> = std::sync::OnceLock::new();
    let (fast, of) = FAST.get_or_init(|| {
        let sets = cpu_sets();
        (fast_of(&sets), sets.len())
    });
    // All alike (or nothing known): nothing to ask for.
    if fast.is_empty() {
        return;
    }
    // SAFETY: our own thread and a list of the system's own set ids.
    let ok = unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), fast.as_ptr(), fast.len() as u32) };
    if ok == 0 {
        tracing::warn!(what, error = %std::io::Error::last_os_error(), "the thread could not be kept on the fast cores");
    } else {
        tracing::info!(what, fast = fast.len(), of, "the thread is kept on the fast cores (VICTORY_FAST_CORES=0: not)");
    }
}

/// Whether the threads the submitting thread waits for run at its priority
/// (`VICTORY_HELPER_PRIORITY`, on unless `0`; `VICTORY_AB` can flip it while
/// the title runs): above normal, ahead of the title's threads and of the
/// threads that translate lists. They are the threads that spread its work
/// (`shadow::wide`, the pools of `land`), the one that makes the heaps'
/// records and the one that passes over the heap's views beside the lists.
///
/// On a processor with six cores (i5-12400F, 12 threads) the title's threads
/// and eight translating lists kept every core busy, and the submitting
/// thread (above normal since `queue::behind`) stood waiting for helpers at
/// normal priority that were not running. Measured with `VICTORY_AB` in one
/// run (run10, Series S at 540p, medians of 5-second windows in the world,
/// off / on): 8.6 / 9.6 fps, refreshes 23.1 / 17.6 ms a frame, waiting for
/// the heaps' records 6.2 / 2.5 ms, the card idle behind the submitting
/// thread 24.7 / 13.2 ms. Lowering the translating threads below normal as
/// well made each list call about 5 % slower, with no clear gain of its own.
fn helpers_raised() -> bool {
    crate::toggled!("VICTORY_HELPER_PRIORITY")
}

/// A helper's priority ([`helpers_raised`]). [`Self::keep`] is called before
/// each piece of work; it asks the system only when the switch has changed.
pub(crate) struct Priority {
    applied: Option<bool>,
}

impl Priority {
    pub(crate) fn new() -> Self {
        let mut priority = Self { applied: None };
        priority.keep();
        priority
    }

    pub(crate) fn keep(&mut self) {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_NORMAL,
        };
        let on = helpers_raised();
        if self.applied == Some(on) {
            return;
        }
        let priority = if on { THREAD_PRIORITY_ABOVE_NORMAL } else { THREAD_PRIORITY_NORMAL };
        // SAFETY: the host has checked that `self.applied != Some(on)` and `priority` is valid.
        unsafe { SetThreadPriority(GetCurrentThread(), priority) };
        self.applied = Some(on);
    }
}

/// The processors our own threads keep to (`VICTORY_OWN_CPUS=<first>-<last>`
/// by logical processor number, or `auto`: every processor whose last-level
/// cache differs from processor 0's, e.g., the second cache domain on dual-CCD
/// CPUs); `None` when unset or invalid. Keeping emulator threads off the
/// title's primary cache domain avoids contending with the title's own busiest
/// workers on symmetric-efficiency dual-CCD processors where `VICTORY_FAST_CORES`
/// sees one efficiency class. Once chosen, this also sets the process default
/// CPU set for threads that never opt in explicitly, while leaving title
/// threads with explicit affinities untouched.
fn own_cpus() -> Option<&'static Vec<u32>> {
    static OWN: std::sync::OnceLock<Option<Vec<u32>>> = std::sync::OnceLock::new();
    OWN.get_or_init(|| {
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, SetProcessDefaultCpuSets};
        let asked = std::env::var("VICTORY_OWN_CPUS").ok()?;
        let asked = asked.trim();
        let all = cpu_logical();
        let chosen = chosen_of(asked, &all)?;
        if chosen.is_empty() || chosen.len() >= all.len() {
            tracing::warn!(asked, of = all.len(), "VICTORY_OWN_CPUS: no matching processors, or matches all of them: ignored");
            return None;
        }
        // SAFETY: our own process and a list of the system's own set ids.
        let ok = unsafe { SetProcessDefaultCpuSets(GetCurrentProcess(), chosen.as_ptr(), chosen.len() as u32) };
        tracing::info!(asked, processors = chosen.len(), of = all.len(), default = ok != 0, "our own threads are kept on these processors (VICTORY_OWN_CPUS)");
        Some(chosen)
    })
    .as_ref()
}

/// The CPU set IDs selected by `VICTORY_OWN_CPUS` among `all`
/// (`(set_id, logical_processor, last_level_cache)`).
fn chosen_of(asked: &str, all: &[(u32, u8, u8)]) -> Option<Vec<u32>> {
    if asked.eq_ignore_ascii_case("auto") {
        let first = all.iter().find(|c| c.1 == 0)?.2;
        return Some(all.iter().filter(|c| c.2 != first).map(|c| c.0).collect());
    }
    let (from, to) = asked.split_once('-')?;
    let (from, to) = (from.trim().parse::<u8>().ok()?, to.trim().parse::<u8>().ok()?);
    if from > to {
        return None;
    }
    Some(all.iter().filter(|c| (from..=to).contains(&c.1)).map(|c| c.0).collect())
}

/// The system's group-0 processor sets: `(id, logical_processor, last_level_cache)`.
fn cpu_logical() -> Vec<(u32, u8, u8)> {
    group0_cpu_sets(|set| (set.Id, set.LogicalProcessorIndex, set.LastLevelCacheIndex))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn own_cpus_auto_is_the_other_cache_and_a_range_is_by_number() {
        let all = [(256, 0, 0), (257, 1, 0), (258, 2, 2), (259, 3, 2)];
        assert_eq!(chosen_of("auto", &all).unwrap(), [258, 259]);
        assert_eq!(chosen_of("1-2", &all).unwrap(), [257, 258]);
        assert!(chosen_of("3-1", &all).is_none());
        assert!(chosen_of("x", &all).is_none());
    }

    #[test]
    fn the_fast_cores_are_those_of_the_best_class_if_there_is_a_worse_one() {
        assert_eq!(fast_of(&[(256, 1), (257, 1), (258, 0)]), [256, 257]);
        assert!(fast_of(&[(256, 0), (257, 0)]).is_empty());
        assert!(fast_of(&[]).is_empty());
        assert!(!cpu_sets().is_empty());
        std::thread::spawn(|| keep_on_fast_cores("test")).join().unwrap();
    }
}
