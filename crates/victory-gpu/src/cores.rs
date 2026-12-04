//! Which processors our own threads run on, where a processor has two kinds
//! of cores. `cpu_sets` and `keep_on_fast_cores` are fxceless/victory-fork's
//! (`framelog.rs`, commit 0b0074e0, GPL-3.0-or-later, as this).

/// The system's processor sets of group 0: each one's id and its efficiency
/// class (higher is faster).
fn cpu_sets() -> Vec<(u32, u8)> {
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
            sets.push((set.Id, set.EfficiencyClass));
        }
        at += info.Size as usize;
    }
    sets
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

/// Whether the submitting thread and those it waits for run at a priority the
/// title's threads do not stand above (`VICTORY_LANE_PRIORITY`, on; `0`: as
/// before, "above normal" for the submitting thread and "normal" for helpers).
///
/// Ported from `ReTerryDavis/ReVIctory` (`cores.rs` and PR #9 `7adf1b9`, GPL-3.0).
fn lane_priority() -> bool {
    crate::toggled!("VICTORY_LANE_PRIORITY")
}

/// What a thread that asked is to the frame, for its priority
/// ([`lane_priority`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Part {
    /// The submitting thread.
    Lane,
    /// One it or the title waits for.
    Helper,
    /// One whose work nothing waits for at once.
    Beside,
}

/// The part of the thread `what`.
fn part_of(what: &str) -> Part {
    match what {
        "victory-submit" => Part::Lane,
        "victory-textures" | "victory-list" | "victory-records" | "victory-views" | "victory-wide-sub" => Part::Beside,
        _ => Part::Helper,
    }
}

/// The priority of a thread that is `part` (Windows' numbers: 0 normal,
/// 1 above normal, 2 highest).
fn priority_of(part: Part, raised: bool) -> i32 {
    match (part, raised) {
        (Part::Lane, true) => 2,
        (Part::Lane, false) | (Part::Helper, true) => 1,
        _ => 0,
    }
}

/// The effective Windows thread priority for a registered thread of `part`,
/// or `None` for threads beside the frame (which keep whatever priority
/// their owner set).
///
/// `VICTORY_HELPER_PRIORITY=<n>` (`explicit`) overrides only `Part::Helper`
/// so the launcher default (`VICTORY_HELPER_PRIORITY=1`) does not mask
/// `VICTORY_LANE_PRIORITY` on `victory-submit` (`Part::Lane`).
fn effective_priority(part: Part, raised: bool, explicit: Option<i32>) -> Option<i32> {
    match part {
        Part::Lane => Some(priority_of(Part::Lane, raised)),
        Part::Helper => Some(explicit.unwrap_or_else(|| priority_of(Part::Helper, raised))),
        Part::Beside => None,
    }
}

/// Cached fastest CPU-set ids and total group-0 CPU-set count.
fn fast_cpu_sets() -> &'static (Vec<u32>, usize) {
    static FAST: std::sync::OnceLock<(Vec<u32>, usize)> = std::sync::OnceLock::new();
    FAST.get_or_init(|| {
        let sets = cpu_sets();
        (fast_of(&sets), sets.len())
    })
}

/// Pointer and count to pass to `SetThreadSelectedCpuSets`: a null pointer
/// with count 0 when `sets` is empty (uniform-core processors, where the
/// thread stays on any processor while still receiving its priority).
///
/// Ported from `ReTerryDavis/ReVIctory` PR #9 (`7adf1b9`, GPL-3.0).
fn selected_cpu_sets_arg(sets: &[u32]) -> (*const u32, u32) {
    if sets.is_empty() {
        (std::ptr::null(), 0)
    } else {
        (sets.as_ptr(), sets.len() as u32)
    }
}

/// Threads that asked: thread id, a handle of each, and what it is to the frame.
static ASKED: std::sync::Mutex<Vec<(u32, usize, Part)>> = std::sync::Mutex::new(Vec::new());

/// Applies fast-core selection and [`lane_priority`] to all registered threads.
///
/// On uniform-core processors (`fast.is_empty()`), passes `(null, 0)` to
/// `SetThreadSelectedCpuSets` so threads remain free to run on any core while
/// still receiving their priority (`ReTerryDavis/ReVIctory` PR #9, `7adf1b9`, GPL-3.0).
pub(crate) fn settle() {
    use windows_sys::Win32::System::Threading::{SetThreadPriority, SetThreadSelectedCpuSets};
    if stage() == 0 {
        return;
    }
    let (fast, _) = fast_cpu_sets();
    let (at, count) = selected_cpu_sets_arg(fast);
    let raised = lane_priority();
    let explicit = helper_priority();
    for &(_, thread, part) in ASKED.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        // SAFETY: a handle kept open, and the system's own set ids (or null/0).
        unsafe { SetThreadSelectedCpuSets(thread as _, at, count) };
        if let Some(priority) = effective_priority(part, raised, explicit) {
            // SAFETY: as above.
            unsafe { SetThreadPriority(thread as _, priority) };
        }
    }
}

/// The priority our own helper threads run at (`VICTORY_HELPER_PRIORITY=<n>`,
/// a thread priority from -2 to 2; not given: controlled by [`lane_priority`]).
fn helper_priority() -> Option<i32> {
    static PRIORITY: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
    *PRIORITY.get_or_init(|| {
        std::env::var("VICTORY_HELPER_PRIORITY").ok().and_then(|v| v.trim().parse::<i32>().ok()).map(|p| p.clamp(-2, 2))
    })
}

fn ask(what: &str, from: u32) {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetCurrentThreadId, OpenThread, SetThreadPriority, THREAD_SET_LIMITED_INFORMATION,
    };
    let part = part_of(what);
    if part == Part::Helper
        && let Some(priority) = helper_priority()
    {
        // SAFETY: this thread's own priority.
        let set = unsafe { SetThreadPriority(GetCurrentThread(), priority) } != 0;
        tracing::debug!(what, priority, set, "the thread's priority (VICTORY_HELPER_PRIORITY)");
    }
    if stage() < from {
        return;
    }
    let (fast, of) = fast_cpu_sets();
    // All alike (or nothing known): no processors to ask for, but the thread
    // is still registered and told its priority ([`lane_priority`]).
    // (Ported from `ReTerryDavis/ReVIctory` PR #9, `7adf1b9`, GPL-3.0.)
    // SAFETY: queries the current thread id.
    let tid = unsafe { GetCurrentThreadId() };
    let registered = {
        let mut asked = ASKED.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = asked.iter_mut().find(|(id, _, _)| *id == tid) {
            entry.2 = part;
            true
        } else {
            false
        }
    };
    if !registered {
        // SAFETY: our own thread; the handle stays open unless deduplicated below.
        let thread = unsafe { OpenThread(THREAD_SET_LIMITED_INFORMATION, 0, tid) };
        if thread.is_null() {
            tracing::warn!(what, error = %std::io::Error::last_os_error(), "the thread could not be kept on the fast cores");
            return;
        }
        let mut asked = ASKED.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = asked.iter_mut().find(|(id, _, _)| *id == tid) {
            entry.2 = part;
            // SAFETY: duplicate handle opened for an already-registered thread.
            unsafe { CloseHandle(thread) };
        } else {
            asked.push((tid, thread as usize, part));
        }
    }
    settle();
    if fast.is_empty() {
        tracing::info!(what, of, "the processors are all alike: the thread is told its priority only (VICTORY_LANE_PRIORITY)");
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
        // SAFETY: our own thread.
        unsafe { SetThreadPriority(GetCurrentThread(), priority) };
        self.applied = Some(on);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fast_cores_are_those_of_the_best_class_if_there_is_a_worse_one() {
        assert_eq!(fast_of(&[(256, 1), (257, 1), (258, 0)]), [256, 257]);
        assert!(fast_of(&[(256, 0), (257, 0)]).is_empty());
        assert!(fast_of(&[]).is_empty());
        assert!(!cpu_sets().is_empty());
        std::thread::spawn(|| keep_on_fast_cores("test")).join().unwrap();
    }

    #[test]
    fn lane_priority_parts_priorities_and_uniform_core_registration() {
        assert_eq!(part_of("victory-submit"), Part::Lane);
        assert_eq!(part_of("victory-list"), Part::Beside);
        assert_eq!(part_of("victory-textures"), Part::Beside);
        assert_eq!(part_of("victory-records"), Part::Beside);
        assert_eq!(part_of("victory-views"), Part::Beside);
        assert_eq!(part_of("victory-wide-sub"), Part::Beside);
        assert_eq!(part_of("victory-wide"), Part::Helper);
        assert_eq!(part_of("victory-send"), Part::Helper);

        assert_eq!(priority_of(Part::Lane, true), 2);
        assert_eq!(priority_of(Part::Lane, false), 1);
        assert_eq!(priority_of(Part::Helper, true), 1);
        assert_eq!(priority_of(Part::Helper, false), 0);
        assert_eq!(priority_of(Part::Beside, true), 0);
        assert_eq!(priority_of(Part::Beside, false), 0);

        // `VICTORY_HELPER_PRIORITY=1` (launcher default) or `0` must NOT mask
        // `VICTORY_LANE_PRIORITY` on `Part::Lane`, and must never touch `Part::Beside`.
        assert_eq!(effective_priority(Part::Lane, true, None), Some(2));
        assert_eq!(effective_priority(Part::Lane, true, Some(1)), Some(2));
        assert_eq!(effective_priority(Part::Lane, true, Some(0)), Some(2));
        assert_eq!(effective_priority(Part::Lane, false, Some(1)), Some(1));
        assert_eq!(effective_priority(Part::Lane, false, Some(0)), Some(1));

        assert_eq!(effective_priority(Part::Helper, true, None), Some(1));
        assert_eq!(effective_priority(Part::Helper, false, None), Some(0));
        assert_eq!(effective_priority(Part::Helper, true, Some(0)), Some(0));
        assert_eq!(effective_priority(Part::Helper, false, Some(1)), Some(1));
        assert_eq!(effective_priority(Part::Helper, true, Some(2)), Some(2));

        assert_eq!(effective_priority(Part::Beside, true, None), None);
        assert_eq!(effective_priority(Part::Beside, true, Some(1)), None);
        assert_eq!(effective_priority(Part::Beside, false, Some(2)), None);

        let (null_ptr, zero_len) = selected_cpu_sets_arg(&[]);
        assert!(null_ptr.is_null());
        assert_eq!(zero_len, 0);
        let fast = [256u32, 257];
        let (ptr, len) = selected_cpu_sets_arg(&fast);
        assert_eq!(ptr, fast.as_ptr());
        assert_eq!(len, 2);

        // Even on a uniform-core CPU (`fast_of` empty), `keep_on_fast_cores`
        // registers the calling thread, applies `settle()`, and deduplicates
        // repeated calls from the same thread by tid.
        let (tid, applied_priority, count_after_first, count_after_second) = std::thread::spawn(|| {
            keep_on_fast_cores("victory-submit");
            let c1 = ASKED.lock().unwrap_or_else(|e| e.into_inner()).len();
            keep_on_fast_cores("victory-submit");
            let c2 = ASKED.lock().unwrap_or_else(|e| e.into_inner()).len();
            // SAFETY: querying our own thread id and priority.
            let (tid, prio) = unsafe {
                (
                    windows_sys::Win32::System::Threading::GetCurrentThreadId(),
                    windows_sys::Win32::System::Threading::GetThreadPriority(
                        windows_sys::Win32::System::Threading::GetCurrentThread(),
                    ),
                )
            };
            (tid, prio, c1, c2)
        })
        .join()
        .unwrap();
        let asked = ASKED.lock().unwrap_or_else(|e| e.into_inner());
        let matches = asked.iter().filter(|(id, _, _)| *id == tid).count();
        assert_eq!(matches, 1, "repeated ask() on the same thread must deduplicate by tid");
        assert_eq!(count_after_second, count_after_first, "second ask() on same tid must not append a duplicate entry");
        assert_eq!(
            applied_priority,
            priority_of(Part::Lane, lane_priority()),
            "Part::Lane priority must reflect VICTORY_LANE_PRIORITY regardless of VICTORY_HELPER_PRIORITY"
        );
    }
}
