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

/// Parses `GetLogicalProcessorInformationEx(RelationCache, ...)` records into
/// per-logical-processor maximum cache sizes (bytes) for processor group 0.
///
/// Uses raw-pointer offset reads rather than forming an 80-byte
/// `&SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` reference so 56-byte
/// `RelationCache` records (including the final record in the buffer) are
/// parsed safely without out-of-bounds reads or skipping the tail entry.
fn parse_l3_cache_records(buf: &[u8]) -> [u32; 64] {
    use std::mem::offset_of;
    use windows_sys::Win32::System::SystemInformation::{
        CACHE_RELATIONSHIP, GROUP_AFFINITY, LOGICAL_PROCESSOR_RELATIONSHIP, RelationCache,
        SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
    };

    const HEADER_SIZE: usize = offset_of!(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Anonymous);
    const REL_OFFSET: usize = offset_of!(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Relationship);
    const SIZE_OFFSET: usize = offset_of!(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Size);
    const MASKS_OFFSET: usize = offset_of!(CACHE_RELATIONSHIP, Anonymous);

    let mut by_processor = [0u32; 64];
    let mut at = 0usize;
    while buf.len() - at >= HEADER_SIZE {
        let bytes_left = buf.len() - at;
        // SAFETY: `at + HEADER_SIZE <= buf.len()`, so the 8-byte header
        // (`Relationship` and `Size`) lies within `buf`. Reading via raw
        // pointers with `read_unaligned` avoids forming an 80-byte
        // `&SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` over a 56-byte record.
        let rec = unsafe { buf.as_ptr().add(at) };
        let relationship = unsafe { rec.add(REL_OFFSET).cast::<LOGICAL_PROCESSOR_RELATIONSHIP>().read_unaligned() };
        let record_size = unsafe { rec.add(SIZE_OFFSET).cast::<u32>().read_unaligned() } as usize;
        if record_size < HEADER_SIZE || record_size > bytes_left {
            break;
        }
        if relationship == RelationCache && record_size >= HEADER_SIZE + size_of::<CACHE_RELATIONSHIP>() {
            // SAFETY: `record_size >= HEADER_SIZE + size_of::<CACHE_RELATIONSHIP>()`
            // and `record_size <= bytes_left`, so `CACHE_RELATIONSHIP` lies within `buf`.
            let cache = unsafe { rec.add(HEADER_SIZE).cast::<CACHE_RELATIONSHIP>().read_unaligned() };
            let mask_count = usize::from(cache.GroupCount.max(1));
            for g in 0..mask_count {
                let Some(mask_off) = HEADER_SIZE
                    .checked_add(MASKS_OFFSET)
                    .and_then(|o| o.checked_add(g.checked_mul(size_of::<GROUP_AFFINITY>())?))
                else {
                    break;
                };
                if mask_off + size_of::<GROUP_AFFINITY>() > record_size {
                    break;
                }
                // SAFETY: `mask_off + size_of::<GROUP_AFFINITY>() <= record_size <= bytes_left`.
                let mask = unsafe { rec.add(mask_off).cast::<GROUP_AFFINITY>().read_unaligned() };
                if mask.Group == 0 {
                    let bits = mask.Mask as u64;
                    for (p, size) in by_processor.iter_mut().enumerate() {
                        if (bits >> p) & 1 != 0 {
                            *size = (*size).max(cache.CacheSize);
                        }
                    }
                }
            }
        }
        at += record_size;
    }
    by_processor
}

/// The bytes of the last-level cache each processor set of group 0 shares,
/// by set id (none known: empty).
///
/// Ported from `ReTerryDavis/ReVIctory` (`cores.rs`, commit `1ee967b`, GPL-3.0).
fn l3_of_sets() -> Vec<(u32, u32)> {
    use windows_sys::Win32::System::SystemInformation::{
        GetLogicalProcessorInformationEx, GetSystemCpuSetInformation, RelationCache, SYSTEM_CPU_SET_INFORMATION,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut bytes = 0u32;
    // SAFETY: a size query, then the call into a buffer of that size.
    unsafe { GetLogicalProcessorInformationEx(RelationCache, std::ptr::null_mut(), &mut bytes) };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: as above; the buffer holds `bytes` bytes, aligned for the records.
    let ok = unsafe { GetLogicalProcessorInformationEx(RelationCache, buffer.as_mut_ptr().cast(), &mut bytes) };
    let by_processor = if ok != 0 {
        let len = (bytes as usize).min(buffer.len() * size_of::<u64>());
        // SAFETY: `buffer` is initialized for `buffer.len() * size_of::<u64>()` bytes.
        let slice = unsafe { std::slice::from_raw_parts(buffer.as_ptr().cast::<u8>(), len) };
        parse_l3_cache_records(slice)
    } else {
        [0u32; 64]
    };
    let mut bytes = 0u32;
    // SAFETY: as for `cpu_sets`.
    unsafe { GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut bytes, GetCurrentProcess(), 0) };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: as above.
    let ok = unsafe { GetSystemCpuSetInformation(buffer.as_mut_ptr().cast(), bytes, &mut bytes, GetCurrentProcess(), 0) };
    let mut sizes = Vec::new();
    let mut at = 0usize;
    while ok != 0 && at + size_of::<SYSTEM_CPU_SET_INFORMATION>() <= bytes as usize {
        // SAFETY: a record inside the buffer; each says its own size.
        let info = unsafe { &*(buffer.as_ptr().cast::<u8>().add(at).cast::<SYSTEM_CPU_SET_INFORMATION>()) };
        if info.Size == 0 {
            break;
        }
        // SAFETY: the record's type is CpuSet (the only one there is).
        let set = unsafe { &info.Anonymous.CpuSet };
        if set.Group == 0
            && let Some(&size) = by_processor.get(set.LogicalProcessorIndex as usize)
        {
            sizes.push((set.Id, size));
        }
        at += info.Size as usize;
    }
    sizes
}

/// Whether the cores of the largest last-level cache count as the fast ones
/// where all cores are of one efficiency class (`VICTORY_CACHE_CORES=0`: not).
/// On dual-CCD processors with stacked cache on one CCD (e.g. Ryzen X3D),
/// every core reports the same efficiency class, so L3 cache size identifies
/// the cache-backed CCD.
fn cache_cores() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CACHE_CORES").is_none_or(|v| v != "0"))
}

/// The sets of the fastest class, if there are slower ones too.
fn fast_of(sets: &[(u32, u8)]) -> Vec<u32> {
    let best = sets.iter().map(|c| c.1).max().unwrap_or(0);
    let fast: Vec<u32> = sets.iter().filter(|c| c.1 == best).map(|c| c.0).collect();
    if fast.len() == sets.len() { Vec::new() } else { fast }
}

/// The sets on the largest last-level cache (`l3`: bytes by set id), if
/// another one is smaller and the largest serves at least eight sets.
fn fast_by_cache(sets: &[(u32, u8)], l3: &[(u32, u32)]) -> Vec<u32> {
    let size = |id: u32| l3.iter().find(|s| s.0 == id).map_or(0, |s| s.1);
    let sizes: Vec<u32> = sets.iter().map(|s| size(s.0)).collect();
    let (Some(&most), Some(&least)) = (sizes.iter().max(), sizes.iter().min()) else {
        return Vec::new();
    };
    if least == 0 || least == most {
        return Vec::new();
    }
    let fast: Vec<u32> = sets.iter().filter(|s| size(s.0) == most).map(|s| s.0).collect();
    if fast.len() < 8 { Vec::new() } else { fast }
}

/// Whether list translator threads prefer the non-fast processor sets (e.g.
/// the second CCD on dual-CCD X3D CPUs or E-cores on hybrid CPUs) so they stay
/// out of the way of the submitting lane and its helpers
/// (`VICTORY_LIST_OTHER=0`: off, any processor).
///
/// Ported from `ReTerryDavis/ReVIctory` (commit `1ee967b`, GPL-3.0).
fn list_other() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIST_OTHER").is_none_or(|v| v != "0"))
}

/// The processor sets a list translator is told (empty: any).
fn list_sets(sets: &[(u32, u8)], fast: &[u32], other: bool, stage: u32) -> Vec<u32> {
    match other {
        true if !fast.is_empty() => sets.iter().map(|s| s.0).filter(|id| !fast.contains(id)).collect(),
        _ if stage >= 3 => fast.to_vec(),
        _ => Vec::new(),
    }
}

/// Places a list translator thread on its preferred processor sets
/// ([`list_other`], [`stage`]).
///
/// Ported from `ReTerryDavis/ReVIctory` (commit `1ee967b`, GPL-3.0).
pub(crate) fn translates() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadSelectedCpuSets};
    if !(list_other() || stage() >= 3) {
        return;
    }
    let (sets, fast) = all_and_fast_cpu_sets();
    let own = list_sets(sets, fast, list_other(), stage());
    let (at, count) = selected_cpu_sets_arg(&own);
    // SAFETY: current thread handle and valid system CPU set ids (or null/0).
    unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), at, count) };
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

/// Cached group-0 CPU sets and fastest CPU-set ids (by efficiency class, or
/// by largest last-level cache on dual-CCD X3D CPUs when [`cache_cores`] is
/// enabled).
fn all_and_fast_cpu_sets() -> &'static (Vec<(u32, u8)>, Vec<u32>) {
    static SETS: std::sync::OnceLock<(Vec<(u32, u8)>, Vec<u32>)> = std::sync::OnceLock::new();
    SETS.get_or_init(|| {
        let sets = cpu_sets();
        let by_class = fast_of(&sets);
        let fast = if !by_class.is_empty() || !cache_cores() {
            by_class
        } else {
            fast_by_cache(&sets, &l3_of_sets())
        };
        (sets, fast)
    })
}

/// Cached fastest CPU-set ids and total group-0 CPU-set count.
fn fast_cpu_sets() -> (&'static [u32], usize) {
    let (sets, fast) = all_and_fast_cpu_sets();
    (fast.as_slice(), sets.len())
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

    #[test]
    fn dual_ccd_cache_detection_and_list_other_placement() {
        // Dual-CCD X3D layout: 16 logical processors on 96 MiB L3 (CCD0), 16 on 32 MiB L3 (CCD1),
        // all reporting the same efficiency class.
        let sets: Vec<(u32, u8)> = (0..32).map(|i| (256 + i, 0)).collect();
        let l3: Vec<(u32, u32)> = (0..32)
            .map(|i| (256 + i, if i < 16 { 96 << 20 } else { 32 << 20 }))
            .collect();
        assert!(fast_of(&sets).is_empty());
        let fast = fast_by_cache(&sets, &l3);
        let expected_fast: Vec<u32> = (256..272).collect();
        let expected_other: Vec<u32> = (272..288).collect();
        assert_eq!(fast, expected_fast);

        // With `list_other` enabled, list translators land on the non-fast CCD.
        assert_eq!(list_sets(&sets, &fast, true, 2), expected_other);
        // With `list_other` disabled, stage < 3 leaves them unconstrained, stage >= 3 puts them on fast.
        assert!(list_sets(&sets, &fast, false, 2).is_empty());
        assert_eq!(list_sets(&sets, &fast, false, 3), expected_fast);
        // Uniform-cache single-CCD CPUs return empty for both `fast_by_cache` and `list_sets`.
        let uniform_l3: Vec<(u32, u32)> = (0..16).map(|i| (256 + i, 96 << 20)).collect();
        assert!(fast_by_cache(&sets[..16], &uniform_l3).is_empty());
        assert!(list_sets(&sets[..16], &[], true, 2).is_empty());
    }

    #[test]
    fn parse_l3_cache_records_reads_final_56_byte_record() {
        use std::mem::offset_of;
        use windows_sys::Win32::System::SystemInformation::{
            CACHE_RELATIONSHIP, CACHE_RELATIONSHIP_0, GROUP_AFFINITY, RelationCache,
            SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
        };

        const HEADER_SIZE: usize = offset_of!(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Anonymous);
        const RECORD_SIZE: usize = HEADER_SIZE + size_of::<CACHE_RELATIONSHIP>();
        assert_eq!(HEADER_SIZE, 8);
        assert_eq!(RECORD_SIZE, 56);
        assert!(size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>() > RECORD_SIZE);

        let push_cache_record = |buf: &mut Vec<u8>, level: u8, cache_size: u32, group: u16, mask: usize| {
            let start = buf.len();
            buf.resize(start + RECORD_SIZE, 0);
            buf[start..start + 4].copy_from_slice(&RelationCache.to_ne_bytes());
            buf[start + 4..start + 8].copy_from_slice(&(RECORD_SIZE as u32).to_ne_bytes());
            let cache = CACHE_RELATIONSHIP {
                Level: level,
                Associativity: 0,
                LineSize: 64,
                CacheSize: cache_size,
                Type: 0,
                Reserved: [0; 18],
                GroupCount: 1,
                Anonymous: CACHE_RELATIONSHIP_0 {
                    GroupMask: GROUP_AFFINITY {
                        Mask: mask,
                        Group: group,
                        Reserved: [0; 3],
                    },
                },
            };
            // SAFETY: `CACHE_RELATIONSHIP` is plain data written into the freshly resized 56-byte record.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (&raw const cache).cast::<u8>(),
                    buf.as_mut_ptr().add(start + HEADER_SIZE),
                    size_of::<CACHE_RELATIONSHIP>(),
                );
            }
        };

        let mut buf = Vec::new();
        // L1/L2 records ahead of L3 records.
        push_cache_record(&mut buf, 1, 32 << 10, 0, 0x00ff);
        push_cache_record(&mut buf, 3, 32 << 20, 0, 0xff00);
        // Non-group-0 record must be ignored.
        push_cache_record(&mut buf, 3, 128 << 20, 1, 0x00ff);
        // Final 56-byte entry is the 96 MiB L3 cache for logical processors 0..8.
        push_cache_record(&mut buf, 3, 96 << 20, 0, 0x00ff);

        let by_proc = parse_l3_cache_records(&buf);
        for p in 0..8 {
            assert_eq!(by_proc[p], 96 << 20, "final 56-byte L3 record must not be skipped for proc {p}");
        }
        for p in 8..16 {
            assert_eq!(by_proc[p], 32 << 20, "second CCD L3 size for proc {p}");
        }
        for p in 16..64 {
            assert_eq!(by_proc[p], 0, "unlisted proc {p}");
        }

        // Truncated trailing header or zero-sized record must terminate cleanly.
        let mut malformed = buf.clone();
        malformed.extend_from_slice(&[0u8; 4]);
        assert_eq!(parse_l3_cache_records(&malformed), by_proc);
    }
}
