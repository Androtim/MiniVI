//! Cold title-private pages handed back to Windows while the PC is short of
//! physical memory (`VICTORY_TRIM_BELOW_MB`).
//!
//! Most of what the process holds in RAM is title-private memory touched once
//! while streaming or loading the world and rarely touched again. On 16 GiB
//! systems Windows only trims under extreme pressure, causing multi-second
//! paging freezes mid-frame.
//!
//! Only the title's own committed private memory is trimmed ([`scan`]):
//! allocations registered via [`title_allocated`] (`crate::watch::title_memory_allocated`),
//! minus every region opened as a host D3D12 heap ([`opened_whole`], [`opened_part`]
//! from `crate::inplace::open`) and minus write-combined title ranges
//! (`crate::shadow::write_combined_ranges`). Runtime heaps, thread stacks,
//! mapped sections, images, guard pages, write-combined memory, and GPU-shared
//! driver allocations are never touched by gentle trimming.
//!
//! Each `16 MiB` `VirtualUnlock` chunk is re-verified immediately before unlock
//! under `OPEN_LOCK.read()` (mutually exclusive with `inplace::open`'s write
//! guard and synchronized via `STATE_GEN` + a fresh `VirtualQuery`), eliminating
//! any TOCTOU window with newly opened in-place heaps or freed/reused VA space.
//!
//! - **`VICTORY_TRIM_BELOW_MB=<MB>`:** trigger threshold of available physical
//!   RAM in MiB (`0` disables explicitly). When unset, defaults to **`1536`**
//!   MiB on hosts with `<= 20 GiB` total physical RAM (e.g. 16 GiB PCs) and
//!   **`0`** (disabled) on hosts with `> 20 GiB` RAM.
//! - **`VICTORY_TRIM_GENTLE=0`:** opt into a single `K32EmptyWorkingSet` call
//!   instead of paced `16 MiB` `VirtualUnlock` passes (default `1` / gentle).
//!
//! Adapted from `LinkoArts/VIctory` commits `7839a18` and `2fa2113` (GPL-3.0;
//! originally derived from `tshadofr/Leila` patches 0012 and 0055).

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, RwLock, RwLockWriteGuard};
use std::time::{Duration, Instant};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_IMAGE, MEM_MAPPED, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS,
    PAGE_WRITECOMBINE, VirtualQuery, VirtualUnlock,
};

const LOOK_EVERY: Duration = Duration::from_secs(2);
const TRIM_EVERY_S: u64 = 30;
const GROWTH_MB: u64 = 2048;
const SETTLE: Duration = Duration::from_secs(5);
const PIECE: usize = 16 << 20;
const PAUSE_BYTES: usize = 64 << 20;
const PAUSE_CALLS: u64 = 256;
const AUTO_RAM_CEILING_BYTES: u64 = 20 << 30;
const AUTO_BELOW_MB: u64 = 1536;

/// `VICTORY_TRIM_BELOW_MB` in bytes; `0` means disabled.
fn below() -> u64 {
    static BELOW: OnceLock<u64> = OnceLock::new();
    *BELOW.get_or_init(|| {
        let total_phys = crate::residency::memory_status().map(|s| s.ullTotalPhys);
        below_from(std::env::var("VICTORY_TRIM_BELOW_MB").ok().as_deref(), total_phys)
    })
}

fn below_from(value: Option<&str>, total_phys_bytes: Option<u64>) -> u64 {
    match value {
        Some(v) => v
            .trim()
            .parse::<u64>()
            .ok()
            .map_or(0, |mb| mb.saturating_mul(1 << 20)),
        None => match total_phys_bytes {
            Some(total) if total <= AUTO_RAM_CEILING_BYTES => AUTO_BELOW_MB << 20,
            _ => 0,
        },
    }
}

fn on() -> bool {
    below() != 0
}

/// Allocation bases of the title's private memory.
static TITLE: Mutex<BTreeSet<usize>> = Mutex::new(BTreeSet::new());

/// Process memory opened as a host D3D12 heap: whole allocations by
/// `AllocationBase`, and partial sub-ranges `[start, end)`.
/// Entries are intentionally retained conservatively because a host heap can
/// outlive the title's free until in-flight GPU work completes.
static OPENED: Mutex<(BTreeSet<usize>, Vec<(usize, usize)>)> = Mutex::new((BTreeSet::new(), Vec::new()));

/// Monotonic generation bumped whenever `TITLE` loses an entry, `OPENED` grows,
/// or a write-combined range is added so an in-progress trim refreshes its
/// exclusion snapshot before unlocking any further chunk.
static STATE_GEN: AtomicU64 = AtomicU64::new(0);

/// Serializes D3D12 in-place heap opening (`write`) against individual
/// `VirtualUnlock` chunk calls (`read`) so a newly opened in-place heap can
/// never race with an in-flight unlock on the same region.
///
/// Lock ordering: `OPEN_LOCK` is always acquired *before* leaf locks
/// (`TITLE`, `OPENED`, `shadow::WRITE_COMBINED`), which are never nested.
static OPEN_LOCK: RwLock<()> = RwLock::new(());

fn bump_gen() {
    STATE_GEN.fetch_add(1, Ordering::Release);
}

/// Holds the write side of `OPEN_LOCK` while `inplace::open` records a host
/// heap and opens it via `OpenExistingHeapFromAddress*`. Returns `None` when
/// trimming is disabled so there is zero overhead on the default 32+ GiB path.
pub(crate) fn open_heap_guard() -> Option<RwLockWriteGuard<'static, ()>> {
    on().then(|| OPEN_LOCK.write().unwrap_or_else(|e| e.into_inner()))
}

fn allocation_base(at: usize) -> Option<usize> {
    // SAFETY: plain data filled in by VirtualQuery.
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: valid output pointer of the given byte size.
    (unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } != 0).then_some(m.AllocationBase as usize)
}

pub(crate) fn title_allocated(at: usize) {
    if on()
        && let Some(base) = allocation_base(at)
    {
        TITLE.lock().unwrap_or_else(|e| e.into_inner()).insert(base);
    }
}

/// The title frees or decommits `[at, at + len)`:
/// - `len == 0` (`MEM_RELEASE` of the allocation at `at`): removes `at` from
///   `TITLE` so any later OS/driver reuse of that address is never trimmed.
/// - `len > 0` (`MEM_DECOMMIT` of a sub-range): keeps the reservation's
///   `AllocationBase` in `TITLE` (`VirtualQuery` skips uncommitted pages via
///   `m.State == MEM_COMMIT`) while bumping `STATE_GEN` so any active trim
///   re-queries before unlocking.
pub(crate) fn title_freed(at: usize, len: usize) {
    if !on() {
        return;
    }
    if len == 0 {
        TITLE.lock().unwrap_or_else(|e| e.into_inner()).remove(&at);
    }
    bump_gen();
}

pub(crate) fn write_combined_changed() {
    if on() {
        bump_gen();
    }
}

pub(crate) fn opened_whole(at: usize) {
    if on() {
        let base = allocation_base(at).unwrap_or(at);
        OPENED.lock().unwrap_or_else(|e| e.into_inner()).0.insert(base);
        bump_gen();
    }
}

pub(crate) fn opened_part(at: usize, len: usize) {
    if on() && len > 0 {
        let range = (at, at.saturating_add(len));
        let mut opened = OPENED.lock().unwrap_or_else(|e| e.into_inner());
        if !opened.1.contains(&range) {
            opened.1.push(range);
        }
        drop(opened);
        bump_gen();
    }
}

/// Starts the background trimming thread once if trimming is enabled.
pub(crate) fn start() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    if !on() {
        return;
    }
    STARTED.call_once(|| {
        if let Err(e) = std::thread::Builder::new()
            .name("victory-trim".into())
            .stack_size(64 << 10)
            .spawn(run)
        {
            tracing::warn!("working-set trim thread not started: {e}");
        }
    });
}

/// Whether a trim is due: available physical memory is below threshold, at
/// least `TRIM_EVERY_S` elapsed since the last trim, and the working set grew
/// by at least `GROWTH_MB` since the last trim settled.
fn due(available: u64, below: u64, since_last_s: Option<u64>, set_mb: u64, kept_mb: u64) -> bool {
    available < below && since_last_s.is_none_or(|s| s >= TRIM_EVERY_S) && set_mb >= kept_mb.saturating_add(GROWTH_MB)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    /// Title-owned private memory eligible for trimming (less subtracted parts).
    Title,
    /// Title allocation opened as a host D3D12 heap.
    InPlace,
    /// Title memory that is write-combined, guarded, or inaccessible.
    TitleKept,
    /// Non-title private memory (runtime heaps, stacks, driver allocations).
    Other,
    Mapped,
    Image,
}

const CLASSES: usize = 6;
const CLASS_NAMES: [&str; CLASSES] = ["title", "in_place", "title_kept", "other_private", "mapped", "image"];

fn classify(kind: u32, protect: u32, title: bool, opened_whole: bool) -> Class {
    match kind {
        MEM_IMAGE => Class::Image,
        MEM_MAPPED => Class::Mapped,
        MEM_PRIVATE if title && opened_whole => Class::InPlace,
        MEM_PRIVATE
            if title && (protect & (PAGE_WRITECOMBINE | PAGE_GUARD) != 0 || protect & 0xff <= PAGE_NOACCESS) =>
        {
            Class::TitleKept
        }
        MEM_PRIVATE if title => Class::Title,
        _ => Class::Other,
    }
}

/// Subtracts `out` (sorted or unsorted `[a, b)` intervals) from `[start, end)`.
/// Returns `(remaining_pieces, total_bytes_removed)`.
fn subtract(start: usize, end: usize, out: &[(usize, usize)]) -> (Vec<(usize, usize)>, usize) {
    let mut cuts: Vec<(usize, usize)> = out
        .iter()
        .map(|&(a, b)| (a.max(start), b.min(end)))
        .filter(|&(a, b)| a < b)
        .collect();
    cuts.sort_unstable();
    let (mut pieces, mut taken, mut at) = (Vec::new(), 0usize, start);
    for (a, b) in cuts {
        if a > at {
            pieces.push((at, a));
        }
        if b > at {
            taken += b - a.max(at);
            at = b;
        }
    }
    if at < end {
        pieces.push((at, end));
    }
    (pieces, taken)
}

struct Snapshot {
    epoch: u64,
    title: BTreeSet<usize>,
    whole: BTreeSet<usize>,
    in_place_len: usize,
    out: Vec<(usize, usize)>,
}

fn snapshot() -> Snapshot {
    let epoch = STATE_GEN.load(Ordering::Acquire);
    let title = TITLE.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let (whole, mut out) = {
        let opened = OPENED.lock().unwrap_or_else(|e| e.into_inner());
        (opened.0.clone(), opened.1.clone())
    };
    let in_place_len = out.len();
    out.extend(
        crate::shadow::write_combined_ranges()
            .into_iter()
            .map(|(a, b)| (a as usize, b as usize)),
    );
    Snapshot {
        epoch,
        title,
        whole,
        in_place_len,
        out,
    }
}

fn intersects_any(start: usize, end: usize, ranges: &[(usize, usize)]) -> bool {
    ranges.iter().any(|&(a, b)| a < end && b > start)
}

/// Walks committed address-space regions and returns trimmable title-private
/// pieces, the snapshot used, and committed byte totals left untouched per [`Class`].
fn scan() -> (Vec<(usize, usize)>, Snapshot, [u64; CLASSES]) {
    let snap = snapshot();
    let (mut pieces, mut skipped) = (Vec::new(), [0u64; CLASSES]);
    let mut at = 0usize;
    loop {
        // SAFETY: plain data filled in by VirtualQuery.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: valid output pointer of the given byte size.
        if unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } == 0 {
            break;
        }
        let (base, len, allocation) = (m.BaseAddress as usize, m.RegionSize, m.AllocationBase as usize);
        let Some(end) = base.checked_add(len) else {
            break;
        };
        if m.State == MEM_COMMIT {
            let class = classify(
                m.Type,
                m.Protect,
                snap.title.contains(&allocation),
                snap.whole.contains(&allocation),
            );
            if class == Class::Title {
                let (left, in_place_taken) = subtract(base, end, &snap.out[..snap.in_place_len]);
                skipped[Class::InPlace as usize] += in_place_taken as u64;
                for (a, b) in left {
                    let (kept, wc_taken) = subtract(a, b, &snap.out[snap.in_place_len..]);
                    skipped[Class::TitleKept as usize] += wc_taken as u64;
                    pieces.extend(kept);
                }
            } else {
                skipped[class as usize] += len as u64;
            }
        }
        if end > at {
            at = end;
        } else {
            break;
        }
    }
    (pieces, snap, skipped)
}

/// Removes `pieces` from the process working set in paced `16 MiB` chunks,
/// re-verifying every chunk under `OPEN_LOCK.read()` against live OS PTEs and
/// current `TITLE` / `OPENED` / `WRITE_COMBINED` sets immediately prior to
/// `VirtualUnlock`.
fn trim_gently(pieces: &[(usize, usize)], mut snap: Snapshot) -> u64 {
    let (mut calls, mut since_bytes, mut since_calls) = (0u64, 0usize, 0u64);
    for &(start, end) in pieces {
        let mut from = start;
        while from < end {
            let mut n = PIECE.min(end - from);
            let unlocked = {
                let _read_guard = OPEN_LOCK.read().unwrap_or_else(|e| e.into_inner());
                if STATE_GEN.load(Ordering::Acquire) != snap.epoch {
                    snap = snapshot();
                }
                // SAFETY: plain data filled in by VirtualQuery.
                let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
                // SAFETY: valid output pointer of the given byte size.
                if unsafe { VirtualQuery(from as *const _, &mut m, size_of_val(&m)) } != 0 {
                    let base = m.BaseAddress as usize;
                    let region_end = base.saturating_add(m.RegionSize);
                    let allocation = m.AllocationBase as usize;
                    let class = classify(
                        m.Type,
                        m.Protect,
                        snap.title.contains(&allocation),
                        snap.whole.contains(&allocation),
                    );
                    if m.State == MEM_COMMIT && class == Class::Title && region_end > from {
                        n = n.min(region_end - from);
                        let chunk_end = from.saturating_add(n);
                        if !intersects_any(from, chunk_end, &snap.out) {
                            // SAFETY: verified committed, title-owned, non-WC, non-in-place
                            // private memory under OPEN_LOCK.read(). VirtualUnlock returns
                            // FALSE (ERROR_NOT_LOCKED) and removes the pages from the working set.
                            unsafe { VirtualUnlock(from as *const _, n) };
                            true
                        } else {
                            // Sub-range became excluded; split around updated exclusions.
                            let (sub_pieces, _) = subtract(from, chunk_end, &snap.out);
                            for (sa, sb) in sub_pieces {
                                unsafe { VirtualUnlock(sa as *const _, sb - sa) };
                                calls += 1;
                                since_calls += 1;
                                since_bytes += sb - sa;
                            }
                            false
                        }
                    } else {
                        false
                    }
                } else {
                    false
                }
            };
            if unlocked {
                calls += 1;
                since_calls += 1;
                since_bytes += n;
            }
            from = from.saturating_add(n);
            if since_bytes >= PAUSE_BYTES || since_calls >= PAUSE_CALLS {
                std::thread::sleep(Duration::from_millis(2));
                (since_bytes, since_calls) = (0, 0);
            }
        }
    }
    calls
}

fn empty_working_set() -> bool {
    use windows_sys::Win32::System::ProcessStatus::K32EmptyWorkingSet;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: current process pseudo-handle.
    unsafe { K32EmptyWorkingSet(GetCurrentProcess()) != 0 }
}

fn run() {
    let below = below();
    let gently = crate::toggled!("VICTORY_TRIM_GENTLE");
    let mut last: Option<Instant> = None;
    let (mut kept_mb, mut trims) = (0u64, 0u64);
    loop {
        std::thread::sleep(LOOK_EVERY);
        let Some(status) = crate::residency::memory_status() else {
            continue;
        };
        let set_mb = crate::inplace::working_set_mb();
        if !due(
            status.ullAvailPhys,
            below,
            last.map(|t| t.elapsed().as_secs()),
            set_mb,
            kept_mb,
        ) {
            continue;
        }
        let since_last_s = last.map(|t| t.elapsed().as_secs());
        let started = Instant::now();
        let (ok, calls, asked, skipped) = if gently {
            let (pieces, snap, skipped) = scan();
            let asked: usize = pieces.iter().map(|&(a, b)| b - a).sum();
            (true, trim_gently(&pieces, snap), asked as u64, skipped)
        } else {
            (empty_working_set(), 1, 0, [0; CLASSES])
        };
        let ms = started.elapsed().as_millis() as u64;
        let trimmed_mb = set_mb.saturating_sub(crate::inplace::working_set_mb());
        last = Some(Instant::now());
        trims += 1;
        std::thread::sleep(SETTLE);
        kept_mb = crate::inplace::working_set_mb();
        let after = crate::residency::physical_free();
        let left_alone = CLASS_NAMES
            .iter()
            .zip(skipped)
            .skip(1)
            .map(|(name, bytes)| format!("{name} {} MB", bytes >> 20))
            .collect::<Vec<_>>()
            .join(", ");
        tracing::info!(
            trims,
            since_last_s = since_last_s.unwrap_or(0),
            gently,
            ok,
            ms,
            calls,
            title_committed_mb = asked >> 20,
            trimmed_mb,
            working_set_before_mb = set_mb,
            working_set_5s_after_mb = kept_mb,
            free_before_mb = status.ullAvailPhys >> 20,
            free_5s_after_mb = after >> 20,
            below_mb = below >> 20,
            "working set trimmed: host physical memory low (VICTORY_TRIM_BELOW_MB); left alone, committed: {left_alone}"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threshold_parses_explicit_and_auto_defaults() {
        assert_eq!(below_from(Some("0"), Some(16 << 30)), 0);
        assert_eq!(below_from(Some("lots"), Some(16 << 30)), 0);
        assert_eq!(below_from(Some(" 2048 "), Some(32 << 30)), 2048 << 20);
        assert_eq!(below_from(None, Some(16 << 30)), 1536 << 20);
        assert_eq!(below_from(None, Some(20 << 30)), 1536 << 20);
        assert_eq!(below_from(None, Some(32 << 30)), 0);
        assert_eq!(below_from(None, None), 0);
    }

    #[test]
    fn trim_waits_for_shortage_interval_and_growth() {
        let below = 1536 << 20;
        assert!(due(350 << 20, below, None, 18_000, 0));
        assert!(!due(2048 << 20, below, None, 18_000, 0));
        assert!(!due(350 << 20, 0, None, 18_000, 0));
        assert!(!due(350 << 20, below, Some(29), 18_000, 0));
        assert!(due(350 << 20, below, Some(30), 18_000, 0));
        assert!(!due(350 << 20, below, Some(60), 18_000, 16_000));
        assert!(due(350 << 20, below, Some(60), 18_048, 16_000));
        assert!(!due(350 << 20, below, Some(60), 100, u64::MAX - 10));
    }

    #[test]
    fn only_title_plain_private_memory_is_trimmed() {
        use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, PAGE_READWRITE};
        assert_eq!(classify(MEM_PRIVATE, PAGE_READWRITE, true, false), Class::Title);
        assert_eq!(classify(MEM_PRIVATE, PAGE_READWRITE, true, true), Class::InPlace);
        assert_eq!(classify(MEM_PRIVATE, PAGE_READWRITE, false, false), Class::Other);
        assert_eq!(classify(MEM_MAPPED, PAGE_READWRITE, true, false), Class::Mapped);
        assert_eq!(classify(MEM_IMAGE, PAGE_EXECUTE_READ, true, false), Class::Image);
        assert_eq!(
            classify(MEM_PRIVATE, PAGE_READWRITE | PAGE_WRITECOMBINE, true, false),
            Class::TitleKept
        );
        assert_eq!(
            classify(MEM_PRIVATE, PAGE_READWRITE | PAGE_GUARD, true, false),
            Class::TitleKept
        );
        assert_eq!(classify(MEM_PRIVATE, PAGE_NOACCESS, true, false), Class::TitleKept);
    }

    #[test]
    fn opened_and_wc_parts_are_cut_out_of_region() {
        assert_eq!(subtract(0, 100, &[]), (vec![(0, 100)], 0));
        assert_eq!(subtract(0, 100, &[(40, 60)]), (vec![(0, 40), (60, 100)], 20));
        assert_eq!(
            subtract(0, 100, &[(50, 70), (90, 90), (60, 80)]),
            (vec![(0, 50), (80, 100)], 30)
        );
        assert_eq!(subtract(10, 20, &[(0, 10), (20, 30)]), (vec![(10, 20)], 0));
        assert_eq!(subtract(10, 20, &[(0, 30)]), (vec![], 10));
        assert!(intersects_any(20, 40, &[(0, 10), (35, 50)]));
        assert!(!intersects_any(20, 40, &[(0, 20), (40, 60)]));
    }
}
