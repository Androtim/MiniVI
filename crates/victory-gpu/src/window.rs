//! Address reservations and window fencing in the title's 37-bit address
//! window `[4 GiB, 2^37)` (`TITLE`).
//!
//! Ported from `SandBar-developer/VIctory-SandBar` (`0fd6d57`, GPL-3.0).
//!
//! NVIDIA's CUDA driver (initialized by NGX/Streamline when DLSS starts)
//! reserves large fixed ranges (`36 GiB` and `16 GiB`) in `[4 GiB, 2^37)`
//! unless that window is temporarily fenced while CUDA initializes (`cuInit(0)`).
//! Holding every free granule-aligned run in `[4 GiB, 2^37)` for those few
//! milliseconds forces CUDA's address reservations above `2^37`, keeping
//! `[4 GiB, 2^37)` open for the title's heaps and shader-reachable uploads.
#![cfg(windows)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

use windows_sys::Win32::System::Memory::{
    MEM_FREE, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualAlloc,
    VirtualFree, VirtualQuery,
};
use windows_sys::Win32::System::Threading::GetCurrentThreadId;

/// The title's low shader-reachable window: from 4 GiB (below is kept for
/// 32-bit allocations) to `2^37 - 1`.
pub const TITLE: (usize, usize) = (1 << 32, (1 << 37) - 1);

/// Windows' allocation granularity (`64 KiB`), the alignment of any
/// `VirtualAlloc` reservation.
const GRANULARITY: usize = 64 << 10;

/// Held for writing while a [`Fence`] stands; concurrent window allocators wait
/// for it via [`allocating`].
static FENCE: RwLock<()> = RwLock::new(());

/// Win32 thread ID holding [`FENCE`] (`0`: none), avoiding same-thread deadlock.
static FENCED_BY: AtomicU32 = AtomicU32::new(0);

fn current_thread() -> u32 {
    // SAFETY: plain Win32 query returning the caller thread ID.
    unsafe { GetCurrentThreadId() }
}

/// Guards concurrent `[4 GiB, 2^37)` allocations while [`fence_title`] holds
/// the window; returns `None` when called on the thread holding the fence.
pub fn allocating() -> Option<RwLockReadGuard<'static, ()>> {
    (FENCED_BY.load(Relaxed) != current_thread())
        .then(|| FENCE.read().unwrap_or_else(|e| e.into_inner()))
}

/// Regions of this process's virtual address space from `from` through
/// `highest` as `(base, len, is_free)` in ascending address order.
pub fn regions(from: usize, highest: usize) -> impl Iterator<Item = (usize, usize, bool)> {
    let mut at = from;
    std::iter::from_fn(move || {
        if at > highest {
            return None;
        }
        // SAFETY: plain POD struct filled by `VirtualQuery`.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: valid out-buffer of exact struct size.
        let n = unsafe {
            VirtualQuery(
                at as *const c_void,
                &mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        let start = info.BaseAddress as usize;
        let next = start.saturating_add(info.RegionSize);
        if n == 0 || info.RegionSize == 0 || next <= at {
            return None;
        }
        at = next;
        Some((start, info.RegionSize, info.State == MEM_FREE))
    })
}

/// Extracts granule-aligned free spans `(at, len)` clipped to `[lowest, highest]`.
fn free_runs(
    regions: impl IntoIterator<Item = (usize, usize, bool)>,
    lowest: usize,
    highest: usize,
) -> Vec<(usize, usize)> {
    let limit = highest.saturating_add(1);
    regions
        .into_iter()
        .filter(|&(_, _, free)| free)
        .filter_map(|(start, len, _)| {
            let at = start
                .max(lowest)
                .checked_add(GRANULARITY - 1)?
                & !(GRANULARITY - 1);
            let end = start.saturating_add(len).min(limit) & !(GRANULARITY - 1);
            (end > at).then_some((at, end - at))
        })
        .collect()
}

/// Bytes currently free in [`TITLE`].
pub fn title_free() -> usize {
    let (lowest, highest) = TITLE;
    regions(lowest, highest)
        .filter(|r| r.2)
        .map(|(start, len, _)| {
            start
                .saturating_add(len)
                .min(highest.saturating_add(1))
                .saturating_sub(start.max(lowest))
        })
        .sum()
}

/// Every free run of [`TITLE`] temporarily reserved (`MEM_RESERVE`, zero
/// physical commit) so external libraries initializing CUDA/NGX reserve their
/// address space above `2^37` instead of inside the title's window.
/// Released automatically on drop.
///
/// `VICTORY_FENCE_DLSS_START=0`: disabled.
pub struct Fence {
    pieces: Vec<usize>,
    _held: RwLockWriteGuard<'static, ()>,
}

/// Fences [`TITLE`] unless disabled by `VICTORY_FENCE_DLSS_START=0`.
pub fn fence_title() -> Option<Fence> {
    if !crate::toggled!("VICTORY_FENCE_DLSS_START") {
        return None;
    }
    Some(fence_title_unconditional())
}

fn fence_title_unconditional() -> Fence {
    let held = FENCE.write().unwrap_or_else(|e| e.into_inner());
    FENCED_BY.store(current_thread(), Relaxed);
    let (lowest, highest) = TITLE;
    let free = free_runs(regions(lowest, highest), lowest, highest);
    let mut pieces = Vec::with_capacity(free.len());
    let mut bytes = 0usize;
    for (at, len) in free {
        // SAFETY: address-space reservation only at an exact free span just
        // returned by `VirtualQuery`; Windows rejects it if raced.
        let got =
            unsafe { VirtualAlloc(at as *const c_void, len, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        if got == at {
            pieces.push(at);
            bytes += len;
        }
    }
    tracing::info!(
        pieces = pieces.len(),
        mb = bytes >> 20,
        "the title's window held, so that CUDA reserves its own room above it (VICTORY_FENCE_DLSS_START=0: not)"
    );
    Fence {
        pieces,
        _held: held,
    }
}

impl Drop for Fence {
    fn drop(&mut self) {
        for &at in &self.pieces {
            // SAFETY: our own reservation from `fence_title`, nothing committed.
            unsafe { VirtualFree(at as *mut c_void, 0, MEM_RELEASE) };
        }
        FENCED_BY.store(0, Relaxed);
        tracing::info!(free_mb = title_free() >> 20, "the title's window given back");
    }
}

/// Serializes tests that reserve or measure the process-global [`TITLE`] window.
#[cfg(test)]
pub(crate) fn test_turn() -> std::sync::MutexGuard<'static, ()> {
    static TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());
    TURN.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_runs_clip_and_align_to_64k_granularity() {
        const G: usize = GRANULARITY;
        let (low, high) = TITLE;
        let spans = [
            (low, 10 * G, false),
            (low + 10 * G + 4096, 5 * G, true),
            (low + 15 * G + 4096, 3 * G - 4096, false),
            (high + 1 - 4 * G, 8 * G, true),
        ];
        assert_eq!(
            free_runs(spans, low, high),
            [
                (low + 11 * G, 4 * G),
                (high + 1 - 4 * G, 4 * G),
            ]
        );
    }

    #[test]
    fn fence_reserves_title_window_and_releases_it_on_drop() {
        let _turn = test_turn();
        let before = title_free();
        assert!(before > 0, "expected free space in [4 GiB, 2^37)");
        let fence = fence_title_unconditional();
        assert!(!fence.pieces.is_empty());
        assert!(allocating().is_none(), "same-thread allocating() must bypass fence");
        let during = title_free();
        // Allow small concurrent allocations from other test threads, while verifying
        // virtually the entire [4 GiB, 2^37) window is held during the fence.
        assert!(
            during < before / 50,
            "expected window fenced during hold: during={during} before={before}"
        );
        drop(fence);
        assert!(allocating().is_some(), "allocating() must succeed after fence drop");
        let after = title_free();
        assert!(
            after >= before.saturating_sub(64 << 20),
            "expected window restored on drop: after={after} before={before}"
        );
    }
}
