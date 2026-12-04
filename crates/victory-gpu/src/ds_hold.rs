//! Coordinates texture descriptor uploads with in-flight streaming decompression
//! writes (`VICTORY_DS_HOLD=0` disables the hold and uploads immediately).
//!
//! While a storage request is actively writing into title memory, holding an
//! overlapping descriptor slot back for one frame at a time (bounded per write
//! generation and per request age) avoids uploading partially initialized bytes
//! that would trigger redundant re-uploads or transient garbage texels.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// Maximum consecutive holds permitted for a single slot write generation.
pub(crate) const DS_HOLD_MOST: u8 = 16;

/// Maximum age in milliseconds for which an in-flight write may hold slots.
pub(crate) const DS_PENDING_MS: u64 = 1000;

struct Pending {
    id: u64,
    start: u64,
    end: u64,
    since: u64,
}

static EPOCH: OnceLock<Instant> = OnceLock::new();
static PENDING: Mutex<Vec<Pending>> = Mutex::new(Vec::new());
static PENDING_N: AtomicUsize = AtomicUsize::new(0);
static NEXT_ID: AtomicU64 = AtomicU64::new(1);
static HOLDS: Mutex<Option<HashMap<u32, (u64, u8)>>> = Mutex::new(None);
/// Monotonic counter incremented on every [`register`] call so texture upload
/// refreshes can detect a streaming write that started and finished during a
/// read without taking a lock on the common path.
/// Ported from `ReTerryDavis/ReVIctory` (`cac3d3c`, GPL-3.0).
static WRITE_SEQ: AtomicU64 = AtomicU64::new(0);
/// Ring buffer of recent `(start, end, seq)` spans registered by [`register`].
static RECENT_WRITES: Mutex<([(u64, u64, u64); 64], usize)> = Mutex::new(([(0, 0, 0); 64], 0));
/// Count of texture refreshes deferred due to an overlapping streaming write.
pub(crate) static RACES_DEFERRED: AtomicU64 = AtomicU64::new(0);

fn now_ms() -> u64 {
    EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// Whether in-flight write holding is enabled (default on; `VICTORY_DS_HOLD=0` turns it off).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DS_HOLD").is_none_or(|v| v != "0"))
}

/// Whether texture upload refreshes defer when a streaming write overlaps
/// their memory before or during the read (`VICTORY_COMING_WAITS`; on by
/// default, `0` disables). Also requires [`enabled`].
/// Ported from `ReTerryDavis/ReVIctory` (`cac3d3c`, GPL-3.0).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn coming_waits() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    enabled() && *ON.get_or_init(|| std::env::var_os("VICTORY_COMING_WAITS").is_none_or(|v| v != "0"))
}

/// RAII registration of an in-flight streaming write across one or more title ranges.
pub struct PendingWrite {
    id: u64,
}

impl Drop for PendingWrite {
    fn drop(&mut self) {
        let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        pending.retain(|p| p.id != self.id);
        PENDING_N.store(pending.len(), Ordering::Release);
    }
}

/// Registers active destination `(address, len)` ranges until the returned guard drops.
pub fn register(ranges: &[(usize, usize)]) -> Option<PendingWrite> {
    if !enabled() {
        return None;
    }
    register_at(ranges, now_ms())
}

fn register_at(ranges: &[(usize, usize)], since: u64) -> Option<PendingWrite> {
    if ranges.iter().all(|&(_, len)| len == 0) {
        return None;
    }
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    {
        let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        for &(start, len) in ranges {
            if len == 0 {
                continue;
            }
            let start = start as u64;
            let end = start.saturating_add(len as u64);
            pending.push(Pending {
                id,
                start,
                end,
                since,
            });
        }
        PENDING_N.store(pending.len(), Ordering::Release);
    }
    {
        let mut recent = RECENT_WRITES.lock().unwrap_or_else(|e| e.into_inner());
        let base = WRITE_SEQ.load(Ordering::Relaxed);
        let mut written = 0u64;
        for &(start, len) in ranges {
            if len == 0 {
                continue;
            }
            let start = start as u64;
            let end = start.saturating_add(len as u64);
            let slot = recent.1;
            let seq = base + 1 + written;
            recent.0[slot] = (start, end, seq);
            recent.1 = (slot + 1) & 63;
            written += 1;
        }
        if written != 0 {
            WRITE_SEQ.store(base + written, Ordering::Release);
        }
    }
    Some(PendingWrite { id })
}

/// Snapshot of [`WRITE_SEQ`] taken before reading title memory for a texture upload.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn write_seq() -> u64 {
    WRITE_SEQ.load(Ordering::Acquire)
}

/// Whether a non-stale streaming write currently overlaps `[start, end)`.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn active(start: usize, end: usize) -> bool {
    active_at(start as u64, end as u64, now_ms())
}

fn active_at(start: u64, end: u64, now: u64) -> bool {
    if start >= end || PENDING_N.load(Ordering::Acquire) == 0 {
        return false;
    }
    let pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    pending
        .iter()
        .any(|p| now.saturating_sub(p.since) <= DS_PENDING_MS && p.start < end && start < p.end)
}

/// Whether a streaming write currently overlaps `[start, end)` or began
/// overlapping `[start, end)` after `before` ([`write_seq`]).
/// Ported from `ReTerryDavis/ReVIctory` (`cac3d3c`, GPL-3.0).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn active_or_raced_since(start: usize, end: usize, before: u64) -> bool {
    active_or_raced_since_at(start as u64, end as u64, before, now_ms())
}

fn active_or_raced_since_at(start: u64, end: u64, before: u64, now: u64) -> bool {
    if start >= end {
        return false;
    }
    if active_at(start, end, now) {
        return true;
    }
    let current = WRITE_SEQ.load(Ordering::Acquire);
    if current == before {
        return false;
    }
    if current.saturating_sub(before) > 64 {
        return true;
    }
    let recent = RECENT_WRITES.lock().unwrap_or_else(|e| e.into_inner());
    if WRITE_SEQ.load(Ordering::Relaxed).saturating_sub(before) > 64 {
        return true;
    }
    recent.0.iter().any(|&(s, e, seq)| seq > before && s < end && start < e)
}

/// Returns `true` if descriptor `index` should defer its upload for one frame because an
/// in-flight streaming write overlaps `[address, address + len)`.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn holds(index: u32, write: u64, address: u64, len: u64) -> bool {
    if !enabled() {
        return false;
    }
    holds_at(index, write, address, len, now_ms())
}

fn holds_at(index: u32, write: u64, address: u64, len: u64, now: u64) -> bool {
    if len == 0 || PENDING_N.load(Ordering::Acquire) == 0 {
        return false;
    }
    let end = address.saturating_add(len);
    let overlaps = {
        let pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        pending
            .iter()
            .any(|p| now.saturating_sub(p.since) <= DS_PENDING_MS && p.start < end && address < p.end)
    };
    if !overlaps {
        return false;
    }
    let mut holds = HOLDS.lock().unwrap_or_else(|e| e.into_inner());
    let map = holds.get_or_insert_with(HashMap::new);
    match map.get_mut(&index) {
        Some((prev_write, count)) if *prev_write == write => {
            *count = count.saturating_add(1);
            *count <= DS_HOLD_MOST
        }
        _ => {
            if map.len() >= 4096 {
                map.retain(|_, &mut (_, c)| c < DS_HOLD_MOST);
            }
            map.insert(index, (write, 1));
            true
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn overlapping_write_holds_up_to_limit_and_releases_on_drop() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let slot = 900_001;
        let write = 42;
        let base = 0x1_0000_0000usize;
        let pending = register_at(&[(base, 4096)], 100).expect("non-empty range registers");

        // Non-overlapping range never holds.
        assert!(!holds_at(slot, write, (base + 4096) as u64, 4096, 100));

        // Overlapping range holds for DS_HOLD_MOST consecutive checks on the same write, then releases.
        for _ in 0..DS_HOLD_MOST {
            assert!(holds_at(slot, write, (base + 2048) as u64, 4096, 200));
        }
        assert!(!holds_at(slot, write, (base + 2048) as u64, 4096, 200));

        // A new write generation resets the per-slot hold budget.
        assert!(holds_at(slot, write + 1, base as u64, 512, 200));

        // Dropping the pending registration immediately lifts the hold.
        drop(pending);
        assert!(!holds_at(slot, write + 2, base as u64, 512, 200));
    }

    #[test]
    fn stale_pending_write_does_not_hold() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let slot = 900_002;
        let base = 0x2_0000_0000usize;
        let _pending = register_at(&[(base, 4096)], 100).expect("registered");
        assert!(holds_at(slot, 1, base as u64, 1024, 100 + DS_PENDING_MS));
        assert!(!holds_at(
            slot,
            2,
            base as u64,
            1024,
            100 + DS_PENDING_MS + 1
        ));
    }

    #[test]
    fn active_or_raced_since_catches_in_flight_completed_and_overflow_writes() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let base = 0x7_0000_0000usize;
        let other = 0x7_1000_0000usize;
        let len = 4096usize;
        let before = write_seq();
        assert!(!active_or_raced_since_at(base as u64, (base + len) as u64, before, 100));

        // Overlapping write that starts and finishes before the post-read check.
        let pending = register_at(&[(base, len)], 100).expect("registered");
        assert!(active_at(base as u64, (base + len) as u64, 100));
        assert!(active_or_raced_since_at(base as u64, (base + len) as u64, before, 100));
        assert!(!active_or_raced_since_at(other as u64, (other + len) as u64, before, 100));
        drop(pending);

        assert!(!active_at(base as u64, (base + len) as u64, 100));
        assert!(
            active_or_raced_since_at(base as u64, (base + len) as u64, before, 100),
            "must catch write that finished during read"
        );
        assert!(
            !active_or_raced_since_at(other as u64, (other + len) as u64, before, 100),
            "unrelated range must not false-trigger"
        );

        let after = write_seq();
        assert!(!active_or_raced_since_at(base as u64, (base + len) as u64, after, 100));

        // Overflow (>64 writes since `before`) conservatively reports a race.
        let before_burst = write_seq();
        for i in 0..65usize {
            let p = register_at(&[(other + i * len, len)], 100).expect("registered");
            drop(p);
        }
        assert!(
            active_or_raced_since_at(base as u64, (base + len) as u64, before_burst, 100),
            "ring overflow must conservatively defer"
        );
    }

    #[test]
    fn multi_range_register_advances_seq_per_non_empty_range_and_detects_ring_overflow() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let target = 0x8_0000_0000usize;
        let unrelated = 0x8_1000_0000usize;
        let len = 4096usize;

        let before = write_seq();
        // Mix empty (len == 0) and non-empty ranges; only the 3 non-empty ranges advance WRITE_SEQ.
        let p = register_at(&[(target, len), (unrelated, 0), (unrelated + len, len), (unrelated + 2 * len, len)], 100)
            .expect("registered");
        drop(p);
        assert_eq!(write_seq() - before, 3);
        assert!(active_or_raced_since_at(target as u64, (target + len) as u64, before, 100));

        // Now overwrite all 64 ring slots with only 2 multi-range calls of 32 non-empty ranges each.
        // Without per-range sequence advancement, WRITE_SEQ would only advance by 3 (< 64) and
        // miss that `target` was evicted from the 64-entry ring.
        let batch1: Vec<(usize, usize)> = (0..32).map(|i| (unrelated + (i + 10) * len, len)).collect();
        let batch2: Vec<(usize, usize)> = (32..64).map(|i| (unrelated + (i + 10) * len, len)).collect();
        drop(register_at(&batch1, 100).expect("batch1 registered"));
        drop(register_at(&batch2, 100).expect("batch2 registered"));
        assert_eq!(write_seq() - before, 67);
        assert!(
            active_or_raced_since_at(target as u64, (target + len) as u64, before, 100),
            "multi-range ring overflow must conservatively defer"
        );
    }
}
