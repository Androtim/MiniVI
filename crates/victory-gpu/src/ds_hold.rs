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

fn now_ms() -> u64 {
    EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// Whether in-flight write holding is enabled (default on; `VICTORY_DS_HOLD=0` turns it off).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DS_HOLD").is_none_or(|v| v != "0"))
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
    Some(PendingWrite { id })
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
}
