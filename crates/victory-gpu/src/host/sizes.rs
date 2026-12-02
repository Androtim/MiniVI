//! Targeted landing for dynamic BVH compacted-size queries (`VICTORY_BVH_SIZES_SYNC`,
//! `VICTORY_BVH_SIZES_WAIT`).
//!
//! Legacy `VICTORY_BVH_SIZES_WAIT=1` drained the entire flight line mid-frame in
//! `Host::send_late`, stalling CPU recording and starving the GPU (~20 ms/frame).
//! Here we record only the highest submitted flight number carrying `SIZES` and wait
//! cleanly at frame boundaries (`Present`) — or inline when `VICTORY_BVH_SIZES_WAIT=1`
//! is explicitly requested — only until `FINISHED` reaches that flight number, leaving
//! later draw flights and the frame's own present in flight.

use std::sync::atomic::{AtomicU64, Ordering};

use super::{FINISHED, Host, WHY_READ, host, late, relay, relay_wait};

/// Highest submission number in [`super::STARTED`] order that carried an
/// `asks_size` BVH builder query.
static PENDING_FLIGHT: AtomicU64 = AtomicU64::new(0);

/// Records that flight `number` wrote dynamic BVH compacted sizes and must land
/// before the title reads those slots on a later frame.
pub(super) fn record(number: u64) {
    if number != 0 {
        PENDING_FLIGHT.fetch_max(number, Ordering::AcqRel);
    }
}

/// Returns `Some(target)` when a prior `SIZES` flight (`pending > finished`)
/// still needs to finish landing before a new frame reads compacted-size slots.
fn target_due(pending: u64, finished: u64) -> Option<u64> {
    (pending != 0 && finished < pending).then_some(pending)
}

/// Returns `true` once `target` has landed (`finished >= target`) or the flight
/// line is empty and idle (fallback so wait loops cannot wedge on empty state).
fn landed(finished: u64, line_empty_idle: bool, target: u64) -> bool {
    target == 0 || finished >= target || line_empty_idle
}

/// Waits until flight `target` has landed into title memory without draining
/// flights submitted after `target` when `relay()` is active.
pub(super) fn settle_until(host: &Host, target: u64, submitted: &mut u64, why: usize) {
    if target == 0 || !late() || FINISHED.load(Ordering::Acquire) >= target {
        return;
    }
    if relay() {
        relay_wait(why, |line| {
            landed(
                FINISHED.load(Ordering::Acquire),
                line.line.is_empty() && !line.settling,
                target,
            )
        });
        return;
    }
    host.settle(submitted, why);
}

/// Ensures any dynamic BVH compacted-size flight submitted in the closing frame
/// has landed into title memory before the next frame begins (`Present`).
///
/// With `relay()` active, waits only until `FINISHED >= pending`, keeping all
/// post-query draw/post flights and `late_free_present()` in flight.
pub(crate) fn settle_for_present() {
    if !crate::memory::sizes_sync_on() || !late() {
        return;
    }
    let Some(target) = target_due(PENDING_FLIGHT.load(Ordering::Acquire), FINISHED.load(Ordering::Acquire)) else {
        return;
    };
    if relay() {
        relay_wait(WHY_READ, |line| {
            landed(
                FINISHED.load(Ordering::Acquire),
                line.line.is_empty() && !line.settling,
                target,
            )
        });
        return;
    }
    if let Some(host) = host() {
        let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
        host.settle(&mut submitted, WHY_READ);
    }
}

#[cfg(test)]
mod tests {
    use super::{landed, target_due};

    #[test]
    fn target_due_triggers_only_when_pending_ahead_of_finished() {
        assert_eq!(target_due(0, 0), None);
        assert_eq!(target_due(0, 10), None);
        assert_eq!(target_due(12, 12), None);
        assert_eq!(target_due(12, 15), None);
        assert_eq!(target_due(12, 9), Some(12));
    }

    #[test]
    fn landed_unblocks_once_target_finishes_even_while_later_flights_remain_in_line() {
        // Flight 10 has NOT finished while flights 11..15 are still queued.
        assert!(!landed(9, false, 10));
        // Flight 10 finishes; later flights (11..15) remain in the line (`line_empty_idle = false`).
        assert!(landed(10, false, 10));
        assert!(landed(14, false, 10));
        // Empty idle line also unblocks safely.
        assert!(landed(5, true, 10));
        assert!(landed(0, false, 0));
    }
}
