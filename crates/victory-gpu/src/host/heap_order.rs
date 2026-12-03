//! Heap buffer pass refreshes ordered by submission rather than recording
//! order (`VICTORY_THIN_HEAP_ORDER`, on unless `0`, with thin lists).
//!
//! Adapted cleanly from `TrustNo1/Darner` commit `623f176` (GPL-3.0).

use super::*;
use crate::texture::hoist::{Hoist, Open};
use std::sync::atomic::AtomicU64;

/// Refreshes collected by one heap buffer pass.
pub(crate) struct Pass {
    refreshes: Vec<aside::Refresh>,
}

static QUEUED: Hoist<Pass> = Hoist::new();

fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THIN_HEAP_ORDER").is_none_or(|v| v != "0"))
}

/// Whether heap buffer refreshes are claimed ahead by the next submission.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = wanted() && crate::list::thin::on();
        if on {
            tracing::info!(
                limit_us = crate::texture::hoist::wait_limit().as_micros() as u64,
                "thin lists: heap buffer pass refreshes are claimed by the next submission (VICTORY_THIN_HEAP_ORDER)"
            );
        }
        on
    })
}

/// Opens a detached guard before marking the frame's buffer pass complete.
pub(crate) fn open() -> Open<'static, Pass> {
    QUEUED.open_detached()
}

static STATS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

/// Queues refreshes discovered by a heap buffer pass and closes its guard.
pub(crate) fn push(open: Open<'static, Pass>, refreshes: &[aside::Refresh]) {
    if !refreshes.is_empty() {
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[1].fetch_add(refreshes.len() as u64, Ordering::Relaxed);
        QUEUED.push(Pass { refreshes: refreshes.to_vec() });
    }
    drop(open);
}

fn steps(passes: &[Pass]) -> (Vec<Step>, u64) {
    let mut bytes = 0;
    let steps = passes
        .iter()
        .flat_map(|p| &p.refreshes)
        .filter(|(_, from, to)| to > from)
        .map(|(shadow, from, to)| {
            bytes += to - from;
            Step::Refresh(shadow.clone(), *from as usize, (to - from) as usize)
        })
        .collect();
    (steps, bytes)
}

/// Prepends queued heap buffer refreshes to `first`'s deferred step list at submission time.
pub(crate) fn take_into(first: &HostList) {
    let taken = QUEUED.take(crate::texture::hoist::wait_limit());
    let us = taken.waited.as_micros() as u64;
    if us > 0 {
        STATS[5].fetch_add(1, Ordering::Relaxed);
        STATS[6].fetch_add(us, Ordering::Relaxed);
        STATS[7].fetch_max(us, Ordering::Relaxed);
    }
    STATS[8].fetch_add(u64::from(taken.timed_out), Ordering::Relaxed);
    if taken.items.is_empty() {
        return;
    }
    let (steps, bytes) = steps(&taken.items);
    STATS[2].fetch_add(taken.items.len() as u64, Ordering::Relaxed);
    STATS[3].fetch_add(steps.len() as u64, Ordering::Relaxed);
    STATS[4].fetch_add(bytes, Ordering::Relaxed);
    first.deferred().steps_raw.splice(0..0, steps);
}

/// Logs periodic statistics when enabled.
pub(crate) fn line() {
    if !on() {
        return;
    }
    let [passes, ranges, claimed, moved, bytes, waits, wait_us, longest, timeouts] =
        STATS.each_ref().map(|s| s.swap(0, Ordering::Relaxed));
    tracing::info!(
        "thin heap order: {passes} heap passes queued ({ranges} ranges), {claimed} claimed ahead ({moved} ranges, {:.1} MB); waited {waits} times ({wait_us} us total, max {longest} us, {timeouts} timeouts)",
        bytes as f64 / 1e6
    );
}
