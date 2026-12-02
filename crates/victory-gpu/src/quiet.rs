//! Skip repeating GPU->CPU copyback declarations for copies whose GPU
//! writes produce zero changed bytes across consecutive submissions
//! (`VICTORY_QUIET_BACK=0` disables).
//!
//! Many buffers have wide UAV views bound across them even though shaders never
//! modify their bytes. After [`QUIET_AFTER`] consecutive zero-change copyback
//! comparisons covering a contiguous intersected byte range `[lo, hi)`,
//! subsequent declarations inside `[lo, hi)` are skipped, with 1 in
//! [`AUDIT_EVERY`] declarations let through to detect late shader writes.

use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Consecutive zero-change copyback comparisons required before muting a copy.
pub(crate) const QUIET_AFTER: u32 = 64;

/// Once quiet, let 1 in every `AUDIT_EVERY` declarations through to check for
/// late shader writes.
pub(crate) const AUDIT_EVERY: u32 = 32;

static SKIPPED_DECLS: AtomicU64 = AtomicU64::new(0);
static SKIPPED_BYTES: AtomicU64 = AtomicU64::new(0);
static WOKEN: AtomicU64 = AtomicU64::new(0);

/// Whether quiet copyback skipping is active (`VICTORY_QUIET_BACK=0` disables).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUIET_BACK").is_none_or(|v| v != "0"))
}

#[derive(Default)]
struct State {
    streak: u32,
    audit: u32,
    /// Contiguous byte range `[lo, hi)` where every byte has been compared
    /// with zero changes in all `streak` consecutive submissions.
    range: Option<(usize, usize)>,
}

/// Per-copy quiet-copyback tracker over copy-local byte offsets `[from, to)`.
#[derive(Default)]
pub(crate) struct Quiet {
    /// Lock-free fast-path hint: `true` only while `state.streak >= QUIET_AFTER`.
    ready: AtomicBool,
    state: Mutex<State>,
}

impl Quiet {
    /// Returns `true` if the shader-write declaration `[from, to)` can be
    /// skipped because every byte in it was verified unchanged for
    /// [`QUIET_AFTER`] consecutive comparisons.
    pub(crate) fn should_skip(&self, from: usize, to: usize) -> bool {
        self.should_skip_with(on(), from, to)
    }

    fn should_skip_with(&self, enabled: bool, from: usize, to: usize) -> bool {
        if !enabled || from >= to || !self.ready.load(Ordering::Acquire) {
            return false;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.streak < QUIET_AFTER {
            return false;
        }
        let covered = state.range.is_some_and(|(lo, hi)| lo <= from && to <= hi);
        if !covered {
            state.streak = 0;
            state.audit = 0;
            state.range = None;
            self.ready.store(false, Ordering::Release);
            WOKEN.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        state.audit = state.audit.wrapping_add(1);
        if state.audit.is_multiple_of(AUDIT_EVERY) {
            return false;
        }
        SKIPPED_DECLS.fetch_add(1, Ordering::Relaxed);
        SKIPPED_BYTES.fetch_add((to - from) as u64, Ordering::Relaxed);
        true
    }

    /// Records the result of comparing `[from, to)` after GPU execution.
    pub(crate) fn note_compared(&self, from: usize, to: usize, changed_bytes: usize) {
        self.note_compared_with(on(), from, to, changed_bytes);
    }

    /// Wakes a tracker immediately (for example when a BVH size query
    /// explicitly targets a small title buffer), resetting near-threshold
    /// quiet streaks as well as already-muted state.
    pub(crate) fn wake(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let was_active = state.streak > 0 || state.audit > 0 || state.range.is_some();
        let was_ready = self.ready.swap(false, Ordering::AcqRel);
        state.streak = 0;
        state.audit = 0;
        state.range = None;
        if was_ready || was_active {
            WOKEN.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn note_compared_with(&self, enabled: bool, from: usize, to: usize, changed_bytes: usize) {
        if !enabled || from >= to {
            return;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if changed_bytes > 0 {
            let was_quiet = state.streak >= QUIET_AFTER;
            state.streak = 0;
            state.audit = 0;
            state.range = None;
            self.ready.store(false, Ordering::Release);
            if was_quiet {
                WOKEN.fetch_add(1, Ordering::Relaxed);
            }
            return;
        }
        match state.range {
            None => {
                state.range = Some((from, to));
                state.streak = 1;
            }
            Some((lo, hi)) if state.streak >= QUIET_AFTER && lo <= from && to <= hi => {
                // Periodic audit of a covered sub-range on an already-quiet copy: keep proven range.
            }
            Some((lo, hi)) => {
                let (ilo, ihi) = (lo.max(from), hi.min(to));
                if ilo < ihi {
                    state.range = Some((ilo, ihi));
                    state.streak = state.streak.saturating_add(1).min(QUIET_AFTER);
                } else {
                    // Disjoint range: never bridge the uncompared gap or inherit the streak.
                    state.range = Some((from, to));
                    state.streak = 1;
                    state.audit = 0;
                }
            }
        }
        self.ready.store(state.streak >= QUIET_AFTER, Ordering::Release);
    }
}

/// Logs per-frame quiet copyback skip counters when non-zero.
pub(crate) fn log(frames: f64) {
    let decls = SKIPPED_DECLS.swap(0, Ordering::Relaxed) as f64 / frames;
    let mb = SKIPPED_BYTES.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames;
    let woken = WOKEN.swap(0, Ordering::Relaxed) as f64 / frames;
    if decls > 0.0 || woken > 0.0 {
        tracing::info!(
            "quiet GPU copybacks skipped per frame (VICTORY_QUIET_BACK=0 disables): {decls:.0} declarations ({mb:.1} MB), {woken:.1} woken"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::{AUDIT_EVERY, QUIET_AFTER, Quiet};

    #[test]
    fn skips_after_quiet_streak_and_audits_periodically() {
        let q = Quiet::default();
        for _ in 0..QUIET_AFTER - 1 {
            q.note_compared_with(true, 64, 4096, 0);
            assert!(!q.should_skip_with(true, 64, 4096));
        }
        q.note_compared_with(true, 64, 4096, 0);

        // Inside the audited extent: skips AUDIT_EVERY - 1 times, lets the AUDIT_EVERY-th through.
        let mut let_through = 0u32;
        for _ in 0..AUDIT_EVERY * 2 {
            if !q.should_skip_with(true, 128, 2048) {
                let_through += 1;
            }
        }
        assert_eq!(let_through, 2);
    }

    #[test]
    fn wakes_when_declaration_exceeds_audited_extent() {
        let q = Quiet::default();
        for _ in 0..QUIET_AFTER {
            q.note_compared_with(true, 100, 1000, 0);
        }
        assert!(q.should_skip_with(true, 100, 1000));
        // Extending past the audited extent wakes the copy immediately.
        assert!(!q.should_skip_with(true, 100, 2000));
        assert!(!q.should_skip_with(true, 100, 1000));
    }

    #[test]
    fn wakes_when_audit_observes_changed_bytes() {
        let q = Quiet::default();
        for _ in 0..QUIET_AFTER {
            q.note_compared_with(true, 0, 4096, 0);
        }
        assert!(q.should_skip_with(true, 0, 4096));
        q.note_compared_with(true, 0, 4096, 16);
        assert!(!q.should_skip_with(true, 0, 4096));
    }

    #[test]
    fn kill_switch_disables_skipping() {
        let q = Quiet::default();
        for _ in 0..QUIET_AFTER {
            q.note_compared_with(false, 0, 4096, 0);
        }
        assert!(!q.should_skip_with(false, 0, 4096));
    }

    #[test]
    fn disjoint_ranges_do_not_form_bounding_box_or_inherit_streak() {
        let q = Quiet::default();
        for _ in 0..QUIET_AFTER - 1 {
            q.note_compared_with(true, 0, 4096, 0);
        }
        let far = 10usize << 20;
        let gap = 5usize << 20;
        q.note_compared_with(true, far, far + 4096, 0);

        assert!(!q.should_skip_with(true, 0, 4096));
        assert!(!q.should_skip_with(true, gap, gap + 4096));
        assert!(!q.should_skip_with(true, far, far + 4096));
    }

    #[test]
    fn expanded_range_does_not_inherit_quiet_streak_for_new_bytes() {
        let q = Quiet::default();
        for _ in 0..QUIET_AFTER - 1 {
            q.note_compared_with(true, 0, 4096, 0);
        }
        q.note_compared_with(true, 0, 8192, 0);
        assert!(q.should_skip_with(true, 0, 4096));
        assert!(!q.should_skip_with(true, 4096, 8192));
        assert!(!q.should_skip_with(true, 0, 4096));

        let q2 = Quiet::default();
        q2.note_compared_with(true, 0, 8192, 0);
        for _ in 0..QUIET_AFTER - 1 {
            q2.note_compared_with(true, 0, 4096, 0);
        }
        assert!(q2.should_skip_with(true, 0, 4096));
        assert!(!q2.should_skip_with(true, 4096, 8192));
        assert!(!q2.should_skip_with(true, 0, 4096));
    }

    #[test]
    fn wake_resets_muted_state_immediately() {
        let q = Quiet::default();
        for _ in 0..QUIET_AFTER {
            q.note_compared_with(true, 0, 4096, 0);
        }
        assert!(q.should_skip_with(true, 0, 4096));
        q.wake();
        assert!(!q.should_skip_with(true, 0, 4096));
    }

    #[test]
    fn wake_resets_near_threshold_streak_before_muting() {
        let q = Quiet::default();
        for _ in 0..QUIET_AFTER - 1 {
            q.note_compared_with(true, 0, 4096, 0);
        }
        assert!(!q.should_skip_with(true, 0, 4096));
        q.wake();
        // One more unchanged compare after wake must not cross QUIET_AFTER.
        q.note_compared_with(true, 0, 4096, 0);
        assert!(!q.should_skip_with(true, 0, 4096));
    }
}
