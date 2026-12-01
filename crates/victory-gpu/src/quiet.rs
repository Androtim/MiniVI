//! Skip repeating GPU->CPU copyback declarations for copies and windows whose
//! GPU writes produce zero changed bytes across consecutive submissions
//! (`VICTORY_QUIET_BACK=0` disables).
//!
//! Many buffers and loose windows have wide UAV views bound across them even
//! though shaders never modify their bytes. After [`QUIET_AFTER`] consecutive
//! zero-change copyback comparisons covering a copy's sub-range, subsequent
//! declarations inside that audited extent are skipped, with 1 in
//! [`AUDIT_EVERY`] declarations let through to detect late shader writes.

use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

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

/// Per-copy quiet-copyback tracker over copy-local byte offsets `[from, to)`.
pub(crate) struct Quiet {
    streak: AtomicU32,
    audit: AtomicU32,
    extent: Mutex<(usize, usize)>,
}

impl Default for Quiet {
    fn default() -> Self {
        Self {
            streak: AtomicU32::new(0),
            audit: AtomicU32::new(0),
            extent: Mutex::new((usize::MAX, 0)),
        }
    }
}

impl Quiet {
    /// Returns `true` if the shader-write declaration `[from, to)` can be
    /// skipped because this copy has been verified unchanged for [`QUIET_AFTER`]
    /// consecutive comparisons across an extent covering `[from, to)`.
    pub(crate) fn should_skip(&self, from: usize, to: usize) -> bool {
        self.should_skip_with(on(), from, to)
    }

    fn should_skip_with(&self, enabled: bool, from: usize, to: usize) -> bool {
        if !enabled || from >= to {
            return false;
        }
        if self.streak.load(Ordering::Acquire) < QUIET_AFTER {
            return false;
        }
        let covered = {
            let ext = self.extent.lock().unwrap_or_else(|e| e.into_inner());
            ext.0 <= from && to <= ext.1
        };
        if !covered {
            self.streak.store(0, Ordering::Release);
            WOKEN.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let n = self.audit.fetch_add(1, Ordering::Relaxed);
        if (n + 1).is_multiple_of(AUDIT_EVERY) {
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

    fn note_compared_with(&self, enabled: bool, from: usize, to: usize, changed_bytes: usize) {
        if !enabled || from >= to {
            return;
        }
        if changed_bytes > 0 {
            let prev = self.streak.swap(0, Ordering::AcqRel);
            *self.extent.lock().unwrap_or_else(|e| e.into_inner()) = (usize::MAX, 0);
            if prev >= QUIET_AFTER {
                WOKEN.fetch_add(1, Ordering::Relaxed);
            }
            return;
        }
        {
            let mut ext = self.extent.lock().unwrap_or_else(|e| e.into_inner());
            ext.0 = ext.0.min(from);
            ext.1 = ext.1.max(to);
        }
        let _ = self
            .streak
            .fetch_update(Ordering::Release, Ordering::Acquire, |s| Some(s.saturating_add(1).min(QUIET_AFTER)));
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
}
