//! Sustained-3D gameplay phase detection and periodic full memory telemetry.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

use super::Host;

/// Minimum per-frame draws sustained across [`GAMEPLAY_STREAK_MIN`] consecutive
/// presented frames to treat the session as active 3D gameplay rather than
/// boot screens, loading screens, or menus.
const GAMEPLAY_DRAWS_MIN: u64 = 200;
const GAMEPLAY_STREAK_MIN: u32 = 20;

static LAST_DRAWS_TOTAL: AtomicU64 = AtomicU64::new(u64::MAX);
static GAMEPLAY_STREAK: AtomicU32 = AtomicU32::new(0);
static IN_GAMEPLAY: AtomicBool = AtomicBool::new(false);
static GAMEPLAY_START: OnceLock<Instant> = OnceLock::new();

#[inline]
fn step_gameplay_detector(
    draws_total: u64,
    now: Instant,
    last_total: &AtomicU64,
    streak: &AtomicU32,
    in_gameplay: &AtomicBool,
    started_at: &OnceLock<Instant>,
) -> bool {
    if in_gameplay.load(Ordering::Acquire) {
        return false;
    }
    let prev = last_total.swap(draws_total, Ordering::AcqRel);
    if prev == u64::MAX {
        return false;
    }
    let delta = draws_total.saturating_sub(prev);
    if delta >= GAMEPLAY_DRAWS_MIN {
        if streak.fetch_add(1, Ordering::AcqRel) + 1 >= GAMEPLAY_STREAK_MIN {
            started_at.get_or_init(|| now);
            return !in_gameplay.swap(true, Ordering::AcqRel);
        }
    } else {
        streak.store(0, Ordering::Release);
    }
    false
}

/// Observes the cumulative draw counter on each presented frame until active 3D
/// gameplay latches. Returns immediately via an acquire load once latched.
#[inline]
pub(super) fn observe_gameplay_draws(draws_total: u64) {
    if IN_GAMEPLAY.load(Ordering::Acquire) {
        return;
    }
    let now = Instant::now();
    if step_gameplay_detector(
        draws_total,
        now,
        &LAST_DRAWS_TOTAL,
        &GAMEPLAY_STREAK,
        &IN_GAMEPLAY,
        &GAMEPLAY_START,
    ) {
        tracing::info!(
            streak = GAMEPLAY_STREAK_MIN,
            min_draws = GAMEPLAY_DRAWS_MIN,
            "gameplay phase started"
        );
    }
}

/// Whether the title has sustained 3D gameplay draws past boot/menus.
#[inline]
pub fn in_gameplay() -> bool {
    IN_GAMEPLAY.load(Ordering::Acquire)
}

/// Milliseconds elapsed since 3D gameplay began, or `None` while still in boot/menus.
#[inline]
pub fn gameplay_elapsed_ms() -> Option<u64> {
    if !in_gameplay() {
        return None;
    }
    GAMEPLAY_START.get().map(|t| t.elapsed().as_millis() as u64)
}

/// Process, system, and GPU memory metrics reported in MiB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct MemorySnapshot {
    pub(super) dedicated_mb: u64,
    pub(super) budget_mb: u64,
    pub(super) shared_mb: u64,
    pub(super) working_set_mb: u64,
    pub(super) private_commit_mb: u64,
    pub(super) commit_left_mb: u64,
    pub(super) free_ram_mb: u64,
    pub(super) total_ram_mb: u64,
}

impl MemorySnapshot {
    /// Converts raw byte counters (`Host::video_memory`, `panel::process_memory`,
    /// `panel::pc_memory`) into whole MiB values.
    pub(super) fn from_bytes(
        video_memory: Option<[u64; 4]>,
        process: (u64, u64),
        pc: (u64, u64, u64),
    ) -> Self {
        let [budget, used, _shared_budget, shared] = video_memory.unwrap_or_default();
        let (working_set, private_commit) = process;
        let (free_ram, total_ram, commit_left) = pc;
        Self {
            dedicated_mb: used >> 20,
            budget_mb: budget >> 20,
            shared_mb: shared >> 20,
            working_set_mb: working_set >> 20,
            private_commit_mb: private_commit >> 20,
            commit_left_mb: commit_left >> 20,
            free_ram_mb: free_ram >> 20,
            total_ram_mb: total_ram >> 20,
        }
    }
}

/// Logs one concise periodic summary of VRAM, shared GPU memory, process RAM,
/// private commit, and remaining system commit.
pub(super) fn log_memory(host: Option<&Host>) {
    let snap = MemorySnapshot::from_bytes(
        host.and_then(Host::system_video_memory),
        super::panel::process_memory(),
        super::panel::pc_memory(),
    );
    tracing::info!(
        dedicated_mb = snap.dedicated_mb,
        budget_mb = snap.budget_mb,
        shared_mb = snap.shared_mb,
        working_set_mb = snap.working_set_mb,
        private_commit_mb = snap.private_commit_mb,
        commit_left_mb = snap.commit_left_mb,
        free_ram_mb = snap.free_ram_mb,
        total_ram_mb = snap.total_ram_mb,
        "memory telemetry"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gameplay_detector_latches_only_after_sustained_3d_draws() {
        let last = AtomicU64::new(u64::MAX);
        let streak = AtomicU32::new(0);
        let active = AtomicBool::new(false);
        let started = OnceLock::new();
        let t0 = Instant::now();
        let mut total = 100u64;

        // First frame initializes `last`; low-draw menu frames never latch.
        assert!(!step_gameplay_detector(total, t0, &last, &streak, &active, &started));
        for _ in 0..30 {
            total += 25;
            assert!(!step_gameplay_detector(total, t0, &last, &streak, &active, &started));
        }
        assert!(!active.load(Ordering::Acquire));

        // 19 high-draw frames followed by a low-draw frame resets the streak.
        for _ in 0..(GAMEPLAY_STREAK_MIN - 1) {
            total += GAMEPLAY_DRAWS_MIN;
            assert!(!step_gameplay_detector(total, t0, &last, &streak, &active, &started));
        }
        total += 10;
        assert!(!step_gameplay_detector(total, t0, &last, &streak, &active, &started));
        assert_eq!(streak.load(Ordering::Acquire), 0);

        // 20 consecutive high-draw frames latches once and records the start timestamp.
        for i in 1..=GAMEPLAY_STREAK_MIN {
            total += GAMEPLAY_DRAWS_MIN + 500;
            let transitioned = step_gameplay_detector(total, t0, &last, &streak, &active, &started);
            assert_eq!(transitioned, i == GAMEPLAY_STREAK_MIN);
        }
        assert!(active.load(Ordering::Acquire));
        assert!(started.get().is_some());

        // Subsequent high-draw frames do not re-trigger the transition.
        total += 5000;
        assert!(!step_gameplay_detector(total, t0, &last, &streak, &active, &started));
    }

    #[test]
    fn memory_snapshot_converts_bytes_to_mib_and_handles_missing_vram() {
        let mib = 1u64 << 20;
        let with_vram = MemorySnapshot::from_bytes(
            Some([6_600 * mib, 6_100 * mib, 16_000 * mib, 420 * mib]),
            (8_200 * mib, 10_500 * mib),
            (14_000 * mib, 32_768 * mib, 18_000 * mib),
        );
        assert_eq!(
            with_vram,
            MemorySnapshot {
                dedicated_mb: 6_100,
                budget_mb: 6_600,
                shared_mb: 420,
                working_set_mb: 8_200,
                private_commit_mb: 10_500,
                commit_left_mb: 18_000,
                free_ram_mb: 14_000,
                total_ram_mb: 32_768,
            }
        );

        let no_vram = MemorySnapshot::from_bytes(None, (1024 * mib, 2048 * mib), (4096 * mib, 8192 * mib, 5120 * mib));
        assert_eq!(no_vram.dedicated_mb, 0);
        assert_eq!(no_vram.budget_mb, 0);
        assert_eq!(no_vram.shared_mb, 0);
        assert_eq!(no_vram.working_set_mb, 1024);
        assert_eq!(no_vram.private_commit_mb, 2048);
        assert_eq!(no_vram.commit_left_mb, 5120);
    }

    #[test]
    fn memory_snapshot_live_process_reports_nonzero_ram() {
        let snap = MemorySnapshot::from_bytes(
            None,
            super::super::panel::process_memory(),
            super::super::panel::pc_memory(),
        );
        assert!(snap.working_set_mb > 0);
        assert!(snap.private_commit_mb > 0);
        assert!(snap.total_ram_mb > 0);
    }
}
