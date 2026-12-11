//! Process-wide thread-placement hooks for runtime background workers.
//!
//! Kept in a small dedicated module (outside `host.rs`) so `larp-hle::modules::placement`
//! can offload heavy background runtime workers (in-play pipeline compiles, blob writers,
//! stale cache pruning) onto overflow cores (Intel E-cores or secondary Ryzen CCDs) when
//! the host has distinct fast and overflow core groups.

use std::sync::OnceLock;

static ON_BACKGROUND_THREAD: OnceLock<fn()> = OnceLock::new();

/// Sets what each heavy background runtime worker thread calls first on startup.
pub fn on_background_thread(start: fn()) {
    let _ = ON_BACKGROUND_THREAD.set(start);
}

/// Called first by heavy background runtime workers (in-play pipeline compilers,
/// pipeline blob writers, stale cache pruner). No-op if no callback was registered.
pub(crate) fn background_thread() {
    if let Some(start) = ON_BACKGROUND_THREAD.get() {
        start();
    }
}
