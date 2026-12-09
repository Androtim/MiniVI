//! Structured `[MXS-xxx]` diagnostic tags emitted on fatal or critical host
//! failure paths so CLI users and the MiniXS Launcher Doctor can surface
//! deterministic root-cause explanations and fixes.

use std::sync::atomic::{AtomicBool, Ordering};

/// Windows `ERROR_COMMITMENT_LIMIT` ("The paging file is too small for this
/// operation to complete.").
const ERROR_COMMITMENT_LIMIT: i32 = 1455;
/// Critical commit headroom threshold below which gameplay arena commits are
/// likely to fail with `os error 1455`.
const CRITICAL_COMMIT_HEADROOM_BYTES: u64 = 1024 << 20;

static MXS_101_COMMIT_SAID: AtomicBool = AtomicBool::new(false);
static MXS_101_LOW_HEADROOM_SAID: AtomicBool = AtomicBool::new(false);

/// Classifies a fatal host GPU failure string into a canonical MiniXS Doctor
/// error code (`MXS-201` out-of-VRAM or `MXS-202` device removed / TDR reset).
pub(crate) fn classify_gpu_failure(removed: bool, text: &str) -> Option<(&'static str, &'static str)> {
    let lower = text.to_ascii_lowercase();
    if lower.contains("0x8007000e")
        || lower.contains("e_outofmemory")
        || lower.contains("out of video memory")
        || lower.contains("out of memory")
    {
        return Some((
            "MXS-201",
            "Out of VRAM: disable HW Ray Tracing, lower resolution or upscaler quality, or switch to the Series S preset.",
        ));
    }
    if removed
        || lower.contains("0x887a0005")
        || lower.contains("0x887a0006")
        || lower.contains("0x887a0007")
        || lower.contains("device_removed")
        || lower.contains("device_hung")
        || lower.contains("device removed")
    {
        return Some((
            "MXS-202",
            "GPU device removed or driver reset (TDR): disable GPU overclocks and overlays, update GPU drivers, or test with RT off.",
        ));
    }
    None
}

/// Emits a one-shot `[MXS-101]` error line when Windows refuses a page commit
/// because `pagefile.sys` / commit limit is exhausted (`os error 1455`).
pub(crate) fn note_commit_failure(raw_os_error: Option<i32>) {
    if raw_os_error == Some(ERROR_COMMITMENT_LIMIT)
        && !MXS_101_COMMIT_SAID.swap(true, Ordering::Relaxed)
    {
        tracing::error!(
            code = "MXS-101",
            os_error = ERROR_COMMITMENT_LIMIT,
            "[MXS-101] Windows commit/pagefile exhausted (os error 1455): free 20+ GB on C:\\, clear old cache blobs \
             (keep used-pipelines.txt), set pagefile to System Managed or 24-32 GB, and restart MiniXS once after a cold pipeline rebuild"
        );
    }
}

/// Emits a one-shot `[MXS-101]` warning when Windows commit headroom drops
/// under 1 GiB during pipeline warmup.
pub(crate) fn note_low_commit_headroom(headroom_bytes: Option<u64>) {
    let Some(bytes) = headroom_bytes else { return };
    if bytes < CRITICAL_COMMIT_HEADROOM_BYTES
        && !MXS_101_LOW_HEADROOM_SAID.swap(true, Ordering::Relaxed)
    {
        tracing::warn!(
            code = "MXS-101",
            commit_headroom_mib = bytes >> 20,
            "[MXS-101] Windows commit headroom critically low ({} MiB remaining): restart MiniXS once pipeline warmup finishes or enlarge pagefile / free C:\\ space",
            bytes >> 20
        );
    }
}

/// Emits a structured `[MXS-201]` or `[MXS-202]` diagnostic line right before
/// a fatal GPU failure terminates the process.
pub(crate) fn note_gpu_failure(removed: bool, text: &str) {
    if let Some((code, advice)) = classify_gpu_failure(removed, text) {
        tracing::error!(code, "[{code}] {advice}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_oom_and_device_removed_codes() {
        assert_eq!(
            classify_gpu_failure(false, "CreateCommittedResource failed: 0x8007000E (E_OUTOFMEMORY)").map(|(c, _)| c),
            Some("MXS-201")
        );
        assert_eq!(
            classify_gpu_failure(true, "host GPU device removed after submission; 0x887A0006").map(|(c, _)| c),
            Some("MXS-202")
        );
        // OOM takes precedence even if the device subsequently reports removed.
        assert_eq!(
            classify_gpu_failure(true, "out of video memory; device removed: 0x887A0005").map(|(c, _)| c),
            Some("MXS-201")
        );
        assert_eq!(classify_gpu_failure(false, "unrelated validation message"), None);
    }
}
