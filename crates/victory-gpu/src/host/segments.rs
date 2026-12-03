//! The adapter's memory segments as the graphics kernel counts them
//! (`D3DKMTQueryStatistics`): the size and occupancy of the system-memory
//! (aperture) segments, which DXGI's budgets omit (ported from
//! `caiocpl/victory-low-end` `58f3e23` / `b084391` / `6fa8ab7`, GPL-3.0).
//!
//! Aperture segments hold driver command buffers, upload heaps, and CPU-cached
//! custom heaps; sending submissions ahead faster than flights land can
//! exhaust a 2 GB aperture segment on 6-8 GB cards and cause WDDM paging stalls
//! or `DEVICE_REMOVED`. [`tight`] tells `send_late` when to settle flights in
//! the air and trim excess idle `HostList`s first.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};

use windows::Wdk::Graphics::Direct3D::{
    D3DKMT_QUERYSTATISTICS, D3DKMT_QUERYSTATISTICS_ADAPTER, D3DKMT_QUERYSTATISTICS_QUERY_SEGMENT,
    D3DKMT_QUERYSTATISTICS_RESULT, D3DKMT_QUERYSTATISTICS_SEGMENT, D3DKMT_QUERYSTATISTICS_TYPE,
    D3DKMTQueryStatistics,
};
use windows::Win32::Foundation::LUID;
use windows::Win32::Graphics::Dxgi::IDXGIAdapter3;

/// A graphics kernel memory segment: its id, whether it is an aperture
/// (system memory mapped by the card), its commit limit, and bytes resident.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Segment {
    pub(crate) id: u32,
    pub(crate) aperture: bool,
    pub(crate) limit: u64,
    pub(crate) resident: u64,
}

fn query(
    luid: LUID,
    kind: D3DKMT_QUERYSTATISTICS_TYPE,
    segment: u32,
) -> Option<D3DKMT_QUERYSTATISTICS_RESULT> {
    let mut q = D3DKMT_QUERYSTATISTICS {
        Type: kind,
        AdapterLuid: luid,
        ..Default::default()
    };
    q.Anonymous.QuerySegment = D3DKMT_QUERYSTATISTICS_QUERY_SEGMENT { SegmentId: segment };
    // SAFETY: `q` is stack-allocated with its header and query union initialized;
    // `D3DKMTQueryStatistics` writes its result into `q.QueryResult`.
    unsafe { D3DKMTQueryStatistics(&raw mut q) }
        .is_ok()
        .then_some(q.QueryResult)
}

fn luid(adapter: &IDXGIAdapter3) -> Option<LUID> {
    // SAFETY: `adapter` is a live COM `IDXGIAdapter3` interface pointer.
    unsafe { adapter.GetDesc1() }.ok().map(|d| d.AdapterLuid)
}

/// Queries the adapter's memory segments from the graphics kernel.
pub(crate) fn segments(adapter: &IDXGIAdapter3) -> Vec<Segment> {
    let Some(luid) = luid(adapter) else {
        return Vec::new();
    };
    let Some(info) = query(luid, D3DKMT_QUERYSTATISTICS_ADAPTER, 0) else {
        return Vec::new();
    };
    // SAFETY: `AdapterInformation` is the active union member for an adapter query.
    let count = unsafe { info.AdapterInformation.NbSegments };
    (0..count)
        .filter_map(|id| {
            let result = query(luid, D3DKMT_QUERYSTATISTICS_SEGMENT, id)?;
            // SAFETY: `SegmentInformation` is the active union member for a segment query.
            let s = unsafe { result.SegmentInformation };
            Some(Segment {
                id,
                aperture: s.Aperture != 0,
                limit: s.CommitLimit,
                resident: s.BytesResident,
            })
        })
        .collect()
}

/// Logs the adapter's graphics kernel segments once at startup.
pub(crate) fn log(adapter: &IDXGIAdapter3) {
    for s in segments(adapter) {
        tracing::info!(
            id = s.id,
            aperture = s.aperture,
            limit_mb = s.limit >> 20,
            resident_mb = s.resident >> 20,
            "the card's memory segment as the graphics kernel counts it"
        );
    }
}

/// Occupancy percentage at which an aperture segment counts as tight
/// (`VICTORY_SEGMENT_TIGHT`: 80 by default, 0 disables).
const DEFAULT_TIGHT_PERCENT: u64 = 80;
/// Hysteresis drop before clearing the tight state (70% by default).
const HYSTERESIS_PERCENT: u64 = 10;

fn parse_tight_percent(raw: Option<&str>) -> u64 {
    raw.and_then(|v| v.trim().parse().ok())
        .unwrap_or(DEFAULT_TIGHT_PERCENT)
}

static TIGHT_PERCENT: LazyLock<u64> =
    LazyLock::new(|| parse_tight_percent(std::env::var("VICTORY_SEGMENT_TIGHT").ok().as_deref()));

/// Minimum polling interval for graphics kernel segment queries.
const LOOK_MS: u64 = 100;

/// Evaluates whether the fullest valid aperture segment crosses the active
/// threshold (with `HYSTERESIS_PERCENT` hysteresis when already `was_tight`),
/// returning `(is_tight, threshold_used, fullest_segment)`.
fn tight_from_segments(
    segments: &[Segment],
    base_percent: u64,
    was_tight: bool,
) -> (bool, u64, Option<Segment>) {
    if base_percent == 0 {
        return (false, 0, None);
    }
    let threshold = if was_tight {
        base_percent.saturating_sub(HYSTERESIS_PERCENT)
    } else {
        base_percent
    };
    let fullest = segments
        .iter()
        .copied()
        .filter(|s| s.aperture && s.limit > 0)
        .max_by_key(|s| (u128::from(s.resident) * 10_000) / u128::from(s.limit));
    let tight = fullest.is_some_and(|s| {
        u128::from(s.resident) * 100 > u128::from(s.limit) * u128::from(threshold)
    });
    (tight, threshold, fullest)
}

/// Whether an aperture segment holds more than `VICTORY_SEGMENT_TIGHT` (80% on,
/// 70% off hysteresis) of its limit, polled at most every `LOOK_MS` (100 ms).
pub(crate) fn tight(adapter: &IDXGIAdapter3) -> bool {
    static TIGHT: AtomicBool = AtomicBool::new(false);
    static LOOKED: AtomicU64 = AtomicU64::new(0);
    static LOOKING: Mutex<()> = Mutex::new(());
    let base_percent = *TIGHT_PERCENT;
    if base_percent == 0 {
        return false;
    }
    let now = super::now_ms();
    if now >= LOOKED.load(Ordering::Relaxed) + LOOK_MS
        && let Ok(_looking) = LOOKING.try_lock()
    {
        LOOKED.store(now, Ordering::Relaxed);
        let segs = segments(adapter);
        let was_tight = TIGHT.load(Ordering::Relaxed);
        let (tight, threshold, fullest) = tight_from_segments(&segs, base_percent, was_tight);
        if TIGHT.swap(tight, Ordering::Relaxed) != tight
            && let Some(s) = fullest
        {
            tracing::info!(
                tight,
                segment = s.id,
                resident_mb = s.resident >> 20,
                limit_mb = s.limit >> 20,
                "an aperture segment of the card's memory {} {threshold}% of its limit: flights sent ahead {}",
                if tight { "passed" } else { "fell below" },
                if tight {
                    "land as they are sent and idle host lists go"
                } else {
                    "go on as before"
                }
            );
        }
    }
    TIGHT.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::{Segment, parse_tight_percent, tight_from_segments};

    fn seg(id: u32, aperture: bool, limit_mb: u64, resident_mb: u64) -> Segment {
        Segment {
            id,
            aperture,
            limit: limit_mb << 20,
            resident: resident_mb << 20,
        }
    }

    #[test]
    fn parse_tight_percent_defaults_and_honors_disable() {
        assert_eq!(parse_tight_percent(None), 80);
        assert_eq!(parse_tight_percent(Some("0")), 0);
        assert_eq!(parse_tight_percent(Some(" 85 ")), 85);
        assert_eq!(parse_tight_percent(Some("bad")), 80);
    }

    #[test]
    fn segment_tight_applies_hysteresis_and_ignores_non_aperture_or_zero_limit() {
        let non_aperture_full = [seg(0, false, 8192, 8000), seg(1, true, 0, 100)];
        assert_eq!(tight_from_segments(&non_aperture_full, 80, false), (false, 80, None));

        // 2048 MB aperture: 80% = 1638.4 MB, 70% = 1433.6 MB.
        let below_80 = [seg(0, false, 8192, 8100), seg(2, true, 2048, 1600)];
        let (tight, pct, picked) = tight_from_segments(&below_80, 80, false);
        assert!(!tight);
        assert_eq!(pct, 80);
        assert_eq!(picked.map(|s| s.id), Some(2));

        // Crossing strictly above 80% trips `tight`.
        let above_80 = [seg(2, true, 2048, 1700)];
        assert!(tight_from_segments(&above_80, 80, false).0);

        // Once tight, staying between 70% and 80% keeps `tight = true` (hysteresis).
        assert!(tight_from_segments(&below_80, 80, true).0);
        assert_eq!(tight_from_segments(&below_80, 80, true).1, 70);

        // Falling at or below 70% clears `tight`.
        let at_70 = [seg(2, true, 2048, 1430)];
        assert!(!tight_from_segments(&at_70, 80, true).0);

        // Percent 0 disables tight detection cleanly.
        assert_eq!(tight_from_segments(&above_80, 0, false), (false, 0, None));
        assert_eq!(tight_from_segments(&above_80, 0, true), (false, 0, None));
    }

    #[test]
    fn tight_calculation_avoids_u64_multiplication_overflow() {
        let huge = [Segment {
            id: 2,
            aperture: true,
            limit: u64::MAX / 2,
            resident: u64::MAX / 2 - 1,
        }];
        let (tight, _, _) = tight_from_segments(&huge, 80, false);
        assert!(tight);
    }
}
