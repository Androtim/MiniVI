//! Fewer compares of large host copies in card memory (`VICTORY_LAZY_COMPARE_MB=<MiB>`,
//! default `64` MiB; `VICTORY_LAZY_COMPARE_MB=0` disables).
//!
//! Adapted cleanly from upstream `VIctory-NVIDIA` / `VIctory-Performance` lazy compare
//! and hot-piece narrowing: a copy whose shader writes are declared is compared on the
//! card after every submission across every declared piece. For large constant/UAV heaps,
//! comparing the whole declared region reads gigabytes per frame to discover a few megabytes
//! of written 64 KiB pieces. With lazy compare enabled on copies at least `min()` bytes large,
//! each submission compares only:
//!
//! - pieces found written lately ("hot", remaining hot for `VICTORY_LAZY_HOT` compares, `64`
//!   by default, after the last time a piece differed);
//! - pending pieces about to be uploaded from CPU ("forced": their post-upload re-hash is
//!   held back so the submission's mode-2 compare still sees any prior shader writes there);
//! - up to the next `VICTORY_LAZY_SWEEP` pending pieces (`128` by default) in rolling cursor
//!   order so cold pieces written for the first time are discovered within a bounded sweep.
//!
//! Left-out pieces are marked pending and keep their existing hashes (mode 2 stores updated
//! hashes only for pieces actually compared).

use std::collections::HashMap;
#[cfg(feature = "diagnostics")]
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::shadow::{CardSpan, Shadow};

const DEFAULT_MIN_MB: u64 = 64;
const DEFAULT_HOT_LIFE: u8 = 64;
const DEFAULT_SWEEP_LEN: usize = 128;

fn parse_min_mb(raw: Option<&str>) -> Option<u64> {
    let Some(raw) = raw else {
        return Some(DEFAULT_MIN_MB);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Some(DEFAULT_MIN_MB);
    }
    match trimmed.parse::<u64>() {
        Ok(0) => None,
        Ok(mb) => Some(mb),
        Err(_) => Some(DEFAULT_MIN_MB),
    }
}

/// Minimum copy size (bytes) eligible for lazy card compare, if enabled.
pub(super) fn min() -> Option<u64> {
    static MIN: OnceLock<Option<u64>> = OnceLock::new();
    *MIN.get_or_init(|| {
        let raw = std::env::var("VICTORY_LAZY_COMPARE_MB").ok();
        let mb = parse_min_mb(raw.as_deref())?;
        tracing::info!(
            mb,
            hot = hot_life(),
            sweep = sweep_len(),
            "large card copies use lazy hot/forced/sweep compare (VICTORY_LAZY_COMPARE_MB)"
        );
        Some(mb << 20)
    })
}

fn hot_life() -> u8 {
    static N: OnceLock<u8> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_LAZY_HOT")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|&n| n > 0)
            .unwrap_or(DEFAULT_HOT_LIFE)
    })
}

fn sweep_len() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_LAZY_SWEEP")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(DEFAULT_SWEEP_LEN)
    })
}

fn parse_narrow(raw: Option<&str>) -> bool {
    raw.is_none_or(|v| v.trim() != "0")
}

/// Whether in-flight shader writes against lazy card copies narrow read/card-step
/// blocking checks to pieces found written lately (`VICTORY_LAZY_NARROW=0` disables).
pub(super) fn narrow() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("VICTORY_LAZY_NARROW").ok();
        let on = min().is_some() && parse_narrow(raw.as_deref());
        if on {
            tracing::info!("in-flight writes to large card copies narrow blocking to hot pieces (VICTORY_LAZY_NARROW)");
        }
        on
    })
}

/// Appends merged title-address ranges within `[from, to)` for pieces of `shadow`
/// currently marked hot.
pub(super) fn hot_within(shadow: &Shadow, from: usize, to: usize, out: &mut Vec<(usize, usize)>) {
    let start = shadow.span().0 as usize;
    let len = shadow.span().1 as usize;
    let (lo, hi) = (from.max(start) - start, to.min(start + len).saturating_sub(start));
    if lo >= hi {
        return;
    }
    let (first, last) = (shadow.card_piece_of(lo), shadow.card_piece_of(hi - 1));
    let states = STATES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = states.as_ref().and_then(|s| s.get(&shadow.id())) else {
        return;
    };
    for piece in first..=last {
        if state.hot.get(piece as usize).is_some_and(|&h| h > 0) {
            let (a, b) = piece_offsets(shadow, piece);
            let (a, b) = (a.max(lo) + start, b.min(hi) + start);
            match out.last_mut() {
                Some(last) if last.0 <= a && last.1 >= a => last.1 = last.1.max(b),
                _ => out.push((a, b)),
            }
        }
    }
}

/// Whether `shadow` uses lazy compare.
pub(super) fn on(shadow: &Shadow) -> bool {
    min().is_some_and(|min| shadow.span().1 >= min)
}

#[derive(Default)]
struct State {
    /// Compares remaining while each piece stays hot after a detected write.
    hot: Vec<u8>,
    /// Whether each piece was skipped since its last compare.
    pending: Vec<bool>,
    /// Whether a pending piece was uploaded and must be forced into the next compare.
    forced: Vec<bool>,
    /// Rolling index into pieces for background cold-piece sweeps.
    cursor: usize,
}

impl State {
    fn sized(&mut self, pieces: usize) {
        if self.hot.len() < pieces {
            self.hot.resize(pieces, 0);
            self.pending.resize(pieces, false);
            self.forced.resize(pieces, false);
        }
    }

    fn hold_back_pieces(&mut self, runs: impl IntoIterator<Item = (u32, u32)>) -> Vec<u32> {
        let mut kept = Vec::new();
        for (first, pieces) in runs {
            for piece in first..first + pieces {
                let p = piece as usize;
                if self.pending.get(p).copied().unwrap_or(false) {
                    self.forced[p] = true;
                } else {
                    kept.push(piece);
                }
            }
        }
        kept
    }

    fn select_range(&mut self, first: u32, pieces: u32) -> (Vec<(u32, u32)>, u64, u64) {
        let mut out: Vec<(u32, u32)> = Vec::new();
        let (mut now, mut left) = (0u64, 0u64);
        for i in 0..pieces {
            let p = (first + i) as usize;
            let Some(&hot) = self.hot.get(p) else {
                continue;
            };
            if hot > 0 || self.forced[p] {
                self.pending[p] = false;
                self.forced[p] = false;
                now += 1;
                match out.last_mut() {
                    Some(last) if last.1 == i => last.1 = i + 1,
                    _ => out.push((i, i + 1)),
                }
            } else {
                self.pending[p] = true;
                left += 1;
            }
        }
        (out, now, left)
    }

    fn sweep_pieces(&mut self, sweep_limit: usize) -> (Vec<u32>, u64, u64) {
        let n = self.pending.len();
        let mut out = Vec::new();
        for p in 0..n {
            if self.forced[p] {
                self.forced[p] = false;
                self.pending[p] = false;
                out.push(p as u32);
            }
        }
        let forced_count = out.len() as u64;
        let (mut taken, mut looked) = (0, 0);
        while taken < sweep_limit && looked < n {
            let p = self.cursor % n.max(1);
            self.cursor = (p + 1) % n.max(1);
            looked += 1;
            if self.pending[p] {
                self.pending[p] = false;
                out.push(p as u32);
                taken += 1;
            }
        }
        (out, forced_count, taken as u64)
    }

    fn record_found(&mut self, first: u32, pieces: u32, life: u8, flagged: impl Fn(u32) -> bool) -> (u64, u64) {
        let (mut hits, mut late) = (0u64, 0u64);
        for i in 0..pieces {
            let p = (first + i) as usize;
            let Some(hot) = self.hot.get_mut(p) else {
                continue;
            };
            if flagged(i) {
                if *hot == 0 {
                    late += 1;
                }
                *hot = life;
                hits += 1;
            } else {
                *hot = hot.saturating_sub(1);
            }
        }
        (hits, late)
    }
}

static STATES: Mutex<Option<HashMap<u64, State>>> = Mutex::new(None);

#[cfg(feature = "diagnostics")]
/// Counters since the previous summary line: `[hot_or_forced, forced_sweep, swept, left_out, found, late, frames]`.
static STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Records one presented frame for periodic lazy-compare diagnostics summaries.
pub(super) fn presented() {
    #[cfg(feature = "diagnostics")]
    if min().is_some() {
        STATS[6].fetch_add(1, Ordering::Relaxed);
    }
}

/// Removes tracked lazy-compare state for a destroyed `Shadow` so `STATES` stays bounded.
pub(crate) fn forget(shadow_id: u64) {
    let mut states = STATES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = states.as_mut() {
        map.remove(&shadow_id);
    }
}

#[cfg(test)]
pub(crate) fn has_state(shadow_id: u64) -> bool {
    STATES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|map| map.contains_key(&shadow_id))
}

#[cfg(test)]
pub(crate) fn insert_test_state(shadow: &Shadow) {
    with(shadow, |_| {});
}

fn with<R>(shadow: &Shadow, f: impl FnOnce(&mut State) -> R) -> R {
    let pieces = pieces_of(shadow);
    let mut states = STATES.lock().unwrap_or_else(|e| e.into_inner());
    let state = states.get_or_insert_with(HashMap::new).entry(shadow.id()).or_default();
    state.sized(pieces);
    f(state)
}

fn pieces_of(shadow: &Shadow) -> usize {
    let len = shadow.span().1 as usize;
    if len == 0 { 0 } else { shadow.card_piece_of(len - 1) as usize + 1 }
}

fn piece_offsets(shadow: &Shadow, piece: u32) -> (usize, usize) {
    let full = shadow.card_run(0, usize::MAX);
    shadow.card_piece(&full, piece - full.first)
}

fn runs_of(shadow: &Shadow, pieces: &[u32]) -> Vec<CardSpan> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < pieces.len() {
        let mut j = i + 1;
        while j < pieces.len() && pieces[j] == pieces[j - 1] + 1 {
            j += 1;
        }
        let lo = piece_offsets(shadow, pieces[i]).0;
        let hi = piece_offsets(shadow, pieces[j - 1]).1;
        if lo < hi {
            out.push(shadow.card_run(lo, hi));
        }
        i = j;
    }
    out
}

/// Filters post-upload hash runs so pending pieces force a compare instead of overwriting
/// hashes before prior GPU writes can be checked.
pub(super) fn hold_back(shadow: &Shadow, runs: Vec<CardSpan>) -> Vec<CardSpan> {
    let mut kept = with(shadow, |state| {
        state.hold_back_pieces(runs.iter().map(|r| (r.first, r.pieces)))
    });
    kept.sort_unstable();
    kept.dedup();
    runs_of(shadow, &kept)
}

/// Selects contiguous `[i0, i1)` piece runs in `span` to compare immediately and marks cold
/// unforced pieces pending.
pub(super) fn select(shadow: &Shadow, span: &CardSpan) -> Vec<(u32, u32)> {
    let (out, now, left) = with(shadow, |state| state.select_range(span.first, span.pieces));
    #[cfg(feature = "diagnostics")]
    {
        STATS[0].fetch_add(now, Ordering::Relaxed);
        STATS[3].fetch_add(left, Ordering::Relaxed);
    }
    let _ = (now, left);
    out
}

/// Drains forced pending pieces and up to `sweep_len()` rolling pending pieces into contiguous spans.
pub(super) fn sweep(shadow: &Shadow) -> Vec<CardSpan> {
    let (mut pieces, forced, taken) = with(shadow, |state| state.sweep_pieces(sweep_len()));
    #[cfg(feature = "diagnostics")]
    {
        STATS[1].fetch_add(forced, Ordering::Relaxed);
        STATS[2].fetch_add(taken, Ordering::Relaxed);
    }
    let _ = (forced, taken);
    pieces.sort_unstable();
    pieces.dedup();
    runs_of(shadow, &pieces)
}

/// Updates hotness counters from a completed lazy compare span.
pub(super) fn found(shadow: &Shadow, span: &CardSpan, flagged: impl Fn(u32) -> bool) {
    let life = hot_life();
    let (hits, late) = with(shadow, |state| state.record_found(span.first, span.pieces, life, flagged));
    #[cfg(feature = "diagnostics")]
    {
        STATS[4].fetch_add(hits, Ordering::Relaxed);
        STATS[5].fetch_add(late, Ordering::Relaxed);
        log();
    }
    let _ = (hits, late);
}

#[cfg(feature = "diagnostics")]
fn log() {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    if last.is_some_and(|t| now.duration_since(t).as_secs() < 5) {
        return;
    }
    let first = last.is_none();
    *last = Some(now);
    if first {
        return;
    }
    let [hot, forced, swept, left, found, late, frames] = std::array::from_fn(|i| STATS[i].swap(0, Ordering::Relaxed));
    let hot_now: usize = STATES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(0, |s| s.values().map(|s| s.hot.iter().filter(|&&h| h > 0).count()).sum());
    let per = |n: u64| n as f64 / frames.max(1) as f64;
    let lazily = per(hot + forced + swept);
    let fully = per(hot + left);
    tracing::info!(
        "lazy compares (VICTORY_LAZY_COMPARE_MB), per frame over {frames} frames: {lazily:.0} pieces compared lazily \
         ({:.0} hot/forced, {:.0} forced outside, {:.0} swept) where {fully:.0} would have been compared fully; \
         {:.1} found written, {:.1} late; {hot_now} hot pieces now",
        per(hot),
        per(forced),
        per(swept),
        per(found),
        per(late),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switches_default_on_and_honor_zero_kill_switch() {
        assert_eq!(parse_min_mb(None), Some(DEFAULT_MIN_MB));
        assert_eq!(parse_min_mb(Some("")), Some(DEFAULT_MIN_MB));
        assert_eq!(parse_min_mb(Some("invalid")), Some(DEFAULT_MIN_MB));
        assert_eq!(parse_min_mb(Some("32")), Some(32));
        assert_eq!(parse_min_mb(Some("0")), None);
        assert_eq!(parse_min_mb(Some(" 0 ")), None);

        assert!(parse_narrow(None));
        assert!(parse_narrow(Some("")));
        assert!(parse_narrow(Some("1")));
        assert!(!parse_narrow(Some("0")));
        assert!(!parse_narrow(Some(" 0 ")));
    }

    #[test]
    fn cold_pending_hold_back_forces_select_and_clears_state() {
        let mut s = State::default();
        s.sized(6);

        // First selection marks all cold pieces pending and schedules nothing.
        let (sel, now, left) = s.select_range(0, 4);
        assert!(sel.is_empty());
        assert_eq!((now, left), (0, 4));
        assert_eq!(&s.pending[..4], &[true, true, true, true]);

        // Pieces 1 and 5 uploaded: piece 1 is pending so hold_back forces it and excludes it from
        // immediate re-hash; piece 5 wasn't pending so it stays in `kept`.
        let kept = s.hold_back_pieces([(1, 1), (5, 1)]);
        assert_eq!(kept, vec![5]);
        assert!(s.forced[1]);
        assert!(!s.forced[5]);

        // Next select includes forced piece 1 and clears its pending/forced flags.
        let (sel2, now2, left2) = s.select_range(0, 4);
        assert_eq!(sel2, vec![(1, 2)]);
        assert_eq!((now2, left2), (1, 3));
        assert!(!s.pending[1]);
        assert!(!s.forced[1]);
    }

    #[test]
    fn sweep_wraps_cursor_and_drains_forced_pieces() {
        let mut s = State::default();
        s.sized(5);
        s.pending = vec![true, false, true, true, true];
        s.forced[4] = true;
        s.cursor = 3;

        // First sweep drains forced piece 4, takes piece 3 and wraps around to piece 0 (limit=2).
        let (batch1, forced1, swept1) = s.sweep_pieces(2);
        assert_eq!(forced1, 1);
        assert_eq!(swept1, 2);
        assert_eq!(batch1, vec![4, 3, 0]);
        assert_eq!(s.cursor, 1);

        // Second sweep finishes remaining pending piece 2.
        let (batch2, forced2, swept2) = s.sweep_pieces(2);
        assert_eq!(forced2, 0);
        assert_eq!(swept2, 1);
        assert_eq!(batch2, vec![2]);
        assert!(s.pending.iter().all(|&p| !p));
    }

    #[test]
    fn found_refreshes_flagged_hotness_and_decays_clean_pieces() {
        let mut s = State::default();
        s.sized(3);
        s.hot[0] = 2;

        // Piece 0 clean -> decays 2 -> 1; Piece 2 cold -> flagged -> becomes hot (life=3) and late=1.
        let (hits, late) = s.record_found(0, 3, 3, |i| i == 2);
        assert_eq!((hits, late), (1, 1));
        assert_eq!(s.hot, vec![1, 0, 3]);

        // Unflagged compares decay piece 0 to 0 and piece 2 to 2; piece 2 stays hot -> late=0 on hit.
        let (hits2, late2) = s.record_found(0, 3, 3, |i| i == 2);
        assert_eq!((hits2, late2), (1, 0));
        assert_eq!(s.hot, vec![0, 0, 3]);
    }

    #[test]
    fn forget_removes_shadow_entry_without_disturbing_peers() {
        const ID_A: u64 = u64::MAX - 101;
        const ID_B: u64 = u64::MAX - 102;
        forget(ID_A);
        {
            let mut states = STATES.lock().unwrap_or_else(|e| e.into_inner());
            let map = states.get_or_insert_with(HashMap::new);
            let mut a = State::default();
            a.sized(4);
            let mut b = State::default();
            b.sized(2);
            map.insert(ID_A, a);
            map.insert(ID_B, b);
        }
        assert!(has_state(ID_A) && has_state(ID_B));
        forget(ID_A);
        assert!(!has_state(ID_A));
        assert!(has_state(ID_B));
        forget(ID_B);
        assert!(!has_state(ID_B));
    }
}
