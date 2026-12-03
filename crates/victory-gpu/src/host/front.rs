//! Per-list incremental front-refresh folding ([`FrontAcc`], [`ListFront`])
//! and submission-wide join ([`join_keys_with`], [`join_fronts`]).
//!
//! Ported from `ReTerryDavis/ReVIctory` (`ad297b1`, GPL-3.0) and adapted to
//! preserve disjoint-run splitting (`span_envelope` / `span_gap`).

use super::*;

/// Whether per-list incremental front-refresh folding is enabled
/// (`VICTORY_LIST_FRONTS`, on by default; `0`: rescan all list steps on
/// `victory-submit`).
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIST_FRONTS").is_none_or(|v| v != "0"))
}

/// Incremental [`ListFront`] accumulator maintained on [`Deferred`] during
/// parallel command-list recording (`defer_refresh`, `defer_gpu_write`,
/// `defer_texture`), avoiding O(steps) rescanning on `victory-submit`.
pub(super) struct FrontAcc {
    /// Per-copy pre-write span `(key, from, to, written)`:
    /// - `(key, usize::MAX, 0, true)`: written before any refresh;
    /// - `(key, from, to, written)`: single merged run `[from, to)`;
    /// - `(key, usize::MAX, usize::MAX, written)`: spilled into `copies_extra`.
    copies: Vec<(usize, usize, usize, bool)>,
    copies_at: ByCopy<usize>,
    copies_last: usize,
    copies_extra: Vec<(usize, usize, usize)>,
    /// Per-copy all-refresh span `(shadow, from, to)`:
    /// - `(shadow, from, to)`: single merged run `[from, to)`;
    /// - `(shadow, usize::MAX, usize::MAX)`: spilled into `whole_extra`.
    whole: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    whole_at: ByCopy<usize>,
    whole_last: usize,
    whole_extra: Vec<(usize, usize, usize)>,
    textures: Vec<std::sync::Arc<crate::texture::Staging>>,
    /// Set if refreshes were spliced after a `GpuWrite`; falls back to
    /// [`list_front`].
    pub(super) dirty: bool,
}

impl Default for FrontAcc {
    fn default() -> Self {
        Self {
            copies: Vec::new(),
            copies_at: ByCopy::default(),
            copies_last: usize::MAX,
            copies_extra: Vec::new(),
            whole: Vec::new(),
            whole_at: ByCopy::default(),
            whole_last: usize::MAX,
            whole_extra: Vec::new(),
            textures: Vec::new(),
            dirty: false,
        }
    }
}

impl FrontAcc {
    #[inline]
    pub(super) fn on_refresh(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, from: usize, len: usize) {
        self.on_refresh_inner(shadow, from, len, false, span_envelope(), span_gap());
    }

    /// Folds a refresh spliced before any `GpuWrite` in the list, updating the
    /// pre-write span in `copies` even if a later `GpuWrite` already set `c.3`.
    #[inline]
    pub(super) fn on_refresh_before_write(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, from: usize, len: usize) {
        self.on_refresh_inner(shadow, from, len, true, span_envelope(), span_gap());
    }

    #[inline]
    fn on_refresh_inner(
        &mut self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        from: usize,
        len: usize,
        before_write: bool,
        envelope: bool,
        gap: usize,
    ) {
        if self.dirty || len == 0 {
            return;
        }
        let to = from + len;
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        let wi = if self
            .whole
            .get(self.whole_last)
            .is_some_and(|w| std::sync::Arc::as_ptr(&w.0) as usize == key)
        {
            self.whole_last
        } else {
            *self.whole_at.entry(key).or_insert_with(|| {
                self.whole.push((shadow.clone(), usize::MAX, 0));
                self.whole.len() - 1
            })
        };
        self.whole_last = wi;
        let w = &mut self.whole[wi];
        if w.1 == usize::MAX && w.2 == 0 {
            (w.1, w.2) = (from, to);
        } else if w.1 == usize::MAX {
            if self.whole_extra.last() != Some(&(wi, from, to)) {
                self.whole_extra.push((wi, from, to));
            }
        } else if envelope || (from <= w.2.saturating_add(gap) && w.1 <= to.saturating_add(gap)) {
            (w.1, w.2) = (w.1.min(from), w.2.max(to));
        } else {
            self.whole_extra.push((wi, w.1, w.2));
            self.whole_extra.push((wi, from, to));
            (w.1, w.2) = (usize::MAX, usize::MAX);
        }

        let ci = if self.copies.get(self.copies_last).is_some_and(|c| c.0 == key) {
            self.copies_last
        } else {
            *self.copies_at.entry(key).or_insert_with(|| {
                self.copies.push((key, usize::MAX, 0, false));
                self.copies.len() - 1
            })
        };
        self.copies_last = ci;
        let c = &mut self.copies[ci];
        if before_write || !c.3 {
            if c.1 == usize::MAX && c.2 == 0 {
                (c.1, c.2) = (from, to);
            } else if c.1 == usize::MAX {
                if self.copies_extra.last() != Some(&(ci, from, to)) {
                    self.copies_extra.push((ci, from, to));
                }
            } else if envelope || (from <= c.2.saturating_add(gap) && c.1 <= to.saturating_add(gap)) {
                (c.1, c.2) = (c.1.min(from), c.2.max(to));
            } else {
                self.copies_extra.push((ci, c.1, c.2));
                self.copies_extra.push((ci, from, to));
                (c.1, c.2) = (usize::MAX, usize::MAX);
            }
        }
    }

    #[inline]
    pub(super) fn on_gpu_write(&mut self, key: usize) {
        if self.dirty {
            return;
        }
        let ci = if self.copies.get(self.copies_last).is_some_and(|c| c.0 == key) {
            self.copies_last
        } else {
            *self.copies_at.entry(key).or_insert_with(|| {
                self.copies.push((key, usize::MAX, 0, false));
                self.copies.len() - 1
            })
        };
        self.copies_last = ci;
        self.copies[ci].3 = true;
    }

    #[inline]
    pub(super) fn on_texture(&mut self, staging: &std::sync::Arc<crate::texture::Staging>) {
        if !self.dirty {
            self.textures.push(staging.clone());
        }
    }

    pub(super) fn clear(&mut self, max_cap: usize, target: usize) {
        fn clamp_vec<T>(v: &mut Vec<T>, max_cap: usize, target: usize) {
            v.clear();
            if v.capacity() > max_cap {
                v.shrink_to(target);
            }
        }
        clamp_vec(&mut self.copies, max_cap, target);
        self.copies_at.clear();
        if self.copies_at.capacity() > max_cap {
            self.copies_at.shrink_to(target);
        }
        self.copies_last = usize::MAX;
        clamp_vec(&mut self.copies_extra, max_cap, target);
        clamp_vec(&mut self.whole, max_cap, target);
        self.whole_at.clear();
        if self.whole_at.capacity() > max_cap {
            self.whole_at.shrink_to(target);
        }
        self.whole_last = usize::MAX;
        clamp_vec(&mut self.whole_extra, max_cap, target);
        clamp_vec(&mut self.textures, max_cap, target);
        self.dirty = false;
    }

    pub(super) fn to_front(&self, steps: &[Step], textures: bool) -> ListFront {
        self.to_front_with(steps, textures, span_envelope(), span_gap())
    }

    fn to_front_with(&self, steps: &[Step], textures: bool, envelope: bool, gap: usize) -> ListFront {
        if self.dirty {
            return list_front_with(steps, textures, envelope, gap);
        }
        let mut copies = self.copies.clone();
        if !self.copies_extra.is_empty() {
            let orig_written: Vec<bool> = copies.iter().map(|c| c.3).collect();
            let mut extra = self.copies_extra.clone();
            let mut spilled: Vec<(usize, usize, usize, bool)> = Vec::new();
            let mut last_spilled_for: ByCopy<usize> = ByCopy::default();
            flush_spilled_runs(&mut extra, gap, |ci, a, b, first| {
                let key = copies[ci].0;
                let written = orig_written[ci];
                if first {
                    copies[ci] = (key, a, b, written);
                } else {
                    if let Some(prev_idx) = last_spilled_for.insert(ci, spilled.len()) {
                        spilled[prev_idx].3 = false;
                    } else {
                        copies[ci].3 = false;
                    }
                    spilled.push((key, a, b, written));
                }
            });
            copies.extend(spilled);
        }
        let mut whole = self.whole.clone();
        if !self.whole_extra.is_empty() {
            let mut extra = self.whole_extra.clone();
            let mut spilled = Vec::new();
            flush_spilled_runs(&mut extra, gap, |wi, a, b, first| {
                if first {
                    (whole[wi].1, whole[wi].2) = (a, b);
                } else {
                    spilled.push((whole[wi].0.clone(), a, b));
                }
            });
            whole.extend(spilled);
        }
        ListFront {
            copies,
            whole,
            textures: if textures { self.textures.clone() } else { Vec::new() },
        }
    }
}

/// One list's folded part of [`front_spans`] and [`Batch::copy_spans`].
#[derive(Default)]
pub(super) struct ListFront {
    /// Per-copy pre-write spans in first-touch order (with any disjoint runs
    /// beyond `span_gap` appended as additional entries and `written` carried
    /// on the last entry of that copy in this list).
    pub(super) copies: Vec<(usize, usize, usize, bool)>,
    /// Per-copy all-refresh spans in first-refresh order (with any disjoint
    /// runs beyond `span_gap` appended as additional entries).
    pub(super) whole: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    /// Staged textures to refresh, in order.
    pub(super) textures: Vec<std::sync::Arc<crate::texture::Staging>>,
}

/// Folds a list's steps into a [`ListFront`] in a single pass (fallback when
/// [`FrontAcc::dirty`] is set).
fn list_front_with(steps: &[Step], textures: bool, envelope: bool, gap: usize) -> ListFront {
    let mut acc = FrontAcc::default();
    for step in steps {
        match step {
            Step::Refresh(shadow, from, len) => acc.on_refresh_inner(shadow, *from, *len, false, envelope, gap),
            Step::GpuWrite(shadow, ..) => acc.on_gpu_write(std::sync::Arc::as_ptr(shadow) as usize),
            Step::Texture(staging) if textures => acc.on_texture(staging),
            _ => {}
        }
    }
    acc.to_front_with(&[], textures, envelope, gap)
}

/// Collects a [`ListFront`] from a single list.
pub(super) fn collect_one(list: &HostList) -> ListFront {
    let textures = wide_textures();
    let mut deferred = list.deferred();
    if deferred.front.dirty {
        let steps = deferred.steps();
        list_front_with(steps, textures, span_envelope(), span_gap())
    } else {
        deferred.front.to_front(&deferred.steps_raw, textures)
    }
}

/// Collects [`ListFront`]s for every list in `runs`.
pub(super) fn collect(runs: &[&HostList]) -> Vec<ListFront> {
    runs.iter().map(|list| collect_one(list)).collect()
}

/// [`front_spans_with`] of the lists whose parts are `lists`, a new part of
/// the submission beginning at each of `parts`: the same spans, in the same
/// order.
pub(super) fn join_keys_with<'a>(
    lists: impl Iterator<Item = &'a [(usize, usize, usize, bool)]>,
    parts: &[usize],
    envelope: bool,
    gap: usize,
) -> Vec<(usize, usize, usize)> {
    let lists: Vec<&[(usize, usize, usize, bool)]> = lists.collect();
    let room = lists.iter().map(|l| l.len()).max().unwrap_or(0);
    let mut at: ByCopy<usize> = ByCopy::with_capacity_and_hasher(room, Default::default());
    let mut spans: Vec<(usize, usize, usize)> = Vec::with_capacity(room);
    let mut extra: Vec<(usize, usize, usize)> = Vec::new();
    let mut given: Vec<u32> = Vec::with_capacity(room);
    let mut part = 1u32;
    for (n, copies) in lists.into_iter().enumerate() {
        if parts.contains(&n) {
            part += 1;
        }
        for &(key, from, to, written) in copies {
            let i = *at.entry(key).or_insert_with(|| {
                spans.push((key, usize::MAX, 0));
                given.push(0);
                spans.len() - 1
            });
            if given[i] != part && from < to {
                let span = &mut spans[i];
                if span.1 == usize::MAX && span.2 == 0 {
                    (span.1, span.2) = (from, to);
                } else if span.1 == usize::MAX {
                    if extra.last() != Some(&(i, from, to)) {
                        extra.push((i, from, to));
                    }
                } else if envelope || (from <= span.2.saturating_add(gap) && span.1 <= to.saturating_add(gap)) {
                    (span.1, span.2) = (span.1.min(from), span.2.max(to));
                } else {
                    extra.push((i, span.1, span.2));
                    extra.push((i, from, to));
                    (span.1, span.2) = (usize::MAX, usize::MAX);
                }
            }
            if written {
                given[i] = part;
            }
        }
    }
    if !extra.is_empty() {
        let mut spilled = Vec::new();
        flush_spilled_runs(&mut extra, gap, |i, a, b, first| {
            if first {
                (spans[i].1, spans[i].2) = (a, b);
            } else {
                spilled.push((spans[i].0, a, b));
            }
        });
        spans.extend(spilled);
    }
    spans.retain(|s| s.1 < s.2);
    spans
}

/// [`join_keys_with`] of the lists' fronts, resolved to their `Shadow` handles.
pub(super) fn join_fronts(fronts: &[ListFront], parts: &[usize]) -> Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> {
    let most = fronts.iter().map(|f| f.whole.len()).sum();
    let mut shadows: ByCopy<std::sync::Arc<crate::shadow::Shadow>> = ByCopy::with_capacity_and_hasher(most, Default::default());
    for front in fronts {
        for (shadow, ..) in &front.whole {
            shadows.entry(std::sync::Arc::as_ptr(shadow) as usize).or_insert_with(|| shadow.clone());
        }
    }
    let spans = join_keys_with(fronts.iter().map(|f| f.copies.as_slice()), parts, span_envelope(), span_gap());
    let mut out = Vec::with_capacity(spans.len());
    out.extend(spans.into_iter().filter_map(|(key, from, to)| Some((shadows.get(&key)?.clone(), from, to))));
    out
}

#[cfg(test)]
mod tests {
    use super::{FrontAcc, Step, Touch, front_spans_with, join_keys_with, list_front_with};
    use crate::shadow::Shadow;
    use std::sync::Arc;

    /// Folds one list's `Touch` sequence into `ListFront::copies` form, matching
    /// `FrontAcc` for both `envelope = true` and `envelope = false`.
    fn fold_touches(touches: impl Iterator<Item = Touch>, envelope: bool, gap: usize) -> Vec<(usize, usize, usize, bool)> {
        let mut at: super::ByCopy<usize> = super::ByCopy::default();
        let mut copies: Vec<(usize, usize, usize, bool)> = Vec::new();
        let mut extra: Vec<(usize, usize, usize)> = Vec::new();
        let mut last = usize::MAX;
        for touch in touches {
            let (key, range) = match touch {
                Touch::Refresh(key, from, to) if from < to => (key, Some((from, to))),
                Touch::Write(key) => (key, None),
                _ => continue,
            };
            let i = if copies.get(last).is_some_and(|c| c.0 == key) {
                last
            } else {
                *at.entry(key).or_insert_with(|| {
                    copies.push((key, usize::MAX, 0, false));
                    copies.len() - 1
                })
            };
            last = i;
            let c = &mut copies[i];
            match range {
                Some((from, to)) if !c.3 => {
                    if c.1 == usize::MAX && c.2 == 0 {
                        (c.1, c.2) = (from, to);
                    } else if c.1 == usize::MAX {
                        if extra.last() != Some(&(i, from, to)) {
                            extra.push((i, from, to));
                        }
                    } else if envelope || (from <= c.2.saturating_add(gap) && c.1 <= to.saturating_add(gap)) {
                        (c.1, c.2) = (c.1.min(from), c.2.max(to));
                    } else {
                        extra.push((i, c.1, c.2));
                        extra.push((i, from, to));
                        (c.1, c.2) = (usize::MAX, usize::MAX);
                    }
                }
                Some(_) => {}
                None => c.3 = true,
            }
        }
        if !extra.is_empty() {
            let orig_written: Vec<bool> = copies.iter().map(|c| c.3).collect();
            let mut spilled: Vec<(usize, usize, usize, bool)> = Vec::new();
            let mut last_spilled_for: super::ByCopy<usize> = super::ByCopy::default();
            super::flush_spilled_runs(&mut extra, gap, |ci, a, b, first| {
                let key = copies[ci].0;
                let written = orig_written[ci];
                if first {
                    copies[ci] = (key, a, b, written);
                } else {
                    if let Some(prev_idx) = last_spilled_for.insert(ci, spilled.len()) {
                        spilled[prev_idx].3 = false;
                    } else {
                        copies[ci].3 = false;
                    }
                    spilled.push((key, a, b, written));
                }
            });
            copies.extend(spilled);
        }
        copies
    }

    fn run_random_equivalence(envelope: bool, gap: usize) {
        let mut seed = if envelope { 0x9e37_79b9_u64 } else { 0x517c_c1b7_2722_0a95_u64 };
        let mut next = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        for _ in 0..3000 {
            let lists = 1 + next(8);
            let copies = 1 + next(6);
            let mut parts = Vec::new();
            let mut whole: Vec<Touch> = Vec::new();
            let mut folds = Vec::new();
            for n in 0..lists {
                if n > 0 && next(4) == 0 {
                    parts.push(n);
                    whole.push(Touch::Part);
                }
                let mut mine: Vec<Touch> = Vec::new();
                for _ in 0..next(12) {
                    let key = 0x1000 * (1 + next(copies));
                    if next(5) == 0 {
                        mine.push(Touch::Write(key));
                        whole.push(Touch::Write(key));
                    } else {
                        // Mix close and distant offsets so disjoint-run spilling triggers.
                        let base = next(4) * 200;
                        let from = base + next(40);
                        let to = from + 1 + next(30);
                        mine.push(Touch::Refresh(key, from, to));
                        whole.push(Touch::Refresh(key, from, to));
                    }
                }
                folds.push(fold_touches(mine.into_iter(), envelope, gap));
            }
            let want = front_spans_with(whole.into_iter(), envelope, gap);
            let got = join_keys_with(folds.iter().map(|f| f.as_slice()), &parts, envelope, gap);
            assert_eq!(got, want, "envelope={envelope} gap={gap} parts={parts:?}");
        }
    }

    /// Random submissions of lists (refreshes and shaders' writes of a few
    /// copies, new parts now and then): each list folded on its own and the
    /// folds joined in order give what the whole submission's touches give,
    /// span for span, in the same order.
    #[test]
    fn lists_folded_apart_and_joined_give_the_submissions_spans_envelope() {
        run_random_equivalence(true, 0);
    }

    /// Same equivalence with disjoint-run preservation (`envelope = false`)
    /// where distant refreshes on the same copy spill beyond `gap`.
    #[test]
    fn lists_folded_apart_and_joined_give_the_submissions_spans_disjoint() {
        run_random_equivalence(false, 64);
    }

    /// `FrontAcc` incremental accumulation (including `on_refresh_before_write`,
    /// disjoint-run spilling, `dirty` fallback, and `clear`) matches
    /// single-pass `list_front_with`.
    #[test]
    fn front_acc_matches_list_front_and_handles_before_write_and_dirty() {
        let mut backing_a = vec![0u8; 4096];
        let mut backing_b = vec![0u8; 4096];
        let sa = Shadow::unbacked(0x10000, backing_a.as_mut_ptr(), 4096, false);
        let sb = Shadow::unbacked(0x20000, backing_b.as_mut_ptr(), 4096, false);
        let ka = Arc::as_ptr(&sa) as usize;
        let kb = Arc::as_ptr(&sb) as usize;

        // 1. Disjoint refreshes before write + refresh after write on `sa`,
        //    plus a spliced before-write refresh on `sa` after `on_gpu_write`.
        let mut acc = FrontAcc::default();
        acc.on_refresh_inner(&sa, 0x10000, 64, false, false, 64);
        acc.on_refresh_inner(&sa, 0x10400, 64, false, false, 64);
        acc.on_gpu_write(ka);
        // After write: updates `whole` only, NOT `copies`.
        acc.on_refresh_inner(&sa, 0x10800, 64, false, false, 64);
        // Spliced before write: updates BOTH `whole` and `copies`.
        acc.on_refresh_inner(&sa, 0x10020, 64, true, false, 64);
        acc.on_refresh_inner(&sb, 0x20000, 128, false, false, 64);

        let steps = vec![
            Step::Refresh(sa.clone(), 0x10020, 64),
            Step::Refresh(sa.clone(), 0x10000, 64),
            Step::Refresh(sa.clone(), 0x10400, 64),
            Step::GpuWrite(sa.clone(), 0x10000, 64),
            Step::Refresh(sa.clone(), 0x10800, 64),
            Step::Refresh(sb.clone(), 0x20000, 128),
        ];

        let got = acc.to_front_with(&steps, false, false, 64);
        let want = list_front_with(&steps, false, false, 64);
        assert_eq!(got.copies, want.copies);
        let got_whole: Vec<_> = got.whole.iter().map(|(s, a, b)| (Arc::as_ptr(s) as usize, *a, *b)).collect();
        let want_whole: Vec<_> = want.whole.iter().map(|(s, a, b)| (Arc::as_ptr(s) as usize, *a, *b)).collect();
        assert_eq!(got_whole, want_whole);
        // `sa` pre-write spans must NOT include 0x10800..0x10840 (which came after GpuWrite),
        // and the written flag must be on `sa`'s last entry.
        assert_eq!(
            got.copies,
            vec![(ka, 0x10000, 0x10060, false), (kb, 0x20000, 0x20080, false), (ka, 0x10400, 0x10440, true)]
        );

        // 2. Dirty flag forces fallback to `list_front_with(&steps)`.
        acc.dirty = true;
        let from_dirty = acc.to_front_with(&steps, false, false, 64);
        assert_eq!(from_dirty.copies, want.copies);

        // 3. Clear resets dirty flag and all accumulated state.
        acc.clear(64, 16);
        assert!(!acc.dirty);
        let empty = acc.to_front_with(&[], false, false, 64);
        assert!(empty.copies.is_empty());
        assert!(empty.whole.is_empty());
        assert!(empty.textures.is_empty());
    }
}
