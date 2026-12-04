//! Per-frame BLAS build throttling, scratch lease pooling, VRAM budget LRU
//! eviction, and GPU instance-VA remap table generation.
//!
//! References: `TrustNo1-Coder/Darner` (`crates/darner-gpu/src/hwrt.rs`, GPL-3.0).

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;

use super::sanitize::OwnedBuild;

/// Minimum scratch/work lease buffer bucket (64 KiB).
pub(super) const LEASE_MIN: u64 = 64 << 10;

/// Maximum spare pooled bytes kept between command-list resets (256 MiB).
pub(super) const LEASE_SPARE: u64 = 256 << 20;

/// Maximum fence-retired BLAS buffer bytes pooled for rebuild reuse (128 MiB).
pub(super) const AS_POOL_SPARE: u64 = 128 << 20;

/// Maximum fence-retired TLAS buffer bytes pooled separately so BLAS eviction
/// does not wipe warm TLAS buffers (32 MiB).
pub(super) const TLAS_POOL_SPARE: u64 = 32 << 20;

/// Sentinel value for `last_feedback_frame` before any LRU feedback has been sampled.
pub(super) const NO_FEEDBACK_FRAME: u64 = u64::MAX;

/// TLAS LRU feedback sampling cadence when at/above 70% VRAM budget or when
/// evicted BLASes exist (prime/odd, coprime to 2/3/4/6; ~17 samples per 120-frame keep window).
pub(super) const FEEDBACK_ACTIVE_INTERVAL: u64 = 7;

/// TLAS LRU feedback sampling cadence when comfortably below 70% VRAM budget
/// with zero evicted BLASes (prime/odd, coprime to 2/3/4/6; ~9 samples per 120-frame keep window).
pub(super) const FEEDBACK_IDLE_INTERVAL: u64 = 13;

/// Cadence (in TLAS builds) for copying GPU remap stats to the readback buffer.
pub(super) const STATS_READBACK_INTERVAL: u64 = 600;

/// Pool of device-local scratch/instance/work buffers keyed by power-of-two size.
/// A leased piece belongs exclusively to one list until `HostList::reset` returns it.
pub(super) struct LeasePool<T> {
    free: Vec<(u64, T)>,
    pub(super) free_bytes: u64,
}

impl<T> LeasePool<T> {
    pub(super) const fn new() -> Self {
        Self {
            free: Vec::new(),
            free_bytes: 0,
        }
    }

    /// Power-of-two bucket size for `bytes`.
    pub(super) fn bucket(bytes: u64) -> u64 {
        bytes.max(LEASE_MIN).next_power_of_two()
    }

    /// Takes a free buffer of size `bucket` if available.
    pub(super) fn take(&mut self, bucket: u64) -> Option<T> {
        let i = self.free.iter().rposition(|(b, _)| *b == bucket)?;
        let (b, piece) = self.free.swap_remove(i);
        self.free_bytes -= b;
        Some(piece)
    }

    /// Returns a buffer of size `bucket`, or hands it back to drop if the pool is full.
    pub(super) fn give(&mut self, bucket: u64, piece: T) -> Option<T> {
        if self.free_bytes + bucket > LEASE_SPARE {
            return Some(piece);
        }
        self.free_bytes += bucket;
        self.free.push((bucket, piece));
        None
    }

    /// Drains all idle pooled buffers under host memory pressure.
    pub(super) fn drain_all(&mut self) -> Vec<T> {
        self.free_bytes = 0;
        self.free.drain(..).map(|(_, piece)| piece).collect()
    }
}

/// Pool of fence-retired acceleration structure buffers reused to avoid
/// per-frame `CreateCommittedResource` calls without mutating live AS buffers.
pub(super) struct AsPool<T> {
    free: Vec<(u64, T)>,
    pub(super) free_bytes: u64,
    cap: u64,
}

impl<T> AsPool<T> {
    pub(super) const fn new() -> Self {
        Self::with_cap(AS_POOL_SPARE)
    }

    pub(super) const fn with_cap(cap: u64) -> Self {
        Self {
            free: Vec::new(),
            free_bytes: 0,
            cap,
        }
    }

    /// Takes the smallest free buffer in `[need, need * 2]` if available.
    pub(super) fn take_fit(&mut self, need: u64) -> Option<(u64, T)> {
        let max = need.saturating_mul(2);
        let best = self
            .free
            .iter()
            .enumerate()
            .filter(|(_, (b, _))| *b >= need && *b <= max)
            .min_by_key(|(_, (b, _))| *b)
            .map(|(i, _)| i)?;
        let (b, piece) = self.free.swap_remove(best);
        self.free_bytes -= b;
        Some((b, piece))
    }

    /// Stores a fence-retired buffer up to `self.cap`, returning `Some(piece)`
    /// to drop immediately if over the cap.
    pub(super) fn give(&mut self, size: u64, piece: T) -> Option<T> {
        if size == 0 || size > self.cap || self.free_bytes.saturating_add(size) > self.cap {
            return Some(piece);
        }
        self.free_bytes += size;
        self.free.push((size, piece));
        None
    }

    /// Empties pooled AS buffers under VRAM budget pressure.
    pub(super) fn drain(&mut self) -> Vec<T> {
        self.free_bytes = 0;
        self.free.drain(..).map(|(_, p)| p).collect()
    }
}

const GIB: u64 = 1 << 30;
/// Default BLAS cache budgets by effective adapter VRAM tier when
/// `VICTORY_HW_RT_BLAS_BUDGET_MB` is unset.
pub(super) const BLAS_BUDGET_DEFAULT_LOW: u64 = 512 << 20;
pub(super) const BLAS_BUDGET_DEFAULT_MID: u64 = 768 << 20;
pub(super) const BLAS_BUDGET_DEFAULT_HIGH: u64 = 1536 << 20;
pub(super) const BLAS_BUDGET_DEFAULT_ULTRA: u64 = 2048 << 20;
pub(super) const BLAS_EVICT_DOWN_TO: u64 = 90;
pub(super) const BLAS_KEEP_FRAMES: u64 = 120;
pub(super) const BLAS_EVICT_PER_FRAME: usize = 512;
pub(super) const FEEDBACK_LOST_FRAMES: u64 = 600;
pub(super) const BUDGET_LOOK_FRAMES: u64 = 300;

/// Parses `VICTORY_HW_RT_BLAS_BUDGET_MB`:
/// - `None` (unset, empty, or invalid) selects the automatic VRAM-tier default.
/// - `Some(0)` explicitly disables BLAS eviction.
/// - `Some(bytes)` overrides the budget with `mb << 20` bytes (saturating).
pub(super) fn parse_blas_budget_override(raw: Option<&str>) -> Option<u64> {
    let s = raw?.trim();
    if s.is_empty() {
        return None;
    }
    s.parse::<u64>().ok().map(|mb| mb.saturating_mul(1 << 20))
}

/// Computes the default BLAS cache budget from adapter dedicated VRAM and
/// DXGI local budget bytes when `VICTORY_HW_RT_BLAS_BUDGET_MB` is unset:
/// - `<= 8 GiB` (or unknown): `512 MiB`
/// - `9-12 GiB`: `768 MiB`
/// - `13-16 GiB`: `1536 MiB`
/// - `> 16 GiB`: `2048 MiB`
pub(super) fn blas_budget_for_vram(
    dedicated_bytes: Option<u64>,
    local_budget_bytes: Option<u64>,
) -> u64 {
    let effective = match (
        dedicated_bytes.filter(|&b| b > 0),
        local_budget_bytes.filter(|&b| b > 0),
    ) {
        (Some(d), Some(l)) => Some(d.min(l)),
        (Some(d), None) => Some(d),
        (None, Some(l)) => Some(l),
        (None, None) => None,
    };
    match effective {
        None => BLAS_BUDGET_DEFAULT_LOW,
        Some(v) if v <= 8 * GIB => BLAS_BUDGET_DEFAULT_LOW,
        Some(v) if v <= 12 * GIB => BLAS_BUDGET_DEFAULT_MID,
        Some(v) if v <= 16 * GIB => BLAS_BUDGET_DEFAULT_HIGH,
        Some(_) => BLAS_BUDGET_DEFAULT_ULTRA,
    }
}

/// Resolves the active BLAS cache budget in bytes.
///
/// - `override_bytes == Some(0)` disables BLAS eviction (explicit opt-out).
/// - `override_bytes == Some(n)` uses the explicit byte budget.
/// - `override_bytes == None` derives a safe budget from adapter/local VRAM.
pub(super) fn resolve_blas_budget(
    override_bytes: Option<u64>,
    dedicated_bytes: Option<u64>,
    local_budget_bytes: Option<u64>,
) -> u64 {
    match override_bytes {
        Some(bytes) => bytes,
        None => blas_budget_for_vram(dedicated_bytes, local_budget_bytes),
    }
}

/// Lifetime BLAS memory accounting (active vs fence-retired bytes).
#[derive(Default)]
pub(super) struct Ledger {
    pub(super) alive: AtomicU64,
    pub(super) freed: AtomicU64,
    pub(super) freed_evicted: AtomicU64,
}

/// Tracks one host BLAS allocation until every lookup-table, TLAS, and in-flight
/// table reference drops past its fence.
pub(super) struct BlasMemory {
    bytes: u64,
    pub(super) evicted: AtomicBool,
    ledger: &'static Ledger,
}

impl BlasMemory {
    pub(super) fn new(bytes: u64, ledger: &'static Ledger) -> Self {
        ledger.alive.fetch_add(bytes, Ordering::Relaxed);
        Self {
            bytes,
            evicted: AtomicBool::new(false),
            ledger,
        }
    }
}

impl Drop for BlasMemory {
    fn drop(&mut self) {
        self.ledger.alive.fetch_sub(self.bytes, Ordering::Relaxed);
        self.ledger.freed.fetch_add(self.bytes, Ordering::Relaxed);
        if self.evicted.load(Ordering::Relaxed) {
            self.ledger
                .freed_evicted
                .fetch_add(self.bytes, Ordering::Relaxed);
        }
    }
}

/// Snapshot of a resident BLAS for LRU eviction decisions.
pub(super) struct LiveBlas {
    pub(super) keys: Vec<u64>,
    pub(super) bytes: u64,
}

/// Normalizes a cached recipe into a standalone full-build `Arc<OwnedBuild>` for `key`,
/// stripping `PERFORM_UPDATE`, `source_va`, and `postbuild`. When the recipe is already
/// normalized, reuses the existing `Arc` without cloning.
fn normalize_recipe(key: u64, recipe: Arc<OwnedBuild>) -> Arc<OwnedBuild> {
    let update_flag =
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32;
    if recipe.dest_va == key
        && (recipe.flags & update_flag) == 0
        && recipe.source_va == 0
        && recipe.postbuild.is_empty()
    {
        return recipe;
    }
    let mut owned = (*recipe).clone();
    owned.dest_va = key;
    owned.flags &= !update_flag;
    owned.source_va = 0;
    owned.postbuild.clear();
    Arc::new(owned)
}

/// LRU tracker and rebuild-recipe store for host BLAS eviction & re-streaming.
pub(super) struct BlasLru {
    keep: u64,
    last: HashMap<u64, u64>,
    pub(super) recipes: HashMap<u64, Arc<OwnedBuild>>,
    pub(super) evicted: HashMap<u64, Arc<OwnedBuild>>,
    in_flight: BTreeMap<u32, u64>,
    stamp: u32,
    wanted: HashSet<u64>,
    pub(super) rebuilding: HashSet<u64>,
}

impl BlasLru {
    pub(super) fn new(keep: u64) -> Self {
        Self {
            keep,
            last: HashMap::new(),
            recipes: HashMap::new(),
            evicted: HashMap::new(),
            in_flight: BTreeMap::new(),
            stamp: 0,
            wanted: HashSet::new(),
            rebuilding: HashSet::new(),
        }
    }

    /// Records the title's latest build recipe for `b` at `frame` via cheap `Arc::clone`.
    /// Returns `true` if `b.dest_va` was previously in `evicted` (now removed).
    pub(super) fn asked(&mut self, b: &Arc<OwnedBuild>, frame: u64) -> bool {
        let key = b.dest_va;
        self.last.insert(key, frame);
        let was_evicted = self.evicted.remove(&key).is_some();
        self.recipes.insert(key, Arc::clone(b));
        was_evicted
    }

    /// Records `dest` as a copy of `src` at `frame`, sharing its rebuild recipe via `Arc`.
    /// When `resident` is `false` (for example, copying from an evicted source), the
    /// recipe is placed in `evicted` so TLAS feedback schedules a rebuild.
    /// Returns `true` if `self.evicted` membership for `dest` changed.
    pub(super) fn copied(&mut self, dest: u64, src: u64, frame: u64, resident: bool) -> bool {
        let recipe = self
            .recipes
            .get(&src)
            .or_else(|| self.evicted.get(&src))
            .cloned();
        let removed_evicted = self.evicted.remove(&dest).is_some();
        self.recipes.remove(&dest);
        let mut inserted_evicted = false;
        if let Some(r) = recipe {
            if resident {
                self.recipes.insert(dest, r);
            } else {
                self.evicted.insert(dest, r);
                inserted_evicted = true;
            }
        }
        self.last.insert(dest, frame);
        removed_evicted || inserted_evicted
    }

    /// Drops tracking for console VAs whose title memory was freed.
    /// Returns `true` if any key was removed from `self.evicted`.
    pub(super) fn forget(&mut self, gone: impl Fn(u64) -> bool) -> bool {
        self.last.retain(|&k, _| !gone(k));
        self.recipes.retain(|&k, _| !gone(k));
        let before = self.evicted.len();
        self.evicted.retain(|&k, _| !gone(k));
        let evicted_changed = self.evicted.len() != before;
        self.rebuilding.retain(|&k| !gone(k));
        self.wanted.retain(|&k| !gone(k));
        evicted_changed
    }

    /// Allocates a non-zero feedback stamp for a TLAS build submitted at `frame`.
    pub(super) fn submit(&mut self, frame: u64) -> u32 {
        loop {
            self.stamp = self.stamp.wrapping_add(1);
            if self.stamp != 0 && !self.in_flight.contains_key(&self.stamp) {
                break;
            }
        }
        self.in_flight.insert(self.stamp, frame);
        self.stamp
    }

    /// Applies GPU instance feedback from a completed TLAS build.
    pub(super) fn complete(&mut self, stamp: u32, used: impl IntoIterator<Item = u64>) {
        let Some(frame) = self.in_flight.remove(&stamp) else {
            return;
        };
        for key in used {
            if key == 0 {
                continue;
            }
            let last = self.last.entry(key).or_insert(frame);
            *last = (*last).max(frame);
            if self.evicted.contains_key(&key) && !self.rebuilding.contains(&key) {
                self.wanted.insert(key);
            }
        }
    }

    fn horizon(&mut self, now: u64) -> u64 {
        self.in_flight
            .retain(|_, &mut f| f.saturating_add(FEEDBACK_LOST_FRAMES) > now);
        self.in_flight
            .values()
            .copied()
            .min()
            .map_or(now, |f| f.min(now))
    }

    /// Selects oldest-used resident BLAS indices exceeding budget (up to `excess` / `most`).
    pub(super) fn victims(
        &mut self,
        now: u64,
        live: &[LiveBlas],
        excess: u64,
        most: usize,
        skip: impl Fn(u64) -> bool,
    ) -> Vec<usize> {
        let horizon = self.horizon(now);
        let mut old: Vec<(u64, usize)> = live
            .iter()
            .enumerate()
            .filter(|(_, b)| !b.keys.is_empty())
            .filter(|(_, b)| b.keys.iter().all(|k| self.recipes.contains_key(k) && !skip(*k)))
            .filter_map(|(i, b)| {
                let last = b
                    .keys
                    .iter()
                    .map(|k| self.last.get(k).copied().unwrap_or(0))
                    .max()
                    .unwrap_or(0);
                (last.saturating_add(self.keep) <= horizon).then_some((last, i))
            })
            .collect();
        old.sort_unstable();
        let mut out = Vec::new();
        let mut freed = 0u64;
        for (_, i) in old {
            if freed >= excess || out.len() >= most {
                break;
            }
            freed = freed.saturating_add(live[i].bytes);
            out.push(i);
        }
        out
    }

    /// Moves `key`'s recipe from live to evicted state so future TLAS references can rebuild it.
    pub(super) fn evict(&mut self, key: u64) {
        if let Some(recipe) = self.recipes.remove(&key) {
            self.evicted.insert(key, recipe);
        }
    }

    /// Removes `key` from `evicted`, normalizes its recipe for a full rebuild, and restores
    /// it to `recipes` (used when a copy targets an evicted source).
    pub(super) fn take_evicted(&mut self, key: u64) -> Option<Arc<OwnedBuild>> {
        let recipe = normalize_recipe(key, self.evicted.remove(&key)?);
        self.recipes.insert(key, Arc::clone(&recipe));
        self.rebuilding.remove(&key);
        Some(recipe)
    }

    /// Drains evicted BLAS keys referenced by recent TLAS builds.
    pub(super) fn take_wanted(&mut self) -> Vec<(u64, Arc<OwnedBuild>)> {
        let wanted = std::mem::take(&mut self.wanted);
        let mut out = Vec::with_capacity(wanted.len());
        for key in wanted {
            if let Some(raw) = self.evicted.remove(&key) {
                let recipe = normalize_recipe(key, raw);
                self.rebuilding.insert(key);
                self.recipes.insert(key, Arc::clone(&recipe));
                out.push((key, recipe));
            }
        }
        out
    }
}

/// Whether a TLAS build on `frame` should allocate & read back an LRU feedback
/// buffer (`g_used`), throttled by elapsed frames since `last_feedback_frame`
/// with prime/odd intervals (coprime to 2/3/4/6) so alternating-frame TLASes
/// cannot phase-lock while all TLASes built on the same sampled frame still report.
pub(super) fn should_sample_feedback(
    frame: u64,
    last_feedback_frame: u64,
    budget: u64,
    alive_bytes: u64,
    has_evicted: bool,
) -> bool {
    if budget == 0 {
        return false;
    }
    if last_feedback_frame == NO_FEEDBACK_FRAME || frame == last_feedback_frame {
        return true;
    }
    let interval = if has_evicted || alive_bytes.saturating_mul(10) >= budget.saturating_mul(7) {
        FEEDBACK_ACTIVE_INTERVAL
    } else {
        FEEDBACK_IDLE_INTERVAL
    };
    frame.saturating_sub(last_feedback_frame) >= interval
}

/// Monotonically records `frame` as the most recent LRU feedback sample frame.
pub(super) fn record_feedback_frame(last_feedback_frame: &AtomicU64, frame: u64) {
    let mut cur = last_feedback_frame.load(Ordering::Relaxed);
    loop {
        if cur != NO_FEEDBACK_FRAME && cur >= frame {
            return;
        }
        match last_feedback_frame.compare_exchange_weak(
            cur,
            frame,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => return,
            Err(actual) => cur = actual,
        }
    }
}

/// Whether TLAS build `tlas_n` (1-based) should copy remap counters from GPU
/// `pool.stats` into `stats_rb` and emit a periodic info log.
pub(super) fn should_read_stats(tlas_n: u64) -> bool {
    tlas_n <= 5 || tlas_n.is_multiple_of(STATS_READBACK_INTERVAL)
}

/// Extracts console BLAS keys whose remap slot equals `stamp`.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn marked(marks: &[u32], stamp: u32, slots: &[u64]) -> Vec<u64> {
    marks
        .iter()
        .zip(slots)
        .filter(|&(&m, &k)| m == stamp && k != 0)
        .map(|(_, &k)| k)
        .collect()
}

/// Extracts console BLAS keys whose remap slot equals `stamp` from chunked key slices.
pub(super) fn marked_chunked<'a>(
    marks: &[u32],
    stamp: u32,
    chunks: impl Iterator<Item = &'a [u64]>,
) -> Vec<u64> {
    let mut out = Vec::new();
    let mut base = 0usize;
    for keys in chunks {
        if base >= marks.len() {
            break;
        }
        let n = keys.len().min(marks.len() - base);
        for (&m, &k) in marks[base..base + n].iter().zip(&keys[..n]) {
            if m == stamp && k != 0 {
                out.push(k);
            }
        }
        base += keys.len();
    }
    out
}

pub(super) const BUILDS_PER_FRAME: u32 = 256;
pub(super) const BUILD_BYTES_PER_FRAME: u64 = 64 << 20;
pub(super) const REFITS_PER_FRAME: u32 = 2048;
pub(super) const CHUNK_BUILDS: usize = 64;
pub(super) const CHUNK_BYTES: u64 = 16 << 20;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum BlasJob {
    Build,
    Rehydrate,
    Refit,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Caps {
    pub(super) builds: u32,
    pub(super) bytes: u64,
    pub(super) refits: u32,
}

pub(super) const CAPS: Caps = Caps {
    builds: BUILDS_PER_FRAME,
    bytes: BUILD_BYTES_PER_FRAME,
    refits: REFITS_PER_FRAME,
};

/// Per-frame BLAS build & refit admission budget to prevent GPU TDR hangs on streaming bursts.
#[derive(Debug)]
pub(super) struct Budget {
    caps: Caps,
    frame: u64,
    builds: u32,
    bytes: u64,
    refits: u32,
    pub(super) deferred: u32,
}

impl Budget {
    pub(super) fn new(caps: Caps) -> Self {
        Self {
            caps,
            frame: u64::MAX,
            builds: 0,
            bytes: 0,
            refits: 0,
            deferred: 0,
        }
    }

    pub(super) fn roll(&mut self, frame: u64) -> Option<(u32, u32)> {
        if frame == self.frame {
            return None;
        }
        let ended = (self.frame != u64::MAX).then_some((self.builds, self.deferred));
        *self = Self {
            frame,
            ..Self::new(self.caps)
        };
        ended
    }

    pub(super) fn admit(&mut self, job: BlasJob, bytes: u64) -> bool {
        let fits = match job {
            BlasJob::Refit => self.refits < self.caps.refits,
            _ => {
                self.builds == 0
                    || (self.builds < self.caps.builds
                        && self.bytes.saturating_add(bytes) <= self.caps.bytes)
            }
        };
        if fits {
            self.force(job, bytes);
        }
        fits
    }

    pub(super) fn force(&mut self, job: BlasJob, bytes: u64) {
        if job == BlasJob::Refit {
            self.refits += 1;
        } else {
            self.builds += 1;
            self.bytes = self.bytes.saturating_add(bytes);
        }
    }
}

struct Waiting<T> {
    item: T,
    job: BlasJob,
    bytes: u64,
}

/// Ordered FIFO backlog of deferred BLAS build requests keyed by destination console VA.
pub(super) struct Backlog<T> {
    order: VecDeque<u64>,
    items: HashMap<u64, Waiting<T>>,
}

impl<T> Backlog<T> {
    pub(super) fn new() -> Self {
        Self {
            order: VecDeque::new(),
            items: HashMap::new(),
        }
    }

    pub(super) fn len(&self) -> usize {
        self.items.len()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub(super) fn contains(&self, key: u64) -> bool {
        self.items.contains_key(&key)
    }

    pub(super) fn keys(&self) -> impl Iterator<Item = u64> + '_ {
        self.order.iter().copied()
    }

    pub(super) fn push(&mut self, key: u64, item: T, job: BlasJob, bytes: u64) -> bool {
        if let Some(w) = self.items.get_mut(&key) {
            *w = Waiting { item, job, bytes };
            return false;
        }
        self.order.push_back(key);
        self.items.insert(key, Waiting { item, job, bytes });
        true
    }

    pub(super) fn remove(&mut self, key: u64) -> Option<(T, BlasJob, u64)> {
        let w = self.items.remove(&key)?;
        self.order.retain(|&k| k != key);
        Some((w.item, w.job, w.bytes))
    }

    pub(super) fn take(&mut self, budget: &mut Budget) -> Vec<(u64, T, BlasJob)> {
        let mut out = Vec::new();
        let (mut builds_stopped, mut refits_stopped) = (false, false);
        let mut kept = VecDeque::with_capacity(self.order.len());
        while let Some(key) = self.order.pop_front() {
            if builds_stopped && refits_stopped {
                kept.push_back(key);
                continue;
            }
            let (job, bytes) = match self.items.get(&key) {
                Some(w) => (w.job, w.bytes),
                None => continue,
            };
            let stopped = if job == BlasJob::Refit {
                &mut refits_stopped
            } else {
                &mut builds_stopped
            };
            if !*stopped && budget.admit(job, bytes) {
                if let Some(w) = self.items.remove(&key) {
                    out.push((key, w.item, job));
                }
            } else {
                *stopped = true;
                kept.push_back(key);
            }
        }
        self.order = kept;
        out
    }

    pub(super) fn retain(&mut self, keep: impl Fn(u64) -> bool) -> usize {
        let before = self.items.len();
        self.items.retain(|&k, _| keep(k));
        let items = &self.items;
        self.order.retain(|k| items.contains_key(k));
        before - self.items.len()
    }
}

/// Splits `bytes` into contiguous chunk ranges bounded by item count and byte total.
pub(super) fn chunks(bytes: &[u64], most: usize, most_bytes: u64) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let (mut start, mut sum) = (0usize, 0u64);
    for (i, &b) in bytes.iter().enumerate() {
        if i > start && (i - start >= most || sum.saturating_add(b) > most_bytes) {
            out.push(start..i);
            start = i;
            sum = 0;
        }
        sum = sum.saturating_add(b);
    }
    if start < bytes.len() {
        out.push(start..bytes.len());
    }
    out
}

#[inline]
pub(super) fn hash_u64(va: u64) -> u32 {
    let lo = va as u32;
    let hi = (va >> 32) as u32;
    let mut h = lo ^ hi.wrapping_mul(0x9e37_79b9);
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    h
}

/// Chooses a power-of-two remap table capacity with hysteresis around `current_cap`
/// so steady-state BLAS counts near a power-of-two boundary do not repeatedly resize
/// and invalidate the GPU-resident table.
pub(super) fn choose_table_cap(approx_blas: usize, current_cap: u32) -> u32 {
    let min_cap = ((approx_blas + 1024) * 2).next_power_of_two().max(4096) as u32;
    if current_cap >= 4096 && current_cap.is_power_of_two() {
        let fits_current = approx_blas + 1024 <= (current_cap as usize * 5) / 8;
        let not_too_sparse = current_cap <= 4096 || approx_blas >= (current_cap as usize) / 8;
        if fits_current && not_too_sparse {
            return current_cap;
        }
    }
    min_cap
}

/// Outcome of [`BlasHashTable::upsert`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct UpsertResult {
    pub(super) slot: u32,
    /// `true` when the `[console_va, host_va]` bytes in `entries[slot]` changed.
    pub(super) entry_changed: bool,
}

/// Incremental linear-probing remap table matching [`REMAP_HLSL`]'s 64-step probe loop.
/// Supports O(1) in-place updates and backshift deletion without tombstones.
#[derive(Default)]
pub(super) struct BlasHashTable {
    pub(super) cap: u32,
    pub(super) entries: Vec<[u64; 2]>,
    pub(super) count: usize,
}

impl BlasHashTable {
    pub(super) fn new(cap: u32) -> Self {
        debug_assert!(cap >= 64 && cap.is_power_of_two());
        Self {
            cap,
            entries: vec![[0u64, 0u64]; cap as usize],
            count: 0,
        }
    }

    pub(super) fn clear(&mut self, cap: u32) {
        debug_assert!(cap >= 64 && cap.is_power_of_two());
        self.cap = cap;
        self.count = 0;
        if self.entries.len() == cap as usize {
            self.entries.fill([0u64, 0u64]);
        } else {
            self.entries = vec![[0u64, 0u64]; cap as usize];
        }
    }

    #[inline]
    fn limit(&self) -> usize {
        (self.cap as usize * 3) / 4
    }

    /// Inserts or updates `(key, host)` within 64 linear-probe steps.
    /// Returns `None` if `key == 0` or the table is at load limit / probe chain saturated.
    pub(super) fn upsert(&mut self, key: u64, host: u64) -> Option<UpsertResult> {
        if key == 0 || self.cap == 0 {
            return None;
        }
        let mask = (self.cap - 1) as usize;
        let limit = self.limit();
        let mut slot = (hash_u64(key) as usize) & mask;
        for _ in 0..64 {
            let cur_key = self.entries[slot][0];
            if cur_key == key {
                let entry_changed = self.entries[slot][1] != host;
                self.entries[slot][1] = host;
                return Some(UpsertResult {
                    slot: slot as u32,
                    entry_changed,
                });
            }
            if cur_key == 0 {
                if self.count >= limit {
                    return None;
                }
                self.entries[slot] = [key, host];
                self.count += 1;
                return Some(UpsertResult {
                    slot: slot as u32,
                    entry_changed: true,
                });
            }
            slot = (slot + 1) & mask;
        }
        None
    }

    /// Removes `key` via circular backshift deletion so probe chains stay contiguous
    /// and probe distances only decrease (`< 64` invariant preserved).
    /// Appends `(from_slot, to_slot)` moves in order to `moves` and returns the final
    /// cleared slot index if `key` was present.
    pub(super) fn remove(&mut self, key: u64, moves: &mut Vec<(u32, u32)>) -> Option<u32> {
        if key == 0 || self.cap == 0 {
            return None;
        }
        let mask = (self.cap - 1) as usize;
        let mut slot = (hash_u64(key) as usize) & mask;
        let mut found = None;
        for _ in 0..64 {
            let cur_key = self.entries[slot][0];
            if cur_key == 0 {
                return None;
            }
            if cur_key == key {
                found = Some(slot);
                break;
            }
            slot = (slot + 1) & mask;
        }
        let mut hole = found?;
        let mut cur = (hole + 1) & mask;
        loop {
            let cur_entry = self.entries[cur];
            if cur_entry[0] == 0 {
                self.entries[hole] = [0, 0];
                self.count -= 1;
                return Some(hole as u32);
            }
            let home = (hash_u64(cur_entry[0]) as usize) & mask;
            let dist_cur = cur.wrapping_sub(home) & mask;
            let dist_hole = hole.wrapping_sub(home) & mask;
            if dist_hole < dist_cur {
                self.entries[hole] = cur_entry;
                moves.push((cur as u32, hole as u32));
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }
    }
}

/// Builds a linear-probing remap table (`[console_va, host_va]`) of `cap` power-of-two slots.
/// Entries in `waiting` emit `host_va = 0` so [`REMAP_HLSL`] zeroes `InstanceMask`.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn table_entries(
    cap: u32,
    live: &[(u64, u64)],
    waiting: &HashSet<u64>,
) -> (Vec<[u64; 2]>, Vec<usize>) {
    let mut table = BlasHashTable::new(cap);
    let mut named = Vec::new();
    for (i, &(key, host)) in live.iter().enumerate() {
        if key == 0 {
            continue;
        }
        if waiting.contains(&key) {
            table.upsert(key, 0);
        } else if table.upsert(key, host).is_some() {
            named.push(i);
        }
    }
    for &key in waiting {
        if key != 0 {
            // `upsert` is a no-op if `key` was already inserted above as `[key, 0]`,
            // eliminating the duplicate `known: HashSet<u64>` allocation.
            table.upsert(key, 0);
        }
    }
    (table.entries, named)
}

/// GPU compute shader that incrementally scatter-patches (`mode == 1`) or full-copies
/// (`mode == 2`) the persistent GPU-resident BLAS remap table from a small upload patch buffer.
/// `mode == 0` exits immediately so unchanged TLAS builds write only a 16-byte header on CPU.
pub(super) const PATCH_TABLE_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), SRV(t0), UAV(u0)"

cbuffer Params : register(b0) {
    uint cap;
    uint stride;
    uint _pad0;
    uint _pad1;
};
ByteAddressBuffer g_patch : register(t0);
RWByteAddressBuffer g_table : register(u0);

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void patch_table(uint3 tid : SV_DispatchThreadID) {
    uint2 hdr = g_patch.Load2(0);
    uint mode = hdr.x;
    uint count = hdr.y;
    if (mode == 0u || count == 0u) {
        return;
    }
    if (mode == 1u) {
        [loop]
        for (uint i = tid.x; i < count; i += stride) {
            uint off = 16u + i * 20u;
            uint slot = g_patch.Load(off);
            if (slot < cap) {
                uint4 kv = g_patch.Load4(off + 4u);
                g_table.Store4(slot * 16u, kv);
            }
        }
    } else {
        uint limit = min(count, cap);
        [loop]
        for (uint i = tid.x; i < limit; i += stride) {
            uint4 kv = g_patch.Load4(16u + i * 16u);
            g_table.Store4(i * 16u, kv);
        }
    }
}
"#;

/// GPU compute shader that rewrites `D3D12_RAYTRACING_INSTANCE_DESC::AccelerationStructure`
/// (`+0x38`) from console BLAS GPU VA to host DXR BLAS GPU VA and masks missing/waiting BLASes.
pub(super) const REMAP_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), SRV(t0), SRV(t1), UAV(u0), UAV(u1), UAV(u2)"

cbuffer Params : register(b0) {
    uint num_instances;
    uint table_mask;
    uint src_bias;
    // Stamp (non-zero when sampling LRU feedback; 0 skips `g_used` writes).
    uint stamp;
};
ByteAddressBuffer g_src : register(t0);
ByteAddressBuffer g_table : register(t1);
RWByteAddressBuffer g_dst : register(u0);
RWByteAddressBuffer g_stats : register(u1);
RWByteAddressBuffer g_used : register(u2);

uint hash_u64(uint lo, uint hi) {
    uint h = lo ^ (hi * 0x9e3779b9u);
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}

groupshared uint gs_matched;

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void remap(uint3 tid : SV_DispatchThreadID, uint gtid : SV_GroupIndex) {
    if (gtid == 0) {
        gs_matched = 0;
    }
    GroupMemoryBarrierWithGroupSync();

    uint idx = tid.x;
    if (idx < num_instances) {
        uint src_off = src_bias + idx * 64;
        uint dst_off = idx * 64;

        uint4 d0 = g_src.Load4(src_off + 0);
        uint4 d1 = g_src.Load4(src_off + 16);
        uint4 d2 = g_src.Load4(src_off + 32);
        uint4 d3 = g_src.Load4(src_off + 48);

        uint c_lo = d3.z;
        uint c_hi = d3.w;
        uint h_lo = 0;
        uint h_hi = 0;
        bool found = false;
        bool not_ready = false;

        if ((c_lo | c_hi) != 0) {
            uint slot = hash_u64(c_lo, c_hi) & table_mask;
            [loop]
            for (uint step = 0; step < 64; ++step) {
                uint at = (slot + step) & table_mask;
                uint4 entry = g_table.Load4(at * 16);
                if ((entry.x | entry.y) == 0) {
                    break;
                }
                if (entry.x == c_lo && entry.y == c_hi) {
                    if (stamp != 0u) {
                        g_used.Store(at * 4, stamp);
                    }
                    h_lo = entry.z;
                    h_hi = entry.w;
                    found = (h_lo | h_hi) != 0;
                    not_ready = !found;
                    break;
                }
            }
        }

        if (found) {
            d3.z = h_lo;
            d3.w = h_hi;
            uint dummy;
            InterlockedAdd(gs_matched, 1, dummy);
        } else {
            // Zero InstanceMask (high 8 bits of d3.x) and VA so hardware traversal skips safely.
            d3.x &= 0x00FFFFFFu;
            d3.z = 0;
            d3.w = 0;
            if (not_ready) {
                uint seen;
                g_stats.InterlockedAdd(16, 1, seen);
            } else if ((c_lo | c_hi) != 0) {
                uint prev;
                g_stats.InterlockedAdd(4, 1, prev);
                if (prev == 0) {
                    g_stats.Store2(8, uint2(c_lo, c_hi));
                }
            }
        }

        g_dst.Store4(dst_off + 0, d0);
        g_dst.Store4(dst_off + 16, d1);
        g_dst.Store4(dst_off + 32, d2);
        g_dst.Store4(dst_off + 48, d3);
    }

    GroupMemoryBarrierWithGroupSync();
    if (gtid == 0 && gs_matched != 0) {
        uint dummy;
        g_stats.InterlockedAdd(0, gs_matched, dummy);
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::sanitize::OwnedGeometry;

    #[derive(PartialEq, Eq, Debug)]
    enum Remap {
        Host(u64),
        NotReady,
        Missing,
    }

    fn remap_lookup(entries: &[[u64; 2]], key: u64) -> Remap {
        let mask = entries.len() - 1;
        let slot = (hash_u64(key) as usize) & mask;
        for step in 0..64 {
            let e = entries[(slot + step) & mask];
            if e[0] == 0 {
                break;
            }
            if e[0] == key {
                return if e[1] != 0 {
                    Remap::Host(e[1])
                } else {
                    Remap::NotReady
                };
            }
        }
        Remap::Missing
    }

    const SMALL: Caps = Caps {
        builds: 2,
        bytes: 100,
        refits: 3,
    };

    fn order(taken: Vec<(u64, u64, BlasJob)>) -> Vec<u64> {
        taken.into_iter().map(|(k, _, _)| k).collect()
    }

    fn blas(dest: u64, flags: u32) -> Arc<OwnedBuild> {
        Arc::new(OwnedBuild {
            dest_va: dest,
            source_va: dest,
            is_tlas: false,
            is_rehydrate: false,
            flags,
            num_descs: 1,
            instance_descs_va: 0,
            geometries: vec![OwnedGeometry::Aabbs {
                flags: 0,
                count: 1,
                start_address: 0x1000,
                stride: 24,
            }],
            postbuild: vec![(0x2000, 0)],
        })
    }

    fn live(keys: &[u64]) -> Vec<LiveBlas> {
        keys.iter()
            .map(|&k| LiveBlas {
                keys: vec![k],
                bytes: 100,
            })
            .collect()
    }

    fn keys_of(live: &[LiveBlas], picked: Vec<usize>) -> Vec<u64> {
        picked.into_iter().map(|i| live[i].keys[0]).collect()
    }

    #[test]
    fn waiting_builds_go_oldest_first_and_none_waits_for_ever() {
        let mut budget = Budget::new(SMALL);
        let mut q: Backlog<u64> = Backlog::new();
        for k in 1..=5 {
            q.push(k, k, BlasJob::Build, 10);
        }
        budget.roll(1);
        assert_eq!(order(q.take(&mut budget)), [1, 2]);
        assert!(!q.push(4, 40, BlasJob::Rehydrate, 10));
        q.push(6, 6, BlasJob::Build, 10);
        assert_eq!(order(q.take(&mut budget)), Vec::<u64>::new());
        budget.roll(2);
        let taken = q.take(&mut budget);
        assert_eq!(
            taken.iter().map(|t| (t.0, t.1)).collect::<Vec<_>>(),
            [(3, 3), (4, 40)]
        );
        budget.roll(3);
        assert_eq!(order(q.take(&mut budget)), [5, 6]);
        assert_eq!(q.len(), 0);
    }

    #[test]
    fn one_build_past_the_byte_cap_still_goes_alone_and_none_passes_it() {
        let mut budget = Budget::new(SMALL);
        let mut q: Backlog<u64> = Backlog::new();
        q.push(1, 1, BlasJob::Build, 10);
        q.push(2, 2, BlasJob::Build, 1_000);
        q.push(3, 3, BlasJob::Build, 1);
        budget.roll(1);
        assert_eq!(order(q.take(&mut budget)), [1]);
        budget.roll(2);
        assert_eq!(order(q.take(&mut budget)), [2]);
        budget.roll(3);
        assert_eq!(order(q.take(&mut budget)), [3]);
    }

    #[test]
    fn refits_have_their_own_budget_and_order() {
        let mut budget = Budget::new(SMALL);
        let mut q: Backlog<u64> = Backlog::new();
        for k in 1..=3 {
            q.push(k, k, BlasJob::Build, 10);
        }
        for k in 10..=14 {
            q.push(k, k, BlasJob::Refit, 0);
        }
        budget.roll(1);
        assert_eq!(order(q.take(&mut budget)), [1, 2, 10, 11, 12]);
        budget.roll(2);
        assert_eq!(order(q.take(&mut budget)), [3, 13, 14]);
        assert_eq!(budget.roll(3), Some((1, 0)));
    }

    #[test]
    fn a_freed_structure_stops_waiting() {
        let mut q: Backlog<u64> = Backlog::new();
        for k in [0x100, 0x200, 0x300] {
            q.push(k, k, BlasJob::Build, 1);
        }
        assert_eq!(q.retain(|k| k != 0x200), 1);
        assert_eq!(q.keys().collect::<Vec<_>>(), [0x100, 0x300]);
        assert!(q.remove(0x100).is_some());
        assert_eq!(q.keys().collect::<Vec<_>>(), [0x300]);
    }

    #[test]
    fn instances_of_a_blas_not_built_yet_are_masked_never_given_its_old_structure() {
        let live = [(0x1000, 0xA000), (0x2000, 0xB000)];
        let waiting: HashSet<u64> = [0x2000, 0x3000].into_iter().collect();
        let (table, named) = table_entries(4096, &live, &waiting);
        assert_eq!(remap_lookup(&table, 0x1000), Remap::Host(0xA000));
        assert_eq!(remap_lookup(&table, 0x2000), Remap::NotReady);
        assert_eq!(remap_lookup(&table, 0x3000), Remap::NotReady);
        assert_eq!(remap_lookup(&table, 0x4000), Remap::Missing);
        assert_eq!(named, [0]);
        let (table, _) = table_entries(4096, &live, &HashSet::new());
        assert_eq!(remap_lookup(&table, 0x2000), Remap::Host(0xB000));
    }

    #[test]
    fn the_remap_masks_and_counts_a_blas_not_built_yet_and_compiles() {
        assert!(REMAP_HLSL.contains("not_ready = !found;"));
        assert!(REMAP_HLSL.contains("g_stats.InterlockedAdd(16, 1, seen)"));
        let code =
            crate::host::compile(REMAP_HLSL, windows::core::s!("remap"), windows::core::s!("cs_5_1"));
        assert!(code.is_ok_and(|c| !c.is_empty()), "REMAP_HLSL compiles");
    }

    #[test]
    fn blas_work_is_cut_into_chunks_by_count_and_bytes_in_order() {
        assert_eq!(chunks(&[], 4, 100), Vec::<std::ops::Range<usize>>::new());
        assert_eq!(chunks(&[1; 10], 4, 100), [0..4, 4..8, 8..10]);
        assert_eq!(
            chunks(&[60, 60, 30, 10, 500, 1], 4, 100),
            [0..1, 1..4, 4..5, 5..6]
        );
    }

    #[test]
    fn a_lease_is_never_handed_out_twice_while_held_and_is_reused_once_given_back() {
        let mut pool: LeasePool<u32> = LeasePool::new();
        assert_eq!(LeasePool::<u32>::bucket(1), LEASE_MIN);
        assert_eq!(LeasePool::<u32>::bucket(LEASE_MIN + 1), LEASE_MIN * 2);
        assert_eq!(LeasePool::<u32>::bucket(3 << 20), 4 << 20);
        let b = LeasePool::<u32>::bucket(1 << 20);
        assert_eq!(pool.take(b), None);
        assert_eq!(pool.take(b), None);
        assert_eq!(pool.give(b, 1), None);
        assert_eq!(pool.take(LeasePool::<u32>::bucket(2 << 20)), None);
        assert_eq!(pool.take(b), Some(1));
        assert_eq!(pool.take(b), None);
        let big = LEASE_SPARE / 2;
        assert_eq!(pool.give(big, 2), None);
        assert_eq!(pool.give(big, 3), None);
        assert_eq!(pool.give(b, 4), Some(4));
        assert_eq!(pool.free_bytes, LEASE_SPARE);
        assert!(pool.take(big).is_some());
        assert_eq!(pool.free_bytes, big);
    }

    #[test]
    fn default_blas_budget_scales_by_vram_tier() {
        // Unknown or zero VRAM falls back to the conservative 512 MiB tier.
        assert_eq!(blas_budget_for_vram(None, None), 512 << 20);
        assert_eq!(blas_budget_for_vram(Some(0), Some(0)), 512 << 20);

        // <= 8 GiB tier (e.g. 6 GiB / 8 GiB card with ~6.7 GiB DXGI budget).
        assert_eq!(blas_budget_for_vram(Some(6 * GIB), None), 512 << 20);
        assert_eq!(blas_budget_for_vram(Some(8 * GIB), Some(6742 << 20)), 512 << 20);
        assert_eq!(blas_budget_for_vram(None, Some(6742 << 20)), 512 << 20);

        // 9-12 GiB tier (e.g. 10 GiB / 12 GiB card).
        assert_eq!(blas_budget_for_vram(Some(10 * GIB), Some(9200 << 20)), 768 << 20);
        assert_eq!(blas_budget_for_vram(Some(12 * GIB), Some(10_700 << 20)), 768 << 20);
        assert_eq!(blas_budget_for_vram(None, Some(10_700 << 20)), 768 << 20);

        // 13-16 GiB tier (e.g. 16 GiB card).
        assert_eq!(blas_budget_for_vram(Some(16 * GIB), Some(14_800 << 20)), 1536 << 20);
        assert_eq!(blas_budget_for_vram(None, Some(14_800 << 20)), 1536 << 20);

        // > 16 GiB tier (e.g. 24 GiB card).
        assert_eq!(blas_budget_for_vram(Some(24 * GIB), Some(22_500 << 20)), 2048 << 20);
        assert_eq!(blas_budget_for_vram(None, Some(22_500 << 20)), 2048 << 20);

        // A lower local DXGI budget (e.g. simulated VRAM cap or pressure) tightens the tier.
        assert_eq!(blas_budget_for_vram(Some(24 * GIB), Some(7000 << 20)), 512 << 20);
    }

    #[test]
    fn blas_budget_override_supports_opt_out_and_custom_mb() {
        assert_eq!(parse_blas_budget_override(None), None);
        assert_eq!(parse_blas_budget_override(Some("")), None);
        assert_eq!(parse_blas_budget_override(Some("   ")), None);
        assert_eq!(parse_blas_budget_override(Some("invalid")), None);
        assert_eq!(parse_blas_budget_override(Some("-128")), None);

        // Explicit 0 disables BLAS eviction (opt-out) regardless of VRAM tier.
        let opt_out = parse_blas_budget_override(Some("0"));
        assert_eq!(opt_out, Some(0));
        assert_eq!(resolve_blas_budget(opt_out, Some(8 * GIB), Some(6742 << 20)), 0);
        assert_eq!(resolve_blas_budget(opt_out, Some(24 * GIB), Some(22_500 << 20)), 0);

        // Explicit positive MB overrides the VRAM-tier default.
        let custom = parse_blas_budget_override(Some(" 384 "));
        assert_eq!(custom, Some(384 << 20));
        assert_eq!(resolve_blas_budget(custom, Some(24 * GIB), Some(22_500 << 20)), 384 << 20);

        let large = parse_blas_budget_override(Some("4096"));
        assert_eq!(large, Some(4096 << 20));
        assert_eq!(resolve_blas_budget(large, Some(8 * GIB), Some(6742 << 20)), 4096 << 20);

        // Unset override falls back to VRAM-tier default.
        assert_eq!(resolve_blas_budget(None, Some(8 * GIB), Some(6742 << 20)), 512 << 20);
        assert_eq!(resolve_blas_budget(None, Some(12 * GIB), Some(10_700 << 20)), 768 << 20);
        assert_eq!(resolve_blas_budget(None, Some(16 * GIB), Some(14_800 << 20)), 1536 << 20);
        assert_eq!(resolve_blas_budget(None, Some(24 * GIB), Some(22_500 << 20)), 2048 << 20);
    }

    #[test]
    fn a_blas_a_tlas_in_flight_may_name_is_never_evicted() {
        let mut lru = BlasLru::new(100);
        lru.asked(&blas(0xA, 0), 5);
        let l = live(&[0xA]);
        let stamp = lru.submit(10);
        assert!(lru.victims(300, &l, 1, 8, |_| false).is_empty());
        lru.complete(stamp, [0xA]);
        let stamp2 = lru.submit(100);
        assert!(lru.victims(300, &l, 1, 8, |_| false).is_empty());
        lru.complete(stamp2, []);
        assert_eq!(
            keys_of(&l, lru.victims(300, &l, 1, 8, |_| false)),
            vec![0xA]
        );
        let mut lru = BlasLru::new(100);
        lru.asked(&blas(0xA, 0), 5);
        let _lost = lru.submit(10);
        assert!(lru.victims(500, &l, 1, 8, |_| false).is_empty());
        assert_eq!(
            lru.victims(10 + FEEDBACK_LOST_FRAMES, &l, 1, 8, |_| false)
                .len(),
            1
        );
    }

    #[test]
    fn the_least_recently_named_go_first_and_only_as_many_as_needed() {
        let mut lru = BlasLru::new(10);
        for (k, f) in [(0xA, 50), (0xB, 20), (0xC, 30), (0xD, 95)] {
            lru.asked(&blas(k, 0), f);
        }
        let l = live(&[0xA, 0xB, 0xC, 0xD]);
        assert_eq!(
            keys_of(&l, lru.victims(100, &l, 250, 8, |_| false)),
            vec![0xB, 0xC, 0xA]
        );
        assert_eq!(
            keys_of(&l, lru.victims(100, &l, 150, 8, |_| false)),
            vec![0xB, 0xC]
        );
        assert_eq!(
            keys_of(&l, lru.victims(100, &l, 1000, 1, |_| false)),
            vec![0xB]
        );
        assert_eq!(
            keys_of(&l, lru.victims(100, &l, 1000, 8, |k| k == 0xB)),
            vec![0xC, 0xA]
        );
        let s = lru.submit(95);
        lru.complete(s, [0xB]);
        assert_eq!(
            keys_of(&l, lru.victims(100, &l, 1000, 8, |_| false)),
            vec![0xC, 0xA]
        );
        let mut l2 = live(&[0xE]);
        l2[0].keys.push(0xC);
        assert!(lru.victims(100, &l2, 1000, 8, |_| false).is_empty());
    }

    #[test]
    fn memory_is_counted_freed_only_past_the_last_fence() {
        let ledger: &'static Ledger = Box::leak(Box::default());
        let memory = std::sync::Arc::new(BlasMemory::new(4096, ledger));
        let in_tlas = memory.clone();
        assert_eq!(ledger.alive.load(Ordering::Relaxed), 4096);
        memory.evicted.store(true, Ordering::Relaxed);
        let mut retired = vec![memory];
        drop(in_tlas);
        assert_eq!(ledger.freed.load(Ordering::Relaxed), 0);
        assert_eq!(ledger.alive.load(Ordering::Relaxed), 4096);
        retired.clear();
        assert_eq!(ledger.alive.load(Ordering::Relaxed), 0);
        assert_eq!(ledger.freed.load(Ordering::Relaxed), 4096);
        assert_eq!(ledger.freed_evicted.load(Ordering::Relaxed), 4096);

        let memory = std::sync::Arc::new(BlasMemory::new(512, ledger));
        let in_tlas = memory.clone();
        drop(memory);
        assert_eq!(ledger.freed.load(Ordering::Relaxed), 4096);
        drop(in_tlas);
        assert_eq!(ledger.freed.load(Ordering::Relaxed), 4096 + 512);
        assert_eq!(ledger.freed_evicted.load(Ordering::Relaxed), 4096);
    }

    #[test]
    fn an_evicted_blas_named_again_is_built_again_from_the_titles_last_request() {
        let update = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32;
        let mut lru = BlasLru::new(10);
        assert!(!lru.asked(&blas(0xA, 0), 1));
        let mut refit = (*blas(0xA, update | 4)).clone();
        refit.geometries = vec![OwnedGeometry::Aabbs {
            flags: 0,
            count: 2,
            start_address: 0x3000,
            stride: 24,
        }];
        let refit = Arc::new(refit);
        assert!(!lru.asked(&refit, 2));
        // `asked` shares the caller's `Arc` without deep-cloning.
        assert!(Arc::ptr_eq(lru.recipes.get(&0xA).unwrap(), &refit));
        lru.evict(0xA);
        assert!(lru.take_wanted().is_empty());
        let slots = [0, 0xA, 0xB, 0];
        let s = lru.submit(50);
        lru.complete(s, marked(&[0, s, s.wrapping_sub(1), s], s, &slots));
        let wanted = lru.take_wanted();
        assert_eq!(wanted.len(), 1);
        let (key, r) = &wanted[0];
        assert_eq!(*key, 0xA);
        assert_eq!(r.flags, 4);
        assert_eq!(r.source_va, 0);
        assert!(r.postbuild.is_empty());
        assert!(matches!(
            r.geometries[0],
            OwnedGeometry::Aabbs {
                count: 2,
                start_address: 0x3000,
                ..
            }
        ));
        assert!(lru.rebuilding.contains(&0xA));
        let mut backlog = Backlog::new();
        backlog.push(*key, r.clone(), BlasJob::Build, 48);
        let mut budget = Budget::new(SMALL);
        budget.roll(51);
        assert_eq!(backlog.take(&mut budget).len(), 1);
        lru.evict(0xA);
        assert!(lru.asked(&blas(0xA, 0), 60));
        let s = lru.submit(61);
        lru.complete(s, [0xA]);
        assert!(lru.take_wanted().is_empty());
        lru.evict(0xA);
        assert!(lru.forget(|k| k == 0xA));
        assert!(!lru.forget(|k| k == 0xA));
        let s = lru.submit(70);
        lru.complete(s, [0xA]);
        assert!(lru.take_wanted().is_empty());
    }

    #[test]
    fn a_copy_is_built_again_from_its_sources_request() {
        let mut lru = BlasLru::new(10);
        lru.asked(&blas(0xA, 0), 1);
        lru.copied(0xC, 0xA, 2, true);
        lru.evict(0xC);
        let s = lru.submit(3);
        lru.complete(s, [0xC]);
        let wanted = lru.take_wanted();
        assert_eq!(wanted.len(), 1);
        assert_eq!(wanted[0].1.dest_va, 0xC);
    }

    #[test]
    fn copying_from_an_evicted_source_marks_dest_evicted_for_rebuild() {
        let mut lru = BlasLru::new(10);
        lru.asked(&blas(0xA, 0), 1);
        lru.evict(0xA);
        lru.copied(0xC, 0xA, 2, false);
        assert!(lru.evicted.contains_key(&0xC));
        assert!(!lru.recipes.contains_key(&0xC));
        let s = lru.submit(3);
        lru.complete(s, [0xC]);
        let wanted = lru.take_wanted();
        assert_eq!(wanted.len(), 1);
        assert_eq!(wanted[0].0, 0xC);
        assert_eq!(wanted[0].1.dest_va, 0xC);
    }

    #[test]
    fn as_pool_reuses_tight_fit_and_drains_cleanly() {
        let mut pool: AsPool<u32> = AsPool::new();
        assert_eq!(pool.take_fit(4096), None);
        assert_eq!(pool.give(8192, 1), None);
        assert_eq!(pool.give(4096, 2), None);
        assert_eq!(pool.give(16384, 3), None);
        // Picks smallest buffer inside [4096, 8192].
        assert_eq!(pool.take_fit(4096), Some((4096, 2)));
        assert_eq!(pool.take_fit(4096), Some((8192, 1)));
        // 16384 exceeds need * 2 (8192) so it is skipped for 4096, but fits 9000.
        assert_eq!(pool.take_fit(4096), None);
        assert_eq!(pool.take_fit(9000), Some((16384, 3)));
        assert_eq!(pool.give(AS_POOL_SPARE + 256, 4), Some(4));
        assert_eq!(pool.give(1024, 5), None);
        assert_eq!(pool.drain(), vec![5]);
        assert_eq!(pool.free_bytes, 0);
    }

    #[test]
    fn patch_table_hlsl_compiles_and_remap_guards_zero_stamp() {
        assert!(REMAP_HLSL.contains("if (stamp != 0u)"));
        let code = crate::host::compile(
            PATCH_TABLE_HLSL,
            windows::core::s!("patch_table"),
            windows::core::s!("cs_5_1"),
        );
        assert!(code.is_ok_and(|c| !c.is_empty()), "PATCH_TABLE_HLSL compiles");
    }

    #[test]
    fn choose_table_cap_applies_hysteresis_without_oscillating() {
        // Initial sizing from 0 chooses the minimum power-of-two cap >= 4096.
        assert_eq!(choose_table_cap(0, 0), 4096);
        assert_eq!(choose_table_cap(15_000, 0), 32_768);
        // Crossing 15_360 from 0 grows to 65_536, but staying at 32_768 holds up to 5/8 load.
        assert_eq!(choose_table_cap(15_500, 32_768), 32_768);
        assert_eq!(choose_table_cap(19_456, 32_768), 32_768);
        assert_eq!(choose_table_cap(19_457, 32_768), 65_536);
        // Once at 65_536, dipping back below 15_360 keeps 65_536 until < 1/8 load (8_192).
        assert_eq!(choose_table_cap(15_000, 65_536), 65_536);
        assert_eq!(choose_table_cap(8_192, 65_536), 65_536);
        assert_eq!(choose_table_cap(8_191, 65_536), 32_768);
        // Never shrinks below 4096.
        assert_eq!(choose_table_cap(10, 4096), 4096);
    }

    #[test]
    fn blas_hash_table_backshift_delete_matches_reference_across_wraparound_and_fuzz() {
        // Small cap (64) stresses cluster collisions and wrap-around at slot 63 -> 0.
        let mut table = BlasHashTable::new(64);
        let mut mirror: HashMap<u64, u64> = HashMap::new();
        let mut moves = Vec::new();
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_u64 = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        // Track keys in a parallel shadow slot array to verify `moves` + cleared slot match `entries`.
        let mut shadow_keys = vec![0u64; 64];
        let mut shadow_vals = vec![0u64; 64];

        for step in 0..4000u32 {
            let key = ((next_u64() % 45) + 1) << 8;
            let op = step % 5;
            if op == 0 || op == 1 || op == 2 {
                let host = if op == 2 { 0 } else { (next_u64() | 0x100) & !0xFF };
                if let Some(res) = table.upsert(key, host) {
                    let s = res.slot as usize;
                    let prev_same = shadow_keys[s] == key && shadow_vals[s] == host;
                    assert_eq!(res.entry_changed, !prev_same);
                    shadow_keys[s] = key;
                    shadow_vals[s] = host;
                    mirror.insert(key, host);
                }
            } else {
                moves.clear();
                if let Some(cleared) = table.remove(key, &mut moves) {
                    for &(from, to) in &moves {
                        shadow_keys[to as usize] = shadow_keys[from as usize];
                        shadow_vals[to as usize] = shadow_vals[from as usize];
                    }
                    shadow_keys[cleared as usize] = 0;
                    shadow_vals[cleared as usize] = 0;
                    assert!(mirror.remove(&key).is_some());
                } else {
                    assert!(!mirror.contains_key(&key));
                }
            }

            // Every slot in `shadow` must stay bit-exact with `table.entries`.
            assert_eq!(table.count, mirror.len());
            for s in 0..64 {
                assert_eq!(table.entries[s], [shadow_keys[s], shadow_vals[s]]);
            }
            // Every key in `mirror` must be found by `REMAP_HLSL`'s exact lookup rule.
            for (&k, &v) in &mirror {
                let expected = if v != 0 {
                    Remap::Host(v)
                } else {
                    Remap::NotReady
                };
                assert_eq!(remap_lookup(&table.entries, k), expected);
            }
            // Deleted / absent keys must return Missing.
            for probe_i in 1..=48u64 {
                let k = probe_i << 8;
                if !mirror.contains_key(&k) {
                    assert_eq!(remap_lookup(&table.entries, k), Remap::Missing);
                }
            }
        }
    }

    #[test]
    fn feedback_and_stats_throttling_policies_cover_idle_active_and_disabled_modes() {
        // Budget == 0 disables eviction -> never sample feedback.
        for f in 0..32 {
            assert!(!should_sample_feedback(f, NO_FEEDBACK_FRAME, 0, 500 << 20, false));
            assert!(!should_sample_feedback(f, NO_FEEDBACK_FRAME, 0, 500 << 20, true));
            assert!(!should_sample_feedback(f, 0, 0, 500 << 20, true));
        }
        let budget = 1000 << 20;

        // Below 70% budget and no evicted BLASes -> idle interval (every 13 frames).
        let last_idle = AtomicU64::new(NO_FEEDBACK_FRAME);
        let mut idle_sampled = Vec::new();
        for f in 0..120u64 {
            if should_sample_feedback(
                f,
                last_idle.load(Ordering::Relaxed),
                budget,
                699 << 20,
                false,
            ) {
                record_feedback_frame(&last_idle, f);
                idle_sampled.push(f);
            }
        }
        assert_eq!(idle_sampled, vec![0, 13, 26, 39, 52, 65, 78, 91, 104, 117]);

        // Multiple TLAS builds on the same sampled frame all sample feedback so secondary
        // TLASes are never starved, while frame + 1 skips until `interval` elapses.
        assert!(should_sample_feedback(117, 117, budget, 699 << 20, false));
        assert!(!should_sample_feedback(118, 117, budget, 699 << 20, false));

        // At/above 70% budget or with evicted BLASes -> active interval (every 7 frames).
        let last_active = AtomicU64::new(NO_FEEDBACK_FRAME);
        let mut active_sampled = Vec::new();
        for f in 0..120u64 {
            if should_sample_feedback(
                f,
                last_active.load(Ordering::Relaxed),
                budget,
                700 << 20,
                false,
            ) {
                record_feedback_frame(&last_active, f);
                active_sampled.push(f);
            }
        }
        assert_eq!(active_sampled.len(), 18);
        assert!(should_sample_feedback(7, 0, budget, 100 << 20, true));
        assert!(!should_sample_feedback(6, 0, budget, 900 << 20, true));

        // Alternating-frame TLASes (even/odd, 3-frame, 4-frame, 6-frame, and offset odd-only
        // or period==interval streams) never phase-lock.
        for (period, offset, active) in [
            (2u64, 1u64, false),
            (2, 1, true),
            (3, 1, false),
            (4, 3, false),
            (6, 5, true),
            (7, 1, true),
            (13, 1, false),
        ] {
            let last = AtomicU64::new(NO_FEEDBACK_FRAME);
            let mut hits = Vec::new();
            for f in (offset..120).step_by(period as usize) {
                if should_sample_feedback(
                    f,
                    last.load(Ordering::Relaxed),
                    budget,
                    100 << 20,
                    active,
                ) {
                    record_feedback_frame(&last, f);
                    hits.push(f);
                }
            }
            assert!(
                hits.len() >= 8,
                "period={period} offset={offset} active={active} starved: {hits:?}"
            );
        }

        // Two alternating TLASes (even frames vs odd frames) both receive feedback samples.
        let last_alt = AtomicU64::new(NO_FEEDBACK_FRAME);
        let mut even_hits = 0usize;
        let mut odd_hits = 0usize;
        for f in 0..120u64 {
            if should_sample_feedback(
                f,
                last_alt.load(Ordering::Relaxed),
                budget,
                100 << 20,
                false,
            ) {
                record_feedback_frame(&last_alt, f);
                if f % 2 == 0 {
                    even_hits += 1;
                } else {
                    odd_hits += 1;
                }
            }
        }
        assert!(even_hits >= 4 && odd_hits >= 4, "even={even_hits} odd={odd_hits}");

        // `record_feedback_frame` never regresses on out-of-order smaller frames.
        let mono = AtomicU64::new(NO_FEEDBACK_FRAME);
        record_feedback_frame(&mono, 20);
        assert_eq!(mono.load(Ordering::Relaxed), 20);
        record_feedback_frame(&mono, 15);
        assert_eq!(mono.load(Ordering::Relaxed), 20);
        record_feedback_frame(&mono, 33);
        assert_eq!(mono.load(Ordering::Relaxed), 33);

        // Stats readback runs for the first 5 TLAS builds and every 600th thereafter.
        for n in 1..=5 {
            assert!(should_read_stats(n));
        }
        assert!(!should_read_stats(6));
        assert!(!should_read_stats(599));
        assert!(should_read_stats(600));
        assert!(!should_read_stats(601));
        assert!(should_read_stats(1200));
    }

    #[test]
    fn marked_chunked_matches_flat_marked_and_lru_dedups_wanted() {
        let marks = [0u32, 7, 3, 7, 7, 0];
        let c0 = [0x10u64, 0x20, 0x30];
        let c1 = [0x40u64, 0, 0x50];
        let flat = [0x10u64, 0x20, 0x30, 0x40, 0, 0x50];
        assert_eq!(
            marked_chunked(&marks, 7, [c0.as_slice(), c1.as_slice()].into_iter()),
            marked(&marks, 7, &flat)
        );

        let mut lru = BlasLru::new(10);
        lru.asked(&blas(0xA, 0), 1);
        lru.evict(0xA);
        let s = lru.submit(2);
        // Duplicate mentions in a single TLAS feedback batch are deduplicated in O(1).
        lru.complete(s, [0xA, 0xA, 0xA]);
        let wanted = lru.take_wanted();
        assert_eq!(wanted.len(), 1);
        assert_eq!(wanted[0].0, 0xA);

        // `take_evicted` normalizes flags/source/postbuild and restores into `recipes`.
        lru.evict(0xA);
        let taken = lru.take_evicted(0xA).expect("evicted recipe");
        assert_eq!(taken.dest_va, 0xA);
        assert_eq!(taken.source_va, 0);
        assert!(taken.postbuild.is_empty());
        assert!(lru.recipes.contains_key(&0xA));
        assert!(!lru.evicted.contains_key(&0xA));
    }
}
