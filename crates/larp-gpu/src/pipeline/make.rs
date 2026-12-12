//! Host pipelines are made by workers, from the start on: every pipeline
//! the list of an earlier run names ([`listed`], `super::created`) and
//! every one the title creates is queued at once, and the title is kept at
//! its menu until the queue is empty ([`holding_input`]), with the count
//! across the top of the picture ([`progress`]). Translating a shader and
//! the host driver's compile take from milliseconds to seconds each, and
//! the title draws with any of its 84,000 pipelines with no word before:
//! made at the first draw, each held the title's thread for its making
//! (one run: 1,050 first uses in 19 minutes of driving, 809 made by
//! title threads).
//!
//! A draw or dispatch whose pipeline is still not made (a first run has no
//! list, and the title creates its second batch 23 s before its world)
//! asks for it ahead of the queue and waits ([`ready`]).
//!
//! A graphics pipeline made before any draw asked for it is released as
//! soon as it is made ([`Pending::make`]): what its making leaves is its
//! cached blob on disk (`super::blobs`), compiled if the host had none or
//! refused the one it had, and the first draw with it makes it again from
//! that blob, in milliseconds, on the thread that asks ([`claim`]). Kept
//! alive, each of the 95,000 held its own cache of the driver's code and
//! its SPIR-V in the host's memory for the whole run (11.7 GB resident in
//! one run, the size of the blobs on disk), for the few thousand a
//! session draws with.
//!
//! A compute pipeline is kept from its making on, as the title holds its
//! own: it creates each of its few thousand before its world. They are the
//! slowest to make again from a blob, a thread that dispatches with one not
//! made makes it itself, and a dispatch dropped meanwhile loses what later
//! passes and frames read ([`Pending::lasting`]).

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Shader;
use super::host::{GraphicsState, HostPipeline};

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Arc<GraphicsState>>,
    queue_state: AtomicU8,
    /// The worker making it now, as its index plus one; 0 while no worker
    /// is ([`Queue::pop`] sets it, the worker clears it when done): whose
    /// priority a thread that waits for it raises ([`boost_maker`]).
    maker: AtomicU32,
    made: OnceLock<Option<HostPipeline>>,
    /// What identifies it across runs (shader containers and state).
    key: String,
    /// The frame a draw or dispatch first asked for it in ([`first_ask`]).
    asked: AtomicU64,
    /// It was made with nothing asking for it and released
    /// ([`Pending::make`]): the title's creation of it queues it no more
    /// ([`queue`]), the first draw or dispatch with it does.
    warmed: AtomicBool,
    /// Draws and dispatches dropped while it was being made: how many, the
    /// first and the last frame ([`note_dropped`]).
    #[cfg(feature = "diagnostics")]
    dropped: Mutex<Option<(u64, u64, u64)>>,
    /// A budgeted wait already dropped a draw or dispatch with this
    /// pipeline: never budget-drop it again outside in-world async mode.
    dropped_once: AtomicBool,
    /// When an in-world draw first found this graphics pipeline still
    /// compiling under `LARP_PIPELINE_SKIP_MS`: draws with it are skipped
    /// until the bounded cap elapses, then waited for normally.
    skip_from: OnceLock<Instant>,
    /// Present in `used-pipelines.txt` from an earlier run so warmup can
    /// keep its host PSO resident up to the residency cap.
    used: AtomicBool,
    /// Queued in the background lane ([`Queue::push_background`]) under
    /// `LARP_PIPELINE_HOLD=drawn`: counted in [`BACKGROUND_WAITING`] until made,
    /// so the menu hold and [`wait_until_all_made`] do not wait for it.
    background: AtomicBool,
    /// The quad mask variant of this one's pipeline ([`Pending::quad_of`]),
    /// made with its graphics state.
    base: Option<Arc<Pending>>,
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

impl Pending {
    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<Arc<GraphicsState>>) -> Pending {
        let key = key_of_hashed(shaders.iter().map(|s| (s.stage, s.hash.as_str())), graphics.as_deref());
        Self::with_key(shaders, graphics, key)
    }

    pub(crate) fn new_described(
        shaders: Vec<Arc<Shader>>,
        graphics: Option<Arc<GraphicsState>>,
        described: &str,
    ) -> Pending {
        let key = key_of_described(shaders.iter().map(|s| (s.stage, s.hash.as_str())), described);
        Self::with_key(shaders, graphics, key)
    }

    fn with_key(
        shaders: Vec<Arc<Shader>>,
        graphics: Option<Arc<GraphicsState>>,
        key: String,
    ) -> Pending {
        Pending {
            shaders,
            graphics,
            queue_state: AtomicU8::new(NOT_QUEUED),
            maker: AtomicU32::new(0),
            made: OnceLock::new(),
            key,
            asked: AtomicU64::new(u64::MAX),
            warmed: AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            dropped: Mutex::new(None),
            dropped_once: AtomicBool::new(false),
            skip_from: OnceLock::new(),
            used: AtomicBool::new(false),
            background: AtomicBool::new(false),
            base: None,
        }
    }

    /// What the quad mask variant of `base`'s host pipeline is made from
    /// (`super::quad_pipeline`): the same shaders and graphics state, and a key
    /// of its own.
    pub(crate) fn quad_of(base: &Arc<Pending>) -> Pending {
        Pending {
            shaders: base.shaders.clone(),
            graphics: None,
            queue_state: AtomicU8::new(NOT_QUEUED),
            maker: AtomicU32::new(0),
            made: OnceLock::new(),
            key: quad_key(&base.key),
            asked: AtomicU64::new(u64::MAX),
            warmed: AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            dropped: Mutex::new(None),
            dropped_once: AtomicBool::new(false),
            skip_from: OnceLock::new(),
            used: AtomicBool::new(false),
            background: AtomicBool::new(false),
            base: Some(base.clone()),
        }
    }

    /// What identifies it across runs ([`key_of`]).
    pub(crate) fn key(&self) -> &str {
        &self.key
    }

    /// Makes the host pipeline, and keeps it if it is a compute pipeline,
    /// if a draw has asked for it or if it cannot be made (which is kept
    /// as the answer); a graphics pipeline nothing has asked for is
    /// released, its blob on disk, and stands as not queued again. That
    /// choice is made under the queue's lock, where a first ask queues it
    /// ([`start`]): an ask before the choice is seen by it, and one after
    /// finds the pipeline not queued.
    fn make(&self) {
        self.catch_make(|| self.make_inner());
    }

    /// A translator panic must not kill a worker or leave WAITING permanently elevated.
    /// The caller still accounts for this pipeline after this returns.
    fn catch_make(&self, make: impl FnOnce()) {
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(make)).is_ok() {
            return;
        }
        let (lock, done) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        let unavailable = if self.made.get().is_some() {
            matches!(self.made.get(), Some(None))
        } else {
            self.made.set(None).is_ok()
        };
        done.notify_all();
        tracing::error!(pipeline = %self.key, unavailable, "pipeline: making panicked");
    }

    fn make_inner(&self) {
        if self.made.get().is_some() {
            return;
        }
        if let Some(why) = left_out(&self.shaders) {
            tracing::info!(pipeline = %self.key, reason = why, "pipeline: left out");
            let _ = self.made.set(None);
            let (lock, done) = &DONE;
            let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
            done.notify_all();
            return;
        }
        let host = || match &self.base {
            None => HostPipeline::new(&self.shaders, self.graphics.as_deref(), false),
            Some(base) => {
                let made = HostPipeline::new(&self.shaders, base.graphics.as_deref(), true);
                if let Some(p) = &made {
                    tracing::debug!(shaders = ?self.shaders, pixel_stage_added = p.quad_stage, "quad mask variant: made");
                    #[cfg(feature = "diagnostics")]
                    crate::draw::quad_variant_made(p.quad_stage);
                }
                made
            }
        };
        // A graphics pipeline nothing has asked for is made only for its
        // blob (released below), so not at all when its blob is there
        // already (`super::blobs::unless_on_disk`): at a start after the
        // first, the listed ones were all read and created from their blobs
        // and released again, 102,687 in 43 to 47 s of the menu's hold
        // (two runs: 17 GB of blobs read). A draw asking for it
        // since makes it now; one asking later finds it released.
        let unasked = self.asked.load(Ordering::Relaxed) == u64::MAX;
        if !self.computes() && (self.base.is_some() || self.used.load(Ordering::Relaxed)) {
            ensure_drawn_guards_sampled();
        }
        // A quad mask variant is kept once made, under the commit/RAM/VRAM guards:
        // runs list a few hundred (`super::created::note_quad`) and make them
        // while the title is held; released there, each was made again at its
        // first draw and drawn whole with its base pipeline until then, which
        // shows (dithered clouds flickering).
        let keep_quad = !self.computes() && can_keep_quad_variant(self.base.is_some());
        let want_used_resident = !self.computes()
            && unasked
            && !keep_quad
            && self.used.load(Ordering::Relaxed)
            && can_keep_used_resident();
        let warming = self.needs_blob_only(keep_quad || want_used_resident);
        // A pipeline made only for its blob, whose blob the warm manifest
        // names and is on disk, is passed over without being described
        // (`super::manifest`): no translation, no root signature.
        let expected = if warming { super::manifest::expected(&self.key) } else { None };
        let decision = super::manifest::warm_decision(
            super::manifest::mode(),
            warming,
            expected.is_some(),
            expected.as_deref().is_some_and(super::blobs::on_disk),
        );
        let skip = decision == super::manifest::Warm::Skip;
        let warmed = warm_or_make(
            skip,
            || {
                forget_described();
                let (made, passed) = super::blobs::unless_on_disk(warming, host);
                let name = super::blobs::take_last_name();
                let checked = match (decision, expected.as_deref()) {
                    (super::manifest::Warm::Verify, Some(expected)) => {
                        super::manifest::verified(&self.key, expected, name.as_deref())
                    }
                    _ => true,
                };
                if made.is_some() || passed {
                    super::manifest::note(&self.key, name, super::samplers::take_run_own());
                } else if !checked {
                    super::manifest::forget(&self.key);
                }
                (made, passed)
            },
            || self.release_if_unasked(keep_quad || want_used_resident),
            || {
                forget_described();
                let made = host();
                if made.is_some() {
                    let name = super::blobs::take_last_name();
                    super::manifest::note(&self.key, name, super::samplers::take_run_own());
                }
                made
            },
        );
        // Passed over and released: only now is it not made.
        let (passed_over, skipped) = passed_over_counted(skip, warmed.is_none());
        if passed_over {
            super::blobs::PASSED_OVER.fetch_add(1, Ordering::Relaxed);
        }
        if skipped {
            super::manifest::SKIPPED.fetch_add(1, Ordering::Relaxed);
        }
        let Some(made) = warmed else {
            let (lock, done) = &DONE;
            let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
            done.notify_all();
            return;
        };
        let compute = made.is_some() && self.computes();
        let mut reserved_used = false;
        let keep = made.is_none() || compute || {
            let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            let asked = self.asked.load(Ordering::Relaxed) != u64::MAX;
            if asked || keep_quad {
                true
            } else if self.used.load(Ordering::Relaxed) && reserve_used_resident_slot() {
                reserved_used = true;
                true
            } else {
                self.warmed.store(true, Ordering::Relaxed);
                self.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
                false
            }
        };
        if keep {
            let kept = if compute { &KEPT_COMPUTE } else { &KEPT_FOR_DRAWS };
            let prev = kept.fetch_add(u64::from(made.is_some()), Ordering::Relaxed);
            if (keep_quad || reserved_used)
                && made.is_some()
                && (prev + 1).is_multiple_of(QUAD_COMMIT_CHECK_STRIDE)
            {
                refresh_drawn_guards();
            }
            let _ = self.made.set(made);
        } else {
            RELEASED.fetch_add(1, Ordering::Relaxed);
            drop(made);
        }
        {
            let (lock, done) = &DONE;
            let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
            done.notify_all();
        }
        #[cfg(feature = "diagnostics")]
        if let Some((count, first, last)) = self.dropped.lock().unwrap_or_else(|e| e.into_inner()).take() {
            tracing::debug!(
                count,
                first,
                last,
                shaders = %self.named(),
                "pipeline: made after draws or dispatches with it were dropped while it was being made"
            );
        }
    }

    /// Whether it is a graphics pipeline nothing has asked for and not kept
    /// resident (`keep_resident`), so it is made only for its blob on disk.
    fn needs_blob_only(&self, keep_resident: bool) -> bool {
        !self.computes() && self.asked.load(Ordering::Relaxed) == u64::MAX && !keep_resident
    }

    /// Releases a warming pipeline under [`QUEUE`] only if nothing has asked
    /// for it meanwhile and `keep_resident` is false; returns whether it was
    /// released.
    fn release_if_unasked(&self, keep_resident: bool) -> bool {
        if keep_resident {
            return false;
        }
        let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let asked = self.asked.load(Ordering::Relaxed) != u64::MAX;
        if !asked {
            self.warmed.store(true, Ordering::Relaxed);
            self.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
        }
        !asked
    }

    /// Whether it is a compute pipeline.
    fn computes(&self) -> bool {
        matches!(self.shaders.as_slice(), [only] if only.stage == "compute")
    }

    /// What the host driver compiles for it, one key per shader ([`Queue::pop`]):
    /// the shared container (never freed), and the low bit for a quad mask
    /// variant's pixel stage, which is a program of its own.
    fn stage_keys(&self) -> impl Iterator<Item = usize> + '_ {
        let quad = self.base.is_some();
        self.shaders
            .iter()
            .map(move |s| Arc::as_ptr(s) as usize | usize::from(quad && s.stage == "pixel"))
    }

    /// Whether what a draw or dispatch with it would have written can be
    /// lost for good when it is dropped ([`wait_lasting`]): a dispatch's
    /// results are read by later passes and frames, and the title's
    /// decoration bake draws its characters' skin once, while it loads.
    fn lasting(&self) -> bool {
        self.computes()
            || self.shaders.iter().any(|s| crate::draw::BAKE_PIXEL_SHADERS.contains(&s.hash.as_str()))
    }

    /// Its shaders with the title's names for them, from their containers
    /// (diagnostics).
    #[cfg(feature = "diagnostics")]
    fn named(&self) -> String {
        let named: Vec<String> = self
            .shaders
            .iter()
            .map(|s| {
                let name = s.container_bytes().and_then(|b| entry_name(&b).map(str::to_owned));
                format!("{} {} {}", s.stage, s.hash, name.as_deref().unwrap_or("?"))
            })
            .collect();
        named.join(", ")
    }
}

/// What identifies a title pipeline across runs: its shaders, by stage and
/// container hash, and a preformatted `GraphicsState::describe()` string.
pub(crate) fn key_of_described<'a>(
    shaders: impl Iterator<Item = (&'a str, &'a str)>,
    described: &str,
) -> String {
    let mut key = blake3::Hasher::new();
    for (stage, hash) in shaders {
        key.update(stage.as_bytes());
        key.update(hash.as_bytes());
    }
    key.update(described.as_bytes());
    key.finalize().to_hex()[..32].to_owned()
}

/// What identifies a title pipeline across runs: its shaders, by stage and
/// container hash, and all its graphics state holds (without allocating a
/// description `String`).
pub(crate) fn key_of_hashed<'a>(
    shaders: impl Iterator<Item = (&'a str, &'a str)>,
    graphics: Option<&GraphicsState>,
) -> String {
    let mut key = blake3::Hasher::new();
    for (stage, hash) in shaders {
        key.update(stage.as_bytes());
        key.update(hash.as_bytes());
    }
    if let Some(g) = graphics {
        g.hash_description(&mut key);
    }
    key.finalize().to_hex()[..32].to_owned()
}

/// What identifies a title pipeline across runs: its shaders, by stage and
/// container hash, and all its graphics state holds.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn key_of<'a>(shaders: impl Iterator<Item = (&'a str, &'a str)>, graphics: Option<&GraphicsState>) -> String {
    key_of_hashed(shaders, graphics)
}

/// The host pipeline [`Pending::make`] ends with for a pipeline, or `None`
/// if it was passed over for its blob and released ([`Pending::release_if_unasked`]).
///
/// `skip`: the warm manifest passes it over (`super::manifest::Warm::Skip`)
/// without describing it; otherwise `describe` makes it, loads it or passes
/// it over for its blob on disk (`super::blobs::unless_on_disk`), returning
/// what it made and whether it passed it over. Passed over either way, it is
/// released only if nothing asked for it meanwhile: the warming decision was
/// taken before (`Pending::needs_blob_only`), and a draw that asked since
/// then, under the queue's lock, makes `release` refuse, so the pipeline is
/// made here (`host`) rather than left unmade for a draw waiting for it.
fn warm_or_make<T>(
    skip: bool,
    describe: impl FnOnce() -> (Option<T>, bool),
    release: impl FnOnce() -> bool,
    host: impl FnOnce() -> Option<T>,
) -> Option<Option<T>> {
    let (made, passed) = if skip { (None, true) } else { describe() };
    if !passed {
        return Some(made);
    }
    if release() {
        return None;
    }
    Some(host())
}

/// Which counters a pipeline [`warm_or_make`] passed over adds to:
/// `super::blobs::PASSED_OVER`, and `super::manifest::SKIPPED` when the warm
/// manifest passed it over (`skip`). Neither unless it was `released`: one a
/// draw asked for meanwhile is made after all, and is counted as made.
fn passed_over_counted(skip: bool, released: bool) -> (bool, bool) {
    (released, released && skip)
}

/// Forgets what this thread's last description left for the warm manifest
/// (`super::blobs::take_last_name`, `super::samplers::take_run_own`), before
/// [`Pending::make`] describes a pipeline: what it notes is that pipeline's.
fn forget_described() {
    let _ = super::blobs::take_last_name();
    let _ = super::samplers::take_run_own();
}

/// The title's name of a shader (`PS_<name>_<hash>_Wrapped`), as its
/// container holds it.
pub(crate) fn entry_name(container: &[u8]) -> Option<&str> {
    const END: &[u8] = b"_Wrapped";
    let end = container.windows(END.len()).position(|w| w == END)? + END.len();
    let start = container[..end]
        .iter()
        .rposition(|b| !(b.is_ascii_alphanumeric() || *b == b'_'))
        .map_or(0, |i| i + 1);
    std::str::from_utf8(&container[start..end]).ok()
}

/// Whether the host refused `p` for good (or one of its shaders does not translate).
pub(crate) fn refused(p: &Pending) -> bool {
    matches!(p.made.get(), Some(None))
}

/// A draw or dispatch with `p` was dropped while it was being made
/// (diagnostics): its first such drop is said at once, with the shaders'
/// names; how many there were, and in which frames, when it is made. (The
/// frame lines' counts of drops by reason cover one second in five.)
#[cfg(feature = "diagnostics")]
pub(crate) fn note_dropped(p: &Pending) {
    let frame = crate::frame::current();
    let mut dropped = p.dropped.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((count, _, last)) = dropped.as_mut() {
        *count += 1;
        *last = frame;
        return;
    }
    *dropped = Some((1, frame, frame));
    drop(dropped);
    tracing::debug!(
        frame,
        lasting = p.lasting(),
        shaders = %p.named(),
        "pipeline: a draw or dispatch dropped while it is being made (the first with this pipeline)"
    );
}

/// Why a pipeline has no host pipeline (diagnostics): its shaders that do
/// not translate, else "refused" or "being made"; `None` if it has one.
#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match p.made.get() {
        Some(Some(_)) => None,
        None => Some("being made".into()),
        Some(None) => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

/// Graphics pipelines kept for the draws that asked for them, compute
/// pipelines (all kept), and the graphics pipelines released as soon as
/// made because nothing had asked ([`Pending::make`]).
static KEPT_FOR_DRAWS: AtomicU64 = AtomicU64::new(0);
static KEPT_COMPUTE: AtomicU64 = AtomicU64::new(0);
static KEPT_USED_RESIDENT: AtomicU64 = AtomicU64::new(0);
static RELEASED: AtomicU64 = AtomicU64::new(0);

/// Maximum previously-used graphics/quad host PSOs kept resident during menu
/// warmup (bounded to prevent RAM bloat across tens of thousands of unused PSOs).
const USED_RESIDENT_CAP: u64 = 5120;
/// Minimum available physical RAM (2 GiB) required before keeping extra
/// previously-used graphics PSOs resident during warmup.
const USED_MIN_AVAILABLE_RAM: u64 = 2 << 30;
/// Minimum Windows commit headroom (4 GiB) before pausing quad mask variant retention.
const QUAD_MIN_COMMIT_HEADROOM: u64 = 4 << 30;
const QUAD_COMMIT_CHECK_STRIDE: u64 = 64;
static QUAD_COMMIT_LOW: AtomicBool = AtomicBool::new(false);
/// Set while the card's memory is at or above its target (with hysteresis
/// below target before clearing) so used pipelines and quad mask variants pause
/// during pressure spikes and resume once VRAM headroom recovers.
static DRAWN_VRAM_LOW: AtomicBool = AtomicBool::new(false);

fn refresh_quad_commit_guard() {
    let headroom = crate::host::commit_headroom();
    let avail = crate::host::available_physical_ram();
    let low = headroom.is_some_and(|h| h < QUAD_MIN_COMMIT_HEADROOM)
        || avail.is_some_and(|a| a < USED_MIN_AVAILABLE_RAM);
    if low && !QUAD_COMMIT_LOW.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            commit_headroom_mib = headroom.map(|h| h >> 20),
            avail_ram_mib = avail.map(|a| a >> 20),
            "pipelines: Windows commit headroom or free RAM is low; pausing quad mask variant retention to avoid OOM"
        );
    }
    crate::doctor::note_low_commit_headroom(headroom);
}

/// Whether the card's memory in use has reached or exceeded the layer's target
/// (`crate::cardmem::Figures::target`: the budget less a sixteenth of it,
/// at least 256 MiB).
fn drawn_vram_pressure(used: u64, target: u64) -> bool {
    used >= target
}

/// Evaluates the VRAM guard from a `cardmem::figures()` sample.
/// Fails open (`false`) when figures are unavailable or report a zero budget,
/// matching `cardmem::may_grow`.
fn drawn_vram_guard_trips(figures: Option<crate::cardmem::Figures>) -> bool {
    figures.is_some_and(|f| f.budget != 0 && drawn_vram_pressure(f.used, f.target()))
}

/// Maximum hysteresis band below [`crate::cardmem::Figures::target`] required
/// before clearing [`DRAWN_VRAM_LOW`] after a transient VRAM spike.
const DRAWN_VRAM_RECOVERY_MAX: u64 = 256 << 20;

/// Advances [`DRAWN_VRAM_LOW`] from `was_low` given the latest card memory
/// sample: trips at `target` and recovers cleanly once usage drops at least
/// `(budget / 32).min(256 MiB)` below `target`.
fn drawn_vram_guard_next(was_low: bool, figures: Option<crate::cardmem::Figures>) -> bool {
    if !was_low {
        return drawn_vram_guard_trips(figures);
    }
    let Some(f) = figures.filter(|f| f.budget != 0) else {
        return true;
    };
    let margin = (f.budget / 32).min(DRAWN_VRAM_RECOVERY_MAX);
    f.used >= f.target().saturating_sub(margin)
}

/// Samples card memory (`crate::cardmem::figures`, held per frame and at most
/// 50 ms while none begins): never per pipeline nor under [`QUEUE`], only at
/// startup, every [`QUAD_COMMIT_CHECK_STRIDE`] kept pipelines, during recovery
/// re-checks under pressure, and from the progress thread while a batch runs.
fn refresh_drawn_vram_guard() {
    static WARNED: AtomicBool = AtomicBool::new(false);
    static RECOVERED: AtomicBool = AtomicBool::new(false);
    static UNKNOWN_WARNED: AtomicBool = AtomicBool::new(false);
    let was_low = DRAWN_VRAM_LOW.load(Ordering::Relaxed);
    let figures = crate::cardmem::figures();
    match figures.filter(|f| f.budget != 0) {
        Some(f) => {
            let now_low = drawn_vram_guard_next(was_low, Some(f));
            if now_low != was_low {
                DRAWN_VRAM_LOW.store(now_low, Ordering::Relaxed);
                if now_low {
                    if !WARNED.swap(true, Ordering::Relaxed) {
                        tracing::warn!(
                            used_mib = f.used >> 20,
                            budget_mib = f.budget >> 20,
                            target_mib = f.target() >> 20,
                            held = KEPT_USED_RESIDENT.load(Ordering::Relaxed),
                            "pipelines: the card's memory reached the layer's target; pausing used-pipeline and quad mask variant retention until headroom recovers (those held stay)"
                        );
                    }
                } else if !RECOVERED.swap(true, Ordering::Relaxed) {
                    tracing::info!(
                        used_mib = f.used >> 20,
                        budget_mib = f.budget >> 20,
                        target_mib = f.target() >> 20,
                        "pipelines: card memory headroom recovered; resuming used-pipeline and quad mask variant retention"
                    );
                }
            }
        }
        None => {
            if !UNKNOWN_WARNED.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    "pipelines: the card's memory could not be read; used-pipeline and quad mask variant retention continues without a VRAM guard until figures are available"
                );
            }
        }
    }
}

/// Both guards of used-pipeline and quad mask variant retention:
/// Windows commit/RAM and the card's memory.
fn refresh_drawn_guards() {
    refresh_quad_commit_guard();
    refresh_drawn_vram_guard();
}

/// Samples both memory guards once at startup before any residency decision
/// reads them, and periodically re-samples VRAM headroom while paused. Must not
/// be called under [`QUEUE`].
fn ensure_drawn_guards_sampled() {
    static SAMPLED: std::sync::Once = std::sync::Once::new();
    static RECHECK_TICKS: AtomicU64 = AtomicU64::new(0);
    SAMPLED.call_once(refresh_drawn_guards);
    if DRAWN_VRAM_LOW.load(Ordering::Relaxed)
        && RECHECK_TICKS.fetch_add(1, Ordering::Relaxed).is_multiple_of(16)
    {
        refresh_drawn_vram_guard();
    }
}

/// `LARP_DRAWN_PIPELINE_LIMIT`: how many previously-used graphics pipelines
/// are kept resident during warmup with nothing in this run asking for them.
/// Unset, empty, `default`, `unlimited` or `none`: [`USED_RESIDENT_CAP`]
/// (`5120`); `0`: none; `N`: at most `N`.
fn parse_drawn_pipeline_limit(value: Option<&str>) -> Result<Option<u64>, String> {
    let Some(v) = value.map(str::trim) else {
        return Ok(None);
    };
    if v.is_empty()
        || ["default", "unlimited", "none"]
            .iter()
            .any(|w| v.eq_ignore_ascii_case(w))
    {
        return Ok(None);
    }
    v.parse::<u64>().map(Some).map_err(|_| v.to_owned())
}

fn used_resident_cap() -> u64 {
    static LIMIT: OnceLock<u64> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        let raw = std::env::var("LARP_DRAWN_PIPELINE_LIMIT").ok();
        match parse_drawn_pipeline_limit(raw.as_deref()) {
            Ok(Some(limit)) => limit,
            Ok(None) => USED_RESIDENT_CAP,
            Err(bad) => {
                tracing::warn!(
                    value = %bad,
                    default = USED_RESIDENT_CAP,
                    "pipelines: LARP_DRAWN_PIPELINE_LIMIT is not a count; using default cap"
                );
                USED_RESIDENT_CAP
            }
        }
    })
}

/// Whether a quad mask variant is kept resident once made: yes, unless
/// Windows commit headroom fell below the guard floor
/// ([`refresh_quad_commit_guard`]) or the card's memory reached the layer's
/// target ([`refresh_drawn_vram_guard`]).
fn keeps_quad_variant(is_quad_variant: bool, commit_low: bool, vram_low: bool) -> bool {
    is_quad_variant && !commit_low && !vram_low
}

fn can_keep_quad_variant(is_quad_variant: bool) -> bool {
    if !is_quad_variant {
        return false;
    }
    ensure_drawn_guards_sampled();
    keeps_quad_variant(
        true,
        QUAD_COMMIT_LOW.load(Ordering::Relaxed),
        DRAWN_VRAM_LOW.load(Ordering::Relaxed),
    )
}

fn can_keep_used_resident_with(
    kept: u64,
    cap: u64,
    available_ram: Option<u64>,
    vram_low: bool,
) -> bool {
    !vram_low && kept < cap && available_ram.is_none_or(|avail| avail >= USED_MIN_AVAILABLE_RAM)
}

fn can_keep_used_resident() -> bool {
    ensure_drawn_guards_sampled();
    can_keep_used_resident_with(
        KEPT_USED_RESIDENT.load(Ordering::Relaxed),
        used_resident_cap(),
        crate::host::available_physical_ram(),
        DRAWN_VRAM_LOW.load(Ordering::Relaxed),
    )
}

fn reserve_used_resident_with(
    counter: &AtomicU64,
    cap: u64,
    available_ram: Option<u64>,
    vram_low: bool,
) -> bool {
    if vram_low || available_ram.is_some_and(|avail| avail < USED_MIN_AVAILABLE_RAM) {
        return false;
    }
    let mut cur = counter.load(Ordering::Relaxed);
    loop {
        if cur >= cap {
            return false;
        }
        match counter.compare_exchange_weak(cur, cur + 1, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return true,
            Err(next) => cur = next,
        }
    }
}

/// Reserves a used-resident slot under [`QUEUE`] using only cached/lock-free
/// guard state (`DRAWN_VRAM_LOW` + `available_physical_ram()`).
fn reserve_used_resident_slot() -> bool {
    reserve_used_resident_with(
        &KEPT_USED_RESIDENT,
        used_resident_cap(),
        crate::host::available_physical_ram(),
        DRAWN_VRAM_LOW.load(Ordering::Relaxed),
    )
}

/// Signalled whenever a worker has made a pipeline.
static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// Waiting allowed per title frame, over all threads.
const WAIT_BUDGET: Duration = Duration::from_millis(500);

/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

fn in_world() -> bool {
    !HOLD.load(Ordering::Acquire) && !AT_PHASES.load(Ordering::Acquire)
}

fn record_ask(p: &Arc<Pending>, frame: u64) {
    if p.asked.load(Ordering::Relaxed) == u64::MAX
        && p.asked.compare_exchange(u64::MAX, frame, Ordering::Relaxed, Ordering::Relaxed).is_ok()
    {
        super::created::note_used(&p.key);
        if let Some(base) = &p.base {
            // The next start makes the variant with its pipeline ([`listed`]).
            super::created::note_quad(&base.key);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WaitMode {
    Async,
    Budget(Duration),
    Sync,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReadyWait {
    SkipAsync,
    InWorldBudget(Duration),
    SyncWaitFor,
    LegacyMenuWait,
}

/// Parses `LARP_COMPILE_ASYNC`: opt-in (`1`, `on`, `true`, `yes`) returns
/// `Some(true)`, explicit disable (`0`, `off`, `false`, `no`) returns
/// `Some(false)`, and unset or empty returns `None` (defaulting to
/// synchronous waits unless an explicit `LARP_PIPELINE_WAIT_MS=<ms>` budget is
/// given).
fn parse_compile_async(raw: Option<&str>) -> Option<bool> {
    let trimmed = raw?.trim();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Some(true),
        "0" | "off" | "false" | "no" => Some(false),
        _ => {
            tracing::warn!(
                value = trimmed,
                "pipelines: LARP_COMPILE_ASYNC is not a switch word; keeping default synchronous waits (use 1 or 0)"
            );
            None
        }
    }
}

fn parse_wait_mode(compile_async: Option<bool>, raw_wait_ms: Option<&str>) -> WaitMode {
    if compile_async == Some(false) {
        return WaitMode::Sync;
    }
    let Some(raw) = raw_wait_ms.map(str::trim).filter(|s| !s.is_empty()) else {
        return if compile_async == Some(true) {
            WaitMode::Async
        } else {
            WaitMode::Sync
        };
    };
    if raw.eq_ignore_ascii_case("sync") {
        return WaitMode::Sync;
    }
    match raw.parse::<u64>() {
        Ok(ms) if ms > 0 => WaitMode::Budget(Duration::from_millis(ms)),
        _ if compile_async == Some(true) => WaitMode::Async,
        _ => WaitMode::Sync,
    }
}

fn wait_mode() -> WaitMode {
    static MODE: OnceLock<WaitMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let raw_async = std::env::var("LARP_COMPILE_ASYNC").ok();
        let compile_async = parse_compile_async(raw_async.as_deref());
        let raw = std::env::var("LARP_PIPELINE_WAIT_MS").ok();
        let mode = parse_wait_mode(compile_async, raw.as_deref());
        match mode {
            WaitMode::Async => {
                tracing::info!(
                    "pipelines: in-world non-screen graphics PSOs compile asynchronously without blocking draws (LARP_COMPILE_ASYNC)"
                );
            }
            WaitMode::Budget(d) => {
                tracing::info!(
                    budget_ms = d.as_millis() as u64,
                    "pipelines: in-world graphics PSOs use worker-only budgeted wait without render-thread compile (LARP_PIPELINE_WAIT_MS)"
                );
            }
            WaitMode::Sync => {
                tracing::info!(
                    compile_async = compile_async.unwrap_or(false),
                    "pipelines: synchronous pipeline waits enabled for all draws (LARP_COMPILE_ASYNC / LARP_PIPELINE_WAIT_MS=sync)"
                );
            }
        }
        mode
    })
}

fn in_world_wait_policy(lasting: bool, cull: bool, screen_pass: bool, is_in_world: bool, mode: WaitMode) -> ReadyWait {
    if lasting || cull || screen_pass {
        return ReadyWait::SyncWaitFor;
    }
    if !is_in_world {
        return match mode {
            WaitMode::Budget(_) | WaitMode::Async | WaitMode::Sync => ReadyWait::LegacyMenuWait,
        };
    }
    match mode {
        WaitMode::Async => ReadyWait::SkipAsync,
        WaitMode::Budget(d) => ReadyWait::InWorldBudget(d),
        WaitMode::Sync => ReadyWait::LegacyMenuWait,
    }
}

static SKIPPED: AtomicU64 = AtomicU64::new(0);

/// Opt-in bounded non-blocking skip window (`1500 ms`) when `LARP_PIPELINE_SKIP_MS=on`.
/// Off (`None`) by default so newly encountered in-world draws wait cleanly instead of
/// flickering surfaces or shadows while moving.
const DEFAULT_PIPELINE_SKIP_MS: u64 = 1500;
/// Above this many in-flight pipelines (e.g. a cold start's initial batch),
/// fall back to synchronous waits so carry-forward world passes do not miss.
const SKIP_QUEUED: u64 = 32;

fn parse_skip_cap(
    raw_skip_ms: Option<&str>,
    compile_async: Option<bool>,
    raw_wait_ms: Option<&str>,
) -> Option<Duration> {
    let _ = (compile_async, raw_wait_ms);
    let raw = raw_skip_ms.map(str::trim).filter(|s| !s.is_empty())?;
    if raw.eq_ignore_ascii_case("off") || raw.eq_ignore_ascii_case("sync") {
        return None;
    }
    if raw.eq_ignore_ascii_case("on") || raw.eq_ignore_ascii_case("true") {
        return Some(Duration::from_millis(DEFAULT_PIPELINE_SKIP_MS));
    }
    raw.parse::<u64>().ok().filter(|&ms| ms > 0).map(Duration::from_millis)
}

fn skip_cap() -> Option<Duration> {
    static CAP: OnceLock<Option<Duration>> = OnceLock::new();
    *CAP.get_or_init(|| {
        let raw_skip = std::env::var("LARP_PIPELINE_SKIP_MS").ok();
        let raw_async = std::env::var("LARP_COMPILE_ASYNC").ok();
        let raw_wait = std::env::var("LARP_PIPELINE_WAIT_MS").ok();
        let cap = parse_skip_cap(
            raw_skip.as_deref(),
            parse_compile_async(raw_async.as_deref()),
            raw_wait.as_deref(),
        );
        if let Some(d) = cap {
            tracing::info!(
                cap_ms = d.as_millis() as u64,
                max_queued = SKIP_QUEUED,
                "pipelines: in play, non-critical graphics draws skip while compiling up to cap (LARP_PIPELINE_SKIP_MS)"
            );
        }
        cap
    })
}

fn bounded_skip(p: &Pending, lasting: bool, cull: bool, screen_pass: bool, in_world_now: bool) -> bool {
    let Some(cap) = skip_cap() else {
        return false;
    };
    if lasting || cull || screen_pass || !in_world_now || waiting() > SKIP_QUEUED {
        return false;
    }
    let from = *p.skip_from.get_or_init(|| {
        static SAID: AtomicU64 = AtomicU64::new(0);
        let nth = SAID.fetch_add(1, Ordering::Relaxed) + 1;
        if nth <= 16 || nth.is_power_of_two() {
            tracing::info!(
                being_made = waiting(),
                nth,
                pipeline = %p.key,
                "pipeline: skipping in-world graphics draw while compiling (LARP_PIPELINE_SKIP_MS)"
            );
        }
        Instant::now()
    });
    from.elapsed() < cap
}

fn note_skip() {
    let n = SKIPPED.fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 || n.is_multiple_of(1000) {
        tracing::info!(
            skipped = n,
            being_made = WAITING.load(Ordering::Relaxed),
            "pipelines: draws skipped while their pipeline is made on workers"
        );
    }
}

/// A quad mask variant that is not lasting is never waited for unless
/// `LARP_QUAD_VARIANT_WAIT=1` ([`quad_variant_waits`]): its draw has the base
/// pipeline meanwhile (`draw::State::quad_pipeline`). A lasting one (its pixel
/// program bakes into a target kept across frames) keeps the wait: drawn whole
/// there, the pixels the mask leaves out would stay.
fn quad_wait_skips(lasting: bool, is_quad_variant: bool, quad_variant_waits: bool) -> bool {
    !lasting && is_quad_variant && !quad_variant_waits
}

/// Whether a draw waits for its quad mask variant (`Pending::quad_of`) being
/// made, `LARP_QUAD_VARIANT_WAIT=1` (the earlier behaviour). By default it
/// does not: a variant not made yet is made on workers instead of holding the
/// title's frame, while `draw::State::quad_pipeline` draws with its base
/// pipeline meanwhile.
fn quad_variant_waits() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_QUAD_VARIANT_WAIT").as_deref() == Ok("1");
        if on {
            tracing::info!("pipelines: draws wait for their quad mask variant being made (LARP_QUAD_VARIANT_WAIT)");
        }
        on
    })
}

/// The host pipeline if it is made (or waited on per policy); queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    let frame = crate::frame::current();
    record_ask(p, frame);
    if p.made.get().is_none() {
        let in_world_now = in_world();
        if quad_wait_skips(p.lasting(), p.base.is_some(), quad_variant_waits()) {
            // `quad_mask` variant: `draw::State::quad_pipeline` seamlessly falls
            // back to the base pipeline while workers compile the variant.
            start_at(p, REQUESTED, in_world_now);
            return None;
        }
        let cull = p.shaders.iter().any(|s| s.cull) && crate::cullfirst::on();
        let graphics = p.graphics.as_deref().or_else(|| p.base.as_ref().and_then(|b| b.graphics.as_deref()));
        let screen_pass = graphics.is_some_and(GraphicsState::screen_pass);
        match in_world_wait_policy(p.lasting(), cull, screen_pass, in_world_now, wait_mode()) {
            ReadyWait::SkipAsync => {
                start_at(p, REQUESTED, true);
                note_skip();
                return None;
            }
            ReadyWait::InWorldBudget(budget) => {
                start_at(p, REQUESTED, true);
                // In-world budgeted waits wait for workers only and never flip
                // `dropped_once` back to unbounded `wait_for()` / `make_here()`.
                wait_budgeted(p, frame, budget);
            }
            ReadyWait::SyncWaitFor => {
                start(p, REQUESTED);
                if waits_for_all() || cull || screen_pass || (in_world_now && p.lasting()) {
                    wait_for(p, frame);
                } else {
                    wait(p, frame);
                    if p.made.get().is_none() && p.lasting() && p.asked.load(Ordering::Relaxed) == frame {
                        wait_lasting(p, frame);
                    }
                }
            }
            ReadyWait::LegacyMenuWait => {
                if bounded_skip(p, p.lasting(), cull, screen_pass, in_world_now) {
                    start_at(p, REQUESTED, true);
                    note_skip();
                    return None;
                }
                start(p, REQUESTED);
                if !in_world_now
                    && !p.lasting()
                    && !p.dropped_once.load(Ordering::Relaxed)
                    && let WaitMode::Budget(budget) = wait_mode()
                {
                    wait_budgeted(p, frame, budget);
                    if p.made.get().is_none() {
                        p.dropped_once.store(true, Ordering::Relaxed);
                    }
                } else if waits_for_all() {
                    wait_for(p, frame);
                } else {
                    wait(p, frame);
                    if p.made.get().is_none() && p.lasting() && p.asked.load(Ordering::Relaxed) == frame {
                        wait_lasting(p, frame);
                    }
                }
            }
        }
    }
    p.made.get()?.as_ref()
}

/// Whether a draw or dispatch whose pipeline is being made waits for it,
/// however long that takes: nothing is dropped for a pipeline that is
/// being made. On where the title's watchdog can be fed
/// ([`feed_watchdog_at`]: this build of the title); otherwise the frame's
/// budget ([`wait`]) and the waits past it ([`wait_lasting`]).
///
/// Two cold runs dropped the first frames of work the title
/// sets up once and then carries from frame to frame (hair strands, the
/// sky's and the lights' caches), and stayed wrong minutes after every
/// pipeline was made (hair broken, the scene darker); a warm run,
/// same build, dropped almost nothing and was right. A warm run's late
/// pipeline is rare (18 first drops in all of it) and costs one load or
/// compile (a tenth of a second mostly; graphics ones are made on the
/// waiting thread), so it is waited for too.
fn waits_for_all() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = HEARTBEAT.load(Ordering::Relaxed) != 0;
        tracing::info!(
            on,
            "pipelines: draws and dispatches wait for every pipeline being made, however long (where the title's \
             watchdog is fed)"
        );
        on
    })
}

/// The title's watchdog heartbeat (0: not known for this build).
static HEARTBEAT: AtomicUsize = AtomicUsize::new(0);

/// The title's watchdog heartbeat is at `at` (`larp_loader::watchdog_heartbeat`).
pub(crate) fn feed_watchdog_at(at: usize) {
    HEARTBEAT.store(at, Ordering::Relaxed);
    feeder();
}

/// Whether the watchdog is fed for the whole run and not only while a title
/// thread waits for a pipeline: with GPU-based validation on
/// (`LARP_D3D12_GBV` with the debug layer; [`crate::host::d3d12_gbv_on`]). Validation
/// patches every shader, a pipeline's first use then takes a third of a
/// second to a second with no title thread in [`wait_for`], and the
/// world's first frame outlasts the watchdog's 30 seconds (one run
/// was ended by the watchdog). A frame's time under validation
/// says nothing the watchdog should judge.
fn feeds_always() -> bool {
    crate::host::d3d12_gbv_on()
}

/// Title threads waiting in [`wait_for`] now.
static IN_WAIT: AtomicU64 = AtomicU64::new(0);

/// A stretch of time in which title threads waited for pipelines
/// ([`wait_for`]), from the first wait to the last one's end with less
/// than a second between waits.
struct Episode {
    began: Instant,
    frame: u64,
    /// Library loads and compiles so far when it began, and those made by
    /// title threads ([`MADE_HERE`]).
    made: u64,
    here: u64,
    waits: u64,
    longest: Duration,
    /// When the last wait ended (`None` while one is under way).
    ended: Option<Instant>,
    /// When it was last said while under way ([`tell_episode`]).
    told: Option<Instant>,
}

static EPISODE: Mutex<Option<Episode>> = Mutex::new(None);

/// Library loads and compiles so far.
fn made_so_far() -> u64 {
    super::blobs::MADE.load(Ordering::Relaxed) + super::blobs::LOADED.load(Ordering::Relaxed)
}

/// Episodes under a second, and their milliseconds (said in the
/// "host pipelines: all made" line).
static SHORT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Every microsecond a title thread spent in a pipeline wait scope, sampled
/// or not, including time in a compile past the frame's budget. Sequential
/// waits for one draw add up; the scopes do not nest.
static BLOCKED_US: AtomicU64 = AtomicU64::new(0);

/// [`BLOCKED_US`] in ms, for the log.
fn blocked_ms() -> f64 {
    BLOCKED_US.load(Ordering::Relaxed) as f64 / 1e3
}

/// Waits for `p` until it is made: on this thread if no worker has taken
/// it, else until the worker is done. The watchdog is fed meanwhile
/// ([`feeder`]).
///
/// A compute pipeline is made here too, not put at the front of the queue
/// for a worker: in one cold run a thread that waited hid the title's next
/// dispatch, so one pipeline was made at a time (240 compute
/// pipelines, one or two in flight, 7 of the 8 workers idle). With every
/// pipeline queued at creation ([`created`]) the workers are all busy, and
/// a pipeline put at the front waited for one of them to come free; made
/// here, the title's next need is a compiler of its own beside the
/// workers. (The budgeted waits leave compute to the workers: a compile
/// can take many seconds, and those waits can end.)
fn wait_for(p: &Arc<Pending>, frame: u64) {
    let _zone = larp_tracy::zone!("pipeline: wait until made");
    feeder();
    if IN_WAIT.fetch_add(1, Ordering::Relaxed) == 0 {
        let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
        match episode.as_mut() {
            Some(e) => e.ended = None,
            None => {
                *episode = Some(Episode {
                    began: Instant::now(),
                    frame,
                    made: made_so_far(),
                    here: MADE_HERE.load(Ordering::Relaxed),
                    waits: 0,
                    longest: Duration::ZERO,
                    ended: None,
                    told: None,
                })
            }
        }
    }
    let started = Instant::now();
    if claim(p) {
        let _noted = crate::stall::doing(crate::stall::Doing::PipelineMake, frame);
        make_here(p);
    } else {
        let _noted = crate::stall::doing(crate::stall::Doing::PipelineWait, frame);
        // A worker took it ([`claim`] saw it taken, and [`Queue::pop`] set
        // its maker under the same lock): it runs below normal, this thread
        // does not, so it is raised for as long as it makes it.
        boost_maker(p);
        let (lock, done) = &DONE;
        let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut said = Duration::from_secs(60);
        while p.made.get().is_none() {
            held = done.wait_timeout(held, Duration::from_secs(1)).unwrap_or_else(|e| e.into_inner()).0;
            if started.elapsed() >= said {
                said *= 2;
                tracing::warn!(
                    s = started.elapsed().as_secs(),
                    being_made = waiting(),
                    shaders = ?p.shaders,
                    "pipeline: a draw or dispatch is still waiting for it"
                );
            }
        }
    }
    let waited = started.elapsed();
    BLOCKED_US.fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
    let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(e) = episode.as_mut() {
        e.waits += 1;
        e.longest = e.longest.max(waited);
        if IN_WAIT.fetch_sub(1, Ordering::Relaxed) == 1 {
            e.ended = Some(Instant::now());
        }
    } else {
        IN_WAIT.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Ends the episode if no wait is under way and the last ended a second
/// ago or more: said in a line if it took a second or more.
fn end_episode() {
    let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(e) = episode.as_ref() else { return };
    let Some(ended) = e.ended else { return };
    if IN_WAIT.load(Ordering::Relaxed) != 0 || ended.elapsed() < Duration::from_secs(1) {
        return;
    }
    let took = ended.duration_since(e.began);
    if took >= Duration::from_secs(1) {
        let (from_blob, compiled) = super::blobs::in_play_counts();
        tracing::debug!(
            frames_begun_meanwhile = crate::frame::current().saturating_sub(e.frame),
            first_frame = e.frame,
            s = format_args!("{:.1}", took.as_secs_f64()),
            pipelines_made_meanwhile = made_so_far().saturating_sub(e.made),
            made_by_title_threads = MADE_HERE.load(Ordering::Relaxed).saturating_sub(e.here),
            created_in_play = from_blob.n + compiled.n,
            created_in_play_from_blob = from_blob.n,
            from_blob_driver_ms = format_args!("{:.1}", from_blob.total_ms),
            from_blob_longest_ms = format_args!("{:.1}", from_blob.longest_ms),
            created_in_play_compiled = compiled.n,
            compiled_driver_ms = format_args!("{:.1}", compiled.total_ms),
            compiled_longest_ms = format_args!("{:.1}", compiled.longest_ms),
            blocked_ms_total = format_args!("{:.3}", blocked_ms()),
            waits = e.waits,
            longest_s = format_args!("{:.1}", e.longest.as_secs_f64()),
            still_being_made = waiting(),
            "pipelines: title threads waited for pipelines being made"
        );
    } else {
        SHORT[0].fetch_add(1, Ordering::Relaxed);
        SHORT[1].fetch_add(took.as_millis() as u64, Ordering::Relaxed);
    }
    *episode = None;
}

/// Says an episode under way every 30 s (its end is said by
/// [`end_episode`]; in one run it never ended, and no single wait reached
/// the minute that [`wait_for`] warns at): how long so far, the pipelines
/// made meanwhile (by anyone: loaded or compiled), and who is making what.
fn tell_episode() {
    const EVERY: Duration = Duration::from_secs(30);
    let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(e) = episode.as_mut() else { return };
    if e.told.unwrap_or(e.began).elapsed() < EVERY {
        return;
    }
    e.told = Some(Instant::now());
    let workers = WORKERS.load(Ordering::Relaxed);
    let busy = BUSY.load(Ordering::Relaxed);
    tracing::debug!(
        s = e.began.elapsed().as_secs(),
        first_frame = e.frame,
        frames_begun_meanwhile = crate::frame::current().saturating_sub(e.frame),
        pipelines_made_meanwhile = made_so_far().saturating_sub(e.made),
        made_by_title_threads = MADE_HERE.load(Ordering::Relaxed).saturating_sub(e.here),
        waits_ended = e.waits,
        title_threads_waiting = IN_WAIT.load(Ordering::Relaxed),
        title_threads_making = HERE_NOW.load(Ordering::Relaxed),
        workers_making = busy,
        workers_idle = workers.saturating_sub(busy),
        being_made = waiting(),
        "pipelines: title threads are waiting for pipelines being made (every 30 s while it lasts)"
    );
}

/// Starts, once, the thread that feeds the title's watchdog twice a second
/// while pipelines are queued or being made ([`WAITING`]) or a title thread
/// waits for one, or all the time ([`feeds_always`]) (its heartbeat changes,
/// as when the title advances: the watchdog ends the title after 30 seconds
/// without a change), and ends the wait episodes ([`end_episode`]).
fn feeder() {
    if SHUTDOWN.load(Ordering::Acquire) {
        return;
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        if SHUTDOWN.load(Ordering::Acquire) {
            return;
        }
        let spawned = std::thread::Builder::new().name("larp-watchdog-feed".into()).spawn(|| {
            let mut fed = false;
            loop {
                std::thread::sleep(Duration::from_millis(500));
                if SHUTDOWN.load(Ordering::Acquire) {
                    break;
                }
                let at = HEARTBEAT.load(Ordering::Relaxed);
                if at != 0
                    && (WAITING.load(Ordering::Relaxed) != 0
                        || IN_WAIT.load(Ordering::Relaxed) != 0
                        || AT_PHASES.load(Ordering::Relaxed)
                        || feeds_always())
                {
                    // SAFETY: the heartbeat of this build of the title
                    // (`larp_loader::watchdog_heartbeat`), an aligned
                    // 8-byte value in its mapped data; the title only
                    // stores times there and compares them.
                    unsafe { (*(at as *const AtomicU64)).fetch_add(1, Ordering::Relaxed) };
                    FEEDS.fetch_add(1, Ordering::Relaxed);
                    if !fed {
                        fed = true;
                        if feeds_always() {
                            tracing::info!("title's watchdog: fed for the whole run (GPU-based validation is on)");
                        } else {
                            tracing::info!("title's watchdog: fed while pipelines are being made");
                        }
                    }
                }
                end_episode();
                tell_episode();
            }
        });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "title's watchdog: no thread to feed it");
        }
    });
}

/// Times the watchdog was fed ([`feeder`]).
static FEEDS: AtomicU64 = AtomicU64::new(0);

/// The waits past the frame's budget ([`wait_lasting`]) go only to work
/// the title asks for once (as first made they did not):
///
/// - Only in the frame a pipeline is first asked for. A program the title
///   runs every frame asks again in the next one and loses one frame's
///   output; one it runs once has no next frame. At world entry in one cold run
///   753 pipelines' lasting work and 562 others
///   were dropped in one frame; "made after drops" showed most of them
///   running every frame (CS_ComputeImposterTransform: 16,294 dispatches
///   dropped over 54 frames), and 15 of the 17 waits were lost, at
///   4 s a frame, until the 60 s the run had were gone.
/// - The pipeline waited for goes to the front of the queue: it waited
///   behind the 1,145 asked for before it, which a 4 s wait cannot outlast.
/// - In place of 60 s per run: waits bank a quarter of the time that
///   passes, up to this, so later once-work (a character baked as it
///   streams in) still finds some, and frames are held for no more than a
///   quarter of any long stretch.
const LASTING_BANK: Duration = Duration::from_secs(8);

/// Puts `p`, asked for and not taken by a worker yet, at the front of the queue.
fn bump(p: &Arc<Pending>) {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if p.queue_state.load(Ordering::Relaxed) == REQUESTED {
        // The entry further back is passed over once a worker has taken it.
        queue.requested.push_front(p.clone());
    }
}

/// A draw or dispatch keeps what it would write when its pipeline is still
/// being made:
///
/// - A graphics pipeline no worker has taken yet is made by the title's
///   thread that waits for it, within the frame's wait ([`wait`]), not
///   behind the queued ones. In one run the workers were
///   at the compute programs a change had made new (1,757 queued), and the
///   decoration bake's first draw (`PS_BakeDecorations`) waited
///   its 500 ms for one of them to come free and was dropped: its pipeline
///   was made 0.8 s after its first bind, the driver's part in 11 ms.
///   Graphics pipelines took a driver at most 2.1 s in those runs
///   (90% under 0.45 s); compute pipelines up to 14 s (90% under 2.6 s),
///   and are left to the workers.
/// - A draw or dispatch whose loss lasts ([`Pending::lasting`]) waits on
///   past the frame's wait ([`wait_lasting`]).
///
/// Takes `p` from the queue for the calling thread to make, if it is queued
/// and no worker has taken it ([`Queue::pop`] passes it over then); whether
/// it did.
fn claim(p: &Pending) -> bool {
    let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let state = p.queue_state.load(Ordering::Relaxed);
    if state != QUEUED && state != REQUESTED {
        return false;
    }
    p.queue_state.store(MAKING, Ordering::Relaxed);
    true
}

/// Makes `p` on this thread ([`claim`]ed): counted as a worker counts it,
/// and the last one made says the queue ran out as a worker would (in one run
/// title threads made the last ones of world entry, and the "all
/// made" line after it never came).
///
/// Its creation is counted towards the in-play split
/// ([`super::blobs::in_play`]).
fn make_here(p: &Pending) {
    HERE_NOW.fetch_add(1, Ordering::Relaxed);
    super::blobs::in_play(|| p.make());
    HERE_NOW.fetch_sub(1, Ordering::Relaxed);
    MADE_HERE.fetch_add(1, Ordering::Relaxed);
    finished(p);
}

/// Pipelines made by the title's threads that waited for them ([`claim`]).
static MADE_HERE: AtomicU64 = AtomicU64::new(0);
/// Title threads making a pipeline now ([`make_here`]), workers making one
/// now, and workers started ([`workers`]).
static HERE_NOW: AtomicU64 = AtomicU64::new(0);
static BUSY: AtomicU64 = AtomicU64::new(0);
static WORKERS: AtomicU64 = AtomicU64::new(0);

/// Pipelines being made now, by workers and by title threads.
pub(crate) fn making_now() -> u64 {
    BUSY.load(Ordering::Relaxed) + HERE_NOW.load(Ordering::Relaxed)
}

/// What all of a frame's waits past its budget may take ([`wait_lasting`]).
const LASTING_FRAME: Duration = Duration::from_secs(4);

/// Waits on for `p` after the frame's budget ([`wait`]) when what its draw
/// or dispatch writes would be lost for good: up to [`LASTING_FRAME`] for
/// all of a frame's such waits together, and what is banked
/// ([`LASTING_BANK`]), so no frame is held anywhere near the title's watchdog (about 30 s
/// without its main thread advancing, `larp-loader` `hooks`). A compute
/// pipeline is waited for, not made here: one can take a driver many
/// seconds, and a wait can end.
fn wait_lasting(p: &Arc<Pending>, frame: u64) {
    let _zone = larp_tracy::zone!("pipeline: wait past the frame's budget");
    /// The frame `frame_spent` is of; what was taken of it; what is
    /// banked ([`LASTING_BANK`]) and when that was last counted.
    struct Spent {
        frame: u64,
        frame_spent: Duration,
        bank: Option<(Duration, Instant)>,
    }
    static SPENT: Mutex<Spent> = Mutex::new(Spent {
        frame: u64::MAX,
        frame_spent: Duration::ZERO,
        bank: None,
    });
    let left = {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        if spent.frame != frame {
            (spent.frame, spent.frame_spent) = (frame, Duration::ZERO);
        }
        let now = Instant::now();
        let (banked, at) = spent.bank.unwrap_or((LASTING_BANK, now));
        let room = (banked + now.duration_since(at) / 4).min(LASTING_BANK);
        spent.bank = Some((room, now));
        let left = LASTING_FRAME.saturating_sub(spent.frame_spent).min(room);
        spent.frame_spent += left;
        if let Some((banked, _)) = spent.bank.as_mut() {
            *banked = banked.saturating_sub(left);
        }
        left
    };
    if left.is_zero() {
        return;
    }
    let started = Instant::now();
    if !p.computes() && claim(p) {
        make_here(p);
    } else {
        bump(p);
        until_made(p, left);
    }
    let whole = started.elapsed();
    BLOCKED_US.fetch_add(whole.as_micros() as u64, Ordering::Relaxed);
    let waited = whole.min(left);
    {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        if spent.frame == frame {
            spent.frame_spent = spent.frame_spent.saturating_sub(left - waited);
        }
        if let Some((banked, _)) = spent.bank.as_mut() {
            *banked = (*banked + (left - waited)).min(LASTING_BANK);
        }
    }
    let kept = p.made.get().is_some();
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::debug!(
            frame,
            ms = waited.as_millis() as u64,
            kept,
            "pipeline: a draw or dispatch whose loss would last waited for it past the frame's budget (the first)"
        );
    });
    KEPT[usize::from(!kept)].fetch_add(1, Ordering::Relaxed);
    KEPT_MS.fetch_add(waited.as_millis() as u64, Ordering::Relaxed);
}

/// Waits past the frames' budgets ([`wait_lasting`]) that ended with the
/// pipeline made, and those that did not; and their milliseconds.
static KEPT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static KEPT_MS: AtomicU64 = AtomicU64::new(0);

/// Waits until `p` is made or `left` has passed. At each wake the worker
/// making it, once one has taken it, is raised to normal priority
/// ([`boost_maker`]), outside `DONE`'s lock; `made` is looked at under the
/// lock before each wait, and set before the lock is taken to notify, so no
/// notification is missed. A pipeline still queued when the wait begins has
/// no maker to raise, and the next wake may be its own completion: the
/// worker that takes it raises itself then, the ask being made before
/// ([`boost_on_pop`]).
fn until_made(p: &Pending, left: Duration) {
    let started = Instant::now();
    let (lock, done) = &DONE;
    loop {
        boost_maker(p);
        let held = lock.lock().unwrap_or_else(|e| e.into_inner());
        if p.made.get().is_some() {
            break;
        }
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        let _ = done.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner());
    }
}

/// The key of the quad mask variant of the pipeline with `key`.
fn quad_key(key: &str) -> String {
    blake3::hash(format!("{key} quad mask").as_bytes()).to_hex()[..32].to_owned()
}

/// Title pipelines by key: the title's creation of one the list named
/// gets the one queued or made already, and so does a second creation of
/// the same.
static SHARED: Mutex<Option<HashMap<String, Arc<Pending>>>> = Mutex::new(None);

/// The one pipeline with `p`'s key.
pub(crate) fn shared(p: Pending) -> Arc<Pending> {
    let mut shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
    let arc = shared
        .get_or_insert_with(HashMap::new)
        .entry(p.key.clone())
        .or_insert_with(|| Arc::new(p))
        .clone();
    if super::created::is_seeded_used(&arc.key) {
        arc.used.store(true, Ordering::Relaxed);
    }
    arc
}

/// Hands `p` to the workers unless it is queued or made, or one of its
/// shaders is skipped (`LARP_SKIP_PIPELINES`).
fn queue(p: &Arc<Pending>) {
    // One made and released already has its blob: its first draw makes it.
    if p.warmed.load(Ordering::Relaxed) {
        return;
    }
    if super::skipped_shader(&p.shaders).is_none() && !p.shaders.is_empty() {
        start(p, QUEUED);
    }
}

/// At the title's creation of a pipeline: the one with its key, queued for
/// the workers. The first creation starts the listed ones ([`listed`]).
pub(crate) fn created(p: Pending) -> Arc<Pending> {
    if SHUTDOWN.load(Ordering::Acquire) {
        return shared(p);
    }
    static LISTED: std::sync::Once = std::sync::Once::new();
    LISTED.call_once(listed);
    CREATED[usize::from(p.computes())].fetch_add(1, Ordering::Relaxed);
    let p = shared(p);
    queue(&p);
    p
}

/// Queues every pipeline the list of earlier runs names
/// (`super::created`), on a thread of its own, and starts the progress
/// ([`progress`]). The title creates its first pipelines in its first
/// seconds, before its menu; from then the workers have the whole set, the
/// second batch included, which the title itself creates only when its
/// world loads.
///
/// Prewarm quad mask variants ([`Pending::quad_of`]) only for pipeline
/// keys a previous draw requested. Many pipelines share render targets
/// with fading draws but never use the mask. A first request for a new
/// variant is handled by [`ready`], including its usual cache lookup.
///
/// With `background` (`LARP_PIPELINE_HOLD=drawn`), those no earlier run drew
/// (not [`Pending::used`]) go to the background lane ([`Queue::push_background`]).
fn flush_listed_batch(
    batch: &mut Vec<(Pending, bool, bool)>,
    used_keys: &std::collections::HashSet<String>,
    has_workers: bool,
    background: bool,
    queued: &mut u64,
    variants: &mut u64,
) {
    if batch.is_empty() {
        return;
    }
    let resolved: Vec<Arc<Pending>> = {
        let mut shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
        let map = shared.get_or_insert_with(HashMap::new);
        let mut out = Vec::with_capacity(batch.len());
        for (p_new, is_used, want_quad) in batch.drain(..) {
            let p = map.entry(p_new.key.clone()).or_insert_with(|| Arc::new(p_new)).clone();
            if is_used {
                p.used.store(true, Ordering::Relaxed);
            }
            *queued += 1;
            let quad = if want_quad {
                let q_new = Pending::quad_of(&p);
                let q_used = used_keys.contains(&q_new.key) || super::created::is_seeded_used(&q_new.key);
                let q = map.entry(q_new.key.clone()).or_insert_with(|| Arc::new(q_new)).clone();
                if q_used {
                    q.used.store(true, Ordering::Relaxed);
                }
                *variants += 1;
                Some(q)
            } else {
                None
            };
            out.push(p);
            if let Some(q) = quad {
                out.push(q);
            }
        }
        out
    };
    let candidates: Vec<Arc<Pending>> = resolved
        .into_iter()
        .filter(|p| {
            !p.warmed.load(Ordering::Relaxed)
                && super::skipped_shader(&p.shaders).is_none()
                && !p.shaders.is_empty()
        })
        .collect();
    if !has_workers {
        for p in candidates {
            if SHUTDOWN.load(Ordering::Acquire) {
                break;
            }
            start(&p, QUEUED);
        }
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if SHUTDOWN.load(Ordering::Acquire) {
        return;
    }
    let [mut added, mut added_background] = [0u64; 2];
    for p in candidates {
        if background && !p.used.load(Ordering::Relaxed) {
            if queue.push_background(&p) == Some(true) {
                added += 1;
                added_background += 1;
            }
        } else if queue.push(&p, QUEUED) == Some(true) {
            added += 1;
        }
    }
    // Counted under the lock, before a worker can take one and count it made.
    if added > 0 {
        let prev = WAITING.fetch_add(added, Ordering::Relaxed);
        BACKGROUND_WAITING.fetch_add(added_background, Ordering::Relaxed);
        let peak = prev + added;
        PEAK.fetch_max(peak, Ordering::Relaxed);
        HOLD_PEAK.fetch_max(peak, Ordering::Relaxed);
    }
    drop(queue);
    if added > 0 {
        AVAILABLE.notify_all();
    }
}

fn pending_from_listed<'a>(
    listed: &super::created::Listed<'a>,
    states: &mut super::created::GraphicsStates<'a>,
    stored: &mut super::created::ListedShaders<'_>,
) -> Result<(Pending, bool), String> {
    let is_compute = matches!(listed.shaders(), [("compute", _)]);
    let (graphics, described) = listed.graphics_cached(states);
    let shaders: Option<Vec<Arc<Shader>>> = listed
        .shaders()
        .iter()
        .map(|&(stage, hash)| stored.resolve(stage, hash))
        .collect();
    let Some(shaders) = shaders else {
        return Err(listed.key_with(described));
    };
    Ok((Pending::new_described(shaders, graphics, described), is_compute))
}

fn listed() {
    {
        let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        if SHUTDOWN.load(Ordering::Acquire) {
            LISTED_QUEUED.store(true, Ordering::Relaxed);
            return;
        }
        HOLD.store(true, Ordering::Release);
        THROTTLED.notify_all();
        AVAILABLE.notify_all();
    }
    let spawned = std::thread::Builder::new().name("larp-pipelines-listed".into()).spawn(|| {
        const LISTED_BATCH: usize = 1024;
        let began = Instant::now();
        // Before any listed pipeline is queued: those it names are then
        // passed over undescribed (`Pending::make`).
        super::manifest::load();
        let catalog = super::created::load_startup_catalog_with_whole();
        let mut stored = super::created::ListedShaders::new(&catalog.shader_bytes);
        let mut states = super::created::GraphicsStates::default();
        let has_workers = workers();
        // `LARP_PIPELINE_HOLD=drawn`: what no earlier run drew is made in the
        // background lane. Not without a record of draws (a first run, a cache
        // of another build), nor for `--preload`, which makes everything.
        let background = has_workers
            && hold_drawn_with(hold_drawn(), preload_active(), catalog.used.len());
        let mut disk_keys = std::collections::HashSet::new();
        let [mut listed_total, mut queued, mut variants, mut without_shader] = [0u64; 4];

        // Order: compute first (streamed directly into batches so workers start
        // compiling immediately), then previously-used graphics PSOs (in
        // `used-pipelines.txt`), then remaining warmup graphics PSOs.
        let mut used_graphics = Vec::new();
        let mut other_graphics = Vec::new();
        let mut batch = Vec::with_capacity(LISTED_BATCH);

        let whole = super::created::visit_listed(&catalog.list_bytes, |listed| {
            if SHUTDOWN.load(Ordering::Acquire) {
                return;
            }
            listed_total += 1;
            let (p_new, is_compute) = match pending_from_listed(&listed, &mut states, &mut stored) {
                Ok(built) => built,
                Err(missing_key) => {
                    disk_keys.insert(missing_key);
                    without_shader += 1;
                    return;
                }
            };
            // A container first resolved under another stage keeps that stage.
            let same = p_new.shaders.iter().zip(listed.shaders()).all(|(s, &(stage, _))| s.stage == stage);
            disk_keys.insert(if same { p_new.key.clone() } else { listed.key_cached(&mut states) });
            let want_quad = !is_compute && p_new.graphics.is_some() && catalog.quads.contains(&p_new.key);
            let is_used = catalog.used.contains(&p_new.key) || super::created::is_seeded_used(&p_new.key);
            if is_compute {
                batch.push((p_new, is_used, want_quad));
                if batch.len() >= LISTED_BATCH {
                    flush_listed_batch(&mut batch, &catalog.used, has_workers, false, &mut queued, &mut variants);
                }
            } else if is_used {
                used_graphics.push((p_new, true, want_quad));
            } else {
                other_graphics.push((p_new, false, want_quad));
            }
        });
        drop(states);
        drop(catalog.list_bytes);
        flush_listed_batch(&mut batch, &catalog.used, has_workers, false, &mut queued, &mut variants);

        // Compute programs and drawn graphics are always waited for; the rest
        // go to the background lane when it is on.
        for (list, lane) in [(&mut used_graphics, false), (&mut other_graphics, background)] {
            for item in list.drain(..) {
                if SHUTDOWN.load(Ordering::Acquire) {
                    break;
                }
                batch.push(item);
                if batch.len() >= LISTED_BATCH {
                    flush_listed_batch(&mut batch, &catalog.used, has_workers, lane, &mut queued, &mut variants);
                }
            }
            flush_listed_batch(&mut batch, &catalog.used, has_workers, lane, &mut queued, &mut variants);
        }

        if super::blobs::dir().is_some() && !SHUTDOWN.load(Ordering::Acquire) {
            let shader_hashes = stored.shader_hashes();
            let shaders_whole = stored.whole();
            drop(stored);
            drop(catalog.shader_bytes);
            super::created::seed_disk(
                disk_keys,
                whole,
                shader_hashes,
                shaders_whole,
                catalog.quads,
                catalog.used,
                catalog.fingerprints,
            );
        }

        tracing::info!(
            listed = listed_total,
            queued,
            quad_mask_variants = variants,
            without_a_stored_shader = without_shader,
            in_background = BACKGROUND_WAITING.load(Ordering::Relaxed),
            ms = began.elapsed().as_millis() as u64,
            "pipelines: those of the title's creations in earlier runs are queued"
        );
        LISTED_QUEUED.store(true, Ordering::Relaxed);
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "pipelines: no thread to queue the listed ones");
        LISTED_QUEUED.store(true, Ordering::Relaxed);
    }
    progress();
}

/// Whether [`listed`] has queued all it had.
static LISTED_QUEUED: AtomicBool = AtomicBool::new(false);

/// Whether the title is kept at its menu ([`holding_input`]).
static HOLD: AtomicBool = AtomicBool::new(false);
/// Set once `--preload` / teardown begins so background workers stop and no new
/// threads are spawned.
static SHUTDOWN: AtomicBool = AtomicBool::new(false);

pub(crate) fn shutting_down() -> bool {
    SHUTDOWN.load(Ordering::Acquire)
}

fn begin_shutdown() {
    let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    SHUTDOWN.store(true, Ordering::Release);
    AVAILABLE.notify_all();
    THROTTLED.notify_all();
}

/// Whether the title gets no input yet: from its first creation of a
/// pipeline until the workers' queue has been empty for [`HOLD_EMPTY`]
/// with the listed pipelines queued. The title's menu shows and its world
/// does not start; the menu's own first batch is created within 4 s of
/// the first creation (58,003 graphics pipelines), far
/// faster than the workers make it, so a queue that long empty has no
/// more coming before a button is pressed. Held once: the pipelines the title creates
/// later (the second batch of a first run, with no list; tens in play)
/// are made beside the title.
pub fn holding_input() -> bool {
    HOLD.load(Ordering::Acquire)
}

/// Releases the menu input hold, wakes all workers under [`QUEUE`], and
/// wakes the DXCache trimmer outside [`QUEUE`] so dead warmup working-set
/// pages release immediately instead of waiting up to 60 s.
fn release_hold() {
    {
        let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        HOLD.store(false, Ordering::Release);
        AVAILABLE.notify_all();
    }
    crate::drivercache::trim_now();
    super::shed_dxil();
}

fn preload_active() -> bool {
    preload_asked(std::env::var("LARP_PRELOAD").ok().as_deref())
}

/// `LARP_PIPELINE_HOLD=drawn` (off unless set; issue #617): the menu hold and
/// [`wait_until_all_made`] wait only for the listed pipelines an earlier run
/// drew, every compute program, and what the title creates; the other listed
/// graphics pipelines are made in the background lane ([`Queue::push_background`])
/// by the same workers, after everything else. A draw that asks for one moves
/// it ahead as before ([`ready`]).
fn parse_hold_drawn(raw: Option<&str>) -> Option<bool> {
    let raw = raw.map(str::trim).filter(|v| !v.is_empty())?;
    Some(raw.eq_ignore_ascii_case("drawn"))
}

fn hold_drawn() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("LARP_PIPELINE_HOLD").ok();
        match parse_hold_drawn(raw.as_deref()) {
            Some(on) => {
                if !on {
                    tracing::warn!(
                        value = raw.as_deref().unwrap_or_default(),
                        "LARP_PIPELINE_HOLD: only `drawn` is known; waiting for every queued pipeline"
                    );
                }
                on
            }
            None => false,
        }
    })
}

/// Whether the background lane is used: asked for, not a preload, and with a
/// record of the pipelines earlier runs drew (`drawn`, how many it names).
fn hold_drawn_with(asked: bool, preload: bool, drawn: usize) -> bool {
    if asked && !preload && drawn == 0 {
        tracing::info!("LARP_PIPELINE_HOLD=drawn: no record of drawn pipelines yet; waiting for every queued one");
    }
    asked && !preload && drawn > 0
}

const HOLD_EMPTY: Duration = Duration::from_secs(3);
/// Maximum remaining queue depth eligible for stuck-compile timeout release.
const STUCK_LEFT: u64 = 16;
/// Seconds without any pipeline finishing before releasing the wait bar when `waiting <= STUCK_LEFT`.
const STUCK_AFTER: Duration = Duration::from_secs(90);

/// Tracks whether the pipeline compile queue appears wedged on a small tail of pipelines.
struct StuckTracker {
    last_finished: u64,
    stalled_since: Option<Instant>,
}

impl StuckTracker {
    fn new(finished: u64, _now: Instant) -> Self {
        Self {
            last_finished: finished,
            stalled_since: None,
        }
    }

    fn observe(&mut self, finished: u64, waiting: u64, now: Instant) -> bool {
        if waiting == 0 || waiting > STUCK_LEFT || finished != self.last_finished {
            self.last_finished = finished;
            self.stalled_since = (waiting > 0 && waiting <= STUCK_LEFT).then_some(now);
            return false;
        }
        let since = *self.stalled_since.get_or_insert(now);
        now.saturating_duration_since(since) >= STUCK_AFTER
    }
}

/// Whether the title stands in [`wait_until_all_made`] (its watchdog is
/// fed meanwhile, [`feeder`]).
static AT_PHASES: AtomicBool = AtomicBool::new(false);

fn set_at_phases(on: bool) {
    let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    AT_PHASES.store(on, Ordering::Release);
    if on {
        THROTTLED.notify_all();
    }
    AVAILABLE.notify_all();
}

/// Returns when no pipeline is queued or being made: called on the
/// title's thread where the title itself waits for all its pipeline jobs,
/// at the end of the routine that builds its render phases
/// (`frame_render_phases_create`).
/// That routine's constructors create the
/// title's second batch, some 23,500 pipelines, after the start is
/// pressed, and then wait with no limit for the console's compiles; here
/// a creation returns at once, so that wait is over at once and the world
/// started 23 s later with the batch still being made. In a run whose
/// list named the batch ([`listed`]) the queue is empty by then, and this
/// returns at once; in a first run the title stands on its loading screen
/// until the batch is made, the count at the top ([`progress`]).
/// The background lane is not waited for (`LARP_PIPELINE_HOLD=drawn`).
pub fn wait_until_all_made() {
    let began = Instant::now();
    let waiting = foreground_waiting();
    feeder();
    set_at_phases(true);
    let mut stuck = StuckTracker::new(foreground_finished(), Instant::now());
    while foreground_waiting() > 0 {
        let waiting_now = foreground_waiting();
        if stuck.observe(foreground_finished(), waiting_now, Instant::now()) {
            tracing::warn!(
                waiting = waiting_now,
                busy = BUSY.load(Ordering::Relaxed),
                seconds = STUCK_AFTER.as_secs(),
                "pipelines: render-phase compile queue stalled; releasing wait after timeout"
            );
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    set_at_phases(false);
    tracing::info!(
        queued_at_its_start = waiting,
        in_background = BACKGROUND_WAITING.load(Ordering::Relaxed),
        ms = began.elapsed().as_millis() as u64,
        "pipelines: the title's render phases are built, it was held until every queued pipeline was made"
    );
}

/// Pipelines made of those ever queued (by workers and by title threads).
static FINISHED: AtomicU64 = AtomicU64::new(0);

/// Of [`WAITING`], those queued in the background lane ([`Pending::background`]).
static BACKGROUND_WAITING: AtomicU64 = AtomicU64::new(0);
/// Of [`FINISHED`], those that were queued in the background lane.
static BACKGROUND_FINISHED: AtomicU64 = AtomicU64::new(0);

/// Queued or being made, the background lane left out: what the menu hold
/// and [`wait_until_all_made`] wait for. All of [`WAITING`] without
/// `LARP_PIPELINE_HOLD=drawn`. The lane's count is read before [`WAITING`],
/// added after it ([`flush_listed_batch`]) and given back before it
/// ([`finished`]): a race reads one too many, never one too few.
fn foreground_waiting() -> u64 {
    let background = BACKGROUND_WAITING.load(Ordering::Relaxed);
    WAITING.load(Ordering::Relaxed).saturating_sub(background)
}

/// Of [`FINISHED`], those not queued in the background lane.
fn foreground_finished() -> u64 {
    let background = BACKGROUND_FINISHED.load(Ordering::Relaxed);
    FINISHED.load(Ordering::Relaxed).saturating_sub(background)
}

/// `p` left the queue made.
fn finished(p: &Pending) {
    if p.background.load(Ordering::Relaxed) {
        BACKGROUND_WAITING.fetch_sub(1, Ordering::Relaxed);
        BACKGROUND_FINISHED.fetch_add(1, Ordering::Relaxed);
    }
    FINISHED.fetch_add(1, Ordering::Relaxed);
    if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
        say_drained();
    }
}

/// A batch smaller than this after the hold is not shown: a handful
/// made in play would flash the bar.
const SHOWN_FROM: u64 = 10;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProgressMode {
    Compiling,
    LoadingCached,
}

impl ProgressMode {
    fn from_counts(hits: u64, misses: u64) -> Self {
        if hits > 0 && (misses == 0 || u128::from(hits) >= u128::from(misses) * 4) {
            Self::LoadingCached
        } else {
            Self::Compiling
        }
    }

    fn i18n_key(self) -> &'static str {
        match self {
            Self::Compiling => "overlay.compiling_pipelines",
            Self::LoadingCached => "overlay.loading_cached_pipelines",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProgressStep {
    None,
    Show { made: u64, of: u64, mode: ProgressMode },
    Hide,
    Drained { release_hold: bool, made: u64, hide: bool },
    StuckTimeout { release_hold: bool, made: u64, waiting: u64, hide: bool },
}

/// Pure state machine driving [`progress`], keeping stalled tails suppressed after timeout
/// until non-stalled work arrives and finishes, and tracking per-batch cache hits vs misses
/// so the HUD accurately distinguishes cached loads from cold compiles.
struct ProgressState {
    batch_from: u64,
    batch_hits_from: u64,
    batch_misses_from: u64,
    stuck_waiting: u64,
    empty_since: Option<Instant>,
    shown: Option<(u64, u64, ProgressMode)>,
    stuck: StuckTracker,
}

impl ProgressState {
    fn new(finished_total: u64, hits_total: u64, misses_total: u64, now: Instant) -> Self {
        Self {
            batch_from: finished_total,
            batch_hits_from: hits_total,
            batch_misses_from: misses_total,
            stuck_waiting: 0,
            empty_since: None,
            shown: None,
            stuck: StuckTracker::new(finished_total, now),
        }
    }

    fn reset_batch(&mut self, finished_total: u64, hits_total: u64, misses_total: u64, now: Instant) {
        self.batch_from = finished_total;
        self.batch_hits_from = hits_total;
        self.batch_misses_from = misses_total;
        self.stuck = StuckTracker::new(finished_total, now);
    }

    fn step(
        &mut self,
        waiting: u64,
        finished_total: u64,
        hits_total: u64,
        misses_total: u64,
        hold: bool,
        listed_queued: bool,
        now: Instant,
    ) -> ProgressStep {
        let made = finished_total.saturating_sub(self.batch_from);
        let effective_waiting = waiting.saturating_sub(self.stuck_waiting);
        let of = made + effective_waiting;
        if ((hold && listed_queued) || (!hold && self.shown.is_some()))
            && self.stuck.observe(finished_total, effective_waiting, now)
        {
            self.stuck_waiting = waiting;
            self.reset_batch(finished_total, hits_total, misses_total, now);
            self.empty_since = None;
            let hide = self.shown.take().is_some();
            return ProgressStep::StuckTimeout {
                release_hold: hold,
                made,
                waiting,
                hide,
            };
        }
        if waiting == 0 {
            self.stuck_waiting = 0;
            let since = *self.empty_since.get_or_insert(now);
            let release_hold = hold && listed_queued && now.saturating_duration_since(since) >= HOLD_EMPTY;
            if !hold || release_hold {
                self.reset_batch(finished_total, hits_total, misses_total, now);
                let hide = self.shown.take().is_some();
                return ProgressStep::Drained {
                    release_hold,
                    made,
                    hide,
                };
            }
        } else {
            self.empty_since = None;
            if !hold && effective_waiting == 0 {
                self.stuck_waiting = waiting;
                self.reset_batch(finished_total, hits_total, misses_total, now);
                let hide = self.shown.take().is_some();
                return if hide { ProgressStep::Hide } else { ProgressStep::None };
            }
        }
        let batch_hits = hits_total.saturating_sub(self.batch_hits_from);
        let batch_misses = misses_total.saturating_sub(self.batch_misses_from);
        let mode = ProgressMode::from_counts(batch_hits, batch_misses);
        if (hold || of >= SHOWN_FROM) && self.shown != Some((made, of, mode)) {
            self.shown = Some((made, of, mode));
            return ProgressStep::Show { made, of, mode };
        }
        if !hold && self.shown.is_none() {
            self.stuck = StuckTracker::new(finished_total, now);
        }
        ProgressStep::None
    }
}

/// Starts the thread that shows the queue's progress across the top of
/// the picture while pipelines are being made, a bar and "made / of" for
/// the batch since the queue was last empty (while the title is held, and
/// later for a batch of [`SHOWN_FROM`] or more), and that ends the hold.
fn progress() {
    if SHUTDOWN.load(Ordering::Acquire) {
        return;
    }
    let spawned = std::thread::Builder::new().name("larp-pipelines-progress".into()).spawn(|| {
        let mut state = ProgressState::new(
            foreground_finished(),
            super::blobs::cached_hits(),
            super::blobs::cache_misses(),
            Instant::now(),
        );
        loop {
            std::thread::sleep(Duration::from_millis(250));
            if SHUTDOWN.load(Ordering::Acquire) {
                break;
            }
            let now = Instant::now();
            // Sample the card's memory while a batch is being made (every 250 ms;
            // the look is per frame), so a warmup that fills it stops preloading
            // used pipelines and quad mask variants within a quarter of a second.
            // The background lane's pipelines fill it too.
            if WAITING.load(Ordering::Relaxed) > 0 {
                refresh_drawn_vram_guard();
            }
            // The bar and the hold follow what is waited for: the background
            // lane is made beside the title, unshown (`LARP_PIPELINE_HOLD=drawn`).
            let waiting = foreground_waiting();
            let finished_total = foreground_finished();
            let hits_total = super::blobs::cached_hits();
            let misses_total = super::blobs::cache_misses();
            let hold = HOLD.load(Ordering::Acquire);
            let listed_queued = LISTED_QUEUED.load(Ordering::Relaxed);
            match state.step(waiting, finished_total, hits_total, misses_total, hold, listed_queued, now) {
                ProgressStep::None => {}
                ProgressStep::Show { made, of, mode } => {
                    crate::overlay::show_at_top(progress_panel(made, of, mode));
                }
                ProgressStep::Hide => {
                    crate::overlay::hide_top();
                }
                ProgressStep::Drained {
                    release_hold: release,
                    made,
                    hide,
                } => {
                    if release {
                        if preload_active() {
                            tracing::info!(
                                made,
                                loaded_with_blob = super::blobs::LOADED.load(Ordering::Relaxed),
                                skipped_with_blob = super::blobs::PASSED_OVER.load(Ordering::Relaxed),
                                created_without_blob = super::blobs::MADE.load(Ordering::Relaxed),
                                "pipelines: every queued one is made, finishing preload"
                            );
                            if hide {
                                crate::overlay::hide_top();
                            }
                            preload_done(made);
                            break;
                        }
                        release_hold();
                        let (shader_cache_hits, shader_cache_misses) = crate::shader_cache::counts();
                        // The `_s` times are thread-seconds summed over every
                        // thread since the start, as in the "host pipelines: all
                        // made" line: they run past the wall time with workers
                        // side by side.
                        let secs = |ns: &AtomicU64| ns.load(Ordering::Relaxed) as f64 / 1e9;
                        tracing::info!(
                            made,
                            loaded_with_blob = super::blobs::LOADED.load(Ordering::Relaxed),
                            skipped_with_blob = super::blobs::PASSED_OVER.load(Ordering::Relaxed),
                            created_without_blob = super::blobs::MADE.load(Ordering::Relaxed),
                            manifest_skipped = super::manifest::SKIPPED.load(Ordering::Relaxed),
                            translating_s = format_args!("{:.1}", secs(&super::TRANSLATION_NS[0])),
                            waiting_for_translations_s = format_args!("{:.1}", secs(&super::TRANSLATION_NS[1])),
                            workers_making_s = format_args!("{:.1}", secs(&WORKER_NS[1])),
                            pipeline_queue_peak = HOLD_PEAK.load(Ordering::Relaxed),
                            blob_writer_queue_peak = super::blobs::queue_peak(),
                            shader_cache_hits,
                            shader_cache_misses,
                            worker_priority_boosts = BOOSTS.load(Ordering::Relaxed),
                            in_background = BACKGROUND_WAITING.load(Ordering::Relaxed),
                            "pipelines: every queued one is made, the title gets its input"
                        );
                    }
                    if hide {
                        crate::overlay::hide_top();
                    }
                }
                ProgressStep::StuckTimeout {
                    release_hold: release,
                    made,
                    waiting,
                    hide,
                } => {
                    if release {
                        if preload_active() {
                            tracing::warn!(
                                made,
                                waiting,
                                busy = BUSY.load(Ordering::Relaxed),
                                seconds = STUCK_AFTER.as_secs(),
                                "pipelines: menu compile stalled; finishing preload after timeout"
                            );
                            if hide {
                                crate::overlay::hide_top();
                            }
                            preload_done(made);
                            break;
                        }
                        release_hold();
                        tracing::warn!(
                            made,
                            waiting,
                            busy = BUSY.load(Ordering::Relaxed),
                            seconds = STUCK_AFTER.as_secs(),
                            "pipelines: menu compile stalled; releasing title input after timeout"
                        );
                    } else {
                        tracing::warn!(
                            made,
                            waiting,
                            busy = BUSY.load(Ordering::Relaxed),
                            seconds = STUCK_AFTER.as_secs(),
                            "pipelines: compile stalled; hiding progress bar after timeout"
                        );
                    }
                    if hide {
                        crate::overlay::hide_top();
                    }
                }
            }
        }
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "pipelines: no thread for their progress, the title is not held at its menu");
        release_hold();
    }
}

/// The progress panel: the count, and a bar under it.
fn progress_panel(made: u64, of: u64, mode: ProgressMode) -> crate::overlay::Panel {
    use crate::overlay::{Band, Panel, Row, Span, Tone};
    const MIN_COLUMNS: u16 = 40;
    let title = larp_core::i18n::text(mode.i18n_key());
    let count = format!("{made} / {of}");
    let title_w = larp_core::i18n::display_width(title) as u16;
    let count_w = larp_core::i18n::display_width(&count) as u16;
    let columns = MIN_COLUMNS.max(title_w.saturating_add(2).saturating_add(count_w));
    let filled = if of == 0 {
        u16::MAX
    } else {
        ((u128::from(made) * u128::from(u16::MAX)) / u128::from(of)).min(u128::from(u16::MAX)) as u16
    };
    Panel {
        columns,
        rows: vec![
            Row {
                band: Band::Plain,
                spans: vec![
                    Span { column: 0, text: title.into(), tone: Tone::Text },
                    Span { column: columns.saturating_sub(count_w), text: count, tone: Tone::Value },
                ],
            },
            Row { band: Band::Meter { parts: vec![(filled, [120, 170, 255])], mark: None, thick: 4 }, spans: Vec::new() },
        ],
    }
}

/// Title pipelines created (with shaders): graphics and mesh, compute.
static CREATED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The frame a wait budget belongs to (none before the first wait) and what
/// was waited of it, or is taken by a thread waiting now.
type FrameSpent = (Option<u64>, Duration);

/// Waits for `p` while frame `frame` has budget left ([`WAIT_BUDGET`]).
///
/// The frame's budget is one for all threads together: a thread that
/// waits takes what is left of it and gives back what it did not use.
/// Counted only when a wait had ended, the budget was one per thread: each
/// of the title's five recording threads began its first wait of a frame
/// with nothing counted yet and waited the whole half second, 2.5 s of
/// waiting in every frame in which pipelines were being made (several runs:
/// "2504 ms waiting for pipelines" in each such frame).
///
/// The budget is the newest frame's: a thread still recording an older
/// frame when a newer one has begun gets nothing. Reset for it, the count
/// went back to that older frame, the next thread on the newer frame reset
/// it again, and each of them waited a whole budget.
fn run_with_frame_budget(
    spent_lock: &Mutex<FrameSpent>,
    budget: Duration,
    frame: u64,
    f: impl FnOnce(Duration),
) {
    let left = {
        let mut spent = spent_lock.lock().unwrap_or_else(|e| e.into_inner());
        match spent.0 {
            Some(newest) if frame < newest => Duration::ZERO,
            Some(newest) if frame == newest => {
                let left = budget.saturating_sub(spent.1);
                spent.1 += left;
                left
            }
            // No frame yet, or a newer one: its budget begins, taken whole.
            _ => {
                *spent = (Some(frame), budget);
                budget
            }
        }
    };
    if left.is_zero() {
        return;
    }
    let started = Instant::now();
    f(left);
    let whole = started.elapsed();
    BLOCKED_US.fetch_add(whole.as_micros() as u64, Ordering::Relaxed);
    let waited = whole.min(left);
    {
        let mut spent = spent_lock.lock().unwrap_or_else(|e| e.into_inner());
        // A frame that began meanwhile has its own budget.
        if spent.0 == Some(frame) {
            spent.1 = spent.1.saturating_sub(left - waited);
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::PipelineWaitUs, whole.as_micros() as u64);
}

fn wait(p: &Pending, frame: u64) {
    let _zone = larp_tracy::zone!("pipeline: wait in the frame's budget");
    // The frame the budget belongs to, and what was waited of it (or is
    // taken by a thread waiting now).
    static SPENT: Mutex<FrameSpent> = Mutex::new((None, Duration::ZERO));
    run_with_frame_budget(&SPENT, WAIT_BUDGET, frame, |left| {
        // (A graphics pipeline takes a driver well under the budget mostly;
        // one made here can take longer, and the frame's budget is spent then.)
        if !p.computes() && claim(p) {
            make_here(p);
        } else {
            until_made(p, left);
        }
    });
}

/// Waits up to `budget` per title frame (shared across all threads) for a
/// worker to finish `p`, never calling `make_here()` on the title thread.
fn wait_budgeted(p: &Pending, frame: u64, budget: Duration) {
    let _zone = larp_tracy::zone!("pipeline: budgeted worker wait");
    static SPENT: Mutex<FrameSpent> = Mutex::new((None, Duration::ZERO));
    run_with_frame_budget(&SPENT, budget, frame, |left| {
        until_made(p, left);
    });
}

/// Where a pipeline stands with the makers.
const NOT_QUEUED: u8 = 0;
/// Listed, or created by the title, and asked for by nothing yet.
const QUEUED: u8 = 1;
/// A draw or dispatch asks for it now ([`ready`]): ahead of the queued.
const REQUESTED: u8 = 2;
const MAKING: u8 = 3;

/// How far into the graphics lane [`Queue::pop`] looks for a pipeline
/// whose new shaders no other worker is compiling: a material's variants
/// run to more than 64 in the world's load (a model of the queue over its
/// 22,882 pipelines left 441 such starts at 64, 4 at 256).
const GRAPHICS_SCAN: usize = 256;

struct Queue {
    queued: VecDeque<Arc<Pending>>,
    requested: VecDeque<Arc<Pending>>,
    /// Listed pipelines no earlier run drew (`LARP_PIPELINE_HOLD=drawn`):
    /// popped only when nothing is asked for or queued ([`Queue::pop`]).
    background: VecDeque<Arc<Pending>>,
    /// Every shader a popped pipeline had ([`Pending::stage_keys`]): the
    /// first pipeline with one has the driver compile it.
    started: BTreeSet<usize>,
    /// Of those, the ones the first pipeline is still being made with, and
    /// by which worker: until that worker pops again ([`Queue::done`]).
    compiling: Vec<(usize, usize)>,
}

impl Queue {
    const fn new() -> Self {
        Self {
            queued: VecDeque::new(),
            requested: VecDeque::new(),
            background: VecDeque::new(),
            started: BTreeSet::new(),
            compiling: Vec::new(),
        }
    }

    /// Worker `worker` made what it popped last (or leaves).
    fn done(&mut self, worker: usize) {
        self.compiling.retain(|&(w, _)| w != worker);
    }

    /// Queues a pipeline, or puts a queued one among those asked for.
    /// When `front` is true and `priority == REQUESTED`, inserts at the front
    /// of `requested` ahead of background warmup work.
    /// Returns whether it is new to the queue, or `None` if nothing changed.
    fn push_at(&mut self, p: &Arc<Pending>, priority: u8, front: bool) -> Option<bool> {
        let prev = p.queue_state.load(Ordering::Relaxed);
        if prev >= priority {
            return None;
        }
        p.queue_state.store(priority, Ordering::Relaxed);
        if priority == REQUESTED {
            if front {
                self.requested.push_front(p.clone());
            } else {
                self.requested.push_back(p.clone());
            }
        } else {
            self.queued.push_back(p.clone());
        }
        Some(prev == NOT_QUEUED)
    }

    fn push(&mut self, p: &Arc<Pending>, priority: u8) -> Option<bool> {
        self.push_at(p, priority, false)
    }

    /// Queues a pipeline not queued yet in the background lane, marked
    /// [`Pending::background`]; `None` if it was queued already. A draw that
    /// asks for it later moves it among the asked for ([`Queue::push_at`]),
    /// and the entry left here is passed over.
    fn push_background(&mut self, p: &Arc<Pending>) -> Option<bool> {
        if p.queue_state.load(Ordering::Relaxed) != NOT_QUEUED {
            return None;
        }
        p.queue_state.store(QUEUED, Ordering::Relaxed);
        p.background.store(true, Ordering::Relaxed);
        self.background.push_back(p.clone());
        Some(true)
    }

    /// The next pipeline for worker `worker` to make, marked as being made
    /// by it ([`Pending::maker`]) under the queue's lock.
    fn pop(&mut self, worker: usize) -> Option<Arc<Pending>> {
        self.done(worker);
        // A requested entry can have been claimed by a title thread ([`claim`]).
        let requested = std::iter::from_fn(|| self.requested.pop_front())
            .find(|p| p.queue_state.load(Ordering::Relaxed) == REQUESTED);
        let p = requested.or_else(|| self.pop_graphics()).or_else(|| self.pop_background())?;
        for key in p.stage_keys() {
            if self.started.insert(key) {
                self.compiling.push((worker, key));
            }
        }
        p.queue_state.store(MAKING, Ordering::Relaxed);
        p.maker.store(worker_id(worker), Ordering::Release);
        Some(p)
    }

    /// The first queued pipeline none of whose shaders another worker is
    /// compiling for the first time, within [`GRAPHICS_SCAN`] of the front;
    /// else the front one. Avoids duplicate cold shader compiles across
    /// workers when the title submits a material's variants consecutively.
    fn pop_graphics(&mut self) -> Option<Arc<Pending>> {
        Self::pop_lane(&mut self.queued, &self.compiling)
    }

    /// As [`Queue::pop_graphics`], from the background lane.
    fn pop_background(&mut self) -> Option<Arc<Pending>> {
        Self::pop_lane(&mut self.background, &self.compiling)
    }

    fn pop_lane(lane: &mut VecDeque<Arc<Pending>>, compiling: &[(usize, usize)]) -> Option<Arc<Pending>> {
        // A queued entry can have been asked for since, and claimed.
        while lane.front().is_some_and(|p| p.queue_state.load(Ordering::Relaxed) != QUEUED) {
            lane.pop_front();
        }
        let at = if compiling.is_empty() {
            0
        } else {
            lane.iter()
                .take(GRAPHICS_SCAN)
                .position(|p| {
                    p.queue_state.load(Ordering::Relaxed) == QUEUED
                        && !p.stage_keys().any(|k| compiling.iter().any(|&(_, c)| c == k))
                })
                .unwrap_or(0)
        };
        lane.remove(at)
    }
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());
static AVAILABLE: Condvar = Condvar::new();
static THROTTLED: Condvar = Condvar::new();

/// Queues `p`, or puts it ahead of the queued for a draw that asks. Queue
/// changes and worker claims happen under the same lock.
fn start(p: &Arc<Pending>, priority: u8) {
    start_at(p, priority, false);
}

fn start_at(p: &Arc<Pending>, priority: u8, front: bool) {
    if SHUTDOWN.load(Ordering::Acquire) {
        return;
    }
    // An ask looks under the lock ([`Queue::push_at`]): a worker may be about
    // to release the pipeline it is making ([`Pending::make`]).
    if priority != REQUESTED && p.queue_state.load(Ordering::Relaxed) >= priority {
        return;
    }
    if !workers() {
        if !SHUTDOWN.load(Ordering::Acquire) && p.queue_state.swap(MAKING, Ordering::Relaxed) == NOT_QUEUED {
            p.make();
        }
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if SHUTDOWN.load(Ordering::Acquire) {
        return;
    }
    if let Some(new) = queue.push_at(p, priority, front) {
        if new {
            let waiting = WAITING.fetch_add(1, Ordering::Relaxed) + 1;
            PEAK.fetch_max(waiting, Ordering::Relaxed);
            HOLD_PEAK.fetch_max(waiting, Ordering::Relaxed);
        }
        AVAILABLE.notify_one();
    }
}

fn next_for_with_hook(
    queue: &Mutex<Queue>,
    available: &Condvar,
    throttled: &Condvar,
    shutdown: &AtomicBool,
    hold: &AtomicBool,
    phases: &AtomicBool,
    worker_index: usize,
    in_world_cap: usize,
    mut on_park: impl FnMut(bool),
) -> Option<Arc<Pending>> {
    let mut guard = queue.lock().unwrap_or_else(|e| e.into_inner());
    guard.done(worker_index);
    loop {
        if shutdown.load(Ordering::Acquire) {
            return None;
        }
        let can_work = hold.load(Ordering::Acquire)
            || phases.load(Ordering::Acquire)
            || worker_index < in_world_cap;
        if !can_work {
            on_park(true);
            guard = throttled.wait(guard).unwrap_or_else(|e| e.into_inner());
            continue;
        }
        if let Some(p) = guard.pop(worker_index) {
            return Some(p);
        }
        on_park(false);
        guard = available.wait(guard).unwrap_or_else(|e| e.into_inner());
    }
}

fn next_for_with(
    queue: &Mutex<Queue>,
    available: &Condvar,
    throttled: &Condvar,
    shutdown: &AtomicBool,
    hold: &AtomicBool,
    phases: &AtomicBool,
    worker_index: usize,
    in_world_cap: usize,
) -> Option<Arc<Pending>> {
    next_for_with_hook(
        queue,
        available,
        throttled,
        shutdown,
        hold,
        phases,
        worker_index,
        in_world_cap,
        |_| {},
    )
}

fn next_for(worker_index: usize, in_world_cap: usize) -> Option<Arc<Pending>> {
    next_for_with(
        &QUEUE,
        &AVAILABLE,
        &THROTTLED,
        &SHUTDOWN,
        &HOLD,
        &AT_PHASES,
        worker_index,
        in_world_cap,
    )
}

/// Maximum default warmup workers on native Windows AMD RDNA 4 (`0x1002:0x75xx` /
/// RX 9000 / Radeon AI PRO R9000), avoiding `amdxc64.dll` parallel compiler
/// hangs and crashes unless overridden (`LARP_PRELOAD_THREADS`). RDNA 2/3 AMD
/// GPUs compile pipelines across all available CPU cores cleanly.
const WIN_AMD_BUSY_CAP: usize = 4;

fn is_windows_amd() -> bool {
    static IS_WINDOWS_AMD: OnceLock<bool> = OnceLock::new();
    *IS_WINDOWS_AMD.get_or_init(|| !crate::host::on_wine() && crate::host::host().is_some_and(|h| h.is_amd()))
}

fn is_windows_amd_rdna4() -> bool {
    static IS_WINDOWS_AMD_RDNA4: OnceLock<bool> = OnceLock::new();
    *IS_WINDOWS_AMD_RDNA4.get_or_init(|| {
        !crate::host::on_wine() && crate::host::host().is_some_and(|h| h.is_amd_rdna4())
    })
}

/// Computes `(in_play_workers, extra_menu_workers)` with explicit Windows AMD RDNA 4 awareness.
fn worker_counts_for(
    logical: usize,
    total_phys_bytes: Option<u64>,
    explicit: Option<&str>,
    windows_amd_rdna4: bool,
) -> (usize, usize) {
    if let Some(s) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        let count = match s.to_ascii_lowercase().as_str() {
            "low" => (logical / 4).max(1),
            "medium" | "med" => (logical / 2).max(2),
            "high" => (logical * 3 / 4).clamp(2, 24),
            "max" | "full" => logical.clamp(2, 32),
            n => n
                .parse::<usize>()
                .ok()
                .map(|v| v.clamp(1, 32))
                .unwrap_or_else(|| (logical * 3 / 4).clamp(2, 24)),
        };
        return (count, 0);
    }
    const GIB: u64 = 1024 * 1024 * 1024;
    let ram_cap = match total_phys_bytes {
        Some(bytes) if bytes > 16 * GIB => 16,
        _ => 8,
    };
    let ram_cap = if windows_amd_rdna4 { ram_cap.min(WIN_AMD_BUSY_CAP) } else { ram_cap };
    let in_play = (logical * 3 / 4).clamp(2, ram_cap);
    let menu_total = logical.saturating_sub(2).min(ram_cap).max(in_play);
    (in_play, menu_total - in_play)
}

/// Computes `(in_play_workers, extra_menu_workers)`: reserves up to 2 logical CPUs
/// for DWM/title threads and caps total concurrency by physical RAM (`<= 16` above 16 GiB,
/// `<= 8` at or below 16 GiB) when `explicit` is unset, then leaves the permanent baseline pool.
#[cfg(test)]
fn worker_counts(logical: usize, total_phys_bytes: Option<u64>, explicit: Option<&str>) -> (usize, usize) {
    worker_counts_for(logical, total_phys_bytes, explicit, false)
}

/// In-world concurrent compile worker cap (`(logical / 6).clamp(1, 3)`), keeping
/// 6-core/12-thread CPUs from bottlenecking on 1 async PSO worker while avoiding
/// core saturation or driver device-lock contention.
fn in_world_worker_cap(logical: usize) -> usize {
    (logical / 6).clamp(1, 3)
}

fn worker_count() -> (usize, usize, usize) {
    let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
    let env_val = std::env::var("LARP_PRELOAD_THREADS")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| std::env::var("LARP_PRELOAD_CPU").ok().filter(|s| !s.trim().is_empty()));
    let total_phys = crate::host::total_physical_ram();
    let windows_amd_rdna4 = is_windows_amd_rdna4();
    let (in_play, extra) = worker_counts_for(logical, total_phys, env_val.as_deref(), windows_amd_rdna4);
    let in_world_cap = if env_val.is_some() { in_play } else { in_world_worker_cap(logical) };
    tracing::info!(
        workers = in_play,
        menu_extra = extra,
        in_world_cap,
        windows_amd_rdna4,
        "host pipeline workers: started"
    );
    (in_play, extra, in_world_cap)
}

/// The pipeline workers' stack size, if not the default (2 MiB).
///
/// The host driver compiles on these threads: under Wine, vkd3d-proton's
/// DXIL to SPIR-V translation recurses deep enough to pass 2 MiB on some of
/// the title's programs (taken from the Darner fork, `0a7cc751e`).
/// `LARP_WORKER_STACK_MB=<n>` sets it (`0`: the default); unset, 64 MiB
/// under Wine, the default elsewhere. Reserved, not committed: it costs
/// address space, not memory.
fn worker_stack() -> Option<usize> {
    let mb = std::env::var("LARP_WORKER_STACK_MB").ok().and_then(|v| v.trim().parse::<usize>().ok());
    match mb {
        Some(0) => None,
        Some(mb) => Some(mb.min(1024) << 20),
        None => crate::host::on_wine().then_some(64 << 20),
    }
}

fn set_worker_priority(in_world_now: bool) {
    // SAFETY: a plain call on our own thread.
    unsafe {
        use windows::Win32::System::Threading::*;
        let prio = if in_world_now { THREAD_PRIORITY_LOWEST } else { THREAD_PRIORITY_BELOW_NORMAL };
        let _ = SetThreadPriority(GetCurrentThread(), prio);
    }
}

fn boost_own_thread_priority() -> bool {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_NORMAL};
    // SAFETY: a plain call on our own thread's pseudo handle.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL) != 0 }
}

fn worker_loop(worker_index: usize, in_world_cap: usize) {
    register_worker(worker_index);
    // Its lock and mark ([`PRIORITY_LOCKS`], [`BOOSTED`]); a worker past them
    // has its own, which no waiter raises by.
    let spare = (Mutex::new(()), AtomicU8::new(BOOST_NONE));
    let (lock, mark) = match (PRIORITY_LOCKS.get(worker_index), BOOSTED.get(worker_index)) {
        (Some(lock), Some(mark)) => (lock, mark),
        _ => (&spare.0, &spare.1),
    };
    // Start at BELOW_NORMAL during menu/phase warmup; drop to LOWEST once in-world.
    // `None` when a waiter raised us to NORMAL so the next iteration restores our baseline.
    let mut low_prio: Option<bool> = None;
    low_prio = set_own_priority(lock, mark, low_prio, false, set_worker_priority);
    loop {
        let asked = Instant::now();
        let Some(p) = next_for(worker_index, in_world_cap) else {
            break;
        };
        if SHUTDOWN.load(Ordering::Acquire) {
            let _making = Making::new(&p.maker, worker_id(worker_index));
            break;
        }
        // A draw asked for it before this worker took it: a title thread may be
        // waiting for it since it was queued, and found no maker to raise then
        // ([`until_made`] raises at each wake, and the next wake may be this
        // pipeline made). Raised from the start, and set back after it ([`after_made`]).
        if boost_on_pop(lock, mark, &p, boost_own_thread_priority) {
            BOOSTS.fetch_add(1, Ordering::Relaxed);
        }
        // Below the title's own threads (BELOW_NORMAL during hold/phases,
        // LOWEST in-world), not over a raise a waiter made meanwhile ([`set_own_priority`]).
        let want_low = in_world();
        low_prio = set_own_priority(lock, mark, low_prio, want_low, set_worker_priority);
        let began = Instant::now();
        BUSY.fetch_add(1, Ordering::AcqRel);
        {
            // Cleared however `make` ends: no stale maker for a waiter to raise.
            let _making = Making::new(&p.maker, worker_id(worker_index));
            p.make();
        }
        BUSY.fetch_sub(1, Ordering::AcqRel);
        // Raised by a waiter: only the worker sets itself back, at its next pipeline ([`after_made`]).
        low_prio = after_made(lock, mark, low_prio);
        let ns = |d: Duration| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX);
        WORKER_NS[0].fetch_add(ns(began - asked), Ordering::Relaxed);
        WORKER_NS[1].fetch_add(ns(began.elapsed()), Ordering::Relaxed);
        finished(&p);
    }
    QUEUE.lock().unwrap_or_else(|e| e.into_inner()).done(worker_index);
    WORKERS.fetch_sub(1, Ordering::AcqRel);
}

/// Whether pipeline worker `index` should offload onto overflow cores
/// (Intel E-cores / secondary Ryzen CCD): only in-world workers (`0..in_world_cap`)
/// outside `LARP_PRELOAD=1` runs, so menu/loading warmup and preload bursts keep
/// full multi-core throughput across all fast + overflow cores.
fn offload_worker(index: usize, in_world_cap: usize, preload: bool) -> bool {
    !preload && index < in_world_cap
}

/// Starts the workers ([`worker_count`]) on first use.
fn workers() -> bool {
    if SHUTDOWN.load(Ordering::Acquire) {
        return false;
    }
    static RUNNING: OnceLock<bool> = OnceLock::new();
    *RUNNING.get_or_init(|| {
        if SHUTDOWN.load(Ordering::Acquire) {
            return false;
        }
        let mut running = false;
        let preload = preload_active();
        let (in_play, menu_extra, in_world_cap) = worker_count();
        for i in 0..(in_play + menu_extra) {
            if SHUTDOWN.load(Ordering::Acquire) {
                break;
            }
            let temporary = i >= in_play;
            let name = if temporary {
                format!("larp-pipelines-menu-{}", i - in_play)
            } else {
                format!("larp-pipelines-{i}")
            };
            let mut builder = std::thread::Builder::new().name(name);
            if let Some(stack) = worker_stack() {
                builder = builder.stack_size(stack);
            }
            let spawned = builder.spawn(move || {
                if offload_worker(i, in_world_cap, preload) {
                    crate::thread_hooks::background_thread();
                }
                worker_loop(i, in_world_cap);
            });
            if let Err(e) = spawned {
                tracing::warn!(error = %e, "host pipeline workers: one not started");
            } else {
                WORKERS.fetch_add(1, Ordering::AcqRel);
                running = true;
            }
        }
        running
    })
}

/// Workers a waiting thread can raise ([`boost_maker`]); any past these
/// keep their own priority throughout.
const BOOSTABLE: usize = 64;

/// Each worker's thread, duplicated with only the rights to set and read
/// its priority ([`register_worker`]); 0 before it starts or if that
/// failed. Never closed: a waiter may hold one it just read, and a closed
/// handle's value can be reused for another object; a thread that left
/// keeps a valid handle its priority calls fail on.
static WORKER_HANDLES: [AtomicUsize; BOOSTABLE] = [const { AtomicUsize::new(0) }; BOOSTABLE];

/// Boost state per worker in [`BOOSTED`]: unboosted, provisionally
/// checking ownership under [`PRIORITY_LOCKS`], or raised to normal priority.
/// Separating `BOOST_CHECKING` from `BOOST_RAISED` keeps `after_made`
/// lock-free when unboosted without letting a stale waiter's provisional
/// check make a live waiter (or `boost_on_pop`) skip raising on its
/// lock-free fast path.
const BOOST_NONE: u8 = 0;
const BOOST_CHECKING: u8 = 1;
const BOOST_RAISED: u8 = 2;

/// Workers raised to normal priority by a thread waiting for the pipeline
/// they make ([`boost_maker`]), until they set themselves back
/// ([`after_made`]). Set and cleared only under the worker's lock
/// ([`PRIORITY_LOCKS`]); read without it only to skip taking it.
static BOOSTED: [AtomicU8; BOOSTABLE] = [const { AtomicU8::new(BOOST_NONE) }; BOOSTABLE];

/// Taken around each change of worker `i`'s priority and of its mark in
/// [`BOOSTED`], by the worker and by the threads that raise it: every
/// priority call on one worker is ordered by it, so a worker never sets
/// itself back over a raise it has not seen, and a raise never lands after
/// the worker is done with the pipeline it was for. Not taken by a worker
/// whose priority stays as it knows it, nor by a waiter that finds it marked.
static PRIORITY_LOCKS: [Mutex<()>; BOOSTABLE] = [const { Mutex::new(()) }; BOOSTABLE];

/// Worker `i`'s id in [`Pending::maker`]: its index plus one.
fn worker_id(i: usize) -> u32 {
    u32::try_from(i + 1).unwrap_or(u32::MAX)
}

/// Keeps worker `i`'s thread handle for [`boost_maker`] (on the worker's own thread).
fn register_worker(i: usize) {
    use windows_sys::Win32::Foundation::{DuplicateHandle, HANDLE};
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetCurrentThread, THREAD_QUERY_LIMITED_INFORMATION, THREAD_SET_LIMITED_INFORMATION,
    };
    let Some(slot) = WORKER_HANDLES.get(i) else { return };
    let mut handle: HANDLE = std::ptr::null_mut();
    // SAFETY: duplicates this thread's pseudo handle into a real one, for
    // this process, with no options.
    let duplicated = unsafe {
        DuplicateHandle(
            GetCurrentProcess(),
            GetCurrentThread(),
            GetCurrentProcess(),
            &mut handle,
            THREAD_SET_LIMITED_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION,
            0,
            0,
        )
    } != 0;
    if duplicated {
        slot.store(handle as usize, Ordering::Release);
    } else {
        tracing::debug!(worker = i, "host pipeline workers: no handle to raise one by, waits on it are not boosted");
    }
}

/// The worker a thread waiting for a pipeline raises: the one making it
/// (`maker`, its index plus one, [`Pending::maker`]), unless it is made or
/// past [`BOOSTABLE`].
fn boost_target(maker: u32, made: bool) -> Option<usize> {
    let i = usize::try_from(maker).ok()?.checked_sub(1)?;
    (!made && i < BOOSTABLE).then_some(i)
}

/// Raises a worker (`raise`) and marks it raised (`mark`), under its lock
/// (`lock`), if it is not marked yet and still makes the pipeline the raise
/// is for (`still_making`): whether it raised it. A `raise` that fails
/// (false) leaves it unmarked. Once at most, never retried: the worker
/// clears the mark and sets itself back only under the same lock
/// ([`after_made`], [`set_own_priority`]), so no raise lands unmarked after
/// it set itself back, and none outlasts the pipeline it was for.
///
/// `BOOST_CHECKING` is stored before `still_making` looks, as the worker
/// gives the pipeline up ([`Making`]) before it looks at the mark
/// ([`after_made`]), all sequentially consistent: either the worker sees
/// `!= BOOST_NONE` and waits for the lock to clear it, or `still_making`
/// sees the pipeline given up and the mark returns to `BOOST_NONE` with no
/// raise. Because the lock-free fast path only skips on `BOOST_RAISED`, a
/// stale waiter checking an already-finished pipeline never causes a
/// concurrent live waiter or `boost_on_pop` to skip raising.
fn raise_marked(
    lock: &Mutex<()>,
    mark: &AtomicU8,
    still_making: impl FnOnce() -> bool,
    raise: impl FnOnce() -> bool,
) -> bool {
    if mark.load(Ordering::Acquire) == BOOST_RAISED {
        return false;
    }
    let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
    if mark.load(Ordering::Relaxed) == BOOST_RAISED {
        return false;
    }
    mark.store(BOOST_CHECKING, Ordering::SeqCst);
    if still_making() && raise() {
        mark.store(BOOST_RAISED, Ordering::SeqCst);
        return true;
    }
    mark.store(BOOST_NONE, Ordering::SeqCst);
    false
}

/// A worker's priority as it knows it (`low_prio`) after a pipeline: forgotten
/// if a waiter raised it meanwhile (`mark`), so the worker sets its baseline
/// again before its next pipeline. Waiters only raise; only the worker lowers
/// itself. Its lock (`lock`) is taken only when `mark != BOOST_NONE`.
fn after_made(lock: &Mutex<()>, mark: &AtomicU8, low_prio: Option<bool>) -> Option<bool> {
    if mark.load(Ordering::SeqCst) == BOOST_NONE {
        return low_prio;
    }
    let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
    if mark.swap(BOOST_NONE, Ordering::SeqCst) == BOOST_RAISED { None } else { low_prio }
}

/// Sets a worker's own baseline priority (`set`, `THREAD_PRIORITY_LOWEST` if
/// true, `THREAD_PRIORITY_BELOW_NORMAL` if false) to `want_low` for its next
/// pipeline, unless it has it already as it knows it (`low_prio`), or a
/// waiter raised it (`mark`): raised, it stays at `THREAD_PRIORITY_NORMAL`
/// until [`after_made`]. Under its lock (`lock`) only to change it, so no
/// waiter's raise falls between the look at the mark and the change.
fn set_own_priority(
    lock: &Mutex<()>,
    mark: &AtomicU8,
    low_prio: Option<bool>,
    want_low: bool,
    set: impl FnOnce(bool),
) -> Option<bool> {
    if low_prio == Some(want_low) {
        return low_prio;
    }
    let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
    if mark.load(Ordering::Relaxed) == BOOST_RAISED {
        return low_prio;
    }
    set(want_low);
    Some(want_low)
}

/// Raises a worker that just took `p` ([`Queue::pop`]) itself (`raise`), if
/// a draw asked for `p` before ([`ready`] marks the ask before it queues it,
/// under the queue's lock): whether it did ([`raise_marked`]). A thread that
/// waits for `p` and looks at its maker later ([`boost_maker`]) finds it
/// marked and leaves it.
fn boost_on_pop(lock: &Mutex<()>, mark: &AtomicU8, p: &Pending, raise: impl FnOnce() -> bool) -> bool {
    p.asked.load(Ordering::Relaxed) != u64::MAX && raise_marked(lock, mark, || true, raise)
}

/// Raises the worker making `p` (`raise`, given its index), through its
/// lock and mark in `locks` and `marks` ([`raise_marked`]): whether it did.
/// Its maker is looked at again under the lock, so a worker that finished
/// `p` or gave it up to another meanwhile is left as it is.
fn boost_maker_in(p: &Pending, locks: &[Mutex<()>], marks: &[AtomicU8], raise: impl FnOnce(usize) -> bool) -> bool {
    let target = || boost_target(p.maker.load(Ordering::SeqCst), p.made.get().is_some());
    let Some(i) = target() else { return false };
    let (Some(lock), Some(mark)) = (locks.get(i), marks.get(i)) else { return false };
    raise_marked(lock, mark, || target() == Some(i), || raise(i))
}

/// Raises the worker making `p` to normal priority, for a thread that waits
/// for it: a below-normal / lowest-priority worker is otherwise preempted by
/// the title's own threads while the title's render thread waits on it
/// (priority inversion). Once per worker until it sets itself back
/// ([`after_made`]); never one that is done with `p` ([`boost_maker_in`]).
fn boost_maker(p: &Pending) {
    let raised = boost_maker_in(p, &PRIORITY_LOCKS, &BOOSTED, |i| {
        let handle = WORKER_HANDLES[i].load(Ordering::Acquire);
        // SAFETY: a handle of ours with the right to set the priority, never closed.
        handle != 0
            && unsafe {
                use windows_sys::Win32::System::Threading::{SetThreadPriority, THREAD_PRIORITY_NORMAL};
                SetThreadPriority(handle as windows_sys::Win32::Foundation::HANDLE, THREAD_PRIORITY_NORMAL) != 0
            }
    });
    if raised {
        BOOSTS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Workers raised by a waiting thread ([`boost_maker`]) or at pop ([`boost_on_pop`]), since the start.
static BOOSTS: AtomicU64 = AtomicU64::new(0);

/// Gives up a pipeline's maker (`slot`, [`Pending::maker`]) when the worker
/// whose id it holds (`id`, [`worker_id`]) is done with it, however
/// [`Pending::make`] ends. Left to another worker that took it since: one
/// released unasked ([`Pending::release_if_unasked`]) can be asked for,
/// queued and taken again before the worker that released it gets here.
struct Making<'a> {
    slot: &'a AtomicU32,
    id: u32,
}

impl<'a> Making<'a> {
    fn new(slot: &'a AtomicU32, id: u32) -> Self {
        Self { slot, id }
    }
}

impl Drop for Making<'_> {
    fn drop(&mut self) {
        // Sequentially consistent, before the worker looks at its mark
        // ([`raise_marked`]).
        let _ = self.slot.compare_exchange(self.id, 0, Ordering::SeqCst, Ordering::SeqCst);
    }
}

/// The workers' time since the start, in ns: waiting for a pipeline to
/// make, and making them (of which the translations' and the host's are
/// `TRANSLATION_NS` and the blobs' counts). Read by [`say_drained`].
static WORKER_NS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The most pipelines waiting at once since the start: never reset, unlike
/// [`PEAK`] ([`say_drained`]); said when the hold ends ([`progress`]).
static HOLD_PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: the "host pipelines: all made" line, after
/// a batch of 10 or more.
fn say_drained() {
    use super::blobs::{LOADED, MADE};
    if PEAK.swap(0, Ordering::Relaxed) >= 10 {
        let (from_blob, compiled) = super::blobs::in_play_counts();
        tracing::debug!(
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            made_by_title_threads = MADE_HERE.load(Ordering::Relaxed),
            created_in_play = from_blob.n + compiled.n,
            created_in_play_from_blob = from_blob.n,
            from_blob_driver_ms = format_args!("{:.1}", from_blob.total_ms),
            from_blob_longest_ms = format_args!("{:.1}", from_blob.longest_ms),
            created_in_play_compiled = compiled.n,
            compiled_driver_ms = format_args!("{:.1}", compiled.total_ms),
            compiled_longest_ms = format_args!("{:.1}", compiled.longest_ms),
            blocked_ms_total = format_args!("{:.3}", blocked_ms()),
            kept_for_draws = KEPT_FOR_DRAWS.load(Ordering::Relaxed),
            kept_compute = KEPT_COMPUTE.load(Ordering::Relaxed),
            kept_used_resident = KEPT_USED_RESIDENT.load(Ordering::Relaxed),
            released_unasked = RELEASED.load(Ordering::Relaxed),
            not_made_blob_on_disk = super::blobs::PASSED_OVER.load(Ordering::Relaxed),
            lasting_waits_kept = KEPT[0].load(Ordering::Relaxed),
            lasting_waits_lost = KEPT[1].load(Ordering::Relaxed),
            lasting_wait_ms = KEPT_MS.load(Ordering::Relaxed),
            created_graphics = CREATED[0].load(Ordering::Relaxed),
            created_compute = CREATED[1].load(Ordering::Relaxed),
            short_wait_episodes = SHORT[0].load(Ordering::Relaxed),
            short_wait_episode_ms = SHORT[1].load(Ordering::Relaxed),
            skipped_draws = SKIPPED.load(Ordering::Relaxed),
            watchdog_feeds = FEEDS.load(Ordering::Relaxed),
            resident_gb = format_args!("{:.1}", crate::host::private_resident() as f64 / 1e9),
            workers_waiting_s = WORKER_NS[0].load(Ordering::Relaxed) / 1_000_000_000,
            workers_making_s = WORKER_NS[1].load(Ordering::Relaxed) / 1_000_000_000,
            translating_s = super::TRANSLATION_NS[0].load(Ordering::Relaxed) / 1_000_000_000,
            waiting_for_translations_s =
                super::TRANSLATION_NS[1].load(Ordering::Relaxed) / 1_000_000_000,
            "host pipelines: all made"
        );
    }
}

/// Breakable-glass alpha prepass pixel shader that crashes AMD's `amdxc64`
/// shader compiler on RX 9060 XT / 9070 XT (RDNA 3/4). Skipped automatically
/// on AMD GPUs unless `LARP_AMD_GLASS_PREPASS=1`.
const AMD_GLASS_PREPASS: &str = "cad3ecfdcdcf2a7d";

/// Shader hashes whose pipelines are skipped via `LARP_LEAVE_OUT=<hash>[,...]`.
/// Parses `LARP_LEAVE_OUT` hashes (with an optional `0x` prefix) and invalid entries.
fn parse_leave_out(value: Option<&str>) -> (Vec<String>, Vec<String>) {
    let mut hashes = Vec::new();
    let mut invalid = Vec::new();
    for raw in value.unwrap_or_default().split(',') {
        let token = raw.trim();
        if token.is_empty() {
            continue;
        }
        let hash = token
            .strip_prefix("0x")
            .or_else(|| token.strip_prefix("0X"))
            .unwrap_or(token)
            .to_ascii_lowercase();
        if hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            if !hashes.contains(&hash) {
                hashes.push(hash);
            }
        } else {
            invalid.push(token.to_owned());
        }
    }
    (hashes, invalid)
}

fn leave_out() -> &'static [String] {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    HASHES.get_or_init(|| {
        let value = std::env::var("LARP_LEAVE_OUT").ok();
        let (hashes, invalid) = parse_leave_out(value.as_deref());
        if !invalid.is_empty() {
            tracing::warn!(
                invalid = ?invalid,
                valid = hashes.len(),
                "LARP_LEAVE_OUT ignored invalid shader hash entries"
            );
        }
        hashes
    })
}

fn amd_glass_left_out(shaders: &[Arc<Shader>]) -> bool {
    static ASKED: OnceLock<Option<bool>> = OnceLock::new();
    let asked = *ASKED.get_or_init(|| match std::env::var("LARP_AMD_GLASS_PREPASS").ok().as_deref() {
        Some("1") => Some(false),
        Some("0") => Some(true),
        _ => None,
    });
    let skip_on_amd = asked.unwrap_or_else(is_windows_amd);
    skip_on_amd && shaders.iter().any(|s| s.hash.eq_ignore_ascii_case(AMD_GLASS_PREPASS))
}

fn left_out(shaders: &[Arc<Shader>]) -> Option<&'static str> {
    if !leave_out().is_empty() && shaders.iter().any(|s| leave_out().contains(&s.hash)) {
        return Some("named in LARP_LEAVE_OUT");
    }
    if amd_glass_left_out(shaders) {
        return Some("AMD amdxc64 breakable-glass prepass crash workaround (LARP_AMD_GLASS_PREPASS=1 keeps it)");
    }
    None
}

/// `LARP_PRELOAD=1` (off unless set): the run only makes the pipelines the
/// list of earlier runs names, then leaves before any input, once the
/// list and the blobs are on disk; the next start finds them all and its
/// hold at the menu is short. `LARP_PRELOAD_FLUSH_S` (default 10): how long
/// it waits for the blob writer before leaving.
fn preload_done(made: u64) {
    use std::io::Write as _;

    begin_shutdown();
    // Give idle workers a short window to leave cleanly before tearing down.
    let wait_workers = Instant::now();
    while WORKERS.load(Ordering::Acquire) > BUSY.load(Ordering::Acquire)
        && wait_workers.elapsed() < Duration::from_millis(500)
    {
        std::thread::sleep(Duration::from_millis(10));
    }
    let flush = Duration::from_secs(flush_limit_s(std::env::var("LARP_PRELOAD_FLUSH_S").ok().as_deref()));
    super::blobs::flush_and_stop(flush);
    super::blobs::save_created();
    tracing::info!(made, "pipelines: preload done, leaving");
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    // End directly with status 0 (matching `lifecycle::end`) so `atexit` /
    // `DLL_PROCESS_DETACH` on mapped title/driver DLLs cannot exit with code 1
    // after active threads stop.
    // SAFETY: ends this process cleanly after caches and logs are flushed.
    unsafe {
        windows_sys::Win32::System::Threading::TerminateProcess(
            windows_sys::Win32::System::Threading::GetCurrentProcess(),
            0,
        );
    }
    std::process::exit(0);
}

const PRELOAD_FLUSH_S: u64 = 10;

/// Whether `LARP_PRELOAD`'s value asks for a preload run, which leaves
/// before any input: only `1` (or `on`, `true`, `yes`), case and
/// surrounding whitespace ignored. Anything else, empty and `0 ` (cmd
/// keeps the space in `set LARP_PRELOAD=0 && ...`) among them, is a
/// normal run.
fn preload_asked(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

/// `LARP_PRELOAD_FLUSH_S`'s value in seconds, [`PRELOAD_FLUSH_S`] when unset or not a number.
fn flush_limit_s(value: Option<&str>) -> u64 {
    value.and_then(|s| s.trim().parse().ok()).unwrap_or(PRELOAD_FLUSH_S)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preload_runs_only_when_asked_for() {
        assert!(!preload_asked(None));
        // `set LARP_PRELOAD=0 && larp ...` in cmd keeps the space before `&&`.
        for off in ["0", "0 ", " 0", "", " ", "off", "OFF", "false", "no"] {
            assert!(!preload_asked(Some(off)), "{off:?}");
        }
        for on in ["1", " 1 ", "on", "True", "yes"] {
            assert!(preload_asked(Some(on)), "{on:?}");
        }
    }

    #[test]
    fn in_world_workers_only_offload_outside_preload() {
        assert!(offload_worker(0, 3, false));
        assert!(offload_worker(2, 3, false));
        assert!(!offload_worker(3, 3, false));
        assert!(!offload_worker(15, 3, false));
        assert!(!offload_worker(0, 3, true));
        assert!(!offload_worker(2, 3, true));
    }

    #[test]
    fn flush_limit_reads_a_padded_number() {
        assert_eq!(flush_limit_s(None), PRELOAD_FLUSH_S);
        assert_eq!(flush_limit_s(Some("30")), 30);
        assert_eq!(flush_limit_s(Some("30 ")), 30);
        assert_eq!(flush_limit_s(Some("soon")), PRELOAD_FLUSH_S);
    }

    #[test]
    fn parse_compile_async_defaults_off_and_accepts_opt_in_words() {
        assert_eq!(parse_compile_async(None), None);
        assert_eq!(parse_compile_async(Some("")), None);
        assert_eq!(parse_compile_async(Some("   ")), None);
        assert_eq!(parse_compile_async(Some("invalid")), None);
        for on in ["1", " 1 ", "true", "TRUE", "on", " On ", "yes"] {
            assert_eq!(parse_compile_async(Some(on)), Some(true), "{on:?}");
        }
        for off in ["0", " 0 ", "false", "FALSE", "off", " OFF ", "no"] {
            assert_eq!(parse_compile_async(Some(off)), Some(false), "{off:?}");
        }
    }

    #[test]
    fn parse_wait_budget_handles_opt_in_values() {
        // Default (`LARP_COMPILE_ASYNC` unset): synchronous unless explicit `LARP_PIPELINE_WAIT_MS=<ms>`.
        assert_eq!(parse_wait_mode(None, None), WaitMode::Sync);
        assert_eq!(parse_wait_mode(None, Some("")), WaitMode::Sync);
        assert_eq!(parse_wait_mode(None, Some("0")), WaitMode::Sync);
        assert_eq!(parse_wait_mode(None, Some("-5")), WaitMode::Sync);
        assert_eq!(parse_wait_mode(None, Some("invalid")), WaitMode::Sync);
        assert_eq!(parse_wait_mode(None, Some("sync")), WaitMode::Sync);
        assert_eq!(parse_wait_mode(None, Some("8")), WaitMode::Budget(Duration::from_millis(8)));
        assert_eq!(parse_wait_mode(None, Some(" 12 ")), WaitMode::Budget(Duration::from_millis(12)));

        // Explicit `LARP_COMPILE_ASYNC=1` (`Some(true)`) enables async and respects `LARP_PIPELINE_WAIT_MS`.
        assert_eq!(parse_wait_mode(Some(true), None), WaitMode::Async);
        assert_eq!(parse_wait_mode(Some(true), Some("")), WaitMode::Async);
        assert_eq!(parse_wait_mode(Some(true), Some("0")), WaitMode::Async);
        assert_eq!(parse_wait_mode(Some(true), Some(" 0 ")), WaitMode::Async);
        assert_eq!(parse_wait_mode(Some(true), Some("-5")), WaitMode::Async);
        assert_eq!(parse_wait_mode(Some(true), Some("invalid")), WaitMode::Async);
        assert_eq!(parse_wait_mode(Some(true), Some("sync")), WaitMode::Sync);
        assert_eq!(parse_wait_mode(Some(true), Some(" SYNC ")), WaitMode::Sync);
        assert_eq!(parse_wait_mode(Some(true), Some("8")), WaitMode::Budget(Duration::from_millis(8)));
        assert_eq!(parse_wait_mode(Some(true), Some(" 12 ")), WaitMode::Budget(Duration::from_millis(12)));

        // Explicit `LARP_COMPILE_ASYNC=0` (`Some(false)`) forces sync even with `LARP_PIPELINE_WAIT_MS=<ms>`.
        assert_eq!(parse_wait_mode(Some(false), None), WaitMode::Sync);
        assert_eq!(parse_wait_mode(Some(false), Some("8")), WaitMode::Sync);
    }

    #[test]
    fn in_world_wait_policy_blocks_only_critical_or_explicit_sync() {
        assert_eq!(in_world_wait_policy(false, false, false, true, WaitMode::Async), ReadyWait::SkipAsync);
        assert_eq!(
            in_world_wait_policy(false, false, false, true, WaitMode::Budget(Duration::from_millis(4))),
            ReadyWait::InWorldBudget(Duration::from_millis(4))
        );
        assert_eq!(in_world_wait_policy(false, false, false, true, WaitMode::Sync), ReadyWait::LegacyMenuWait);
        assert_eq!(in_world_wait_policy(true, false, false, true, WaitMode::Async), ReadyWait::SyncWaitFor);
        assert_eq!(in_world_wait_policy(false, true, false, true, WaitMode::Async), ReadyWait::SyncWaitFor);
        assert_eq!(in_world_wait_policy(false, false, true, true, WaitMode::Async), ReadyWait::SyncWaitFor);
        assert_eq!(in_world_wait_policy(false, false, false, false, WaitMode::Async), ReadyWait::LegacyMenuWait);
    }

    #[test]
    fn used_resident_cap_and_ram_guard_bound_warmup_retention() {
        let count = AtomicU64::new(5118);
        assert!(can_keep_used_resident_with(5118, 5120, Some(3 << 30), false));
        assert!(!can_keep_used_resident_with(5118, 5120, Some(3 << 30), true));
        assert!(!can_keep_used_resident_with(5118, 5120, Some(1 << 30), false));
        assert!(reserve_used_resident_with(&count, 5120, Some(3 << 30), false));
        assert_eq!(count.load(Ordering::Relaxed), 5119);
        assert!(!reserve_used_resident_with(&count, 5120, Some(3 << 30), true));
        assert_eq!(count.load(Ordering::Relaxed), 5119);
        assert!(!reserve_used_resident_with(&count, 5120, Some(1 << 30), false));
        assert_eq!(count.load(Ordering::Relaxed), 5119);
        assert!(reserve_used_resident_with(&count, 5120, Some(3 << 30), false));
        assert_eq!(count.load(Ordering::Relaxed), 5120);
        assert!(!reserve_used_resident_with(&count, 5120, Some(3 << 30), false));
    }

    #[test]
    fn in_world_worker_cap_bounds_concurrent_compiles() {
        assert_eq!(in_world_worker_cap(4), 1);
        assert_eq!(in_world_worker_cap(8), 1);
        assert_eq!(in_world_worker_cap(11), 1);
        assert_eq!(in_world_worker_cap(12), 2);
        assert_eq!(in_world_worker_cap(16), 2);
        assert_eq!(in_world_worker_cap(18), 3);
        assert_eq!(in_world_worker_cap(32), 3);
        assert_eq!(in_world_worker_cap(64), 3);
    }

    #[test]
    fn worker_counts_reserve_cpus_and_cap_by_ram() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let ram_32g = Some(32 * GIB);
        let ram_16g = Some(16 * GIB);

        // > 16 GiB RAM: reserves at least 2 logical CPUs and caps at 16.
        assert_eq!(worker_counts(16, ram_32g, None), (12, 2));
        assert_eq!(worker_counts(20, ram_32g, None), (15, 1));
        assert_eq!(worker_counts(32, ram_32g, None), (16, 0));
        assert_eq!(worker_counts(64, ram_32g, None), (16, 0));
        assert_eq!(worker_counts(4, ram_32g, None), (3, 0));
        assert_eq!(worker_counts(2, ram_32g, None), (2, 0));

        // <= 16 GiB RAM (and unknown RAM): caps at 8 to avoid DXIL compiler OOM.
        assert_eq!(worker_counts(16, ram_16g, None), (8, 0));
        assert_eq!(worker_counts(32, ram_16g, None), (8, 0));
        assert_eq!(worker_counts(8, ram_16g, None), (6, 0));
        assert_eq!(worker_counts(16, None, None), (8, 0));

        // Explicit overrides bypass automatic RAM capping and empty strings fall back.
        assert_eq!(worker_counts(16, ram_16g, Some("8")), (8, 0));
        assert_eq!(worker_counts(16, ram_16g, Some("low")), (4, 0));
        assert_eq!(worker_counts(16, ram_16g, Some("max")), (16, 0));
        assert_eq!(worker_counts(16, ram_32g, Some("")), (12, 2));
    }

    #[test]
    fn windows_amd_rdna4_caps_default_warmup_workers_at_four_unless_overridden() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let ram_32g = Some(32 * GIB);
        let ram_16g = Some(16 * GIB);

        // Native Windows AMD RDNA 4 without overrides caps at WIN_AMD_BUSY_CAP (4).
        assert_eq!(worker_counts_for(16, ram_32g, None, true), (WIN_AMD_BUSY_CAP, 0));
        assert_eq!(worker_counts_for(32, ram_32g, None, true), (WIN_AMD_BUSY_CAP, 0));
        assert_eq!(worker_counts_for(16, ram_16g, None, true), (WIN_AMD_BUSY_CAP, 0));
        assert_eq!(worker_counts_for(4, ram_32g, None, true), (3, 0));
        assert_eq!(worker_counts_for(2, ram_32g, None, true), (2, 0));

        // Explicit env overrides and RDNA 2/3 / NVIDIA / Intel / Wine use full core/RAM counts.
        assert_eq!(worker_counts_for(16, ram_32g, Some("8"), true), (8, 0));
        assert_eq!(worker_counts_for(16, ram_32g, Some("high"), true), (12, 0));
        assert_eq!(worker_counts_for(16, ram_32g, None, false), (12, 2));
        assert_eq!(worker_counts_for(32, ram_32g, None, false), (16, 0));
    }

    #[test]
    fn stuck_tracker_releases_small_tail_after_90s_without_progress() {
        let t0 = Instant::now();
        let mut tracker = StuckTracker::new(100, t0);

        // Above STUCK_LEFT never triggers timeout.
        assert!(!tracker.observe(100, STUCK_LEFT + 1, t0 + Duration::from_secs(120)));
        // Entering small tail resets timer to that instant.
        let t1 = t0 + Duration::from_secs(125);
        assert!(!tracker.observe(100, STUCK_LEFT, t1));
        assert!(!tracker.observe(100, 4, t1 + Duration::from_secs(89)));
        assert!(tracker.observe(100, 4, t1 + Duration::from_secs(90)));

        // Any finished count change resets the 90s clock.
        let t2 = t1 + Duration::from_secs(95);
        assert!(!tracker.observe(101, 3, t2));
        assert!(!tracker.observe(101, 3, t2 + Duration::from_secs(89)));
        assert!(tracker.observe(101, 3, t2 + Duration::from_secs(90)));

        // Drained queue resets cleanly.
        assert!(!tracker.observe(104, 0, t2 + Duration::from_secs(120)));
    }

    #[test]
    fn progress_bar_does_not_reappear_on_next_tick_after_90s_timeout() {
        let t0 = Instant::now();
        let mut state = ProgressState::new(0, 0, 0, t0);

        // Initial menu batch displays progress bar; 12 pipelines (>= SHOWN_FROM) remain stuck.
        assert_eq!(
            state.step(12, 1000, 0, 1000, true, true, t0),
            ProgressStep::Show {
                made: 1000,
                of: 1012,
                mode: ProgressMode::Compiling,
            }
        );
        assert_eq!(
            state.step(12, 1000, 0, 1000, true, true, t0 + Duration::from_secs(89)),
            ProgressStep::None
        );

        // At 90s, timeout fires, releases hold, and hides the overlay.
        let t_timeout = t0 + Duration::from_secs(90);
        assert_eq!(
            state.step(12, 1000, 0, 1000, true, true, t_timeout),
            ProgressStep::StuckTimeout {
                release_hold: true,
                made: 1000,
                waiting: 12,
                hide: true,
            }
        );

        // On the very next 250ms tick (and later), even though waiting == 12 >= SHOWN_FROM,
        // the bar must NOT reappear for the stalled tail.
        assert_eq!(
            state.step(12, 1000, 0, 1000, false, true, t_timeout + Duration::from_millis(250)),
            ProgressStep::None
        );
        assert_eq!(
            state.step(12, 1000, 0, 1000, false, true, t_timeout + Duration::from_secs(10)),
            ProgressStep::None
        );

        // A small (< SHOWN_FROM) in-play addition on top of the stalled tail stays suppressed.
        assert_eq!(
            state.step(17, 1000, 0, 1000, false, true, t_timeout + Duration::from_secs(11)),
            ProgressStep::None
        );

        // When a larger batch (>= SHOWN_FROM) arrives, only the new non-stalled work is shown
        // and the bar hides cleanly once those finish.
        assert_eq!(
            state.step(32, 1000, 0, 1000, false, true, t_timeout + Duration::from_secs(12)),
            ProgressStep::Show {
                made: 0,
                of: 20,
                mode: ProgressMode::Compiling,
            }
        );
        assert_eq!(
            state.step(22, 1010, 0, 1010, false, true, t_timeout + Duration::from_secs(13)),
            ProgressStep::Show {
                made: 10,
                of: 20,
                mode: ProgressMode::Compiling,
            }
        );
        assert_eq!(
            state.step(12, 1020, 0, 1020, false, true, t_timeout + Duration::from_secs(14)),
            ProgressStep::Hide
        );
        assert_eq!(
            state.step(12, 1020, 0, 1020, false, true, t_timeout + Duration::from_millis(14_250)),
            ProgressStep::None
        );
    }

    #[test]
    fn progress_bar_times_out_and_stays_hidden_if_later_batch_stalls() {
        let t0 = Instant::now();
        let mut state = ProgressState::new(100, 0, 100, t0);

        // A later gameplay batch (hold = false) shows the progress bar and stalls at 12 left.
        assert_eq!(
            state.step(30, 100, 0, 100, false, true, t0),
            ProgressStep::Show {
                made: 0,
                of: 30,
                mode: ProgressMode::Compiling,
            }
        );
        assert_eq!(
            state.step(12, 118, 0, 118, false, true, t0 + Duration::from_secs(1)),
            ProgressStep::Show {
                made: 18,
                of: 30,
                mode: ProgressMode::Compiling,
            }
        );
        assert_eq!(
            state.step(12, 118, 0, 118, false, true, t0 + Duration::from_secs(90)),
            ProgressStep::None
        );
        let t_timeout = t0 + Duration::from_secs(91);
        assert_eq!(
            state.step(12, 118, 0, 118, false, true, t_timeout),
            ProgressStep::StuckTimeout {
                release_hold: false,
                made: 18,
                waiting: 12,
                hide: true,
            }
        );

        // Next tick must remain hidden.
        assert_eq!(
            state.step(12, 118, 0, 118, false, true, t_timeout + Duration::from_millis(250)),
            ProgressStep::None
        );
    }

    #[test]
    fn progress_mode_distinguishes_warm_cache_load_from_cold_compile() {
        assert_eq!(ProgressMode::from_counts(0, 0), ProgressMode::Compiling);
        assert_eq!(ProgressMode::from_counts(1, 0), ProgressMode::LoadingCached);
        assert_eq!(ProgressMode::from_counts(57_435, 0), ProgressMode::LoadingCached);
        assert_eq!(ProgressMode::from_counts(400, 100), ProgressMode::LoadingCached);
        assert_eq!(ProgressMode::from_counts(399, 100), ProgressMode::Compiling);
        assert_eq!(ProgressMode::from_counts(0, 5_000), ProgressMode::Compiling);
        assert_eq!(ProgressMode::from_counts(u64::MAX, u64::MAX), ProgressMode::Compiling);
    }

    #[test]
    fn progress_state_tracks_batch_cache_mode_across_warm_preload_and_later_cold_batch() {
        let t0 = Instant::now();
        let mut state = ProgressState::new(0, 0, 0, t0);

        // Warm menu preload: hits dominate, HUD selects LoadingCached.
        assert_eq!(
            state.step(3_188, 57_435, 57_435, 0, true, true, t0),
            ProgressStep::Show {
                made: 57_435,
                of: 60_623,
                mode: ProgressMode::LoadingCached,
            }
        );

        // Preload reaches 100%, updates bar, and holds for HOLD_EMPTY before releasing.
        let t1 = t0 + Duration::from_secs(1);
        assert_eq!(
            state.step(0, 60_623, 60_623, 0, true, true, t1),
            ProgressStep::Show {
                made: 60_623,
                of: 60_623,
                mode: ProgressMode::LoadingCached,
            }
        );
        assert_eq!(
            state.step(0, 60_623, 60_623, 0, true, true, t1 + Duration::from_secs(1)),
            ProgressStep::None
        );
        assert_eq!(
            state.step(0, 60_623, 60_623, 0, true, true, t1 + HOLD_EMPTY),
            ProgressStep::Drained {
                release_hold: true,
                made: 60_623,
                hide: true,
            }
        );

        // Later cold gameplay batch: earlier warm hits must NOT bleed into the new batch.
        let t2 = t1 + HOLD_EMPTY + Duration::from_secs(5);
        assert_eq!(
            state.step(50, 60_623, 60_623, 0, false, true, t2),
            ProgressStep::Show {
                made: 0,
                of: 50,
                mode: ProgressMode::Compiling,
            }
        );
        assert_eq!(
            state.step(20, 60_653, 60_623, 30, false, true, t2 + Duration::from_secs(1)),
            ProgressStep::Show {
                made: 30,
                of: 50,
                mode: ProgressMode::Compiling,
            }
        );
    }

    #[test]
    fn progress_panel_selects_expected_label_and_avoids_overlap() {
        for (mode, expected_label) in [
            (ProgressMode::LoadingCached, "Loading cached pipelines"),
            (ProgressMode::Compiling, "Compiling pipelines"),
        ] {
            let panel = progress_panel(57_435, 60_623, mode);
            assert!(panel.columns >= 40);
            let spans = &panel.rows[0].spans;
            assert_eq!(spans.len(), 2);
            assert_eq!(spans[0].column, 0);
            assert_eq!(spans[0].text, expected_label);
            assert_eq!(spans[1].text, "57435 / 60623");
            let title_w = larp_core::i18n::display_width(&spans[0].text) as u16;
            let count_w = larp_core::i18n::display_width(&spans[1].text) as u16;
            assert!(spans[0].column + title_w + 2 <= spans[1].column);
            assert_eq!(spans[1].column + count_w, panel.columns);
        }

        // Large 6-digit counts expand panel width safely instead of overflowing or overlapping.
        let wide = progress_panel(100_000, 120_000, ProgressMode::LoadingCached);
        let spans = &wide.rows[0].spans;
        let title_w = larp_core::i18n::display_width(&spans[0].text) as u16;
        let count_w = larp_core::i18n::display_width(&spans[1].text) as u16;
        assert!(spans[0].column + title_w + 2 <= spans[1].column);
        assert_eq!(spans[1].column + count_w, wide.columns);
    }

    #[test]
    fn shutdown_wakes_permanent_and_temporary_workers_without_releasing_hold() {
        let queue = Arc::new(Mutex::new(Queue::new()));
        let available = Arc::new(Condvar::new());
        let throttled = Arc::new(Condvar::new());
        let shutdown = Arc::new(AtomicBool::new(false));
        let hold = Arc::new(AtomicBool::new(true));
        let phases = Arc::new(AtomicBool::new(false));

        let mut handles = Vec::new();
        for worker_index in [0usize, 10] {
            let q = Arc::clone(&queue);
            let a = Arc::clone(&available);
            let t = Arc::clone(&throttled);
            let s = Arc::clone(&shutdown);
            let h = Arc::clone(&hold);
            let ph = Arc::clone(&phases);
            handles.push(std::thread::spawn(move || {
                next_for_with(&q, &a, &t, &s, &h, &ph, worker_index, 2)
            }));
        }

        // Give workers a moment to enter Condvar::wait, then signal shutdown while hold remains true.
        std::thread::sleep(Duration::from_millis(20));
        {
            let _g = queue.lock().unwrap_or_else(|e| e.into_inner());
            shutdown.store(true, Ordering::Release);
            available.notify_all();
            throttled.notify_all();
        }

        for handle in handles {
            assert!(handle.join().unwrap().is_none());
        }
        assert!(hold.load(Ordering::Acquire));
    }

    #[test]
    fn available_notify_one_wakes_eligible_worker_with_throttled_workers_parked() {
        let queue = Arc::new(Mutex::new(Queue::new()));
        let available = Arc::new(Condvar::new());
        let throttled = Arc::new(Condvar::new());
        let shutdown = Arc::new(AtomicBool::new(false));
        let hold = Arc::new(AtomicBool::new(false));
        let phases = Arc::new(AtomicBool::new(false));
        let parked_throttled = Arc::new(AtomicUsize::new(0));
        let parked_available = Arc::new(AtomicUsize::new(0));
        let throttled_popped = Arc::new(AtomicUsize::new(0));

        const IN_WORLD_CAP: usize = 2;
        const THROTTLED_WORKERS: usize = 14;
        const ROUNDS: usize = 16;

        let mut throttled_handles = Vec::new();
        for worker_index in IN_WORLD_CAP..(IN_WORLD_CAP + THROTTLED_WORKERS) {
            let q = Arc::clone(&queue);
            let a = Arc::clone(&available);
            let t = Arc::clone(&throttled);
            let s = Arc::clone(&shutdown);
            let h = Arc::clone(&hold);
            let ph = Arc::clone(&phases);
            let pt = Arc::clone(&parked_throttled);
            let popped = Arc::clone(&throttled_popped);
            throttled_handles.push(std::thread::spawn(move || {
                let res = next_for_with_hook(&q, &a, &t, &s, &h, &ph, worker_index, IN_WORLD_CAP, |is_throttled| {
                    assert!(is_throttled, "throttled worker must never park on AVAILABLE");
                    pt.fetch_add(1, Ordering::Release);
                });
                if res.is_some() {
                    popped.fetch_add(1, Ordering::Relaxed);
                }
            }));
        }

        let (tx, rx) = std::sync::mpsc::channel();
        let eligible_handle = {
            let q = Arc::clone(&queue);
            let a = Arc::clone(&available);
            let t = Arc::clone(&throttled);
            let s = Arc::clone(&shutdown);
            let h = Arc::clone(&hold);
            let ph = Arc::clone(&phases);
            let pa = Arc::clone(&parked_available);
            std::thread::spawn(move || {
                while let Some(p) = next_for_with_hook(&q, &a, &t, &s, &h, &ph, 0, IN_WORLD_CAP, |is_throttled| {
                    assert!(!is_throttled, "eligible worker must park on AVAILABLE");
                    pa.fetch_add(1, Ordering::Release);
                }) {
                    tx.send(p).unwrap();
                }
            })
        };

        for round in 1..=ROUNDS {
            while parked_throttled.load(Ordering::Acquire) < THROTTLED_WORKERS
                || parked_available.load(Ordering::Acquire) < round
            {
                std::thread::yield_now();
            }
            {
                let mut g = queue.lock().unwrap_or_else(|e| e.into_inner());
                let p = Arc::new(Pending::new(Vec::new(), None));
                assert_eq!(g.push_at(&p, REQUESTED, true), Some(true));
                available.notify_one();
            }
            let got = rx
                .recv_timeout(Duration::from_secs(2))
                .unwrap_or_else(|e| panic!("round {round}: eligible worker missed wakeup: {e}"));
            assert_eq!(got.queue_state.load(Ordering::Relaxed), MAKING);
        }

        {
            let _g = queue.lock().unwrap_or_else(|e| e.into_inner());
            shutdown.store(true, Ordering::Release);
            available.notify_all();
            throttled.notify_all();
        }
        eligible_handle.join().unwrap();
        for handle in throttled_handles {
            handle.join().unwrap();
        }
        assert_eq!(throttled_popped.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn hold_phases_and_shutdown_transitions_wake_throttled_workers_without_race() {
        let queue = Arc::new(Mutex::new(Queue::new()));
        let available = Arc::new(Condvar::new());
        let throttled = Arc::new(Condvar::new());
        let shutdown = Arc::new(AtomicBool::new(false));
        let hold = Arc::new(AtomicBool::new(false));
        let phases = Arc::new(AtomicBool::new(false));
        let parked_throttled = Arc::new(AtomicUsize::new(0));
        let parked_available = Arc::new(AtomicUsize::new(0));

        let (tx, rx) = std::sync::mpsc::channel();
        let worker = {
            let q = Arc::clone(&queue);
            let a = Arc::clone(&available);
            let t = Arc::clone(&throttled);
            let s = Arc::clone(&shutdown);
            let h = Arc::clone(&hold);
            let ph = Arc::clone(&phases);
            let pt = Arc::clone(&parked_throttled);
            let pa = Arc::clone(&parked_available);
            std::thread::spawn(move || {
                while let Some(p) = next_for_with_hook(&q, &a, &t, &s, &h, &ph, 4, 2, |is_throttled| {
                    if is_throttled {
                        pt.fetch_add(1, Ordering::Release);
                    } else {
                        pa.fetch_add(1, Ordering::Release);
                    }
                }) {
                    tx.send(p).unwrap();
                }
            })
        };

        // 1. Throttled worker parks on THROTTLED; HOLD -> true wakes it to pop work.
        while parked_throttled.load(Ordering::Acquire) < 1 {
            std::thread::yield_now();
        }
        {
            let mut g = queue.lock().unwrap_or_else(|e| e.into_inner());
            let p = Arc::new(Pending::new(Vec::new(), None));
            g.push_at(&p, QUEUED, false);
            hold.store(true, Ordering::Release);
            throttled.notify_all();
        }
        rx.recv_timeout(Duration::from_secs(2)).expect("HOLD=true must wake throttled worker");

        // 2. While HOLD=true, worker parks on AVAILABLE; HOLD -> false + AVAILABLE.notify_all() moves it back to THROTTLED.
        while parked_available.load(Ordering::Acquire) < 1 {
            std::thread::yield_now();
        }
        {
            let _g = queue.lock().unwrap_or_else(|e| e.into_inner());
            hold.store(false, Ordering::Release);
            available.notify_all();
        }
        while parked_throttled.load(Ordering::Acquire) < 2 {
            std::thread::yield_now();
        }

        // 3. AT_PHASES -> true wakes the throttled worker again.
        {
            let mut g = queue.lock().unwrap_or_else(|e| e.into_inner());
            let p = Arc::new(Pending::new(Vec::new(), None));
            g.push_at(&p, QUEUED, false);
            phases.store(true, Ordering::Release);
            throttled.notify_all();
        }
        rx.recv_timeout(Duration::from_secs(2)).expect("AT_PHASES=true must wake throttled worker");

        // 4. AT_PHASES -> false parks back on THROTTLED; SHUTDOWN -> true + THROTTLED.notify_all() exits cleanly.
        while parked_available.load(Ordering::Acquire) < 2 {
            std::thread::yield_now();
        }
        {
            let _g = queue.lock().unwrap_or_else(|e| e.into_inner());
            phases.store(false, Ordering::Release);
            available.notify_all();
        }
        while parked_throttled.load(Ordering::Acquire) < 3 {
            std::thread::yield_now();
        }
        {
            let _g = queue.lock().unwrap_or_else(|e| e.into_inner());
            shutdown.store(true, Ordering::Release);
            throttled.notify_all();
        }
        worker.join().unwrap();
    }

    #[test]
    fn key_of_hashed_matches_describe_key() {
        let legacy = |shaders: &[(&str, &str)], g: Option<&GraphicsState>| {
            let mut h = blake3::Hasher::new();
            for (stage, hash) in shaders {
                h.update(stage.as_bytes());
                h.update(hash.as_bytes());
            }
            h.update(g.map(|g| g.describe()).unwrap_or_default().as_bytes());
            h.finalize().to_hex()[..32].to_owned()
        };
        let shaders = [("vertex", "0123456789abcdef"), ("pixel", "fedcba9876543210")];
        assert_eq!(key_of_hashed(shaders.iter().copied(), None), legacy(&shaders, None));
        let mut g = GraphicsState::default();
        g.topology = windows::Win32::Graphics::Direct3D12::D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        assert_eq!(
            key_of_hashed(shaders.iter().copied(), Some(&g)),
            legacy(&shaders, Some(&g))
        );
        assert_eq!(
            key_of_described(shaders.iter().copied(), &g.describe()),
            legacy(&shaders, Some(&g))
        );
    }

    #[test]
    fn a_panicked_make_wakes_a_waiter_and_the_worker_processes_the_next_job() {
        let p = Arc::new(Pending::new(Vec::new(), None));
        let next = Arc::new(Pending::new(Vec::new(), None));
        let next_made = Arc::new(AtomicBool::new(false));
        let (waiting_tx, waiting_rx) = std::sync::mpsc::channel();
        let waiter = {
            let p = p.clone();
            std::thread::spawn(move || {
                let (lock, done) = &DONE;
                let held = lock.lock().unwrap_or_else(|e| e.into_inner());
                waiting_tx.send(()).unwrap();
                let (held, timed_out) = done
                    .wait_timeout_while(held, Duration::from_secs(2), |_| p.made.get().is_none())
                    .unwrap_or_else(|e| e.into_inner());
                drop(held);
                p.made.get().is_some() && !timed_out.timed_out()
            })
        };
        waiting_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        let worker = {
            let p = p.clone();
            let next = next.clone();
            let next_made = next_made.clone();
            std::thread::spawn(move || {
                p.catch_make(|| std::panic::resume_unwind(Box::new("simulated pipeline panic")));
                next.catch_make(|| next_made.store(true, Ordering::Relaxed));
            })
        };
        assert!(waiter.join().unwrap(), "panic result was not published to the waiter");
        worker.join().unwrap();
        assert!(matches!(p.made.get(), Some(None)));
        assert!(next_made.load(Ordering::Relaxed), "worker did not process its next job");
    }

    #[test]
    fn quad_mask_variants_stay_resident_only_while_commit_and_vram_headroom_hold() {
        assert!(keeps_quad_variant(true, false, false));
        // Low Windows commit headroom, low free RAM, or VRAM pressure pauses quad variant retention.
        assert!(!keeps_quad_variant(true, true, false));
        assert!(!keeps_quad_variant(true, false, true));
        assert!(!keeps_quad_variant(true, true, true));
        assert!(!keeps_quad_variant(false, false, false));
        assert!(!keeps_quad_variant(false, true, false));
        assert!(!keeps_quad_variant(false, false, true));
        assert!(!keeps_quad_variant(false, true, true));
    }

    #[test]
    fn drawn_pipeline_limit_reads_default_none_and_counts() {
        for v in [None, Some(""), Some(" default "), Some("UNLIMITED"), Some("none")] {
            assert_eq!(parse_drawn_pipeline_limit(v), Ok(None), "{v:?}");
        }
        assert_eq!(parse_drawn_pipeline_limit(Some("0")), Ok(Some(0)));
        assert_eq!(parse_drawn_pipeline_limit(Some(" 500 ")), Ok(Some(500)));
        assert!(parse_drawn_pipeline_limit(Some("-1")).is_err());
        assert!(parse_drawn_pipeline_limit(Some("lots")).is_err());
    }

    /// The card's memory guard trips at the layer's target (`1/16` margin on `>= 7 GiB`
    /// budgets, `1/32` min `160 MiB` on `< 7 GiB` budgets), and fails open when
    /// figures are unavailable or report a zero budget.
    #[test]
    fn drawn_vram_guard_trips_at_the_cards_target_and_fails_open_without_figures() {
        let f = crate::cardmem::Figures { budget: 7 << 30, system: 7 << 30, used: 0 };
        let target = f.target();
        assert_eq!(target, (7u64 << 30) - (7u64 << 30) / 16);
        assert!(!drawn_vram_pressure(target - 1, target));
        assert!(drawn_vram_pressure(target, target));
        assert!(drawn_vram_pressure(8 << 30, target));
        assert!(!drawn_vram_guard_trips(Some(crate::cardmem::Figures { used: target - 1, ..f })));
        assert!(drawn_vram_guard_trips(Some(crate::cardmem::Figures { used: target, ..f })));
        assert!(drawn_vram_guard_trips(Some(crate::cardmem::Figures { used: 8 << 30, ..f })));
        assert!(!drawn_vram_guard_trips(None));
        assert!(!drawn_vram_guard_trips(Some(crate::cardmem::Figures { budget: 0, system: 0, used: 0 })));
        let small = crate::cardmem::Figures { budget: 2 << 30, system: 2 << 30, used: 0 };
        assert_eq!(small.target(), (2u64 << 30) - (160 << 20));
    }

    #[test]
    fn drawn_vram_guard_recovers_with_hysteresis_after_transient_spike() {
        let f = crate::cardmem::Figures { budget: 8 << 30, system: 8 << 30, used: 0 };
        let target = f.target();
        let margin = (f.budget / 32).min(DRAWN_VRAM_RECOVERY_MAX);
        assert_eq!(margin, 256 << 20);

        // Trips at target.
        assert!(!drawn_vram_guard_next(false, Some(crate::cardmem::Figures { used: target - 1, ..f })));
        assert!(drawn_vram_guard_next(false, Some(crate::cardmem::Figures { used: target, ..f })));

        // Stays latched inside the hysteresis band, then clears once headroom returns.
        assert!(drawn_vram_guard_next(true, Some(crate::cardmem::Figures { used: target - 1, ..f })));
        assert!(drawn_vram_guard_next(true, Some(crate::cardmem::Figures { used: target - margin, ..f })));
        assert!(!drawn_vram_guard_next(true, Some(crate::cardmem::Figures { used: target - margin - 1, ..f })));
        assert!(drawn_vram_guard_next(true, None));
    }

    #[test]
    fn quad_mask_variants_are_not_waited_for_by_default() {
        // Non-lasting quad_mask variants skip waiting by default.
        assert!(quad_wait_skips(false, true, false));
        // A lasting variant (a bake target) always keeps the wait.
        assert!(!quad_wait_skips(true, true, false));
        assert!(!quad_wait_skips(true, true, true));
        // Opting in via `LARP_QUAD_VARIANT_WAIT=1` restores waiting on non-lasting variants.
        assert!(!quad_wait_skips(false, true, true));
        // Non-quad pipelines are unchanged.
        assert!(!quad_wait_skips(false, false, false));
        assert!(!quad_wait_skips(true, false, false));
    }

    #[test]
    fn blocked_time_counts_the_whole_wait_past_the_frame_budget() {
        // A title thread making a pipeline itself does not stop at `left`:
        // the counter keeps the compile past the budget, which the clamped
        // value used for the give-back would drop.
        static SPENT: Mutex<FrameSpent> = Mutex::new((None, Duration::ZERO));
        let before = BLOCKED_US.load(Ordering::Relaxed);
        run_with_frame_budget(&SPENT, Duration::from_millis(2), 42, |left| {
            assert!(left <= Duration::from_millis(2));
            std::thread::sleep(Duration::from_millis(20));
        });
        let added = BLOCKED_US.load(Ordering::Relaxed).saturating_sub(before);
        assert!(added >= 10_000, "only {added} us of a >=20 ms wait counted");
    }

    #[test]
    fn a_thread_still_on_an_older_frame_takes_none_of_a_newer_frames_budget() {
        let budget = Duration::from_millis(500);
        let spent = Mutex::new(Default::default());
        let mut ran = 0;
        // Frame 11 waits and uses nearly nothing: the rest is given back.
        run_with_frame_budget(&spent, budget, 11, |left| {
            assert_eq!(left, budget);
            ran += 1;
        });
        let after_11 = *spent.lock().unwrap();
        // A late recording thread of frame 10 gets no wait and leaves frame
        // 11's count alone (it used to reset it and wait a whole budget).
        run_with_frame_budget(&spent, budget, 10, |_| ran += 1);
        assert_eq!(ran, 1, "the older frame waited");
        assert_eq!(*spent.lock().unwrap(), after_11);
        // Frame 11 goes on with what it has left, not a fresh budget.
        run_with_frame_budget(&spent, budget, 11, |left| {
            assert_eq!(left, budget - after_11.1);
            ran += 1;
        });
        // A newer frame begins with a whole budget.
        run_with_frame_budget(&spent, budget, 12, |left| {
            assert_eq!(left, budget);
            ran += 1;
        });
        assert_eq!(ran, 3);
    }

    #[test]
    fn a_frame_whose_budget_is_taken_gives_a_second_thread_nothing() {
        let budget = Duration::from_millis(500);
        let spent = Mutex::new(Default::default());
        run_with_frame_budget(&spent, budget, 7, |left| {
            assert_eq!(left, budget);
            run_with_frame_budget(&spent, budget, 7, |_| panic!("a second budget in one frame"));
        });
    }

    #[test]
    fn stream_created_compute_recipe_matches_disk_read_and_pending_new_key() {
        struct TempCatalogDir(std::path::PathBuf);
        impl Drop for TempCatalogDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = TempCatalogDir(std::env::temp_dir().join(format!(
            "larp-stream-compute-key-test-{}-{nonce}",
            std::process::id()
        )));
        std::fs::create_dir_all(&dir.0).unwrap();

        let cs = super::super::shader("compute", b"stream-created-compute-shader");
        // Stream-created compute recipe (`create_stream` sets `state = Some(...)`).
        let mut stream_rec = super::super::created::Record::new(true);
        stream_rec.shader(&cs);
        let mut mask_sub = [0u8; 8];
        mask_sub[..4].copy_from_slice(&9u32.to_le_bytes());
        mask_sub[4..8].copy_from_slice(&0x1234_u32.to_le_bytes());
        let mut stream_graphics = GraphicsState::default();
        // SAFETY: valid 8-byte sample-mask subobject.
        unsafe {
            assert!(stream_graphics.read(9, mask_sub.as_ptr()));
            stream_rec.subobject(9, mask_sub.as_ptr(), mask_sub.len());
        }

        // Plain `create_compute` recipe (`state = None`).
        let mut plain_rec = super::super::created::Record::new(false);
        plain_rec.shader(&cs);

        let list_bytes = super::super::created::test_recipe_bytes(&[&stream_rec, &plain_rec]);
        let shader_bytes = super::super::created::test_shader_bytes(&[&cs]);
        std::fs::write(dir.0.join(super::super::created::FILE), &list_bytes).unwrap();
        std::fs::write(dir.0.join(super::super::created::SHADERS_FILE), &shader_bytes).unwrap();

        let disk_keys = super::super::created::test_disk_read_keys(&dir.0).unwrap();
        let expected_stream = Pending::new(vec![Arc::clone(&cs)], Some(Arc::new(stream_graphics)));
        let expected_plain = Pending::new(vec![Arc::clone(&cs)], None);
        assert_ne!(expected_stream.key, expected_plain.key);
        assert!(disk_keys.contains(&expected_stream.key));
        assert!(disk_keys.contains(&expected_plain.key));

        let mut stored = super::super::created::ListedShaders::new(&shader_bytes);
        let mut states = super::super::created::GraphicsStates::default();
        let mut built = Vec::new();
        super::super::created::visit_listed(&list_bytes, |listed| {
            built.push(pending_from_listed(&listed, &mut states, &mut stored).unwrap());
        });
        assert_eq!(built.len(), 2);

        let (stream_pending, stream_is_compute) = &built[0];
        assert!(*stream_is_compute);
        assert!(stream_pending.graphics.is_some());
        assert_eq!(stream_pending.key, expected_stream.key);
        assert!(disk_keys.contains(&stream_pending.key));
        let quads = std::collections::HashSet::from([stream_pending.key.clone()]);
        let want_quad = !*stream_is_compute && stream_pending.graphics.is_some() && quads.contains(&stream_pending.key);
        assert!(!want_quad, "compute recipes must never request quad mask variants");

        // Missing-shader fallback path (`Err(missing_key)`) must also match `expected_stream.key`.
        let mut empty_stored = super::super::created::ListedShaders::new(&[]);
        let mut missing_states = super::super::created::GraphicsStates::default();
        let mut missing_keys = Vec::new();
        super::super::created::visit_listed(&list_bytes, |listed| {
            if let Err(key) = pending_from_listed(&listed, &mut missing_states, &mut empty_stored) {
                missing_keys.push(key);
            }
        });
        assert_eq!(missing_keys, vec![expected_stream.key, expected_plain.key.clone()]);

        let (plain_pending, plain_is_compute) = &built[1];
        assert!(*plain_is_compute);
        assert!(plain_pending.graphics.is_none());
        assert_eq!(plain_pending.key, expected_plain.key);
    }

    fn pending(stage: &'static str, name: &str) -> Arc<Pending> {
        let shader = Arc::new(Shader {
            stage,
            hash: name.to_owned(),
            full_hash: *blake3::hash(name.as_bytes()).as_bytes(),
            container: super::super::ContainerSlot::empty(),
            translated: OnceLock::new(),
            quad: OnceLock::new(),
            ambient: None,
            cull: false,
        });
        Arc::new(Pending::new(vec![shader], None))
    }

    #[test]
    fn boost_targets_only_a_worker_making_a_pipeline_not_yet_made() {
        assert_eq!(boost_target(0, false), None);
        assert_eq!(boost_target(1, false), Some(0));
        assert_eq!(boost_target(BOOSTABLE as u32, false), Some(BOOSTABLE - 1));
        assert_eq!(boost_target(3, true), None);
        assert_eq!(boost_target(BOOSTABLE as u32 + 1, false), None);
        assert_eq!(boost_target(u32::MAX, false), None);
    }

    fn priority_slot() -> (Mutex<()>, AtomicU8) {
        (Mutex::new(()), AtomicU8::new(BOOST_NONE))
    }

    fn without_lock<T: Send>(lock: &Mutex<()>, f: impl FnOnce() -> T + Send) -> Option<T> {
        let held = lock.lock().unwrap();
        std::thread::scope(|s| {
            let (sent, got) = std::sync::mpsc::channel();
            s.spawn(move || {
                let _ = sent.send(f());
            });
            let got = got.recv_timeout(Duration::from_secs(5)).ok();
            drop(held);
            got
        })
    }

    #[test]
    fn boost_is_raised_once_and_only_the_worker_sets_itself_back() {
        let (lock, mark) = priority_slot();
        // Not raised, and at the baseline it knows: the worker keeps it without taking its lock.
        assert_eq!(without_lock(&lock, || after_made(&lock, &mark, Some(false))), Some(Some(false)));
        let kept = without_lock(&lock, || set_own_priority(&lock, &mark, Some(false), false, |_| panic!("kept")));
        assert_eq!(kept, Some(Some(false)));
        // The first waiter raises it; later ones find it marked, and leave it without taking the lock.
        let mut raises = 0;
        assert!(raise_marked(&lock, &mark, || true, || {
            raises += 1;
            true
        }));
        assert_eq!(raises, 1);
        let later = without_lock(&lock, || raise_marked(&lock, &mark, || true, || panic!("raised already")));
        assert_eq!(later, Some(false));
        // Raised: the worker does not set itself back over it...
        assert_eq!(set_own_priority(&lock, &mark, None, false, |_| panic!("raised by a waiter")), None);
        // ...until done with the pipeline: forgotten, so set again before the next, and only once.
        assert_eq!(after_made(&lock, &mark, Some(false)), None);
        assert_eq!(mark.load(Ordering::SeqCst), BOOST_NONE);
        assert_eq!(after_made(&lock, &mark, Some(false)), Some(false));
        let mut set = Vec::new();
        assert_eq!(set_own_priority(&lock, &mark, None, false, |low| set.push(low)), Some(false));
        assert_eq!(set, [false]);
        // A raise that fails (the thread is gone) leaves it unmarked.
        assert!(!raise_marked(&lock, &mark, || true, || false));
        assert_eq!(mark.load(Ordering::SeqCst), BOOST_NONE);
    }

    #[test]
    fn a_raise_never_retries_or_outlasts_the_pipeline_it_was_for() {
        let id = worker_id(0);
        let still = |maker: &AtomicU32| boost_target(maker.load(Ordering::SeqCst), false) == Some(0);

        let (lock, mark) = priority_slot();
        let maker = AtomicU32::new(id);
        drop(Making::new(&maker, id));
        assert!(!raise_marked(&lock, &mark, || still(&maker), || panic!("no raise for a pipeline given up")));
        assert_eq!(mark.load(Ordering::SeqCst), BOOST_NONE);

        let (lock, mark) = priority_slot();
        let maker = AtomicU32::new(id);
        let (did, after) = std::thread::scope(|s| {
            let mut worker = None;
            let did = raise_marked(
                &lock,
                &mark,
                || {
                    assert_eq!(mark.load(Ordering::SeqCst), BOOST_CHECKING, "checking before the look");
                    assert!(lock.try_lock().is_err(), "looked at under the lock");
                    drop(Making::new(&maker, id));
                    worker = Some(s.spawn(|| after_made(&lock, &mark, Some(false))));
                    still(&maker)
                },
                || panic!("no raise for a pipeline given up"),
            );
            (did, worker.unwrap().join().unwrap())
        });
        assert_eq!((did, after), (false, Some(false)));
        assert_eq!(mark.load(Ordering::SeqCst), BOOST_NONE);

        let (lock, mark) = priority_slot();
        let maker = AtomicU32::new(id);
        let mut raises = 0;
        let (did, after) = std::thread::scope(|s| {
            let mut worker = None;
            let did = raise_marked(&lock, &mark, || still(&maker), || {
                raises += 1;
                drop(Making::new(&maker, id));
                worker = Some(s.spawn(|| after_made(&lock, &mark, Some(false))));
                true
            });
            (did, worker.unwrap().join().unwrap())
        });
        assert_eq!((did, after, raises), (true, None, 1));
        assert_eq!(mark.load(Ordering::SeqCst), BOOST_NONE);

        // The worker setting itself to its baseline (`low = true`) while a waiter raises it to normal (`boosted = true`).
        for worker_first in [true, false] {
            let (lock, mark) = priority_slot();
            // `prio`: 0 = normal, 1 = below_normal, 2 = lowest.
            let prio = AtomicU8::new(0);
            let set = |low: bool| prio.store(if low { 2 } else { 1 }, Ordering::SeqCst);
            let raise = || {
                prio.store(0, Ordering::SeqCst);
                true
            };
            let low_prio = if worker_first {
                let low_prio = set_own_priority(&lock, &mark, None, true, set);
                assert!(raise_marked(&lock, &mark, || true, raise));
                low_prio
            } else {
                assert!(raise_marked(&lock, &mark, || true, raise));
                set_own_priority(&lock, &mark, None, true, set)
            };
            assert!(
                prio.load(Ordering::SeqCst) == 0 && mark.load(Ordering::SeqCst) == BOOST_RAISED,
                "worker_first={worker_first}"
            );
            assert_eq!(after_made(&lock, &mark, low_prio), None);
            assert_eq!(set_own_priority(&lock, &mark, None, true, set), Some(true));
            assert_eq!(prio.load(Ordering::SeqCst), 2);
        }
    }

    #[test]
    fn a_stale_waiter_checking_does_not_skip_a_live_waiter() {
        let (lock, mark) = priority_slot();
        let raises = AtomicU64::new(0);
        let (in_check_tx, in_check_rx) = std::sync::mpsc::channel();
        let (live_entered_tx, live_entered_rx) = std::sync::mpsc::channel();
        let (live_done_tx, live_done_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let (stale_did, live_did) = std::thread::scope(|s| {
            let (lock, mark, raises) = (&lock, &mark, &raises);
            let stale = s.spawn(move || {
                raise_marked(
                    lock,
                    mark,
                    || {
                        in_check_tx.send(()).unwrap();
                        let _ = release_rx.recv_timeout(Duration::from_secs(5));
                        false
                    },
                    || panic!("stale waiter must not raise"),
                )
            });
            in_check_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            assert_eq!(mark.load(Ordering::SeqCst), BOOST_CHECKING);
            let live = s.spawn(move || {
                live_entered_tx.send(()).unwrap();
                let did = raise_marked(
                    lock,
                    mark,
                    || true,
                    || {
                        raises.fetch_add(1, Ordering::SeqCst);
                        true
                    },
                );
                let _ = live_done_tx.send(did);
                did
            });
            live_entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            assert_eq!(
                live_done_rx.recv_timeout(Duration::from_millis(30)),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout),
                "live waiter returned early while stale waiter held BOOST_CHECKING"
            );
            release_tx.send(()).unwrap();
            let live_did = live_done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            assert_eq!(live.join().unwrap(), live_did);
            (stale.join().unwrap(), live_did)
        });
        assert!(!stale_did);
        assert!(live_did, "live waiter must raise once stale waiter rolls back");
        assert_eq!(raises.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn raises_and_set_backs_on_one_worker_never_leave_it_raised() {
        let (lock, mark) = priority_slot();
        let maker = AtomicU32::new(0);
        // `boosted` represents normal priority; `false` = baseline (`low_prio = true`).
        let is_normal = AtomicBool::new(false);
        let stop = AtomicBool::new(false);
        let raises = AtomicU64::new(0);
        let started = std::sync::Barrier::new(2);
        let id = worker_id(0);
        let low_prio = std::thread::scope(|s| {
            let waiter = s.spawn(|| {
                started.wait();
                while !stop.load(Ordering::SeqCst) {
                    let target = || boost_target(maker.load(Ordering::SeqCst), false);
                    if target() == Some(0)
                        && raise_marked(&lock, &mark, || target() == Some(0), || {
                            is_normal.store(true, Ordering::SeqCst);
                            true
                        })
                    {
                        raises.fetch_add(1, Ordering::Relaxed);
                    }
                }
            });
            started.wait();
            let mut low_prio = None;
            let deadline = Instant::now() + Duration::from_secs(5);
            let mut iter = 0u32;
            while iter < 20_000 || (raises.load(Ordering::Relaxed) == 0 && Instant::now() < deadline) {
                maker.store(id, Ordering::Release);
                low_prio = set_own_priority(&lock, &mark, low_prio, true, |_| is_normal.store(false, Ordering::SeqCst));
                {
                    let _making = Making::new(&maker, id);
                    if iter >= 20_000 && raises.load(Ordering::Relaxed) == 0 {
                        std::thread::yield_now();
                    }
                    let _held = lock.lock().unwrap();
                    assert!(
                        mark.load(Ordering::SeqCst) == BOOST_RAISED
                            || (low_prio == Some(true) && !is_normal.load(Ordering::SeqCst)),
                        "raised without the worker knowing it"
                    );
                }
                low_prio = after_made(&lock, &mark, low_prio);
                iter += 1;
            }
            stop.store(true, Ordering::SeqCst);
            waiter.join().unwrap();
            assert!(raises.load(Ordering::Relaxed) > 0, "the waiter raised it at least once");
            low_prio
        });
        assert_eq!(mark.load(Ordering::SeqCst), BOOST_NONE, "no mark outlasts the last pipeline");
        set_own_priority(&lock, &mark, low_prio, true, |_| is_normal.store(false, Ordering::SeqCst));
        assert!(!is_normal.load(Ordering::SeqCst), "back at baseline");
    }

    #[test]
    fn a_waiter_leaves_a_worker_that_finished_or_gave_up_its_pipeline() {
        let locks = [const { Mutex::new(()) }; 4];
        let marks = [const { AtomicU8::new(BOOST_NONE) }; 4];
        for switched in [false, true] {
            let p = pending("pixel", "awaited");
            p.maker.store(worker_id(2), Ordering::Release);
            let raised = Mutex::new(Vec::new());
            let did = std::thread::scope(|s| {
                let held = locks[2].lock().unwrap();
                let waiter = s.spawn(|| {
                    boost_maker_in(&p, &locks, &marks, |i| {
                        raised.lock().unwrap().push(i);
                        true
                    })
                });
                std::thread::sleep(Duration::from_millis(20));
                if switched {
                    let _making = Making::new(&p.maker, worker_id(2));
                    p.maker.store(worker_id(3), Ordering::Release);
                } else {
                    let _ = p.made.set(None);
                    drop(Making::new(&p.maker, worker_id(2)));
                }
                drop(held);
                waiter.join().unwrap()
            });
            let raised = raised.into_inner().unwrap();
            assert_eq!(marks[2].load(Ordering::SeqCst), BOOST_NONE, "switched={switched}: worker 2 not raised");
            assert!(raised.iter().all(|&i| switched && i == 3), "switched={switched}: {raised:?}");
            assert_eq!(did, !raised.is_empty());
            assert_eq!(p.maker.load(Ordering::Acquire), if switched { worker_id(3) } else { 0 });
            marks.iter().for_each(|m| m.store(BOOST_NONE, Ordering::SeqCst));
        }
        let p = pending("pixel", "made");
        p.maker.store(worker_id(1), Ordering::Release);
        let _ = p.made.set(None);
        assert!(!boost_maker_in(&p, &locks, &marks, |_| panic!("made already")));
        let past = pending("pixel", "past the slots");
        past.maker.store(worker_id(9), Ordering::Release);
        assert!(!boost_maker_in(&past, &locks, &marks, |_| panic!("no slot, no raise")));
    }

    #[test]
    fn a_worker_raises_itself_for_a_pipeline_asked_for_before_it_took_it() {
        let locks = [const { Mutex::new(()) }; 4];
        let boosted = [const { AtomicU8::new(BOOST_NONE) }; 4];
        let mut queue = Queue::new();
        let [asked, unasked] = [pending("pixel", "asked"), pending("vertex", "unasked")];
        asked.asked.store(7, Ordering::Relaxed);
        assert_eq!(queue.push(&unasked, QUEUED), Some(true));
        assert_eq!(queue.push(&asked, REQUESTED), Some(true));
        assert_eq!(boost_target(asked.maker.load(Ordering::Acquire), false), None);

        let first = queue.pop(2).unwrap();
        assert!(Arc::ptr_eq(&first, &asked));
        let mut raises = 0;
        assert!(
            boost_on_pop(&locks[2], &boosted[2], &first, || {
                raises += 1;
                true
            }),
            "raised at the pop"
        );
        assert_eq!(raises, 1);
        assert_eq!(boosted[2].load(Ordering::SeqCst), BOOST_RAISED);
        assert_eq!(boost_target(first.maker.load(Ordering::Acquire), false), Some(2));
        assert!(!boost_maker_in(&first, &locks, &boosted, |_| panic!("raised already")));
        assert_eq!(after_made(&locks[2], &boosted[2], Some(false)), None);
        assert_eq!(boosted[2].load(Ordering::SeqCst), BOOST_NONE);

        let second = queue.pop(1).unwrap();
        assert!(Arc::ptr_eq(&second, &unasked));
        assert!(!boost_on_pop(&locks[1], &boosted[1], &second, || panic!("not asked for")));
        assert_eq!(boosted[1].load(Ordering::SeqCst), BOOST_NONE);
    }

    #[test]
    fn a_pipeline_the_manifest_passes_over_is_made_if_a_draw_asks_meanwhile() {
        let p = pending("pixel", "warm");
        let warming = p.needs_blob_only(false);
        assert!(warming);
        let skip = super::super::manifest::warm_decision(super::super::manifest::Mode::On, warming, true, true)
            == super::super::manifest::Warm::Skip;
        assert!(skip);
        p.asked.store(3, Ordering::Relaxed);
        let made = warm_or_make(
            skip,
            || panic!("passed over undescribed"),
            || p.release_if_unasked(false),
            || Some("host pipeline"),
        );
        assert_eq!(made, Some(Some("host pipeline")));
        assert!(!p.warmed.load(Ordering::Relaxed), "not released");

        let q = pending("pixel", "warm unasked");
        let made = warm_or_make(true, || panic!("undescribed"), || q.release_if_unasked(false), || -> Option<&str> {
            panic!("not made")
        });
        assert_eq!(made, None);
        assert!(q.warmed.load(Ordering::Relaxed));
        assert_eq!(q.queue_state.load(Ordering::Relaxed), NOT_QUEUED);

        let r = pending("pixel", "on disk");
        let made = warm_or_make(
            false,
            || {
                r.asked.store(4, Ordering::Relaxed);
                (None, true)
            },
            || r.release_if_unasked(false),
            || Some("host pipeline"),
        );
        assert_eq!(made, Some(Some("host pipeline")));
        assert_eq!(warm_or_make(false, || (Some(1), false), || panic!("no release"), || panic!("no remake")), Some(Some(1)));
        assert_eq!(warm_or_make(false, || (None::<u8>, false), || panic!("no release"), || panic!("no remake")), Some(None));
    }

    #[test]
    fn a_pipeline_passed_over_is_counted_only_once_released() {
        for (skip, released, expected) in [
            (true, true, (true, true)),
            (false, true, (true, false)),
            (true, false, (false, false)),
            (false, false, (false, false)),
        ] {
            assert_eq!(passed_over_counted(skip, released), expected, "skip={skip} released={released}");
        }
        let p = pending("pixel", "refused then made");
        p.asked.store(1, Ordering::Relaxed);
        assert_eq!(warm_or_make(true, || panic!("undescribed"), || p.release_if_unasked(false), || Some(1)), Some(Some(1)));
    }

    /// One kept resident (`used` under `LARP_DRAWN_PIPELINE_LIMIT` or a quad
    /// mask variant under commit/VRAM guards) is not made only for its blob,
    /// so the manifest never passes it over unless pressure disables retention.
    #[test]
    fn a_kept_pipeline_is_never_passed_over_by_the_manifest() {
        use super::super::manifest::{Mode, Warm, warm_decision};
        let p = pending("pixel", "used drawn");
        p.used.store(true, Ordering::Relaxed);
        let kept_used = p.used.load(Ordering::Relaxed) && can_keep_used_resident_with(0, 5120, Some(3 << 30), false);
        assert!(!p.needs_blob_only(kept_used));
        for mode in [Mode::Off, Mode::On, Mode::Verify] {
            assert_eq!(warm_decision(mode, p.needs_blob_only(kept_used), true, true), Warm::Normal, "{mode:?}");
        }
        let under_pressure = p.used.load(Ordering::Relaxed) && can_keep_used_resident_with(0, 5120, Some(3 << 30), true);
        assert!(p.needs_blob_only(under_pressure));
        assert_eq!(warm_decision(Mode::On, p.needs_blob_only(under_pressure), true, true), Warm::Skip);

        let q = Pending::quad_of(&p);
        let kept_quad = keeps_quad_variant(q.base.is_some(), false, false);
        assert!(!q.needs_blob_only(kept_quad));
        assert_eq!(warm_decision(Mode::On, q.needs_blob_only(kept_quad), true, true), Warm::Normal);
        let quad_pressure = keeps_quad_variant(q.base.is_some(), true, false);
        assert!(q.needs_blob_only(quad_pressure));
        assert_eq!(warm_decision(Mode::On, q.needs_blob_only(quad_pressure), true, true), Warm::Skip);
    }

    #[test]
    fn a_popped_pipeline_names_its_worker_until_it_is_done() {
        let mut queue = Queue::new();
        let [v, c] = [pending("vertex", "v"), pending("compute", "c")];
        assert_eq!(queue.push(&v, QUEUED), Some(true));
        assert_eq!(queue.push(&c, REQUESTED), Some(true));
        assert_eq!(v.maker.load(Ordering::Acquire), 0);
        let first = queue.pop(3).unwrap();
        assert!(Arc::ptr_eq(&first, &c));
        assert_eq!(c.maker.load(Ordering::Acquire), 4);
        assert_eq!(boost_target(c.maker.load(Ordering::Acquire), false), Some(3));
        {
            let _making = Making::new(&c.maker, worker_id(3));
        }
        assert_eq!(c.maker.load(Ordering::Acquire), 0);
        let second = queue.pop(0).unwrap();
        assert_eq!(second.maker.load(Ordering::Acquire), worker_id(0));
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _making = Making::new(&second.maker, worker_id(0));
            panic!("make failed");
        }));
        assert!(unwound.is_err());
        assert_eq!(v.maker.load(Ordering::Acquire), 0);
    }

    #[test]
    fn a_departing_worker_clears_only_its_own_maker() {
        let mut queue = Queue::new();
        let p = pending("pixel", "released and taken again");
        assert_eq!(queue.push(&p, QUEUED), Some(true));
        let taken = queue.pop(2).unwrap();
        {
            let _making = Making::new(&taken.maker, worker_id(2));
            assert!(taken.release_if_unasked(false));
            taken.asked.store(5, Ordering::Relaxed);
            assert_eq!(queue.push(&taken, REQUESTED), Some(true));
            let again = queue.pop(5).unwrap();
            assert!(Arc::ptr_eq(&again, &taken));
        }
        assert_eq!(taken.maker.load(Ordering::Acquire), worker_id(5), "the successor's id is kept");
        assert_eq!(boost_target(taken.maker.load(Ordering::Acquire), false), Some(5));
        drop(Making::new(&taken.maker, worker_id(5)));
        assert_eq!(taken.maker.load(Ordering::Acquire), 0);
    }

    fn shader(stage: &'static str, name: &str) -> Arc<Shader> {
        Arc::new(Shader {
            stage,
            hash: name.to_owned(),
            full_hash: *blake3::hash(name.as_bytes()).as_bytes(),
            container: super::super::ContainerSlot::empty(),
            translated: OnceLock::new(),
            quad: OnceLock::new(),
            ambient: None,
            cull: false,
        })
    }

    fn took(queue: &mut Queue, worker: usize) -> String {
        let p = queue.pop(worker).expect("a pipeline queued");
        p.shaders.iter().map(|s| s.hash.as_str()).collect::<Vec<_>>().join("+")
    }

    #[test]
    fn graphics_lane_passes_over_a_shader_another_worker_compiles_first() {
        let [m1, m2, m3, m4] = ["m1", "m2", "m3", "m4"].map(|n| shader("mesh", n));
        let [pa, pb, pc, pd, pe, pf, pg] = ["pa", "pb", "pc", "pd", "pe", "pf", "pg"].map(|n| shader("pixel", n));
        let of = |m: &Arc<Shader>, p: &Arc<Shader>| Arc::new(Pending::new(vec![m.clone(), p.clone()], None));
        let mut queue = Queue::new();
        let [a1, a2, b1, c1] = [of(&m1, &pa), of(&m1, &pb), of(&m2, &pc), of(&m3, &pd)];
        for p in [&a1, &a2, &b1, &c1] {
            queue.push(p, QUEUED);
        }
        assert_eq!(took(&mut queue, 0), "m1+pa");
        // m1 is being compiled by worker 0: a2 waits, not compiled twice.
        assert_eq!(took(&mut queue, 1), "m2+pc");
        // One asked for by a draw goes first all the same.
        let asked = of(&m1, &pe);
        queue.push(&asked, REQUESTED);
        assert_eq!(took(&mut queue, 2), "m1+pe");
        // Worker 0 made a1: m1 is compiled, a2 is next again, in order.
        assert_eq!(took(&mut queue, 0), "m1+pb");
        assert_eq!(took(&mut queue, 1), "m3+pd");
        // With none to pass to, the front one is made anyway.
        let [e1, e2] = [of(&m4, &pf), of(&m4, &pg)];
        queue.push(&e1, QUEUED);
        queue.push(&e2, QUEUED);
        assert_eq!(took(&mut queue, 0), "m4+pf");
        assert_eq!(took(&mut queue, 1), "m4+pg");
        assert!(queue.pop(2).is_none());
        // A quad mask variant shares its base's mesh program, not its pixel one.
        let quad = Pending::quad_of(&a1);
        let [base, variant] = [a1.stage_keys().collect::<Vec<_>>(), quad.stage_keys().collect::<Vec<_>>()];
        assert_eq!(base[0], variant[0]);
        assert_ne!(base[1], variant[1]);
    }

    #[test]
    fn the_background_lane_is_made_after_everything_else() {
        let [fg, bg1, bg2, asked] = ["fg", "bg1", "bg2", "asked"].map(|n| pending("pixel", n));
        let mut queue = Queue::new();
        assert_eq!(queue.push_background(&bg1), Some(true));
        assert_eq!(queue.push_background(&bg2), Some(true));
        assert!(bg1.background.load(Ordering::Relaxed));
        queue.push(&fg, QUEUED);
        queue.push(&asked, REQUESTED);
        assert_eq!(took(&mut queue, 0), "asked");
        assert_eq!(took(&mut queue, 0), "fg");
        assert_eq!(took(&mut queue, 0), "bg1");
        assert_eq!(took(&mut queue, 0), "bg2");
        assert!(queue.pop(0).is_none());
    }

    #[test]
    fn a_background_pipeline_a_draw_asks_for_goes_first_and_once() {
        let [fg, bg] = ["fg", "bg"].map(|n| pending("pixel", n));
        let mut queue = Queue::new();
        queue.push_background(&bg);
        queue.push(&fg, QUEUED);
        // Asked for: among the asked for, not new to the queue.
        assert_eq!(queue.push(&bg, REQUESTED), Some(false));
        assert_eq!(took(&mut queue, 0), "bg");
        assert_eq!(took(&mut queue, 0), "fg");
        // Its entry left in the background lane is passed over.
        assert!(queue.pop(0).is_none());
        // Still counted as the lane's until it is made.
        assert!(bg.background.load(Ordering::Relaxed));
    }

    #[test]
    fn only_a_pipeline_not_queued_yet_goes_to_the_background_lane() {
        let [queued, claimed] = ["queued", "claimed"].map(|n| pending("pixel", n));
        let mut queue = Queue::new();
        queue.push(&queued, QUEUED);
        assert_eq!(queue.push_background(&queued), None);
        assert!(!queued.background.load(Ordering::Relaxed));
        queue.push_background(&claimed);
        claimed.queue_state.store(MAKING, Ordering::Relaxed);
        assert_eq!(took(&mut queue, 0), "queued");
        assert!(queue.pop(0).is_none());
    }

    #[test]
    fn pipeline_hold_takes_only_drawn() {
        assert_eq!(parse_hold_drawn(None), None);
        assert_eq!(parse_hold_drawn(Some("")), None);
        assert_eq!(parse_hold_drawn(Some("  ")), None);
        assert_eq!(parse_hold_drawn(Some("drawn")), Some(true));
        assert_eq!(parse_hold_drawn(Some(" DRAWN ")), Some(true));
        assert_eq!(parse_hold_drawn(Some("all")), Some(false));
        assert_eq!(parse_hold_drawn(Some("1")), Some(false));
    }

    #[test]
    fn the_background_lane_needs_a_record_of_draws_and_no_preload() {
        assert!(hold_drawn_with(true, false, 5565));
        assert!(!hold_drawn_with(false, false, 5565));
        assert!(!hold_drawn_with(true, true, 5565));
        assert!(!hold_drawn_with(true, false, 0));
    }

    #[test]
    fn throttled_worker_clears_compiling_entries_before_parking() {
        let [m1, m2] = ["m1", "m2"].map(|n| shader("mesh", n));
        let [pa, pb] = ["pa", "pb"].map(|n| shader("pixel", n));
        let p1 = Arc::new(Pending::new(vec![m1.clone(), pa.clone()], None));
        let p2 = Arc::new(Pending::new(vec![m1.clone(), pb.clone()], None));
        let p3 = Arc::new(Pending::new(vec![m2.clone(), pb.clone()], None));
        let queue = Arc::new(Mutex::new(Queue::new()));
        {
            let mut q = queue.lock().unwrap();
            q.push(&p1, QUEUED);
            q.push(&p2, QUEUED);
            q.push(&p3, QUEUED);
            // Worker 2 pops p1 (marks m1+pa as compiling by worker 2).
            let popped = q.pop(2).unwrap();
            assert!(Arc::ptr_eq(&popped, &p1));
            assert!(!q.compiling.is_empty());
        }
        let available = Arc::new(Condvar::new());
        let throttled = Arc::new(Condvar::new());
        let shutdown = Arc::new(AtomicBool::new(false));
        let hold = Arc::new(AtomicBool::new(false));
        let phases = Arc::new(AtomicBool::new(false));
        let parked = Arc::new((Mutex::new(false), Condvar::new()));

        let handle = {
            let queue = Arc::clone(&queue);
            let available = Arc::clone(&available);
            let throttled = Arc::clone(&throttled);
            let shutdown = Arc::clone(&shutdown);
            let hold = Arc::clone(&hold);
            let phases = Arc::clone(&phases);
            let parked = Arc::clone(&parked);
            std::thread::spawn(move || {
                next_for_with_hook(
                    &queue,
                    &available,
                    &throttled,
                    &shutdown,
                    &hold,
                    &phases,
                    2,
                    1,
                    |is_throttled| {
                        assert!(is_throttled);
                        let (lock, cv) = &*parked;
                        *lock.lock().unwrap() = true;
                        cv.notify_all();
                    },
                )
            })
        };

        // Wait until worker 2 has entered the throttled park path.
        {
            let (lock, cv) = &*parked;
            let mut p = lock.lock().unwrap();
            while !*p {
                p = cv.wait(p).unwrap();
            }
        }
        // Acquiring `queue` guarantees worker 2 is now sleeping inside `throttled.wait`.
        {
            let mut q = queue.lock().unwrap();
            assert!(q.compiling.is_empty(), "parking on throttled must clear worker's compiling entries");
            let next = q.pop(0).unwrap();
            assert!(Arc::ptr_eq(&next, &p2), "worker 0 should take p2 in order once worker 2 parked");
            shutdown.store(true, Ordering::Release);
            throttled.notify_all();
        }
        assert!(handle.join().unwrap().is_none());
    }
}

#[cfg(test)]
mod leave_out_tests {
    use super::parse_leave_out;

    #[test]
    fn parses_prefixed_and_unprefixed_hashes_case_insensitively() {
        let (hashes, invalid) = parse_leave_out(Some(
            " 0xC10E7D95D8266D2A, 0X43FC2AF1F70920F1, c10e7d95d8266d2a, ",
        ));
        assert_eq!(hashes, ["c10e7d95d8266d2a", "43fc2af1f70920f1"]);
        assert!(invalid.is_empty());
    }

    #[test]
    fn reports_non_hash_tokens_and_ignores_empty_entries() {
        let (hashes, invalid) = parse_leave_out(Some(" , all,not-a-hash,0x,1234, "));
        assert!(hashes.is_empty());
        assert_eq!(invalid, ["all", "not-a-hash", "0x", "1234"]);
        assert_eq!(parse_leave_out(None), (Vec::new(), Vec::new()));
        assert_eq!(parse_leave_out(Some(" , ")), (Vec::new(), Vec::new()));
    }
}

#[cfg(test)]
mod skip_cap_tests {
    use super::{DEFAULT_PIPELINE_SKIP_MS, parse_skip_cap};
    use std::time::Duration;

    #[test]
    fn defaults_to_off_and_respects_opt_in_overrides() {
        assert_eq!(parse_skip_cap(None, None, None), None);
        assert_eq!(
            parse_skip_cap(Some("on"), None, None),
            Some(Duration::from_millis(DEFAULT_PIPELINE_SKIP_MS))
        );
        assert_eq!(
            parse_skip_cap(Some("true"), None, None),
            Some(Duration::from_millis(DEFAULT_PIPELINE_SKIP_MS))
        );
        assert_eq!(parse_skip_cap(Some("750"), None, None), Some(Duration::from_millis(750)));
        assert_eq!(parse_skip_cap(Some("0"), None, None), None);
        assert_eq!(parse_skip_cap(Some("off"), None, None), None);
        assert_eq!(parse_skip_cap(None, Some(false), None), None);
        assert_eq!(parse_skip_cap(None, None, Some("sync")), None);
        assert_eq!(parse_skip_cap(None, None, Some("200")), None);
        assert_eq!(parse_skip_cap(None, Some(true), None), None);
    }
}
