//! List calls that only write down their arguments (`VICTORY_THIN=1`); what
//! they mean is worked out by threads of ours, beside the title's.
//!
//! Why: the title makes 45,000 to 60,000 list calls a frame. Each was
//! translated inside the call, 3.5 us of it, 160 to 190 ms of processor time a
//! frame on the title's five recording threads; its own code between the calls
//! is a tenth of that. Nothing else of the title's frame could go on
//! meanwhile: recording took 55 of 65 ms, and behind it the card stood idle
//! for half the frame (timeline waits-3). On the console such a call writes a
//! few words into the list's memory and the card reads them when the list
//! runs. So it is here now: a call appends its arguments (and copies of what
//! they point at) to a stream of words; threads of ours run the stream, call
//! by call and in order, through the list methods there were before, on a list
//! of ours ([`Recording::back`]) that the title never sees. They begin while
//! the title still records (every [`CHUNK`] words are handed over), several
//! lists at a time. A submission goes into the line of submissions
//! (`crate::queue::behind`) as it was made, by the recordings' names; the
//! thread that serves the line goes on with it when they are translated.
//!
//! What may be looked at later than before, and why that is all right: all
//! that the card of the console looks at when the list runs (descriptor heaps,
//! constants, upload memory, indirect arguments): it must stay as it is until
//! the list has run, and no fence behind the list is set before. What D3D12
//! reads at the call is copied at the call: the arrays and structures passed,
//! and the render target and depth views, whose slots may be written again
//! right after. Objects named (pipelines, resources) must live until the list
//! has run; a recording the title resets or releases without submitting it is
//! not run any further.

use super::*;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::descriptor::RtvRecord;
use crate::draw::{IndexView, VertexView};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

/// Words after which a stream is handed to the translating threads.
const CHUNK: usize = 1024;

/// Whether list calls are only written down (`VICTORY_THIN=1`; needs the line
/// of submissions, which it turns on).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        wanted() && crate::host::host().is_some() && crate::queue::line_on() && {
            start();
            true
        }
    })
}

/// Whether it is asked for.
pub(crate) fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THIN").is_some_and(|v| v == "1"))
}

/// How a list that binds a decoration-bake pipeline is translated
/// (`VICTORY_THIN_BAKE`: `0` disables inline barrier; `1` drains this list's
/// prior chunks; `2` [default] also drains all other live recordings first).
fn in_order() -> u8 {
    static ON: OnceLock<u8> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_THIN_BAKE").ok().as_deref().map(str::trim) {
        Some("0") => 0,
        Some("1") => 1,
        _ => 2,
    })
}

/// Whether draws under `pipeline` are translated inline after prior lists catch up.
fn bakes(pipeline: This) -> bool {
    #[cfg(not(test))]
    let bakes = |p| crate::draw::bake_pipeline(p);
    #[cfg(test)]
    let bakes = |p| {
        let _ = crate::draw::bake_pipeline;
        p == tests::BAKE
    };
    in_order() > 0 && !pipeline.is_null() && bakes(pipeline)
}

/// Whether `pipeline` may dispatch a `[1, 1, 1]` BVH compacted-size query.
fn maybe_size_query(pipeline: This) -> bool {
    #[cfg(not(test))]
    {
        crate::pipeline::maybe_size_query(pipeline)
    }
    #[cfg(test)]
    {
        let _ = crate::pipeline::maybe_size_query;
        pipeline == tests::SIZE_QUERY
    }
}

/// What a title list keeps: the recording being written and the words of it
/// not handed over yet.
#[derive(Default)]
pub(super) struct Front {
    recording: Option<Arc<Recording>>,
    words: Vec<u64>,
    closed: bool,
    submitted: bool,
    /// Calls after a bake pipeline bind are translated inline ([`in_order`]).
    here: bool,
    /// Currently bound pipeline can record a `[1, 1, 1]` BVH size query.
    maybe_sizes: bool,
}

impl Drop for Front {
    fn drop(&mut self) {
        self.leave();
    }
}

impl Front {
    /// Lets go of the recording there is: one never submitted is not run any
    /// further.
    fn leave(&mut self) {
        if let Some(recording) = self.recording.take()
            && !self.submitted
        {
            recording.abandoned.store(true, Release);
            recording.moved.notify_all();
        }
        drop_untranslated_uploads(&self.words);
        self.words.clear();
        self.here = false;
        self.maybe_sizes = false;
    }

    /// Begins a recording, with `pipeline` bound.
    pub(super) fn begin(&mut self, kind: u32, pipeline: This) {
        self.leave();
        let recording = Arc::new(Recording::new(kind));
        {
            let mut live = held(&LIVE);
            if live.len() >= 256 && live.len().is_power_of_two() {
                live.retain(|r| r.strong_count() > 0);
            }
            live.push(Arc::downgrade(&recording));
        }
        self.recording = Some(recording);
        self.closed = false;
        self.submitted = false;
        self.here = false;
        self.maybe_sizes = maybe_size_query(pipeline);
        self.bound(bakes(pipeline));
        self.put(RESET, &[pipeline as u64]);
    }

    /// Transitions between background chunked translation and ordered inline
    /// translation when a decoration-bake pipeline is bound or unbound.
    fn bound(&mut self, bakes: bool) {
        if bakes == self.here || self.closed {
            return;
        }
        if !bakes {
            self.here = false;
            return;
        }
        let Some(recording) = self.recording.clone() else { return };
        self.hand_over();
        let began = std::time::Instant::now();
        if in_order() >= 2 {
            let live: Vec<Arc<Recording>> = held(&LIVE).iter().filter_map(std::sync::Weak::upgrade).collect();
            for other in live.iter().filter(|r| !Arc::ptr_eq(r, &recording)) {
                other.caught_up();
            }
        }
        recording.caught_up();
        STATS[5].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
        self.here = true;
    }

    /// Translates `self.words` synchronously on the caller's thread ([`Self::here`]).
    fn run_here(&mut self) {
        let Some(recording) = self.recording.clone() else { return };
        let words = std::mem::take(&mut self.words);
        if words.is_empty() {
            return;
        }
        let draw = words.first().is_some_and(|&w| {
            let op = w & 0xffff;
            op == Plain::DRAW as u64
                || op == Plain::DRAW_INDEXED as u64
                || op == Plain::DISPATCH_MESH as u64
                || op == Plain::DISPATCH_MESH_X as u64
                || op == Plain::EXECUTE_INDIRECT as u64
        });
        STATS[4].fetch_add(u64::from(draw), Relaxed);
        recording.translate_one(words);
    }

    #[inline]
    fn put(&mut self, op: u64, args: &[u64]) {
        let Some(recording) = &self.recording else {
            return;
        };
        if self.closed {
            return;
        }
        if (op == Plain::DISPATCH as u64
            || op == Plain::DISPATCH_X as u64
            || op == Plain::EXECUTE_INDIRECT as u64)
            && self.maybe_sizes
            && crate::memory::sizes_sync_on()
        {
            recording.mark_has_sizes();
        }
        self.words.push(op | (args.len() as u64) << 16);
        self.words.extend_from_slice(args);
        if self.here {
            self.run_here();
        } else if self.words.len() >= CHUNK {
            self.hand_over();
        }
    }

    /// [`Self::put`] of some words and then the bytes of some things.
    fn put_with(&mut self, op: u64, args: &[u64], blobs: &[&[u8]]) {
        if self.closed || self.recording.is_none() {
            return;
        }
        let at = self.words.len();
        self.words.push(0);
        self.words.extend_from_slice(args);
        for blob in blobs {
            let from = self.words.len();
            self.words.resize(from + blob.len().div_ceil(8), 0);
            // SAFETY: the words just made hold the bytes; plain data.
            unsafe {
                std::ptr::copy_nonoverlapping(blob.as_ptr(), self.words.as_mut_ptr().add(from).cast(), blob.len())
            };
        }
        let len = (self.words.len() - at - 1) as u64;
        self.words[at] = op | len << 16;
        if self.here {
            self.run_here();
        } else if self.words.len() >= CHUNK {
            self.hand_over();
        }
    }

    fn hand_over(&mut self) {
        let Some(recording) = &self.recording else { return };
        if self.words.is_empty() {
            return;
        }
        let fresh = held(&WORDS).pop().unwrap_or_else(|| Vec::with_capacity(CHUNK + 256));
        let words = std::mem::replace(&mut self.words, fresh);
        CHUNKS.fetch_add(1, Relaxed);
        let schedule = {
            let mut inner = held(&recording.inner);
            inner.chunks.push_back(words);
            inner.handed += 1;
            !std::mem::replace(&mut inner.scheduled, true)
        };
        if schedule {
            held(&READY).push_back(recording.clone());
            WORK.notify_one();
        }
    }

    fn close(&mut self) {
        if self.closed {
            return;
        }
        self.put(CLOSE, &[]);
        self.closed = true;
        self.hand_over();
    }
}

/// Streams' memory to use again.
static WORDS: Mutex<Vec<Vec<u64>>> = Mutex::new(Vec::new());
/// Recordings with words to translate.
static READY: Mutex<VecDeque<Arc<Recording>>> = Mutex::new(VecDeque::new());
static WORK: Condvar = Condvar::new();
/// All begun recordings (weak refs, pruned on growth) for bake catch-up.
static LIVE: Mutex<Vec<std::sync::Weak<Recording>>> = Mutex::new(Vec::new());
/// Lists of ours nobody uses, closed.
static BACKS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
/// Since the last line of the log: streams handed over; calls translated and
/// the microseconds that took (all threads), recordings translated, and
/// recordings let go of in the middle; inline bake draws and catch-up wait us.
static CHUNKS: AtomicU64 = AtomicU64::new(0);
static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// Recordings held back ([`gate`]), the oldest first, and how many: they are
/// among neither [`READY`] nor the threads, and stay `scheduled`.
static PARKED: Mutex<Vec<Arc<Recording>>> = Mutex::new(Vec::new());
static PARKED_N: AtomicU64 = AtomicU64::new(0);
/// Submitted recordings not translated to their end.
static PENDING: AtomicU64 = AtomicU64::new(0);
/// Recordings that were a reset and a close with nothing between and skipped
/// allocating a host list ([`empty_takes_none`]).
static EMPTY: AtomicU64 = AtomicU64::new(0);
/// Since the last line of the log: recordings held back, and the
/// microseconds they were.
static HELD_BACK: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// A submitted recording is held back no longer than this, whatever the
/// slots: the line of submissions may stand at it.
const HELD_BACK_MOST_US: u64 = 250_000;

/// Whether a recording that is only a reset and a close takes no host list
/// (`VICTORY_EMPTY_NO_LIST=0`: allocate a host list as before).
fn empty_takes_none() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EMPTY_NO_LIST").is_none_or(|v| v != "0"))
}

/// Whether `chunk` contains only `RESET(pipeline)` followed immediately by `CLOSE`.
fn is_empty_recording(chunk: &[u64]) -> bool {
    chunk.len() == 3 && chunk[0] == (RESET | (1 << 16)) && chunk[2] == CLOSE
}

/// Whether translation leaves the last dynamic descriptor slots to the lists
/// that are sent first (on; `VICTORY_THIN_GATE=0`: every list takes what it
/// finds, as before).
fn gate() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THIN_GATE").is_none_or(|v| v != "0"))
}

/// Whether a recording is held back: `first`, it is of the lists sent next;
/// `free` of `all` dynamic descriptor slots are free; `pending`, submitted
/// lists are not translated yet. The others leave those a quarter of the
/// slots, and five eighths while any of them is still translated.
fn gated(first: bool, free: u32, all: u32, pending: bool) -> bool {
    if first || all == 0 {
        return false;
    }
    free < all / 4 || (pending && free < all / 8 * 5)
}

fn held<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// One recording of a title list: what was written of it and not translated
/// yet, and the list of ours it goes to.
pub(crate) struct Recording {
    kind: u32,
    inner: Mutex<Inner>,
    /// Translated to its end.
    done: AtomicBool,
    moved: Condvar,
    abandoned: AtomicBool,
    /// The title submitted it, when [`Recording::frame`] presents had been
    /// put in the line of submissions.
    submitted: AtomicBool,
    frame: AtomicU64,
    /// A caller waits for it ([`Recording::wait`]).
    wanted: AtomicBool,
    /// When it was first held back, in microseconds (0: it is not).
    parked: AtomicU64,
    /// Whether this recording recorded a dispatch on a potential size-query pipeline.
    has_sizes: AtomicBool,
}

#[derive(Default)]
struct Inner {
    chunks: VecDeque<Vec<u64>>,
    /// Streams translated (commands may name places in them until the end).
    kept: Vec<Vec<u64>>,
    /// It is among [`READY`] or being translated.
    scheduled: bool,
    /// The list of ours (0: none yet).
    back: usize,
    /// That list was closed by the stream.
    closed: bool,
    /// Counted in [`PENDING`].
    pending: bool,
    /// A thread currently holds `back` to translate a chunk.
    translating: bool,
    /// Chunks handed over to background workers, and chunks translated so far.
    handed: u64,
    translated: u64,
}

impl Recording {
    fn new(kind: u32) -> Self {
        Recording {
            kind,
            inner: Mutex::default(),
            done: AtomicBool::new(false),
            moved: Condvar::new(),
            abandoned: AtomicBool::new(false),
            submitted: AtomicBool::new(false),
            frame: AtomicU64::new(0),
            wanted: AtomicBool::new(false),
            parked: AtomicU64::new(0),
            has_sizes: AtomicBool::new(false),
        }
    }

    /// Notes that this recording contains a dispatch on a pipeline that may
    /// issue a BVH compacted-size query.
    fn mark_has_sizes(&self) {
        if !self.has_sizes.load(Relaxed) {
            self.has_sizes.store(true, Release);
        }
    }

    /// Whether this recording may contain a BVH compacted-size query (`asks_size`).
    pub(crate) fn has_sizes(&self) -> bool {
        self.has_sizes.load(Acquire)
    }

    /// The title submitted it.
    fn submit(&self) {
        let mut inner = held(&self.inner);
        self.frame.store(crate::queue::presents().0, Release);
        self.submitted.store(true, Release);
        if !self.done() && !inner.pending {
            inner.pending = true;
            PENDING.fetch_add(1, Relaxed);
        }
    }

    /// Whether it leaves the dynamic descriptor slots to others for now
    /// ([`gate`]). Asks no lock.
    fn held_back(&self) -> bool {
        if !gate() || self.abandoned.load(Acquire) || self.wanted.load(Acquire) {
            return false;
        }
        let submitted = self.submitted.load(Acquire);
        let first = submitted && crate::queue::presents().1 >= self.frame.load(Acquire);
        let (free, all) = crate::descriptor::host::dynamic_room();
        if !gated(first, free, all, PENDING.load(Relaxed) > 0) {
            return false;
        }
        let since = self.parked.load(Relaxed);
        !(submitted && since != 0 && crate::host::now_us().saturating_sub(since) > HELD_BACK_MOST_US)
    }

    /// Held back: put aside until [`unparked`] takes it up again.
    fn park(self: &Arc<Self>) {
        if self.parked.load(Relaxed) == 0 {
            self.parked.store(crate::host::now_us().max(1), Relaxed);
            HELD_BACK[0].fetch_add(1, Relaxed);
        }
        let mut parked = held(&PARKED);
        parked.push(self.clone());
        PARKED_N.store(parked.len() as u64, Relaxed);
    }

    pub(crate) fn done(&self) -> bool {
        self.done.load(Acquire)
    }

    /// Waits until it is translated.
    pub(crate) fn wait(&self) {
        // (Not held back while someone waits.)
        self.wanted.store(true, Release);
        moved();
        let mut inner = held(&self.inner);
        while !self.done() {
            inner = self.moved.wait(inner).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// The list of ours it went to (null: it was never begun).
    pub(crate) fn back(&self) -> This {
        held(&self.inner).back as This
    }

    /// Returns the closed backing `List` shell to [`BACKS`] immediately after
    /// `detach` / `detach_parts` has extracted its `HostList`, avoiding keeping
    /// hundreds of idle backing `HostList`s pinned until the title resets the
    /// front list frames later.
    pub(crate) fn return_back(&self) {
        let back = {
            let mut inner = held(&self.inner);
            if !inner.closed || inner.back == 0 {
                return;
            }
            std::mem::replace(&mut inner.back, 0)
        };
        recycle_back(back);
    }

    /// Waits until all chunks already handed over have been translated,
    /// unparking this recording first if `VICTORY_THIN_GATE` held it back.
    fn caught_up(&self) {
        self.wanted.store(true, Release);
        moved();
        let mut inner = held(&self.inner);
        let target = inner.handed;
        while inner.translated < target && !self.abandoned.load(Acquire) && !self.done() {
            inner = self.moved.wait(inner).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn finish_closed(&self, inner: &mut Inner) -> Vec<Vec<u64>> {
        inner.closed = true;
        if std::mem::take(&mut inner.pending) {
            PENDING.fetch_sub(1, Relaxed);
        }
        let kept = std::mem::take(&mut inner.kept);
        self.done.store(true, Release);
        self.moved.notify_all();
        STATS[2].fetch_add(1, Relaxed);
        kept
    }

    /// Translates `words` synchronously on `self`'s backing list ([`Front::here`]).
    fn translate_one(&self, words: Vec<u64>) {
        let back = {
            let mut inner = held(&self.inner);
            while inner.translating {
                inner = self.moved.wait(inner).unwrap_or_else(|e| e.into_inner());
            }
            #[cfg(not(test))]
            if inner.back == 0 {
                inner.back = back_list(self.kind) as usize;
            }
            inner.translating = true;
            inner.back as This
        };
        let began = std::time::Instant::now();
        let (calls, closed) = translate(back, &words, || self.abandoned.load(Acquire));
        STATS[0].fetch_add(calls, Relaxed);
        STATS[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
        let kept = {
            let mut inner = held(&self.inner);
            inner.translating = false;
            inner.kept.push(words);
            if closed {
                Some(self.finish_closed(&mut inner))
            } else {
                self.moved.notify_all();
                None
            }
        };
        if let Some(kept) = kept {
            give_back(kept);
            // Notify the submission lane only after dropping `self.inner` so
            // `Lane::wake` never nests under `Recording::inner` (inverse of `unfold` -> `back`).
            crate::queue::line_moved();
        }
    }

    /// Translates what there is, or puts itself aside if it is held back
    /// ([`gate`]): between two streams, never inside one.
    fn run(self: &Arc<Self>) {
        loop {
            let (chunk, back) = {
                let mut inner = held(&self.inner);
                if inner.translating {
                    drop(self.moved.wait(inner).unwrap_or_else(|e| e.into_inner()));
                    continue;
                }
                if !inner.chunks.is_empty() && self.held_back() {
                    drop(inner);
                    self.park();
                    return;
                }
                let Some(chunk) = inner.chunks.pop_front() else {
                    inner.scheduled = false;
                    return;
                };
                let since = self.parked.swap(0, Relaxed);
                if since != 0 {
                    HELD_BACK[1].fetch_add(crate::host::now_us().saturating_sub(since), Relaxed);
                }
                if inner.back == 0
                    && inner.kept.is_empty()
                    && inner.chunks.is_empty()
                    && is_empty_recording(&chunk)
                    && empty_takes_none()
                {
                    inner.translated += 1;
                    inner.closed = true;
                    inner.scheduled = false;
                    if std::mem::take(&mut inner.pending) {
                        PENDING.fetch_sub(1, Relaxed);
                    }
                    EMPTY.fetch_add(1, Relaxed);
                    self.done.store(true, Release);
                    self.moved.notify_all();
                    drop(inner);
                    give_back(vec![chunk]);
                    STATS[2].fetch_add(1, Relaxed);
                    crate::queue::line_moved();
                    return;
                }
                if inner.back == 0 {
                    inner.back = back_list(self.kind) as usize;
                }
                inner.translating = true;
                (chunk, inner.back as This)
            };
            let began = std::time::Instant::now();
            let (calls, closed) = translate(back, &chunk, || self.abandoned.load(Acquire));
            STATS[0].fetch_add(calls, Relaxed);
            STATS[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
            let mut inner = held(&self.inner);
            inner.translating = false;
            inner.translated += 1;
            inner.kept.push(chunk);
            if closed {
                let kept = self.finish_closed(&mut inner);
                drop(inner);
                give_back(kept);
                crate::queue::line_moved();
            } else {
                self.moved.notify_all();
            }
        }
    }
}

/// Maximum idle closed backing lists retained in [`BACKS`].
const BACKS_CAP: usize = 512;

/// Reclaims an overflow backing `List` shell (`refs == 0`, allocated via
/// `Box::into_raw` in [`back_list`]), returning any warm `HostList`s to
/// `list::IDLE` before dropping the `Box<List>`.
///
/// # Safety
/// `back` must be a valid pointer previously returned by `Box::into_raw` on a
/// `Box<List>` with unique ownership (never exposed to the title).
unsafe fn reclaim_back(back: usize) {
    // `back_list()` constructs `List` via `Box::into_raw` (leaving COM `refs == 0`),
    // so `object::release_boxed` would underflow-bail and permanently leak the
    // `Box<List>` + `HostList` + VRAM buffers.
    let mut boxed = unsafe { Box::from_raw(back as *mut List) };
    #[cfg(windows)]
    {
        if let Some(host) = boxed.host.take() {
            super::return_idle_host(host);
        }
        for part in std::mem::take(&mut boxed.earlier) {
            super::return_idle_host(part.host);
        }
    }
    drop(boxed);
}

/// Returns a closed backing `List` shell to [`BACKS`], or reclaims it directly
/// when [`BACKS`] is at [`BACKS_CAP`].
fn recycle_back(back: usize) {
    let mut backs = held(&BACKS);
    if backs.len() < BACKS_CAP {
        backs.push(back);
        return;
    }
    drop(backs);
    // SAFETY: `back` came from `back_list()` via `Box::into_raw` and is uniquely owned here.
    unsafe { reclaim_back(back) };
}

impl Drop for Recording {
    fn drop(&mut self) {
        let inner = self.inner.get_mut().unwrap_or_else(|e| e.into_inner());
        if std::mem::take(&mut inner.pending) {
            PENDING.fetch_sub(1, Relaxed);
        }
        for chunk in &inner.chunks {
            drop_untranslated_uploads(chunk);
        }
        give_back(inner.chunks.drain(..).chain(std::mem::take(&mut inner.kept)).collect());
        if inner.back != 0 {
            if !inner.closed {
                // Left in the middle.
                STATS[3].fetch_add(1, Relaxed);
                super::close(inner.back as This);
            }
            let back = std::mem::replace(&mut inner.back, 0);
            recycle_back(back);
        }
    }
}

/// Drops any untranslated boxed `UPLOAD` ops in an abandoned or reset chunk so
/// their `Upload` arena slots return immediately instead of leaking.
fn drop_untranslated_uploads(stream: &[u64]) {
    let mut i = 0;
    while i < stream.len() {
        let (op, len) = (stream[i] & 0xffff, (stream[i] >> 16) as usize);
        if op == UPLOAD && len >= 1 && i + 1 < stream.len() {
            // SAFETY: boxed by `allocate_upload` and never consumed by `translate`.
            drop(unsafe { Box::from_raw(stream[i + 1] as *mut Upload) });
        }
        i += 1 + len;
    }
}

fn give_back(streams: Vec<Vec<u64>>) {
    let mut words = held(&WORDS);
    for mut s in streams {
        if words.len() < 1024 && s.capacity() <= 16 * CHUNK {
            s.clear();
            words.push(s);
        }
    }
}

/// A list of ours, closed.
fn back_list(kind: u32) -> This {
    if let Some(back) = held(&BACKS).pop() {
        // SAFETY: a list of ours nobody uses.
        unsafe { (*(back as *mut List)).kind = kind };
        return back as This;
    }
    let list: This = Box::into_raw(super::boxed(kind, std::ptr::null(), false)).cast_const().cast();
    super::close(list);
    list
}

fn start() {
    let threads = std::env::var("VICTORY_THIN_THREADS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8usize).clamp(1, 32);
    for i in 0..threads {
        let worker = move || {
            crate::cores::keep_many_on_fast_cores("victory-list");
            crate::queue::no_drain_here();
            loop {
                // What was held back and is no longer, first: it is older.
                let recording = loop {
                    if let Some(r) = unparked() {
                        break r;
                    }
                    let ready = held(&READY);
                    let mut ready = ready;
                    if let Some(r) = ready.pop_front() {
                        break r;
                    }
                    if PARKED_N.load(Relaxed) > 0 {
                        // (Looked at again: slots come back and presents go
                        // without a word to this thread.)
                        drop(WORK.wait_timeout(ready, std::time::Duration::from_millis(1)).unwrap_or_else(|e| e.into_inner()));
                    } else {
                        drop(WORK.wait(ready).unwrap_or_else(|e| e.into_inner()));
                    }
                };
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| recording.run())).is_err() {
                    crate::host::fail(format_args!("a thread that translates lists panicked"));
                }
            }
        };
        if let Err(e) = std::thread::Builder::new().name(format!("victory-list-{i}")).spawn(worker) {
            tracing::warn!(error = %e, "a thread less to translate lists");
        }
    }
    tracing::info!(threads, "list calls are written down and translated by threads of ours (VICTORY_THIN=1)");
}

/// The first recording held back that is not any more ([`gate`]), taken out.
fn unparked() -> Option<Arc<Recording>> {
    if PARKED_N.load(Relaxed) == 0 {
        return None;
    }
    let mut parked = held(&PARKED);
    let at = parked.iter().position(|r| !r.held_back())?;
    let recording = parked.remove(at);
    PARKED_N.store(parked.len() as u64, Relaxed);
    Some(recording)
}

/// Something a recording was held back for may have changed (a present has
/// gone, a list was submitted or is waited for): the threads look.
pub(crate) fn moved() {
    if PARKED_N.load(Relaxed) > 0 {
        WORK.notify_all();
    }
}

/// The recordings of submitted lists, in order (one that was not begun is left
/// out).
pub(crate) fn submitted(lists: &[This]) -> Arc<[Arc<Recording>]> {
    let recordings: Arc<[Arc<Recording>]> = lists
        .iter()
        .filter(|l| !l.is_null())
        .filter_map(|&l| {
            // SAFETY: the title passes its lists, which nobody records into now.
            let front = unsafe { &mut (*l.cast_mut().cast::<List>()).thin };
            front.close();
            front.submitted = true;
            let recording = front.recording.clone()?;
            recording.submit();
            Some(recording)
        })
        .collect();
    moved();
    recordings
}

/// For the frame-rate line.
pub(crate) fn line(frames: f64) {
    if !wanted() || !on() {
        return;
    }
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Relaxed) as f64 / frames).collect();
    tracing::info!(
        "list calls translated by threads of ours per frame (VICTORY_THIN): {:.0} in {:.1} ms (all threads), {:.1} lists, {:.1} pieces; left in the middle {:.2}; empty skipped total {}",
        s[0],
        s[1] / 1000.0,
        s[2],
        CHUNKS.swap(0, Relaxed) as f64 / frames,
        s[3],
        EMPTY.load(Relaxed)
    );
    if s[4] > 0.0 || s[5] > 0.0 {
        tracing::info!(
            "bake draws translated inline per frame (VICTORY_THIN_BAKE={}): {:.1}, waited {:.2} ms catching up prior lists",
            in_order(),
            s[4],
            s[5] / 1000.0,
        );
    }
    let h: Vec<f64> = HELD_BACK.iter().map(|h| h.swap(0, Relaxed) as f64 / frames).collect();
    if h[0] > 0.0 || PARKED_N.load(Relaxed) > 0 || PENDING.load(Relaxed) > 0 {
        tracing::info!(
            "lists whose translation was held back for dynamic descriptor slots, per frame (VICTORY_THIN_GATE=0: none are): \
             {:.1}, {:.1} ms in all; held back now {}, submitted lists not translated yet {}",
            h[0],
            h[1] / 1000.0,
            PARKED_N.load(Relaxed),
            PENDING.load(Relaxed),
        );
    }
}

#[inline]
fn front<'a>(this: This) -> &'a mut Front {
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time.
    unsafe { &mut (*this.cast_mut().cast::<List>()).thin }
}

/// An argument as a word.
trait Word: Copy {
    fn word(self) -> u64;
    fn unword(w: u64) -> Self;
}
macro_rules! words {
    ($($t:ty),*) => { $(impl Word for $t {
        #[inline]
        fn word(self) -> u64 { self as u64 }
        #[inline]
        fn unword(w: u64) -> Self { w as $t }
    })* };
}
words!(u8, u32, i32, u64, This);
impl Word for f32 {
    #[inline]
    fn word(self) -> u64 {
        u64::from(self.to_bits())
    }
    #[inline]
    fn unword(w: u64) -> Self {
        f32::from_bits(w as u32)
    }
}

/// The methods whose arguments are all plain values: the one the title calls,
/// and the call made of it later.
macro_rules! plain {
    ($($op:ident $name:ident = $was:path, ($($a:ident: $t:ty),*);)*) => {
        #[allow(clippy::upper_case_acronyms, non_camel_case_types)]
        #[repr(u64)]
        enum Plain { $($op),* , END }
        $(extern "system" fn $name(this: This $(, $a: $t)*) {
            front(this).put(Plain::$op as u64, &[$(Word::word($a)),*]);
        })*
        /// Whether `op` was one of them; done on `list`.
        #[inline]
        fn run_plain(op: u64, list: This, w: &[u64]) -> bool {
            match op {
                $(n if n == Plain::$op as u64 => {
                    let mut words = w.iter();
                    $(let $a: $t = Word::unword(words.next().copied().unwrap_or(0));)*
                    let _ = words;
                    $was(list $(, $a)*);
                })*
                _ => return false,
            }
            true
        }
    };
}

plain! {
    TOPOLOGY topology = state::topology, (v: u32);
    STENCIL_REF stencil_ref = state::stencil_ref, (v: u32);
    DEPTH_BOUNDS depth_bounds = state::depth_bounds, (min: f32, max: f32);
    COMPUTE_TABLE compute_table = state::compute_table, (slot: u32, handle: u64);
    GRAPHICS_TABLE graphics_table = state::graphics_table, (slot: u32, handle: u64);
    COMPUTE_CONSTANT compute_constant = state::compute_constant, (slot: u32, value: u32, offset: u32);
    GRAPHICS_CONSTANT graphics_constant = state::graphics_constant, (slot: u32, value: u32, offset: u32);
    COMPUTE_VIEW compute_view = state::compute_view, (slot: u32, address: u64);
    GRAPHICS_VIEW graphics_view = state::graphics_view, (slot: u32, address: u64);
    SET_PIPELINE set_pipeline = super::set_pipeline, (pipeline: This);
    DRAW draw = state::draw, (vertices: u32, instances: u32, first: u32, first_instance: u32);
    DRAW_INDEXED draw_indexed = state::draw_indexed, (indices: u32, instances: u32, first: u32, base: i32, first_instance: u32);
    DISPATCH dispatch = state::dispatch, (x: u32, y: u32, z: u32);
    DISPATCH_X dispatch_x = super::dispatch_x, (x: u32, y: u32, z: u32, flags: u32);
    DISPATCH_MESH dispatch_mesh = state::dispatch_mesh, (x: u32, y: u32, z: u32);
    DISPATCH_MESH_X dispatch_mesh_x = state::dispatch_mesh_x, (x: u32, flags: u64, indirect: u64, payload: u64);
    COPY_BUFFER copy_buffer_region = super::copy_buffer_region, (dst: This, dst_offset: u64, src: This, src_offset: u64, len: u64);
    COPY_RESOURCE copy_resource = super::copy_resource, (dst: This, src: This);
    COPY_RESOURCE_X copy_resource_x = super::copy_resource_x, (dst: This, src: This, flags: u32);
    COPY_MEMORY copy_memory = super::copy_memory, (dst: u64, src: u64, len: u64, flags: u32);
    RESOLVE resolve = super::resolve, (dst: This, dst_sub: u32, src: This, src_sub: u32, format: u32);
    RESOLVE_QUERIES resolve_queries = super::resolve_queries, (heap: This, kind: u32, first: u32, count: u32, buffer: This, offset: u64);
    EXECUTE_INDIRECT execute_indirect = super::execute_indirect, (signature: This, max: u32, arguments: This, offset: u64, count: This, count_offset: u64);
    WRITE32 write32 = super::write32, (address: u64, value: u32, flush: u32, flags: u32);
    WRITE64 write64 = super::write64, (address: u64, value: u64, flush: u32, flags: u32);
    WAIT_VALUE wait_value = super::wait_value, (address: u64, comparison: u32, reference: u32, mask: u32, flags: u32);
    WAIT_VALUE64 wait_value64 = super::wait_value64, (address: u64, comparison: u32, reference: u64);
    SYNC sync = super::sync, (flags: u32, control: u32, address: u64, size: u64);
    SAMPLE_MASK sample_mask = super::sample_mask_x, (mask: u64);
}

const fn after(n: u64) -> u64 {
    Plain::END as u64 + n
}
const RESET: u64 = after(0);
const CLOSE: u64 = after(1);
const UPLOAD: u64 = after(2);
const BARRIER: u64 = after(3);
const BARRIER_GROUPS: u64 = after(4);
const VIEWPORTS: u64 = after(5);
const SCISSORS: u64 = after(6);
const BLEND_FACTOR: u64 = after(7);
const HEAPS: u64 = after(8);
const COMPUTE_CONSTANTS: u64 = after(9);
const GRAPHICS_CONSTANTS: u64 = after(10);
const INDEX_BUFFER: u64 = after(11);
const VERTEX_BUFFERS: u64 = after(12);
const TARGETS: u64 = after(13);
const CLEAR_RTV: u64 = after(14);
const CLEAR_DSV: u64 = after(15);
const COPY_TEXTURE: u64 = after(16);
/// Work of ours (`super::external`), boxed.
const EXTERNAL: u64 = after(17);

/// Writes down work of ours at this place of a title list's stream
/// ([`super::external`]); gives it back if the list is not written down.
pub(super) fn put_external(this: This, work: super::External) -> Result<(), super::External> {
    if !wanted() || !on() {
        return Err(work);
    }
    let front = front(this);
    if front.closed || front.recording.is_none() {
        return Err(work);
    }
    front.put(EXTERNAL, &[Box::into_raw(Box::new(work)) as u64]);
    Ok(())
}

/// The bytes of `count` things at `items` (none if null).
fn bytes_of<'a, T>(items: *const T, count: usize) -> &'a [u8] {
    if items.is_null() || count == 0 {
        return &[];
    }
    // SAFETY: the title passes `count` items.
    unsafe { std::slice::from_raw_parts(items.cast(), count * size_of::<T>()) }
}

/// Where the things are in a stream (null for none).
fn at<T>(w: &[u64], from: usize, count: usize) -> *const T {
    if count == 0 || from >= w.len() { std::ptr::null() } else { w[from..].as_ptr().cast() }
}

/// [`at`] where an empty array is not null.
fn at_or<T>(w: &[u64], from: usize) -> *const T {
    // SAFETY: at most one past the end.
    unsafe { w.as_ptr().add(from.min(w.len())).cast() }
}

/// A view's record as it is now (zeros for no view), so that its slot may be
/// written again: the copy stands for the handle.
fn record(handle: u64) -> [u64; RECORD] {
    let mut words = [0u64; RECORD];
    if handle != 0 {
        // SAFETY: a descriptor slot the title passes (they are larger).
        unsafe {
            std::ptr::copy_nonoverlapping(handle as *const u8, words.as_mut_ptr().cast(), size_of::<RtvRecord>())
        };
    }
    words
}
const RECORD: usize = size_of::<RtvRecord>().div_ceil(8);

extern "system" fn list_close(this: This) -> HRESULT {
    front(this).close();
    S_OK
}
extern "system" fn list_reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our lists.
    let kind = unsafe { (*this.cast::<List>()).kind };
    front(this).begin(kind, pipeline);
    S_OK
}
extern "system" fn list_reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    list_reset(this, allocator, pipeline)
}
extern "system" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    let align = usize::try_from(alignment).unwrap_or(0).max(16);
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let front = front(this);
    if front.closed || front.recording.is_none() {
        return std::ptr::null_mut();
    }
    let Some(mut block) = Upload::new(len) else {
        return std::ptr::null_mut();
    };
    let start = block.start();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let place = unsafe { start.add(start.align_offset(align)) };
    front.put(UPLOAD, &[Box::into_raw(Box::new(block)) as u64]);
    place
}
extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    if !barriers.is_null() {
        front(this).put_with(BARRIER, &[u64::from(count)], &[bytes_of(barriers, count as usize)]);
    }
    0
}
extern "system" fn barrier_groups(this: This, count: u32, _groups: *const u8) {
    front(this).put(BARRIER_GROUPS, &[u64::from(count)]);
}
extern "system" fn viewports(this: This, count: u32, items: *const D3D12_VIEWPORT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(VIEWPORTS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn scissors(this: This, count: u32, items: *const RECT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(SCISSORS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
    let given = !factor.is_null();
    front(this).put_with(BLEND_FACTOR, &[u64::from(given)], &[bytes_of(factor, usize::from(given))]);
}
extern "system" fn heaps(this: This, count: u32, items: *const This) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(HEAPS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
fn constants(this: This, op: u64, slot: u32, count: u32, values: *const u32, offset: u32) {
    let count = if values.is_null() { 0 } else { count };
    front(this).put_with(
        op,
        &[u64::from(slot) | u64::from(offset) << 32, u64::from(count)],
        &[bytes_of(values, count as usize)],
    );
}
extern "system" fn compute_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, COMPUTE_CONSTANTS, slot, count, values, offset);
}
extern "system" fn graphics_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, GRAPHICS_CONSTANTS, slot, count, values, offset);
}
extern "system" fn index_buffer(this: This, view: *const IndexView) {
    let given = !view.is_null();
    front(this).put_with(INDEX_BUFFER, &[u64::from(given)], &[bytes_of(view, usize::from(given))]);
}
extern "system" fn vertex_buffers(this: This, start: u32, count: u32, views: *const VertexView) {
    let given = !views.is_null();
    front(this).put_with(
        VERTEX_BUFFERS,
        &[u64::from(start) | u64::from(count) << 32, u64::from(given)],
        &[bytes_of(views, count as usize)],
    );
}
extern "system" fn targets(this: This, count: u32, handles: *const u64, one_range: i32, depth: *const u64) {
    let count = if handles.is_null() { 0 } else { (count as usize).min(8) };
    // SAFETY: the title passes a handle or null.
    let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
    let mut records = [0u64; RECORD * 9];
    let mut present = 0u64;
    for i in 0..count {
        // SAFETY: the title passes `count` handles, or the first of a range
        // of views of 128 bytes.
        let handle = unsafe { if one_range != 0 { *handles + 128 * i as u64 } else { *handles.add(i) } };
        present |= u64::from(handle != 0) << i;
        records[i * RECORD..(i + 1) * RECORD].copy_from_slice(&record(handle));
    }
    records[count * RECORD..(count + 1) * RECORD].copy_from_slice(&record(depth));
    let records = &records[..(count + 1) * RECORD];
    front(this).put_with(
        TARGETS,
        &[count as u64, present, u64::from(depth != 0)],
        &[bytes_of(records.as_ptr(), records.len())],
    );
}
extern "system" fn clear_rtv(this: This, handle: u64, color: *const [f32; 4], count: u32, rects: *const Rect) {
    if handle == 0 || color.is_null() {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_RTV,
        &[u64::from(count)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(color, 1), bytes_of(rects, count as usize)],
    );
}
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    if handle == 0 {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_DSV,
        &[u64::from(count), u64::from(flags) | u64::from(stencil) << 32, Word::word(depth)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(rects, count as usize)],
    );
}
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    if dst.is_null() || src.is_null() {
        return;
    }
    let boxed = !source_box.is_null();
    front(this).put_with(
        COPY_TEXTURE,
        &[u64::from(x) | u64::from(y) << 32, u64::from(z) | u64::from(boxed) << 32],
        &[bytes_of(dst, 1), bytes_of(src, 1), bytes_of(source_box, usize::from(boxed))],
    );
}
#[allow(clippy::too_many_arguments)] // the method's own arguments
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

/// Pure state/binding opcodes that execute no GPU work, so an adjacent full
/// wait before and after them need only run once (`super::wait_share`).
fn binds_only(op: u64) -> bool {
    [
        Plain::TOPOLOGY as u64,
        Plain::STENCIL_REF as u64,
        Plain::DEPTH_BOUNDS as u64,
        Plain::COMPUTE_TABLE as u64,
        Plain::GRAPHICS_TABLE as u64,
        Plain::COMPUTE_CONSTANT as u64,
        Plain::GRAPHICS_CONSTANT as u64,
        Plain::COMPUTE_VIEW as u64,
        Plain::GRAPHICS_VIEW as u64,
        Plain::SET_PIPELINE as u64,
        VIEWPORTS,
        SCISSORS,
        BLEND_FACTOR,
        HEAPS,
        COMPUTE_CONSTANTS,
        GRAPHICS_CONSTANTS,
        INDEX_BUFFER,
        VERTEX_BUFFERS,
    ]
    .contains(&op)
}

/// Opcodes that record full pipeline waits (with no other GPU work).
fn waits(op: u64) -> bool {
    op == BARRIER || op == BARRIER_GROUPS || op == Plain::SYNC as u64
}

/// Clears `super::QUIET` when leaving `translate`, even across unwinds.
struct Quiet;

impl Drop for Quiet {
    fn drop(&mut self) {
        super::QUIET.set(None);
    }
}

/// Makes the calls of a stream on `list`: how many, and whether the last one
/// closed it. Once `left` says so only what must not be lost is done.
fn translate(list: This, stream: &[u64], left: impl Fn() -> bool) -> (u64, bool) {
    let (mut i, mut calls, mut closed) = (0, 0, false);
    let mut skip = left();
    let share = super::wait_share();
    let _quiet = share.then(|| {
        super::QUIET.set(Some(0));
        Quiet
    });
    super::StateHold::scope(list, || {
        while i < stream.len() {
            let (op, len) = (stream[i] & 0xffff, (stream[i] >> 16) as usize);
            let w = &stream[i + 1..i + 1 + len];
            i += 1 + len;
            calls += 1;
            if calls % 64 == 0 {
                skip = left();
            }
            if op == UPLOAD {
                // SAFETY: made by `allocate_upload`, named once.
                let block = *unsafe { Box::from_raw(w[0] as *mut Upload) };
                // SAFETY: a list of ours.
                let uploads = unsafe { &(*list.cast::<List>()).uploads };
                held(uploads).push(block);
                continue;
            }
            if op == EXTERNAL {
                // SAFETY: made by `put_external`, named once.
                let work = *unsafe { Box::from_raw(w[0] as *mut super::External) };
                if share {
                    super::QUIET.set(Some(0));
                }
                // (A recording let go of drops it unrun.)
                if !skip {
                    super::run_external(list, work);
                }
                continue;
            }
            if skip && op != CLOSE && op != RESET {
                continue;
            }
            if share && !binds_only(op) && !waits(op) {
                super::QUIET.set(Some(0));
            }
            if run_plain(op, list, w) {
                continue;
            }
            let n = w.first().map_or(0, |&n| n as usize);
            match op {
                RESET => {
                    // (Only whether there is an allocator is looked at.)
                    let allocator: This = std::ptr::NonNull::<u64>::dangling().as_ptr().cast_const().cast();
                    super::reset(list, allocator, w[0] as This);
                }
                CLOSE => {
                    super::close(list);
                    closed = true;
                }
                BARRIER => {
                    super::barrier(list, n as u32, at_or(w, 1));
                }
                BARRIER_GROUPS => super::barrier_groups(list, n as u32, std::ptr::null()),
                VIEWPORTS => state::viewports(list, n as u32, at(w, 1, n)),
                SCISSORS => state::scissors(list, n as u32, at(w, 1, n)),
                BLEND_FACTOR => state::blend_factor(list, at(w, 1, n)),
                HEAPS => state::heaps(list, n as u32, at(w, 1, n)),
                COMPUTE_CONSTANTS => {
                    state::compute_constants(list, w[0] as u32, w[1] as u32, at(w, 2, w[1] as usize), (w[0] >> 32) as u32)
                }
                GRAPHICS_CONSTANTS => {
                    state::graphics_constants(list, w[0] as u32, w[1] as u32, at(w, 2, w[1] as usize), (w[0] >> 32) as u32)
                }
                INDEX_BUFFER => state::index_buffer(list, at(w, 1, n)),
                VERTEX_BUFFERS => {
                    let views = if w[1] != 0 { at_or(w, 2) } else { std::ptr::null() };
                    state::vertex_buffers(list, w[0] as u32, (w[0] >> 32) as u32, views);
                }
                TARGETS => {
                    let mut handles = [0u64; 8];
                    let place = |k: usize| w[3 + k * RECORD..].as_ptr() as u64;
                    for (k, h) in handles.iter_mut().enumerate().take(n) {
                        if w[1] >> k & 1 != 0 {
                            *h = place(k);
                        }
                    }
                    let depth = if w[2] != 0 { place(n) } else { 0 };
                    state::targets(list, n as u32, handles.as_ptr(), 0, &depth);
                }
                CLEAR_RTV => {
                    super::clear_rtv(
                        list,
                        w[1..].as_ptr() as u64,
                        at_or(w, 1 + RECORD),
                        n as u32,
                        at(w, 1 + RECORD + 2, n),
                    );
                }
                CLEAR_DSV => {
                    super::clear_dsv(
                        list,
                        w[3..].as_ptr() as u64,
                        w[1] as u32,
                        Word::unword(w[2]),
                        (w[1] >> 32) as u8,
                        n as u32,
                        at(w, 3 + RECORD, n),
                    );
                }
                COPY_TEXTURE => {
                    let step = size_of::<CopyLocation>().div_ceil(8);
                    let boxed = (w[1] >> 32) as usize;
                    super::copy_texture_region(
                        list,
                        at_or(w, 2),
                        w[0] as u32,
                        (w[0] >> 32) as u32,
                        w[1] as u32,
                        at_or(w, 2 + step),
                        at(w, 2 + 2 * step, boxed),
                    );
                }
                _ => {}
            }
        }
        (calls, closed)
    })
}

/// The table of a list whose calls are written down: that of the others with
/// the methods that record replaced (slots as in [`super::METHODS`]).
pub(super) const fn table(newer: bool) -> [*const (); 160] {
    let mut f = super::list_table(newer);
    let mut i = 0;
    while i < MINE.len() {
        let (slot, method) = MINE[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    if newer {
        // (`OMSetSampleMaskX`: in order with the draws it is for.)
        f[142] = sample_mask as *const ();
        f[146] = barrier_groups as *const ();
        f[148] = allocate_upload as *const ();
    }
    f
}

extern "system" fn set_pipeline_thin(this: This, pipeline: This) {
    let f = front(this);
    f.maybe_sizes = maybe_size_query(pipeline);
    f.bound(bakes(pipeline));
    f.put(Plain::SET_PIPELINE as u64, &[pipeline as u64]);
}

const MINE: [(usize, *const ()); 50] = [
    (9, list_close as *const ()),
    (10, list_reset as *const ()),
    (12, draw as *const ()),
    (13, draw_indexed as *const ()),
    (14, dispatch as *const ()),
    (15, copy_buffer_region as *const ()),
    (16, copy_texture_region as *const ()),
    (17, copy_resource as *const ()),
    (19, resolve as *const ()),
    (20, topology as *const ()),
    (21, viewports as *const ()),
    (22, scissors as *const ()),
    (23, blend_factor as *const ()),
    (24, stencil_ref as *const ()),
    (25, set_pipeline_thin as *const ()),
    (26, barrier as *const ()),
    (30, resolve_queries as *const ()),
    (32, heaps as *const ()),
    (35, compute_table as *const ()),
    (36, graphics_table as *const ()),
    (37, compute_constant as *const ()),
    (38, graphics_constant as *const ()),
    (39, compute_constants as *const ()),
    (40, graphics_constants as *const ()),
    (41, compute_view as *const ()),
    (42, graphics_view as *const ()),
    (43, compute_view as *const ()),
    (44, graphics_view as *const ()),
    (45, compute_view as *const ()),
    (46, graphics_view as *const ()),
    (47, index_buffer as *const ()),
    (48, vertex_buffers as *const ()),
    (50, targets as *const ()),
    (51, clear_dsv as *const ()),
    (52, clear_rtv as *const ()),
    (59, execute_indirect as *const ()),
    (60, copy_memory as *const ()),
    (68, depth_bounds as *const ()),
    (69, write32 as *const ()),
    (70, write64 as *const ()),
    (71, wait_value as *const ()),
    (72, wait_value64 as *const ()),
    (78, dispatch_x as *const ()),
    (83, copy_texture_region_x as *const ()),
    (84, copy_resource_x as *const ()),
    (98, dispatch_mesh_x as *const ()),
    (127, dispatch_mesh as *const ()),
    (129, sync as *const ()),
    (130, sync as *const ()),
    (137, list_reset_x as *const ()),
];

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) const BAKE: This = 0xBA4Eu64 as This;
    pub(super) const SIZE_QUERY: This = 0x512Eu64 as This;
    static PARKED_TEST: Mutex<()> = Mutex::new(());

    /// Every method of the tables that records is written down too: what is
    /// left in both tables alike records nothing.
    #[test]
    fn every_recording_method_is_written_down() {
        const NOTHING: [usize; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 28, 29, 33, 34, 73, 99, 124];
        let mine: Vec<usize> = MINE.iter().map(|m| m.0).collect();
        for (slot, _) in METHODS.iter().chain(MORE_METHODS.iter()) {
            assert!(mine.contains(slot) != NOTHING.contains(slot), "slot {slot}");
        }
        for &slot in &mine {
            assert!(
                METHODS.iter().chain(MORE_METHODS.iter()).any(|m| m.0 == slot),
                "slot {slot} is written down and not there"
            );
        }
    }

    /// Who is held back for the dynamic descriptor slots, and who never is.
    #[test]
    fn the_gate_holds_back_all_but_the_lists_sent_next() {
        let all = 262_144;
        // The lists sent next: never, whatever is free.
        assert!(!gated(true, 0, all, true));
        // No heap has given a slot yet: nobody.
        assert!(!gated(false, u32::MAX, 0, true));
        // The others: under a quarter free, always.
        assert!(gated(false, all / 4 - 1, all, false));
        assert!(!gated(false, all / 4, all, false));
        // While submitted lists are still translated: under five eighths.
        assert!(gated(false, all / 8 * 5 - 1, all, true));
        assert!(!gated(false, all / 8 * 5, all, true));
        // A frame of 140,000 slots fits in what is left to the first lists.
        assert!(all / 8 * 5 >= 140_000);
    }

    /// A recording held back is put aside once, stays scheduled, and is
    /// taken up again by [`unparked`] when it is waited for.
    #[test]
    fn a_recording_put_aside_is_taken_up_again() {
        let _parked_test = held(&PARKED_TEST);
        let r = Arc::new(Recording::new(0));
        held(&r.inner).scheduled = true;
        r.park();
        assert!(r.parked.load(Relaxed) != 0);
        // Whatever the slots say, one that is waited for is not held back.
        r.wanted.store(true, Release);
        assert!(!r.held_back());
        let mut mine = 0;
        while let Some(taken) = unparked() {
            mine += usize::from(Arc::ptr_eq(&taken, &r));
        }
        assert_eq!(mine, 1);
        assert!(held(&r.inner).scheduled);
    }

    /// Arguments come out of a stream as they went in.
    #[test]
    fn a_stream_gives_back_what_was_written() {
        let mut f = Front::default();
        f.recording = Some(Arc::new(Recording::new(0)));
        f.put(Plain::DRAW_INDEXED as u64, &[3, 1, 0, Word::word(-7i32), 5]);
        let viewport = [1.0f32, 2.0, 3.0, 4.0, 0.0, 1.0];
        f.put_with(VIEWPORTS, &[1], &[bytes_of(viewport.as_ptr(), 6)]);
        f.put_with(COMPUTE_CONSTANTS, &[4 | 2 << 32, 3], &[bytes_of([7u32, 8, 9].as_ptr(), 3)]);
        let s = std::mem::take(&mut f.words);
        assert_eq!((s[0] & 0xffff, s[0] >> 16), (Plain::DRAW_INDEXED as u64, 5));
        assert_eq!(<i32 as Word>::unword(s[4]), -7);
        let w = &s[6..];
        assert_eq!((w[0] & 0xffff, w[0] >> 16, w[1]), (VIEWPORTS, 4, 1));
        // SAFETY: what was written just now.
        assert_eq!(unsafe { *at::<[f32; 6]>(&w[1..], 1, 1) }, viewport);
        let w = &w[5..];
        assert_eq!((w[0] & 0xffff, w[0] >> 16), (COMPUTE_CONSTANTS, 4));
        // SAFETY: as above.
        assert_eq!(unsafe { *at::<[u32; 3]>(&w[1..], 2, 3) }, [7, 8, 9]);
        assert!(at::<u32>(&w[1..], 2, 0).is_null());
    }

    /// Work of ours written down in a stream is taken out of it once: run
    /// on the list the stream is translated on, or dropped unrun when the
    /// recording was let go of (or there is no host list).
    #[test]
    fn external_work_is_taken_out_once() {
        use std::sync::atomic::AtomicUsize;
        struct Counted(Arc<AtomicUsize>);
        impl Drop for Counted {
            fn drop(&mut self) {
                self.0.fetch_add(1, Relaxed);
            }
        }
        let dropped = Arc::new(AtomicUsize::new(0));
        let ran = Arc::new(AtomicUsize::new(0));
        let make = || -> super::super::External {
            let guard = Counted(dropped.clone());
            let ran = ran.clone();
            Box::new(move |_| {
                let _kept = &guard;
                ran.fetch_add(1, Relaxed);
                true
            })
        };
        let mut f = Front::default();
        f.recording = Some(Arc::new(Recording::new(0)));
        f.put(EXTERNAL, &[Box::into_raw(Box::new(make())) as u64]);
        f.put(Plain::TOPOLOGY as u64, &[4]);
        f.put(EXTERNAL, &[Box::into_raw(Box::new(make())) as u64]);
        let s = std::mem::take(&mut f.words);
        let (calls, closed) = translate(std::ptr::null(), &s, || true);
        assert_eq!((calls, closed), (3, false));
        assert_eq!((ran.load(Relaxed), dropped.load(Relaxed)), (0, 2));
        // Not let go of, but without a host list behind it: dropped unrun.
        f.put(EXTERNAL, &[Box::into_raw(Box::new(make())) as u64]);
        let s = std::mem::take(&mut f.words);
        assert_eq!(translate(std::ptr::null(), &s, || false), (1, false));
        assert_eq!((ran.load(Relaxed), dropped.load(Relaxed)), (0, 3));
        f.recording = None;
    }

    /// A view's record is the one at the call, also if its slot is written
    /// again right after.
    #[test]
    fn a_target_is_the_one_at_the_call() {
        let mut slot = [0x5256_5476u64, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let kept = record(slot.as_ptr() as u64);
        slot[1] = 99;
        assert_eq!(slot[1], 99);
        assert_eq!(kept[1], 2);
        assert_eq!(record(0), [0; RECORD]);
    }

    #[test]
    fn empty_recording_detection_matches_only_reset_then_close() {
        let reset = RESET | (1 << 16);
        assert!(is_empty_recording(&[reset, 0, CLOSE]));
        assert!(is_empty_recording(&[reset, 0x1234, CLOSE]));
        assert!(!is_empty_recording(&[reset, 0, CLOSE, 0]));
        assert!(!is_empty_recording(&[reset, 0]));
        assert!(!is_empty_recording(&[RESET, 0, CLOSE]));
        assert!(!is_empty_recording(&[reset, 0, Plain::TOPOLOGY as u64]));
    }

    #[test]
    fn empty_recording_run_skips_host_list_and_completes_cleanly() {
        let r = Arc::new(Recording::new(0));
        r.wanted.store(true, Release);
        {
            let mut inner = held(&r.inner);
            inner.chunks.push_back(vec![RESET | (1 << 16), 0, CLOSE]);
            inner.scheduled = true;
        }
        let pending_before = PENDING.load(Relaxed);
        let empty_before = EMPTY.load(Relaxed);
        r.submit();
        assert_eq!(PENDING.load(Relaxed), pending_before + 1);
        r.run();
        assert!(r.done());
        assert!(r.back().is_null());
        assert_eq!(PENDING.load(Relaxed), pending_before);
        assert!(EMPTY.load(Relaxed) > empty_before);
        let inner = held(&r.inner);
        assert!(inner.closed);
        assert!(!inner.scheduled);
        assert!(!inner.pending);
    }

    #[test]
    fn bindings_record_no_work() {
        let work = [
            Plain::DRAW as u64,
            Plain::DRAW_INDEXED as u64,
            Plain::DISPATCH as u64,
            Plain::DISPATCH_X as u64,
            Plain::DISPATCH_MESH as u64,
            Plain::DISPATCH_MESH_X as u64,
            Plain::COPY_BUFFER as u64,
            Plain::COPY_RESOURCE as u64,
            Plain::COPY_RESOURCE_X as u64,
            Plain::COPY_MEMORY as u64,
            Plain::RESOLVE as u64,
            Plain::RESOLVE_QUERIES as u64,
            Plain::EXECUTE_INDIRECT as u64,
            Plain::WRITE32 as u64,
            Plain::WRITE64 as u64,
            Plain::WAIT_VALUE as u64,
            Plain::WAIT_VALUE64 as u64,
            Plain::SAMPLE_MASK as u64,
            RESET,
            CLOSE,
            UPLOAD,
            TARGETS,
            CLEAR_RTV,
            CLEAR_DSV,
            COPY_TEXTURE,
        ];
        for op in work {
            assert!(!binds_only(op) && !waits(op), "op {op}");
        }
        for op in [BARRIER, BARRIER_GROUPS, Plain::SYNC as u64] {
            assert!(waits(op) && !binds_only(op), "op {op}");
        }
        let named = (0..=COPY_TEXTURE)
            .filter(|&op| binds_only(op) || waits(op) || work.contains(&op))
            .count();
        assert_eq!(named as u64, COPY_TEXTURE + 1, "uncategorized opcode");
    }

    #[test]
    fn bake_pipeline_drains_prior_recordings_and_translates_inline() {
        use std::sync::atomic::AtomicUsize;

        let mut prior = Front::default();
        let prior_rec = Arc::new(Recording::new(0));
        held(&LIVE).push(Arc::downgrade(&prior_rec));
        prior.recording = Some(prior_rec.clone());
        let prior_done = Arc::new(AtomicUsize::new(0));
        let prior_flag = prior_done.clone();
        let job: super::super::External = Box::new(move |_| {
            prior_flag.fetch_add(1, Release);
            true
        });
        prior.put(EXTERNAL, &[Box::into_raw(Box::new(job)) as u64]);
        prior.hand_over();

        let mut bake = Front::default();
        let bake_rec = Arc::new(Recording::new(0));
        bake.recording = Some(bake_rec.clone());

        std::thread::scope(|s| {
            let drained = Arc::new(AtomicBool::new(false));
            let drained_bg = drained.clone();
            let prior_bg = prior_rec.clone();
            s.spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(20));
                assert!(
                    !drained_bg.load(Acquire),
                    "bound(true) must wait until prior recording finishes handed chunks"
                );
                // Remove from READY and complete the chunk.
                held(&READY).retain(|r| !Arc::ptr_eq(r, &prior_bg));
                let chunk = {
                    let mut inner = held(&prior_bg.inner);
                    inner.chunks.pop_front().unwrap()
                };
                let (calls, _) = translate(std::ptr::null(), &chunk, || false);
                assert_eq!(calls, 1); // EXTERNAL (no host list -> dropped cleanly)
                {
                    let mut inner = held(&prior_bg.inner);
                    inner.scheduled = false;
                    inner.translated += 1;
                    prior_bg.moved.notify_all();
                }
            });

            // Wait for any already-handed chunks of `prior`, then switch to inline mode.
            bake.bound(bakes(BAKE));
            drained.store(true, Release);
            assert!(bake.here, "binding BAKE pipeline must enable inline translation");
            let prior_inner = held(&prior_rec.inner);
            assert_eq!(prior_inner.translated, prior_inner.handed);
            drop(prior_inner);

            // Empty back list case: ensure inline `put` translates synchronously (`words` emptied immediately).
            struct InlineDrop(Arc<AtomicUsize>);
            impl Drop for InlineDrop {
                fn drop(&mut self) {
                    self.0.fetch_add(1, Release);
                }
            }
            let inline_dropped = Arc::new(AtomicUsize::new(0));
            let drop_guard = InlineDrop(inline_dropped.clone());
            let inline_job: super::super::External = Box::new(move |_| {
                let _ = &drop_guard;
                true
            });
            let stats_before = STATS[0].load(Relaxed);
            bake.put(EXTERNAL, &[Box::into_raw(Box::new(inline_job)) as u64]);
            assert!(bake.words.is_empty(), "inline mode must translate immediately on put()");
            assert!(STATS[0].load(Relaxed) > stats_before);
            assert_eq!(inline_dropped.load(Acquire), 1, "inline EXTERNAL must translate/drop synchronously");

            bake.bound(bakes(std::ptr::null()));
            assert!(!bake.here, "binding non-bake pipeline must resume chunked translation");
            let mut inner = held(&bake_rec.inner);
            inner.closed = true;
            bake_rec.done.store(true, Release);
        });
        prior_rec.abandoned.store(true, Release);
        bake.recording = None;
        prior.recording = None;
        let _ = prior_done;
    }

    #[test]
    fn caught_up_unparks_held_back_recording() {
        let _parked_test = held(&PARKED_TEST);
        let r = Arc::new(Recording::new(0));
        {
            let mut inner = held(&r.inner);
            inner.scheduled = true;
            inner.handed = 1;
        }
        r.park();
        assert!(!r.wanted.load(Acquire));

        let r_wait = r.clone();
        std::thread::scope(|s| {
            let done = Arc::new(AtomicBool::new(false));
            let done_bg = done.clone();
            s.spawn(move || {
                r_wait.caught_up();
                done_bg.store(true, Release);
            });
            while !r.wanted.load(Acquire) {
                std::thread::yield_now();
            }
            let mut found = false;
            while let Some(taken) = unparked() {
                if Arc::ptr_eq(&taken, &r) {
                    found = true;
                    break;
                }
            }
            assert!(found, "caught_up must unpark held-back recording via wanted=true");
            {
                let mut inner = held(&r.inner);
                inner.translated = 1;
                inner.scheduled = false;
                r.moved.notify_all();
            }
            while !done.load(Acquire) {
                std::thread::yield_now();
            }
        });
    }

    #[test]
    fn abandoned_upload_ops_reclaim_arena_slots() {
        let _turn = crate::window::test_turn();
        let mut block = Upload::new(64 << 10).expect("upload block");
        let addr = block.start() as usize;
        let words = [UPLOAD | (1u64 << 16), Box::into_raw(Box::new(block)) as u64];
        drop_untranslated_uploads(&words);
        let mut reused = Upload::new(64 << 10).expect("reused upload block");
        assert_eq!(
            reused.start() as usize,
            addr,
            "dropped untranslated UPLOAD op should return its slot to upload::ARENAS"
        );
    }

    #[test]
    fn recording_has_sizes_tracks_only_size_query_dispatches() {
        let mut plain = Front::default();
        plain.begin(0, std::ptr::null());
        plain.put(Plain::DISPATCH as u64, &[1, 1, 1]);
        assert!(!plain.recording.as_ref().unwrap().has_sizes());

        let mut query = Front::default();
        query.begin(0, SIZE_QUERY);
        query.put(Plain::TOPOLOGY as u64, &[4]);
        assert!(!query.recording.as_ref().unwrap().has_sizes());
        query.put(Plain::DISPATCH as u64, &[1, 1, 1]);
        assert!(query.recording.as_ref().unwrap().has_sizes());

        // Switching away before dispatch leaves a clean recording unmarked.
        let mut switched = Front::default();
        switched.begin(0, SIZE_QUERY);
        switched.maybe_sizes = maybe_size_query(std::ptr::null());
        switched.put(Plain::DISPATCH as u64, &[1, 1, 1]);
        assert!(!switched.recording.as_ref().unwrap().has_sizes());
    }

    #[test]
    fn return_back_is_idempotent_and_reclaim_back_handles_refs_zero() {
        let r = Recording::new(0);
        let dummy = Box::into_raw(super::super::boxed(0, std::ptr::null(), true)) as usize;
        {
            let mut inner = held(&r.inner);
            inner.back = dummy;
            inner.closed = false;
        }
        // Open recording must not return its backing list yet.
        r.return_back();
        assert_eq!(held(&r.inner).back, dummy);

        // Once closed, `return_back` detaches the backing pointer once and is idempotent.
        held(&r.inner).closed = true;
        r.return_back();
        assert_eq!(held(&r.inner).back, 0);
        r.return_back();
        // Pull our synthetic `dummy` back out of `BACKS` and exercise direct
        // `reclaim_back` on a `refs == 0` backing `Box<List>`.
        let popped = {
            let mut backs = held(&BACKS);
            let pos = backs.iter().position(|&p| p == dummy).expect("dummy pushed to BACKS");
            backs.remove(pos)
        };
        // SAFETY: `popped` is our uniquely owned synthetic `Box::into_raw` list.
        unsafe { reclaim_back(popped) };
    }

    #[test]
    fn translate_runs_reset_and_commands_under_state_hold() {
        let raw = Box::into_raw(super::super::boxed(0, std::ptr::null(), false));
        let back: This = raw.cast_const().cast();
        super::close(back);
        let stream = [
            RESET | (1 << 16),
            0,
            (Plain::TOPOLOGY as u64) | (1 << 16),
            4,
            CLOSE,
        ];
        let (calls, closed) = translate(back, &stream, || false);
        assert_eq!((calls, closed), (3, true));
        // SAFETY: `raw` is exclusively owned here after `translate` finishes.
        assert!(unsafe { &(*raw).state }.try_lock().is_ok());
        assert_eq!(super::HELD_STATE.get(), (0, std::ptr::null_mut()));
        // SAFETY: `raw` was allocated via `Box::into_raw` above.
        unsafe { reclaim_back(raw as usize) };
    }
}
