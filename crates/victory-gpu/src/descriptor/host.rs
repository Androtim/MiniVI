//! Host descriptor heaps behind the title's shader-visible heaps (decision
//! 0007, step 3). Translated shaders index the heaps directly at the
//! title's descriptor positions, so each host heap keeps the title heap's
//! order: slot `i` is made from what the title wrote at slot `i`, when it
//! writes it (view creation and descriptor copies) and again when a draw
//! reads it through a table and finds the slot changed.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{VIEW_TAG, View, view_at};
use crate::host::host;

/// Bound dynamic raw views to their host buffer. Set VICTORY_RAW_VIEW_CLAMP=0
/// to use the requested range without querying the host width. From
/// fxceless/victory-fork pull request 1266 by lichenlang89 (dd5e8c9e), as
/// carried in CuteBooty/victory-8gb.
fn raw_view_clamp() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RAW_VIEW_CLAMP").is_none_or(|v| v != "0"))
}

/// A set of a heap's slots, a bit for each: no lock (a pass that went through
/// a set of 70,000 under its lock kept everyone who writes slots waiting for
/// 5 ms of a frame, timeline thin-6).
struct Slots(Vec<std::sync::atomic::AtomicU64>);

impl Slots {
    fn new(count: usize) -> Self {
        let mut bits = Vec::new();
        bits.resize_with(count.div_ceil(64), Default::default);
        Slots(bits)
    }

    fn put(&self, slot: u32) {
        if let Some(bits) = self.0.get(slot as usize / 64) {
            bits.fetch_or(1 << (slot % 64), std::sync::atomic::Ordering::AcqRel);
        }
    }

    #[inline]
    fn has(&self, slot: u32) -> bool {
        let bit = 1 << (slot % 64);
        self.0
            .get(slot as usize / 64)
            .is_some_and(|bits| bits.load(std::sync::atomic::Ordering::Acquire) & bit != 0)
    }

    /// Whether it was there.
    fn remove(&self, slot: u32) -> bool {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let bit = 1 << (slot % 64);
        self.0.get(slot as usize / 64).is_some_and(|bits| {
            bits.load(Acquire) & bit != 0 && bits.fetch_and(!bit, AcqRel) & bit != 0
        })
    }

    fn of(n: usize, mut bits: u64, out: &mut Vec<u32>, which: &impl Fn(u32) -> bool) {
        while bits != 0 {
            let slot = n as u32 * 64 + bits.trailing_zeros();
            bits &= bits - 1;
            if which(slot) {
                out.push(slot);
            }
        }
    }

    /// Those that `which` says, in order.
    fn all(&self, which: impl Fn(u32) -> bool) -> Vec<u32> {
        let mut out = Vec::new();
        for (n, bits) in self.0.iter().enumerate() {
            Self::of(n, bits.load(std::sync::atomic::Ordering::Acquire), &mut out, &which);
        }
        out
    }

    /// All of them, and none is left.
    fn take(&self) -> Vec<u32> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let mut out = Vec::new();
        for (n, bits) in self.0.iter().enumerate() {
            if bits.load(Acquire) != 0 {
                Self::of(n, bits.swap(0, AcqRel), &mut out, &|_| true);
            }
        }
        out
    }
}

/// The record each slot of a heap was last made from, and a lock for every
/// few hundredth of the slots: whoever makes a slot holds its lock, and no
/// other.
///
/// One lock for the heap was what everything of a frame waited for once the
/// lists were translated by threads of ours: half of what those did, two
/// thirds of the heaps' records and half of the pass over the buffer views
/// (profile thin-2).
struct Made {
    keys: Vec<std::sync::atomic::AtomicU64>,
    locks: [Mutex<()>; Self::LOCKS],
}

impl Made {
    const LOCKS: usize = 512;

    fn new(count: usize) -> Self {
        let mut keys = Vec::new();
        keys.resize_with(count, Default::default);
        Made { keys, locks: [const { Mutex::new(()) }; Self::LOCKS] }
    }

    /// The lock slot `index` is made under. Neighbours have different ones.
    fn lock(&self, index: u32) -> std::sync::MutexGuard<'_, ()> {
        self.locks[index as usize % Self::LOCKS].lock().unwrap_or_else(|e| e.into_inner())
    }

    fn get(&self, index: u32) -> Option<u64> {
        Some(self.keys.get(index as usize)?.load(std::sync::atomic::Ordering::Acquire))
    }

    /// Under the slot's lock.
    fn set(&self, index: u32, key: u64) {
        if let Some(k) = self.keys.get(index as usize) {
            k.store(key, std::sync::atomic::Ordering::Release);
        }
    }
}

static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Bitset allocator over a view heap's `capacity` dynamic descriptor slots.
/// Unused tail bits past `capacity` in the final word are initialized to `1`
/// so word-level scans never cross the heap boundary.
pub(crate) struct DynamicPool {
    cursor: u32,
    capacity: u32,
    taken: Vec<u64>,
}

impl DynamicPool {
    fn new(capacity: u32) -> Self {
        let cap = capacity as usize;
        let words = cap.div_ceil(64);
        let mut taken = vec![0u64; words];
        let rem = cap & 63;
        if rem != 0
            && let Some(last) = taken.last_mut()
        {
            *last = !0u64 << rem;
        }
        Self { cursor: 0, capacity, taken }
    }

    #[cfg(feature = "diagnostics")]
    fn is_taken(&self, index: usize) -> Option<bool> {
        (index < self.capacity as usize).then(|| (self.taken[index / 64] >> (index & 63)) & 1 != 0)
    }

    fn find_run_in_range(&self, start: usize, end: usize, n: usize) -> Option<usize> {
        let end = end.min(self.capacity as usize);
        if n == 0 || end.saturating_sub(start) < n {
            return None;
        }
        let first_word = start / 64;
        let last_word = (end - 1) / 64;
        let mut run = 0usize;
        for w in first_word..=last_word {
            let mut word = self.taken[w];
            if w == first_word {
                let sb = start & 63;
                if sb != 0 {
                    word |= (1u64 << sb) - 1;
                }
            }
            if w == last_word {
                let eb = end & 63;
                if eb != 0 {
                    word |= !0u64 << eb;
                }
            }
            if word == 0 {
                let run_start = w * 64 - run;
                run += 64;
                if run >= n {
                    return Some(run_start);
                }
            } else if word == u64::MAX {
                run = 0;
            } else {
                let tz = word.trailing_zeros() as usize;
                if run + tz >= n {
                    return Some(w * 64 - run);
                }
                if n <= 64 {
                    let mut free = (!word) & !((1u64 << tz) - 1);
                    while free != 0 {
                        let bit = free.trailing_zeros() as usize;
                        let len = (!(free >> bit)).trailing_zeros() as usize;
                        if len >= n {
                            return Some(w * 64 + bit);
                        }
                        let next_bit = bit + len;
                        if next_bit >= 64 {
                            break;
                        }
                        free &= !0u64 << next_bit;
                    }
                }
                run = word.leading_zeros() as usize;
            }
        }
        None
    }

    fn mark_taken(&mut self, first: usize, n: usize) {
        let end = first.saturating_add(n).min(self.capacity as usize);
        if first >= end {
            return;
        }
        let first_word = first / 64;
        let last_word = (end - 1) / 64;
        for w in first_word..=last_word {
            let lo = if w == first_word { first & 63 } else { 0 };
            let hi = if w == last_word && (end & 63) != 0 { end & 63 } else { 64 };
            let mask = ((!0u64) << lo) & ((!0u64) >> (64 - hi));
            self.taken[w] |= mask;
        }
    }

    fn clear_taken(&mut self, first: usize, n: usize) -> u32 {
        let end = first.saturating_add(n).min(self.capacity as usize);
        if first >= end {
            return 0;
        }
        let first_word = first / 64;
        let last_word = (end - 1) / 64;
        let mut given = 0u32;
        for w in first_word..=last_word {
            let lo = if w == first_word { first & 63 } else { 0 };
            let hi = if w == last_word && (end & 63) != 0 { end & 63 } else { 64 };
            let mask = ((!0u64) << lo) & ((!0u64) >> (64 - hi));
            given += (self.taken[w] & mask).count_ones();
            self.taken[w] &= !mask;
        }
        given
    }

    fn alloc(&mut self, n: usize) -> Option<usize> {
        let cap = self.capacity as usize;
        if n == 0 || n > cap {
            return None;
        }
        let cursor = self.cursor as usize;
        let second_end = cursor.saturating_add(n.saturating_sub(1)).min(cap);
        let first = self
            .find_run_in_range(cursor, cap, n)
            .or_else(|| self.find_run_in_range(0, second_end, n))?;
        self.mark_taken(first, n);
        self.cursor = ((first + n) % cap) as u32;
        Some(first)
    }
}

pub(crate) struct HostHeap {
    /// Identity of this host heap instance, checked by [`release`] so a stale
    /// list resetting after a title heap was replaced at the same address does
    /// not free slots belonging to the new heap.
    id: u64,
    pub(crate) buffer_sweep: Mutex<crate::draw::BufferSweep>,
    pub(crate) buffer_frame: std::sync::atomic::AtomicU64,
    pub(crate) heap: ID3D12DescriptorHeap,
    cpu: usize,
    step: u32,
    /// Slots mirroring the title's; view heaps have `dynamic` more.
    count: u32,
    /// Dynamic slots past `count`: [`DYNAMIC`] in view heaps, none in
    /// sampler heaps. (Upstream falls back to 2^16 on a capped host heap;
    /// ours keeps 2^18 there: 2^16 and 2^17 both ran out in this title.)
    dynamic: u32,
    sampler: bool,
    /// Where the raw twins of the title's slots start
    /// (`victory_shader::emit::raw_views`; 0: there are none), and which of
    /// them are not null.
    raw: u32,
    twins: Vec<std::sync::atomic::AtomicBool>,
    /// When each slot was written last (with `crate::book`; else empty).
    #[cfg(feature = "diagnostics")]
    written: Vec<std::sync::atomic::AtomicU32>,
    /// The record (view index and generation) each slot was last made from.
    made: Made,
    /// The same for a slot whose descriptor is made and stays (else 0): what
    /// [`HostHeap::mirror`] asks first, without the lock. Changed under it.
    quick: Vec<std::sync::atomic::AtomicU64>,
    /// Per-slot `crate::hwrt::tlas_generation()` when the slot holds a TLAS
    /// SRV (`0` otherwise; empty when sampler or `!hwrt::requested()`).
    tlas_gen: Vec<std::sync::atomic::AtomicU64>,
    /// The records of the title's heap as the pass over records copied in
    /// as bytes last saw them ([`Copied::changes`]). Made on first
    /// use.
    copied: Mutex<Vec<u8>>,
    /// New ones of them that wait for a draw ([`HostHeap::copied_wait`]),
    /// by the frame they were found in.
    waiting: Mutex<std::collections::VecDeque<(u64, Vec<u32>)>>,
    /// The slots made from a texture whose memory was found away, with what
    /// they were made from and when that was
    /// ([`HostHeap::texture_slot_gone`]).
    away: Mutex<std::collections::HashMap<u32, (u64, u64)>>,
    /// Number of entries currently in `away` (updated under `away`'s lock) so
    /// [`HostHeap::texture_slot_here`] skips locking on the common empty path.
    away_count: std::sync::atomic::AtomicUsize,
    /// The host resource each slot views, held while the slot does: shaders
    /// index heaps directly, so a slot the title has not rewritten since it
    /// released the resource may still be read, and a freed host resource
    /// read there is a GPU page fault (the console reads stale memory).
    ///
    /// A lock for each slot: one for the heap was what the recording threads
    /// waited for most (5.6 % of their time, profile waits-1: each descriptor
    /// made for a draw takes it, and lets go of what the slot held under it).
    kept: Box<[Mutex<Option<ID3D12Resource>>]>,
    kept_pins: Mutex<std::collections::HashMap<u32, std::sync::Arc<dyn std::any::Any + Send + Sync>, std::hash::BuildHasherDefault<crate::host::AddressHash>>>,
    pin_count: std::sync::atomic::AtomicUsize,
    pin_slots: Slots,
    rtas_slots: Mutex<std::collections::HashMap<u32, RtasTracked, std::hash::BuildHasherDefault<crate::host::AddressHash>>>,
    rtas_count: std::sync::atomic::AtomicUsize,
    /// Raw COM pointer hint per slot (`0`: none), updated under the slot's
    /// mutex so unchanged slots skip locking and COM refcount churn in [`HostHeap::keep_ref`].
    kept_raw: Box<[std::sync::atomic::AtomicUsize]>,
    /// Where the search for free dynamic slots starts, and which are taken
    /// (by lists not yet reset).
    next: Mutex<DynamicPool>,
    /// Per-thread chunk reservations (`VICTORY_DYNAMIC_CHUNK`) carved out of
    /// [`Self::next`] so recording threads allocate dynamic descriptor tables
    /// without serializing on the heap mutex.
    chunks: [Mutex<(u32, u32)>; CHUNKS],
    /// How many dynamic slots are free (changed under `next`'s lock): with
    /// fewer than a table needs, the search is not made. Once the world
    /// had taken them all, every later table of the frame searched every
    /// slot before it was refused.
    free: std::sync::atomic::AtomicU32,
    /// The shortest table that found no run of free slots since slots were
    /// last given back (changed under `next`'s lock; `u32::MAX`: none).
    /// Until something is given back the free runs only shrink, so a table
    /// of that length or longer is refused without the search. Enough
    /// slots were free, but in pieces, and every such table walked the
    /// whole ring before it was refused: 0.33 ms each with 131,072 slots,
    /// 1.0 s of the recording threads in a frame that refused 3,143 (run
    /// 45), under the lock all of them need. (A free run that lies across
    /// the place the search starts from is seen by neither.)
    too_long: std::sync::atomic::AtomicU32,
    /// View heaps: the bytes per element of the buffer view at each title
    /// slot, for shaders that pick a buffer by an index they compute
    /// (`victory_shader::emit::SLOT_STRIDES`): an upload buffer of
    /// `SLOT_STRIDES_COUNT` dwords, its GPU address and its mapping.
    strides: Option<(ID3D12Resource, u64, usize)>,
    /// RAM shadow of [`HostHeap::strides`] so unchanged entries skip write-combining
    /// `write_volatile` flushes (`ReTerryDavis/ReVIctory`, commit `1ee967b`, GPL-3.0).
    stride_shadow: Box<[std::sync::atomic::AtomicU32]>,
    /// View heaps: the 64-bit title base address of the buffer or
    /// ray-tracing acceleration structure view at each title slot
    /// (`victory_shader::emit::SLOT_VIEW_ADDRESSES`): an upload buffer of
    /// `SLOT_STRIDES_COUNT` `u64` entries, its GPU address and its mapping.
    addresses: Option<(ID3D12Resource, u64, usize)>,
    /// RAM shadow of [`HostHeap::addresses`] so unchanged entries skip write-combining
    /// `write_volatile` flushes (`ReTerryDavis/ReVIctory`, commit `1ee967b`, GPL-3.0).
    address_shadow: Box<[std::sync::atomic::AtomicU64]>,
    /// Title slots holding buffer views. Such a view gets its host slot
    /// (and its memory a host copy) only when something reads it: a draw
    /// through a table, or [`HostHeap::buffer_slots`] for shaders that pick
    /// buffers from the whole heap.
    buffers: Slots,
    /// Of those and of the slots that left the set: the ones written since
    /// [`HostHeap::buffer_changes`] last took them.
    changed: Slots,
    /// Title slots holding a view of a texture the title may fill itself (a
    /// placed texture, a texture object), with the frame from which they
    /// are due: such a texture is uploaded when a draw reads it through a
    /// table; one a shader picks by a computed index is brought up to date
    /// from here ([`HostHeap::texture_slots_due`]).
    textures: Mutex<TextureQueue>,
    /// What `textures` holds, read without its lock ([`QueueMarks`]).
    marks: std::sync::Arc<QueueMarks>,
    /// Whether `textures.held` is non-empty, read without locking `textures`
    /// so [`HostHeap::texture_slots_room`] returns in O(1) when nothing is held.
    has_held: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Per title slot, the frame (plus one; 0: never) in which a draw last
    /// read it through a table, or made a table it lies in (with
    /// [`TABLED_READ`] set if the draw read it). The draw that
    /// reads such a slot brings its texture up to date itself and the slot
    /// then leaves `textures`; a write of a slot that was a table's within
    /// the last [`TABLED_FRAMES`] frames is due only [`TABLED_GRACE`]
    /// frames later, by when its draw has read it. A title that builds a
    /// table per draw writes thousands of texture views a frame into slots
    /// only tables read (the title: some 2,500 a frame in its
    /// opening cutscene, a few hundred textures over and over), and every
    /// one of them stood in the queue of textures picked by index, ahead
    /// of or behind the ones shaders do pick by index.
    tabled: Vec<std::sync::atomic::AtomicU32>,
    /// The title memory each placed texture view of this heap describes,
    /// by slot and by address ([`Spans`]): which slots a newer view of
    /// other memory there makes stale, and which to look at again when the
    /// runtime maps, unmaps or writes memory ([`remapped`]).
    placed: std::sync::Arc<Mutex<Spans>>,
    /// The slots that may be in `placed` (a slot noted there is put here
    /// under its lock, and taken out when it is forgotten there; a slot
    /// another's view made stale stays, which says only "may"): a write of
    /// any other view needs nothing of `placed` ([`spans_quick`]).
    spanned: Slots,
    /// Last remap processed by this heap. The lock also serializes its passes.
    remap_cursor: Mutex<u64>,
}

impl Drop for HostHeap {
    fn drop(&mut self) {
        purge_pending_for_heap(std::ptr::from_ref(self) as usize);
    }
}

/// Since the last frame line: writes that left `placed` alone
/// ([`spans_quick`]), writes that took its lock.
pub(crate) static SPANS_QUICK: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether a slot's write of no placed texture view leaves `placed` alone
/// when the slot is not in it ([`HostHeap::spanned`]; on by default,
/// `VICTORY_SPANS_QUICK=0` takes its lock for every write as before).
///
/// Ported from Belobug/VIctory-Belobug-AMD a284ca7 (on by default there;
/// corroborated by dfmbrollins/victory-linux-nvidia 1d707b2).
/// Every record the pass over records copied as bytes mirrors went by that
/// one lock of the heap, from six threads, with the title's own threads and
/// the texture passes: 4 of the 16 ms a frame the submitting thread waited
/// for that pass were its threads waiting there (their run city4, timeline
/// 113). What is done is the same: forgetting a slot that is not there does
/// nothing.
fn parse_spans_quick(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_none_or(|v| v != "0")
}

fn spans_quick() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_SPANS_QUICK") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_spans_quick(std::env::var_os("VICTORY_SPANS_QUICK").as_deref()))
}

/// The spans of every view heap made ([`HostHeap::placed`]), for the
/// texture code, which has no heap at hand ([`next_start`],
/// [`first_viewed`]).
static PLACED_SPANS: Mutex<Vec<std::sync::Weak<Mutex<Spans>>>> = Mutex::new(Vec::new());

/// Where the next texture placed inside `[start, end)` starts, past the
/// first bytes of the one at `start` ([`HEAD`]): what is there of the
/// texture at `start` ends there, whatever its full size. `None`: no view
/// in a slot shaders pick by index describes memory in that range.
pub(crate) fn next_start(start: u64, end: u64) -> Option<u64> {
    let heaps = PLACED_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .filter_map(|spans| spans.lock().unwrap_or_else(|e| e.into_inner()).next_start(start, end))
        .min()
}

/// The lowest level that a view of the placed texture at `start` shows,
/// over the slots shaders pick by index that hold one now. The title
/// views a texture from the first level it holds. `None`: no such slot.
pub(crate) fn first_viewed(start: u64) -> Option<u32> {
    let heaps = PLACED_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .filter_map(|spans| spans.lock().unwrap_or_else(|e| e.into_inner()).first_viewed(start))
        .min()
}

/// Levels on demand (`crate::tiles`): where the placed textures start
/// whose first level with memory changed since a texture pass last took
/// them ([`HostHeap::texture_views_remade`]).
static RESHOWN: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// The first level with memory of the placed texture at `start` changed:
/// its slots are made again at the next texture pass.
pub(crate) fn levels_changed(start: u64) {
    RESHOWN.lock().unwrap_or_else(|e| e.into_inner()).push(start);
}

/// [`levels_changed`] once the submissions begun so far (that of the list
/// whose step calls this among them) have run.
pub(crate) fn levels_changed_after(start: u64) {
    let after = crate::host::submissions().0;
    RESHOWN_AFTER.lock().unwrap_or_else(|e| e.into_inner()).push((after, start));
}

static RESHOWN_AFTER: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// Slots that show a placed texture from another level than the title's view
/// in them says now, and are made from that view when the upload it needs
/// has run ([`HostHeap::texture_slot_flip`]).
struct Flip {
    /// The submission to wait for.
    after: u64,
    /// The heap (its address), the slot, where its record is and which
    /// record it was.
    heap: usize,
    index: u32,
    handle: u64,
    key: u64,
    /// The frame it was asked in, of a slot that shows nothing of the
    /// texture until then ([`HostHeap::texture_slot_show_after`]).
    late: Option<u64>,
}

fn parse_safe_show(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_none_or(|v| v != "0")
}

/// Whether newly created title-filled textures wait until their first GPU upload
/// finishes before any shader descriptor slot exposes their host allocation
/// (`VICTORY_TEXTURE_SAFE_SHOW=0` disables).
pub(crate) fn safe_show() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_safe_show(std::env::var_os("VICTORY_TEXTURE_SAFE_SHOW").as_deref()))
}

fn parse_show_after(value: Option<&std::ffi::OsStr>, safe_show_on: bool) -> bool {
    match value {
        Some(v) => v != "0",
        None => safe_show_on,
    }
}

/// Whether a title slot shows a texture that is new to it only once the
/// submission with its upload has finished (`VICTORY_SHOW_AFTER=0`: off;
/// defaults on with [`safe_show`]).
/// Shown at once, the lists already on the card read it by index while it is
/// made: all three losses whose report had the address book (n08, n11, n15)
/// were page faults in a texture made and shown in the last tenth of a
/// second.
pub(crate) fn show_after() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_show_after(std::env::var_os("VICTORY_SHOW_AFTER").as_deref(), safe_show()))
}

const SAFE_SHOW_MAX_WAIT_FRAMES: u64 = 8;

/// Safe-show counters since start: `[0]` held in `mirror`, `[1]` deferred in
/// `texture_slots_flip`, `[2]` dropped after [`SAFE_SHOW_MAX_WAIT_FRAMES`]
/// (left for the texture pass).
static SAFE_SHOW_STATS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

fn requeue_flip_after(sent_sub: u64, finished: u64, waited_frames: u64) -> Option<u64> {
    (sent_sub > finished && waited_frames < SAFE_SHOW_MAX_WAIT_FRAMES).then_some(sent_sub)
}

/// If `resource` is a title-filled pooled texture whose first GPU upload has
/// not finished yet, returns `Some(sent_submission)` (`0` if not yet created
/// or sent). With `make == true`, creates the host copy first if missing (so
/// pooled placements are admitted and visible to the texture pass).
pub(crate) fn texture_unlanded(resource: crate::object::This, make: bool) -> Option<u64> {
    if !safe_show()
        || resource.is_null()
        || crate::resource::buffer_bytes(resource).is_some()
        || !crate::resource::title_fills(resource)
        || crate::texture::host_wrote(resource as usize)
        || crate::resource::is_aliased(resource)
        || crate::resource::texture_memory(resource).is_none()
    {
        return None;
    }
    let copy = if make {
        crate::resource::host_copy(resource)
    } else {
        crate::resource::made_copy(resource)
    };
    match copy {
        Some(copy) => (crate::pool::is_pooled(&copy.texture) && !copy.landed()).then(|| copy.sent_submission()),
        None if make => None,
        None => Some(0),
    }
}

/// Checks whether a view targets a title-filled pooled texture whose first GPU
/// upload has not finished yet.
fn view_unlanded(view: &View, make: bool) -> Option<u64> {
    let shader = match view {
        View::Placed(false, resource, _) if resource[0] != 1 => placed_texture(view)?,
        View::Shader(..) => view.clone(),
        _ => return None,
    };
    let View::Shader(resource, _) = shader else {
        return None;
    };
    texture_unlanded(resource as crate::object::This, make)
}

/// Holds a texture descriptor slot back on its previous view (or the neutral
/// stand-in) until the submission carrying its first upload has run
/// (`VICTORY_SHOW_UPLOADED=1`, ported from `linkoovosh/LinkoArts-build`
/// `e1ccf31`, GPL-3.0).
pub(crate) fn show_uploaded() -> bool {
    crate::switch::on("VICTORY_SHOW_UPLOADED")
}

#[derive(Debug, PartialEq, Eq)]
enum UploadWait {
    Keep,
    Known(u64),
    GiveUp,
}

fn upload_wait(at: u64, waited: &mut u32) -> UploadWait {
    if at != u64::MAX {
        return UploadWait::Known(at);
    }
    *waited += 1;
    if *waited < UPLOAD_GIVE_UP { UploadWait::Keep } else { UploadWait::GiveUp }
}

fn not_uploaded(view: &View) -> Option<std::sync::Arc<crate::resource::HostTexture>> {
    let resource = match view {
        View::Shader(r, _) => *r as crate::object::This,
        View::Placed(false, r, d) if r[0] != 1 => {
            let at = u64::from(d[10]) | u64::from(d[11]) << 32;
            crate::resource::placed_known(at, r)?
        }
        _ => return None,
    };
    if crate::resource::is_aliased(resource) {
        return None;
    }
    let copy = crate::resource::made_copy(resource)?;
    if !copy.filled() || copy.upload_ran() || crate::texture::host_wrote(resource as usize) {
        return None;
    }
    Some(copy)
}

type UploadWaits = std::collections::HashMap<
    usize,
    (
        std::sync::Arc<crate::resource::HostTexture>,
        Vec<(usize, u32, u64, u64)>,
        u32,
    ),
>;

static UPLOAD_WAITS: Mutex<Option<UploadWaits>> = Mutex::new(None);
static UPLOAD_HELD: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
const UPLOAD_GIVE_UP: u32 = 600;
const UPLOAD_WAITS_MOST: usize = 20_000;

/// Promotes held `VICTORY_SHOW_UPLOADED` slots to `FLIPS` once their first upload
/// submission is stamped or wait budget expires (abandoned without flipping).
pub(crate) fn check_shown_early(_submission: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let mut flips = Vec::new();
    let mut abandoned = Vec::new();
    let (mut known, mut given_up) = (0u64, 0u64);
    {
        let mut waiting = UPLOAD_WAITS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(waiting) = waiting.as_mut().filter(|w| !w.is_empty()) else {
            return;
        };
        let late = Some(crate::frame::current());
        waiting.retain(|_, (copy, slots, waited)| {
            let after = match upload_wait(copy.uploaded_in.load(std::sync::atomic::Ordering::Acquire), waited) {
                UploadWait::Keep => return true,
                UploadWait::Known(at) => {
                    known += slots.len() as u64;
                    at
                }
                UploadWait::GiveUp => {
                    given_up += slots.len() as u64;
                    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    let n = SAID.fetch_add(1, Relaxed) + 1;
                    if n <= 24 || n.is_multiple_of(512) {
                        // SAFETY: live D3D12 texture held by `Arc<HostTexture>`.
                        let d = unsafe { copy.texture.GetDesc() };
                        tracing::info!(
                            n,
                            width = d.Width,
                            height = d.Height,
                            layers = d.DepthOrArraySize,
                            mips = d.MipLevels,
                            format = d.Format.0,
                            ahead = copy.ahead.load(Relaxed),
                            slots = slots.len(),
                            "texture slot held for first upload stayed neutral after wait budget expired; left for texture pass (VICTORY_SHOW_UPLOADED)"
                        );
                    }
                    // Never flip from neutral to an unuploaded pooled texture (zeroed YCbCr/BC5
                    // decodes as neon green); release `NEW_PENDING` ownership so a later pass or
                    // draw can bind it once its upload actually runs.
                    abandoned.extend(slots.drain(..).map(|(heap, index, _, key)| (heap, index, key)));
                    return false;
                }
            };
            flips.extend(
                slots
                    .drain(..)
                    .map(|(heap, index, handle, key)| Flip { after, heap, index, handle, key, late }),
            );
            false
        });
    }
    if !abandoned.is_empty() {
        let mut pending = NEW_PENDING.lock().unwrap_or_else(|e| e.into_inner());
        for entry in abandoned {
            pending.remove(&entry);
        }
    }
    if !flips.is_empty() {
        FLIPS.lock().unwrap_or_else(|e| e.into_inner()).extend(flips);
    }
    UPLOAD_HELD[1].fetch_add(known, Relaxed);
    UPLOAD_HELD[2].fetch_add(given_up, Relaxed);
}

pub(crate) fn log_shown_early() {
    use std::sync::atomic::Ordering::Relaxed;
    static TOTAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let [held, known, given_up] = [0, 1, 2].map(|i| UPLOAD_HELD[i].swap(0, Relaxed));
    let since = TOTAL.fetch_add(held, Relaxed) + held;
    if held > 0 || known > 0 || given_up > 0 {
        let waiting = UPLOAD_WAITS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or(0, |w| w.len());
        tracing::info!(
            held,
            shown_after_upload = known,
            shown_anyway = given_up,
            textures_waiting = waiting,
            since_the_start = since,
            "slots held until texture first upload had run (VICTORY_SHOW_UPLOADED)"
        );
    }
}

/// Whether a title slot that would show a texture made while submissions
/// begun before it may still run shows it only once those have finished
/// (`VICTORY_SHOW_NEW_LATER=1`; off: at once, as before). Also an A/B switch
/// in diag builds (`VICTORY_AB`).
///
/// Ported from Belobug/VIctory-Belobug-AMD 4cd2d13 and 91018a5, where it is
/// on by default: [`show_after`] leaves out slots made "at once" from a
/// draw's table, the texture pass's paths that are no upload of theirs, and
/// the heap's own look at buffer views; that fork's device losses with the
/// texture pool (steps-ab2, start-3, a user's play-1125-2107 without ray
/// tracing) were all page faults at the first byte of a texture in a block
/// made that millisecond, its slot changed "at once" while lists sent before
/// read that slot by index. `HostHeap::mirror` then holds such a slot on what
/// it showed (or the neutral texture) and flips it when every submission
/// begun before the texture was made has finished.
pub(crate) fn show_new_later() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_SHOW_NEW_LATER") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHOW_NEW_LATER").is_some_and(|v| v == "1"))
}

/// Slots [`show_new_later`] holds back now: heap, slot, record. (A slot
/// held back is held once, not again at each draw that reads it.)
static NEW_PENDING: std::sync::LazyLock<Mutex<std::collections::HashSet<(usize, u32, u64)>>> =
    std::sync::LazyLock::new(Default::default);

/// Purges deferred upload/flip entries targeting `heap` so a destroyed
/// shader-visible heap cannot retain `Arc<HostTexture>` references or alias a
/// future heap allocated at the same address.
fn purge_pending_for_heap(heap: usize) {
    let mut dropped_copies = Vec::new();
    {
        let mut waiting = UPLOAD_WAITS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(map) = waiting.as_mut() {
            let mut empty_keys = Vec::new();
            for (&key, (_, slots, _)) in map.iter_mut() {
                slots.retain(|&(h, _, _, _)| h != heap);
                if slots.is_empty() {
                    empty_keys.push(key);
                }
            }
            for key in empty_keys {
                if let Some((copy, _, _)) = map.remove(&key) {
                    dropped_copies.push(copy);
                }
            }
        }
    }
    drop(dropped_copies);

    if PENDING_LIST_COUNT.load(std::sync::atomic::Ordering::Acquire) > 0 {
        let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
        pending.retain(|p| p.flip.heap != heap);
        PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
    }

    FLIPS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|f| f.heap != heap);

    NEW_PENDING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|&(h, _, _)| h != heap);
}

/// Slots held back by [`show_new_later`] since the start.
pub(crate) static NEW_LATER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The submissions begun when the host texture `view` shows was made, if
/// one begun before that may still run (`crate::pool::begun_before`). The
/// host texture is made here if it is not yet, as [`make`] would.
fn begun_before(view: &View) -> Option<u64> {
    // (Resolved first: the texture made here, a moment ago, is the case.)
    let shader = match view {
        View::Placed(false, resource, _) if resource[0] != 1 => placed_texture(view)?,
        View::Shader(..) => view.clone(),
        _ => return None,
    };
    let View::Shader(resource, _) = shader else {
        return None;
    };
    let texture = crate::resource::host_resource(resource as crate::object::This)?;
    crate::pool::begun_before(texture)
}

/// Slots shown late ([`show_after`]), the frames they waited, the longest;
/// those that were given the neutral texture meanwhile; those not shown any
/// more when their time came.
static LATE: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// What a texture slot showed before its last write: its record (0: null or
/// the neutral texture), when (ms), and the submissions begun and finished.
#[cfg(feature = "diagnostics")]
static BEFORE: Mutex<std::collections::BTreeMap<u32, (u64, u64, (u64, u64), &'static str)>> =
    Mutex::new(std::collections::BTreeMap::new());

#[cfg(feature = "diagnostics")]
fn note_before(index: u32, was: u64, by: &'static str) {
    if crate::book::on() {
        let entry = (was, crate::host::now_ms(), crate::host::submissions(), by);
        BEFORE.lock().unwrap_or_else(|e| e.into_inner()).insert(index, entry);
    }
}

/// The four shapes of 1x1 neutral stand-in textures: flat (2D and 2D arrays),
/// cube (6-face cubes and cube arrays), line (1D and 1D arrays), and volume (3D).
///
/// Ported from `ReTerryDavis/ReVIctory` and `lobomfz/VIctory-xmem` #37 (GPL-3.0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stand {
    Flat = 0,
    Cube = 1,
    Line = 2,
    Volume = 3,
}

static NEUTRALS: [std::sync::OnceLock<Option<ID3D12Resource>>; 8] = [const { std::sync::OnceLock::new() }; 8];

/// Whether the neutral stand-in uses opaque alpha (`0xff` instead of `0x00`)
/// for alpha-capable formats.
/// Default off (`0x00` transparent alpha) so unmapped/evicted smoke, particle,
/// decal, overlay, puddle, and alpha-tested cutout textures stay invisible
/// instead of rendering translucent or solid gray squares; opt in with
/// `VICTORY_STANDIN_OPAQUE=1` to keep alpha-tested cutouts visible when unuploaded.
fn standin_opaque() -> bool {
    crate::asked_for!("VICTORY_STANDIN_OPAQUE")
}

/// Stand-in texel: neutral `0x80` chroma/luma (`~0.502`, preventing YCbCr/BC5
/// null-zero decoding to neon green), with transparent `0x00` alpha by default
/// (hiding unstreamed alpha-blended particles/smoke/decals and alpha-tested
/// cutouts) or opaque `0xff` alpha when `VICTORY_STANDIN_OPAQUE=1`.
const fn standin_texel(opaque: bool) -> [u8; 4] {
    [0x80, 0x80, 0x80, if opaque { 0xff } else { 0x00 }]
}

/// Whether 1D, 3D, and cube views also receive shaped neutral stand-ins and
/// integer views keep null descriptors (`VICTORY_NEUTRAL_KINDS`, default on).
fn neutral_kinds() -> bool {
    crate::toggled!("VICTORY_NEUTRAL_KINDS")
}

/// Whether default (`None` desc) shader texture views infer their dimension/format
/// from the resource description for neutral stand-ins (`VICTORY_DEFAULT_STANDIN`,
/// default on).
fn default_kinds() -> bool {
    crate::toggled!("VICTORY_DEFAULT_STANDIN")
}

/// Whether unuploaded, evicted, stale, or uncreated texture slots use the
/// neutral gray stand-in instead of null `(0,0,0,0)` (`VICTORY_WAIT_STANDIN`,
/// default on).
fn wait_standin() -> bool {
    crate::toggled!("VICTORY_WAIT_STANDIN")
}

/// Whether data/depth/float/signed textures keep null `(0,0,0,0)` while only
/// picture/color/BCn textures use the gray stand-in (`VICTORY_STANDIN_PICTURES`,
/// default on).
fn standin_pictures() -> bool {
    crate::toggled!("VICTORY_STANDIN_PICTURES")
}

fn placed_address(desc: &[u32; 16]) -> u64 {
    u64::from(desc[10]) | u64::from(desc[11]) << 32
}

/// Whether a slot holding `view` should bind a neutral stand-in rather than null
/// when unmapped, evicted, stale, or uncreated. Excludes null handles,
/// placed views with address 0, buffers/TLAS, and host render/UAV targets whose
/// history passes expect zeros initially.
fn waits_gray(view: &View) -> bool {
    wait_standin()
        && is_texture_view(view)
        && match view {
            View::Placed(_, _, desc) => placed_address(desc) != 0,
            View::Shader(0, _) => false,
            View::Shader(resource, _) => crate::resource::title_fills(*resource as crate::object::This),
            _ => false,
        }
}

fn integer_format(format: u32) -> bool {
    matches!(
        DXGI_FORMAT(format as i32),
        DXGI_FORMAT_R32G32B32A32_UINT
            | DXGI_FORMAT_R32G32B32A32_SINT
            | DXGI_FORMAT_R32G32B32_UINT
            | DXGI_FORMAT_R32G32B32_SINT
            | DXGI_FORMAT_R16G16B16A16_UINT
            | DXGI_FORMAT_R16G16B16A16_SINT
            | DXGI_FORMAT_R32G32_UINT
            | DXGI_FORMAT_R32G32_SINT
            | DXGI_FORMAT_X32_TYPELESS_G8X24_UINT
            | DXGI_FORMAT_R10G10B10A2_UINT
            | DXGI_FORMAT_R8G8B8A8_UINT
            | DXGI_FORMAT_R8G8B8A8_SINT
            | DXGI_FORMAT_R16G16_UINT
            | DXGI_FORMAT_R16G16_SINT
            | DXGI_FORMAT_R32_UINT
            | DXGI_FORMAT_R32_SINT
            | DXGI_FORMAT_X24_TYPELESS_G8_UINT
            | DXGI_FORMAT_R8G8_UINT
            | DXGI_FORMAT_R8G8_SINT
            | DXGI_FORMAT_R16_UINT
            | DXGI_FORMAT_R16_SINT
            | DXGI_FORMAT_R8_UINT
            | DXGI_FORMAT_R8_SINT
    )
}

/// Whether `0.5` gray is a safe picture stand-in for `format`, excluding linear
/// depth/distance float/16-bit unorm data, HDR lighting/reflection float/BC6H
/// maps, single-channel roughness/wetness/alpha mask formats (`R8_UNORM`,
/// `A8_UNORM`, `BC4_UNORM`), depth-stencil, and signed normal formats.
fn gray_fits(format: u32) -> bool {
    !matches!(
        DXGI_FORMAT(format as i32),
        DXGI_FORMAT_R32G32B32A32_FLOAT
            | DXGI_FORMAT_R32G32B32_FLOAT
            | DXGI_FORMAT_R32G32_FLOAT
            | DXGI_FORMAT_R32_FLOAT
            | DXGI_FORMAT_R16G16B16A16_FLOAT
            | DXGI_FORMAT_R11G11B10_FLOAT
            | DXGI_FORMAT_R9G9B9E5_SHAREDEXP
            | DXGI_FORMAT_R16G16_FLOAT
            | DXGI_FORMAT_R16_FLOAT
            | DXGI_FORMAT_BC6H_TYPELESS
            | DXGI_FORMAT_BC6H_UF16
            | DXGI_FORMAT_BC6H_SF16
            | DXGI_FORMAT_R16G16_UNORM
            | DXGI_FORMAT_R16_UNORM
            | DXGI_FORMAT_R8_TYPELESS
            | DXGI_FORMAT_R8_UNORM
            | DXGI_FORMAT_A8_UNORM
            | DXGI_FORMAT_BC4_TYPELESS
            | DXGI_FORMAT_BC4_UNORM
            | DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS
            | DXGI_FORMAT_R24_UNORM_X8_TYPELESS
            | DXGI_FORMAT_D32_FLOAT
            | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
            | DXGI_FORMAT_D24_UNORM_S8_UINT
            | DXGI_FORMAT_D16_UNORM
            | DXGI_FORMAT_R16G16B16A16_SNORM
            | DXGI_FORMAT_R16G16_SNORM
            | DXGI_FORMAT_R16_SNORM
            | DXGI_FORMAT_R8G8B8A8_SNORM
            | DXGI_FORMAT_R8G8_SNORM
            | DXGI_FORMAT_R8_SNORM
            | DXGI_FORMAT_BC4_SNORM
            | DXGI_FORMAT_BC5_SNORM
    )
}

/// Whether `format` is a non-alpha picture or normal-map format whose hardware
/// SRV always returns `1.0` in the alpha channel (`BC5`, `R8G8`, `B8G8R8X8`,
/// `B5G6R5`).
const fn format_without_alpha(format: u32) -> bool {
    matches!(
        DXGI_FORMAT(format as i32),
        DXGI_FORMAT_BC5_TYPELESS
            | DXGI_FORMAT_BC5_UNORM
            | DXGI_FORMAT_R8G8_TYPELESS
            | DXGI_FORMAT_R8G8_UNORM
            | DXGI_FORMAT_B8G8R8X8_TYPELESS
            | DXGI_FORMAT_B8G8R8X8_UNORM
            | DXGI_FORMAT_B8G8R8X8_UNORM_SRGB
            | DXGI_FORMAT_B5G6R5_UNORM
    )
}

/// Component mapping for a neutral stand-in SRV of `format`.
/// Non-alpha formats (`BC5`, `R8G8`, `B8G8R8X8`, `B5G6R5`) force `A = 1.0`
/// to match real hardware SRV semantics while keeping `RGB = 0x80` (`~0.502`);
/// alpha-capable formats use the stand-in texel's alpha (`0x00` by default,
/// or `0xff` with `VICTORY_STANDIN_OPAQUE=1`).
const fn standin_component_mapping(format: u32) -> u32 {
    if format_without_alpha(format) {
        (D3D12_SHADER_COMPONENT_MAPPING_FROM_MEMORY_COMPONENT_0.0 as u32)
            | ((D3D12_SHADER_COMPONENT_MAPPING_FROM_MEMORY_COMPONENT_1.0 as u32) << 3)
            | ((D3D12_SHADER_COMPONENT_MAPPING_FROM_MEMORY_COMPONENT_2.0 as u32) << 6)
            | ((D3D12_SHADER_COMPONENT_MAPPING_FORCE_VALUE_1.0 as u32) << 9)
            | (1 << 12)
    } else {
        D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING
    }
}

/// A 1x1 neutral stand-in texture of shape `stand`, created on first use.
fn neutral_of(stand: Stand) -> Option<&'static ID3D12Resource> {
    let opaque = standin_opaque();
    NEUTRALS[stand as usize + 4 * usize::from(opaque)]
        .get_or_init(|| make_neutral(stand, opaque))
        .as_ref()
}

fn make_neutral(stand: Stand, opaque: bool) -> Option<ID3D12Resource> {
    let host = host()?;
    let device = &host.device;
    let (from, data) = host.upload_buffer(256)?;
    let (dimension, slices) = match stand {
        Stand::Flat => (D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1u16),
        Stand::Cube => (D3D12_RESOURCE_DIMENSION_TEXTURE2D, 6),
        Stand::Line => (D3D12_RESOURCE_DIMENSION_TEXTURE1D, 1),
        Stand::Volume => (D3D12_RESOURCE_DIMENSION_TEXTURE3D, 1),
    };
    // SAFETY: the buffer's mapping; plain creation and recording,
    // waited for before what it names goes.
    unsafe {
        let texel = standin_texel(opaque);
        for i in 0..64 {
            std::ptr::copy_nonoverlapping(texel.as_ptr(), data.add(4 * i), 4);
        }
        let mut made: Option<ID3D12Resource> = None;
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: dimension,
                    Width: 1,
                    Height: 1,
                    DepthOrArraySize: slices,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut made,
            )
            .ok()?;
        let made = made?;
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() })
            .ok()?;
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY).ok()?;
        let list: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None).ok()?;
        let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                Width: 1,
                Height: 1,
                Depth: 1,
                RowPitch: 256,
            },
        };
        let source = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&from),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
        };
        for slice in 0..u32::from(slices) {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&made),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: slice },
            };
            list.CopyTextureRegion(&to, 0, 0, 0, &source, None);
        }
        list.Close().ok()?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
        crate::host::before_send(&queue);
        queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&list).ok()?)]);
        queue.Signal(&fence, 1).ok()?;
        // (Without an event: this waits.)
        fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).ok()?;
        Some(made)
    }
}

/// CPU occlusion depth image (`CS_InitDepthPyramidWithCpuOcclusion3x3`: 128x72
/// `R32_FLOAT`): a view that would fall back to null while its texture waits
/// reads 0 (an occluder at the camera), causing GPU occlusion culling to drop
/// most of the scene for a frame. With `VICTORY_OCCLUSION_FAR` (on by default;
/// `0` disables), it binds a 128x72 `R32_FLOAT` stand-in filled with far depth
/// instead so texel-indexed and sampled reads both see no occluders that frame.
/// Ported from `ReTerryDavis/ReVIctory` (`cac3d3c`, GPL-3.0).
const OCCLUSION_SIZE: (u64, u32) = (128, 72);
const OCCLUSION_FAR_DEPTH: f32 = 1.0e6;

fn occlusion_far() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_OCCLUSION_FAR").is_none_or(|v| v != "0"))
}

static OCCLUSION_NULLS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

fn note_occlusion_null(far: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    let n = OCCLUSION_NULLS[usize::from(!far)].fetch_add(1, Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::info!(
            far = OCCLUSION_NULLS[0].load(Relaxed),
            null = OCCLUSION_NULLS[1].load(Relaxed),
            "pending CPU occlusion image views: given far-depth stand-in vs left null (VICTORY_OCCLUSION_FAR)"
        );
    }
}

/// Whether `view` (with host DXGI `format` and view `dimension`) matches the
/// 128x72 `R32_FLOAT` 2D CPU occlusion image.
fn is_occlusion_image(view: &View, format: u32, dimension: u32) -> bool {
    const TEXTURE2D: u32 = 4;
    if dimension != TEXTURE2D || DXGI_FORMAT(format as i32) != DXGI_FORMAT_R32_FLOAT {
        return false;
    }
    let size = match view {
        View::Placed(false, resource, _) if resource[0] != 1 => crate::resource::placed_size(resource),
        View::Shader(resource, _) if *resource != 0 => crate::resource::texture_size(*resource as crate::object::This),
        _ => None,
    };
    size == Some(OCCLUSION_SIZE)
}

static FAR_OCCLUSION: std::sync::OnceLock<Option<ID3D12Resource>> = std::sync::OnceLock::new();

fn far_occlusion() -> Option<&'static ID3D12Resource> {
    FAR_OCCLUSION.get_or_init(make_far_occlusion).as_ref()
}

fn make_far_occlusion() -> Option<ID3D12Resource> {
    let host = host()?;
    let device = &host.device;
    let (width, height) = (OCCLUSION_SIZE.0 as u32, OCCLUSION_SIZE.1);
    // 128 texels * 4 B = 512 B per row (256-byte aligned).
    let pitch = 4 * width;
    let (from, data) = host.upload_buffer(u64::from(pitch) * u64::from(height))?;
    // SAFETY: mapped upload buffer of `pitch * height` bytes; synchronous copy wait before return.
    unsafe {
        for texel in 0..(width * height) as usize {
            std::ptr::copy_nonoverlapping(OCCLUSION_FAR_DEPTH.to_le_bytes().as_ptr(), data.add(4 * texel), 4);
        }
        let mut made: Option<ID3D12Resource> = None;
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: u64::from(width),
                    Height: height,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R32_FLOAT,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut made,
            )
            .ok()?;
        let made = made?;
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() })
            .ok()?;
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY).ok()?;
        let list: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None).ok()?;
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&made),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let source = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&from),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R32_FLOAT,
                        Width: width,
                        Height: height,
                        Depth: 1,
                        RowPitch: pitch,
                    },
                },
            },
        };
        list.CopyTextureRegion(&to, 0, 0, 0, &source, None);
        list.Close().ok()?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
        crate::host::before_send(&queue);
        queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&list).ok()?)]);
        queue.Signal(&fence, 1).ok()?;
        fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).ok()?;
        Some(made)
    }
}

/// Makes the descriptor of [`neutral_of`] for a slot of `view` at `at`, if the
/// view is a picture texture (2D, 2DArray, and with [`neutral_kinds`] also 1D,
/// 3D, and Cube variants); otherwise falls back to a typed null view.
fn neutral_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<ID3D12Resource> {
    const TEXTURE1D: u32 = 2;
    const TEXTURE1D_ARRAY: u32 = 3;
    const TEXTURE2D: u32 = 4;
    const TEXTURE2D_ARRAY: u32 = 5;
    const TEXTURE3D: u32 = 8;
    const TEXTURECUBE: u32 = 9;
    const TEXTURECUBE_ARRAY: u32 = 10;
    let (format, dimension) = match view {
        View::Shader(_, Some(desc)) => (desc[0], desc[1]),
        View::Placed(false, resource, desc) if resource[0] != 1 => (desc[0], desc[1]),
        View::Shader(resource, None) if default_kinds() => {
            crate::resource::default_view_kind(*resource as crate::object::This).unwrap_or((0, 0))
        }
        _ => (0, 0),
    };
    let kinds = neutral_kinds();
    let pc_fmt = crate::resource::pc_format(format);
    let integer = kinds && integer_format(pc_fmt);
    let data = !integer && standin_pictures() && !gray_fits(pc_fmt);
    let mapping = standin_component_mapping(pc_fmt);
    let srv = |view_dimension, anonymous| D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: view_dimension,
        Shader4ComponentMapping: mapping,
        Anonymous: anonymous,
    };
    let (stand, desc) = match dimension {
        _ if integer || data => (None, None),
        TEXTURE2D => (
            Some(Stand::Flat),
            Some(srv(
                D3D12_SRV_DIMENSION_TEXTURE2D,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                },
            )),
        ),
        TEXTURE2D_ARRAY => (
            Some(Stand::Flat),
            Some(srv(
                D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV { MipLevels: 1, ArraySize: 1, ..Default::default() },
                },
            )),
        ),
        TEXTURE1D if kinds => (
            Some(Stand::Line),
            Some(srv(
                D3D12_SRV_DIMENSION_TEXTURE1D,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture1D: D3D12_TEX1D_SRV { MipLevels: 1, ..Default::default() },
                },
            )),
        ),
        TEXTURE1D_ARRAY if kinds => (
            Some(Stand::Line),
            Some(srv(
                D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture1DArray: D3D12_TEX1D_ARRAY_SRV { MipLevels: 1, ArraySize: 1, ..Default::default() },
                },
            )),
        ),
        TEXTURE3D if kinds => (
            Some(Stand::Volume),
            Some(srv(
                D3D12_SRV_DIMENSION_TEXTURE3D,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture3D: D3D12_TEX3D_SRV { MipLevels: 1, ..Default::default() },
                },
            )),
        ),
        TEXTURECUBE if kinds => (
            Some(Stand::Cube),
            Some(srv(
                D3D12_SRV_DIMENSION_TEXTURECUBE,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    TextureCube: D3D12_TEXCUBE_SRV { MipLevels: 1, ..Default::default() },
                },
            )),
        ),
        TEXTURECUBE_ARRAY if kinds => (
            Some(Stand::Cube),
            Some(srv(
                D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    TextureCubeArray: D3D12_TEXCUBE_ARRAY_SRV { MipLevels: 1, NumCubes: 1, ..Default::default() },
                },
            )),
        ),
        _ => (None, None),
    };
    let (Some(stand), Some(desc)) = (stand, desc) else {
        if data && is_occlusion_image(view, pc_fmt, dimension) {
            let far = if occlusion_far() { far_occlusion().zip(host()) } else { None };
            note_occlusion_null(far.is_some());
            if let Some((texture, host)) = far {
                let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_FLOAT,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                    },
                };
                // SAFETY: a slot of our heap, a live texture.
                unsafe { host.device.CreateShaderResourceView(texture, Some(&desc), at) };
                return Some(texture.clone());
            }
        }
        null_for(view, at);
        return None;
    };
    let (Some(texture), Some(host)) = (neutral_of(stand), host()) else {
        null_for(view, at);
        return None;
    };
    // SAFETY: a slot of our heap, a live texture.
    unsafe { host.device.CreateShaderResourceView(texture, Some(&desc), at) };
    Some(texture.clone())
}

static FLIPS: Mutex<Vec<Flip>> = Mutex::new(Vec::new());

/// Deferred slot flips recorded into an open or not-yet-submitted command
/// list (`HostHeap::flip`), tracked so a one-shot decoration bake draw can
/// promote them out of the `neutral()` gray stand-in before sampling them.
pub(crate) struct PendingListFlip {
    id: u64,
    pub(crate) origin: (usize, u64),
    flip: Flip,
}

impl PendingListFlip {
    pub(crate) fn index(&self) -> u32 {
        self.flip.index
    }

    pub(crate) fn handle(&self) -> u64 {
        self.flip.handle
    }

    pub(crate) fn key(&self) -> u64 {
        self.flip.key
    }
}

static NEXT_PENDING_FLIP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
static PENDING_LIST_FLIPS: Mutex<Vec<PendingListFlip>> = Mutex::new(Vec::new());
static PENDING_LIST_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn take_pending_list_flip(id: u64) -> Option<Flip> {
    if PENDING_LIST_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return None;
    }
    let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
    let pos = pending.iter().position(|p| p.id == id)?;
    let entry = pending.swap_remove(pos);
    PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
    Some(entry.flip)
}

fn remove_pending_list_flip(id: u64) {
    let _ = take_pending_list_flip(id);
}

/// Makes the slots whose new texture's upload has run
/// ([`HostHeap::texture_slots_flip`]); on any thread. Not if the heap is at
/// something else: the next texture pass does.
pub(crate) fn flip_now() {
    let _ = super::with_view_heap(HostHeap::texture_slots_flip);
}

/// Since the start: slots made from their new view after its upload had run,
/// and those the title had written again by then.
pub(crate) static FLIPPED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The key of the record at `handle`, a view's descriptor slot; 0: none.
fn record_key(handle: u64) -> u64 {
    // SAFETY: the handle is a descriptor slot in title memory.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if tag == VIEW_TAG { u64::from(generation) << 32 | u64::from(i) } else { 0 }
}

/// Levels on demand (`crate::tiles`): where the placed textures start
/// whose last upload left a held level without tiles (the card had no
/// room, or no heap could be had), and when (`crate::host::moment`). A
/// texture pass makes their slots due again once the card has room
/// ([`HostHeap::texture_slots_waiting`]).
static WAITING: Mutex<std::collections::BTreeMap<u64, u64>> = Mutex::new(std::collections::BTreeMap::new());

/// The last upload of the placed texture at `start` left a held level
/// without tiles. A texture picked by index is uploaded once and then
/// only when its memory is found changed, and its staging buffer goes
/// with the upload: without this the level stayed empty (the texture
/// blurred, or black if no level had tiles) for as long as the title left
/// its memory alone, where a texture refused for want of room is tried
/// again.
pub(crate) fn levels_waiting(start: u64) {
    WAITING.lock().unwrap_or_else(|e| e.into_inner()).insert(start, crate::host::moment());
}

/// Placed textures (by the start of their memory) filled while the runtime
/// was remapping with less than was mapped of them
/// (`crate::texture::fill_unlocked`), whose slots the next texture pass
/// makes due again; and how often in a row that was, which ends it: memory
/// that is shown and cannot be read would be uploaded again every frame.
static SHORT: Mutex<(std::collections::BTreeSet<u64>, std::collections::BTreeMap<u64, u32>)> =
    Mutex::new((std::collections::BTreeSet::new(), std::collections::BTreeMap::new()));
/// Lock-free count of entries in `SHORT.1` so `read_all` takes no lock on the common path.
static SHORT_TRACKED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Fillings in a row of one texture that got less than was mapped, after
/// which its slots wait for the next notice of its memory.
const SHORT_IN_A_ROW: u32 = 8;

/// The placed texture at `start` was filled with less than was mapped.
pub(crate) fn read_short(start: u64) {
    let mut short = SHORT.lock().unwrap_or_else(|e| e.into_inner());
    let times = short.1.entry(start).or_insert(0);
    *times += 1;
    if *times <= SHORT_IN_A_ROW {
        short.0.insert(start);
    }
    SHORT_TRACKED.store(short.1.len(), std::sync::atomic::Ordering::Release);
}

/// The placed texture at `start` was filled with all that was mapped.
pub(crate) fn read_all(start: u64) {
    if SHORT_TRACKED.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return;
    }
    let mut short = SHORT.lock().unwrap_or_else(|e| e.into_inner());
    if short.1.remove(&start).is_some() {
        short.0.remove(&start);
        SHORT_TRACKED.store(short.1.len(), std::sync::atomic::Ordering::Release);
    }
}

/// Title memory by the placed texture views that describe it: per span of
/// memory (its start, its end at full size) the title slots holding a
/// view of a texture that takes exactly that span. A console title need
/// not clear a descriptor when it streams a texture out, so a newer view
/// that cannot be there together with an older one is all that says the
/// older one is stale ([`Rule`] says when that is). Views of one span with
/// different descriptions (the formats of one family, say) are one
/// texture's.
///
/// Spans may overlap: a texture's smallest levels lie at the start of its
/// memory, and a title that holds only those puts the next texture where
/// the larger ones would be (the title: three 512x256 textures
/// of 0x2c000 bytes each whose starts are 0x2000 and 0x4000 apart, all
/// three read by the same frame's draws, run 188). What is there of a
/// texture ends where the next one starts.
/// No host heap is needed, so it is tested without one.
#[derive(Default)]
pub(crate) struct Spans {
    /// When a newer view makes an older one stale.
    rule: Rule,
    by_start: std::collections::BTreeMap<u64, (u64, std::collections::BTreeSet<u32>)>,
    by_slot: std::collections::HashMap<u32, u64>,
    /// The level each slot's view starts at, and where what it is read from
    /// ends ([`Spans::shows`]).
    first: std::collections::HashMap<u32, (u32, u64)>,
    /// The bytes a placed texture takes, by resource description: worked
    /// out once for each (a title writes the views of a few thousand
    /// descriptions, thousands of times a frame).
    sizes: std::collections::HashMap<[u32; 14], Option<u64>>,
}

/// When a view the title writes makes an older view of other memory stale.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Rule {
    /// When it starts where the older one starts: at the same address
    /// with another length, or within the older one's first [`HEAD`]
    /// bytes (or the older within its own). No two textures share the
    /// block of their smallest levels. A view that only reaches into the
    /// address range of an older texture's larger levels says nothing.
    #[default]
    Start,
    /// Whenever their spans at full size overlap (the rule until run
    /// 188, where it made null the slots of textures packed as above:
    /// each view written took its neighbours out of the queue and off the
    /// card, for good). `VICTORY_STALE_TEXTURES=overlap`.
    Overlap,
    /// Never; a view that would be stale under [`Rule::Overlap`] is left
    /// out of the spans instead. `VICTORY_STALE_TEXTURES=0`, as before.
    Never,
}

/// The first bytes of a placed texture that are its own under
/// [`Rule::Start`]: up to the 4 KiB block its smallest levels share, or
/// its entire allocation if smaller (linear material lookups can be
/// only 256 bytes and several disjoint lookups share a page). Of 129
/// pairs of overlapping neighbours in the listings of runs 188 and 189,
/// none starts closer than 0x2000 to the one before it.
const HEAD: u64 = 4096;

impl Spans {
    /// The bytes of title memory a placed texture with the resource
    /// description `desc` takes (`crate::resource::placed_bytes`).
    fn bytes(&mut self, desc: &[u32; 14]) -> Option<u64> {
        if let Some(&known) = self.sizes.get(desc) {
            return known;
        }
        let bytes = crate::resource::placed_bytes(desc);
        self.sizes.insert(*desc, bytes);
        bytes
    }

    /// The starts of the spans that overlap `[start, end)`, each taken to
    /// end where the next one starts: the last span that starts before
    /// `start`, if it reaches past it at full size, and every span that
    /// starts inside.
    fn overlapping(&self, start: u64, end: u64) -> Vec<u64> {
        let before = self
            .by_start
            .range(..start)
            .next_back()
            .filter(|(_, span)| span.0 > start)
            .map(|(at, _)| *at);
        before.into_iter().chain(self.by_start.range(start..end).map(|(at, _)| *at)).collect()
    }

    /// Slot `index` holds a view of a texture in `[start, end)`. `newer`:
    /// the title wrote it now, so the slots whose views cannot be there
    /// with it ([`Rule`]) are stale: they are returned, and forgotten.
    /// Otherwise (a draw made the slot from what it held), and under
    /// [`Rule::Never`], a view that clashes with other spans is left out.
    fn note(&mut self, index: u32, start: u64, end: u64, newer: bool) -> Vec<u32> {
        let same = |span: Option<&(u64, std::collections::BTreeSet<u32>)>| span.is_some_and(|s| s.0 == end);
        if self.by_slot.get(&index) == Some(&start) && same(self.by_start.get(&start)) {
            return Vec::new();
        }
        self.forget(index);
        if end <= start {
            return Vec::new();
        }
        let rule = self.rule;
        let head_end = end.min(start.saturating_add(HEAD));
        // The spans the view cannot be there with.
        let clashing: Vec<u64> = match rule {
            Rule::Start => self
                .by_start
                .range(start.saturating_sub(HEAD - 1)..start.saturating_add(HEAD))
                .filter(|&(at, span)| *at < head_end && start < span.0.min(at.saturating_add(HEAD)))
                .map(|(at, _)| *at)
                .collect(),
            Rule::Overlap | Rule::Never => self.overlapping(start, end),
        };
        let mut stale = Vec::new();
        for at in clashing {
            if at == start && same(self.by_start.get(&at)) {
                continue;
            }
            if !newer || rule == Rule::Never {
                return stale;
            }
            if let Some((old_end, slots)) = self.by_start.remove(&at) {
                // The first of them are said with both spans, to tell a
                // replacement from a neighbour in one launch's log.
                static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 48 {
                    tracing::info!(
                        slot = index,
                        start = format_args!("{start:#x}"),
                        end = format_args!("{end:#x}"),
                        stale_start = format_args!("{at:#x}"),
                        stale_end = format_args!("{old_end:#x}"),
                        stale_slots = slots.len(),
                        rule = ?rule,
                        "a placed texture view makes older views of other memory stale"
                    );
                }
                for slot in slots {
                    self.by_slot.remove(&slot);
                    stale.push(slot);
                }
            }
        }
        self.by_start.entry(start).or_insert_with(|| (end, Default::default())).1.insert(index);
        self.by_slot.insert(index, start);
        stale
    }

    /// The view in slot `index` starts at level `first` of its texture; the
    /// memory of that and the smaller levels ends at `end`.
    fn shows(&mut self, index: u32, first: u32, end: u64) {
        self.first.insert(index, (first, end));
    }

    /// Whether slot `index`'s view is read from memory at or past `start`.
    fn reaches(&self, index: u32, start: u64) -> bool {
        self.first.get(&index).is_none_or(|&(_, end)| end > start)
    }

    /// The lowest level a view of the texture at `start` starts at.
    fn first_viewed(&self, start: u64) -> Option<u32> {
        self.by_start.get(&start)?.1.iter().filter_map(|slot| self.first.get(slot)).map(|&(first, _)| first).min()
    }

    /// The first span that starts inside `[start, end)` past the first
    /// [`HEAD`] bytes of it.
    fn next_start(&self, start: u64, end: u64) -> Option<u64> {
        self.by_start.range(start.saturating_add(HEAD)..end).next().map(|(at, _)| *at)
    }

    /// The slots that hold a view of the texture at `start`.
    fn slots_at(&self, start: u64) -> Vec<u32> {
        self.by_start.get(&start).map(|span| span.1.iter().copied().collect()).unwrap_or_default()
    }

    /// Slot `index` holds no placed texture view any more.
    fn forget(&mut self, index: u32) {
        self.first.remove(&index);
        let Some(start) = self.by_slot.remove(&index) else {
            return;
        };
        if let Some(span) = self.by_start.get_mut(&start) {
            span.1.remove(&index);
            if span.1.is_empty() {
                self.by_start.remove(&start);
            }
        }
    }

    /// The slots whose texture's memory overlaps `[start, end)`.
    fn slots_in(&self, start: u64, end: u64) -> Vec<u32> {
        self.overlapping(start, end)
            .iter()
            .filter_map(|at| self.by_start.get(at))
            .flat_map(|span| span.1.iter().copied())
            .filter(|&slot| self.reaches(slot, start))
            .collect()
    }

    /// The slots of the textures that hold bytes of `[start, end)`, for a
    /// write there: as [`Spans::slots_in`], but when a texture starts at
    /// `start` itself the one before it is left out (it ends where that
    /// one starts, and a request that fills a texture begins at its first
    /// byte: `slots_in` would name its neighbour with every such write).
    fn slots_holding(&self, start: u64, end: u64) -> Vec<u32> {
        if end <= start {
            return Vec::new();
        }
        let before = if self.by_start.contains_key(&start) {
            None
        } else {
            self.by_start.range(..start).next_back().filter(|(_, span)| span.0 > start).map(|(_, span)| span)
        };
        before
            .into_iter()
            .chain(self.by_start.range(start..end).map(|(_, span)| span))
            .flat_map(|span| span.1.iter().copied())
            .filter(|&slot| self.reaches(slot, start))
            .collect()
    }
}

/// Title memory written behind the guards' back whose bytes are there
/// (DirectStorage's reads into physical pages, at the addresses the title
/// has them mapped; `crate::watch::title_memory_written`), since a texture
/// pass last took the ranges ([`page_written`]). Kept apart from
/// [`REMAPPED`] so that what such writes do is counted by itself.
static PAGE_WRITTEN: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
/// Physical-page writes retained specifically for one-shot decoration/ped
/// texture bakes when `VICTORY_PAGE_WRITES` bit 2 is off (the default): normal
/// frames stay free of queue flooding while every bake still sees freshly
/// DirectStorage-streamed texture bytes immediately instead of waiting on
/// `RECHECK_FRAMES`.
static BAKE_PAGE_WRITTEN: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// Since the start: such ranges kept for a pass; ranges dropped because no
/// pass took them; slots of placed textures that held bytes of them when a
/// pass took them; of those, the slots whose texture had been uploaded
/// before the write (out of the queue, or in it after an upload): they are
/// the ones that kept the bytes from before, and the ones made due when
/// `VICTORY_PAGE_WRITES` asks for it.
pub(crate) static PAGE_WRITES: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Frames from the pass that takes a written range to the look at its
/// slots: the levels of one texture arrive in a few requests, and a look
/// two frames on takes those of the next frame with it.
const PAGE_WRITE_AFTER: u64 = 2;

/// The bytes of a write the guards do not see are in title memory `[at,
/// at + len)`: the placed textures there changed with no descriptor
/// written and nothing mapped. Kept for the next texture pass
/// ([`HostHeap::texture_slots_page_written`]), as [`remapped`] keeps its
/// ranges; locks one mutex and calls nothing.
pub(crate) fn page_written(at: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    /// Ranges kept until a pass takes them.
    const MOST: usize = 1 << 15;
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
        return;
    }
    let mut ranges = PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    PAGE_WRITES[0].fetch_add(1, Relaxed);
    if let Some(last) = ranges.last_mut()
        && last.1 == start
    {
        last.1 = end;
        return;
    }
    if ranges.len() >= MOST {
        PAGE_WRITES[1].fetch_add(ranges.len() as u64, Relaxed);
        ranges.clear();
    }
    ranges.push((start, end));
}

/// Recent title memory mappings, unmaps and writes, shared by all view heaps.
static REMAPPED: Mutex<RemapQueue> = Mutex::new(RemapQueue::new());
const REMAP_LIMIT: usize = 1 << 15;

struct RemapQueue {
    ranges: VecDeque<(u64, (u64, u64))>,
    latest: u64,
    evicted: u64,
    published: u64,
}

impl RemapQueue {
    const fn new() -> Self {
        Self {
            ranges: VecDeque::new(),
            latest: 0,
            evicted: 0,
            published: 0,
        }
    }

    /// Coalesce overlapping or touching unpublished ranges until a heap takes
    /// a snapshot of the queue. When full, compact the unpublished suffix
    /// before evicting published history so multi-threaded bursts over the
    /// same texture regions do not force spurious full-heap rescans.
    fn record(&mut self, start: u64, end: u64, limit: usize) -> bool {
        self.latest += 1;
        if limit == 0 {
            self.evicted = self.latest;
            return true;
        }
        if let Some((sequence, (last_start, last_end))) = self.ranges.back_mut()
            && *sequence > self.published
            && start <= *last_end
            && end >= *last_start
        {
            *sequence = self.latest;
            *last_start = (*last_start).min(start);
            *last_end = (*last_end).max(end);
            return false;
        }
        if self.ranges.len() == limit {
            let first_unpub = self.ranges.partition_point(|(seq, _)| *seq <= self.published);
            let unpub_len = self.ranges.len() - first_unpub;
            if unpub_len > 0 {
                let mut unpub: Vec<(u64, u64)> = Vec::with_capacity(unpub_len + 1);
                for (_, range) in self.ranges.drain(first_unpub..) {
                    unpub.push(range);
                }
                unpub.push((start, end));
                join(&mut unpub);
                let needed = first_unpub + unpub.len();
                let mut overflow = false;
                if needed > limit {
                    let drop_n = needed - limit;
                    for _ in 0..drop_n.min(self.ranges.len()) {
                        self.evicted = self.ranges.pop_front().unwrap().0;
                        overflow = true;
                    }
                    let room = limit.saturating_sub(self.ranges.len());
                    if unpub.len() > room {
                        self.evicted = self.latest;
                        overflow = true;
                        let keep_from = unpub.len() - room;
                        unpub.drain(..keep_from);
                    }
                }
                for range in unpub {
                    self.ranges.push_back((self.latest, range));
                }
                return overflow;
            }
            self.evicted = self.ranges.pop_front().unwrap().0;
            self.ranges.push_back((self.latest, (start, end)));
            return true;
        }
        self.ranges.push_back((self.latest, (start, end)));
        false
    }

    /// `None` means the heap missed an evicted range and must rescan.
    fn snapshot(&mut self, cursor: u64) -> Option<Vec<(u64, u64)>> {
        self.published = self.latest;
        if cursor < self.evicted {
            return None;
        }
        let first = self.ranges.partition_point(|(sequence, _)| *sequence <= cursor);
        Some(self.ranges.iter().skip(first).map(|&(_, range)| range).collect())
    }
}

/// The lowest start and the highest end of any span of [`Spans`] so far
/// (the start is `u64::MAX` until there is one): what the runtime does to
/// memory outside is none of the texture pass's business.
static SPANNED: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(u64::MAX),
    std::sync::atomic::AtomicU64::new(0),
];

/// Since the start: slots whose view a newer view of other memory there
/// made stale; ranges of memory noted as mapped, unmapped or written;
/// ranges dropped because no pass took them; slots made due by such
/// ranges; and made slots whose memory was found unmapped (made null).
pub(crate) static STALE: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// When a view the title writes makes older views of other memory stale
/// ([`Rule`]): where it starts in the block of their smallest levels, by
/// default; `VICTORY_STALE_TEXTURES=0`: never, as before;
/// `VICTORY_STALE_TEXTURES=overlap`: wherever their spans overlap, the rule
/// until run 188.
fn stale_rule() -> Rule {
    static RULE: std::sync::OnceLock<Rule> = std::sync::OnceLock::new();
    *RULE.get_or_init(|| match std::env::var("VICTORY_STALE_TEXTURES").as_deref() {
        Ok("0") => Rule::Never,
        Ok("overlap") => Rule::Overlap,
        _ => Rule::Start,
    })
}

/// The runtime mapped or unmapped title memory `[at, at + len)`, or is
/// about to write it through the kernel (`crate::watch`): the placed
/// textures there may have arrived, gone, or changed with no descriptor
/// written. The range is kept for the next texture pass
/// ([`HostHeap::texture_slots_remapped`]). Called with the runtime's own
/// locks held: this locks one mutex of its own and calls nothing.
pub(crate) fn remapped(at: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
        return;
    }
    let mut ranges = REMAPPED.lock().unwrap_or_else(|e| e.into_inner());
    STALE[1].fetch_add(1, Relaxed);
    if ranges.record(start, end, REMAP_LIMIT) {
        STALE[2].fetch_add(1, Relaxed);
    }
}

/// Ranges of memory, those that touch made one (DexNom/VIctory 921d8d3b:
/// several threads map and write, some 5,000 ranges a frame, the same
/// textures' over and over, and each was looked up).
fn join(ranges: &mut Vec<(u64, u64)>) {
    ranges.sort_unstable();
    ranges.dedup_by(|next, last| {
        if next.0 > last.1 {
            return false;
        }
        last.1 = last.1.max(next.1);
        true
    });
}

/// Frames for which a slot a draw read through a table counts as a table's
/// slot ([`HostHeap::tabled`]).
const TABLED_FRAMES: u64 = 240;

/// Frames a write of a table's slot waits in the queue for the draw that
/// reads it, before the slot is taken for one shaders pick by index.
/// Frames as `crate::frame::current` counts them: in its opening cutscene
/// The title begins two or three of them per frame it presents
/// (435 begun in the 353 s of run 52's, for some 140 presented).
const TABLED_GRACE: u64 = 8;

/// Frames for which a record copied into a slot a draw read through a
/// table is left to such a draw ([`HostHeap::copied_tabled`]).
const COPIED_FRAMES: u32 = 8;

/// Frames a record copied into any other slot waits for one, before it is
/// taken for one shaders pick by index ([`HostHeap::copied_wait`]).
const COPIED_GRACE: u64 = 4;

/// In [`HostHeap::tabled`]: a draw read the slot in that frame.
const TABLED_READ: u32 = 1 << 31;

/// Whether a slot's table stamp ([`HostHeap::tabled`]: the frame a draw's
/// table last showed it, plus one, in 31 bits; 0 never) is later than frame
/// `cutoff`, seen from frame `frame`. A stamp without [`TABLED_READ`] counts
/// too (a table showed the slot; whether the shader read it then is not
/// known): the answer errs toward "used". For slot eviction
/// (`crate::resource::slot_evict`; memory stack by skornuta,
/// skornuta/victory-memory-stack 57fb136, GPL-3.0).
pub(crate) fn seen_since(stamp: u32, cutoff: u64, frame: u64) -> bool {
    let stamp = stamp & !TABLED_READ;
    if stamp == 0 {
        return false;
    }
    let mask = !TABLED_READ;
    let now = (frame as u32).wrapping_add(1) & mask;
    let cut = (cutoff as u32).wrapping_add(1) & mask;
    // Ages back from now, in the stamps' 31 bits.
    let age = now.wrapping_sub(stamp) & mask;
    let limit = now.wrapping_sub(cut) & mask;
    age < limit
}

/// Since the start: writes of texture views into slots that count as a
/// table's (due later), and slots that left the queue because a draw read
/// them through a table; of the latter, those a draw read again in the
/// frame of their first read ([`tabled_reread`]).
pub(crate) static TABLED_WRITES: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether slots draws read through tables leave the queue of textures
/// picked by index; `VICTORY_TABLED_TEXTURES=1` keeps them in it as
/// before.
fn tabled_out() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLED_TEXTURES").is_none_or(|v| v != "1"))
}

/// Whether a table read of a slot the queue holds leaves it out also when
/// the slot was read through a table before in the same frame
/// (`VICTORY_TABLED_REREAD=1`; off: once a frame, as before).
///
/// A slot leaves the queue at its first table read of a frame only. The
/// title rewrites tables' slots while it records (a table per draw), so a
/// slot written after that read waits in the queue `TABLED_GRACE` frames
/// for a draw, and the draws that read it in the same frame do not take it
/// out: the pass takes it 8 frames later and finds it uploaded by those
/// draws, or nothing to do (17,000-58,000 slots in 5 s of a cutscene,
/// coolfox-20261126-223059; analysis 6.6). On, such a read takes it out
/// (asked by the queue's marks: needs `VICTORY_QUEUE_MARKS` on), and the
/// draw's gate for records it told of already (`Listed::tabled`) lets a
/// slot the queue holds through. Off by default: what a shader that picks
/// such a slot by index sees then comes from the draw's making of it, not
/// the pass's 8 frames later (a candidate of the flicker at scene loads,
/// analysis 6.12).
pub(crate) fn tabled_reread() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLED_REREAD").is_some_and(|v| v == "1"))
}

/// What the queue of textures picked by index knows of a title slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Waiting {
    /// The frame from which the slot is due.
    due: u64,
    /// The frame it was written in.
    written: u64,
    /// Which write of the queue put it here: the pass hands it back with
    /// what it did, so a slot written again meanwhile stays as written.
    write: u64,
    /// Looks in a row that found nothing to upload (its memory not mapped,
    /// or no more of it than at the last upload).
    looks: u8,
    /// Bytes of its memory that were mapped when it was last uploaded
    /// without all of it there; 0: not uploaded yet.
    mapped: u64,
    /// For a slot uploaded whole and looked at again
    /// ([`TextureQueue::recheck`]): where its memory is (address, bytes),
    /// the fingerprint it had at the upload, how many looks found it
    /// unchanged, and the frame of the upload. A fingerprint of 0: none.
    checked: (u64, u64, u64, u8, u64),
}

/// Which title slots the queue of textures picked by index holds, readable
/// without its lock: for each slot the write number of its entry (0: none).
/// Changed only by the queue itself, under its lock; read without it by the
/// places that would change nothing if they took it: a slot's record noted
/// that takes out a slot the queue does not hold, or keeps one it holds
/// (`seen`); a table read or a stale view that takes out a slot it does not
/// hold. Whoever reads a mark while the queue changes it sees the slot as
/// it was just before or just after: as if it had taken the lock a moment
/// earlier or later, which it may always have done.
///
/// The recording threads, the heaps' records thread and the draws note
/// every slot record they make here: the line split by place (18ff932) says
/// how many of the lock's takings changed nothing, and how long everyone
/// waited for it (33-44 s of other threads in a run of 150 s before, against
/// 3.8-5.2 s of the pass: coolfox-20261126-232343, -233017).
/// `VICTORY_QUEUE_MARKS=0`: the lock is taken every time, as before.
#[derive(Default)]
pub(crate) struct QueueMarks(Box<[std::sync::atomic::AtomicU64]>);

impl QueueMarks {
    fn new(count: usize) -> Self {
        QueueMarks((0..count).map(|_| std::sync::atomic::AtomicU64::new(0)).collect())
    }

    /// Under the queue's lock: slot `index` holds the entry of write
    /// `write` (0: none).
    fn set(&self, index: u32, write: u64) {
        if let Some(mark) = self.0.get(index as usize) {
            mark.store(write, std::sync::atomic::Ordering::Release);
        }
    }

    /// The write of slot `index`'s entry (0: none); `None`: not known here
    /// (past the marks), the queue knows.
    fn get(&self, index: u32) -> Option<u64> {
        Some(self.0.get(index as usize)?.load(std::sync::atomic::Ordering::Acquire))
    }
}

/// Whether the queue's marks ([`QueueMarks`]) spare its lock
/// (`VICTORY_QUEUE_MARKS=0`: not).
fn queue_marks() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUEUE_MARKS").is_none_or(|v| v != "0"))
}

/// The queue's lock was not taken at place `site` (`super::queue_site`), as
/// nothing would have changed: counted in `super::QUEUE_LOCK`, by the
/// thread in batches (these happen hundreds of thousands of times in five
/// seconds, on many threads at once).
fn not_taken(site: usize) {
    use super::queue_site::COUNT;
    const BATCH: u32 = 64;
    thread_local! {
        static NOT_TAKEN: std::cell::Cell<[u32; COUNT]> = const { std::cell::Cell::new([0; COUNT]) };
    }
    NOT_TAKEN.with(|n| {
        let mut counts = n.get();
        counts[site] += 1;
        if counts[site] >= BATCH {
            super::QUEUE_LOCK[3][site].fetch_add(u64::from(counts[site]), std::sync::atomic::Ordering::Relaxed);
            counts[site] = 0;
        }
        n.set(counts);
    });
}

/// Whether a slot's record of a texture object the host renders to or writes
/// (a target, depth or unordered access texture: not `resource::title_fills`)
/// is queued for the pass over textures picked by index, as any texture
/// (`VICTORY_QUEUE_HOST_TEXTURES=0`: it is not; the slot leaves the queue as
/// a buffer view's would).
///
/// The pass takes such a slot and finds nothing to bring up to date: it
/// neither makes nor uploads anything for it, and takes it out
/// (`draw.rs` `heap_textures`, the first of its "nothing to bring up to
/// date"). The title writes such views into its tables' slots every frame,
/// so they are queued again and again, take the queue's lock, and stand
/// among the slots due (58,978 of 90,699 slots the pass took in 5 s of a
/// cutscene found nothing to do, coolfox-20261126-233017 18:02:23; the line
/// of 18ff932 says how many of those were such views). Off by default: the
/// slots due are fewer, so a pass reaches others sooner, the catch-up budget
/// (`VICTORY_TEXTURE_CATCHUP`, by the count due) starts less often, and a
/// bake's pass is asked less often (the queue's write count).
pub(crate) fn queue_host_textures() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUEUE_HOST_TEXTURES").is_none_or(|v| v != "0"))
}

/// Records of textures the host writes left out of the queue
/// ([`queue_host_textures`]) since the start, counted by each thread in
/// batches.
pub(crate) static HOST_TEXTURES_LEFT_OUT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn host_texture_left_out() {
    const BATCH: u32 = 64;
    thread_local! {
        static N: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }
    N.with(|n| {
        let now = n.get() + 1;
        if now >= BATCH {
            HOST_TEXTURES_LEFT_OUT.fetch_add(u64::from(now), std::sync::atomic::Ordering::Relaxed);
            n.set(0);
        } else {
            n.set(now);
        }
    });
}

/// The queue of title slots whose texture view waits to be brought up to
/// date for shaders that pick textures by index: which are due, and in
/// which order (no host heap needed, so it is tested without one).
#[derive(Default)]
pub(crate) struct TextureQueue {
    slots: std::collections::BTreeMap<u32, Waiting>,
    /// Secondary index ordered by `(due_frame, slot_index)` so
    /// [`TextureQueue::due_and_census`] visits only slots with `due <= frame`
    /// instead of scanning all queued entries under the mutex.
    by_due: std::collections::BTreeSet<(u64, u32)>,
    /// Incremental census counters matching `census`: `[waiting_memory, partly, recheck]`.
    census_counts: [u64; 3],
    writes: u64,
    /// Slots held back because the card had no room for the host copy
    /// they need ([`TextureQueue::hold`]), each with the write it was
    /// held as.
    held: std::collections::BTreeMap<u32, u64>,
    /// Shared flag reflecting `!self.held.is_empty()` for lock-free
    /// `texture_slots_room` checks.
    has_held: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// What `slots` holds, for reading without the lock (the host heap
    /// keeps the same; none in tests made without a heap).
    marks: std::sync::Arc<QueueMarks>,
}

impl TextureQueue {
    /// An empty queue whose marks are `marks`.
    #[cfg(test)]
    fn with_marks(marks: std::sync::Arc<QueueMarks>) -> Self {
        TextureQueue { marks, ..Default::default() }
    }

    /// An empty queue sharing `marks` and `has_held` with its [`HostHeap`].
    fn with_marks_and_held(
        marks: std::sync::Arc<QueueMarks>,
        has_held: std::sync::Arc<std::sync::atomic::AtomicBool>,
    ) -> Self {
        TextureQueue { marks, has_held, ..Default::default() }
    }

    #[inline]
    fn census_bucket(w: &Waiting) -> Option<usize> {
        if w.mapped > 0 {
            Some(1)
        } else if w.checked.2 != 0 {
            Some(2)
        } else if w.looks > 0 {
            Some(0)
        } else {
            None
        }
    }

    #[inline]
    fn add_census(&mut self, w: &Waiting) {
        if let Some(bucket) = Self::census_bucket(w) {
            self.census_counts[bucket] += 1;
        }
    }

    #[inline]
    fn sub_census(&mut self, w: &Waiting) {
        if let Some(bucket) = Self::census_bucket(w) {
            self.census_counts[bucket] = self.census_counts[bucket].saturating_sub(1);
        }
    }

    #[inline]
    fn sync_has_held(&self) {
        self.has_held.store(!self.held.is_empty(), std::sync::atomic::Ordering::Release);
    }

    /// Slot `index` holds `waiting` now.
    fn put(&mut self, index: u32, waiting: Waiting) {
        self.marks.set(index, waiting.write);
        if let Some(old) = self.slots.insert(index, waiting) {
            self.by_due.remove(&(old.due, index));
            self.sub_census(&old);
        }
        self.by_due.insert((waiting.due, index));
        self.add_census(&waiting);
        if self.held.remove(&index).is_some() {
            self.sync_has_held();
        }
    }

    /// Slot `index` leaves the queue; whether it was there.
    fn take_out(&mut self, index: u32) -> bool {
        if let Some(old) = self.slots.remove(&index) {
            self.by_due.remove(&(old.due, index));
            self.sub_census(&old);
            self.marks.set(index, 0);
            if self.held.remove(&index).is_some() {
                self.sync_has_held();
            }
            true
        } else {
            false
        }
    }

    /// Mutates slot `index` in place if its write number still matches `write`,
    /// keeping `by_due` and `census_counts` synchronized in O(log N).
    fn update_same(&mut self, index: u32, write: u64, f: impl FnOnce(&mut Waiting)) -> bool {
        let Some(w) = self.slots.get_mut(&index).filter(|w| w.write == write) else {
            return false;
        };
        let old_due = w.due;
        let old_bucket = Self::census_bucket(w);
        f(w);
        let new_due = w.due;
        let new_bucket = Self::census_bucket(w);
        if new_due != old_due {
            self.by_due.remove(&(old_due, index));
            self.by_due.insert((new_due, index));
        }
        if new_bucket != old_bucket {
            if let Some(b) = old_bucket {
                self.census_counts[b] = self.census_counts[b].saturating_sub(1);
            }
            if let Some(b) = new_bucket {
                self.census_counts[b] += 1;
            }
        }
        true
    }

    /// A texture view was written into slot `index` in `frame`, due from
    /// frame `due`. `seen`: it was not written, a draw or the pass made
    /// the host slot from a view the queue may hold already, which then
    /// stays as it is.
    fn written(&mut self, index: u32, frame: u64, due: u64, seen: bool) {
        if seen && self.slots.contains_key(&index) {
            return;
        }
        self.writes += 1;
        let write = self.writes;
        self.put(index, Waiting { due, written: frame, write, looks: 0, mapped: 0, checked: (0, 0, 0, 0, 0) });
    }

    fn remove(&mut self, index: u32) {
        self.take_out(index);
    }

    /// Up to `max` slots due at `frame`, each with its write number, in
    /// the order to serve them:
    /// - first the ones looked at before (their memory was not mapped, or
    ///   only part of it): the look is a query, and memory that has
    ///   arrived since is what the title streamed in last;
    /// - then the others, the newest write first and the oldest next, in
    ///   turns: slot order served the low slots of a backlog of
    ///   25,000-40,000 while the textures of the shot on screen waited
    ///   (run 52: 98% of the drawn pixels had no colour texture in the
    ///   first 3D frames).
    #[cfg(test)]
    fn due(&self, frame: u64, max: usize) -> Vec<(u32, u64)> {
        let (due, _) = self.due_and_census(frame);
        due.order(max)
    }

    /// [`TextureQueue::due`]'s slots, not in order yet, and `census`, touching
    /// only entries with `due <= frame` via `by_due` while reading non-due
    /// counts in O(1) from `census_counts`. Ordering runs after the mutex is dropped
    /// ([`Due::order`]).
    fn due_and_census(&self, frame: u64) -> (Due, [u64; 6]) {
        let mut due = Due::default();
        let mut c = [
            self.slots.len() as u64,
            0,
            self.census_counts[0],
            self.census_counts[1],
            0,
            self.census_counts[2],
        ];
        for &(_, index) in self.by_due.range(..=(frame, u32::MAX)) {
            let Some(w) = self.slots.get(&index) else {
                continue;
            };
            let again = w.checked.2 != 0;
            c[1] += 1;
            if !again {
                c[4] = c[4].max(frame.saturating_sub(w.written));
            }
            if w.looks > 0 || w.mapped > 0 {
                // (Only these can wait for a look again: `recheck`
                // leaves a look, `partly` some bytes mapped.)
                due.again.push((w.written, index, w.write, Some(w.checked).filter(|c| c.2 != 0)));
            } else {
                due.fresh.push((w.written, index, w.write));
            }
        }
        (due, c)
    }
}

/// What [`TextureQueue::recheck`] noted of a slot uploaded whole: where its
/// memory is (address, bytes), its fingerprint, the looks that found it
/// unchanged, the frame of the upload.
pub(crate) type Checked = (u64, u64, u64, u8, u64);

/// What the pass over textures picked by index found of a slot it took, as
/// told to the queue ([`HostHeap::texture_slots_told`]).
#[derive(Clone, Copy, Debug)]
pub(crate) enum Told {
    /// Up to date ([`HostHeap::texture_slot_done`]): due again from frame
    /// `.0` with `.1` bytes of its memory there, or not until written.
    Done(Option<(u64, u64)>),
    /// Uploaded whole, looked at again ([`HostHeap::texture_slot_recheck`]):
    /// from frame, memory (address, bytes), fingerprint, looks, upload frame.
    Recheck(u64, (u64, u64), u64, u8, u64),
    /// Nothing to upload now ([`HostHeap::texture_slot_later`]): frame, most.
    Later(u64, u64),
    /// No room on the card ([`HostHeap::texture_slot_held`]): until frame.
    Held(u64),
}

/// The slots due, taken from the queue ([`TextureQueue::due_and_census`]):
/// (frame written, slot, write number) of those looked at before, with what
/// [`TextureQueue::checked`] says of them, and of the others.
#[derive(Default)]
struct Due {
    again: Vec<(u64, u32, u64, Option<Checked>)>,
    fresh: Vec<(u64, u32, u64)>,
}

impl Due {
    /// Up to `max` of them, in the order [`TextureQueue::due`] serves them.
    #[cfg(test)]
    fn order(self, max: usize) -> Vec<(u32, u64)> {
        self.ordered(max).0
    }

    /// [`Due::order`], and beside it what [`TextureQueue::checked`] said of
    /// each when they were taken.
    fn ordered(self, max: usize) -> (Vec<(u32, u64)>, Vec<Option<Checked>>) {
        let Due { mut again, mut fresh } = self;
        // By the number of the write, counted over the run.
        again.sort_unstable_by(|a, b| b.2.cmp(&a.2));
        fresh.sort_unstable_by(|a, b| b.2.cmp(&a.2));
        let mut order: Vec<(u32, u64)> = again.iter().map(|&(_, index, write, _)| (index, write)).collect();
        let mut known: Vec<Option<Checked>> = again.iter().map(|a| a.3).collect();
        let (mut new, mut old) = (0, fresh.len());
        while new < old && order.len() < max {
            order.push((fresh[new].1, fresh[new].2));
            new += 1;
            if new < old && order.len() < max {
                old -= 1;
                order.push((fresh[old].1, fresh[old].2));
            }
        }
        order.truncate(max);
        known.resize(order.len(), None);
        (order, known)
    }
}

impl TextureQueue {
    /// Slot `index` is up to date: out of the queue until written again.
    fn done(&mut self, index: u32, write: u64) {
        if self.slots.get(&index).is_some_and(|w| w.write == write) {
            self.take_out(index);
        }
    }

    /// Nothing to upload at slot `index` now: looked at again after 1, 2,
    /// 4, ... frames, at most `most`.
    fn later(&mut self, index: u32, write: u64, frame: u64, most: u64) {
        self.update_same(index, write, |w| {
            // A whole-upload fingerprint cannot survive a later look unchanged.
            w.checked = Default::default();
            w.due = frame + (1u64 << w.looks.min(16)).min(most.max(1));
            w.looks = w.looks.saturating_add(1);
        });
    }

    /// The card has no room for the host copy slot `index` needs: it is
    /// not handed out again before frame `due`, or before the card has
    /// room again ([`TextureQueue::room`]). Nothing else of it changes: it
    /// is not a slot "waiting for its memory", and when it is due it has
    /// its old place among the slots never looked at. (It stayed due, so
    /// every pass on a full card looked at the same few hundred slots
    /// again and stopped there, and the slots behind them were never
    /// reached: the ones whose host copy exists and only wants bringing up
    /// to date, and the ones whose memory went, which is what lets host
    /// copies go and makes room.)
    fn hold(&mut self, index: u32, write: u64, due: u64) {
        if self.update_same(index, write, |w| {
            w.due = w.due.max(due);
        }) {
            self.held.insert(index, write);
            self.sync_has_held();
        }
    }

    /// The card has room again at `frame`: the slots held back for lack of
    /// it are due now. Returns how many were held back.
    fn room(&mut self, frame: u64) -> usize {
        let held = std::mem::take(&mut self.held);
        self.sync_has_held();
        let mut back = 0;
        for (index, write) in held {
            if self.update_same(index, write, |w| {
                w.due = w.due.min(frame);
            }) {
                back += 1;
            }
        }
        back
    }

    /// Slot `index` was uploaded with `mapped` bytes of its memory there,
    /// not all of it: looked at again from frame `due`.
    fn partly(&mut self, index: u32, write: u64, due: u64, mapped: u64) {
        self.update_same(index, write, |w| {
            // A whole-upload fingerprint cannot describe a partial upload.
            w.checked = Default::default();
            (w.due, w.looks, w.mapped) = (due, 0, mapped.max(1));
        });
    }

    /// Slot `index` was uploaded whole from memory `at` (address, bytes)
    /// with fingerprint `print`: looked at again from frame `due`, for a
    /// title that fills a texture's memory after it wrote the view (the
    /// `looks`-th such look; `uploaded` is the upload's frame).
    #[allow(clippy::too_many_arguments)]
    fn recheck(&mut self, index: u32, write: u64, due: u64, at: (u64, u64), print: u64, looks: u8, uploaded: u64) {
        self.update_same(index, write, |w| {
            (w.due, w.looks, w.mapped) = (due, 1, 0);
            w.checked = (at.0, at.1, print, looks, uploaded);
        });
    }

    /// What [`TextureQueue::recheck`] noted of slot `index`, if it is
    /// waiting for such a look.
    fn checked(&self, index: u32) -> Option<(u64, u64, u64, u8, u64)> {
        self.slots.get(&index).map(|w| w.checked).filter(|c| c.2 != 0)
    }

    /// The memory slot `index`'s texture lies in was mapped, unmapped or
    /// written in `frame`: the slot is looked at from frame `due` as one
    /// written now, whatever was known of it (a pass at work on it does
    /// not take it out).
    fn changed(&mut self, index: u32, frame: u64, due: u64) {
        self.writes += 1;
        let write = self.writes;
        let due = self.slots.get(&index).map_or(due, |w| w.due.min(due));
        self.put(index, Waiting { due, written: frame, write, looks: 0, mapped: 0, checked: (0, 0, 0, 0, 0) });
    }

    /// Bytes of slot `index`'s memory that were mapped at its last upload
    /// (0: not uploaded, or all of it was).
    fn mapped(&self, index: u32) -> u64 {
        self.slots.get(&index).map_or(0, |w| w.mapped)
    }

    /// For the frame line (made with the slots due, by
    /// [`TextureQueue::due_and_census`]): slots in the queue; of them due at `frame`;
    /// waiting for their memory (looked at, never uploaded); uploaded in
    /// part; the frames the oldest due one not uploaded yet has waited
    /// since its write; and the slots uploaded whole that wait for a look
    /// again ([`TextureQueue::recheck`]). (Those were counted as waiting
    /// for their memory, and their writes as the oldest: 19,023 of a
    /// cutscene's 19,277 "waiting for their memory" were such slots,
    /// coolfox-20261126-223059 17:02:04, where 1,700 looks in all had found
    /// memory not there.)
    #[cfg(test)]
    fn census(&self, frame: u64) -> [u64; 6] {
        let mut c = [self.slots.len() as u64, 0, 0, 0, 0, 0];
        for w in self.slots.values() {
            let again = w.checked.2 != 0;
            if w.mapped > 0 {
                c[3] += 1;
            } else if again {
                c[5] += 1;
            } else if w.looks > 0 {
                c[2] += 1;
            }
            if w.due <= frame {
                c[1] += 1;
                if !again {
                    c[4] = c[4].max(frame.saturating_sub(w.written));
                }
            }
        }
        c
    }

    /// The pass serves slot `index` (as handed out with `write`) in
    /// `frame`: if it was not served before (not uploaded in part, not
    /// waiting for a look again), counted in [`SERVED`]: at its first look,
    /// by the frames it was due and not taken; after looks that found its
    /// memory not there, by the frames since its write.
    fn note_served(&self, index: u32, write: u64, frame: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(w) = self.slots.get(&index).filter(|w| w.write == write) else {
            return;
        };
        if w.mapped > 0 || w.checked.2 != 0 {
            return;
        }
        let (which, frames) = if w.looks == 0 {
            (0, frame.saturating_sub(w.due.max(w.written)))
        } else {
            (3, frame.saturating_sub(w.written))
        };
        SERVED[which].fetch_add(1, Relaxed);
        SERVED[which + 1].fetch_add(frames, Relaxed);
        SERVED[which + 2].fetch_max(frames, Relaxed);
    }
}

/// Slots of textures picked by index the pass served for the first time,
/// since the last 5-second line: at their first look, with the frames they
/// had been due before the pass took them (in all, and the most); after
/// looks that found their memory not there, with the frames since their
/// write (in all, and the most). ([`TextureQueue::note_served`].)
pub(crate) static SERVED: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

fn is_rtas_desc(desc: Option<[u32; 10]>) -> bool {
    desc.is_some_and(|d| d[1] == D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32)
}

fn is_rtas_srv(view: &View) -> bool {
    matches!(view, View::Shader(_, desc) if is_rtas_desc(*desc))
}

/// Whether `view` is of a texture the title may fill itself: a texture it
/// placed in memory, or a texture object.
pub(crate) fn is_texture_view(view: &View) -> bool {
    match view {
        View::Placed(false, resource, _) => resource[0] != 1,
        View::Shader(r, desc) => {
            !is_rtas_desc(*desc)
                && crate::resource::buffer_bytes(*r as crate::object::This).is_none()
        }
        _ => false,
    }
}

/// FirstElement is a 64-bit dword index. Only NumElements can be shortened.
#[derive(Clone, Copy)]
struct RawRange {
    first: u64,
    elements: u32,
}

/// Why a request lost part of its range, for the counters below.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cut {
    /// The start is at a position with no complete dword left.
    Past,
    /// The buffer width or the 32-bit element count shortened the view.
    Length,
    /// The title named less than a dword: one element, as before this guard.
    Short,
    /// The start is not on the 16 bytes a raw view needs.
    Unaligned,
}

fn raw_range(size: u64, offset: u64, len: u64) -> (Option<RawRange>, Option<Cut>) {
    let words = size / 4;
    if !offset.is_multiple_of(16) {
        return (None, Some(Cut::Unaligned));
    }
    let asked = offset / 4;
    if asked >= words {
        return (None, Some(Cut::Past));
    }
    let avail = words - asked;
    // A length under a dword made one element before this guard. The floor is
    // kept because nothing was gathered about why the title would ask for less
    // than a dword; the buffer's end still caps it.
    let want = (len / 4).max(1);
    let elements = want.min(avail).min(u64::from(u32::MAX));
    let cut = if elements < want {
        Some(Cut::Length)
    } else if len < 4 {
        Some(Cut::Short)
    } else {
        None
    };
    (
        Some(RawRange {
            first: asked,
            elements: elements as u32,
        }),
        cut,
    )
}

// Since launch, in Cut order: past the end, shortened, sub-dword, unaligned.
static RAW_SRV_CUTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static RAW_UAV_CUTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub(crate) fn raw_view_counts() -> [[u64; 4]; 2] {
    [&RAW_SRV_CUTS, &RAW_UAV_CUTS].map(|cuts| cuts.each_ref().map(|n| n.load(Ordering::Relaxed)))
}

fn raw_view_range(
    buffer: &ID3D12Resource,
    offset: u64,
    len: u64,
    counts: &[AtomicU64; 4],
) -> Option<RawRange> {
    if !raw_view_clamp() {
        return Some(RawRange {
            first: offset / 4,
            elements: (len / 4).clamp(1, u64::from(u32::MAX)) as u32,
        });
    }
    // SAFETY: buffer is a live resource.
    let size = unsafe { buffer.GetDesc() }.Width;
    let (range, cut) = raw_range(size, offset, len);
    if let Some(cut) = cut {
        counts[cut as usize].fetch_add(1, Ordering::Relaxed);
    }
    range
}

/// Buffer views left null because the host would refuse them
/// ([`buffer_view_ok`]), since the start.
pub(crate) static REFUSED_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the host device is gone, and why (the first time it is asked
/// after that): for passes that make many views, to name the one that did
/// it.
pub(crate) fn device_removed() -> Option<String> {
    let host = host()?;
    // SAFETY: a plain query.
    let reason = unsafe { host.device.GetDeviceRemovedReason() };
    reason.err().map(|e| e.to_string())
}

/// Writes of title view-heap slots with a placed texture view and with a
/// view of a texture object, since the start (diagnostic counts).
pub(crate) static PLACED_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static OBJECT_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Bytes per element and typed integer format bits of a buffer view, decoded
/// in a single pass over the view descriptor; `(None, 0)` if not a buffer view.
fn view_stride_and_kind(view: &View) -> (Option<u32>, u32) {
    use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
    let Some((stride, raw, format)) = view_elements(view) else {
        return (None, 0);
    };
    let bytes = if stride > 0 {
        stride
    } else if raw {
        1
    } else {
        crate::resource::element(format).map_or(0, |(bytes, _)| bytes as u32)
    };
    let kind = if stride == 0 && !raw {
        match format {
            3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62 => VIEW_INTEGER,
            4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => VIEW_INTEGER | VIEW_SIGNED,
            _ => 0,
        }
    } else {
        0
    };
    (Some(bytes), kind)
}

/// Packed [`victory_shader::emit::SLOT_STRIDES`] word for `view`.
fn view_stride_word(view: &View) -> u32 {
    let (stride, kind) = view_stride_and_kind(view);
    stride.unwrap_or(0) | kind
}

#[cfg(test)]
fn view_stride(view: &View) -> Option<u32> {
    view_stride_and_kind(view).0
}

#[cfg(test)]
fn view_kind(view: &View) -> u32 {
    view_stride_and_kind(view).1
}

/// A buffer view's structure stride, whether it is raw, and its format;
/// `None` if `view` is not a buffer view.
fn view_elements(view: &View) -> Option<(u32, bool, u32)> {
    const BUFFER: u32 = 1;
    let (words, unordered): (&[u32; 10], bool) = match view {
        View::Shader(_, Some(d)) if d[1] == BUFFER => (d, false),
        View::Unordered(_, _, Some(d)) if d[1] == BUFFER => (d, true),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => {
            (d[..10].try_into().ok()?, *unordered)
        }
        _ => return None,
    };
    // SAFETY: buffer views' union members.
    Some(unsafe {
        if unordered {
            let d = uav_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0, d.Format.0 as u32)
        } else {
            let d = srv_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0, d.Format.0 as u32)
        }
    })
}

/// Whether a buffer view that begins `offset` bytes into its host copy begins
/// where no host view can: raw views begin on 16 bytes, others on a multiple
/// of their elements (`stride` of a structured one, which is made raw where it
/// can be, `element` of a typed one). The console's begin on any dword, and
/// the title puts parameter blocks at ring positions: a raw view of 128 bytes
/// at 8 (the colour table bakes'), structured ones of elements that are no
/// divisor of their place (the culling's 456-byte constants). Such a view gets
/// a copy of its own bytes ([`crate::shadow::exact`]). (A typed view of
/// 12-byte elements at a multiple of 16 that is none of 12 is one of them: it
/// was passed over, and stayed null.)
fn off_elements(offset: u64, stride: u32, raw: bool, element: u64) -> bool {
    if raw {
        !offset.is_multiple_of(16)
    } else if stride > 0 {
        !offset.is_multiple_of(16) && !offset.is_multiple_of(u64::from(stride))
    } else {
        element > 0 && !offset.is_multiple_of(element)
    }
}

/// Whether `view` has a raw twin when its host slot is made ([`raw_twins`]):
/// a buffer view or a constant buffer's.
fn twinned(view: &View) -> bool {
    matches!(view, View::Constant(..)) || view_elements(view).is_some()
}

/// Whether views off their copy's elements get a copy of their own bytes. On by
/// default; `VICTORY_VIEW_BYTES=0` leaves them null, as before.
fn view_bytes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_BYTES").is_none_or(|v| v != "0"))
}

/// The copy the buffer view of `[start, start + len)` is made on: `shadow`, the one
/// its buffer has, or one of the view's own bytes ([`off_elements`]).
fn view_home(
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    start: u64,
    len: u64,
    (stride, raw, format): (u32, bool, u32),
) -> std::sync::Arc<crate::shadow::Shadow> {
    let Some(offset) = shadow.offset_in(start).map(|_| shadow.offset(start)) else {
        return shadow;
    };
    if !view_bytes() {
        return shadow;
    }
    let element = crate::resource::element(format).map_or(0, |(bytes, _)| bytes);
    if !off_elements(offset, stride, raw, element) {
        return shadow;
    }
    crate::shadow::exact(start, len).unwrap_or(shadow)
}

/// For device-removed reports: what the slots of the title's view heap that
/// the words of user data may name hold now ([`crate::host::indirects`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn describe_slots(words: &[u32]) -> Vec<(usize, u32, String)> {
    super::with_view_heap(|host| {
        crate::host::indirects::slots(words, host.count, 6)
            .into_iter()
            .take(24)
            .map(|(word, slot)| (word, slot, host.describe_slot(slot).unwrap_or_default()))
            .collect()
    })
    .unwrap_or_default()
}

/// For `crate::book`: the bytes of up to `n` descriptors of the view heap from
/// slot `at` on (from the first twin on, where `at` lies before it and past
/// the others), as the card's heap has them: the first slot, the bytes, and
/// the slot behind the last one worth reading.
#[cfg(feature = "diagnostics")]
pub(crate) fn shown_bytes(at: u32, n: u32) -> Option<(u32, Vec<u8>, u32)> {
    super::with_view_heap(|host| {
        let own = host.count + host.dynamic;
        let end = if host.raw == 0 { own } else { host.raw + own };
        let at = if at >= own && at < host.raw { host.raw } else { at };
        let stop = if at < own { own } else { end };
        let n = n.min(stop.saturating_sub(at));
        if n == 0 || host.step != 32 {
            return None;
        }
        let mut bytes = vec![0u8; n as usize * 32];
        crate::host::read_into(host.cpu(at).ptr as *const u8, &mut bytes).then_some((at, bytes, end))
    })?
}

/// For `crate::book`: what our books say of a slot of the view heap.
#[cfg(feature = "diagnostics")]
pub(crate) fn slot_story(slot: u32) -> String {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::core::Interface;
    super::with_view_heap(|host| {
        let (index, twin) = if host.raw != 0 && slot >= host.raw { (slot - host.raw, true) } else { (slot, false) };
        let mut text = if index < host.count {
            format!("title slot {index}, made from {}", host.describe_slot(index).unwrap_or_default())
        } else {
            let taken = host
                .next
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_taken((index - host.count) as usize);
            format!("dynamic slot {} (taken {taken:?})", index - host.count)
        };
        if twin {
            let made = host.twins.get(index as usize).map(|t| t.load(Relaxed));
            text.push_str(&format!(", its raw twin (made {made:?})"));
        }
        if let Some(at) = host.written.get(slot as usize) {
            text.push_str(&format!(", written last at {:.1} s", f64::from(at.load(Relaxed)) / 1e3));
        }
        let before = BEFORE.lock().unwrap_or_else(|e| e.into_inner()).get(&index).copied();
        if let Some((was, at, (started, finished), by)) = before {
            let what = match view_at(was as u32, (was >> 32) as u32) {
                _ if was == 0 => "nothing (or the neutral texture)".into(),
                None => "a view that is gone".into(),
                Some(view) => format!("{view:?}").chars().take(160).collect::<String>(),
            };
            text.push_str(&format!(
                ", changed ({by}) at {:.3} s with submissions {started} begun and {finished} finished, showed before: {what}",
                at as f64 / 1e3
            ));
        }
        let kept = host.kept_in(index);
        match kept {
            None => text.push_str(", holds nothing"),
            Some(resource) => {
                // SAFETY: a resource the slot holds.
                let d = unsafe { resource.GetDesc() };
                let gpu = if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
                    // SAFETY: as above.
                    unsafe { resource.GetGPUVirtualAddress() }
                } else {
                    0
                };
                text.push_str(&format!(
                    ", holds {:#x}: dimension {} {}x{}x{} levels {} f{} at {gpu:#x}, {} references",
                    resource.as_raw() as usize,
                    d.Dimension.0,
                    d.Width,
                    d.Height,
                    d.DepthOrArraySize,
                    d.MipLevels,
                    d.Format.0,
                    crate::host::references(&resource)
                ));
            }
        }
        text
    })
    .unwrap_or_default()
}

/// Host heaps' GPU ranges (start, bytes, bytes per slot, sampler), for
/// device-removed reports: a shader indexing a heap past its end faults.
static GPU_RANGES: Mutex<Vec<(u64, u64, u64, bool)>> = Mutex::new(Vec::new());

/// For device-removed reports: where host GPU address `va` lies against
/// the host descriptor heaps.
pub(crate) fn near_heaps(va: u64) -> String {
    let ranges = GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    for &(start, bytes, step, sampler) in ranges.iter() {
        let kind = if sampler { "sampler" } else { "view" };
        let place = if va < start {
            format!("{:#x} below", start - va)
        } else if va < start + bytes {
            format!("inside, slot {}", (va - start) / step)
        } else {
            format!("{:#x} past its end (slot {})", va - start - bytes, (va - start) / step)
        };
        text.push_str(&format!("; {kind} heap {start:#x}+{bytes:#x}: {place}"));
    }
    text
}

/// The host's limit for shader-visible view heaps on resource binding
/// tiers 1 and 2; tier 3 hardware may take more.
const PORTABLE_VIEWS: u32 = 1_000_000;

/// The size of every host view heap on a host that takes more than
/// [`PORTABLE_VIEWS`] (AMD): the title's heap (a little over 1,000,000
/// views in the retail game) plus [`DYNAMIC`] fits with room to spare, and
/// the last slot is the null slot every view index at or past it reads.
const UNCAPPED_VIEWS: u32 = 1 << 21;

/// Where the raw twins of the title's slots start in a heap that has them
/// ([`raw_twins`]): past every slot a title's heap and the dynamic ones take.
const RAW_TWINS: u32 = 1 << 21;

/// Whether view heaps keep a raw twin of every buffer view of the title's
/// slots, which shaders read that pick buffers by an index they compute
/// (`victory_shader::emit::raw_views` says why; `VICTORY_RAW_VIEWS=0`: they
/// read the title's slots themselves, as before). Needs a host that takes
/// heaps of 2^22 views.
fn raw_twins() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RAW_VIEWS").is_none_or(|v| v != "0"))
}

/// Picks, once, the null slot at the end of every host view heap and tells
/// the translator now (`set_view_heap_limit`) instead of when the title's
/// heap is made: a shader keeps the limit it was translated with, and the
/// title makes 25 pipelines (their shaders translated at once) before it
/// makes its view heap. Called before a shader is translated and before a
/// view heap is made.
///
/// Every host clamps. A host that caps view heaps at [`PORTABLE_VIEWS`]
/// (NVIDIA) hung on a view index past the heap; one that does not (AMD
/// RDNA3, RX 7900 XT) took a page fault and removed the device on entering
/// the world: a compute program read view slot 16,777,088 (0xffff80) of a
/// heap of 1,507,328, past its end. Unclamped, that index is undefined on
/// any host.
pub(crate) fn probe_view_limit() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let Some(host) = host() else { return };
        let fits = |count: u32| {
            // SAFETY: plain heap creation; the heap is released at once.
            let made: windows::core::Result<ID3D12DescriptorHeap> = unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            };
            made.is_ok()
        };
        let twins = raw_twins() && fits(2 * RAW_TWINS);
        if twins {
            victory_shader::emit::set_raw_views(RAW_TWINS);
        }
        // (The twins lie past the null slot.)
        let views = if twins {
            RAW_TWINS
        } else if fits(UNCAPPED_VIEWS) {
            UNCAPPED_VIEWS
        } else {
            PORTABLE_VIEWS
        };
        tracing::info!(
            views,
            raw_twins = twins,
            "host view heaps hold {views} views; view indices are clamped to the null slot at the end from the first shader on"
        );
        victory_shader::emit::set_view_heap_limit(views - 1);
    });
}

/// For the gate of `crate::list::thin`: the title slots of the biggest view
/// heap that took or gave back dynamic slots, its free dynamic slots now
/// (`u32::MAX`: none yet), and its total dynamic slots (`0`: none yet).
static DYNAMIC_FREE: [std::sync::atomic::AtomicU32; 3] = [
    std::sync::atomic::AtomicU32::new(0),
    std::sync::atomic::AtomicU32::new(u32::MAX),
    std::sync::atomic::AtomicU32::new(0),
];

/// The dynamic slots free now in the title's view heap ([`DYNAMIC_FREE`]),
/// and how many it has in all (`0`: none was asked for yet).
pub(crate) fn dynamic_room() -> (u32, u32) {
    use std::sync::atomic::Ordering::Relaxed;
    (DYNAMIC_FREE[1].load(Relaxed), DYNAMIC_FREE[2].load(Relaxed))
}

/// Slots past the title's in a view heap, for tables a draw needs made
/// afresh (constant buffers copied per draw). A list holds the slots it
/// took until it is reset (its submissions have run) or released.
/// 2^16 ran out in the world ("no free dynamic descriptor slots", run 11;
/// upstream PR #336 takes 2^18). On a host heap capped at 1,000,000 views
/// (NVIDIA) these come out of the title's slots, whose highest seen is
/// about 720,000: 2^17 left 868,000 of them, and ran out in the opening
/// cutscene (a frame asks for up to 16,000 tables while the frame before
/// still holds its own; a draw refused its table read slots never made
/// for it, and the card stopped within frames). 2^18 leaves 737,000; a
/// table past them is made afresh in these slots like any other.
pub(crate) const DYNAMIC: u32 = 1 << 18;

/// Maximum dynamic slots allowed on a host whose view heap is capped at
/// [`PORTABLE_VIEWS`], leaving room for the title's static views below `null`.
const PORTABLE_DYNAMIC_CAP: u32 = DYNAMIC << 1;

/// Default dynamic slots for a host capped at [`PORTABLE_VIEWS`] (`393,216`,
/// leaving `606,783` title slots) when `VICTORY_DYNAMIC_SLOTS` is unset:
/// prevents transient table allocation exhaustion during area streaming.
const PORTABLE_DYNAMIC_DEFAULT: u32 = DYNAMIC + (DYNAMIC >> 1);

/// Selects the dynamic slot count for a view heap of `count` title slots with
/// null slot `null` (0 when unlimited) and optional `VICTORY_DYNAMIC_SLOTS`
/// override `requested`.
fn dynamic_slots_for(count: u32, null: u32, requested: Option<u32>) -> u32 {
    if null == 0 {
        return requested
            .unwrap_or(PORTABLE_DYNAMIC_DEFAULT)
            .clamp(DYNAMIC, PORTABLE_DYNAMIC_CAP);
    }
    if null < PORTABLE_VIEWS {
        let cap = PORTABLE_DYNAMIC_CAP.min(null);
        return match requested {
            Some(req) => req.clamp(DYNAMIC.min(cap), cap),
            None => PORTABLE_DYNAMIC_DEFAULT.min(cap),
        };
    }
    null.saturating_sub(count)
        .min(requested.unwrap_or(DYNAMIC << 2))
        .max(DYNAMIC)
}

/// [`PORTABLE_DYNAMIC_DEFAULT`] for a heap capped at [`PORTABLE_VIEWS`], or up
/// to four times [`DYNAMIC`] where the host heap takes more (`VICTORY_DYNAMIC_SLOTS`
/// sets the cap/override).
fn dynamic_slots(count: u32, null: u32) -> u32 {
    static REQUESTED: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    let requested = *REQUESTED.get_or_init(|| {
        std::env::var("VICTORY_DYNAMIC_SLOTS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
    });
    dynamic_slots_for(count, null, requested)
}

// Per-thread dynamic descriptor chunking (`VICTORY_DYNAMIC_CHUNK`): adapted from
// `SandBar-developer/VIctory-SandBar@d0132b2` (GPL-3.0).

/// Number of per-thread chunk buckets used by `VICTORY_DYNAMIC_CHUNK`.
const CHUNKS: usize = 32;

/// Slots a recording thread claims at once from [`HostHeap::next`]
/// (`VICTORY_DYNAMIC_CHUNK`, `0` unless set so default allocation order stays
/// exact until enabled by app settings).
fn dynamic_chunk() -> u32 {
    static CHUNK: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *CHUNK.get_or_init(|| {
        let chunk = std::env::var("VICTORY_DYNAMIC_CHUNK")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0);
        tracing::info!(
            chunk,
            "descriptor: per-thread dynamic slot chunk (VICTORY_DYNAMIC_CHUNK)"
        );
        chunk
    })
}

fn chunk_index() -> usize {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    std::thread_local! {
        static BUCKET: usize = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) & (CHUNKS - 1);
    }
    BUCKET.with(|b| *b)
}

fn bump(at: &mut u32, left: &mut u32, n: u32) -> Option<u32> {
    if *left < n {
        return None;
    }
    let first = *at;
    *at += n;
    *left -= n;
    Some(first)
}

impl HostHeap {
    pub(crate) fn new(sampler: bool, count: u32) -> Option<Self> {
        let host = host()?;
        let kind = if sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        let make = |count: u32| -> windows::core::Result<ID3D12DescriptorHeap> {
            // SAFETY: plain heap creation.
            unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            }
        };
        // A view heap ends at the null slot shaders clamp view indices to
        // (`probe_view_limit`), whatever the title's own count: the title's
        // slots, then the dynamic ones, then null up to and with that slot.
        if !sampler {
            probe_view_limit();
        }
        let null = if sampler {
            0
        } else {
            victory_shader::emit::view_heap_limit()
        };
        let raw = if sampler { 0 } else { victory_shader::emit::raw_views() };
        let extra = if sampler { 0 } else { dynamic_slots(count, null) };
        let (heap, count, size) = if null == 0 {
            match make(count + extra) {
                Ok(heap) => (heap, count, count + extra),
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "no host descriptor heap");
                    return None;
                }
            }
        } else {
            let size = if raw == 0 { null + 1 } else { 2 * raw };
            let fitted = if count + extra <= null {
                count
            } else {
                // shortcut: descriptors past the host's limit are left out; a title that reaches
                // them needs remapping. They read the null slot instead.
                tracing::warn!(count, "host view heap capped at {size}; views past it read a null slot");
                null - extra
            };
            match make(size) {
                Ok(heap) => (heap, fitted, size),
                Err(e) => {
                    tracing::warn!(error = %e, count, size, "no host view heap");
                    return None;
                }
            }
        };
        // SAFETY: a live heap.
        let (cpu, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(kind),
            )
        };
        tracing::debug!(count, sampler, "host descriptor heap");
        // SAFETY: a live shader-visible heap.
        let gpu = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner()).push((
            gpu,
            u64::from(size) * u64::from(step),
            u64::from(step),
            sampler,
        ));
        let strides = (!sampler)
            .then(|| {
                let bytes = u64::from(victory_shader::emit::SLOT_STRIDES_COUNT) * 4;
                let (buffer, data) = host.upload_buffer(bytes)?;
                // SAFETY: the buffer's whole mapping; a live buffer.
                let gpu = unsafe {
                    std::ptr::write_bytes(data, 0, bytes as usize);
                    buffer.GetGPUVirtualAddress()
                };
                crate::host::name(&buffer, || "element strides by view heap slot".to_owned());
                Some((buffer, gpu, data as usize))
            })
            .flatten();
        let addresses = (!sampler)
            .then(|| {
                let bytes = u64::from(victory_shader::emit::SLOT_STRIDES_COUNT) * 8;
                let (buffer, data) = host.upload_buffer(bytes)?;
                // SAFETY: the buffer's whole mapping; a live buffer.
                let gpu = unsafe {
                    std::ptr::write_bytes(data, 0, bytes as usize);
                    buffer.GetGPUVirtualAddress()
                };
                crate::host::name(&buffer, || "view addresses by view heap slot".to_owned());
                Some((buffer, gpu, data as usize))
            })
            .flatten();
        let marks = std::sync::Arc::new(QueueMarks::new(if sampler { 0 } else { count as usize }));
        let has_held = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let h = HostHeap {
            id: NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            buffer_sweep: Mutex::default(),
            buffer_frame: std::sync::atomic::AtomicU64::new(u64::MAX),
            heap,
            cpu,
            step,
            count,
            dynamic: extra,
            sampler,
            raw,
            twins: (0..if raw == 0 { 0 } else { count + extra }).map(|_| std::sync::atomic::AtomicBool::new(false)).collect(),
            #[cfg(feature = "diagnostics")]
            written: (0..if sampler || !crate::book::on() { 0 } else { size })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            made: Made::new(count as usize),
            quick: (0..count).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
            tlas_gen: (0..if sampler || (!cfg!(test) && !crate::hwrt::active()) {
                0
            } else {
                count
            })
            .map(|_| std::sync::atomic::AtomicU64::new(0))
            .collect(),
            copied: Mutex::new(Vec::new()),
            waiting: Mutex::default(),
            away: Mutex::default(),
            away_count: std::sync::atomic::AtomicUsize::new(0),
            kept: (0..count + extra).map(|_| Mutex::new(None)).collect(),
            kept_pins: Mutex::default(),
            pin_count: std::sync::atomic::AtomicUsize::new(0),
            pin_slots: Slots::new(if sampler { 0 } else { (count + extra) as usize }),
            rtas_slots: Mutex::default(),
            rtas_count: std::sync::atomic::AtomicUsize::new(0),
            kept_raw: (0..count + extra).map(|_| std::sync::atomic::AtomicUsize::new(0)).collect(),
            next: Mutex::new(DynamicPool::new(extra)),
            chunks: std::array::from_fn(|_| Mutex::new((0, 0))),
            free: std::sync::atomic::AtomicU32::new(extra),
            too_long: std::sync::atomic::AtomicU32::new(u32::MAX),
            stride_shadow: (0..if strides.is_some() {
                (count + extra).min(victory_shader::emit::SLOT_STRIDES_COUNT)
            } else {
                0
            })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            strides,
            address_shadow: (0..if addresses.is_some() {
                (count + extra).min(victory_shader::emit::SLOT_STRIDES_COUNT)
            } else {
                0
            })
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            addresses,
            buffers: Slots::new(count as usize),
            changed: Slots::new(count as usize),
            textures: Mutex::new(TextureQueue::with_marks_and_held(marks.clone(), has_held.clone())),
            marks,
            has_held,
            tabled: (0..if sampler { 0 } else { count })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            placed: {
                let spans = std::sync::Arc::<Mutex<Spans>>::default();
                if !sampler {
                    PLACED_SPANS
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(std::sync::Arc::downgrade(&spans));
                }
                spans
            },
            spanned: Slots::new((count + extra) as usize),
            remap_cursor: Mutex::new(REMAPPED.lock().unwrap_or_else(|e| e.into_inner()).latest),
        };
        // A slot never written is undefined: shaders reading one (a slot
        // the title wrote in a way we do not know, or a table entry no
        // used-resource entry names) read a wild address. Every slot starts
        // null instead.
        let started = std::time::Instant::now();
        if let Err(e) = h.fill_null(kind, size) {
            tracing::warn!(error = %e, "host descriptor heap not made null");
        }
        tracing::debug!(ms = started.elapsed().as_millis(), "host descriptor heap made null");
        Some(h)
    }

    /// Makes the first `total` slots null: one null slot in a CPU-side heap,
    /// doubled by copies to a block, the block copied over the heap.
    fn fill_null(&self, kind: D3D12_DESCRIPTOR_HEAP_TYPE, total: u32) -> windows::core::Result<()> {
        const BLOCK: u32 = 1 << 16;
        let Some(host) = host() else { return Ok(()) };
        // SAFETY: plain heap creation and copies inside live heaps.
        unsafe {
            let block: ID3D12DescriptorHeap =
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: BLOCK,
                    ..Default::default()
                })?;
            let start = block.GetCPUDescriptorHandleForHeapStart();
            let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start.ptr + (i * self.step) as usize,
            };
            // (The twins are null buffer views.)
            let ends = if self.raw == 0 { [total, total] } else { [self.raw.min(total), total] };
            let mut done = 0;
            for (twin, end) in ends.into_iter().enumerate() {
                if done == end {
                    continue;
                }
                if self.sampler {
                    null_sampler(start);
                } else if twin == 1 {
                    null_buffer_view(start);
                } else {
                    null_view(start);
                }
                let mut filled = 1;
                while filled < BLOCK {
                    let n = filled.min(BLOCK - filled);
                    host.device.CopyDescriptorsSimple(n, at(filled), start, kind);
                    filled += n;
                }
                while done < end {
                    let n = BLOCK.min(end - done);
                    host.device.CopyDescriptorsSimple(n, self.cpu(done), start, kind);
                    done += n;
                }
            }
        }
        Ok(())
    }

    /// A plain point sampler at slot `index`, for sampler slots without a
    /// view.
    fn null_sampler(&self, index: u32) {
        null_sampler(self.at(index));
        self.put(index);
    }
}

/// A plain point sampler at `at`.
fn null_sampler(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        ..Default::default()
    };
    // SAFETY: a slot of a sampler heap of ours.
    unsafe { host.device.CreateSampler(&desc, at) };
}

/// The queue of textures picked by index, locked by place `site`
/// (`super::queue_site`): for the places that hold it for many slots at a
/// time, how long it was held is counted when it is let go.
struct QueueGuard<'a> {
    queue: std::sync::MutexGuard<'a, TextureQueue>,
    held: Option<(usize, std::time::Instant)>,
}

impl std::ops::Deref for QueueGuard<'_> {
    type Target = TextureQueue;
    fn deref(&self) -> &TextureQueue {
        &self.queue
    }
}

impl std::ops::DerefMut for QueueGuard<'_> {
    fn deref_mut(&mut self) -> &mut TextureQueue {
        &mut self.queue
    }
}

impl Drop for QueueGuard<'_> {
    fn drop(&mut self) {
        if let Some((site, since)) = self.held {
            super::QUEUE_LOCK[2][site].fetch_add(since.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

impl HostHeap {
    /// The queue of textures picked by index, locked by place `site`
    /// (`super::queue_site`); the lock taken, a wait for it, and how long
    /// the places that hold it for many slots held it are counted
    /// (`super::LOCK_WAITS`, `super::QUEUE_LOCK`).
    fn queue(&self, site: usize) -> QueueGuard<'_> {
        use super::queue_site::{DUE, MADE_DUE, STALE};
        use std::sync::atomic::Ordering::Relaxed;
        let queue = match self.textures.try_lock() {
            Ok(queue) => queue,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                let started = std::time::Instant::now();
                let queue = self.textures.lock().unwrap_or_else(|e| e.into_inner());
                super::QUEUE_LOCK[1][site].fetch_add(super::waited(0, started), Relaxed);
                queue
            }
        };
        super::QUEUE_LOCK[0][site].fetch_add(1, Relaxed);
        let held = matches!(site, DUE | MADE_DUE | STALE).then(|| (site, std::time::Instant::now()));
        QueueGuard { queue, held }
    }

    /// Whether the queue holds title slot `index`, by its marks
    /// ([`QueueMarks`]), without its lock; `None`: ask the queue (the marks
    /// are not used, or do not reach the slot).
    fn queued(&self, index: u32) -> Option<bool> {
        if !queue_marks() {
            return None;
        }
        self.marks.get(index).map(|write| write != 0)
    }

    /// Current number of unallocated dynamic slots in this heap.
    pub(crate) fn dynamic_free(&self) -> u32 {
        self.free.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// `n` consecutive free dynamic slots (view heaps only), taken until
    /// [`HostHeap::release`]: the first's index.
    pub(crate) fn dynamic(&self, n: u32) -> Option<u32> {
        self.dynamic_in(n, dynamic_chunk())
    }

    pub(crate) fn dynamic_in(&self, n: u32, chunk: u32) -> Option<u32> {
        if self.sampler || n == 0 || n > self.dynamic {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicAsked, 1);

        if chunk > n && chunk <= self.dynamic {
            let mut mine = self.chunks[chunk_index()]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let tail = &mut *mine;
            if let Some(first) = bump(&mut tail.0, &mut tail.1, n) {
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(
                    crate::copystat::C::DynamicNs,
                    started.elapsed().as_nanos() as u64,
                );
                return Some(self.count + first);
            }
            let (old_at, old_left) = std::mem::replace(&mut *mine, (0, 0));
            let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
            if old_left > 0 {
                let returned = guard.clear_taken(old_at as usize, old_left as usize);
                if returned > 0 {
                    self.free
                        .fetch_add(returned, std::sync::atomic::Ordering::Relaxed);
                    self.too_long
                        .store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
                }
            }
            let free = self.free.load(std::sync::atomic::Ordering::Relaxed);
            let enough =
                free >= chunk && chunk < self.too_long.load(std::sync::atomic::Ordering::Relaxed);
            if let Some(first) = enough.then(|| guard.alloc(chunk as usize)).flatten() {
                let first = first as u32;
                self.free
                    .fetch_sub(chunk, std::sync::atomic::Ordering::Relaxed);
                self.note_room();
                drop(guard);
                *mine = (first + n, chunk - n);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(
                    crate::copystat::C::DynamicNs,
                    started.elapsed().as_nanos() as u64,
                );
                return Some(self.count + first);
            }
            if old_left > 0 {
                self.note_room();
            }
        }

        let found = self.dynamic_direct(n).or_else(|| {
            (self.drain_chunk_tails() > 0)
                .then(|| self.dynamic_direct(n))
                .flatten()
        });
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            if found.is_none() {
                add(C::DynamicRefused, 1);
            }
            add(C::DynamicNs, started.elapsed().as_nanos() as u64);
        }
        if found.is_none() {
            let free = self.free.load(std::sync::atomic::Ordering::Relaxed);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    n,
                    free,
                    capacity = self.dynamic,
                    fragmented = free >= n,
                    "no free dynamic descriptor slots: a table is not made"
                );
            });
        }
        found
    }

    fn dynamic_direct(&self, n: u32) -> Option<u32> {
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let free = self.free.load(std::sync::atomic::Ordering::Relaxed);
        let enough = free >= n && n < self.too_long.load(std::sync::atomic::Ordering::Relaxed);
        if let Some(first) = enough.then(|| guard.alloc(n as usize)).flatten() {
            self.free
                .fetch_sub(n, std::sync::atomic::Ordering::Relaxed);
            self.note_room();
            return Some(self.count + first as u32);
        }
        if enough {
            self.too_long
                .fetch_min(n, std::sync::atomic::Ordering::Relaxed);
        }
        self.note_room();
        None
    }

    /// Returns any idle chunk tails held in thread buckets back to [`Self::next`].
    /// Never locks a bucket while holding [`Self::next`] (acyclic lock order).
    pub(crate) fn drain_chunk_tails(&self) -> u32 {
        let mut total = 0u32;
        for bucket in &self.chunks {
            let tail = {
                let mut guard = bucket.lock().unwrap_or_else(|e| e.into_inner());
                std::mem::replace(&mut *guard, (0, 0))
            };
            if tail.1 > 0 {
                let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
                let given = guard.clear_taken(tail.0 as usize, tail.1 as usize);
                if given > 0 {
                    self.free
                        .fetch_add(given, std::sync::atomic::Ordering::Relaxed);
                    self.too_long
                        .store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
                    self.note_room();
                    total += given;
                }
            }
        }
        total
    }

    /// Notes the dynamic slots free now ([`DYNAMIC_FREE`]), if no bigger
    /// heap has noted its own. Under the lock of `next`.
    fn note_room(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        if self.count >= DYNAMIC_FREE[0].load(Relaxed) {
            DYNAMIC_FREE[0].store(self.count, Relaxed);
            DYNAMIC_FREE[1].store(self.free.load(Relaxed), Relaxed);
            DYNAMIC_FREE[2].store(self.dynamic, Relaxed);
        }
    }

    /// The title slots this heap has host slots for; fewer than the title's
    /// when the host caps its size.
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// The GPU address of the table of element strides by title slot (view
    /// heaps).
    pub(crate) fn strides_gpu(&self) -> Option<u64> {
        self.strides.as_ref().map(|s| s.1)
    }

    /// The table's buffer, for a list to hold.
    pub(crate) fn strides_buffer(&self) -> Option<&ID3D12Resource> {
        self.strides.as_ref().map(|s| &s.0)
    }

    /// The GPU address of the table of 64-bit title view addresses by title
    /// slot (view heaps).
    pub(crate) fn addresses_gpu(&self) -> Option<u64> {
        self.addresses.as_ref().map(|s| s.1)
    }

    /// The view-address table's buffer, for a list to hold.
    pub(crate) fn addresses_buffer(&self) -> Option<&ID3D12Resource> {
        self.addresses.as_ref().map(|s| &s.0)
    }

    /// Up to `max` title slots whose texture view is due at `frame`, each
    /// with its write number, in the order to serve them
    /// ([`TextureQueue::due`]), and the queue's counts
    /// ([`TextureQueue::census`]).
    #[cfg(test)]
    pub(crate) fn texture_slots_due(&self, frame: u64, max: usize) -> (Vec<(u32, u64)>, [u64; 6]) {
        let (due, census) = self.queue(super::queue_site::DUE).due_and_census(frame);
        (if max == 0 { Vec::new() } else { due.order(max) }, census)
    }

    /// Up to `max` title slots whose texture view is due at `frame`, each
    /// with its write number, in the order to serve them
    /// ([`TextureQueue::due`]); beside each slot what
    /// [`TextureQueue::checked`] said of it then, read in the same take of
    /// the lock (the pass asked it slot by slot, under the lock each time);
    /// and the queue's counts ([`TextureQueue::census`]).
    pub(crate) fn texture_slots_due_known(&self, frame: u64, max: usize) -> (Vec<(u32, u64)>, Vec<Option<Checked>>, [u64; 6]) {
        let (due, census) = self.queue(super::queue_site::DUE).due_and_census(frame);
        let (order, known) = if max == 0 { (Vec::new(), Vec::new()) } else { due.ordered(max) };
        (order, known, census)
    }

    /// The write of the entry the queue holds for title slot `index`, by its
    /// marks (0: none; [`QueueMarks`]); `None`: not known so (ask the queue).
    pub(crate) fn texture_slot_write(&self, index: u32) -> Option<u64> {
        if !queue_marks() {
            return None;
        }
        self.marks.get(index)
    }

    /// What the pass found of slots it took, each with the write it was
    /// handed and the frame it was found in, told under one take of the
    /// lock, as [`HostHeap::texture_slot_done`], `_recheck`, `_later` and
    /// `_held` tell it one at a time. Leaves `told` empty.
    pub(crate) fn texture_slots_told(&self, told: &mut Vec<(u32, u64, u64, Told)>) {
        if told.is_empty() {
            return;
        }
        let mut textures = self.queue(super::queue_site::TELL);
        for (index, write, frame, what) in told.drain(..) {
            match what {
                Told::Done(again) => {
                    textures.note_served(index, write, frame);
                    match again {
                        Some((due, mapped)) => textures.partly(index, write, due, mapped),
                        None => textures.done(index, write),
                    }
                }
                Told::Recheck(due, at, print, looks, uploaded) => {
                    textures.note_served(index, write, frame);
                    textures.recheck(index, write, due, at, print, looks, uploaded);
                }
                Told::Later(at, most) => textures.later(index, write, at, most),
                Told::Held(due) => textures.hold(index, write, due),
            }
        }
    }

    /// A number that changes when a slot is written or made due anew, and
    /// whether memory was noted since this heap's pass last took the notes.
    pub(crate) fn texture_news(&self) -> (u64, bool) {
        let writes = self.queue(super::queue_site::OTHER).writes;
        let noted = |ranges: &Mutex<Vec<(u64, u64)>>| !ranges.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
        // This heap's cursor, then the history under one lock in that order
        // (`refresh_remapped` does the same): a range another heap took is
        // still news here.
        let cursor = *self.remap_cursor.lock().unwrap_or_else(|e| e.into_inner());
        let remapped = {
            let history = REMAPPED.lock().unwrap_or_else(|e| e.into_inner());
            history.latest != cursor
        };
        (writes, remapped || noted(&PAGE_WRITTEN) || noted(&BAKE_PAGE_WRITTEN))
    }

    /// Every title slot of the queue that is due at `frame`, and whether
    /// it was uploaded before (in part, or whole and waiting for another
    /// look): for the card accounting line
    /// (`crate::resource::card_accounting`).
    pub(crate) fn texture_slots_all_due(&self, frame: u64) -> Vec<(u32, bool)> {
        let textures = self.queue(super::queue_site::OTHER);
        textures
            .slots
            .iter()
            .filter(|(_, w)| w.due <= frame)
            .map(|(&index, w)| (index, w.mapped > 0 || w.checked.2 != 0))
            .collect()
    }

    /// The texture view of title slot `index` (as handed out with `write`)
    /// was brought up to date: due again from frame `again` (uploaded with
    /// that many bytes of its memory there, not all), or not until the
    /// slot is written again.
    pub(crate) fn texture_slot_done(&self, index: u32, write: u64, again: Option<(u64, u64)>) {
        let mut textures = self.queue(super::queue_site::TELL);
        textures.note_served(index, write, crate::frame::current());
        match again {
            Some((frame, mapped)) => textures.partly(index, write, frame, mapped),
            None => textures.done(index, write),
        }
    }

    /// Title slot `index` was uploaded whole: see [`TextureQueue::recheck`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn texture_slot_recheck(
        &self,
        index: u32,
        write: u64,
        due: u64,
        at: (u64, u64),
        print: u64,
        looks: u8,
        uploaded: u64,
    ) {
        let mut textures = self.queue(super::queue_site::TELL);
        textures.note_served(index, write, crate::frame::current());
        textures.recheck(index, write, due, at, print, looks, uploaded);
    }

    /// See [`TextureQueue::checked`].
    pub(crate) fn texture_slot_checked(&self, index: u32) -> Option<(u64, u64, u64, u8, u64)> {
        self.queue(super::queue_site::TELL).checked(index)
    }

    /// Nothing to upload at title slot `index` now (its memory is not
    /// mapped, or no more of it than before): looked at again after 1, 2,
    /// 4, ... frames, at most `most`.
    pub(crate) fn texture_slot_later(&self, index: u32, write: u64, frame: u64, most: u64) {
        let mut textures = self.queue(super::queue_site::TELL);
        textures.later(index, write, frame, most);
    }

    /// See [`TextureQueue::hold`].
    pub(crate) fn texture_slot_held(&self, index: u32, write: u64, due: u64) {
        self.queue(super::queue_site::TELL).hold(index, write, due);
    }

    /// See [`TextureQueue::room`].
    pub(crate) fn texture_slots_room(&self, frame: u64) -> usize {
        if !self.has_held.load(std::sync::atomic::Ordering::Acquire) {
            return 0;
        }
        self.queue(super::queue_site::MADE_DUE).room(frame)
    }

    /// Bytes of title slot `index`'s memory that were mapped when it was
    /// last uploaded in part (0: not uploaded, or whole).
    pub(crate) fn texture_slot_mapped(&self, index: u32) -> u64 {
        self.queue(super::queue_site::TELL).mapped(index)
    }

    /// Takes the ranges of title memory the runtime mapped, unmapped or
    /// wrote since the last call ([`remapped`]) and makes the slots whose
    /// placed texture lies there due from the next frame (by when a write
    /// under way has landed): memory that arrived is uploaded, memory that
    /// went makes the slot null ([`HostHeap::texture_slot_gone`]), and a
    /// texture streamed into the place of another of the same description
    /// is uploaded although no descriptor says so. Slots tables read are
    /// left to their draws. A heap that lags behind the retained ranges
    /// rescans its placed slots once. Returns how many slots it made due.
    pub(crate) fn texture_slots_remapped(&self, frame: u64) -> usize {
        self.texture_slots_page_written(frame);
        self.refresh_remapped(&REMAPPED, frame)
    }

    fn refresh_remapped(&self, history: &Mutex<RemapQueue>, frame: u64) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let mut cursor = self.remap_cursor.lock().unwrap_or_else(|e| e.into_inner());
        let (latest, mut ranges) = {
            let mut remapped = history.lock().unwrap_or_else(|e| e.into_inner());
            if remapped.latest == *cursor {
                return 0;
            }
            (remapped.latest, remapped.snapshot(*cursor))
        };
        // The history coalesces pages mapped one after the other, but what a
        // heap takes can still touch or overlap: one lookup each.
        if let Some(ranges) = ranges.as_mut() {
            join(ranges);
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(ranges) = ranges {
                ranges.into_iter().flat_map(|(start, end)| placed.slots_in(start, end)).collect()
            } else {
                placed.by_slot.keys().copied().collect()
            }
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        *cursor = latest;
        if slots.is_empty() {
            return 0;
        }
        let mut textures = self.queue(super::queue_site::MADE_DUE);
        for &slot in &slots {
            textures.changed(slot, frame, frame + 1);
        }
        STALE[3].fetch_add(slots.len() as u64, Relaxed);
        slots.len()
    }

    /// Makes the slots of the textures filled with less than was mapped
    /// ([`read_short`]) due from the next frame on. Returns how many.
    pub(crate) fn texture_slots_short(&self, frame: u64) -> usize {
        if self.sampler {
            return 0;
        }
        let starts = std::mem::take(&mut SHORT.lock().unwrap_or_else(|e| e.into_inner()).0);
        if starts.is_empty() {
            return 0;
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let mut textures = self.queue(super::queue_site::MADE_DUE);
        for &slot in &slots {
            textures.changed(slot, frame, frame + 1);
        }
        slots.len()
    }

    /// Takes the ranges of title memory written behind the guards' back
    /// since the last call ([`page_written`]) and finds the slots whose
    /// placed texture holds bytes of them ([`Spans::slots_holding`]). A
    /// slot whose texture was uploaded before the write shows the bytes
    /// from before: with `VICTORY_PAGE_WRITES` (`crate::watch::page_writes`,
    /// bit 2) it is due again [`PAGE_WRITE_AFTER`] frames on, as memory
    /// mapped under it would make it ([`HostHeap::texture_slots_remapped`]);
    /// its host copy exists, so the upload needs no room on the card. A
    /// slot still waiting for its first upload is left as it is: that
    /// upload takes the bytes that are there by then. Slots tables read
    /// are left to their draws. Counted either way; returns how many slots
    /// it made due.
    fn texture_slots_page_written(&self, frame: u64) -> usize {
        let ranges = std::mem::take(&mut *PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            return 0;
        }
        let due = crate::watch::page_writes() & 2 != 0;
        let made_due = self.slots_written_under(&ranges, frame, due)[2];
        if !due {
            let mut kept = BAKE_PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
            kept.extend(ranges);
            if kept.len() > 256 {
                join(&mut kept);
                const MOST: usize = 1 << 14;
                if kept.len() > MOST {
                    let drop_n = kept.len() - MOST;
                    kept.drain(..drop_n);
                }
            }
        }
        made_due
    }

    /// Wakes uploaded placed-texture slots touched by recent physical-page
    /// writes (DirectStorage completions) immediately (`due = frame`) right
    /// before a one-shot ped/decoration bake draw.
    pub(crate) fn texture_slots_bake_written(&self, frame: u64) -> usize {
        let mut ranges = std::mem::take(&mut *BAKE_PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            return 0;
        }
        join(&mut ranges);
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().flat_map(|&(start, end)| placed.slots_holding(start, end)).collect()
        };
        if slots.is_empty() {
            return 0;
        }
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let mut textures = self.queue(super::queue_site::MADE_DUE);
        slots.retain(|slot| textures.slots.get(slot).is_none_or(|w| w.mapped > 0 || w.checked.2 != 0));
        for &slot in &slots {
            textures.changed(slot, frame, frame);
        }
        slots.len()
    }

    /// [`HostHeap::texture_slots_page_written`] for `ranges` (start, end):
    /// the slots that held bytes of them, those of them uploaded before,
    /// and those made due (the latter, if `due`).
    fn slots_written_under(&self, ranges: &[(u64, u64)], frame: u64, due: bool) -> [usize; 3] {
        use std::sync::atomic::Ordering::Relaxed;
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().flat_map(|&(start, end)| placed.slots_holding(start, end)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let held = slots.len();
        let mut textures = self.queue(super::queue_site::MADE_DUE);
        // Uploaded before: out of the queue, or in it after an upload (in
        // part, or whole and being looked at again).
        slots.retain(|slot| textures.slots.get(slot).is_none_or(|w| w.mapped > 0 || w.checked.2 != 0));
        PAGE_WRITES[2].fetch_add(held as u64, Relaxed);
        PAGE_WRITES[3].fetch_add(slots.len() as u64, Relaxed);
        if !due {
            return [held, slots.len(), 0];
        }
        for &slot in &slots {
            textures.changed(slot, frame, frame + PAGE_WRITE_AFTER);
        }
        [held, slots.len(), slots.len()]
    }

    /// Whether host slot `index` is made from the very record the title
    /// has at `handle` now. Its host texture then exists (a slot keeps what
    /// it views), so bringing that texture up to date takes no memory of
    /// the card.
    pub(crate) fn texture_slot_made_from(&self, index: u32, handle: u64) -> bool {
        if index >= self.count {
            return false;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        if tag != VIEW_TAG {
            return false;
        }
        // And the slot holds a host resource: a slot is also noted as made
        // from a view the host could not make (`make` gave nothing, the
        // slot is null and keeps nothing). The host copy of such a
        // texture is held by no slot, may have been let go, and would be
        // made anew here, with the card full.
        if key == 0 || self.made.get(index) != Some(key) {
            return false;
        }
        let _made = self.made.lock(index);
        self.made.get(index) == Some(key) && self.kept_in(index).is_some()
    }

    /// Levels on demand (`crate::tiles`): makes again the host slots of the
    /// placed textures whose first level with memory changed since the
    /// last call ([`levels_changed`]), each from the view it was made
    /// from, so that it shows the texture from that level ([`make`]). Only
    /// slots that are made; a slot draws read through a table is made by
    /// its draw. Returns how many it made.
    /// shortcut: the starts are kept in one place for all heaps; the heap
    /// whose pass runs first takes them (a title has one view heap).
    /// Levels on demand (`crate::tiles`): the card has room, so the slots
    /// of up to [`Self::WAITING_A_PASS`] placed textures whose upload left
    /// a held level without tiles at least a second ago
    /// ([`levels_waiting`]) are due again from the next frame, as memory
    /// mapped under them would make them
    /// ([`HostHeap::texture_slots_remapped`]): the upload then gives the
    /// level its tiles. To be called only while the card has room: without
    /// it the upload would give nothing again. Slots tables read are left
    /// to their draws (`texture.rs` `upload` asks again for those). Returns
    /// how many slots it made due.
    /// shortcut: kept in one place for all heaps, as the starts below.
    pub(crate) fn texture_slots_waiting(&self, frame: u64) -> usize {
        if self.sampler {
            return 0;
        }
        let starts: Vec<u64> = {
            let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
            if waiting.is_empty() {
                return 0;
            }
            let starts: Vec<u64> = waiting
                .iter()
                .filter(|&(_, &since)| crate::host::long_ago(since, 1000, 2))
                .map(|(&start, _)| start)
                .take(Self::WAITING_A_PASS)
                .collect();
            for start in &starts {
                waiting.remove(start);
            }
            starts
        };
        if starts.is_empty() {
            return 0;
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let mut textures = self.queue(super::queue_site::MADE_DUE);
        for &slot in &slots {
            textures.changed(slot, frame, frame + 1);
        }
        crate::tiles::STATS[10].fetch_add(slots.len() as u64, std::sync::atomic::Ordering::Relaxed);
        slots.len()
    }

    /// Textures a pass asks again for their levels
    /// ([`HostHeap::texture_slots_waiting`]): the first ones given tiles
    /// may take the room the others were asked for, and an upload that
    /// gives nothing is a whole texture staged and copied for nothing.
    const WAITING_A_PASS: usize = 128;

    pub(crate) fn texture_views_remade(&self) -> usize {
        if self.sampler {
            return 0;
        }
        {
            let mut after = RESHOWN_AFTER.lock().unwrap_or_else(|e| e.into_inner());
            if !after.is_empty() {
                let finished = crate::host::submissions().1;
                let mut now = RESHOWN.lock().unwrap_or_else(|e| e.into_inner());
                after.retain(|&(at, start)| {
                    if at <= finished {
                        now.push(start);
                    }
                    at > finished
                });
            }
        }
        let starts = std::mem::take(&mut *RESHOWN.lock().unwrap_or_else(|e| e.into_inner()));
        if starts.is_empty() {
            return 0;
        }
        let slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        let mut remade = 0;
        for slot in slots {
            let _made = self.made.lock(slot);
            let Some(key) = self.made.get(slot).filter(|&key| key != 0) else {
                continue;
            };
            let Some(view) = view_at(key as u32, (key >> 32) as u32) else {
                continue;
            };
            if let Some(kept) = make(&view, self.at(slot)) {
                self.put(slot);
                self.keep_view(slot, kept);
                remade += 1;
            }
        }
        remade
    }

    /// The memory of the texture title slot `index` views is not mapped
    /// (any more): a host slot made from it becomes null again, so that
    /// the host copy can be let go (`crate::resource::let_go_idle`; a slot
    /// keeps what it views). True if the slot was made.
    ///
    /// Not at the first look: a title that moves a texture in its streaming
    /// memory unmaps it before it maps it again, and what was shown went
    /// black for the pictures in between (session play-1125-0127: faces,
    /// books, posters and sleeves for 0.3 to 2 s). Only when it is still
    /// away `AWAY_MS` after it was first found away
    /// (`VICTORY_TEXTURE_AWAY_MS`; 0: at once, as before).
    pub(crate) fn texture_slot_gone(&self, index: u32) -> bool {
        const AWAY_MS: u64 = 3000;
        static WAIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let wait = *WAIT.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_AWAY_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(AWAY_MS)
        });
        let _made = self.made.lock(index);
        let Some(key) = self.made.get(index).filter(|&key| key != 0) else {
            return false;
        };
        let now = crate::host::now_ms();
        {
            let mut away = self.away.lock().unwrap_or_else(|e| e.into_inner());
            match away.get(&index) {
                Some(&(was, since)) if was == key && now.saturating_sub(since) < wait => return false,
                Some(&(was, _)) if was == key => {
                    away.remove(&index);
                    self.away_count.store(away.len(), std::sync::atomic::Ordering::Release);
                }
                _ if wait == 0 => {}
                _ => {
                    away.insert(index, (key, now));
                    self.away_count.store(away.len(), std::sync::atomic::Ordering::Release);
                    return false;
                }
            }
        }
        self.unmake(index);
        STALE[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        true
    }

    /// Whether host slot `index` shows the placed texture the title's record
    /// at `handle` views, by an earlier view of it.
    pub(crate) fn texture_slot_shows_other(&self, index: u32, handle: u64) -> bool {
        let key = record_key(handle);
        let Some(shown) = self.made.get(index) else {
            return false;
        };
        if key == 0 || shown == 0 || shown == key {
            return false;
        }
        let view = |key: u64| view_at(key as u32, (key >> 32) as u32);
        matches!((view(shown), view(key)), (Some(a), Some(b)) if same_placed_texture(&a, &b))
    }

    /// Slot `index` is made from the record at `handle` (what it is now)
    /// when `list`, which holds the upload of what that view shows, has run:
    /// until then it shows what it showed. (Made at once, the frames on the
    /// card read the new view before its levels were filled.)
    pub(crate) fn texture_slot_flip(&self, list: &crate::host::HostList, index: u32, handle: u64) {
        self.flip(list, index, handle, None);
    }

    /// The same of a slot that shows nothing of the texture the record at
    /// `handle` views, or something else: until then it shows the neutral
    /// texture ([`show_after`]).
    pub(crate) fn texture_slot_show_after(&self, list: &crate::host::HostList, index: u32, handle: u64) {
        if self.show_later(index, handle) {
            self.flip(list, index, handle, Some(crate::frame::current()));
        }
    }

    /// What slot `index` shows until the texture the record at `handle` views
    /// is shown. False: it shows it, or there is none.
    fn show_later(&self, index: u32, handle: u64) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let key = record_key(handle);
        let view = view_at(key as u32, (key >> 32) as u32);
        let (true, Some(view)) = (key != 0, view) else {
            return false;
        };
        let stale = {
            let _made = self.made.lock(index);
            let Some(shown) = self.made.get(index) else {
                return false;
            };
            if shown == key {
                return false;
            }
            // (As `mirror`.)
            let stale = self.note_buffer(index, Some(&view), true);
            let old = view_at(shown as u32, (shown >> 32) as u32);
            let kept = old.is_some_and(|old| match kin(&old, &view) {
                Kin::Same => true,
                kin => kin.kept(keep_shown()),
            });
            if shown == 0 || !kept {
                #[cfg(feature = "diagnostics")]
                note_before(index, shown, "neutral");
                self.quick_is(index, 0);
                self.made.set(index, 0);
                let kept = neutral_for(&view, self.at(index));
                self.put(index);
                self.clear_twin(index);
                LATE[3].fetch_add(u64::from(kept.is_some()), Relaxed);
                self.keep(index, kept);
            }
            stale
        };
        self.unmake_stale(index, stale);
        true
    }

    /// [`HostHeap::texture_slot_show_after`] of a texture whose upload `job`
    /// makes: shown when that has run.
    pub(crate) fn texture_slot_show_ahead(&self, job: &crate::texture::ahead::Job, index: u32, handle: u64) {
        if !self.show_later(index, handle) {
            return;
        }
        let (heap, key) = (std::ptr::from_ref(self) as usize, record_key(handle));
        let late = Some(crate::frame::current());
        job.then(move || {
            let flip = Flip { after: 0, heap, index, handle, key, late };
            FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(flip);
        });
    }

    /// [`HostHeap::mirror`] of a slot whose table a draw read: a texture made
    /// a moment ago is shown after the draw's list ([`show_after`]; the draw
    /// reads the table's dynamic slots).
    pub(crate) fn mirror_after(&self, list: &crate::host::HostList, index: u32, handle: u64) {
        if show_after()
            && !crate::texture::BAKING.get()
            && index < self.count
            && !self.texture_slot_made_from(index, handle)
            && let Some(view) = super::view(handle)
            && let Some(View::Shader(resource, _)) = placed_texture(&view).or(Some(view))
            && crate::resource::buffer_bytes(resource as crate::object::This).is_none()
            && crate::resource::host_resource(resource as crate::object::This).is_some_and(|texture| {
                crate::pool::fresh(&texture) || texture_unlanded(resource as crate::object::This, false).is_some()
            })
            && !crate::texture::ahead::there(resource as crate::object::This)
        {
            return self.texture_slot_show_after(list, index, handle);
        }
        self.mirror(index, handle, true);
    }

    fn flip(&self, list: &crate::host::HostList, index: u32, handle: u64, late: Option<u64>) {
        use std::sync::atomic::Ordering::{Relaxed, Release};
        let (heap, key) = (std::ptr::from_ref(self) as usize, record_key(handle));
        let id = NEXT_PENDING_FLIP.fetch_add(1, Relaxed);
        let origin = (std::ptr::from_ref(list) as usize, list.epoch());
        {
            let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            pending.push(PendingListFlip {
                id,
                origin,
                flip: Flip { after: 0, heap, index, handle, key, late },
            });
            PENDING_LIST_COUNT.store(pending.len(), Release);
        }
        struct PendingGuard(u64);
        impl PendingGuard {
            fn id(&self) -> u64 {
                self.0
            }
        }
        impl Drop for PendingGuard {
            fn drop(&mut self) {
                remove_pending_list_flip(self.0);
            }
        }
        let guard = PendingGuard(id);
        list.defer_host(move || {
            // Call a `&self` method so Rust 2021+ moves the whole `guard`
            // into this closure rather than copying `guard.0` and dropping
            // `guard` immediately at the end of `flip()`.
            let Some(mut flip) = take_pending_list_flip(guard.id()) else {
                return;
            };
            flip.after = crate::host::submissions().0;
            FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(flip);
        });
    }

    /// Whether any deferred slot flip or view remake for this heap requires
    /// settling in-flight GPU submissions before exposing real textures to a
    /// one-shot decoration bake draw.
    pub(crate) fn needs_gpu_settle_for_bake(&self) -> bool {
        let own = std::ptr::from_ref(self) as usize;
        let finished = crate::host::submissions().1;
        if PENDING_LIST_COUNT.load(std::sync::atomic::Ordering::Acquire) > 0 {
            let pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            if pending.iter().any(|p| p.flip.heap == own) {
                return true;
            }
        }
        {
            let flips = FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            if flips.iter().any(|f| f.heap == own && f.after > finished) {
                return true;
            }
        }
        let after = RESHOWN_AFTER.lock().unwrap_or_else(|e| e.into_inner());
        after.iter().any(|&(at, _)| at > finished)
    }

    /// Drains deferred flips still sitting in unsubmitted command lists for
    /// this heap so a decoration bake can mirror them out of `neutral()`.
    /// Entries that cannot be promoted yet (unmapped memory or deferred
    /// staging) must be returned via [`HostHeap::restore_pending_list_flip`].
    pub(crate) fn take_pending_list_flips(&self) -> Vec<PendingListFlip> {
        if PENDING_LIST_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return Vec::new();
        }
        let own = std::ptr::from_ref(self) as usize;
        let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
        let (mine, rest): (Vec<PendingListFlip>, Vec<PendingListFlip>) =
            pending.drain(..).partition(|p| p.flip.heap == own);
        *pending = rest;
        PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
        mine
    }

    /// Re-queues an unpromoted deferred flip drained by
    /// [`HostHeap::take_pending_list_flips`] so its originating command list
    /// still flips it out of `neutral()` once submitted.
    pub(crate) fn restore_pending_list_flip(&self, item: PendingListFlip) {
        let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
        pending.push(item);
        PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
    }

    /// Whether title descriptor slot `handle` still holds record `key`.
    pub(crate) fn slot_still_at(&self, handle: u64, key: u64) -> bool {
        key != 0 && record_key(handle) == key
    }

    /// Looks up `(view, key)` for slot `index` prior to a synchronous bake
    /// upload without replacing its current host descriptor with `neutral()`;
    /// [`HostHeap::publish_uploaded_slot`] exposes the real descriptor and
    /// updates `Spans`/stride tracking once the GPU copy finishes.
    pub(crate) fn prepare_bake_slot(&self, index: u32, handle: u64) -> Option<(View, u64)> {
        if index >= self.count {
            return None;
        }
        let key = record_key(handle);
        let view = (key != 0).then(|| view_at(key as u32, (key >> 32) as u32)).flatten()?;
        Some((view, key))
    }

    /// Exposes the real host descriptor for slot `index` after its synchronous
    /// bake upload has completed on the GPU, updating `Spans`/stride tracking
    /// without re-queuing the slot in `TextureQueue`.
    pub(crate) fn publish_uploaded_slot(&self, index: u32, handle: u64, key: u64) -> bool {
        if index >= self.count || key == 0 {
            return false;
        }
        let (published, stale) = {
            let _made = self.made.lock(index);
            if self.made.get(index) == Some(key) {
                return false;
            }
            if record_key(handle) != key {
                return false;
            }
            let Some(view) = view_at(key as u32, (key >> 32) as u32) else {
                return false;
            };
            let stale = self.note_buffer(index, Some(&view), true);
            if let Some(kept) = make(&view, self.at(index)) {
                self.put(index);
                self.quick_is(index, 0);
                self.tlas_gen_is(index, 0);
                self.clear_twin(index);
                self.made.set(index, key);
                self.keep_view(index, kept);
                (true, stale)
            } else {
                (false, stale)
            }
        };
        self.unmake_stale(index, stale);
        published
    }

    /// Makes the slots whose new view's upload has run
    /// ([`HostHeap::texture_slot_flip`]); returns how many.
    pub(crate) fn texture_slots_flip(&self) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let finished = crate::host::submissions().1;
        let ready: Vec<Flip> = {
            let mut flips = FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            if flips.is_empty() {
                return 0;
            }
            let own = std::ptr::from_ref(self) as usize;
            let (ready, wait): (Vec<Flip>, Vec<Flip>) =
                flips.drain(..).partition(|f| f.after <= finished && f.heap == own);
            *flips = wait;
            ready
        };
        // Held back by `show_new_later`: no longer once flipped.
        {
            let mut pending = NEW_PENDING.lock().unwrap_or_else(|e| e.into_inner());
            if !pending.is_empty() {
                for f in &ready {
                    pending.remove(&(f.heap, f.index, f.key));
                }
            }
        }
        let mut flipped = 0;
        let mut late_flipped = 0;
        let mut requeue = Vec::new();
        for f in ready {
            let _made = self.made.lock(f.index);
            let Some(shown) = self.made.get(f.index) else {
                continue;
            };
            if shown == f.key {
                continue;
            }
            // Written again since, or made null: that write is in the queue.
            // (A slot shown late is null until now.)
            let view = view_at(f.key as u32, (f.key >> 32) as u32);
            let there = shown != 0 || f.late.is_some();
            let (true, true, Some(view)) = (f.key != 0 && record_key(f.handle) == f.key, there, view) else {
                FLIPPED[1].fetch_add(1, Relaxed);
                LATE[4].fetch_add(u64::from(f.late.is_some()), Relaxed);
                continue;
            };
            // Its memory went meanwhile: the texture pass finds that.
            if f.late.is_some()
                && let View::Placed(_, resource, desc) = &view
            {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let len = crate::resource::placed_bytes(resource).unwrap_or(1);
                if crate::texture::mapped_bytes(address as *const u8, len as usize) == 0 {
                    LATE[4].fetch_add(1, Relaxed);
                    continue;
                }
            }
            // Wait until the first GPU upload into this pooled texture has finished executing
            // before exposing its chunk (requeue once if in flight, or leave for texture pass).
            if !show_uploaded()
                && safe_show()
                && let Some(since) = f.late
                && let Some(sent_sub) = view_unlanded(&view, false)
            {
                if let Some(after) = requeue_flip_after(sent_sub, finished, crate::frame::current().saturating_sub(since))
                {
                    let deferred = SAFE_SHOW_STATS[1].fetch_add(1, Relaxed) + 1;
                    if deferred == 1 || deferred.is_multiple_of(5000) {
                        tracing::info!(
                            held = SAFE_SHOW_STATS[0].load(Relaxed),
                            deferred,
                            given_up = SAFE_SHOW_STATS[2].load(Relaxed),
                            "texture slot flips deferred until first GPU upload lands (VICTORY_TEXTURE_SAFE_SHOW=0 disables)"
                        );
                    }
                    requeue.push(Flip { after, ..f });
                } else {
                    let given_up = SAFE_SHOW_STATS[2].fetch_add(1, Relaxed) + 1;
                    if given_up == 1 || given_up.is_multiple_of(500) {
                        tracing::info!(
                            held = SAFE_SHOW_STATS[0].load(Relaxed),
                            deferred = SAFE_SHOW_STATS[1].load(Relaxed),
                            given_up,
                            "texture safe-show flip skipped without active upload; left for texture pass"
                        );
                    }
                }
                continue;
            }
            if let Some(kept) = make(&view, self.at(f.index)) {
                #[cfg(feature = "diagnostics")]
                note_before(f.index, shown, if f.late.is_some() { "shown after its upload" } else { "flip" });
                self.put(f.index);
                #[cfg(feature = "diagnostics")]
                let was = shown;
                self.quick_is(f.index, 0);
                self.made.set(f.index, f.key);
                self.keep_view(f.index, kept);
                #[cfg(feature = "diagnostics")]
                if f.late.is_some() && was != 0 {
                    same_bytes(was, f.key);
                }
                if let Some(since) = f.late {
                    late_flipped += 1;
                    let frames = crate::frame::current().saturating_sub(since);
                    let n = LATE[0].fetch_add(1, Relaxed) + 1;
                    let all = LATE[1].fetch_add(frames, Relaxed) + frames;
                    let most = LATE[2].fetch_max(frames, Relaxed).max(frames);
                    if n == 1 || n.is_multiple_of(5000) {
                        tracing::info!(
                            "slots shown after their texture's upload (VICTORY_SHOW_AFTER=1), since the start: {n}, {:.2} frames after they were asked for, the longest {most}; the neutral texture meanwhile in {}; {} not shown any more by then",
                            all as f64 / n as f64,
                            LATE[3].load(Relaxed),
                            LATE[4].load(Relaxed)
                        );
                    }
                } else {
                    flipped += 1;
                }
            }
        }
        if !requeue.is_empty() {
            FLIPS.lock().unwrap_or_else(|e| e.into_inner()).extend(requeue);
        }
        FLIPPED[0].fetch_add(flipped as u64, Relaxed);
        flipped + late_flipped
    }

    /// For `crate::resource::slot_evict` (`VICTORY_SLOT_EVICT=1`; memory
    /// stack by skornuta, skornuta/victory-memory-stack 57fb136, GPL-3.0):
    /// every slot (title or dynamic) showing one of the host textures `raws`
    /// (raw pointers), as (index, raw, whether letting it go is safe, whether
    /// a draw's table showed it after frame `cutoff`). Safe: a title slot a
    /// draw read through a table lately, which that draw makes again by
    /// itself (`HostHeap::mirror_after`). Slots only shaders pick by index
    /// (nothing would make them again) and dynamic ones (a list not yet
    /// reset) are not. The second answer is the slot's table stamp
    /// ([`seen_since`]): a texture a draw reads through a table every frame
    /// never asks for its host copy again, so its last use says nothing of
    /// that.
    /// Scans `kept_raw` lock-free to avoid per-slot mutex acquisition in `slot_evict`.
    /// `(index, raw, evictable, seen_recently, is_bindless)` for slots showing any
    /// texture in `raws`.
    fn slots_showing_from_raws(
        kept_raw: &[std::sync::atomic::AtomicUsize],
        count: u32,
        sampler: bool,
        raws: &crate::host::ByCopy<usize>,
        frame: u64,
        cutoff: u64,
        allow_bindless: bool,
        tabled_stamp: impl Fn(u32) -> u32,
    ) -> Vec<(u32, usize, bool, bool)> {
        if raws.is_empty() {
            return Vec::new();
        }
        kept_raw
            .iter()
            .enumerate()
            .filter_map(|(i, hint)| {
                let raw = hint.load(std::sync::atomic::Ordering::Acquire);
                if raw == 0 || !raws.contains_key(&raw) {
                    return None;
                }
                let i = i as u32;
                let stamp = tabled_stamp(i);
                let ok = i < count && !sampler && (stamp != 0 || allow_bindless);
                Some((i, raw, ok, seen_since(stamp, cutoff, frame)))
            })
            .collect()
    }

    pub(crate) fn slots_showing(
        &self,
        raws: &crate::host::ByCopy<usize>,
        frame: u64,
        cutoff: u64,
        allow_bindless: bool,
    ) -> Vec<(u32, usize, bool, bool)> {
        Self::slots_showing_from_raws(
            &self.kept_raw,
            self.count,
            self.sampler,
            raws,
            frame,
            cutoff,
            allow_bindless,
            |i| self.tabled_stamp(i),
        )
    }

    /// Title slot `index` goes back to null at once, its host copy about to
    /// be let go by `crate::resource::slot_evict` (memory stack by skornuta,
    /// skornuta/victory-memory-stack 57fb136, GPL-3.0): as
    /// [`HostHeap::texture_slot_gone`] without its wait, for the copy is
    /// there and goes now. True if the slot was made.
    pub(crate) fn texture_slot_evicted(&self, index: u32) -> bool {
        let _made = self.made.lock(index);
        if self.made.get(index).is_none_or(|key| key == 0) {
            return false;
        }
        // (A wait of `texture_slot_gone` begun for this slot is over.)
        self.texture_slot_here(index);
        self.unmake(index);
        true
    }

    /// The memory of the texture title slot `index` views is there (again):
    /// see [`HostHeap::texture_slot_gone`].
    pub(crate) fn texture_slot_here(&self, index: u32) {
        if self.away_count.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return;
        }
        let mut away = self.away.lock().unwrap_or_else(|e| e.into_inner());
        if away.remove(&index).is_some() {
            self.away_count.store(away.len(), std::sync::atomic::Ordering::Release);
        }
    }

    /// Makes host slot `index` null again, as it is before its view is
    /// made: a null view of the kind it held. Under its lock ([`Made`]).
    fn unmake(&self, index: u32) {
        self.quick_is(index, 0);
        self.tlas_gen_is(index, 0);
        let Some(key) = self.made.get(index) else {
            return;
        };
        self.made.set(index, 0);
        if key == 0 {
            return;
        }
        let stand = match view_at(key as u32, (key >> 32) as u32) {
            Some(view) if waits_gray(&view) => neutral_for(&view, self.at(index)),
            Some(view) => {
                null_for(&view, self.at(index));
                None
            }
            None => {
                null_view(self.at(index));
                None
            }
        };
        self.put(index);
        self.clear_twin(index);
        self.write_stride(index, 0);
        self.write_address(index, 0);
        self.keep(index, stand);
        self.untrack_rtas(index);
    }

    /// The slots [`HostHeap::note_buffer`] found stale for slot `index`, with
    /// what they were made from then, become null. None of their locks is
    /// held here; one made from another record meanwhile is left as it is.
    fn unmake_stale(&self, index: u32, stale: Vec<(u32, u64)>) {
        for (slot, key) in stale {
            if slot == index || key == 0 {
                continue;
            }
            let _made = self.made.lock(slot);
            if self.made.get(slot) == Some(key) {
                self.unmake(slot);
            }
        }
    }

    /// Title slot `index` is a table's ([`HostHeap::tabled`]). `read`: a
    /// draw read it through the table and brought what it views up to
    /// date, so the slot leaves the queue of textures picked by index; the
    /// caller makes the host slot in place ([`HostHeap::mirror`]), as the
    /// pass would have, for a shader that picks it by index all the same.
    pub(crate) fn texture_slot_tabled(&self, index: u32, read: bool) {
        self.tabled_in(index, read, crate::frame::current());
    }

    /// [`HostHeap::texture_slot_tabled`] in frame `frame`.
    fn tabled_in(&self, index: u32, read: bool, frame: u64) {
        self.tabled_in_as(index, read, frame, tabled_reread());
    }

    /// [`HostHeap::tabled_in`], with [`tabled_reread`] as `reread` says.
    fn tabled_in_as(&self, index: u32, read: bool, frame: u64, reread: bool) {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(stamp) = self.tabled.get(index as usize) else {
            return;
        };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        let old = stamp.load(Relaxed);
        if !read {
            if old & !TABLED_READ != now {
                stamp.store(now, Relaxed);
            }
            return;
        }
        // Once per slot and frame: tables are read by every draw.
        if old != now | TABLED_READ {
            stamp.store(now | TABLED_READ, Relaxed);
            if tabled_out() {
                // Not in the queue: nothing to take out.
                if self.queued(index) == Some(false) {
                    not_taken(super::queue_site::TABLE);
                    return;
                }
                let mut textures = self.queue(super::queue_site::TABLE);
                if textures.take_out(index) {
                    TABLED_WRITES[1].fetch_add(1, Relaxed);
                }
            }
        } else if tabled_out() && reread && self.queued(index) == Some(true) {
            // Read again in the frame of its first read, and queued since
            // that read (the title wrote it again, due `TABLED_GRACE` frames
            // on): this draw brought it up to date too. Asked by the marks
            // alone (without them, every read would take the lock).
            let mut textures = self.queue(super::queue_site::TABLE);
            if textures.take_out(index) {
                TABLED_WRITES[1].fetch_add(1, Relaxed);
                TABLED_WRITES[2].fetch_add(1, Relaxed);
            }
        }
    }

    /// Whether title slot `index` is in the queue of textures picked by
    /// index, by its marks ([`QueueMarks`]; false if they are not used).
    pub(crate) fn texture_slot_queued(&self, index: u32) -> bool {
        self.queued(index) == Some(true)
    }

    /// Whether title slot `index` was a table's within the last
    /// [`TABLED_FRAMES`] frames before `frame` (never, if such slots are
    /// to be queued as any other).
    fn tabled_lately(&self, index: u32, frame: u64) -> bool {
        let stamp = self.tabled_stamp(index) & !TABLED_READ;
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        tabled_out() && stamp != 0 && u64::from(now.wrapping_sub(stamp)) <= TABLED_FRAMES
    }

    /// What `tabled` holds for title slot `index`; 0: never a table's.
    fn tabled_stamp(&self, index: u32) -> u32 {
        self.tabled
            .get(index as usize)
            .map_or(0, |s| s.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// The queue's part of a write of title slot `index` in `frame`:
    /// `texture`, whether it now holds a view of a texture the title may
    /// fill; `seen` as for [`HostHeap::note_buffer`].
    fn queue_texture(&self, index: u32, texture: bool, seen: bool, frame: u64) {
        let stamp = if tabled_out() { self.tabled_stamp(index) } else { 0 };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        // A table's slot lately: the draw that reads it uploads its
        // texture, so its write waits for that draw.
        let lately = stamp != 0 && u64::from(now.wrapping_sub(stamp & !TABLED_READ)) <= TABLED_FRAMES;
        // Made now by a draw of this frame that read it through a table:
        // up to date.
        let read_now = seen && stamp == now | TABLED_READ;
        let keeps = texture && !read_now;
        // Nothing changes when a slot made (not written) is one the queue
        // holds: it stays as it is (`TextureQueue::written`); or when the
        // slot is to leave a queue that does not hold it. (A write always
        // changes the queue.)
        let unchanged_if_queued = match (keeps, seen) {
            (true, true) => Some(true),
            (true, false) => None,
            (false, _) => Some(false),
        };
        if unchanged_if_queued.is_some() && self.queued(index) == unchanged_if_queued {
            not_taken(super::queue_site::WRITE);
            return;
        }
        let mut textures = self.queue(super::queue_site::WRITE);
        if keeps {
            let due = if lately && !seen {
                TABLED_WRITES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                frame + TABLED_GRACE
            } else {
                0
            };
            textures.written(index, frame, due, seen);
        } else {
            textures.remove(index);
        }
    }

    /// Title slot `index` lies in a table a draw reads or had made afresh:
    /// what it holds is the draw's to make ([`HostHeap::copied_tabled`]).
    pub(crate) fn slot_tabled(&self, index: u32) {
        self.tabled_in(index, false, crate::frame::current());
    }

    /// The title slots that hold buffer views.
    pub(crate) fn buffer_slots(&self) -> Vec<u32> {
        self.buffers.all(|_| true)
    }

    /// Of [`HostHeap::buffer_slots`], those of one of `parts` parts: every
    /// slot is in the same part each time.
    pub(crate) fn buffer_slots_of(&self, part: u32, parts: u32) -> Vec<u32> {
        self.buffers.all(|slot| slot % parts == part)
    }

    /// The title slots whose buffer view was written, or went, since the
    /// last call.
    pub(crate) fn buffer_changes(&self) -> Vec<u32> {
        self.changed.take()
    }

    /// Records what title slot `index` now holds for shaders that pick
    /// buffers from the heap: its element stride in the table, and whether
    /// it is a buffer view at all.
    /// `seen`: the slot was not written now, a draw or a pass made its
    /// host slot from what it held.
    /// Returns the title slots whose placed texture view the write made
    /// stale ([`Spans`]), each with the record its host slot is made from:
    /// out of the queue of textures already, their host slots are the
    /// caller's to make null when it has let go of its own slot's lock
    /// ([`HostHeap::unmake_stale`]).
    fn note_buffer(&self, index: u32, view: Option<&View>, seen: bool) -> Vec<(u32, u64)> {
        if self.sampler {
            return Vec::new();
        }
        // Measured for the texture side of the same gap (textures a shader
        // picks by a computed index are neither made, if placed, nor
        // uploaded): slots written with a placed texture view, and with a
        // view of a texture object.
        let texture = match view {
            Some(View::Placed(false, resource, _)) if resource[0] != 1 => {
                PLACED_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                true
            }
            Some(View::Shader(r, desc))
                if !is_rtas_desc(*desc)
                    && crate::resource::buffer_bytes(*r as crate::object::This).is_none() =>
            {
                OBJECT_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                // A texture the host renders to or writes: nothing for the
                // pass to bring up to date ([`queue_host_textures`]).
                queue_host_textures() || crate::resource::title_fills(*r as crate::object::This) || {
                    host_texture_left_out();
                    false
                }
            }
            _ => false,
        };
        self.queue_texture(index, texture, seen, crate::frame::current());
        // The memory a placed texture view describes. Not for a slot
        // tables read (thousands of writes a frame, each read by its
        // draw): no pass looks at it, and the same texture's view in a
        // slot shaders pick by index says what it says.
        let placed_view = match view {
            Some(View::Placed(false, resource, desc))
                if resource[0] != 1 && !self.tabled_lately(index, crate::frame::current()) =>
            {
                // (And the level the view starts at: word 4 of a texture
                // view's description, after format, dimension, mapping
                // and a pad.)
                let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let held = crate::resource::placed_bytes_from(resource, crate::resource::first_mip(desc));
                Some((resource, at, desc[4], held.map_or(u64::MAX, |held| at.saturating_add(held))))
            }
            _ => None,
        };
        // (Under the slot's lock, as every write of it: whether it is in
        // `spanned` changes only here.)
        let in_spans = |index: u32| {
            let bit = 1u64 << (index % 64);
            self.spanned.0.get(index as usize / 64).is_none_or(|w| w.load(std::sync::atomic::Ordering::Acquire) & bit != 0)
        };
        let stale = if placed_view.is_none() && !in_spans(index) && spans_quick() {
            SPANS_QUICK[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Vec::new()
        } else {
            use std::sync::atomic::Ordering::Relaxed;
            SPANS_QUICK[1].fetch_add(1, Relaxed);
            let mut placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            let span = placed_view.and_then(|(resource, start, first, held)| {
                Some((start, start.saturating_add(placed.bytes(resource)?), first, held))
            });
            match span {
                Some((start, end, first, held)) => {
                    SPANNED[0].fetch_min(start, Relaxed);
                    SPANNED[1].fetch_max(end, Relaxed);
                    placed.rule = stale_rule();
                    self.spanned.put(index);
                    let stale = placed.note(index, start, end, !seen);
                    placed.shows(index, first, held);
                    // (Under the lock of `placed`: a later write of one of
                    // them comes by here before it makes the slot.)
                    stale.into_iter().map(|slot| (slot, self.made.get(slot).unwrap_or(0))).collect()
                }
                None => {
                    placed.forget(index);
                    self.spanned.remove(index);
                    Vec::new()
                }
            }
        };
        if !stale.is_empty() {
            STALE[0].fetch_add(stale.len() as u64, std::sync::atomic::Ordering::Relaxed);
            // Only the ones the queue may hold.
            let queued: Vec<u32> = stale.iter().map(|&(slot, _)| slot).filter(|&slot| self.queued(slot) != Some(false)).collect();
            if queued.is_empty() {
                not_taken(super::queue_site::STALE);
            } else {
                let mut textures = self.queue(super::queue_site::STALE);
                for slot in queued {
                    textures.remove(slot);
                }
            }
        }
        let (stride, kind) = view.map_or((None, 0), view_stride_and_kind);
        self.write_stride(index, stride.unwrap_or(0) | kind);
        self.write_address(index, view.and_then(view_address).unwrap_or(0));
        let was = if stride.is_some() {
            self.buffers.put(index);
            true
        } else {
            self.buffers.remove(index)
        };
        if was {
            self.changed.put(index);
        }
        stale
    }

    /// Writes `word` (stride | format kind) for view-heap slot `index` into
    /// the host's [`victory_shader::emit::SLOT_STRIDES`] table, skipping the
    /// write-combining store when `stride_shadow` already holds `word`.
    #[inline]
    fn write_stride(&self, index: u32, word: u32) {
        if let Some((_, _, data)) = &self.strides
            && index < victory_shader::emit::SLOT_STRIDES_COUNT
        {
            if let Some(cached) = self.stride_shadow.get(index as usize) {
                if cached.load(std::sync::atomic::Ordering::Relaxed) == word {
                    return;
                }
                cached.store(word, std::sync::atomic::Ordering::Relaxed);
            }
            // SAFETY: inside the mapping; shaders read it while we write (a
            // single aligned dword: either value is one the slot had, and
            // dynamic slots are exclusively owned until submission finishes).
            unsafe { (*data as *mut u32).add(index as usize).write_volatile(word) };
        }
    }

    /// Writes the 64-bit title base address for view-heap slot `index` into
    /// the host's [`victory_shader::emit::SLOT_VIEW_ADDRESSES`] table, skipping
    /// the write-combining store when `address_shadow` already holds `address`.
    #[inline]
    fn write_address(&self, index: u32, address: u64) {
        if let Some((_, _, data)) = &self.addresses
            && index < victory_shader::emit::SLOT_STRIDES_COUNT
        {
            if let Some(cached) = self.address_shadow.get(index as usize) {
                if cached.load(std::sync::atomic::Ordering::Relaxed) == address {
                    return;
                }
                cached.store(address, std::sync::atomic::Ordering::Relaxed);
            }
            // SAFETY: inside the `SLOT_STRIDES_COUNT * 8` mapping; single
            // aligned 64-bit store so concurrent shader reads see either the
            // old or new address without torn low/high dwords.
            unsafe { (*data as *mut u64).add(index as usize).write_volatile(address) };
        }
    }

    /// Identity of this host heap instance (see [`release`]).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Gives back `n` dynamic slots from `first` (an index [`dynamic`]
    /// returned), only if `id` matches this host heap.
    ///
    /// [`dynamic`]: HostHeap::dynamic
    pub(crate) fn release(&self, id: u64, first: u32, n: u32) {
        if id != self.id || n == 0 {
            return;
        }
        let Some(at) = first.checked_sub(self.count) else {
            return;
        };
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let retired_pins = self.release_dynamic_rtas_ranges(&[(first, n)]);
        let given = guard.clear_taken(at as usize, n as usize);
        if given > 0 {
            self.free.fetch_add(given, std::sync::atomic::Ordering::Relaxed);
            self.too_long.store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
            self.note_room();
        }
        drop(guard);
        for pin in retired_pins {
            crate::host::retire(pin);
        }
    }

    /// Gives back a batch of `(id, first, n)` dynamic slot ranges under a
    /// single [`Self::next`] lock acquisition.
    pub(crate) fn release_batch(&self, ranges: &[(u64, u32, u32)]) {
        if ranges.is_empty() {
            return;
        }
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let valid_ranges: Vec<(u32, u32)> = if self.rtas_count.load(std::sync::atomic::Ordering::Acquire) > 0
            || self.pin_count.load(std::sync::atomic::Ordering::Acquire) > 0
        {
            ranges
                .iter()
                .filter_map(|&(id, first, n)| (id == self.id && n > 0 && first >= self.count).then_some((first, n)))
                .collect()
        } else {
            Vec::new()
        };
        let retired_pins = self.release_dynamic_rtas_ranges(&valid_ranges);
        let mut total_given = 0u32;
        for &(id, first, n) in ranges {
            if id != self.id || n == 0 {
                continue;
            }
            let Some(at) = first.checked_sub(self.count) else {
                continue;
            };
            total_given += guard.clear_taken(at as usize, n as usize);
        }
        if total_given > 0 {
            self.free.fetch_add(total_given, std::sync::atomic::Ordering::Relaxed);
            self.too_long.store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
            self.note_room();
        }
        drop(guard);
        for pin in retired_pins {
            crate::host::retire(pin);
        }
    }

    /// Makes slot `index` (a dynamic one) from `view`; a null view if the
    /// host cannot.
    pub(crate) fn make_at(&self, index: u32, view: &View) {
        self.make_at_inner(index, view, false, None);
    }

    /// Like [`HostHeap::make_at`], assuming the caller has already settled pending
    /// residency work once for the table and batching copies through `copies`.
    pub(crate) fn make_at_settled(&self, index: u32, view: &View, copies: &mut PendingCopies) {
        self.make_at_inner(index, view, true, Some(copies));
    }

    #[inline]
    fn note_written(&self, index: u32) {
        #[cfg(feature = "diagnostics")]
        if let Some(written) = self.written.get(index as usize) {
            written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = index;
    }

    fn make_at_inner(
        &self,
        index: u32,
        view: &View,
        settled: bool,
        copies: Option<&mut PendingCopies>,
    ) {
        let cur_tlas_gen = (!self.sampler && crate::hwrt::active() && is_rtas_srv(view))
            .then(crate::hwrt::tlas_generation);
        let has_twin_slot = index < self.twins.len() as u32;
        let want_twin = has_twin_slot && twinned(view);
        let has_kept;
        let rtas_gpu_va;
        let kept_val;
        if let Some(copies) = copies
            && !self.sampler
        {
            copies.bind_heap(self.id(), self.step as usize);
            let clear_existing_twin = !want_twin
                && has_twin_slot
                && self.twins[index as usize].load(std::sync::atomic::Ordering::Relaxed);
            let (stage_primary, stage_twin) = copies.alloc_stage_pair(want_twin || clear_existing_twin);
            let at_handle = stage_primary.unwrap_or_else(|| self.cpu_inner(index, settled));
            let twin_handle = want_twin
                .then(|| stage_twin.unwrap_or_else(|| self.cpu_inner(self.raw + index, settled)));
            let kept = make_twinned(view, at_handle, twin_handle);
            let stand = match &kept {
                Some(_) => None,
                None if waits_gray(view) => neutral_for(view, at_handle),
                None => {
                    null_for(view, at_handle);
                    None
                }
            };
            self.note_written(index);
            if let Some(src) = stage_primary {
                copies.push_staged(index, self.cpu_inner(index, settled), src);
            }
            has_kept = kept.is_some();
            rtas_gpu_va = kept.as_ref().and_then(|o| o.as_ref()).map_or(0, |kv| kv.rtas_gpu_va);
            kept_val = kept.flatten().or_else(|| stand.map(KeptView::from));
            if has_kept && want_twin {
                if let Some(shown) = self.twins.get(index as usize) {
                    if let Some(twin_src) = stage_twin {
                        self.note_written(self.raw + index);
                        copies.push_staged(self.raw + index, self.cpu_inner(self.raw + index, settled), twin_src);
                    }
                    shown.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            } else {
                self.clear_twin_staged(index, settled, stage_twin, copies);
            }
        } else {
            let kept = make_twinned(view, self.at_inner(index, settled), self.twin_inner(index, settled));
            let stand = match &kept {
                Some(_) => None,
                None if waits_gray(view) => neutral_for(view, self.at_inner(index, settled)),
                None => {
                    null_for(view, self.at_inner(index, settled));
                    None
                }
            };
            self.copy_to_inner(index, 0, settled);
            has_kept = kept.is_some();
            rtas_gpu_va = kept.as_ref().and_then(|o| o.as_ref()).map_or(0, |kv| kv.rtas_gpu_va);
            kept_val = kept.flatten().or_else(|| stand.map(KeptView::from));
            self.twin_made_inner(index, has_kept && twinned(view), settled);
        }
        self.write_stride(index, if has_kept { view_stride_word(view) } else { 0 });
        self.write_address(index, view_address(view).unwrap_or(0));
        self.keep_view(index, kept_val);
        if !self.sampler
            && let Some(gen_before) = cur_tlas_gen
            && let Some(console_va) = rtas_console_va(view)
        {
            self.track_rtas(
                index,
                0,
                console_va,
                if has_kept { gen_before } else { 0 },
                rtas_gpu_va,
                true,
            );
        } else {
            self.untrack_rtas(index);
        }
    }

    /// Makes slot `index` (a dynamic one) the view the record `words` names,
    /// from this thread's descriptor of it if the recording `recording` has
    /// made one, else as [`HostHeap::make_at`] does, and keeps that
    /// ([`ListViews`]). What is known of the record in this recording;
    /// `None` (the slot is not made): not a view kept so.
    pub(crate) fn make_listed(&self, recording: u64, words: [u32; 3], index: u32) -> Option<Listed> {
        let mut copies = PendingCopies::new();
        let listed = self.make_listed_batched(recording, words, index, &mut copies)?;
        copies.flush();
        Some(listed)
    }

    /// Like [`HostHeap::make_listed`], accumulating descriptor copies into `copies`
    /// so an entire table can flush with coalesced `CopyDescriptors` calls, assuming
    /// pending residency work has already been settled for the batch.
    pub(crate) fn make_listed_batched(
        &self,
        recording: u64,
        words: [u32; 3],
        index: u32,
        copies: &mut PendingCopies,
    ) -> Option<Listed> {
        if self.sampler {
            return None;
        }
        copies.bind_heap(self.id(), self.step as usize);
        LIST_VIEWS.with(|views| {
            let mut views = views.borrow_mut();
            if views.is_none() {
                *views = Some(ListViews::new()?);
            }
            let views = views.as_mut()?;
            if views.recording != recording {
                views.recording = recording;
                views.made.clear();
            }
            let twins = self.twins.get(index as usize).is_some();
            if !views.made.contains_key(&words) {
                let at = 2 * views.made.len() as u32;
                let inserted = view_with_words(words, |view| {
                    // (Constant buffers copy bytes per draw; TLAS views can rebuild across frames.)
                    let is_tlas = crate::hwrt::active() && is_rtas_srv(view);
                    if at >= ListViews::SLOTS || matches!(view, View::Constant(..)) || is_tlas {
                        return None;
                    }
                    let twin = twinned(view);
                    let twin_slot = listed_twin_slot(twin, twins, views.slot(at + 1));
                    let kept = make_twinned(view, views.slot(at), twin_slot)?;
                    let stride_word = view_stride_word(view);
                    let address = view_address(view).unwrap_or(0);
                    let listed = Listed {
                        kind: crate::draw::view_kind(view),
                        texture: is_texture_view(view),
                        ready: (0, 0, false),
                        tabled: None,
                    };
                    Some(ListView {
                        view: view.clone(),
                        at,
                        twin,
                        twin_made: twin_slot.is_some(),
                        stride_word,
                        address,
                        kept,
                        listed,
                    })
                })?;
                let list_view = inserted?;
                views.made.insert(words, list_view);
            }
            let (made_at, made_twin, made_twin_made) = {
                let m = &views.made[&words];
                (m.at, m.twin, m.twin_made)
            };
            if made_twin && twins && !made_twin_made {
                let main_slot = views.slot(made_at);
                let twin_slot = views.slot(made_at + 1);
                let m = views.made.get_mut(&words)?;
                m.kept = make_twinned(&m.view, main_slot, Some(twin_slot))?;
                m.twin_made = true;
            }
            let made = &views.made[&words];
            let main_slot = views.slot(made.at);
            self.note_written(index);
            copies.push_listed(index, self.cpu_inner(index, true), main_slot, views.step);
            if made.twin && twins {
                let twin_slot = views.slot(made.at + 1);
                self.note_written(self.raw + index);
                copies.push_listed(
                    self.raw + index,
                    self.cpu_inner(self.raw + index, true),
                    twin_slot,
                    views.step,
                );
                self.twins[index as usize].store(true, std::sync::atomic::Ordering::Relaxed);
            } else {
                self.clear_twin_batched(index, true, copies);
            }
            self.write_stride(index, made.stride_word);
            self.write_address(index, made.address);
            self.keep_ref(index, made.kept.as_ref().map(|k| &k.resource));
            self.untrack_rtas(index);
            Some(made.listed)
        })
    }

    /// As [`HostHeap::copy_to`], from the slot `from`, which the card does not
    /// see.
    #[allow(dead_code)]
    fn copy_from(&self, to: u32, from: D3D12_CPU_DESCRIPTOR_HANDLE) {
        self.note_written(to);
        let Some(host) = host() else { return };
        // SAFETY: a slot of our heap, and one of this thread's heap.
        unsafe { host.device.CopyDescriptorsSimple(1, self.cpu(to), from, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
    }

    /// Makes slot `index` read nothing: a null view, or a plain sampler.
    pub(crate) fn make_null(&self, index: u32) {
        self.make_null_inner(index, false, None);
    }

    /// Like [`HostHeap::make_null`], assuming the caller has already settled pending
    /// residency work once for the table and batching copies through `copies`.
    pub(crate) fn make_null_settled(&self, index: u32, copies: &mut PendingCopies) {
        self.make_null_inner(index, true, Some(copies));
    }

    fn make_null_inner(&self, index: u32, settled: bool, copies: Option<&mut PendingCopies>) {
        if self.sampler {
            self.null_sampler(index);
            self.clear_twin_inner(index, settled);
        } else if let Some(copies) = copies {
            copies.bind_heap(self.id(), self.step as usize);
            let need_twin = self
                .twins
                .get(index as usize)
                .is_some_and(|m| m.load(std::sync::atomic::Ordering::Relaxed));
            let (stage_primary, stage_twin) = copies.alloc_stage_pair(need_twin);
            let at_handle = stage_primary.unwrap_or_else(|| self.cpu_inner(index, settled));
            null_view(at_handle);
            self.note_written(index);
            if let Some(src) = stage_primary {
                copies.push_staged(index, self.cpu_inner(index, settled), src);
            }
            self.write_stride(index, 0);
            self.write_address(index, 0);
            self.clear_twin_staged(index, settled, stage_twin, copies);
        } else {
            null_view(self.at_inner(index, settled));
            self.copy_to_inner(index, 0, settled);
            self.write_stride(index, 0);
            self.write_address(index, 0);
            self.clear_twin_inner(index, settled);
        }
        self.keep(index, None);
        self.untrack_rtas(index);
    }

    /// Where the raw twin of slot `index` is made.
    fn twin(&self, index: u32) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        self.twin_inner(index, false)
    }

    fn twin_inner(&self, index: u32, settled: bool) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        (index < self.twins.len() as u32).then(|| staged(self.sampler, 1).unwrap_or_else(|| self.cpu_inner(self.raw + index, settled)))
    }

    /// The raw twin of slot `index` was made by this thread ([`make_twinned`]),
    /// or is a null view if it was not.
    fn twin_made(&self, index: u32, made: bool) {
        self.twin_made_inner(index, made, false);
    }

    fn twin_made_inner(&self, index: u32, made: bool, settled: bool) {
        if !made {
            return self.clear_twin_inner(index, settled);
        }
        if let Some(shown) = self.twins.get(index as usize) {
            if self.twin_inner(index, settled).is_some() {
                self.copy_to_inner(self.raw + index, 1, settled);
            }
            shown.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// The raw twin of slot `index` is a null view again.
    fn clear_twin(&self, index: u32) {
        self.clear_twin_inner(index, false);
    }

    fn clear_twin_inner(&self, index: u32, settled: bool) {
        if let Some(made) = self.twins.get(index as usize)
            && made.swap(false, std::sync::atomic::Ordering::Relaxed)
        {
            null_buffer_view(self.at_inner(self.raw + index, settled));
            self.copy_to_inner(self.raw + index, 0, settled);
        }
    }

    fn clear_twin_batched(&self, index: u32, settled: bool, copies: &mut PendingCopies) {
        if let Some(made) = self.twins.get(index as usize)
            && made.swap(false, std::sync::atomic::Ordering::Relaxed)
        {
            self.note_written(self.raw + index);
            if let Some(src) = copies.alloc_stage_one() {
                null_buffer_view(src);
                copies.push_staged(self.raw + index, self.cpu_inner(self.raw + index, settled), src);
            } else {
                null_buffer_view(self.cpu_inner(self.raw + index, settled));
            }
        }
    }

    fn clear_twin_staged(
        &self,
        index: u32,
        settled: bool,
        stage: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
        copies: &mut PendingCopies,
    ) {
        if let Some(made) = self.twins.get(index as usize)
            && made.swap(false, std::sync::atomic::Ordering::Relaxed)
        {
            self.note_written(self.raw + index);
            if let Some(src) = stage {
                null_buffer_view(src);
                copies.push_staged(self.raw + index, self.cpu_inner(self.raw + index, settled), src);
            } else {
                null_buffer_view(self.cpu_inner(self.raw + index, settled));
            }
        }
    }

    /// Slot `index` now views `resource` (or nothing of the host's).
    fn keep(&self, index: u32, resource: Option<ID3D12Resource>) {
        use windows::core::Interface;
        let raw = resource.as_ref().map_or(0, |r| Interface::as_raw(r) as usize);
        self.keep_inner(index, raw, PinOp::Clear, || resource);
    }

    /// Borrowed equivalent of [`HostHeap::keep`] that avoids cloning when the
    /// slot already holds the same resource.
    fn keep_ref(&self, index: u32, resource: Option<&ID3D12Resource>) {
        use windows::core::Interface;
        let raw = resource.map_or(0, |r| Interface::as_raw(r) as usize);
        self.keep_inner(index, raw, PinOp::Clear, || resource.cloned());
    }

    /// Slot `index` now views `kept` (resource plus optional `Arc<HostAs>` pin).
    fn keep_view(&self, index: u32, kept: Kept) {
        use windows::core::Interface;
        match kept {
            Some(KeptView { resource, owner, .. }) => {
                let raw = Interface::as_raw(&resource) as usize;
                self.keep_inner(index, raw, PinOp::Set(owner), || Some(resource));
            }
            None => self.keep_inner(index, 0, PinOp::Clear, || None),
        }
    }

    fn keep_inner(
        &self,
        index: u32,
        raw: usize,
        pin_op: PinOp,
        make: impl FnOnce() -> Option<ID3D12Resource>,
    ) {
        use std::sync::atomic::Ordering::{Acquire, Release};
        use windows::core::Interface;
        let Some(hint) = self.kept_raw.get(index as usize) else {
            return;
        };
        if matches!(pin_op, PinOp::Clear)
            && hint.load(Acquire) == raw
            && (raw == 0 || self.pin_count.load(Acquire) == 0 || !self.pin_slots.has(index))
        {
            return;
        }
        let Some(slot) = self.kept.get(index as usize) else {
            return;
        };
        let (old, old_pin) = {
            let mut slot = slot.lock().unwrap_or_else(|e| e.into_inner());
            let same_raw = slot.as_ref().map_or(0, |r| Interface::as_raw(r) as usize) == raw;
            if same_raw
                && matches!(pin_op, PinOp::Clear)
                && (raw == 0 || self.pin_count.load(Acquire) == 0 || !self.pin_slots.has(index))
            {
                hint.store(raw, Release);
                return;
            }
            let old = if same_raw {
                None
            } else {
                std::mem::replace(&mut *slot, make())
            };
            let old_pin = match pin_op {
                PinOp::Set(Some(pin)) => {
                    let mut pins = self.kept_pins.lock().unwrap_or_else(|e| e.into_inner());
                    let prev = pins.insert(index, pin);
                    if prev.is_none() {
                        self.pin_slots.put(index);
                        self.pin_count.fetch_add(1, Release);
                    }
                    prev
                }
                PinOp::Clear | PinOp::Set(None) => {
                    if self.pin_count.load(Acquire) > 0 && self.pin_slots.has(index) {
                        let mut pins = self.kept_pins.lock().unwrap_or_else(|e| e.into_inner());
                        let prev = pins.remove(&index);
                        if prev.is_some() {
                            self.pin_slots.remove(index);
                            self.pin_count.fetch_sub(1, Release);
                        }
                        prev
                    } else {
                        None
                    }
                }
            };
            hint.store(raw, Release);
            (old, old_pin)
        };
        // A running submission may still read the old resource/pin through
        // this slot.
        if let Some(old) = old {
            crate::host::retire_resource(old);
        }
        if let Some(pin) = old_pin {
            crate::host::retire(pin);
        }
    }

    fn same_rtas_pin(&self, index: u32, pin: &std::sync::Arc<dyn std::any::Any + Send + Sync>) -> bool {
        if self.pin_count.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return false;
        }
        self.kept_pins
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&index)
            .is_some_and(|cur| std::ptr::addr_eq(std::sync::Arc::as_ptr(cur), std::sync::Arc::as_ptr(pin)))
    }

    fn track_rtas(
        &self,
        index: u32,
        key: u64,
        console_va: u64,
        cur_tlas_gen: u64,
        cur_gpu_va: u64,
        dynamic: bool,
    ) {
        let mut slots = self.rtas_slots.lock().unwrap_or_else(|e| e.into_inner());
        let prev = slots.insert(
            index,
            RtasTracked {
                key,
                console_va,
                cur_tlas_gen,
                cur_gpu_va,
                dynamic,
            },
        );
        if prev.is_none() {
            self.rtas_count.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    }

    fn untrack_rtas(&self, index: u32) {
        if self.rtas_count.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return;
        }
        let removed = self
            .rtas_slots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&index)
            .is_some();
        if removed {
            self.rtas_count.fetch_sub(1, std::sync::atomic::Ordering::Release);
        }
    }

    fn release_dynamic_rtas_ranges(
        &self,
        ranges: &[(u32, u32)],
    ) -> Vec<std::sync::Arc<dyn std::any::Any + Send + Sync>> {
        if ranges.is_empty() {
            return Vec::new();
        }
        let in_ranges = |slot: u32| {
            slot >= self.count
                && ranges
                    .iter()
                    .any(|&(first, n)| slot >= first && slot < first.saturating_add(n))
        };
        if self.rtas_count.load(std::sync::atomic::Ordering::Acquire) > 0 {
            let mut slots = self.rtas_slots.lock().unwrap_or_else(|e| e.into_inner());
            let mut removed = 0usize;
            slots.retain(|&slot, _| {
                if in_ranges(slot) {
                    removed += 1;
                    false
                } else {
                    true
                }
            });
            if removed > 0 {
                self.rtas_count.fetch_sub(removed, std::sync::atomic::Ordering::Release);
            }
        }
        let mut retired = Vec::new();
        if self.pin_count.load(std::sync::atomic::Ordering::Acquire) > 0 {
            let mut pins = self.kept_pins.lock().unwrap_or_else(|e| e.into_inner());
            let keys: Vec<u32> = pins.keys().copied().filter(|&slot| in_ranges(slot)).collect();
            let removed = keys.len();
            for slot in keys {
                if let Some(pin) = pins.remove(&slot) {
                    self.pin_slots.remove(slot);
                    retired.push(pin);
                }
            }
            if removed > 0 {
                self.pin_count.fetch_sub(removed, std::sync::atomic::Ordering::Release);
            }
        }
        retired
    }

    pub(crate) fn refresh_rtas_slots(&self) {
        if !crate::hwrt::active()
            || self.sampler
            || self.rtas_count.load(std::sync::atomic::Ordering::Acquire) == 0
        {
            return;
        }
        self.refresh_rtas_slots_with(
            true,
            crate::hwrt::tlas_generation,
            crate::hwrt::tlas_for_descriptor,
        );
    }

    fn refresh_rtas_slots_with(
        &self,
        hw_rt: bool,
        get_gen: impl Fn() -> u64,
        lookup: impl Fn(u64) -> Option<(u64, ID3D12Resource, std::sync::Arc<dyn std::any::Any + Send + Sync>)>,
    ) {
        if !hw_rt
            || self.sampler
            || self.rtas_count.load(std::sync::atomic::Ordering::Acquire) == 0
        {
            return;
        }
        let latest_gen = get_gen();
        let candidates: Vec<(u32, RtasTracked)> = {
            let slots = self.rtas_slots.lock().unwrap_or_else(|e| e.into_inner());
            slots
                .iter()
                .filter(|(_, tracked)| {
                    tracked.cur_tlas_gen != latest_gen || tracked.cur_tlas_gen == 0
                })
                .map(|(&index, &tracked)| (index, tracked))
                .collect()
        };
        if candidates.is_empty() {
            return;
        }
        let Some(host) = host() else {
            return;
        };
        crate::host::settle();
        for (index, tracked) in candidates {
            let _held = (!tracked.dynamic).then(|| self.made.lock(index));
            let still_tracked = {
                let slots = self.rtas_slots.lock().unwrap_or_else(|e| e.into_inner());
                slots.get(&index).is_some_and(|cur| {
                    cur.key == tracked.key
                        && cur.console_va == tracked.console_va
                        && cur.dynamic == tracked.dynamic
                })
            };
            if !still_tracked {
                continue;
            }
            if !tracked.dynamic {
                let cur_made = self.made.get(index).unwrap_or(0);
                let expected_made = if tracked.cur_gpu_va != 0 { tracked.key } else { 0 };
                if cur_made != expected_made {
                    self.untrack_rtas(index);
                    continue;
                }
            }
            let check_gen = get_gen();
            match lookup(tracked.console_va) {
                Some((gpu_va, resource, pin)) => {
                    let needs_rewrite = gpu_va != tracked.cur_gpu_va
                        || !self.same_rtas_pin(index, &pin);
                    if needs_rewrite {
                        write_rtas_srv(&host.device, gpu_va, self.at_inner(index, true));
                        self.copy_to_inner(index, 0, true);
                        if !tracked.dynamic {
                            let pin_slot = should_pin_descriptor(false, true, hw_rt, true);
                            self.made.set(index, if pin_slot { tracked.key } else { 0 });
                            self.quick_is(index, if pin_slot { tracked.key } else { 0 });
                            self.tlas_gen_is(
                                index,
                                if pin_slot && !self.tlas_gen.is_empty() {
                                    check_gen
                                } else {
                                    0
                                },
                            );
                        }
                        self.keep_view(
                            index,
                            Some(KeptView {
                                resource,
                                owner: Some(pin),
                                rtas_gpu_va: gpu_va,
                            }),
                        );
                    } else if !tracked.dynamic
                        && !self.tlas_gen.is_empty()
                        && self.made.get(index) == Some(tracked.key)
                    {
                        self.tlas_gen_is(index, check_gen);
                    }
                    let mut slots = self.rtas_slots.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(cur) = slots.get_mut(&index)
                        && cur.key == tracked.key
                        && cur.console_va == tracked.console_va
                        && cur.dynamic == tracked.dynamic
                    {
                        cur.cur_tlas_gen = check_gen;
                        cur.cur_gpu_va = gpu_va;
                    }
                }
                None => {
                    let was_made = tracked.cur_gpu_va != 0
                        || (!tracked.dynamic && self.made.get(index) == Some(tracked.key));
                    if was_made {
                        null_rtas_view_for(hw_rt, self.at_inner(index, true));
                        self.copy_to_inner(index, 0, true);
                        if !tracked.dynamic {
                            self.quick_is(index, 0);
                            self.tlas_gen_is(index, 0);
                            self.made.set(index, 0);
                        }
                        self.keep(index, None);
                    }
                    let mut slots = self.rtas_slots.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(cur) = slots.get_mut(&index)
                        && cur.key == tracked.key
                        && cur.console_va == tracked.console_va
                        && cur.dynamic == tracked.dynamic
                    {
                        cur.cur_tlas_gen = check_gen;
                        cur.cur_gpu_va = 0;
                    }
                }
            }
        }
    }

    /// What slot `index` views.
    fn kept_in(&self, index: u32) -> Option<ID3D12Resource> {
        self.kept.get(index as usize)?.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view of `len` bytes
    /// of `buffer` from byte `offset` (a multiple of 16): a root SRV with a
    /// size, whose reads past it return zeros instead of reaching whatever
    /// the host placed after the buffer.
    pub(crate) fn raw_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let Some(range) = raw_view_range(buffer, offset, len, &RAW_SRV_CUTS) else {
            self.null_raw_at(index);
            return;
        };
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: range.first,
                    NumElements: range.elements,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device
                .CreateShaderResourceView(buffer, Some(&desc), self.at(index))
        };
        self.put(index);
        // (Bound by its handle, not read by index.)
        self.clear_twin(index);
        self.write_stride(index, 1);
        self.write_address(index, 0);
        self.keep_ref(index, Some(buffer));
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view that reads
    /// zeros.
    pub(crate) fn null_raw_at(&self, index: u32) {
        null_buffer_view(self.at(index));
        self.put(index);
        self.clear_twin(index);
        self.write_stride(index, 0);
        self.write_address(index, 0);
        self.keep(index, None);
        self.untrack_rtas(index);
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// `len` bytes of `buffer` from byte `offset` (a multiple of 16): a
    /// root UAV with a size, whose accesses past it do nothing instead of
    /// reaching whatever the host placed after the buffer.
    pub(crate) fn raw_uav_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let Some(range) = raw_view_range(buffer, offset, len, &RAW_UAV_CUTS) else {
            self.null_raw_uav_at(index);
            return;
        };
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: range.first,
                    NumElements: range.elements,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device.CreateUnorderedAccessView(
                buffer,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.at(index),
            )
        };
        self.put(index);
        self.clear_twin(index);
        self.write_stride(index, 1);
        self.write_address(index, 0);
        self.keep_ref(index, Some(buffer));
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// nothing: reads give zeros, writes are dropped.
    pub(crate) fn null_raw_uav_at(&self, index: u32) {
        let Some(host) = host() else { return };
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: 1,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        // SAFETY: a slot of our heap; a null resource is allowed with a desc.
        unsafe {
            host.device.CreateUnorderedAccessView(
                None::<&ID3D12Resource>,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.at(index),
            )
        };
        self.put(index);
        self.clear_twin(index);
        self.write_stride(index, 0);
        self.write_address(index, 0);
        self.keep(index, None);
        self.untrack_rtas(index);
    }

    /// The shader-visible handle of slot `index`.
    pub(crate) fn gpu_handle(&self, index: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        // SAFETY: a live shader-visible heap.
        let start = unsafe { self.heap.GetGPUDescriptorHandleForHeapStart().ptr };
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: start + u64::from(index) * u64::from(self.step),
        }
    }

    /// Makes slot `index` (a dynamic one) a constant buffer view of host
    /// memory, `size` bytes at `gpu` of `buffer`, which the slot holds.
    ///
    /// The list holds it too, until it is reset; the slot shows it until it
    /// is made again, and a shader that picks the slot by an index it
    /// computes from wrong data reads it through there. The list's scratch
    /// chunks go back to the pool and are freed past its limit: session n02
    /// lost the device to a page fault in the memory of three freed ones.
    /// `VICTORY_SLOT_HOLDS=0`: only the list holds it, as before.
    pub(crate) fn constant_at(&self, index: u32, buffer: &ID3D12Resource, gpu: u64, size: u32) {
        crate::host::settle();
        // SAFETY: `buffer` is a live resource provided by the caller.
        let base_gpu = unsafe { buffer.GetGPUVirtualAddress() };
        self.constant_at_settled(index, buffer, base_gpu, gpu, size);
    }

    /// Direct CBV path for dynamic tables (`View::Constant`): creates the CBV (and raw
    /// twin when sized > 0) in CPU staging and queues coalesced copies via `copies`,
    /// preserving `kept` / `RETIRED`, raw twins, and stride/address metadata.
    pub(crate) fn commit_direct_cbv(
        &self,
        index: u32,
        buffer: ID3D12Resource,
        base_gpu: u64,
        gpu: u64,
        size: u32,
        copies: &mut PendingCopies,
    ) {
        self.commit_direct_cbv_inner(index, std::borrow::Cow::Owned(buffer), base_gpu, gpu, size, copies);
    }

    /// Like [`HostHeap::constant_at`], assuming the caller has already settled pending
    /// residency work once for the batch and resolved `base_gpu`.
    pub(crate) fn constant_at_settled(
        &self,
        index: u32,
        buffer: &ID3D12Resource,
        base_gpu: u64,
        gpu: u64,
        size: u32,
    ) {
        let mut copies = PendingCopies::new();
        self.commit_direct_cbv_inner(index, std::borrow::Cow::Borrowed(buffer), base_gpu, gpu, size, &mut copies);
        copies.flush();
    }

    fn commit_direct_cbv_inner(
        &self,
        index: u32,
        buffer: std::borrow::Cow<'_, ID3D12Resource>,
        base_gpu: u64,
        gpu: u64,
        size: u32,
        copies: &mut PendingCopies,
    ) {
        static HOLDS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let holds = *HOLDS.get_or_init(|| std::env::var_os("VICTORY_SLOT_HOLDS").is_none_or(|v| v != "0"));
        let Some(host) = host() else { return };
        copies.bind_heap(self.id(), self.step as usize);
        let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: gpu,
            SizeInBytes: constant_bytes(size),
        };
        let has_twin_slot = index < self.twins.len() as u32;
        let want_twin = has_twin_slot && desc.SizeInBytes > 0;
        let clear_existing_twin = !want_twin
            && has_twin_slot
            && self.twins[index as usize].load(std::sync::atomic::Ordering::Relaxed);
        let (stage_primary, stage_twin) = copies.alloc_stage_pair(want_twin || clear_existing_twin);
        let at_handle = stage_primary.unwrap_or_else(|| self.cpu_inner(index, true));
        // SAFETY: a slot of our staging or host heap; the memory is the caller's.
        unsafe {
            host.device
                .CreateConstantBufferView(Some(&desc), at_handle)
        };
        self.note_written(index);
        if let Some(src) = stage_primary {
            copies.push_staged(index, self.cpu_inner(index, true), src);
        }
        // A program that reads it as raw bytes reads its twin.
        if want_twin {
            let twin_handle = stage_twin.unwrap_or_else(|| self.cpu_inner(self.raw + index, true));
            let first = (gpu - base_gpu) / 4;
            let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: first,
                        NumElements: desc.SizeInBytes / 4,
                        StructureByteStride: 0,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    },
                },
            };
            // SAFETY: as above, and a slot of our heaps.
            unsafe { host.device.CreateShaderResourceView(buffer.as_ref(), Some(&raw), twin_handle) };
            self.note_written(self.raw + index);
            if let Some(twin_src) = stage_twin {
                copies.push_staged(self.raw + index, self.cpu_inner(self.raw + index, true), twin_src);
            }
            self.twins[index as usize].store(true, std::sync::atomic::Ordering::Relaxed);
        } else {
            self.clear_twin_staged(index, true, stage_twin, copies);
        }
        self.write_stride(index, 0);
        self.write_address(index, 0);
        self.untrack_rtas(index);
        // After the descriptor: what it showed is let go when nothing shows
        // it any more.
        if holds {
            use windows::core::Interface;
            let raw = Interface::as_raw(buffer.as_ref()) as usize;
            self.keep_inner(index, raw, PinOp::Clear, move || Some(buffer.into_owned()));
        } else {
            self.keep_inner(index, 0, PinOp::Clear, || None);
        }
    }

    /// Coalesced CBV writer for [`crate::descriptor::constant_slots`]: stages
    /// up to 64 distinct slots in thread-local CPU-only descriptors and copies
    /// them into the heap with a single `CopyDescriptors` / `CopyDescriptorsSimple`.
    pub(crate) fn constant_slots_batch(
        &self,
        host: &crate::host::Host,
        stage_batch: Option<(D3D12_CPU_DESCRIPTOR_HANDLE, usize, usize)>,
        slots: &[(u32, u64, u32)],
        buffer: &ID3D12Resource,
        base_gpu: u64,
    ) {
        if self.sampler || !self.twins.is_empty() || stage_batch.is_none() || slots.len() < 2 {
            for &(index, gpu, size) in slots {
                self.constant_at_settled(index, buffer, base_gpu, gpu, size);
            }
            return;
        }
        let Some((stage_base, stage_step, batch_cap)) = stage_batch else {
            return;
        };
        static HOLDS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let holds = *HOLDS.get_or_init(|| std::env::var_os("VICTORY_SLOT_HOLDS").is_none_or(|v| v != "0"));
        let cap = batch_cap.min(64);
        let mut start_indices = [0u32; 64];
        let mut dst_starts = [D3D12_CPU_DESCRIPTOR_HANDLE::default(); 64];
        let mut dst_sizes = [0u32; 64];
        let mut offset = 0usize;
        while offset < slots.len() {
            let take = cbv_chunk_len(&slots[offset..], cap);
            let chunk = &slots[offset..offset + take];
            offset += take;
            if chunk.len() < 2 {
                let (index, gpu, size) = chunk[0];
                self.constant_at_settled(index, buffer, base_gpu, gpu, size);
                continue;
            }
            for (k, &(_, gpu, size)) in chunk.iter().enumerate() {
                let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                    BufferLocation: gpu,
                    SizeInBytes: constant_bytes(size),
                };
                let dst = D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: stage_base.ptr + k * stage_step,
                };
                // SAFETY: `dst` belongs to this thread's disjoint CPU-only staging slice.
                unsafe { host.device.CreateConstantBufferView(Some(&desc), dst) };
            }
            let ranges = coalesce_cbv_ranges(chunk, &mut start_indices, &mut dst_sizes);
            for (r, &idx) in start_indices[..ranges].iter().enumerate() {
                dst_starts[r] = self.cpu_inner(idx, true);
            }
            let total = chunk.len() as u32;
            // SAFETY: destination slot indices in `chunk` are unique and `stage_base` holds `total` valid CBVs.
            unsafe {
                if ranges == 1 {
                    host.device.CopyDescriptorsSimple(
                        total,
                        dst_starts[0],
                        stage_base,
                        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    );
                } else {
                    host.device.CopyDescriptors(
                        ranges as u32,
                        dst_starts.as_ptr(),
                        Some(dst_sizes.as_ptr()),
                        1,
                        &stage_base,
                        Some(&total),
                        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    );
                }
            }
            for &(index, _, _) in chunk {
                #[cfg(feature = "diagnostics")]
                if let Some(written) = self.written.get(index as usize) {
                    written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
                }
                self.write_stride(index, 0);
                self.write_address(index, 0);
                self.keep_ref(index, holds.then_some(buffer));
            }
        }
    }

    /// Where a descriptor for slot `index` is made, then [`HostHeap::put`]:
    /// a slot of this thread's in a heap the card does not see
    /// ([`staged`]), or the slot itself.
    fn at(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        self.at_inner(index, false)
    }

    fn at_inner(&self, index: u32, settled: bool) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        staged(self.sampler, 0).unwrap_or_else(|| self.cpu_inner(index, settled))
    }

    /// The descriptor this thread made last ([`HostHeap::at`]) goes to slot
    /// `index`.
    fn put(&self, index: u32) {
        self.copy_to_inner(index, 0, false);
    }

    /// The raw twin this thread made last goes to that of slot `index`.
    #[allow(dead_code)]
    fn put_twin(&self, index: u32) {
        if self.twin(index).is_some() {
            self.copy_to_inner(self.raw + index, 1, false);
        }
    }

    fn copy_to_inner(&self, to: u32, which: u32, settled: bool) {
        #[cfg(feature = "diagnostics")]
        if let Some(written) = self.written.get(to as usize) {
            written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
        }
        let (Some(from), Some(host)) = (staged(self.sampler, which), host()) else {
            return; // made in place
        };
        let kind = if self.sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        // SAFETY: a slot of our heap, and one of this thread's heap slots.
        unsafe { host.device.CopyDescriptorsSimple(1, self.cpu_inner(to, settled), from, kind) };
    }

    fn cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        self.cpu_inner(index, false)
    }

    fn cpu_inner(&self, index: u32, settled: bool) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        // Lists already sent read the slot as it is: new memory a view
        // could show is waited for first (`VICTORY_RESIDENT_LATER`).
        if !settled {
            crate::host::settle();
        }
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + index as usize * self.step as usize,
        }
    }

    /// The records last seen of the title's heap, `step` bytes each, held for
    /// threads that compare what they read of its changed pages beside one
    /// another ([`Copied::changes`]; `super::sync_heaps`: the title copies
    /// records into its heap as bytes).
    ///
    /// The page says only that something on it was written, and `mirror`
    /// by itself would take every buffer or placed-texture record on it for
    /// newly written each time (it leaves such a slot unmade until a draw
    /// or a pass uses it): the texture queue's entry for the slot would
    /// start again, and the buffer pass would look at 2,048 slots for one
    /// that changed.
    pub(crate) fn copied_begin(&self, step: usize) -> Copied<'_> {
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        if copied.is_empty() {
            // Nothing there: a slot never looked at that holds nothing is
            // as it was.
            copied.resize(self.count as usize * step, 0);
        }
        let (at, len) = (copied.as_mut_ptr(), copied.len());
        Copied { at, len, step, _held: copied }
    }

    /// Whether new records of draws' tables are left to the draws
    /// (`VICTORY_HEAP_SYNC=all`: every new record is mirrored at once, as
    /// it first was).
    ///
    /// The title builds each draw's tables in its heap by copying records
    /// there as bytes: 60,000 to 210,000 a frame in its world (session
    /// play-1125-0127), 0.9 microseconds each on the submitting thread and
    /// 1.4 more in the buffer pass they were all handed to, 120 to 600 ms
    /// of every frame, and the draws make what they read of them anyway.
    pub(crate) fn copied_waits(&self) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC").is_none_or(|v| v != "all"))
    }

    /// Whether a draw read title slot `index` through a table within the
    /// last few frames before `frame` ([`HostHeap::tabled`]): what it holds
    /// is such a draw's to make.
    pub(crate) fn copied_tabled(&self, index: u32, frame: u64) -> bool {
        if !self.copied_waits() {
            return false;
        }
        let stamp = self.tabled_stamp(index) & !TABLED_READ;
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        stamp != 0 && now.wrapping_sub(stamp) & !TABLED_READ <= COPIED_FRAMES
    }

    /// New records the title copied into slots `slots` in `frame` wait for
    /// the draw that may read them through a table.
    pub(crate) fn copied_wait(&self, frame: u64, slots: Vec<u32>) {
        self.waiting.lock().unwrap_or_else(|e| e.into_inner()).push_back((frame, slots));
    }

    /// The slots that have waited long enough at `frame`
    /// ([`HostHeap::copied_wait`]), each once.
    pub(crate) fn copied_before(&self, frame: u64) -> Vec<u32> {
        let mut waiting = self.waiting.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        while waiting.front().is_some_and(|(written, _)| written + COPIED_GRACE <= frame) {
            out.extend(waiting.pop_front().into_iter().flat_map(|(_, slots)| slots));
        }
        drop(waiting);
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Zero-clone table helper: mirrors slot `index` from `handle` (for draw) and
    /// inspects `&View` through `f`, consulting the thread-local `MirrorCache` when
    /// `quick_key(index)` matches and `!tlas_gen_stale(index)`.
    pub(crate) fn mirror_for_table_with<R>(
        &self,
        index: u32,
        handle: u64,
        f: impl FnOnce(&View) -> R,
    ) -> Option<R> {
        let mut f = Some(f);
        if index < self.count {
            if handle == 0 {
                return None;
            }
            // SAFETY: the handle is a descriptor slot in title memory.
            let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
            let key = u64::from(generation) << 32 | u64::from(i);
            if tag == VIEW_TAG
                && key != 0
                && quick_mirror()
                && self.quick_key(index) == key
                && !self.tlas_gen_stale(index)
            {
                if (generation >> super::KIND_SHIFT) == super::CONSTANT {
                    let view = super::constant_of(i, generation);
                    return Some((f.take()?)(&view));
                }
                if let Some(out) = mirror_cache_with_key(key, &mut f) {
                    return Some(out);
                }
            }
            if let Some(view) = self.mirror(index, handle, true) {
                if tag == VIEW_TAG
                    && key != 0
                    && (generation >> super::KIND_SHIFT) != super::CONSTANT
                    && self.quick_key(index) == key
                    && !self.tlas_gen_stale(index)
                {
                    mirror_cache_insert(key, &view);
                }
                return Some((f.take()?)(&view));
            }
            return None;
        }
        self.mirror(index, handle, true).map(|view| (f.take().unwrap())(&view))
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// if it changed since, and returns the view recorded there. Buffer
    /// views are made only for draws (`for_draw`), which also copy their
    /// data: a host copy of a buffer is made on first use.
    pub(crate) fn mirror(&self, index: u32, handle: u64, for_draw: bool) -> Option<View> {
        if index >= self.count {
            // Diagnostic (NVIDIA heap cap): the highest title slot past the
            // host heap seen so far.
            static HIGHEST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if HIGHEST.fetch_max(index, std::sync::atomic::Ordering::Relaxed) < index {
                tracing::warn!(
                    index,
                    count = self.count,
                    for_draw,
                    "title slot past the host heap"
                );
            }
            return None;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        // Generations start at 1, so a made slot's key is never 0.
        let key = u64::from(generation) << 32 | u64::from(i);
        // Made from this record, and nothing has changed it: most of the
        // asks, from five recording threads, behind one lock while another
        // held it to make a descriptor (15 % of a recording thread's time in
        // the opening, profile cpu-1).
        if tag == VIEW_TAG
            && quick_mirror()
            && self.quick.get(index as usize).is_some_and(|k| k.load(std::sync::atomic::Ordering::Acquire) == key)
            && !self.tlas_gen_stale(index)
            && let Some(view) = view_at(i, generation)
        {
            return Some(view);
        }
        let held = self.made.lock(index);
        let shown = self.made.get(index).unwrap_or(0);
        let view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
        let Some(view) = view else {
            // Not a view of ours (never written, or of a resource the
            // title released): nothing to read.
            if shown != 0 {
                self.quick_is(index, 0);
                self.tlas_gen_is(index, 0);
                self.made.set(index, 0);
                self.make_null(index);
                let _ = self.note_buffer(index, None, false);
            } else if for_draw {
                // Left for later and stale since: out of the sets and the stride table.
                let _ = self.note_buffer(index, None, false);
            }
            self.untrack_rtas(index);
            return None;
        };
        let is_rtas = is_rtas_srv(&view);
        if !is_rtas {
            self.untrack_rtas(index);
        }
        let tlas_stale = shown == key && is_rtas && self.tlas_gen_stale(index);
        if shown != key || tlas_stale {
            // Views of other textures in the memory this one describes
            // are stale: their host slots read nothing from here on, and
            // let go of the host copies they held.
            // (When this slot's lock is let go: a lock at a time.)
            let stale = if shown != key {
                self.note_buffer(index, Some(&view), for_draw)
            } else {
                Vec::new()
            };
            // A view of a texture object that has no host copy yet waits
            // for it, as buffer views wait for a draw: the slot is made
            // when the texture is first used (`super::make_waiting`), or
            // here when a draw reads the slot through a table.
            let waiting = if for_draw { None } else { view.waiting_texture() };
            if let Some(texture) = waiting {
                super::wait_for(texture, handle);
            }
            let later = !for_draw && (view.is_buffer() || waiting.is_some());
            // Another view of the placed texture the slot shows already (a
            // title that streams a texture in writes its view again with
            // more mips each time some arrive): the slot goes on showing
            // the old view until a draw or the texture pass makes the new
            // one and uploads what it shows. Made null here, the texture
            // read as nothing for as long as it waited in the queue, every
            // time it got sharper.
            if later
                && keep_views()
                && let Some(old) = view_at(shown as u32, (shown >> 32) as u32)
            {
                let kin = kin(&old, &view);
                if kin == Kin::Same {
                    KEPT_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    drop(held);
                    self.unmake_stale(index, stale);
                    return Some(view);
                }
                // And of another texture that can stand for it
                // ([`keep_shown`]): black, then grey for a frame or two is
                // what popped.
                if is_texture_view(&old) {
                    let kept = kin.kept(keep_shown());
                    rewritten(kin, kept);
                    if kept {
                        drop(held);
                        self.unmake_stale(index, stale);
                        return Some(view);
                    }
                }
            }
            if !later
                && !self.sampler
                && !crate::texture::BAKING.get()
                && show_uploaded()
                && let Some(copy) = not_uploaded(&view)
                && UPLOAD_WAITS
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .as_ref()
                    .is_none_or(|w| {
                        w.len() < UPLOAD_WAITS_MOST || w.contains_key(&(std::sync::Arc::as_ptr(&copy) as usize))
                    })
            {
                let own = (std::ptr::from_ref(self) as usize, index, key);
                if !NEW_PENDING.lock().unwrap_or_else(|e| e.into_inner()).insert(own) {
                    drop(held);
                    self.unmake_stale(index, stale);
                    return Some(view);
                }
                let old = view_at(shown as u32, (shown >> 32) as u32);
                let kept = old.is_some_and(|old| match kin(&old, &view) {
                    Kin::Same => true,
                    kin => kin.kept(keep_shown()),
                });
                if shown == 0 || !kept {
                    #[cfg(feature = "diagnostics")]
                    note_before(index, shown, "neutral, not uploaded yet");
                    self.quick_is(index, 0);
                    self.tlas_gen_is(index, 0);
                    self.made.set(index, 0);
                    let kept = neutral_for(&view, self.at(index));
                    self.put(index);
                    self.clear_twin(index);
                    self.keep(index, kept);
                }
                let slot = (std::ptr::from_ref(self) as usize, index, handle, key);
                UPLOAD_WAITS
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get_or_insert_with(Default::default)
                    .entry(std::sync::Arc::as_ptr(&copy) as usize)
                    .or_insert_with(|| (copy, Vec::new(), 0))
                    .1
                    .push(slot);
                UPLOAD_HELD[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                drop(held);
                self.unmake_stale(index, stale);
                return Some(view);
            }
            if !later
                && !self.sampler
                && !crate::texture::BAKING.get()
                && safe_show()
                && is_texture_view(&view)
                && view_unlanded(&view, true).is_some()
            {
                let old = view_at(shown as u32, (shown >> 32) as u32);
                let kept = old.is_some_and(|old| match kin(&old, &view) {
                    Kin::Same => true,
                    kin => kin.kept(keep_shown()),
                });
                if shown == 0 || !kept {
                    #[cfg(feature = "diagnostics")]
                    note_before(index, shown, "neutral, unlanded texture");
                    self.quick_is(index, 0);
                    self.tlas_gen_is(index, 0);
                    self.made.set(index, 0);
                    let kept = neutral_for(&view, self.at(index));
                    self.put(index);
                    self.clear_twin(index);
                    self.keep(index, kept);
                }
                let held_count = SAFE_SHOW_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if held_count == 1 || held_count.is_multiple_of(5000) {
                    tracing::info!(
                        held = held_count,
                        deferred = SAFE_SHOW_STATS[1].load(std::sync::atomic::Ordering::Relaxed),
                        given_up = SAFE_SHOW_STATS[2].load(std::sync::atomic::Ordering::Relaxed),
                        "texture slots held back until first GPU upload lands (VICTORY_TEXTURE_SAFE_SHOW=0 disables)"
                    );
                }
                drop(held);
                self.unmake_stale(index, stale);
                return Some(view);
            }
            // A texture made while lists sent before it may still run: those
            // read this slot by index, and must not find it ([`show_new_later`]).
            // The slot shows what it showed (or the neutral texture), and the
            // new view when they have all run.
            if !later
                && !self.sampler
                && show_new_later()
                && is_texture_view(&view)
                && let Some(after) = begun_before(&view)
            {
                // Asked again (each draw that reads the slot, each pass)
                // while it waits: nothing more to do.
                let own = (std::ptr::from_ref(self) as usize, index, key);
                if !NEW_PENDING.lock().unwrap_or_else(|e| e.into_inner()).insert(own) {
                    drop(held);
                    self.unmake_stale(index, stale);
                    return Some(view);
                }
                let old = view_at(shown as u32, (shown >> 32) as u32);
                let kept = old.is_some_and(|old| match kin(&old, &view) {
                    Kin::Same => true,
                    kin => kin.kept(keep_shown()),
                });
                if shown == 0 || !kept {
                    #[cfg(feature = "diagnostics")]
                    note_before(index, shown, "neutral, new texture");
                    self.quick_is(index, 0);
                    self.tlas_gen_is(index, 0);
                    self.made.set(index, 0);
                    let kept = neutral_for(&view, self.at(index));
                    self.put(index);
                    self.clear_twin(index);
                    self.keep(index, kept);
                }
                let late = Some(crate::frame::current());
                let flip = Flip { after, heap: std::ptr::from_ref(self) as usize, index, handle, key, late };
                FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(flip);
                NEW_LATER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                drop(held);
                self.unmake_stale(index, stale);
                return Some(view);
            }
            #[cfg(feature = "diagnostics")]
            if !self.sampler && is_texture_view(&view) {
                note_before(index, shown, if later { "null, waits" } else { "at once" });
            }
            self.quick_is(index, 0);
            self.tlas_gen_is(index, 0);
            self.made.set(index, 0);
            let cur_tlas_gen =
                (!self.tlas_gen.is_empty() && !later && is_rtas).then(crate::hwrt::tlas_generation);
            let kept = if later {
                None
            } else {
                make_twinned(&view, self.at(index), self.twin(index))
            };
            let stand = if kept.is_none() && !self.sampler {
                if waits_gray(&view) {
                    neutral_for(&view, self.at(index))
                } else {
                    null_for(&view, self.at(index));
                    None
                }
            } else {
                None
            };
            if kept.is_some() || !self.sampler {
                self.put(index);
            }
            let pin = should_pin_descriptor(
                later,
                is_rtas,
                crate::hwrt::active(),
                kept.is_some(),
            );
            let has_kept = kept.is_some();
            let rtas_gpu_va = kept
                .as_ref()
                .and_then(|o| o.as_ref())
                .map_or(0, |kv| kv.rtas_gpu_va);
            self.made.set(index, if pin { key } else { 0 });
            self.twin_made(index, has_kept && twinned(&view));
            self.keep_view(index, kept.flatten().or_else(|| stand.map(KeptView::from)));
            if pin {
                if let Some(tlas_gen) = cur_tlas_gen {
                    self.tlas_gen_is(index, tlas_gen);
                }
                self.quick_is(index, key);
            }
            if is_rtas
                && !self.sampler
                && crate::hwrt::active()
                && let Some(console_va) = rtas_console_va(&view)
            {
                self.track_rtas(
                    index,
                    key,
                    console_va,
                    if has_kept { cur_tlas_gen.unwrap_or(0) } else { 0 },
                    rtas_gpu_va,
                    false,
                );
            } else {
                self.untrack_rtas(index);
            }
            drop(held);
            self.unmake_stale(index, stale);
        }
        Some(view)
    }

    /// Whether slot `index` was made from no record: what [`HostHeap::mirror`]
    /// would find before it did nothing for one that holds no view.
    pub(crate) fn shows_none(&self, index: u32) -> bool {
        self.made.get(index).unwrap_or(0) == 0
    }

    /// Whether slot `index` is backed by the record key stored in `quick`.
    pub(crate) fn quick_key(&self, index: u32) -> u64 {
        self.quick
            .get(index as usize)
            .map_or(0, |k| k.load(std::sync::atomic::Ordering::Acquire))
    }

    /// Slot `index` is made from record `key` and stays so (0: not). Under
    /// the lock of `made`.
    fn quick_is(&self, index: u32, key: u64) {
        if let Some(quick) = self.quick.get(index as usize) {
            quick.store(key, std::sync::atomic::Ordering::Release);
        }
    }

    fn tlas_gen_is(&self, index: u32, generation: u64) {
        if let Some(slot) = self.tlas_gen.get(index as usize) {
            slot.store(generation, std::sync::atomic::Ordering::Release);
        }
    }

    fn tlas_gen_stale(&self, index: u32) -> bool {
        self.tlas_gen.get(index as usize).is_some_and(|slot| {
            let recorded = slot.load(std::sync::atomic::Ordering::Acquire);
            recorded != 0 && recorded != crate::hwrt::tlas_generation()
        })
    }

    /// Whether slot `index` is backed by a made host descriptor (tests).
    #[cfg(test)]
    pub(crate) fn made(&self, index: u32) -> bool {
        self.made.get(index).is_some_and(|key| key != 0)
    }

    /// Whether host slot `index` shows `buffer`; `None` if it shows no
    /// resource (diagnostics: a buffer view's slot must show the host copy
    /// that is brought up to date for it).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn shows(&self, index: u32, buffer: &ID3D12Resource) -> Option<bool> {
        let shown = self.kept_in(index)?;
        Some(windows::core::Interface::as_raw(&shown) == windows::core::Interface::as_raw(buffer))
    }

    /// What the queue of textures picked by index knows of title slot
    /// `index` at `frame`, in a few words (diagnostics).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn texture_slot_state(&self, index: u32, frame: u64) -> String {
        let textures = self.queue(super::queue_site::OTHER);
        match textures.slots.get(&index) {
            None => "not queued".into(),
            Some(w) => format!(
                "queued due={} written@{} looks={} part_mapped={} recheck={}",
                if w.due <= frame { "now".to_string() } else { format!("@{}", w.due) },
                w.written,
                w.looks,
                w.mapped,
                w.checked.2 != 0
            ),
        }
    }

    /// The view host slot `index` was made from, in a few words, with the
    /// title and host addresses of a buffer view (diagnostics). "null" for
    /// a slot never made or left null.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn describe_slot(&self, index: u32) -> Option<String> {
        let key = self.made.get(index)?;
        if key == 0 {
            return Some("null".into());
        }
        let view = view_at(key as u32, (key >> 32) as u32)?;
        let mut text: String = format!("{view:?}").chars().take(120).collect();
        if let Some((address, len)) = buffer_range(&view) {
            let host = crate::shadow::find(address, len.max(1)).map(|s| s.gpu(address));
            text.push_str(&format!(" title {address:#x}+{len:#x} host {host:#x?}"));
        }
        Some(text)
    }
}

/// Slots of this thread's own in heaps the card does not see, two of views
/// and two of samplers (`which` 0 or 1): descriptors are made there and
/// copied whole into the heaps it does see. Made in place they are seen half
/// written: an RX 7900 XTX saw a texture of no size in 4 % of its reads of
/// slots whose views a thread made over and over (the driver clears the
/// descriptor and fills it step by step), and none in 8,500 million with the
/// same descriptors copied, three times as fast
/// (`indirect::tests::descriptors_written_under_readers`). Title threads and
/// our passes rewrite slots while submissions run whose shaders pick them;
/// three device losses of 2026-11-25 (play-1125-0203, n02, n03) were reads of
/// memory no view names. `VICTORY_VIEW_COPY=0`: made in place, as before.
fn staged(sampler: bool, which: u32) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    /// Threads at a time that have slots; more make views in place.
    const THREADS: u32 = 4096;
    struct Stage {
        starts: [usize; 2],
        steps: [usize; 2],
        _heaps: [ID3D12DescriptorHeap; 2],
    }
    // SAFETY: descriptor heaps are free-threaded; each thread has slots of
    // its own.
    unsafe impl Send for Stage {}
    // SAFETY: as above.
    unsafe impl Sync for Stage {}
    static STAGE: std::sync::OnceLock<Option<Stage>> = std::sync::OnceLock::new();
    /// Places given back, and how many were ever given out.
    static PLACES: Mutex<(Vec<u32>, u32)> = Mutex::new((Vec::new(), 0));
    struct Place(Option<u32>);
    impl Drop for Place {
        fn drop(&mut self) {
            if let Some(place) = self.0 {
                PLACES.lock().unwrap_or_else(|e| e.into_inner()).0.push(place);
            }
        }
    }
    thread_local! {
        static PLACE: Place = {
            let mut places = PLACES.lock().unwrap_or_else(|e| e.into_inner());
            Place(places.0.pop().or_else(|| {
                (places.1 < THREADS).then(|| {
                    places.1 += 1;
                    places.1 - 1
                })
            }))
        };
    }
    let stage = STAGE
        .get_or_init(|| {
            if std::env::var_os("VICTORY_VIEW_COPY").is_some_and(|v| v == "0") {
                return None;
            }
            let host = host()?;
            let make = |kind: D3D12_DESCRIPTOR_HEAP_TYPE| -> Option<ID3D12DescriptorHeap> {
                // SAFETY: plain heap creation.
                unsafe {
                    host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: 2 * THREADS,
                        ..Default::default()
                    })
                }
                .inspect_err(|e| tracing::warn!(error = %e, "no heap to make views in: they are made in place"))
                .ok()
            };
            let kinds = [D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER];
            let heaps = [make(kinds[0])?, make(kinds[1])?];
            // SAFETY: live heaps, plain queries.
            let (starts, steps) = unsafe {
                (
                    [0, 1].map(|i: usize| heaps[i].GetCPUDescriptorHandleForHeapStart().ptr),
                    kinds.map(|kind| host.device.GetDescriptorHandleIncrementSize(kind) as usize),
                )
            };
            Some(Stage { starts, steps, _heaps: heaps })
        })
        .as_ref()?;
    // (A thread that is ending has none any more.)
    let place = PLACE.try_with(|p| p.0).ok().flatten()?;
    let kind = usize::from(sampler);
    Some(D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: stage.starts[kind] + (2 * place + which) as usize * stage.steps[kind],
    })
}

/// Thread-local 64-slot CPU-only CBV staging slice for coalesced
/// `CopyDescriptors` batches in [`HostHeap::constant_slots_batch`].
pub(crate) fn staged_cbv_batch() -> Option<(D3D12_CPU_DESCRIPTOR_HANDLE, usize, usize)> {
    const THREADS: u32 = 128;
    const CBV_BATCH: usize = 64;
    struct BatchStage {
        start: usize,
        step: usize,
        _heap: ID3D12DescriptorHeap,
    }
    // SAFETY: CPU-only descriptor heap; every live thread receives a disjoint slice.
    unsafe impl Send for BatchStage {}
    // SAFETY: as above.
    unsafe impl Sync for BatchStage {}
    static STAGE: std::sync::OnceLock<Option<BatchStage>> = std::sync::OnceLock::new();
    static PLACES: Mutex<(Vec<u32>, u32)> = Mutex::new((Vec::new(), 0));
    struct Place(Option<u32>);
    impl Drop for Place {
        fn drop(&mut self) {
            if let Some(place) = self.0 {
                PLACES.lock().unwrap_or_else(|e| e.into_inner()).0.push(place);
            }
        }
    }
    thread_local! {
        static PLACE: Place = {
            let mut places = PLACES.lock().unwrap_or_else(|e| e.into_inner());
            Place(places.0.pop().or_else(|| {
                (places.1 < THREADS).then(|| {
                    places.1 += 1;
                    places.1 - 1
                })
            }))
        };
    }
    let stage = STAGE
        .get_or_init(|| {
            if std::env::var_os("VICTORY_VIEW_COPY").is_some_and(|v| v == "0") {
                return None;
            }
            let host = host()?;
            // SAFETY: plain CPU-only descriptor heap allocation.
            let heap: ID3D12DescriptorHeap = unsafe {
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: THREADS * CBV_BATCH as u32,
                    ..Default::default()
                })
            }
            .ok()?;
            // SAFETY: live heap, plain handle and increment queries.
            let (start, step) = unsafe {
                (
                    heap.GetCPUDescriptorHandleForHeapStart().ptr,
                    host.device
                        .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize,
                )
            };
            Some(BatchStage {
                start,
                step,
                _heap: heap,
            })
        })
        .as_ref()?;
    let place = PLACE.try_with(|p| p.0).ok().flatten()? as usize;
    Some((
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: stage.start + place * CBV_BATCH * stage.step,
        },
        stage.step,
        CBV_BATCH,
    ))
}

fn cbv_chunk_len(slots: &[(u32, u64, u32)], cap: usize) -> usize {
    let limit = slots.len().min(cap);
    let mut n = 0usize;
    while n < limit {
        let idx = slots[n].0;
        if slots[..n].iter().any(|&(seen, _, _)| seen == idx) {
            break;
        }
        n += 1;
    }
    n
}

fn coalesce_cbv_ranges(slots: &[(u32, u64, u32)], starts: &mut [u32; 64], sizes: &mut [u32; 64]) -> usize {
    let mut ranges = 0usize;
    let mut prev = 0u32;
    for &(index, _, _) in slots {
        if ranges > 0 && prev.checked_add(1) == Some(index) {
            sizes[ranges - 1] += 1;
        } else {
            starts[ranges] = index;
            sizes[ranges] = 1;
            ranges += 1;
        }
        prev = index;
    }
    ranges
}

/// Logs `what` the first time it happens.
macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A view description from its words, with the format as the host has it.
fn srv_desc(words: &[u32; 10]) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>()
            .read_unaligned()
    }
}

fn uav_desc(words: &[u32; 10]) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_UNORDERED_ACCESS_VIEW_DESC>()
            .read_unaligned()
    }
}

/// A buffer view of title memory at `address` on its host copy: the first
/// element moves by the copy's offset.
/// Bytes per element of a buffer view.
fn element_size(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u64 {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    }
}

/// The title memory a buffer shader or unordered access view reads: its
/// address and length.
pub(crate) fn buffer_range(view: &View) -> Option<(u64, u64)> {
    let (base, words): (u64, &[u32; 10]) = match view {
        View::Shader(r, Some(desc)) => (
            crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64,
            desc,
        ),
        View::Placed(false, resource, desc) if resource[0] == 1 => (
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            desc[..10].try_into().ok()?,
        ),
        View::Unordered(r, _, Some(desc)) => {
            let base = crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64;
            return unordered_range(base, desc);
        }
        View::Placed(true, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            return unordered_range(base, desc[..10].try_into().ok()?);
        }
        _ => return None,
    };
    let desc = srv_desc(words);
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The address a shader finds in a descriptor of title memory: where a
/// buffer view starts, or the ray-tracing structure of a structure's view
/// (no resource: the view's description holds the address, and the shader
/// walks the structure from there itself).
pub(crate) fn view_address(view: &View) -> Option<u64> {
    const STRUCTURE: u32 = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
    match view {
        View::Shader(_, Some(desc)) if desc[1] == STRUCTURE => {
            Some(u64::from(desc[4]) | u64::from(desc[5]) << 32)
        }
        _ => buffer_range(view).map(|range| range.0),
    }
}

/// The title memory the host slot of buffer view `view` is made on
/// (address, bytes): the whole buffer the view is of, which is what
/// [`make`] finds the host copy by. [`buffer_range`] is the part of it the
/// view reads.
pub(crate) fn buffer_extent(view: &View) -> Option<(u64, u64)> {
    match view {
        View::Shader(r, Some(_)) | View::Unordered(r, _, Some(_)) => {
            let (data, len) = crate::resource::buffer_bytes(*r as crate::object::This)?;
            Some((data as u64, len))
        }
        View::Placed(_, resource, desc) if resource[0] == 1 => {
            let width = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            Some((
                u64::from(desc[10]) | u64::from(desc[11]) << 32,
                if width == 0 { placed_width(view) } else { width },
            ))
        }
        _ => None,
    }
}

/// Fallback byte width for a placed buffer whose resource description has
/// width 0, derived from the view's own element range (`VICTORY_PLACED_BY_VIEW`,
/// on by default; `0` disables). Prevents batch-cull UAV output buffers with
/// zero-width resource descriptions from becoming null and dropping culled
/// props/foliage. Ported from `ReTerryDavis/ReVIctory` (`cac3d3c`, GPL-3.0).
fn placed_width(view: &View) -> u64 {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static SEEN: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
    let View::Placed(unordered, resource, desc) = view else {
        return 0;
    };
    let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let width = buffer_range(view)
        .filter(|&(start, bytes)| bytes != 0 && start >= base)
        .map_or(0, |(start, bytes)| start - base + bytes);
    use std::sync::atomic::Ordering::Relaxed;
    let seen = SEEN[usize::from(width != 0)].fetch_add(1, Relaxed) + 1;
    let on = *ON.get_or_init(|| std::env::var_os("VICTORY_PLACED_BY_VIEW").is_none_or(|v| v != "0"));
    if seen.is_power_of_two() {
        tracing::info!(
            unordered,
            address = format_args!("{base:#x}"),
            width,
            on,
            without_elements = SEEN[0].load(Relaxed),
            with_elements = SEEN[1].load(Relaxed),
            "placed buffer views with zero resource width (VICTORY_PLACED_BY_VIEW): resource {resource:?}, view {:?}",
            &desc[..10]
        );
    }
    if on { width } else { 0 }
}

/// Whether a buffer view is brought up to date in the host copy its slot
/// shows ([`buffer_copy`]). On by default; `VICTORY_VIEW_EXTENT=0` looks the
/// copy up by the view's range alone, as before.
fn view_extent() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_EXTENT").is_none_or(|v| v != "0"))
}

/// The host copy buffer view `view` reads, and the title range (address,
/// bytes) it reads there; `None` for other views and empty ranges.
///
/// The copy is the one the view's slot shows: [`make`] finds it by the
/// whole buffer the view is of ([`buffer_extent`]). Looked up by the range
/// the view reads, as it was, the copy is another one wherever the two
/// lookups differ: for memory outside buffer objects, a view of a part of a
/// buffer that crosses a window line (the buffer's window is two cells, the
/// part's one), and for buffer objects, a part that also lies in a smaller
/// buffer object. The slot then showed a copy nothing brought up to date,
/// and what shaders wrote through it was looked for in the other copy.
pub(crate) fn buffer_copy(view: &View) -> Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> {
    let (address, len) = buffer_range(view)?;
    if len == 0 {
        return None;
    }
    if view_extent()
        && let Some((base, width)) = buffer_extent(view)
        // (The console is lax: a view may begin past its buffer's end.)
        && address >= base
        && address - base < width.max(1)
        && let Some(shadow) = crate::shadow::find(base, width)
    {
        return Some((view_home(shadow, address, len, view_elements(view)?), address, len));
    }
    let shadow = crate::shadow::find(address, len)?;
    Some((view_home(shadow, address, len, view_elements(view)?), address, len))
}

/// [`buffer_range`] of an unordered access view of memory at `base`.
fn unordered_range(base: u64, words: &[u32; 10]) -> Option<(u64, u64)> {
    let desc = uav_desc(words);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32)?.0
    };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The host resource a slot made by [`make`] views, if any.
type Kept = Option<KeptView>;

/// Host resource and optional opaque ownership pin (`Arc<HostAs>`) retained by
/// a descriptor slot so BLAS references stay alive until overwritten or unmade.
#[derive(Clone)]
struct KeptView {
    resource: ID3D12Resource,
    owner: Option<std::sync::Arc<dyn std::any::Any + Send + Sync>>,
    rtas_gpu_va: u64,
}

impl From<ID3D12Resource> for KeptView {
    fn from(resource: ID3D12Resource) -> Self {
        Self {
            resource,
            owner: None,
            rtas_gpu_va: 0,
        }
    }
}

enum PinOp {
    Clear,
    Set(Option<std::sync::Arc<dyn std::any::Any + Send + Sync>>),
}

#[derive(Clone, Copy)]
struct RtasTracked {
    key: u64,
    console_va: u64,
    cur_tlas_gen: u64,
    cur_gpu_va: u64,
    dynamic: bool,
}

fn rtas_console_va(view: &View) -> Option<u64> {
    match view {
        View::Shader(_, Some(d)) if is_rtas_desc(Some(*d)) => {
            Some(u64::from(d[4]) | (u64::from(d[5]) << 32))
        }
        _ => None,
    }
}

fn write_rtas_srv(device: &ID3D12Device, location: u64, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN,
        ViewDimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            RaytracingAccelerationStructure: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV {
                Location: location,
            },
        },
    };
    // SAFETY: `at` is a slot of our CBV/SRV/UAV heap; TLAS SRVs pass `None` resource.
    unsafe { device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&srv), at) };
}

/// A structured buffer view (`first`, `count` elements of `stride` bytes,
/// `offset` bytes into its host copy) as a raw view of the same bytes:
/// its first dword and its dwords. Translated shaders read untyped buffers
/// as raw bytes at `element * stride + offset` (the stride from the
/// used-resource entry, or from the table by heap slot for a buffer picked
/// by index), and a raw read through a structured view gives zeros on
/// NVIDIA (reported upstream with PR #193; structured reads through raw
/// views were right there). So the host's view is raw whenever it can be:
/// the bytes must start on 16 (the host's raw view alignment) and be whole
/// dwords. A view that cannot stays structured.
fn raw_window(offset: u64, first: u64, count: u32, stride: u32) -> Option<(u64, u32)> {
    if stride == 0 {
        return None;
    }
    let start = first.checked_mul(u64::from(stride))?.checked_add(offset)?;
    let bytes = u64::from(count) * u64::from(stride);
    (start % 16 == 0 && bytes % 4 == 0)
        .then(|| u32::try_from(bytes / 4).ok().map(|dwords| (start / 4, dwords)))
        .flatten()
}

/// Whether the host accepts a buffer view with these fields of a buffer of
/// `width` bytes. It removes the device for one it does not (view creation
/// returns nothing), and the console is laxer: the title's heap holds
/// views past their memory's end, of no elements, of typeless formats
/// without the raw flag, with strides the host has no structured buffers
/// for. Since every buffer view of the heap is made for shaders that pick
/// them by index, one such view ended the run (2026-11-24, run 10).
fn buffer_view_ok(format: DXGI_FORMAT, first: u64, count: u32, stride: u32, raw: bool, width: u64) -> bool {
    use crate::resource::family;
    let f = format.0 as u32;
    let element = if raw {
        // raw: R32 typeless, counted in dwords, starting on 16 bytes
        if format != DXGI_FORMAT_R32_TYPELESS || stride != 0 || !first.is_multiple_of(4) {
            return false;
        }
        4
    } else if stride > 0 {
        // structured: no format, a stride the host takes
        if format != DXGI_FORMAT_UNKNOWN || stride > 2048 || !stride.is_multiple_of(4) {
            return false;
        }
        u64::from(stride)
    } else {
        // typed: a format with a size that is not typeless
        let typeless = family(f) == f && family(f + 1) == f;
        match crate::resource::element(f) {
            Some((bytes, 1)) if f != 0 && !typeless && bytes > 0 => bytes,
            _ => return false,
        }
    };
    count > 0
        && first
            .checked_add(u64::from(count))
            .and_then(|end| end.checked_mul(element))
            .is_some_and(|end| end <= width)
}

/// Raw twins ([`raw_twins`]) made since the last frame line, and those of them that
/// do not begin on 16 bytes, as a raw view must ([`move_raw`]), and those of
/// these that could not be moved there (null).
pub(crate) static TWINS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Moves the raw view at `at`, a slot of our heaps the card does not see,
/// which shows `bytes` from `start` on (GPU address), `by` bytes on: for a
/// twin whose view begins between two multiples of 16, where the host makes
/// no raw view. An AMD descriptor of a raw buffer is its address (48 bits),
/// its bytes and flags; only one that says just that is changed, and only
/// where what the handle points at is the descriptor. False: not moved.
pub(crate) fn move_raw(at: D3D12_CPU_DESCRIPTOR_HANDLE, start: u64, bytes: u32, by: u32) -> bool {
    // (Off dwords too, as the typed view it stands for begins there: a view
    // of 16 bit values at an odd one.)
    if by >= bytes {
        return false;
    }
    let mut words = [0u8; 16];
    if !crate::host::read_into(at.ptr as *const u8, &mut words) {
        return false;
    }
    let word = |i: usize| u32::from_le_bytes([words[4 * i], words[4 * i + 1], words[4 * i + 2], words[4 * i + 3]]);
    let address = u64::from(word(0)) | u64::from(word(1)) << 32;
    if address != start || word(2) != bytes || start >> 48 != 0 {
        return false;
    }
    let moved = start + u64::from(by);
    // SAFETY: this thread's own slot (it has slots of its own: the caller
    // asks only for those), read just now.
    unsafe {
        let words = at.ptr as *mut u32;
        words.write(moved as u32);
        words.add(1).write((moved >> 32) as u32);
        words.add(2).write(bytes - by);
    }
    true
}

/// The bytes a buffer view the host takes ([`buffer_view_ok`]) shows as a raw
/// view (first dword, dwords, and the bytes past that dword it begins: a raw
/// view begins on 16 bytes); of a buffer of `width` bytes.
fn twin_window(format: DXGI_FORMAT, first: u64, count: u32, stride: u32, raw: bool, width: u64) -> Option<(u64, u32, u32)> {
    use std::sync::atomic::Ordering::Relaxed;
    TWINS[0].fetch_add(1, Relaxed);
    let element = if raw {
        4
    } else if stride > 0 {
        u64::from(stride)
    } else {
        crate::resource::element(format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    let (start, end) = (first * element, ((first + u64::from(count)) * element).next_multiple_of(4));
    let end = end.min(width & !3);
    let from = start & !15;
    if end <= start {
        return None;
    }
    let dwords = u32::try_from((end - from) / 4).ok()?;
    if from != start {
        TWINS[1].fetch_add(1, Relaxed);
    }
    Some((from / 4, dwords, (start - from) as u32))
}

fn buffer_srv(
    address: u64,
    len: u64,
    mut desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> Option<Option<ID3D12Resource>> {
    let mut shadow = crate::shadow::find(address, len)?;
    let mut offset = shadow.offset(address);
    let unit = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let own = unsafe { &mut desc.Anonymous.Buffer };
    let start = address + own.FirstElement * unit;
    let kind = (own.StructureByteStride, own.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0, desc.Format.0 as u32);
    let home = view_home(shadow.clone(), start, u64::from(own.NumElements) * unit, kind);
    if !std::sync::Arc::ptr_eq(&home, &shadow) {
        // Its own bytes: it begins where they do.
        (shadow, offset) = (home, 0);
        own.FirstElement = 0;
    }
    // A structured view as a raw view of the same bytes (see `raw_window`).
    // SAFETY: a buffer view's union member.
    let structured = unsafe { desc.Anonymous.Buffer };
    let window = (desc.Format == DXGI_FORMAT_UNKNOWN)
        .then(|| raw_window(offset, structured.FirstElement, structured.NumElements, structured.StructureByteStride))
        .flatten();
    if let Some((first, count)) = window {
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
        desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
            FirstElement: first,
            NumElements: count,
            StructureByteStride: 0,
            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
        };
    }
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    if window.is_none() {
        if element == 0 || offset % element != 0 {
            once!(
                offset,
                element,
                "buffer view not on an element of its host copy"
            );
            return None;
        }
        buffer.FirstElement += offset / element;
    }
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    let width = shadow.width();
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "buffer view the host would refuse left null"
        );
        return None;
    }
    // The console has no component mapping; one the host does not know is the default's.
    if desc.Shader4ComponentMapping != D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING {
        desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    }
    let host = host()?;
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        host.device
            .CreateShaderResourceView(&shadow.buffer, Some(&desc), at)
    };
    if let Some(twin) = twin {
        let window = twin_window(desc.Format, first, count, stride, raw, width);
        if let Some((first, count, by)) = window {
            desc.Format = DXGI_FORMAT_R32_TYPELESS;
            desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
                FirstElement: first,
                NumElements: count,
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
            };
            // SAFETY: a live buffer and a slot of our heap.
            let start = unsafe {
                host.device
                    .CreateShaderResourceView(&shadow.buffer, Some(&desc), twin);
                shadow.buffer.GetGPUVirtualAddress() + first * 4
            };
            if by > 0 && !(is_cpu_staging_twin(twin) && move_raw(twin, start, count.saturating_mul(4), by)) {
                TWINS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                null_buffer_view(twin);
            }
        } else {
            null_buffer_view(twin);
        }
    }
    Some(Some(shadow.buffer.clone()))
}

/// An unordered access view of title buffer memory at `address` (`len`
/// bytes) on its host copy, as [`buffer_srv`]; false if the copy cannot be
/// written by shaders (upload memory).
/// shortcut: what shaders write stays in the host copy; title memory (and
/// so the CPU, and copies run on the CPU) does not see it.
fn buffer_uav(
    address: u64,
    len: u64,
    mut desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> Option<Option<ID3D12Resource>> {
    let mut shadow = crate::shadow::find(address, len)?;
    let unit = {
        // SAFETY: a buffer view's union member.
        let b = unsafe { desc.Anonymous.Buffer };
        if b.StructureByteStride > 0 {
            u64::from(b.StructureByteStride)
        } else if b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
            4
        } else {
            crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
        }
    };
    // SAFETY: a buffer view's union member.
    let own = unsafe { &mut desc.Anonymous.Buffer };
    let start = address + own.FirstElement * unit;
    let kind = (own.StructureByteStride, own.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0, desc.Format.0 as u32);
    let home = view_home(shadow.clone(), start, u64::from(own.NumElements) * unit, kind);
    let mut address = address;
    if !std::sync::Arc::ptr_eq(&home, &shadow) {
        // Its own bytes: it begins where they do.
        (shadow, address) = (home, start);
        own.FirstElement = 0;
    }
    // SAFETY: a live buffer.
    let flags = unsafe { shadow.buffer.GetDesc() }.Flags;
    if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
        once!("unordered access to a buffer whose host copy shaders cannot write");
        return None;
    }
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    let offset = shadow.offset(address);
    // A structured view as a raw view of the same bytes (see `raw_window`).
    let window = (desc.Format == DXGI_FORMAT_UNKNOWN)
        .then(|| raw_window(offset, buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride))
        .flatten();
    if let Some((first, count)) = window {
        buffer.FirstElement = first;
        buffer.NumElements = count;
        buffer.StructureByteStride = 0;
        buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    } else {
        if element == 0 || offset % element != 0 {
            once!(offset, element, "unordered buffer view not on an element of its host copy");
            return None;
        }
        buffer.FirstElement += offset / element;
    }
    buffer.CounterOffsetInBytes = 0;
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    if window.is_some() {
        // (Left out at first: every structured unordered access view was then
        // refused by `buffer_view_ok` and left null, runs 15 and 16.)
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
    }
    // SAFETY: a live buffer.
    let width = unsafe { shadow.buffer.GetDesc() }.Width;
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "unordered buffer view the host would refuse left null"
        );
        return None;
    }
    let host = host()?;
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        host.device
            .CreateUnorderedAccessView(&shadow.buffer, None::<&ID3D12Resource>, Some(&desc), at)
    };
    if let Some(twin) = twin {
        let window = twin_window(desc.Format, first, count, stride, raw, width);
        if let Some((first, count, by)) = window {
            desc.Format = DXGI_FORMAT_R32_TYPELESS;
            desc.Anonymous.Buffer = D3D12_BUFFER_UAV {
                FirstElement: first,
                NumElements: count,
                StructureByteStride: 0,
                CounterOffsetInBytes: 0,
                Flags: D3D12_BUFFER_UAV_FLAG_RAW,
            };
            // SAFETY: a live buffer and a slot of our heap.
            let start = unsafe {
                host.device
                    .CreateUnorderedAccessView(&shadow.buffer, None::<&ID3D12Resource>, Some(&desc), twin);
                shadow.buffer.GetGPUVirtualAddress() + first * 4
            };
            if by > 0 && !(is_cpu_staging_twin(twin) && move_raw(twin, start, count.saturating_mul(4), by)) {
                TWINS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                null_buffer_view(twin);
            }
        } else {
            null_buffer_view(twin);
        }
    }
    Some(Some(shadow.buffer.clone()))
}

/// Whether the host can make a shader (or unordered access) view of
/// `texture` in `format` (none: the texture's own). The console allows any
/// view; the host refuses (and removes the device for) views without the
/// resource's permission, of typed depth, and in another format than a
/// typed resource's. A view of a typed texture in another format of its
/// family takes the texture's format.
/// shortcut: such a view (sRGB of UNORM, say) reads without its
/// conversion; cast with castable formats if colors come out wrong.
fn fits(texture: &ID3D12Resource, mut format: Option<&mut DXGI_FORMAT>, unordered: bool) -> bool {
    use crate::resource::{DEPTH_FORMATS, family};
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let allowed = if unordered {
        d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
    } else {
        d.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 == 0
    };
    let own = d.Format.0 as u32;
    if !allowed || DEPTH_FORMATS.iter().any(|&(typed, _)| typed == own) {
        if unordered {
            crate::resource::DEPTH_UNORDERED[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        once!(
            unordered,
            format = own,
            flags = d.Flags.0,
            "view the host does not allow"
        );
        return false;
    }
    // Every family has more than one format, its typeless one first.
    let typeless = family(own) == own && family(own + 1) == own;
    if let Some(format) = format.as_deref_mut()
        && unordered
        && let Some(&(_, linear)) = crate::resource::SRGB
            .iter()
            .find(|&&(s, _)| s == format.0 as u32)
    {
        format.0 = linear as i32;
    }
    let view = format.as_ref().map_or(0, |f| f.0 as u32);
    if view == 0 {
        if typeless {
            return false;
        }
        if unordered && !typed_store(own) {
            once!(
                view = own,
                own,
                "an unordered view in a format the host cannot store"
            );
            return false;
        }
        return true;
    }
    // A view of a target whose format the host refuses, in the title's
    // format: in the stand-in the host copy has.
    if view != own && crate::resource::target_format(view) == own {
        if unordered && !typed_store(own) {
            once!(
                view = own,
                own,
                "an unordered view in a format the host cannot store"
            );
            return false;
        }
        if let Some(format) = format {
            *format = d.Format;
        }
        return true;
    }
    if family(view) != family(own) {
        once!(view, own, "view format of another family");
        return false;
    }
    let typed = if typeless { view } else { own };
    if unordered && !typed_store(typed) {
        once!(
            view = typed,
            own,
            "an unordered view in a format the host cannot store"
        );
        return false;
    }
    if let Some(format) = format
        && !typeless
    {
        crate::resource::note_cast(
            if unordered { "unordered access" } else { "shader resource" },
            own,
            view,
        );
        *format = d.Format;
    }
    true
}

/// Whether the host card can store to a typed unordered access view of `format`
/// (from `Marvisak/VIctory` ea488a9, #2462).
fn typed_store(format: u32) -> bool {
    static KNOWN: Mutex<Vec<(u32, bool)>> = Mutex::new(Vec::new());
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, ok)) = known.iter().find(|(f, _)| *f == format) {
        return ok;
    }
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: DXGI_FORMAT(format as i32),
        ..Default::default()
    };
    let ok = host().is_some_and(|h| {
        // SAFETY: a plain query into a struct of its size.
        unsafe {
            h.device.CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                (&raw mut support).cast(),
                size_of_val(&support) as u32,
            )
        }
        .is_ok()
            && support.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0
    });
    known.push((format, ok));
    ok
}

/// The title's unordered access view of a depth texture, as a view of the
/// texture's colour twin `twin` ([`crate::resource::Twin`]): the same mip
/// and slices, in the colour format of the twin's family for a depth or
/// typeless format (R16_UNORM for 16-bit depth, R32_FLOAT for 32-bit; the
/// bits are the same). Without a description: mip 0 of every slice.
/// The twin of a stencil plane (R8) stands for the views of that plane
/// only, which become R8_UINT views of its one plane; `None` for a view of
/// the depth plane, which the twin does not stand for. The depth plane has
/// a twin of its own, viewed as a depth texture's without stencil: a view
/// in the format of the depth plane of a depth-stencil format (21, 46)
/// takes the twin's colour format too.
fn twin_uav(
    twin: &ID3D12Resource,
    desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    // SAFETY: a live resource.
    let d = unsafe { twin.GetDesc() };
    let mut desc = desc.cloned().unwrap_or_else(|| {
        let mut all = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        if d.DepthOrArraySize > 1 {
            all.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            all.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: u32::from(d.DepthOrArraySize),
                ..Default::default()
            };
        }
        all
    });
    // A stencil plane's twin (R8 typeless, 60): the title's view is of the
    // stencil plane if it names plane 1 or a stencil view format (22, 47).
    if d.Format.0 == 60 {
        let mut plane = 0;
        match desc.ViewDimension {
            D3D12_UAV_DIMENSION_TEXTURE2D => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2D };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2D = view;
            }
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2DArray };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2DArray = view;
            }
            _ => {}
        }
        if plane != 1 && !matches!(desc.Format.0, 22 | 47) {
            return None;
        }
        desc.Format.0 = 62;
        return Some(desc);
    }
    // None, typeless and depth formats (R16: 0, 53, 55; R32: 0, 39, 40),
    // and those of a depth-stencil format's depth plane (19 to 21, 44 to
    // 46), for the twin of such a plane.
    desc.Format.0 = match (desc.Format.0, d.Format.0) {
        (0 | 53 | 55 | 19..=21 | 44..=46, 53) => 56,
        (0 | 39 | 40 | 19..=21 | 44..=46, 39) => 41,
        (other, _) => other,
    };
    Some(desc)
}

/// The bytes of the host's constant buffer view for a title's of `size`:
/// whole 256s, and at most the 64 KiB a shader can index. The host removes
/// the device for a larger view, and the title's heap holds such sizes in
/// slots it does not use.
fn constant_bytes(size: u32) -> u32 {
    const LARGEST: u32 = 64 << 10;
    size.min(LARGEST).next_multiple_of(256)
}

/// Makes the host descriptor for `view` at `at`: the host resource it
/// views, or `None` if it cannot.
fn make(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<Kept> {
    make_twinned(view, at, None)
}

/// [`make`]; `twin`: where the raw twin of a buffer view goes
/// ([`raw_twins`]; a constant buffer's is the same view again, other views
/// have none).
fn make_twinned(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> Option<Kept> {
    if let View::Shader(_, desc) = view
        && crate::hwrt::active()
        && is_rtas_desc(*desc)
    {
        let host = host()?;
        let console_va = rtas_console_va(view).unwrap_or(0);
        return crate::hwrt::tlas_for_descriptor(console_va).map(|(location, resource, owner)| {
            write_rtas_srv(&host.device, location, at);
            Some(KeptView {
                resource,
                owner: Some(owner),
                rtas_gpu_va: location,
            })
        });
    }
    make_twinned_res(view, at, twin).map(|res| res.map(KeptView::from))
}

fn make_twinned_res(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> Option<Option<ID3D12Resource>> {
    let host = host()?;
    let device = &host.device;
    match view {
        &View::Constant(address, size) => {
            let shadow = crate::shadow::find(address, u64::from(size))?;
            let gpu = shadow.gpu(address);
            if gpu % 256 != 0 {
                once!(
                    address = format_args!("{address:#x}"),
                    "constant buffer not 256-byte aligned on the host"
                );
                return None;
            }
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                BufferLocation: gpu,
                SizeInBytes: constant_bytes(size),
            };
            // SAFETY: slots of our heap; the range lies in the host copy.
            unsafe {
                device.CreateConstantBufferView(Some(&desc), at);
                if let Some(twin) = twin {
                    device.CreateConstantBufferView(Some(&desc), twin);
                }
            }
            Some(Some(shadow.buffer.clone()))
        }
        View::Shader(resource, desc) => {
            let resource = *resource as crate::object::This;
            if let Some(copy) = crate::resource::host_copy(resource) {
                let texture = &copy.texture;
                // The title's views of textures with a stencil plane, as it
                // describes them (format, dimension, component mapping, a
                // pad, then first level, levels, plane): each distinct one
                // once. They say how its shaders read the stencil plane
                // (the lighting takes each pixel's material class and its
                // "inside a room" bit from it).
                #[cfg(feature = "diagnostics")]
                {
                    // SAFETY: a live resource.
                    let own = unsafe { texture.GetDesc() }.Format.0;
                    if matches!(own, 19..=22 | 44..=47) {
                        static SEEN: Mutex<Vec<(i32, Option<[u32; 10]>)>> = Mutex::new(Vec::new());
                        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                        if seen.len() < 64 && !seen.contains(&(own, *desc)) {
                            seen.push((own, *desc));
                            tracing::info!(
                                ?resource,
                                texture_format = own,
                                view = ?desc,
                                "shader view of a depth-stencil texture"
                            );
                        }
                    }
                }
                let mut desc = desc.as_ref().map(srv_desc);
                if !fits(texture, desc.as_mut().map(|d| &mut d.Format), false) {
                    return None;
                }
                // Levels on demand (`crate::tiles`): a texture made level by
                // level is shown from the first level that is the title's
                // and has memory, if the title's view starts before it (a
                // level without memory reads zeros: a black texture). The
                // title's own view mostly starts there already.
                if let Some(first) = crate::resource::first_shown(resource)
                    && first > 0
                {
                    // SAFETY: a live resource.
                    let own = unsafe { texture.GetDesc() };
                    // The texture's own view (the title gave none): all of it.
                    let whole = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: own.Format,
                        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        Shader4ComponentMapping: 5768,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Texture2D: D3D12_TEX2D_SRV {
                                MostDetailedMip: 0,
                                MipLevels: u32::MAX,
                                PlaneSlice: 0,
                                ResourceMinLODClamp: 0.0,
                            },
                        },
                    };
                    crate::tiles::show_from(desc.get_or_insert(whole), first, u32::from(own.MipLevels));
                }
                if copy.base > 0
                    && let Some(desc) = &mut desc
                {
                    from_base(desc, copy.base);
                }
                // SAFETY: a live texture and a slot of our heap.
                unsafe {
                    device.CreateShaderResourceView(
                        texture,
                        desc.as_ref().map(std::ptr::from_ref),
                        at,
                    )
                };
                Some(Some(texture.clone()))
            } else if let (Some((data, len)), Some(desc)) =
                (crate::resource::buffer_bytes(resource), desc)
            {
                buffer_srv(data as u64, len, srv_desc(desc), at, twin)
            } else {
                None
            }
        }
        View::Unordered(resource, _counter, desc) => {
            let resource = *resource as crate::object::This;
            let Some(texture) = crate::resource::host_resource(resource) else {
                return match (crate::resource::buffer_bytes(resource), desc) {
                    (Some((data, len)), Some(desc)) => {
                        buffer_uav(data as u64, len, uav_desc(desc), at, twin)
                    }
                    _ => None,
                };
            };
            // The first such views of depth textures are logged as the
            // title describes them (format, dimension, then mip, slices and
            // plane): they say which planes shaders write, and as what.
            if crate::resource::depth_and_unordered(resource) {
                static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 512 {
                    tracing::info!(
                        ?resource,
                        view = ?desc,
                        "unordered access view of a depth texture"
                    );
                }
            }
            let mut desc = desc.as_ref().map(uav_desc);
            // A depth texture's unordered access is its colour twin's: the
            // host gives a depth texture none.
            let twin = crate::resource::twin_resource(resource)
                .and_then(|twin| Some((twin, twin_uav(twin, desc.as_ref())?)))
                // A view of the depth plane of a texture with a stencil
                // plane: of that plane's own twin.
                .or_else(|| {
                    let twin = crate::resource::twin_plane_resource(resource)?;
                    Some((twin, twin_uav(twin, desc.as_ref())?))
                });
            let texture = match twin {
                Some((twin, view)) => {
                    desc = Some(view);
                    twin
                }
                None => texture,
            };
            if !fits(texture, desc.as_mut().map(|d| &mut d.Format), true) {
                return None;
            }
            // SAFETY: a live texture and a slot of our heap.
            unsafe {
                device.CreateUnorderedAccessView(
                    texture,
                    None::<&ID3D12Resource>,
                    desc.as_ref().map(std::ptr::from_ref),
                    at,
                )
            };
            Some(Some(texture.clone()))
        }
        View::Sampler(words) => {
            // SAFETY: 13 words in the host's layout.
            let desc = unsafe {
                std::ptr::from_ref(words)
                    .cast::<D3D12_SAMPLER_DESC>()
                    .read_unaligned()
            };
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some(None)
        }
        View::ConsoleSampler(words) => {
            let desc = crate::sampler::console(words, crate::sampler::aniso_point_mip(device));
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some(None)
        }
        View::Placed(unordered, resource, desc) => {
            if let Some(view) = placed_texture(view) {
                return make_twinned_res(&view, at, None);
            }
            const BUFFER: u32 = 1;
            if resource[0] != BUFFER {
                let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                if *unordered || at != 0 {
                    // shortcut: unordered access to a texture the title placed
                    // itself is not mirrored; give it a resource as shader
                    // views of such textures get when a dispatch writes one.
                    // Each texture is said once (the first 64), with how many times
                    // such a view was asked for so far: what shaders write through
                    // them is lost.
                    static SAID: Mutex<std::collections::BTreeSet<u64>> = Mutex::new(std::collections::BTreeSet::new());
                    static TIMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    let times = TIMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
                    if (said.len() < 64 && said.insert(at)) || times.is_power_of_two() {
                        tracing::warn!(
                            address = format_args!("{at:#x}"),
                            unordered = *unordered,
                            times,
                            "placed texture view not mirrored (null): resource {resource:?}, view {:?}",
                            &desc[..10]
                        );
                    }
                }
                return None;
            }
            // The resource description's width, after the alignment.
            let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
            // A description without a width whose view has elements: fall back
            // to the view's own range (`placed_width`).
            let len = if len == 0 { placed_width(view) } else { len };
            // An empty title buffer: nothing to view, and no host copy to
            // look for (#70: such views were in flight at device removals).
            if len == 0 {
                return None;
            }
            if *unordered {
                buffer_uav(address, len, uav_desc(words), at, twin)
            } else {
                buffer_srv(address, len, srv_desc(words), at, twin)
            }
        }
    }
}

/// The view `desc` of a texture, of a host copy of its levels from `base`
/// on (`crate::resource::held_only`). What it shows of larger ones, if any,
/// is left out.
fn from_base(desc: &mut D3D12_SHADER_RESOURCE_VIEW_DESC, base: u32) {
    if desc.ViewDimension != D3D12_SRV_DIMENSION_TEXTURE2D {
        return;
    }
    // SAFETY: the member its dimension says.
    let t = unsafe { &mut desc.Anonymous.Texture2D };
    let lost = base.saturating_sub(t.MostDetailedMip);
    t.MostDetailedMip = t.MostDetailedMip.saturating_sub(base);
    if t.MipLevels != u32::MAX {
        t.MipLevels = t.MipLevels.saturating_sub(lost).max(1);
    }
    t.ResourceMinLODClamp = (t.ResourceMinLODClamp - base as f32).max(0.0);
}

/// Writes of a slot with another view of the placed texture it showed,
/// since the start: the slot kept showing the old view.
pub(crate) static KEPT_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a slot written with another view of the placed texture it
/// shows keeps showing the old one until the new is made;
/// `VICTORY_KEEP_VIEWS=0` makes it null at once, as before.
fn keep_views() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_VIEWS").is_none_or(|v| v != "0"))
}

/// What the texture view a slot is written with has to do with the one it
/// shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kin {
    /// A view of the same placed texture ([`same_placed_texture`]).
    Same,
    /// A texture of the same description placed elsewhere (moved, or one of
    /// its kind).
    Moved,
    /// One of the same format and shape in another size: the same texture
    /// with more or fewer levels, as a title streams it.
    Sized,
    /// A view of the same dimension, of another texture.
    Other,
    /// A view no shader that reads the one can read.
    None,
}

impl Kin {
    /// Whether the slot goes on showing what it shows, by [`keep_shown`].
    fn kept(self, keep: u8) -> bool {
        match self {
            Kin::Same => true,
            Kin::Moved | Kin::Sized => keep >= 1,
            Kin::Other => keep >= 2,
            Kin::None => false,
        }
    }
}

/// [`Kin`] of the view `old`, which a slot shows, and `new`.
fn kin(old: &View, new: &View) -> Kin {
    if same_placed_texture(old, new) {
        return Kin::Same;
    }
    if let (View::Placed(false, a, from), View::Placed(false, b, to)) = (old, new) {
        if a[0] == 1 || b[0] == 1 || from[1] != to[1] {
            return Kin::None;
        }
        // (Width, 64 bits, height, depth and levels, format: words 4 to 8.)
        if a[0] == b[0] && a[2..13] == b[2..13] {
            return Kin::Moved;
        }
        let (wide, high) = ([a[4], b[4]].map(u64::from), [a[6], b[6]].map(u64::from));
        return if from[0] == to[0] && a[0] == b[0] && wide[0] * high[1] == wide[1] * high[0] {
            Kin::Sized
        } else {
            Kin::Other
        };
    }
    let dimension = |view: &View| match view {
        View::Placed(false, resource, desc) if resource[0] != 1 => desc[1],
        View::Shader(r, Some(desc)) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => desc[1],
        _ => 0,
    };
    match (dimension(old), dimension(new)) {
        (0, _) | (_, 0) => Kin::None,
        (a, b) if a == b => Kin::Other,
        _ => Kin::None,
    }
}

/// Whether a slot that is written with a view of another texture goes on
/// showing the one it shows until the new one is made and its upload has run
/// (`VICTORY_KEEP_SHOWN`): 0: never, it reads as zeros, then as the neutral
/// texture; 1: one of the same kind in another place or size; 2: any of the
/// same dimension.
fn keep_shown() -> u8 {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_KEEP_SHOWN") {
        return if on { 2 } else { 0 };
    }
    static KEEP: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *KEEP.get_or_init(|| std::env::var("VICTORY_KEEP_SHOWN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1))
}

/// Slots that showed a texture and were written with a view of another,
/// since the start, by [`Kin`] (moved, sized, other, none), and those of
/// them that kept what they showed.
static REWRITTEN: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

fn rewritten(kin: Kin, kept: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    let class = match kin {
        Kin::Moved | Kin::Same => 0,
        Kin::Sized => 1,
        Kin::Other => 2,
        Kin::None => 3,
    };
    REWRITTEN[class].fetch_add(1, Relaxed);
    REWRITTEN[4].fetch_add(u64::from(kept), Relaxed);
    let n: u64 = REWRITTEN[..4].iter().map(|n| n.load(Relaxed)).sum();
    if n.is_multiple_of(5000) {
        tracing::info!(
            "slots that showed a texture and were written with another, since the start: {} of the same kind elsewhere, {} of another size, {} others, {} of another dimension; {} of them kept what they showed meanwhile (VICTORY_KEEP_SHOWN)",
            REWRITTEN[0].load(Relaxed),
            REWRITTEN[1].load(Relaxed),
            REWRITTEN[2].load(Relaxed),
            REWRITTEN[3].load(Relaxed),
            REWRITTEN[4].load(Relaxed)
        );
    }
}

/// Diagnostics: whether a texture that a slot showed until its new one came
/// holds the new one's bytes (the title moved it), by the bytes their host
/// copies were filled from: equal, different, not known.
#[cfg(feature = "diagnostics")]
fn same_bytes(old: u64, new: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    static SEEN: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
    let view = |key: u64| view_at(key as u32, (key >> 32) as u32);
    let (Some(old), Some(new)) = (view(old), view(new)) else {
        return;
    };
    let held = |view: &View| {
        let View::Placed(false, resource, desc) = view else {
            return None;
        };
        let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
        crate::resource::texture_held(crate::resource::texture_at_made(address, resource)?)
    };
    let class = match kin(&old, &new) {
        Kin::Moved => 0,
        Kin::Same | Kin::None => return,
        _ => 3,
    };
    let which = match (held(&old), held(&new)) {
        (Some(a), Some(b)) if a == b => 0,
        (Some(a), Some(b)) if a.0 == b.0 => 1,
        _ => 2,
    };
    SEEN[class + which].fetch_add(1, Relaxed);
    let n: u64 = SEEN.iter().map(|n| n.load(Relaxed)).sum();
    if n.is_multiple_of(1000) {
        let seen: Vec<u64> = SEEN.iter().map(|n| n.load(Relaxed)).collect();
        tracing::info!(
            "slots that went on showing another texture until the new one came, since the start: of one of the same kind elsewhere {} had the new one's bytes, {} others, {} not known; of others {}, {}, {}",
            seen[0], seen[1], seen[2], seen[3], seen[4], seen[5]
        );
    }
}

/// For `crate::popwatch`, since the start: slots made null as they were
/// written with another texture, such that kept the old one, slots given the
/// neutral texture, slots made null as their memory was another's.
#[cfg(feature = "diagnostics")]
pub(crate) fn pop_causes() -> [u64; 4] {
    use std::sync::atomic::Ordering::Relaxed;
    let all: u64 = REWRITTEN[..4].iter().map(|n| n.load(Relaxed)).sum();
    let kept = REWRITTEN[4].load(Relaxed);
    [all.saturating_sub(kept), kept, LATE[3].load(Relaxed), STALE[0].load(Relaxed)]
}

/// Whether a slot already made from its record is told so without the lock
/// (`VICTORY_QUICK_MIRROR=0`: with it, as before).
fn quick_mirror() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUICK_MIRROR").is_none_or(|v| v != "0"))
}

/// The records last seen of a heap, held ([`HostHeap::copied_begin`]).
pub(crate) struct Copied<'a> {
    at: *mut u8,
    len: usize,
    step: usize,
    _held: std::sync::MutexGuard<'a, Vec<u8>>,
}

// SAFETY: the bytes are reached through `changes` alone, whose callers take
// parts apart from one another; the guard stays with the thread that has it.
unsafe impl Sync for Copied<'_> {}

impl Copied<'_> {
    /// The slots of `records` (as the title has them now, from slot `first`
    /// on) that are not the ones last seen, which they are from here on.
    /// (`records`: as the caller read them, through the kernel, which fails on
    /// a page the title unmapped meanwhile where a read in place would fault:
    /// the title unmaps heap pages too.)
    ///
    /// # Safety
    /// No other call beside this one has any of these slots.
    pub(crate) unsafe fn changes(&self, first: u32, records: &[u8], out: &mut Vec<u32>) {
        let at = first as usize * self.step;
        let end = (at + records.len()).min(self.len);
        if at >= end {
            return;
        }
        // SAFETY: within the records held; the caller's slots alone.
        let last = unsafe { std::slice::from_raw_parts_mut(self.at.add(at), end - at) };
        changed_records(last, &records[..end - at], self.step, first, out);
    }

    /// As [`Copied::changes`] for the `count` records of title memory at
    /// `title` (slot `first` on), 32 bytes each, read where they are, each
    /// once ([`crate::safecopy::changed`]); `bits` is room. False when a page
    /// of them could not be read: those before it are done, the others
    /// stay as last seen.
    ///
    /// # Safety
    /// As [`Copied::changes`]; `title` is title memory (read by a copy that
    /// fails where a page is not there).
    pub(crate) unsafe fn changes_in_place(&self, first: u32, title: *const u8, count: usize, bits: &mut Vec<u64>, out: &mut Vec<u32>) -> bool {
        let at = first as usize * self.step;
        let count = count.min(self.len.saturating_sub(at) / 32);
        if self.step != 32 || count == 0 {
            return true;
        }
        bits.clear();
        bits.resize(count.div_ceil(64), 0);
        // SAFETY: within the records held; the caller's slots alone.
        let whole = unsafe { crate::safecopy::changed(title, self.at.add(at), count, bits) };
        for (n, &word) in bits.iter().enumerate() {
            let mut word = word;
            while word != 0 {
                out.push(first + (n * 64) as u32 + word.trailing_zeros());
                word &= word - 1;
            }
        }
        whole
    }

    /// The `count` records last seen from slot `first` on (fewer where the
    /// heap ends).
    ///
    /// # Safety
    /// As [`Copied::changes`]: no other call beside this one has any of
    /// these slots.
    pub(crate) unsafe fn seen(&self, first: u32, count: usize) -> &[u8] {
        let at = (first as usize * self.step).min(self.len);
        let len = (count * self.step).min(self.len - at);
        // SAFETY: within the records held; the caller's slots alone.
        unsafe { std::slice::from_raw_parts(self.at.add(at), len) }
    }
}

/// The records (`step` bytes each, the first is slot `first`) that differ
/// between `last` and `records` (of one length) go into `out` and `last`.
/// Most of a changed page is as it was: it is looked at sixteen records at a
/// time.
fn changed_records(last: &mut [u8], records: &[u8], step: usize, first: u32, out: &mut Vec<u32>) {
    const AT_A_TIME: usize = 16;
    let block = AT_A_TIME * step;
    for (b, (old, new)) in last.chunks_mut(block).zip(records.chunks(block)).enumerate() {
        if old == new {
            continue;
        }
        for (n, (old, new)) in old.chunks_exact_mut(step).zip(new.chunks_exact(step)).enumerate() {
            if old != new {
                old.copy_from_slice(new);
                out.push(first + (b * AT_A_TIME + n) as u32);
            }
        }
    }
}

#[cfg(test)]
mod changed_records_tests {
    use super::changed_records;

    #[test]
    fn changed_records_are_those_that_differ_one_by_one() {
        for (step, count) in [(32usize, 128usize), (32, 2048), (16, 77), (32, 5), (32, 17)] {
            let mut seed = 7u64;
            let mut random = move || {
                seed = seed.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
                (seed >> 33) as usize
            };
            let mut last: Vec<u8> = (0..step * count).map(|_| random() as u8).collect();
            let mut now = last.clone();
            let mut differ = Vec::new();
            for slot in 0..count {
                if random() % 9 == 0 {
                    now[slot * step + random() % step] ^= 1 + (random() % 255) as u8;
                    differ.push(1000 + slot as u32);
                }
            }
            let mut out = Vec::new();
            changed_records(&mut last, &now, step, 1000, &mut out);
            assert_eq!(out, differ);
            assert_eq!(last, now);
            out.clear();
            changed_records(&mut last, &now, step, 1000, &mut out);
            assert!(out.is_empty());
        }
    }
}

/// Whether both are shader views of one texture the title placed in
/// memory: the same address and the same resource description, whatever
/// part of it each shows.
fn same_placed_texture(a: &View, b: &View) -> bool {
    match (a, b) {
        (View::Placed(false, resource, desc), View::Placed(false, other, other_desc)) => {
            // (Words 1 and 13 are the filler of the description's layout, not
            // part of what a texture is: `crate::resource::texture_at`.)
            let same = |from: usize, to: usize| resource[from..to] == other[from..to];
            resource[0] != 1 && resource[0] == other[0] && same(2, 13) && desc[10..12] == other_desc[10..12]
        }
        _ => false,
    }
}

/// A shader view of a texture the title placed in memory itself, as a view
/// of the resource made for that memory (on first use).
pub(crate) fn placed_texture(view: &View) -> Option<View> {
    const BUFFER: u32 = 1;
    let View::Placed(false, resource, desc) = view else {
        return None;
    };
    if resource[0] == BUFFER {
        return None;
    }
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let texture = crate::resource::texture_at(address, resource)?;
    crate::resource::want_level(texture, crate::resource::first_mip(desc));
    Some(View::Shader(texture as usize, desc[..10].try_into().ok()))
}

/// A null view of the kind `view` is, for a slot whose view the host
/// cannot make: unordered access (to a buffer or a 2D texture) or a shader
/// view. Writes to it are dropped, reads give zeros.
fn null_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    // Unordered views: whether a buffer, and the title's view dimension.
    let (buffer, dimension) = match view {
        View::Unordered(r, _, desc) => (
            is_buffer(r) || desc.is_some_and(|d| d[1] == 1),
            desc.map(|d| d[1]),
        ),
        View::Placed(true, resource, desc) => (resource[0] == 1, Some(desc[1])),
        // Shader views of buffers read nothing through a null buffer view:
        // a null 2D view where the shader expects a buffer is a mismatch
        // the hardware does not survive in general (GPU-based validation
        // reports it).
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => {
            return null_buffer_view(at);
        }
        View::Shader(_, desc) if is_rtas_desc(*desc) => {
            return null_rtas_view(at);
        }
        View::Placed(false, resource, _) if resource[0] == 1 => return null_buffer_view(at),
        // Textures: a null view of the title's dimension (1D, arrays, 3D,
        // cubes), not always 2D.
        View::Shader(_, Some(desc)) => return null_like(desc, at),
        View::Placed(false, _, desc) => {
            return null_like(desc[..10].try_into().unwrap_or(&[0; 10]), at);
        }
        View::Constant(..) => {
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
            // SAFETY: a slot of our heap; a zero location makes a null view.
            return unsafe { host.device.CreateConstantBufferView(Some(&desc), at) };
        }
        _ => return null_view(at),
    };
    let desc = if buffer {
        D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            ..Default::default()
        }
    } else {
        null_uav_desc(dimension)
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device.CreateUnorderedAccessView(
            None::<&ID3D12Resource>,
            None::<&ID3D12Resource>,
            Some(&desc),
            at,
        )
    };
}

/// A null texture UAV of the title's view dimension (1D, 1D or 2D arrays,
/// 3D), 2D if it names none: a 2D null view where the shader writes a 3D
/// texture is a mismatch GPU-based validation reports (the world's wind
/// field, CS_CopyWindFieldBeforeUpdateWithSmooth, 2026-11-24).
fn null_uav_desc(dimension: Option<u32>) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    match dimension.map(|d| D3D12_UAV_DIMENSION(d as i32)) {
        Some(D3D12_UAV_DIMENSION_TEXTURE1D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
            desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE3D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            desc.Anonymous.Texture3D = D3D12_TEX3D_UAV {
                WSize: u32::MAX,
                ..Default::default()
            };
        }
        _ => {}
    }
    desc
}

/// A buffer view that reads zeros (raw, as translated shaders mostly read
/// buffers).
fn null_buffer_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                NumElements: 1,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

fn create_null_rtas_view(device: &ID3D12Device, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    write_rtas_srv(device, 0, at);
}

/// Null descriptor for an acceleration-structure SRV: uses a null RTAS view
/// when HW-RT is active, and falls back to a zeroed raw buffer view when off.
fn null_rtas_view_for(hw_rt: bool, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    if !hw_rt {
        return null_buffer_view(at);
    }
    let Some(host) = host() else { return };
    create_null_rtas_view(&host.device, at);
}

fn null_rtas_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    null_rtas_view_for(crate::hwrt::active(), at);
}

fn should_pin_descriptor(later: bool, is_rtas: bool, hw_rt: bool, has_kept: bool) -> bool {
    !later && !(is_rtas && hw_rt && !has_kept)
}

/// A texture view that reads zeros with the dimension (and mip and array
/// counts) of the title's description `words`; 2D if it names none.
fn null_like(words: &[u32; 10], at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    const TEXTURES: std::ops::RangeInclusive<u32> = 2..=10;
    if !TEXTURES.contains(&words[1]) {
        return null_view(at);
    }
    let Some(host) = host() else { return };
    // One mip, one slice or cube, plane 0: fields a null view still checks.
    let mut w = [0u32; 10];
    w[1] = words[1];
    match words[1] {
        6 => {}
        7 => w[5] = 1,
        3 | 5 | 10 => (w[5], w[7]) = (1, 1),
        _ => w[5] = 1,
    }
    let mut desc = srv_desc(&w);
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A view that reads zeros, for slots whose view the host cannot make.
/// shortcut: slots with no view at all (kind unknown) get this null 2D
/// view; null buffer views there did not stop the world's low-address
/// page faults (2026-11-24, run w10), so they are not the cause.
fn null_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rr(size: u64, offset: u64, len: u64) -> (Option<(u64, u32)>, Option<Cut>) {
        let (range, cut) = raw_range(size, offset, len);
        (range.map(|v| (v.first, v.elements)), cut)
    }

    fn range(size: u64, offset: u64, len: u64) -> Option<(u64, u32)> {
        rr(size, offset, len).0
    }

    /// The table of the first review, plus the counterexample it found: 100
    /// bytes of buffer, an offset of 112 — the clamp this replaced viewed bytes
    /// 96 to 99, which the request had asked nothing about.
    #[test]
    fn the_range_stays_inside_the_buffer() {
        assert_eq!(range(1024, 0, 256), Some((0, 64)));
        assert_eq!(range(1024, 768, 512), Some((192, 64)));
        assert_eq!(range(1024, 1024, 16), None, "a start at the end");
        assert_eq!(range(1024, 1040, 16), None, "a start past the end");
        assert_eq!(range(100, 112, 16), None, "no intersection: never the tail");
        assert_eq!(range(100, 96, 16), Some((24, 1)), "the last dword");
        assert_eq!(range(100, 96, 4), Some((24, 1)));
        assert_eq!(range(0, 0, 16), None, "an empty buffer");
        assert_eq!(range(3, 0, 16), None, "no whole dword");
        assert_eq!(range(1024, 0, 0), Some((0, 1)), "the floor of one element stands");
        assert_eq!(range(1024, 0, 1), Some((0, 1)), "as does a length under a dword");
        assert_eq!(range(1024, 3, 16), None, "not on 16 bytes");
        assert_eq!(range(1024, u64::MAX, 16), None, "no wrap, no clamp back");
        assert_eq!(range(1024, 0, u64::MAX), Some((0, 256)), "the length is cut");
    }

    /// Why a request was refused or cut, which is what the counters report.
    #[test]
    fn the_cause_is_the_one_the_counters_would_report() {
        assert_eq!(rr(100, 112, 16), (None, Some(Cut::Past)));
        assert_eq!(rr(1024, 3, 16), (None, Some(Cut::Unaligned)));
        assert_eq!(rr(1024, 0, 0), (Some((0, 1)), Some(Cut::Short)));
        assert_eq!(rr(1024, 768, 512), (Some((192, 64)), Some(Cut::Length)));
        // Nothing cut, nothing refused: no counter is touched at all.
        assert_eq!(rr(1024, 0, 256), (Some((0, 64)), None));
        assert_eq!(rr(1024, 0, 1020), (Some((0, 255)), None), "255 of 256 dwords");
    }

    /// `FirstElement` is 64-bit: a start past the 32-bit element index is kept
    /// as it is, not narrowed to `u32::MAX`.
    #[test]
    fn a_start_past_32_bits_is_kept() {
        let size = 1u64 << 40;
        let offset = (u64::from(u32::MAX) + 10) * 16;
        let range = range(size, offset, 64).expect("inside the buffer");
        assert_eq!(range.0, offset / 4);
        assert!(range.0 > u64::from(u32::MAX));
        assert_eq!(range.1, 16);
    }

    /// `NumElements` is 32-bit: the length alone is cut at `u32::MAX`.
    #[test]
    fn the_length_is_cut_at_32_bits() {
        let size = 1u64 << 40;
        assert_eq!(range(size, 0, u64::MAX), Some((0, u32::MAX)));
    }

    /// An aligned start far past a buffer is still refused: alignment is not a
    /// reason to accept a request, and the check is not reached by the
    /// unaligned case first.
    #[test]
    fn an_aligned_start_past_the_buffer_is_refused() {
        let size = 1u64 << 40;
        assert_eq!(rr(size, 1u64 << 60, 64), (None, Some(Cut::Past)));
        assert_eq!(rr(size, size, 64), (None, Some(Cut::Past)));
        assert_eq!(rr(size, size - 16, 64), (Some((size / 4 - 4, 4)), Some(Cut::Length)));
    }

    /// Every accepted range holds the four things the patch promises, and no
    /// request that the input rules allow is turned away for no reason.
    #[test]
    fn accepted_ranges_hold_their_invariant() {
        let sizes = [0u64, 1, 3, 4, 100, 1024, 4096, 1 << 30];
        let offsets = [0u64, 4, 16, 48, 96, 112, 1024, 1040, 4096, u64::MAX];
        let lens = [0u64, 1, 3, 4, 16, 512, 1 << 20, u64::MAX];
        for size in sizes {
            for offset in offsets {
                for len in lens {
                    let (range, _) = raw_range(size, offset, len);
                    let aligned = offset.is_multiple_of(16);
                    let inside = offset / 4 < size / 4;
                    match range {
                        Some(range) => {
                            assert!(range.elements > 0, "{size} {offset} {len}");
                            assert_eq!(
                                range.first,
                                offset / 4,
                                "{size} {offset} {len}: the start moved"
                            );
                            assert_eq!(range.first % 4, 0, "a raw view starts on 16 bytes");
                            assert!(
                                range.first + u64::from(range.elements) <= size / 4,
                                "{size} {offset} {len}: {} + {} past the buffer",
                                range.first,
                                range.elements
                            );
                        }
                        None => assert!(
                            !(aligned && inside),
                            "{size} {offset} {len}: refused though the rules allow it"
                        ),
                    }
                }
            }
        }
    }

    /// A view of a host copy that begins at a later level shows the same
    /// levels of it.
    #[test]
    fn views_count_from_the_first_level_of_the_host_copy() {
        let view = |first, levels, clamp| {
            let mut desc = srv_desc(&[98, 4, 5768, 0, first, levels, 0, 0, 0, 0]);
            desc.Anonymous.Texture2D.ResourceMinLODClamp = clamp;
            from_base(&mut desc, 3);
            // SAFETY: the member its dimension says.
            let t = unsafe { desc.Anonymous.Texture2D };
            (t.MostDetailedMip, t.MipLevels, t.ResourceMinLODClamp)
        };
        assert_eq!(view(3, 4, 0.0), (0, 4, 0.0));
        assert_eq!(view(5, u32::MAX, 5.5), (2, u32::MAX, 2.5));
        // (Two levels the copy has not.)
        assert_eq!(view(1, 4, 0.0), (0, 2, 0.0));
    }

    /// Picture textures of any shape (2D, arrays, cubes, 3D, 1D) get a neutral
    /// stand-in, while integer, depth, float-data, and signed formats keep a null view.
    #[test]
    fn a_texture_not_there_yet_has_a_neutral_stand_in() {
        let Some(host) = host() else { return };
        // SAFETY: plain heap creation and queries.
        unsafe {
            let heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 1,
                    ..Default::default()
                })
                .unwrap();
            let at = heap.GetCPUDescriptorHandleForHeapStart();
            let view = |format, dimension| View::Shader(0, Some([format, dimension, 5768, 0, 0, 1, 0, 1, 0, 0]));
            // Picture format (DXGI_FORMAT_BC7_UNORM = 98): shaped stand-ins across 1D/2D/Array/3D/Cube.
            for dim in [2, 3, 4, 5, 8, 9, 10] {
                assert!(neutral_for(&view(98, dim), at).is_some(), "dim {dim}");
            }
            // Alpha-capable (BC3, R8G8B8A8) and non-alpha (BC5, R8G8, B8G8R8X8) picture/normal formats.
            for fmt in [
                DXGI_FORMAT_BC3_UNORM,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                DXGI_FORMAT_BC5_UNORM,
                DXGI_FORMAT_R8G8_UNORM,
                DXGI_FORMAT_B8G8R8X8_UNORM,
            ] {
                assert!(neutral_for(&view(fmt.0 as u32, 4), at).is_some(), "fmt {}", fmt.0);
            }
            // Integer, float/HDR data, single-channel mask, depth, and signed normal formats stay null `(0,0,0,0)`.
            assert!(neutral_for(&view(42, 4), at).is_none(), "R32_UINT");
            assert!(neutral_for(&view(41, 4), at).is_none(), "R32_FLOAT");
            assert!(neutral_for(&view(40, 4), at).is_none(), "D32_FLOAT");
            assert!(neutral_for(&view(51, 4), at).is_none(), "R8G8_SNORM");
            assert!(neutral_for(&view(DXGI_FORMAT_A8_UNORM.0 as u32, 4), at).is_none(), "A8_UNORM");
            assert!(neutral_for(&view(DXGI_FORMAT_R8_TYPELESS.0 as u32, 4), at).is_none(), "R8_TYPELESS");
            assert!(
                neutral_for(&view(DXGI_FORMAT_R9G9B9E5_SHAREDEXP.0 as u32, 4), at).is_none(),
                "R9G9B9E5_SHAREDEXP"
            );
            assert!(host.device.GetDeviceRemovedReason().is_ok());
        }
    }

    #[test]
    fn neutral_standin_rules_and_texel_formats() {
        assert!(!standin_opaque(), "VICTORY_STANDIN_OPAQUE must default off");
        assert_eq!(standin_texel(true), [0x80, 0x80, 0x80, 0xff]);
        assert_eq!(standin_texel(false), [0x80, 0x80, 0x80, 0x00]);

        assert!(integer_format(DXGI_FORMAT_R32_UINT.0 as u32));
        assert!(integer_format(DXGI_FORMAT_R8G8B8A8_SINT.0 as u32));
        assert!(!integer_format(DXGI_FORMAT_BC7_UNORM.0 as u32));

        // Picture & normal formats that use the neutral stand-in.
        for fmt in [
            DXGI_FORMAT_BC1_UNORM,
            DXGI_FORMAT_BC1_UNORM_SRGB,
            DXGI_FORMAT_BC2_UNORM,
            DXGI_FORMAT_BC3_UNORM,
            DXGI_FORMAT_BC3_UNORM_SRGB,
            DXGI_FORMAT_BC5_UNORM,
            DXGI_FORMAT_BC7_UNORM,
            DXGI_FORMAT_BC7_UNORM_SRGB,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_B8G8R8A8_UNORM,
            DXGI_FORMAT_B8G8R8X8_UNORM,
            DXGI_FORMAT_R8G8_UNORM,
            DXGI_FORMAT_R10G10B10A2_UNORM,
        ] {
            assert!(gray_fits(fmt.0 as u32), "expected gray_fits for fmt {}", fmt.0);
        }
        // Data, HDR, mask, depth, and signed normal formats stay null `(0,0,0,0)`.
        for fmt in [
            DXGI_FORMAT_R32_FLOAT,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            DXGI_FORMAT_R11G11B10_FLOAT,
            DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
            DXGI_FORMAT_BC6H_UF16,
            DXGI_FORMAT_BC6H_SF16,
            DXGI_FORMAT_R16_UNORM,
            DXGI_FORMAT_R8_TYPELESS,
            DXGI_FORMAT_R8_UNORM,
            DXGI_FORMAT_A8_UNORM,
            DXGI_FORMAT_BC4_TYPELESS,
            DXGI_FORMAT_BC4_UNORM,
            DXGI_FORMAT_D32_FLOAT,
            DXGI_FORMAT_R8G8_SNORM,
            DXGI_FORMAT_BC5_SNORM,
        ] {
            assert!(!gray_fits(fmt.0 as u32), "expected !gray_fits for fmt {}", fmt.0);
        }

        // Non-alpha formats force A=1.0 in Shader4ComponentMapping (matching hardware SRV semantics);
        // alpha-capable formats use default mapping so they read standin_texel's alpha (0x00 default).
        const FORCE_A1: u32 = (D3D12_SHADER_COMPONENT_MAPPING_FROM_MEMORY_COMPONENT_0.0 as u32)
            | ((D3D12_SHADER_COMPONENT_MAPPING_FROM_MEMORY_COMPONENT_1.0 as u32) << 3)
            | ((D3D12_SHADER_COMPONENT_MAPPING_FROM_MEMORY_COMPONENT_2.0 as u32) << 6)
            | ((D3D12_SHADER_COMPONENT_MAPPING_FORCE_VALUE_1.0 as u32) << 9)
            | (1 << 12);
        assert_eq!(FORCE_A1, 6792);
        for fmt in [
            DXGI_FORMAT_BC5_TYPELESS,
            DXGI_FORMAT_BC5_UNORM,
            DXGI_FORMAT_R8G8_TYPELESS,
            DXGI_FORMAT_R8G8_UNORM,
            DXGI_FORMAT_B8G8R8X8_TYPELESS,
            DXGI_FORMAT_B8G8R8X8_UNORM,
            DXGI_FORMAT_B8G8R8X8_UNORM_SRGB,
            DXGI_FORMAT_B5G6R5_UNORM,
        ] {
            assert!(format_without_alpha(fmt.0 as u32), "expected no-alpha for fmt {}", fmt.0);
            assert_eq!(standin_component_mapping(fmt.0 as u32), FORCE_A1);
        }
        for fmt in [
            DXGI_FORMAT_UNKNOWN,
            DXGI_FORMAT_BC1_UNORM,
            DXGI_FORMAT_BC2_UNORM,
            DXGI_FORMAT_BC3_UNORM,
            DXGI_FORMAT_BC3_UNORM_SRGB,
            DXGI_FORMAT_BC7_UNORM,
            DXGI_FORMAT_BC7_UNORM_SRGB,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_B8G8R8A8_UNORM,
            DXGI_FORMAT_R10G10B10A2_UNORM,
            DXGI_FORMAT_R16G16B16A16_UNORM,
            DXGI_FORMAT_B5G5R5A1_UNORM,
            DXGI_FORMAT_B4G4R4A4_UNORM,
        ] {
            assert!(!format_without_alpha(fmt.0 as u32), "expected alpha-capable for fmt {}", fmt.0);
            assert_eq!(standin_component_mapping(fmt.0 as u32), D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING);
        }

        let placed = |addr: u64, kind| {
            let mut resource = [0u32; 14];
            resource[0] = kind;
            let mut desc = [0u32; 16];
            desc[10] = addr as u32;
            desc[11] = (addr >> 32) as u32;
            View::Placed(false, resource, desc)
        };
        assert!(waits_gray(&placed(0x12_3456_0000, 3)));
        assert!(!waits_gray(&placed(0, 3)));
        assert!(!waits_gray(&placed(0x12_3456_0000, 1)));
        assert!(!waits_gray(&View::Shader(0, None)));
        assert!(!waits_gray(&View::Constant(0x1000, 256)));
    }

    /// Memory past the levels a slot's view shows is not its texture's.
    #[test]
    fn a_view_of_smaller_levels_is_not_told_of_memory_past_them() {
        let mut spans = Spans::default();
        spans.note(1, 0x10000, 0x50000, true);
        spans.shows(1, 3, 0x12000);
        spans.note(2, 0x10000, 0x50000, true);
        spans.shows(2, 0, 0x50000);
        assert_eq!(spans.slots_holding(0x11000, 0x11800), vec![1, 2]);
        assert_eq!(spans.slots_holding(0x20000, 0x21000), vec![2]);
        assert_eq!(spans.slots_in(0x20000, 0x21000), vec![2]);
        spans.forget(2);
        assert!(spans.slots_in(0x20000, 0x21000).is_empty());
        assert_eq!(spans.slots_in(0x0, 0x10001), vec![1]);
    }

    /// A texture filled with less than was mapped is looked at again, but
    /// not for ever: memory that is shown and cannot be read ends it, and a
    /// filling that got everything starts the count anew.
    #[test]
    fn a_short_filling_is_looked_at_again_a_few_times() {
        // An address no other test names.
        let start = 0x7fee_1234_0000u64;
        let pending = || super::SHORT.lock().unwrap().0.remove(&start);
        for _ in 0..super::SHORT_IN_A_ROW {
            super::read_short(start);
            assert!(pending());
        }
        super::read_short(start);
        assert!(!pending());
        super::read_all(start);
        super::read_short(start);
        assert!(pending());
        super::read_all(start);
    }

    /// A null texture UAV keeps the title's dimension (3D for the world's
    /// wind field), and is 2D when the title names none.
    #[test]
    fn null_uavs_keep_the_titles_dimension() {
        let d = null_uav_desc(Some(8));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE3D);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture3D.WSize }, u32::MAX);
        let d = null_uav_desc(Some(5));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE2DARRAY);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture2DArray.ArraySize }, 1);
        let dimension = |d| null_uav_desc(d).ViewDimension;
        assert_eq!(dimension(Some(2)), D3D12_UAV_DIMENSION_TEXTURE1D);
        assert_eq!(dimension(Some(4)), D3D12_UAV_DIMENSION_TEXTURE2D);
        assert_eq!(dimension(None), D3D12_UAV_DIMENSION_TEXTURE2D);
        // Multisampled UAVs need a cap; they stay 2D.
        assert_eq!(dimension(Some(6)), D3D12_UAV_DIMENSION_TEXTURE2D);
    }

    /// What the texture code asks of the spans (levels on demand): where
    /// the next texture starts inside a span, the lowest level a view of a
    /// texture shows, and a texture's slots.
    #[test]
    fn spans_say_the_next_start_and_the_lowest_level_viewed() {
        let mut spans = Spans::default();
        // A 512x512 texture of 0x56000 bytes viewed from levels 3 and 1,
        // and the next one 0x6000 after it (run 188).
        spans.note(1, 0x1_0000, 0x1_0000 + 0x5_6000, true);
        spans.shows(1, 3, u64::MAX);
        spans.note(2, 0x1_0000, 0x1_0000 + 0x5_6000, true);
        spans.shows(2, 1, u64::MAX);
        spans.note(3, 0x1_6000, 0x1_6000 + 0x5_6000, true);
        assert_eq!(spans.next_start(0x1_0000, 0x1_0000 + 0x5_6000), Some(0x1_6000));
        assert_eq!(spans.next_start(0x1_6000, 0x1_6000 + 0x5_6000), None);
        assert_eq!(spans.first_viewed(0x1_0000), Some(1));
        assert_eq!(spans.first_viewed(0x1_6000), None);
        assert_eq!(spans.slots_at(0x1_0000), vec![1, 2]);
        // The view from level 1 goes: the texture is viewed from level 3.
        spans.forget(2);
        assert_eq!(spans.first_viewed(0x1_0000), Some(3));
    }

    /// Views of one placed texture are told from views of others by the
    /// address and the resource description, not by what they show.
    #[test]
    fn views_of_one_placed_texture_are_told_by_address_and_description() {
        let texture = [3, 0, 0, 0, 512, 0, 512, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let view = |resource: [u32; 14], first_mip: u32, address: u32| {
            let mut desc = [0u32; 16];
            (desc[0], desc[1], desc[4], desc[5], desc[10], desc[11]) = (98, 4, first_mip, 8 - first_mip, address, 0xb);
            View::Placed(false, resource, desc)
        };
        let low = view(texture, 3, 0x1000_0000);
        // more mips of the same texture
        assert!(same_placed_texture(&low, &view(texture, 0, 0x1000_0000)));
        // another address, another description, a buffer, an unordered view
        assert!(!same_placed_texture(&low, &view(texture, 3, 0x2000_0000)));
        let mut wider = texture;
        wider[4] = 1024;
        assert!(!same_placed_texture(&low, &view(wider, 3, 0x1000_0000)));
        let mut buffer = texture;
        buffer[0] = 1;
        assert!(!same_placed_texture(&view(buffer, 3, 0x1000_0000), &view(buffer, 3, 0x1000_0000)));
        let View::Placed(_, resource, desc) = low.clone() else { unreachable!() };
        assert!(!same_placed_texture(&low, &View::Placed(true, resource, desc)));
        assert!(!same_placed_texture(&low, &View::Shader(0, None)));
    }

    #[test]
    fn ranges_that_touch_are_one() {
        let mut ranges = vec![(40, 50), (30, 40), (35, 40), (10, 20), (45, 60), (60, 61), (1, 1)];
        join(&mut ranges);
        assert_eq!(ranges, [(1, 1), (10, 20), (30, 61)]);
        join(&mut ranges);
        assert_eq!(ranges.len(), 3);
    }

    /// Typed buffer views of integer formats are marked in the table of
    /// strides; float, normalized, raw and structured ones are not.
    #[test]
    fn integer_typed_buffer_views_are_marked_in_the_table_of_strides() {
        use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
        // Format, dimension (buffer), first element, count, stride, counter, flags.
        let uav = |format, stride, flags| View::Unordered(0, 0, Some([format, 1, 0, 0, 64, stride, 0, 0, flags, 0]));
        assert_eq!(view_kind(&uav(12, 0, 0)), VIEW_INTEGER, "R16G16B16A16_UINT");
        assert_eq!(view_kind(&uav(59, 0, 0)), VIEW_INTEGER | VIEW_SIGNED, "R16_SINT");
        assert_eq!(view_kind(&uav(10, 0, 0)), 0, "R16G16B16A16_FLOAT");
        assert_eq!(view_kind(&uav(58, 0, 0)), 0, "R16_SNORM");
        assert_eq!(view_kind(&uav(39, 0, 1)), 0, "raw");
        assert_eq!(view_kind(&uav(0, 16, 0)), 0, "structured");
        assert_eq!(view_stride(&uav(12, 0, 0)), Some(8));
    }

    /// What may stand for a texture that is not there yet: one of its kind in
    /// another place or size; another one only if asked; nothing a shader
    /// cannot read in its place.
    #[test]
    fn a_slot_shows_on_what_can_stand_for_its_new_texture() {
        let texture = [3, 0, 0, 0, 512, 0, 256, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let view = |resource: [u32; 14], format: u32, dimension: u32, address: u32| {
            let mut desc = [0u32; 16];
            (desc[0], desc[1], desc[10], desc[11]) = (format, dimension, address, 0xb);
            View::Placed(false, resource, desc)
        };
        let old = view(texture, 98, 4, 0x1000_0000);
        let mut twice = texture;
        (twice[4], twice[6], twice[7]) = (1024, 512, 0x9_0001);
        let mut square = texture;
        square[6] = 512;
        let mut buffer = texture;
        buffer[0] = 1;
        assert_eq!(kin(&old, &view(texture, 98, 4, 0x1000_0000)), Kin::Same);
        assert_eq!(kin(&old, &view(texture, 98, 4, 0x2000_0000)), Kin::Moved);
        assert_eq!(kin(&old, &view(twice, 98, 4, 0x2000_0000)), Kin::Sized);
        assert_eq!(kin(&old, &view(square, 98, 4, 0x2000_0000)), Kin::Other);
        assert_eq!(kin(&old, &view(twice, 83, 4, 0x2000_0000)), Kin::Other);
        assert_eq!(kin(&old, &view(texture, 98, 9, 0x2000_0000)), Kin::None);
        assert_eq!(kin(&old, &view(buffer, 98, 1, 0x2000_0000)), Kin::None);
        for (kin, kept) in [(Kin::Same, [true; 3]), (Kin::Moved, [false, true, true]), (Kin::Sized, [false, true, true]), (Kin::Other, [false, false, true]), (Kin::None, [false; 3])] {
            assert_eq!([0, 1, 2].map(|keep| kin.kept(keep)), kept, "{kin:?}");
        }
    }

    /// A constant buffer view larger than the host takes is cut to what it
    /// takes: the device, which such a view removes, stays.
    #[test]
    fn an_oversized_constant_buffer_view_leaves_the_device_alive() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        // SAFETY: a plain device query.
        let alive = || unsafe { host.device.GetDeviceRemovedReason() }.is_ok();
        // Made first: an allocation that fails on a removed device must not
        // end the test early.
        let (buffer, _) = host.upload_buffer(1 << 20).expect("an upload buffer");
        let memory = vec![0u8; 2 << 20];
        let at = (memory.as_ptr() as u64).next_multiple_of(64 << 10);
        for size in [969_472u32, 896_256] {
            assert!(make(&View::Constant(at, size), heap.cpu(0)).is_some());
            assert!(alive(), "a view of {size} bytes");
        }
        // SAFETY: a live upload buffer.
        heap.constant_at(1, &buffer, unsafe { buffer.GetGPUVirtualAddress() }, 969_472);
        assert!(alive(), "a view of the list's own memory");
        assert_eq!(constant_bytes(480), 512);
        assert_eq!(constant_bytes(64 << 10), 64 << 10);
        assert_eq!(constant_bytes(u32::MAX), 64 << 10);
    }

    /// A null 3D UAV made on the real device leaves it alive.
    #[test]
    fn null_3d_uav_is_accepted_by_the_device() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let view = View::Unordered(0, 0, Some([28, 8, 0, 0, 0, 0, 0, 0, 0, 0]));
        null_for(&view, heap.cpu(0));
        // SAFETY: a plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    /// Dynamic slots stay taken until given back, and runs do not wrap.
    #[test]
    fn a_structured_view_made_raw_passes_the_host_check() {
        // 100 elements of 20 bytes from element 8, in a copy that starts 32
        // bytes before the view's memory: bytes 192..2192.
        let (first, count) = raw_window(32, 8, 100, 20).unwrap();
        assert_eq!((first, count), (48, 500));
        assert!(buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, 4096));
        // the format a raw view must name; the structured one's is refused
        assert!(!buffer_view_ok(DXGI_FORMAT_UNKNOWN, first, count, 0, true, 4096));
        // past the buffer, not on 16 bytes, no elements
        assert!(!buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, 2000));
        assert!(raw_window(4, 0, 100, 20).is_none());
        assert!(!buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, 0, 0, 0, true, 4096));
        // a structured view the host takes as it is
        assert!(buffer_view_ok(DXGI_FORMAT_UNKNOWN, 1, 10, 12, false, 4096));
    }

    /// The raw twin of a view shows the same bytes: typed and structured ones
    /// that begin on 16 bytes, whole dwords, none past the buffer.
    #[test]
    fn raw_twins_show_the_views_bytes() {
        let (u16s, u32s, none) = (DXGI_FORMAT(57), DXGI_FORMAT(42), DXGI_FORMAT_UNKNOWN);
        assert_eq!(twin_window(u32s, 4, 10, 0, false, 4096), Some((4, 10, 0)));
        assert_eq!(twin_window(u16s, 8, 7, 0, false, 4096), Some((4, 4, 0)));
        // the last dword would reach past the buffer
        assert_eq!(twin_window(u16s, 8, 7, 0, false, 30), Some((4, 3, 0)));
        assert_eq!(twin_window(none, 2, 3, 24, false, 4096), Some((12, 18, 0)));
        assert_eq!(twin_window(DXGI_FORMAT_R32_TYPELESS, 8, 5, 0, true, 4096), Some((8, 5, 0)));
        // where no raw view begins: from the 16 bytes below
        assert_eq!(twin_window(none, 1, 3, 24, false, 4096), Some((4, 20, 8)));
        assert_eq!(twin_window(u32s, 1, 10, 0, false, 4096), Some((0, 11, 4)));
        assert_eq!(twin_window(u32s, 1, 10, 0, false, 4), None);
    }

    /// What a slot is made as is made beside the heap and copied in whole: the
    /// slot's descriptor is the one the view has, and each thread makes its
    /// own.
    #[test]
    fn views_are_made_beside_the_heap_and_copied_in() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let (Some(a), Some(b)) = (staged(false, 0), staged(false, 1)) else {
            return;
        };
        assert_ne!(a.ptr, b.ptr);
        assert_ne!(Some(a.ptr), std::thread::spawn(|| staged(false, 0).map(|h| h.ptr)).join().unwrap());
        let (buffer, _) = host.shared_buffer(1 << 16).unwrap();
        let index = heap.dynamic(1).unwrap();
        let bytes = |at: D3D12_CPU_DESCRIPTOR_HANDLE| {
            let mut bytes = [0u8; 32];
            crate::host::read_into(at.ptr as *const u8, &mut bytes).then_some(bytes)
        };
        heap.raw_at(index, &buffer, 64, 1024);
        let (slot, beside) = (bytes(heap.cpu(index)), bytes(staged(false, 0).unwrap()));
        assert_eq!(slot, beside, "copied as it was made");
        heap.null_raw_at(index);
        assert_ne!(bytes(heap.cpu(index)), slot, "another view since");
        // SAFETY: a plain query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    /// A raw view moved on by some dwords says so in its descriptor, on a
    /// card whose descriptors are what we take them for; on another nothing
    /// is changed.
    #[test]
    fn a_raw_view_is_moved_only_where_its_descriptor_says_where_it_is() {
        let (Some(host), Some(at)) = (host(), staged(false, 1)) else {
            return; // no host GPU here
        };
        let (buffer, _) = host.shared_buffer(1 << 16).unwrap();
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: 8,
                    NumElements: 100,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: this thread's slot, a live buffer.
        let start = unsafe {
            host.device.CreateShaderResourceView(&buffer, Some(&desc), at);
            buffer.GetGPUVirtualAddress() + 32
        };
        let words = || {
            let mut bytes = [0u8; 32];
            assert!(crate::host::read_into(at.ptr as *const u8, &mut bytes));
            bytes
        };
        let before = words();
        assert!(!move_raw(at, start + 16, 400, 8), "another address");
        assert!(!move_raw(at, start, 404, 8), "another size");
        assert!(!move_raw(at, start, 400, 400), "nothing left");
        assert_eq!(words(), before);
        if move_raw(at, start, 400, 8) {
            let moved = words();
            assert_eq!(moved[..8], (start + 8).to_le_bytes());
            assert_eq!(moved[8..12], 392u32.to_le_bytes());
            assert_eq!(moved[12..], before[12..]);
        } else {
            assert_eq!(words(), before);
        }
    }

    /// Views that begin where no host view can: raw ones off 16 bytes,
    /// structured ones off their elements (and off 16 bytes, where they are
    /// made raw), typed ones off theirs.
    #[test]
    fn views_off_their_elements_are_told() {
        // the colour table bakes' parameter block: raw, 8 bytes into its window
        assert!(off_elements(8, 0, true, 4));
        assert!(!off_elements(0, 0, true, 4));
        assert!(!off_elements(48, 0, true, 4));
        // 456-byte elements: at one of them, on 16 bytes, at neither
        assert!(!off_elements(456, 456, false, 0));
        assert!(!off_elements(32, 456, false, 0));
        assert!(off_elements(100, 456, false, 0));
        // A typed view of 12-byte elements on 16 bytes and not on an element.
        assert!(off_elements(23_702_896, 0, false, 12));
        assert!(!off_elements(48, 0, false, 12));
        assert!(!off_elements(12, 0, false, 4));
        assert!(off_elements(12, 0, false, 8));
    }

    /// Such a view is made on a copy of its own bytes, and that copy is the one
    /// brought up to date for it; another's is its buffer's.
    #[test]
    fn views_off_their_elements_get_a_copy_of_their_bytes() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let memory = vec![0u64; 1 << 13];
        let start = (memory.as_ptr() as u64).next_multiple_of(4096);
        // SAFETY: a plain CPU-side heap of one view.
        let cpu: ID3D12DescriptorHeap = unsafe {
            host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                ..Default::default()
            })
        }
        .unwrap();
        // SAFETY: a live heap.
        let at = unsafe { cpu.GetCPUDescriptorHandleForHeapStart() };
        // Memory placed at `address`, seen as the title passes it: raw, 32
        // dwords, or four 456-byte elements.
        let view = |address: u64, raw: bool| {
            let resource: [u32; 14] = [1, 0, 0, 0, 4 * 456, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
            let mut desc = [0u32; 16];
            let words = if raw {
                [39, 1, 5768, 0, 0, 0, 32, 0, 1, 0]
            } else {
                [0, 1, 5768, 0, 0, 0, 4, 456, 0, 0]
            };
            desc[..10].copy_from_slice(&words);
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, resource, desc)
        };
        let width = |v: &View| {
            let made = make(v, at).expect("a view").expect("a buffer");
            // SAFETY: a live buffer.
            unsafe { made.resource.GetDesc() }.Width
        };
        for (off, raw, len) in [(8, true, 128u64), (8, false, 4 * 456)] {
            let v = view(start + off, raw);
            assert_eq!(width(&v), len.next_multiple_of(256));
            let (copy, address, bytes) = buffer_copy(&v).unwrap();
            assert_eq!((copy.span(), address, bytes), ((start + off, len), start + off, len));
        }
        for (off, raw) in [(16, true), (32, false)] {
            let v = view(start + off, raw);
            let (copy, ..) = buffer_copy(&v).unwrap();
            assert_ne!(copy.span().0, start + off, "its buffer's copy");
            // SAFETY: a live buffer.
            assert_eq!(width(&v), unsafe { copy.buffer.GetDesc() }.Width);
        }
    }

    /// The queue of textures picked by index serves the slots looked at
    /// before first, then the newest write and the oldest in turns; a
    /// slot whose memory is not there is looked at again after
    /// 1, 2, 4 frames up to the limit; and what the pass reports about a
    /// slot written again meanwhile is dropped.
    #[test]
    fn the_texture_queue_serves_the_newest_writes_first() {
        let mut q = TextureQueue::default();
        // Slots 10..18 written in frames 1..9, slot 5 last.
        for i in 0..8u32 {
            q.written(10 + i, u64::from(i) + 1, 0, false);
        }
        q.written(5, 9, 0, false);
        let order: Vec<u32> = q.due(9, 100).into_iter().map(|d| d.0).collect();
        // newest, oldest, newest, oldest, and so on
        assert_eq!(order, [5, 10, 17, 11, 16, 12, 15, 13, 14]);
        assert_eq!(q.due(9, 2).len(), 2);
        assert_eq!(q.census(9), [9, 9, 0, 0, 8, 0]);
        // Slot 17's memory is not mapped: again next frame, then in 2, 4, 4.
        let write = |q: &TextureQueue, index: u32| q.due(u64::MAX, 100).iter().find(|d| d.0 == index).unwrap().1;
        let w17 = write(&q, 17);
        let mut frame = 9;
        for wait in [1, 2, 4, 4] {
            q.later(17, w17, frame, 4);
            assert!(!q.due(frame + wait - 1, 100).iter().any(|d| d.0 == 17));
            frame += wait;
            // Due again, and ahead of every slot never looked at.
            assert_eq!(q.due(frame, 100)[0].0, 17);
        }
        assert_eq!(q.census(9)[2], 1);
        // The census made with the slots due is the census.
        for at in [0, 9, frame, u64::MAX] {
            assert_eq!(q.due_and_census(at).1, q.census(at));
        }
        q.done(17, w17);
        assert!(!q.due(u64::MAX, 100).iter().any(|d| d.0 == 17));
        // Uploaded with part of its memory there: kept, with what was there.
        let w16 = write(&q, 16);
        q.partly(16, w16, 12, 4096);
        assert_eq!(q.mapped(16), 4096);
        assert_eq!(q.due(12, 100)[0].0, 16);
        // The title writes slot 16 again while the pass works on it: what
        // the pass then says about the old write changes nothing.
        q.written(16, 13, 0, false);
        q.done(16, w16);
        q.later(16, w16, 13, 4);
        assert_eq!(q.mapped(16), 0);
        assert_eq!(q.due(13, 100)[0].0, 16);
        // A draw that makes the host slot (`seen`) keeps what the queue knows,
        let w15 = write(&q, 15);
        q.partly(15, w15, 20, 8192);
        q.written(15, 14, 0, true);
        assert_eq!(q.mapped(15), 8192);
        // and queues a slot the queue did not hold.
        q.written(99, 14, 0, true);
        assert!(q.due(14, 100).iter().any(|d| d.0 == 99));
        // A write due later (a table's slot) is not handed out before.
        q.written(98, 14, 16, false);
        assert!(!q.due(15, 100).iter().any(|d| d.0 == 98));
        assert!(q.due(16, 100).iter().any(|d| d.0 == 98));
    }

    /// A slot uploaded whole that waits for a look again is counted apart:
    /// not as waiting for its memory, and not as the oldest due slot.
    #[test]
    fn slots_waiting_for_a_look_again_are_not_waiting_for_their_memory() {
        let mut q = TextureQueue::default();
        q.written(1, 1, 0, false);
        q.written(2, 5, 0, false);
        let write = |q: &TextureQueue, index: u32| q.due(u64::MAX, 100).iter().find(|d| d.0 == index).unwrap().1;
        let (w1, w2) = (write(&q, 1), write(&q, 2));
        // Slot 1 uploaded whole at frame 10, looked at again from frame 14;
        // slot 2's memory not there at frame 10.
        q.recheck(1, w1, 14, (0x1_0000, 4096), 7, 0, 10);
        q.later(2, w2, 10, 4);
        let c = q.census(20);
        assert_eq!((c[2], c[5]), (1, 1));
        assert_eq!(c[4], 15, "the oldest is slot 2's write, not slot 1's");
        for at in [0, 12, 20] {
            assert_eq!(q.due_and_census(at).1, q.census(at));
        }
    }

    #[test]
    fn residency_changes_discard_whole_texture_fingerprints() {
        let mut q = TextureQueue::default();
        q.written(10, 1, 0, false);
        q.written(20, 1, 0, false);
        let write = |q: &TextureQueue, index: u32| q.due(u64::MAX, 100).iter().find(|d| d.0 == index).unwrap().1;
        let (w10, w20) = (write(&q, 10), write(&q, 20));
        q.recheck(10, w10, 8, (0x1000, 4096), 0xabc, 1, 5);
        assert_eq!(q.checked(10), Some((0x1000, 4096, 0xabc, 1, 5)));

        // A partial upload replaces the whole-upload recheck.
        q.partly(10, w10, 9, 8192);
        assert_eq!(q.mapped(10), 8192);
        assert_eq!(q.checked(10), None);
        let (due, known) = q.due_and_census(9).0.ordered(100);
        let pos = due.iter().position(|&(slot, _)| slot == 10).unwrap();
        assert_eq!(known[pos], None);

        // Moving a rechecked slot to `later` discards the stale fingerprint too.
        q.recheck(20, w20, 12, (0x2000, 1024), 99, 0, 5);
        assert!(q.checked(20).is_some());
        q.later(20, w20, 12, 4);
        assert_eq!(q.checked(20), None);
    }

    /// Slots held back for lack of room on the card are not handed out
    /// until their frame, keep their place, are not counted as waiting
    /// for their memory, and all come back at once when the card has room;
    /// a slot written again meanwhile is the title's new write.
    #[test]
    fn slots_held_for_lack_of_room_come_back_when_there_is_room() {
        let mut q = TextureQueue::default();
        for i in 0..4u32 {
            q.written(20 + i, 1, 0, false);
        }
        let due = q.due(1, 100);
        assert_eq!(due.len(), 4);
        // The card is full: slots 20 and 21 are held back until frame 101.
        for &(index, write) in due.iter().filter(|d| d.0 < 22) {
            q.hold(index, write, 101);
        }
        let now: Vec<u32> = q.due(2, 100).into_iter().map(|d| d.0).collect();
        assert!(!now.contains(&20) && !now.contains(&21));
        assert!(now.contains(&22) && now.contains(&23));
        assert_eq!(q.census(2)[2], 0, "held slots do not wait for their memory");
        // Due again at their frame, in the order they had.
        assert_eq!(q.due(101, 100), due);
        // Slot 21 is written again while held: due as written.
        q.written(21, 3, 0, false);
        assert!(q.due(3, 100).iter().any(|d| d.0 == 21));
        // Room again at frame 5: slot 20 is due at once, and only it was
        // still held as it was.
        assert_eq!(q.room(5), 1);
        assert!(q.due(5, 100).iter().any(|d| d.0 == 20));
        assert_eq!(q.room(6), 0);
    }

    /// Textures of which only the smallest levels are held, packed into
    /// one another's address range (the three of run 188: 0x2c000 bytes
    /// each at full size, their starts 0x2000 and 0x4000 apart): writing
    /// any of them, in any order and again, leaves the others.
    #[test]
    fn packed_neighbours_stay() {
        let mut spans = Spans::default();
        assert_eq!(spans.rule, Rule::Start);
        let at = 0xb_86bf_8000u64;
        let (a, b, c) = (at, at + 0x2000, at + 0x6000);
        assert!(spans.note(105_998, a, a + 0x2c000, true).is_empty());
        assert!(spans.note(106_004, b, b + 0x2c000, true).is_empty());
        assert!(spans.note(108_521, c, c + 0x2c000, true).is_empty());
        // The first written again (as a title does when levels arrive),
        // from another slot too: its span reaches over the other two.
        assert!(spans.note(7, a, a + 0x2c000, true).is_empty());
        assert!(spans.note(106_004, b, b + 0x2c000, true).is_empty());
        let mut all = spans.slots_in(0, u64::MAX);
        all.sort_unstable();
        assert_eq!(all, [7, 105_998, 106_004, 108_521]);
        // A draw makes a slot of the second texture: it is one of them.
        assert!(spans.note(9, b, b + 0x2c000, false).is_empty());
        assert_eq!(spans.by_slot.get(&9), Some(&b));
    }

    /// Small linear material lookup textures occupy less than a page.
    /// Their disjoint allocations must coexist even if their starts are
    /// closer than the tiled-texture 4 KiB exclusion range.
    #[test]
    fn small_linear_lookup_neighbours_stay() {
        let desc = [2u32, 0, 0, 0, 13, 0, 1, 0x1_0001, 29, 1, 0, 1, 0, 0];
        let mut spans = Spans::default();
        let bytes = spans.bytes(&desc).unwrap();
        assert_eq!(bytes, 256);
        let at = 0x1_0900;
        for (slot, offset) in [(1, 0), (2, 0x400), (3, 0x800)] {
            assert!(spans.note(slot, at + offset, at + offset + bytes, true).is_empty());
        }
        assert_eq!(spans.by_slot.len(), 3);
        // A second view of the middle lookup does not discard either neighbour.
        assert!(spans.note(4, at + 0x400, at + 0x400 + bytes, false).is_empty());
        assert_eq!(spans.by_slot.len(), 4);
        // Actual overlap still invalidates the old lookup and all its views.
        let mut stale = spans.note(5, at + 0x480, at + 0x680, true);
        stale.sort_unstable();
        assert_eq!(stale, [2, 4]);
        assert!(spans.by_slot.contains_key(&1) && spans.by_slot.contains_key(&3));
    }

    /// A texture written where another starts replaces it: at the same
    /// address with another length, or inside the block of its smallest
    /// levels. The packed neighbours of the one replaced stay.
    #[test]
    fn a_texture_written_at_the_start_of_another_replaces_it() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        // Another length from the same start: slot 1 is stale, slot 2 not.
        assert_eq!(spans.note(3, at, at + 0xb000, true), [1]);
        // A start inside the first 4 KiB of slot 3's texture: stale too.
        assert_eq!(spans.note(4, at + 0x800, at + 0x1800, true), [3]);
        // And the other way: a texture that starts just before one.
        assert_eq!(spans.note(5, at + 0x1800, at + 0x4800, true), [2]);
        let mut left = spans.slots_in(0, u64::MAX);
        left.sort_unstable();
        assert_eq!(left, [4, 5]);
        // Exactly 4 KiB apart: both there.
        assert!(spans.note(6, at + 0x2800, at + 0x3800, true).is_empty());
        // A draw's view that clashes is left out, and nothing is stale.
        assert!(spans.note(8, at + 0x900, at + 0x2900, false).is_empty());
        assert_eq!(spans.by_slot.get(&8), None);
        assert_eq!(spans.by_slot.len(), 3);
    }

    /// A slot written with another texture leaves its old span; the same
    /// view written again changes nothing.
    #[test]
    fn a_slot_rewritten_moves_to_its_new_span() {
        let mut spans = Spans::default();
        assert!(spans.note(1, 0x10000, 0x3c000, true).is_empty());
        assert!(spans.note(2, 0x12000, 0x3e000, true).is_empty());
        assert!(spans.note(1, 0x10000, 0x3c000, true).is_empty());
        assert_eq!(spans.slots_in(0x10000, 0x10001), [1]);
        // Slot 1 now views a texture far away.
        assert!(spans.note(1, 0x90000, 0x91000, true).is_empty());
        assert_eq!(spans.slots_in(0x10000, 0x10001), [] as [u32; 0]);
        assert_eq!(spans.slots_in(0x12000, 0x12001), [2]);
        assert_eq!(spans.slots_in(0x90000, 0x90001), [1]);
        spans.forget(1);
        spans.forget(2);
        assert!(spans.by_start.is_empty() && spans.by_slot.is_empty());
    }

    /// Memory the runtime maps, unmaps or writes names the textures that
    /// are there: among packed neighbours the one whose held levels the
    /// range lies in (it ends where the next one starts), and the ones
    /// that start inside the range.
    #[test]
    fn memory_changed_under_packed_neighbours_names_the_ones_there() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        assert!(spans.note(3, at + 0x6000, at + 0x32000, true).is_empty());
        // Inside the first one's held levels.
        assert_eq!(spans.slots_in(at + 0x1000, at + 0x2000), [1]);
        // Inside the second's: not the first, which ends where it starts.
        assert_eq!(spans.slots_in(at + 0x3000, at + 0x4000), [2]);
        // Past the last start: the last one.
        assert_eq!(spans.slots_in(at + 0x20000, at + 0x21000), [3]);
        // A range over all of them.
        assert_eq!(spans.slots_in(at, at + 0x8000), [1, 2, 3]);
        // Past the end of all: none.
        assert_eq!(spans.slots_in(at + 0x32000, at + 0x33000), [] as [u32; 0]);
    }

    /// A write names the textures that hold its bytes: the one that
    /// starts where the write starts, not the neighbour before it, whose
    /// held levels end there.
    #[test]
    fn a_write_at_the_start_of_a_packed_texture_names_it_alone() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        assert!(spans.note(3, at + 0x6000, at + 0x32000, true).is_empty());
        // A request that fills the second texture's held levels.
        assert_eq!(spans.slots_in(at + 0x2000, at + 0x6000), [1, 2]);
        assert_eq!(spans.slots_holding(at + 0x2000, at + 0x6000), [2]);
        // From inside the first one's held levels on: both.
        assert_eq!(spans.slots_holding(at + 0x1000, at + 0x3000), [1, 2]);
        // A whole 64 KiB page: every texture that starts in it.
        assert_eq!(spans.slots_holding(at, at + 0x10000), [1, 2, 3]);
        // Past the last start, the last one; past all, or no bytes, none.
        assert_eq!(spans.slots_holding(at + 0x20000, at + 0x21000), [3]);
        assert_eq!(spans.slots_holding(at + 0x32000, at + 0x33000), [] as [u32; 0]);
        assert_eq!(spans.slots_holding(at + 0x2000, at + 0x2000), [] as [u32; 0]);
    }

    /// A write behind the guards' back under a placed texture: a slot
    /// waiting for its first upload is left alone, one uploaded before is
    /// counted, and made due two frames on when that is asked for. (The
    /// ranges are handed over here, not through the list all heaps share.)
    #[test]
    fn a_page_write_makes_an_uploaded_texture_slot_due_when_asked() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        // 64x64 BC7, one mip, at an address no test and no title uses.
        let at = 0x7fed_0000_0000u64;
        let mut desc = [0u32; 16];
        (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
        let view = View::Placed(false, [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc);
        assert!(heap.note_buffer(1, Some(&view), false).is_empty());
        let written = [(at, at + 0x1000)];
        // Waiting for its first upload: held, not uploaded, nothing done.
        assert_eq!(heap.slots_written_under(&written, 50, true), [1, 0, 0]);
        let (queued, write) = heap.texture_slots_due(u64::MAX, 8).0[0];
        assert_eq!(queued, 1);
        heap.texture_slot_done(1, write, None);
        assert_eq!(slots(u64::MAX), []);
        // Uploaded and out of the queue. Memory elsewhere: nothing.
        assert_eq!(heap.slots_written_under(&[(at + 0x10_0000, at + 0x10_1000)], 60, true), [0, 0, 0]);
        // Under it, counted only: it stays out of the queue.
        assert_eq!(heap.slots_written_under(&written, 60, false), [1, 1, 0]);
        assert_eq!(slots(u64::MAX), []);
        // Under it, asked for: due two frames on, not before.
        assert_eq!(heap.slots_written_under(&written, 60, true), [1, 1, 1]);
        assert_eq!(slots(61), []);
        assert_eq!(slots(62), [1]);
    }

    /// `VICTORY_STALE_TEXTURES=0`: nothing is ever stale, and a view that
    /// overlaps others is left out of the spans, as before.
    #[test]
    fn never_stale_leaves_overlapping_views_out() {
        let mut spans = Spans { rule: Rule::Never, ..Default::default() };
        assert!(spans.note(1, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(2, 0x2000, 0x4000, true).is_empty());
        assert!(spans.note(3, 0x1000, 0x2000, true).is_empty());
        assert_eq!(spans.slots_in(0, u64::MAX), [1]);
    }

    /// The rule until run 188 (`VICTORY_STALE_TEXTURES=overlap`): a view
    /// written over memory that older views describe otherwise makes
    /// those stale; views of the same span are one texture's.
    #[test]
    fn a_newer_view_of_other_memory_makes_the_older_stale() {
        let mut spans = Spans { rule: Rule::Overlap, ..Default::default() };
        // Three textures side by side, the first in two slots.
        assert!(spans.note(1, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(2, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(3, 0x3000, 0x4000, true).is_empty());
        assert!(spans.note(4, 0x8000, 0x9000, true).is_empty());
        // The same slot written with the same span again: nothing changes.
        assert!(spans.note(2, 0x1000, 0x3000, true).is_empty());
        assert_eq!(spans.slots_in(0x2000, 0x3800), [1, 2, 3]);
        assert_eq!(spans.slots_in(0x4000, 0x8000), [] as [u32; 0]);
        // A draw makes a slot whose view overlaps them: left out, nothing stale.
        assert!(spans.note(9, 0x2000, 0x3800, false).is_empty());
        assert_eq!(spans.slots_in(0x2000, 0x3800), [1, 2, 3]);
        // The title writes a texture over the end of the first and all of
        // the second: their three slots are stale.
        let mut stale = spans.note(5, 0x2000, 0x4000, true);
        stale.sort_unstable();
        assert_eq!(stale, [1, 2, 3]);
        assert_eq!(spans.slots_in(0, u64::MAX), [5, 4]);
        // Another start in the same memory: stale in turn. Another length
        // from the same start too.
        assert_eq!(spans.note(6, 0x2800, 0x3000, true), [5]);
        assert_eq!(spans.note(7, 0x2800, 0x2c00, true), [6]);
        // A slot that moves to another texture leaves its span behind.
        assert!(spans.note(7, 0x8000, 0x9000, true).is_empty());
        assert_eq!(spans.slots_in(0x2800, 0x2c00), [] as [u32; 0]);
        assert_eq!(spans.slots_in(0x8000, 0x8001), [4, 7]);
        spans.forget(4);
        spans.forget(7);
        assert!(spans.by_start.is_empty() && spans.by_slot.is_empty());
    }

    #[test]
    fn remap_history_delivers_extended_ranges_and_detects_eviction() {
        let mut history = RemapQueue::new();
        assert!(!history.record(10, 20, 2));
        assert!(!history.record(20, 30, 2));
        let captured = history.latest;
        assert_eq!(history.snapshot(0), Some(vec![(10, 30)]));
        assert!(!history.record(30, 40, 2));
        assert_eq!(history.snapshot(captured), Some(vec![(30, 40)]));
        assert!(history.record(60, 70, 2));
        assert_eq!(history.snapshot(0), None);
        assert_eq!(history.snapshot(captured), Some(vec![(30, 40), (60, 70)]));
        assert_eq!(history.snapshot(history.latest), Some(Vec::new()));
        assert_eq!(history.ranges.len(), 2);
    }

    #[test]
    fn remap_history_compacts_unpublished_bursts_without_evicting() {
        // 1. Overlapping, identical, and descending-adjacent back-to-back writes
        //    coalesce in O(1) without growing the queue.
        let mut history = RemapQueue::new();
        assert!(!history.record(20, 30, 4));
        assert!(!history.record(10, 20, 4)); // descending-adjacent
        assert!(!history.record(15, 25, 4)); // interior duplicate
        assert_eq!(history.ranges.len(), 1);
        let first_snap = history.latest;
        assert_eq!(history.snapshot(0), Some(vec![(10, 30)]));

        // 2. Interleaved multi-threaded bursts over the same two spans compact
        //    on overflow without evicting the already-published entry `(10, 30)`.
        for _ in 0..20 {
            assert!(!history.record(100, 200, 4));
            assert!(!history.record(300, 400, 4));
            assert!(!history.record(150, 250, 4));
        }
        assert_eq!(history.evicted, 0, "compacting unpublished tail must not evict");
        // Earlier cursor still sees published `(10, 30)` plus compacted unpublished spans.
        let mut from_zero = history.snapshot(0).expect("must not evict");
        join(&mut from_zero);
        assert_eq!(from_zero, vec![(10, 30), (100, 250), (300, 400)]);
        // Cursor that already saw `first_snap` gets only the compacted unpublished spans.
        let mut from_snap = history.snapshot(first_snap).expect("must not evict");
        join(&mut from_snap);
        assert_eq!(from_snap, vec![(100, 250), (300, 400)]);

        // 3. Truly exceeding `limit` with disjoint spans still sets `evicted`
        //    and signals overflow (`None` for lagged cursors).
        let mut small = RemapQueue::new();
        assert!(!small.record(10, 20, 2));
        assert!(!small.record(30, 40, 2));
        assert!(small.record(50, 60, 2));
        assert_eq!(small.snapshot(0), None);
        assert_eq!(small.ranges.len(), 2);
    }

    #[test]
    fn refresh_remapped_advances_cursor_when_no_slots_match() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return;
        };
        let at = 0x7fec_0000_0000u64;
        let mut desc = [0u32; 16];
        (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
        let view = View::Placed(false, [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc);
        assert!(heap.note_buffer(1, Some(&view), false).is_empty());
        let (_, write) = heap.texture_slots_due(u64::MAX, 8).0[0];
        heap.texture_slot_done(1, write, None);

        let history = Mutex::new(RemapQueue::new());
        *heap.remap_cursor.lock().unwrap() = 0;
        // Record unrelated ranges that do not touch slot 1 -> `slots.is_empty()`.
        {
            let mut q = history.lock().unwrap();
            assert!(!q.record(at + 0x10_0000, at + 0x10_1000, 2));
            assert!(!q.record(at + 0x20_0000, at + 0x20_1000, 2));
        }
        assert_eq!(heap.refresh_remapped(&history, 10), 0);
        // Cursor must have advanced even though 0 slots matched!
        let cursor_after = *heap.remap_cursor.lock().unwrap();
        assert_eq!(cursor_after, history.lock().unwrap().latest);
        // Now push one more unrelated range so the oldest entry is evicted.
        // Because `cursor_after` advanced past the evicted entry, `refresh_remapped`
        // must NOT trigger a spurious full-heap rescan that marks slot 1 due.
        {
            let mut q = history.lock().unwrap();
            assert!(q.record(at + 0x30_0000, at + 0x30_1000, 2));
        }
        assert_eq!(heap.refresh_remapped(&history, 11), 0);
        assert!(heap.texture_slots_due(12, 8).0.is_empty(), "slot 1 must not be spuriously rescanned");
    }

    /// Memory the runtime maps under a slot's texture makes the slot due
    /// again from the next frame; a stale slot leaves the queue.
    #[test]
    fn remapped_memory_makes_its_texture_slots_due() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let other = HostHeap::new(false, 8).expect("second view heap");
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        // 64x64 BC7, one mip, at an address no test and no title uses.
        let at = 0x7fee_0000_0000u64;
        let view = |address: u64, width: u32| {
            let mut desc = [0u32; 16];
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, [3, 0, 0, 0, width, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc)
        };
        let len = crate::resource::placed_bytes(&[3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0]).unwrap();
        assert!(heap.note_buffer(1, Some(&view(at, 64)), false).is_empty());
        let (queued, write) = heap.texture_slots_due(u64::MAX, 8).0[0];
        assert_eq!(queued, 1);
        heap.texture_slot_done(1, write, None);
        assert_eq!(slots(u64::MAX), []);
        assert!(other.note_buffer(3, Some(&view(at, 64)), false).is_empty());
        let (queued, write) = other.texture_slots_due(u64::MAX, 8).0[0];
        assert_eq!(queued, 3);
        other.texture_slot_done(3, write, None);
        // Memory elsewhere: nothing. Under the texture: due from the next frame.
        remapped((at + 2 * len) as usize, 0x1000);
        remapped(at as usize, 0x1000);
        assert_eq!(heap.texture_slots_remapped(50), 1);
        assert_eq!(other.texture_slots_remapped(50), 1);
        assert!(other.texture_slots_due(50, 8).0.is_empty());
        assert_eq!(other.texture_slots_due(51, 8).0[0].0, 3);
        assert_eq!(other.texture_slots_remapped(51), 0);
        assert_eq!(slots(50), []);
        assert_eq!(slots(51), [1]);
        heap.texture_slot_done(1, heap.texture_slots_due(51, 8).0[0].1, None);
        other.tabled_in(3, true, 51);
        assert!(other.note_buffer(4, Some(&view(at - 4 * len, 64)), false).is_empty());
        other.texture_slot_done(4, other.texture_slots_due(u64::MAX, 8).0[0].1, None);
        // Lose the relevant range behind a burst in a small, isolated history.
        let history = Mutex::new(RemapQueue::new());
        *heap.remap_cursor.lock().unwrap() = 0;
        *other.remap_cursor.lock().unwrap() = 0;
        {
            let mut ranges = history.lock().unwrap();
            ranges.record(at, at + 0x1000, 2);
            ranges.record(at + 4 * len, at + 4 * len + 0x1000, 2);
            ranges.record(at + 8 * len, at + 8 * len + 0x1000, 2);
        }
        // Both heaps catch up once. A draw-table-owned slot still waits for
        // its draw, even when its heap has to rescan all placed slots.
        assert_eq!(other.refresh_remapped(&history, 52), 1);
        assert_eq!(heap.refresh_remapped(&history, 52), 1);
        assert_eq!(other.refresh_remapped(&history, 53), 0);
        assert_eq!(other.texture_slots_due(53, 8).0[0].0, 4);
        assert_eq!(heap.refresh_remapped(&history, 53), 0);
        assert_eq!(slots(53), [1]);
        // A wider texture written at the same address: slot 1 is stale.
        assert_eq!(heap.note_buffer(2, Some(&view(at, 128)), false), [(1, 0)]);
        assert_eq!(slots(u64::MAX), [2]);
    }

    /// A write of no placed texture view forgets the slot in the spans
    /// whether it goes by their lock or not (`spans_quick`): slots that are
    /// in them stay marked, also one another's view made stale.
    #[test]
    fn writes_of_other_views_leave_the_spans_as_under_their_lock() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let marked = |slot: u32| heap.spanned.all(|_| true).contains(&slot);
        let at = 0x7fed_0000_0000u64;
        let view = |address: u64, width: u32| {
            let mut desc = [0u32; 16];
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, [3, 0, 0, 0, width, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc)
        };
        assert!(heap.note_buffer(1, Some(&view(at, 64)), false).is_empty());
        assert!(marked(1) && !marked(2));
        // Slot 1 made stale by slot 2: out of `by_slot`, still in `first`.
        assert_eq!(heap.note_buffer(2, Some(&view(at, 128)), false), [(1, 0)]);
        assert!(marked(1) && marked(2));
        assert!(heap.placed.lock().unwrap().first.contains_key(&1));
        // Written with no view: forgotten, under the lock, and unmarked.
        assert!(heap.note_buffer(1, None, false).is_empty());
        assert!(!marked(1) && !heap.placed.lock().unwrap().first.contains_key(&1));
        // A slot never in the spans: nothing there to change.
        assert!(heap.note_buffer(3, None, false).is_empty());
        assert!(heap.note_buffer(2, None, false).is_empty());
        let spans = heap.placed.lock().unwrap();
        assert!(spans.by_slot.is_empty() && spans.by_start.is_empty() && spans.first.is_empty());
        assert!(heap.spanned.all(|_| true).is_empty());
    }

    #[test]
    fn spans_quick_defaults_on_and_honors_zero_override() {
        use std::ffi::OsStr;
        assert!(parse_spans_quick(None));
        assert!(parse_spans_quick(Some(OsStr::new("1"))));
        assert!(parse_spans_quick(Some(OsStr::new(""))));
        assert!(!parse_spans_quick(Some(OsStr::new("0"))));
    }

    #[test]
    fn a_set_of_slots_holds_what_was_put_in() {
        let set = Slots::new(200);
        for slot in [199, 0, 64, 63, 130, 64] {
            set.put(slot);
        }
        assert_eq!(set.all(|_| true), [0, 63, 64, 130, 199]);
        assert_eq!(set.all(|slot| slot % 2 == 0), [0, 64, 130]);
        assert!(set.remove(64) && !set.remove(64) && !set.remove(5));
        assert_eq!(set.take(), [0, 63, 130, 199]);
        assert!(set.take().is_empty());
    }

    /// A slot a draw read through a table leaves the queue; the title's
    /// next write of it waits for its draw, and is due after the grace
    /// frames if none reads it.
    #[test]
    fn slots_read_through_tables_leave_the_texture_queue() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let frame = 100;
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        let texture = View::Placed(false, [3, 0, 0, 0, 4, 0, 4, 0x1_0001, 28, 1, 0, 0x105, 0, 0], [0; 16]);
        assert!(is_texture_view(&texture));
        heap.queue_texture(2, true, false, frame);
        heap.queue_texture(3, true, false, frame);
        assert_eq!(slots(frame), [3, 2]);
        heap.tabled_in(3, true, frame);
        assert_eq!(slots(frame), [2]);
        // Made in place by the draw that read it: still out.
        heap.queue_texture(3, true, true, frame);
        assert_eq!(slots(frame), [2]);
        // Written again in the next frame: due once the grace frames have
        // passed without a draw that reads it.
        heap.queue_texture(3, true, false, frame + 1);
        assert_eq!(slots(frame + TABLED_GRACE), [2]);
        assert_eq!(slots(frame + 1 + TABLED_GRACE), [3, 2]);
        // The draw comes after all: out again.
        heap.tabled_in(3, true, frame + 1);
        assert_eq!(slots(u64::MAX), [2]);
        // A slot of a table no draw read stays queued; its next write waits.
        heap.tabled_in(2, false, frame + 1);
        assert_eq!(slots(frame + 1), [2]);
        heap.queue_texture(2, true, false, frame + 2);
        assert_eq!(slots(frame + 2), []);
        // Long after the last table, a write is due at once.
        heap.queue_texture(2, true, false, frame + 3 + TABLED_FRAMES);
        assert_eq!(slots(frame + 3 + TABLED_FRAMES), [2]);
        // Notes that change nothing (taken out of a queue that does not
        // hold the slot, made as the queue holds it) leave it as it is,
        // and its marks say what it holds.
        let marks = |heap: &HostHeap| (0..8).map(|i| heap.queued(i)).collect::<Vec<_>>();
        let held = |queued: &[u32]| (0..8).map(|i| queue_marks().then_some(queued.contains(&i))).collect::<Vec<_>>();
        assert_eq!(marks(&heap), held(&[2]));
        heap.queue_texture(5, false, false, frame + 4 + TABLED_FRAMES);
        heap.queue_texture(2, true, true, frame + 4 + TABLED_FRAMES);
        heap.tabled_in(6, true, frame + 4 + TABLED_FRAMES);
        assert_eq!(slots(u64::MAX), [2]);
        assert_eq!(marks(&heap), held(&[2]));
        heap.queue_texture(2, false, false, frame + 5 + TABLED_FRAMES);
        assert_eq!(slots(u64::MAX), []);
        assert_eq!(marks(&heap), held(&[]));
    }

    /// A slot written after its first table read of a frame waits for its
    /// grace frames; a later read in that frame takes it out only with
    /// `VICTORY_TABLED_REREAD=1` (`tabled_in_as`'s `reread`).
    #[test]
    fn a_slot_written_after_its_read_leaves_at_the_next_read_when_asked() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        if !tabled_out() || !queue_marks() {
            return;
        }
        let frame = 200;
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        heap.tabled_in_as(4, true, frame, true);
        heap.queue_texture(4, true, false, frame);
        assert_eq!(slots(frame + TABLED_GRACE - 1), []);
        assert_eq!(slots(frame + TABLED_GRACE), [4]);
        // Read again in that frame, as before: it stays.
        heap.tabled_in_as(4, true, frame, false);
        assert_eq!(slots(frame + TABLED_GRACE), [4]);
        // With the re-read: out, and counted.
        let before = TABLED_WRITES[2].load(std::sync::atomic::Ordering::Relaxed);
        heap.tabled_in_as(4, true, frame, true);
        assert_eq!(slots(u64::MAX), []);
        assert!(TABLED_WRITES[2].load(std::sync::atomic::Ordering::Relaxed) > before);
        assert!(!heap.texture_slot_queued(4));
        // A slot not queued: nothing to take out.
        heap.tabled_in_as(5, true, frame, true);
        heap.tabled_in_as(5, true, frame, true);
        assert_eq!(slots(u64::MAX), []);
    }

    /// The slots due come in their order with what the queue knew of each
    /// (a slot uploaded whole and waiting for a look again), as asked slot
    /// by slot.
    #[test]
    fn the_slots_due_come_with_what_is_known_of_them() {
        let mut q = TextureQueue::default();
        for i in 0..4u32 {
            q.written(30 + i, 1, 0, false);
        }
        let write = |q: &TextureQueue, index: u32| q.due(u64::MAX, 100).iter().find(|d| d.0 == index).unwrap().1;
        let w31 = write(&q, 31);
        q.recheck(31, w31, 5, (0x2000, 4096), 9, 0, 2);
        let w32 = write(&q, 32);
        q.later(32, w32, 2, 4);
        let (order, known) = q.due_and_census(u64::MAX).0.ordered(100);
        assert_eq!(order, q.due(u64::MAX, 100));
        assert_eq!(known.len(), order.len());
        for (&(index, _), knew) in order.iter().zip(&known) {
            assert_eq!(*knew, q.checked(index));
        }
        assert_eq!(known.iter().filter(|k| k.is_some()).count(), 1);
        let (order, known) = q.due_and_census(u64::MAX).0.ordered(1);
        assert_eq!((order.len(), known.len()), (1, 1));
    }

    /// What the pass tells of several slots under one take of the lock ends
    /// as told slot by slot.
    #[test]
    fn slots_told_together_end_as_told_one_at_a_time() {
        let (Some(a), Some(b)) = (HostHeap::new(false, 8), HostHeap::new(false, 8)) else {
            return; // no host GPU
        };
        for heap in [&a, &b] {
            for i in 0..6 {
                heap.queue_texture(i, true, false, 10);
            }
        }
        let due = |heap: &HostHeap, at: u64| heap.texture_slots_due(at, 8).0;
        let handed = due(&a, u64::MAX);
        assert_eq!(handed, due(&b, u64::MAX));
        let w = |i: u32| handed.iter().find(|d| d.0 == i).unwrap().1;
        let what = [
            (0, Told::Done(None)),
            (1, Told::Done(Some((12, 4096)))),
            (2, Told::Recheck(14, (0x1000, 64), 7, 0, 10)),
            (3, Told::Later(10, 4)),
            (4, Told::Held(30)),
            // A write the queue does not hold any more: dropped.
            (5, Told::Done(None)),
        ];
        let mut told: Vec<_> = what.iter().map(|&(i, t)| (i, if i == 5 { 0 } else { w(i) }, 10, t)).collect();
        a.texture_slots_told(&mut told);
        assert!(told.is_empty());
        b.texture_slot_done(0, w(0), None);
        b.texture_slot_done(1, w(1), Some((12, 4096)));
        b.texture_slot_recheck(2, w(2), 14, (0x1000, 64), 7, 0, 10);
        b.texture_slot_later(3, w(3), 10, 4);
        b.texture_slot_held(4, w(4), 30);
        b.texture_slot_done(5, 0, None);
        for at in [10, 11, 12, 14, 30, u64::MAX] {
            assert_eq!(due(&a, at), due(&b, at), "due at {at}");
        }
        for i in 0..6 {
            assert_eq!(a.texture_slot_checked(i), b.texture_slot_checked(i));
            assert_eq!(a.texture_slot_mapped(i), b.texture_slot_mapped(i));
            assert_eq!(a.texture_slot_write(i).map(|w| w != 0), b.texture_slot_write(i).map(|w| w != 0));
        }
    }

    /// The queue's marks say which slots it holds, by the write of each
    /// entry: set by writes and memory made due, kept by looks, uploads in
    /// part and makes of a slot it holds, cleared when the slot leaves.
    #[test]
    fn the_texture_queue_marks_what_it_holds() {
        let marks = std::sync::Arc::new(QueueMarks::new(32));
        let mut q = TextureQueue::with_marks(marks.clone());
        let write = |q: &TextureQueue, index: u32| q.due(u64::MAX, 100).iter().find(|d| d.0 == index).unwrap().1;
        q.written(1, 1, 0, false);
        q.written(2, 1, 0, false);
        let w1 = write(&q, 1);
        assert_eq!(marks.get(1), Some(w1));
        // Made as it is held: the entry and its mark stay.
        q.written(1, 2, 0, true);
        assert_eq!(marks.get(1), Some(w1));
        q.done(1, w1);
        assert_eq!(marks.get(1), Some(0));
        // Written again; a done of the old write changes nothing.
        q.written(1, 3, 0, false);
        let w1b = write(&q, 1);
        q.done(1, w1);
        assert_eq!(marks.get(1), Some(w1b));
        // Made due by memory: the new write is marked.
        q.changed(1, 4, 5);
        assert_eq!(marks.get(1), Some(write(&q, 1)));
        assert_ne!(marks.get(1), Some(w1b));
        // Looks, uploads in part and looks again keep entry and mark.
        let w2 = write(&q, 2);
        q.later(2, w2, 4, 4);
        q.partly(2, w2, 6, 4096);
        q.recheck(2, w2, 8, (0x1000, 4096), 7, 0, 6);
        q.hold(2, w2, 9);
        assert_eq!(marks.get(2), Some(w2));
        q.remove(2);
        assert_eq!(marks.get(2), Some(0));
        assert!(q.take_out(1));
        assert!(!q.take_out(1));
        assert_eq!(marks.get(1), Some(0));
        // Past the marks: not known.
        assert_eq!(marks.get(32), None);
        // A queue made without marks works as one with them.
        let mut plain = TextureQueue::default();
        plain.written(40, 1, 0, false);
        assert!(plain.take_out(40));
    }

    #[test]
    fn indexed_texture_queue_matches_full_scan_across_transitions() {
        use std::sync::atomic::Ordering::Acquire;
        let marks = std::sync::Arc::new(QueueMarks::new(32));
        let has_held = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut q = TextureQueue::with_marks_and_held(marks.clone(), has_held.clone());
        let check = |q: &TextureQueue, f: u64, expected_held: bool| {
            assert_eq!(q.by_due.len(), q.slots.len());
            assert_eq!(q.due_and_census(f).1, q.census(f));
            assert_eq!(has_held.load(Acquire), expected_held);
        };

        check(&q, 1, false);
        q.written(1, 1, 1, false);
        q.written(2, 2, 10, false);
        q.written(3, 3, 3, false);
        check(&q, 2, false);
        check(&q, 5, false);

        let w1 = marks.get(1).unwrap();
        let w2 = marks.get(2).unwrap();
        let w3 = marks.get(3).unwrap();
        q.later(1, w1, 2, 16);
        q.partly(2, w2, 12, 4096);
        q.recheck(3, w3, 20, (0x1000, 4096), 99, 1, 3);
        check(&q, 15, false);
        check(&q, 25, false);

        q.hold(1, w1, 30);
        check(&q, 25, true);
        assert!(q.take_out(1));
        check(&q, 25, false);

        q.hold(2, w2, 40);
        check(&q, 25, true);
        assert_eq!(q.room(25), 1);
        check(&q, 25, false);

        q.changed(2, 26, 26);
        check(&q, 26, false);
        q.done(3, w3);
        q.remove(2);
        check(&q, 30, false);
    }

    #[test]
    fn dynamic_slots_are_held_until_released() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let a = heap.dynamic(heap.dynamic - 100).unwrap();
        let b = heap.dynamic(60).unwrap();
        assert_eq!((a, b), (4, 4 + heap.dynamic - 100));
        // 40 left at the end: 50 do not fit until something is given back.
        assert_eq!(heap.dynamic(50), None);
        heap.release(heap.id(), a, 50);
        assert_eq!(heap.dynamic(50), Some(4));
        assert_eq!(heap.dynamic(40), Some(4 + heap.dynamic - 40));
    }

    #[test]
    fn dynamic_slots_are_given_back_only_to_the_heap_that_took_them() {
        let (Some(a), Some(b)) = (HostHeap::new(false, 4), HostHeap::new(false, 4)) else {
            return; // no host GPU
        };
        assert_ne!(a.id(), b.id());
        let first = a.dynamic(2).unwrap();
        let after_alloc = a.free.load(std::sync::atomic::Ordering::Relaxed);
        a.release(b.id(), first, 2);
        assert_eq!(
            a.free.load(std::sync::atomic::Ordering::Relaxed),
            after_alloc,
            "releasing with another heap's identity must not free slots"
        );
        a.release(a.id(), first, 2);
        assert_eq!(a.free.load(std::sync::atomic::Ordering::Relaxed), after_alloc + 2);
    }

    #[test]
    fn dynamic_search_can_find_a_run_across_the_cursor() {
        let Some(heap) = HostHeap::new(false, 4) else {
            eprintln!("no host descriptor heap; skipped");
            return;
        };
        let first = heap.dynamic(1).unwrap();
        let left = heap.dynamic(2).unwrap();
        let right = heap.dynamic(2).unwrap();
        let rest = heap.dynamic(heap.dynamic - 5).unwrap();
        assert_eq!((first, left, right, rest), (4, 5, 7, 9));

        // Reallocating the left half puts the cursor back in the middle.
        heap.release(heap.id(), left, 2);
        assert_eq!(heap.dynamic(2), Some(left));
        heap.release(heap.id(), left, 2);
        heap.release(heap.id(), right, 2);
        assert_eq!(heap.dynamic(4), Some(left));
        assert_eq!(heap.dynamic(1), None);

        // A free slot at each physical end does not form a two-slot range.
        heap.release(heap.id(), first, 1);
        let last = first + heap.dynamic - 1;
        heap.release(heap.id(), last, 1);
        assert_eq!(heap.dynamic(2), None);
    }

    #[test]
    fn dynamic_slots_populate_and_clear_stride_table() {
        use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let Some((_, _, data)) = heap.strides else {
            panic!("view heap should allocate strides table");
        };
        let read_stride = |slot: u32| -> u32 {
            // SAFETY: inside `SLOT_STRIDES_COUNT` mapping of `heap.strides`.
            unsafe { *(data as *const u32).add(slot as usize) }
        };
        let memory = vec![0u64; 1 << 11];
        let addr = (memory.as_ptr() as u64).next_multiple_of(4096);
        let placed_typed = |uav: bool, dxgi_fmt: u32, elems: u32| {
            let resource: [u32; 14] = [1, 0, 0, 0, 4096, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
            let mut desc = [0u32; 16];
            // [format, dim=1 (buffer), mapping/pad, ..., num_elements @6, stride @7, flags @8]
            let words = if uav {
                [dxgi_fmt, 1, 0, 0, elems, 0, 0, 0, 0, 0]
            } else {
                [dxgi_fmt, 1, 5768, 0, 0, 0, elems, 0, 0, 0]
            };
            desc[..10].copy_from_slice(&words);
            (desc[10], desc[11]) = (addr as u32, (addr >> 32) as u32);
            View::Placed(uav, resource, desc)
        };

        let s0 = heap.dynamic(4).unwrap();
        // R16G16B16A16_UINT (12): 8 bytes + VIEW_INTEGER
        let u16x4 = placed_typed(true, 12, 64);
        heap.make_at(s0, &u16x4);
        assert_eq!(read_stride(s0), 8 | VIEW_INTEGER);

        // R16_SINT (59): 2 bytes + VIEW_INTEGER | VIEW_SIGNED
        let s16 = placed_typed(false, 59, 64);
        heap.make_at(s0 + 1, &s16);
        assert_eq!(read_stride(s0 + 1), 2 | VIEW_INTEGER | VIEW_SIGNED);

        // R16G16B16A16_FLOAT (10): 8 bytes, no integer bits
        let f16x4 = placed_typed(true, 10, 64);
        heap.make_at(s0 + 2, &f16x4);
        assert_eq!(read_stride(s0 + 2), 8);

        // Clearing / nulling / raw views overwrite stale bits cleanly.
        heap.make_null(s0);
        assert_eq!(read_stride(s0), 0);
        heap.null_raw_at(s0 + 1);
        assert_eq!(read_stride(s0 + 1), 0);
        heap.null_raw_uav_at(s0 + 2);
        assert_eq!(read_stride(s0 + 2), 0);

        // `make_listed` (both cold creation and cached copy hit) must populate strides.
        let mut slot_mem = [0u32; 8];
        crate::descriptor::record(slot_mem.as_mut_ptr() as u64, u16x4);
        let rec = [slot_mem[0], slot_mem[1], slot_mem[2]];
        assert!(heap.make_listed(0x1234, rec, s0).is_some());
        assert_eq!(read_stride(s0), 8 | VIEW_INTEGER);
        heap.make_null(s0 + 3);
        assert_eq!(read_stride(s0 + 3), 0);
        assert!(heap.make_listed(0x1234, rec, s0 + 3).is_some());
        assert_eq!(read_stride(s0 + 3), 8 | VIEW_INTEGER);
    }

    #[test]
    fn note_buffer_populates_and_clears_view_address_table() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let Some((_, _, data)) = heap.addresses else {
            panic!("view heap should allocate addresses table");
        };
        let read_address = |slot: u32| -> u64 {
            // SAFETY: inside `SLOT_STRIDES_COUNT` mapping of `heap.addresses`.
            unsafe { *(data as *const u64).add(slot as usize) }
        };
        let mut tlas_desc = [0u32; 10];
        tlas_desc[1] = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
        tlas_desc[4] = 0xDEAD_BEEF;
        tlas_desc[5] = 0x0000_0123;
        let tlas = View::Shader(0, Some(tlas_desc));

        assert!(heap.note_buffer(2, Some(&tlas), false).is_empty());
        assert_eq!(read_address(2), 0x0000_0123_DEAD_BEEFu64);

        // Nulling or clearing the slot resets its view address back to 0.
        assert!(heap.note_buffer(2, None, false).is_empty());
        assert_eq!(read_address(2), 0);

        let s0 = heap.dynamic(2).unwrap();
        heap.make_at(s0, &tlas);
        assert_eq!(read_address(s0), 0x0000_0123_DEAD_BEEFu64);
        heap.make_null(s0);
        assert_eq!(read_address(s0), 0);
    }

    #[test]
    fn dynamic_pool_bitset_handles_word_boundaries_large_runs_and_batch_release() {
        let mut pool = DynamicPool::new(200);
        // Word boundaries: 63, then 2 crossing word 0->1, then 65 crossing words 1->2.
        let a = pool.alloc(63).unwrap();
        let b = pool.alloc(2).unwrap();
        let c = pool.alloc(65).unwrap();
        assert_eq!((a, b, c), (0, 63, 65));
        // Tail capacity enforcement (200 - 130 = 70 free; 71 must fail, 70 succeeds and wraps cursor to 0).
        assert_eq!(pool.alloc(71), None);
        assert_eq!(pool.alloc(70), Some(130));
        assert_eq!(pool.alloc(1), None);
        // Free a and b, allocate 64 crossing 0->1.
        assert_eq!(pool.clear_taken(a, 63), 63);
        assert_eq!(pool.clear_taken(a, 63), 0); // idempotent double-release
        assert_eq!(pool.clear_taken(b, 2), 2);
        let d = pool.alloc(64).unwrap();
        assert_eq!(d, 0);
        // Only bit 64 remains free across the entire pool.
        assert_eq!(pool.alloc(2), None);
        assert_eq!(pool.alloc(1), Some(64));
        assert_eq!(pool.alloc(1), None);

        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let initial_free = heap.dynamic_free();
        let r0 = heap.dynamic(10).unwrap();
        let r1 = heap.dynamic(66).unwrap();
        assert_eq!(heap.dynamic_free(), initial_free - 76);
        heap.release_batch(&[
            (heap.id().wrapping_add(1), r0, 10), // mismatched heap id ignored
            (heap.id(), 0, 4),                   // below self.count ignored
            (heap.id(), r0, 10),
            (heap.id(), r1, 66),
        ]);
        assert_eq!(heap.dynamic_free(), initial_free);
    }
}

const PENDING_COPY_CAP: usize = 64;
const PENDING_STAGE_CAP: usize = 128;
const PENDING_STAGE_THREADS: usize = 512;

const SRC_TAG_STAGE: u8 = 1;
const SRC_TAG_LISTED: u8 = 2;

struct PendingStage {
    start: usize,
    step: usize,
    _heap: ID3D12DescriptorHeap,
}

// SAFETY: CPU-only descriptor heap; each thread holds a disjoint `PENDING_STAGE_CAP` slice.
unsafe impl Send for PendingStage {}
// SAFETY: as above.
unsafe impl Sync for PendingStage {}

fn pending_stage_slice() -> Option<(u32, usize, usize)> {
    static STAGE: std::sync::OnceLock<Option<PendingStage>> = std::sync::OnceLock::new();
    static PLACES: Mutex<(Vec<u32>, u32)> = Mutex::new((Vec::new(), 0));
    struct Place(Option<u32>);
    impl Drop for Place {
        fn drop(&mut self) {
            if let Some(place) = self.0 {
                PLACES.lock().unwrap_or_else(|e| e.into_inner()).0.push(place);
            }
        }
    }
    thread_local! {
        static PLACE: Place = {
            let mut places = PLACES.lock().unwrap_or_else(|e| e.into_inner());
            Place(places.0.pop().or_else(|| {
                (places.1 < PENDING_STAGE_THREADS as u32).then(|| {
                    places.1 += 1;
                    places.1 - 1
                })
            }))
        };
    }
    let stage = STAGE
        .get_or_init(|| {
            if std::env::var_os("VICTORY_VIEW_COPY").is_some_and(|v| v == "0") {
                return None;
            }
            let host = host()?;
            // SAFETY: plain CPU-only descriptor heap creation.
            let heap: ID3D12DescriptorHeap = unsafe {
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: (PENDING_STAGE_THREADS * PENDING_STAGE_CAP) as u32,
                    ..Default::default()
                })
            }
            .ok()?;
            // SAFETY: live heap, plain descriptor queries.
            let (start, step) = unsafe {
                (
                    heap.GetCPUDescriptorHandleForHeapStart().ptr,
                    host.device
                        .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                        as usize,
                )
            };
            Some(PendingStage { start, step, _heap: heap })
        })
        .as_ref()?;
    let place = PLACE.try_with(|p| p.0).ok().flatten()?;
    Some((place, stage.start, stage.step))
}

thread_local! {
    static PENDING_STAGE_USED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn is_cpu_staging_twin(twin: D3D12_CPU_DESCRIPTOR_HANDLE) -> bool {
    if staged(false, 1).is_some_and(|s| s.ptr == twin.ptr) {
        return true;
    }
    let Some((place, start, step)) = pending_stage_slice() else {
        return false;
    };
    let base = start + place as usize * PENDING_STAGE_CAP * step;
    let end = base + PENDING_STAGE_CAP * step;
    step != 0 && twin.ptr >= base && twin.ptr < end && (twin.ptr - base).is_multiple_of(step)
}

#[derive(Clone, Copy, Default)]
struct CopyEntry {
    dst_slot: u32,
    dst: D3D12_CPU_DESCRIPTOR_HANDLE,
    src: D3D12_CPU_DESCRIPTOR_HANDLE,
    src_step: usize,
    src_tag: u8,
}

struct CoalescedRanges {
    dst_starts: [D3D12_CPU_DESCRIPTOR_HANDLE; PENDING_COPY_CAP],
    dst_sizes: [u32; PENDING_COPY_CAP],
    dst_ranges: usize,
    src_starts: [D3D12_CPU_DESCRIPTOR_HANDLE; PENDING_COPY_CAP],
    src_sizes: [u32; PENDING_COPY_CAP],
    src_ranges: usize,
    total: u32,
}

fn coalesce_copy_entries(
    entries: &mut [CopyEntry],
    sorted: bool,
    dst_step: usize,
) -> CoalescedRanges {
    let mut out = CoalescedRanges {
        dst_starts: [D3D12_CPU_DESCRIPTOR_HANDLE::default(); PENDING_COPY_CAP],
        dst_sizes: [0u32; PENDING_COPY_CAP],
        dst_ranges: 0,
        src_starts: [D3D12_CPU_DESCRIPTOR_HANDLE::default(); PENDING_COPY_CAP],
        src_sizes: [0u32; PENDING_COPY_CAP],
        src_ranges: 0,
        total: entries.len() as u32,
    };
    if entries.is_empty() {
        return out;
    }
    if !sorted {
        entries.sort_unstable_by_key(|e| e.dst_slot);
    }
    out.dst_starts[0] = entries[0].dst;
    out.dst_sizes[0] = 1;
    out.dst_ranges = 1;
    out.src_starts[0] = entries[0].src;
    out.src_sizes[0] = 1;
    out.src_ranges = 1;
    for i in 1..entries.len() {
        let prev = entries[i - 1];
        let cur = entries[i];
        let dst_contig = cur.dst_slot == prev.dst_slot + 1
            && (dst_step == 0 || cur.dst.ptr == prev.dst.ptr.wrapping_add(dst_step));
        if dst_contig {
            out.dst_sizes[out.dst_ranges - 1] += 1;
        } else {
            out.dst_starts[out.dst_ranges] = cur.dst;
            out.dst_sizes[out.dst_ranges] = 1;
            out.dst_ranges += 1;
        }
        let prev_src_end = out.src_starts[out.src_ranges - 1]
            .ptr
            .wrapping_add(out.src_sizes[out.src_ranges - 1] as usize * prev.src_step);
        let src_contig = cur.src_tag == prev.src_tag
            && cur.src_step == prev.src_step
            && prev.src_step != 0
            && cur.src.ptr == prev_src_end;
        if src_contig {
            out.src_sizes[out.src_ranges - 1] += 1;
        } else {
            out.src_starts[out.src_ranges] = cur.src;
            out.src_sizes[out.src_ranges] = 1;
            out.src_ranges += 1;
        }
    }
    out
}

fn flush_copy_entries(entries: &mut [CopyEntry], sorted: bool, dst_step: usize) {
    if entries.is_empty() {
        return;
    }
    let Some(host) = host() else {
        return;
    };
    let batch = coalesce_copy_entries(entries, sorted, dst_step);
    if batch.total == 1 || (batch.dst_ranges == 1 && batch.src_ranges == 1) {
        // SAFETY: destination handles lie in the live host heap and source handles
        // belong to this thread's live staging or `ListViews` heap.
        unsafe {
            host.device.CopyDescriptorsSimple(
                batch.total,
                batch.dst_starts[0],
                batch.src_starts[0],
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
        }
    } else {
        // SAFETY: destination ranges are disjoint and sum(dst_sizes) == sum(src_sizes) == total.
        unsafe {
            host.device.CopyDescriptors(
                batch.dst_ranges as u32,
                batch.dst_starts.as_ptr(),
                Some(batch.dst_sizes.as_ptr()),
                batch.src_ranges as u32,
                batch.src_starts.as_ptr(),
                Some(batch.src_sizes.as_ptr()),
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
        }
    }
}

struct CopyPartition {
    entries: [CopyEntry; PENDING_COPY_CAP],
    len: usize,
    sorted: bool,
}

impl CopyPartition {
    fn new() -> Self {
        Self {
            entries: [CopyEntry::default(); PENDING_COPY_CAP],
            len: 0,
            sorted: true,
        }
    }

    fn push_with(
        &mut self,
        entry: CopyEntry,
        dst_step: usize,
        mut on_flush: impl FnMut(&mut [CopyEntry], bool, usize),
    ) {
        let need_flush = self.len >= PENDING_COPY_CAP
            || (self.len > 0
                && !(self.sorted && entry.dst_slot > self.entries[self.len - 1].dst_slot)
                && self.entries[..self.len].iter().any(|e| e.dst_slot == entry.dst_slot));
        if need_flush {
            self.flush_with(dst_step, &mut on_flush);
        }
        if self.len > 0 && entry.dst_slot < self.entries[self.len - 1].dst_slot {
            self.sorted = false;
        }
        self.entries[self.len] = entry;
        self.len += 1;
    }

    fn flush_with(
        &mut self,
        dst_step: usize,
        on_flush: &mut impl FnMut(&mut [CopyEntry], bool, usize),
    ) {
        if self.len == 0 {
            return;
        }
        on_flush(&mut self.entries[..self.len], self.sorted, dst_step);
        self.len = 0;
        self.sorted = true;
    }
}

/// Stack-buffered coalescing descriptor copy accumulator for dynamic tables:
/// partitions primary slots `[0..RAW_TWINS)` from twin slots `[RAW_TWINS..)`
/// and coalesces contiguous ranges into batched `CopyDescriptors` calls.
pub(crate) struct PendingCopies {
    primaries: CopyPartition,
    twins: CopyPartition,
    heap_id: u64,
    heap_step: usize,
    stage_base: usize,
    stage_used: usize,
}

impl PendingCopies {
    pub(crate) fn new() -> Self {
        let base = PENDING_STAGE_USED.try_with(|u| u.get()).unwrap_or(0);
        Self {
            primaries: CopyPartition::new(),
            twins: CopyPartition::new(),
            heap_id: 0,
            heap_step: 0,
            stage_base: base,
            stage_used: base,
        }
    }

    pub(crate) fn bind_heap(&mut self, heap_id: u64, heap_step: usize) {
        if self.heap_id != heap_id {
            if self.heap_id != 0 {
                self.flush();
            }
            self.heap_id = heap_id;
        }
        self.heap_step = heap_step;
    }

    fn alloc_stage_pair(
        &mut self,
        need_twin: bool,
    ) -> (Option<D3D12_CPU_DESCRIPTOR_HANDLE>, Option<D3D12_CPU_DESCRIPTOR_HANDLE>) {
        let count = 1 + usize::from(need_twin);
        if self.primaries.len >= PENDING_COPY_CAP
            || (need_twin && self.twins.len >= PENDING_COPY_CAP)
            || self.stage_used + count > PENDING_STAGE_CAP
        {
            self.flush();
        }
        let Some((place, start, step)) = pending_stage_slice() else {
            return (None, None);
        };
        if self.stage_used + count > PENDING_STAGE_CAP {
            return (None, None);
        }
        let slot0 = place as usize * PENDING_STAGE_CAP + self.stage_used;
        let h0 = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: start + slot0 * step,
        };
        let h1 = need_twin.then(|| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: start + (slot0 + 1) * step,
        });
        self.stage_used += count;
        let _ = PENDING_STAGE_USED.try_with(|u| u.set(self.stage_used));
        (Some(h0), h1)
    }

    fn alloc_stage_one(&mut self) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        if self.twins.len >= PENDING_COPY_CAP || self.stage_used + 1 > PENDING_STAGE_CAP {
            self.flush();
        }
        let (place, start, step) = pending_stage_slice()?;
        if self.stage_used + 1 > PENDING_STAGE_CAP {
            return None;
        }
        let slot = place as usize * PENDING_STAGE_CAP + self.stage_used;
        self.stage_used += 1;
        let _ = PENDING_STAGE_USED.try_with(|u| u.set(self.stage_used));
        Some(D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: start + slot * step,
        })
    }

    fn push_entry_with(
        &mut self,
        entry: CopyEntry,
        on_flush: impl FnMut(&mut [CopyEntry], bool, usize),
    ) {
        if entry.dst_slot < RAW_TWINS {
            self.primaries.push_with(entry, self.heap_step, on_flush);
        } else {
            self.twins.push_with(entry, self.heap_step, on_flush);
        }
    }

    fn push_entry(&mut self, entry: CopyEntry) {
        self.push_entry_with(entry, flush_copy_entries);
    }

    fn push_staged(
        &mut self,
        dst_slot: u32,
        dst: D3D12_CPU_DESCRIPTOR_HANDLE,
        src: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        let src_step = pending_stage_slice().map_or(0, |(_, _, step)| step);
        self.push_entry(CopyEntry {
            dst_slot,
            dst,
            src,
            src_step,
            src_tag: SRC_TAG_STAGE,
        });
    }

    fn push_listed(
        &mut self,
        dst_slot: u32,
        dst: D3D12_CPU_DESCRIPTOR_HANDLE,
        src: D3D12_CPU_DESCRIPTOR_HANDLE,
        src_step: usize,
    ) {
        self.push_entry(CopyEntry {
            dst_slot,
            dst,
            src,
            src_step,
            src_tag: SRC_TAG_LISTED,
        });
    }

    fn flush_with(&mut self, mut on_flush: impl FnMut(&mut [CopyEntry], bool, usize)) {
        self.primaries.flush_with(self.heap_step, &mut on_flush);
        self.twins.flush_with(self.heap_step, &mut on_flush);
        self.stage_used = self.stage_base;
        let _ = PENDING_STAGE_USED.try_with(|u| u.set(self.stage_base));
    }

    pub(crate) fn flush(&mut self) {
        self.flush_with(flush_copy_entries);
    }
}

impl Drop for PendingCopies {
    fn drop(&mut self) {
        if self.primaries.len > 0 || self.twins.len > 0 {
            self.flush();
        } else {
            let _ = PENDING_STAGE_USED.try_with(|u| u.set(self.stage_base));
        }
    }
}

const MIRROR_CACHE_SETS: usize = 512;

#[derive(Clone, Default)]
struct MirrorEntry {
    key: u64,
    view: Option<View>,
}

#[derive(Clone, Default)]
struct MirrorSet {
    ways: [MirrorEntry; 2],
    next_victim: u8,
}

struct MirrorCache {
    sets: Box<[MirrorSet]>,
}

#[inline]
fn mirror_set_index(key: u64) -> usize {
    let mut z = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z ^= z >> 30;
    z = z.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    (z as usize) & (MIRROR_CACHE_SETS - 1)
}

impl MirrorCache {
    fn new() -> Self {
        Self {
            sets: vec![MirrorSet::default(); MIRROR_CACHE_SETS].into_boxed_slice(),
        }
    }

    fn lookup(&self, key: u64) -> Option<&View> {
        if key == 0 {
            return None;
        }
        let set = &self.sets[mirror_set_index(key)];
        if set.ways[0].key == key {
            return set.ways[0].view.as_ref();
        }
        if set.ways[1].key == key {
            return set.ways[1].view.as_ref();
        }
        None
    }

    fn insert(&mut self, key: u64, view: &View) {
        if key == 0 {
            return;
        }
        let set = &mut self.sets[mirror_set_index(key)];
        if set.ways[0].key == key {
            set.ways[0].view = Some(view.clone());
            set.next_victim = 1;
            return;
        }
        if set.ways[1].key == key {
            set.ways[1].view = Some(view.clone());
            set.next_victim = 0;
            return;
        }
        if set.ways[0].key == 0 || set.ways[0].view.is_none() {
            set.ways[0] = MirrorEntry {
                key,
                view: Some(view.clone()),
            };
            set.next_victim = 1;
            return;
        }
        if set.ways[1].key == 0 || set.ways[1].view.is_none() {
            set.ways[1] = MirrorEntry {
                key,
                view: Some(view.clone()),
            };
            set.next_victim = 0;
            return;
        }
        let victim = usize::from(set.next_victim & 1);
        set.ways[victim] = MirrorEntry {
            key,
            view: Some(view.clone()),
        };
        set.next_victim = 1 - victim as u8;
    }

    fn invalidate(&mut self, key: u64) {
        if key == 0 {
            return;
        }
        let set = &mut self.sets[mirror_set_index(key)];
        for (idx, way) in set.ways.iter_mut().enumerate() {
            if way.key == key {
                way.key = 0;
                way.view = None;
                set.next_victim = idx as u8;
            }
        }
    }
}

thread_local! {
    static MIRROR_CACHE: std::cell::RefCell<Option<MirrorCache>> = const { std::cell::RefCell::new(None) };
}

#[inline]
fn views_entry_alive(i: u32, generation: u32) -> bool {
    let views = super::views_read();
    views.list.get(i as usize).is_some_and(|slot| {
        if slot.live && slot.generation == generation {
            slot.touch(crate::frame::current());
            true
        } else {
            false
        }
    })
}

fn mirror_cache_with_key<R>(key: u64, f: &mut Option<impl FnOnce(&View) -> R>) -> Option<R> {
    if key == 0 {
        return None;
    }
    let i = key as u32;
    let generation = (key >> 32) as u32;
    let mut stale = false;
    let out = MIRROR_CACHE.with(|cell| {
        let Ok(borrow) = cell.try_borrow() else {
            return None;
        };
        let cache = borrow.as_ref()?;
        let view = cache.lookup(key)?;
        if !super::view_kind_is_inline(generation) && !views_entry_alive(i, generation) {
            stale = true;
            return None;
        }
        Some((f.take()?)(view))
    });
    if stale {
        MIRROR_CACHE.with(|cell| {
            if let Ok(mut borrow) = cell.try_borrow_mut()
                && let Some(cache) = borrow.as_mut()
            {
                cache.invalidate(key);
            }
        });
    }
    out
}

fn mirror_cache_insert(key: u64, view: &View) {
    if key == 0 {
        return;
    }
    MIRROR_CACHE.with(|cell| {
        if let Ok(mut borrow) = cell.try_borrow_mut() {
            let cache = borrow.get_or_insert_with(MirrorCache::new);
            cache.insert(key, view);
        }
    });
}

/// Decodes an inline constant descriptor without touching `VIEWS` or `MirrorCache`.
#[inline]
pub(crate) fn inline_constant(words: [u32; 3]) -> Option<(u64, u32)> {
    let [tag, i, generation] = words;
    if tag == VIEW_TAG
        && (generation >> super::KIND_SHIFT) == super::CONSTANT
        && let View::Constant(address, size) = super::constant_of(i, generation)
    {
        Some((address, size))
    } else {
        None
    }
}

/// Inspects the [`View`] recorded at `handle` without cloning it, consulting the
/// thread-local `MirrorCache` and validating non-inline records against `VIEWS`.
pub(crate) fn view_with<R>(handle: u64, f: impl FnOnce(&View) -> R) -> Option<R> {
    let words = super::record_at(handle)?;
    view_with_words(words, f)
}

/// Inspects the [`View`] named by descriptor `words` without cloning it, decoding
/// inline constants directly and validating cached `MirrorCache` entries against `VIEWS`.
pub(crate) fn view_with_words<R>(words: [u32; 3], f: impl FnOnce(&View) -> R) -> Option<R> {
    let [tag, i, generation] = words;
    if tag != VIEW_TAG {
        return None;
    }
    if (generation >> super::KIND_SHIFT) == super::CONSTANT {
        let view = super::constant_of(i, generation);
        return Some(f(&view));
    }
    let key = u64::from(generation) << 32 | u64::from(i);
    let mut f = Some(f);
    if key != 0
        && let Some(out) = mirror_cache_with_key(key, &mut f)
    {
        return Some(out);
    }
    let view = view_at(i, generation)?;
    if key != 0 {
        mirror_cache_insert(key, &view);
    }
    Some((f.take()?)(&view))
}

/// What is known of a record a list's tables hold, in that recording of the
/// list ([`HostHeap::make_listed`]).
#[derive(Clone, Copy)]
pub(crate) struct Listed {
    pub(crate) kind: Option<victory_shader::native::ResourceType>,
    pub(crate) texture: bool,
    /// Read at this epoch of the list ([`crate::host::HostList::epoch`]) with
    /// this depth target tested: up to date; and whether it is that target's.
    pub(crate) ready: (u64, usize, bool),
    /// The title's slot last noted for it, and whether the draw read it.
    pub(crate) tabled: Option<(u32, bool)>,
}

/// Returns `Some(slot)` only when both the view kind supports raw twins and the
/// target heap has raw-twin backing slots (`self.twins`).
#[inline]
fn listed_twin_slot(
    twin: bool,
    twins: bool,
    slot: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    (twin && twins).then_some(slot)
}

struct ListView {
    view: View,
    /// Its descriptor's slot in [`ListViews`]; its raw twin's is the next.
    at: u32,
    twin: bool,
    twin_made: bool,
    stride_word: u32,
    address: u64,
    kept: Kept,
    listed: Listed,
}

/// The descriptors a thread made for one recording of a list, by the record
/// they were made from, in a heap the card does not see.
///
/// The title's culling and lighting dispatches each bind a table of their own
/// that differs in one constant buffer, and the same thirty views beside it:
/// each was found, checked, made and brought up to date anew for every
/// dispatch, some 2,500 indirect dispatches in the one recording job the
/// frame waits for last (timeline waits-2: 24 of 65 ms). Here a list makes a
/// view once, as it makes a table once (`crate::draw::State::tables`), and
/// copies its descriptor.
struct ListViews {
    recording: u64,
    heap: ID3D12DescriptorHeap,
    step: usize,
    start: usize,
    made: std::collections::HashMap<[u32; 3], ListView, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
}

impl ListViews {
    const SLOTS: u32 = 8192;

    fn new() -> Option<ListViews> {
        let host = host()?;
        // SAFETY: plain object creation.
        unsafe {
            let heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: Self::SLOTS,
                    ..Default::default()
                })
                .ok()?;
            let step = host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            Some(ListViews { recording: 0, heap, step, start, made: Default::default() })
        }
    }

    fn slot(&self, i: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        debug_assert!(i < Self::SLOTS && !windows::core::Interface::as_raw(&self.heap).is_null());
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.start + i as usize * self.step }
    }
}

thread_local! {
    static LIST_VIEWS: std::cell::RefCell<Option<ListViews>> = const { std::cell::RefCell::new(None) };
}

/// Inspects the [`View`] the record `words` names, as this thread made it for
/// `recording`, without cloning the `View`.
pub(crate) fn listed_view_with<R>(
    recording: u64,
    words: [u32; 3],
    f: impl FnOnce(&View) -> R,
) -> Option<R> {
    LIST_VIEWS.with(|views| {
        let views = views.try_borrow().ok()?;
        let views = views.as_ref().filter(|v| v.recording == recording)?;
        views.made.get(&words).map(|m| f(&m.view))
    })
}

/// Notes what is known of the record `words` in `recording`.
pub(crate) fn note_listed(recording: u64, words: [u32; 3], listed: Listed) {
    LIST_VIEWS.with(|views| {
        if let Some(views) = views.borrow_mut().as_mut().filter(|v| v.recording == recording)
            && let Some(made) = views.made.get_mut(&words)
        {
            made.listed = listed;
        }
    });
}

/// Whether a list makes a view its tables hold once (`VICTORY_LIST_VIEWS=0`:
/// for every table).
pub(crate) fn list_views() -> bool {
    crate::toggled!("VICTORY_LIST_VIEWS")
}

#[cfg(test)]
mod bake_flip_tests {
    use super::*;

    #[test]
    fn pending_list_flips_promote_once_and_clean_up() {
        let heap = 0xdead_beefusize;
        let id1 = NEXT_PENDING_FLIP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let id2 = NEXT_PENDING_FLIP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        {
            let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            pending.push(PendingListFlip {
                id: id1,
                origin: (1, 1),
                flip: Flip { after: 0, heap, index: 7, handle: 0, key: 11, late: Some(1) },
            });
            pending.push(PendingListFlip {
                id: id2,
                origin: (2, 1),
                flip: Flip { after: 0, heap, index: 8, handle: 0, key: 12, late: Some(1) },
            });
            PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
        }
        let taken = take_pending_list_flip(id1).expect("id1 should be present");
        assert_eq!(taken.index, 7);
        assert!(take_pending_list_flip(id1).is_none(), "second take must be a no-op");
        remove_pending_list_flip(id2);
        assert!(take_pending_list_flip(id2).is_none(), "removed entry must be gone");
    }

    #[test]
    fn deferred_flip_closure_keeps_pending_entry_alive_until_called_or_dropped() {
        let heap = 0xcafe_babeusize;
        let id1 = NEXT_PENDING_FLIP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let id2 = NEXT_PENDING_FLIP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        {
            let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            for (id, idx) in [(id1, 10), (id2, 11)] {
                pending.push(PendingListFlip {
                    id,
                    origin: (3, 1),
                    flip: Flip { after: 0, heap, index: idx, handle: 0, key: 20, late: Some(1) },
                });
            }
            PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
        }
        struct TestGuard(u64);
        impl TestGuard {
            fn id(&self) -> u64 {
                self.0
            }
        }
        impl Drop for TestGuard {
            fn drop(&mut self) {
                remove_pending_list_flip(self.0);
            }
        }
        let make_cb = |id: u64| -> Box<dyn Fn() -> Option<u32> + Send + 'static> {
            let guard = TestGuard(id);
            Box::new(move || take_pending_list_flip(guard.id()).map(|f| f.index))
        };
        let cb1 = make_cb(id1);
        let cb2 = make_cb(id2);
        // Must still be present after make_cb returns (guard moved, not dropped).
        assert_eq!(cb1(), Some(10));
        assert_eq!(cb1(), None);
        drop(cb2);
        assert!(take_pending_list_flip(id2).is_none(), "dropping uncalled closure cleans up entry");
    }

    #[test]
    fn purge_pending_for_heap_clears_target_heap_entries_only() {
        let target = 0xfeed_faceusize;
        let other = 0xbabe_cafeusize;
        let id_target = NEXT_PENDING_FLIP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let id_other = NEXT_PENDING_FLIP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        {
            let mut new_pending = NEW_PENDING.lock().unwrap_or_else(|e| e.into_inner());
            new_pending.insert((target, 1, 101));
            new_pending.insert((other, 2, 202));
        }
        {
            let mut flips = FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            flips.push(Flip { after: 0, heap: target, index: 1, handle: 0, key: 101, late: Some(1) });
            flips.push(Flip { after: 0, heap: other, index: 2, handle: 0, key: 202, late: Some(1) });
        }
        {
            let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            pending.push(PendingListFlip {
                id: id_target,
                origin: (10, 1),
                flip: Flip { after: 0, heap: target, index: 1, handle: 0, key: 101, late: Some(1) },
            });
            pending.push(PendingListFlip {
                id: id_other,
                origin: (20, 1),
                flip: Flip { after: 0, heap: other, index: 2, handle: 0, key: 202, late: Some(1) },
            });
            PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
        }

        purge_pending_for_heap(target);

        {
            let new_pending = NEW_PENDING.lock().unwrap_or_else(|e| e.into_inner());
            assert!(!new_pending.contains(&(target, 1, 101)));
            assert!(new_pending.contains(&(other, 2, 202)));
        }
        {
            let flips = FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            assert!(!flips.iter().any(|f| f.heap == target));
            assert!(flips.iter().any(|f| f.heap == other));
        }
        {
            let pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            assert!(!pending.iter().any(|p| p.flip.heap == target));
            assert!(pending.iter().any(|p| p.flip.heap == other));
        }

        purge_pending_for_heap(other);
    }

    #[test]
    fn typed_store_and_fits_reject_unsupported_unordered_view_formats() {
        let Some(h) = host() else { return };
        assert!(typed_store(DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32));
        assert!(!typed_store(DXGI_FORMAT_BC7_UNORM.0 as u32));
        let _ = typed_store(DXGI_FORMAT_B5G5R5A1_UNORM.0 as u32);

        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 4,
            Height: 4,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_TYPELESS,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let mut tex: Option<ID3D12Resource> = None;
        // SAFETY: valid resource and heap descriptions on a live device.
        unsafe {
            h.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut tex,
            )
        }
        .expect("R8G8B8A8_TYPELESS UAV texture");
        let tex = tex.unwrap();

        let mut unorm = DXGI_FORMAT_R8G8B8A8_UNORM;
        assert!(fits(&tex, Some(&mut unorm), true));
        assert!(!fits(&tex, None, true));

        let mut srgb = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
        assert!(fits(&tex, Some(&mut srgb), true));
        assert_eq!(srgb, DXGI_FORMAT_R8G8B8A8_UNORM);
    }

    #[test]
    fn dynamic_slots_for_capped_and_uncapped_hosts() {
        let capped_null = PORTABLE_VIEWS - 1;
        assert_eq!(dynamic_slots_for(1_000_000, capped_null, None), PORTABLE_DYNAMIC_DEFAULT);
        assert_eq!(dynamic_slots_for(500_000, capped_null, Some(262_144)), 262_144);
        assert_eq!(dynamic_slots_for(500_000, capped_null, Some(524_288)), 524_288);
        assert_eq!(
            dynamic_slots_for(500_000, capped_null, Some(900_000)),
            PORTABLE_DYNAMIC_CAP,
            "capped host override must stay within PORTABLE_DYNAMIC_CAP"
        );
        assert_eq!(
            dynamic_slots_for(500_000, capped_null, Some(100)),
            DYNAMIC,
            "capped host override floors at DYNAMIC"
        );

        let uncapped_null = UNCAPPED_VIEWS - 1;
        assert_eq!(
            dynamic_slots_for(1_000_000, uncapped_null, None),
            DYNAMIC << 2,
        );
        assert_eq!(
            dynamic_slots_for(1_000_000, uncapped_null, Some(512_000)),
            512_000,
        );
    }

    #[test]
    fn kept_raw_skips_unchanged_resources_for_keep_and_keep_ref() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::core::Interface;
        let Some(h) = crate::host::host() else {
            return;
        };
        let Some(heap) = HostHeap::new(true, 4) else {
            return;
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 256,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let props = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: plain test buffer on live device.
        unsafe {
            h.device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut res)
        }
        .expect("test buffer");
        let res = res.unwrap();
        let raw = res.as_raw() as usize;

        assert_eq!(heap.kept_raw[0].load(Relaxed), 0);
        heap.keep_ref(0, Some(&res));
        assert_eq!(heap.kept_raw[0].load(Relaxed), raw);
        assert_eq!(heap.kept_in(0).map(|r| r.as_raw() as usize), Some(raw));

        heap.keep_ref(0, Some(&res));
        heap.keep(0, Some(res));
        assert_eq!(heap.kept_raw[0].load(Relaxed), raw);

        heap.keep_ref(0, None);
        assert_eq!(heap.kept_raw[0].load(Relaxed), 0);
        assert!(heap.kept_in(0).is_none());
    }

    #[test]
    fn slots_showing_from_raws_filters_zero_and_classifies_slots() {
        use std::sync::atomic::AtomicUsize;

        let kept_raw = [
            AtomicUsize::new(0),
            AtomicUsize::new(0x1000),
            AtomicUsize::new(0x2000),
            AtomicUsize::new(0x1000),
        ];
        let mut raws = crate::host::ByCopy::default();
        assert!(HostHeap::slots_showing_from_raws(&kept_raw, 3, false, &raws, 100, 90, true, |_| 95).is_empty());

        raws.insert(0x1000, 1);
        // Slot 0: title slot (`< 3`), stamp=95 (tabled, recent -> seen=true).
        // Slot 1: title slot (`< 3`), stamp=2 (tabled, idle -> ok=true, seen=false).
        // Slot 2: title slot (`< 3`), stamp=0 (bindless -> ok only when allow_bindless=true).
        // Slot 3: dynamic slot (`>= 3`), -> ok=false regardless of allow_bindless.
        let got_tabled = HostHeap::slots_showing_from_raws(
            &kept_raw,
            3,
            false,
            &raws,
            100,
            90,
            false,
            |i| match i {
                0 => 95,
                1 => 2,
                2 => 0,
                _ => 80,
            },
        );
        assert_eq!(
            got_tabled,
            vec![
                (1, 0x1000, true, false),
                (3, 0x1000, false, false),
            ]
        );

        let kept_raw_bindless = [
            std::sync::atomic::AtomicUsize::new(0x1000),
            std::sync::atomic::AtomicUsize::new(0x1000),
            std::sync::atomic::AtomicUsize::new(0x1000),
            std::sync::atomic::AtomicUsize::new(0x1000),
        ];
        let got_bindless = HostHeap::slots_showing_from_raws(
            &kept_raw_bindless,
            3,
            false,
            &raws,
            100,
            90,
            true,
            |i| match i {
                0 => 95,
                1 => 2,
                2 => 0,
                _ => 80,
            },
        );
        assert_eq!(
            got_bindless,
            vec![
                (0, 0x1000, true, true),
                (1, 0x1000, true, false),
                (2, 0x1000, true, false),
                (3, 0x1000, false, false),
            ]
        );

        let sampler_got = HostHeap::slots_showing_from_raws(&kept_raw, 3, true, &raws, 100, 90, true, |_| 95);
        assert_eq!(sampler_got, vec![(1, 0x1000, false, true), (3, 0x1000, false, true)]);
    }

    #[test]
    fn slots_showing_reflects_keep_ref_updates() {
        use windows::core::Interface;
        let Some(h) = crate::host::host() else {
            return;
        };
        let Some(heap) = HostHeap::new(true, 4) else {
            return;
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 256,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let props = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: plain test buffer on live device.
        unsafe {
            h.device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut res)
        }
        .expect("test buffer");
        let res = res.unwrap();
        let raw = res.as_raw() as usize;
        let mut raws = crate::host::ByCopy::default();
        raws.insert(raw, 42);

        assert!(heap.slots_showing(&raws, 10, 5, false).is_empty());
        heap.keep_ref(2, Some(&res));
        assert_eq!(heap.slots_showing(&raws, 10, 5, false), vec![(2, raw, false, false)]);
        heap.keep_ref(2, None);
        assert!(heap.slots_showing(&raws, 10, 5, false).is_empty());
    }

    #[test]
    fn rtas_srv_skips_texture_queue_accepts_null_and_invalidates_on_tlas_generation() {
        assert!(!should_pin_descriptor(false, true, true, false));
        assert!(should_pin_descriptor(false, true, true, true));
        assert!(!should_pin_descriptor(true, true, true, true));
        assert!(should_pin_descriptor(false, false, true, false));

        let Some(host) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 8) else {
            return;
        };
        let mut tlas_desc = [0u32; 10];
        tlas_desc[1] = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
        tlas_desc[4] = 0x1000_0000;
        let tlas = View::Shader(0, Some(tlas_desc));

        assert!(!is_texture_view(&tlas));
        assert!(heap.note_buffer(2, Some(&tlas), false).is_empty());
        assert!(heap.texture_slots_due(u64::MAX, 8).0.is_empty());

        null_for(&tlas, heap.at(2));
        create_null_rtas_view(&host.device, heap.at(3));
        // SAFETY: plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());

        let mut slot = [0u32; 4];
        let handle = slot.as_mut_ptr() as u64;
        crate::descriptor::record(handle, tlas);

        let initial_gen = crate::hwrt::tlas_generation();
        assert!(heap.mirror(2, handle, true).is_some());
        assert!(heap.made(2));
        assert_ne!(heap.quick_key(2), 0);
        assert!(!heap.tlas_gen_stale(2));
        assert_eq!(heap.tlas_gen[2].load(Ordering::Acquire), initial_gen);

        let next_gen = crate::hwrt::bump_tlas_generation_for_test();
        assert!(heap.tlas_gen_stale(2));

        assert!(heap.mirror(2, handle, true).is_some());
        assert!(!heap.tlas_gen_stale(2));
        assert_eq!(heap.tlas_gen[2].load(Ordering::Acquire), next_gen);

        let _lock = heap.made.lock(2);
        heap.unmake(2);
        drop(_lock);
        assert!(!heap.made(2));
        assert_eq!(heap.quick_key(2), 0);
        assert_eq!(heap.tlas_gen[2].load(Ordering::Acquire), 0);
        assert!(!heap.tlas_gen_stale(2));
    }

    #[test]
    fn rtas_bindless_and_dynamic_slots_refresh_and_retire_blas_pins() {
        use std::sync::Arc;
        use windows::core::Interface;
        let Some(host) = host() else {
            return;
        };
        let Some(heap) = HostHeap::new(false, 8) else {
            return;
        };
        let props = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 256,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let make_buf = || -> ID3D12Resource {
            let mut res: Option<ID3D12Resource> = None;
            // SAFETY: valid buffer desc on live device.
            unsafe {
                host.device.CreateCommittedResource(
                    &props,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut res,
                )
            }
            .expect("test buffer");
            res.unwrap()
        };
        let buf1 = make_buf();
        let buf2 = make_buf();
        let other = make_buf();
        // SAFETY: live default buffers.
        let va1 = unsafe { buf1.GetGPUVirtualAddress() };
        let va2 = unsafe { buf2.GetGPUVirtualAddress() };
        let pin1: Arc<dyn std::any::Any + Send + Sync> = Arc::new(1u64);
        let pin2: Arc<dyn std::any::Any + Send + Sync> = Arc::new(2u64);

        let key = (1u64 << 32) | 7u64;
        let console_va = 0x2000_0000u64;

        // Bindless slot starts null (`cur_gpu_va = 0`, `made = 0`).
        null_rtas_view_for(true, heap.at(2));
        heap.track_rtas(2, key, console_va, 0, 0, false);
        assert_eq!(heap.rtas_count.load(Ordering::Acquire), 1);
        assert_eq!(heap.pin_count.load(Ordering::Acquire), 0);
        assert!(!heap.made(2));

        // Still absent at generation 10 -> stays unpinned null, synced to gen 10.
        heap.refresh_rtas_slots_with(true, || 10, |_| None);
        assert!(!heap.made(2));
        assert_eq!(heap.pin_count.load(Ordering::Acquire), 0);
        assert_eq!(heap.rtas_count.load(Ordering::Acquire), 1);

        // Same-submission / later-frame TLAS publication -> bindless slot resolves & pins `pin1`.
        heap.refresh_rtas_slots_with(true, || 11, |va| {
            assert_eq!(va, console_va);
            Some((va1, buf1.clone(), pin1.clone()))
        });
        assert!(heap.made(2));
        assert_eq!(heap.quick_key(2), key);
        assert_eq!(heap.tlas_gen[2].load(Ordering::Acquire), 11);
        assert_eq!(heap.pin_count.load(Ordering::Acquire), 1);
        assert!(heap.same_rtas_pin(2, &pin1));
        assert_eq!(
            heap.kept_in(2).map(|r| r.as_raw()),
            Some(buf1.as_raw())
        );

        // TLAS rebuilt to `va2`/`pin2` -> updates descriptor & retires `pin1`.
        heap.refresh_rtas_slots_with(true, || 12, |_| Some((va2, buf2.clone(), pin2.clone())));
        assert_eq!(heap.tlas_gen[2].load(Ordering::Acquire), 12);
        assert_eq!(heap.pin_count.load(Ordering::Acquire), 1);
        assert!(!heap.same_rtas_pin(2, &pin1));
        assert!(heap.same_rtas_pin(2, &pin2));
        assert_eq!(
            heap.kept_in(2).map(|r| r.as_raw()),
            Some(buf2.as_raw())
        );

        // TLAS evicted/hidden -> reverts bindless slot to null & retires `pin2`, but keeps tracking.
        heap.refresh_rtas_slots_with(true, || 13, |_| None);
        assert!(!heap.made(2));
        assert_eq!(heap.quick_key(2), 0);
        assert_eq!(heap.tlas_gen[2].load(Ordering::Acquire), 0);
        assert!(heap.kept_in(2).is_none());
        assert_eq!(heap.pin_count.load(Ordering::Acquire), 0);
        assert_eq!(heap.rtas_count.load(Ordering::Acquire), 1);

        // Re-published -> bindless slot revives cleanly.
        heap.refresh_rtas_slots_with(true, || 14, |_| Some((va2, buf2.clone(), pin2.clone())));
        assert!(heap.made(2));
        assert_eq!(heap.pin_count.load(Ordering::Acquire), 1);
        assert!(heap.same_rtas_pin(2, &pin2));

        // Non-RTAS overwrite clears the pin; `unmake` untracks the bindless slot.
        heap.keep_ref(2, Some(&other));
        assert_eq!(heap.pin_count.load(Ordering::Acquire), 0);
        assert_eq!(
            heap.kept_in(2).map(|r| r.as_raw()),
            Some(other.as_raw())
        );
        let _lock = heap.made.lock(2);
        heap.unmake(2);
        drop(_lock);
        assert_eq!(heap.rtas_count.load(Ordering::Acquire), 0);
        assert_eq!(heap.pin_count.load(Ordering::Acquire), 0);

        // Dynamic slot resolves before submit and untracks + retires pin on `release`.
        let dyn_slot = heap.dynamic(1).expect("dynamic slot");
        assert!(dyn_slot >= heap.count);
        null_rtas_view_for(true, heap.at(dyn_slot));
        heap.track_rtas(dyn_slot, 0, console_va, 0, 0, true);
        heap.refresh_rtas_slots_with(true, || 15, |_| Some((va1, buf1.clone(), pin1.clone())));
        assert_eq!(heap.rtas_count.load(Ordering::Acquire), 1);
        assert_eq!(heap.pin_count.load(Ordering::Acquire), 1);
        assert!(heap.same_rtas_pin(dyn_slot, &pin1));
        heap.release(heap.id(), dyn_slot, 1);
        assert_eq!(heap.rtas_count.load(Ordering::Acquire), 0);
        assert_eq!(heap.pin_count.load(Ordering::Acquire), 0);

        // `make_null_settled` and `release_batch` also untrack and retire dynamic RTAS pins.
        let dyn_a = heap.dynamic(1).expect("dynamic slot a");
        let dyn_b = heap.dynamic(1).expect("dynamic slot b");
        heap.track_rtas(dyn_a, 0, console_va, 0, 0, true);
        heap.track_rtas(dyn_b, 0, console_va, 0, 0, true);
        heap.refresh_rtas_slots_with(true, || 16, |_| Some((va1, buf1.clone(), pin1.clone())));
        assert_eq!(heap.rtas_count.load(Ordering::Acquire), 2);
        assert_eq!(heap.pin_count.load(Ordering::Acquire), 2);
        let mut copies = PendingCopies::new();
        heap.make_null_settled(dyn_a, &mut copies);
        copies.flush();
        assert_eq!(heap.rtas_count.load(Ordering::Acquire), 1);
        assert_eq!(heap.pin_count.load(Ordering::Acquire), 1);
        heap.release_batch(&[(heap.id(), dyn_a, 1), (heap.id(), dyn_b, 1)]);
        assert_eq!(heap.rtas_count.load(Ordering::Acquire), 0);
        assert_eq!(heap.pin_count.load(Ordering::Acquire), 0);

        crate::descriptor::refresh_rtas_heaps();

        // SAFETY: plain device health check.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    #[test]
    fn hwrt_active_gates_null_rtas_view_and_should_pin_descriptor() {
        // Inactive runtime (`hwrt::active() == false`) must still pin descriptors
        // and emit zeroed raw buffer fallbacks instead of RTAS SRVs.
        assert!(should_pin_descriptor(false, true, false, false));
        assert!(should_pin_descriptor(false, true, false, true));
        assert!(!should_pin_descriptor(false, true, true, false));
        assert!(should_pin_descriptor(false, true, true, true));
        assert!(!should_pin_descriptor(true, true, false, true));
        assert!(!should_pin_descriptor(true, true, true, true));

        let Some(host) = host() else {
            return;
        };
        let Some(heap) = HostHeap::new(false, 8) else {
            return;
        };
        null_rtas_view_for(false, heap.at(4));
        null_rtas_view_for(true, heap.at(5));
        // SAFETY: plain device health check.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }
}

#[cfg(test)]
mod texture_safe_show_policy_tests {
    use super::{
        SAFE_SHOW_MAX_WAIT_FRAMES, UPLOAD_GIVE_UP, UploadWait, parse_safe_show, parse_show_after,
        requeue_flip_after, show_uploaded, upload_wait,
    };
    use std::ffi::OsStr;

    #[test]
    fn safe_show_defaults_on_and_drives_show_after() {
        assert!(parse_safe_show(None));
        assert!(parse_safe_show(Some(OsStr::new("1"))));
        assert!(!parse_safe_show(Some(OsStr::new("0"))));

        assert!(parse_show_after(None, true));
        assert!(!parse_show_after(None, false));
        assert!(!parse_show_after(Some(OsStr::new("0")), true));
        assert!(parse_show_after(Some(OsStr::new("1")), false));
    }

    #[test]
    fn requeue_target_waits_only_for_inflight_submission() {
        assert_eq!(requeue_flip_after(50, 40, 0), Some(50));
        assert_eq!(requeue_flip_after(50, 40, SAFE_SHOW_MAX_WAIT_FRAMES), None);
        assert_eq!(requeue_flip_after(0, 40, 0), None);
        assert_eq!(requeue_flip_after(40, 40, 0), None);
    }

    #[test]
    fn a_held_slot_waits_for_its_upload_and_gives_up_after_a_while() {
        let mut waited = 0;
        for _ in 1..UPLOAD_GIVE_UP {
            assert_eq!(upload_wait(u64::MAX, &mut waited), UploadWait::Keep);
        }
        assert_eq!(upload_wait(u64::MAX, &mut waited), UploadWait::GiveUp);
        let mut waited = 5;
        assert_eq!(upload_wait(41, &mut waited), UploadWait::Known(41));
        assert_eq!(upload_wait(0, &mut waited), UploadWait::Known(0));
        assert_eq!(waited, 5, "a known upload is not counted as a wait");
    }

    #[test]
    fn an_upload_has_run_when_its_submission_has_finished() {
        use crate::resource::upload_stamp_ran as ran;
        assert!(!ran(u64::MAX, u64::MAX - 1), "none yet");
        assert!(!ran(12, 11), "carried by a submission still running");
        assert!(ran(12, 12));
        assert!(ran(12, 99));
        assert!(ran(0, 0), "done at once");
    }

    #[test]
    fn slots_are_made_at_once_unless_asked() {
        if std::env::var_os("VICTORY_SHOW_UPLOADED").is_none() {
            assert!(!show_uploaded());
        }
    }

    #[test]
    fn listed_views_skip_raw_twin_when_heap_has_no_twins() {
        use super::{D3D12_CPU_DESCRIPTOR_HANDLE, listed_twin_slot};
        let slot = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x1234 };
        assert!(listed_twin_slot(true, false, slot).is_none());
        assert!(listed_twin_slot(false, false, slot).is_none());
        assert!(listed_twin_slot(false, true, slot).is_none());
        assert_eq!(listed_twin_slot(true, true, slot).map(|h| h.ptr), Some(0x1234));
    }
}

#[cfg(test)]
mod cbv_batch_tests {
    use super::{cbv_chunk_len, coalesce_cbv_ranges};

    #[test]
    fn cbv_chunk_splits_on_duplicate_slot_and_coalesces_runs() {
        let slots = [
            (10u32, 0x1000u64, 64u32),
            (11, 0x1100, 64),
            (12, 0x1200, 64),
            (20, 0x2000, 128),
            (21, 0x2100, 128),
            (11, 0x1300, 64), // duplicate of slot 11 must flush prior chunk
        ];
        assert_eq!(cbv_chunk_len(&slots, 64), 5);
        assert_eq!(cbv_chunk_len(&slots, 2), 2);
        let mut starts = [0u32; 64];
        let mut sizes = [0u32; 64];
        let ranges = coalesce_cbv_ranges(&slots[..5], &mut starts, &mut sizes);
        assert_eq!(ranges, 2);
        assert_eq!(&starts[..2], &[10, 20]);
        assert_eq!(&sizes[..2], &[3, 2]);
    }
}

#[cfg(test)]
mod pending_copies_tests {
    use super::{
        CopyEntry, HostHeap, PENDING_COPY_CAP, PendingCopies, RAW_TWINS, SRC_TAG_LISTED,
        SRC_TAG_STAGE, coalesce_copy_entries, host,
    };
    use crate::descriptor::View;
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

    fn entry(
        dst_slot: u32,
        dst_ptr: usize,
        src_ptr: usize,
        src_step: usize,
        src_tag: u8,
    ) -> CopyEntry {
        CopyEntry {
            dst_slot,
            dst: D3D12_CPU_DESCRIPTOR_HANDLE { ptr: dst_ptr },
            src: D3D12_CPU_DESCRIPTOR_HANDLE { ptr: src_ptr },
            src_step,
            src_tag,
        }
    }

    #[test]
    fn coalesces_contiguous_out_of_order_and_splits_primary_twin_boundary() {
        // Contiguous dst and src collapse to a single range on both sides.
        let mut simple = [
            entry(10, 1000, 2000, 32, SRC_TAG_STAGE),
            entry(11, 1032, 2032, 32, SRC_TAG_STAGE),
            entry(12, 1064, 2064, 32, SRC_TAG_STAGE),
        ];
        let batch = coalesce_copy_entries(&mut simple, true, 32);
        assert_eq!(batch.total, 3);
        assert_eq!(batch.dst_ranges, 1);
        assert_eq!(batch.dst_sizes[0], 3);
        assert_eq!(batch.src_ranges, 1);
        assert_eq!(batch.src_sizes[0], 3);

        // Out-of-order entries sort by dst_slot and coalesce both dst and src.
        let mut unsorted = [
            entry(12, 1064, 2064, 32, SRC_TAG_STAGE),
            entry(10, 1000, 2000, 32, SRC_TAG_STAGE),
            entry(11, 1032, 2032, 32, SRC_TAG_STAGE),
        ];
        let batch = coalesce_copy_entries(&mut unsorted, false, 32);
        assert_eq!(batch.dst_ranges, 1);
        assert_eq!(batch.src_ranges, 1);
        assert_eq!(batch.dst_starts[0].ptr, 1000);
        assert_eq!(batch.src_starts[0].ptr, 2000);

        // Mixed source heaps never coalesce src ranges even when dst is contiguous.
        let mut mixed = [
            entry(20, 4000, 5000, 32, SRC_TAG_STAGE),
            entry(21, 4032, 5032, 32, SRC_TAG_LISTED),
            entry(22, 4064, 5064, 32, SRC_TAG_STAGE),
        ];
        let batch = coalesce_copy_entries(&mut mixed, true, 32);
        assert_eq!(batch.dst_ranges, 1);
        assert_eq!(batch.src_ranges, 3);
        assert_eq!(&batch.src_sizes[..3], &[1, 1, 1]);

        // Primary slots [0..RAW_TWINS) and twin slots [RAW_TWINS..) are partitioned separately
        // so RAW_TWINS - 1 and RAW_TWINS are never coalesced into a single dst range even with
        // contiguous pointers.
        let flushed_batches: std::cell::RefCell<Vec<(Vec<u32>, usize, Vec<u32>)>> =
            std::cell::RefCell::new(Vec::new());
        let record_flush = |entries: &mut [CopyEntry], sorted: bool, dst_step: usize| {
            let batch = coalesce_copy_entries(entries, sorted, dst_step);
            let slots = entries.iter().map(|e| e.dst_slot).collect();
            let sizes = batch.dst_sizes[..batch.dst_ranges].to_vec();
            flushed_batches.borrow_mut().push((slots, batch.dst_ranges, sizes));
        };
        let mut boundary = PendingCopies::new();
        boundary.bind_heap(1, 32);
        boundary.push_entry_with(entry(RAW_TWINS - 1, 0x1000, 0x8000, 32, SRC_TAG_STAGE), record_flush);
        boundary.push_entry_with(entry(RAW_TWINS, 0x1020, 0x8020, 32, SRC_TAG_STAGE), record_flush);
        assert_eq!(boundary.primaries.len, 1);
        assert_eq!(boundary.primaries.entries[0].dst_slot, RAW_TWINS - 1);
        assert_eq!(boundary.twins.len, 1);
        assert_eq!(boundary.twins.entries[0].dst_slot, RAW_TWINS);
        boundary.flush_with(record_flush);
        assert_eq!(flushed_batches.borrow().len(), 2);
        assert_eq!(flushed_batches.borrow()[0], (vec![RAW_TWINS - 1], 1, vec![1]));
        assert_eq!(flushed_batches.borrow()[1], (vec![RAW_TWINS], 1, vec![1]));

        // Out-of-order push followed by a duplicate slot flushes the prior partition before
        // accepting the newer write.
        flushed_batches.borrow_mut().clear();
        let mut dup = PendingCopies::new();
        dup.push_entry_with(entry(10, 100, 200, 32, SRC_TAG_LISTED), record_flush);
        dup.push_entry_with(entry(8, 68, 232, 32, SRC_TAG_LISTED), record_flush);
        assert!(!dup.primaries.sorted);
        dup.push_entry_with(entry(10, 100, 264, 32, SRC_TAG_LISTED), record_flush);
        assert_eq!(flushed_batches.borrow().len(), 1);
        assert_eq!(flushed_batches.borrow()[0].0, vec![8, 10]);
        assert_eq!(dup.primaries.len, 1);
        assert!(dup.primaries.sorted);
        assert_eq!(dup.primaries.entries[0].dst_slot, 10);
        assert_eq!(dup.primaries.entries[0].src.ptr, 264);
        dup.flush_with(record_flush);
        assert_eq!(flushed_batches.borrow().len(), 2);

        // Pushing past PENDING_COPY_CAP flushes cleanly before accepting slot 65.
        flushed_batches.borrow_mut().clear();
        let mut overflow = PendingCopies::new();
        for i in 0..=PENDING_COPY_CAP {
            overflow.push_entry_with(
                entry(
                    100 + i as u32,
                    1000 + i * 32,
                    2000 + i * 32,
                    32,
                    SRC_TAG_LISTED,
                ),
                record_flush,
            );
        }
        assert_eq!(flushed_batches.borrow().len(), 1);
        assert_eq!(flushed_batches.borrow()[0].0.len(), PENDING_COPY_CAP);
        assert_eq!(flushed_batches.borrow()[0].2, vec![PENDING_COPY_CAP as u32]);
        assert_eq!(overflow.primaries.len, 1);
        assert_eq!(overflow.primaries.entries[0].dst_slot, 100 + PENDING_COPY_CAP as u32);
        overflow.flush_with(record_flush);
        assert_eq!(flushed_batches.borrow().len(), 2);
    }

    #[test]
    fn direct_cbv_make_at_and_null_settled_preserve_twins_and_metadata() {
        let Some(host) = host() else {
            return;
        };
        let Some(heap) = HostHeap::new(false, 8) else {
            return;
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let props = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: plain default buffer creation on the live host device.
        unsafe {
            host.device.CreateCommittedResource(
                &props,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut res,
            )
        }
        .expect("test buffer");
        let buf = res.expect("buffer");
        // SAFETY: plain device health query.
        let check_alive = |step: &str| {
            let reason = unsafe { host.device.GetDeviceRemovedReason() };
            assert!(reason.is_ok(), "device removed at {step}: {reason:?}");
        };
        check_alive("after buffer creation");
        // SAFETY: live committed buffer VA.
        let gpu_va = unsafe { buf.GetGPUVirtualAddress() };
        let s0 = heap.dynamic(2).expect("dynamic slots");
        let s1 = s0 + 1;
        let has_twins = !heap.twins.is_empty();
        // Seed non-zero stride & address to confirm `commit_direct_cbv` clears both.
        heap.write_stride(s0, 0x1234);
        heap.write_address(s0, 0x5678);

        let mut copies = PendingCopies::new();
        heap.commit_direct_cbv(s0, buf.clone(), gpu_va, gpu_va + 256, 256, &mut copies);
        heap.commit_direct_cbv(s1, buf.clone(), gpu_va, gpu_va, 0, &mut copies);
        check_alive("before first flush");
        copies.flush();
        check_alive("after first flush");

        if let Some((_, _, data)) = heap.strides {
            // SAFETY: inside `SLOT_STRIDES_COUNT` mapping of `heap.strides`.
            assert_eq!(unsafe { *(data as *const u32).add(s0 as usize) }, 0);
        }
        if let Some((_, _, data)) = heap.addresses {
            // SAFETY: inside `SLOT_STRIDES_COUNT` mapping of `heap.addresses`.
            assert_eq!(unsafe { *(data as *const u64).add(s0 as usize) }, 0);
        }
        assert_eq!(heap.twins.get(s0 as usize).is_some_and(|t| t.load(Relaxed)), has_twins);
        assert!(!heap.twins.get(s1 as usize).is_some_and(|t| t.load(Relaxed)));
        assert!(heap.kept_in(s0).is_some());
        assert!(heap.kept_in(s1).is_some());

        // Shrinking size to 0 clears any prior raw twin via batched staging.
        heap.commit_direct_cbv(s0, buf, gpu_va, gpu_va, 0, &mut copies);
        copies.flush();
        check_alive("after shrink flush");
        assert!(!heap.twins.get(s0 as usize).is_some_and(|t| t.load(Relaxed)));

        // Non-CBV make_at_settled followed by make_null_settled clears metadata cleanly.
        let mut srv_desc = [0u32; 10];
        srv_desc[1] = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
        srv_desc[4] = 0x1000_0000;
        heap.make_at_settled(s0, &View::Shader(0, Some(srv_desc)), &mut copies);
        heap.make_null_settled(s1, &mut copies);
        copies.flush();
        check_alive("after make_at + make_null flush");
        assert!(heap.kept_in(s1).is_none());
        heap.make_null_settled(s0, &mut copies);
        copies.flush();
        check_alive("after final make_null flush");
        assert!(heap.kept_in(s0).is_none());

        heap.release_batch(&[(heap.id(), s0, 2)]);
        check_alive("after release_batch");
    }

    #[test]
    fn pending_copies_gpu_readback() {
        use windows::core::Interface;
        let Some(host) = host() else {
            return;
        };
        let Some(heap) = HostHeap::new(false, 64) else {
            return;
        };
        const N: usize = 80;
        let first = heap.dynamic(N as u32).expect("80 dynamic slots");
        // Also allocate a gap + second dynamic range in the SAME PendingCopies batch so `dst_ranges > 1`
        // AND `src_ranges > 1` in `CopyDescriptors`!
        let gap = heap.dynamic(5).expect("gap slots");
        let second_base = heap.dynamic(12).expect("second table slots");
        let check_alive = |step: &str| {
            let reason = unsafe { host.device.GetDeviceRemovedReason() };
            assert!(reason.is_ok(), "device removed at {step}: {reason:?}");
        };

        // 1. Constant upload buffer for commit_direct_cbv (5 x 256-byte slices).
        let (cb_buf, cb_ptr) = host.upload_buffer(5 * 256).expect("cb upload");
        let cb_base_gpu = unsafe { cb_buf.GetGPUVirtualAddress() };
        for i in 0..5u32 {
            // SAFETY: within 5 * 256 mapped upload buffer.
            unsafe {
                let p = cb_ptr.add(i as usize * 256).cast::<u32>();
                p.write(0x1111_0000 + i);
                p.add(1).write(0xAAAA_0000 + i);
            }
        }

        // 2. Shadow-backed memory for Buffer SRVs (`ByteAddressBuffer`).
        // Allocate aligned region of 72 * 256 bytes.
        let backing = vec![0u32; (72 * 256 + 4096) / 4];
        let mem_base = (backing.as_ptr() as u64).next_multiple_of(4096);
        let mem_len = 72 * 256u64;
        // Write unique u32 marker at each 256-byte slot BEFORE shadow lookup or copy.
        for i in 0..72usize {
            let p = (mem_base as *mut u32).wrapping_add(i * 64);
            // SAFETY: inside `backing`.
            unsafe { p.write(0x2222_0000 + i as u32) };
        }
        // Build Placed ByteAddressBuffer View helper.
        let make_raw_view = |idx: usize| -> View {
            let resource: [u32; 14] = [1, 0, 0, 0, 256, 0, 1, 1 | (1 << 16), 0, 1, 0, 1, 0, 0];
            let mut desc = [0u32; 16];
            desc[..10].copy_from_slice(&[39, 1, 5768, 0, 0, 0, 64, 0, 1, 0]);
            let addr = mem_base + (idx as u64) * 256;
            desc[10] = addr as u32;
            desc[11] = (addr >> 32) as u32;
            View::Placed(false, resource, desc)
        };
        // Ensure a single Shadow covers [mem_base..mem_base + mem_len) by calling shadow::find,
        // and prepare a source upload buffer to copy backing bytes into shadow.buffer.
        let shadow = crate::shadow::find(mem_base, mem_len).expect("shadow");
        let (srv_src_up, srv_src_ptr) = host.upload_buffer(shadow.width().max(mem_len)).expect("srv upload");
        // SAFETY: mapped upload buffer >= mem_len bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(mem_base as *const u8, srv_src_ptr, mem_len as usize);
        }

        // Record descriptor slots for all 72 SRVs so `make_listed_batched` works.
        let mut slot_mem = vec![[0u32; 4]; 72];
        let mut words_list = Vec::with_capacity(72);
        let mut views_list = Vec::with_capacity(72);
        for i in 0..72usize {
            let v = make_raw_view(i);
            let h = slot_mem[i].as_mut_ptr() as u64;
            crate::descriptor::record(h, v.clone());
            words_list.push(crate::descriptor::record_at(h).expect("words"));
            views_list.push(v);
        }

        // 3. Create 2 R32_UINT 1x1 Texture2Ds to verify Texture2D descriptors copied via PendingCopies.
        let make_tex = |tag: &str| -> ID3D12Resource {
            let mut t: Option<ID3D12Resource> = None;
            let td = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 1,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                ..Default::default()
            };
            let hp = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            unsafe {
                host.device.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut t)
            }
            .expect(tag);
            t.unwrap()
        };
        let tex0 = make_tex("tex0");
        let tex1 = make_tex("tex1");
        let (tex_up, tex_up_ptr) = host.upload_buffer(1024).expect("tex upload");
        unsafe {
            tex_up_ptr.cast::<u32>().write(0xCAFE_0001);
            tex_up_ptr.add(512).cast::<u32>().write(0xCAFE_0002);
        }

        // Allocate a scratch non-shader-visible heap just to create the 2 Texture2D SRVs into PendingCopies,
        // exercising mixed non-listed CPU handles as well as ListViews & PendingStage.
        let tex_cpu_heap: ID3D12DescriptorHeap = unsafe {
            host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 2,
                ..Default::default()
            })
        }
        .unwrap();
        let tex_step = unsafe {
            host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize
        };
        let tex_h0 = unsafe { tex_cpu_heap.GetCPUDescriptorHandleForHeapStart() };
        let tex_h1 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: tex_h0.ptr + tex_step };
        let tex_srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
            },
        };
        unsafe {
            host.device.CreateShaderResourceView(&tex0, Some(&tex_srv_desc), tex_h0);
            host.device.CreateShaderResourceView(&tex1, Some(&tex_srv_desc), tex_h1);
        }

        // Populate all 80 dynamic slots + 12 second-table slots via PendingCopies mixing every path!
        const TOTAL_OUT: usize = N + 12;
        let mut expected = [0u32; TOTAL_OUT];
        {
            let mut copies = PendingCopies::new();
            // Slots 0..4: commit_direct_cbv, writing slot 3 before slot 2, then overwriting slot 2!
            heap.commit_direct_cbv(first, cb_buf.clone(), cb_base_gpu, cb_base_gpu, 256, &mut copies);
            heap.commit_direct_cbv(first + 1, cb_buf.clone(), cb_base_gpu, cb_base_gpu + 256, 256, &mut copies);
            heap.commit_direct_cbv(first + 3, cb_buf.clone(), cb_base_gpu, cb_base_gpu + 3 * 256, 256, &mut copies);
            heap.commit_direct_cbv(first + 2, cb_buf.clone(), cb_base_gpu, cb_base_gpu + 2 * 256, 256, &mut copies);
            heap.commit_direct_cbv(first + 2, cb_buf.clone(), cb_base_gpu, cb_base_gpu + 4 * 256, 256, &mut copies);
            expected[0] = 0x1111_0000;
            expected[1] = 0x1111_0001;
            expected[2] = 0x1111_0004;
            expected[3] = 0x1111_0003;

            // Slots 4..76: Buffer SRVs mixing make_listed_batched, make_at_settled, make_null_settled, duplicates, and out-of-order.
            let rec = 0x7777_0001u64;
            let mut order: Vec<usize> = (0..72).collect();
            order.swap(68, 70); // force unsorted flush on second chunk
            for &i in &order {
                let slot = first + 4 + i as u32;
                if i == 10 || i == 65 {
                    heap.make_null_settled(slot, &mut copies);
                    expected[4 + i] = 0;
                } else if i % 5 == 0 {
                    heap.make_at_settled(slot, &views_list[i], &mut copies);
                    expected[4 + i] = 0x2222_0000 + i as u32;
                } else {
                    // Also make slot 8 and 9 share `words_list[8]` to test repeated ListViews handle in one batch.
                    let wi = if i == 9 { 8 } else { i };
                    assert!(heap.make_listed_batched(rec, words_list[wi], slot, &mut copies).is_some());
                    expected[4 + i] = 0x2222_0000 + wi as u32;
                }
            }

            // Slots 76..80: Texture2D SRVs + null, pushing from external non-shader-visible heap into same PendingCopies!
            copies.bind_heap(heap.id(), heap.step as usize);
            copies.push_entry(CopyEntry {
                dst_slot: first + 76,
                dst: heap.cpu_inner(first + 76, true),
                src: tex_h0,
                src_step: tex_step,
                src_tag: SRC_TAG_LISTED,
            });
            copies.push_entry(CopyEntry {
                dst_slot: first + 77,
                dst: heap.cpu_inner(first + 77, true),
                src: tex_h1,
                src_step: tex_step,
                src_tag: SRC_TAG_LISTED,
            });
            heap.make_null_settled(first + 78, &mut copies);
            heap.make_null_settled(first + 79, &mut copies);
            expected[76] = 0xCAFE_0001;
            expected[77] = 0xCAFE_0002;
            expected[78] = 0;
            expected[79] = 0;

            // Second discontiguous range [second_base..second_base+12) in the SAME PendingCopies batch!
            heap.commit_direct_cbv(second_base, cb_buf.clone(), cb_base_gpu, cb_base_gpu + 256, 256, &mut copies);
            heap.commit_direct_cbv(second_base + 1, cb_buf.clone(), cb_base_gpu, cb_base_gpu + 3 * 256, 256, &mut copies);
            expected[80] = 0x1111_0001;
            expected[81] = 0x1111_0003;
            for k in 0..10u32 {
                let slot = second_base + 2 + k;
                let idx = (k as usize) * 3;
                if k % 3 == 0 {
                    heap.make_at_settled(slot, &views_list[idx], &mut copies);
                } else {
                    assert!(heap.make_listed_batched(rec, words_list[idx], slot, &mut copies).is_some());
                }
                expected[82 + k as usize] = 0x2222_0000 + idx as u32;
            }

            copies.flush();
        }
        check_alive("after PendingCopies flush");

        const SHADER: &str = r#"
#define RS "DescriptorTable(CBV(b0, numDescriptors=4), SRV(t0, numDescriptors=72), SRV(t0, numDescriptors=4, space=1)), DescriptorTable(CBV(b0, numDescriptors=2, space=2), SRV(t0, numDescriptors=10, space=2)), UAV(u0)"
struct Cb { uint4 v; };
ConstantBuffer<Cb> cb[4] : register(b0);
ByteAddressBuffer srv[72] : register(t0);
Texture2D<uint> tex[4] : register(t0, space1);
ConstantBuffer<Cb> cb2[2] : register(b0, space2);
ByteAddressBuffer srv2[10] : register(t0, space2);
RWByteAddressBuffer out_buf : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    for (uint i = 0; i < 4; i++) {
        out_buf.Store(i * 4, cb[i].v.x);
    }
    for (uint j = 0; j < 72; j++) {
        out_buf.Store((4 + j) * 4, srv[j].Load(0));
    }
    for (uint k = 0; k < 4; k++) {
        out_buf.Store((76 + k) * 4, tex[k].Load(int3(0, 0, 0)));
    }
    for (uint m = 0; m < 2; m++) {
        out_buf.Store((80 + m) * 4, cb2[m].v.x);
    }
    for (uint p = 0; p < 10; p++) {
        out_buf.Store((82 + p) * 4, srv2[p].Load(0));
    }
}
"#;
        let code = crate::host::compile(SHADER, windows::core::s!("main"), windows::core::s!("cs_5_1"))
            .expect("compile shader");
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).unwrap();
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .unwrap();

            let mut out_res: Option<ID3D12Resource> = None;
            let mut rb_res: Option<ID3D12Resource> = None;
            let buf_desc = |flags, width| D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: width,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: flags,
                ..Default::default()
            };
            host.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &buf_desc(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, 512),
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    None,
                    &mut out_res,
                )
                .unwrap();
            host.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &buf_desc(D3D12_RESOURCE_FLAG_NONE, 512),
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut rb_res,
                )
                .unwrap();
            let out_res = out_res.unwrap();
            let rb_res = rb_res.unwrap();

            let alloc: ID3D12CommandAllocator = host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList =
                host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();

            let barrier = |res: &ID3D12Resource, before, after| D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: before,
                        StateAfter: after,
                    }),
                },
            };

            // Upload shadow buffer bytes (only needed if shadow isn't ALREADY upload/same buffer; transition works if DEFAULT)
            let mut heap_props = D3D12_HEAP_PROPERTIES::default();
            shadow.buffer.GetHeapProperties(Some(&mut heap_props), None).unwrap();
            if heap_props.Type == D3D12_HEAP_TYPE_UPLOAD {
                let mut p = std::ptr::null_mut();
                shadow.buffer.Map(0, None, Some(&mut p)).unwrap();
                std::ptr::copy_nonoverlapping(mem_base as *const u8, p.cast::<u8>().add(shadow.offset(mem_base) as usize), mem_len as usize);
                shadow.buffer.Unmap(0, None);
            } else {
                let b_s0 = barrier(&shadow.buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
                list.ResourceBarrier(&[b_s0]);
                list.CopyBufferRegion(&shadow.buffer, shadow.offset(mem_base), &srv_src_up, 0, mem_len);
                let b_s1 = barrier(&shadow.buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                list.ResourceBarrier(&[b_s1]);
            }

            // Upload 1x1 texels for tex0 and tex1.
            for (tex, src_off) in [(&tex0, 0u64), (&tex1, 512u64)] {
                let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::ManuallyDrop::new(Some(tex.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::ManuallyDrop::new(Some(tex_up.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: src_off,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
                                Width: 1,
                                Height: 1,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                };
                list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
                let bt = barrier(tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                list.ResourceBarrier(&[bt]);
            }

            list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            list.SetComputeRootDescriptorTable(0, heap.gpu_handle(first));
            list.SetComputeRootDescriptorTable(1, heap.gpu_handle(second_base));
            list.SetComputeRootUnorderedAccessView(2, out_res.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);

            let bo = barrier(&out_res, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            list.ResourceBarrier(&[bo]);
            list.CopyBufferRegion(&rb_res, 0, &out_res, 0, (TOTAL_OUT * 4) as u64);
            list.Close().unwrap();

            let cmd: ID3D12CommandList = list.cast().unwrap();
            host.queue().ExecuteCommandLists(&[Some(cmd)]);
            let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            host.queue().Signal(&fence, 1).unwrap();
            if fence.GetCompletedValue() < 1 {
                fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
            }
            check_alive("after GPU execution");

            let mut rb_ptr = std::ptr::null_mut();
            let range = D3D12_RANGE { Begin: 0, End: TOTAL_OUT * 4 };
            rb_res.Map(0, Some(&range), Some(&mut rb_ptr)).unwrap();
            let got = std::slice::from_raw_parts(rb_ptr.cast::<u32>(), TOTAL_OUT).to_vec();
            rb_res.Unmap(0, None);
            assert_eq!(got, expected, "GPU descriptor readback mismatch!");
        }

        heap.release_batch(&[
            (heap.id(), first, N as u32),
            (heap.id(), gap, 5),
            (heap.id(), second_base, 12),
        ]);
    }

    #[test]
    fn pending_copies_multithread_and_textures_gpu_readback() {
        use windows::core::Interface;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let Some(host) = host() else {
            return;
        };
        let Some(heap) = HostHeap::new(false, 256) else {
            return;
        };
        // 64x64 R32_UINT (Format = 41), 1 mip, 2D texture.
        let tex_res_desc = [3u32, 0, 0, 0, 64, 0, 64, 0x1_0001, 41, 1, 0, 0, 0, 0];
        let tex_bytes = crate::resource::placed_bytes(&tex_res_desc).expect("placed_bytes");
        const TEX_COUNT: usize = 8;
        let tex_mem = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                tex_bytes as usize * TEX_COUNT,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        } as u64;
        assert_ne!(tex_mem, 0);

        // Register placed textures via resource::texture_at + host_copy, and build View::Placed words & Views.
        let mut tex_copies = Vec::with_capacity(TEX_COUNT);
        let mut tex_views = Vec::with_capacity(TEX_COUNT);
        let mut tex_slot_mem = [[0u32; 4]; TEX_COUNT];
        let mut tex_words = Vec::with_capacity(TEX_COUNT);
        for t in 0..TEX_COUNT {
            let addr = tex_mem + (t as u64) * tex_bytes;
            let res_id = crate::resource::texture_at(addr, &tex_res_desc).expect("texture_at");
            let copy = crate::resource::host_copy(res_id).expect("host_copy");
            copy.ahead.store(2, std::sync::atomic::Ordering::Release);
            let mut d = [0u32; 16];
            d[..10].copy_from_slice(&[41, 4, 5768, 0, 0, 1, 0, 0, 0, 0]);
            d[10] = addr as u32;
            d[11] = (addr >> 32) as u32;
            let v = View::Placed(false, tex_res_desc, d);
            let h = tex_slot_mem[t].as_mut_ptr() as u64;
            crate::descriptor::record(h, v.clone());
            tex_words.push(crate::descriptor::record_at(h).expect("tex words"));
            tex_views.push(v);
            tex_copies.push(copy);
        }

        // CBVs & Shadow buffer SRVs shared across threads.
        let (cb_buf, cb_ptr) = host.upload_buffer(TEX_COUNT as u64 * 256).expect("cb upload");
        let cb_base_gpu = unsafe { cb_buf.GetGPUVirtualAddress() };
        for t in 0..TEX_COUNT {
            unsafe { cb_ptr.add(t * 256).cast::<u32>().write(0x3333_0000 + t as u32) };
        }

        let backing = vec![0u32; (TEX_COUNT * 256 + 4096) / 4];
        let mem_base = (backing.as_ptr() as u64).next_multiple_of(4096);
        let mem_len = TEX_COUNT as u64 * 256;
        for t in 0..TEX_COUNT {
            unsafe { (mem_base as *mut u32).wrapping_add(t * 64).write(0x4444_0000 + t as u32) };
        }
        let shadow = crate::shadow::find(mem_base, mem_len).expect("shadow");
        let (srv_up, srv_up_ptr) = host.upload_buffer(mem_len).expect("srv up");
        unsafe { std::ptr::copy_nonoverlapping(mem_base as *const u8, srv_up_ptr, mem_len as usize) };
        let mut buf_views = Vec::with_capacity(TEX_COUNT);
        let mut buf_words = Vec::with_capacity(TEX_COUNT);
        let mut buf_slot_mem = [[0u32; 4]; TEX_COUNT];
        for t in 0..TEX_COUNT {
            let res: [u32; 14] = [1, 0, 0, 0, 256, 0, 1, 1 | (1 << 16), 0, 1, 0, 1, 0, 0];
            let mut d = [0u32; 16];
            d[..10].copy_from_slice(&[39, 1, 5768, 0, 0, 0, 64, 0, 1, 0]);
            let addr = mem_base + (t as u64) * 256;
            d[10] = addr as u32;
            d[11] = (addr >> 32) as u32;
            let v = View::Placed(false, res, d);
            let h = buf_slot_mem[t].as_mut_ptr() as u64;
            crate::descriptor::record(h, v.clone());
            buf_words.push(crate::descriptor::record_at(h).expect("buf words"));
            buf_views.push(v);
        }

        // Register non-placed View::Shader object textures too (go into VIEWS + MirrorCache).
        let mut obj_slot_mem = [[0u32; 4]; TEX_COUNT];
        let mut obj_words = Vec::with_capacity(TEX_COUNT);
        let mut obj_res_ids = Vec::with_capacity(TEX_COUNT);
        for t in 0..TEX_COUNT {
            let addr = tex_mem + (t as u64) * tex_bytes;
            let res_id = crate::resource::texture_at(addr, &tex_res_desc).expect("texture_at obj");
            obj_res_ids.push(res_id);
            let d10 = [41u32, 4, 5768, 0, 0, 1, 0, 0, 0, 0];
            let v = View::Shader(res_id as usize, Some(d10));
            let h = obj_slot_mem[t].as_mut_ptr() as u64;
            crate::descriptor::record(h, v);
            obj_words.push(crate::descriptor::record_at(h).expect("obj words"));
        }

        // Test mirror_for_table_with on title slots [0..24):
        //   0..8 placed textures, 8..16 buffer SRVs, 16..24 View::Shader object textures (twice for MirrorCache hit).
        for t in 0..TEX_COUNT {
            let h_tex = tex_slot_mem[t].as_ptr() as u64;
            assert!(heap.mirror_for_table_with(t as u32, h_tex, |_| ()).is_some());
            assert!(heap.mirror_for_table_with(t as u32, h_tex, |_| ()).is_some());
            let h_buf = buf_slot_mem[t].as_ptr() as u64;
            assert!(heap.mirror_for_table_with((8 + t) as u32, h_buf, |_| ()).is_some());
            assert!(heap.mirror_for_table_with((8 + t) as u32, h_buf, |_| ()).is_some());
            let h_obj = obj_slot_mem[t].as_ptr() as u64;
            assert!(heap.mirror_for_table_with((16 + t) as u32, h_obj, |_| ()).is_some());
            assert!(heap.mirror_for_table_with((16 + t) as u32, h_obj, |_| ()).is_some());
        }
        // Overwrite title slot 0 with texture 3 via mirror_for_table_with, and forget/re-record slot 16.
        tex_slot_mem[0] = tex_slot_mem[3];
        let overwrite_seen = heap
            .mirror_for_table_with(0, tex_slot_mem[0].as_ptr() as u64, |v| {
                matches!(v, View::Placed(_, _, d) if (u64::from(d[10]) | (u64::from(d[11]) << 32)) == tex_mem + 3 * tex_bytes)
            })
            .expect("overwrite mirror");
        assert!(overwrite_seen);
        // forget obj_res_ids[0] -> invalidate MirrorCache & re-record pointing to texture 5!
        let old_obj_res = obj_res_ids[0] as usize;
        crate::descriptor::forget(old_obj_res);
        assert!(
            heap.mirror_for_table_with(16, obj_slot_mem[0].as_ptr() as u64, |_| ()).is_none(),
            "mirror_for_table_with after descriptor::forget must return None"
        );
        let alt_res = crate::resource::texture_at(tex_mem + 5 * tex_bytes, &tex_res_desc).expect("alt res");
        crate::descriptor::record(
            obj_slot_mem[0].as_mut_ptr() as u64,
            View::Shader(alt_res as usize, Some([41u32, 4, 5768, 0, 0, 1, 0, 0, 0, 0])),
        );
        assert!(heap.mirror_for_table_with(16, obj_slot_mem[0].as_ptr() as u64, |_| ()).is_some());
        assert!(heap.mirror_for_table_with(16, obj_slot_mem[0].as_ptr() as u64, |_| ()).is_some());
        obj_words[0] = crate::descriptor::record_at(obj_slot_mem[0].as_ptr() as u64).expect("updated obj words");

        // Spawn 8 concurrent threads building 2 tables each (= 16 dynamic tables of 16 slots each) on the SAME HostHeap!
        let mut results: Vec<(u32, [u32; 16])> = Vec::new();
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for tid in 0..TEX_COUNT {
                let heap = &heap;
                let cb_buf = &cb_buf;
                let tex_words = &tex_words;
                let tex_views = &tex_views;
                let obj_words = &obj_words;
                let buf_words = &buf_words;
                let buf_views = &buf_views;
                handles.push(s.spawn(move || {
                    let rec = 0x9000 + tid as u64;
                    let mut out = Vec::new();
                    let mut copies = PendingCopies::new();
                    for round in 0..2usize {
                        let first = heap.dynamic(16).expect("dynamic 16");
                        let mut exp = [0u32; 16];
                        // 0..2 CBVs
                        for c in 0..2usize {
                            let which = (tid + round + c) % TEX_COUNT;
                            heap.commit_direct_cbv(
                                first + c as u32,
                                cb_buf.clone(),
                                cb_base_gpu,
                                cb_base_gpu + (which as u64) * 256,
                                256,
                                &mut copies,
                            );
                            exp[c] = 0x3333_0000 + which as u32;
                        }
                        // 2..10 Buffer SRVs (half make_listed_batched, half make_at_settled)
                        for b in 0..8usize {
                            let which = (tid + round + b) % TEX_COUNT;
                            let slot = first + 2 + b as u32;
                            if b % 2 == 0 {
                                assert!(heap.make_listed_batched(rec, buf_words[which], slot, &mut copies).is_some());
                            } else {
                                heap.make_at_settled(slot, &buf_views[which], &mut copies);
                            }
                            exp[2 + b] = 0x4444_0000 + which as u32;
                        }
                        // 10..14 Mix of Placed & View::Shader Texture2D SRVs
                        for x in 0..4usize {
                            let which = (tid + round + x) % TEX_COUNT;
                            let slot = first + 10 + x as u32;
                            if x % 2 == 0 {
                                assert!(heap.make_listed_batched(rec, obj_words[which], slot, &mut copies).is_some());
                                exp[10 + x] = 0xCAFE_1000 + (if which == 0 { 5 } else { which }) as u32;
                            } else if x == 1 {
                                assert!(heap.make_listed_batched(rec, tex_words[which], slot, &mut copies).is_some());
                                exp[10 + x] = 0xCAFE_1000 + which as u32;
                            } else {
                                heap.make_at_settled(slot, &tex_views[which], &mut copies);
                                exp[10 + x] = 0xCAFE_1000 + which as u32;
                            }
                        }
                        // 14..16 Null SRVs
                        heap.make_null_settled(first + 14, &mut copies);
                        heap.make_null_settled(first + 15, &mut copies);
                        out.push((first, exp));
                    }
                    copies.flush();
                    out
                }));
            }
            for h in handles {
                results.extend(h.join().unwrap());
            }
        });
        // Add title slots [0..24) checked via two synthetic table dispatches:
        // [0..16): 0..2 CBV zeros (since title slots 0..8 are textures), wait — compute shader expects 0..2 CBV, 2..10 SRV, 10..16 Tex!
        // Let's also verify title slots directly with a second small shader below.

        const SHADER: &str = r#"
#define RS "DescriptorTable(CBV(b0, numDescriptors=2), SRV(t0, numDescriptors=8), SRV(t0, numDescriptors=6, space=1)), UAV(u0), RootConstants(num32BitConstants=1, b2)"
struct Cb { uint4 v; };
ConstantBuffer<Cb> cb[2] : register(b0);
ByteAddressBuffer srv[8] : register(t0);
Texture2D<uint> tex[6] : register(t0, space1);
RWByteAddressBuffer out_buf : register(u0);
cbuffer Off : register(b2) { uint out_idx; };
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    uint base = out_idx * 16;
    for (uint i = 0; i < 2; i++) out_buf.Store((base + i) * 4, cb[i].v.x);
    for (uint j = 0; j < 8; j++) out_buf.Store((base + 2 + j) * 4, srv[j].Load(0));
    for (uint k = 0; k < 6; k++) out_buf.Store((base + 10 + k) * 4, tex[k].Load(int3(0, 0, 0)));
}
"#;
        let code = crate::host::compile(SHADER, windows::core::s!("main"), windows::core::s!("cs_5_1"))
            .expect("compile shader");
        let (tex_up, tex_up_ptr) = host.upload_buffer(TEX_COUNT as u64 * 512).expect("tex up");
        for t in 0..TEX_COUNT {
            unsafe { tex_up_ptr.add(t * 512).cast::<u32>().write(0xCAFE_1000 + t as u32) };
        }
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).unwrap();
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                    ..Default::default()
                })
                .unwrap();
            let buf_desc = |flags, width| D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: width,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: flags,
                ..Default::default()
            };
            let mut out_res: Option<ID3D12Resource> = None;
            let mut rb_res: Option<ID3D12Resource> = None;
            let out_bytes = (results.len() * 16 * 4) as u64;
            host.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &buf_desc(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, out_bytes),
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    None,
                    &mut out_res,
                )
                .unwrap();
            host.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &buf_desc(D3D12_RESOURCE_FLAG_NONE, out_bytes),
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut rb_res,
                )
                .unwrap();
            let (out_res, rb_res) = (out_res.unwrap(), rb_res.unwrap());
            let alloc: ID3D12CommandAllocator = host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList =
                host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            let barrier = |res: &ID3D12Resource, before, after| D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: before,
                        StateAfter: after,
                    }),
                },
            };

            let mut heap_props = D3D12_HEAP_PROPERTIES::default();
            shadow.buffer.GetHeapProperties(Some(&mut heap_props), None).unwrap();
            if heap_props.Type == D3D12_HEAP_TYPE_UPLOAD {
                let mut p = std::ptr::null_mut();
                shadow.buffer.Map(0, None, Some(&mut p)).unwrap();
                std::ptr::copy_nonoverlapping(mem_base as *const u8, p.cast::<u8>().add(shadow.offset(mem_base) as usize), mem_len as usize);
                shadow.buffer.Unmap(0, None);
            } else {
                list.ResourceBarrier(&[barrier(&shadow.buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
                list.CopyBufferRegion(&shadow.buffer, shadow.offset(mem_base), &srv_up, 0, mem_len);
                list.ResourceBarrier(&[barrier(&shadow.buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
            }

            for (t, copy) in tex_copies.iter().enumerate() {
                list.ResourceBarrier(&[barrier(&copy.texture, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
                let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::ManuallyDrop::new(Some(copy.texture.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::ManuallyDrop::new(Some(tex_up.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: (t * 512) as u64,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
                                Width: 1,
                                Height: 1,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                };
                list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
                list.ResourceBarrier(&[barrier(&copy.texture, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
            }

            const TITLE_SHADER: &str = r#"
#define TRS "DescriptorTable(SRV(t0, numDescriptors=8, space=1)), DescriptorTable(SRV(t0, numDescriptors=8)), DescriptorTable(SRV(t0, numDescriptors=8, space=2)), UAV(u0)"
Texture2D<uint> ptex[8] : register(t0, space1);
ByteAddressBuffer bsrv[8] : register(t0);
Texture2D<uint> otex[8] : register(t0, space2);
RWByteAddressBuffer title_out : register(u0);
[RootSignature(TRS)]
[numthreads(1, 1, 1)]
void main() {
    for (uint i = 0; i < 8; i++) title_out.Store(i * 4, ptex[i].Load(int3(0, 0, 0)));
    for (uint j = 0; j < 8; j++) title_out.Store((8 + j) * 4, bsrv[j].Load(0));
    for (uint k = 0; k < 8; k++) title_out.Store((16 + k) * 4, otex[k].Load(int3(0, 0, 0)));
}
"#;
            let tcode = crate::host::compile(TITLE_SHADER, windows::core::s!("main"), windows::core::s!("cs_5_1"))
                .expect("compile title shader");
            let troot: ID3D12RootSignature = host.device.CreateRootSignature(0, &tcode).unwrap();
            let tpso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&troot),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: tcode.as_ptr().cast(), BytecodeLength: tcode.len() },
                    ..Default::default()
                })
                .unwrap();
            let mut tout_res: Option<ID3D12Resource> = None;
            let mut trb_res: Option<ID3D12Resource> = None;
            let tout_bytes = 24u64 * 4;
            host.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &buf_desc(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, tout_bytes),
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    None,
                    &mut tout_res,
                )
                .unwrap();
            host.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &buf_desc(D3D12_RESOURCE_FLAG_NONE, tout_bytes),
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut trb_res,
                )
                .unwrap();
            let (tout_res, trb_res) = (tout_res.unwrap(), trb_res.unwrap());

            list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            list.SetComputeRootUnorderedAccessView(1, out_res.GetGPUVirtualAddress());
            for (idx, &(first, _)) in results.iter().enumerate() {
                list.SetComputeRootDescriptorTable(0, heap.gpu_handle(first));
                list.SetComputeRoot32BitConstant(2, idx as u32, 0);
                list.Dispatch(1, 1, 1);
            }
            list.SetComputeRootSignature(&troot);
            list.SetPipelineState(&tpso);
            list.SetComputeRootDescriptorTable(0, heap.gpu_handle(0));
            list.SetComputeRootDescriptorTable(1, heap.gpu_handle(8));
            list.SetComputeRootDescriptorTable(2, heap.gpu_handle(16));
            list.SetComputeRootUnorderedAccessView(3, tout_res.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);

            list.ResourceBarrier(&[
                barrier(&out_res, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
                barrier(&tout_res, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
            ]);
            list.CopyBufferRegion(&rb_res, 0, &out_res, 0, out_bytes);
            list.CopyBufferRegion(&trb_res, 0, &tout_res, 0, tout_bytes);
            list.Close().unwrap();

            let cmd: ID3D12CommandList = list.cast().unwrap();
            host.queue().ExecuteCommandLists(&[Some(cmd)]);
            let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            host.queue().Signal(&fence, 1).unwrap();
            if fence.GetCompletedValue() < 1 {
                fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
            }
            let reason = host.device.GetDeviceRemovedReason();
            assert!(reason.is_ok(), "device removed: {reason:?}");

            let mut rb_ptr = std::ptr::null_mut();
            let range = D3D12_RANGE { Begin: 0, End: out_bytes as usize };
            rb_res.Map(0, Some(&range), Some(&mut rb_ptr)).unwrap();
            let got = std::slice::from_raw_parts(rb_ptr.cast::<u32>(), results.len() * 16).to_vec();
            rb_res.Unmap(0, None);
            for (idx, &(_, exp)) in results.iter().enumerate() {
                assert_eq!(&got[idx * 16..(idx + 1) * 16], &exp, "table {idx} mismatch");
            }
            let mut trb_ptr = std::ptr::null_mut();
            let trange = D3D12_RANGE { Begin: 0, End: tout_bytes as usize };
            trb_res.Map(0, Some(&trange), Some(&mut trb_ptr)).unwrap();
            let tgot = std::slice::from_raw_parts(trb_ptr.cast::<u32>(), 24).to_vec();
            trb_res.Unmap(0, None);
            for t in 0..TEX_COUNT {
                let exp_p = 0xCAFE_1000 + (if t == 0 { 3 } else { t }) as u32;
                let exp_o = 0xCAFE_1000 + (if t == 0 { 5 } else { t }) as u32;
                assert_eq!(tgot[t], exp_p, "title placed tex {t}");
                assert_eq!(tgot[8 + t], 0x4444_0000 + t as u32, "title buf srv {t}");
                assert_eq!(tgot[16 + t], exp_o, "title obj tex {t}");
            }
        }
        let batch: Vec<(u64, u32, u32)> = results.iter().map(|&(first, _)| (heap.id(), first, 16)).collect();
        heap.release_batch(&batch);
    }

    #[test]
    fn state_tables_over_128_slots_rollover_and_cross_thread_mirror_cache_gpu_readback() {
        use std::sync::atomic::Ordering;
        use victory_shader::{ResourceType, RootType, UsedResource};
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let Some(host) = host() else {
            return;
        };
        #[repr(C)]
        struct ExtendedHeap {
            kind: u32,
            count: u32,
            flags: u32,
            nodes: u32,
            address: u64,
            size: u64,
        }
        let desc = ExtendedHeap {
            kind: 0,
            count: 256,
            flags: 1, // SHADER_VISIBLE
            nodes: 0,
            address: 0,
            size: 0,
        };
        let heap_iid = crate::object::guid(
            0x8efb471d,
            0x616c,
            0x4f49,
            [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
        );
        let mut heap_this: crate::object::This = std::ptr::null();
        let hr = crate::descriptor::create_heap(
            std::ptr::null(),
            (&raw const desc).cast(),
            &heap_iid,
            &mut heap_this,
        );
        assert_eq!(hr, crate::object::S_OK);
        let title_heap = crate::descriptor::heap(heap_this);
        let Some(host_heap) = title_heap.host() else {
            return;
        };
        let table0 = title_heap.start;
        let table1 = title_heap.start + 32 * 32;

        // Constant buffers: inline (<16KiB) and non-inline (16385B -> VIEWS table).
        let mut cb_inline = [0u32; 64];
        cb_inline[0] = 0xAAAA_0001;
        let mut cb_large = vec![0u32; 16400 / 4];
        cb_large[0] = 0xAAAA_0002;
        crate::descriptor::record(table0, View::Constant(cb_inline.as_ptr() as u64, 256));
        crate::descriptor::record(table0 + 32, View::Constant(cb_large.as_ptr() as u64, 16385));

        // Shadow buffer backing (8 x 256B = 2048B)
        let buf_backing = vec![0u32; (8 * 256 + 4096) / 4];
        let mem_base = (buf_backing.as_ptr() as u64).next_multiple_of(4096);
        for i in 0..8usize {
            unsafe { (mem_base as *mut u32).wrapping_add(i * 64).write(0xBBBB_0000 + i as u32) };
        }
        let shadow = crate::shadow::find(mem_base, 8 * 256).expect("shadow");
        let (srv_up, srv_up_ptr) = host.upload_buffer(8 * 256).expect("srv up");
        unsafe { std::ptr::copy_nonoverlapping(mem_base as *const u8, srv_up_ptr, 8 * 256) };

        let buf_res: [u32; 14] = [1, 0, 0, 0, 256, 0, 1, 1 | (1 << 16), 0, 1, 0, 1, 0, 0];
        let make_buf_view = |i: usize| {
            let mut d = [0u32; 16];
            d[..10].copy_from_slice(&[39, 1, 5768, 0, 0, 0, 64, 0, 1, 0]);
            let addr = mem_base + (i as u64) * 256;
            d[10] = addr as u32;
            d[11] = (addr >> 32) as u32;
            View::Placed(false, buf_res, d)
        };
        for i in 0..4usize {
            crate::descriptor::record(table0 + (2 + i as u64) * 32, make_buf_view(i));
            crate::descriptor::record(table0 + (12 + i as u64) * 32, make_buf_view(4 + i));
        }

        // 4 x 64x64 R32_UINT textures (2 Placed + 2 View::Shader)
        let tex_res_desc = [3u32, 0, 0, 0, 64, 0, 64, 0x1_0001, 41, 1, 0, 0, 0, 0];
        let tex_bytes = crate::resource::placed_bytes(&tex_res_desc).expect("placed_bytes");
        let tex_mem = unsafe {
            VirtualAlloc(std::ptr::null(), tex_bytes as usize * 4, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        } as u64;
        assert_ne!(tex_mem, 0);
        for t in 0..4usize {
            let slice = unsafe {
                std::slice::from_raw_parts_mut(
                    (tex_mem as *mut u32).add(t * (tex_bytes as usize / 4)),
                    tex_bytes as usize / 4,
                )
            };
            slice.fill(0xCAFE_2000 + t as u32);
        }
        let mut tex_copies = Vec::new();
        let mut tex_ids = Vec::new();
        let d10 = [41u32, 4, 5768, 0, 0, 1, 0, 0, 0, 0];
        for t in 0..4usize {
            let addr = tex_mem + (t as u64) * tex_bytes;
            let res_id = crate::resource::texture_at(addr, &tex_res_desc).expect("texture_at");
            tex_ids.push(res_id);
            let copy = crate::resource::host_copy(res_id).expect("host_copy");
            copy.ahead.store(2, Ordering::Release);
            tex_copies.push(copy);
            let h = table0 + (6 + t as u64) * 32;
            if t < 2 {
                let mut d = [0u32; 16];
                d[..10].copy_from_slice(&d10);
                d[10] = addr as u32;
                d[11] = (addr >> 32) as u32;
                crate::descriptor::record(h, View::Placed(false, tex_res_desc, d));
            } else {
                crate::descriptor::record(h, View::Shader(res_id as usize, Some(d10)));
            }
        }
        // Group 1 (direct mirror_for_table_with on table1 = slots 32..36)
        crate::descriptor::record(table1, make_buf_view(6));
        crate::descriptor::record(table1 + 32, make_buf_view(7));
        let mut dt0 = [0u32; 16];
        dt0[..10].copy_from_slice(&d10);
        dt0[10] = tex_mem as u32;
        dt0[11] = (tex_mem >> 32) as u32;
        crate::descriptor::record(table1 + 64, View::Placed(false, tex_res_desc, dt0));
        let obj3 = crate::resource::texture_at(tex_mem + 3 * tex_bytes, &tex_res_desc).expect("t3");
        crate::descriptor::record(table1 + 96, View::Shader(obj3 as usize, Some(d10)));

        let ur = |kind, slot, off_dwords| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords: off_dwords,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot,
        };
        let used = vec![
            ur(ResourceType::Cbv, 0, 0),
            ur(ResourceType::Cbv, 0, 8),
            ur(ResourceType::Srv, 0, 16),
            ur(ResourceType::Srv, 0, 24),
            ur(ResourceType::Srv, 0, 32),
            ur(ResourceType::Srv, 0, 40),
            ur(ResourceType::Srv, 0, 48),
            ur(ResourceType::Srv, 0, 56),
            ur(ResourceType::Srv, 0, 64),
            ur(ResourceType::Srv, 0, 72),
            ur(ResourceType::Srv, 0, 96),
            ur(ResourceType::Srv, 0, 104),
            ur(ResourceType::Srv, 0, 112),
            ur(ResourceType::Srv, 0, 120),
            ur(ResourceType::Srv, 1, 0),
            ur(ResourceType::Srv, 1, 8),
            ur(ResourceType::Srv, 1, 16),
            ur(ResourceType::Srv, 1, 24),
        ];
        let plan = crate::draw::TablePlan::new(&used, &[]);

        let list = host.new_list().expect("new_list");
        let mut state = crate::draw::State::default();
        state.set_heaps(&[heap_this]);
        state.set_table(true, 0, table0);
        state.set_table(true, 1, table1);

        // Call twice (second hits fresh_tables + view_with + MirrorCache), then rebuild once.
        let made1 = state.tables(&list, &plan, true, &[]);
        let made2 = state.tables(&list, &plan, true, &[]);
        assert_eq!(&*made1, &*made2);
        assert_eq!(made1.len(), 1);
        state.tables_done();
        let made3 = state.tables(&list, &plan, true, &[]);
        assert_eq!(made3.len(), 1);
        let dyn_first = made3[0].1 / 32;

        const SHADER: &str = r#"
#define RS "DescriptorTable(CBV(b0, numDescriptors=2), SRV(t0, numDescriptors=4), SRV(t0, numDescriptors=4, space=1), SRV(t0, numDescriptors=6, space=2)), DescriptorTable(SRV(t0, numDescriptors=2, space=3), SRV(t0, numDescriptors=2, space=4)), UAV(u0)"
struct Cb { uint4 v; };
ConstantBuffer<Cb> cb[2] : register(b0);
ByteAddressBuffer bsrv0[4] : register(t0);
Texture2D<uint> txs[4] : register(t0, space1);
ByteAddressBuffer bsrv1[6] : register(t0, space2);
ByteAddressBuffer dsrv[2] : register(t0, space3);
Texture2D<uint> dtex[2] : register(t0, space4);
RWByteAddressBuffer out_buf : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    out_buf.Store(0 * 4, cb[0].v.x);
    out_buf.Store(1 * 4, cb[1].v.x);
    for (uint i = 0; i < 4; i++) out_buf.Store((2 + i) * 4, bsrv0[i].Load(0));
    for (uint j = 0; j < 4; j++) out_buf.Store((6 + j) * 4, txs[j].Load(int3(0, 0, 0)));
    for (uint n = 0; n < 2; n++) out_buf.Store((10 + n) * 4, bsrv1[n].Load(0));
    for (uint k = 0; k < 4; k++) out_buf.Store((12 + k) * 4, bsrv1[2 + k].Load(0));
    for (uint a = 0; a < 2; a++) out_buf.Store((16 + a) * 4, dsrv[a].Load(0));
    for (uint b = 0; b < 2; b++) out_buf.Store((18 + b) * 4, dtex[b].Load(int3(0, 0, 0)));
}
"#;
        let code = crate::host::compile(SHADER, windows::core::s!("main"), windows::core::s!("cs_5_1")).expect("compile");
        let (tex_up, tex_up_ptr) = host.upload_buffer(4 * 512).expect("tex up");
        for t in 0..4usize {
            unsafe { tex_up_ptr.add(t * 512).cast::<u32>().write(0xCAFE_2000 + t as u32) };
        }
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).unwrap();
            let pso: ID3D12PipelineState = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            }).unwrap();
            let buf_desc = |flags, width| D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: width,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: flags,
                ..Default::default()
            };
            let mut out_res: Option<ID3D12Resource> = None;
            let mut rb_res: Option<ID3D12Resource> = None;
            host.device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &buf_desc(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, 80),
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                None,
                &mut out_res,
            ).unwrap();
            host.device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &buf_desc(D3D12_RESOURCE_FLAG_NONE, 80),
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut rb_res,
            ).unwrap();
            let (out_res, rb_res) = (out_res.unwrap(), rb_res.unwrap());
            let mut heap_props = D3D12_HEAP_PROPERTIES::default();
            shadow.buffer.GetHeapProperties(Some(&mut heap_props), None).unwrap();
            if heap_props.Type == D3D12_HEAP_TYPE_UPLOAD {
                let mut p = std::ptr::null_mut();
                shadow.buffer.Map(0, None, Some(&mut p)).unwrap();
                std::ptr::copy_nonoverlapping(mem_base as *const u8, p.cast::<u8>().add(shadow.offset(mem_base) as usize), 8 * 256);
                shadow.buffer.Unmap(0, None);
            } else {
                list.list.ResourceBarrier(&[crate::host::transition(&shadow.buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
                list.list.CopyBufferRegion(&shadow.buffer, shadow.offset(mem_base), &srv_up, 0, 8 * 256);
                list.list.ResourceBarrier(&[crate::host::transition(&shadow.buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
            }
            for (t, copy) in tex_copies.iter().enumerate() {
                list.list.ResourceBarrier(&[crate::host::transition(&copy.texture, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
                let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::ManuallyDrop::new(Some(copy.texture.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::ManuallyDrop::new(Some(tex_up.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: (t * 512) as u64,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R32_UINT,
                                Width: 1,
                                Height: 1,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                };
                list.list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
                list.list.ResourceBarrier(&[crate::host::transition(&copy.texture, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
            }
            list.list.SetDescriptorHeaps(&[Some(host_heap.heap.clone())]);
            list.list.SetComputeRootSignature(&root);
            list.list.SetPipelineState(&pso);
            list.list.SetComputeRootDescriptorTable(0, host_heap.gpu_handle(dyn_first));
            list.list.SetComputeRootDescriptorTable(1, host_heap.gpu_handle(32));
            list.list.SetComputeRootUnorderedAccessView(2, out_res.GetGPUVirtualAddress());
            list.list.Dispatch(1, 1, 1);
            list.list.ResourceBarrier(&[crate::host::transition(&out_res, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.list.CopyBufferRegion(&rb_res, 0, &out_res, 0, 80);
            list.close();
            host.execute(&[&list]);
            host.device.GetDeviceRemovedReason().unwrap();

            let mut p = std::ptr::null_mut();
            rb_res.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 80 }), Some(&mut p)).unwrap();
            let got = std::slice::from_raw_parts(p.cast::<u32>(), 20).to_vec();
            rb_res.Unmap(0, None);
            let exp = [
                0xAAAA_0001, 0xAAAA_0002,
                0xBBBB_0000, 0xBBBB_0001, 0xBBBB_0002, 0xBBBB_0003,
                0xCAFE_2000, 0xCAFE_2001, 0xCAFE_2002, 0xCAFE_2003,
                0, 0,
                0xBBBB_0004, 0xBBBB_0005, 0xBBBB_0006, 0xBBBB_0007,
                0xBBBB_0006, 0xBBBB_0007, 0xCAFE_2000, 0xCAFE_2003,
            ];
            assert_eq!(got.as_slice(), &exp, "State::tables GPU mismatch: got {got:08x?}");

            // Part 2: >128-slot PendingCopies/Stage spill (>64 & >128), HostHeap dynamic rollover
            // (> DYNAMIC = 262144), and cross-thread TLS MirrorCache invalidation + forget().
            let table2 = title_heap.start + 64 * 32;
            for i in 0..134u64 {
                let buf_idx = match i {
                    63 => 1,
                    64 => 2,
                    127 => 3,
                    128 => 4,
                    _ => 0,
                };
                crate::descriptor::record(table2 + i * 32, make_buf_view(buf_idx));
            }
            crate::descriptor::record(table2 + 134 * 32, View::Constant(cb_inline.as_ptr() as u64, 256));
            crate::descriptor::record(table2 + 135 * 32, View::Constant(cb_large.as_ptr() as u64, 16385));
            for t in 0..2usize {
                let mut d = [0u32; 16];
                d[..10].copy_from_slice(&d10);
                let addr = tex_mem + (t as u64) * tex_bytes;
                d[10] = addr as u32;
                d[11] = (addr >> 32) as u32;
                crate::descriptor::record(table2 + (136 + t as u64) * 32, View::Placed(false, tex_res_desc, d));
            }
            crate::descriptor::record(table2 + 138 * 32, View::Shader(tex_ids[2] as usize, Some(d10)));
            crate::descriptor::record(table2 + 139 * 32, View::Shader(tex_ids[3] as usize, Some(d10)));

            let big_used = vec![
                ur(ResourceType::Srv, 0, 0),
                ur(ResourceType::Srv, 0, 63 * 8),
                ur(ResourceType::Srv, 0, 64 * 8),
                ur(ResourceType::Srv, 0, 127 * 8),
                ur(ResourceType::Srv, 0, 128 * 8),
                ur(ResourceType::Cbv, 0, 134 * 8),
                ur(ResourceType::Cbv, 0, 135 * 8),
                ur(ResourceType::Srv, 0, 136 * 8),
                ur(ResourceType::Srv, 0, 137 * 8),
                ur(ResourceType::Srv, 0, 138 * 8),
                ur(ResourceType::Srv, 0, 139 * 8),
            ];
            let big_plan = crate::draw::TablePlan::new(&big_used, &[]);
            const BIG_SHADER: &str = r#"
#define BRS "DescriptorTable(SRV(t0, numDescriptors=134), CBV(b0, numDescriptors=2, space=1), SRV(t0, numDescriptors=4, space=2)), UAV(u0)"
ByteAddressBuffer b[134] : register(t0);
struct Cb { uint4 v; };
ConstantBuffer<Cb> cb[2] : register(b0, space1);
Texture2D<uint> tex[4] : register(t0, space2);
RWByteAddressBuffer big_out : register(u0);
[RootSignature(BRS)]
[numthreads(1, 1, 1)]
void main() {
    big_out.Store(0 * 4, b[0].Load(0));
    big_out.Store(1 * 4, b[63].Load(0));
    big_out.Store(2 * 4, b[64].Load(0));
    big_out.Store(3 * 4, b[127].Load(0));
    big_out.Store(4 * 4, b[128].Load(0));
    big_out.Store(5 * 4, cb[0].v.x);
    big_out.Store(6 * 4, cb[1].v.x);
    big_out.Store(7 * 4, tex[0].Load(int3(0, 0, 0)));
    big_out.Store(8 * 4, tex[1].Load(int3(0, 0, 0)));
    big_out.Store(9 * 4, tex[2].Load(int3(0, 0, 0)));
    big_out.Store(10 * 4, tex[3].Load(int3(0, 0, 0)));
}
"#;
            let big_code = crate::host::compile(BIG_SHADER, windows::core::s!("main"), windows::core::s!("cs_5_1")).expect("big compile");
            let big_root: ID3D12RootSignature = host.device.CreateRootSignature(0, &big_code).unwrap();
            let big_pso: ID3D12PipelineState = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&big_root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: big_code.as_ptr().cast(), BytecodeLength: big_code.len() },
                ..Default::default()
            }).unwrap();

            let run_big = |dyn_first_slot: u32| -> Vec<u32> {
                let l = host.new_list().expect("big list");
                l.list.ResourceBarrier(&[crate::host::transition(&out_res, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                l.list.SetDescriptorHeaps(&[Some(host_heap.heap.clone())]);
                l.list.SetComputeRootSignature(&big_root);
                l.list.SetPipelineState(&big_pso);
                l.list.SetComputeRootDescriptorTable(0, host_heap.gpu_handle(dyn_first_slot));
                l.list.SetComputeRootUnorderedAccessView(1, out_res.GetGPUVirtualAddress());
                l.list.Dispatch(1, 1, 1);
                l.list.ResourceBarrier(&[crate::host::transition(&out_res, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                l.list.CopyBufferRegion(&rb_res, 0, &out_res, 0, 44);
                l.close();
                host.execute(&[&l]);
                host.device.GetDeviceRemovedReason().unwrap();
                let mut p2 = std::ptr::null_mut();
                rb_res.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 44 }), Some(&mut p2)).unwrap();
                let v = std::slice::from_raw_parts(p2.cast::<u32>(), 11).to_vec();
                rb_res.Unmap(0, None);
                v
            };

            let exp_warm = [
                0xBBBB_0000, 0xBBBB_0001, 0xBBBB_0002, 0xBBBB_0003, 0xBBBB_0004,
                0xAAAA_0001, 0xAAAA_0002,
                0xCAFE_2000, 0xCAFE_2001, 0xCAFE_2002, 0xCAFE_2003,
            ];
            let list_warm = host.new_list().expect("list_warm");
            let mut big_state = crate::draw::State::default();
            big_state.set_heaps(&[heap_this]);
            big_state.set_table(true, 0, table2);
            let warm_made = big_state.tables(&list_warm, &big_plan, true, &[]);
            assert_eq!(warm_made.len(), 1);
            let warm_dyn = warm_made[0].1 / 32;
            list_warm.close();
            host.execute(&[&list_warm]);
            let got_warm = run_big(warm_dyn);
            assert_eq!(got_warm.as_slice(), &exp_warm, "warm >128-slot GPU mismatch: got {got_warm:08x?}");
            big_state.tables_done();

            // Force HostHeap dynamic cursor wrap-around (> DYNAMIC = 262_144 slots).
            let mut ring_held: Vec<(u64, u32, u32)> = Vec::new();
            for iter in 0..160u32 {
                if iter == 80 {
                    let half = ring_held.split_off(ring_held.len() / 2);
                    host_heap.release_batch(&ring_held);
                    ring_held = half;
                }
                let first = host_heap.dynamic(2048).expect("rollover dynamic(2048)");
                ring_held.push((host_heap.id(), first, 2048));
            }
            host_heap.release_batch(&ring_held);

            let list_post_roll = host.new_list().expect("list_post_roll");
            let made_roll = big_state.tables(&list_post_roll, &big_plan, true, &[]);
            assert_eq!(made_roll.len(), 1);
            let roll_dyn = made_roll[0].1 / 32;
            list_post_roll.close();
            host.execute(&[&list_post_roll]);
            let got_roll = run_big(roll_dyn);
            assert_eq!(got_roll.as_slice(), &exp_warm, "post-roll GPU mismatch: got {got_roll:08x?}");
            big_state.tables_done();

            let mut cb_inline2 = [0u32; 64];
            cb_inline2[0] = 0xAAAA_0099;
            let mut cb_large2 = vec![0u32; 16400 / 4];
            cb_large2[0] = 0xAAAA_0088;

            let heap_raw = heap_this as usize;
            let tex_id1 = tex_ids[1] as usize;
            let tex_id2 = tex_ids[2] as usize;
            // Worker thread mutates table2, forgets tex_id2, and builds its own tables,
            // while main thread retains stale TLS MirrorCache entries from `warm_made`.
            std::thread::scope(|s| {
                s.spawn(|| {
                    let heap_ptr = heap_raw as crate::object::This;
                    crate::descriptor::record(table2, make_buf_view(7));
                    crate::descriptor::record(table2 + 64 * 32, make_buf_view(5));
                    crate::descriptor::record(table2 + 128 * 32, make_buf_view(6));
                    crate::descriptor::record(table2 + 134 * 32, View::Constant(cb_inline2.as_ptr() as u64, 256));
                    crate::descriptor::record(table2 + 135 * 32, View::Constant(cb_large2.as_ptr() as u64, 16385));
                    let mut dt3 = [0u32; 16];
                    dt3[..10].copy_from_slice(&d10);
                    let addr3 = tex_mem + 3 * tex_bytes;
                    dt3[10] = addr3 as u32;
                    dt3[11] = (addr3 >> 32) as u32;
                    crate::descriptor::record(table2 + 136 * 32, View::Placed(false, tex_res_desc, dt3));
                    crate::descriptor::forget(tex_id2);
                    crate::descriptor::record(table2 + 138 * 32, View::Shader(tex_id1, Some(d10)));

                    let w_list = host.new_list().expect("w_list");
                    let mut w_state = crate::draw::State::default();
                    w_state.set_heaps(&[heap_ptr]);
                    w_state.set_table(true, 0, table2);
                    let _ = w_state.tables(&w_list, &big_plan, true, &[]);
                    w_list.close();
                    host.execute(&[&w_list]);
                    w_state.tables_done();
                });
            });

            // Main thread rebuilds on wrapped dynamic slots; must not serve stale TLS MirrorCache!
            let list2 = host.new_list().expect("list2");
            let made_big = big_state.tables(&list2, &big_plan, true, &[]);
            assert_eq!(made_big.len(), 1);
            let big_dyn_first = made_big[0].1 / 32;
            list2.close();
            host.execute(&[&list2]);
            let got2 = run_big(big_dyn_first);
            big_state.tables_done();
            let exp2 = [
                0xBBBB_0007, 0xBBBB_0001, 0xBBBB_0005, 0xBBBB_0003, 0xBBBB_0006,
                0xAAAA_0099, 0xAAAA_0088,
                0xCAFE_2003, 0xCAFE_2001, 0xCAFE_2001, 0xCAFE_2003,
            ];
            assert_eq!(got2.as_slice(), &exp2, "rolled/cross-thread/140-slot GPU mismatch: got {got2:08x?}");
        }
    }
}

#[cfg(test)]
mod mirror_cache_tests {
    use super::{
        HostHeap, MIRROR_CACHE, MirrorCache, host, mirror_cache_insert, mirror_cache_with_key,
        mirror_set_index, view_with, views_entry_alive,
    };
    use crate::descriptor::View;
    use windows::Win32::Graphics::Direct3D12::D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE;

    #[test]
    fn mirror_cache_eviction_forget_overwrite_and_tlas_invalidation() {
        // Key 0 must never hit or enter the cache, and 2-way sets must evict deterministically.
        let mut cache = MirrorCache::new();
        let v_a = View::Constant(0x1000, 64);
        cache.insert(0, &v_a);
        assert!(cache.lookup(0).is_none());

        let k1 = 0x0001_0000_0001u64;
        let target_set = mirror_set_index(k1);
        let mut colliding = Vec::new();
        for g in 2u64..100_000 {
            let candidate = (g << 32) | 1;
            if mirror_set_index(candidate) == target_set {
                colliding.push(candidate);
                if colliding.len() == 2 {
                    break;
                }
            }
        }
        assert_eq!(colliding.len(), 2, "must find two keys colliding in the same 2-way set");
        cache.insert(k1, &View::Constant(0x1000, 64));
        cache.insert(colliding[0], &View::Constant(0x2000, 128));
        cache.insert(colliding[1], &View::Constant(0x3000, 256));
        assert!(cache.lookup(k1).is_none(), "victim way 0 should be evicted");
        assert!(cache.lookup(colliding[0]).is_some());
        assert!(cache.lookup(colliding[1]).is_some());

        // `descriptor::forget` bumps `VIEWS` generation, so `view_with` / `MirrorCache` must
        // validate `views_entry_alive`, evict the stale entry, and return `None`.
        let resource_a = 0xDEAD_BEEF_1001_0000usize;
        let mut desc_a = [0u32; 10];
        desc_a[0] = 28; // DXGI_FORMAT_R8G8B8A8_UNORM
        desc_a[1] = 4;  // D3D12_SRV_DIMENSION_TEXTURE2D

        let mut slot_a = [0u32; 4];
        let handle_a = slot_a.as_mut_ptr() as u64;
        crate::descriptor::record(handle_a, View::Shader(resource_a, Some(desc_a)));
        let words_a = crate::descriptor::record_at(handle_a).expect("recorded view a");
        let key_a = u64::from(words_a[2]) << 32 | u64::from(words_a[1]);
        assert!(views_entry_alive(words_a[1], words_a[2]));

        let seen = view_with(handle_a, |v| v.resources()[0]);
        assert_eq!(seen, Some(resource_a));
        // Second read uses TLS MirrorCache while entry is still alive.
        let mut hit = Some(|v: &View| v.resources()[0]);
        assert_eq!(mirror_cache_with_key(key_a, &mut hit), Some(resource_a));
        assert!(hit.is_none());

        crate::descriptor::forget(resource_a);
        assert!(!views_entry_alive(words_a[1], words_a[2]));
        assert!(
            view_with(handle_a, |v| v.resources()[0]).is_none(),
            "forgetting resource_a must invalidate MirrorCache and never yield stale pointer"
        );
        let evicted = MIRROR_CACHE.with(|cell| {
            cell.borrow()
                .as_ref()
                .is_some_and(|c| c.lookup(key_a).is_none())
        });
        assert!(evicted, "stale VIEWS entry must be evicted from MirrorCache");

        // End-to-end `HostHeap::mirror_for_table_with`: forget invalidation, slot overwrite, and TLAS bump.
        if host().is_some()
            && let Some(heap) = HostHeap::new(false, 8)
        {
            // Simulated stale MirrorCache + made/quick_key hit after `descriptor::forget`:
            // `mirror_for_table_with` must check `views_entry_alive`, evict, and nullify via `mirror`.
            mirror_cache_insert(key_a, &View::Shader(resource_a, Some(desc_a)));
            {
                let _lock = heap.made.lock(3);
                heap.made.set(3, key_a);
                heap.quick_is(3, key_a);
            }
            assert!(
                heap.mirror_for_table_with(3, handle_a, |v| v.resources()[0]).is_none(),
                "mirror_for_table_with must reject forgotten MirrorCache entries"
            );
            assert_eq!(heap.quick_key(3), 0);

            let srv_gpu_va = |v: &View| match v {
                View::Shader(_, Some(d)) => u64::from(d[4]) | (u64::from(d[5]) << 32),
                _ => 0,
            };
            let mut tlas_a = [0u32; 10];
            tlas_a[1] = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
            tlas_a[4] = 0x1000_0000;
            let mut tlas_b = tlas_a;
            tlas_b[4] = 0x2000_0000;

            let mut slot_dyn = [0u32; 4];
            let handle_dyn = slot_dyn.as_mut_ptr() as u64;
            crate::descriptor::record(handle_dyn, View::Shader(0, Some(tlas_a)));
            let tlas_words = crate::descriptor::record_at(handle_dyn).expect("recorded tlas_a");
            let tlas_key = u64::from(tlas_words[2]) << 32 | u64::from(tlas_words[1]);

            assert_eq!(heap.mirror_for_table_with(2, handle_dyn, srv_gpu_va), Some(0x1000_0000));
            assert_eq!(heap.quick_key(2), tlas_key);
            assert!(!heap.tlas_gen_stale(2));
            // Second read hits MirrorCache with matching key.
            assert_eq!(heap.mirror_for_table_with(2, handle_dyn, srv_gpu_va), Some(0x1000_0000));

            // Overwrite slot handle with `tlas_b`: `quick_key(2) == key` mismatch catches overwrite.
            crate::descriptor::record(handle_dyn, View::Shader(0, Some(tlas_b)));
            assert_eq!(heap.mirror_for_table_with(2, handle_dyn, srv_gpu_va), Some(0x2000_0000));

            // Re-bind `tlas_a` and verify TLAS generation bump bypasses stale MirrorCache hit.
            crate::descriptor::record(handle_dyn, View::Shader(0, Some(tlas_a)));
            assert_eq!(heap.mirror_for_table_with(2, handle_dyn, srv_gpu_va), Some(0x1000_0000));
            mirror_cache_insert(tlas_key, &View::Shader(0, Some(tlas_a)));
            assert!(!heap.tlas_gen_stale(2));

            let _next_gen = crate::hwrt::bump_tlas_generation_for_test();
            assert!(heap.tlas_gen_stale(2));
            assert_eq!(heap.mirror_for_table_with(2, handle_dyn, srv_gpu_va), Some(0x1000_0000));
            assert!(!heap.tlas_gen_stale(2));
        }
    }
}

#[cfg(test)]
mod chunk_tests {
    use super::{HostHeap, bump};

    #[test]
    fn bump_slices_contiguous_ranges_until_exhausted() {
        let (mut at, mut left) = (100u32, 10u32);
        assert_eq!(bump(&mut at, &mut left, 4), Some(100));
        assert_eq!((at, left), (104, 6));
        assert_eq!(bump(&mut at, &mut left, 7), None);
        assert_eq!((at, left), (104, 6));
        assert_eq!(bump(&mut at, &mut left, 6), Some(104));
        assert_eq!((at, left), (110, 0));
    }

    #[test]
    fn chunked_dynamic_alloc_and_multithreaded_release_preserve_free_slots() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return;
        };
        let initial_free = heap.dynamic_free();
        assert!(initial_free >= 256);

        // Multi-threaded chunked claims allocate disjoint dynamic ranges across workers,
        // return unused chunk tails accurately, and restore exact capacity after release_batch.
        let heap = std::sync::Arc::new(heap);
        let allocated = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for t in 0..4u32 {
                let h = heap.clone();
                handles.push(scope.spawn(move || {
                    let mut got = Vec::new();
                    for i in 0..80u32 {
                        let width = ((t + i) % 15) + 1;
                        if let Some(first) = h.dynamic_in(width, 256) {
                            got.push((h.id(), first, width));
                        }
                    }
                    // Also mix a large request >= chunk to exercise direct path + tail drain.
                    if let Some(big) = h.dynamic_in(300, 256) {
                        got.push((h.id(), big, 300));
                    }
                    got
                }));
            }
            handles
                .into_iter()
                .flat_map(|h| h.join().expect("worker join"))
                .collect::<Vec<_>>()
        });
        assert!(!allocated.is_empty());

        // Verify no overlapping dynamic ranges were handed out across threads.
        let mut spans: Vec<(u32, u32)> = allocated
            .iter()
            .map(|&(_, first, len)| (first, first + len))
            .collect();
        spans.sort_unstable();
        for pair in spans.windows(2) {
            assert!(
                pair[0].1 <= pair[1].0,
                "overlapping dynamic chunk spans: {:?} vs {:?}",
                pair[0],
                pair[1]
            );
        }

        // Release all handed-out ranges and drain idle chunk tails; every slot must return.
        heap.release_batch(&allocated);
        let _ = heap.drain_chunk_tails();
        assert_eq!(heap.dynamic_free(), initial_free);
    }

    #[test]
    fn chunk_tail_drain_recovers_stranded_slots_before_refusal() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return;
        };
        let total = heap.dynamic_free();
        // Reserve a chunk via small allocation so 255 slots sit in this thread's tail.
        let first = heap.dynamic_in(1, 256).expect("first small alloc");
        // Asking for all remaining slots minus 1 requires reclaiming the idle 255-slot tail.
        let big = heap.dynamic_in(total - 1, 256);
        assert!(big.is_some(), "drain_chunk_tails must reclaim idle chunk tail");
        let big = big.unwrap();
        heap.release_batch(&[(heap.id(), first, 1), (heap.id(), big, total - 1)]);
        let _ = heap.drain_chunk_tails();
        assert_eq!(heap.dynamic_free(), total);
    }

    #[test]
    fn occlusion_image_matches_only_128x72_r32_float_2d() {
        use super::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32_FLOAT, View, is_occlusion_image};
        let mut res = [0u32; 14];
        res[0] = 3; // TEXTURE_2D
        res[4] = 128;
        res[6] = 72;
        let view = View::Placed(false, res, [0u32; 16]);
        assert!(is_occlusion_image(&view, DXGI_FORMAT_R32_FLOAT.0 as u32, 4));
        // Wrong format
        assert!(!is_occlusion_image(&view, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32, 4));
        // Wrong dimension (2D array = 5)
        assert!(!is_occlusion_image(&view, DXGI_FORMAT_R32_FLOAT.0 as u32, 5));
        // Wrong size
        let mut res_wrong = res;
        res_wrong[4] = 256;
        let view_wrong = View::Placed(false, res_wrong, [0u32; 16]);
        assert!(!is_occlusion_image(&view_wrong, DXGI_FORMAT_R32_FLOAT.0 as u32, 4));
        // Placed UAV or buffer must not match
        let uav = View::Placed(true, res, [0u32; 16]);
        assert!(!is_occlusion_image(&uav, DXGI_FORMAT_R32_FLOAT.0 as u32, 4));
    }

    #[test]
    fn placed_width_falls_back_to_view_range_when_resource_width_is_zero() {
        use super::{View, buffer_extent, placed_width};
        let mut res = [0u32; 14];
        res[0] = 1; // BUFFER, width words [4..6] = 0
        let mut desc = [0u32; 16];
        // D3D12_UNORDERED_ACCESS_VIEW_DESC for structured buffer:
        // [0] format = 0 (UNKNOWN), [1] ViewDimension = 1 (BUFFER),
        // [2..4] FirstElement = 4 (u64), [4] NumElements = 100, [5] StructureByteStride = 16
        desc[0] = 0;
        desc[1] = 1;
        desc[2] = 4;
        desc[3] = 0;
        desc[4] = 100;
        desc[5] = 16;
        // Base address in [10..12]
        desc[10] = 0x1000_0000;
        desc[11] = 0x0000_0001;
        let view = View::Placed(true, res, desc);
        // Expected span from base: (4 + 100) * 16 = 1664 bytes.
        assert_eq!(placed_width(&view), 1664);
        assert_eq!(buffer_extent(&view), Some((0x1_1000_0000, 1664)));

        // Zero NumElements -> 0 width.
        let mut empty_desc = desc;
        empty_desc[4] = 0;
        let empty_view = View::Placed(true, res, empty_desc);
        assert_eq!(placed_width(&empty_view), 0);
    }

    #[test]
    fn read_short_caps_at_short_in_a_row_and_read_all_resets_tracking() {
        use super::{SHORT, SHORT_IN_A_ROW, SHORT_TRACKED, read_all, read_short};
        use std::sync::atomic::Ordering::Acquire;

        // Use a unique synthetic address so parallel tests cannot collide.
        let addr = 0x7FFF_DEAD_BEEF_0000u64;
        read_all(addr);

        for i in 1..=SHORT_IN_A_ROW {
            read_short(addr);
            let short = SHORT.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(short.1.get(&addr).copied(), Some(i));
            assert!(short.0.contains(&addr));
            assert!(SHORT_TRACKED.load(Acquire) >= 1);
        }
        // Drain pending set and verify the (SHORT_IN_A_ROW + 1)th short read stops re-queuing.
        {
            let mut short = SHORT.lock().unwrap_or_else(|e| e.into_inner());
            short.0.remove(&addr);
        }
        read_short(addr);
        {
            let short = SHORT.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(short.1.get(&addr).copied(), Some(SHORT_IN_A_ROW + 1));
            assert!(!short.0.contains(&addr), "must stop re-queuing past SHORT_IN_A_ROW");
        }

        // A normal successful refresh resets the streak and clears the entry.
        read_all(addr);
        {
            let short = SHORT.lock().unwrap_or_else(|e| e.into_inner());
            assert!(!short.1.contains_key(&addr));
            assert!(!short.0.contains(&addr));
            assert_eq!(SHORT_TRACKED.load(Acquire), short.1.len());
        }

        // Subsequent short read starts fresh at 1 and re-queues.
        read_short(addr);
        {
            let short = SHORT.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(short.1.get(&addr).copied(), Some(1));
            assert!(short.0.contains(&addr));
        }
        read_all(addr);
    }
}
