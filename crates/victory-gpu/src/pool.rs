//! Host memory for the textures the title fills, and for their staging
//! buffers, cut from blocks made once.
//!
//! Each such texture had an allocation of its own and its staging buffer
//! another. On an RX 7900 XTX an allocation takes about 310 microseconds
//! whatever its size, on one thread (`texture::allocation_costs`), and a
//! texture cut from a block 6: the pass that makes the textures shaders
//! pick by index (`draw.rs` `heap_textures`) got through 350-500 of the
//! 24,000 queued when the world loads in each of its 250 ms turns, some
//! forty seconds of a world without its textures.
//! `VICTORY_TEXTURE_POOL=0` makes every one an allocation of its own again.
//!
//! A piece given back is used again only two seconds later (nothing the card
//! was told before that is still running: Windows resets a card that takes
//! that long over one submission), and by then no list names it (the owners' rule, as for allocations of their own): a
//! texture's piece comes back when the last reference to the host texture
//! goes (an object of ours the texture holds says so), a staging buffer's
//! when the last list that recorded its copy is reset.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// Bytes of a block; pieces of more than half of one are not pooled (with
/// blocks made ahead, [`ahead`]: of more than one).
const BLOCK: u64 = 64 << 20;
pub(crate) const BLOCK_BYTES: u64 = BLOCK;
/// Blocks with nothing in them that are kept.
const SPARE: usize = 2;
/// The same while the card has room ([`room`]): 4 GiB of them.
const SPARE_KEPT: usize = 64;
/// The same of blocks of staging buffers, which are the PC's memory: run
/// crash-1 held 5.2 GB of them.
const STAGING_KEPT: usize = 8;
/// How many are kept now.
static SPARES: AtomicUsize = AtomicUsize::new(SPARE);

/// Sets how many empty blocks stay, by the card's memory (budget and use):
/// `0` when pressured or at `>= 90%` of budget, [`SPARE_KEPT`] below 85%
/// ([`crate::host::keep_freed`]), else [`SPARE`]. Asked once a second.
pub(crate) fn room(memory: Option<[u64; 4]>) {
    let pressure = crate::residency::pressured();
    let limit = spares(memory, crate::host::keep_freed() && !pressure, pressure);
    SPARES.store(limit, Ordering::Relaxed);
    let tick = now();
    // A full pool can become idle while another subsystem needs the VRAM.
    // A busy allocator observes the new limit on its next allocation or tick.
    if let Ok(mut pool) = TEXTURES.try_lock() {
        pool.reclaim(tick, limit, true);
        if compact_on() {
            if tick < BURST_UNTIL.load(Ordering::Relaxed) {
                pool.call_off_drains(tick);
            } else {
                pool.choose_compact(tick, memory);
            }
            static COMPACT_LINE: AtomicU64 = AtomicU64::new(0);
            let draining = pool.blocks.iter().flatten().filter(|b| b.draining != 0).count();
            if (draining > 0
                || DRAIN[D_CHOSEN].load(Ordering::Relaxed) > 0
                || DRAIN[D_EMPTIED].load(Ordering::Relaxed) > 0)
                && tick >= COMPACT_LINE.load(Ordering::Relaxed)
            {
                COMPACT_LINE.store(tick + 5_000, Ordering::Relaxed);
                compact_line(&pool, memory, draining);
            }
        }
    }
    if let Ok(mut pool) = STAGING.try_lock() {
        let staging_limit = if crate::residency::critical_commit() {
            0
        } else if pressure {
            1
        } else {
            limit
        };
        pool.reclaim(tick, staging_limit, true);
    }
    if stats_on() {
        static ASKED: AtomicU64 = AtomicU64::new(0);
        if ASKED.fetch_add(1, Ordering::Relaxed).is_multiple_of(5) {
            stats();
        }
    }
}

fn spares(memory: Option<[u64; 4]>, keep: bool, pressure: bool) -> usize {
    const MIN_HEADROOM: u64 = 512 << 20;
    if pressure {
        return 0;
    }
    match memory {
        Some([budget, used, ..]) => {
            let headroom = budget.saturating_sub(used);
            if u128::from(used) * 100 >= u128::from(budget) * 90 || headroom < MIN_HEADROOM {
                0
            } else if keep && u128::from(used) * 100 < u128::from(budget) * 85 {
                // Scale spare pool blocks dynamically with live DXGI headroom so 8 GiB cards
                // keep tight headroom while 16-24+ GiB cards retain full warm block buffers.
                ((headroom / 4) / BLOCK).clamp(SPARE as u64, SPARE_KEPT as u64) as usize
            } else {
                SPARE
            }
        }
        _ => SPARE,
    }
}

/// Milliseconds until a piece given back is used again. (It was three
/// frames, a tenth of a second while the title shows a loading screen at 30
/// a second, with up to 18 submissions in the air.)
const REST: u64 = 2500;

fn now() -> u64 {
    crate::host::now_ms()
}

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_POOL").is_none_or(|v| v != "0"))
}

/// Whether a new block of textures is made only while the card has room for
/// it (on by default; `VICTORY_POOL_GATE=0`: whenever no block has room, as
/// before).
pub(crate) fn gate() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_POOL_GATE").is_none_or(|v| v != "0"))
}

/// Whether a piece is cut from the fullest block that has room for it (on
/// by default; `VICTORY_POOL_FULLEST=0`: from the first, as before).
fn fullest() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_POOL_FULLEST").is_none_or(|v| v != "0"))
}

/// Whether allocations scan all ripe blocks for the tightest fitting free range
/// (`VICTORY_POOL_BEST_FIT=1`, off by default; takes precedence over [`fullest`]).
fn best_fit() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_POOL_BEST_FIT").is_some_and(|v| v == "1"))
}

/// Default-on sparse texture pool compaction (`VICTORY_POOL_COMPACT=0` disables):
/// drains under-utilized 64 MiB heaps when headroom/utilization justifies reclaiming
/// sparse blocks to curb VRAM overshoot and Shared GPU spillover.
pub(crate) fn compact_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_POOL_COMPACT").is_none_or(|v| v != "0"))
}

const COMPACT_AT_ONCE: usize = 16;
const COMPACT_HOLD_MS: u64 = 10_000;
const DRAIN_YOUNG_MS: u64 = 10_000;
const DRAIN_GIVE_UP_MS: u64 = 30_000;
const DRAIN_AGAIN_MS: u64 = 120_000;
const DRAIN_BASE_BYTES: u64 = 32 << 20;
const BURST_HOLD_MS: u64 = 2_000;

static BURST_UNTIL: AtomicU64 = AtomicU64::new(0);

/// Pauses sparse pool drain and cancels active draining blocks during a streaming burst
/// so their free holes remain immediately available for incoming world textures.
pub(crate) fn note_load_burst(now_ms: u64) {
    BURST_UNTIL.fetch_max(now_ms.saturating_add(BURST_HOLD_MS), Ordering::Relaxed);
    if compact_on()
        && let Ok(mut pool) = TEXTURES.try_lock()
    {
        pool.call_off_drains(now_ms);
    }
}

/// Whether a recent texture streaming burst is holding off compaction moves.
pub(crate) fn load_burst_active() -> bool {
    now() < BURST_UNTIL.load(Ordering::Relaxed)
}

/// Dynamic free headroom target inside retained pool blocks, reactive to live DXGI
/// budget pressure so 8 GiB cards compact tightly while 16-24+ GiB cards keep warm slack.
fn compact_headroom(memory: Option<[u64; 4]>) -> u64 {
    match memory {
        Some([budget, used, ..]) => {
            let avail = budget.saturating_sub(used);
            let pct = u128::from(used) * 100;
            let b = u128::from(budget);
            if pct >= b * 90 || avail < (512 << 20) {
                BLOCK
            } else if pct >= b * 85 || avail < (768 << 20) {
                2 * BLOCK
            } else {
                (avail / 4).clamp(512 << 20, 1024 << 20)
            }
        }
        None => 2 * BLOCK,
    }
}

/// Byte budget per second for relocating live textures out of draining blocks.
pub(crate) fn move_budget(memory: Option<[u64; 4]>) -> u64 {
    match memory {
        Some([budget, used, ..]) => {
            if used > budget {
                DRAIN_BASE_BYTES.saturating_mul((2 + (used - budget) / (256 << 20)).min(4))
            } else if u128::from(used) * 100 >= u128::from(budget) * 90
                || budget.saturating_sub(used) < (512 << 20)
            {
                DRAIN_BASE_BYTES * 2
            } else {
                DRAIN_BASE_BYTES
            }
        }
        None => DRAIN_BASE_BYTES,
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct CompactFill {
    live: u64,
    room: u64,
    resting: u64,
    largest: u64,
    longest: u64,
    draining: bool,
    may: bool,
}

fn compact_choice(fills: &[Option<CompactFill>], headroom: u64, most: usize) -> Vec<usize> {
    let mut free: u64 = fills
        .iter()
        .flatten()
        .filter(|f| !f.draining)
        .map(|f| f.room + f.resting)
        .sum();
    let mut moving: u64 = fills.iter().flatten().filter(|f| f.draining).map(|f| f.live).sum();
    let mut candidates: Vec<(u64, usize)> = fills
        .iter()
        .enumerate()
        .filter_map(|(i, f)| {
            let f = (*f)?;
            (f.may && !f.draining && f.live > 0).then_some((f.live, i))
        })
        .collect();
    candidates.sort_unstable();
    let mut chosen = Vec::new();
    for (live, i) in candidates {
        if chosen.len() >= most {
            break;
        }
        let Some(f) = fills[i] else { continue };
        let rest = free.saturating_sub(f.room + f.resting);
        if rest < moving + live + headroom {
            break;
        }
        let fits = fills.iter().enumerate().any(|(j, g)| {
            j != i && !chosen.contains(&j) && g.is_some_and(|g| !g.draining && g.longest >= f.largest)
        });
        if !fits {
            continue;
        }
        free = rest;
        moving += live;
        chosen.push(i);
    }
    chosen
}

pub(crate) static DRAIN: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
const D_CHOSEN: usize = 0;
const D_EMPTIED: usize = 1;
const D_GIVEN_UP: usize = 2;
const D_MOVED: usize = 3;
const D_MOVED_BYTES: usize = 4;
const D_WROTE: usize = 5;
const D_SLOTS: usize = 6;

pub(crate) fn note_moves(moved: u64, bytes: u64, wrote: u64, slots: u64) {
    for (i, v) in [
        (D_MOVED, moved),
        (D_MOVED_BYTES, bytes),
        (D_WROTE, wrote),
        (D_SLOTS, slots),
    ] {
        DRAIN[i].fetch_add(v, Ordering::Relaxed);
    }
}

/// Raw `ID3D12Resource` pointers currently placed in texture blocks marked to drain.
pub(crate) fn draining_textures() -> std::collections::HashSet<usize> {
    if !compact_on() {
        return std::collections::HashSet::new();
    }
    lock(&TEXTURES).draining_textures()
}

fn compact_line(pool: &Pool<ID3D12Heap>, memory: Option<[u64; 4]>, draining_now: usize) {
    let mb = |b: u64| b >> 20;
    let c = pool.census();
    let [budget, used] = memory.map_or([0, 0], |[b, u, ..]| [b, u]);
    tracing::info!(
        blocks = c.blocks,
        reserved_mb = mb(c.blocks * BLOCK),
        live_mb = mb(HELD.load(Ordering::Relaxed)),
        free_mb = mb(c.free),
        resting_mb = mb(c.resting),
        headroom_mb = mb(pool.headroom),
        draining_now,
        chosen = DRAIN[D_CHOSEN].load(Ordering::Relaxed),
        emptied = DRAIN[D_EMPTIED].load(Ordering::Relaxed),
        given_up = DRAIN[D_GIVEN_UP].load(Ordering::Relaxed),
        given_back_total = pool.given,
        moved = DRAIN[D_MOVED].load(Ordering::Relaxed),
        moved_mb = mb(DRAIN[D_MOVED_BYTES].load(Ordering::Relaxed)),
        wrote_skipped = DRAIN[D_WROTE].load(Ordering::Relaxed),
        slots_due = DRAIN[D_SLOTS].load(Ordering::Relaxed),
        move_budget_mb_s = mb(move_budget(memory)),
        vram_used_mb = mb(used),
        vram_budget_mb = mb(budget),
        "texture pool compaction (VICTORY_POOL_COMPACT=0 disables)"
    );
}

/// What had no place: `known` if a piece of `len` bytes at `align` would
/// have none where that had none, else this one.
fn smaller(known: Option<(u64, u64)>, len: u64, align: u64) -> (u64, u64) {
    match known {
        Some((l, a)) if l <= len && a <= align => (l, a),
        _ => (len, align),
    }
}

/// Whether a block may be made for a piece that fits none ([`gate`]).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Grow {
    /// The card has room: as before, and blocks ahead too.
    Yes,
    /// It has none, and the texture cannot wait: a block for it, none ahead.
    Must,
    /// It has none, and the texture can wait ([`waiting`]): no block.
    No,
}

/// Since the start: blocks of textures made; times a block was not made for
/// want of room on the card (a texture then waited); blocks made without
/// that room for a texture that could not wait.
pub(crate) static BLOCKS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
const MADE: usize = 0;
const NOT_MADE: usize = 1;
const PAST: usize = 2;

/// Whether the card had no room for a new block when last asked
/// (`crate::resource::block_room`): the free pieces of the blocks are then
/// all the room there is for textures.
static FULL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// See [`FULL`].
pub(crate) fn full() -> bool {
    gate() && FULL.load(Ordering::Relaxed)
}

/// `crate::resource::block_room`'s answer, for [`full`].
pub(crate) fn note_full(full: bool) {
    FULL.store(full, Ordering::Relaxed);
}

/// Whether the card has room for a new block of textures
/// (`crate::resource::block_room`), as it was at most a tenth of a second
/// ago.
fn may_grow() -> bool {
    if !gate() {
        return true;
    }
    static LAST: AtomicU64 = AtomicU64::new(0);
    let tenth = now() / 100 + 1;
    let last = LAST.load(Ordering::Relaxed);
    if last >> 1 == tenth {
        return last & 1 != 0;
    }
    let room = crate::resource::block_room(crate::host::host().and_then(|h| h.video_memory()));
    LAST.store((tenth << 1) | u64::from(room), Ordering::Relaxed);
    room
}

thread_local! {
    /// The texture being made on this thread can wait for a place
    /// ([`waiting`]), and the last one asked for did ([`waits`]).
    static CAN_WAIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static WAITED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Restrict [`texture`] on this thread to free pieces inside already-allocated
    /// pool blocks (`Grow::No`), never creating a new heap or committed resource.
    static EXISTING_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `make`, which may make a host texture that can wait: if no block
/// has a place for it and the card has no room for a new block ([`gate`]),
/// it is not made, and the second value returned says so. Only the pass
/// over textures picked by index asks this way: it leaves the slot due.
pub(crate) fn waiting<T>(make: impl FnOnce() -> T) -> (T, bool) {
    let was = CAN_WAIT.replace(true);
    WAITED.set(false);
    let made = make();
    CAN_WAIT.set(was);
    (made, WAITED.replace(false))
}

/// Runs `make` allowing new host textures ONLY when they fit inside already-allocated
/// pool blocks (zero new D3D12 heap/committed VRAM allocation). Returns `(made, refused)`.
pub(crate) fn existing_only<T>(make: impl FnOnce() -> T) -> (T, bool) {
    let was_wait = CAN_WAIT.replace(true);
    let was_existing = EXISTING_ONLY.replace(true);
    WAITED.set(false);
    let made = make();
    EXISTING_ONLY.set(was_existing);
    CAN_WAIT.set(was_wait);
    (made, WAITED.replace(false))
}

/// Whether this thread is currently restricted to already-allocated pool blocks ([`existing_only`]).
pub(crate) fn is_existing_only() -> bool {
    EXISTING_ONLY.get()
}

/// Within [`waiting`]: whether the texture this thread just asked a block
/// for ([`texture`]) was not made for want of a place. (False outside it.)
pub(crate) fn waits() -> bool {
    WAITED.get()
}

/// For the log: the blocks of textures and the bytes of them free now; by
/// how full each is, and the blocks given back to the card since the start.
pub(crate) fn fill() -> [u64; 11] {
    let pool = lock(&TEXTURES);
    let mut f = [0u64; 11];
    for block in pool.blocks.iter().flatten() {
        let holds = BLOCK.saturating_sub(block.room);
        f[0] += 1;
        f[1] += block.room;
        let quarter = (holds * 4 / BLOCK).min(3) as usize;
        f[2 + 2 * quarter] += 1;
        f[3 + 2 * quarter] += holds;
    }
    f[10] = pool.given;
    f
}

/// How many blocks of textures are made ahead, so that one has been there
/// for a while when its first piece is taken (`VICTORY_RIPE_BLOCKS`, 12;
/// 0: none, and new blocks are used at once, as before).
///
/// A page fault of lists already on the card, in a texture made the same
/// tenth of a second as the first piece of a block made for it, lost the
/// device in runs n08 and n11 (2026-11-25): the title gives a slot that
/// those lists read by index a new texture. Why the card does not have the
/// new block's addresses yet is not known (n11 waited for `MakeResident`;
/// `indirect::tests::new_blocks_under_readers` never loses it). A block that
/// every submission begun before its making has left behind ([`Ripe`]) has
/// no such lists: pieces are cut from those first.
fn ahead() -> usize {
    static AHEAD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *AHEAD.get_or_init(|| std::env::var("VICTORY_RIPE_BLOCKS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(12))
}

/// Submissions begun and finished ([`crate::host::submissions`]), and how
/// many blocks to make ahead (0: every block is ripe at once).
#[derive(Clone, Copy)]
struct Ripe {
    started: u64,
    finished: u64,
    ahead: usize,
    /// Whether a block may be made ([`gate`]), whether the tightest free
    /// range across all ripe blocks is chosen ([`best_fit`]), and whether
    /// the fullest block with room is taken first ([`fullest`]).
    grow: Grow,
    best_fit: bool,
    fullest: bool,
}

impl Ripe {
    const ALL: Ripe = Ripe { started: 0, finished: 0, ahead: 0, grow: Grow::Yes, best_fit: false, fullest: false };

    fn now() -> Ripe {
        let (started, finished) = crate::host::submissions();
        // Not more than are kept ([`room`]): they would go and be made again.
        Ripe {
            started,
            finished,
            ahead: ahead().min(SPARES.load(Ordering::Relaxed)),
            grow: Grow::Yes,
            best_fit: best_fit(),
            fullest: fullest(),
        }
    }

    /// Whether a piece of `len` bytes is cut from a block at all.
    fn pooled(self, len: u64) -> bool {
        // With blocks made ahead, what would be an allocation of its own (and
        // new when the card first reads it) lies in one of those too.
        len != 0 && len <= if self.ahead > 0 { BLOCK } else { BLOCK / 2 }
    }

    fn is<B>(self, block: &Block<B>) -> bool {
        self.ahead == 0 || block.made <= self.finished
    }
}

/// Pieces cut from blocks that were not ripe, for want of a ripe one.
static UNRIPE: AtomicU64 = AtomicU64::new(0);

/// The free ranges of a block: start and length, never two that touch.
struct Ranges(BTreeMap<u64, u64>);

impl Ranges {
    fn new(size: u64) -> Ranges {
        Ranges(BTreeMap::from([(0, size)]))
    }

    /// The lowest place for `len` bytes at a multiple of `align`.
    fn take(&mut self, len: u64, align: u64) -> Option<u64> {
        let (start, size, at) = self.0.iter().find_map(|(&start, &size)| {
            let at = start.next_multiple_of(align);
            (at + len <= start + size).then_some((start, size, at))
        })?;
        Some(self.take_at(start, size, at, len))
    }

    /// Splits a pre-selected range `[start, start + size)` around `[at, at + len)`.
    fn take_at(&mut self, start: u64, size: u64, at: u64, len: u64) -> u64 {
        self.0.remove(&start);
        if at > start {
            self.0.insert(start, at - start);
        }
        if at + len < start + size {
            self.0.insert(at + len, start + size - at - len);
        }
        at
    }

    fn give(&mut self, mut start: u64, mut len: u64) {
        if let Some((&before, &size)) = self.0.range(..start).next_back()
            && before + size == start
        {
            self.0.remove(&before);
            (start, len) = (before, len + size);
        }
        if let Some(size) = self.0.remove(&(start + len)) {
            len += size;
        }
        self.0.insert(start, len);
    }

    fn whole(&self, size: u64) -> bool {
        self.0.get(&0) == Some(&size)
    }
}

/// A part of a block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Piece {
    block: usize,
    start: u64,
    len: u64,
}

struct Block<B> {
    memory: B,
    free: Ranges,
    /// The bytes of `free`.
    room: u64,
    /// The smallest piece (bytes, alignment) its free ranges had no place
    /// for since one last came free in it (as [`Pool::no_fit`]).
    no_fit: Option<(u64, u64)>,
    /// The end of the highest piece ever taken: above it the memory is as
    /// it was made (zeros).
    used_to: u64,
    /// The newest submission begun when it was made ([`Ripe`]).
    made: u64,
    /// When that was (ms).
    since: u64,
    /// When (`now` ms) this block began draining (`0` when active).
    draining: u64,
    /// Earliest timestamp (`now` ms) this block may be chosen to drain again.
    again_at: u64,
}

struct Pool<B> {
    /// `None`: a block let go, its place to be used again.
    blocks: Vec<Option<Block<B>>>,
    /// Pieces given back, and when each may be used again.
    resting: VecDeque<(u64, Piece)>,
    /// The empty blocks it was last told to keep, and the most it keeps.
    spare: usize,
    most: usize,
    retry_growth_at: u64,
    /// The smallest piece (bytes, alignment) that fitted no block since a
    /// piece last came free or a block was made.
    no_fit: Option<(u64, u64)>,
    /// Blocks given back since the start.
    given: u64,
    /// Live placed textures tracked by raw `ID3D12Resource` pointer -> `(block, len)`.
    live: BTreeMap<usize, (usize, u64)>,
    /// Last computed free headroom target (bytes) for compaction telemetry.
    headroom: u64,
}

impl<B: Clone> Pool<B> {
    const fn new(most: usize) -> Pool<B> {
        Pool {
            blocks: Vec::new(),
            resting: VecDeque::new(),
            spare: 0,
            most,
            retry_growth_at: 0,
            no_fit: None,
            given: 0,
            live: BTreeMap::new(),
            headroom: 0,
        }
    }

    /// A piece of `len` bytes and the memory it lies in, and whether that
    /// part was ever used before; `make` makes a block when none has room.
    fn take(&mut self, len: u64, align: u64, now: u64, make: impl FnMut() -> Option<B>) -> Option<(Piece, B, bool)> {
        self.take_ripe(len, align, now, Ripe::ALL, make)
    }

    /// The same from a block that is ripe, if one has room; `make` makes one
    /// ahead too, when few are empty.
    fn take_ripe(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        ripe: Ripe,
        mut make: impl FnMut() -> Option<B>,
    ) -> Option<(Piece, B, bool)> {
        if !ripe.pooled(len) {
            return None;
        }
        self.rested(now);
        // Known to fit no block there is ([`Pool::no_fit`]).
        let known = self.no_fit.is_some_and(|(l, a)| len >= l && align >= a);
        let mut found = None;
        if known {
            // Not looked for.
        } else if ripe.best_fit {
            found = self.cut_best_ripe(len, align, ripe);
        } else if ripe.fullest {
            let fits = |b: &&Block<B>| {
                b.draining == 0 && ripe.is(b) && b.room >= len && !b.no_fit.is_some_and(|(l, a)| len >= l && align >= a)
            };
            let mut order: Vec<(u64, usize)> =
                self.blocks.iter().enumerate().filter_map(|(i, b)| b.as_ref().filter(fits).map(|b| (b.room, i))).collect();
            order.sort_unstable();
            for (_, i) in order {
                let Some(block) = self.blocks[i].as_mut() else { continue };
                if let Some(start) = block.free.take(len, align) {
                    found = Some((i, start));
                    break;
                }
                block.no_fit = Some(smaller(block.no_fit, len, align));
            }
        } else {
            for (i, block) in self.blocks.iter_mut().enumerate() {
                if let Some(block) = block
                    && block.draining == 0
                    && ripe.is(block)
                    && let Some(start) = block.free.take(len, align)
                {
                    found = Some((i, start));
                    break;
                }
            }
        }
        if found.is_none() && !known && ripe.ahead > 0 {
            // The one that has been there the longest.
            let mut unripe: Vec<(u64, usize)> = self
                .blocks
                .iter()
                .enumerate()
                .filter_map(|(i, b)| b.as_ref().filter(|b| b.draining == 0).map(|b| (b.made, i)))
                .collect();
            unripe.sort_unstable();
            found = unripe.into_iter().find_map(|(_, i)| Some((i, self.blocks[i].as_mut()?.free.take(len, align)?)));
        }
        // A failed 64 MiB block must not trigger another driver call for each
        // small texture. Existing free ranges remain usable during backoff.
        let (i, start) = match found {
            Some(found) => found,
            None => {
                if !known {
                    self.no_fit = Some(smaller(self.no_fit, len, align));
                }
                // No block without room on the card for a texture that can
                // wait ([`gate`]).
                if ripe.grow == Grow::No {
                    return None;
                }
                let memory = self.grow(now, &mut make)?;
                let i = self.add(memory, ripe.started);
                (i, self.blocks[i].as_mut()?.free.take(len, align)?)
            }
        };
        if let Some(block) = self.blocks[i].as_mut() {
            block.room -= len;
        }
        if ripe.ahead > 0 {
            if !ripe.is(self.blocks[i].as_ref()?) {
                let n = UNRIPE.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    tracing::info!("textures cut from blocks made while lists ran that still run: {n}");
                }
            }
            let empty = self
                .blocks
                .iter()
                .flatten()
                .filter(|b| b.draining == 0 && b.free.whole(BLOCK))
                .count();
            // (None ahead without room on the card: [`gate`].)
            if empty < ripe.ahead
                && ripe.grow == Grow::Yes
                && let Some(memory) = self.grow(now, &mut make)
            {
                self.add(memory, ripe.started);
            }
        }
        let block = self.blocks[i].as_mut()?;
        let again = start < block.used_to;
        block.used_to = block.used_to.max(start + len);
        Some((Piece { block: i, start, len }, block.memory.clone(), again))
    }

    fn cut_best_ripe(&mut self, len: u64, align: u64, ripe: Ripe) -> Option<(usize, u64)> {
        let mut best = None;
        let mut ceiling = BLOCK;
        'blocks: for (i, block) in self.blocks.iter().enumerate() {
            let Some(block) = block else { continue };
            if block.draining != 0 || !ripe.is(block) || block.room < len || block.no_fit.is_some_and(|(l, a)| len >= l && align >= a) {
                continue;
            }
            for (&start, &size) in &block.free.0 {
                if size < len || size > ceiling {
                    continue;
                }
                let at = start.next_multiple_of(align);
                let key = (size, at - start, i, at);
                if at + len <= start + size && best.is_none_or(|old| key < old) {
                    best = Some(key);
                    // With zero padding, all later ranges of the same size lose the tie.
                    ceiling = size - u64::from(at == start);
                    // Exact fits are already aligned and win all ties.
                    if size == len {
                        break 'blocks;
                    }
                }
            }
        }
        let (size, padding, i, at) = best?;
        let block = self.blocks[i].as_mut()?;
        Some((i, block.free.take_at(at - padding, size, at, len)))
    }

    fn grow(&mut self, now: u64, make: &mut impl FnMut() -> Option<B>) -> Option<B> {
        if now < self.retry_growth_at {
            return None;
        }
        let block = make();
        if block.is_none() {
            self.retry_growth_at = now.saturating_add(500);
        }
        block
    }

    fn add(&mut self, memory: B, made: u64) -> usize {
        let i = match self.blocks.iter().position(Option::is_none) {
            Some(i) => i,
            None => {
                self.blocks.push(None);
                self.blocks.len() - 1
            }
        };
        self.blocks[i] = Some(Block {
            memory,
            free: Ranges::new(BLOCK),
            room: BLOCK,
            no_fit: None,
            used_to: 0,
            made,
            since: crate::host::now_ms(),
            draining: 0,
            again_at: 0,
        });
        self.no_fit = None;
        i
    }

    fn give(&mut self, piece: Piece, now: u64) {
        self.resting.push_back((now + REST, piece));
    }

    /// Makes the pieces that rested long enough free, and lets go of empty
    /// blocks past [`SPARE`].
    fn rested(&mut self, now: u64) {
        self.reclaim(now, SPARES.load(Ordering::Relaxed), false);
    }

    fn reclaim(&mut self, now: u64, limit: usize, sweep: bool) {
        let mut any = false;
        while let Some(&(ready, piece)) = self.resting.front()
            && ready <= now
        {
            self.resting.pop_front();
            if let Some(block) = self.blocks[piece.block].as_mut() {
                block.free.give(piece.start, piece.len);
                block.room += piece.len;
                block.no_fit = None;
                any |= block.free.whole(BLOCK);
            }
            self.no_fit = None;
        }
        // (Without a piece given back too, once there is less room.)
        let most = limit.min(self.most);
        let previous = std::mem::replace(&mut self.spare, most);
        if sweep || any || most < previous {
            let mut spare = 0;
            for block in &mut self.blocks {
                if block.as_ref().is_some_and(|b| b.free.whole(BLOCK)) {
                    if block.as_ref().is_some_and(|b| b.draining != 0) {
                        *block = None;
                        self.given += 1;
                        DRAIN[D_EMPTIED].fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    spare += 1;
                    if spare > most {
                        *block = None;
                        self.given += 1;
                    }
                }
            }
        }
    }

    fn call_off_drains(&mut self, now: u64) -> usize {
        let mut called_off = 0;
        for block in self.blocks.iter_mut().flatten() {
            if block.draining != 0 {
                block.draining = 0;
                block.again_at = now;
                called_off += 1;
            }
        }
        if called_off > 0 {
            self.no_fit = None;
        }
        called_off
    }

    fn choose_compact(&mut self, now: u64, memory: Option<[u64; 4]>) {
        let mut resting = vec![0u64; self.blocks.len()];
        for (_, piece) in &self.resting {
            if let Some(r) = resting.get_mut(piece.block) {
                *r += piece.len;
            }
        }
        for block in self.blocks.iter_mut().flatten() {
            if block.draining != 0 && now >= block.draining + DRAIN_GIVE_UP_MS {
                block.draining = 0;
                block.again_at = now + DRAIN_AGAIN_MS;
                DRAIN[D_GIVEN_UP].fetch_add(1, Ordering::Relaxed);
                self.no_fit = None;
            }
        }
        let headroom = compact_headroom(memory);
        self.headroom = headroom;
        let newest = self.blocks.iter().flatten().map(|b| b.since).max().unwrap_or(0);
        if newest + COMPACT_HOLD_MS > now {
            return;
        }
        let mut largest = vec![0u64; self.blocks.len()];
        for &(block, len) in self.live.values() {
            if let Some(l) = largest.get_mut(block) {
                *l = (*l).max(len);
            }
        }
        let fills: Vec<Option<CompactFill>> = self
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let b = b.as_ref()?;
                Some(CompactFill {
                    live: BLOCK.saturating_sub(b.room + resting[i]),
                    room: b.room,
                    resting: resting[i],
                    largest: largest[i],
                    longest: b.free.0.values().copied().max().unwrap_or(0),
                    draining: b.draining != 0,
                    may: b.again_at <= now && b.since + DRAIN_YOUNG_MS <= now,
                })
            })
            .collect();
        let draining = self.blocks.iter().flatten().filter(|b| b.draining != 0).count();
        for i in compact_choice(&fills, headroom, COMPACT_AT_ONCE.saturating_sub(draining)) {
            if let Some(b) = self.blocks[i].as_mut() {
                b.draining = now.max(1);
                DRAIN[D_CHOSEN].fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn draining_textures(&self) -> std::collections::HashSet<usize> {
        let mut out = std::collections::HashSet::new();
        if !self.blocks.iter().flatten().any(|b| b.draining != 0) {
            return out;
        }
        for (&raw, &(block, _)) in &self.live {
            if self.blocks.get(block).and_then(Option::as_ref).is_some_and(|b| b.draining != 0) {
                out.insert(raw);
            }
        }
        out
    }

    fn blocks(&self) -> usize {
        self.blocks.iter().flatten().count()
    }

    /// What the blocks hold now, for [`stats`].
    fn census(&self) -> Census {
        let mut c = Census::default();
        for block in self.blocks.iter().flatten() {
            c.blocks += 1;
            c.empty += u64::from(block.free.whole(BLOCK));
            let mut free = 0;
            for &len in block.free.0.values() {
                free += len;
                c.ranges += 1;
                c.largest = c.largest.max(len);
                if len >= 1 << 20 {
                    c.wide += len;
                }
            }
            c.free += free;
            // (Pieces that rest count as taken: they are not free yet.)
            c.full[((BLOCK - free) * 4 / BLOCK).min(3) as usize] += 1;
        }
        c.resting = self.resting.iter().map(|(_, piece)| piece.len).sum();
        c
    }
}

/// A pool's blocks at one moment: how many there are and how many of them
/// are empty; the bytes free in them now, in how many ranges, the largest of
/// those, and the bytes in ranges of 1 MiB and more; the bytes of pieces
/// given back that rest; and the blocks by how full they are, in quarters.
#[derive(Default)]
struct Census {
    blocks: u64,
    empty: u64,
    free: u64,
    ranges: u64,
    largest: u64,
    wide: u64,
    resting: u64,
    full: [u64; 4],
}

/// A mapped upload buffer's memory.
#[derive(Clone)]
struct Upload(ID3D12Resource, *mut u8);
// SAFETY: the mapping is written by the owners of its pieces, each its own.
unsafe impl Send for Upload {}

static TEXTURES: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::new(SPARE_KEPT));
static STAGING: Mutex<Pool<Upload>> = Mutex::new(Pool::new(STAGING_KEPT));

fn lock<T>(m: &'static Mutex<T>) -> std::sync::MutexGuard<'static, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Bytes of the pieces textures hold now.
static HELD: AtomicU64 = AtomicU64::new(0);

/// Bytes of the texture blocks no texture holds: the card's memory in use
/// by us that new textures take first.
pub(crate) fn texture_room() -> u64 {
    (lock(&TEXTURES).blocks() as u64 * BLOCK).saturating_sub(HELD.load(Ordering::Relaxed))
}

/// For the memory line: blocks of textures and of staging buffers, in MiB.
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 2] {
    [lock(&TEXTURES).blocks() as u64 * (BLOCK >> 20), lock(&STAGING).blocks() as u64 * (BLOCK >> 20)]
}

/// Whether the texture blocks are counted in the log every five seconds
/// (`VICTORY_POOL_STATS=1`; off by default): how full the blocks are, how
/// their free bytes lie, the textures by the size of their pieces, and what
/// the small ones would hold at multiples of 4 KiB ([`small_placement`]),
/// which costs one more question of the host for each texture made.
///
/// What it showed on an RTX 4070 Laptop (8 GiB), Series S profile,
/// 2026-11-27, five minutes into a run with `VICTORY_POOL_SMALL=0`: 57
/// blocks (3,648 MB) for 2,387 MB of textures, 1,260 MB of them free in 1,655
/// ranges, 25 blocks less than half full and none empty; 13,363 of 15,836
/// textures in pieces of 64 KiB, and 13,748 that would hold 222 MB at
/// multiples of 4 KiB where they held 907 MB.
fn stats_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_POOL_STATS").is_some_and(|v| v == "1"))
}

/// The live textures by their piece's bytes (64 KiB and less, to 256 KiB, to
/// 1 MiB, to 4 MiB, more): how many, and the bytes.
static LIVE: [[AtomicU64; 2]; 5] = [const { [const { AtomicU64::new(0) }; 2] }; 5];
/// The live textures that could lie at multiples of 4 KiB and do not: how
/// many, the bytes their pieces hold, and the bytes they would hold there.
static SMALLER: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn class(len: u64) -> usize {
    match len {
        0..=0x1_0000 => 0,
        0x1_0001..=0x4_0000 => 1,
        0x4_0001..=0x10_0000 => 2,
        0x10_0001..=0x40_0000 => 3,
        _ => 4,
    }
}

/// A texture took `piece` (`made`) or gave it back; `small`: the bytes it
/// would hold at multiples of 4 KiB, 0 if it could not lie there or was not
/// asked ([`stats_on`]).
fn counted(piece: Piece, small: u64, made: bool) {
    let step = |counter: &AtomicU64, by: u64| {
        if made {
            counter.fetch_add(by, Ordering::Relaxed);
        } else {
            counter.fetch_sub(by, Ordering::Relaxed);
        }
    };
    let live = &LIVE[class(piece.len)];
    step(&live[0], 1);
    step(&live[1], piece.len);
    if small != 0 {
        step(&SMALLER[0], 1);
        step(&SMALLER[1], piece.len);
        step(&SMALLER[2], small);
    }
}

/// The log's line of [`stats_on`].
fn stats() {
    let c = lock(&TEXTURES).census();
    let live: [[u64; 2]; 5] = std::array::from_fn(|i| std::array::from_fn(|j| LIVE[i][j].load(Ordering::Relaxed)));
    let smaller: [u64; 3] = std::array::from_fn(|i| SMALLER[i].load(Ordering::Relaxed));
    let mb = |bytes: u64| bytes >> 20;
    tracing::info!(
        "texture blocks (VICTORY_POOL_STATS=1): {} of them ({} MB), {} MB held by {} textures, {} MB free now in {} ranges (the largest \
         {} KB; {} MB of it in ranges of 1 MiB and more), {} MB resting, {} blocks empty; blocks by how full: {} under a quarter, {} \
         under a half, {} under three quarters, {} above; textures by their piece: {} of 64 KiB ({} MB), {} to 256 KiB ({} MB), {} to \
         1 MiB ({} MB), {} to 4 MiB ({} MB), {} larger ({} MB); {} of them could lie at multiples of 4 KiB and would hold {} MB where \
         they hold {} MB",
        c.blocks,
        mb(c.blocks * BLOCK),
        mb(HELD.load(Ordering::Relaxed)),
        live.iter().map(|l| l[0]).sum::<u64>(),
        mb(c.free),
        c.ranges,
        c.largest >> 10,
        mb(c.wide),
        mb(c.resting),
        c.empty,
        c.full[0],
        c.full[1],
        c.full[2],
        c.full[3],
        live[0][0],
        mb(live[0][1]),
        live[1][0],
        mb(live[1][1]),
        live[2][0],
        mb(live[2][1]),
        live[3][0],
        mb(live[3][1]),
        live[4][0],
        mb(live[4][1]),
        smaller[0],
        mb(smaller[2]),
        mb(smaller[1]),
    );
}

/// Part of a block of mapped upload memory, back in the pool when dropped.
pub(crate) struct StagingPiece(Piece);

impl Drop for StagingPiece {
    fn drop(&mut self) {
        lock(&STAGING).give(self.0, now());
    }
}

/// `bytes` of upload memory, all zeros: the buffer it lies in, where in
/// that buffer, and its mapping. `None`: not pooled.
pub(crate) fn staging(host: &crate::host::Host, bytes: u64) -> Option<(StagingPiece, ID3D12Resource, u64, *mut u8)> {
    if !on() {
        return None;
    }
    // Copies from a buffer begin at multiples of 512.
    let bytes = bytes.next_multiple_of(512);
    let (piece, memory, again) = lock(&STAGING).take(bytes, 512, now(), || {
        // Only gate speculative bindless prefetch on staging-pool growth
        // headroom; table-bound textures and decoration bakes are sampled
        // immediately and would otherwise read uninitialized/reused VRAM.
        let speculative = crate::texture::PICKING.get().is_some() && !crate::texture::BAKING.get();
        if speculative && !crate::residency::allow_staging_growth(false) {
            return None;
        }
        let (buffer, data) = host.upload_buffer(BLOCK)?;
        crate::host::name(&buffer, || "staging of textures (a block)".into());
        Some(Upload(buffer, data))
    })?;
    let owned = StagingPiece(piece);
    // SAFETY: the piece lies in the block's mapping.
    let data = unsafe { memory.1.add(piece.start as usize) };
    if again {
        // What is not detiled into it (an unmapped texture) uploads zeros,
        // as from a buffer of its own.
        // SAFETY: the piece is ours alone.
        unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
    }
    Some((owned, memory.0, piece.start, data))
}

/// An object the host texture holds and releases when it goes: its piece
/// is free then.
#[repr(C)]
struct Reclaim {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    piece: Piece,
    /// What [`counted`] was told of it.
    small: u64,
    /// Raw texture pointer recorded in [`Pool::live`] while alive.
    raw: usize,
}

const RECLAIM_KEY: GUID = GUID::from_u128(0x6f0e2f0c_5a59_4b1e_9a3f_7f4d2c9be713);

/// Whether `texture` was placed inside a pool block (so D3D12 aliasing
/// barriers are legal on it; committed fallback textures must not receive
/// aliasing barriers).
pub(crate) fn is_pooled(texture: &ID3D12Resource) -> bool {
    if !on() {
        return false;
    }
    let mut size = 0u32;
    // SAFETY: querying presence with `None` writes only `size` and does not AddRef.
    unsafe { texture.GetPrivateData(&RECLAIM_KEY, &mut size, None).is_ok() }
}

/// Returns occupied+resting bytes (`BLOCK - block.room`) in each texture's pool
/// block for callers that prioritize draining sparse blocks during eviction.
pub(crate) fn block_used_bytes(raws: &[usize]) -> std::collections::HashMap<usize, u64> {
    if raws.is_empty() {
        return std::collections::HashMap::new();
    }
    let pool = lock(&TEXTURES);
    raws.iter()
        .filter_map(|&raw| {
            let &(idx, _) = pool.live.get(&raw)?;
            let block = pool.blocks.get(idx).and_then(Option::as_ref)?;
            Some((raw, BLOCK.saturating_sub(block.room)))
        })
        .collect()
}

struct Methods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for Methods {}

static RECLAIM: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    const E_NOINTERFACE: HRESULT = HRESULT(0x8000_4002_u32 as i32);
    // SAFETY: COM's arguments.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    E_NOINTERFACE
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe { (*this.cast::<Reclaim>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    unsafe {
        let left = (*this.cast::<Reclaim>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Reclaim>());
            HELD.fetch_sub(gone.piece.len, Ordering::Relaxed);
            counted(gone.piece, gone.small, false);
            let mut pool = lock(&TEXTURES);
            if pool.live.get(&gone.raw).map(|&(b, _)| b) == Some(gone.piece.block) {
                pool.live.remove(&gone.raw);
            }
            pool.give(gone.piece, now());
        }
        left
    }
}

fn small_placement_for(value: Option<&std::ffi::OsStr>, is_amd: bool) -> bool {
    match value.and_then(std::ffi::OsStr::to_str).map(str::trim) {
        Some("0") => false,
        Some("1") => true,
        _ => !is_amd,
    }
}

/// Whether textures of 64 KiB and less are placed at multiples of 4 KiB in
/// their block, where the host allows it: default-on on non-AMD GPUs
/// (`VICTORY_POOL_SMALL=0` disables) and off by default on AMD drivers where
/// 4 KiB placed textures have caused GPU page faults (`VICTORY_POOL_SMALL=1`
/// forces on).
fn small_placement(device: &ID3D12Device) -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_POOL_SMALL") {
        return on;
    }
    static ENV: std::sync::OnceLock<Option<std::ffi::OsString>> = std::sync::OnceLock::new();
    let env = ENV.get_or_init(|| std::env::var_os("VICTORY_POOL_SMALL"));
    let amd = crate::indirect::amd(device);
    let on = small_placement_for(env.as_deref(), amd);
    static LOGGED: std::sync::Once = std::sync::Once::new();
    LOGGED.call_once(|| {
        tracing::info!(
            on,
            amd,
            "4 KiB small texture placement in pool blocks (VICTORY_POOL_SMALL=0: 64 KiB only)"
        );
    });
    on
}

/// Diagnostics: whether the card reads a pooled texture inside the piece it
/// was placed in. A block's address is taken as the lowest of its textures'
/// descriptor bases less their pieces' starts (a texture's first level may
/// lie past its piece's start, never before it); a texture whose first level
/// the card would read from past its piece's end is said loudly. (Ported
/// from Belobug/VIctory-Belobug-AMD c278f0d.)
#[cfg(feature = "diagnostics")]
fn where_the_card_reads(heap: &ID3D12Heap, texture: &ID3D12Resource, piece: Piece) {
    static BLOCKS: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());
    static SAID: AtomicU64 = AtomicU64::new(0);
    let Some(base) = crate::book::address(texture) else { return };
    let Some(seen) = base.checked_sub(piece.start) else { return };
    let raw = heap.as_raw() as usize;
    let block = {
        let mut blocks = BLOCKS.lock().unwrap_or_else(|e| e.into_inner());
        match blocks.iter_mut().find(|b| b.0 == raw) {
            Some(b) => {
                b.1 = b.1.min(seen);
                b.1
            }
            None => {
                if blocks.len() >= 4096 {
                    blocks.remove(0);
                }
                blocks.push((raw, seen));
                seen
            }
        }
    };
    let into = base - block - piece.start;
    // SAFETY: a live texture.
    let desc = unsafe { texture.GetDesc() };
    // The first level's bytes, as a copy would have them.
    let mut level = 0u64;
    if let Some(host) = crate::host::made_host() {
        // SAFETY: plain query of a valid description.
        unsafe { host.device.GetCopyableFootprints(&desc, 0, 1, 0, None, None, None, Some(&raw mut level)) };
    }
    if into + level > piece.len {
        let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 50 || n.is_power_of_two() {
            tracing::error!(
                times = n,
                base = format_args!("{base:#x}"),
                piece_start = format_args!("{:#x}", piece.start),
                piece_len = format_args!("{:#x}", piece.len),
                into = format_args!("{into:#x}"),
                first_level_bytes = format_args!("{level:#x}"),
                width = desc.Width,
                height = desc.Height,
                levels = desc.MipLevels,
                format = desc.Format.0,
                "POOL: the card reads a pooled texture's first level past the end of the piece it was placed in"
            );
        }
    }
    // Every placement offset and where the first level lies, a few of them.
    static SHOWN: AtomicU64 = AtomicU64::new(0);
    if into > 0 && SHOWN.fetch_add(1, Ordering::Relaxed) < 40 {
        tracing::info!(
            into = format_args!("{into:#x}"),
            piece_start = format_args!("{:#x}", piece.start),
            piece_len = format_args!("{:#x}", piece.len),
            width = desc.Width,
            height = desc.Height,
            levels = desc.MipLevels,
            format = desc.Format.0,
            alignment = desc.Alignment,
            "pool: a texture's first level lies past its piece's start"
        );
    }
}

/// Textures made in the last second ([`fresh`]), and when.
static RECENT: Mutex<VecDeque<(usize, u64)>> = Mutex::new(VecDeque::new());

/// Whether `texture` was made in a block in the last second.
pub(crate) fn fresh(texture: &ID3D12Resource) -> bool {
    let raw = texture.as_raw() as usize;
    let since = now().saturating_sub(1000);
    RECENT.lock().unwrap_or_else(|e| e.into_inner()).iter().rev().take_while(|r| r.1 >= since).any(|r| r.0 == raw)
}

fn made_now(texture: &ID3D12Resource) {
    let now = now();
    let raw = texture.as_raw() as usize;
    {
        let mut recent = RECENT.lock().unwrap_or_else(|e| e.into_inner());
        while recent.front().is_some_and(|r| r.1 + 1000 < now) {
            recent.pop_front();
        }
        recent.push_back((raw, now));
    }
    if !crate::descriptor::host::show_new_later() {
        return;
    }
    let begun = crate::host::submissions().0;
    NEWEST_BEGUN.fetch_max(begun, Ordering::Relaxed);
    let mut unseen = UNSEEN.lock().unwrap_or_else(|e| e.into_inner());
    let finished = crate::host::submissions().1;
    // Those every submission begun before them has left behind are no
    // one's concern any more (and a raw pointer may come again).
    unseen.retain(|_, b| *b > finished);
    unseen.insert(raw, begun);
}

/// Pooled textures made while submissions begun before them may still run:
/// the submissions begun when each was made (with
/// `crate::descriptor::host::show_new_later` only). Ported from
/// Belobug/VIctory-Belobug-AMD 4cd2d13.
static UNSEEN: std::sync::LazyLock<Mutex<std::collections::HashMap<usize, u64>>> = std::sync::LazyLock::new(Default::default);
/// The newest of those numbers (nothing to look up once it has finished).
static NEWEST_BEGUN: AtomicU64 = AtomicU64::new(0);

/// Whether a texture was made in a block while a submission begun before
/// it may still run ([`begun_before`]).
fn any_unseen() -> bool {
    NEWEST_BEGUN.load(Ordering::Relaxed) > crate::host::submissions().1
}

/// The submissions begun when `texture` was made in a block, if one of
/// those may still be on the card: lists already sent then must not find it
/// in a slot they read by index (`crate::descriptor::host::show_new_later`).
/// Every device loss with the pool in the report of
/// Belobug/VIctory-Belobug-AMD (runs n08, n11, n15, steps-ab2, start-3 and a
/// user's play-1125-2107) was a page fault at the first byte of a texture
/// made that very millisecond, its title slot changed "at once" while lists
/// sent before it read that slot by index.
pub(crate) fn begun_before(texture: &ID3D12Resource) -> Option<u64> {
    if !any_unseen() {
        return None;
    }
    let finished = crate::host::submissions().1;
    let raw = texture.as_raw() as usize;
    let unseen = UNSEEN.lock().unwrap_or_else(|e| e.into_inner());
    unseen.get(&raw).copied().filter(|&begun| begun > finished)
}

/// Makes `texture` give `piece` back when the last reference to it goes.
fn give_back_with(texture: &ID3D12Resource, piece: Piece, small: u64) -> bool {
    let raw = texture.as_raw() as usize;
    let made = Box::into_raw(Box::new(Reclaim {
        methods: &RECLAIM.0,
        references: AtomicU32::new(1),
        piece,
        small,
        raw,
    }));
    // SAFETY: a COM object of ours with one reference, which this takes and
    // drops at the end; the texture takes its own.
    unsafe {
        let object = IUnknown::from_raw(made.cast());
        if texture.SetPrivateDataInterface(&RECLAIM_KEY, &object).is_err() {
            // Never given back: the piece stays taken, nothing is reused
            // under a texture that may be alive.
            std::mem::forget(object);
            false
        } else {
            true
        }
    }
}

/// A texture of `desc` (no target, depth or unordered access) in a block;
/// `None`: not pooled, or the host refused.
///
/// # Safety
/// `desc` is a valid description.
pub(crate) unsafe fn texture(
    device: &ID3D12Device,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    let existing_only = EXISTING_ONLY.get();
    if !on() {
        if existing_only {
            WAITED.set(true);
        }
        return None;
    }
    // Small textures lie at multiples of 4 KiB where the host allows it
    // (the top mip is 64 KiB at most) and [`small_placement`] says so: 64 KiB
    // each otherwise.
    // SAFETY: the caller's description.
    let mut d = unsafe { *desc };
    let small_on = small_placement(device);
    d.Alignment = if small_on { u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT) } else { 0 };
    // SAFETY: plain queries.
    let mut info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    if info.SizeInBytes == u64::MAX || info.Alignment != d.Alignment {
        d.Alignment = 0;
        info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    }
    if info.SizeInBytes == u64::MAX {
        if existing_only {
            WAITED.set(true);
        }
        return None;
    }
    // For the census ([`stats_on`]): what its piece would be at multiples of
    // 4 KiB, if it does not lie at those and the host would have it there.
    // Skip when `small_placement(device)` is already true: the probe above already
    // queried `D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT` and fell back.
    let small = if stats_on() && !small_on && info.Alignment > u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT) {
        // SAFETY: the caller's description.
        let mut at = unsafe { *desc };
        at.Alignment = u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT);
        // SAFETY: a plain query.
        let there = unsafe { device.GetResourceAllocationInfo(0, &[at]) };
        if there.SizeInBytes != u64::MAX && there.Alignment == at.Alignment { there.SizeInBytes } else { 0 }
    } else {
        0
    };
    // Whether a block may be made for it if it fits none ([`gate`]).
    WAITED.set(false);
    let mut ripe = Ripe::now();
    ripe.grow = if existing_only {
        Grow::No
    } else {
        match (may_grow(), CAN_WAIT.get()) {
            (true, _) => Grow::Yes,
            (false, false) => Grow::Must,
            (false, true) => Grow::No,
        }
    };
    let taken = lock(&TEXTURES).take_ripe(info.SizeInBytes, info.Alignment.max(1), now(), ripe, || {
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: BLOCK,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | crate::host::not_resident(),
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
            crate::residency::allocation_error(&e);
            tracing::warn!(error = %e, "no block of texture memory");
        }
        if let Some(h) = &heap
            && let Err(e) = crate::host::resident_soon(device, h, true)
        {
            tracing::warn!(error = %e, "a block of texture memory is not resident");
            return None;
        }
        if heap.is_some() {
            BLOCKS[MADE].fetch_add(1, Ordering::Relaxed);
            if ripe.grow == Grow::Must {
                let n = BLOCKS[PAST].fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    tracing::info!(
                        "blocks of textures made without room on the card, for textures that could not wait (read through a \
                         table now, or baked): {n}"
                    );
                }
            }
        }
        heap
    });
    #[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
    let Some((piece, heap, again)) = taken else {
        // Not made for want of a place (or existing-only constraint): it waits.
        if existing_only || (ripe.grow == Grow::No && ripe.pooled(info.SizeInBytes)) {
            if ripe.pooled(info.SizeInBytes) {
                BLOCKS[NOT_MADE].fetch_add(1, Ordering::Relaxed);
            }
            WAITED.set(true);
        }
        return None;
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: the piece is no one else's; the heap lives while a piece of
    // it is taken.
    let result = unsafe { device.CreatePlacedResource(&heap, piece.start, &d, state, None, &mut made) };
    match (result, made) {
        (Ok(()), Some(made)) => {
            HELD.fetch_add(piece.len, Ordering::Relaxed);
            counted(piece, small, true);
            if give_back_with(&made, piece, small) {
                lock(&TEXTURES).live.insert(made.as_raw() as usize, (piece.block, piece.len));
            }
            made_now(&made);
            #[cfg(feature = "diagnostics")]
            {
                crate::book::made(&made, || "a texture in a block".into());
                where_the_card_reads(&heap, &made, piece);
                crate::book::block(&heap, &made, piece.start, BLOCK);
                crate::book::note(made.as_raw() as usize, || {
                    let block = lock(&TEXTURES).blocks.get(piece.block).and_then(Option::as_ref).map(|b| (b.made, b.since));
                    let (submission, since) = block.unwrap_or_default();
                    format!(
                        "; piece {:#x}+{:#x} of block {} {:#x} made {:.1} s before it at submission {submission}, used before: {again}, made at submissions {:?}",
                        piece.start,
                        piece.len,
                        piece.block,
                        heap.as_raw() as usize,
                        now().saturating_sub(since) as f64 / 1e3,
                        crate::host::submissions()
                    )
                });
            }
            Some(made)
        }
        _ => {
            lock(&TEXTURES).give(piece, now());
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_are_cut_aligned_and_join_again() {
        let mut r = Ranges::new(1024);
        assert_eq!(r.take(100, 64), Some(0));
        assert_eq!(r.take(100, 64), Some(128));
        assert_eq!(r.take(28, 4), Some(100));
        assert_eq!(r.take(2000, 4), None);
        r.give(128, 100);
        r.give(0, 100);
        assert!(!r.whole(1024));
        r.give(100, 28);
        assert!(r.whole(1024));
    }

    #[test]
    fn the_census_counts_what_is_free_resting_and_how_full_blocks_are() {
        let mut pool: Pool<u32> = Pool::new(2);
        let (kept, ..) = pool.take(BLOCK / 2, 64 << 10, 0, || Some(1)).unwrap();
        let (given, ..) = pool.take(1 << 20, 64 << 10, 0, || Some(1)).unwrap();
        assert_eq!((kept.start, given.start), (0, BLOCK / 2));
        let c = pool.census();
        assert_eq!((c.blocks, c.empty, c.ranges, c.resting), (1, 0, 1, 0));
        assert_eq!(c.free, BLOCK / 2 - (1 << 20));
        assert_eq!(c.full, [0, 0, 1, 0]);
        // A piece given back rests: neither held nor free.
        pool.give(given, 0);
        let c = pool.census();
        assert_eq!((c.resting, c.free, c.full), (1 << 20, BLOCK / 2 - (1 << 20), [0, 0, 1, 0]));
        pool.reclaim(REST, 2, false);
        let c = pool.census();
        assert_eq!((c.resting, c.free, c.ranges, c.largest, c.wide), (0, BLOCK / 2, 1, BLOCK / 2, BLOCK / 2));
        assert_eq!(c.full, [0, 0, 1, 0]);
    }

    #[test]
    fn textures_are_counted_by_their_piece() {
        assert_eq!([0x1_0000, 0x1_0001, 0x4_0000, 0x10_0000, 0x40_0000, 0x40_0001].map(class), [0, 1, 1, 2, 3, 4]);
    }

    #[test]
    fn empty_blocks_stay_while_the_card_has_room() {
        const GIB: u64 = 1 << 30;
        assert_eq!(spares(Some([8 * GIB, (8 * GIB) - (256 << 20), 0, 0]), true, false), 0);
        assert_eq!(spares(Some([8 * GIB, (8 * GIB) * 80 / 100, 0, 0]), true, false), 6);
        assert_eq!(spares(Some([16 * GIB, 8 * GIB, 0, 0]), true, false), 32);
        assert_eq!(spares(Some([32 * GIB, 8 * GIB, 0, 0]), true, false), SPARE_KEPT);
        assert_eq!(spares(Some([16 * GIB, (16 * GIB * 85).div_ceil(100), 0, 0]), true, false), SPARE);
        assert_eq!(spares(Some([16 * GIB, (16 * GIB * 89).div_ceil(100), 0, 0]), true, false), SPARE);
        assert_eq!(spares(Some([16 * GIB, (16 * GIB * 90).div_ceil(100), 0, 0]), true, false), 0);
        assert_eq!(spares(Some([16 * GIB, 2 * GIB, 0, 0]), false, false), SPARE);
        assert_eq!(spares(Some([16 * GIB, 2 * GIB, 0, 0]), true, true), 0);
        assert_eq!(spares(None, true, false), SPARE);
        assert_eq!(spares(None, true, true), 0);
    }

    #[test]
    fn small_placement_defaults_on_for_non_amd_and_honors_overrides() {
        use std::ffi::OsStr;
        assert!(small_placement_for(None, false));
        assert!(!small_placement_for(None, true));
        assert!(!small_placement_for(Some(OsStr::new("0")), false));
        assert!(small_placement_for(Some(OsStr::new("1")), true));
    }

    #[test]
    fn a_failed_block_is_not_retried_for_each_small_upload() {
        let mut pool: Pool<u32> = Pool::new(2);
        let calls = std::cell::Cell::new(0);
        let refuse = || { calls.set(calls.get() + 1); None };
        for size in [704008, 179720, 179720, 24080, 48648, 524288, 89616, 351760] {
            assert!(pool.take(size, 512, 12, refuse).is_none());
        }
        assert_eq!(calls.get(), 1);
        assert!(pool.take(24080, 512, 1012, || Some(1)).is_some());
    }

    #[test]
    fn budget_tick_reclaims_idle_blocks_without_reusing_live_or_resting_pieces() {
        let mut pool = Pool::new(STAGING_KEPT);
        let (held, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(1)).unwrap();
        let (resting, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(2)).unwrap();
        pool.give(resting, 0);
        for i in 0..12 {
            pool.add(i, 0);
        }
        pool.reclaim(0, SPARE_KEPT, true);
        assert_eq!(pool.blocks(), STAGING_KEPT + 1);
        pool.reclaim(REST - 1, SPARE, true);
        assert_eq!(pool.blocks(), SPARE + 1);
        assert_eq!(pool.resting.len(), 1);
        pool.reclaim(REST, 0, true);
        assert_eq!(pool.blocks(), 1);
        assert!(pool.resting.is_empty());
        pool.give(held, REST);
        pool.reclaim(2 * REST, 0, true);
        assert_eq!(pool.blocks(), 0);
    }

    #[test]
    fn pieces_never_overlap_and_rest_before_they_are_used_again() {
        let mut pool: Pool<u32> = Pool::new(SPARE);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let mut taken: Vec<Piece> = Vec::new();
        for i in 0..500u64 {
            let (p, _, again) = pool.take(65536 * (1 + i % 7), 65536, 0, make).unwrap();
            assert!(!again);
            assert!(taken.iter().all(|q| q.block != p.block || p.start + p.len <= q.start || q.start + q.len <= p.start));
            taken.push(p);
        }
        let blocks = pool.blocks();
        assert!(blocks >= 2);
        // Given back at 10: not used again before 10 + REST.
        let first = taken[0];
        pool.give(first, 10);
        let (p, _, _) = pool.take(first.len, 65536, 10 + REST - 1, make).unwrap();
        assert_ne!((p.block, p.start), (first.block, first.start));
        let (q, _, again) = pool.take(first.len, 65536, 10 + REST, make).unwrap();
        assert_eq!((q.block, q.start, again), (first.block, first.start, true));
        // Everything back: the empty blocks past the spare ones go.
        for p in taken.drain(1..).chain([p, q]) {
            pool.give(p, 20);
        }
        pool.rested(20 + REST);
        assert_eq!(pool.blocks(), blocks.min(SPARE));
        // Too big for a block, and a block that cannot be made.
        assert!(pool.take(BLOCK, 65536, 30, make).is_none());
        let mut none: Pool<u32> = Pool::new(SPARE);
        assert!(none.take(65536, 65536, 0, || None).is_none());
    }

    #[test]
    fn pieces_come_from_blocks_older_than_the_lists_that_run() {
        let mut pool: Pool<u64> = Pool::new(SPARE_KEPT);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let at = |started, finished| Ripe { started, finished, ahead: 2, ..Ripe::ALL };
        let take = |pool: &mut Pool<u64>, ripe| pool.take_ripe(BLOCK / 2, 65536, 0, ripe, make).unwrap().1;
        // Nothing runs: at once, and two are made ahead, one a time.
        assert_eq!(take(&mut pool, at(0, 0)), 1);
        assert_eq!(made.get(), 2);
        assert_eq!(take(&mut pool, at(0, 0)), 1);
        assert_eq!(made.get(), 3);
        // 4 is made while submission 5 runs.
        assert_eq!(take(&mut pool, at(5, 4)), 2);
        assert_eq!(made.get(), 4);
        assert_eq!(take(&mut pool, at(5, 4)), 2);
        assert_eq!(take(&mut pool, at(6, 4)), 3);
        assert_eq!(take(&mut pool, at(6, 4)), 3);
        // None is ripe: the oldest; it is ripe once 5 has finished.
        assert_eq!(take(&mut pool, at(7, 4)), 4);
        assert_eq!(take(&mut pool, at(7, 5)), 4);
        // A whole block's worth too.
        assert_eq!(pool.take_ripe(BLOCK, 65536, 0, at(8, 7), make).unwrap().1, 5);
        // Off: the first with room, whatever its age, none ahead.
        let n = made.get();
        assert_eq!(pool.take(BLOCK / 2, 65536, 0, make).unwrap().1, 6);
        assert_eq!(made.get(), n);
        assert!(pool.take(BLOCK, 65536, 0, make).is_none());
    }

    #[test]
    fn no_block_is_made_without_room_for_a_texture_that_can_wait() {
        let mut pool: Pool<u64> = Pool::new(SPARE_KEPT);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let ripe = |grow| Ripe { ahead: 2, grow, ..Ripe::ALL };
        let quarter = BLOCK / 4;
        let (first, _, _) = pool.take_ripe(quarter, 65536, 0, ripe(Grow::Yes), make).unwrap();
        assert_eq!((pool.blocks(), made.get()), (2, 2));
        for _ in 0..7 {
            assert!(pool.take_ripe(quarter, 65536, 0, ripe(Grow::No), make).is_some());
        }
        assert_eq!((pool.blocks(), made.get()), (2, 2));
        assert!(pool.take_ripe(quarter, 65536, 0, ripe(Grow::No), make).is_none());
        assert_eq!(pool.no_fit, Some((quarter, 65536)));
        assert!(pool.take_ripe(2 * quarter, 65536, 0, ripe(Grow::No), make).is_none());
        assert!(pool.take_ripe(65536, 65536, 0, ripe(Grow::No), make).is_none());
        assert_eq!(pool.no_fit, Some((65536, 65536)));
        assert_eq!((pool.blocks(), made.get()), (2, 2));
        assert!(pool.take_ripe(quarter, 65536, 0, ripe(Grow::Must), make).is_some());
        assert_eq!((pool.blocks(), made.get()), (3, 3));
        assert_eq!(pool.no_fit, None);
        for _ in 0..3 {
            assert!(pool.take_ripe(quarter, 65536, 0, ripe(Grow::No), make).is_some());
        }
        assert!(pool.take_ripe(quarter, 65536, 0, ripe(Grow::No), make).is_none());
        pool.give(first, 0);
        assert!(pool.take_ripe(quarter, 65536, REST - 1, ripe(Grow::No), make).is_none());
        let (again, _, _) = pool.take_ripe(quarter, 65536, REST, ripe(Grow::No), make).unwrap();
        assert_eq!((again.block, again.start), (first.block, first.start));
        assert_eq!((pool.blocks(), made.get()), (3, 3));
        assert!(!ripe(Grow::No).pooled(BLOCK + 1));
        assert!(ripe(Grow::No).pooled(BLOCK));
        assert!(!Ripe::ALL.pooled(BLOCK));
    }

    #[test]
    fn the_fullest_block_with_room_is_taken_first() {
        let mut pool: Pool<u64> = Pool::new(0);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let ripe = Ripe { fullest: true, ..Ripe::ALL };
        let piece = BLOCK / 8;
        let taken: Vec<Piece> = (0..24).map(|_| pool.take_ripe(piece, 65536, 0, ripe, make).unwrap().0).collect();
        assert_eq!(pool.blocks(), 3);
        let mut kept = Vec::new();
        for (i, p) in taken.into_iter().enumerate() {
            let keep = match p.block {
                0 => i % 8 == 0,
                1 => i % 8 < 6,
                _ => i % 8 < 3,
            };
            if keep {
                kept.push(p);
            } else {
                pool.give(p, 0);
            }
        }
        pool.reclaim(REST, 0, true);
        let rooms = |pool: &Pool<u64>| pool.blocks.iter().map(|b| b.as_ref().map_or(u64::MAX, |b| b.room / piece)).collect::<Vec<_>>();
        assert_eq!(rooms(&pool), [7, 2, 5]);
        let blocks: Vec<usize> = (0..7).map(|_| pool.take_ripe(piece, 65536, REST, ripe, make).unwrap().0.block).collect();
        assert_eq!(blocks, [1, 1, 2, 2, 2, 2, 2]);
        assert_eq!(rooms(&pool), [7, 0, 0]);
        assert_eq!(pool.take_ripe(4 * piece, 65536, REST, ripe, make).unwrap().0.block, 0);
        assert_eq!(made.get(), 3);
        let mut holes: Pool<u64> = Pool::new(0);
        let four: Vec<Piece> = (0..4).map(|_| holes.take_ripe(BLOCK / 4, 65536, 0, ripe, || Some(9)).unwrap().0).collect();
        holes.give(four[0], 0);
        holes.give(four[2], 0);
        holes.reclaim(REST, 2, true);
        assert!(holes.take_ripe(BLOCK / 2, 65536, REST, Ripe { grow: Grow::No, ..ripe }, || None).is_none());
        assert_eq!(holes.blocks[0].as_ref().unwrap().no_fit, Some((BLOCK / 2, 65536)));
        holes.give(four[1], REST);
        holes.reclaim(2 * REST, 2, true);
        assert_eq!(holes.blocks[0].as_ref().unwrap().no_fit, None);
        assert_eq!(holes.take_ripe(BLOCK / 2, 65536, 2 * REST, Ripe { grow: Grow::No, ..ripe }, || None).unwrap().0.start, 0);
        for p in kept.iter().filter(|p| p.block == 1).take(1) {
            pool.give(*p, REST);
        }
        pool.reclaim(2 * REST, 0, true);
        assert_eq!(rooms(&pool), [3, 1, 0]);
        assert_eq!(pool.take(piece, 65536, 2 * REST, make).unwrap().0.block, 0);
        assert_eq!(pool.take_ripe(piece, 65536, 2 * REST, ripe, make).unwrap().0.block, 1);
        let mut other: Pool<u64> = Pool::new(0);
        let only = other.take_ripe(piece, 65536, 0, ripe, make).unwrap().0;
        other.give(only, 0);
        other.reclaim(REST, 0, true);
        assert_eq!((other.blocks(), other.given), (0, 1));
    }

    /// A pooled texture's piece comes back when its last reference goes, not
    /// before; its staging piece begins as zeros.
    #[test]
    fn a_texture_gives_its_piece_back_when_it_goes() {
        let Some(host) = crate::host::host() else { return };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        // SAFETY: a valid description.
        let Some(t) = (unsafe { texture(&host.device, &desc, D3D12_RESOURCE_STATE_COMMON) }) else { return };
        assert_eq!(crate::host::references(&t), 1, "what the texture holds is no reference to it");
        let resting = || lock(&TEXTURES).resting.len();
        let before = resting();
        let other = t.clone();
        drop(t);
        assert_eq!(resting(), before);
        drop(other);
        assert_eq!(resting(), before + 1);
        // SAFETY: the piece's mapping, 4096 bytes of it ours.
        unsafe {
            let (piece, _, at, data) = staging(host, 4096).unwrap();
            assert!(at.is_multiple_of(512));
            std::ptr::write_bytes(data, 0xAB, 4096);
            drop(piece);
            lock(&STAGING).rested(u64::MAX);
            let (_piece, _, _, data) = staging(host, 4096).unwrap();
            assert!((0..4096).all(|i| *data.add(i) == 0));
            // SAFETY: plain query.
            assert!(host.device.GetDeviceRemovedReason().is_ok());
        }
    }

    #[test]
    fn existing_only_reuses_free_pool_hole_without_creating_blocks() {
        assert!(!is_existing_only());
        let (inside, waited) = existing_only(|| {
            assert!(is_existing_only());
            WAITED.set(true);
            42
        });
        assert_eq!((inside, waited), (42, true));
        assert!(!is_existing_only());
        assert!(!waits());

        let mut pool: Pool<u32> = Pool::new(2);
        let creates = std::cell::Cell::new(0);
        let make = || {
            creates.set(creates.get() + 1);
            Some(creates.get())
        };
        // Seed one block with half used, leaving a BLOCK/2 free hole.
        let (first, ..) = pool.take(BLOCK / 2, 65536, 0, make).unwrap();
        assert_eq!(creates.get(), 1);
        assert_eq!(first.start, 0);

        let no_grow = Ripe { grow: Grow::No, ..Ripe::ALL };
        // Fits in the existing free hole with zero new block creation.
        let (reused, ..) = pool.take_ripe(BLOCK / 4, 65536, 0, no_grow, make).unwrap();
        assert_eq!(reused.block, 0);
        assert_eq!(creates.get(), 1);
        // Oversized request for remaining free hole fails cleanly without growing.
        assert!(pool.take_ripe(BLOCK / 2, 65536, 0, no_grow, make).is_none());
        assert_eq!(creates.get(), 1);
    }

    #[test]
    fn best_fit_skips_unripe_exact_ranges_until_no_ripe_block_fits() {
        let mut pool: Pool<u32> = Pool::new(2);
        pool.add(0, 1);
        pool.add(1, 2);
        let len = 4096;
        let block = pool.blocks[1].as_mut().unwrap();
        block.free = Ranges(BTreeMap::from([(len, len)]));
        block.room = len;
        block.used_to = BLOCK - len;

        let ripe = Ripe { started: 2, finished: 1, ahead: 1, grow: Grow::Yes, best_fit: true, fullest: false };
        let (first, ..) = pool.take_ripe(len, len, 0, ripe, || None).unwrap();
        assert_eq!((first.block, first.start), (0, 0));
        let (second, ..) = pool.take_ripe(BLOCK - len, len, 0, ripe, || None).unwrap();
        assert_eq!((second.block, second.start), (0, len));
        // Now no ripe block fits, so the unripe fallback picks block 1's exact range.
        let (third, ..) = pool.take_ripe(len, len, 0, ripe, || None).unwrap();
        assert_eq!((third.block, third.start), (1, len));
        assert_eq!(pool.census().free, 0);
    }

    #[test]
    fn best_fit_breaks_equal_sizes_by_padding_before_block_order() {
        let mut pool: Pool<u32> = Pool::new(2);
        let len = 4096;
        for (memory, start) in [(0, len + 1), (1, len), (2, len)] {
            let i = pool.add(memory, 0);
            let block = pool.blocks[i].as_mut().unwrap();
            block.free = Ranges(BTreeMap::from([(start, 2 * len)]));
            block.room = 2 * len;
            block.used_to = BLOCK - 2 * len;
        }
        let ripe = Ripe { best_fit: true, ..Ripe::ALL };
        let (picked, ..) = pool.take_ripe(len, len, 0, ripe, || Some(99)).unwrap();
        assert_eq!((picked.block, picked.start), (1, len));
        assert_eq!(pool.blocks[1].as_ref().unwrap().free.0, BTreeMap::from([(2 * len, len)]));
        assert_eq!(pool.census().free, 5 * len);
    }

    #[test]
    fn best_fit_respects_grow_no_when_no_hole_fits() {
        let mut pool: Pool<u32> = Pool::new(2);
        let creates = std::cell::Cell::new(0);
        let make = || {
            creates.set(creates.get() + 1);
            Some(creates.get())
        };
        let _ = pool.take(BLOCK / 2, 4096, 0, make).unwrap();
        let _ = pool.take(BLOCK / 2 - 4096, 4096, 0, make).unwrap();
        let ripe = Ripe { grow: Grow::No, best_fit: true, ..Ripe::ALL };
        assert!(pool.take_ripe(8192, 4096, 0, ripe, make).is_none());
        assert_eq!(creates.get(), 1);
    }

    #[test]
    fn compact_choice_picks_emptiest_blocks_within_headroom_and_largest_fit() {
        let mb = 1u64 << 20;
        let f = |live: u64| {
            Some(CompactFill {
                live: live * mb,
                room: (64 - live) * mb,
                resting: 0,
                largest: 64 << 10,
                longest: 2 * mb,
                draining: false,
                may: true,
            })
        };
        let fills = vec![f(60), f(4), f(13), None, f(8), f(40), f(13), f(50), f(58), f(62), f(64)];
        assert_eq!(compact_choice(&fills, 64 * mb, 16), vec![1, 4, 2]);
        assert!(compact_choice(&fills, 256 * mb, 16).is_empty());
        assert_eq!(compact_choice(&fills, 64 * mb, 1), vec![1]);

        let mut large = fills.clone();
        large[1] = Some(CompactFill { largest: 4 * mb, ..large[1].unwrap() });
        assert_eq!(compact_choice(&large, 64 * mb, 16), vec![4, 2, 6]);
    }

    #[test]
    fn compact_headroom_and_move_budget_react_dynamically_to_vram_pressure() {
        let mb = 1u64 << 20;
        let gib = 1u64 << 30;
        assert_eq!(compact_headroom(Some([8 * gib, (8 * gib) * 86 / 100, 0, 0])), 2 * BLOCK);
        assert_eq!(compact_headroom(Some([7000 * mb, 6400 * mb, 0, 0])), BLOCK);
        assert_eq!(compact_headroom(Some([7000 * mb, 7100 * mb, 0, 0])), BLOCK);
        assert_eq!(compact_headroom(Some([16 * gib, 8 * gib, 0, 0])), 1024 * mb);
        assert_eq!(compact_headroom(None), 2 * BLOCK);

        assert_eq!(move_budget(Some([7000 * mb, 6000 * mb, 0, 0])), DRAIN_BASE_BYTES);
        assert_eq!(move_budget(Some([7000 * mb, 6400 * mb, 0, 0])), 2 * DRAIN_BASE_BYTES);
        assert_eq!(move_budget(Some([7000 * mb, 7100 * mb, 0, 0])), 2 * DRAIN_BASE_BYTES);
        assert_eq!(move_budget(Some([7000 * mb, 7400 * mb, 0, 0])), 3 * DRAIN_BASE_BYTES);
        assert_eq!(move_budget(Some([7000 * mb, 8400 * mb, 0, 0])), 4 * DRAIN_BASE_BYTES);
        assert_eq!(move_budget(None), DRAIN_BASE_BYTES);
    }

    #[test]
    fn compacted_block_takes_no_new_pieces_and_returns_immediately_when_emptied() {
        let mut pool: Pool<u64> = Pool::new(SPARE_KEPT);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let piece = BLOCK / 16;
        let pieces: Vec<Piece> = (0..64).map(|_| pool.take(piece, 65536, 0, make).unwrap().0).collect();
        pool.add(99, 0);

        let keep = |p: &Piece| match p.block {
            0 => p.start == 0,
            1 => p.start < 2 * piece,
            2 => p.start < 12 * piece,
            _ => true,
        };
        let mut live = Vec::new();
        for p in &pieces {
            if keep(p) {
                live.push(*p);
                pool.live.insert(0x1000 + live.len(), (p.block, p.len));
            } else {
                pool.give(*p, 0);
            }
        }
        pool.reclaim(REST, SPARE_KEPT, true);
        assert_eq!(pool.blocks(), 5);

        let newest = pool.blocks.iter().flatten().map(|b| b.since).max().unwrap();
        let over = Some([1000 * (1 << 20), 1200 * (1 << 20), 0, 0]);
        pool.choose_compact(newest + COMPACT_HOLD_MS - 1, over);
        assert!(pool.blocks.iter().flatten().all(|b| b.draining == 0));

        let t_compact = newest + COMPACT_HOLD_MS + DRAIN_YOUNG_MS;
        pool.choose_compact(t_compact, over);
        let draining: Vec<usize> = pool
            .blocks
            .iter()
            .enumerate()
            .filter_map(|(i, b)| b.as_ref().filter(|b| b.draining != 0).map(|_| i))
            .collect();
        assert_eq!(draining, [0, 1]);
        assert!(!pool.draining_textures().is_empty());

        for _ in 0..20 {
            let p = pool.take(piece, 65536, t_compact, make).unwrap().0;
            assert!(!draining.contains(&p.block));
            live.push(p);
        }

        let old: Vec<Piece> = live.into_iter().filter(|p| p.block < 2).collect();
        assert_eq!(old.len(), 3);
        let given_before = pool.given;
        for p in old {
            pool.give(p, t_compact);
        }
        pool.rested(t_compact + REST);
        assert!(pool.blocks[0].is_none());
        assert!(pool.blocks[1].is_none());
        assert_eq!(pool.given, given_before + 2);
    }

    #[test]
    fn draining_block_gives_up_after_timeout_and_burst_calls_off_drains() {
        let mut pool: Pool<u64> = Pool::new(SPARE_KEPT);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let piece = BLOCK / 8;
        let pieces: Vec<Piece> = (0..17).map(|_| pool.take(piece, 65536, 0, make).unwrap().0).collect();
        for p in pieces.iter().filter(|p| p.block < 2).skip(2).take(12) {
            pool.give(*p, 0);
        }
        pool.reclaim(REST, SPARE_KEPT, true);
        let t = pool.blocks.iter().flatten().map(|b| b.since).max().unwrap() + COMPACT_HOLD_MS + DRAIN_YOUNG_MS;
        let over = Some([1000 << 20, 1200 << 20, 0, 0]);
        pool.choose_compact(t, over);
        assert!(pool.blocks[2].as_ref().unwrap().draining != 0);

        assert_eq!(pool.call_off_drains(t + 10), 1);
        assert_eq!(pool.blocks[2].as_ref().unwrap().draining, 0);
        assert_eq!(pool.blocks[2].as_ref().unwrap().again_at, t + 10);

        pool.choose_compact(t + 20, over);
        assert!(pool.blocks[2].as_ref().unwrap().draining != 0);
        pool.choose_compact(t + 20 + DRAIN_GIVE_UP_MS, over);
        let b = pool.blocks[2].as_ref().unwrap();
        assert_eq!(b.draining, 0);
        assert_eq!(b.again_at, t + 20 + DRAIN_GIVE_UP_MS + DRAIN_AGAIN_MS);
    }
}
