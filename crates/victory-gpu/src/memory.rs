//! Title memory by address, for translated shaders that read and write
//! through raw 40-bit addresses (`victory_shader::emit::SLOT_MEMORY`: the
//! console's ray-tracing structure builder and the programs that walk its
//! structures; the structures themselves lie in plain title memory, in no
//! buffer object).
//!
//! A 64 KiB page in a title buffer that holds all of it is in that buffer's
//! copy ([`crate::shadow`]), which every other access uses. A page outside
//! buffers has a page of its own in an **arena**: memory of ours with a copy
//! on the card ([`crate::shadow::by_address`]). The streamed structures lie
//! anywhere between other data (6.6 GB of title memory in 4 MiB windows, run
//! light-1; 8 GB in windows of 256 KiB, light-2), so a page is what is kept.
//!
//! This module keeps what a shader needs to find the pages:
//!
//! - the **directory**: per 64 KiB page of title address space the number
//!   of the copy that holds the page (0: none) and the page's byte offset
//!   in it; one for all lists. An entry goes from empty to filled, and back
//!   to empty when its page is given back.
//!   The CPU writes it in memory of its own and shaders read a copy of that
//!   on the card, brought up to date as title memory is (over the bus, every
//!   step of every ray waited for it);
//! - per view heap a run of slots with a raw unordered access view of each
//!   numbered copy (slot 0 of the run: a null view, for pages without a
//!   copy);
//! - the **faults**: the page numbers shaders found empty, read back here
//!   once a frame, so the pages are there from the next frame on. A pointer a
//!   shader takes out of memory cannot be known before it runs. The programs
//!   that walk leave theirs in the first half of the notes, the builder in
//!   the second: what the builder found empty it may store in later.
//!
//! **A page that is not there when a shader touches it is a lost access**:
//! the read gives 0, the store is dropped, and the fault note only helps
//! the next frame. For the structure builder that is the same as a dropped
//! stage, so before one of its dispatches the host makes ready what it can
//! see the dispatch name:
//!
//! - 256 KiB from each root view outside buffers, and where title memory has a
//!   packed ("dehydrated") structure there, all of it: the title ships its
//!   structures packed, and the builder's rehydration stages unpack each in
//!   place once it is streamed in;
//! - 4 MiB from each unordered access view outside buffers (structures built);
//! - the page of each pair of root constants that is a title address and of
//!   each root constant that is one in 256-byte units;
//! - the first page of every structure a list's upload memory names
//!   (a top-level build's instances).
//!
//! **What comes back to title memory**: what the builder stores in title
//! buffers of at most [`BACK`] bytes it names (the sizes the title reads to
//! make a structure smaller). Structures and scratch memory stay on the card
//! (the first whole run of the builder wrote garbage over the title's
//! objects). So an arena's page is the only place a structure is whole, and
//! title memory must not go over it: of a page the title wrote only the
//! dwords that changed since they were last taken go up. A packed structure
//! goes up whole when the builder comes to it, whatever is known of it: the
//! same bytes streamed in again do not differ from those last taken, and the
//! card holds them unpacked (run light-3: a quarter of the structures
//! unpacked a second time, into garbage all over their neighbours).
//!
//! **Stores are bounded**: a structure the builder misreads makes it store
//! anywhere. Pages of title buffers take its stores only once one of its
//! dispatches was given that buffer as an unordered access view (its scratch
//! memory, its results); what else a store reaches is an arena's.
//!
//! A packed structure is gone when title memory has no header of it any more
//! (looked at over [`SWEEP`] frames); the pages it alone has are given back.
//!
//! **Pages from faults go round**: at most [`FAULT_MB`] of arena pages are
//! held because a shader found them empty (scaled down on <= 9 GiB GPUs).
//! A present page leaves no note, so whether such a page is still read is not
//! known; at the limit the oldest goes for the new one, and if it was still
//! read its note comes back in the next frame and it is made again from title
//! memory (one frame of zeros there; counted, see [`Memory::report`]). A page
//! a list names, or a packed structure is unpacked in, is no longer one of
//! these: it may hold what is on the card alone. A page whose title memory is
//! gone goes at once.
//!
//! shortcut: a page a list named is kept for the rest of the run.
//! shortcut: pages a list does not name are looked at again in turn, over
//! [`SWEEP`] frames.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use victory_shader::emit::{MEMORY_FAULTS, MEMORY_PAGES, MEMORY_READ_ONLY};
use windows::Win32::Graphics::Direct3D12::*;

use crate::descriptor::host::HostHeap;
use crate::host::{HostList, host};
use crate::shadow::Shadow;

/// Copies that can be numbered (the run of heap slots is one longer).
const COPIES: u32 = (1 << 12) - 1;
/// A directory page.
const PAGE: u64 = 1 << 16;
/// An arena's bytes.
const ARENA: u64 = 64 << 20;
/// Chunks of [`ARENA`] backed into a single reserved buffer (`32 * 64 MiB = 2 GiB`).
/// Keeping all arenas in one descriptor heap slot eliminates multi-iteration
/// non-uniform descriptor waterfall loops on ray-tracing node loads.
const ARENA_POOL_CHUNKS: usize = 32;
const ARENA_POOL_BYTES: u64 = ARENA * ARENA_POOL_CHUNKS as u64;

/// Whether BVH arenas are mapped as 64 MiB tiles into a shared 2 GiB reserved
/// raw-UAV buffer (`VICTORY_BVH_ONE_ARENA`, on; `0`: one buffer per arena).
fn one_arena() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_ONE_ARENA").is_none_or(|v| v != "0"))
}

/// Parses `VICTORY_MEMORY_EVICT_FRAMES` (positive frame count, `None` when off).
///
/// Ported from `ReTerryDavis/ReVIctory` PR #33 (`a11b8d3`, GPL-3.0).
fn evict_frames_from(raw: Option<&str>) -> Option<u64> {
    raw?.trim().parse::<u64>().ok().filter(|&n| n > 0)
}

/// `VICTORY_MEMORY_EVICT_FRAMES=<n>` (off without it): a page taken for a
/// view that is only read (the builder's input, a reading program's view),
/// that no packed structure has bytes in and no builder was given to write, is
/// given back when no list named it for `n` frames. What it held is the
/// title's own bytes, so it can be taken again; a shader that still finds
/// it by a pointer notes a fault, and the page is back the frame after.
fn evict_frames() -> Option<u64> {
    static FRAMES: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *FRAMES.get_or_init(|| {
        let raw = std::env::var("VICTORY_MEMORY_EVICT_FRAMES").ok();
        let n = evict_frames_from(raw.as_deref())?;
        tracing::info!(
            frames = n,
            "title memory by address: pages only read are given back when unnamed that long (VICTORY_MEMORY_EVICT_FRAMES)"
        );
        Some(n)
    })
}

/// Parses `VICTORY_MEMORY_EVICT_ABOVE_MB` (default 2048 MiB) into page count.
///
/// Ported from `ReTerryDavis/ReVIctory` PR #33 (`a11b8d3`, GPL-3.0).
fn evict_above_from(raw: Option<&str>) -> usize {
    let mb = raw.and_then(|v| v.trim().parse::<usize>().ok());
    mb.unwrap_or(2048).saturating_mul((1 << 20) / PAGE as usize)
}

/// `VICTORY_MEMORY_EVICT_ABOVE_MB` (2048): [`evict_frames`] gives pages back
/// only while more than this is held, in pages.
fn evict_above() -> usize {
    static PAGES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PAGES.get_or_init(|| {
        let raw = std::env::var("VICTORY_MEMORY_EVICT_ABOVE_MB").ok();
        evict_above_from(raw.as_deref())
    })
}
/// What is compared at a time.
const PIECE: usize = 4096;
/// Pages held, at most (3 GiB on > 9 GiB GPUs).
const MOST: usize = 3 << 14;
/// Pages of title memory with small title buffers in them, at most.
const WINDOWS: usize = 512;
/// The biggest packed structure taken for one.
const PACKED: u64 = 64 << 20;
/// For so many frames what a page holds may still be on its way.
const YOUNG: u64 = 4;
/// Free pages there are, at least, when a list is recorded on > 9 GiB GPUs.
const SPARE: usize = 1024;

/// Maximum resident address-indexed RT/BVH pages for `vram_budget`, optional
/// `VICTORY_RT_MEMORY_MB` override (clamped to `256..=3072` MiB), and optional
/// `VICTORY_MEMORY_CARD_MB` cap (when `>= 64` MiB, prevents arenas from
/// spilling into shared system memory past the card cap).
fn most_pages_for(vram_budget: Option<u64>, override_mb: Option<u64>, card_cap_mb: Option<u64>) -> usize {
    const GIB: u64 = 1 << 30;
    const PAGES_PER_MIB: u64 = (1 << 20) / PAGE;
    let mut pages = if let Some(mb) = override_mb {
        (mb.clamp(256, 3072) * PAGES_PER_MIB) as usize
    } else {
        match vram_budget {
            Some(budget) if budget <= 6 * GIB => (512 * PAGES_PER_MIB) as usize,
            Some(budget) if budget <= 9 * GIB => (1024 * PAGES_PER_MIB) as usize,
            _ => MOST,
        }
    };
    if let Some(cap_mb) = card_cap_mb
        && cap_mb >= 64
    {
        pages = pages.min((cap_mb.clamp(64, 3072) * PAGES_PER_MIB) as usize);
    }
    pages
}

/// Minimum spare address-indexed pages kept ahead when building BVHs.
fn spare_pages_for(vram_budget: Option<u64>) -> usize {
    const GIB: u64 = 1 << 30;
    match vram_budget {
        Some(budget) if budget <= 9 * GIB => 256,
        _ => SPARE,
    }
}

fn most_pages() -> usize {
    static OVERRIDE_MB: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let override_mb = *OVERRIDE_MB.get_or_init(|| {
        std::env::var("VICTORY_RT_MEMORY_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
    });
    let card_cap_mb = crate::shadow::memory_card_cap_mb();
    if override_mb.is_some() {
        return most_pages_for(None, override_mb, card_cap_mb);
    }
    static PAGES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    if let Some(&pages) = PAGES.get() {
        return pages;
    }
    let Some([budget, ..]) = host().and_then(|h| h.video_memory()) else {
        return most_pages_for(None, None, card_cap_mb);
    };
    *PAGES.get_or_init(|| most_pages_for(Some(budget), None, card_cap_mb))
}

fn spare_pages() -> usize {
    static PAGES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    if let Some(&pages) = PAGES.get() {
        return pages;
    }
    let Some([budget, ..]) = host().and_then(|h| h.video_memory()) else {
        return SPARE;
    };
    *PAGES.get_or_init(|| spare_pages_for(Some(budget)))
}
/// A packed structure not named for so many frames is another one.
const AGAIN: u64 = 8;
/// From a root view; from one that is written (a structure being built).
const VIEW: u64 = 256 << 10;
const BUILT: u64 = 4 << 20;
/// The biggest title buffer whose builder results come back.
const BACK: u64 = 256 << 10;
/// Pages taken from the faults in one frame, at most: a ray in a structure
/// that is not right goes anywhere, and 2,048 a frame took all the pages
/// there are in the first seconds (run light-4).
const FAULTS: usize = 128;
/// Arena pages held from the faults, at most, in MiB on > 9 GiB GPUs.
const FAULT_MB: usize = 512;
const FAULT_PAGES: usize = (FAULT_MB << 20) / PAGE as usize;
/// A page from a fault is not given back for so many frames after it came.
const FAULT_YOUNG: u64 = 128;
/// A page given back and wanted again within so many frames was still read
/// (a submission lands up to two frames late).
const FAULT_SOON: u64 = 4;

/// Maximum recycled fault-mapped arena pages for `vram_budget` and optional
/// `VICTORY_BVH_FAULTS_ALL` override (clamped to `MOST`).
fn fault_pages_for(vram_budget: Option<u64>, override_pages: Option<usize>) -> usize {
    const GIB: u64 = 1 << 30;
    const PAGES_PER_MIB: usize = ((1 << 20) / PAGE) as usize;
    if let Some(pages) = override_pages {
        return pages.min(MOST);
    }
    match vram_budget {
        Some(budget) if budget <= 6 * GIB => 128 * PAGES_PER_MIB,
        Some(budget) if budget <= 9 * GIB => 256 * PAGES_PER_MIB,
        _ => FAULT_PAGES,
    }
}

/// Recycled fault-page budget (`VICTORY_BVH_FAULTS_ALL=<pages>` overrides;
/// otherwise scales from 128 MiB on <= 6 GiB GPUs to 256 MiB on <= 9 GiB
/// GPUs and 512 MiB on larger GPUs).
fn fault_pages() -> usize {
    static OVERRIDE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let override_pages = *OVERRIDE.get_or_init(|| {
        std::env::var("VICTORY_BVH_FAULTS_ALL")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
    });
    if override_pages.is_some() {
        return fault_pages_for(None, override_pages);
    }
    static PAGES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    if let Some(&pages) = PAGES.get() {
        return pages;
    }
    let Some([budget, ..]) = host().and_then(|h| h.video_memory()) else {
        return FAULT_PAGES;
    };
    *PAGES.get_or_init(|| fault_pages_for(Some(budget), None))
}

/// Whether the card has room for another RT arena without pushing past the
/// safe VRAM fraction (85% on <= 9 GiB GPUs, 90% on <= 12 GiB GPUs, 97%
/// on > 12 GiB GPUs), matching `shadow::memory_card_budget` so fault paging
/// recycles arena pages rather than falling back to shared system RAM.
fn card_room_for(budget: u64, used: u64) -> bool {
    const GIB: u64 = 1 << 30;
    let pct = if budget <= 9 * GIB {
        85
    } else if budget <= 12 * GIB {
        90
    } else {
        97
    };
    used.saturating_add(ARENA) < budget / 100 * pct
}
/// Frames over which every page is looked at once.
const SWEEP: usize = 128;

/// What a draw or dispatch does with title memory by address.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Use {
    Reads,
    /// Stores by address, as the structure builder; `back`: its results in
    /// small title buffers come back.
    Builds { back: bool },
}

/// A page of title memory in an arena.
struct Held {
    /// Where in the arena's CPU memory, its descriptor slot in `views`, its
    /// byte offset inside `views[slot]`, its index in `arena_chunks` (when
    /// pooled), and the arena chunk's `Shadow`.
    at: usize,
    slot: usize,
    gpu_offset: u64,
    chunk: Option<usize>,
    shadow: Arc<Shadow>,
    /// The write-watch asking after which it was last taken (0: never).
    taken: u64,
    /// The frame it was last looked at in, and the one it came in.
    looked: u64,
    born: u64,
    /// Which of all holdings this is (a page given back may come again).
    serial: u64,
    /// Taken from a fault and named by no list since: 1 if the programs that
    /// walk found it empty, 2 if the builder did (0: not so).
    fault: u8,
    /// Packed structures that have bytes in it, and whether it is held for
    /// them alone.
    owners: u32,
    theirs: bool,
    /// The address of the builder's root view it was first taken for, when
    /// nothing packed was there yet (the title's streaming had not come): if
    /// a packed structure lands at that address the page is theirs after all.
    /// (Ported from `ReTerryDavis/ReVIctory` PR #33, `a11b8d3`, GPL-3.0.)
    view: Option<u64>,
    /// Taken for a view that is only read, and nothing since gave a builder
    /// the page to write; the frame a list last named it.
    loose: bool,
    named: u64,
}

/// A shared 2 GiB reserved raw-UAV buffer whose 64 MiB chunks are backed
/// incrementally by default heaps, all sharing one descriptor slot (`slot`).
struct ArenaPool {
    buffer: ID3D12Resource,
    slot: usize,
    next_chunk: usize,
    _heaps: Vec<ID3D12Heap>,
}

/// One 64 MiB chunk inside an [`ArenaPool`], with monotonic dirty/refreshed
/// epochs so [`Memory::bring_up`] refreshes any dirtied chunk regardless of
/// frame age while skipping `GetWriteWatch` scans on clean static chunks.
struct ArenaChunk {
    shadow: Arc<Shadow>,
    dirty_epoch: u64,
    refreshed_epoch: Arc<std::sync::atomic::AtomicU64>,
}

/// A free arena page ready to assign in [`Memory::hold`].
struct FreePage {
    slot: usize,
    gpu_offset: u64,
    chunk: Option<usize>,
    at: usize,
    shadow: Arc<Shadow>,
}

/// A packed structure the builder came to.
struct Packed {
    /// The frame it last did.
    frame: u64,
    len: u64,
    /// Its first two dwords in title memory.
    header: u64,
}

struct Memory {
    /// The CPU's entries (number, offset), and the copy shaders read.
    directory: (*mut u32, Arc<Shadow>),
    faults: (ID3D12Resource, *mut u32, u64),
    /// Descriptor slot `n` (heap slot `base + 1 + n`): `(resource, byte_len)`.
    views: Vec<(ID3D12Resource, u64)>,
    /// Per descriptor slot: `Some(shadow)` for title buffers, windows, and
    /// standalone arenas; `None` for shared [`ArenaPool`] slots whose chunks
    /// live in `arena_chunks`.
    slot_shadows: Vec<Option<Arc<Shadow>>>,
    /// Shared reserved BVH arena pools (up to 2 GiB each).
    arena_pools: Vec<ArenaPool>,
    /// Chunk shadows backed inside `arena_pools` (refreshed in [`bring_up`]).
    arena_chunks: Vec<ArenaChunk>,
    /// Monotonic dirty/refreshed epochs for `directory` so clean frames skip
    /// redundant directory `GetWriteWatch` scans without dropping delayed refreshes.
    directory_dirty_epoch: u64,
    directory_refreshed_epoch: Arc<std::sync::atomic::AtomicU64>,
    /// Monotonic counter bumped whenever `directory` or an `ArenaChunk`
    /// is dirtied.
    dirty_epoch: u64,
    /// Places of title buffers' copies among `views`.
    numbers: HashMap<usize, usize>,
    /// Arenas: chunk shadow, CPU address.
    arenas: Vec<(Arc<Shadow>, usize)>,
    /// By title page.
    pages: HashMap<u64, Held>,
    /// Their numbers and serials in the order they came, and where the sweep
    /// is.
    order: Vec<(u64, u64)>,
    sweep: usize,
    /// Windows of title memory itself ([`Memory::map`]).
    windows: usize,
    /// Packed structures the builder came to: the frame it last did.
    packed: HashMap<u64, Packed>,
    /// Their addresses in the order they came, and where the sweep is.
    packed_order: Vec<u64>,
    packed_sweep: usize,
    /// Places of pages that are free.
    free: Vec<FreePage>,
    /// Copies of title buffers the builder may store in.
    open: std::collections::HashSet<usize>,
    /// Pages taken from faults, in all.
    faulted: usize,
    /// Pages given back for being unnamed ([`evict_frames`]).
    evicted: std::collections::HashSet<u64>,
    /// Holdings so far ([`Held::serial`]).
    holdings: u64,
    /// The arena pages held from faults (the walking programs', the
    /// builder's) with their serials, in the order they came; how many of
    /// them are still so.
    fault_order: [VecDeque<(u64, u64)>; 2],
    fault_held: [usize; 2],
    /// Pages given back for others: the frame, and whether a shader was seen
    /// to want the page again within [`FAULT_SOON`] frames.
    given: HashMap<u64, (u64, bool)>,
    /// A bit per page above 4 GiB a shader found empty, in all and since the
    /// last report; how many are set.
    wanted: [Vec<u64>; 2],
    wanted_pages: [u64; 2],
    /// Whether the card has room for another arena, once asked this frame.
    room: Option<bool>,
    /// No room was found for a page from a fault this frame (not looked for
    /// again in it); the page last asked for got no place for want of room.
    full: bool,
    turned: bool,
    /// Per host view heap (by address): the first slot of its run, and how
    /// many views have their descriptor there.
    heaps: HashMap<usize, (u32, u32)>,
    /// The frame the faults were last read in.
    frame: u64,
    /// Pages asked for this frame that are not the title's memory.
    refused: std::collections::HashSet<u64>,
    /// Reusable 64 KiB scratch buffer for [`bring`] so each dirty page takes
    /// one `copy_mapped` call instead of 16 separate 4 KiB calls.
    bring_buf: Box<[u8; PAGE as usize]>,
    stats: Stats,
    #[cfg(feature = "diagnostics")]
    dump: dump::Dump,
    #[cfg(feature = "diagnostics")]
    trace: trace::Trace,
}

/// Since the last report.
#[derive(Default)]
struct Stats {
    from: Option<(std::time::Instant, u64)>,
    uses: [u64; 2],
    faults: u64,
    unknown: u64,
    back: u64,
    /// Pages looked at, bytes that changed, packed structures sent.
    looked: u64,
    changed: u64,
    packed: u64,
    packed_bytes: u64,
    gone: u64,
    /// Pages given back with gone/replaced packed structures.
    packed_given: u64,
    /// Of the pages that came for another view: for a program that only
    /// reads, for a view the builder also writes, for one it only reads; and
    /// those of the builder's that a packed structure landed on after all.
    views: [u64; 3],
    view_adopted: u64,
    /// Packed structures that gave way to another at their address.
    replaced: u64,
    /// Pages given back for being unnamed, and those of them asked for again.
    let_go: u64,
    evicted_again: u64,
    /// Pages that came for an address in constants, a written view, another
    /// view, a structure named in upload memory.
    came: [u64; 4],
    micros: u64,
    /// Of the pages shaders found empty: made; left over the frame's limit,
    /// without room, not the title's; below 4 GiB; left by the builder.
    made: u64,
    left: [u64; 3],
    low: u64,
    builders: u64,
    /// Pages from faults given back for others, of them wanted again at
    /// once; gone with the title's memory; named by a list since.
    given: u64,
    again: u64,
    dead: u64,
    adopted: u64,
}

// SAFETY: the mappings are of memory the struct owns; all access is under
// the mutex.
unsafe impl Send for Memory {}

static MEMORY: Mutex<Option<Memory>> = Mutex::new(None);

/// What a draw binds.
pub(crate) struct Ready {
    pub(crate) directory: u64,
    /// The half of the notes this draw's shader leaves its faults in.
    pub(crate) faults: u64,
    /// The view heap slot of the null view; copy `n`'s view is `n` further.
    pub(crate) base: u32,
}

impl Memory {
    fn new() -> Option<Memory> {
        let host = host()?;
        let bytes = u64::from(MEMORY_PAGES) * 8;
        // Zeroed, and watched for writes as the title's memory is.
        let entries = crate::upload::reserve(bytes as usize)?;
        let directory = crate::shadow::by_address(entries as u64, bytes)?;
        crate::host::name(&directory.buffer, || "title memory by address: directory".into());
        // Twice the notes a shader knows of: the programs that walk leave
        // theirs in the first half, the builder in the second ([`ready`]).
        let (faults, data) = host.shared_buffer(u64::from(MEMORY_FAULTS) * 8)?;
        crate::host::name(&faults, || "title memory by address: faults".into());
        // SAFETY: a fresh mapping of at least that many bytes.
        unsafe { std::ptr::write_bytes(data, 0, MEMORY_FAULTS as usize * 8) };
        // SAFETY: a live buffer.
        let gpu = unsafe { faults.GetGPUVirtualAddress() };
        tracing::info!("title memory by address: a shader reads or writes through raw addresses");
        let mut views = Vec::new();
        let mut slot_shadows = Vec::new();
        let mut arena_pools = Vec::new();
        // Reserve descriptor slot 0 (`copy == 1`, heap slot `base + 1`) up front
        // for `ArenaPool 0` so shaders' wave-uniform `copy == 1` fast path always
        // hits the 2 GiB BVH arena pool (0 bytes of VRAM until chunks are mapped).
        if one_arena()
            && let Some(buffer) = host.reserved_uav_buffer(ARENA_POOL_BYTES)
        {
            crate::host::name(&buffer, || "title memory by address: arena pool 0".into());
            views.push((buffer.clone(), ARENA_POOL_BYTES));
            slot_shadows.push(None);
            arena_pools.push(ArenaPool {
                buffer,
                slot: 0,
                next_chunk: 0,
                _heaps: Vec::new(),
            });
            tracing::info!(
                pool = 0,
                slot = 0,
                size_mb = ARENA_POOL_BYTES >> 20,
                "title memory by address: unified reserved arena pool ready (VICTORY_BVH_ONE_ARENA)"
            );
        }
        Some(Memory {
            directory: (entries as *mut u32, directory),
            faults: (faults, data.cast::<u32>(), gpu),
            views,
            slot_shadows,
            arena_pools,
            arena_chunks: Vec::new(),
            directory_dirty_epoch: 1,
            directory_refreshed_epoch: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            dirty_epoch: 1,
            numbers: HashMap::new(),
            arenas: Vec::new(),
            pages: HashMap::new(),
            order: Vec::new(),
            sweep: 0,
            windows: 0,
            packed: HashMap::new(),
            packed_order: Vec::new(),
            packed_sweep: 0,
            free: Vec::new(),
            open: Default::default(),
            faulted: 0,
            evicted: Default::default(),
            holdings: 0,
            fault_order: Default::default(),
            fault_held: [0; 2],
            given: HashMap::new(),
            wanted: [vec![0; MEMORY_PAGES as usize / 64], vec![0; MEMORY_PAGES as usize / 64]],
            wanted_pages: [0; 2],
            room: None,
            full: false,
            turned: false,
            heaps: HashMap::new(),
            frame: u64::MAX,
            refused: Default::default(),
            bring_buf: Box::new([0u8; PAGE as usize]),
            stats: Stats::default(),
            #[cfg(feature = "diagnostics")]
            dump: Default::default(),
            #[cfg(feature = "diagnostics")]
            trace: Default::default(),
        })
    }

    /// The directory's entry of `page`.
    fn entry(&self, page: u64) -> *mut u32 {
        directory_entry(self.directory.0, page)
    }

    /// The place in `copies` of the copy that holds `page`, if one does.
    fn copy_of(&self, page: u64) -> Option<usize> {
        if page >= u64::from(MEMORY_PAGES) {
            return None;
        }
        // SAFETY: an entry of the directory.
        ((unsafe { self.entry(page).read() } & !MEMORY_READ_ONLY) as usize).checked_sub(1)
    }

    /// Whether `page` can be given a place: in the directory, not turned down
    /// this frame, and the title's GPU memory. (A shader's pointer, or a
    /// constant taken for an address, may be anything.)
    fn possible(&mut self, page: u64) -> bool {
        // Not the last entry: addresses past the directory read it, and it
        // stays empty.
        if page < 0x1_0000 || page >= u64::from(MEMORY_PAGES) - 1 || self.refused.contains(&page) {
            return false;
        }
        let at = (page * PAGE) as usize;
        let ours = crate::texture::committed(at as *const u8, PAGE as usize)
            && crate::watch::writes(at, at + PAGE as usize, true).is_some();
        if !ours {
            self.refused.insert(page);
            self.stats.unknown += 1;
        }
        ours
    }

    /// Gives a copy a descriptor slot number, if one is left.
    fn number(&mut self, shadow: Arc<Shadow>) -> Option<usize> {
        let key = Arc::as_ptr(&shadow) as usize;
        if let Some(&n) = self.numbers.get(&key) {
            return Some(n);
        }
        if self.views.len() >= COPIES as usize {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(COPIES, "title memory by address: no number left for another copy; its pages read zeros"));
            return None;
        }
        // SAFETY: a live buffer.
        let flags = unsafe { shadow.buffer.GetDesc() }.Flags;
        if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
            return None;
        }
        let len = shadow.span().1;
        self.views.push((shadow.buffer.clone(), len));
        self.slot_shadows.push(Some(shadow));
        let n = self.views.len() - 1;
        self.numbers.insert(key, n);
        Some(n)
    }

    /// Gives `page` a place for a list that names it, if it has none and the
    /// memory is the title's; whether it has one then.
    fn map(&mut self, page: u64) -> bool {
        self.map_for(page, None)
    }

    /// [`Memory::map`]; `fault`: for a page a shader found empty (whether the
    /// builder did), which takes an arena's place only within
    /// [`Memory::fault_room`].
    fn map_for(&mut self, page: u64, fault: Option<bool>) -> bool {
        if self.copy_of(page).is_some() {
            if fault.is_none() {
                self.adopt(page);
            }
            return true;
        }
        if !self.possible(page) {
            return false;
        }
        let start = page * PAGE;
        if crate::shadow::in_buffer(start, PAGE).is_some() {
            let Some(shadow) = crate::shadow::find(start, PAGE) else {
                return false;
            };
            let fresh = !self.numbers.contains_key(&(Arc::as_ptr(&shadow) as usize));
            let Some(n) = self.number(shadow.clone()) else {
                return false;
            };
            // Every page the copy holds whole, not only the one asked for.
            // shortcut: a page of a title buffer inside this one that has a
            // copy of its own is given this copy too.
            if fresh {
                let (first, len) = shadow.span();
                let mut at = first.next_multiple_of(PAGE);
                let mut wrote = false;
                while at + PAGE <= first + len && at / PAGE < u64::from(MEMORY_PAGES) - 1 {
                    let entry = self.entry(at / PAGE);
                    // SAFETY: an entry of the directory.
                    if unsafe { entry.read() } == 0 {
                        close(entry, n, at - first);
                        wrote = true;
                    }
                    at += PAGE;
                }
                if wrote {
                    self.mark_directory_dirty();
                }
            }
            // SAFETY: as above.
            if unsafe { self.entry(page).read() } == 0 {
                close(self.entry(page), n, start - shadow.span().0);
                self.mark_directory_dirty();
            }
            return true;
        }
        // Small title buffers in it: what the builder stores in them comes
        // back, so title memory itself.
        if self.windows < WINDOWS && crate::shadow::small_buffer_in(start, PAGE, BACK) {
            if let Some(shadow) = crate::shadow::by_address(start, PAGE)
                && let Some(n) = self.number(shadow)
            {
                self.windows += 1;
                fill(self.entry(page), n, 0);
                self.mark_directory_dirty();
                return true;
            }
            return false;
        }
        if fault.is_some() && (self.full || !self.fault_room()) {
            (self.full, self.turned) = (true, true);
            return false;
        }
        let most = most_pages();
        if self.pages.len() >= most {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(most, "title memory by address: no more pages are taken; others read zeros"));
            return false;
        }
        if self.free.is_empty() && !self.another() {
            return false;
        }
        let Some(fp) = self.pop_free() else {
            return false;
        };
        self.hold(page, fp);
        if let Some(builds) = fault
            && let Some(held) = self.pages.get_mut(&page)
        {
            let kind = usize::from(builds);
            held.fault = kind as u8 + 1;
            self.fault_order[kind].push_back((page, held.serial));
            self.fault_held[kind] += 1;
        }
        true
    }

    /// A list names `page`, or a packed structure is unpacked in it: if it
    /// was held from a fault it is not given back any more (it may hold what
    /// is on the card alone, as any page a list names).
    fn adopt(&mut self, page: u64) {
        if self.fault_held == [0, 0] {
            return;
        }
        if let Some(held) = self.pages.get_mut(&page)
            && held.fault != 0
        {
            self.fault_held[usize::from(held.fault) - 1] -= 1;
            held.fault = 0;
            self.stats.adopted += 1;
        }
    }

    /// Whether the card has room for another arena without pushing past the
    /// safe VRAM fraction (90% on <= 9 GiB GPUs, 97% on > 9 GiB GPUs; past it
    /// the arena lies in PC memory and every step of every ray crosses the
    /// bus). Asked once a frame.
    fn card_room(&mut self) -> bool {
        *self.room.get_or_insert_with(|| {
            host()
                .and_then(|h| h.video_memory())
                .is_none_or(|[budget, used, ..]| card_room_for(budget, used))
        })
    }

    /// Room for one more page from a fault: under [`fault_pages`], while the
    /// card has room for the arena it may come to take; else the place of
    /// the oldest such page.
    fn fault_room(&mut self) -> bool {
        (self.fault_held[0] + self.fault_held[1] < fault_pages() && self.card_room()) || self.give_back()
    }

    /// Gives back the oldest page held from a fault, unless it is younger
    /// than [`FAULT_YOUNG`] frames. Whether it is still read is not known (a
    /// present page leaves no note): if it is, its note comes back with the
    /// next frame and [`Memory::take_faults`] makes it again, first.
    fn give_back(&mut self) -> bool {
        let kind = goes_first(self.fault_held, fault_pages());
        while let Some(&(page, serial)) = self.fault_order[kind].front() {
            let Some(born) = self
                .pages
                .get(&page)
                .filter(|h| h.serial == serial && h.fault != 0)
                .map(|h| h.born)
            else {
                // Named by a list since, or gone.
                self.fault_order[kind].pop_front();
                continue;
            };
            if self.frame.wrapping_sub(born) < FAULT_YOUNG {
                return false;
            }
            self.fault_order[kind].pop_front();
            self.let_go(page);
            self.given.insert(page, (self.frame, false));
            self.stats.given += 1;
            return true;
        }
        false
    }

    /// `page`, held from a fault, is given up: its place is free and shaders
    /// find it empty again.
    fn let_go(&mut self, page: u64) {
        let Some(held) = self.pages.remove(&page) else { return };
        if held.fault != 0 {
            self.fault_held[usize::from(held.fault) - 1] -= 1;
        }
        self.free.push(FreePage {
            slot: held.slot,
            gpu_offset: held.gpu_offset,
            chunk: held.chunk,
            at: held.at,
            shadow: held.shadow,
        });
        // SAFETY: an entry of the directory, under the mutex.
        unsafe { self.entry(page).write_volatile(0) };
        self.mark_directory_dirty();
    }

    /// Marks the directory as modified so [`bring_up`] schedules a refresh
    /// until an actual submission runs and advances `directory_refreshed_epoch`.
    fn mark_directory_dirty(&mut self) {
        self.directory_dirty_epoch = self.directory_dirty_epoch.wrapping_add(1);
        self.dirty_epoch = self.dirty_epoch.wrapping_add(1);
    }

    /// Marks an [`ArenaChunk`] as modified so [`bring_up`] schedules a refresh
    /// until an actual submission runs and advances `refreshed_epoch`.
    fn mark_chunk_dirty(&mut self, chunk: Option<usize>) {
        if let Some(ci) = chunk
            && let Some(c) = self.arena_chunks.get_mut(ci)
        {
            c.dirty_epoch = c.dirty_epoch.wrapping_add(1);
            self.dirty_epoch = self.dirty_epoch.wrapping_add(1);
        }
    }

    /// Pops one free arena page.
    fn pop_free(&mut self) -> Option<FreePage> {
        self.free.pop()
    }

    /// Allocates a new 64 MiB arena chunk into a shared 2 GiB reserved buffer
    /// pool when available (`VICTORY_BVH_ONE_ARENA=1`), returning `None` if
    /// VRAM budget or tiled resources refuse.
    fn another_pooled(&mut self, at: usize) -> Option<(usize, u64, Option<usize>, Arc<Shadow>)> {
        if !one_arena() {
            return None;
        }
        let pool_idx = match self.arena_pools.iter().position(|p| p.next_chunk < ARENA_POOL_CHUNKS) {
            Some(i) => i,
            None => {
                if self.views.len() >= COPIES as usize {
                    return None;
                }
                let buffer = host()?.reserved_uav_buffer(ARENA_POOL_BYTES)?;
                crate::host::name(&buffer, || format!("title memory by address: arena pool {}", self.arena_pools.len()));
                let slot = self.views.len();
                self.views.push((buffer.clone(), ARENA_POOL_BYTES));
                self.slot_shadows.push(None);
                self.arena_pools.push(ArenaPool {
                    buffer,
                    slot,
                    next_chunk: 0,
                    _heaps: Vec::new(),
                });
                tracing::info!(
                    pool = self.arena_pools.len() - 1,
                    slot,
                    size_mb = ARENA_POOL_BYTES >> 20,
                    "title memory by address: unified reserved arena pool ready (VICTORY_BVH_ONE_ARENA)"
                );
                self.arena_pools.len() - 1
            }
        };
        let (reserved, slot, chunk_offset) = {
            let p = &self.arena_pools[pool_idx];
            (p.buffer.clone(), p.slot, p.next_chunk as u64 * ARENA)
        };
        let (shadow, heap) = crate::shadow::by_address_in(at as u64, ARENA, reserved, chunk_offset)?;
        let pool = &mut self.arena_pools[pool_idx];
        pool.next_chunk += 1;
        pool._heaps.push(heap);
        let chunk_idx = self.arena_chunks.len();
        self.arena_chunks.push(ArenaChunk {
            shadow: shadow.clone(),
            dirty_epoch: 1,
            refreshed_epoch: Arc::new(std::sync::atomic::AtomicU64::new(0)),
        });
        self.dirty_epoch = self.dirty_epoch.wrapping_add(1);
        Some((slot, chunk_offset, Some(chunk_idx), shadow))
    }

    /// The age in frames of the oldest page held from a fault.
    fn oldest(&mut self) -> u64 {
        let mut age = 0;
        for kind in 0..2 {
            while let Some(&(page, serial)) = self.fault_order[kind].front() {
                match self.pages.get(&page) {
                    Some(h) if h.serial == serial && h.fault != 0 => {
                        age = age.max(self.frame.wrapping_sub(h.born));
                        break;
                    }
                    _ => {
                        self.fault_order[kind].pop_front();
                    }
                }
            }
        }
        age
    }

    /// Another arena's pages.
    ///
    /// After one that could not be made, no other is tried before
    /// the next frame. `ready` asks for one at every dispatch of the builder
    /// while the spares are low (thousands a frame); once the reservation
    /// failed every ask searched the address range again under this lock,
    /// and frames took 30 s until the title's watchdog ended the run (RTX
    /// 4090, 11-27: 19 arenas for minutes, the recording threads 70 % in
    /// the kernel under `upload::reserve`). A reservation whose copy could
    /// not be made is given back, not left behind.
    fn another(&mut self) -> bool {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        static FAILED: AtomicU64 = AtomicU64::new(u64::MAX);
        static WHY: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
        let frame = crate::frame::current();
        if FAILED.load(Relaxed) == frame {
            return false;
        }
        let arenas = self.arenas.len();
        let failed = |why: usize| {
            FAILED.store(frame, Relaxed);
            let n = WHY[why].fetch_add(1, Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::warn!(
                    arenas,
                    times = n,
                    "title memory by address: no other arena ({}); none tried again this frame",
                    ["the address range has no room for one", "its copy could not be made"][why]
                );
            }
        };
        let Some(at) = crate::upload::reserve(ARENA as usize) else {
            failed(0);
            return false;
        };
        let (slot, chunk_offset, chunk, shadow) = match self.another_pooled(at) {
            Some(pooled) => pooled,
            None => {
                let Some((slot, shadow)) =
                    crate::shadow::by_address(at as u64, ARENA).and_then(|s| self.number(s.clone()).map(|n| (n, s)))
                else {
                    failed(1);
                    // SAFETY: the reservation just made, which nothing else knows of.
                    unsafe {
                        windows_sys::Win32::System::Memory::VirtualFree(
                            at as *mut _,
                            0,
                            windows_sys::Win32::System::Memory::MEM_RELEASE,
                        )
                    };
                    return false;
                };
                (slot, 0, None, shadow)
            }
        };
        self.arenas.push((shadow.clone(), at));
        // The lowest first.
        self.free.extend((0..(ARENA / PAGE) as usize).rev().map(|i| FreePage {
            slot,
            gpu_offset: chunk_offset + i as u64 * PAGE,
            chunk,
            at: at + i * PAGE as usize,
            shadow: shadow.clone(),
        }));
        true
    }

    /// `page` is held at `fp` in an arena.
    fn hold(&mut self, page: u64, fp: FreePage) {
        self.evicted.remove(&page);
        self.holdings += 1;
        let serial = self.holdings;
        let (slot, gpu_offset) = (fp.slot, fp.gpu_offset);
        self.pages.insert(
            page,
            Held {
                at: fp.at,
                slot,
                gpu_offset,
                chunk: fp.chunk,
                shadow: fp.shadow,
                taken: 0,
                looked: u64::MAX,
                born: self.frame,
                serial,
                fault: 0,
                owners: 0,
                theirs: false,
                view: None,
                loose: false,
                named: self.frame,
            },
        );
        self.order.push((page, serial));
        fill(self.entry(page), slot, gpu_offset);
        self.mark_directory_dirty();
    }

    /// The packed structure at `address` is gone: the pages it alone had are
    /// given back.
    fn gone(&mut self, address: u64) {
        self.remove_packed(address, None);
    }

    /// The packed structure at `address` gave way to another one at the same
    /// address ([`Memory::land`]): as [`Memory::gone`], except pages up to
    /// `keep_through` stay in place for the new structure while any solo tail
    /// pages past it are given back.
    ///
    /// Given back and placed again, they would go to other places in the
    /// arenas (the free list hands them out last-in first), while the
    /// submission that lands the new structure has asked the write watch
    /// already: the card's directory would still name the old places when
    /// the builder unpacks the new structure there, and its packed bytes
    /// would go up to the new places, where nothing unpacks them again. Rays
    /// then walk packed bytes as nodes until their iteration limit: frames
    /// of seconds, for as long as such a structure stays in the scene (seen
    /// when streaming in fast, where new structures often reuse the
    /// addresses of ones streamed out).
    fn replaced(&mut self, address: u64, keep_through: u64) {
        self.remove_packed(address, Some(keep_through));
    }

    fn remove_packed(&mut self, address: u64, keep_through: Option<u64>) {
        let dir = self.directory.0;
        let mut cleared = false;
        let (removed, freed) = release_packed_pages(
            &mut self.packed,
            &mut self.pages,
            &mut self.free,
            address,
            keep_through,
            |page| {
                cleared = true;
                let entry = directory_entry(dir, page);
                // SAFETY: an entry of the directory, under the mutex.
                unsafe { entry.write_volatile(0) };
                crate::watch::wrote(entry as usize, 8);
            },
        );
        if cleared {
            self.mark_directory_dirty();
        }
        if removed {
            self.stats.gone += 1;
            self.stats.packed_given += freed;
            if keep_through.is_some() {
                self.stats.replaced += 1;
            }
        }
    }

    /// Whether the packed structure at `address` is still in title memory.
    fn there(&self, address: u64) -> bool {
        let mut header = [0u8; 8];
        crate::texture::committed(address as *const u8, 8) && {
            crate::host::copy_mapped(header.as_mut_ptr(), address as *const u8, 8, false);
            self.packed.get(&address).is_some_and(|p| p.header == u64::from_le_bytes(header))
        }
    }

    /// Looks at some of the pages and packed structures again.
    fn look_again(&mut self) {
        for _ in 0..self.order.len().div_ceil(SWEEP) {
            self.sweep = (self.sweep + 1) % self.order.len();
            let (page, serial) = self.order[self.sweep];
            let fault = self.pages.get(&page).filter(|h| h.serial == serial).map(|h| h.fault);
            // The title's memory under a page from a fault is gone: so is
            // what was read there. (A question to the system: put for a
            // page every fourth time the sweep comes to it.)
            let dead = fault.is_some_and(|f| f != 0)
                && (self.frame / SWEEP as u64 + page).is_multiple_of(4)
                && !crate::texture::committed((page * PAGE) as *const u8, PAGE as usize);
            if dead {
                self.let_go(page);
                self.stats.dead += 1;
            }
            let frame = self.frame;
            // Only while the pages held are many: a page given back that rays
            // still reach by a pointer reads zeros for a frame.
            // (Ported from `ReTerryDavis/ReVIctory` PR #33, `a11b8d3`, GPL-3.0.)
            let stale = !dead
                && self.pages.len() >= evict_above()
                && evict_frames().is_some_and(|n| {
                    self.pages.get(&page).is_some_and(|h| is_stale_loose(h, serial, frame, n))
                });
            if stale {
                self.let_go(page);
                if self.evicted.len() >= 1 << 18 {
                    self.evicted.clear();
                }
                self.evicted.insert(page);
                self.stats.let_go += 1;
            }
            if fault.is_some() && !dead && !stale {
                self.bring(page, page + 1);
            } else {
                self.order.swap_remove(self.sweep);
                if self.order.is_empty() {
                    break;
                }
            }
        }
        for _ in 0..self.packed_order.len().div_ceil(SWEEP) {
            self.packed_sweep = (self.packed_sweep + 1) % self.packed_order.len();
            let address = self.packed_order[self.packed_sweep];
            if !self.packed.contains_key(&address) {
                self.packed_order.swap_remove(self.packed_sweep);
                if self.packed_order.is_empty() {
                    break;
                }
            } else if !self.there(address) {
                self.gone(address);
            }
        }
    }

    /// A dispatch of the builder was given `address` to write: if it is in a
    /// title buffer's copy, stores by address reach that from here on.
    fn opens(&mut self, address: u64) {
        let Some(n) = self.map(address / PAGE).then(|| self.copy_of(address / PAGE)).flatten() else {
            return;
        };
        if self.pages.contains_key(&(address / PAGE)) || !self.open.insert(n) {
            return;
        }
        let Some(shadow) = self.slot_shadows.get(n).and_then(Option::as_ref) else {
            return;
        };
        // (Its pages hold what the CPU writes beside the builder's scratch.)
        shadow.keep_stores();
        let (first, len) = shadow.span();
        tracing::info!(
            start = format_args!("{first:#x}"),
            len,
            "title memory by address: the structure builder may store in a title buffer"
        );
        let mut wrote = false;
        for page in first.div_ceil(PAGE)..(first + len) / PAGE {
            if self.copy_of(page) == Some(n) {
                fill(self.entry(page), n, page * PAGE - first);
                wrote = true;
            }
        }
        if wrote {
            self.mark_directory_dirty();
        }
    }

    /// [`Memory::map`] of the pages of `[address, address + len)`, up to the
    /// first that is not the title's, and what the title wrote there since
    /// they were taken goes into the arenas.
    fn ready(&mut self, address: u64, len: u64) {
        let first = address / PAGE;
        let mut end = first;
        while end * PAGE < address + len && self.map(end) {
            end += 1;
        }
        let frame = self.frame;
        for page in first..end {
            if let Some(held) = self.pages.get_mut(&page) {
                held.named = frame;
            }
        }
        self.bring(first, end);
    }

    /// Takes the pages `[first, end)` that are in arenas from title memory
    /// where it wrote them.
    fn bring(&mut self, first: u64, end: u64) {
        // Once a frame: the builder names the same pages list after list.
        let frame = self.frame;
        if !(first..end).any(|page| self.pages.get(&page).is_some_and(|h| h.looked != frame)) {
            return;
        }
        let started = std::time::Instant::now();
        let answer = crate::watch::writes((first * PAGE) as usize, (end * PAGE) as usize, true);
        for page in first..end {
            let Some(held) = self.pages.get_mut(&page) else {
                continue;
            };
            if held.looked == frame {
                continue;
            }
            held.looked = frame;
            self.stats.looked += 1;
            let wrote = answer
                .as_ref()
                .map(|(_, w)| w.binary_search_by_key(&(page as usize), |w| w.0).map_or(0, |i| w[i].1));
            let now = answer.as_ref().map_or(1, |a| a.0);
            let stale = held.taken == 0 || wrote.is_none_or(|w| w > held.taken);
            if !stale {
                continue;
            }
            let never = std::mem::replace(&mut held.taken, now.max(1)) == 0;
            let held_at = held.at;
            let chunk = held.chunk;
            let shadow = held.shadow.clone();
            let base = held_at - shadow.span().0 as usize;
            // Read the whole 64 KiB page in one `copy_mapped` call instead of
            // 16 separate 4 KiB calls (16x fewer soft-page / SEH lookups).
            crate::host::copy_mapped(self.bring_buf.as_mut_ptr(), (page * PAGE) as *const u8, PAGE as usize, false);
            let mut page_changed = 0u64;
            for piece in (0..PAGE as usize).step_by(PIECE) {
                let title: &[u8; PIECE] = self.bring_buf[piece..piece + PIECE].try_into().unwrap();
                // SAFETY: a page of an arena of ours, under the mutex.
                let ours = unsafe { std::slice::from_raw_parts_mut((held_at + piece) as *mut u8, PIECE) };
                page_changed += merge(title, ours, never) as u64;
            }
            self.stats.changed += page_changed * 4;
            if never {
                shadow.resend(base, base + PAGE as usize);
            }
            if never || page_changed > 0 {
                self.mark_chunk_dirty(chunk);
            }
        }
        self.stats.micros += started.elapsed().as_micros() as u64;
    }

    /// The bytes of a packed structure title memory has at `address` by now,
    /// and its first two dwords.
    fn packed_at(&self, address: u64) -> Option<(u64, u64)> {
        if address & 0xFF != 0 {
            return None;
        }
        let mut header = [0u8; 8];
        crate::host::copy_mapped(header.as_mut_ptr(), address as *const u8, 8, false);
        let header = u64::from_le_bytes(header);
        Some((packed_len(header)?, header))
    }

    /// Runs [`Self::land`] at submission time and triggers `shadow.refresh` on
    /// `directory` and every BVH arena chunk touched or allocated during landing.
    fn land_and_refresh(&mut self, address: u64) {
        let dir_before = self.directory_dirty_epoch;
        let chunk_epochs_before: Vec<u64> = self.arena_chunks.iter().map(|c| c.dirty_epoch).collect();
        self.land(address);
        if self.directory_dirty_epoch != dir_before
            || self
                .directory_refreshed_epoch
                .load(std::sync::atomic::Ordering::Acquire)
                != self.directory_dirty_epoch
        {
            submit_refresh_epoch(
                &self.directory.1,
                self.directory_dirty_epoch,
                &self.directory_refreshed_epoch,
            );
        }
        for (i, chunk) in self.arena_chunks.iter().enumerate() {
            let changed = chunk_epochs_before.get(i).is_none_or(|&prev| prev != chunk.dirty_epoch);
            if changed
                || chunk
                    .refreshed_epoch
                    .load(std::sync::atomic::Ordering::Acquire)
                    != chunk.dirty_epoch
            {
                submit_refresh_epoch(&chunk.shadow, chunk.dirty_epoch, &chunk.refreshed_epoch);
            }
        }
    }

    /// At the submission of a list whose builder dispatch was given `address`
    /// outside buffers, in the order of its copies: what title memory has
    /// there now goes up. When the dispatch is recorded it may not be there
    /// yet: the title's queue waits for its streaming. (Nothing is asked of
    /// the write watch here: the submission's asking stands.)
    fn land(&mut self, address: u64) {
        let page = address / PAGE;
        if !crate::texture::committed((page * PAGE) as *const u8, PAGE as usize) {
            return;
        }
        let Some((len, header)) = self.packed_at(address) else {
            // Anything else: what came since its page was first taken.
            for page in page..=(address + VIEW - 1) / PAGE {
                if self.pages.get(&page).is_some_and(|h| h.born + YOUNG >= self.frame) {
                    self.take(page, 0, PAGE as usize, false);
                }
            }
            return;
        };
        let last = (address + len - 1) / PAGE;
        if let Some(known) = self.packed.get_mut(&address) {
            let soon = known.frame + AGAIN >= self.frame;
            known.frame = self.frame;
            if known.header == header && soon {
                return;
            }
            if known.header != header {
                self.replaced(address, last);
            }
        }
        if !self.packed.contains_key(&address) {
            self.packed.insert(address, Packed { frame: self.frame, len, header });
            self.packed_order.push(address);
            for page in page..=last {
                let new = self.copy_of(page).is_none();
                if new && !self.place(page) {
                    continue;
                }
                if let Some(held) = self.pages.get_mut(&page) {
                    held.owners += 1;
                    held.loose = false;
                    // (A page taken for this address's view while the
                    // structure was still on its way is held for nothing else.
                    // Ported from `ReTerryDavis/ReVIctory` PR #33, `a11b8d3`, GPL-3.0.)
                    if !new && !held.theirs && held.view == Some(address) {
                        self.stats.view_adopted += 1;
                    }
                    held.theirs |= new || held.view == Some(address);
                }
                // (Unpacked in place, on the card alone.)
                self.adopt(page);
            }
            self.stats.view_adopted += adopt_view_tail_pages(&mut self.pages, address, last);
            self.stats.packed_bytes += len;
        }
        for page in page..=last {
            let from = address.max(page * PAGE) - page * PAGE;
            let to = (address + len).min((page + 1) * PAGE) - page * PAGE;
            self.take(page, from as usize, to as usize, true);
        }
        self.stats.packed += 1;
    }

    /// A place in an arena for a page of committed title memory, at a
    /// submission: only one there is already (the list brings up the arenas
    /// it knew when it was recorded).
    fn place(&mut self, page: u64) -> bool {
        if page < 0x1_0000
            || page >= u64::from(MEMORY_PAGES) - 1
            || !crate::texture::committed((page * PAGE) as *const u8, PAGE as usize)
            || crate::shadow::in_buffer(page * PAGE, PAGE).is_some()
        {
            return false;
        }
        let Some(fp) = self.pop_free() else {
            return false;
        };
        self.hold(page, fp);
        crate::watch::wrote(self.entry(page) as usize, 8);
        self.take(page, 0, PAGE as usize, true);
        true
    }

    /// Bytes `from..to` of `page` from title memory into its arena's page, at
    /// a submission; `whole`: sent whether they differ from those last taken
    /// or not.
    fn take(&mut self, page: u64, from: usize, to: usize, whole: bool) {
        let Some(held) = self.pages.get(&page) else { return };
        let shadow = held.shadow.clone();
        let held_at = held.at;
        let chunk = held.chunk;
        let base = held_at - shadow.span().0 as usize;
        let mut title = [0u8; PIECE];
        let mut at = from;
        let mut wrote = whole;
        while at < to {
            let n = (PIECE - at % PIECE).min(to - at);
            crate::host::copy_mapped(title.as_mut_ptr(), (page as usize * PAGE as usize + at) as *const u8, n, false);
            // SAFETY: a page of an arena of ours, under the mutex.
            let ours = unsafe { std::slice::from_raw_parts_mut((held_at + at) as *mut u8, n) };
            if *ours != title[..n] {
                ours.copy_from_slice(&title[..n]);
                crate::watch::wrote(held_at + at, n);
                wrote = true;
            }
            at += n;
        }
        if whole {
            shadow.resend(base + from, base + to);
        }
        if wrote {
            self.mark_chunk_dirty(chunk);
        }
    }

    /// The pages shaders found empty since the last frame: those that are
    /// the title's get a place, at most [`FAULTS`] a frame, and at most
    /// [`fault_pages`] arena pages are held so.
    fn take_faults(&mut self) {
        let mut raw = Vec::new();
        // (Dword 0 of each half is a sink.)
        for i in (1..2 * MEMORY_FAULTS as usize).filter(|&i| i != MEMORY_FAULTS as usize) {
            // SAFETY: inside the faults' mapping; the GPU may be writing,
            // a number missed now is written again next frame.
            let at = unsafe { self.faults.1.add(i) };
            // SAFETY: as above.
            let page = unsafe { at.read_volatile() };
            if page != 0 {
                raw.push((u64::from(page), i > MEMORY_FAULTS as usize));
                // SAFETY: as above.
                unsafe { at.write_volatile(0) };
            }
        }
        if raw.is_empty() {
            return;
        }
        let mut pages = noted(raw);
        let builders = pages.iter().filter(|p| p.1).count();
        // Below 4 GiB there is no title memory a shader reads by address: a
        // pointer made of zeros, or of something that is no pointer.
        let low = pages.partition_point(|p| p.0 < 0x1_0000);
        let frame = self.frame;
        let mut again = 0;
        for &(page, _) in &pages[low..] {
            for i in 0..2 {
                self.wanted_pages[i] += u64::from(mark(&mut self.wanted[i], page));
            }
            if let Some(given) = self.given.get_mut(&page)
                && !given.1
                && frame.wrapping_sub(given.0) <= FAULT_SOON
            {
                given.1 = true;
                again += 1;
            }
        }
        // Each is an access that read 0 or was dropped.
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let said = SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let say = said < 40 || said.is_multiple_of(100);
        // (Of those above 4 GiB: the others are counted, and tell nothing.)
        let some: Vec<String> = pages[low..]
            .iter()
            .step_by(pages[low..].len().div_ceil(12).max(1))
            .filter(|_| say)
            .map(|&(p, _)| format!("{:#x}", p * PAGE))
            .collect();
        // Those given back and wanted again first: they are read.
        if !self.given.is_empty() || !self.evicted.is_empty() {
            let given = &self.given;
            let evicted = &self.evicted;
            pages.sort_by_cached_key(|p| !(given.contains_key(&p.0) || evicted.contains(&p.0)));
        }
        let (mut made, gave) = (0, self.stats.given);
        // Why the others got none: the frame's limit; no room (the limit of
        // pages from faults with its oldest too young to go, or the card's
        // memory: only arena pages, a title buffer's copy takes none); not
        // the title's memory; no place (a copy that cannot be numbered, no
        // arena).
        let mut left = [0u32; 4];
        for &(page, builds) in &pages {
            if self.copy_of(page).is_some() {
                continue;
            }
            let ours = self.evicted.contains(&page);
            if page < 0x1_0000 || page >= u64::from(MEMORY_PAGES) - 1 || self.refused.contains(&page) {
                left[2] += 1;
            } else if made >= FAULTS {
                left[0] += 1;
            } else if ours && self.map_for(page, None) {
                // One of ours given back for being unnamed is taken again
                // whatever the fault allowance (`ReTerryDavis/ReVIctory` PR #33, GPL-3.0).
                made += 1;
                self.evicted.remove(&page);
                self.stats.evicted_again += 1;
                if let Some(held) = self.pages.get_mut(&page) {
                    held.loose = true;
                    held.named = frame;
                }
                self.bring(page, page + 1);
            } else if !ours && self.map_for(page, Some(builds)) {
                made += 1;
                self.faulted += 1;
                self.given.remove(&page);
                self.bring(page, page + 1);
            } else if self.refused.contains(&page) {
                left[2] += 1;
            } else if std::mem::take(&mut self.turned) {
                left[1] += 1;
            } else {
                left[3] += 1;
            }
        }
        let s = &mut self.stats;
        s.faults += pages.len() as u64;
        s.made += made as u64;
        for (sum, n) in s.left.iter_mut().zip(left) {
            *sum += u64::from(n);
        }
        s.low += low as u64;
        s.builders += builders as u64;
        s.again += again;
        if say {
            let (given_back, oldest) = (self.stats.given - gave, self.oldest());
            tracing::warn!(
                frame = self.frame,
                pages = pages.len(),
                made,
                held = self.pages.len(),
                over_the_frame = left[0],
                no_room = left[1],
                not_the_titles = left[2],
                no_place = left[3],
                below_4_gib = low,
                by_the_builder = builders,
                from_faults = self.fault_held[0] + self.fault_held[1],
                given_back,
                wanted_again = again,
                oldest,
                ?some,
                "title memory by address: shaders touched pages that had no copy (those accesses read 0 or were dropped); those that are the title's are there now"
            );
        }
    }

    /// The structures named in a list's upload memory around `address`
    /// (instances of a top-level build: a structure's address is their last
    /// 8 bytes): the first page of each.
    fn named_in_upload(&mut self, address: u64) {
        let Some((from, len)) = crate::upload::block(address as usize) else {
            return;
        };
        // SAFETY: the block is handed out and stays mapped; the title wrote
        // it before it recorded the dispatch.
        let words = unsafe { std::slice::from_raw_parts(from as *const u64, len / 8) };
        let frame = self.frame;
        let mut to_check: Vec<u64> = Vec::new();
        for &word in words {
            if word & 0xFF == 0 && (1 << 32..1 << 37).contains(&word) {
                let page = word / PAGE;
                // Skip already-mapped pages already looked at this frame without allocating a HashSet.
                if self.copy_of(page).is_none() || self.pages.get(&page).is_some_and(|h| h.looked != frame) {
                    to_check.push(page);
                }
            }
        }
        if to_check.is_empty() {
            return;
        }
        to_check.sort_unstable();
        to_check.dedup();
        for page in to_check {
            if self.map(page) {
                let frame = self.frame;
                if let Some(held) = self.pages.get_mut(&page) {
                    held.named = frame;
                }
                self.bring(page, page + 1);
            }
        }
    }

    /// A small title buffer whose results come back, if its pages are
    /// windows of title memory itself (or a copy of the buffer's own).
    fn small(&mut self, list: &HostList, start: u64, len: u64) {
        let mut at = start;
        while at < start + len {
            let page = at / PAGE;
            let n = ((page + 1) * PAGE).min(start + len) - at;
            self.map(page);
            if let Some(k) = self.copy_of(page)
                && !self.pages.contains_key(&page)
                && let Some(shadow) = self.slot_shadows.get(k).and_then(Option::as_ref)
            {
                shadow.refresh(list, at, n);
                shadow.gpu_writes(list, at, n);
                self.stats.back += 1;
            }
            at += n;
        }
    }

    /// Every copy is brought up to date when `list` is submitted, after what
    /// it deferred so far (once until a copy of the title's intervenes).
    ///
    /// Clean static BVH arena chunks (and clean `directory`, where
    /// `dirty_epoch == refreshed_epoch`) skip `shadow.refresh()` so command
    /// submissions avoid redundant `GetWriteWatch` scans without frame-age cutoffs.
    fn bring_up(&self, list: &HostList) {
        refresh_if_dirty(
            list,
            &self.directory.1,
            self.directory_dirty_epoch,
            &self.directory_refreshed_epoch,
        );
        for shadow in self.slot_shadows.iter().flatten() {
            let (start, len) = shadow.span();
            shadow.refresh(list, start, len);
        }
        for chunk in &self.arena_chunks {
            refresh_if_dirty(list, &chunk.shadow, chunk.dirty_epoch, &chunk.refreshed_epoch);
        }
    }

    /// Every ten seconds or so, what was used.
    fn report(&mut self) {
        let now = std::time::Instant::now();
        let (since, frame) = *self.stats.from.get_or_insert((now, self.frame));
        if now.duration_since(since).as_secs_f64() < 10.0 {
            return;
        }
        let frames = self.frame.wrapping_sub(frame).max(1) as f64;
        let oldest = self.oldest();
        let wanted = self.wanted_pages;
        self.wanted[1].fill(0);
        self.wanted_pages[1] = 0;
        // (What is not asked about any more.)
        let now_frame = self.frame;
        self.given.retain(|_, given| now_frame.wrapping_sub(given.0) < 2 * FAULT_YOUNG);
        for kind in 0..2 {
            if self.fault_order[kind].len() > 2 * self.fault_held[kind] + 4096 {
                let pages = &self.pages;
                self.fault_order[kind].retain(|&(p, serial)| pages.get(&p).is_some_and(|h| h.serial == serial && h.fault != 0));
            }
        }
        let s = std::mem::take(&mut self.stats);
        tracing::info!(
            "title memory by address: {} pages ({} MB) in {} arenas ({} pools), {} view slots in all; per frame {:.0} dispatches that read, {:.0} that build, \
             {:.1} pages that had no copy, {:.1} pages turned down, {:.1} results brought back; {:.0} pages looked at, {:.1} KB changed, \
             {:.1} packed structures ({} there), {:.2} ms; {} windows; since the last line {} KB of packed structures came and {} of them went ({} of them for another at their address, {} pages given back, {} free), \
             and pages for constants {}, views written {}, others {} (for programs that read {}, for views the builder writes {}, for views it reads {}; {} of the builder's taken over by a packed structure), upload memory {}, faults in all {}; {} pages only read let go for being unnamed and {} of those asked for again; \
             from faults {} pages held ({} MB of at most {}: the walking programs' {}, the builder's {}), the oldest {} frames old; \
             since the last line {} made, {} given back for others ({} of them wanted again within {} frames), \
             {} gone with the title's memory, {} named by a list since; per frame {:.1} not the title's ({:.1} of them below 4 GiB), \
             {:.1} over the frame's limit, {:.1} without room, {:.1} left by the builder; \
             pages wanted above 4 GiB: {} since the last line, {} in all",
            self.pages.len(),
            (self.pages.len() as u64 * PAGE) >> 20,
            self.arenas.len(),
            self.arena_pools.len(),
            self.views.len(),
            s.uses[0] as f64 / frames,
            s.uses[1] as f64 / frames,
            s.faults as f64 / frames,
            s.unknown as f64 / frames,
            s.back as f64 / frames,
            s.looked as f64 / frames,
            s.changed as f64 / 1024.0 / frames,
            s.packed as f64 / frames,
            self.packed.len(),
            s.micros as f64 / 1000.0 / frames,
            self.windows,
            s.packed_bytes >> 10,
            s.gone,
            s.replaced,
            s.packed_given,
            self.free.len(),
            s.came[0],
            s.came[1],
            s.came[2],
            s.views[0],
            s.views[1],
            s.views[2],
            s.view_adopted,
            s.came[3],
            self.faulted,
            s.let_go,
            s.evicted_again,
            self.fault_held[0] + self.fault_held[1],
            ((self.fault_held[0] + self.fault_held[1]) as u64 * PAGE) >> 20,
            (fault_pages() as u64 * PAGE) >> 20,
            self.fault_held[0],
            self.fault_held[1],
            oldest,
            s.made,
            s.given,
            s.again,
            FAULT_SOON,
            s.dead,
            s.adopted,
            s.left[2] as f64 / frames,
            s.low as f64 / frames,
            s.left[0] as f64 / frames,
            s.left[1] as f64 / frames,
            s.builders as f64 / frames,
            wanted[1],
            wanted[0]
        );
        self.stats.from = Some((now, self.frame));
    }
}

/// A list with this key ([`HostList::used`]) asks the builder for sizes.
const SIZES: usize = usize::MAX - (9 << 33);

/// How dynamic BVH compacted-size queries (`asks_size`) synchronize with the CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SizesSync {
    /// No size-query synchronization (`VICTORY_BVH_SIZES_SYNC=0` without `WAIT=1`).
    Off,
    /// Non-stalling frame-boundary sync (`VICTORY_BVH_SIZES_SYNC=1`, default):
    /// records the query's flight number and settles up to that flight at
    /// `Present` without mid-frame pipeline drains.
    Deferred,
    /// Legacy opt-in eager wait (`VICTORY_BVH_SIZES_WAIT=1`), upgraded to wait
    /// only for the query flight rather than draining later flights.
    Eager,
}

fn sizes_sync_mode(wait_env: Option<&str>, sync_env: Option<&str>) -> SizesSync {
    if wait_env == Some("1") {
        SizesSync::Eager
    } else if sync_env == Some("0") {
        SizesSync::Off
    } else {
        SizesSync::Deferred
    }
}

fn sizes_sync() -> SizesSync {
    static MODE: std::sync::OnceLock<SizesSync> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let wait_env = std::env::var("VICTORY_BVH_SIZES_WAIT").ok();
        let sync_env = std::env::var("VICTORY_BVH_SIZES_SYNC").ok();
        sizes_sync_mode(wait_env.as_deref(), sync_env.as_deref())
    })
}

/// Whether dynamic BVH compacted-size sync is active (only triggers on
/// `Use::Builds` dispatches matching `asks_size`; zero cost when off).
pub(crate) fn sizes_sync_on() -> bool {
    sizes_sync() != SizesSync::Off
}

/// Whether legacy eager submission-site wait (`VICTORY_BVH_SIZES_WAIT=1`) is requested.
pub(crate) fn sizes_wait_eager() -> bool {
    sizes_sync() == SizesSync::Eager
}

/// Whether `list` recorded an `asks_size` query under active sync.
pub(crate) fn list_has_sizes(list: &HostList) -> bool {
    sizes_sync_on() && list.used(SIZES)
}

/// Matches the BVH builder size-query dispatch signature (`threads == [1, 1, 1]`
/// and `[lo, hi in 1..0x20, mode in 1..=3, ...]`).
fn asks_size_shape(constants: &[u32], threads: Option<[u32; 3]>) -> bool {
    threads == Some([1, 1, 1]) && matches!(*constants, [_, hi, 1..=3, ..] if (1..0x20).contains(&hi))
}

/// Whether a dispatch of the builder is its program of a structure's size:
/// one thread, the structure's address and what to store (1: the compacted
/// size) as constants, and a small title buffer to store into.
fn asks_size(written: &[u64], constants: &[u32], threads: Option<[u32; 3]>) -> bool {
    asks_size_shape(constants, threads)
        && written
            .iter()
            .any(|&at| crate::shadow::in_buffer(at, 1).is_some_and(|b| b.1 <= BACK))
}

/// Whether one of `lists` asks for sizes.
pub(crate) fn asked_sizes<'a>(lists: impl Iterator<Item = &'a HostList>) -> bool {
    let mut lists = lists;
    let asked = sizes_sync_on() && lists.any(|l| l.used(SIZES));
    if asked && sizes_wait_eager() {
        static TIMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = TIMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n.is_power_of_two() || n.is_multiple_of(100) {
            tracing::info!(n, frame = crate::frame::current(), "submissions that ask for structures' sizes, waited for");
        }
    }
    asked
}

/// The notes of a frame (the page, whether the builder left it) in page
/// order, a page both left once, as the builder's.
fn noted(mut raw: Vec<(u64, bool)>) -> Vec<(u64, bool)> {
    raw.sort_unstable();
    raw.dedup_by(|later, first| {
        let same = first.0 == later.0;
        first.1 |= same && later.1;
        same
    });
    raw
}

/// Whose page from a fault is given back first, of `held` (the walking
/// programs', the builder's): the walking programs', which read the title's
/// own bytes and get them again whole. What the builder found empty it may
/// have stored in since, and that is on the card alone: its pages go only
/// once they are more than half of `limit`, or all there are.
fn goes_first(held: [usize; 2], limit: usize) -> usize {
    usize::from(held[0] == 0 || held[1] > limit / 2)
}

/// Sets `page`'s bit; whether it was not set.
fn mark(bits: &mut [u64], page: u64) -> bool {
    let Some(word) = bits.get_mut((page / 64) as usize) else {
        return false;
    };
    let bit = 1 << (page % 64);
    let new = *word & bit == 0;
    *word |= bit;
    new
}

/// [`fill`] of a page stores by address do not reach.
fn close(entry: *mut u32, n: usize, offset: u64) {
    fill(entry, n | MEMORY_READ_ONLY as usize, offset);
}

/// The offset first: a shader that sees the number sees it too.
fn fill(entry: *mut u32, n: usize, offset: u64) {
    // SAFETY: an entry of the directory, under the mutex.
    unsafe {
        entry.add(1).write_volatile(offset as u32);
        entry.write_volatile(n as u32 + 1);
    }
}

/// The bytes of a packed structure whose first two dwords these are: the
/// version (6) with the marks of a bottom level and of one that is packed,
/// and its size unpacked in 64-byte nodes.
fn packed_len(header: u64) -> Option<u64> {
    let (version, nodes) = (header as u32, header >> 32);
    let marks = version >> 16;
    // The header counts its nodes of 64 bytes without the last one: the
    // builder's own program of a structure's size stores one more.
    let len = (nodes + 1) * 64;
    (version & 0xFFFF == 6 && marks & 0x8100 == 0x8100 && nodes > 0 && len <= PACKED).then_some(len)
}

/// Puts what `title` holds into `ours` (what was last taken): the dwords that
/// differ. How many.
fn merge(title: &[u8; PIECE], ours: &mut [u8], never: bool) -> usize {
    if never {
        ours.copy_from_slice(title);
        return PIECE / 4;
    }
    if ours == title {
        return 0;
    }
    let mut changed = 0;
    for (t, o) in title.chunks_exact(4).zip(ours.chunks_exact_mut(4)) {
        if t != o {
            o.copy_from_slice(t);
            changed += 1;
        }
    }
    changed
}

/// Before a draw whose shader reads title memory by address: what its
/// root arguments name is made ready (`addresses`: its root views, of them
/// `written` those it writes; `constants`: its root constants, see the
/// module), every numbered copy
/// has its view in `heap`'s run and is brought up to date when `list` is
/// submitted. None if the host cannot hold it; the draw is then dropped.
pub(crate) fn ready(
    list: &HostList,
    heap: &HostHeap,
    addresses: &[u64],
    written: &[u64],
    constants: &[u32],
    use_: Use,
    threads: Option<[u32; 3]>,
) -> Option<Ready> {
    let mut guard = MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        *guard = Memory::new();
    }
    let m = guard.as_mut()?;
    let frame = crate::frame::current();
    if m.frame != frame {
        m.frame = frame;
        m.refused.clear();
        (m.room, m.full) = (None, false);
        m.take_faults();
        m.look_again();
        m.report();
        #[cfg(feature = "diagnostics")]
        m.trace.look(frame);
    }
    #[cfg(feature = "diagnostics")]
    if use_ != Use::Reads {
        m.trace.dispatch(frame, list, addresses, written, constants, threads);
    }
    let builds = use_ != Use::Reads;
    if builds && sizes_sync_on() && asks_size(written, constants, threads) {
        list.first_use(SIZES);
        for &at in written {
            if crate::shadow::in_buffer(at, 1).is_some_and(|b| b.1 <= BACK) {
                crate::shadow::wake_quiet(at);
            }
        }
    }
    while builds && m.free.len() < spare_pages() && m.pages.len() + m.free.len() < most_pages() && m.another() {}
    m.stats.uses[usize::from(builds)] += 1;
    // Once per list and page named: the builder dispatches hundreds of times
    // a frame with the same arguments.
    const READ: usize = usize::MAX - 0x6d;
    let named = |kind: usize, at: u64| list.first_use(usize::MAX - (kind << 26) - (at / PAGE) as usize);
    // A title address in two constants (low dword, then bits 32 to 39), or
    // in one in 256-byte units (the builder's alone). A constant that only
    // looks like one names memory nothing reads; one that is not the title's
    // memory is refused.
    let held = |m: &Memory| m.pages.len() as u64;
    let before = held(m);
    for (i, &c) in constants.iter().enumerate() {
        if let Some(&high) = constants.get(i + 1)
            && (1..=0x1F).contains(&high)
            && c >= 0x1_0000
        {
            let at = u64::from(c) | u64::from(high) << 32;
            if named(1, at) {
                m.ready(at, 1);
            }
        }
        if builds && (0x0100_0000..0x2000_0000).contains(&c) {
            let at = u64::from(c) << 8;
            if named(1, at) {
                m.ready(at, 1);
            }
        }
    }
    let mut came = [held(m) - before, 0, 0, 0];
    for &at in addresses.iter().filter(|&&a| a >= 1 << 32) {
        let mut in_buf: Option<Option<(u64, u64)>> = None;
        let mut lookup_buf = || *in_buf.get_or_insert_with(|| crate::shadow::in_buffer(at, 1));
        // (Several structures to a page.)
        let mut packed = false;
        if builds
            && list.first_use(usize::MAX - (3 << 33) - (at >> 8) as usize)
            && lookup_buf().is_none()
            && m.possible(at / PAGE)
        {
            // What it needs, as far as it is known now; the rest when the
            // list is submitted ([`Memory::land`]).
            if let Some((len, _)) = m.packed_at(at) {
                packed = true;
                for page in at / PAGE..=(at + len - 1) / PAGE {
                    let new = m.copy_of(page).is_none();
                    if m.map(page)
                        && let Some(held) = m.pages.get_mut(&page)
                    {
                        if new {
                            held.theirs = true;
                        }
                        held.loose = false;
                    }
                }
                m.bring(at / PAGE, (at + len - 1) / PAGE + 1);
            }
            list.defer_host(move || {
                if let Some(m) = MEMORY.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                    m.land_and_refresh(at);
                }
            });
            m.bring_up(list);
        }
        if builds && written.contains(&at) && list.first_use(usize::MAX - (4 << 33) - (at >> 2 & 0x7FFF_FFFF) as usize) {
            if let Some((start, len)) = lookup_buf()
                && len <= BACK
                && use_ == (Use::Builds { back: true })
                && list.first_use(usize::MAX - (5 << 33) - (start >> 2 & 0x7FFF_FFFF) as usize)
            {
                m.small(list, start, len);
            }
            m.opens(at);
            if !packed && lookup_buf().is_none() {
                #[cfg(feature = "diagnostics")]
                {
                    let built = m.dump.built.entry(at).or_insert((frame, frame, 0));
                    (built.1, built.2) = (frame, built.2 + 1);
                }
                let before = held(m);
                m.ready(at, BUILT);
                disown_builder_written_pages(&mut m.pages, at, BUILT);
                came[1] += held(m).saturating_sub(before);
            }
        }
        if packed || !named(2, at) {
            continue;
        }
        let before = held(m);
        match lookup_buf() {
            Some(_) => {
                m.ready(at, 1);
                m.named_in_upload(at);
                came[3] += held(m).saturating_sub(before);
            }
            None => {
                // Pages the builder's view takes now may turn out to be a
                // packed structure's when the list is submitted
                // ([`Memory::land`]): they are marked, to be given back with it.
                // (Ported from `ReTerryDavis/ReVIctory` PR #33, `a11b8d3`, GPL-3.0.)
                let pages = at / PAGE..=(at + VIEW - 1) / PAGE;
                let fresh: [bool; 8] =
                    std::array::from_fn(|i| (i as u64) < VIEW / PAGE + 1 && m.copy_of(at / PAGE + i as u64).is_none());
                let read_only = !(builds && written.contains(&at));
                m.ready(at, if builds { VIEW } else { PAGE });
                for (i, page) in pages.enumerate() {
                    if fresh[i]
                        && let Some(held) = m.pages.get_mut(&page)
                    {
                        if builds {
                            held.view = Some(at);
                        }
                        held.loose = read_only;
                    }
                }
                let n = held(m).saturating_sub(before);
                came[2] += n;
                m.stats.views[if !builds { 0 } else if written.contains(&at) { 1 } else { 2 }] += n;
            }
        }
    }
    for (sum, n) in m.stats.came.iter_mut().zip(came) {
        *sum += n;
    }
    let key = std::ptr::from_ref(heap) as usize;
    let (base, made, had) = match m.heaps.get(&key) {
        Some(&(base, made)) => (base, made, true),
        None => {
            // Held for the heap's life: not given back with a list's slots.
            let base = heap.dynamic(COPIES + 1)?;
            // Every slot of the run: a number shows no view of another kind.
            for n in 0..=COPIES {
                heap.null_raw_uav_at(base + n);
            }
            (base, 0, false)
        }
    };
    let view_count = m.views.len() as u32;
    if made < view_count {
        for (n, (buffer, len)) in m.views.iter().enumerate().skip(made as usize) {
            heap.raw_uav_at(base + 1 + n as u32, buffer, 0, *len);
        }
    }
    if !had || made < view_count {
        m.heaps.insert(key, (base, view_count));
    }
    // Every copy by every list that has come to by-address memory, whoever
    // numbered it: an arena another list made while this one was being
    // recorded was brought up to date by that list's submission alone, which
    // may run after this one's (structures unpacked from zeros, and then
    // written over by the arena's first upload: in frames that stream much in
    // half of them, run light-8).
    let first_read = list.first_use(READ);
    let bring_key = (m.views.len() + m.arena_chunks.len())
        .wrapping_mul(1_000_003)
        .wrapping_add(m.dirty_epoch as usize)
        & 0x7FFF_FFFF;
    if list.first_use(usize::MAX - (6 << 33) - bring_key) {
        m.bring_up(list);
    }
    if first_read {
        list.keep(&m.faults.0);
        #[cfg(feature = "diagnostics")]
        m.dump(list, addresses);
    }
    #[cfg(feature = "diagnostics")]
    if use_ == Use::Reads {
        m.dump.walked(addresses);
    }
    let directory = &m.directory.1;
    Some(Ready {
        directory: directory.gpu(directory.span().0),
        // (The shader's places are the same in either half.)
        faults: m.faults.2 + if builds { u64::from(MEMORY_FAULTS) * 4 } else { 0 },
        base,
    })
}

/// `VICTORY_BVH_TRACE=1`: the sizes the builder is asked for (its program of
/// one thread that stores a structure's compacted size) and when title memory
/// has them, and the copies to a place of that size.
#[cfg(feature = "diagnostics")]
mod trace {
    use super::*;

    #[derive(Default)]
    pub(super) struct Trace {
        /// Frame, where the size goes, the structure, what title memory had.
        asked: Vec<(u64, u64, u64, u64)>,
        /// By structure, what its size was when last seen to change.
        sizes: HashMap<u64, (u64, u64)>,
        said: u32,
    }

    fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_TRACE").is_some_and(|v| v == "1"))
    }

    fn value(at: u64) -> u64 {
        let mut b = [0u8; 8];
        crate::host::copy_mapped(b.as_mut_ptr(), at as *const u8, 8, false);
        u64::from_le_bytes(b)
    }

    impl Trace {
        fn say(&mut self, text: String) {
            self.said += 1;
            if self.said < 6000 {
                tracing::info!("bvh trace: {text}");
            }
        }

        pub(super) fn look(&mut self, frame: u64) {
            if !on() {
                return;
            }
            let mut gone = Vec::new();
            for i in 0..self.asked.len() {
                let (then, at, structure, was) = self.asked[i];
                let now = value(at);
                if now != was {
                    self.sizes.insert(structure, (now, frame));
                    gone.push(i);
                    self.say(format!("frame {frame}: size of {structure:#x} at {at:#x} asked in {then}: {was:#x} -> {now:#x}"));
                } else if frame > then + 60 {
                    gone.push(i);
                    self.say(format!("frame {frame}: size of {structure:#x} at {at:#x} asked in {then}: still {was:#x}"));
                }
            }
            for i in gone.into_iter().rev() {
                self.asked.swap_remove(i);
            }
        }

        pub(super) fn dispatch(
            &mut self,
            frame: u64,
            list: &HostList,
            addresses: &[u64],
            written: &[u64],
            constants: &[u32],
            threads: Option<[u32; 3]>,
        ) {
            if !on() {
                return;
            }
            let _ = addresses;
            let list = std::ptr::from_ref(list) as usize & 0xFFFF_FFFF;
            if threads == Some([1, 1, 1])
                && let [lo, hi, mode, ..] = *constants
                && (1..=3).contains(&mode)
                && hi < 0x20
                && let Some(&at) = written.first()
                && crate::shadow::in_buffer(at, 1).is_some_and(|b| b.1 <= BACK)
            {
                let structure = u64::from(lo) | u64::from(hi) << 32;
                let was = value(at);
                self.say(format!("frame {frame} list {list:x}: asks mode {mode} of {structure:#x} to {at:#x}, there {was:#x}"));
                if mode == 1 {
                    self.asked.push((frame, at, structure, was));
                }
            } else if threads == Some([32, 1, 1])
                && let [from, to] = *written
                && [from, to].iter().all(|&a| a >= 1 << 32 && crate::shadow::in_buffer(a, 1).is_none())
            {
                let known = self.sizes.get(&from).copied();
                self.say(format!("frame {frame} list {list:x}: copies {from:#x} to {to:#x} constants {:x?}, its size was {known:x?}", &constants[..constants.len().min(4)]));
            }
        }
    }
}

/// `VICTORY_MEMORY_DUMP=<folder>`: when a file `go` appears there, the arenas
/// as the card holds them are copied out and written (`arena-<n>.bin`), with
/// `pages.txt` (title page, arena, offset) and the structures the walking
/// programs were given: to look at the structures offline.
#[cfg(feature = "diagnostics")]
mod dump {
    use super::*;

    #[derive(Default)]
    pub(super) struct Dump {
        walked: std::collections::BTreeSet<u64>,
        /// Views the builder was given to write outside buffers: the first
        /// and the last frame, how often.
        pub(super) built: std::collections::BTreeMap<u64, (u64, u64, u64)>,
        /// The frame it is written at, and the copies.
        due: Option<(u64, Vec<(ID3D12Resource, usize)>)>,
        done: bool,
    }

    impl Dump {
        pub(super) fn walked(&mut self, addresses: &[u64]) {
            if !self.done && self.walked.len() < 64 {
                self.walked.extend(addresses);
            }
        }
    }

    fn folder() -> Option<&'static std::path::PathBuf> {
        static FOLDER: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
        FOLDER.get_or_init(|| std::env::var_os("VICTORY_MEMORY_DUMP").map(Into::into)).as_ref()
    }

    fn turn(buffer: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    // SAFETY: the same pointer, not counted; the barrier is
                    // used while the buffer lives.
                    pResource: unsafe { std::mem::transmute_copy(buffer) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        }
    }

    impl Memory {
        /// At a list's first use: the copies are recorded into it.
        pub(super) fn dump(&mut self, list: &HostList, _: &[u64]) {
            let Some(folder) = folder() else { return };
            if let Some((due, _)) = &self.dump.due {
                if self.frame < *due {
                    return;
                }
                let copies = self.dump.due.take().map(|d| d.1).unwrap_or_default();
                let mut text = String::new();
                for a in &self.dump.walked {
                    text += &format!("walked {a:#x}\n");
                }
                for (a, (first, last, n)) in &self.dump.built {
                    text += &format!("built {a:#x} {first} {last} {n}\n");
                }
                for (a, p) in &self.packed {
                    text += &format!("packed {a:#x} {} {}\n", p.len, p.frame);
                }
                text += &format!("frame {}\n", self.frame);
                for (page, held) in &self.pages {
                    let arena = self
                        .arenas
                        .iter()
                        .position(|a| a.1 <= held.at && held.at < a.1 + ARENA as usize)
                        .unwrap_or(usize::MAX);
                    let at = held.at - self.arenas[arena].1;
                    text += &format!("{:#x} {arena} {at:#x}\n", page * PAGE);
                }
                let _ = std::fs::write(folder.join("pages.txt"), text);
                for (n, (_, data)) in copies.iter().enumerate() {
                    // SAFETY: a mapping of an arena's bytes; the copies ran
                    // frames ago.
                    let bytes = unsafe { std::slice::from_raw_parts(*data as *const u8, ARENA as usize) };
                    let _ = std::fs::write(folder.join(format!("arena-{n}.bin")), bytes);
                }
                tracing::info!(arenas = copies.len(), "title memory by address: the arenas are written out");
                return;
            }
            if self.dump.done || !folder.join("go").exists() {
                return;
            }
            self.dump.done = true;
            let Some(host) = host() else { return };
            let mut copies = Vec::new();
            for (shadow, _) in &self.arenas {
                let buffer = &shadow.buffer;
                let offset = shadow.card_offset();
                let Some((to, data)) = host.shared_buffer(ARENA) else { break };
                // SAFETY: an open list; live buffers of those sizes. The list
                // has not used the arena yet.
                unsafe {
                    list.list.ResourceBarrier(&[turn(buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                    list.list.CopyBufferRegion(&to, 0, buffer, offset, ARENA);
                    list.list.ResourceBarrier(&[turn(buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
                }
                list.keep(&to);
                copies.push((to, data as usize));
            }
            self.dump.due = Some((self.frame + 12, copies));
        }
    }
}

fn directory_entry(directory: *mut u32, page: u64) -> *mut u32 {
    debug_assert!(page < u64::from(MEMORY_PAGES));
    // SAFETY: inside the directory.
    unsafe { directory.add(page as usize * 2) }
}

fn refresh_if_dirty(
    list: &HostList,
    shadow: &Arc<Shadow>,
    dirty: u64,
    refreshed: &Arc<std::sync::atomic::AtomicU64>,
) {
    if refreshed.load(std::sync::atomic::Ordering::Acquire) != dirty {
        let (start, len) = shadow.span();
        shadow.refresh(list, start, len);
        let refreshed = refreshed.clone();
        list.defer_host(move || {
            refreshed.fetch_max(dirty, std::sync::atomic::Ordering::AcqRel);
        });
    }
}

fn submit_refresh_epoch(
    shadow: &Arc<Shadow>,
    dirty: u64,
    refreshed: &Arc<std::sync::atomic::AtomicU64>,
) {
    let (start, len) = shadow.span();
    if crate::host::submit_refresh(shadow, start as usize, len as usize) {
        refreshed.fetch_max(dirty, std::sync::atomic::Ordering::AcqRel);
    }
}

/// Whether a read-only view page has gone unnamed for more than `evict_after`
/// frames and has no packed owner or fault-recycled lifecycle.
///
/// Ported from `ReTerryDavis/ReVIctory` PR #33 (`a11b8d3`, GPL-3.0).
fn is_stale_loose(held: &Held, serial: u64, frame: u64, evict_after: u64) -> bool {
    held.serial == serial
        && held.loose
        && held.owners == 0
        && !held.theirs
        && held.fault == 0
        && held.named.saturating_add(evict_after) < frame
}

/// Marks pages in a builder-written range as non-loose and disowns speculative
/// `view` tail ownership on pages that no packed structure owns (`owners == 0`),
/// so a neighboring packed structure leaving cannot reclaim a live built BVH.
fn disown_builder_written_pages(pages: &mut HashMap<u64, Held>, at: u64, len: u64) {
    if len == 0 {
        return;
    }
    for page in at / PAGE..=(at + len - 1) / PAGE {
        if let Some(held) = pages.get_mut(&page) {
            held.loose = false;
            if held.owners == 0 {
                held.view = None;
                held.theirs = false;
            }
        }
    }
}

/// Adopts view pages past `last` up to `(address + VIEW - 1) / PAGE` that were
/// originally mapped for the builder's root view at `address` before the packed
/// structure landed, so they are reclaimed when the structure leaves.
///
/// Ported from `ReTerryDavis/ReVIctory` PR #33 (`a11b8d3`, GPL-3.0).
fn adopt_view_tail_pages(pages: &mut HashMap<u64, Held>, address: u64, last: u64) -> u64 {
    let mut adopted = 0;
    for page in last + 1..=(address + VIEW - 1) / PAGE {
        if let Some(held) = pages.get_mut(&page)
            && held.view == Some(address)
        {
            if !held.theirs {
                adopted += 1;
            }
            held.theirs = true;
            held.loose = false;
        }
    }
    adopted
}

fn release_packed_pages(
    packed: &mut HashMap<u64, Packed>,
    pages: &mut HashMap<u64, Held>,
    free: &mut Vec<FreePage>,
    address: u64,
    keep_through: Option<u64>,
    mut clear_entry: impl FnMut(u64),
) -> (bool, u64) {
    let Some(old) = packed.remove(&address) else {
        return (false, 0);
    };
    let last = (address + old.len - 1) / PAGE;
    let mut freed = 0u64;
    // Its own pages, and those past its end that were taken for the
    // builder's view of this address before it was known how long it is.
    // (Ported from `ReTerryDavis/ReVIctory` PR #33, `a11b8d3`, GPL-3.0.)
    for page in address / PAGE..=last.max((address + VIEW - 1) / PAGE) {
        let Some(held) = pages.get_mut(&page) else {
            continue;
        };
        if page <= last {
            held.owners = held.owners.saturating_sub(1);
        } else if held.view != Some(address) {
            continue;
        }
        let keep = keep_through.is_some_and(|keep_last| page <= keep_last);
        if !keep && held.owners == 0 && held.theirs {
            let Some(held) = pages.remove(&page) else {
                continue;
            };
            free.push(FreePage {
                slot: held.slot,
                gpu_offset: held.gpu_offset,
                chunk: held.chunk,
                at: held.at,
                shadow: held.shadow,
            });
            clear_entry(page);
            freed += 1;
        }
    }
    (true, freed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_piece_takes_what_changed() {
        let mut title = [7u8; PIECE];
        let mut ours = vec![0u8; PIECE];
        assert_eq!(merge(&title, &mut ours, true), PIECE / 4);
        assert_eq!(ours, title);
        assert_eq!(merge(&title, &mut ours, false), 0);
        // A dword of it.
        title[41] = 8;
        assert_eq!(merge(&title, &mut ours, false), 1);
        assert_eq!(ours, title);
    }

    #[test]
    fn a_packed_structure_is_known_by_its_header() {
        let header = |version: u32, nodes: u32| u64::from(version) | u64::from(nodes) << 32;
        assert_eq!(packed_len(header(0x8102_0006, 0x9a1a)), Some(0x9a1b * 64));
        // Unpacked, a top level, another version, no size, too big.
        assert_eq!(packed_len(header(0x8002_0006, 0x9a1a)), None);
        assert_eq!(packed_len(header(0x0000_0006, 5)), None);
        assert_eq!(packed_len(header(0x8102_0007, 5)), None);
        assert_eq!(packed_len(header(0x8102_0006, 0)), None);
        assert_eq!(packed_len(header(0x8102_0006, 1 << 21)), None);
    }

    #[test]
    fn rt_memory_caps_scale_with_vram_and_override() {
        const GIB: u64 = 1 << 30;
        const PAGES_PER_MIB: usize = ((1 << 20) / PAGE) as usize;
        assert_eq!(most_pages_for(Some(6 * GIB), None, None), 512 * PAGES_PER_MIB);
        assert_eq!(most_pages_for(Some(8 * GIB), None, None), 1024 * PAGES_PER_MIB);
        assert_eq!(most_pages_for(Some(16 * GIB), None, None), MOST);
        assert_eq!(most_pages_for(None, None, None), MOST);
        assert_eq!(most_pages_for(Some(8 * GIB), Some(1536), None), 1536 * PAGES_PER_MIB);
        assert_eq!(most_pages_for(Some(8 * GIB), Some(64), None), 256 * PAGES_PER_MIB);
        assert_eq!(most_pages_for(Some(16 * GIB), Some(8192), None), 3072 * PAGES_PER_MIB);
        // VICTORY_MEMORY_CARD_MB coordinates the RT arena cap so arenas do not spill to shared RAM.
        assert_eq!(most_pages_for(Some(8 * GIB), None, Some(512)), 512 * PAGES_PER_MIB);
        assert_eq!(most_pages_for(Some(16 * GIB), Some(2048), Some(1024)), 1024 * PAGES_PER_MIB);
        assert_eq!(most_pages_for(Some(8 * GIB), None, Some(0)), 1024 * PAGES_PER_MIB);
        assert_eq!(spare_pages_for(Some(8 * GIB)), 256);
        assert_eq!(spare_pages_for(Some(16 * GIB)), SPARE);
        assert_eq!(spare_pages_for(None), SPARE);
    }

    #[test]
    fn a_frames_notes_come_once_a_page_and_the_builders_stay_the_builders() {
        let notes = noted(vec![(0x2_0000, false), (0x10, true), (0x1_0005, true), (0x1_0005, false), (0x1_0004, false)]);
        assert_eq!(notes, [(0x10, true), (0x1_0004, false), (0x1_0005, true), (0x2_0000, false)]);
        // Those below 4 GiB are the first of them.
        assert_eq!(notes.partition_point(|p| p.0 < 0x1_0000), 1);
    }

    #[test]
    fn the_walking_programs_pages_from_faults_go_first() {
        assert_eq!(FAULT_PAGES, 8192);
        assert_eq!(goes_first([100, 100], FAULT_PAGES), 0);
        assert_eq!(goes_first([1, FAULT_PAGES / 2], FAULT_PAGES), 0);
        // The builder's once they are more than half, or all there are.
        assert_eq!(goes_first([100, FAULT_PAGES / 2 + 1], FAULT_PAGES), 1);
        assert_eq!(goes_first([0, 3], FAULT_PAGES), 1);
    }

    #[test]
    fn a_page_wanted_is_counted_once() {
        let mut bits = vec![0u64; 4];
        assert!(mark(&mut bits, 65));
        assert!(!mark(&mut bits, 65));
        assert!(mark(&mut bits, 64));
        assert_eq!(bits, [0, 3, 0, 0]);
        // Past the directory: not counted.
        assert!(!mark(&mut bits, 4 * 64));
    }

    #[test]
    fn rt_fault_budget_and_card_room_scale_with_vram() {
        const GIB: u64 = 1 << 30;
        const PAGES_PER_MIB: usize = ((1 << 20) / PAGE) as usize;
        assert_eq!(fault_pages_for(Some(6 * GIB), None), 128 * PAGES_PER_MIB);
        assert_eq!(fault_pages_for(Some(8 * GIB), None), 256 * PAGES_PER_MIB);
        assert_eq!(fault_pages_for(Some(16 * GIB), None), FAULT_PAGES);
        assert_eq!(fault_pages_for(None, None), FAULT_PAGES);
        assert_eq!(fault_pages_for(Some(8 * GIB), Some(4096)), 4096);
        assert_eq!(fault_pages_for(Some(8 * GIB), Some(MOST + 100)), MOST);
        // 85% on <= 9 GiB, 90% on <= 12 GiB, 97% on > 12 GiB (matches shadow::memory_card_budget).
        assert!(card_room_for(8 * GIB, 6 * GIB + 512 * (1 << 20)));
        assert!(!card_room_for(8 * GIB, 6 * GIB + 800 * (1 << 20)));
        assert!(card_room_for(12 * GIB, 10 * GIB));
        assert!(!card_room_for(12 * GIB, 11 * GIB));
        assert!(card_room_for(16 * GIB, 15 * GIB));
        assert!(!card_room_for(16 * GIB, 16 * GIB - ARENA));
    }

    #[test]
    fn replacing_packed_structure_keeps_overlapping_pages_and_frees_solo_tail() {
        let addr = 0x10_0000_u64 * PAGE;
        let base_page = addr / PAGE;
        let mut backing = vec![0u8; 64];
        let dummy = Shadow::unbacked(addr, backing.as_mut_ptr(), PAGE, false);
        let make_held = |slot: usize, owners: u32, theirs: bool| Held {
            at: slot * PAGE as usize,
            slot: 1,
            gpu_offset: slot as u64 * PAGE,
            chunk: None,
            shadow: dummy.clone(),
            taken: 1,
            looked: 1,
            born: 1,
            serial: slot as u64,
            fault: 0,
            owners,
            theirs,
            view: None,
            loose: false,
            named: 1,
        };
        let mut packed = HashMap::new();
        packed.insert(addr, Packed { frame: 10, len: 4 * PAGE, header: 0x1111 });
        let mut pages = HashMap::new();
        pages.insert(base_page, make_held(10, 1, true));
        pages.insert(base_page + 1, make_held(11, 1, true));
        pages.insert(base_page + 2, make_held(12, 1, true)); // solo tail: freed
        pages.insert(base_page + 3, make_held(13, 2, true)); // shared tail: kept
        let non_theirs_addr = (base_page + 10) * PAGE;
        packed.insert(non_theirs_addr, Packed { frame: 10, len: 2 * PAGE, header: 0x2222 });
        pages.insert(base_page + 10, make_held(20, 1, false));
        pages.insert(base_page + 11, make_held(21, 1, false));

        let mut free = Vec::new();
        let mut cleared = Vec::new();

        // Replace `addr` with a smaller 2-page structure (`base_page..=base_page+1`).
        assert_eq!(
            release_packed_pages(
                &mut packed,
                &mut pages,
                &mut free,
                addr,
                Some(base_page + 1),
                |p| cleared.push(p),
            ),
            (true, 1)
        );
        assert!(!packed.contains_key(&addr));
        // Overlapping pages keep their original (slot, at) and are not freed.
        assert_eq!(pages[&base_page].at, 10 * PAGE as usize);
        assert_eq!(pages[&base_page].owners, 0);
        assert_eq!(pages[&(base_page + 1)].at, 11 * PAGE as usize);
        assert_eq!(pages[&(base_page + 1)].owners, 0);
        // Solo-owned tail page past keep_through is freed and cleared.
        assert!(!pages.contains_key(&(base_page + 2)));
        assert_eq!(free.len(), 1);
        assert_eq!((free[0].slot, free[0].at), (1, 12 * PAGE as usize));
        assert_eq!(cleared, vec![base_page + 2]);
        // Shared tail page stays in place with decremented owner count.
        assert_eq!(pages[&(base_page + 3)].owners, 1);

        // Replacing non-theirs tail leaves it in place as well.
        assert_eq!(
            release_packed_pages(
                &mut packed,
                &mut pages,
                &mut free,
                non_theirs_addr,
                Some(base_page + 10),
                |p| cleared.push(p),
            ),
            (true, 0)
        );
        assert_eq!(pages[&(base_page + 11)].owners, 0);
        assert_eq!(free.len(), 1);
        assert_eq!(cleared.len(), 1);

        // Full gone (`keep_through: None`) frees remaining solo `theirs` pages.
        packed.insert(addr, Packed { frame: 11, len: 2 * PAGE, header: 0x3333 });
        pages.get_mut(&base_page).unwrap().owners = 1;
        pages.get_mut(&(base_page + 1)).unwrap().owners = 1;
        assert_eq!(
            release_packed_pages(
                &mut packed,
                &mut pages,
                &mut free,
                addr,
                None,
                |p| cleared.push(p),
            ),
            (true, 2)
        );
        assert!(!pages.contains_key(&base_page));
        assert!(!pages.contains_key(&(base_page + 1)));
        assert_eq!(free.len(), 3);
        assert_eq!(cleared.len(), 3);
    }

    #[test]
    fn view_pages_past_packed_structure_are_adopted_and_reclaimed_on_gone() {
        let addr = 0x10_0000_u64 * PAGE;
        let base_page = addr / PAGE;
        let other_addr = (base_page + 3) * PAGE;
        let mut backing = vec![0u8; 64];
        let dummy = Shadow::unbacked(addr, backing.as_mut_ptr(), PAGE, false);
        let make_view_held = |slot: usize, view: Option<u64>, owners: u32, theirs: bool| Held {
            at: slot * PAGE as usize,
            slot: 1,
            gpu_offset: slot as u64 * PAGE,
            chunk: None,
            shadow: dummy.clone(),
            taken: 1,
            looked: 1,
            born: 1,
            serial: slot as u64,
            fault: 0,
            owners,
            theirs,
            view,
            loose: true,
            named: 1,
        };
        let mut pages = HashMap::new();
        // Builder root view mapped 4 pages (VIEW = 256 KiB = 4 * 64 KiB) before a 1-page packed structure landed.
        pages.insert(base_page, make_view_held(1, Some(addr), 1, true));
        pages.insert(base_page + 1, make_view_held(2, Some(addr), 0, false));
        pages.insert(base_page + 2, make_view_held(3, Some(addr), 0, false));
        // Page 3 was mapped for a different view address and must NOT be adopted or reclaimed.
        pages.insert(base_page + 3, make_view_held(4, Some(other_addr), 0, false));

        assert_eq!(adopt_view_tail_pages(&mut pages, addr, base_page), 2);
        assert!(pages[&(base_page + 1)].theirs);
        assert!(!pages[&(base_page + 1)].loose);
        assert!(pages[&(base_page + 2)].theirs);
        assert!(!pages[&(base_page + 2)].loose);
        assert!(!pages[&(base_page + 3)].theirs);
        assert!(pages[&(base_page + 3)].loose);

        // Re-running adoption is idempotent.
        assert_eq!(adopt_view_tail_pages(&mut pages, addr, base_page), 0);

        let mut packed = HashMap::new();
        packed.insert(addr, Packed { frame: 10, len: PAGE, header: 0x4444 });
        let mut free = Vec::new();
        let mut cleared = Vec::new();
        assert_eq!(
            release_packed_pages(&mut packed, &mut pages, &mut free, addr, None, |p| cleared.push(p)),
            (true, 3)
        );
        assert!(!pages.contains_key(&base_page));
        assert!(!pages.contains_key(&(base_page + 1)));
        assert!(!pages.contains_key(&(base_page + 2)));
        assert!(pages.contains_key(&(base_page + 3)));
        assert_eq!(free.len(), 3);
        assert_eq!(cleared, vec![base_page, base_page + 1, base_page + 2]);
    }

    #[test]
    fn evict_env_parsing_and_stale_loose_page_eligibility() {
        assert_eq!(evict_frames_from(None), None);
        assert_eq!(evict_frames_from(Some("")), None);
        assert_eq!(evict_frames_from(Some("0")), None);
        assert_eq!(evict_frames_from(Some("abc")), None);
        assert_eq!(evict_frames_from(Some(" 600 ")), Some(600));

        const PAGES_PER_MIB: usize = ((1 << 20) / PAGE) as usize;
        assert_eq!(evict_above_from(None), 2048 * PAGES_PER_MIB);
        assert_eq!(evict_above_from(Some("bad")), 2048 * PAGES_PER_MIB);
        assert_eq!(evict_above_from(Some("1024")), 1024 * PAGES_PER_MIB);
        assert_eq!(evict_above_from(Some("0")), 0);
        assert_eq!(evict_above_from(Some(&usize::MAX.to_string())), usize::MAX);

        let addr = 0x10_0000_u64 * PAGE;
        let mut backing = vec![0u8; 64];
        let dummy = Shadow::unbacked(addr, backing.as_mut_ptr(), PAGE, false);
        let mut held = Held {
            at: 0,
            slot: 1,
            gpu_offset: 0,
            chunk: None,
            shadow: dummy,
            taken: 1,
            looked: 1,
            born: 10,
            serial: 7,
            fault: 0,
            owners: 0,
            theirs: false,
            view: None,
            loose: true,
            named: 100,
        };

        // Not stale at boundary (100 + 600 == 700), stale at 701.
        assert!(!is_stale_loose(&held, 7, 700, 600));
        assert!(is_stale_loose(&held, 7, 701, 600));
        // Wrong serial, non-loose, owned, theirs, or fault-managed are never evicted here.
        assert!(!is_stale_loose(&held, 8, 701, 600));
        held.loose = false;
        assert!(!is_stale_loose(&held, 7, 701, 600));
        held.loose = true;
        held.owners = 1;
        assert!(!is_stale_loose(&held, 7, 701, 600));
        held.owners = 0;
        held.theirs = true;
        assert!(!is_stale_loose(&held, 7, 701, 600));
        held.theirs = false;
        held.fault = 1;
        assert!(!is_stale_loose(&held, 7, 701, 600));
    }

    #[test]
    fn reserved_arena_pool_maps_chunks_and_copies_roundtrip() {
        use windows::core::Interface;
        let Some(host) = host() else { return };
        let Some(reserved) = host.reserved_uav_buffer(ARENA_POOL_BYTES) else { return };
        let chunk = 64u64 << 10;
        let off0 = 0u64;
        let off1 = ARENA;
        let off20 = 20 * ARENA;
        let heap0 = host.map_buffer_tiles(&reserved, off0, chunk).expect("chunk 0 tiles");
        let heap1 = host.map_buffer_tiles(&reserved, off1, chunk).expect("chunk 1 tiles");
        let heap20 = host.map_buffer_tiles(&reserved, off20, chunk).expect("chunk 20 tiles");
        let (src, src_ptr) = host.shared_buffer(256).expect("upload");
        let (dst, dst_ptr) = host.shared_buffer(256).expect("readback");
        const WRITE_SHADER: &str = r#"
#define RS "UAV(u0)"
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    card.Store(0u, 0xCAFEBABEu);
    card.Store(4u, 0x12345678u);
}
"#;
        let code = crate::host::compile(WRITE_SHADER, windows::core::s!("main"), windows::core::s!("cs_5_1")).expect("compile");
        // SAFETY: fresh 256-byte mappings.
        unsafe {
            std::ptr::write_bytes(src_ptr, 0xA5, 64);
            std::ptr::write_bytes(src_ptr.add(64), 0x5A, 64);
            std::ptr::write_bytes(dst_ptr, 0, 256);
        }
        // SAFETY: live device, queue, and mapped reserved buffer tiles.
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
            let alloc: ID3D12CommandAllocator = host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList =
                host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            list.CopyBufferRegion(&reserved, off0, &src, 0, 64);
            list.CopyBufferRegion(&reserved, off1, &src, 64, 64);
            let make_barrier = |before, after| D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(Some(reserved.clone())),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: before,
                        StateAfter: after,
                    }),
                },
            };
            let mut b1 = make_barrier(D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            list.ResourceBarrier(&[b1.clone()]);
            std::mem::ManuallyDrop::drop(&mut (*b1.Anonymous.Transition).pResource);
            std::mem::ManuallyDrop::drop(&mut b1.Anonymous.Transition);

            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            list.SetComputeRootUnorderedAccessView(0, reserved.GetGPUVirtualAddress() + off1);
            list.Dispatch(1, 1, 1);
            list.SetComputeRootUnorderedAccessView(0, reserved.GetGPUVirtualAddress() + off20);
            list.Dispatch(1, 1, 1);

            let mut b2 = make_barrier(D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            list.ResourceBarrier(&[b2.clone()]);
            std::mem::ManuallyDrop::drop(&mut (*b2.Anonymous.Transition).pResource);
            std::mem::ManuallyDrop::drop(&mut b2.Anonymous.Transition);

            list.CopyBufferRegion(&dst, 0, &reserved, off0, 64);
            list.CopyBufferRegion(&dst, 64, &reserved, off1, 64);
            list.CopyBufferRegion(&dst, 128, &reserved, off20, 64);
            list.Close().unwrap();
            let cmd: ID3D12CommandList = list.cast().unwrap();
            host.queue().ExecuteCommandLists(&[Some(cmd)]);
            let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            host.queue().Signal(&fence, 1).unwrap();
            if fence.GetCompletedValue() < 1 {
                fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
            }
            let out = std::slice::from_raw_parts(dst_ptr, 192);
            assert!(out[..64].iter().all(|&b| b == 0xA5), "chunk 0 copy mismatch");
            assert_eq!(u32::from_le_bytes(out[64..68].try_into().unwrap()), 0xCAFEBABE, "chunk 1 root UAV scatter word 0");
            assert_eq!(u32::from_le_bytes(out[68..72].try_into().unwrap()), 0x12345678, "chunk 1 root UAV scatter word 1");
            assert!(out[72..128].iter().all(|&b| b == 0x5A), "chunk 1 copy tail mismatch");
            assert_eq!(u32::from_le_bytes(out[128..132].try_into().unwrap()), 0xCAFEBABE, "chunk 20 root UAV scatter word 0");
            assert_eq!(u32::from_le_bytes(out[132..136].try_into().unwrap()), 0x12345678, "chunk 20 root UAV scatter word 1");
        }
        drop((heap0, heap1, heap20, reserved));
    }

    #[test]
    fn chunk_refresh_epochs_remain_dirty_until_submitted_and_ignore_frame_age() {
        let mut backing = vec![0u8; 64];
        let dummy = Shadow::unbacked(0x10_0000 * PAGE, backing.as_mut_ptr(), PAGE, false);
        let refreshed = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let mut chunk = ArenaChunk {
            shadow: dummy.clone(),
            dirty_epoch: 1,
            refreshed_epoch: refreshed.clone(),
        };
        assert_ne!(
            chunk.refreshed_epoch.load(std::sync::atomic::Ordering::Acquire),
            chunk.dirty_epoch,
            "fresh chunk starts dirty regardless of elapsed frame count"
        );
        // Outside an active Batch submission, `submit_refresh_epoch` does not advance `refreshed_epoch`.
        submit_refresh_epoch(&chunk.shadow, chunk.dirty_epoch, &chunk.refreshed_epoch);
        assert_eq!(
            chunk.refreshed_epoch.load(std::sync::atomic::Ordering::Acquire),
            0,
            "unsubmitted call must not advance refreshed_epoch"
        );
        // Advancing `refreshed_epoch` on submission marks it clean, even after a monotonic bump.
        refreshed.fetch_max(chunk.dirty_epoch, std::sync::atomic::Ordering::AcqRel);
        assert_eq!(refreshed.load(std::sync::atomic::Ordering::Acquire), chunk.dirty_epoch);
        chunk.dirty_epoch = chunk.dirty_epoch.wrapping_add(1);
        assert_ne!(
            refreshed.load(std::sync::atomic::Ordering::Acquire),
            chunk.dirty_epoch
        );
        // Out-of-order stale epoch completion cannot regress a newer refreshed epoch.
        refreshed.fetch_max(chunk.dirty_epoch, std::sync::atomic::Ordering::AcqRel);
        refreshed.fetch_max(1, std::sync::atomic::Ordering::AcqRel);
        assert_eq!(refreshed.load(std::sync::atomic::Ordering::Acquire), 2);
    }

    #[test]
    fn sizes_sync_mode_defaults_to_deferred_and_respects_overrides() {
        assert_eq!(sizes_sync_mode(None, None), SizesSync::Deferred);
        assert_eq!(sizes_sync_mode(Some("0"), Some("1")), SizesSync::Deferred);
        assert_eq!(sizes_sync_mode(None, Some("0")), SizesSync::Off);
        assert_eq!(sizes_sync_mode(Some("1"), Some("0")), SizesSync::Eager);
        assert_eq!(sizes_sync_mode(Some("1"), None), SizesSync::Eager);
    }

    #[test]
    fn builder_write_disowns_speculative_view_tail_so_packed_release_keeps_built_bvh() {
        let addr = 0x10_0000_u64 * PAGE;
        let base_page = addr / PAGE;
        let mut backing = vec![0u8; 64];
        let dummy = Shadow::unbacked(addr, backing.as_mut_ptr(), PAGE, false);
        let make_held = |slot: usize, view: Option<u64>, owners: u32, theirs: bool| Held {
            at: slot * PAGE as usize,
            slot: 1,
            gpu_offset: slot as u64 * PAGE,
            chunk: None,
            shadow: dummy.clone(),
            taken: 1,
            looked: 1,
            born: 1,
            serial: slot as u64,
            fault: 0,
            owners,
            theirs,
            view,
            loose: true,
            named: 1,
        };
        let mut pages = HashMap::new();
        // 1-page packed structure at `addr` plus 3 speculative `VIEW` tail pages.
        pages.insert(base_page, make_held(1, Some(addr), 1, true));
        pages.insert(base_page + 1, make_held(2, Some(addr), 0, false));
        pages.insert(base_page + 2, make_held(3, Some(addr), 0, false));
        pages.insert(base_page + 3, make_held(4, Some(addr), 0, false));
        assert_eq!(adopt_view_tail_pages(&mut pages, addr, base_page), 3);

        // Builder writes a dynamically built BVH overlapping `base_page + 1..=base_page + 2`
        // (and even touching `base_page` which still has `owners == 1`).
        let built_at = base_page * PAGE;
        disown_builder_written_pages(&mut pages, built_at, 3 * PAGE);

        // Page with `owners == 1` stays packed-owned (`theirs = true`, `view = Some(addr)`),
        // while `owners == 0` speculative tail pages in the written range are disowned.
        assert!(!pages[&base_page].loose);
        assert!(pages[&base_page].theirs);
        assert_eq!(pages[&base_page].view, Some(addr));
        for p in [base_page + 1, base_page + 2] {
            assert!(!pages[&p].loose);
            assert!(!pages[&p].theirs);
            assert_eq!(pages[&p].view, None);
        }
        // Unwritten tail page `base_page + 3` remains adopted by `addr`.
        assert!(pages[&(base_page + 3)].theirs);
        assert_eq!(pages[&(base_page + 3)].view, Some(addr));

        // When `addr` streams out, only `base_page` and unwritten `base_page + 3` are freed;
        // builder-written pages `base_page + 1` and `base_page + 2` survive intact.
        let mut packed = HashMap::new();
        packed.insert(addr, Packed { frame: 10, len: PAGE, header: 0x5555 });
        let mut free = Vec::new();
        let mut cleared = Vec::new();
        assert_eq!(
            release_packed_pages(&mut packed, &mut pages, &mut free, addr, None, |p| cleared.push(p)),
            (true, 2)
        );
        assert!(!pages.contains_key(&base_page));
        assert!(pages.contains_key(&(base_page + 1)));
        assert!(pages.contains_key(&(base_page + 2)));
        assert!(!pages.contains_key(&(base_page + 3)));
        assert_eq!(cleared, vec![base_page, base_page + 3]);
    }

    #[test]
    fn hold_clears_stale_evicted_entry_and_remove_packed_clears_directory_entry() {
        let Some(mut mem) = Memory::new() else { return };
        let page = 0x10_0000_u64;
        let addr = page * PAGE;
        let mut backing = vec![0u8; 64];
        let dummy = Shadow::unbacked(addr, backing.as_mut_ptr(), PAGE, false);

        // Stale `evicted` entry must be removed when the page is remapped via `hold()`.
        mem.evicted.insert(page);
        assert!(mem.evicted.contains(&page));
        mem.hold(
            page,
            FreePage {
                slot: 1,
                gpu_offset: PAGE,
                chunk: None,
                at: backing.as_mut_ptr() as usize,
                shadow: dummy,
            },
        );
        assert!(!mem.evicted.contains(&page), "Memory::hold() must remove stale evicted entry");
        // Verify directory entry was populated, then cleared by `remove_packed()`.
        let entry = directory_entry(mem.directory.0, page);
        // SAFETY: valid directory entry inside `mem.directory`.
        assert_ne!(unsafe { entry.read_volatile() }, 0);
        mem.packed.insert(addr, Packed { frame: 1, len: PAGE, header: 0x6666 });
        let held = mem.pages.get_mut(&page).unwrap();
        held.owners = 1;
        held.theirs = true;
        let epoch_before = mem.directory_dirty_epoch;
        mem.remove_packed(addr, None);
        // SAFETY: valid directory entry inside `mem.directory`.
        assert_eq!(unsafe { entry.read_volatile() }, 0);
        assert_ne!(mem.directory_dirty_epoch, epoch_before);
        assert!(!mem.pages.contains_key(&page));
    }

    #[test]
    fn asks_size_shape_matches_compacted_size_dispatch_constants() {
        assert!(asks_size_shape(&[0x1234_0000, 0x5, 1, 0], Some([1, 1, 1])));
        assert!(asks_size_shape(&[0x1234_0000, 0x1F, 3], Some([1, 1, 1])));
        // Wrong thread group size, hi == 0 or >= 0x20, or mode outside 1..=3.
        assert!(!asks_size_shape(&[0x1234_0000, 0x5, 1], Some([32, 1, 1])));
        assert!(!asks_size_shape(&[0x1234_0000, 0, 1], Some([1, 1, 1])));
        assert!(!asks_size_shape(&[0x1234_0000, 0x20, 1], Some([1, 1, 1])));
        assert!(!asks_size_shape(&[0x1234_0000, 0x5, 0], Some([1, 1, 1])));
        assert!(!asks_size_shape(&[0x1234_0000, 0x5, 4], Some([1, 1, 1])));
    }
}
