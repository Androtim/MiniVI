//! Host copies of title buffers (decision 0007, step 3 and "Copies of title
//! memory"). Title buffers are title memory, which the host GPU cannot
//! read, so a buffer a draw uses gets a persistent host buffer of its size
//! on first use (system memory shaders may also write), and the ranges each
//! submission reads (vertex, index and constant data, buffer views) are
//! brought up to date from title memory before it runs: the 64 KiB pages
//! the title wrote since they were last copied ([`crate::watch`]: write
//! watching, or read-only guards on physical-page views), all of it where
//! neither works. A title GPU address inside the buffer is the same offset
//! in its copy. Ranges shaders write go back to title memory after the
//! submission ([`Shadow::gpu_writes`]).
//!
//! shortcut: only the ranges draws are known to read are brought up to
//! date (vertex and index buffer views, constant buffers in tables, root
//! descriptors, buffer views in tables); buffers read through directly
//! indexed heaps keep what their first use copied.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{HostList, host};
use crate::watch::PAGE;

/// Stripe count for `Shadow::merging`: partitions 64 KiB pages across 64 locks
/// so parallel landings and CPU merges rarely contend on the same copy.
const MERGE_STRIPES: usize = 64;

type StripeReadGuards<'a> = [Option<RwLockReadGuard<'a, ()>>; MERGE_STRIPES];
type StripeWriteGuards<'a> = [Option<RwLockWriteGuard<'a, ()>>; MERGE_STRIPES];

/// 64-way block-striped reader-writer lock protecting `Shadow` reference bytes.
/// Multiple stripes are always acquired in strictly ascending stripe index order.
struct MergeStripes(Box<[RwLock<()>; MERGE_STRIPES]>);

impl Default for MergeStripes {
    fn default() -> Self {
        Self(Box::new([const { RwLock::new(()) }; MERGE_STRIPES]))
    }
}

impl MergeStripes {
    fn read_mask(&self, mut mask: u64) -> StripeReadGuards<'_> {
        let mut guards: StripeReadGuards<'_> = [const { None }; MERGE_STRIPES];
        while mask != 0 {
            let stripe = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            guards[stripe] = Some(self.0[stripe].read().unwrap_or_else(|e| e.into_inner()));
        }
        guards
    }

    fn write_mask(&self, mut mask: u64) -> StripeWriteGuards<'_> {
        let mut guards: StripeWriteGuards<'_> = [const { None }; MERGE_STRIPES];
        while mask != 0 {
            let stripe = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            guards[stripe] = Some(self.0[stripe].write().unwrap_or_else(|e| e.into_inner()));
        }
        guards
    }
}

fn range_stripe_mask(from_addr: usize, to_addr: usize) -> u64 {
    if from_addr >= to_addr {
        return 0;
    }
    let first = from_addr / PAGE;
    let last = (to_addr - 1) / PAGE;
    if last - first + 1 >= MERGE_STRIPES {
        return u64::MAX;
    }
    let mut mask = 0u64;
    for block in first..=last {
        mask |= 1u64 << (block & (MERGE_STRIPES - 1));
    }
    mask
}

fn pages_stripe_mask(pages: &[usize]) -> u64 {
    let mut mask = 0u64;
    for &page in pages {
        mask |= 1u64 << (page & (MERGE_STRIPES - 1));
    }
    mask
}

/// Coalesces overlapping or strictly contiguous runs (`from <= last.1`) in ascending order.
/// Never bridges untouched byte gaps so concurrent GPU writes in between remain safe.
fn merge_contiguous_runs(runs: &mut Vec<(usize, usize)>) {
    if runs.len() <= 1 {
        return;
    }
    runs.sort_unstable();
    let mut write = 0usize;
    for read in 1..runs.len() {
        let (from, to) = runs[read];
        if from <= runs[write].1 {
            runs[write].1 = runs[write].1.max(to);
        } else {
            write += 1;
            runs[write] = (from, to);
        }
    }
    runs.truncate(write + 1);
}

/// A title buffer's host copy.
pub(crate) struct Shadow {
    /// Title memory's pages of 4 KiB (from the one `start` lies in on), a bit
    /// each, that what shaders wrote was put into since a refresh last looked
    /// at them ([`Shadow::take_landed`]); empty until then.
    landings: Mutex<Vec<u64>>,
    /// Whether any is.
    landing: std::sync::atomic::AtomicBool,
    /// The bytes of `buffer`, once asked.
    width: std::sync::OnceLock<u64>,
    pub(crate) buffer: ID3D12Resource,
    data: *mut u8,
    gpu: u64,
    /// Where the title buffer starts and how long it is.
    start: u64,
    len: u64,
    /// Serializes writers updating `copied` and `ranged` (`copy_stale`, `merge_under_writes`, `landed`).
    copy_lock: Mutex<()>,
    /// Per page of title memory from `start`'s on: the write-watch asking
    /// after which it was last copied (0: never). Written under `copy_lock`,
    /// read lock-free by [`Shadow::nothing_new_with`].
    copied: Box<[AtomicU64]>,
    /// Number of entries in `copied` still equal to 0, maintained under `copy_lock`.
    uncopied_pages: AtomicUsize,
    /// Two ranges of title memory taken whole, the last one and the longest,
    /// and the asking after which each was ([`Shadow::copy_stale`]). A page
    /// a range holds in part cannot say so in `copied`. Written under
    /// `copy_lock`, read lock-free via SeqLock (`ranged_seq`).
    ranged_seq: AtomicU64,
    ranged: [(AtomicUsize, AtomicUsize, AtomicU64); 2],
    /// Whether the memory is write-watched: unknown, yes, no.
    watched: AtomicU8,
    /// Ranges shaders of a submission not yet copied back may be writing:
    /// title memory there is older than the copy.
    pending: Mutex<Vec<(usize, usize)>>,
    /// Lock-free hint mirroring `!pending.is_empty()`, written under `pending`.
    has_pending: AtomicBool,
    /// With [`relay`]: how many submissions not yet copied back declared
    /// each range of `pending` ([`Flights`]). Locked inside `pending`'s
    /// lock.
    flights: Mutex<Flights>,
    /// The copy's bytes before the submission ran, for the ranges its
    /// shaders write (`pending`), each at its offset in the copy: what the
    /// GPU wrote differs. Room for the whole copy; only those ranges' bytes
    /// are set (and read).
    before: Mutex<Option<Vec<u8>>>,
    /// Held shared on affected stripes while pieces of the copy are landed
    /// (`crate::land`), and exclusively on stale stripes while title bytes go
    /// in under shader writes ([`Shadow::merge_under_writes`]), which takes
    /// `before`'s lock too. Taken ahead of that one.
    merging: MergeStripes,
    /// With snapshots kept ([`keeps`]): which 64 KiB pieces of the snapshot
    /// hold the copy's bytes as they are now, and whether the snapshot is
    /// counted in [`KEPT_BYTES`].
    kept: Mutex<(Vec<bool>, bool)>,
    /// When the copy was last asked for (`crate::host::moment`): a window
    /// outside buffers nothing asked for in a while, and nothing holds, is
    /// let go ([`let_go_idle`]).
    used: AtomicU64,
    /// The lowest and highest title address asked for in the copy (a
    /// window is 4 MiB whatever was asked: measured for the memory line).
    asked: [AtomicU64; 2],
    /// Asks for the copy that gave no length (root views: they read from
    /// their address to the copy's end, whatever lies there).
    unsized_asks: AtomicU64,
    /// Whether shaders were ever declared to write it.
    written: std::sync::atomic::AtomicBool,
    /// A number no other copy has had. Its address is no name for a copy:
    /// one let go and another made may share it.
    id: u64,
    /// With [`cards`], for a big title buffer: `buffer` is in the card's
    /// own memory, and this is the rest of the copy.
    card: Option<Card>,
    /// A window of title memory outside buffers, not a title buffer's copy.
    window: bool,
    /// Of a copy with two sides: only the dwords the title changed go up,
    /// as with [`send_changed`] ([`by_address`]).
    changes_only: std::sync::atomic::AtomicBool,
    /// With [`copy_filter`]: for every 256 bytes of a single-sided upload copy,
    /// a hash of what [`Shadow::copy_filtered`] last wrote there (0: unknown),
    /// keyed with `filter_epoch` (bumped whenever any other path writes `data`).
    filter: std::sync::OnceLock<Box<[AtomicU64]>>,
    filter_epoch: AtomicU64,
    /// Whether its title memory is write-combined ([`Shadow::write_combined`]):
    /// 0 not known yet, 1 no, 2 yes.
    wc: AtomicU8,
    /// A window in card memory the CPU maps ([`window_mapped_for`]).
    mapped: bool,
    /// Set when unregistered or evicted from its lookup table so descriptor-heap caches drop stale entries.
    retired: AtomicBool,
    /// Skips repeated copyback declarations after consecutive zero-change compares.
    quiet: crate::quiet::Quiet,
    /// With `crate::inplace`: not a copy at all. `buffer` is placed in a
    /// heap opened on the title memory itself, so shaders read and write
    /// the title's own bytes and nothing is copied either way. The heap,
    /// and the bytes from the buffer's first byte to `start` (the heap
    /// begins on a 64 KiB line; a title buffer need not).
    place: Option<(windows::Win32::Graphics::Direct3D12::ID3D12Heap, u64)>,
    /// CPU-only [`Shadow::unbacked`] tests call [`Shadow::writing`] without
    /// `Host::execute` calling [`take_snapshots`]; copy the snapshot inline
    /// instead of queueing into global [`SNAPS`].
    #[cfg(test)]
    inline_snapshots: bool,
}

/// What a copy in the card's memory ([`cards`]) has beside the buffer
/// shaders see.
struct CardStaging {
    buffer: ID3D12Resource,
    data: *mut u8,
}

// SAFETY: D3D12 resource is free-threaded and `data` is its persistent mapping.
unsafe impl Send for CardStaging {}
// SAFETY: as above.
unsafe impl Sync for CardStaging {}

/// CPU-only virtual mirror for a carded copy, reserved up front and committed in
/// `PAGE` (64 KiB) chunks on first touch. A D3D12 `CardStaging` upload resource
/// is allocated lazily only if an `own.is_none()` or diagnostic path ever requires it.
struct CardMirror {
    base: *mut u8,
    size: u64,
    /// Per `PAGE`: `0` = reserved only, `1` = committing, `2` = committed.
    pages: Box<[AtomicU8]>,
    #[cfg(test)]
    fail_commit_from_page: std::sync::atomic::AtomicUsize,
    staging_lock: Mutex<()>,
    staging: std::sync::OnceLock<CardStaging>,
}

// SAFETY: `base` is an owned anonymous allocation valid until `CardMirror::drop`.
unsafe impl Send for CardMirror {}
// SAFETY: interior mutability on page states and `staging` is synchronized atomically/via `staging_lock`.
unsafe impl Sync for CardMirror {}

impl Drop for CardMirror {
    fn drop(&mut self) {
        let _ = self.staging.take();
        if !self.base.is_null() {
            // SAFETY: `self.base` was returned by `VirtualAlloc(..., MEM_RESERVE, ...)` and has one owner.
            unsafe {
                windows_sys::Win32::System::Memory::VirtualFree(
                    self.base.cast(),
                    0,
                    windows_sys::Win32::System::Memory::MEM_RELEASE,
                );
            }
            self.base = std::ptr::null_mut();
        }
    }
}

impl CardMirror {
    fn reserve(size: u64) -> Option<Self> {
        use windows_sys::Win32::System::Memory::{MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let alloc_size = size.max(1) as usize;
        // SAFETY: plain anonymous virtual reservation.
        let base = unsafe { VirtualAlloc(std::ptr::null(), alloc_size, MEM_RESERVE, PAGE_READWRITE) }.cast::<u8>();
        if base.is_null() {
            tracing::warn!(size, "no virtual reservation for card CPU mirror");
            return None;
        }
        let count = (size as usize).div_ceil(PAGE).max(1);
        let pages = (0..count).map(|_| AtomicU8::new(0)).collect();
        Some(Self {
            base,
            size,
            pages,
            #[cfg(test)]
            fail_commit_from_page: std::sync::atomic::AtomicUsize::new(usize::MAX),
            staging_lock: Mutex::new(()),
            staging: std::sync::OnceLock::new(),
        })
    }

    fn ensure_committed(&self, from: usize, to: usize) -> bool {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_READWRITE, VirtualAlloc};
        let end = to.min(self.size as usize);
        if from >= end {
            return true;
        }
        let first = from / PAGE;
        let last = (end - 1) / PAGE;
        for page in first..=last {
            if self.pages[page].load(Ordering::Acquire) == 2 {
                continue;
            }
            loop {
                match self.pages[page].compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire) {
                    Ok(_) => {
                        let off = page * PAGE;
                        let bytes = ((page + 1) * PAGE).min(self.size as usize) - off;
                        #[cfg(test)]
                        let inject_oom = page >= self.fail_commit_from_page.load(Ordering::Acquire);
                        #[cfg(not(test))]
                        let inject_oom = false;
                        // SAFETY: `[self.base + off .. +bytes)` lies inside our `MEM_RESERVE` allocation.
                        let ok = !inject_oom
                            && unsafe {
                                !VirtualAlloc(self.base.add(off).cast(), bytes, MEM_COMMIT, PAGE_READWRITE).is_null()
                            };
                        self.pages[page].store(if ok { 2 } else { 0 }, Ordering::Release);
                        if !ok {
                            tracing::warn!(size = self.size, page, "no commit for card CPU mirror page");
                            return false;
                        }
                        break;
                    }
                    Err(2) => break,
                    Err(1) => std::hint::spin_loop(),
                    Err(_) => {}
                }
            }
        }
        true
    }

    fn range_committed(&self, from: usize, to: usize) -> bool {
        let end = to.min(self.size as usize);
        if from >= end {
            return true;
        }
        let first = from / PAGE;
        let last = (end - 1) / PAGE;
        (first..=last).all(|p| self.pages[p].load(Ordering::Acquire) == 2)
    }

    fn range_uncommitted(&self, from: usize, to: usize) -> bool {
        let end = to.min(self.size as usize);
        if from >= end {
            return true;
        }
        let first = from / PAGE;
        let last = (end - 1) / PAGE;
        (first..=last).all(|p| self.pages[p].load(Ordering::Acquire) == 0)
    }

    #[cfg(test)]
    fn committed_pages(&self) -> usize {
        self.pages.iter().filter(|p| p.load(Ordering::Acquire) == 2).count()
    }

    /// Copies committed bytes of `[from, end)` from `base` into `out` (length `end - from`),
    /// zero-filling any pages not yet committed.
    unsafe fn copy_out(&self, from: usize, out: &mut [u8]) {
        let mut at = from;
        let end = (from + out.len()).min(self.size as usize);
        while at < end {
            let page = at / PAGE;
            let next = ((page + 1) * PAGE).min(end);
            let n = next - at;
            let dst = &mut out[at - from..at - from + n];
            if self.pages[page].load(Ordering::Acquire) == 2 {
                // SAFETY: `page` is committed and `[at, next)` lies in `self.base`.
                unsafe { std::ptr::copy_nonoverlapping(self.base.add(at), dst.as_mut_ptr(), n) };
            } else {
                dst.fill(0);
            }
            at = next;
        }
    }

    unsafe fn sync_range_to(&self, dst: *mut u8, from: usize, end: usize) {
        let mut at = from;
        while at < end {
            let page = at / PAGE;
            let next = ((page + 1) * PAGE).min(end);
            let n = next - at;
            if self.pages[page].load(Ordering::Acquire) == 2 {
                // SAFETY: `page` is committed and both buffers span `self.size`.
                unsafe { std::ptr::copy_nonoverlapping(self.base.add(at), dst.add(at), n) };
            } else {
                // SAFETY: `dst` spans `self.size` bytes.
                unsafe { std::ptr::write_bytes(dst.add(at), 0, n) };
            }
            at = next;
        }
    }

    fn ensure_staging(&self, host: &crate::host::Host, ranges: &[(usize, usize)]) -> Option<&ID3D12Resource> {
        let _guard = self.staging_lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = self.staging.get() {
            for &(a, b) in ranges {
                let end = b.min(self.size as usize);
                if a < end {
                    // SAFETY: `existing.data` covers `self.size` bytes.
                    unsafe { self.sync_range_to(existing.data, a, end) };
                }
            }
            return Some(&existing.buffer);
        }
        let (buffer, data) = host.shared_buffer_staging(self.size)?;
        crate::host::name(&buffer, || "lazy card staging fallback".into());
        for (page, state) in self.pages.iter().enumerate() {
            if state.load(Ordering::Acquire) == 2 {
                let off = page * PAGE;
                let bytes = ((page + 1) * PAGE).min(self.size as usize) - off;
                // SAFETY: both `self.base + off` (committed) and `data + off` span `bytes`.
                unsafe { std::ptr::copy_nonoverlapping(self.base.add(off), data.add(off), bytes) };
            }
        }
        let _ = self.staging.set(CardStaging { buffer, data });
        self.staging.get().map(|s| &s.buffer)
    }
}

enum CardCpu {
    Virtual(CardMirror),
    Resource(ID3D12Resource),
}

impl CardCpu {
    fn ensure_committed(&self, from: usize, to: usize) -> bool {
        match self {
            CardCpu::Virtual(m) => m.ensure_committed(from, to),
            CardCpu::Resource(_) => true,
        }
    }

    fn range_committed(&self, from: usize, to: usize) -> bool {
        match self {
            CardCpu::Virtual(m) => m.range_committed(from, to),
            CardCpu::Resource(_) => true,
        }
    }

    fn range_uncommitted(&self, from: usize, to: usize) -> bool {
        match self {
            CardCpu::Virtual(m) => m.range_uncommitted(from, to),
            CardCpu::Resource(_) => false,
        }
    }

    fn staging(&self, host: &crate::host::Host, ranges: &[(usize, usize)]) -> Option<&ID3D12Resource> {
        match self {
            CardCpu::Virtual(m) => m.ensure_staging(host, ranges),
            CardCpu::Resource(res) => Some(res),
        }
    }
}

fn lazy_card_staging_allowed(send_own: bool, upcheck: bool, raw: Option<&str>) -> bool {
    send_own && !upcheck && raw.is_none_or(|v| v.trim() != "0")
}

fn lazy_card_staging() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        lazy_card_staging_allowed(
            crate::host::send_own(),
            crate::host::upcheck::on(),
            std::env::var("VICTORY_CARD_LAZY_STAGING").ok().as_deref(),
        )
    })
}

fn allocate_card_cpu(
    host: &crate::host::Host,
    size: u64,
    label: impl FnOnce() -> String,
) -> Option<(CardCpu, *mut u8)> {
    if lazy_card_staging() {
        let mirror = CardMirror::reserve(size)?;
        let data = mirror.base;
        Some((CardCpu::Virtual(mirror), data))
    } else {
        let (staging, data) = host.shared_buffer_staging(size)?;
        crate::host::name(&staging, label);
        Some((CardCpu::Resource(staging), data))
    }
}

fn bytes_all_zero(bytes: &[u8]) -> bool {
    let mut chunks = bytes.chunks_exact(8);
    chunks.all(|c| c == [0; 8]) && chunks.remainder().iter().all(|&b| b == 0)
}

struct Card {
    /// The CPU's side, in the PC's memory: what `data` maps (plain virtual mirror
    /// under `send::own()`, or an eager D3D12 resource when `VICTORY_SEND_OWN=0` /
    /// `VICTORY_UPCOPY_CHECK=1`).
    staging: CardCpu,
    /// The card side's bytes as they were when the submission's shaders
    /// started, as a hash of each 64 KiB piece in the card's memory too, with
    /// its cached GPU virtual address: a slice of a buffer shared with other
    /// copies' hashes ([`Before`]), set once when shader writes are first
    /// declared for the copy, and compared with the card's side, on the card,
    /// after each submission that declares some.
    before: std::sync::OnceLock<Before>,
    /// Serializes one-time creation of `before` in [`Shadow::card_make_before`].
    before_lock: Mutex<()>,
    /// Offsets of the copy whose bytes changed on the CPU's side and have
    /// not gone to the card's side yet.
    dirty: Mutex<Vec<(usize, usize)>>,
    /// With [`relay`]: the offsets that went from `dirty` to the card's
    /// side, each with the number of the send that took it
    /// ([`card_dirty`]), kept until a fetch sent after it has been merged.
    /// Locked inside `dirty`'s lock.
    sent: Mutex<SentRuns>,
    /// Whether something was put into `dirty` since it was last taken.
    touched: std::sync::atomic::AtomicBool,
    /// The copy itself, set once it is in an `Arc` ([`carded`]): put on
    /// [`TOUCHED`] when `touched` is set.
    me: std::sync::OnceLock<std::sync::Weak<Shadow>>,
    /// The buffers' bytes (the title buffer's, rounded up to 64 KiB).
    size: u64,
    /// Whether this card side is counted against `CARD_BYTES[0]` / `WINDOW_CARD_BYTES`.
    vram_counted: bool,
    /// Whether this card side reserved space in `BY_ADDRESS_USED`.
    by_address_vram: bool,
    /// Byte offset of this copy inside `Shadow::buffer` (0 for standalone
    /// buffers, multiple of 64 MiB for chunks of a reserved BVH arena pool).
    offset: u64,
}

impl Card {
    fn new(
        staging: CardCpu,
        size: u64,
        vram_counted: bool,
        by_address_vram: bool,
        offset: u64,
    ) -> Self {
        Self {
            staging,
            before: std::sync::OnceLock::new(),
            before_lock: Mutex::new(()),
            dirty: Mutex::default(),
            sent: Mutex::default(),
            touched: Default::default(),
            me: std::sync::OnceLock::new(),
            size,
            vram_counted,
            by_address_vram,
            offset,
        }
    }
}

/// Whether the host copies of big title buffers are in the card's own
/// memory (on by default since run 75 showed it holds: the BVH skinning
/// list went from 50.5 to 4.5 ms on the card; `VICTORY_CARD_BUFFERS=0`
/// keeps every copy in the PC's memory, as before. Read when a copy is
/// made, so it takes a fresh start).
///
/// Every host copy was a buffer in the PC's memory that the card reads
/// and writes over the bus, so that our code can fill it and compare it.
/// The title's shaders read almost all their buffer data from a few big
/// title buffers (in the gameplay frame of run 69, 190-330 MB of distinct
/// ranges of the 174 MB heap per list against 0-13 MB elsewhere), and a
/// skinning dispatch of ONE group of 32 threads took 1.8 ms on the card
/// (run 70): the time of some 170 loads one after the other, not of the
/// arithmetic.
///
/// With the switch, a title buffer of [`card_limits`]' size or more has two
/// sides. Shaders see `Shadow::buffer`, in the card's memory. The CPU's
/// side (`Card::staging`, what `Shadow::data` maps) takes title memory as
/// before, and the ranges that changed in it are copied to the card's side
/// before each submission (`Host::card_before`). What shaders wrote is
/// found on the card: after the submission's lists a compute pass of ours
/// compares each declared range, by 64 KiB piece, with the card side's
/// bytes from before (`Card::before`), and only the pieces that differ are
/// fetched and merged into title memory, byte by byte as
/// [`Shadow::copy_back`] does (`Host::card_back`, [`Shadow::card_merge`]).
/// No snapshot is taken and nothing is compared on the CPU for such a copy.
///
/// What it assumes is what [`keeps`] assumes: shaders write a copy only in
/// ranges declared as written. A write outside them is seen by later
/// shaders, as before, and goes back to the title the next time a declared
/// range holds its piece (before: never).
pub(crate) fn cards() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_BUFFERS").is_none_or(|v| v != "0"))
}

/// Default `(min_mb, max_mb)` for [`card_limits`] chosen from the adapter's
/// local VRAM budget (`DXGI_QUERY_VIDEO_MEMORY_INFO.Budget`), in bytes.
///
/// - Unknown (`None`, e.g. WARP): `(16, 512)` MiB.
/// - `<= 12 GiB` (8–12 GB cards, whose WDDM budget is below 12 GiB): 16 MiB,
///   and 18% of the budget between 512 and 2048 MiB. At 512 an RTX 4070
///   SUPER (budget 11,229 MB) kept 592 MB of copies on the card and 5.7 GB in
///   the PC's memory, which its shaders read over the bus: the opening
///   cutscene's six heaviest compute passes took 42, 32, 27, 22, 19 and 19 ms
///   and the card was 97% busy at 3 fps; at 2048 (1,979 MB on the card) the
///   three heaviest took 0.19, 0.25 and 0.41 ms, all of the title's commands
///   27-44 ms a frame, and the release build ran gameplay at 21-25 fps
///   (2026-11-26, logs coolfox-20261126-134258 / -140021 / -140546).
/// - `> 12 GiB` and `< 20 GiB` (16 GB cards, whose WDDM budget is typically
///   ~13.5–15.2 GiB): `(4, 2048)` MiB.
/// - `>= 20 GiB` (24–32+ GB cards): `(1, (budget_mb / 4).min(8192))` MiB,
///   capping at 25% of local budget (at most 8 GiB) so "before" twins (up to 2x)
///   still leave headroom for textures and render targets.
fn default_card_limits_mb(local_vram_budget: Option<u64>) -> (u64, u64) {
    let Some(budget_bytes) = local_vram_budget else {
        return (16, 512);
    };
    let budget_mb = budget_bytes >> 20;
    const TWELVE_GIB_MB: u64 = 12 * 1024;
    const TWENTY_GIB_MB: u64 = 20 * 1024;
    if budget_mb <= TWELVE_GIB_MB {
        (16, (budget_mb * 18 / 100).clamp(512, 2048))
    } else if budget_mb < TWENTY_GIB_MB {
        (4, 2048)
    } else {
        (1, (budget_mb / 4).min(8192))
    }
}

/// Resolve `(min_bytes, max_bytes)` from the adapter's local VRAM budget and
/// optional explicit MiB overrides from `VICTORY_CARD_BUFFERS_MIN_MB` /
/// `VICTORY_CARD_BUFFERS_MB`.
fn resolve_card_limits(
    local_vram_budget: Option<u64>,
    min_mb_override: Option<u64>,
    max_mb_override: Option<u64>,
) -> (u64, u64) {
    const MIB: u64 = 1 << 20;
    let (default_min_mb, default_max_mb) = default_card_limits_mb(local_vram_budget);
    let min_bytes = min_mb_override.unwrap_or(default_min_mb).saturating_mul(MIB).max(MIB);
    let max_bytes = max_mb_override.unwrap_or(default_max_mb).saturating_mul(MIB);
    (min_bytes, max_bytes)
}

/// The smallest title buffer whose copy goes to the card's memory, and the
/// most bytes of such copies (their "before" twins not counted: a copy
/// shaders write takes its size twice), both in bytes:
/// `VICTORY_CARD_BUFFERS_MIN_MB` and `VICTORY_CARD_BUFFERS_MB`.
/// Defaults scale with the adapter's local VRAM budget (16 MiB / 512 MiB on
/// `<= 12 GiB` budgets, 4 MiB / 2048 MiB on 16 GB cards, 1 MiB / up to 8192 MiB
/// on `>= 20 GiB` budgets), and explicit env vars always override.
fn card_limits() -> (u64, u64) {
    static LIMITS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *LIMITS.get_or_init(|| {
        let env_mb = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok());
        let vram_budget = crate::host::host().and_then(|h| h.video_memory()).map(|[budget, ..]| budget);
        let (mut min_bytes, max_bytes) = resolve_card_limits(
            vram_budget,
            env_mb("VICTORY_CARD_BUFFERS_MIN_MB"),
            env_mb("VICTORY_CARD_BUFFERS_MB"),
        );
        // `VICTORY_CARD_BUFFERS_MIN_KB` (after fxceless c36971b2) says the
        // least size in KiB, so that it can go under 1 MiB: 64 is every title
        // buffer. Copies under 1 MiB are nearly all there are and few bytes;
        // in the PC's memory every load, store and atomic a shader does on
        // them crosses the bus.
        if let Some(kib) = std::env::var("VICTORY_CARD_BUFFERS_MIN_KB").ok().and_then(|v| v.trim().parse::<u64>().ok())
            && kib > 0
        {
            min_bytes = kib << 10;
        }
        if card_all() {
            min_bytes = 0;
        }
        tracing::info!(
            vram_budget_mb = vram_budget.map(|b| b >> 20),
            card_buffers_min_kb = min_bytes >> 10,
            card_buffers_max_mb = max_bytes >> 20,
            "card buffer limits"
        );
        (min_bytes, max_bytes)
    })
}

/// Bytes alive of copies' card sides, and of their "before" twins.
static CARD_BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether the texture queue leaves room on the card for the card copies
/// of title buffers that are not made yet
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=1`; off by default).
///
/// The copies are made in one burst when the world loads (run 189: 94 of
/// its 95 within two seconds, right before the first world frame), and
/// [`card_for`] makes one only while the card is under eight tenths of its
/// budget. That held as long as the textures picked by index filled the
/// card after the burst. Since the texture queue keeps packed neighbours
/// (52b8060) it fills the card while the world loads: 85% and more at the
/// burst in runs 190 to 192, so one copy of 95 was made, the CPU looked
/// for shader writes in 600 to 720 MB a frame where it had been 30, and
/// the frame went from about 240 to 370-470 ms.
///
/// With the switch, the texture queue's rule (`resource::room`) counts the
/// part of [`card_limits`]' second number that no copy has taken yet as
/// used, and a copy may be made up to nine tenths of the budget: the room
/// it takes was kept for it. After the burst what is kept is what the
/// burst left of the limit (87 MB of 1,024 in run 189).
///
/// On by default from the build after run 199
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=0`: off, as before). Run 193 had it on and still made 31 copies of 95: the copies
/// and the world's render targets (+1,603 MB) arrive in the same first
/// world frame and raced for the 448 MB left under the line, and a copy
/// turned down is not asked for again (`lookup` asks once), while its room
/// went on being kept (616 MB to the end of the run). So now: the texture
/// queue also keeps room for the targets (`resource::targets_room_kept`),
/// a copy is made up to 97 hundredths of the budget (its room was kept),
/// and the room of a copy turned down is given up ([`CARD_REFUSED`]).
fn card_room_kept_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ROOM_FOR_BUFFERS").is_none_or(|v| v != "0"))
}

/// Title buffers big enough for a copy in the card's memory that were
/// turned down for want of room, since the start, and their bytes: their
/// copies stay in the PC's memory for as long as the title keeps the
/// buffers, so no room is kept for them any more.
static CARD_REFUSED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The bytes of the card's memory the texture queue leaves free for card
/// copies of title buffers not made yet ([`card_room_kept_on`]): 0 with
/// the switch off or without card copies.
pub(crate) fn card_room_kept() -> u64 {
    if !card_room_kept_on() || !cards() {
        return 0;
    }
    // Not more than such copies came to in any session, whatever they may
    // come to: on a card of 24 GB a quarter of its budget was kept for them,
    // 5 GB that never came (941 MB in 97 copies after fifteen minutes), and
    // no texture was made any more with 5 GB of the card free (session
    // play-1125-0127: 1,453 passes refused, the ground and people black).
    const SEEN: u64 = 1 << 30;
    card_limits().1.min(SEEN).saturating_sub(CARD_BYTES[0].load(Ordering::Relaxed) + CARD_REFUSED[1].load(Ordering::Relaxed))
}

/// The copies in the card's memory.
static CARDED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());

/// The copies in the card's memory whose `touched` was set since
/// [`card_dirty`] last took them (a copy may be on it twice). Before, each
/// submission looked at every copy (some 3,900 in the first gameplay area,
/// about 28 submissions a frame) to find the few dozen with changes.
static TOUCHED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());

/// `shadow`, just made with a card side, is noted among the copies in the
/// card's memory; the copies let go are dropped from the list once it has
/// doubled since that was last done.
fn carded(shadow: &Arc<Shadow>) {
    static KEPT: AtomicUsize = AtomicUsize::new(0);
    let Some(card) = &shadow.card else {
        return;
    };
    let _ = card.me.set(Arc::downgrade(shadow));
    let mut carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
    carded.push(Arc::downgrade(shadow));
    if carded.len() >= 2 * KEPT.load(Ordering::Relaxed).max(1024) {
        carded.retain(|weak| weak.strong_count() > 0);
        KEPT.store(carded.len(), Ordering::Relaxed);
    }
}

/// Since the last frame line: bytes copied to card sides and the ranges
/// they were; pieces compared on the card, pieces fetched and their
/// bytes; the waits for the card the fetches added and their microseconds.
pub(crate) static CARD_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

pub(crate) fn live_span_bytes() -> u64 {
    CARD_BYTES[0].load(Ordering::Relaxed)
        + WINDOW_CARD_BYTES.load(Ordering::Relaxed)
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed)
}

/// [`CARD_STATS`], taken; then the copies in the card's memory, their
/// bytes and their "before" twins' bytes.
pub(crate) fn card_stats() -> [u64; 10] {
    let mut out = [0u64; 10];
    for (i, stat) in CARD_STATS.iter().enumerate() {
        out[i] = stat.swap(0, Ordering::Relaxed);
    }
    out[7] = CARDED.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|w| w.strong_count() > 0).count() as u64;
    out[8] = CARD_BYTES[0].load(Ordering::Relaxed)
        + WINDOW_CARD_BYTES.load(Ordering::Relaxed)
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed);
    out[9] = CARD_BYTES[1].load(Ordering::Relaxed);
    out
}

/// The bytes of the hashes kept on the card for a copy of `size` bytes: 16
/// for each 64 KiB piece (a copy that does not start on a piece boundary
/// has one piece more).
pub(crate) fn card_hash_bytes(size: u64) -> u64 {
    (size / PIECE as u64 + 2) * 16
}

/// Where a copy's hashes on the card are, with their GPU virtual address:
/// a slice of a buffer shared with other copies' hashes (`class` is then the
/// slice's size class, and the slice goes back to [`HASH_POOL`] when the copy
/// is dropped), or a buffer of their own for hashes larger than a shared
/// buffer (`class` is `None`).
///
/// A copy's hashes are 16 bytes for each 64 KiB piece, a few hundred bytes
/// for most copies; pooling them into 4 MiB shared buffers avoids per-copy
/// committed buffer allocations, residency waits, and 64 KiB alignment waste.
struct Before {
    buffer: ID3D12Resource,
    gpu: u64,
    class: Option<usize>,
}

/// The shared buffers' size: one wait for residency per 4 MiB of hashes.
pub(crate) const HASH_BLOCK: u64 = 4 << 20;
/// The smallest slice; slices are powers of two from it up to a block, and
/// start on a multiple of it (root views take any 4-byte aligned address).
const HASH_SMALLEST: u64 = 256;

/// Slices of the shared buffers: those given back, by size class, and what
/// is left of the newest buffer (the buffer, the GPU virtual address of what
/// is left, and how many bytes).
struct HashPool {
    free: Vec<Vec<(ID3D12Resource, u64)>>,
    rest: Option<(ID3D12Resource, u64, u64)>,
    /// Shared buffers made since the start.
    blocks: u64,
}

static HASH_POOL: Mutex<HashPool> = Mutex::new(HashPool { free: Vec::new(), rest: None, blocks: 0 });

/// The size class of a slice for `bytes` of hashes, if a block holds it.
fn hash_class(bytes: u64) -> Option<usize> {
    let size = bytes.max(HASH_SMALLEST).next_power_of_two();
    (size <= HASH_BLOCK).then(|| (size / HASH_SMALLEST).trailing_zeros() as usize)
}

/// A slice for `bytes` of hashes: one given back, or cut from the newest
/// shared buffer, or from a new one made with `make` (bytes to buffer).
fn hash_take(bytes: u64, make: impl FnOnce(u64) -> Option<ID3D12Resource>) -> Option<Before> {
    let class = hash_class(bytes)?;
    let size = HASH_SMALLEST << class;
    let mut pool = HASH_POOL.lock().unwrap_or_else(|e| e.into_inner());
    if pool.free.len() <= class {
        pool.free.resize_with(class + 1, Vec::new);
    }
    if let Some((buffer, gpu)) = pool.free[class].pop() {
        return Some(Before { buffer, gpu, class: Some(class) });
    }
    if pool.rest.as_ref().is_none_or(|r| r.2 < size) {
        let buffer = make(HASH_BLOCK)?;
        // SAFETY: a live buffer just made.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        // What is left of the buffer before goes to the free lists, in the
        // largest slices it holds (each a multiple of its own size away
        // from the block's start, as every cut is).
        if let Some((old, mut at, mut left)) = pool.rest.replace((buffer, gpu, HASH_BLOCK)) {
            while left >= HASH_SMALLEST {
                let c = (63 - left.leading_zeros()) as usize - HASH_SMALLEST.trailing_zeros() as usize;
                let c = c.min(at.trailing_zeros() as usize - HASH_SMALLEST.trailing_zeros() as usize);
                if pool.free.len() <= c {
                    pool.free.resize_with(c + 1, Vec::new);
                }
                pool.free[c].push((old.clone(), at));
                at += HASH_SMALLEST << c;
                left -= HASH_SMALLEST << c;
            }
        }
        pool.blocks += 1;
    }
    let rest = pool.rest.as_mut()?;
    let (buffer, gpu) = (rest.0.clone(), rest.1);
    rest.1 += size;
    rest.2 -= size;
    Some(Before { buffer, gpu, class: Some(class) })
}

/// A slice of class `class` is free again (its copy was dropped, which is
/// after the card ran the last submission that used it).
fn hash_give(class: usize, buffer: ID3D12Resource, gpu: u64) {
    let mut pool = HASH_POOL.lock().unwrap_or_else(|e| e.into_inner());
    if pool.free.len() <= class {
        pool.free.resize_with(class + 1, Vec::new);
    }
    pool.free[class].push((buffer, gpu));
}

/// Shared buffers of hashes made since the start.
#[cfg(test)]
fn hash_blocks() -> u64 {
    HASH_POOL.lock().unwrap_or_else(|e| e.into_inner()).blocks
}

/// A buffer of `size` bytes in the card's memory for a title buffer's
/// copy, if the copy is to be there: [`cards`] is on, the size is within
/// [`card_limits`] and below 1 GiB (the compare counts in 32 bits), and the
/// host has what it takes (`Host::card_ready`).
fn card_for(size: u64) -> Option<ID3D12Resource> {
    let there = card_room_for(size);
    if there.is_some() || !card_all() || size >= 1 << 30 {
        return there;
    }
    // Two sides all the same, the card's in the PC's memory.
    let host = host()?;
    if !cards() || !host.card_ready() {
        return None;
    }
    let (buffer, _) = host.shared_buffer(size)?;
    CARD_BYTES[0].fetch_add(size, Ordering::Relaxed);
    Some(buffer)
}

/// Whether every title buffer's copy has two sides, however small
/// (`VICTORY_CARD_ALL=1`; off by default).
///
/// A copy with one side, in the PC's memory, is what the card reads while
/// our refreshes write it: a submission that is prepared changes it under
/// the ones in the air ahead of it. The title's CPU does not write what they
/// still read, but its own buffer copies are done by us at preparing
/// (`crate::host::send` has the order of those right for copies with two
/// sides), and so are the bytes put in beside shaders' writes.
fn card_all() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ALL").is_some_and(|v| v == "1"))
}

/// Card-copy VRAM threshold percentage for `budget`: `85%` on `<= 8 GiB` cards
/// (`<= 7500 MiB` DXGI budget), `92%` on `<= 9 GiB`, and `97%` (`80%` without
/// `card_room_kept_on`) on larger GPUs.
#[cfg(any(windows, test))]
fn card_copy_vram_percent(budget: u64, kept_on: bool) -> u64 {
    const SMALL_8G_CEILING: u64 = 7500 << 20;
    const SMALL_VRAM_CEILING: u64 = 9 << 30;
    if budget <= SMALL_8G_CEILING {
        85
    } else if budget <= SMALL_VRAM_CEILING {
        92
    } else if kept_on {
        97
    } else {
        80
    }
}

/// Shared card-copy VRAM headroom gate for [`card_room_for`] and [`wc_mapped_for`].
#[cfg(any(windows, test))]
fn card_copy_vram_fits(budget: u64, used: u64, size: u64, targets_kept: u64, kept_on: bool) -> bool {
    const SMALL_VRAM_CEILING: u64 = 9 << 30;
    let hundredths = card_copy_vram_percent(budget, kept_on);
    let reserved = if budget <= SMALL_VRAM_CEILING { targets_kept } else { 0 };
    used.saturating_add(size).saturating_add(reserved) <= budget / 100 * hundredths
}

/// [`card_for`] in the card's own memory.
fn card_room_for(size: u64) -> Option<ID3D12Resource> {
    if !cards() {
        return None;
    }
    let (least, most) = card_limits();
    if size < least || size >= 1 << 30 {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    crate::ahead::want_card();
    // Only while the card has room: with this copy on it, a fifth of the
    // budget the system gives us must still be free. Copies are made when
    // the world loads, before the textures fill the card; the texture
    // queue's own rule (`resource::room`: nine tenths of the budget) counts
    // them, so the card's use stays where it was and the textures' share
    // shrinks by the copies' bytes, at most `card_limits`' second number.
    // (With `card_room_kept_on` the texture queue kept this copy's room
    // free, and the copy may go up to the queue's own line.)
    let kept_on = card_room_kept_on();
    if let Some([budget, used, ..]) = host.video_memory()
        && !card_copy_vram_fits(
            budget,
            used,
            size,
            if budget <= (9 << 30) {
                crate::resource::targets_room_kept(Some(budget))
            } else {
                0
            },
            kept_on,
        )
    {
        let hundredths = card_copy_vram_percent(budget, kept_on);
        // Said, with the numbers it was decided by: run 193 made 31 copies
        // of 95 and no line named the others. The first 64, then every
        // 32nd.
        let n = CARD_REFUSED[0].fetch_add(1, Ordering::Relaxed) + 1;
        let bytes = CARD_REFUSED[1].fetch_add(size, Ordering::Relaxed) + size;
        if n <= 64 || n.is_multiple_of(32) {
            tracing::info!(
                "no card copy for a title buffer of {} KiB: the card has {} MB in use of a budget of {} MB and a copy is made up to \
                 {} MB; the copies made hold {} MB of at most {} MB; {} buffers turned down so far ({} MB), frame {}",
                size >> 10,
                used >> 20,
                budget >> 20,
                (budget / 100 * hundredths) >> 20,
                CARD_BYTES[0].load(Ordering::Relaxed) >> 20,
                most >> 20,
                n,
                bytes >> 20,
                crate::frame::current()
            );
        }
        return None;
    }
    if CARD_BYTES[0].fetch_add(size, Ordering::Relaxed) + size > most {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    // (one made ahead, if it is of that size and one is in store: `crate::ahead`)
    let ahead = if size == crate::ahead::SIZE { crate::ahead::card() } else { None };
    let buffer = ahead.or_else(|| host.uav_buffer(size));
    if buffer.is_none() {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}

/// The most bytes of windows outside buffers whose copies go to the card's
/// memory (`VICTORY_CARD_WINDOWS_MB`; 0, the default, none).
///
/// Windows are two thirds of the PC memory the card shares (run 104: 861
/// windows, 3,552 MB of 5,400), and every draw that takes vertices, indices
/// or constants from the title's own allocator reads them over the bus.
/// Shaders write none of them (run 91: "0.0 MB compared in 0 ranges of
/// windows"), so a window on the card needs only what a card copy has
/// already: the CPU's side takes title memory as before, and what changed
/// in it goes up before each submission. No hashes, no compare, no fetch,
/// unless a shader does declare a write to it one day.
///
/// A window goes to the card while there is room under this number and
/// while a fifth of the card's budget is free, as title buffers do
/// (`card_for`): textures keep their room, and once they have filled the
/// card later windows stay where they are. The CPU's side stays in the PC's
/// memory, so the memory shared with the card does not shrink by this
/// alone; what moves is what shaders read.
///
/// Unset, it follows the card's budget ([`default_window_card_mb`]).
fn window_card_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        let asked = std::env::var("VICTORY_CARD_WINDOWS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        let budget = || crate::host::host().and_then(|h| h.video_memory()).map(|[budget, ..]| budget);
        let mb = asked.unwrap_or_else(|| default_window_card_mb(budget()));
        tracing::info!(window_card_mb = mb, asked = asked.is_some(), "card room for windows");
        mb << 20
    })
}

/// The default of [`window_card_most`], in MiB, from the card's budget in
/// bytes: none when it is not known; 9% of it, at most 1024 MiB, from 8 GiB
/// on. 1024 on an RTX 4070 SUPER (budget 11,229 MB), with the copies of title
/// buffers at 2048 ([`default_card_limits_mb`]), moved the reads of the
/// title's allocator off the bus: the release build's gameplay went from
/// 3 to 21-25 fps (2026-11-26, log coolfox-20261126-140546).
fn default_window_card_mb(local_vram_budget: Option<u64>) -> u64 {
    match local_vram_budget.map(|b| b >> 20) {
        Some(mb) if mb >= 8 * 1024 => (mb * 9 / 100).min(1024),
        _ => 0,
    }
}

/// Bytes alive of windows' card sides ([`window_card_most`]).
static WINDOW_CARD_BYTES: AtomicU64 = AtomicU64::new(0);
/// Bytes alive of card-side buffers allocated by [`by_address`].
static BY_ADDRESS_USED: AtomicU64 = AtomicU64::new(0);

/// A buffer in the card's memory for a window of `size` bytes, if it is to
/// be there ([`window_card_most`]).
fn window_card_for(size: u64) -> Option<ID3D12Resource> {
    let there = window_room_for(size);
    if there.is_some() || !windows_own() || !cards() {
        return there;
    }
    // Two sides all the same, the card's in the PC's memory.
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    let (buffer, _) = host.shared_buffer(size)?;
    WINDOW_CARD_BYTES.fetch_add(size, Ordering::Relaxed);
    Some(buffer)
}

/// The most bytes of windows outside buffers that lie in the card's memory
/// and are filled by the CPU through the bus (`VICTORY_WINDOWS_BAR_MB`; 0, the
/// default, none): one buffer (`D3D12_HEAP_TYPE_GPU_UPLOAD`), no CPU's side, no
/// copy to send and no list of changes, unlike [`window_card_most`]. The CPU
/// only writes them, as no shader is declared to write a window; if one were,
/// its snapshot and compare would read through the bus, right but slow. In a
/// captured frame the lists take 26 ms of the card instead of 29, the frame 32
/// instead of 36; filling them costs the CPU what it did.
///
/// Windows go there while a fifth of the card's budget is free, as with
/// [`window_room_for`], which this comes before.
fn window_mapped_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_WINDOWS_BAR_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0) << 20
    })
}

/// Bytes alive of windows in card memory the CPU maps.
static WINDOW_MAPPED_BYTES: AtomicU64 = AtomicU64::new(0);

/// A buffer for a window of `size` bytes in card memory the CPU maps, if it is
/// to be there ([`window_mapped_most`]).
fn window_mapped_for(size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let most = window_mapped_most();
    if most == 0 {
        return None;
    }
    let host = host()?;
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 10 * 8
    {
        return None;
    }
    if WINDOW_MAPPED_BYTES.fetch_add(size, Ordering::Relaxed) + size > most {
        WINDOW_MAPPED_BYTES.fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let made = host.mapped_card_buffer(size, true);
    if made.is_none() {
        WINDOW_MAPPED_BYTES.fetch_sub(size, Ordering::Relaxed);
    }
    made
}

/// Whether windows outside buffers have two sides too, so that submissions
/// in the air read the bytes they were prepared with (`VICTORY_WINDOWS_OWN=1`;
/// off by default: it takes the windows' bytes again, 3.3 GB in capture
/// replay2, and what changes in them under submissions in the air is what the
/// title's CPU writes, which it does not while they read it).
fn windows_own() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOWS_OWN").is_some_and(|v| v == "1"))
}

/// [`window_card_for`] in the card's own memory.
fn window_room_for(size: u64) -> Option<ID3D12Resource> {
    let most = window_card_most();
    if most == 0 || !cards() {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 10 * 8
    {
        return None;
    }
    if WINDOW_CARD_BYTES.fetch_add(size, Ordering::Relaxed) + size > most {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let buffer = host.uav_buffer(size);
    if buffer.is_none() {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}

/// What went up, by send: its number, and the offsets, in order and joined
/// (a refresh sends thousands of runs of a few words).
#[derive(Default)]
struct SentRuns(Vec<(u64, Arc<Vec<(usize, usize)>>)>);

impl SentRuns {
    #[cfg(test)]
    fn note(&mut self, number: u64, ranges: Vec<(usize, usize)>) {
        self.note_joined(number, Arc::new(joined(ranges)));
    }

    /// `ranges` are in order and joined.
    fn note_joined(&mut self, number: u64, ranges: Arc<Vec<(usize, usize)>>) {
        if ranges.is_empty() {
            return;
        }
        match self.0.iter_mut().find(|s| s.0 == number) {
            Some((_, all)) => {
                let mut combined = Vec::with_capacity(all.len() + ranges.len());
                combined.extend_from_slice(all);
                combined.extend_from_slice(&ranges);
                *all = Arc::new(joined(combined));
            }
            None => self.0.push((number, ranges)),
        }
    }

    /// Sends up to `number` are of no use any more.
    fn forget(&mut self, number: u64) {
        self.0.retain(|s| s.0 > number);
    }

    /// Adds to `out` what sends after `number` took of `[from, to)`.
    fn near(&self, number: u64, from: usize, to: usize, out: &mut Vec<(usize, usize)>) {
        for (_, ranges) in self.0.iter().filter(|s| s.0 > number) {
            let first = ranges.partition_point(|r| r.1 <= from);
            out.extend(ranges[first..].iter().take_while(|r| r.0 < to).copied());
        }
    }

    #[cfg(test)]
    fn of(all: &[(usize, usize, u64)]) -> SentRuns {
        let mut sent = SentRuns::default();
        for &(a, b, number) in all {
            sent.note(number, vec![(a, b)]);
        }
        sent
    }
}

/// The copies in the card's memory whose CPU side changed since they were
/// last asked: each with the changed offsets, in order and joined where
/// they touch. The ranges are taken: the caller copies them to the card's
/// side (`Host::card_before`).
///
/// With [`relay`], `sent_as` is the number of the send that takes them
/// (`crate::host`'s order of the queue): each range is noted with it, in
/// the same lock that took it, so that a merge of pieces fetched before
/// that send knows the card did not hold these bytes yet
/// ([`Shadow::card_merge_relay`]). Notes of sends that every fetch still to
/// be merged came after are dropped.
pub(crate) fn card_dirty(sent_as: u64) -> Vec<(Arc<Shadow>, Arc<Vec<(usize, usize)>>)> {
    let mut out: Vec<(Arc<Shadow>, Arc<Vec<(usize, usize)>>)> = Vec::new();
    let mut touched = std::mem::take(&mut *TOUCHED.lock().unwrap_or_else(|e| e.into_inner()));
    touched.sort_unstable_by_key(|weak| weak.as_ptr() as usize);
    touched.dedup_by(|a, b| a.ptr_eq(b));
    let fetched = RELAY_FETCHED.load(Ordering::Acquire);
    for weak in touched {
        let Some(shadow) = weak.upgrade() else {
            continue;
        };
        let ranges = shadow
            .card
            .as_ref()
            .filter(|c| c.touched.swap(false, Ordering::AcqRel))
            .map(|c| {
                let mut dirty = c.dirty.lock().unwrap_or_else(|e| e.into_inner());
                let ranges = Arc::new(joined(std::mem::take(&mut *dirty)));
                if relay() {
                    let mut sent = c.sent.lock().unwrap_or_else(|e| e.into_inner());
                    sent.forget(fetched);
                    sent.note_joined(sent_as, Arc::clone(&ranges));
                }
                ranges
            });
        if let Some(ranges) = ranges
            && !ranges.is_empty()
        {
            out.push((shadow, ranges));
        }
    }
    out
}

/// Diagnostics (`crate::host::upcheck`, nothing in the air): copies whose
/// pages the write watch and the guards hold for unchanged since they were
/// taken, compared with title memory, `most` bytes a call in turn. `say` gets
/// the copy, the title address of a page that is not the same, the words that
/// differ and the first of them (its address, the copy's value, title
/// memory's). Returns the bytes compared.
pub(crate) fn stale_pages(most: usize, say: &mut dyn FnMut(&Shadow, usize, usize, (usize, u32, u32))) -> usize {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let mut all: Vec<Arc<Shadow>> = buffers_read().map.values().filter_map(|e| e.shadow.clone()).collect();
    all.extend(LOOSE.read().values().cloned());
    all.retain(|s| s.place.is_none() && s.watched.load(Ordering::Relaxed) == 1);
    all.sort_by_key(|s| s.id);
    let next = NEXT.load(Ordering::Relaxed);
    let turn = all.partition_point(|s| s.id < next);
    let mut done = 0;
    let mut title = vec![0u8; PAGE];
    for shadow in all[turn..].iter().chain(&all[..turn]) {
        if done >= most {
            NEXT.store(shadow.id, Ordering::Relaxed);
            break;
        }
        let (start, end) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
        // (What it finds written stays noted for the next refresh.)
        let Some((_, written)) = crate::watch::writes(start, end, true) else {
            continue;
        };
        let written: std::collections::HashMap<usize, u64> = written.into_iter().collect();
        let copied: Vec<u64> = shadow.copied.iter().map(|a| a.load(Ordering::Acquire)).collect();
        for (i, &at) in copied.iter().enumerate() {
            let page = start / PAGE + i;
            if at == 0 || written.get(&page).is_some_and(|&w| w > at) {
                continue;
            }
            let (lo, hi) = ((page * PAGE).max(start), ((page + 1) * PAGE).min(end));
            let title = &mut title[..hi - lo];
            if !crate::host::read_into(lo as *const u8, title) {
                continue;
            }
            done += hi - lo;
            // SAFETY: inside the mapping; nothing is in the air and the
            // submission lock is held.
            let held_buf;
            let held = if let Some(card) = &shadow.card
                && !card.staging.range_committed(lo - start, hi - start)
            {
                held_buf = shadow.card_held(lo - start, hi - lo);
                held_buf.as_slice()
            } else {
                unsafe { std::slice::from_raw_parts(shadow.data.add(lo - start).cast_const(), hi - lo) }
            };
            if held == title {
                continue;
            }
            let word = |b: &[u8], k: usize| u32::from_le_bytes([b[k], b[k + 1], b[k + 2], b[k + 3]]);
            let differ: Vec<usize> = (0..(hi - lo) & !3).step_by(4).filter(|&k| word(held, k) != word(title, k)).collect();
            // Written meanwhile: not stale, and the next refresh sees it.
            let again = crate::watch::writes(lo, hi, true).is_none_or(|(_, w)| w.iter().any(|&(p, w)| p == page && w > at));
            if let Some(&k) = differ.first()
                && !again
            {
                say(shadow, lo, differ.len(), (lo + k, word(held, k), word(title, k)));
            }
        }
    }
    done
}

/// Copies of memory (from, to, bytes: apart), on several threads if they are
/// many.
pub(crate) fn copy_all(copies: Vec<(usize, usize, usize)>) {
    let bytes: usize = copies.iter().map(|c| c.2).sum();
    if bytes > 4 << 20 {
        wide(copy_jobs(copies, false));
        return;
    }
    for (src, dst, len) in copies {
        // SAFETY: the caller's ranges.
        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
    }
}

/// A title buffer copy was done on the CPU into `[dst, dst + len)`: all of it
/// goes up to the copies in the card's memory that hold it, whether their
/// CPU side held the same before or not. Left out is what shaders in the air
/// may be writing (such a copy waits for them, or is done on the card).
pub(crate) fn send_copied(dst: usize, len: usize) {
    for shadow in carded_copies() {
        let (start, end) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
        let (from, to) = (dst.max(start), (dst + len).min(end));
        if from >= to {
            continue;
        }
        let busy: Vec<(usize, usize)> =
            shadow.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().copied().filter(|&(a, b)| a < to && b > from).collect();
        for (a, b) in outside(from, to, busy) {
            shadow.copy(a, b);
        }
    }
}

/// The copies in the card's memory (diagnostics: `crate::host::upcheck`).
pub(crate) fn carded_copies() -> Vec<Arc<Shadow>> {
    CARDED.lock().unwrap_or_else(|e| e.into_inner()).iter().filter_map(std::sync::Weak::upgrade).collect()
}

/// Ranges in order, those that overlap or touch as one (compacted in place).
fn joined(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    if ranges.len() > 1 && !ranges.windows(2).all(|w| w[0].0 <= w[1].0) {
        // (The sort that finds what is in order already: they come as a few
        // stretches of tens of thousands in order, put behind one another.)
        ranges.sort();
    }
    let mut write = 0usize;
    for read in 0..ranges.len() {
        let (from, to) = ranges[read];
        if write > 0 && from <= ranges[write - 1].1 {
            ranges[write - 1].1 = ranges[write - 1].1.max(to);
        } else {
            ranges[write] = (from, to);
            write += 1;
        }
    }
    ranges.truncate(write);
    ranges
}

/// Runs of pieces to hash again (`Host::card_before`), those that overlap
/// or touch as one, in order: every piece of `runs` is in the result once
/// and no other piece is. Ranges sent up lie close together (514 a frame
/// for 87 MB in run 102), and each had a pass of its own over its pieces,
/// so a piece that held several ranges was hashed once for each.
pub(crate) fn joined_piece_runs(mut runs: Vec<CardSpan>) -> Vec<CardSpan> {
    runs.sort_unstable_by_key(|r| r.first);
    let mut out: Vec<CardSpan> = Vec::new();
    for run in runs {
        match out.last_mut() {
            Some(last) if run.first <= last.first + last.pieces => {
                last.pieces = last.pieces.max(run.first + run.pieces - last.first);
                last.to = last.to.max(run.to);
            }
            _ => out.push(run),
        }
    }
    out
}

/// A declared range of a copy in the card's memory, as the compare on the
/// card takes it: its offsets in the copy, its first 64 KiB piece (pieces
/// are cut at multiples of 64 KiB of title memory; piece 0 holds offset
/// 0), how many pieces hold it, and where the copy starts in piece 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardSpan {
    pub(crate) from: u32,
    pub(crate) to: u32,
    pub(crate) first: u32,
    pub(crate) pieces: u32,
    pub(crate) skew: u32,
}

/// [`CardSpan`] for offsets `[from, to)` (`from < to`) of a copy of title
/// memory from `start` on.
fn card_span_of(start: usize, from: usize, to: usize) -> CardSpan {
    let pieces = pieces_of(start, from, to);
    CardSpan {
        from: from as u32,
        to: to as u32,
        first: pieces.start as u32,
        pieces: pieces.len() as u32,
        skew: (start % PIECE) as u32,
    }
}

/// The offsets of piece `i` of `span` that lie in the span, for a copy of
/// `len` bytes of title memory from `start` on: what is fetched and merged
/// of a piece the compare found differing.
fn card_piece_of(start: usize, len: usize, span: &CardSpan, i: u32) -> (usize, usize) {
    let (lo, hi) = piece_at(start, len, (span.first + i) as usize);
    (lo.max(span.from as usize), hi.min(span.to as usize))
}

/// The offsets [`Shadow::card_hashed`] gives, for a card's buffer of `size`
/// bytes for title memory from `start` on.
fn card_hashed_of(start: usize, size: usize, piece: usize) -> (usize, usize) {
    let (lo, hi) = piece_at(start, size, piece);
    (lo & !15, hi.next_multiple_of(16))
}

/// Pieces of `ranges` as sorted disjoint runs (`from`/`to` are piece-aligned
/// bounds, used by sync rehash passes).
fn card_piece_runs_of(start: usize, len: usize, ranges: &[(usize, usize)]) -> Vec<CardSpan> {
    if ranges.is_empty() || len == 0 {
        return Vec::new();
    }
    let first_base = start / PIECE;
    let total_pieces = (start + len - 1) / PIECE - first_base + 1;
    let words = total_pieces.div_ceil(64);
    let mut bits = vec![0u64; words];
    for &(a, b) in ranges {
        let to = b.min(len);
        if to == 0 {
            continue;
        }
        let from = a.min(to - 1);
        let p0 = (start + from) / PIECE - first_base;
        let p1 = (start + to - 1) / PIECE - first_base;
        if p0 == p1 {
            bits[p0 / 64] |= 1u64 << (p0 & 63);
        } else {
            let w0 = p0 / 64;
            let w1 = p1 / 64;
            if w0 == w1 {
                let count = p1 - p0 + 1;
                let mask = if count == 64 { u64::MAX } else { ((1u64 << count) - 1) << (p0 & 63) };
                bits[w0] |= mask;
            } else {
                bits[w0] |= u64::MAX << (p0 & 63);
                for w in &mut bits[w0 + 1..w1] {
                    *w = u64::MAX;
                }
                let tail = (p1 & 63) + 1;
                bits[w1] |= if tail == 64 { u64::MAX } else { (1u64 << tail) - 1 };
            }
        }
    }
    let skew = (start % PIECE) as u32;
    let mut out = Vec::new();
    let mut run_start: Option<usize> = None;
    let emit = |out: &mut Vec<CardSpan>, s: usize, end: usize| {
        let (lo, _) = piece_at(start, len, s);
        let (_, hi) = piece_at(start, len, end - 1);
        out.push(CardSpan {
            from: lo as u32,
            to: hi as u32,
            first: s as u32,
            pieces: (end - s) as u32,
            skew,
        });
    };
    for (wi, &word) in bits.iter().enumerate() {
        let base = wi * 64;
        if word == 0 {
            if let Some(s) = run_start.take() {
                emit(&mut out, s, base);
            }
            continue;
        }
        if word == u64::MAX {
            if run_start.is_none() {
                run_start = Some(base);
            }
            continue;
        }
        let mut rem = word;
        while rem != 0 {
            let tz = rem.trailing_zeros() as usize;
            let ones = (rem >> tz).trailing_ones() as usize;
            let seg_lo = base + tz;
            let seg_hi = seg_lo + ones;
            match run_start {
                Some(s) if seg_lo == base => {
                    if seg_hi < base + 64 {
                        emit(&mut out, s, seg_hi);
                        run_start = None;
                    }
                }
                Some(s) => {
                    emit(&mut out, s, base);
                    if seg_hi == base + 64 {
                        run_start = Some(seg_lo);
                    } else {
                        emit(&mut out, seg_lo, seg_hi);
                        run_start = None;
                    }
                }
                None => {
                    if seg_hi == base + 64 {
                        run_start = Some(seg_lo);
                    } else {
                        emit(&mut out, seg_lo, seg_hi);
                    }
                }
            }
            if tz + ones >= 64 {
                break;
            }
            rem &= u64::MAX << (tz + ones);
        }
    }
    if let Some(s) = run_start {
        emit(&mut out, s, total_pieces);
    }
    out
}

#[cfg(test)]
mod card_tests {
    use super::{CardSpan, PIECE, card_hashed_of, card_piece_of, card_piece_runs_of, card_span_of, joined, joined_piece_runs};

    #[test]
    fn card_piece_runs_bitset_matches_joined_piece_runs() {
        let check = |start: usize, len: usize, ranges: &[(usize, usize)]| {
            let want: Vec<(u32, u32)> = joined_piece_runs(
                ranges
                    .iter()
                    .filter_map(|&(a, b)| {
                        let to = b.min(len);
                        (to > 0).then(|| card_span_of(start, a.min(to - 1), to))
                    })
                    .collect(),
            )
            .into_iter()
            .map(|s| (s.first, s.pieces))
            .collect();
            let got: Vec<(u32, u32)> = card_piece_runs_of(start, len, ranges)
                .into_iter()
                .map(|s| (s.first, s.pieces))
                .collect();
            assert_eq!(got, want, "start={start:#x} len={len:#x} ranges={ranges:?}");
        };

        let start = 0x1000_1234usize;
        let len = PIECE * 200 + 777;
        check(
            start,
            len,
            &[
                (0, 16),
                (PIECE * 63 - 10, PIECE * 65 + 20),
                (PIECE * 66, PIECE * 135),
                (PIECE * 199, len + 1024),
                (PIECE * 3, PIECE * 3 + 4),
                (PIECE * 4, PIECE * 4 + 4),
                (PIECE * 3 + 12, PIECE * 3 + 16),
            ],
        );
        assert!(card_piece_runs_of(start, len, &[]).is_empty());
        assert!(card_piece_runs_of(start, 0, &[(0, 16)]).is_empty());
        assert!(card_piece_runs_of(start, len, &[(0, 0), (16, 0)]).is_empty());

        check(0x2000_0000, PIECE * 128, &[(0, PIECE * 64), (PIECE * 127, PIECE * 128)]);
        check(0x2000_0000, PIECE * 64, &[(0, PIECE * 64)]);
        check(0x2000_0000, PIECE * 64, &[(PIECE * 10, PIECE * 5), (PIECE * 90, PIECE * 99), (0, 0)]);

        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng as usize
        };
        for &(s, l) in &[
            (0x1000_0000usize, PIECE * 64),
            (0x1000_0000, PIECE * 128),
            (0x1000_1234, PIECE * 127 + 1),
            (0x1000_fff0, PIECE * 193 + 33),
            (0x0, PIECE * 3),
        ] {
            for _ in 0..32 {
                let n = next() % 24;
                let mut ranges = Vec::with_capacity(n);
                for _ in 0..n {
                    let a = next() % (l + PIECE * 2);
                    let b = match next() % 6 {
                        0 => a.saturating_add(next() % (PIECE * 80) + 1),
                        1 => next() % (l + PIECE * 2) + 1,
                        _ => a.saturating_add(next() % (PIECE * 3) + 1),
                    };
                    ranges.push((a, b));
                }
                check(s, l, &ranges);
            }
        }
    }

    /// Joined runs hold every piece of the runs given, once, and no other.
    #[test]
    fn piece_runs_join_without_losing_or_adding_pieces() {
        let run = |first: u32, pieces: u32| CardSpan {
            from: first * 65536,
            to: (first + pieces) * 65536,
            first,
            pieces,
            skew: 7,
        };
        let runs = vec![run(40, 1), run(3, 2), run(4, 1), run(5, 3), run(40, 1), run(9, 1), run(41, 2), run(100, 1)];
        let mut wanted: Vec<u32> = runs.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        wanted.sort_unstable();
        wanted.dedup();
        let joined = joined_piece_runs(runs);
        let got: Vec<u32> = joined.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        assert_eq!(got, wanted);
        assert_eq!(joined.iter().map(|r| (r.first, r.pieces)).collect::<Vec<_>>(), [(3, 5), (9, 1), (40, 3), (100, 1)]);
        assert!(joined.iter().all(|r| r.skew == 7));
        assert!(joined_piece_runs(Vec::new()).is_empty());
    }

    /// The offsets the compare's shader takes for a piece (`CARD_COMPARE`
    /// in host.rs), before it widens them to 16 bytes.
    fn shader_piece(span: &CardSpan, i: u32) -> (u32, u32) {
        let piece = span.first + i;
        let lo = piece * 65536;
        let lo = if lo > span.skew { lo - span.skew } else { 0 };
        let hi = (piece + 1) * 65536 - span.skew;
        (lo.max(span.from), hi.min(span.to))
    }

    /// The pieces of a span cover it without gaps, and the shader's
    /// arithmetic names the same bytes as ours.
    #[test]
    fn the_shader_and_the_merge_cut_the_same_pieces() {
        for start in [0usize, 4096, PIECE - 16, PIECE, 3 * PIECE + 0x1f00, 0xd_b790_df00] {
            let len = 5 * PIECE + 4096;
            for (from, to) in [(0, len), (0, 1), (16, PIECE), (PIECE - 4, PIECE + 4), (2 * PIECE, len), (12345, 4 * PIECE + 7)] {
                let span = card_span_of(start, from, to);
                let mut at = from;
                for i in 0..span.pieces {
                    let (lo, hi) = card_piece_of(start, len, &span, i);
                    assert_eq!(lo, at, "{start:#x} {from} {to} piece {i}");
                    assert!(hi > lo && hi - lo <= PIECE);
                    assert_eq!(shader_piece(&span, i), (lo as u32, hi as u32), "{start:#x} {from} {to} piece {i}");
                    at = hi;
                }
                assert_eq!(at, to, "{start:#x} {from} {to}");
            }
        }
    }

    /// Changed ranges are joined where they overlap or touch, and only there.
    /// What is fetched of a piece to hash it is what the shader hashes.
    #[test]
    fn a_piece_is_hashed_here_as_on_the_card() {
        for start in [0usize, 0x10_0000, 0xd_5edb_c780, 0x12_3456_7008] {
            for size in [1usize << 16, 5 << 16, 0x20_0000] {
                let span = card_span_of(start, 0, size);
                for i in 0..span.pieces {
                    // As `CARD_COMPARE` has it.
                    let (piece, skew, size) = (span.first + i, span.skew, size as u32);
                    let lo = (piece * 65536).saturating_sub(skew);
                    let hi = ((piece + 1) * 65536 - skew).min(size);
                    let shader = (lo & !15, (hi + 15) & !15);
                    let here = card_hashed_of(start, size as usize, piece as usize);
                    assert_eq!((here.0 as u32, here.1 as u32), shader, "start {start:#x} size {size:#x} piece {piece}");
                }
            }
        }
    }

    #[test]
    fn ranges_join_where_they_touch() {
        assert_eq!(joined(vec![(8, 12), (0, 4), (4, 6), (10, 20), (30, 31)]), [(0, 6), (8, 20), (30, 31)]);
        assert!(joined(Vec::new()).is_empty());
    }
}

/// Whether the copy-back of what shaders wrote runs on a thread of its own,
/// beside the submitting thread and outside the submission lock
/// (`VICTORY_RELAY=1` or `2`; off by default; not with kept snapshots,
/// [`keeps`]). `crate::host::relay` says what it does; here it changes
/// what a copy keeps:
///
/// - the ranges shaders may be writing are counted per submission
///   ([`Flights`]): a range two flights declared stays closed to refreshes
///   until both have been copied back;
/// - the merge of what the card wrote never stores into memory the card
///   may be writing ([`merge_piece`]): what it learns goes into title
///   memory and into the copy's reference (the snapshot, or the CPU's side
///   of a copy in the card's memory), under that reference's lock;
/// - what goes up to a copy in the card's memory is numbered
///   ([`card_dirty`]), so that a merge can tell the title's bytes the card
///   had not received from bytes the card wrote.
pub(crate) fn relay() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default (stage 2, `crate::host::relay_exact`); `VICTORY_RELAY=0`
    // turns it off, `=1` asks for the first stage.
    // The crate's own tests run without it unless they ask: several of
    // them look at title memory right after a submission, which the
    // relay's landing thread may still be writing.
    *ON.get_or_init(|| std::env::var("VICTORY_RELAY").map_or(!cfg!(test), |v| v == "1" || v == "2") && !keeps())
}

/// The submission being prepared (its number among those started): what
/// [`Shadow::writing`] counts a declared range for ([`Flights`]).
static PREPARED: AtomicU64 = AtomicU64::new(0);

/// A submission's preparing begins (`crate::host`, under the submission
/// lock).
pub(crate) fn preparing(number: u64) {
    PREPARED.store(number, Ordering::Relaxed);
}

/// With [`relay`]: the number of the last send of changed ranges to the
/// card (`crate::host`'s order of the queue) that every fetch still to be
/// merged came after. Notes of sends up to it are of no use any more.
static RELAY_FETCHED: AtomicU64 = AtomicU64::new(0);

/// A fetch sent after send `number` is the oldest one that may still be
/// merged ([`RELAY_FETCHED`]).
pub(crate) fn relay_fetched(number: u64) {
    RELAY_FETCHED.fetch_max(number, Ordering::AcqRel);
}

/// With [`relay`]: how many submissions that are not copied back yet
/// declared each range shaders may be writing (range, count, the last
/// submission that declared it).
///
/// Without it a range declared by two flights was one entry, and the end
/// of the first flight's copy-back removed it while the second was still
/// writing: the next refresh would have put title bytes over what the
/// second flight's shaders were writing.
#[derive(Default)]
struct Flights(std::collections::HashMap<(usize, usize), (u32, u64)>);

impl Flights {
    /// Submission `number` declares `range`: counted once for it, however
    /// often it declares it.
    fn declare(&mut self, range: (usize, usize), number: u64) {
        let f = self.0.entry(range).or_insert((0, number));
        if f.0 == 0 || f.1 != number {
            *f = (f.0 + 1, number);
        }
    }

    /// One submission that declared `ranges` (each once) is copied back:
    /// the ranges no other submission still holds, in order.
    fn done(&mut self, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut free = Vec::new();
        for range in ranges {
            match self.0.get_mut(range) {
                Some(f) if f.0 > 1 => f.0 -= 1,
                Some(_) => {
                    self.0.remove(range);
                    free.push(*range);
                }
                // Not counted (declared before anything counted): free.
                None => free.push(*range),
            }
        }
        free.sort_unstable();
        free
    }
}

/// The relay's merge of a stretch of a copy ([`relay`]). `now` is what the
/// card's memory holds, read once; `held` is the copy's reference for the
/// stretch (its snapshot, or the CPU's side of a copy in the card's
/// memory): what the card's memory held when it was last looked at;
/// `title` is title memory as just read. Every byte the card changed
/// (`now` differs from `held`) goes into `title` and into `held`; every
/// other byte of both stays as it is, so a byte the title wrote and the
/// card did not keeps the title's value. Whether `title` changed.
///
/// Nothing is stored into `now`'s source: the card may be writing it for a
/// later flight at this moment, and a store there, even of the value just
/// read, could undo that write. (The merge of a waited-for submission
/// stores every byte of a differing stretch back into the copy.)
fn merge_piece(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
    let mut differs = 0u8;
    for ((n, h), t) in now.iter().zip(held.iter_mut()).zip(title.iter_mut()) {
        let wrote = if *n != *h { 0xffu8 } else { 0 };
        let merged = (*t & !wrote) | (*n & wrote);
        differs |= merged ^ *t;
        *t = merged;
        *h = (*h & !wrote) | (*n & wrote);
    }
    differs != 0
}

/// `[from, to)` without the ranges of `skip`, in order.
fn outside(from: usize, to: usize, mut skip: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    skip.sort_unstable();
    let mut out = Vec::new();
    let mut at = from;
    for (a, b) in skip {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
    }
    if at < to {
        out.push((at, to));
    }
    out
}

#[cfg(test)]
mod relay_tests {
    use super::{Flights, changed_runs, merge_piece, outside};

    /// A range two flights declared is free only when both are done, in
    /// either order; a submission that declares it many times counts once.
    #[test]
    fn a_range_stays_closed_until_every_flight_that_declared_it_is_done() {
        let (a, b) = ((0x1000, 0x2000), (0x1800, 0x3000));
        let mut flights = Flights::default();
        for _ in 0..3 {
            flights.declare(a, 7);
        }
        flights.declare(b, 7);
        flights.declare(a, 8);
        // Flight 7 lands: `a` is still flight 8's, `b` was only flight 7's.
        assert_eq!(flights.done(&[a, b]), vec![b]);
        // Declared again meanwhile by a third.
        flights.declare(a, 9);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        assert!(flights.0.is_empty());
        // The later flight first: the same.
        flights.declare(a, 1);
        flights.declare(a, 2);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        // A range never counted is free at once.
        assert_eq!(flights.done(&[b]), vec![b]);
    }

    /// The merge moves exactly the bytes the card changed, into title
    /// memory and into the reference, and stores nothing else.
    #[test]
    fn the_merge_stores_only_what_the_card_changed() {
        let held0: Vec<u8> = (0..200u32).map(|i| (i * 5 + 1) as u8).collect();
        let mut now = held0.clone();
        for at in [0usize, 3, 4, 5, 64, 199] {
            now[at] ^= 0x33;
        }
        // The title wrote other bytes meanwhile, and one the card wrote too.
        let mut title = held0.clone();
        for at in [1usize, 5, 100] {
            title[at] = 0xee;
        }
        let title0 = title.clone();
        let mut held = held0.clone();
        assert!(merge_piece(&now, &mut held, &mut title));
        for at in 0..200 {
            if now[at] != held0[at] {
                assert_eq!((title[at], held[at]), (now[at], now[at]), "the card's byte at {at}");
            } else {
                assert_eq!((title[at], held[at]), (title0[at], held0[at]), "untouched at {at}");
            }
        }
        // Again with nothing new: nothing changes and nothing is reported.
        let (title1, held1) = (title.clone(), held.clone());
        assert!(!merge_piece(&now, &mut held, &mut title));
        assert_eq!((title, held), (title1, held1));
    }

    #[test]
    fn ranges_are_cut_out() {
        assert_eq!(outside(10, 50, vec![]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(0, 10), (50, 60)]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(30, 35), (0, 12), (34, 40), (48, 99)]), vec![(12, 30), (40, 48)]);
        assert_eq!(outside(10, 50, vec![(0, 99)]), vec![]);
    }

    /// A model of a copy in the PC's memory under the relay: the card
    /// writes `copy` directly; `snap` is the snapshot; `title` is title
    /// memory. Flight A and flight B declare overlapping ranges and both
    /// are in the air; the title's CPU writes in between and its bytes are
    /// put in beside the flights' (`merge_under_writes`: into the copy and
    /// the snapshot); A lands while B is still writing; then B lands.
    #[test]
    fn two_flights_overlapping_ranges_and_a_cpu_write_in_between() {
        const N: usize = 64;
        let base: Vec<u8> = (0..N as u32).map(|i| i as u8).collect();
        let (mut copy, mut title) = (base.clone(), base.clone());
        // A declares [0, 40), B declares [24, 64): each byte's snapshot is
        // taken when the first range that holds it is declared.
        let (a, b) = ((0usize, 40usize), (24usize, 64usize));
        let mut snap = base.clone();
        // The card runs A: writes 4..12 and 30..34.
        for at in (4..12).chain(30..34) {
            copy[at] = 0xa0;
        }
        // The title's CPU writes 8..10 (over A's bytes), 20 and 50, after
        // A's refresh: the next submission's preparing finds them against
        // the snapshot and puts them in, into the copy and the snapshot.
        for at in [8usize, 9, 20, 50] {
            title[at] = 0x77;
        }
        for (at, n) in changed_runs(&title, &snap) {
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // The card starts B: it has written 32..36 so far, over A's 32..34.
        for at in 32..36 {
            copy[at] = 0xb0;
        }
        // A lands (B still on the card): its range is merged. The copy is
        // read once and not written.
        let seen = copy.clone();
        {
            let mut t = title[a.0..a.1].to_vec();
            assert!(merge_piece(&seen[a.0..a.1], &mut snap[a.0..a.1], &mut t));
            title[a.0..a.1].copy_from_slice(&t);
        }
        assert_eq!(copy, seen, "the merge stores nothing into the copy");
        // A's bytes are in title memory, except where the title wrote
        // after A's shaders did (8, 9: the title's); B's first bytes came
        // along; nothing of B's range beyond A's was touched.
        for at in (4..8).chain(10..12).chain(30..32) {
            assert_eq!(title[at], 0xa0, "A's byte at {at}");
        }
        assert_eq!((title[8], title[9], title[20], title[50]), (0x77, 0x77, 0x77, 0x77));
        for at in 32..36 {
            assert_eq!(title[at], 0xb0, "B's byte so far at {at}");
        }
        // The card finishes B: 36..44.
        for at in 36..44 {
            copy[at] = 0xb1;
        }
        // The title's CPU writes 40 after B's shader did: found against
        // the snapshot at the next preparing, which is before B lands.
        title[40] = 0x55;
        for (at, n) in changed_runs(&title[b.0..b.1], &snap[b.0..b.1]) {
            let at = at + b.0;
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // B lands.
        let seen = copy.clone();
        {
            let mut t = title[b.0..b.1].to_vec();
            assert!(merge_piece(&seen[b.0..b.1], &mut snap[b.0..b.1], &mut t));
            title[b.0..b.1].copy_from_slice(&t);
        }
        // B's results are there, never replaced by A's older ones.
        for at in 32..36 {
            assert_eq!(title[at], 0xb0);
        }
        for at in (36..40).chain(41..44) {
            assert_eq!(title[at], 0xb1, "B's byte at {at}");
        }
        assert_eq!(title[40], 0x55, "the title wrote it last");
        // In the declared ranges the copy, the snapshot and title memory
        // now agree byte for byte: nothing is left to hand back, and
        // nothing was lost.
        assert_eq!(copy[a.0..b.1], title[a.0..b.1]);
        assert_eq!(snap[a.0..b.1], title[a.0..b.1]);
        // A third merge finds nothing.
        let mut t = title.clone();
        assert!(!merge_piece(&copy, &mut snap, &mut t));
    }

    /// A model of a copy in the card's memory under the relay: `card` is
    /// the card's side, `cpu` the CPU's side, `title` title memory. The
    /// title's changed bytes go into the CPU's side at once and up to the
    /// card with a later send; pieces fetched before that send must not
    /// take the card's older bytes there for something the card wrote.
    #[test]
    fn title_bytes_not_yet_on_the_card_are_not_taken_for_shader_writes() {
        const N: usize = 48;
        let base: Vec<u8> = (0..N as u32).map(|i| (i + 100) as u8).collect();
        let (mut card, mut cpu, mut title) = (base.clone(), base.clone(), base.clone());
        // Flight A's shaders write 10..14 on the card.
        for at in 10..14 {
            card[at] = 0xa0;
        }
        // The title's CPU writes 12 (over A's) and 30; the preparing of
        // the next submission puts both into the CPU's side and notes them
        // to go up (send 5). They are not on the card yet.
        title[12] = 0x77;
        title[30] = 0x78;
        let mut noted = Vec::new();
        for (at, n) in changed_runs(&title, &cpu) {
            cpu[at..at + n].copy_from_slice(&title[at..at + n]);
            noted.push((at, at + n, 5u64));
        }
        // A's pieces are fetched after send 4, before send 5: the fetch
        // holds A's bytes and the card's old bytes at 12 and 30.
        let fetched = card.clone();
        let fetched_after = 4u64;
        // Send 5 goes up behind it.
        for &(a, b, _) in &noted {
            card[a..b].copy_from_slice(&cpu[a..b]);
        }
        // The merge leaves out what went up after the fetch.
        let skip: Vec<(usize, usize)> = noted.iter().filter(|s| s.2 > fetched_after).map(|s| (s.0, s.1)).collect();
        let mut changed = false;
        for (a, b) in outside(0, N, skip) {
            let mut t = title[a..b].to_vec();
            changed |= merge_piece(&fetched[a..b], &mut cpu[a..b], &mut t);
            title[a..b].copy_from_slice(&t);
        }
        assert!(changed);
        // A's bytes arrived; the title's two writes stand, in title memory
        // and on both sides of the copy.
        for at in [10usize, 11, 13] {
            assert_eq!((title[at], cpu[at]), (0xa0, 0xa0));
        }
        assert_eq!((title[12], cpu[12], card[12]), (0x77, 0x77, 0x77));
        assert_eq!((title[30], cpu[30], card[30]), (0x78, 0x78, 0x78));
        assert_eq!(card, cpu);
        assert_eq!(card, title);
        // Without the leaving out, the card's old byte at 30 would have
        // been taken for a shader write and put over the title's.
        let mut wrong_title = title.clone();
        let mut wrong_cpu = cpu.clone();
        merge_piece(&fetched, &mut wrong_cpu, &mut wrong_title);
        assert_eq!(wrong_title[30], base[30]);
    }
}

/// Snapshot memory kept for reuse (already touched, so no page faults).
static POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// An empty buffer with room for `n` bytes, from the pool if it has one
/// of about that size: a small copy's snapshot took the 174 MB buffer kept
/// for the big heap's, which then got another, until eight of them were
/// reserved (1.4 GB in run 24).
fn pooled(n: usize) -> Vec<u8> {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let most = n.saturating_mul(4).max(1 << 20);
    let fit = pool
        .iter()
        .enumerate()
        .filter(|(_, v)| v.capacity() >= n && v.capacity() <= most)
        .min_by_key(|(_, v)| v.capacity())
        .map(|(i, _)| i);
    let mut v = match fit {
        Some(i) => pool.swap_remove(i),
        None => Vec::with_capacity(n),
    };
    v.clear();
    v
}

/// How many snapshot buffers are kept (`VICTORY_SNAPSHOT_POOL`; `8`: as
/// before).
///
/// A frame gives some 330 ranges of copies in the PC's memory to shaders, and
/// most are of copies of their own; with two or three frames in the air eight
/// buffers were the eight largest, and every other snapshot was memory fresh
/// from the kernel and given back to it: 11 % of the submitting thread in the
/// opening (profile cpu-1: `NtAllocateVirtualMemory` under
/// [`Shadow::writing`]), and the page faults of filling it.
fn snapshots_kept() -> usize {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| std::env::var("VICTORY_SNAPSHOT_POOL").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1024))
}

fn snapshot_pool_bytes(limited_ram: bool, override_mb: Option<u64>) -> usize {
    if let Some(mb) = override_mb {
        return usize::try_from(mb << 20).unwrap_or(usize::MAX);
    }
    if limited_ram { 128 << 20 } else { 512 << 20 }
}

fn snapshot_pressure_cap(critical: bool) -> (usize, usize) {
    if critical { (0, 0) } else { (4, 16 << 20) }
}

fn snapshot_pressure_budget(pressured: bool, critical: bool) -> Option<(usize, usize)> {
    if critical {
        Some((0, 0))
    } else if pressured {
        Some(snapshot_pressure_cap(false))
    } else {
        None
    }
}

/// Retains at most `max_count` largest buffers within `remaining` bytes and
/// returns the evicted allocations to drop outside [`POOL`]. Under host memory
/// pressure, buffers exceeding `remaining` are skipped so smaller warm buffers
/// still fit within the cap.
fn excess_snapshots(
    pool: &mut Vec<Vec<u8>>,
    max_count: usize,
    mut remaining: usize,
    under_pressure: bool,
) -> Vec<Vec<u8>> {
    if max_count == 0 || remaining == 0 {
        return std::mem::take(pool);
    }
    pool.sort_unstable_by_key(|v| std::cmp::Reverse(v.capacity()));
    let mut kept = 0usize;
    for i in 0..pool.len() {
        if kept == max_count {
            break;
        }
        let size = pool[i].capacity();
        if size > remaining {
            if under_pressure {
                continue;
            }
            if kept > 0 {
                break;
            }
        }
        remaining = remaining.saturating_sub(size);
        if kept != i {
            pool.swap(kept, i);
        }
        kept += 1;
    }
    pool.split_off(kept)
}

/// Trims cached CPU snapshot buffers under host memory pressure (preserving a
/// small warm floor unless commit is critically low) and drops them off-thread.
pub(crate) fn trim_snapshot_pool(critical: bool) {
    let (max_count, max_bytes) = snapshot_pressure_cap(critical);
    let gone = {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        excess_snapshots(&mut pool, max_count, max_bytes, true)
    };
    if !gone.is_empty() {
        crate::host::drop_aside(gone);
    }
}

/// Returns a snapshot buffer to the pool, bounding retained allocations by
/// active host memory pressure and critical commit headroom so completed
/// submissions do not refill the pool between pressure sweeps.
fn give_back(v: Vec<u8>) {
    static OVERRIDE: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let override_mb = *OVERRIDE.get_or_init(|| {
        std::env::var("VICTORY_SNAPSHOT_POOL_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
    });
    let pressure = snapshot_pressure_budget(
        crate::residency::pressured(),
        crate::residency::critical_commit(),
    );
    let (max_count, cap_bytes, under_pressure) = match pressure {
        Some((count, bytes)) => (count, bytes, true),
        None => (
            snapshots_kept(),
            snapshot_pool_bytes(crate::residency::limited_host_ram(), override_mb),
            false,
        ),
    };
    let mut gone = Vec::new();
    {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        if max_count == 0 || cap_bytes == 0 || (under_pressure && v.capacity() > cap_bytes) {
            gone.push(v);
        } else {
            pool.push(v);
        }
        gone.extend(excess_snapshots(&mut pool, max_count, cap_bytes, under_pressure));
    }
    if !gone.is_empty() {
        crate::host::drop_aside(gone);
    }
}

const NOT_WATCHED: u8 = 2;
/// Watched, not by the kernel but by the guards, when last asked about.
const GUARDED: u8 = 3;

// Fixed-size equality compiles to two SIMD comparisons on Windows x64.
// Only the first or last unequal chunk needs a byte-wise search.
const DIFF_CHUNK: usize = 32;

/// Where `a` and `b` first differ within their common length.
fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    let (offset, a, b) = match a_chunks.iter().zip(b_chunks).position(|(x, y)| x != y) {
        Some(i) => (i * DIFF_CHUNK, &a_chunks[i][..], &b_chunks[i][..]),
        None => (len - a_tail.len(), a_tail, b_tail),
    };
    a.iter().zip(b).position(|(x, y)| x != y).map(|i| offset + i)
}

/// Where `a` and `b` last differ within their common length.
fn last_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    if let Some(i) = a_tail.iter().zip(b_tail).rposition(|(x, y)| x != y) {
        return Some(len - a_tail.len() + i);
    }
    let chunk = a_chunks.iter().zip(b_chunks).rposition(|(x, y)| x != y)?;
    a_chunks[chunk]
        .iter()
        .zip(&b_chunks[chunk])
        .rposition(|(x, y)| x != y)
        .map(|i| chunk * DIFF_CHUNK + i)
}

/// Cut backwards to a piece boundary inside the span being scanned. The
/// first cut of a span that does not start on a piece is the span's start:
/// subtracting its offset into the piece would run below it (and wrap).
fn scan_boundary(start: usize, from: usize, at: usize) -> usize {
    at.saturating_sub((start + at) % PIECE).max(from)
}

#[cfg(test)]
mod difference_tests {
    use super::{PIECE, first_difference, last_difference, scan_boundary};

    #[test]
    fn unaligned_parallel_scan_covers_the_first_piece() {
        let span = 48 << 20;
        for start in [0, 1, 31, PIECE - 1] {
            for from in [0, 1, 31, PIECE - 1, PIECE + 3] {
                let end = from + span;
                let cuts = [
                    scan_boundary(start, from, from),
                    scan_boundary(start, from, from + span / 3),
                    scan_boundary(start, from, from + 2 * span / 3),
                    end,
                ];
                assert_eq!(cuts[0], from);
                assert!(cuts.windows(2).all(|pair| pair[0] < pair[1]));
                assert_eq!((start + cuts[1]) % PIECE, 0);
                assert_eq!((start + cuts[2]) % PIECE, 0);
            }
        }
    }

    /// The chunk searches agree with a byte-wise scan across chunk boundaries.
    #[test]
    fn differences_are_found_as_byte_by_byte() {
        let base: Vec<u8> = (0..98u32).map(|i| (i * 7 + 3) as u8).collect();
        for len in [0, 1, 31, 32, 33, 63, 64, 65, 97] {
            let a = &base[1..1 + len];
            let same = a.to_vec();
            assert_eq!(first_difference(&same, a), None);
            assert_eq!(last_difference(&same, a), None);
            for at in 0..len {
                for other in at..len {
                    let mut b = a.to_vec();
                    b[at] ^= 0x80;
                    b[other] ^= 0x01;
                    let first = a.iter().zip(&b).position(|(x, y)| x != y);
                    let last = a.iter().zip(&b).rposition(|(x, y)| x != y);
                    assert_eq!(first_difference(a, &b), first, "{len} {at} {other}");
                    assert_eq!(last_difference(a, &b), last, "{len} {at} {other}");
                }
            }
        }
    }

    #[test]
    fn differences_ignore_bytes_past_the_shorter_slice() {
        let a = [0; 65];
        let mut b = [0; 67];
        b[65] = 1;
        assert_eq!(first_difference(&a, &b), None);
        assert_eq!(last_difference(&b, &a), None);
        b[32] = 1;
        b[64] = 1;
        assert_eq!(first_difference(&b, &a), Some(32));
        assert_eq!(last_difference(&a, &b), Some(64));
    }
}

/// The unit shader writes are looked for and put back in.
const PIECE: usize = 64 << 10;

/// Calls `f` with `[from, to)` cut at multiples of [`PIECE`].
fn for_pieces_of(from: usize, to: usize, mut f: impl FnMut(usize, usize)) {
    let mut at = from;
    while at < to {
        let next = ((at / PIECE + 1) * PIECE).min(to);
        f(at, next);
        at = next;
    }
}

/// Copies `len` bytes, on several threads if they are many: a snapshot of
/// the world's big heap is 100-170 MB per submission, 2-4 GB a frame, and
/// one thread copies some 8 GB/s.
///
/// # Safety
/// Both ranges are valid for `len` bytes and do not overlap.
unsafe fn copy_wide(src: *const u8, dst: *mut u8, len: usize) {
    const PER_THREAD: usize = 16 << 20;
    let threads = (len / PER_THREAD).clamp(1, 6);
    if threads == 1 {
        // SAFETY: the caller's.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
        return;
    }
    let (src, dst, each) = (src as usize, dst as usize, len.div_ceil(threads));
    std::thread::scope(|s| {
        for i in 0..threads {
            let at = (i * each).min(len);
            let n = each.min(len - at);
            s.spawn(move || {
                // SAFETY: a part of the caller's ranges.
                unsafe { std::ptr::copy_nonoverlapping((src + at) as *const u8, (dst + at) as *mut u8, n) };
            });
        }
    });
}

/// Whether the snapshots of a submission's shader-written ranges, and the
/// compare that finds what the shaders wrote, run on several threads
/// across ranges (`VICTORY_WIDE_BACK=1`; off by default).
///
/// Both ran range by range on the submitting thread, a range on several
/// threads only if it was 16 MiB or more. The ranges left on the CPU's side
/// since the big buffers went to the card are small and many: in run 86,
/// 7,024 declared ranges a frame, 375 MB of them compared after the card
/// ran in 563 pieces of work, none of 16 MiB: 51 ms a frame of snapshots
/// and 35 ms of comparing, one thread, bound by one core's memory speed.
///
/// With the switch a submission's snapshots are noted as it is prepared
/// and taken together when its refreshes are done, just before it goes to
/// the card ([`take_snapshots`]), and the compares of everything declared
/// run together after the card ([`find_all`]), both cut into pieces of
/// work of about 1 MiB for a few threads that are kept ([`wide`]). The
/// bytes taken and the bytes compared are the same ones: a range's bytes
/// cannot change between the moment it is declared and the end of the
/// preparing (a declared range is left alone by every refresh, the title's
/// own copies write title memory and not the copy, and the card runs the
/// lists only afterwards).
pub(crate) fn wide_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default; `VICTORY_WIDE_BACK=0` turns it off.
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_BACK").is_none_or(|v| v != "0"))
}

type Job = Box<dyn FnOnce() + Send>;

#[derive(Clone, Copy)]
struct ScopedWork(*const (dyn Fn(usize, usize) + Sync));

// SAFETY: `wide_each_scoped` keeps the borrowed closure alive until every
// helper has left `help_scoped` (`running == 0`) and `work` is `None`.
unsafe impl Send for ScopedWork {}

struct ScopedTask {
    work: ScopedWork,
    len: usize,
    grain: usize,
    chunks: usize,
    panicked: bool,
}

struct WorkQueue {
    jobs: std::collections::VecDeque<Job>,
    scoped: Option<ScopedTask>,
    scoped_waiting: bool,
}

/// Threads kept for [`wide`]: what they are to do, and the word that there
/// is something.
struct Workers {
    queue: Mutex<WorkQueue>,
    more: std::sync::Condvar,
    idle: std::sync::Condvar,
    /// How many queued `Job`s there are, for [`spin`].
    there: std::sync::atomic::AtomicUsize,
    /// Unclaimed chunks of the active scoped task (> 0 while work remains).
    scoped_rem: std::sync::atomic::AtomicIsize,
    /// Helpers currently executing the active scoped task.
    scoped_running: AtomicUsize,
    /// How many [`Hot`] stand: while one does, an idle helper waits awake
    /// ([`passes_hot_us`]).
    hot: AtomicUsize,
    /// [`now_us`] of the last job begun or ended, or of the last [`hot`].
    busy_at: AtomicU64,
}

/// Microseconds since the first call (for [`Workers::busy_at`]).
fn now_us() -> u64 {
    static BASE: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    BASE.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

static HOT_US: AtomicU64 = AtomicU64::new(u64::MAX);

/// `VICTORY_PASSES_HOT` (read here; microseconds, `0` by default: off, as
/// before): while a submission is prepared ([`hot`], from its start to its
/// end) the helpers are woken at its start, and an idle one waits awake for
/// the next pass instead of sleeping, up to this long after the last work
/// or the start, giving way to other threads of its core now and then
/// (`yield_now`). A pass then finds them awake, and the waking at the start
/// overlaps the submission's asking and planning. Only when work starts
/// changes, not what is done nor by whom it may be done.
///
/// Measured in the title with `1` (the helpers woken at each submission's
/// start, back asleep soon after; RTX 4090, Ryzen 9 7950X3D, DLSS Quality,
/// the walking route through the first boat mission at the 30 fps cap): the
/// longest frame walking went from 525 to 145 ms, 29.1 to 29.3 fps. Longer
/// values keep cores spinning: in `wide_tests::pass_overhead` 2000 (with the
/// submitting thread also waiting awake at the join) cut a pass's cost
/// beyond its work from 18 to 3 us on an idle machine, but with more
/// threads busy than cores (40 on 32) it grew from 28 to 119 us, the
/// spinning helpers taking the cores the submitting thread and the title
/// need.
pub(crate) fn passes_hot_us() -> u64 {
    let v = HOT_US.load(Ordering::Relaxed);
    if v != u64::MAX {
        return v;
    }
    let v = std::env::var("VICTORY_PASSES_HOT").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0);
    HOT_US.store(v, Ordering::Relaxed);
    v
}

/// Tests and benchmarks: [`passes_hot_us`] (`None`: as the environment
/// says).
#[cfg(test)]
pub(crate) fn set_passes_hot(hot: Option<u64>) {
    HOT_US.store(hot.unwrap_or(u64::MAX), Ordering::Relaxed);
}

/// While held, the helpers of [`wide`] are kept awake ([`passes_hot_us`]).
pub(crate) struct Hot(bool);

/// Keeps the helpers awake for a while ([`passes_hot_us`]): taken where a
/// submission's preparing begins, dropped where it ends.
pub(crate) fn hot() -> Hot {
    if passes_hot_us() == 0 {
        return Hot(false);
    }
    let workers = workers();
    workers.busy_at.store(now_us(), Ordering::Relaxed);
    if workers.hot.fetch_add(1, Ordering::AcqRel) == 0 {
        // Woken now, they are awake when the first pass comes.
        let _queue = workers.queue.lock().unwrap_or_else(|e| e.into_inner());
        workers.more.notify_all();
    }
    Hot(true)
}

impl Drop for Hot {
    fn drop(&mut self) {
        if self.0 {
            workers().hot.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// With [`hot`]: whether an idle helper is to stay awake.
fn stay_awake(workers: &Workers) -> bool {
    let most = passes_hot_us();
    most != 0
        && workers.hot.load(Ordering::Acquire) > 0
        && now_us().saturating_sub(workers.busy_at.load(Ordering::Relaxed)) < most
}

/// Waits awake until `there` says so, `VICTORY_WIDE_SPIN` microseconds at
/// most (0, the default: not at all): asleep, a thread is woken in 50 us and
/// more, 95 times a frame.
fn spin(there: impl Fn() -> bool) {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| std::env::var("VICTORY_WIDE_SPIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0));
    spin_for(most, there);
}

/// Waits awake until `there` says so, `most` microseconds at most (0: not at
/// all).
pub(crate) fn spin_for(most: u64, there: impl Fn() -> bool) {
    if most == 0 {
        return;
    }
    let began = std::time::Instant::now();
    while !there() && (began.elapsed().as_micros() as u64) < most {
        for _ in 0..16 {
            std::hint::spin_loop();
        }
    }
}

/// `VICTORY_WAIT_SPIN=<microseconds>` (0, the default: not at all): how long
/// the thread that spread work over helpers ([`wide`], `crate::land`'s
/// pools) waits awake for the last of it before it sleeps.
///
/// Why: that thread is the one a frame waits for (the submitting thread, 50
/// to 54 ms of a 57 ms frame in session 2026-11-28 00:45). It does its own
/// share, and then sleeps until a helper is done with its last piece, which
/// is microseconds away more often than not; woken, it is not running for 50
/// us and more (2 to 4 ms a frame of "woken, not running yet" on the frame's
/// chain, timeline of 2026-11-27). `VICTORY_WIDE_SPIN` keeps the helpers awake
/// too, after every job, on cores the title's threads want; this is the one
/// waiting thread, for a bounded time, and only while helpers are at work.
pub(crate) fn wait_spin() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        let most = std::env::var("VICTORY_WAIT_SPIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0u64).min(2000);
        if most > 0 {
            tracing::info!(
                micros = most,
                "the thread that spreads work over helpers waits awake for the last of it (VICTORY_WAIT_SPIN)"
            );
        }
        most
    })
}

fn resolve_wide_threads(asked: Option<&str>, parallelism: Option<usize>) -> (usize, bool) {
    if let Some(n) = asked.and_then(|v| v.trim().parse::<usize>().ok()) {
        return (n.clamp(1, 32), true);
    }
    (parallelism.map_or(4, |n| n * 3 / 8).clamp(2, 8), false)
}

/// How many threads are kept for [`wide`]: three eighths of the logical processors, 2 to 8
/// (`VICTORY_WIDE_THREADS=<n>`, 1 to 32, in its place). A quarter of them, 2 to 6, until
/// 2026-11-27: on 16 logical processors 4 threads; with 8, the opening's cutscenes had 13
/// seconds of 256 at 40 ms a frame or more in place of 28, and the stretch in which a scene
/// streams in 38.9 ms a frame in place of 41.6 (runs v5q, v6q; gameplay not measured, the
/// title's own threads want processors there, hence 6 of 16).
fn wide_threads() -> usize {
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *THREADS.get_or_init(|| {
        let asked = std::env::var("VICTORY_WIDE_THREADS").ok();
        let (n, from_env) = resolve_wide_threads(
            asked.as_deref(),
            std::thread::available_parallelism().ok().map(std::num::NonZeroUsize::get),
        );
        if from_env {
            tracing::info!(n, "threads kept for refreshes on several threads (VICTORY_WIDE_THREADS)");
        }
        n
    })
}

fn run_scoped_helper(workers: &Workers, work: ScopedWork, len: usize, grain: usize, chunks: usize) {
    workers.busy_at.store(now_us(), Ordering::Relaxed);
    let _working = crate::timeline::span("a scoped job for another thread");
    let mut panicked = false;
    loop {
        let prev = workers.scoped_rem.fetch_sub(1, Ordering::Relaxed);
        if prev <= 0 {
            break;
        }
        let chunk_idx = chunks - prev as usize;
        let lo = chunk_idx * grain;
        let hi = (lo + grain).min(len);
        // SAFETY: counted in `scoped_running`, so `wide_each_scoped` has not returned.
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (*work.0)(lo, hi) }));
        if ran.is_err() {
            panicked = true;
            break;
        }
    }
    workers.busy_at.store(now_us(), Ordering::Relaxed);
    if panicked {
        let mut q = workers.queue.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = q.scoped.as_mut() {
            s.panicked = true;
        }
    }
    if workers.scoped_running.fetch_sub(1, Ordering::AcqRel) == 1 {
        let q = workers.queue.lock().unwrap_or_else(|e| e.into_inner());
        if q.scoped_waiting {
            workers.idle.notify_all();
        }
    }
}

fn workers() -> &'static Workers {
    static WORKERS: std::sync::OnceLock<Workers> = std::sync::OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let workers = WORKERS.get_or_init(|| Workers {
        queue: Mutex::new(WorkQueue {
            jobs: std::collections::VecDeque::new(),
            scoped: None,
            scoped_waiting: false,
        }),
        more: std::sync::Condvar::new(),
        idle: std::sync::Condvar::new(),
        there: std::sync::atomic::AtomicUsize::new(0),
        scoped_rem: std::sync::atomic::AtomicIsize::new(0),
        scoped_running: AtomicUsize::new(0),
        hot: AtomicUsize::new(0),
        busy_at: AtomicU64::new(0),
    });
    STARTED.call_once(|| {
        for i in 0..wide_threads() {
            let _ = std::thread::Builder::new().name(format!("victory-wide-{i}")).spawn(move || {
                crate::cores::keep_helper_on_fast_cores("victory-wide");
                let mut priority = crate::cores::Priority::new();
                let workers = WORKERS.get().expect("made above");
                enum Pick {
                    Job(Job),
                    Scoped(ScopedWork, usize, usize, usize),
                }
                loop {
                    priority.keep();
                    let pick = 'found: loop {
                        // A little while awake first: the next work comes
                        // within microseconds more often than not.
                        spin(|| workers.there.load(Ordering::Acquire) > 0 || workers.scoped_rem.load(Ordering::Acquire) > 0);
                        // While a submission is prepared: awake until work
                        // comes (`passes_hot_us`).
                        let mut turns = 0u32;
                        while workers.there.load(Ordering::Acquire) == 0
                            && workers.scoped_rem.load(Ordering::Acquire) <= 0
                            && stay_awake(workers)
                        {
                            for _ in 0..32 {
                                std::hint::spin_loop();
                            }
                            turns = turns.wrapping_add(1);
                            if turns % 16 == 0 {
                                std::thread::yield_now();
                            }
                        }
                        let mut q = workers.queue.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if let Some(ref s) = q.scoped
                                && workers.scoped_rem.load(Ordering::Relaxed) > 0
                            {
                                let pick = Pick::Scoped(s.work, s.len, s.grain, s.chunks);
                                workers.scoped_running.fetch_add(1, Ordering::AcqRel);
                                break 'found pick;
                            }
                            if let Some(job) = q.jobs.pop_front() {
                                workers.there.fetch_sub(1, Ordering::AcqRel);
                                break 'found Pick::Job(job);
                            }
                            if stay_awake(workers) {
                                break;
                            }
                            q = workers.more.wait(q).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    match pick {
                        Pick::Scoped(work, len, grain, chunks) => run_scoped_helper(workers, work, len, grain, chunks),
                        Pick::Job(job) => {
                            workers.busy_at.store(now_us(), Ordering::Relaxed);
                            let _working = crate::timeline::span("a job for another thread");
                            job();
                            workers.busy_at.store(now_us(), Ordering::Relaxed);
                        }
                    }
                }
            });
        }
    });
    workers
}

/// Runs `jobs` on the kept threads and on this one, and returns when all
/// of them are done. The jobs copy and compare memory; they do not panic.
fn wide(jobs: Vec<Job>) {
    if jobs.len() < 2 {
        for job in jobs {
            job();
        }
        return;
    }
    let workers = workers();
    let _wide = crate::timeline::span("work spread over threads");
    // Helpers woken: one for each job beyond the one this thread takes
    // first, at most all of them. All were woken for every call (4 for 2
    // jobs), and those that found nothing went back to sleep; a helper busy
    // meanwhile looks at the queue before it sleeps again, and this thread
    // takes what nobody took.
    let wake = (jobs.len() - 1).min(wide_threads());
    let left = Arc::new((Mutex::new(jobs.len()), std::sync::Condvar::new()));
    // Jobs not done yet, for [`wait_spin`]: read without the lock the helpers
    // take when they are done (the count under the lock is the one waited on).
    let undone = Arc::new(std::sync::atomic::AtomicUsize::new(jobs.len()));
    {
        let mut q = workers.queue.lock().unwrap_or_else(|e| e.into_inner());
        for job in jobs {
            let left = left.clone();
            let undone = undone.clone();
            workers.there.fetch_add(1, Ordering::AcqRel);
            q.jobs.push_back(Box::new(move || {
                job();
                undone.fetch_sub(1, Ordering::Release);
                let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
                *n -= 1;
                if *n == 0 {
                    left.1.notify_all();
                }
            }));
        }
    }
    if wake >= wide_threads() {
        workers.more.notify_all();
    } else {
        (0..wake).for_each(|_| workers.more.notify_one());
    }
    loop {
        let job = workers.queue.lock().unwrap_or_else(|e| e.into_inner()).jobs.pop_front();
        match job {
            Some(job) => {
                workers.there.fetch_sub(1, Ordering::AcqRel);
                job()
            }
            None => break,
        }
    }
    spin_for(wait_spin(), || undone.load(Ordering::Acquire) == 0);
    spin(|| left.0.try_lock().is_ok_and(|n| *n == 0));
    let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
    while *n > 0 {
        n = left.1.wait(n).unwrap_or_else(|e| e.into_inner());
    }
}

/// [`wide`], for the host's own work on host copies (a submission's
/// refreshes, the merge of what shaders wrote to card copies).
pub(crate) fn wide_run(jobs: Vec<Box<dyn FnOnce() + Send>>) {
    wide(jobs);
}

/// Zero-allocation scoped parallel chunked iteration over `0..len` in steps
/// of `grain`, running on the persistent `victory-wide` helpers and this thread.
/// Shares `workers.queue` directly (1 lock on entry, 0 locks on exit for
/// non-last helpers, 0 heap allocations). Falls back inline if nested.
pub(crate) fn wide_each_scoped(len: usize, grain: usize, f: &(dyn Fn(usize, usize) + Sync)) {
    let grain = grain.max(1);
    if len == 0 {
        return;
    }
    if len <= grain || wide_threads() == 0 {
        f(0, len);
        return;
    }
    let workers = workers();
    let _wide = crate::timeline::span("work spread over threads");
    // SAFETY: erased lifetime is strictly bounded by `q.scoped = None` after
    // `scoped_running == 0` below before this function returns or unwinds.
    let work = ScopedWork(unsafe {
        std::mem::transmute::<*const (dyn Fn(usize, usize) + Sync + '_), *const (dyn Fn(usize, usize) + Sync + 'static)>(f)
    });
    let chunks = len.div_ceil(grain);
    let claimed = {
        let mut q = workers.queue.lock().unwrap_or_else(|e| e.into_inner());
        if q.scoped.is_some() {
            false
        } else {
            q.scoped = Some(ScopedTask {
                work,
                len,
                grain,
                chunks,
                panicked: false,
            });
            q.scoped_waiting = false;
            workers.scoped_rem.store(chunks as isize, Ordering::Release);
            true
        }
    };
    if !claimed {
        let mut lo = 0;
        while lo < len {
            let hi = (lo + grain).min(len);
            f(lo, hi);
            lo = hi;
        }
        return;
    }
    let wake = (chunks - 1).min(wide_threads());
    if wake >= wide_threads() {
        workers.more.notify_all();
    } else {
        (0..wake).for_each(|_| workers.more.notify_one());
    }
    let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        loop {
            let prev = workers.scoped_rem.fetch_sub(1, Ordering::Relaxed);
            if prev <= 0 {
                break;
            }
            let chunk_idx = chunks - prev as usize;
            let lo = chunk_idx * grain;
            f(lo, (lo + grain).min(len));
        }
    }));
    workers.scoped_rem.store(0, Ordering::Release);
    workers.busy_at.store(now_us(), Ordering::Relaxed);
    spin(|| workers.scoped_running.load(Ordering::Acquire) == 0);
    let panicked = {
        let mut q = workers.queue.lock().unwrap_or_else(|e| e.into_inner());
        if workers.scoped_running.load(Ordering::Acquire) > 0 {
            q.scoped_waiting = true;
            while workers.scoped_running.load(Ordering::Acquire) > 0 {
                q = workers.idle.wait(q).unwrap_or_else(|e| e.into_inner());
            }
            q.scoped_waiting = false;
        }
        q.scoped.take().is_some_and(|s| s.panicked)
    };
    if let Err(panic) = ran {
        std::panic::resume_unwind(panic);
    }
    assert!(!panicked, "a scoped wide job panicked");
}

/// Calls `work` with every number under `n`, on the kept threads and on
/// this one, the next number to whichever is free: for thousands of small
/// pieces of work, where a job each ([`wide`]) is mostly the jobs' queue.
pub(crate) fn wide_each(n: usize, work: impl Fn(usize) + Send + Sync + 'static) {
    let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let work = Arc::new(work);
    let threads = (wide_threads() + 1).min(n);
    let jobs = (0..threads)
        .map(|_| {
            let (next, work) = (next.clone(), work.clone());
            Box::new(move || {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    work(i);
                }
            }) as Job
        })
        .collect();
    wide(jobs);
}

/// `VICTORY_WIDE_CHUNK=<n>` (1, the default: as before): a submission's
/// refreshes of copies go to the kept threads `n` at a time, and a thread is
/// woken for every `n` of them.
pub(crate) fn wide_chunk() -> usize {
    static CHUNK: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CHUNK.get_or_init(|| {
        let chunk =
            std::env::var("VICTORY_WIDE_CHUNK").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1usize).clamp(1, 256);
        if chunk > 1 {
            tracing::info!(chunk, "refreshes of copies go to the kept threads several at a time (VICTORY_WIDE_CHUNK)");
        }
        chunk
    })
}

/// [`wide_each`] for many small pieces behind a few long ones: the numbers
/// under `single` go one at a time (the long pieces: each may be a thread's
/// whole share), the others `chunk` at a time, and no more threads take part
/// than there are such shares. With `chunk` 1 it is [`wide_each`].
#[cfg(test)]
pub(crate) fn wide_each_from(n: usize, single: usize, chunk: usize, work: impl Fn(usize) + Send + Sync + 'static) {
    let (single, chunk) = (single.min(n), chunk.max(1));
    if chunk == 1 {
        return wide_each(n, work);
    }
    let threads = (wide_threads() + 1).min(shares(n, single, chunk));
    if threads < 2 {
        (0..n).for_each(work);
        return;
    }
    let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let work = Arc::new(work);
    let jobs = (0..threads)
        .map(|_| {
            let (next, work) = (next.clone(), work.clone());
            Box::new(move || {
                while let Some((from, to)) = claim(&next, n, single, chunk) {
                    (from..to).for_each(|i| work(i));
                }
            }) as Job
        })
        .collect();
    wide(jobs);
}

/// How many shares [`claim`] cuts `n` numbers into.
#[cfg(test)]
fn shares(n: usize, single: usize, chunk: usize) -> usize {
    let single = single.min(n);
    single + (n - single).div_ceil(chunk.max(1))
}

/// The next numbers under `n` for one thread, counted on in `next`: one while
/// they are under `single`, then up to `chunk`. `None`: all are taken.
#[cfg(test)]
fn claim(next: &std::sync::atomic::AtomicUsize, n: usize, single: usize, chunk: usize) -> Option<(usize, usize)> {
    let mut from = next.load(Ordering::Relaxed);
    loop {
        if from >= n {
            return None;
        }
        let to = if from < single { from + 1 } else { (from + chunk).min(n) };
        match next.compare_exchange_weak(from, to, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Some((from, to)),
            Err(now) => from = now,
        }
    }
}

/// About this many bytes to a piece of work for [`wide`].
const WIDE_JOB: usize = 1 << 20;

/// With [`wide_back`]: the snapshots noted while a submission is prepared
/// (from, to, bytes), taken by [`take_snapshots`].
static SNAPS: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());

/// With [`wide_back`], when a submission's refreshes are done and before
/// its lists go to the card: takes the snapshots [`Shadow::writing`] noted.
/// Nothing to do without the switch.
pub(crate) fn take_snapshots() {
    let snaps = std::mem::take(&mut *SNAPS.lock().unwrap_or_else(|e| e.into_inner()));
    if snaps.is_empty() {
        return;
    }
    // Streaming stores evict snapshots from L2/L3 cache right before `find_all`
    // and `copy_back_with` read them back, so keep cached copies by default and
    // reserve non-temporal streaming for `VICTORY_RYZEN_PREP=1` on large batches.
    #[cfg(target_arch = "x86_64")]
    let stream = crate::asked_for!("VICTORY_RYZEN_PREP")
        && snaps.iter().map(|s| s.2).sum::<usize>() >= 10 << 20;
    #[cfg(not(target_arch = "x86_64"))]
    let stream = false;
    wide(copy_jobs(snaps, stream));
}

/// Copies `len` bytes using AVX2 non-temporal stores (`VMOVNTDQ`).
///
/// # Safety
/// `src` and `dst` must be valid for `len` bytes, must not overlap, and
/// `len` must be at least 32 bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_snapshot_avx2(src: *const u8, dst: *mut u8, len: usize) {
    use std::arch::x86_64::{__m256i, _mm_sfence, _mm256_loadu_si256, _mm256_stream_si256};
    debug_assert!(len >= 32);
    let mut s = src;
    let mut d = dst;
    let mut rem = len;
    let misalign = (d as usize) & 31;
    if misalign != 0 {
        let head = 32 - misalign;
        // SAFETY: `head < 32 <= len` and ranges do not overlap.
        unsafe { std::ptr::copy_nonoverlapping(s, d, head) };
        // SAFETY: advancing within bounds.
        unsafe {
            s = s.add(head);
            d = d.add(head);
        }
        rem -= head;
    }
    while rem >= 128 {
        // SAFETY: `d` is 32-byte aligned and `rem >= 128`.
        unsafe {
            let v0 = _mm256_loadu_si256(s as *const __m256i);
            let v1 = _mm256_loadu_si256(s.add(32) as *const __m256i);
            let v2 = _mm256_loadu_si256(s.add(64) as *const __m256i);
            let v3 = _mm256_loadu_si256(s.add(96) as *const __m256i);
            _mm256_stream_si256(d as *mut __m256i, v0);
            _mm256_stream_si256(d.add(32) as *mut __m256i, v1);
            _mm256_stream_si256(d.add(64) as *mut __m256i, v2);
            _mm256_stream_si256(d.add(96) as *mut __m256i, v3);
            s = s.add(128);
            d = d.add(128);
        }
        rem -= 128;
    }
    if rem > 0 {
        // SAFETY: remaining tail within bounds.
        unsafe { std::ptr::copy_nonoverlapping(s, d, rem) };
    }
    // SAFETY: ensure non-temporal stores are globally visible before job returns.
    _mm_sfence();
}

/// Copies `len` bytes from `src` to `dst`. When `stream` is true (`VICTORY_RYZEN_PREP=1`
/// on large snapshot batches), uses AVX2 non-temporal stores (`VMOVNTDQ`) for ranges
/// `>= 64 KiB`; otherwise keeps ordinary cached copies so `find_all` / `copy_back_with`
/// find the snapshot hot in L2/L3 cache.
///
/// # Safety
/// `src` and `dst` must be valid for `len` bytes and must not overlap.
#[inline]
unsafe fn copy_snapshot(src: *const u8, dst: *mut u8, len: usize, stream: bool) {
    #[cfg(target_arch = "x86_64")]
    if stream && len >= 64 * 1024 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support verified at runtime; caller guarantees valid non-overlapping ranges.
        unsafe { copy_snapshot_avx2(src, dst, len) };
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = stream;
    // SAFETY: caller guarantees valid non-overlapping `src` and `dst`.
    unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
}

/// `copies` (from, to, bytes) as pieces of work of about [`WIDE_JOB`]
/// bytes each: long ones cut, short ones together.
fn copy_jobs(copies: Vec<(usize, usize, usize)>, stream: bool) -> Vec<Job> {
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<(usize, usize, usize)> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<(usize, usize, usize)>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if !group.is_empty() {
            jobs.push(Box::new(move || {
                for (src, dst, len) in group {
                    // SAFETY: the caller's ranges: a host copy's mapping and
                    // its snapshot, which do not overlap.
                    unsafe { copy_snapshot(src as *const u8, dst as *mut u8, len, stream) };
                }
            }));
        }
    };
    for (src, dst, len) in copies {
        let mut at = 0;
        while at < len {
            let n = (WIDE_JOB - bytes).min(len - at);
            group.push((src + at, dst + at, n));
            at += n;
            bytes += n;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    jobs
}

/// With [`wide_back`]: for each of `work` (a copy not in the card's memory
/// and a range `[address, end)` its shaders may have written, declared and
/// not yet done), the 64 KiB pieces that differ from the snapshot, as
/// [`Shadow::copy_back_with`] takes them; found on several threads.
pub(crate) fn find_all(work: &[(Arc<Shadow>, usize, usize)]) -> Vec<Vec<(usize, usize)>> {
    let scans = work
        .iter()
        .map(|(shadow, address, end)| {
            let (from, to) = shadow.inside(*address, end.saturating_sub(*address));
            // The snapshot's memory stays until the range is done with
            // (`copy_back_done`), which comes after this.
            match shadow.before.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                Some(before) => (shadow.data as usize, before.as_ptr() as usize, shadow.start as usize, from, to),
                None => (0, 0, 0, 0, 0),
            }
        })
        .collect();
    find_pieces(scans)
}

/// For each of `scans` (where a copy's bytes are, where its snapshot's
/// are, the title address the copy starts at, offsets from and to): the
/// 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
/// [`Shadow::differing`] cuts them) of `[from, to)` whose bytes differ, as
/// (offset, bytes) in order. On several threads ([`wide`]), in pieces of
/// work of about [`WIDE_JOB`] bytes that hold whole pieces.
fn find_pieces(scans: Vec<(usize, usize, usize, usize, usize)>) -> Vec<Vec<(usize, usize)>> {
    // What a job finds: (which scan, its place among that scan's jobs, the
    // pieces).
    type Found = Vec<(usize, usize, Vec<(usize, usize)>)>;
    // A job's part of a scan: the scan, then which and place.
    type Part = (usize, usize, usize, usize, usize, usize, usize);
    let found: Arc<Mutex<Found>> = Arc::default();
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<Part> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<Part>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if group.is_empty() {
            return;
        }
        let found = found.clone();
        jobs.push(Box::new(move || {
            let mut mine: Found = Vec::with_capacity(group.len());
            for (data, before, start, from, to, which, place) in group {
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    // SAFETY: inside the copy's mapping and its snapshot
                    // (which holds the copy's bytes at the copy's offsets);
                    // nothing writes either while a submission's results
                    // are compared.
                    let (now, old) = unsafe {
                        (
                            std::slice::from_raw_parts((data + at) as *const u8, n),
                            std::slice::from_raw_parts((before + at) as *const u8, n),
                        )
                    };
                    if now != old {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                mine.push((which, place, pieces));
            }
            found.lock().unwrap_or_else(|e| e.into_inner()).extend(mine);
        }));
    };
    let count = scans.len();
    for (which, (data, before, start, from, to)) in scans.into_iter().enumerate() {
        let (mut at, mut place) = (from, 0);
        while at < to {
            // Cut where pieces end, so that every job sees whole pieces.
            let room = (WIDE_JOB - bytes).max(PIECE);
            let mut next = (at + room).min(to);
            if next < to {
                next -= (start + next) % PIECE;
                if next <= at {
                    next = (at + PIECE - (start + at) % PIECE).min(to);
                }
            }
            group.push((data, before, start, at, next, which, place));
            bytes += next - at;
            place += 1;
            at = next;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    wide(jobs);
    let mut found = std::mem::take(&mut *found.lock().unwrap_or_else(|e| e.into_inner()));
    found.sort_unstable_by_key(|f| (f.0, f.1));
    let mut out = vec![Vec::new(); count];
    for (which, _, pieces) in found {
        out[which].extend(pieces);
    }
    out
}

/// Since the last frame-rate line, of the shader-written ranges looked for
/// on the CPU (copies not in the card's memory): bytes snapshotted in
/// windows outside buffers and in title buffers' copies; bytes compared in
/// windows, in buffers' copies, and of those in copies of 1 MiB or more;
/// ranges compared in windows and in buffers' copies.
static BACK_CLASS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// For the frame-rate line: where the CPU's search for shader writes goes
/// (per frame). A copy of a title buffer can go to the card's memory,
/// where the card does the search (`VICTORY_CARD_BUFFERS_MIN_MB`); a
/// window outside buffers cannot as the code stands.
pub(crate) fn back_line(frames: f64) {
    let c: Vec<f64> = BACK_CLASS.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if c.iter().all(|&v| v == 0.0) {
        return;
    }
    let mb = |v: f64| v / (1 << 20) as f64;
    tracing::info!(
        "shader writes looked for on the CPU per frame: {:.1} MB compared in {:.0} ranges of windows outside buffers ({:.1} MB \
         snapshotted), {:.1} MB in {:.0} ranges of title buffers' copies ({:.1} MB snapshotted), of them {:.1} MB in copies \
         of 1 MiB or more (VICTORY_CARD_BUFFERS_MIN_MB=1 would have the card look there)",
        mb(c[2]),
        c[5],
        mb(c[0]),
        mb(c[3]),
        c[6],
        mb(c[1]),
        mb(c[4]),
    );
}

#[cfg(test)]
mod wide_tests {
    use super::{Job, PIECE, WIDE_JOB, copy_jobs, find_pieces, wide};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Waits awake `us` microseconds.
    fn busy(us: u64) {
        let began = std::time::Instant::now();
        while (began.elapsed().as_micros() as u64) < us {
            std::hint::spin_loop();
        }
    }

    #[test]
    fn resolve_wide_threads_clamps_env_and_scales_parallelism() {
        assert_eq!(super::resolve_wide_threads(Some("0"), Some(16)), (1, true));
        assert_eq!(super::resolve_wide_threads(Some("64"), Some(16)), (32, true));
        assert_eq!(super::resolve_wide_threads(Some(" 6 "), Some(16)), (6, true));
        assert_eq!(super::resolve_wide_threads(Some("bad"), Some(16)), (6, false));
        assert_eq!(super::resolve_wide_threads(None, None), (4, false));
        assert_eq!(super::resolve_wide_threads(None, Some(4)), (2, false));
        assert_eq!(super::resolve_wide_threads(None, Some(16)), (6, false));
        assert_eq!(super::resolve_wide_threads(None, Some(32)), (8, false));
    }

    #[test]
    fn wide_each_scoped_visits_every_index_once_and_handles_nesting() {
        for &(len, grain) in &[(0, 1), (1, 1), (7, 8), (64, 1), (1000, 8), (1003, 13)] {
            let hits: Vec<AtomicUsize> = (0..len).map(|_| AtomicUsize::new(0)).collect();
            super::wide_each_scoped(len, grain, &|lo, hi| {
                for slot in &hits[lo..hi] {
                    slot.fetch_add(1, Ordering::Relaxed);
                }
            });
            for (i, slot) in hits.iter().enumerate() {
                assert_eq!(slot.load(Ordering::Relaxed), 1, "len={len} grain={grain} index={i}");
            }
        }
        // Nested call inside an active scoped batch must fall back inline without deadlocking.
        let total = AtomicUsize::new(0);
        super::wide_each_scoped(32, 4, &|lo, hi| {
            super::wide_each_scoped(hi - lo, 2, &|a, b| {
                total.fetch_add(b - a, Ordering::Relaxed);
            });
        });
        assert_eq!(total.load(Ordering::Relaxed), 32);
    }

    /// What a pass costs beyond its work (`VICTORY_PASSES_HOT`): passes of
    /// as many pieces as there are threads, each 20 us of work, with 300 us
    /// of the submitting thread's own work between them (as between a
    /// submission's passes), as before (the helpers asleep between passes)
    /// and with the helpers kept awake. Run with `cargo test --release -p
    /// victory-gpu -- --ignored --nocapture pass_overhead`.
    #[test]
    #[ignore = "benchmark"]
    fn pass_overhead() {
        const WORK: u64 = 20;
        const PASSES: usize = 400;
        let pieces = super::wide_threads() + 1;
        // `VICTORY_BENCH_LOAD=n`: n threads busy beside, as the title's are.
        let load: usize = std::env::var("VICTORY_BENCH_LOAD").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let busy_threads: Vec<_> = (0..load)
            .map(|_| {
                let stop = stop.clone();
                std::thread::spawn(move || {
                    let mut x = 0u64;
                    while !stop.load(Ordering::Relaxed) {
                        for i in 0..10_000u64 {
                            x = std::hint::black_box(x.wrapping_mul(31).wrapping_add(i));
                        }
                    }
                })
            })
            .collect();
        for (name, hot) in [("as before", 0), ("helpers hot", 2000)] {
            super::set_passes_hot(Some(hot));
            let _hot = super::hot();
            let mut took: Vec<f64> = Vec::with_capacity(PASSES);
            for _ in 0..PASSES {
                busy(300);
                let began = std::time::Instant::now();
                super::wide_each(pieces, |_| busy(WORK));
                took.push(began.elapsed().as_secs_f64() * 1e6 - WORK as f64);
            }
            took.sort_by(f64::total_cmp);
            let mean = took.iter().sum::<f64>() / PASSES as f64;
            println!(
                "{name} ({load} threads busy beside): {pieces} pieces of {WORK} us on {} threads and this one: beyond the work \
                 {mean:.1} us a pass in the mean, median {:.1}, p90 {:.1}; for 24 passes {:.2} ms",
                super::wide_threads(),
                took[PASSES / 2],
                took[PASSES * 9 / 10],
                mean * 24.0 / 1000.0
            );
        }
        super::set_passes_hot(None);
        stop.store(true, Ordering::Relaxed);
        busy_threads.into_iter().for_each(|t| t.join().unwrap());
    }

    /// With the helpers kept awake ([`super::hot`]), every job still runs
    /// once, and `wide` returns only when all have.
    #[test]
    fn hot_helpers_run_every_job() {
        super::set_passes_hot(Some(2000));
        let hot = super::hot();
        for n in [2usize, 3, 7, 40, 1000] {
            let done = Arc::new(AtomicUsize::new(0));
            let seen = done.clone();
            super::wide_each(n, move |_| {
                seen.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(done.load(Ordering::Relaxed), n);
        }
        drop(hot);
        super::set_passes_hot(None);
    }

    /// Every job runs once, however many there are, and `wide` returns
    /// only when all have.
    #[test]
    fn all_jobs_run_before_wide_returns() {
        for n in [0usize, 1, 2, 7, 300] {
            let ran = Arc::new(AtomicUsize::new(0));
            let jobs: Vec<Job> = (0..n)
                .map(|i| {
                    let ran = ran.clone();
                    Box::new(move || {
                        ran.fetch_add(i + 1, Ordering::Relaxed);
                    }) as Job
                })
                .collect();
            wide(jobs);
            assert_eq!(ran.load(Ordering::Relaxed), n * (n + 1) / 2, "{n} jobs");
        }
    }

    /// Copies cut into jobs copy every byte once: long ones, short ones
    /// and empty ones.
    #[test]
    fn copies_cut_into_jobs_copy_the_same_bytes() {
        let len = 3 * WIDE_JOB + 12345;
        let src: Vec<u8> = (0..len).map(|i| (i * 31 + i / 977) as u8).collect();
        let mut dst = vec![0u8; len];
        let (s, d) = (src.as_ptr() as usize, dst.as_mut_ptr() as usize);
        // Ranges of the buffer, each to the same offsets of the other.
        let cuts = [0, 1, 1, 4096, 70_000, WIDE_JOB + 3, 2 * WIDE_JOB + 3, 2 * WIDE_JOB + 9, len];
        let copies: Vec<(usize, usize, usize)> = cuts.windows(2).map(|w| (s + w[0], d + w[0], w[1] - w[0])).collect();
        let jobs = copy_jobs(copies, false);
        assert!(jobs.len() >= 3);
        wide(jobs);
        assert!(src == dst);
    }

    /// The pieces found on several threads are the ones a walk piece by
    /// piece finds, for copies that start anywhere in a 64 KiB piece of
    /// title memory and ranges that start and end anywhere.
    #[test]
    fn pieces_found_wide_are_those_found_one_by_one() {
        let len = 5 * WIDE_JOB / 2 + 777;
        let old: Vec<u8> = (0..len).map(|i| (i * 7 + i / 513) as u8).collect();
        let mut now = old.clone();
        // Changes: single bytes at piece edges, a run across two pieces,
        // the last byte, and nothing in between.
        for at in [0usize, 1, PIECE - 1, PIECE, 3 * PIECE + 5, WIDE_JOB - 1, WIDE_JOB, WIDE_JOB + PIECE / 2, 2 * WIDE_JOB + 9, len - 1] {
            now[at] ^= 0x5a;
        }
        for byte in &mut now[9 * PIECE - 40..9 * PIECE + 40] {
            *byte ^= 0x01;
        }
        let (data, before) = (now.as_ptr() as usize, old.as_ptr() as usize);
        let mut scans = Vec::new();
        let mut wanted = Vec::new();
        for start in [0usize, 4096, PIECE - 16, 0xd_b790_df00] {
            for (from, to) in [(0, len), (0, 1), (1, 2), (PIECE - 1, PIECE + 1), (3 * PIECE, 3 * PIECE), (12345, len - 1), (WIDE_JOB - 3, 2 * WIDE_JOB + 10)] {
                scans.push((data, before, start, from, to));
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    if now[at..at + n] != old[at..at + n] {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                wanted.push(pieces);
            }
        }
        // A scan of nothing (a range whose snapshot is gone).
        scans.push((0, 0, 0, 0, 0));
        wanted.push(Vec::new());
        assert_eq!(find_pieces(scans), wanted);
    }
}

/// What [`Shadow::copy_back`] does with a piece that differs from the
/// snapshot: `host` is the copy's bytes there, `old` the snapshot's. From
/// the first byte that differs to the last, title memory is read into
/// `title` (scratch, sized to that stretch) by `read` (the stretch's offset
/// in the piece, where to), the GPU's bytes are put in and `host` takes the
/// result. The stretch's offset in the piece and its length if that changed
/// title memory; none if nothing differs or title memory is not there.
/// `runs` takes the runs of the stretch (offsets into `title`, lengths)
/// whose bytes are the GPU's and differ from the title's as read: only
/// those are to be written, so a title write that lands between the read
/// and the write elsewhere in the stretch stays (upstream VIctory #2009).
/// `mask` is scratch.
fn back_piece(
    host: &mut [u8],
    old: &[u8],
    title: &mut Vec<u8>,
    mask: &mut Vec<u8>,
    runs: &mut Vec<(usize, usize)>,
    read: impl FnOnce(usize, &mut [u8]) -> bool,
) -> Option<(usize, usize)> {
    runs.clear();
    // From the first byte that differs to the last: title memory is read
    // and written there only (a shader that sets a few words of a piece
    // cost a read, a walk and a write of all 64 KiB of it).
    let first = first_difference(host, old)?;
    let last = last_difference(host, old).unwrap_or(first);
    let n = last + 1 - first;
    let (host, old) = (&mut host[first..=last], &old[first..=last]);
    title.clear();
    title.resize(n, 0);
    if !read(first, title) {
        return None;
    }
    // Title memory with the GPU's bytes put in; the copy takes the title's
    // bytes in turn.
    // Without a branch, so the loop runs many bytes at a time: the GPU's
    // byte where the copy's byte is not what it was before the submission
    // and the title left its byte as it was, else the title's. (With the
    // two searches above this was 44 ms a frame for 970 pieces.)
    // Where the shader and the title both changed a byte while the GPU ran,
    // the title's stays: the shader computed its byte from the copy's older
    // data (one cleared a bit of a record the title had already replaced,
    // and copying it back broke the title's object: an access violation
    // through 0xffffffff00000000; PalmVIDev e0b70476, VIctory f39c6c2).
    mask.clear();
    mask.resize(n, 0);
    let mut differs = 0u8;
    for (((t, h), o), m) in title.iter_mut().zip(host.iter_mut()).zip(old).zip(mask.iter_mut()) {
        let gpu = if (*h != *o) & (*t == *o) { 0xffu8 } else { 0 };
        let merged = (*t & !gpu) | (*h & gpu);
        *m = merged ^ *t;
        differs |= *m;
        *t = merged;
        *h = merged;
    }
    if differs == 0 {
        return None;
    }
    let mut i = 0;
    while i < n {
        while i < n && mask[i] == 0 {
            i += 1;
        }
        let start = i;
        while i < n && mask[i] != 0 {
            i += 1;
        }
        if i > start {
            runs.push((start, i - start));
        }
    }
    Some((first, n))
}

/// Since the last frame-rate line, of [`Shadow::merge_under_writes`]: pages
/// compared, changed runs put in, and their bytes.
static MERGED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Why [`Shadow::merge_under_writes`] last left the caller to wait.
static STALE_WHY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn note_stale(why: usize) {
    STALE_WHY.store(why, Ordering::Relaxed);
}

/// [`STALE_WHY`] in words (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn stale_why() -> &'static str {
    const WHY: [&str; 4] = [
        "the memory is not watched",
        "the journal does not say what was written",
        "more changed runs than a submission sends up",
        "no snapshot",
    ];
    WHY[STALE_WHY.load(Ordering::Relaxed).min(3)]
}

/// [`MERGED`], taken.
pub(crate) fn merged_stats() -> [u64; 3] {
    [0, 1, 2].map(|i| MERGED[i].swap(0, Ordering::Relaxed))
}

/// The runs of bytes where `now` differs from `was` (of one length), as
/// (offset, bytes) in order: every differing byte is in a run and no equal
/// byte is.
fn changed_runs(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    let n = now.len().min(was.len());
    let mut runs = Vec::new();
    let mut i = 0;
    while i < n {
        // Equal bytes, many at a time while they last (a page looked at
        // under a flight's writes hardly ever differs at all).
        while i + 512 <= n && now[i..i + 512] == was[i..i + 512] {
            i += 512;
        }
        while i + 8 <= n && now[i..i + 8] == was[i..i + 8] {
            i += 8;
        }
        while i < n && now[i] == was[i] {
            i += 1;
        }
        if i >= n {
            break;
        }
        let first = i;
        while i < n && now[i] != was[i] {
            i += 1;
        }
        runs.push((first, i - first));
    }
    runs
}

/// The kernel's page.
const KERNEL_PAGE: usize = 4096;

/// Whether a refresh looks if what counts as written is only what a landing
/// put there, and then sends nothing of it up (`VICTORY_LAND_ECHO=0`: it copies
/// and sends it, as before).
///
/// What shaders wrote comes down, goes into title memory and into the CPU's
/// side of the copy alike. In memory the kernel watches that is a write like
/// any other (it cannot be told as the guards' blocks can, `crate::land`), and
/// the next refresh of it copied the pages and sent them up again: in the dorm
/// 14.4 MB a frame of one copy of 90 MB whose 263 pieces were all fetched and
/// all sent, 28 of 72 MB over the bus in all (run submit-2). Only pages a
/// landing was noted in are compared, 4 KiB at a time: a page that is not the
/// same goes up whole, as before, and so does every other.
fn land_echo() -> bool {
    crate::toggled!("VICTORY_LAND_ECHO")
}

/// Since the last frame-rate line: bytes found to be a landing's alone, and
/// bytes a landing was noted in that were the title's too.
pub(crate) static ECHO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Title memory the title asked for write-combined (the console's 0x400
/// protection bit), as `[start, end)` ([`title_memory_write_combined`]).
static WRITE_COMBINED: RwLock<Vec<(u64, u64)>> = RwLock::new(Vec::new());

/// The title asked for `[at, at + len)` write-combined: its CPU writes the
/// memory and does not read it (reads of such memory are uncached on the
/// console, the GDK's read-back memory is cacheable).
pub fn title_memory_write_combined(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let mut all = WRITE_COMBINED.write().unwrap_or_else(|e| e.into_inner());
    all.push((at as u64, at.saturating_add(len) as u64));
    drop(all);
    crate::trim::write_combined_changed();
}

/// The title let go of `[at, at + len)` (`len` 0: of the allocation at `at`):
/// write-combined regions in it are forgotten.
pub(crate) fn write_combined_freed(at: usize, len: usize) {
    let (at, end) = (at as u64, at.saturating_add(len) as u64);
    let mut all = WRITE_COMBINED.write().unwrap_or_else(|e| e.into_inner());
    all.retain(|&(from, to)| {
        if len == 0 {
            from != at
        } else {
            to <= at || from >= end
        }
    });
    drop(all);
    crate::trim::write_combined_changed();
}

pub(crate) fn write_combined_ranges() -> Vec<(u64, u64)> {
    WRITE_COMBINED.read().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Whether all of `[start, start + len)` lies in write-combined title memory
/// (in one region the title asked for so: regions are hundreds of MB to GB).
fn is_write_combined(start: u64, len: u64) -> bool {
    let all = WRITE_COMBINED.read().unwrap_or_else(|e| e.into_inner());
    all.iter()
        .any(|&(from, to)| from <= start && start + len <= to)
}

/// Whether what shaders write into copies in the card's memory of
/// write-combined title memory stays on the card and is not compared,
/// fetched and merged into title memory (`VICTORY_WC_NO_BACK=0` disables; on by default).
fn wc_no_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WC_NO_BACK").is_none_or(|v| v != "0"))
}

/// The smallest copy whose shader writes [`wc_no_back`] leaves on the card,
/// in bytes (`VICTORY_WC_NO_BACK_MIN_KB`, default `1024` KiB = 1 MiB).
fn wc_no_back_min() -> u64 {
    static MIN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("VICTORY_WC_NO_BACK_MIN_KB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(1024)
            * 1024
    })
}

/// The active cutoff for leaving a WC copy's shader writes on the card.
fn wc_no_back_cutoff() -> Option<u64> {
    wc_no_back().then(wc_no_back_min)
}

/// Bytes shaders were declared to write in write-combined copies and that
/// were left on the card ([`wc_no_back`]), since the last frame-rate line.
pub(crate) static WC_LEFT: AtomicU64 = AtomicU64::new(0);

/// Whether a title buffer in write-combined memory gets one copy in card
/// memory the CPU maps (`D3D12_HEAP_TYPE_GPU_UPLOAD`, ReBAR) instead of two sides
/// (`VICTORY_WC_BAR=0` disables; on by default).
///
/// Read-only buffers (`!unordered`) always qualify at any size; shader-writable
/// buffers (`unordered`) qualify only from [`wc_no_back_cutoff`] up so small
/// shader results still feed CPU readbacks cleanly.
fn wc_bar(len: u64, unordered: bool) -> bool {
    static MODE: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let mode = MODE.get_or_init(|| std::env::var("VICTORY_WC_BAR").ok());
    wc_bar_allowed(mode.as_deref(), wc_no_back_cutoff(), len, unordered)
}

fn wc_bar_allowed(mode: Option<&str>, cutoff: Option<u64>, len: u64, unordered: bool) -> bool {
    match mode {
        Some("0") => false,
        Some("2") => true,
        None | Some("1") | Some(_) => !unordered || cutoff.is_some_and(|min| len >= min),
    }
}

/// A buffer of `size` bytes in card memory the CPU maps, for [`wc_bar`],
/// counted with the card sides of copies ([`card_limits`]).
fn wc_mapped_for(size: u64, written: bool) -> Option<(ID3D12Resource, *mut u8)> {
    let (_, most) = card_limits();
    if size >= 1 << 30 {
        return None;
    }
    let host = host()?;
    if let Some([budget, used, ..]) = host.video_memory()
        && !card_copy_vram_fits(
            budget,
            used,
            size,
            if budget <= (9 << 30) {
                crate::resource::targets_room_kept(Some(budget))
            } else {
                0
            },
            card_room_kept_on(),
        )
    {
        return None;
    }
    if CARD_BYTES[0].fetch_add(size, Ordering::Relaxed) + size > most {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let made = host.mapped_card_buffer(size, written);
    if made.is_none() {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
    }
    made
}

/// Whether a refresh of a copy in the card's memory takes, and sends up,
/// the dwords that title memory changed and no others
/// (`VICTORY_SEND_CHANGED=1`; off: the 64 KiB pages written since it last
/// took them, whole). Off since run tile1-0: the room lost its indirect light
/// and geometry exploded; run bis1-0, the same but for this, was right.
///
/// A page that counts as written is mostly not the title's doing, or not all
/// of it: a word the title wrote, and around it what shaders wrote and the
/// title never touched; or only what the relay put into title memory, which
/// the card and the CPU's side hold already ([`Shadow::card_merge_relay`]).
/// Sent up whole, such a page goes over whatever the card holds there that
/// did not come back yet, or never will (a write through a view nobody
/// declared): what stood on the card, newer, was gone.
///
/// What it rests on: the CPU's side is what the card's side was last known
/// to hold, for every range no shader may be writing (no refresh touches
/// the others). So a dword goes up only if title memory holds another value
/// of it than the CPU's side, which then holds it too; title memory is read
/// once, what is compared is what is stored and sent. Dwords, not bytes:
/// no shader writes less, and the title's bytes beside a changed one in its
/// dword are those the CPU's side holds.
///
/// A page never taken goes up whole as long as no shader's write was ever
/// declared for the copy. After that it is compared as any other: the CPU's
/// side and the card's began as zeros, both.
///
/// What it cannot know: that the title wrote a value over the same value.
/// Where a shader wrote in between, through a view nobody declared, the
/// shader's stays.
/// Whether a single-sided copy into GPU-readable write-combined memory skips
/// 256-byte blocks whose contents match what was last copied there (on by
/// default; `VICTORY_COPY_FILTER=0`: off; `check`: read back and verify every
/// skipped block). Adapted from `ReZOnGithub/VIctory-lap` `0388407` (GPL-3.0).
/// 0: off, 1: on, 2: check.
fn copy_filter() -> u8 {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_COPY_FILTER") {
        return u8::from(on && crate::copystat::mode() == 0);
    }
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_COPY_FILTER").as_deref() {
        Ok("0") => 0,
        Ok("check") => 2,
        _ => {
            #[cfg(feature = "diagnostics")]
            if crate::copystat::mode() != 0 {
                return 0;
            }
            1
        }
    })
}

/// Bytes [`Shadow::copy_filtered`] inspected, skipped as unchanged, written,
/// and (with `check`) skipped erroneously; reset on each telemetry line.
static FILTER: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Fast 64-bit hash over a block of up to 256 bytes (8-byte chunks + tail bytes).
fn block_hash(bytes: &[u8]) -> u64 {
    const K: [u64; 4] = [
        0x9e37_79b9_7f4a_7c15,
        0xc2b2_ae3d_27d4_eb4f,
        0x1656_67b1_9e37_79f9,
        0x27d4_eb2f_1656_67c5,
    ];
    let mut lanes = [
        0x243f_6a88_85a3_08d3u64,
        0x1319_8a2e_0370_7344,
        0xa409_3822_299f_31d0,
        0x082e_fa98_ec4e_6c89,
    ];
    let (words, rest) = bytes.as_chunks::<8>();
    for four in words.chunks(4) {
        for (lane, word) in four.iter().enumerate() {
            lanes[lane] = (lanes[lane] ^ u64::from_le_bytes(*word)).wrapping_mul(K[lane]).rotate_left(29);
        }
    }
    let mut h = lanes[0] ^ lanes[1].rotate_left(17) ^ lanes[2].rotate_left(31) ^ lanes[3].rotate_left(47);
    for &b in rest {
        h = (h ^ u64::from(b)).wrapping_mul(K[0]);
    }
    h = (h ^ bytes.len() as u64).wrapping_mul(K[1]);
    h ^ (h >> 32)
}

/// Telemetry summary of [`copy_filter`] per frame.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn filter_line(frames: f64) -> Option<String> {
    let f = [0, 1, 2, 3].map(|i| FILTER[i].swap(0, Ordering::Relaxed) as f64 / frames);
    (f[0] > 0.0).then(|| {
        format!(
            "copies into GPU-readable upload memory, per frame (VICTORY_COPY_FILTER): {:.1} MB inspected, {:.1} MB skipped unchanged, {:.1} MB written; check mismatches: {:.0} bytes",
            f[0] / 1e6,
            f[1] / 1e6,
            f[2] / 1e6,
            f[3]
        )
    })
}

fn send_changed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        #[cfg(feature = "diagnostics")]
        if crate::copystat::mode() != 0 {
            return false;
        }
        std::env::var_os("VICTORY_SEND_CHANGED").is_some_and(|v| v != "0")
    })
}

/// Since the last frame-rate line, of pages taken into copies in the
/// card's memory ([`send_changed`]): bytes compared, those of pages that
/// held the same, bytes to go up, and the runs they are.
static SEND: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`SEND`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn send_stats() -> [u64; 4] {
    [0, 1, 2, 3].map(|i| SEND[i].swap(0, Ordering::Relaxed))
}

/// Whether what shaders wrote goes into title memory run by run
/// ([`put_changed`]; on by default, `VICTORY_EXACT_BACK=0` writes the whole
/// stretch from the first changed byte to the last, as before).
pub(crate) fn exact_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EXACT_BACK").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line: pieces put back by [`put_changed`], the
/// writes they took, the bytes written, and the pieces whose runs were
/// joined over bytes that had not changed.
pub(crate) static PUT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The dwords (of title memory from `at` on) where `merged` differs from
/// `title`, as (offset, bytes) in order, joined where at most `gap` bytes
/// lie between.
fn dword_runs(at: usize, title: &[u8], merged: &[u8], gap: usize) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (from, n) in changed_runs(merged, title) {
        // Shaders write dwords: the whole of each.
        let lo = ((at + from) & !3).max(at) - at;
        let hi = ((at + from + n + 3) & !3).min(at + title.len()) - at;
        match runs.last_mut() {
            Some((a, len)) if lo <= *a + *len + gap => *len = (*len).max(hi - *a),
            _ => runs.push((lo, hi - lo)),
        }
    }
    runs
}

/// [`dword_runs`] with no gap, the fast way where it can be: a frame compares
/// 12 MB this way and finds 80,000 runs.
fn word_runs(at: usize, title: &[u8], held: &[u8]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    word_runs_into(at, title, held, &mut out);
    out
}

/// Reusable-buffer variant of [`word_runs`]: appends `(offset, len)` runs into
/// `out` after clearing it, avoiding per-page heap allocations in hot loops.
fn word_runs_into(at: usize, title: &[u8], held: &[u8], out: &mut Vec<(usize, usize)>) {
    out.clear();
    #[cfg(target_arch = "x86_64")]
    if at % 4 == 0 && title.len() % 4 == 0 && title.len() == held.len() && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2, and the lengths are the same.
        unsafe { word_runs_avx2_into(title, held, out) };
        return;
    }
    for (from, n) in changed_runs(held, title) {
        let lo = ((at + from) & !3).max(at) - at;
        let hi = ((at + from + n + 3) & !3).min(at + title.len()) - at;
        match out.last_mut() {
            Some((a, len)) if lo <= *a + *len => *len = (*len).max(hi - *a),
            _ => out.push((lo, hi - lo)),
        }
    }
}

/// # Safety
/// AVX2, and two slices of one length, whole words.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn word_runs_avx2_into(title: &[u8], held: &[u8], runs: &mut Vec<(usize, usize)>) {
    use std::arch::x86_64::*;
    let mut push = |from: usize, len: usize| match runs.last_mut() {
        Some((a, n)) if *a + *n == from => *n += len,
        _ => runs.push((from, len)),
    };
    let n = title.len();
    let mut i = 0;
    while i + 256 <= n {
        let mut differ = 0u64;
        for k in 0..8 {
            // SAFETY: inside both slices (`i + 256 <= n`).
            let same = unsafe {
                _mm256_cmpeq_epi32(
                    _mm256_loadu_si256(title.as_ptr().add(i + 32 * k).cast()),
                    _mm256_loadu_si256(held.as_ptr().add(i + 32 * k).cast()),
                )
            };
            differ |= u64::from(!_mm256_movemask_ps(_mm256_castsi256_ps(same)) as u8) << (8 * k);
        }
        while differ != 0 {
            let first = differ.trailing_zeros();
            let count = (differ >> first).trailing_ones();
            push(i + 4 * first as usize, 4 * count as usize);
            if first + count >= 64 {
                break;
            }
            differ &= u64::MAX << (first + count);
        }
        i += 256;
    }
    while i + 4 <= n {
        if title[i..i + 4] != held[i..i + 4] {
            push(i, 4);
        }
        i += 4;
    }
}

/// Whether the pages of [`Shadow::merge_under_writes`] are compared on several
/// threads (`VICTORY_UNDER_WIDE=0`: on the submitting one).
fn under_wide() -> bool {
    crate::toggled!("VICTORY_UNDER_WIDE")
}

/// What shaders wrote goes into title memory from `at` on: `title` is what
/// was read there, `merged` the same with their bytes put in. Only the
/// dwords that differ are written. The whole stretch from the first changed
/// byte to the last was: between the read and the write the title's own
/// threads, or data streamed in, may have written the bytes between (a heap
/// holds what shaders write beside what the CPU does), and those writes were
/// undone. Beside running title threads (the relay) that is a piece of
/// memory going back in time now and then: runs pool1, blame1 and seriess2
/// ended in the title decoding garbage.
///
/// shortcut: a piece with very many runs has them joined over small gaps,
/// where the old race is left.
fn put_changed(at: usize, title: &[u8], merged: &[u8]) -> usize {
    crate::watch::landing(at, title.len());
    if !exact_back() {
        crate::host::write_mapped(at as *mut u8, merged.as_ptr(), merged.len());
        return merged.len();
    }
    if crate::safecopy::on() {
        PUT[0].fetch_add(1, Ordering::Relaxed);
        PUT[2].fetch_add(merged.len() as u64, Ordering::Relaxed);
        let since = crate::watch::changes();
        // SAFETY: title memory; a page of it that is not there fails the
        // put, and the rest is put page by page.
        if unsafe { crate::safecopy::put_changed(at as *mut u8, title, merged) } {
            return merged.len();
        }
        let mut from = 0;
        while from < merged.len() {
            let n = (4096 - (at + from) % 4096).min(merged.len() - from);
            let (was, now) = (&title[from..from + n], &merged[from..from + n]);
            // SAFETY: as above.
            let put = || unsafe { crate::safecopy::put_changed((at + from) as *mut u8, was, now) };
            // A page that is away only while the runtime changes a mapping
            // beside it gets its bytes when that is done.
            if !put() && !crate::watch::again_after_change(since, put) {
                crate::watch::lost("what shaders wrote", at + from, n);
            }
            from += n;
        }
        return merged.len();
    }
    let mut runs = dword_runs(at, title, merged, 0);
    if runs.len() > 64 {
        runs = dword_runs(at, title, merged, 32);
        PUT[3].fetch_add(1, Ordering::Relaxed);
    }
    let mut written = 0;
    for &(from, n) in &runs {
        crate::host::write_mapped((at + from) as *mut u8, merged[from..].as_ptr(), n);
        written += n;
    }
    PUT[0].fetch_add(1, Ordering::Relaxed);
    PUT[1].fetch_add(runs.len() as u64, Ordering::Relaxed);
    PUT[2].fetch_add(written as u64, Ordering::Relaxed);
    written
}

/// For `crate::land`'s measurement: a piece as [`Shadow::card_merge_relay`]
/// lands it without `VICTORY_LAND`: `n` bytes at `now`, `held` what the CPU's
/// side held, both the caller's alone.
#[cfg(test)]
pub(crate) fn land_as_before(start: usize, now: usize, held: usize, n: usize, title: &mut Vec<u8>) {
    // SAFETY: the caller's.
    let (gpu, held) = unsafe { (std::slice::from_raw_parts(now as *const u8, n), std::slice::from_raw_parts_mut(held as *mut u8, n)) };
    let Some(first) = first_difference(gpu, held) else {
        return;
    };
    let last = last_difference(gpu, held).unwrap_or(first);
    let n = last + 1 - first;
    title.clear();
    title.resize(n, 0);
    assert!(crate::host::read_into((start + first) as *const u8, title));
    let was = title.clone();
    if merge_piece(&gpu[first..=last], &mut held[first..=last], title) {
        put_changed(start + first, &was, title);
    }
}

#[cfg(test)]
mod merge_tests {
    use super::{PIECE, back_piece, changed_runs, dword_runs, put_changed, word_runs};

    /// A piece put back takes the GPU's bytes where the copy changed and
    /// the title's everywhere else, reads and writes title memory only from
    /// the first change to the last, and its scratch holds that stretch and
    /// no more: not the 64 KiB per range it once was.
    #[test]
    fn a_piece_put_back_reads_only_its_stretch() {
        let old: Vec<u8> = (0..PIECE).map(|i| (i * 7 + i / 251) as u8).collect();
        // The title wrote 7 and 40,000 since the snapshot; the GPU wrote 5,
        // 9 and 40,000 (the GPU's byte wins where both wrote).
        let mut title_memory = old.clone();
        title_memory[7] ^= 0x11;
        title_memory[40_000] ^= 0x22;
        let mut host = old.clone();
        for at in [5, 9] {
            host[at] ^= 0x33;
        }
        let gpu = host.clone();
        let mut scratch = Vec::new();
        let (mut mask, mut runs) = (Vec::new(), Vec::new());
        let mut asked = None;
        let read = |first: usize, into: &mut [u8]| {
            asked = Some((first, into.len()));
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((5, 5)));
        assert_eq!(asked, Some((5, 5)));
        let mut wanted = title_memory[5..10].to_vec();
        wanted[0] = gpu[5];
        wanted[4] = gpu[9];
        assert_eq!(scratch, wanted);
        assert_eq!(host[5..10], wanted);
        // Only the GPU's two bytes are written back (upstream #2009).
        assert_eq!(runs, [(0, 1), (4, 1)]);
        // The copy outside the stretch is left as it was.
        assert!(host[..5] == gpu[..5] && host[10..] == gpu[10..]);
        assert!(scratch.capacity() < PIECE / 2, "scratch of {} bytes for a stretch of 5", scratch.capacity());

        // Nothing differs: title memory is not read.
        let mut same = old.clone();
        assert_eq!(back_piece(&mut same, &old, &mut scratch, &mut mask, &mut runs, |_, _| unreachable!()), None);
        // Title memory not there: nothing to write, the copy unchanged.
        let mut host = gpu.clone();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, _| false), None);
        assert!(host == gpu);
        // The GPU wrote what the title holds already: nothing to write.
        let mut title_memory = old.clone();
        title_memory[5] = gpu[5];
        title_memory[9] = gpu[9];
        let mut host = gpu.clone();
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), None);
        // A whole piece changed: the scratch grows to it.
        let mut host: Vec<u8> = old.iter().map(|b| !b).collect();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, into| into.len() == PIECE), Some((0, PIECE)));
        assert_eq!(scratch.len(), PIECE);
    }

    /// A byte the shader and the title both changed while the GPU ran keeps
    /// the title's (the shader computed it from the copy's older data); a
    /// byte only the shader changed goes back, and only such bytes are in
    /// the runs to write (PalmVIDev e0b70476, upstream #2009).
    #[test]
    fn a_byte_both_changed_keeps_the_titles_and_only_gpu_bytes_are_written() {
        let old = vec![1u8, 2, 3, 4, 5, 6];
        let mut host = old.clone();
        host[1] = 20; // the GPU alone
        host[3] = 40; // both
        host[4] = 50; // the GPU alone
        let mut title_memory = old.clone();
        title_memory[3] = 44;
        title_memory[5] = 66; // the title alone
        let (mut scratch, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((1, 4)));
        assert_eq!(scratch, [20, 3, 44, 50], "the title's byte where both changed");
        assert_eq!(host[1..5], [20, 3, 44, 50], "the copy takes the result");
        assert_eq!(runs, [(0, 1), (3, 1)], "the GPU's bytes only");
    }


    /// What shaders wrote reaches a page that is away only while the runtime
    /// changes a mapping; a page that stays away loses it, and nothing else.
    #[test]
    fn a_put_waits_for_a_change_of_mapping() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // SAFETY: a reservation of ours, nothing of it committed.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(at, 0);
        put_changed(at, &[0; 64], &[3; 64]);
        let (began, wait) = std::sync::mpsc::channel();
        let change = std::thread::spawn(move || {
            let _changing = crate::watch::title_memory_remapping();
            began.send(()).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(50));
            // SAFETY: the reservation's first page.
            assert!(!unsafe { VirtualAlloc(at as _, 4096, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        });
        wait.recv().unwrap();
        put_changed(at, &[0; 64], &[1; 64]);
        change.join().unwrap();
        // SAFETY: committed by now.
        assert_eq!(unsafe { std::slice::from_raw_parts(at as *const u8, 64) }, [1; 64]);
        // SAFETY: our reservation.
        unsafe { VirtualFree(at as _, 0, MEM_RELEASE) };
    }

    /// Whole dwords around every changed byte and no other, whatever the
    /// alignment; small gaps joined only when asked.
    #[test]
    fn dword_runs_hold_the_dwords_that_changed() {
        let title: Vec<u8> = (0..200u32).map(|i| (i * 7 + 3) as u8).collect();
        for at in [0x1000usize, 0x1001, 0x1002, 0x1003] {
            for changes in [vec![0], vec![199], vec![5, 6], vec![8, 12, 40, 41, 43, 120]] {
                let mut merged = title.clone();
                for &c in &changes {
                    merged[c] ^= 0x55;
                }
                let runs = dword_runs(at, &title, &merged, 0);
                let held: Vec<usize> = runs.iter().flat_map(|&(a, n)| a..a + n).collect();
                let mut expect: Vec<usize> = (0..200).filter(|i| changes.iter().any(|c| (at + c) / 4 == (at + i) / 4)).collect();
                expect.dedup();
                assert_eq!(held, expect, "{at:#x} {changes:?}");
                let joined = dword_runs(at, &title, &merged, 32);
                assert!(joined.len() <= runs.len());
                assert!(runs.iter().all(|r| joined.iter().any(|j| j.0 <= r.0 && r.0 + r.1 <= j.0 + j.1)));
            }
        }
        assert!(dword_runs(0, &title, &title, 0).is_empty());
    }

    /// The runs hold exactly the bytes that differ: putting them into the
    /// old bytes gives the new ones, and no run holds an equal byte.
    /// What looking at a page that did not change costs, against the look
    /// eight bytes at a time that it was (a frame has some 250 of them, on
    /// the submitting thread). Run with `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn runs_of_equal_pages() {
        let (a, b) = (vec![7u8; 64 << 10], vec![7u8; 64 << 10]);
        let eights = || {
            let (now, was) = (std::hint::black_box(&a), std::hint::black_box(&b));
            let mut i = 0;
            while i + 8 <= now.len() && now[i..i + 8] == was[i..i + 8] {
                i += 8;
            }
            std::hint::black_box(i);
        };
        let best = |f: &dyn Fn()| {
            (0..500)
                .map(|_| {
                    let t = std::time::Instant::now();
                    f();
                    t.elapsed().as_secs_f64() * 1e6
                })
                .fold(f64::MAX, f64::min)
        };
        let runs = || drop(std::hint::black_box(changed_runs(std::hint::black_box(&a), std::hint::black_box(&b))));
        println!("64 KiB that are the same: {:.1} us by eights, {:.1} us now", best(&eights), best(&runs));
    }

    #[test]
    fn word_runs_are_the_dword_runs() {
        let mut seed = 7u32;
        let mut random = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        for round in 0..200 {
            let n = 4 * (random() as usize % 400);
            let was: Vec<u8> = (0..n).map(|_| random() as u8).collect();
            let mut now = was.clone();
            for _ in 0..random() % 200 {
                if n == 0 {
                    break;
                }
                let at = random() as usize % n;
                let len = (random() as usize % 24).min(n - at);
                for b in &mut now[at..at + len] {
                    *b = random() as u8;
                }
            }
            assert_eq!(word_runs(0x1000, &now, &was), dword_runs(0x1000, &now, &was, 0), "round {round}");
        }
    }

    #[test]
    fn word_runs_match_dword_runs_across_64kib_chunk() {
        let was = vec![0x3Au8; 64 << 10];
        let mut now = was.clone();
        for at in [0, 3, 4, 31, 32, 33, 63, 64, 4095, 4096, 32767, 32768, 65532, 65535] {
            now[at] ^= 0x81;
        }
        assert_eq!(word_runs(0x10000, &now, &was), dword_runs(0x10000, &now, &was, 0));
    }

    #[test]
    fn changed_runs_are_exactly_the_bytes_that_differ() {
        let was: Vec<u8> = (0..300u32).map(|i| (i * 13 + 5) as u8).collect();
        for changes in [vec![], vec![0], vec![299], vec![7, 8, 9], vec![7, 9], vec![15, 16, 17, 23, 24, 64, 65, 66, 67, 68, 69, 70, 71, 72, 298, 299]] {
            let mut now = was.clone();
            for &at in &changes {
                now[at] ^= 0x41;
            }
            let runs = changed_runs(&now, &was);
            let mut put = was.clone();
            let mut held = Vec::new();
            for &(at, n) in &runs {
                assert!(n > 0);
                put[at..at + n].copy_from_slice(&now[at..at + n]);
                held.extend(at..at + n);
            }
            assert_eq!(put, now, "{changes:?}");
            assert_eq!(held, changes, "{changes:?}");
            // Runs do not touch: two that did would be one.
            assert!(runs.windows(2).all(|w| w[0].0 + w[0].1 < w[1].0), "{changes:?}");
        }
        assert!(changed_runs(&[], &[]).is_empty());
    }
}

/// Host copies alive (also those only a list, a descriptor pass or a
/// snapshot still holds) and the bytes of title memory they copy.
static LIVE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

impl Drop for Shadow {
    fn drop(&mut self) {
        crate::host::lazy::forget(self.id);
        if self.place.is_some() {
            // Never counted with the copies (`Shadow::placed`).
            crate::inplace::gone(self.window, self.len);
            return;
        }
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(self.len, Ordering::Relaxed);
        if self.kept.get_mut().unwrap_or_else(|e| e.into_inner()).1 {
            KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
        }
        let window = self.window;
        if self.mapped && window {
            WINDOW_MAPPED_BYTES.fetch_sub(self.len, Ordering::Relaxed);
        } else if self.mapped {
            // A write-combined buffer's (`wc_bar`), counted with card sides.
            CARD_BYTES[0].fetch_sub(self.width(), Ordering::Relaxed);
        }
        if let Some(card) = &mut self.card {
            if card.vram_counted {
                if window {
                    WINDOW_CARD_BYTES.fetch_sub(card.size, Ordering::Relaxed);
                } else {
                    CARD_BYTES[0].fetch_sub(card.size, Ordering::Relaxed);
                }
            }
            if card.by_address_vram {
                BY_ADDRESS_USED.fetch_sub(card.size, Ordering::Relaxed);
            }
            if let Some(before) = card.before.take() {
                CARD_BYTES[1].fetch_sub(card_hash_bytes(card.size), Ordering::Relaxed);
                if let Some(class) = before.class {
                    hash_give(class, before.buffer, before.gpu);
                }
            }
        }
    }
}

/// Whether a copy's snapshot is kept from one submission to the next and
/// only the pieces that changed in between are taken again
/// (`VICTORY_KEEP_SNAPSHOTS=1`; off by default).
///
/// A snapshot is the copy's bytes before a submission, to find what its
/// shaders wrote. Taken anew for every submission it is 1,050 MB of copying
/// a frame (72-86 ms in gameplay, runs 61 and 62) for buffers of which
/// 100 MB changed. Kept, a piece of it is taken again only after something
/// changed the copy there: a refresh from title memory ([`Shadow::copy`]),
/// shader writes found after a submission, or the bytes put back then
/// ([`Shadow::copy_back`]).
///
/// What it assumes, and why it is not on by default: that nothing else
/// writes a copy. A shader that writes a buffer through a view we did not
/// declare as written (we declare the unordered-access views of shaders
/// that can store) changes the copy unseen; with a fresh snapshot that
/// write is simply never put back, with a kept one it would be taken for a
/// write of a later submission and put back then, over whatever the title
/// wrote there since.
fn keeps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_SNAPSHOTS").is_some_and(|v| v == "1"))
}

/// Bytes of the snapshots kept, and the most that may be.
static KEPT_BYTES: AtomicU64 = AtomicU64::new(0);
/// `VICTORY_KEEP_SNAPSHOTS_MB`, 256 unless set (it was 768: run 80, with
/// kept snapshots beside copies in the card's memory, ran the PC out of
/// memory in 27 s; kept snapshots are the PC's memory, all of it resident).
fn kept_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_KEEP_SNAPSHOTS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(256) << 20
    })
}

/// The 64 KiB pieces, cut at multiples of 64 KiB of title memory, that
/// hold offsets `[from, to)` of a copy of memory from `start` on
/// (`from < to`); piece 0 holds offset 0.
fn pieces_of(start: usize, from: usize, to: usize) -> std::ops::Range<usize> {
    let first = start / PIECE;
    (start + from) / PIECE - first..(start + to - 1) / PIECE - first + 1
}

/// The offsets that piece `piece` holds of a copy of `len` bytes of memory
/// from `start` on.
fn piece_at(start: usize, len: usize, piece: usize) -> (usize, usize) {
    let first = start / PIECE;
    let lo = ((first + piece) * PIECE).saturating_sub(start);
    let hi = ((first + piece + 1) * PIECE - start).min(len);
    (lo, hi)
}

#[cfg(test)]
mod piece_tests {
    use super::{PIECE, piece_at, pieces_of};

    /// The pieces cover a copy without gaps, each cut where the compare
    /// cuts (at multiples of 64 KiB of title memory).
    #[test]
    fn pieces_cover_the_copy_as_the_compare_cuts_it() {
        for start in [0usize, 1, 4096, PIECE - 1, PIECE, PIECE + 77, 5 * PIECE + 12345] {
            for len in [1usize, 100, PIECE - 1, PIECE, PIECE + 1, 3 * PIECE + 500] {
                let count = pieces_of(start, 0, len).end;
                let mut at = 0;
                for piece in 0..count {
                    let (lo, hi) = piece_at(start, len, piece);
                    assert_eq!(lo, at, "{start} {len} {piece}");
                    // As `Shadow::differing` cuts: to the next multiple.
                    let n = (PIECE - (start + at) % PIECE).min(len - at);
                    assert_eq!(hi, at + n, "{start} {len} {piece}");
                    assert_eq!(pieces_of(start, lo, hi), piece..piece + 1);
                    assert_eq!(pieces_of(start, hi - 1, hi), piece..piece + 1);
                    at = hi;
                }
                assert_eq!(at, len, "{start} {len}");
                assert_eq!(pieces_of(start, 0, len), 0..count);
            }
        }
    }
}

/// The pages of `[a, e)` (title addresses, `a < e`) that a copy whose
/// first page is `base` must take from title memory before it holds the
/// title's bytes: those it never took (`copied` 0), whether or not the
/// title wrote them since tracking began, and those `written` (as
/// `crate::watch::writes` gives it, by page in order) shows written after
/// the copy took them. As [`Shadow::copy_stale`] decides it.
///
/// [`Shadow::stale_under_writes`] and [`Shadow::merge_under_writes`] looked
/// at `written` alone, so a page of a range shaders may be writing that the
/// copy never took, and the title had not written lately, was neither
/// merged nor a reason to settle; the refresh leaves such ranges alone, and
/// shaders read zeros there (fxceless/victory-fork#206: missing geometry
/// with `VICTORY_LATE_WAIT`/`VICTORY_RELAY`).
#[cfg(test)]
fn stale_pages_in(base: usize, copied: &[u64], a: usize, e: usize, written: &[(usize, u64)]) -> Vec<usize> {
    (a / PAGE..e.div_ceil(PAGE))
        .filter(|&page| page >= base)
        .filter(|&page| match copied.get(page - base) {
            None => false,
            Some(0) => true,
            Some(&at) => written
                .binary_search_by_key(&page, |&(p, _)| p)
                .is_ok_and(|i| written[i].1 > at),
        })
        .collect()
}

fn stale_pages_in_atomic(
    base: usize,
    copied: &[AtomicU64],
    all_copied: bool,
    a: usize,
    e: usize,
    written: &[(usize, u64)],
) -> Vec<usize> {
    stale_pages_taken_in_atomic(base, copied, all_copied, a, e, written)
        .into_iter()
        .map(|(page, _)| page)
        .collect()
}

/// Linear two-pointer variant returning `(page, taken)` pairs in ascending page
/// order (`taken == 0` means the copy never took it).
fn stale_pages_taken_in_atomic(
    base: usize,
    copied: &[AtomicU64],
    all_copied: bool,
    a: usize,
    e: usize,
    written: &[(usize, u64)],
) -> Vec<(usize, u64)> {
    let first = (a / PAGE).max(base);
    let last_excl = e.div_ceil(PAGE).min(base + copied.len());
    if first >= last_excl {
        return Vec::new();
    }
    if all_copied {
        if written.is_empty() {
            return Vec::new();
        }
        let start_idx = written.partition_point(|&(p, _)| p < first);
        let mut out = Vec::with_capacity((written.len() - start_idx).min(last_excl - first));
        let mut prev = None;
        for &(page, w) in &written[start_idx..] {
            if page >= last_excl {
                break;
            }
            if prev == Some(page) {
                continue;
            }
            prev = Some(page);
            let taken = copied[page - base].load(Ordering::Acquire);
            if w > taken {
                out.push((page, taken));
            }
        }
        return out;
    }
    let mut wi = written.partition_point(|&(p, _)| p < first);
    let mut out = Vec::new();
    for page in first..last_excl {
        let taken = copied[page - base].load(Ordering::Acquire);
        while wi < written.len() && written[wi].0 < page {
            wi += 1;
        }
        if taken == 0 || (wi < written.len() && written[wi].0 == page && written[wi].1 > taken) {
            out.push((page, taken));
        }
    }
    out
}

/// `runs` (from, to, whether the copy held it before), cut in those of pages
/// held before (`pages`: page number and asking, in order) to the parts of
/// each page that were written since (`parts`: a bit for each 4 KiB).
fn by_parts(runs: Vec<(usize, usize, bool)>, pages: &[(usize, u64)], parts: &[u16]) -> Vec<(usize, usize, bool)> {
    const PART: usize = PAGE / 16;
    if parts.iter().all(|&p| p == u16::MAX) {
        return runs;
    }
    let mut out: Vec<(usize, usize, bool)> = Vec::with_capacity(runs.len() + pages.len());
    let mut pages = pages.iter().zip(parts).peekable();
    for (from, to, known) in runs {
        if !known {
            out.push((from, to, known));
            continue;
        }
        while let Some((&(page, _), &parts)) = pages.next_if(|((page, _), _)| page * PAGE < to) {
            for (first, past) in crate::watch::part_runs(parts) {
                let (a, b) = ((page * PAGE + first * PART).max(from), (page * PAGE + past * PART).min(to));
                if a >= b {
                    continue;
                }
                match out.last_mut() {
                    Some((_, end, true)) if *end == a => *end = b,
                    _ => out.push((a, b, true)),
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod landing_tests {
    use super::{KERNEL_PAGE, Shadow};

    /// A page that only a landing wrote is not sent up again; one the title
    /// wrote too is, and so is every page no landing was noted in.
    #[test]
    fn what_a_landing_wrote_is_not_sent_up_again() {
        const PAGES: usize = 6;
        let room = vec![7u8; (PAGES + 1) * KERNEL_PAGE];
        let title = room.as_ptr() as usize;
        let title = title.next_multiple_of(KERNEL_PAGE);
        let mut side = vec![7u8; PAGES * KERNEL_PAGE];
        let copy = Shadow::unbacked(title as u64, side.as_mut_ptr(), side.len() as u64, true);
        let write = |page: usize| {
            // SAFETY: in `room`.
            unsafe { ((title + page * KERNEL_PAGE + 9) as *mut u8).write_volatile(8) }
        };
        let page = |from: usize, to: usize| (title + from * KERNEL_PAGE, title + to * KERNEL_PAGE);
        copy.note_landing(KERNEL_PAGE, 4 * KERNEL_PAGE);
        // Page 2: the title's too.
        write(2);
        let (from, to) = page(0, 6);
        copy.take_landed(from, to);
        let mut dirty = copy.take_dirty();
        dirty.sort_unstable();
        let part = |a: usize, b: usize| (a * KERNEL_PAGE, b * KERNEL_PAGE);
        assert_eq!(super::joined(dirty), [part(0, 1), part(2, 3), part(4, 6)]);
        assert_eq!(side[2 * KERNEL_PAGE + 9], 8);
        // Looked at: from here on as any other.
        let (from, to) = page(1, 2);
        copy.take_landed(from, to);
        assert_eq!(copy.take_dirty(), [part(1, 2)]);
        // In part: looked at again when the rest is.
        copy.note_landing(3 * KERNEL_PAGE, 3 * KERNEL_PAGE + 1);
        let (from, to) = page(3, 4);
        copy.take_landed(from, from + 100);
        copy.take_landed(from, to);
        assert_eq!(copy.take_dirty(), []);
        drop(room);
    }

    #[test]
    fn take_batches_dirty_runs_for_whole_and_diff_paths() {
        use super::PAGE;
        const PAGES: usize = 3;
        let mut room = vec![0x11u8; (PAGES + 1) * PAGE];
        let title = (room.as_ptr() as usize).next_multiple_of(PAGE);
        let title_off = title - room.as_ptr() as usize;
        let mut side = vec![0u8; PAGES * PAGE];
        let copy = Shadow::unbacked(title as u64, side.as_mut_ptr(), side.len() as u64, true);
        copy.changes_only.store(true, std::sync::atomic::Ordering::Relaxed);

        // Whole path (`known == false`, `before` unset): marks entire range dirty in one run.
        copy.take(title, title + PAGES * PAGE, false);
        assert_eq!(copy.take_dirty(), [(0, PAGES * PAGE)]);
        assert!(side.iter().all(|&b| b == 0x11));

        // Diff path (`known == true`): modifies two dwords on separate pages.
        room[title_off + 64..title_off + 68].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        room[title_off + 2 * PAGE + 128..title_off + 2 * PAGE + 132].copy_from_slice(&0xCAFE_BABEu32.to_le_bytes());
        copy.take(title, title + PAGES * PAGE, true);
        let mut dirty = copy.take_dirty();
        dirty.sort_unstable();
        assert_eq!(dirty, [(64, 68), (2 * PAGE + 128, 2 * PAGE + 132)]);
        assert_eq!(&side[64..68], &0xDEAD_BEEFu32.to_le_bytes());
        assert_eq!(&side[2 * PAGE + 128..2 * PAGE + 132], &0xCAFE_BABEu32.to_le_bytes());

        // Unchanged diff path produces zero dirty runs.
        copy.take(title, title + PAGES * PAGE, true);
        assert_eq!(copy.take_dirty(), []);
    }
}

#[cfg(test)]
mod parts_tests {
    use super::{PAGE, by_parts};

    #[test]
    fn runs_are_cut_to_the_parts_written() {
        const P: usize = PAGE / 16;
        let at = |page: usize, part: usize| page * PAGE + part * P;
        // Pages 10 and 11 again (from the middle of 10's part 1 on), 12
        // never taken, 14 again.
        let runs = vec![
            (at(10, 1) + 100, at(12, 0), true),
            (at(12, 0), at(13, 0), false),
            (at(14, 0), at(14, 9) + 7, true),
        ];
        let pages = [(10, 5), (11, 5), (14, 6)];
        assert_eq!(by_parts(runs.clone(), &pages, &[u16::MAX; 3]), runs);
        assert_eq!(
            by_parts(runs, &pages, &[0b1000_0000_0000_0011, 0b11, 0b10_0000_0000]),
            [
                (at(10, 1) + 100, at(10, 2), true),
                (at(10, 15), at(11, 2), true),
                (at(12, 0), at(13, 0), false),
                (at(14, 9), at(14, 9) + 7, true),
            ]
        );
    }
}

#[cfg(test)]
mod stale_tests {
    use super::*;

    #[test]
    fn pages_never_taken_are_stale_written_or_not() {
        let base = 0x100;
        let copied = [5, 0, 5, 5];
        let at = |page: usize| page * PAGE;
        // Page 0x101 was never taken; page 0x102 was written after it was
        // taken, page 0x103 before.
        let written = [(0x102, 6), (0x103, 4)];
        assert_eq!(stale_pages_in(base, &copied, at(0x100), at(0x104), &written), [0x101, 0x102]);
        // Part of a page counts as the page; pages outside the copy do not.
        assert_eq!(stale_pages_in(base, &copied, at(0x101) + 8, at(0x101) + 16, &[]), [0x101]);
        assert!(stale_pages_in(base, &copied, at(0x104), at(0x106), &[(0x104, 9)]).is_empty());
    }
}

/// Copies of windows outside buffers let go since the start, and their
/// bytes.
static LET_GO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the memory line: the windows let go since the start and their
/// bytes, and of the bytes of the windows alive, how many lie between the
/// lowest and the highest address ever asked for in each.
#[cfg(feature = "diagnostics")]
pub(crate) fn windows() -> [u64; 3] {
    let asked: u64 = {
        let loose = LOOSE.read();
        loose
            .values()
            .map(|s| {
                let low = s.asked[0].load(Ordering::Relaxed);
                let high = s.asked[1].load(Ordering::Relaxed);
                high.saturating_sub(low)
            })
            .sum()
    };
    [LET_GO[0].load(Ordering::Relaxed), LET_GO[1].load(Ordering::Relaxed), asked]
}

/// For the memory line, of the windows alive: the bytes of their pages
/// ever copied from title memory (the rest of each window is memory the
/// host zeroed and nothing read: what a window made no bigger than what is
/// read would not hold); the windows a descriptor slot shows and their
/// bytes (they stay until the title writes the slot again); the windows a
/// list or a pass over the heap holds and their bytes; the windows asked
/// for without a length (root views, which keep the 4 MiB grid) and their
/// bytes; and the window grid in bytes ([`window`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn window_use() -> [u64; 8] {
    let mut out = [0u64; 8];
    let loose = LOOSE.read();
    for s in loose.values() {
        let pages = s.copied.iter().filter(|at| at.load(Ordering::Relaxed) != 0).count() as u64;
        out[0] += (pages * PAGE as u64).min(s.len);
        if crate::host::references(&s.buffer) > 1 {
            out[1] += 1;
            out[2] += s.len;
        }
        if Arc::strong_count(s) > 1 {
            out[3] += 1;
            out[4] += s.len;
        }
        if s.unsized_asks.load(Ordering::Relaxed) > 0 {
            out[5] += 1;
            out[6] += s.len;
        }
    }
    out[7] = window();
    out
}

/// Lets go of the copies of windows outside buffers that nothing names any
/// more. They were never freed, and the world's streaming keeps asking for
/// new ones: 648 windows (2.8 GB) when the cutscene began, 974 (4.3 GB)
/// eight minutes later (run 24). A window goes when
/// - only the table of windows holds its copy: no list not yet reset reads
///   or writes it, no pass over the heap keeps its range, no submission is
///   comparing it;
/// - only the copy holds its host buffer: no descriptor slot views it (a
///   slot keeps the buffer it views, `HostHeap::kept`), so no draw can read
///   it through a slot made earlier;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next read of that memory makes a new copy and copies the window
/// again. Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    const IDLE_FRAMES: u64 = 4;
    CARDED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|w| w.strong_count() > 0);
    let gone: Vec<Arc<Shadow>> = {
        // Held from the look to the removal: `loose` hands a copy out
        // under the same lock, so none is handed out in between.
        let mut map = LOOSE.write();
        if map.is_empty() {
            return;
        }
        let idle_ms = crate::host::ram_idle_ms(crate::host::available_physical_ram());
        let idle: Vec<(u64, u64)> = map
            .iter()
            .filter(|(_, s)| {
                Arc::strong_count(s) == 1
                    && crate::host::long_ago(s.used.load(Ordering::Relaxed), idle_ms, IDLE_FRAMES)
                    && crate::host::references(&s.buffer) == 1
            })
            .map(|(key, _)| *key)
            .collect();
        idle.into_iter().filter_map(|key| map.remove(&key)).collect()
    };
    if !gone.is_empty() {
        let (went, bytes) = (gone.len(), gone.iter().map(|s| s.len).sum::<u64>());
        crate::host::trail(|| {
            format!("sweep: {went} host copies of windows of title memory let go ({} KiB), held by no list and no slot", bytes >> 10)
        });
    }
    for shadow in gone {
        LET_GO[0].fetch_add(1, Ordering::Relaxed);
        LET_GO[1].fetch_add(shadow.len, Ordering::Relaxed);
        // Nothing runs now and nothing names it: freed at once unless a
        // submission is running after all.
        crate::host::retire(shadow);
    }
}

/// For the memory line: host copies alive and their bytes, of them the
/// windows of memory outside buffers and their bytes, and the snapshot
/// buffers kept for reuse and the bytes they reserve.
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 6] {
    let (windows, window_bytes) = {
        let loose = LOOSE.read();
        // Each copy once: a window may stand under several keys.
        let mut seen = std::collections::HashSet::new();
        let bytes: u64 = loose
            .values()
            .filter(|s| seen.insert(Arc::as_ptr(s) as usize))
            .map(|s| s.len)
            .sum();
        (seen.len() as u64, bytes)
    };
    let (kept, kept_bytes) = {
        let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        (pool.len() as u64, pool.iter().map(|v| v.capacity() as u64).sum::<u64>())
    };
    [
        LIVE[0].load(Ordering::Relaxed),
        LIVE[1].load(Ordering::Relaxed),
        windows,
        window_bytes,
        kept,
        kept_bytes,
    ]
}

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent mapping
// written only on the submitting thread.
unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}

impl Shadow {
    /// The host GPU address of a title address inside the buffer.
    pub(crate) fn gpu(&self, address: u64) -> u64 {
        self.gpu + (address - self.start)
    }

    /// The title memory the copy is of: its start and length.
    pub(crate) fn span(&self) -> (u64, u64) {
        (self.start, self.len)
    }

    /// The offset of a title address in the copy, if it lies in it.
    pub(crate) fn offset_in(&self, address: u64) -> Option<u64> {
        address.checked_sub(self.start).filter(|&at| at < self.len)
    }

    /// Bytes from a title address to the buffer's end.
    pub(crate) fn left(&self, address: u64) -> u64 {
        (self.start + self.len).saturating_sub(address)
    }

    /// Whether the memory behind the copy turned out not to be write-watched:
    /// every refresh then copies its whole range.
    pub(crate) fn unwatched(&self) -> bool {
        self.watched.load(Ordering::Relaxed) == NOT_WATCHED
    }

    /// Whether a submission asks the kernel about the copy's ranges ahead:
    /// not of memory that is not watched, nor of view memory, which the
    /// kernel would refuse (and with it the ranges asked about together).
    pub(crate) fn asked_ahead(&self) -> bool {
        let watched = self.watched.load(Ordering::Relaxed);
        watched != NOT_WATCHED && (watched != GUARDED || !crate::watch::light())
    }

    /// The copy's own number (see the field).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Whether it is no copy but title memory in place (`crate::inplace`).
    pub(crate) fn in_place(&self) -> bool {
        self.place.is_some()
    }

    /// Offset of a title address from the buffer's start.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        address - self.start + self.place.as_ref().map_or(0, |place| place.1)
    }

    /// Title memory `[start, start + len)` in place: `placed` is a buffer
    /// over it in a heap opened on it. Shaped as a copy so that everything
    /// that binds, views or keeps a copy works on it unchanged; what
    /// copies does nothing ([`Shadow::update`], [`Shadow::gpu_writes`]).
    fn placed(placed: crate::inplace::Placed, start: u64, len: u64, window: bool) -> Shadow {
        crate::host::name(&placed.buffer, || format!("title memory {start:#x}+{len:#x} in place"));
        let mut shadow = Shadow::new(placed.buffer, start as *mut u8, placed.gpu, start, len);
        // Not a copy: not counted with them, and nothing asks what the
        // title wrote there.
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(len, Ordering::Relaxed);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.window = window;
        shadow.place = Some((placed.heap, placed.bias));
        shadow
    }

    /// Brings `len` bytes at `address` up to date when `list` is submitted,
    /// and keeps the copy alive until the list is reset.
    pub(crate) fn refresh(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        let len = len.min(self.start + self.len - address);
        list.defer_refresh(self, address as usize, len as usize);
    }

    /// Whether this copy has been unregistered or retired from its lookup table.
    pub(crate) fn is_retired(&self) -> bool {
        self.retired.load(Ordering::Acquire)
    }

    /// Marks this copy as retired from its lookup table.
    pub(crate) fn mark_retired(&self) {
        self.retired.store(true, Ordering::Release);
    }

    /// The bytes of the host buffer.
    pub(crate) fn width(&self) -> u64 {
        // SAFETY: a live buffer.
        *self.width.get_or_init(|| unsafe { self.buffer.GetDesc() }.Width)
    }

    fn new(buffer: ID3D12Resource, data: *mut u8, gpu: u64, start: u64, len: u64) -> Shadow {
        let pages = (start + len).div_ceil(PAGE as u64) - start / PAGE as u64;
        LIVE[0].fetch_add(1, Ordering::Relaxed);
        LIVE[1].fetch_add(len, Ordering::Relaxed);
        Shadow {
            landings: Mutex::default(),
            landing: Default::default(),
            width: Default::default(),
            buffer,
            data,
            gpu,
            start,
            len,
            copy_lock: Mutex::new(()),
            copied: (0..pages as usize).map(|_| AtomicU64::new(0)).collect(),
            uncopied_pages: AtomicUsize::new(pages as usize),
            ranged_seq: AtomicU64::new(0),
            ranged: [const { (AtomicUsize::new(0), AtomicUsize::new(0), AtomicU64::new(0)) }; 2],
            watched: AtomicU8::new(0),
            pending: Mutex::default(),
            has_pending: AtomicBool::new(false),
            flights: Mutex::default(),
            before: Mutex::default(),
            merging: MergeStripes::default(),
            kept: Mutex::default(),
            used: AtomicU64::new(crate::host::moment()),
            asked: [AtomicU64::new(u64::MAX), AtomicU64::new(0)],
            unsized_asks: AtomicU64::new(0),
            written: Default::default(),
            id: {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                NEXT.fetch_add(1, Ordering::Relaxed)
            },
            card: None,
            window: false,
            changes_only: Default::default(),
            filter: std::sync::OnceLock::new(),
            filter_epoch: AtomicU64::new(1),
            wc: AtomicU8::new(0),
            mapped: false,
            retired: AtomicBool::new(false),
            quiet: Default::default(),
            place: None,
            #[cfg(test)]
            inline_snapshots: false,
        }
    }

    /// `[address, address + len)` cut to the buffer, as offsets in the copy.
    fn inside(&self, address: usize, len: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.clamp(start, end);
        (from - start, (address + len).clamp(from, end) - start)
    }

    /// Shaders of `list` may write `[address, address + len)` of the copy
    /// (unordered access): after the list's submission has run, the range
    /// is copied back into title memory, where the title reads it; until
    /// then no refresh copies title memory over it. Call after the
    /// [`Shadow::refresh`] that gives the shaders the title's data.
    ///
    /// shortcut: what shaders wrote is found by keeping the range's bytes
    /// before the submission (a copy per declared range and submission);
    /// a GPU-side dirty mask would save that if big ranges make it slow.
    pub(crate) fn gpu_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        self.gpu_writes_with_quiet(list, address, len, true);
    }

    /// [`Shadow::gpu_writes`] for deterministic GPU writes (RTAS postbuild
    /// queries, in-place GPU buffer copies, and card-step copies) that must
    /// never be skipped by [`Quiet`].
    pub(crate) fn gpu_writes_always(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        self.gpu_writes_with_quiet(list, address, len, false);
    }

    fn gpu_writes_with_quiet(self: &Arc<Self>, list: &HostList, address: u64, len: u64, allow_quiet: bool) {
        // In place the shaders write title memory itself: no snapshot, no
        // compare, nothing to copy back, and no wait on its account.
        // shortcut: another host copy of the same bytes (a title buffer
        // inside this one with a copy of its own, a texture in it) is not
        // told: the card's writes are not seen by write watching.
        if self.place.is_some() {
            return;
        }
        // Write-combined title memory, which the title's CPU does not read
        // (`VICTORY_WC_NO_BACK`, for ReBAR `GPU_UPLOAD`, two-sided card, and
        // single-sided L0 fallback copies): what shaders write stays on the card.
        if !self.window
            && (self.mapped || wc_no_back_cutoff().is_some_and(|min| self.len >= min))
            && self.write_combined()
        {
            self.written.store(true, Ordering::Release);
            self.unfiltered();
            WC_LEFT.fetch_add(len.min(self.left(address)), Ordering::Relaxed);
            return;
        }
        let len = len.min(self.left(address));
        // Only carded copies maintain persistent `card.before` hashes against an
        // untouched CPU mirror (`self.data`), so `Quiet` periodic audits
        // (`AUDIT_EVERY`) detect late GPU writes without losing pre-skip state.
        // Non-carded (`card.is_none()`) buffers overwrite `self.data` in place, so
        // skipping `defer_gpu_write` blinds audits and omits `line.written` / `pending`.
        if allow_quiet && self.card.is_some() {
            let (from, to) = self.inside(address as usize, len as usize);
            if self.quiet.should_skip(from, to) {
                return;
            }
        }
        self.written.store(true, Ordering::Release);
        self.unfiltered();
        list.defer_gpu_write(self, address as usize, len as usize);
    }

    /// Notes the result of comparing copy-local `[from, to)` after GPU execution.
    pub(crate) fn note_quiet_compared(&self, from: usize, to: usize, changed_bytes: usize) {
        if self.card.is_none() {
            return;
        }
        self.quiet.note_compared(from, to, changed_bytes);
    }

    /// Notes the result of comparing title-address `[from, to)` after GPU execution.
    pub(crate) fn note_quiet_compared_address(&self, from: usize, to: usize, changed_bytes: usize) {
        if self.card.is_none() {
            return;
        }
        let (local_from, local_to) = self.inside(from, to.saturating_sub(from));
        self.quiet.note_compared(local_from, local_to, changed_bytes);
    }

    /// Whether all of the copy's title memory was asked for write-combined
    /// ([`title_memory_write_combined`]); found once.
    fn write_combined(&self) -> bool {
        // 0 unknown, 1 no, 2 yes.
        match self.wc.load(Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => {
                let wc = is_write_combined(self.start, self.len);
                self.wc.store(if wc { 2 } else { 1 }, Ordering::Relaxed);
                if wc {
                    tracing::info!(
                        start = format_args!("{:#x}", self.start),
                        len = format_args!("{:#x}", self.len),
                        "write-combined title memory: what shaders write in its copy is not copied back (VICTORY_WC_NO_BACK)"
                    );
                }
                wc
            }
        }
    }

    /// At submission, after the range's refresh: a submitted list's shaders
    /// write this range. Its bytes are kept to tell later what the GPU wrote:
    /// one snapshot per copy and submission, each byte taken once, when the
    /// first range holding it is declared (the world declares overlapping
    /// views of its 174 MB heap dozens of times, from different offsets: a
    /// snapshot grown to cover each was copied whole every time), in reused
    /// memory (fresh snapshots cost ~2.3 million page faults per world
    /// frame).
    pub(crate) fn writing(&self, address: usize, len: usize) {
        if self.place.is_some() {
            return;
        }
        let range = (address, address + len);
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // With the copy-back on its own thread: counted for this submission
        // (once), whether or not an earlier one still holds the range.
        if relay() {
            self.flights.lock().unwrap_or_else(|e| e.into_inner()).declare(range, PREPARED.load(Ordering::Relaxed));
        }
        // Dispatches declare the same ranges thousands of times.
        if pending.contains(&range) {
            return;
        }
        // In the card's memory: no snapshot. What shaders wrote is found on
        // the card (`Host::card_before` reads the declared ranges from the
        // lists).
        if self.card.is_some() {
            pending.push(range);
            self.has_pending.store(true, Ordering::Release);
            return;
        }
        // The parts no declared range holds yet: their bytes are taken now,
        // just after the range's refresh (a part declared earlier has not
        // been refreshed since, and keeps the bytes taken then).
        let mut parts = vec![self.inside(address, len)];
        for &(a, e) in pending.iter() {
            let (a, e) = self.inside(a, e - a);
            let mut rest = Vec::with_capacity(parts.len() + 1);
            for (from, to) in parts {
                if e <= from || a >= to {
                    rest.push((from, to));
                    continue;
                }
                if from < a {
                    rest.push((from, a));
                }
                if e < to {
                    rest.push((e, to));
                }
            }
            parts = rest;
        }
        pending.push(range);
        self.has_pending.store(true, Ordering::Release);
        let taken: usize = parts.iter().map(|&(from, to)| to.saturating_sub(from)).sum();
        BACK_CLASS[usize::from(!self.window)].fetch_add(taken as u64, Ordering::Relaxed);
        let total = self.len as usize;
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let snapshot = before.get_or_insert_with(|| pooled(total));
        if keeps() {
            // Piece by piece, and only the pieces not known current. A
            // piece the part holds whole is current from now on; of a
            // piece it holds partly only the part's bytes are taken, as
            // without the switch, and it is taken again next time (the
            // rest of it may belong to a range declared earlier, whose
            // bytes stay as they were taken).
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if kept.0.is_empty() {
                kept.0 = vec![false; self.pieces(0, total.max(1)).end];
            }
            for (from, to) in parts {
                if from >= to {
                    continue;
                }
                for piece in self.pieces(from, to) {
                    if kept.0[piece] {
                        continue;
                    }
                    let (lo, hi) = self.piece(piece);
                    let whole = from <= lo && hi <= to;
                    let (lo, hi) = (lo.max(from), hi.min(to));
                    // SAFETY: as below; `hi <= total`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(self.data.add(lo), snapshot.as_mut_ptr().add(lo), hi - lo);
                    }
                    kept.0[piece] = whole;
                }
            }
            return;
        }
        #[cfg(test)]
        let defer_wide_back = wide_back() && !self.inline_snapshots;
        #[cfg(not(test))]
        let defer_wide_back = wide_back();
        if defer_wide_back {
            // Noted, and taken with the submission's other snapshots when
            // its refreshes are done (`take_snapshots`): the range is
            // declared from here on, so nothing changes its bytes before
            // then. The snapshot's memory stays where it is until the
            // range is done with (`copy_back_done`).
            let mut snaps = SNAPS.lock().unwrap_or_else(|e| e.into_inner());
            let (data, snapshot) = (self.data as usize, snapshot.as_mut_ptr() as usize);
            snaps.extend(parts.into_iter().filter(|&(from, to)| from < to).map(|(from, to)| (data + from, snapshot + from, to - from)));
            return;
        }
        for (from, to) in parts {
            if from < to {
                // SAFETY: the copy's mapping and the snapshot's allocation
                // (`pooled`) both hold `total` bytes, and `to <= total`.
                unsafe {
                    copy_wide(self.data.add(from), snapshot.as_mut_ptr().add(from), to - from);
                }
            }
        }
    }

    /// After the submission ran: copies the bytes its shaders wrote back
    /// into title memory (unmapped pages left alone), and only those: the
    /// title's threads write the same buffers while the GPU runs (its
    /// command memory shares the big GPU heap with what shaders write), and
    /// putting back the copy's older bytes there broke the title's own
    /// records (a fence list read as -1, title+0x4e9b54a). Returns the bytes
    /// written. The range must lie in ranges declared with
    /// [`Shadow::writing`] and not yet done: `Host::execute` passes the
    /// union of a submission's ranges, each byte once, then calls
    /// [`Shadow::copy_back_done`].
    pub(crate) fn copy_back(&self, address: usize, len: usize) -> usize {
        self.copy_back_with(address, len, None)
    }

    /// [`Shadow::copy_back`]; `found`, if given, is the pieces of the range
    /// that differ from the snapshot, found beforehand ([`find_all`]).
    pub(crate) fn copy_back_with(&self, address: usize, len: usize, found: Option<Vec<(usize, usize)>>) -> usize {
        self.unfiltered();
        if self.place.is_some() {
            return 0;
        }
        let snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let mut written = 0;
        let (from, to) = self.inside(address, len);
        let start = self.start as usize;
        self.compared(from, to);
        if let Some(before) = &*snapshot
            && from < to
        {
            // SAFETY: `writing` set the snapshot's bytes of every declared
            // range, at the copy's offsets.
            let before = unsafe { std::slice::from_raw_parts(before.as_ptr().add(from), to - from) };
            // By 64 KiB piece: the copy compared with its bytes before the
            // submission (on several threads: gigabytes a frame, bound by
            // memory speed), title memory read only where the GPU wrote.
            #[cfg(feature = "diagnostics")]
            let scanning = std::time::Instant::now();
            let differing = match found {
                Some(found) => found,
                None => self.differing(from, to, before),
            };
            let gpu_changed = !differing.is_empty();
            #[cfg(feature = "diagnostics")]
            let syncing = {
                use crate::copystat::{C, add};
                add(C::BackScanUs, scanning.elapsed().as_micros() as u64);
                add(C::BackDiffer, differing.len() as u64);
                std::time::Instant::now()
            };
            // Where the copy changes (the GPU wrote, and below the title's
            // bytes come in), a kept snapshot is no longer current.
            for &(at, n) in &differing {
                self.changed(at, at + n);
            }
            // Sized to each stretch read (`back_piece`): a zeroed 64 KiB per
            // range, most of whose ranges differ nowhere, was most of the
            // work for small ranges.
            let (mut title, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
            for (at, n) in differing {
                // SAFETY: inside the mapping; only the submitting thread
                // writes it.
                let host = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                let old = &before[at - from..at - from + n];
                let read = |first: usize, title: &mut [u8]| crate::host::read_into((start + at + first) as *const u8, title);
                let Some((first, n)) = back_piece(host, old, &mut title, &mut mask, &mut runs, read) else {
                    continue;
                };
                // Title memory as read, beside it with the card's bytes put
                // in: only the dwords that differ are written.
                let was: Vec<u8> = title.iter().zip(&mask).map(|(now, changed)| now ^ changed).collect();
                if !runs.is_empty() {
                    written += put_changed(start + at + first, &was[..n], &title[..n]);
                }
            }
            // Our write shows as a title write at the copy's next refresh,
            // which copies those pages once more (some dozens of MB a
            // frame). Asking about the whole range here, to note them
            // current, cost more: 19-31 askings a frame over 110-174 MB of
            // view memory, each a walk of its guards.
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::BackSyncUs, syncing.elapsed().as_micros() as u64);
            self.note_quiet_compared(from, to, usize::from(gpu_changed));
        }
        written
    }

    /// Offsets `[from, to)` of the copy are compared with the snapshot: for
    /// the frame line's counts.
    fn compared(&self, from: usize, to: usize) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackCompared, (to - from) as u64);
        let (bytes, ranges) = if self.window { (2, 5) } else { (3, 6) };
        BACK_CLASS[bytes].fetch_add((to - from) as u64, Ordering::Relaxed);
        BACK_CLASS[ranges].fetch_add(1, Ordering::Relaxed);
        if !self.window && self.len >= 1 << 20 {
            BACK_CLASS[4].fetch_add((to - from) as u64, Ordering::Relaxed);
        }
    }

    /// [`relay`]: the declared range `[address, address + len)` of a copy
    /// in the PC's memory is about to be looked through
    /// (`crate::shadow::find_all`) by the thread that settles: counted as
    /// [`Shadow::copy_back_with`] counts it.
    pub(crate) fn relay_compared(&self, address: usize, len: usize) {
        let (from, to) = self.inside(address, len);
        self.compared(from, to);
    }

    /// [`relay`], for a copy in the PC's memory: offsets `[at, at + n)`
    /// are a 64 KiB piece of a declared range that differed from the
    /// snapshot when it was looked through. What the card wrote there
    /// since the snapshot was last brought up goes into title memory, from
    /// the first to the last such byte, and into the snapshot, so that the
    /// next flight's merge finds only what the card writes from now on.
    /// The copy is read once and never written: a later flight's shaders
    /// may be writing it at this moment. Under the snapshot's lock, which
    /// [`Shadow::merge_under_writes`] holds while it reads title memory
    /// and puts the title's bytes into the copy and the snapshot: the two
    /// never see each other half done. `now` and `title` are scratch
    /// memory. Returns the bytes written to title memory.
    pub(crate) fn relay_merge(&self, at: usize, n: usize, now: &mut Vec<u8>, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_some() || n == 0 || at + n > self.len as usize {
            return 0;
        }
        let mut snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let Some(before) = snapshot.as_mut() else {
            return 0;
        };
        now.clear();
        now.reserve(n);
        // SAFETY: inside the copy's mapping (checked above), read into
        // room just reserved; the card may write the mapping meanwhile, and
        // each byte read is one it held at some moment.
        unsafe {
            std::ptr::copy_nonoverlapping(self.data.add(at), now.as_mut_ptr(), n);
            now.set_len(n);
        }
        // SAFETY: the snapshot's allocation holds the copy's length
        // (`writing`), and these offsets are in a range declared and not
        // done with, whose bytes it holds; nothing else touches them
        // without the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(before.as_mut_ptr().add(at), n) };
        let Some(first) = first_difference(now, held) else {
            return 0;
        };
        let last = last_difference(now, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (now, held) = (&now[first..=last], &mut held[first..=last]);
        title.clear();
        title.resize(n, 0);
        // Title memory not there: looked at again when the next flight
        // that declared the range lands (the snapshot stays as it is).
        if !crate::host::read_into((start + at) as *const u8, title) {
            return 0;
        }
        let was = title.clone();
        if !merge_piece(now, held, title) {
            return 0;
        }
        put_changed(start + at, &was, title)
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory) of
    /// `[from, to)` of the copy that differ from `before` (the bytes from
    /// `from` on), as (offset, bytes) in order; compared on several threads
    /// when the range is big.
    fn differing(&self, from: usize, to: usize, before: &[u8]) -> Vec<(usize, usize)> {
        let (start, data) = (self.start as usize, self.data as usize);
        let scan = |a: usize, b: usize| -> Vec<(usize, usize)> {
            let mut found = Vec::new();
            let mut at = a;
            while at < b {
                let n = (PIECE - (start + at) % PIECE).min(b - at);
                // SAFETY: inside the mapping, which nothing writes while a
                // submission's results are compared.
                let host = unsafe { std::slice::from_raw_parts((data + at) as *const u8, n) };
                if host != &before[at - from..at - from + n] {
                    found.push((at, n));
                }
                at += n;
            }
            found
        };
        const PER_THREAD: usize = 16 << 20;
        let threads = ((to - from) / PER_THREAD).clamp(1, 8);
        if threads == 1 {
            return scan(from, to);
        }
        // Cut on piece boundaries, so that every thread sees whole pieces.
        let cut = |i: usize| {
            if i == threads {
                return to;
            }
            let at = from + (to - from) / threads * i;
            scan_boundary(start, from, at)
        };
        let scan = &scan;
        std::thread::scope(|s| {
            let parts: Vec<_> = (0..threads)
                .map(|i| {
                    let (a, b) = (cut(i), cut(i + 1));
                    s.spawn(move || scan(a, b))
                })
                .collect();
            parts
                .into_iter()
                .flat_map(|part| match part.join() {
                    Ok(found) => found,
                    Err(panic) => std::panic::resume_unwind(panic),
                })
                .collect()
        })
    }

    /// After [`Shadow::copy_back`] of a submission's ranges: every submitted
    /// step that declared one of `ranges` (`(address, end)`, as declared) is
    /// done with it (one submission runs at a time), and the snapshot with
    /// the last range.
    ///
    /// With [`relay`] several submissions may hold a range: `ranges` are
    /// those of one of them (each once), and a range is done with when the
    /// last submission that declared it is ([`Flights`]).
    pub(crate) fn copy_back_done(&self, ranges: &[(usize, usize)]) {
        if self.place.is_some() {
            return;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if relay() {
            let free = self.flights.lock().unwrap_or_else(|e| e.into_inner()).done(ranges);
            pending.retain(|r| free.binary_search(r).is_err());
        } else {
            pending.retain(|r| !ranges.contains(r));
        }
        let still_pending = !pending.is_empty();
        self.has_pending.store(still_pending, Ordering::Release);
        if still_pending || self.card.is_some() {
            return;
        }
        if keeps() {
            // Kept for the next submission, if it is worth it (a megabyte
            // or more) and there is room.
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if !kept.1 && self.len >= 1 << 20 {
                if KEPT_BYTES.fetch_add(self.len, Ordering::Relaxed) + self.len <= kept_most() {
                    kept.1 = true;
                } else {
                    KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
                }
            }
            if kept.1 {
                return;
            }
            // Given back: nothing of it is current next time. (The lock
            // on the pieces ends here: `copy_back` takes it while it holds
            // the snapshot's.)
            kept.0.clear();
        }
        if let Some(bytes) = self.before.lock().unwrap_or_else(|e| e.into_inner()).take() {
            give_back(bytes);
        }
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
    /// [`Shadow::differing`] cuts them) that hold offsets `[from, to)` of
    /// the copy; `from < to`.
    fn pieces(&self, from: usize, to: usize) -> std::ops::Range<usize> {
        pieces_of(self.start as usize, from, to)
    }

    /// The offsets in the copy that piece `piece` holds.
    fn piece(&self, piece: usize) -> (usize, usize) {
        piece_at(self.start as usize, self.len as usize, piece)
    }

    /// The copy's bytes at offsets `[from, to)` change: a kept snapshot is
    /// not current there any more.
    fn changed(&self, from: usize, to: usize) {
        if !keeps() || from >= to {
            return;
        }
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        if kept.0.is_empty() {
            return;
        }
        for piece in self.pieces(from, to) {
            kept.0[piece] = false;
        }
    }

    fn changed_runs(&self, runs: impl IntoIterator<Item = (usize, usize)>) {
        if !keeps() {
            return;
        }
        let mut runs = runs.into_iter().filter(|r| r.0 < r.1).peekable();
        if runs.peek().is_none() {
            return;
        }
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        if kept.0.is_empty() {
            return;
        }
        for (from, to) in runs {
            for piece in self.pieces(from, to) {
                kept.0[piece] = false;
            }
        }
    }

    /// Whether shaders of a submission not yet copied back may be writing
    /// the copy.
    pub(crate) fn writes_pending(&self) -> bool {
        self.has_pending.load(Ordering::Acquire)
    }

    /// Whether one of those submissions may be writing in title memory
    /// `[from, to)`.
    pub(crate) fn writes_pending_in(&self, from: usize, to: usize) -> bool {
        self.has_pending.load(Ordering::Acquire)
            && self
                .pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .any(|&(a, e)| a < to && e > from)
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would leave
    /// title bytes behind: a range shaders may be writing holds a page the
    /// title wrote since the copy last took it. The answer comes from the
    /// write-watch journal alone, as the submission's one asking left it
    /// (`crate::watch::asked`); where the journal cannot say (memory not
    /// write-watched, a range not asked about) it is yes. A page the copy
    /// never took whole counts as written if the title ever wrote it.
    ///
    /// For submissions sent to the card without a wait
    /// (`crate::host::late`): the ranges are those of flights in the air,
    /// which are then settled before this refresh.
    pub(crate) fn stale_under_writes(&self, address: usize, len: usize) -> bool {
        if !self.has_pending.load(Ordering::Acquire) {
            return false;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            return true;
        }
        // Query the write-watch journal before locking `self.copied` so `self.copied`
        // is never held across `JOURNAL.read()` (avoiding lock-order inversion with
        // `Shadow::nothing_new_in`, which takes `JOURNAL.read()` before `self.copied`).
        let base = start / PAGE;
        let all_copied = self.uncopied_pages.load(Ordering::Acquire) == 0;
        let _lock = self.copy_lock.lock().unwrap_or_else(|e| e.into_inner());
        busy.into_iter().any(|(a, e)| match crate::watch::asked(a, e) {
            Some((_, written)) => !stale_pages_in_atomic(base, &self.copied, all_copied, a, e, &written).is_empty(),
            None => true,
        })
    }

    /// Stamps page `idx` in `copied` under `copy_lock`, decrementing `uncopied_pages` on `0 -> non-zero`.
    fn mark_copied(&self, idx: usize, now: u64) {
        let prev = self.copied[idx].swap(now, Ordering::AcqRel);
        if prev == 0 && now != 0 {
            self.uncopied_pages.fetch_sub(1, Ordering::Release);
        }
    }

    /// Where [`Shadow::stale_under_writes`] says yes: puts the bytes the
    /// title changed into the copy, in the ranges shaders may be writing,
    /// and only those bytes, so that what the shaders write beside them
    /// stays (`crate::host::late_exact`). For each page of such a range
    /// that the title wrote since the copy last took it, title memory as
    /// it is now is compared with what the copy held when the range was
    /// given to the shaders: the copy's CPU side for a copy in the card's
    /// memory (the changed runs go up before the next submission, each a
    /// copy of its own bytes, `runs_left` of them at most), the snapshot
    /// for the others (the changed bytes go into the copy and into the
    /// snapshot, so the compare after the card ran takes them for the
    /// title's and not the shaders').
    ///
    /// Whether the caller must still settle the flights: the journal
    /// cannot say what was written, a snapshot is missing, or `runs_left`
    /// ran out. Pages done before that stay done.
    pub(crate) fn merge_under_writes(&self, address: usize, len: usize, runs_left: &mut usize) -> bool {
        if !self.has_pending.load(Ordering::Acquire) {
            return false;
        }
        self.unfiltered();
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            note_stale(0);
            return true;
        }
        // The declared ranges overlap (views of the title's whole heap from
        // dozens of offsets): as one range each page is asked about and
        // compared once. Every byte of it is in a declared range, and of a
        // copy in the PC's memory in the snapshot.
        let busy = if crate::watch::light() { joined(busy) } else { busy };
        let base = start / PAGE;
        for (a, e) in busy {
            // As the refresh itself asks (`update_free`): the journal if
            // the submission's asking covered the range, else the kernel,
            // else the guards. The journal alone said nothing for copies
            // of view memory, which is guarded and not write-watched, and
            // those were all of run 99's cases: the flights were settled
            // 4-5 times a frame for "0 pages looked at".
            let Some((now, written)) = crate::watch::writes(a, e, true) else {
                note_stale(1);
                return true;
            };
            let stale: Vec<(usize, u64)> = {
                let all_copied = self.uncopied_pages.load(Ordering::Acquire) == 0;
                let _lock = self.copy_lock.lock().unwrap_or_else(|e| e.into_inner());
                stale_pages_taken_in_atomic(base, &self.copied, all_copied, a, e, &written)
            };
            if stale.is_empty() {
                continue;
            }
            // For write-watched copies, query 4 KiB dirty bitmasks once so
            // unchanged sub-pages are skipped (guarded views report WHOLE).
            let page_parts: Vec<u16> = if self.watched.load(Ordering::Relaxed) == 1 {
                let known: Vec<(usize, u64)> = stale.iter().copied().filter(|&(_, t)| t != 0).collect();
                if known.is_empty() {
                    Vec::new()
                } else {
                    let got = crate::watch::parts_written(&known);
                    let mut out = Vec::with_capacity(stale.len());
                    let mut gi = 0usize;
                    for &(_, t) in &stale {
                        if t == 0 {
                            out.push(u16::MAX);
                        } else {
                            out.push(got[gi]);
                            gi += 1;
                        }
                    }
                    out
                }
            } else {
                Vec::new()
            };
            // The lock of the copy's reference (the snapshot, or the
            // CPU's side of a copy in the card's memory), from before
            // title memory is read until the title's bytes are in: with
            // the copy-back on its own thread ([`relay`]) that thread
            // puts what the card wrote into title memory and into the
            // reference under the same lock, and a page read before
            // such a merge and compared after it would take the card's
            // bytes for the title's.
            let stripe_mask = stale.iter().fold(0u64, |acc, &(p, _)| acc | (1u64 << (p % MERGE_STRIPES)));
            let merging = self.merging.write_mask(stripe_mask);
            let mut before = self
                .card
                .is_none()
                .then(|| self.before.lock().unwrap_or_else(|e| e.into_inner()));
            let held = if self.card.is_some() {
                self.data as usize
            } else {
                before
                    .as_mut()
                    .and_then(|snapshot| snapshot.as_mut())
                    .map_or(0, |snapshot| snapshot.as_mut_ptr() as usize)
            };
            if held == 0 {
                note_stale(3);
                return true;
            }
            // A page's part in the range, compared and put in: each worker
            // writes shadow-relative coalesced runs straight into a flat sorted
            // Vec (zero per-page Vec allocations and slice append to `card.dirty`).
            let cap = (*runs_left).min(i64::MAX as usize) as i64;
            let left = std::sync::atomic::AtomicI64::new(cap);
            let over = std::sync::atomic::AtomicBool::new(false);
            let use_wide = stale.len() > 2 && under_wide();
            let max_parts = if use_wide { stale.len().min(8) } else { 1 };
            let chunk_size = stale.len().div_ceil(max_parts);
            let parts = stale.len().div_ceil(chunk_size);
            #[derive(Default)]
            struct MergeBucket {
                runs: Vec<(usize, usize)>,
                taken: Vec<usize>,
                pages: u64,
                run_count: u64,
                bytes: u64,
            }
            let buckets: Vec<Mutex<MergeBucket>> = (0..parts).map(|_| Mutex::new(MergeBucket::default())).collect();
            let words_under = crate::host::words_under();
            let run_part = |part: usize| {
                let first = part * chunk_size;
                if first >= stale.len() {
                    return;
                }
                let last = (first + chunk_size).min(stale.len());
                let mut local = MergeBucket {
                    runs: Vec::with_capacity((last - first) * 8),
                    taken: Vec::with_capacity(last - first),
                    pages: 0,
                    run_count: 0,
                    bytes: 0,
                };
                for (offset, &(page, _)) in stale[first..last].iter().enumerate() {
                    let (lo, hi) = ((page * PAGE).max(a), ((page + 1) * PAGE).min(e));
                    if lo < hi && !over.load(Ordering::Relaxed) {
                        let mask = page_parts.get(first + offset).copied().unwrap_or(u16::MAX);
                        // SAFETY: the reference holds the copy's bytes at the
                        // copy's offsets, and these are in a declared range; the
                        // locks held above keep out what else writes them, and
                        // no two pages are the same.
                        match unsafe {
                            self.merge_page_under_writes(
                                lo,
                                hi - lo,
                                mask,
                                held as *mut u8,
                                &left,
                                words_under,
                                &mut local.runs,
                                &mut local.run_count,
                                &mut local.bytes,
                            )
                        } {
                            Ok(true) => {
                                local.pages += 1;
                                // Taken, if the range holds all of the page that is in the
                                // copy; else the rest of it is the refresh's, which notes
                                // only whole pages, and the page is looked at again.
                                if (page * PAGE).max(start) >= a && ((page + 1) * PAGE).min(end) <= e {
                                    local.taken.push(page);
                                }
                            }
                            Ok(false) => {}
                            Err(()) => over.store(true, Ordering::Relaxed),
                        }
                    }
                }
                if local.pages > 0 || !local.runs.is_empty() || !local.taken.is_empty() {
                    *buckets[part].lock().unwrap_or_else(|e| e.into_inner()) = local;
                }
            };
            // (Not on the threads of `wide`: the thread that waits there
            // takes whatever work comes, and a landing's takes the lock.)
            if parts > 1 {
                crate::land::each_under(parts, &run_part);
            } else {
                run_part(0);
            }
            let used = (cap - left.into_inner().max(0)) as usize;
            *runs_left = runs_left.saturating_sub(used);
            let done_buckets: Vec<MergeBucket> = buckets
                .into_iter()
                .map(|b| b.into_inner().unwrap_or_else(|e| e.into_inner()))
                .collect();
            let (mut total_pages, mut total_runs, mut total_bytes) = (0u64, 0u64, 0u64);
            for b in &done_buckets {
                total_pages += b.pages;
                total_runs += b.run_count;
                total_bytes += b.bytes;
            }
            if total_pages > 0 {
                MERGED[0].fetch_add(total_pages, Ordering::Relaxed);
            }
            if total_runs > 0 {
                MERGED[1].fetch_add(total_runs, Ordering::Relaxed);
                MERGED[2].fetch_add(total_bytes, Ordering::Relaxed);
                if self.card.is_some() {
                    let slices: Vec<&[(usize, usize)]> = done_buckets
                        .iter()
                        .filter(|b| !b.runs.is_empty())
                        .map(|b| b.runs.as_slice())
                        .collect();
                    self.card_changed_runs_slices(&slices);
                }
            }
            drop(before);
            drop(merging);
            if done_buckets.iter().any(|b| !b.taken.is_empty()) {
                let _lock = self.copy_lock.lock().unwrap_or_else(|e| e.into_inner());
                for b in &done_buckets {
                    for &page in &b.taken {
                        if page >= base && page - base < self.copied.len() {
                            self.mark_copied(page - base, now);
                        }
                    }
                }
            }
            if over.into_inner() {
                note_stale(2);
                return true;
            }
        }
        false
    }

    /// Of [`Shadow::merge_under_writes`]: title memory `[lo, lo + n)`, in one
    /// page (restricted to 4 KiB sub-pages set in `parts`), compared with the
    /// reference starting at `held`, and put in. Appends coalesced
    /// shadow-relative runs directly to `out_runs` (when carded). Returns
    /// `Ok(true)` if the page was read and merged, `Ok(false)` if unreadable,
    /// and `Err(())` if `left` ran out.
    ///
    /// # Safety
    /// The reference holds the copy's length, and nothing else writes these
    /// bytes of it during the call.
    #[allow(clippy::too_many_arguments)]
    unsafe fn merge_page_under_writes(
        &self,
        lo: usize,
        n: usize,
        parts: u16,
        held: *mut u8,
        left: &std::sync::atomic::AtomicI64,
        words_under: bool,
        out_runs: &mut Vec<(usize, usize)>,
        run_count: &mut u64,
        byte_count: &mut u64,
    ) -> Result<bool, ()> {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
            static PAGE_RUNS: std::cell::RefCell<Vec<(usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
            static SUB_RUNS: std::cell::RefCell<Vec<(usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        TITLE.with_borrow_mut(|title_buf| {
            PAGE_RUNS.with_borrow_mut(|runs| {
                title_buf.resize(PAGE, 0);
                runs.clear();
                let title = &mut title_buf[..n];
                let at = lo - self.start as usize;
                let carded = self.card.is_some();
                if let Some(card) = &self.card && !card.staging.ensure_committed(at, at + n) {
                    return Err(());
                }
                // SAFETY: the caller's.
                let held_slice = unsafe { std::slice::from_raw_parts_mut(held.add(at), n) };
                if parts == u16::MAX {
                    if !crate::host::read_into(lo as *const u8, title) {
                        return Ok(false);
                    }
                    if carded && words_under {
                        word_runs_into(lo, title, held_slice, runs);
                    } else {
                        runs.extend(changed_runs(title, held_slice));
                    }
                } else {
                    const PART: usize = PAGE / 16;
                    let page_base = (lo / PAGE) * PAGE;
                    let hi = lo + n;
                    for (k0, k1) in crate::watch::part_runs(parts) {
                        let sub_lo = (page_base + k0 * PART).max(lo);
                        let sub_hi = (page_base + k1 * PART).min(hi);
                        if sub_lo >= sub_hi {
                            continue;
                        }
                        let rel = sub_lo - lo;
                        let sub_n = sub_hi - sub_lo;
                        let sub_title = &mut title[rel..rel + sub_n];
                        if !crate::host::read_into(sub_lo as *const u8, sub_title) {
                            return Ok(false);
                        }
                        let sub_held = &held_slice[rel..rel + sub_n];
                        if carded && words_under {
                            SUB_RUNS.with_borrow_mut(|sub| {
                                word_runs_into(sub_lo, sub_title, sub_held, sub);
                                for &(r, m) in sub.iter() {
                                    let off = rel + r;
                                    match runs.last_mut() {
                                        Some(last) if last.0 + last.1 == off => last.1 += m,
                                        _ => runs.push((off, m)),
                                    }
                                }
                            });
                        } else {
                            for (r, m) in changed_runs(sub_title, sub_held) {
                                let off = rel + r;
                                match runs.last_mut() {
                                    Some(last) if last.0 + last.1 == off => last.1 += m,
                                    _ => runs.push((off, m)),
                                }
                            }
                        }
                    }
                }
                if carded {
                    // Whole words go up as pairs, all of them in one
                    // dispatch: only what is a copy of its own counts.
                    let own = |&&(r, m): &&(usize, usize)| !words_under || !crate::host::goes_as_words(at + r, m);
                    let copies = runs.iter().filter(own).count() as i64;
                    if copies > 0 && left.fetch_sub(copies, Ordering::Relaxed) < copies {
                        return Err(());
                    }
                    let was = (!runs.is_empty() && crate::host::upcheck::on()).then(|| held_slice.to_vec());
                    *run_count += runs.len() as u64;
                    for &(r, m) in runs.iter() {
                        held_slice[r..r + m].copy_from_slice(&title[r..r + m]);
                        *byte_count += m as u64;
                        let (lo_off, hi_off) = (at + r, at + r + m);
                        match out_runs.last_mut() {
                            Some(last) if last.1 == lo_off => last.1 = hi_off,
                            _ => out_runs.push((lo_off, hi_off)),
                        }
                    }
                    if let Some(was) = was {
                        crate::host::upcheck::note(self.id, at, &was, held_slice);
                    }
                    return Ok(true);
                }
                *run_count += runs.len() as u64;
                for &(r, m) in runs.iter() {
                    // SAFETY: inside the copy's mapping. The card may be
                    // writing the copy beside these bytes; they are
                    // written here and nothing around them.
                    unsafe { std::ptr::copy_nonoverlapping(title.as_ptr().add(r), self.data.add(at + r), m) };
                    held_slice[r..r + m].copy_from_slice(&title[r..r + m]);
                    *byte_count += m as u64;
                }
                Ok(true)
            })
        })
    }

    /// At submission: copies what changed of `[address, address + len)`
    /// since it was last copied (all of it if the memory is not
    /// write-watched). Returns the bytes copied.
    pub(crate) fn update(&self, address: usize, len: usize) -> usize {
        // In place: the card reads title memory itself.
        if self.place.is_some() {
            return 0;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return 0;
        }
        if self.has_pending.load(Ordering::Acquire) {
            let mut busy: Vec<(usize, usize)> = self
                .pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .copied()
                .filter(|&(a, e)| a < to && e > from)
                .collect();
            if !busy.is_empty() {
                // Around ranges shaders are writing: the gaps, each as below
                // (in the world most submissions have such ranges; copying the
                // gaps whole cost ~1 s per frame).
                busy.sort_unstable();
                let (mut at, mut bytes) = (from, 0);
                for (a, e) in busy {
                    if a > at {
                        bytes += self.update_free(at, a);
                    }
                    at = at.max(e);
                }
                if at < to {
                    bytes += self.update_free(at, to);
                }
                return bytes;
            }
        }
        self.update_free(from, to)
    }

    fn gaps_nothing_new(&self, from: usize, to: usize, mut check_gap: impl FnMut(usize, usize) -> bool) -> bool {
        if !self.has_pending.load(Ordering::Acquire) {
            return check_gap(from, to);
        }
        // Fast lock-free whole-range check: if every page in `[from, to)` is
        // already known clean, every sub-gap outside `pending` is clean too.
        if check_gap(from, to) {
            return true;
        }
        let mut busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .copied()
            .filter(|&(a, e)| a < to && e > from)
            .collect();
        if busy.is_empty() {
            return false;
        }
        busy.sort_unstable();
        let mut at = from;
        for (a, e) in busy {
            if a > at && !check_gap(at, a) {
                return false;
            }
            at = at.max(e);
        }
        at >= to || check_gap(at, to)
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would copy
    /// nothing, and knows it without asking anything
    /// (`crate::watch::nothing_new_single`). `false` if it would have to ask.
    pub(crate) fn nothing_new(&self, address: usize, len: usize) -> bool {
        if self.place.is_some() {
            return true;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return true;
        }
        if !matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED) || !crate::watch::light() {
            return false;
        }
        let all_copied = self.uncopied_pages.load(Ordering::Acquire) == 0;
        let same = self.gaps_nothing_new(from, to, |a, b| {
            crate::watch::nothing_new_single(a, b, start / PAGE, &self.copied, || self.ranged_lockfree(a, b), all_copied)
        });
        #[cfg(feature = "diagnostics")]
        if same {
            use crate::copystat::{C, add};
            add(C::Checked, (to - from) as u64);
            add(C::Unchanged, (to - from) as u64);
        }
        same
    }

    /// Lock-free [`Shadow::nothing_new`] using a pre-snapshotted `ahead` list
    /// from [`crate::watch::ahead_snapshot_into`]. Acquires zero locks on the
    /// common (no pending shader writes, or provably clean whole range) path.
    pub(crate) fn nothing_new_with(&self, ahead: &[(usize, usize)], address: usize, len: usize) -> bool {
        if self.place.is_some() {
            return true;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return true;
        }
        if !matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED) || !crate::watch::light() {
            return false;
        }
        let all_copied = self.uncopied_pages.load(Ordering::Acquire) == 0;
        let same = self.gaps_nothing_new(from, to, |a, b| {
            crate::watch::nothing_new_with(ahead, a, b, start / PAGE, &self.copied, || self.ranged_lockfree(a, b), all_copied)
        });
        #[cfg(feature = "diagnostics")]
        if same {
            use crate::copystat::{C, add};
            add(C::Checked, (to - from) as u64);
            add(C::Unchanged, (to - from) as u64);
        }
        same
    }

    /// Lock-free SeqLock read of `ranged` for [`Shadow::nothing_new_with`].
    fn ranged_lockfree(&self, from: usize, to: usize) -> u64 {
        loop {
            let s1 = self.ranged_seq.load(Ordering::Acquire);
            if s1 & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            let mut best = 0u64;
            for slot in &self.ranged {
                let a = slot.0.load(Ordering::Relaxed);
                let b = slot.1.load(Ordering::Relaxed);
                let t = slot.2.load(Ordering::Relaxed);
                if a <= from && to <= b && t > best {
                    best = t;
                }
            }
            std::sync::atomic::fence(Ordering::Acquire);
            if self.ranged_seq.load(Ordering::Relaxed) == s1 {
                return best;
            }
        }
    }

    /// The latest asking after which a range that holds `[from, to)` was
    /// taken whole (0: none is known). The caller holds `copy_lock`.
    fn ranged(&self, from: usize, to: usize) -> u64 {
        let mut best = 0u64;
        for slot in &self.ranged {
            let a = slot.0.load(Ordering::Relaxed);
            let b = slot.1.load(Ordering::Relaxed);
            let t = slot.2.load(Ordering::Relaxed);
            if a <= from && to <= b && t > best {
                best = t;
            }
        }
        best
    }

    /// [`Shadow::update`] of `[from, to)` (inside the buffer) where no
    /// shader writes.
    fn update_free(&self, from: usize, to: usize) -> usize {
        let prev = self.watched.load(Ordering::Relaxed);
        if prev != NOT_WATCHED {
            if let Some((now, written)) = crate::watch::writes(from, to, true) {
                // (A range whose blocks rest after a write has no guard now.)
                let next = if prev == GUARDED || crate::watch::guarded(from, to) { GUARDED } else { 1 };
                if next != prev {
                    self.watched.store(next, Ordering::Relaxed);
                }
                let copied = self.copy_stale(from, to, now, &written);
                self.refresh_check(from, to);
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                }
                return copied;
            }
            self.watched.store(NOT_WATCHED, Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::WholeBytes, (to - from) as u64);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        self.copy(from, to);
        #[cfg(feature = "diagnostics")]
        crate::copystat::whole(from, to - from, started.elapsed().as_micros() as u64);
        to - from
    }

    /// Diagnostic (`VICTORY_REFRESH_CHECK=1`; off by default): after a
    /// refresh of `[from, to)` that trusted the write watch or the guards,
    /// the first 256 bytes of every 64 KiB block of it are read from title
    /// memory and compared with the copy. A block that differs on three
    /// refreshes in a row was changed with nothing to tell of it (a write
    /// through another view of its pages, as DirectStorage's page
    /// destinations make) and the card reads old bytes there: said with
    /// the copy and the address. One that differs once is a write of the
    /// title's that arrived between the refresh and the look.
    fn refresh_check(&self, from: usize, to: usize) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_CHECK").is_some_and(|v| v == "1")) {
            return;
        }
        const SAMPLE: usize = 256;
        // Blocks found differing: how many refreshes in a row.
        static DIFFERING: Mutex<Option<std::collections::HashMap<usize, u32>>> = Mutex::new(None);
        static SAID: AtomicU64 = AtomicU64::new(0);
        let start = self.start as usize;
        let mut title = [0u8; SAMPLE];
        let mut at = from;
        while at < to {
            let n = SAMPLE.min(to - at);
            if crate::host::read_into(at as *const u8, &mut title[..n]) {
                let off = at - start;
                let held_buf;
                // SAFETY: `[from, to)` lies inside the buffer (`update`),
                // so these bytes are inside the copy's mapping.
                let copy = if let Some(card) = &self.card
                    && !card.staging.range_committed(off, off + n)
                {
                    held_buf = self.card_held(off, n);
                    held_buf.as_slice()
                } else {
                    unsafe { std::slice::from_raw_parts(self.data.add(off).cast_const(), n) }
                };
                let mut map = DIFFERING.lock().unwrap_or_else(|e| e.into_inner());
                let map = map.get_or_insert_with(Default::default);
                if copy == &title[..n] {
                    map.remove(&at);
                } else {
                    let times = map.entry(at).or_insert(0);
                    *times += 1;
                    if *times == 3 {
                        let said = SAID.fetch_add(1, Ordering::Relaxed) + 1;
                        if said <= 64 || said.is_power_of_two() {
                            tracing::warn!(
                                said,
                                copy = self.id,
                                copy_start = format_args!("{start:#x}"),
                                copy_bytes = self.len,
                                address = format_args!("{at:#x}"),
                                refreshed = format_args!("{from:#x}..{to:#x}"),
                                on_the_card = self.card.is_some(),
                                window = self.window,
                                "a host copy of title memory is stale after its refresh, three times in a row:                                  the memory changed with nothing to tell of it (VICTORY_REFRESH_CHECK=1)"
                            );
                        }
                    }
                }
            }
            // The first bytes of the next 64 KiB block.
            at = (at / PAGE + 1) * PAGE;
        }
    }

    /// Copies the pages of `[from, to)` written after their last copy
    /// (`written`: last writes by page, in page order; `now`: this
    /// asking), whole pages within the buffer.
    fn copy_stale(&self, from: usize, to: usize, now: u64, written: &[(usize, u64)]) -> usize {
        let base = self.start as usize / PAGE;
        let _lock = self.copy_lock.lock().unwrap_or_else(|e| e.into_inner());
        let ranged = if crate::watch::light() { self.ranged(from, to) } else { 0 };
        let mut runs: Vec<(usize, usize, bool)> = Vec::new();
        // Pages taken before and written since: in the order of their runs.
        let mut again_at: Vec<(usize, u64)> = Vec::new();
        // Whole pages whose copied epoch becomes `now` once `take_all` finishes:
        // lock-free `nothing_new_with` / `nothing_new_single` readers load `copied`
        // without `copy_lock`, so stamps must be published only after their bytes land.
        let mut stamp: Vec<usize> = Vec::new();
        let last = (to - 1) / PAGE;
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        if self.uncopied_pages.load(Ordering::Acquire) == 0 {
            let first = (from / PAGE).max(base);
            if !written.is_empty() && first <= last {
                let start_idx = written.partition_point(|&(p, _)| p < first);
                let mut prev = None;
                for &(page, write) in &written[start_idx..] {
                    if page > last {
                        break;
                    }
                    if prev == Some(page) {
                        continue;
                    }
                    prev = Some(page);
                    let cur = self.copied[page - base].load(Ordering::Relaxed);
                    let taken = cur.max(ranged);
                    if write > taken {
                        if (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to {
                            stamp.push(page - base);
                        }
                        again_at.push((page, taken));
                        let p_from = (page * PAGE).max(from);
                        let p_to = ((page + 1) * PAGE).min(to);
                        match runs.last_mut() {
                            Some((_, end_addr, true)) if *end_addr == p_from => *end_addr = p_to,
                            _ => runs.push((p_from, p_to, true)),
                        }
                    }
                }
            }
        } else {
            let mut writes = written.iter().peekable();
            // Pages the range holds in part are never noted in `copied`, and
            // were copied again at every refresh of the range, written or not:
            // of the heap's buffer views alone two ends for each of 4,400
            // copies, every frame. A range that was taken whole, and not written
            // since, is as it was.
            let mut run = None::<(usize, bool)>;
            for page in from / PAGE..=last {
                let write = match writes.peek() {
                    Some(&&(p, w)) if p == page => {
                        writes.next();
                        w
                    }
                    _ => 0,
                };
                let cur = self.copied[page - base].load(Ordering::Relaxed);
                let taken = cur.max(ranged);
                if taken == 0 || write > taken {
                    // A page only partly in the range is copied in part: it
                    // stays stale for the rest.
                    if (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to {
                        stamp.push(page - base);
                    }
                    // Cut where pages taken before meet pages never taken.
                    let again = taken != 0;
                    if again {
                        again_at.push((page, taken));
                    }
                    if let Some((first, known)) = run
                        && known != again
                    {
                        runs.push(((first * PAGE).max(from), (page * PAGE).min(to), known));
                        run = None;
                    }
                    run.get_or_insert((page, again));
                } else if let Some((first, known)) = run.take() {
                    runs.push(((first * PAGE).max(from), (page * PAGE).min(to), known));
                }
            }
            // Cut to the range: next to it shaders may be writing the copy.
            if let Some((first, known)) = run {
                runs.push(((first * PAGE).max(from), ((last + 1) * PAGE).min(to), known));
            }
        }
        let (bytes, missed) = if runs.is_empty() {
            (0, Vec::new())
        } else {
            let runs = if again_at.is_empty() {
                runs
            } else {
                let parts = crate::watch::parts_written(&again_at);
                by_parts(runs, &again_at, &parts)
            };
            self.take_all(runs)
        };
        for i in stamp {
            if !missed.is_empty() {
                let p_lo = ((base + i) * PAGE).max(start);
                let p_hi = ((base + i + 1) * PAGE).min(end);
                let idx = missed.partition_point(|&(_, m_hi)| m_hi <= p_lo);
                if missed.get(idx).is_some_and(|&(m_lo, _)| m_lo < p_hi) {
                    continue;
                }
            }
            self.mark_copied(i, now);
        }
        if missed.is_empty() && crate::watch::light() {
            // All of the range is in the copy as of this asking.
            let prev1_len = self.ranged[1].1.load(Ordering::Relaxed).saturating_sub(self.ranged[1].0.load(Ordering::Relaxed));
            let update_longest = to - from >= prev1_len;
            let seq = self.ranged_seq.load(Ordering::Relaxed);
            self.ranged_seq.store(seq + 1, Ordering::Relaxed);
            std::sync::atomic::fence(Ordering::Release);
            self.ranged[0].0.store(from, Ordering::Relaxed);
            self.ranged[0].1.store(to, Ordering::Relaxed);
            self.ranged[0].2.store(now, Ordering::Relaxed);
            if update_longest {
                self.ranged[1].0.store(from, Ordering::Relaxed);
                self.ranged[1].1.store(to, Ordering::Relaxed);
                self.ranged[1].2.store(now, Ordering::Relaxed);
            }
            self.ranged_seq.store(seq + 2, Ordering::Release);
        }
        bytes
    }

    /// [`Shadow::take`] of `runs` (from, to, known), on several threads if
    /// they are long: the big heap's copy has some 4 MB of them in each of
    /// 14 refreshes a frame, on one thread while the others had nothing.
    /// Returns `(copied_bytes, missed_ranges)` where `missed_ranges` records
    /// `[a, b)` intervals that failed `ensure_committed`.
    fn take_all(&self, runs: Vec<(usize, usize, bool)>) -> (usize, Vec<(usize, usize)>) {
        const LONG: usize = 256 << 10;
        const PART: usize = 128 << 10;
        let bytes: usize = runs.iter().map(|r| r.1 - r.0).sum();
        if bytes < LONG || !crate::watch::light() {
            let mut copied = 0usize;
            let mut missed = Vec::new();
            for (from, to, known) in runs {
                let got = self.take(from, to, known);
                copied += got;
                if got < to - from {
                    missed.push((from + got, to));
                }
            }
            return (copied, missed);
        }
        let mut parts = Vec::with_capacity(bytes / PART + runs.len());
        for (from, to, known) in runs {
            let mut at = from;
            while at < to {
                // Whole pages to a part.
                let next = ((at / PAGE) * PAGE + PART).min(to);
                parts.push((at, next, known, std::sync::atomic::AtomicUsize::new(0)));
                at = next;
            }
        }
        crate::land::each_wide_sub(parts.len(), &|i| {
            let (from, to, known, ref got) = parts[i];
            got.store(self.take(from, to, known), Ordering::Relaxed);
        });
        let mut copied = 0usize;
        let mut missed = Vec::new();
        for (from, to, _, got) in parts {
            let got = got.into_inner();
            copied += got;
            if got < to - from {
                missed.push((from + got, to));
            }
        }
        (copied, missed)
    }

    /// What shaders wrote in `[from, to)` (offsets) was put into title memory.
    fn note_landing(&self, from: usize, to: usize) {
        let first = self.start as usize / KERNEL_PAGE;
        let pages = (self.start as usize + from) / KERNEL_PAGE - first..(self.start as usize + to).div_ceil(KERNEL_PAGE) - first;
        let mut bits = self.landings.lock().unwrap_or_else(|e| e.into_inner());
        if bits.is_empty() {
            let all = (self.start + self.len).div_ceil(KERNEL_PAGE as u64) as usize - first;
            bits.resize(all.div_ceil(64), 0);
        }
        for page in pages {
            bits[page / 64] |= 1 << (page % 64);
        }
        self.landing.store(true, Ordering::Release);
    }

    /// [`Shadow::take`] of `[from, to)`, which the copy held before and which
    /// is written since: where it may be only the landing that wrote it, the
    /// 4 KiB that title memory and the CPU's side have alike are left as they
    /// are, and nothing of them is sent ([`land_echo`]).
    fn take_landed(&self, from: usize, to: usize) -> usize {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let start = self.start as usize;
        let first = start / KERNEL_PAGE;
        // Runs of pages noted, and not noted (any more).
        let mut runs: Vec<(usize, usize, bool)> = Vec::new();
        {
            let mut bits = self.landings.lock().unwrap_or_else(|e| e.into_inner());
            let mut at = from;
            while at < to {
                let next = ((at / KERNEL_PAGE + 1) * KERNEL_PAGE).min(to);
                let page = at / KERNEL_PAGE - first;
                let noted = bits.get(page / 64).is_some_and(|word| word >> (page % 64) & 1 != 0);
                // (A page looked at in part is looked at again.)
                if noted && next - at == KERNEL_PAGE {
                    bits[page / 64] &= !(1 << (page % 64));
                }
                match runs.last_mut() {
                    Some(last) if last.2 == noted && next - last.0 <= PAGE => last.1 = next,
                    _ => runs.push((at, next, noted)),
                }
                at = next;
            }
        }
        let mut dirty_runs: Vec<(usize, usize)> = Vec::new();
        let (mut echo_same, mut echo_diff) = (0u64, 0u64);
        let mut copied_to = from;
        TITLE.with_borrow_mut(|title| {
            'runs: for (from, to, noted) in runs {
                if !noted {
                    let got = self.copy(from, to);
                    copied_to = from + got;
                    if got < to - from {
                        break 'runs;
                    }
                    continue;
                }
                title.resize(to - from, 0);
                // (Pages that are not there read as zeros.)
                crate::host::copy_mapped(title.as_mut_ptr(), from as *const u8, to - from, false);
                let mut at = from;
                while at < to {
                    let next = ((at / KERNEL_PAGE + 1) * KERNEL_PAGE).min(to);
                    if let Some(card) = &self.card
                        && !card.staging.ensure_committed(at - start, next - start)
                    {
                        break 'runs;
                    }
                    let title = &title[at - from..next - from];
                    // SAFETY: inside the mapping of the copy's CPU side, which
                    // nothing else reads or writes there: no shader's range
                    // holds it, and the parts of a refresh lie apart.
                    let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at - start), next - at) };
                    if title == held {
                        echo_same += (next - at) as u64;
                    } else {
                        echo_diff += (next - at) as u64;
                        held.copy_from_slice(title);
                        let (lo, hi) = (at - start, next - start);
                        match dirty_runs.last_mut() {
                            Some((_, end)) if *end == lo => *end = hi,
                            _ => dirty_runs.push((lo, hi)),
                        }
                    }
                    at = next;
                    copied_to = at;
                }
            }
        });
        if echo_same != 0 {
            ECHO[0].fetch_add(echo_same, Ordering::Relaxed);
        }
        if echo_diff != 0 {
            ECHO[1].fetch_add(echo_diff, Ordering::Relaxed);
        }
        if !dirty_runs.is_empty() {
            self.changed_runs(dirty_runs.iter().copied());
            self.card_changed_runs(dirty_runs.into_iter());
        }
        copied_to - from
    }

    /// Copies title memory `[from, to)` (inside the buffer) into the copy;
    /// `known`: the copy held it before ([`send_changed`]).
    fn take(&self, from: usize, to: usize, known: bool) -> usize {
        const TAKE_CHUNK: usize = 64 << 10;
        thread_local! {
            /// Up to 64 KiB of title memory read per syscall to amortize kernel transitions.
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let Some(card) = self.card.as_ref().filter(|_| self.changes_only.load(Ordering::Relaxed) || send_changed()) else {
            if known && self.card.is_some() && self.landing.load(Ordering::Acquire) && land_echo() && !crate::host::upcheck::on() {
                return self.take_landed(from, to);
            }
            return self.copy(from, to);
        };
        let whole = !known && card.before.get().is_none();
        let start = self.start as usize;
        let upcheck = crate::host::upcheck::on();
        let (mut send_total, mut send_unchanged, mut send_bytes, mut send_runs) = (0u64, 0u64, 0u64, 0u64);
        let mut all_runs: Vec<(usize, usize)> = Vec::new();
        let mut copied_to = from;
        TITLE.with_borrow_mut(|title| {
            title.resize(TAKE_CHUNK.min(to - from), 0);
            let mut at = from;
            while at < to {
                let n = (TAKE_CHUNK - at % TAKE_CHUNK).min(to - at);
                let title = &mut title[..n];
                // (Pages that are not there read as zeros.)
                crate::host::copy_mapped(title.as_mut_ptr(), at as *const u8, n, false);
                let off = at - start;
                if whole {
                    if !card.staging.ensure_committed(off, off + n) {
                        break;
                    }
                    // SAFETY: inside the mapping of the copy's CPU side, which
                    // nothing else reads or writes there (the card copies from
                    // it): no shader's range holds it, and the parts of a
                    // refresh lie apart.
                    let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(off), n) };
                    let was = upcheck.then(|| held.to_vec());
                    held.copy_from_slice(title);
                    send_bytes += n as u64;
                    send_runs += 1;
                    if let Some(was) = was {
                        crate::host::upcheck::note(self.id, off, &was, held);
                    }
                } else if !card.staging.range_committed(off, off + n)
                    && card.staging.range_uncommitted(off, off + n)
                    && bytes_all_zero(title)
                {
                    send_unchanged += n as u64;
                } else {
                    if !card.staging.ensure_committed(off, off + n) {
                        break;
                    }
                    // SAFETY: inside the mapping of the copy's CPU side, which
                    // nothing else reads or writes there (the card copies from
                    // it): no shader's range holds it, and the parts of a
                    // refresh lie apart.
                    let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(off), n) };
                    let was = upcheck.then(|| held.to_vec());
                    let runs = word_runs(at, title, held);
                    if runs.is_empty() {
                        send_unchanged += n as u64;
                    } else {
                        send_runs += runs.len() as u64;
                        for (a, len) in runs {
                            held[a..a + len].copy_from_slice(&title[a..a + len]);
                            send_bytes += len as u64;
                            let (c0, c1) = (off + a, off + a + len);
                            match all_runs.last_mut() {
                                Some(last) if c0 <= last.1 => last.1 = last.1.max(c1),
                                _ => all_runs.push((c0, c1)),
                            }
                        }
                    }
                    if let Some(was) = was {
                        crate::host::upcheck::note(self.id, off, &was, held);
                    }
                }
                send_total += n as u64;
                at += n;
                copied_to = at;
            }
        });
        if whole {
            if copied_to > from {
                self.changed(from - start, copied_to - start);
                self.card_changed(from - start, copied_to - start);
            }
        } else if !all_runs.is_empty() {
            self.changed_runs(all_runs.iter().copied());
            self.card_changed_runs(all_runs.into_iter());
        }
        if send_total != 0 {
            SEND[0].fetch_add(send_total, Ordering::Relaxed);
        }
        if send_unchanged != 0 {
            SEND[1].fetch_add(send_unchanged, Ordering::Relaxed);
        }
        if send_bytes != 0 {
            SEND[2].fetch_add(send_bytes, Ordering::Relaxed);
        }
        if send_runs != 0 {
            SEND[3].fetch_add(send_runs, Ordering::Relaxed);
        }
        copied_to - from
    }

    /// Copies title memory `[from, to)`, cut to the buffer, into the copy.
    fn copy(&self, from: usize, to: usize) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from < to
            && self.card.is_none()
            && self.place.is_none()
            && !self.written()
            && !self.changes_only.load(Ordering::Relaxed)
        {
            let mode = copy_filter();
            if mode != 0 {
                return self.copy_filtered(from, to, mode == 2);
            }
        }
        if from < to
            && let Some(card) = &self.card
            && !card.staging.ensure_committed(from - start, to - start)
        {
            return 0;
        }
        // SAFETY: inside the mapping (`from` and `to` are within the buffer).
        let at = unsafe { self.data.add(from - start) };
        // Non-filtered path: invalidate cached block hashes.
        self.unfiltered();
        if self.card.is_some() && from < to && crate::host::upcheck::on() {
            for_pieces_of(from - start, to - start, |a, b| {
                let was = self.card_held(a, b - a);
                // SAFETY: inside the mapping, as above.
                crate::host::copy_mapped(unsafe { self.data.add(a) }, (start + a) as *const u8, b - a, false);
                crate::host::upcheck::note(self.id, a, &was, &self.card_held(a, b - a));
            });
        } else {
            crate::host::copy_mapped(at, from as *const u8, to - from, false);
        }
        // After the bytes are in: a snapshot taken meanwhile is not current.
        self.changed(from - start, to - start);
        self.card_changed(from - start, to - start);
        to - from
    }

    /// [`Shadow::copy`] for single-sided GPU-readable upload copies never written
    /// by shaders (`VICTORY_COPY_FILTER`, adapted from `ReZOnGithub/VIctory-lap`
    /// `0388407`, GPL-3.0): reads title memory once into a thread-local buffer and
    /// skips writing whole 256-byte blocks whose hash matches what was last written.
    fn copy_filtered(&self, from: usize, to: usize, check: bool) -> usize {
        const BLOCK: usize = 256;
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let start = self.start as usize;
        let len = self.len as usize;
        let filter = self
            .filter
            .get_or_init(|| (0..len.div_ceil(BLOCK)).map(|_| AtomicU64::new(0)).collect());
        let raw_epoch = self.filter_epoch.load(Ordering::Acquire);
        let epoch = raw_epoch.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let (mut same, mut sent, mut wrong) = (0u64, 0u64, 0u64);
        TITLE.with_borrow_mut(|title| {
            title.resize(PIECE, 0);
            let mut at = from;
            while at < to {
                // Pieces end on 64 KiB boundaries relative to `start`, keeping 256-byte blocks intact.
                let n = (PIECE - (at - start) % PIECE).min(to - at);
                // Unmapped pages read as zeros.
                crate::host::copy_mapped(title.as_mut_ptr(), at as *const u8, n, false);
                let first = at - start;
                let mut o = first;
                while o < first + n {
                    let b = o / BLOCK;
                    let block_end = ((b + 1) * BLOCK).min(len);
                    let (lo, hi) = (o, (first + n).min(block_end));
                    let bytes = &title[lo - first..hi - first];
                    let whole = lo == b * BLOCK && hi == block_end;
                    let hash = (block_hash(bytes) ^ epoch) | 1;
                    if whole
                        && filter[b].load(Ordering::Relaxed) == hash
                        && self.filter_epoch.load(Ordering::Acquire) == raw_epoch
                    {
                        same += (hi - lo) as u64;
                        if check {
                            // SAFETY: inside the copy's mapping; diagnostic readback verification.
                            let held = unsafe { std::slice::from_raw_parts(self.data.add(lo).cast_const(), hi - lo) };
                            if held != bytes {
                                wrong += (hi - lo) as u64;
                                // SAFETY: inside the copy's mapping.
                                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.data.add(lo), hi - lo) };
                            }
                        }
                    } else {
                        // SAFETY: inside the copy's mapping; refresh parts are disjoint.
                        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.data.add(lo), hi - lo) };
                        let store = if whole && self.filter_epoch.load(Ordering::Acquire) == raw_epoch {
                            hash
                        } else {
                            0
                        };
                        filter[b].store(store, Ordering::Relaxed);
                        sent += (hi - lo) as u64;
                    }
                    o = hi;
                }
                at += n;
            }
        });
        FILTER[0].fetch_add((to - from) as u64, Ordering::Relaxed);
        FILTER[1].fetch_add(same, Ordering::Relaxed);
        FILTER[2].fetch_add(sent, Ordering::Relaxed);
        FILTER[3].fetch_add(wrong, Ordering::Relaxed);
        if wrong != 0 {
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(
                    id = self.id,
                    wrong,
                    from = from - start,
                    to = to - start,
                    "blocks skipped by copy filter disagreed with buffer contents (VICTORY_COPY_FILTER=check)"
                );
            }
        }
        self.changed(from - start, to - start);
        to - from
    }

    /// Invalidates all cached [`copy_filtered`] block hashes because another path
    /// wrote (or enabled GPU writes to) the copy.
    fn unfiltered(&self) {
        if self.filter.get().is_some() {
            self.filter_epoch.fetch_add(1, Ordering::Release);
        }
    }

    /// Whether shaders read and write this copy in the card's own memory
    /// ([`cards`]).
    pub(crate) fn carded(&self) -> bool {
        self.card.is_some()
    }

    /// Shaders store in it what is not declared: from here on only the dwords
    /// the title changes go up ([`by_address`]).
    pub(crate) fn keep_stores(&self) {
        self.changes_only.store(true, Ordering::Relaxed);
    }

    /// Offsets `[from, to)` go up again whole, as the CPU's side has them.
    pub(crate) fn resend(&self, from: usize, to: usize) {
        if let Some(card) = &self.card
            && !card.staging.ensure_committed(from, to)
        {
            return;
        }
        self.card_changed(from, to);
    }

    /// The CPU side's bytes at offsets `[from, to)` changed: they go to the
    /// card's side before the next submission.
    fn card_changed(&self, from: usize, to: usize) {
        self.card_changed_runs(std::iter::once((from, to)));
    }

    /// [`Shadow::card_changed`] of each of `runs`.
    fn card_changed_runs(&self, runs: impl Iterator<Item = (usize, usize)>) {
        let Some(card) = &self.card else {
            return;
        };
        let mut runs = runs.filter(|r| r.0 < r.1).peekable();
        if runs.peek().is_none() {
            return;
        }
        let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
        for (from, to) in runs {
            match dirty.last_mut() {
                Some(last) if from <= last.1 && to >= last.0 => *last = (last.0.min(from), last.1.max(to)),
                _ => dirty.push((from, to)),
            }
        }
        // (Under the lock: what takes the list sees it or finds it set.)
        if !card.touched.swap(true, Ordering::AcqRel)
            && let Some(me) = card.me.get()
        {
            TOUCHED.lock().unwrap_or_else(|e| e.into_inner()).push(me.clone());
        }
    }

    /// Bulk-appends pre-coalesced, strictly ascending `(from, to)` slices into
    /// `card.dirty` using slice copies (joining only slice boundaries).
    fn card_changed_runs_slices(&self, slices: &[&[(usize, usize)]]) {
        let Some(card) = &self.card else {
            return;
        };
        let total: usize = slices.iter().map(|s| s.len()).sum();
        if total == 0 {
            return;
        }
        let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
        dirty.reserve(total);
        for &slice in slices {
            if slice.is_empty() {
                continue;
            }
            let (first_from, first_to) = slice[0];
            if let Some(last) = dirty.last_mut()
                && first_from <= last.1
                && first_to >= last.0
            {
                *last = (last.0.min(first_from), last.1.max(first_to));
                if slice.len() > 1 {
                    dirty.extend_from_slice(&slice[1..]);
                }
            } else {
                dirty.extend_from_slice(slice);
            }
        }
        // (Under the lock: what takes the list sees it or finds it set.)
        if !card.touched.swap(true, Ordering::AcqRel)
            && let Some(me) = card.me.get()
        {
            TOUCHED.lock().unwrap_or_else(|e| e.into_inner()).push(me.clone());
        }
    }

    /// Whether shaders were ever declared to write it.
    pub(crate) fn written(&self) -> bool {
        self.written.load(Ordering::Acquire)
    }

    /// `bytes` were put into title memory at `address`, and the submission
    /// being prepared copies the same to the copy at that copy's place in its
    /// list: the reference (the CPU's side of a copy in the card's memory, the
    /// snapshot) takes them and nothing is sent. What the card makes of them
    /// is then what differs from them when the submission has run. The range
    /// is declared written by it, and its sends are taken.
    pub(crate) fn placed_copy(&self, address: usize, bytes: &[u8]) {
        self.unfiltered();
        let (from, to) = self.inside(address, bytes.len());
        if from >= to || self.place.is_some() {
            return;
        }
        let bytes = &bytes[self.start as usize + from - address..][..to - from];
        let _merging = self
            .merging
            .write_mask(range_stripe_mask(self.start as usize + from, self.start as usize + to));
        if let Some(card) = &self.card {
            if !card.staging.ensure_committed(from, to) {
                return;
            }
            // SAFETY: inside the mapping of the CPU's side, in a range no
            // refresh writes; the lock keeps the landing out.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.data.add(from), bytes.len()) };
        } else if let Some(snapshot) = self.before.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            // SAFETY: the snapshot's allocation holds the copy's length.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), snapshot.as_mut_ptr().add(from), bytes.len()) };
        }
        self.changed(from, to);
    }

    /// Of a copy in the card's memory: where its CPU side is.
    pub(crate) fn card_data(&self) -> *const u8 {
        self.data
    }

    /// Diagnostics: of a copy in the card's memory, what its CPU side holds
    /// at offsets `[at, at + len)` (cut to the copy).
    pub(crate) fn card_held(&self, at: usize, len: usize) -> Vec<u8> {
        let to = (at + len).min(self.len as usize);
        let Some(card) = &self.card else {
            return Vec::new();
        };
        if at >= to {
            return Vec::new();
        }
        match &card.staging {
            CardCpu::Virtual(mirror) => {
                let mut out = vec![0u8; to - at];
                // SAFETY: `to <= self.len <= mirror.size`; reads committed pages and zero-fills uncommitted ones.
                unsafe { mirror.copy_out(at, &mut out) };
                out
            }
            CardCpu::Resource(_) => {
                // SAFETY: inside the mapping; the caller holds the submission lock,
                // under which it is written but for what is being landed.
                unsafe { std::slice::from_raw_parts(self.data.add(at).cast_const(), to - at) }.to_vec()
            }
        }
    }

    /// Diagnostics: the offsets whose bytes have not gone to the card's side
    /// yet.
    pub(crate) fn card_dirty_now(&self) -> Vec<(usize, usize)> {
        self.card.as_ref().map_or_else(Vec::new, |c| c.dirty.lock().unwrap_or_else(|e| e.into_inner()).clone())
    }

    /// Of a copy in the card's memory: `Some(before)` (the card side's piece-hash
    /// resource if created yet) without allocating a D3D12 staging resource.
    pub(crate) fn card_before_buffer(&self) -> Option<Option<&ID3D12Resource>> {
        let card = self.card.as_ref()?;
        Some(card.before.get().map(|b| &b.buffer))
    }

    /// Whether this copy is carded and already has its `before` piece-hash resource.
    #[inline]
    pub(crate) fn card_has_before(&self) -> bool {
        self.card.as_ref().is_some_and(|c| c.before.get().is_some())
    }

    /// Lazily resolves (or allocates and syncs from the virtual mirror) a D3D12
    /// `ID3D12Resource` CPU-side staging buffer for `ranges` when an `own.is_none()`
    /// fallback or diagnostic path requires GPU-readable staging.
    pub(crate) fn card_staging(&self, host: &crate::host::Host, ranges: &[(usize, usize)]) -> Option<&ID3D12Resource> {
        let card = self.card.as_ref()?;
        card.staging.staging(host, ranges)
    }

    /// Byte offset inside `self.buffer` where this copy's card memory starts
    /// (0 for standalone buffers; non-zero for chunks of a reserved BVH arena).
    pub(crate) fn card_offset(&self) -> u64 {
        self.card.as_ref().map_or(0, |c| c.offset)
    }

    /// Cached GPU virtual address of the card side's piece-hash slice or
    /// standalone hash buffer, if created.
    #[inline]
    pub(crate) fn card_before_gpu(&self) -> Option<u64> {
        self.card.as_ref()?.before.get().map(|b| b.gpu)
    }

    /// Shader writes are declared for a copy in the card's memory: makes
    /// its hashes' place with `make` (bytes to buffer) if it has none: a
    /// slice of a shared buffer ([`Before`]), or a buffer of its own.
    /// Whether one was made now: the caller fills it, whole, from the
    /// card's side before the submission's lists run. Without one (no
    /// memory) every piece of a declared range is fetched.
    pub(crate) fn card_make_before(&self, make: impl FnOnce(u64) -> Option<ID3D12Resource>) -> bool {
        let Some(card) = &self.card else {
            return false;
        };
        if card.before.get().is_some() {
            return false;
        }
        let _lock = card.before_lock.lock().unwrap_or_else(|e| e.into_inner());
        if card.before.get().is_some() {
            return false;
        }
        let bytes = card_hash_bytes(card.size);
        let before = if hash_class(bytes).is_some() {
            hash_take(bytes, make)
        } else {
            make(bytes).map(|buffer| {
                // SAFETY: `buffer` is a live D3D12 buffer created by `make`.
                let gpu = unsafe { buffer.GetGPUVirtualAddress() };
                Before { buffer, gpu, class: None }
            })
        };
        let Some(before) = before else {
            return false;
        };
        let set = card.before.set(before);
        debug_assert!(set.is_ok());
        CARD_BYTES[1].fetch_add(bytes, Ordering::Relaxed);
        true
    }

    /// The declared range `[address, end)` as the compare on the card
    /// takes it; `None` if none of it lies in the copy.
    pub(crate) fn card_span(&self, address: usize, end: usize) -> Option<CardSpan> {
        let (from, to) = self.inside(address, end.saturating_sub(address));
        (from < to).then(|| card_span_of(self.start as usize, from, to))
    }

    /// The pieces that hold offsets `[from, to)` of the copy (cut to it),
    /// as the card's hashing takes them.
    pub(crate) fn card_run(&self, from: usize, to: usize) -> CardSpan {
        let to = to.min(self.len as usize);
        card_span_of(self.start as usize, from.min(to.saturating_sub(1)), to)
    }

    /// Pieces of `ranges` as sorted disjoint runs.
    pub(crate) fn card_piece_runs(&self, ranges: &[(usize, usize)]) -> Vec<CardSpan> {
        card_piece_runs_of(self.start as usize, self.len as usize, ranges)
    }

    /// The offsets of piece `i` of `span` that lie in the span.
    pub(crate) fn card_piece(&self, span: &CardSpan, i: u32) -> (usize, usize) {
        card_piece_of(self.start as usize, self.len as usize, span, i)
    }

    /// The piece that holds offset `at`.
    pub(crate) fn card_piece_of(&self, at: usize) -> u32 {
        self.pieces(at, at + 1).start as u32
    }

    /// The offsets the compare on the card hashes of a piece: what lies of
    /// it in the card's buffer (which may be longer than the copy), widened
    /// to 16 bytes.
    pub(crate) fn card_hashed(&self, piece: u32) -> (usize, usize) {
        let size = self.card_hash_size() as usize;
        card_hashed_of(self.start as usize, size, piece as usize)
    }

    /// The bytes of the copy the card's hashes cover: the title buffer's own,
    /// rounded up to the hash's 16-byte step. The card's buffer is the title
    /// buffer rounded up to 64 KiB, of which a title buffer of 288 bytes can
    /// give nothing back but those (after fxceless c36971b2).
    /// `VICTORY_CARD_HASH_LEN=0`: the whole buffer.
    pub(crate) fn card_hash_size(&self) -> u64 {
        static OWN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let size = self.card.as_ref().map_or(self.len, |c| c.size);
        if *OWN.get_or_init(|| std::env::var_os("VICTORY_CARD_HASH_LEN").is_none_or(|v| v != "0")) {
            self.len.next_multiple_of(16).min(size)
        } else {
            size
        }
    }

    /// The walls trace (`crate::host::walls_trace`): a piece of `fetched`
    /// bytes of this copy came back from the card and `written` of them
    /// went into title memory. Summed per buffer and logged once a frame:
    /// which shader-written buffers the title's CPU could see fresh in
    /// that frame, and how much of each changed.
    pub(crate) fn walls_merged(&self, fetched: usize, written: usize) {
        if !crate::host::walls_trace() {
            return;
        }
        static SEEN: Mutex<(u64, BTreeMap<u64, (u64, u32, u64, u64)>)> = Mutex::new((0, BTreeMap::new()));
        let frame = crate::frame::current();
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.0 != frame {
            let buffers: Vec<String> = seen
                .1
                .iter()
                .map(|(at, v)| format!("{at:#x}+{:#x}: {} pieces, {} fetched, {} written", v.0, v.1, v.2, v.3))
                .take(32)
                .collect();
            if !buffers.is_empty() {
                tracing::info!(
                    frame = seen.0,
                    count = seen.1.len(),
                    buffers = ?buffers,
                    "walls trace: shader-written card buffers merged into title memory in this frame"
                );
            }
            seen.1.clear();
            seen.0 = frame;
        }
        let entry = seen.1.entry(self.start).or_insert((self.len, 0, 0, 0));
        entry.1 += 1;
        entry.2 += fetched as u64;
        entry.3 += written as u64;
    }

    /// After a submission, for a copy in the card's memory: `gpu` is what
    /// the card's side holds at offset `at` on, in a piece the compare
    /// found differing. The bytes shaders wrote (those that differ from the
    /// CPU's side, which is what the card's side held when they started)
    /// go into title memory, from the first to the last of them, as
    /// [`Shadow::copy_back`] puts them; the CPU's side takes the result and
    /// sends it up before the next submission. `title` is scratch memory.
    /// Returns the bytes written to title memory.
    pub(crate) fn card_merge(&self, at: usize, gpu: &[u8], title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        let Some(card) = &self.card else {
            return 0;
        };
        if at + gpu.len() > self.len as usize || !card.staging.ensure_committed(at, at + gpu.len()) {
            return 0;
        }
        // SAFETY: inside the mapping (checked above); only the submitting
        // thread writes it.
        let old = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, old) else {
            return 0;
        };
        let last = last_difference(gpu, old).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, old) = (&gpu[first..=last], &mut old[first..=last]);
        title.clear();
        title.resize(n, 0);
        let mut written = 0;
        if crate::host::read_into((start + at) as *const u8, title) {
            // The stretch as read: what the card did not change is the
            // title's, and may have been written again since.
            // As in `copy_back`: the card's byte where it is not what it
            // was before the submission, else the title's.
            let mut differs = 0u8;
            let was = title.clone();
            for ((t, g), o) in title.iter_mut().zip(gpu).zip(old.iter_mut()) {
                let wrote = if *g != *o { 0xffu8 } else { 0 };
                let merged = (*t & !wrote) | (*g & wrote);
                differs |= merged ^ *t;
                *t = merged;
                *o = merged;
            }
            if differs != 0 {
                written = put_changed(start + at, &was, title);
            }
        } else {
            // Title memory is not mapped there: the copy keeps what the
            // card wrote, as before.
            old.copy_from_slice(gpu);
        }
        // The card's side and its "before" take the result.
        self.card_changed(at, at + n);
        written
    }

    /// [`relay`], for a copy in the card's memory: `gpu` is what the
    /// card's side held at offset `at` on when a fetch sent after send
    /// `fetched_after` (`crate::host`'s order of the queue) ran, in a piece
    /// the compare found differing. The bytes that differ from the CPU's
    /// side are what shaders wrote; they go into title memory, from the
    /// first to the last of them, and into the CPU's side. Nothing is sent
    /// up afterwards (the card holds these bytes or newer ones: sending
    /// them up could undo a later flight's write), and the title's other
    /// bytes are left to the refresh.
    ///
    /// Left out: bytes of the CPU's side that hold title bytes the card
    /// had not received when the fetch ran, those still to go up and those
    /// that went up with a later send. There the card's side is the older
    /// one, and taking it for a shader's write would put it over what the
    /// title wrote. Under the CPU side's lock (the snapshot's, which such
    /// a copy has no other use for), as [`Shadow::merge_under_writes`].
    /// `title` is scratch memory. Returns the bytes written to title
    /// memory.
    pub(crate) fn card_merge_relay(&self, at: usize, gpu: &[u8], fetched_after: u64, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        let Some(card) = &self.card else {
            return 0;
        };
        if at + gpu.len() > self.len as usize || !card.staging.ensure_committed(at, at + gpu.len()) {
            return 0;
        }
        let _side = self.before.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: inside the mapping (checked above). The offsets are in a
        // range declared and not done with, which no refresh writes; what
        // does write it (the title's bytes put in under shader writes)
        // holds the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, held) else {
            return 0;
        };
        let last = last_difference(gpu, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, held) = (&gpu[first..=last], &mut held[first..=last]);
        let skip: Vec<(usize, usize)> = {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            let mut skip: Vec<(usize, usize)> = dirty.iter().copied().filter(|&(a, b)| a < at + n && b > at).collect();
            sent.near(fetched_after, at, at + n, &mut skip);
            skip
        };
        title.clear();
        title.resize(n, 0);
        let mapped = crate::host::read_into((start + at) as *const u8, title);
        let was = title.clone();
        let mut changed = false;
        for (a, b) in outside(at, at + n, skip) {
            let (a, b) = (a - at, b - at);
            // Title memory that is not mapped: the CPU's side keeps what
            // the card wrote, as before; `title` is scratch then.
            changed |= merge_piece(&gpu[a..b], &mut held[a..b], &mut title[a..b]);
        }
        if !mapped || !changed {
            return 0;
        }
        put_changed(start + at, &was, title)
    }
}

/// For tests: copies with no host buffer behind them.
#[cfg(test)]
impl Shadow {
    /// A copy at `data` of title memory `[start, start + len)`, with a card
    /// side if `card`. It is never let go: there is no buffer to release.
    pub(crate) fn unbacked(start: u64, data: *mut u8, len: u64, card: bool) -> Arc<Shadow> {
        // SAFETY: an interface pointer nothing calls.
        let none = || unsafe { std::mem::transmute::<usize, ID3D12Resource>(8) };
        let mut shadow = Shadow::new(none(), data, 0, start, len);
        shadow.inline_snapshots = true;
        if card {
            shadow.card = Some(Card {
                staging: CardCpu::Resource(none()),
                before: std::sync::OnceLock::new(),
                before_lock: Mutex::new(()),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                touched: Default::default(),
                me: std::sync::OnceLock::new(),
                size: len.next_multiple_of(PIECE as u64),
                vram_counted: false,
                by_address_vram: false,
                offset: 0,
            });
        }
        let shadow = Arc::new(shadow);
        std::mem::forget(shadow.clone());
        shadow
    }

    /// What shaders wrote goes into title memory ([`put_changed`]).
    pub(crate) fn put(at: usize, title: &[u8], merged: &[u8]) {
        put_changed(at, title, merged);
    }

    /// What is to go up to the card, noted as sent with `number`, as
    /// [`card_dirty`] does; notes of sends up to `merged` go.
    pub(crate) fn send_up(&self, number: u64, merged: u64) -> Vec<(usize, usize)> {
        let card = self.card.as_ref().unwrap();
        let mut dirty = card.dirty.lock().unwrap();
        let ranges = std::mem::take(&mut *dirty);
        let mut sent = card.sent.lock().unwrap();
        sent.forget(merged);
        sent.note(number, ranges.clone());
        ranges
    }

    /// What is to go up to the card, taken.
    pub(crate) fn take_dirty(&self) -> Vec<(usize, usize)> {
        std::mem::take(&mut *self.card.as_ref().unwrap().dirty.lock().unwrap())
    }
}

impl Shadow {
    /// [`Shadow::card_merge_relay`] of several pieces, each within one
    /// 64 KiB block of title memory: from and to (offsets in the copy), and
    /// where the fetched bytes are. On any thread: several may land pieces
    /// of one copy, no two the same bytes. Returns the bytes put into title
    /// memory.
    ///
    /// What is left out is as there, asked once for all of them: the notes
    /// of bytes that went up (or are to go up) behind the fetch only move
    /// from `dirty` to `sent`, with a later number, and grow only by
    /// [`Shadow::merge_under_writes`], which the lock held here keeps out.
    ///
    /// # Safety
    /// The third of each piece is the address of its bytes, which stay as
    /// they are during the call.
    pub(crate) unsafe fn land_card(&self, pieces: &[(usize, usize, usize)], fetched_after: u64, notes: &mut crate::land::Notes) -> u64 {
        self.unfiltered();
        let Some(card) = &self.card else {
            return 0;
        };
        let mask = pieces
            .iter()
            .filter(|&&(lo, hi, _)| lo < hi && hi <= self.len as usize)
            .fold(0u64, |m, &(lo, hi, _)| {
                m | range_stripe_mask(self.start as usize + lo, self.start as usize + hi)
            });
        if mask == 0 {
            return 0;
        }
        let waiting = std::time::Instant::now();
        let _merging = self.merging.read_mask(mask);
        crate::land::spent(crate::land::stat::LOCK, waiting);
        let (from, to) = pieces.iter().fold((usize::MAX, 0), |(a, b), p| (a.min(p.0), b.max(p.1)));
        let skip: Vec<(usize, usize)> = {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            let mut skip: Vec<(usize, usize)> = dirty.iter().copied().filter(|&(a, b)| a < to && b > from).collect();
            sent.near(fetched_after, from, to, &mut skip);
            skip
        };
        let mut put = 0;
        for &(lo, hi, now) in pieces {
            if lo >= hi || hi > self.len as usize || !card.staging.ensure_committed(lo, hi) {
                continue;
            }
            let near: Vec<(usize, usize)> = skip.iter().copied().filter(|&(a, b)| a < hi && b > lo).collect();
            let parts: Vec<(usize, usize)> = outside(lo, hi, near).into_iter().map(|(a, b)| (a - lo, b - lo)).collect();
            // SAFETY: inside the mapping (checked above), in a range
            // declared and not done with, which no refresh writes; the
            // title's bytes are kept out by the lock; the caller's.
            // Where title memory is not mapped the CPU's side keeps what
            // the card wrote, as before.
            let merged =
                unsafe { crate::land::piece(self.start as usize + lo, now as *const u8, self.data.add(lo), &parts, true, notes, self) };
            self.walls_merged(hi - lo, merged as usize);
            if merged > 0 {
                self.note_landing(lo, hi);
            }
            put += merged;
        }
        put
    }

    /// [`Shadow::relay_merge`] of a piece `[at, at + n)` (within one 64 KiB
    /// block of title memory) of a copy in the PC's memory; on any thread,
    /// as [`Shadow::land_card`]. The copy is read once and never written.
    /// Returns the bytes put into title memory.
    pub(crate) fn land_back(&self, at: usize, n: usize, notes: &mut crate::land::Notes) -> u64 {
        self.unfiltered();
        if self.card.is_some() || n == 0 || at + n > self.len as usize {
            return 0;
        }
        let waiting = std::time::Instant::now();
        let _merging = self
            .merging
            .read_mask(range_stripe_mask(self.start as usize + at, self.start as usize + at + n));
        crate::land::spent(crate::land::stat::LOCK, waiting);
        // The snapshot's memory stays where it is until the range is done
        // with (`copy_back_done`), which comes after this.
        let Some(held) = self.before.lock().unwrap_or_else(|e| e.into_inner()).as_mut().map(Vec::as_mut_ptr) else {
            return 0;
        };
        // SAFETY: inside the copy's mapping (checked above), which only the
        // card writes there, and inside the snapshot's allocation, which
        // holds the copy's length (`writing`): these offsets are in a range
        // declared and not done with, whose bytes it holds, and the lock
        // keeps out what else writes them. Title memory that is not there
        // is looked at again when the next flight that declared the range
        // lands.
        unsafe { crate::land::piece(self.start as usize + at, self.data.add(at), held.add(at), &[(0, n)], false, notes, self) }
    }

    /// What shaders wrote in 64 KiB block `block` (of title memory) of this
    /// copy was put into title memory beside the guard, which was noted as a
    /// write with number `now`, `before` the number of the block's last write
    /// before. If the copy held title memory's bytes of the block ahead of
    /// that it holds them still, and is noted to ([`crate::land`] says why);
    /// whether it was.
    ///
    /// That it did: it took the whole block after that write, and no other
    /// came that is not noted yet. Looked at after the note, whatever comes
    /// later has a number above it: a write of the title's takes the block's
    /// bit, until an asking has noted it.
    pub(crate) fn landed(&self, block: usize, before: u64, now: u64) -> bool {
        let Some(page) = block.checked_sub(self.start as usize / PAGE) else {
            return false;
        };
        let _lock = self.copy_lock.lock().unwrap_or_else(|e| e.into_inner());
        let Some(slot) = self.copied.get(page) else {
            return false;
        };
        let cur = slot.load(Ordering::Relaxed);
        let held = cur != 0 && cur >= before && crate::watch::block_published(block);
        if held {
            slot.store(cur.max(now), Ordering::Release);
        }
        held
    }
}

#[cfg(test)]
mod land_tests {
    use super::{Card, PIECE, Shadow};
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    /// A copy in the card's memory of title memory at `title` (its card side
    /// is never looked at here), all bytes 0 on the CPU's side.
    fn copy_of(title: usize, len: usize) -> Option<Shadow> {
        let (buffer, data) = crate::host::host()?.shared_buffer(len as u64)?;
        // SAFETY: the mapping, `len` bytes.
        unsafe { std::ptr::write_bytes(data, 0, len) };
        let mut shadow = Shadow::new(buffer.clone(), data, 0, title as u64, len as u64);
        shadow.card = Some(Card::new(
            super::CardCpu::Resource(buffer),
            len as u64,
            false,
            false,
            0,
        ));
        Some(shadow)
    }

    /// Memory that stays (`crate::watch` knows its addresses): private, or a
    /// view noted as the runtime notes the title's.
    fn memory(len: usize, view: bool) -> usize {
        use windows_sys::Win32::System::Memory as mem;
        // SAFETY: plain allocations of our own.
        unsafe {
            if !view {
                return mem::VirtualAlloc(std::ptr::null(), len, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) as usize;
            }
            let section = mem::CreateFileMappingW(-1isize as _, std::ptr::null(), mem::PAGE_READWRITE, 0, len as u32, std::ptr::null());
            let at = mem::MapViewOfFile(section, mem::FILE_MAP_WRITE, 0, 0, len).Value as usize;
            crate::inplace::title_memory_section(section as usize, len as u64, true);
            crate::title_memory_remapped(at, len);
            crate::inplace::title_memory_view(at, len, section as usize, 0);
            at
        }
    }

    fn random(seed: &mut u64) -> usize {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 8) as usize
    }

    /// [`Shadow::land_card`] leaves title memory and the CPU's side as
    /// [`Shadow::card_merge_relay`] does, with title bytes that went up
    /// behind the fetch, or have not gone up, left out.
    #[test]
    fn pieces_land_as_the_merge_one_by_one_lands_them() {
        assert!(crate::safecopy::on());
        const LEN: usize = 3 * PIECE;
        let mut seed = 0x1234_5678_9abcu64;
        for view in [false, true] {
            let (a, b) = (memory(LEN, view), memory(LEN, view));
            let (Some(one), Some(many)) = (copy_of(a, LEN), copy_of(b, LEN)) else {
                return; // no host GPU
            };
            // SAFETY: the two memories and the two mappings.
            let bytes = |at: usize| unsafe { std::slice::from_raw_parts_mut(at as *mut u8, LEN) };
            for round in 0..40u32 {
                let base: Vec<u8> = (0..LEN).map(|_| random(&mut seed) as u8).collect();
                let (mut held, mut title, mut now) = (base.clone(), base.clone(), base);
                let (mut dirty, mut sent) = (Vec::new(), Vec::new());
                for k in 0..120 {
                    let at = random(&mut seed) % LEN / 4 * 4;
                    let n = (random(&mut seed) % 900 / 4 * 4).min(LEN - at);
                    match k % 4 {
                        0 | 1 => now[at..at + n].fill(random(&mut seed) as u8),
                        2 => title[at..at + n].fill(random(&mut seed) as u8),
                        // Title bytes put into the CPU's side meanwhile.
                        _ => {
                            let byte = random(&mut seed) as u8;
                            held[at..at + n].fill(byte);
                            title[at..at + n].fill(byte);
                            if k % 8 == 3 {
                                dirty.push((at, at + n));
                            } else {
                                sent.push((at, at + n, u64::from(round % 3) + (k as u64 / 16)));
                            }
                        }
                    }
                }
                let after = 4u64;
                for (shadow, at) in [(&one, a), (&many, b)] {
                    crate::watch::writing(at, LEN);
                    bytes(at).copy_from_slice(&title);
                    bytes(shadow.data as usize).copy_from_slice(&held);
                    let card = shadow.card.as_ref().expect("made with one");
                    *card.dirty.lock().unwrap() = dirty.clone();
                    *card.sent.lock().unwrap() = super::SentRuns::of(&sent);
                }
                let pieces: Vec<(usize, usize)> = (0..3).map(|p| (p * PIECE + 16, (p + 1) * PIECE - 4)).collect();
                let mut scratch = Vec::new();
                for &(lo, hi) in &pieces {
                    one.card_merge_relay(lo, &now[lo..hi], after, &mut scratch);
                }
                let addressed: Vec<(usize, usize, usize)> =
                    pieces.iter().map(|&(lo, hi)| (lo, hi, now.as_ptr() as usize + lo)).collect();
                let mut notes = crate::land::Notes::default();
                // SAFETY: the fetched bytes are `now`'s.
                unsafe { many.land_card(&addressed, after, &mut notes) };
                notes.flush();
                assert!(bytes(a) == bytes(b), "title memory, round {round}");
                assert!(bytes(one.data as usize) == bytes(many.data as usize), "the CPU's side, round {round}");
            }
        }
    }

    /// Landings of one copy on several threads, the title writing dwords of
    /// the same blocks, and the title's bytes put into the CPU's side under
    /// the shaders' writes ([`Shadow::merge_under_writes`]), all at once. The
    /// card has never received the title's bytes: what is fetched holds older
    /// ones there, which must not be taken for shaders' writes.
    #[test]
    fn landings_and_title_bytes_going_in_keep_each_others_bytes() {
        assert!(crate::safecopy::on());
        const BLOCKS: usize = 16;
        const LEN: usize = BLOCKS * PIECE;
        let title = memory(LEN, true);
        let Some(shadow) = copy_of(title, LEN) else {
            return; // no host GPU
        };
        shadow.pending.lock().unwrap().push((title, title + LEN));
        shadow.has_pending.store(true, Ordering::Release);
        // SAFETY: committed, aligned; touched as atomics or by the landing's
        // stores of whole dwords.
        let dword = |i: usize| unsafe { &*((title + i * 4) as *const AtomicU32) };
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            let writer = s.spawn(|| {
                let mut value = 1u32;
                while !stop.load(Ordering::Relaxed) {
                    for i in (1..LEN / 4).step_by(4 * 331) {
                        assert_eq!(dword(i).swap(value, Ordering::Relaxed), value - 1, "dword {i}: undone");
                    }
                    value += 1;
                    std::thread::sleep(std::time::Duration::from_micros(200));
                }
                value - 1
            });
            s.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    let mut runs = usize::MAX;
                    assert!(!shadow.merge_under_writes(title, LEN, &mut runs));
                    // Sent up, as the preparing of a submission would: noted
                    // with a number behind the fetches'.
                    let card = shadow.card.as_ref().expect("made with one");
                    let mut dirty = card.dirty.lock().unwrap();
                    let mut sent = card.sent.lock().unwrap();
                    sent.note(9, std::mem::take(&mut *dirty));
                }
            });
            let mut now = vec![0u8; LEN];
            for round in 1..200u32 {
                for block in (0..BLOCKS).filter(|b| (*b as u32 * 5 + round) % 3 != 0) {
                    for i in (block * PIECE / 4 + 3..(block + 1) * PIECE / 4).step_by(4) {
                        now[i * 4..i * 4 + 4].copy_from_slice(&(round << 20 | i as u32).to_le_bytes());
                    }
                }
                let at = now.as_ptr() as usize;
                crate::land::each(BLOCKS, &|b| {
                    let mut notes = crate::land::Notes::default();
                    let (lo, hi) = (b * PIECE, (b + 1) * PIECE);
                    // SAFETY: the fetched bytes are `now`'s; each block once.
                    unsafe { shadow.land_card(&[(lo, hi, at + lo)], 8, &mut notes) };
                    notes.flush();
                });
                for i in (3..LEN / 4).step_by(4 * 53) {
                    let expect = u32::from_le_bytes(now[i * 4..i * 4 + 4].try_into().expect("four"));
                    assert_eq!(dword(i).load(Ordering::Relaxed), expect, "round {round} dword {i}");
                }
            }
            stop.store(true, Ordering::Relaxed);
            let last = writer.join().expect("nothing undone");
            assert!((1..LEN / 4).step_by(4 * 331).all(|i| dword(i).load(Ordering::Relaxed) == last));
        });
    }
}

/// Upper sizes of [`Buffers::tiers`] before the unbounded overflow tier
/// (`linkoovosh/LinkoArts-build` `93c6311`, GPL-3.0).
const TIERS: [u64; 4] = [4 << 10, 64 << 10, 1 << 20, 16 << 20];

fn tier(len: u64) -> usize {
    TIERS.iter().position(|&most| len <= most).unwrap_or(TIERS.len())
}

struct Entry {
    end: u64,
    unordered: bool,
    shadow: Option<Arc<Shadow>>,
}

struct Buffers {
    map: BTreeMap<(u64, usize), Entry>,
    sizes: BTreeMap<u64, usize>,
    tiers: [BTreeMap<(u64, usize), u64>; TIERS.len() + 1],
}

impl Buffers {
    const fn new() -> Self {
        Self {
            map: BTreeMap::new(),
            sizes: BTreeMap::new(),
            tiers: [const { BTreeMap::new() }; TIERS.len() + 1],
        }
    }

    fn decrement_size(&mut self, len: u64) {
        if let Some(count) = self.sizes.get_mut(&len) {
            if *count <= 1 {
                self.sizes.remove(&len);
            } else {
                *count -= 1;
            }
        }
    }

    /// Finds the innermost buffer holding `[address, end)` tier by tier.
    fn find(&self, address: u64, end: u64) -> Option<(u64, usize)> {
        let mut best: Option<(u64, usize)> = None;
        for (i, tier) in self.tiers.iter().enumerate() {
            if tier.is_empty() {
                continue;
            }
            let low = if i == 0 { 0 } else { TIERS[i - 1] + 1 };
            let high = TIERS.get(i).copied().unwrap_or(u64::MAX);
            let Some(most) = self.sizes.range(low..=high).next_back().map(|(&len, _)| len) else {
                continue;
            };
            let lowest = end.saturating_sub(most);
            if lowest > address {
                continue;
            }
            let found = tier
                .range((lowest, 0)..=(address, usize::MAX))
                .rev()
                .find(|(_, e)| **e >= end)
                .map(|(k, _)| *k);
            best = best.max(found);
        }
        best
    }

    #[cfg(test)]
    fn max_size(&self) -> u64 {
        self.sizes.keys().next_back().copied().unwrap_or(0)
    }

    fn insert(&mut self, resource: usize, start: u64, len: u64, unordered: bool) {
        for tier_map in &mut self.tiers {
            tier_map.remove(&(start, resource));
        }
        self.tiers[tier(len)].insert((start, resource), start + len);
        if let Some(prev) = self.map.insert(
            (start, resource),
            Entry {
                end: start + len,
                unordered,
                shadow: None,
            },
        ) {
            self.decrement_size(prev.end - start);
        }
        *self.sizes.entry(len).or_insert(0) += 1;
    }

    fn remove(&mut self, resource: usize, start: u64) -> Option<Entry> {
        let removed = self.map.remove(&(start, resource))?;
        let len = removed.end - start;
        self.tiers[tier(len)].remove(&(start, resource));
        self.decrement_size(len);
        Some(removed)
    }
}

#[cfg(test)]
fn find_buffer(
    map: &BTreeMap<(u64, usize), Entry>,
    max_size: u64,
    address: u64,
    end: u64,
) -> Option<(u64, usize)> {
    let lowest = end.saturating_sub(max_size);
    if lowest > address {
        return None;
    }
    map.range((lowest, 0)..=(address, usize::MAX))
        .rev()
        .find(|(_, e)| e.end >= end)
        .map(|(k, _)| *k)
}

/// Title buffers by (start address, resource), with their copy once made.
///
/// Read by every view a draw names, on all recording threads at once, and
/// written when a buffer comes, goes or gets its copy: readers share it
/// (with `VICTORY_SHADOW_SHARDED`, on unless `0`, each under a lock of its
/// thread's own, `crate::listcpu::ReadMostly`).
static BUFFERS: crate::listcpu::ReadMostly<Buffers> =
    crate::listcpu::ReadMostly::new(Buffers::new(), crate::listcpu::shadow_sharded, 1);

fn buffers() -> crate::listcpu::WriteGuard<'static, Buffers> {
    let map = BUFFERS.write();
    // What threads remember of it ([`FOUND`]) is of before.
    BUFFERS_CHANGED.fetch_add(1, Ordering::SeqCst);
    map
}

/// How often [`BUFFERS`] was taken to be changed.
static BUFFERS_CHANGED: AtomicU64 = AtomicU64::new(1);

/// Answers a thread remembers.
const FOUND_MOST: usize = 1024;

/// An ask (address, bytes), the count of changes it was answered at, and the
/// answer.
type Found = (u64, u64, u64, std::sync::Weak<Shadow>);

thread_local! {
    /// The last answers of [`lookup`] out of [`BUFFERS`], by a hash of the
    /// ask: the same buffers are asked about draw after draw, from five
    /// threads, each time through the map's lock and a dozen of its nodes
    /// (7 % of the recording threads' time, profile waits-1).
    static FOUND: std::cell::RefCell<Vec<Found>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Whether [`FOUND`] is kept (`VICTORY_QUICK_FIND=0`: not).
fn quick_find() -> bool {
    crate::toggled!("VICTORY_QUICK_FIND")
}

fn found_at(address: u64, len: u64) -> usize {
    let h = (address ^ len.rotate_left(32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (h >> 54) as usize % FOUND_MOST
}

/// What this thread remembers of an ask, if nothing changed since.
fn found(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let changed = BUFFERS_CHANGED.load(Ordering::SeqCst);
    let shadow = FOUND.with(|f| {
        let f = f.borrow();
        let (a, n, at, shadow) = f.get(found_at(address, len))?;
        ((*a, *n, *at) == (address, len, changed)).then(|| shadow.upgrade()).flatten()
    })?;
    // Whoever takes the map to let a copy go that nobody holds finds it held
    // now, or had counted before: then it is not handed out.
    std::sync::atomic::fence(Ordering::SeqCst);
    (BUFFERS_CHANGED.load(Ordering::SeqCst) == changed).then_some(shadow)
}

/// Remembers an answer given while `changed` was the count.
fn remember(address: u64, len: u64, changed: u64, shadow: &Arc<Shadow>) {
    FOUND.with(|f| {
        let mut f = f.borrow_mut();
        if f.is_empty() {
            f.resize_with(FOUND_MOST, || (0, 0, 0, std::sync::Weak::new()));
        }
        f[found_at(address, len)] = (address, len, changed, Arc::downgrade(shadow));
    });
}

fn buffers_read() -> crate::listcpu::ReadGuard<'static, Buffers> {
    BUFFERS.read()
}

/// A title buffer exists at `start` (`len` bytes).
pub(crate) fn register(resource: usize, start: u64, len: u64) {
    register_with_flags(resource, start, len, true);
}

/// A title buffer exists at `start` (`len` bytes), recording whether shaders may
/// write to it (`D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS`).
pub(crate) fn register_with_flags(resource: usize, start: u64, len: u64, unordered: bool) {
    buffers().insert(resource, start, len, unordered);
}

/// The title released it; lists that still hold its copy keep it alive.
pub(crate) fn unregister(resource: usize, start: u64) {
    let shadow = buffers().remove(resource, start).and_then(|e| e.shadow);
    if let Some(shadow) = shadow {
        shadow.mark_retired();
        crate::host::retire(shadow);
    }
}

/// The title buffer holding `address`, as (start, length), without making
/// its copy (diagnostics: which buffer a dropped program's root view names).
#[cfg(feature = "diagnostics")]
pub(crate) fn extent(address: u64) -> Option<(u64, u64)> {
    let end = address.checked_add(1)?;
    let state = buffers_read();
    let key = state.find(address, end)?;
    let entry = state.map.get(&key)?;
    Some((key.0, entry.end - key.0))
}

/// Title memory `[at, at + len)` is about to show something else or be
/// given up: what is in place there (`crate::inplace`) is taken out of the
/// tables, so that the next ask makes a copy or opens the memory anew, and
/// goes when no list and no slot holds it any more. Returns how many.
pub(crate) fn in_place_let_go(at: u64, len: u64) -> u64 {
    let end = at.saturating_add(len);
    let mut gone: Vec<Arc<Shadow>> = Vec::new();
    {
        let _making = MAKING.lock().unwrap_or_else(|e| e.into_inner());
        let mut map = LOOSE.write();
        let keys: Vec<(u64, u64)> = map
            .range((at.saturating_sub(WINDOW), 0)..(end, 0))
            .filter(|(key, shadow)| shadow.place.is_some() && key.0 + key.1 > at)
            .map(|(key, _)| *key)
            .collect();
        gone.extend(keys.into_iter().filter_map(|key| map.remove(&key)));
    }
    {
        // As `lookup` finds a buffer: among the 256 that start below.
        let mut state = buffers();
        for (_, entry) in state.map.range_mut(..(end, 0)).rev().take(256) {
            if entry.end > at && entry.shadow.as_ref().is_some_and(|s| s.place.is_some()) {
                gone.extend(entry.shadow.take());
            }
        }
    }
    let n = gone.len() as u64;
    for shadow in gone {
        shadow.mark_retired();
        crate::host::retire(shadow);
    }
    n
}

/// For the in-place census (`crate::inplace`): the title buffers (start,
/// bytes, false) and the windows outside buffers that have a copy (start,
/// bytes, true).
pub(crate) fn spans() -> Vec<(u64, u64, bool)> {
    let mut spans: Vec<(u64, u64, bool)> = buffers_read().map.iter().map(|(key, entry)| (key.0, entry.end - key.0, false)).collect();
    let loose = LOOSE.read();
    spans.extend(loose.keys().map(|&(start, len)| (start, len, true)));
    spans
}

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use. A `len` of 0 or 1 is an ask without a length
/// (a root view: the caller reads on to the copy's end).
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    lookup(address, len, false, false)
}

#[cfg(test)]
thread_local! {
    static TEST_STREAM_BOUND: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_WINDOW: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_STREAM_BOUND=0` disables (default on): bounds root SRV stream
/// lookups at the next live texture in `crate::texture::next_texture_after`
/// instead of spanning full cell/tail windows into adjacent textures
/// (ported from `SandBar-developer/VIctory-SandBar` `e414204`, GPL-3.0).
/// Only takes effect with a sub-cell grid (`VICTORY_WINDOW_KB` < 4096).
fn stream_bound() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_STREAM_BOUND.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_STREAM_BOUND").is_none_or(|v| v != "0"))
}

/// [`find`] for a root shader resource view at `address`, which carries no
/// length: always checks registered title buffers (`BUFFERS`) with `len = 1`
/// first, and only applies [`stream_len`] on the `loose` fallback when
/// [`stream_bound`] and a sub-cell grid (`window() < WINDOW`) are active.
pub(crate) fn find_stream(address: u64) -> Option<Arc<Shadow>> {
    lookup(address, 1, false, true)
}

/// Bounded length for a stream lookup at `address`: reaches up to the next
/// live texture `next(address, limit)` in `(address, cell_end + reach)` (at
/// least 64 KiB, clamped not to pass `limit`), or `None` if no texture starts
/// in that range.
fn stream_len(
    address: u64,
    reach: u64,
    next: impl Fn(u64, u64) -> Option<u64>,
) -> Option<u64> {
    let limit = (address & !(WINDOW - 1)).checked_add(WINDOW + reach)?;
    let next = next(address, limit)?;
    Some(
        next.saturating_sub(address)
            .max(64 << 10)
            .min(limit - address),
    )
}

/// As [`find`], for an ask that is done with the copy when its list has
/// run (a draw's vertex and index buffers, indirect arguments): outside
/// buffer objects it takes a window that is there already and holds the
/// range ([`holder`]), and makes one of its own only if none does.
///
/// [`find`] names a window by the ask alone, which a descriptor slot needs
/// (the slot shows the window its view found when it was made, and the
/// pass that brings it up to date must find the same one). A draw needs no
/// such thing: it binds the copy it found and brings that copy up to date.
/// Named by the ask alone, every draw's range was a window of its own
/// wherever the windows are cut finer than 4 MiB: draws that bind
/// different ranges of the same memory then each copied their range, and
/// windows nothing asked for again for ten seconds were let go and made
/// (and copied) anew. Run 71, on a 256 KiB grid: 350 MB copied per frame
/// against 120 MB, 7,087 write-watch askings against 2,600, and 5,263
/// windows (4.5 GB) let go in two minutes against 393 in a whole run.
pub(crate) fn find_any(address: u64, len: u64) -> Option<Arc<Shadow>> {
    // With whole windows (the default) there is one window to a cell and
    // nothing to choose: exactly `find`.
    if !fine() {
        return find(address, len);
    }
    lookup(address, len, true, false)
}

/// The copy [`find`] gives for a range inside a title buffer, if it was made.
pub(crate) fn peek(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len.max(1))?;
    let state = buffers_read();
    let key = state.find(address, end)?;
    state.map.get(&key)?.shadow.clone()
}

/// Ensures any existing copy holding `address` is not muted by `Quiet`.
pub(crate) fn wake_quiet(address: u64) {
    if let Some(shadow) = peek(address, 1) {
        shadow.quiet.wake();
    }
}

fn loose_for(address: u64, len: u64, end: u64, any: bool, stream: bool) -> Option<Arc<Shadow>> {
    let (end, unbounded) = if stream
        && stream_bound()
        && window() < WINDOW
        && let Some(slen) = stream_len(address, 0, |a, limit| {
            crate::texture::next_texture_after(a as usize, limit as usize).map(|n| n as u64)
        })
    {
        (address.checked_add(slen)?, slen <= 1)
    } else {
        (end, len <= 1)
    };
    loose(address, end, unbounded, any)
}

fn lookup(address: u64, len: u64, any: bool, stream: bool) -> Option<Arc<Shadow>> {
    let quick = quick_find();
    if quick && let Some(shadow) = found(address, len) {
        return Some(shadow);
    }
    let end = address.checked_add(len.max(1))?;
    {
        let state = buffers_read();
        match state.find(address, end).and_then(|k| state.map.get(&k)) {
            // The copy is made already (nearly always).
            Some(Entry { shadow: Some(shadow), .. }) => {
                if quick {
                    // (Nobody changes the map while this lock is held.)
                    remember(address, len, BUFFERS_CHANGED.load(Ordering::SeqCst), shadow);
                }
                return Some(shadow.clone());
            }
            Some(_) => {}
            None => {
                drop(state);
                return loose_for(address, len, end, any, stream);
            }
        }
    }
    let mut state = buffers();
    let Some(key) = state.find(address, end) else {
        drop(state);
        return loose_for(address, len, end, any, stream);
    };
    let entry = state.map.get_mut(&key)?;
    if entry.shadow.is_none() {
        let len = entry.end - key.0;
        let unordered = entry.unordered;
        // Rounded up so that views ending in the buffer's last 256 bytes fit.
        // Shaders write some buffers (unordered access), so not upload memory.
        let size = len.next_multiple_of(1 << 16);
        // In place, if asked for and the memory can be opened
        // (`crate::inplace::place_for`): the buffer is the title's own
        // memory. Not the big ones `cards` puts in the card's memory: those
        // are read too often to stay in the PC's.
        let big = cards() && (size >= card_limits().0 || card_all());
        // Renderer port 1 (`crate::port`, `VICTORY_PORT_CONSTANTS=1`): the
        // title's 32-bit graphics heap in place, big or not.
        if let Some(placed) = crate::port::place_for(key.0, len, false) {
            entry.shadow = Some(Arc::new(Shadow::placed(placed, key.0, len, false)));
            return entry.shadow.clone();
        }
        if !big && let Some(placed) = crate::inplace::place_for(key.0, len, false) {
            entry.shadow = Some(Arc::new(Shadow::placed(placed, key.0, len, false)));
            return entry.shadow.clone();
        }
        // Write-combined memory on ReBAR (`D3D12_HEAP_TYPE_GPU_UPLOAD`, `VICTORY_WC_BAR=0` disables):
        // one buffer in card memory mapped by the CPU, no CPU staging side and no sends.
        if wc_bar(len, unordered)
            && is_write_combined(key.0, len)
            && let Some((buffer, data)) = wc_mapped_for(size, unordered)
        {
            crate::host::name(&buffer, || {
                format!("title buffer {:#x}+{len:#x} mapped on the card", key.0)
            });
            tracing::info!(
                start = format_args!("{:#x}", key.0),
                len,
                "a write-combined buffer's host copy is in card memory the CPU maps"
            );
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            let mut shadow = Shadow::new(buffer, data, gpu, key.0, len);
            shadow.mapped = true;
            *shadow.wc.get_mut() = 2;
            entry.shadow = Some(Arc::new(shadow));
            return entry.shadow.clone();
        }
        // A big one, with `cards`: shaders get a buffer in the card's own
        // memory, and the CPU-side staging buffer skips per-buffer `mapped()`.
        let on_card = card_for(size);
        let host = host()?;
        let (buffer, data, card) = match on_card {
            Some(on_card) => {
                let Some((staging, data)) = allocate_card_cpu(host, size, || {
                    format!("title buffer {:#x}+{len:#x}, the CPU's side", key.0)
                }) else {
                    CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
                    return None;
                };
                crate::host::name(&on_card, || format!("title buffer {:#x}+{len:#x} on the card", key.0));
                tracing::info!(
                    start = format_args!("{:#x}", key.0),
                    len,
                    "a buffer's host copy is in the card's memory"
                );
                let card = Card::new(staging, size, true, false, 0);
                (on_card, data, Some(card))
            }
            None => {
                let (buffer, data) = host.shared_buffer(size)?;
                crate::host::name(&buffer, || format!("title buffer {:#x}+{len:#x}", key.0));
                (buffer, data, None)
            }
        };
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        if len >= 16 << 20 {
            tracing::info!(
                start = format_args!("{:#x}", key.0),
                len,
                "large buffer copied to the host"
            );
        } else {
            tracing::debug!(
                start = format_args!("{:#x}", key.0),
                len,
                "buffer copied to the host"
            );
        }
        let mut shadow = Shadow::new(buffer, data, gpu, key.0, len);
        shadow.card = card;
        let shadow = Arc::new(shadow);
        if shadow.card.is_some() {
            carded(&shadow);
        }
        entry.shadow = Some(shadow);
    }
    entry.shadow.clone()
}

/// Titles also use memory outside any buffer object as GPU memory (
/// the title's interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches.
/// A window nothing names any more is let go ([`let_go_idle`]).
/// shortcut: a window is 4 MiB however little of it is read (the memory
/// line says how much was ever asked for, and how much was ever copied);
/// [`window`] cuts the windows of asks that give a length on a finer grid.
const WINDOW: u64 = 4 << 20;

/// The grid the windows of asks with a length are cut on, in bytes: 4 MiB
/// unless `VICTORY_WINDOW_KB` names a smaller power of two (64 at least).
/// A window is the PC's memory, all of it, however little of it is read:
/// 803 windows held 3.3 GB in run 60's gameplay, and all that was ever
/// asked for in them lay within 1.6 GB. On a grid of 1 MiB or 256 KiB a
/// window ends nearer to what is read. An ask without a length keeps the
/// 4 MiB grid whatever is set: a root view reads from its address to its
/// window's end, and mesh streams bound that way reach megabytes.
/// shortcut: the default stays 4 MiB until a run with the memory line's
/// window counts has shown what the finer grids give; the same memory
/// asked for with different ranges then lies in more than one window.
fn window() -> u64 {
    #[cfg(test)]
    if let Some(w) = TEST_WINDOW.get() {
        return w;
    }
    static GRID: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *GRID.get_or_init(|| {
        let kb = std::env::var("VICTORY_WINDOW_KB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        grid(kb)
    })
}

/// The window grid in bytes for a setting in KiB: a power of two from
/// 64 KiB to 4 MiB, 4 MiB for anything else.
fn grid(kb: Option<u64>) -> u64 {
    match kb {
        Some(kb) if kb.is_power_of_two() && (64..=4096).contains(&kb) => kb << 10,
        _ => WINDOW,
    }
}

/// The window (start, bytes) of title memory for an ask of `[address,
/// end)` on a grid of `grid` bytes.
fn window_of(address: u64, end: u64, grid: u64) -> (u64, u64) {
    let start = address & !(grid - 1);
    (start, end.next_multiple_of(grid) - start)
}

/// Whether the window of an ask without a length begins at the ask instead
/// of at the 4 MiB line below it. Such an ask (a root view) reads from its
/// address to the end of its 4 MiB cell; what lies below the lowest
/// address ever asked for in the cell is memory the host zeroed and nothing
/// reads (513 of run 65's 782 windows were asked for that way, 2,052 MB;
/// of all windows' 3,236 MB, 1,988 MB were ever copied). With this on, the
/// window is the cell's tail from the ask's step on ([`TAIL_STEP`]); an ask
/// lower in the cell later makes a longer tail, which every ask from then
/// on takes, and the shorter one goes when nothing holds it any more.
/// shortcut: off unless `VICTORY_WINDOW_TAILS=1`. A longer tail is another
/// host buffer than the shorter one: what was bound to the shorter stays
/// right only because every list brings up to date the copy it bound
/// (`draw.rs` keeps a root view's copy with its slot). It pays only
/// together with `VICTORY_WINDOW_KB` below 4096: on the 4 MiB grid an ask
/// with a length in the same cell makes the whole cell's window, and the
/// tail is that.
fn tails() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOW_TAILS").is_some_and(|v| v == "1"))
}

/// Tails begin on multiples of this. A longer tail is a new host buffer,
/// filled from title memory from its first byte to its last: begun on the
/// 64 KiB page of each ask, a cell whose asks came from the top down made
/// up to 63 of them, one after the other (part of run 71's copies). On
/// this step it is 15 at most, and a tail holds up to 192 KiB it did not
/// need.
const TAIL_STEP: u64 = 256 << 10;

/// The window (start, bytes) a tail ask at `address` makes: from the ask's
/// step ([`TAIL_STEP`]) to the end of its 4 MiB cell.
fn tail_of(address: u64, end: u64) -> (u64, u64) {
    let (cell, len) = window_of(address, end, WINDOW);
    let start = address & !(TAIL_STEP - 1);
    (start, cell + len - start)
}

/// Of `windows` (start, bytes), the one an ask of `[address, end)` that
/// may take any window takes ([`find_any`]): the longest that holds the
/// whole range.
fn holder(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    windows
        .filter(|&(start, bytes)| start <= address && start + bytes >= end)
        .max_by_key(|&(start, bytes)| (bytes, std::cmp::Reverse(start)))
}

/// Whether windows may be smaller than their 4 MiB cell (a finer grid, or
/// tails): only then is there more than one window to choose from.
fn fine() -> bool {
    tails() || window() < WINDOW
}

/// For the memory line: the bytes of title memory the windows alive lie
/// over (each byte once), beside the windows' own bytes in
/// [`memory`]: the difference is memory that is in more than one window,
/// which is copied once for each.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_cover() -> u64 {
    let loose = LOOSE.read();
    cover(loose.keys().copied())
}

/// The bytes `windows` (start, bytes; in order of start) lie over, each
/// byte once.
#[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
fn cover(windows: impl Iterator<Item = (u64, u64)>) -> u64 {
    let (mut covered, mut reached) = (0, 0);
    for (start, bytes) in windows {
        let end = start + bytes;
        if end > reached {
            covered += end - start.max(reached);
            reached = end;
        }
    }
    covered
}

/// Of `windows` (start, bytes; in order), the longest tail a tail ask at
/// `address` can take: the first that begins in the ask's cell at or below
/// the ask's page and ends where the cell ends.
fn longest_tail(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    let (cell, len) = window_of(address, end, WINDOW);
    let step = address & !(TAIL_STEP - 1);
    windows
        .filter(|&(start, bytes)| start >= cell && start <= step && start + bytes == cell + len)
        .min()
}

/// Whether `[address, address + len)` lies in one title buffer.
pub(crate) fn in_buffer(address: u64, len: u64) -> Option<(u64, u64)> {
    let end = address.checked_add(len)?;
    let state = buffers_read();
    let key = state.find(address, end)?;
    let entry = state.map.get(&key)?;
    Some((key.0, entry.end - key.0))
}

/// Whether a title buffer of at most `most` bytes lies in `[address, address
/// + len)`, all of it or in part.
pub(crate) fn small_buffer_in(address: u64, len: u64, most: u64) -> bool {
    let state = buffers_read();
    state
        .map
        .range((address.saturating_sub(most), 0)..(address + len, 0))
        .any(|(key, entry)| entry.end > address && entry.end - key.0 <= most)
}

/// A copy of the memory `[start, start + len)` (an arena of
/// [`crate::memory`]'s, its directory, title memory around a small buffer)
/// for the programs that find memory by address, on the card: the structures
/// rays are traced through, read with every step of every ray.
///
/// What shaders write there by address is not brought back, so the copy is
/// the only place that has it. The CPU's side holds the bytes as they were
/// last taken, and only dwords that changed since go up.
/// Optional `VICTORY_MEMORY_CARD_MB` cap on by-address RT/BVH VRAM copies.
pub(crate) fn memory_card_cap_mb() -> Option<u64> {
    static OVERRIDE: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        std::env::var("VICTORY_MEMORY_CARD_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
    })
}

/// Byte cap and safe VRAM ceiling percentage (`85%`/`90%`/`97%`) for
/// by-address card buffers. Preserves the GPU VRAM tier headroom even when
/// `VICTORY_MEMORY_CARD_MB` overrides the cap so sparse texture pools do not
/// thrash into shared system memory on 8-12 GiB cards.
fn memory_card_budget(vram_budget: Option<u64>, override_mb: Option<u64>) -> (u64, u64) {
    const GIB: u64 = 1 << 30;
    let pct = match vram_budget {
        Some(budget) if budget <= 9 * GIB => 85,
        Some(budget) if budget <= 12 * GIB => 90,
        _ => 97,
    };
    if let Some(mb) = override_mb {
        return (mb << 20, pct);
    }
    let most = match vram_budget {
        Some(budget) if budget <= 9 * GIB => (budget / 4).min(2048 << 20),
        Some(budget) if budget <= 12 * GIB => 2048 << 20,
        _ => 4096 << 20,
    };
    (most, pct)
}

/// Reserves `len` bytes against `VICTORY_MEMORY_CARD_MB` and the VRAM-tier
/// `by_address_room` budget, returning `true` if VRAM backing is permitted.
fn by_address_budget(host: &crate::host::Host, len: u64) -> bool {
    let video_memory = host.video_memory();
    let (most, pct) = memory_card_budget(video_memory.map(|[budget, ..]| budget), memory_card_cap_mb());
    let room = video_memory.is_none_or(|[budget, used, ..]| crate::resource::by_address_room(budget, used, len, pct));
    if !room {
        return false;
    }
    let prev = BY_ADDRESS_USED.fetch_add(len, Ordering::Relaxed);
    if prev.saturating_add(len) <= most {
        true
    } else {
        BY_ADDRESS_USED.fetch_sub(len, Ordering::Relaxed);
        false
    }
}

pub(crate) fn by_address(start: u64, len: u64) -> Option<Arc<Shadow>> {
    let host = host()?;
    if !cards() || !host.card_ready() {
        return None;
    }
    // At most so much on the card's own memory (scaled by VRAM unless
    // `VICTORY_MEMORY_CARD_MB` says otherwise), and while it has room; past
    // that the side shaders see is in the PC's memory.
    let (staging, data) = allocate_card_cpu(host, len, || {
        format!("title memory {start:#x}+{len:#x} by address, the CPU's side")
    })?;
    let reserved = by_address_budget(host, len);
    let on_card = if reserved {
        let buf = host.uav_buffer(len);
        if buf.is_none() {
            BY_ADDRESS_USED.fetch_sub(len, Ordering::Relaxed);
        }
        buf
    } else {
        None
    };
    let has_vram = on_card.is_some();
    let buffer = match on_card {
        Some(buffer) => buffer,
        None => host.shared_buffer(len)?.0,
    };
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x} by address"));
    // Count only actual VRAM-backed allocations in `WINDOW_CARD_BYTES` so RAM
    // fallbacks never poison VRAM window budgeting.
    if has_vram {
        WINDOW_CARD_BYTES.fetch_add(len, Ordering::Relaxed);
    }
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.changes_only.store(true, Ordering::Relaxed);
    shadow.card = Some(Card::new(staging, len, has_vram, has_vram, 0));
    let shadow = Arc::new(shadow);
    carded(&shadow);
    Some(shadow)
}

/// [`by_address`] backed by a tile-mapped slice `[offset, offset + len)` of a
/// shared reserved BVH arena buffer on the card: all arenas mapped into the
/// same reserved resource share a single descriptor heap slot so wave lanes
/// never diverge into multi-iteration non-uniform descriptor waterfalls.
pub(crate) fn by_address_in(
    start: u64,
    len: u64,
    reserved: ID3D12Resource,
    offset: u64,
) -> Option<(Arc<Shadow>, windows::Win32::Graphics::Direct3D12::ID3D12Heap)> {
    let host = host()?;
    if !cards() || !host.card_ready() {
        return None;
    }
    if !by_address_budget(host, len) {
        return None;
    }
    let Some((staging, data)) = allocate_card_cpu(host, len, || {
        format!("title memory {start:#x}+{len:#x} in arena pool, the CPU's side")
    }) else {
        BY_ADDRESS_USED.fetch_sub(len, Ordering::Relaxed);
        return None;
    };
    let Some(heap) = host.map_buffer_tiles(&reserved, offset, len) else {
        BY_ADDRESS_USED.fetch_sub(len, Ordering::Relaxed);
        return None;
    };
    WINDOW_CARD_BYTES.fetch_add(len, Ordering::Relaxed);
    // SAFETY: live reserved buffer, in-bounds offset.
    let gpu = unsafe { reserved.GetGPUVirtualAddress() } + offset;
    let mut shadow = Shadow::new(reserved, data, gpu, start, len);
    shadow.window = true;
    shadow.changes_only.store(true, Ordering::Relaxed);
    shadow.card = Some(Card::new(staging, len, true, true, offset));
    let shadow = Arc::new(shadow);
    carded(&shadow);
    Some((shadow, heap))
}

/// Copies of title memory outside buffers, by (start, length) (read as
/// [`BUFFERS`] is).
static LOOSE: crate::listcpu::ReadMostly<BTreeMap<(u64, u64), Arc<Shadow>>> =
    crate::listcpu::ReadMostly::new(BTreeMap::new(), crate::listcpu::shadow_sharded, 2);

/// Serializes creation (and `in_place_let_go` invalidation) of loose windows so
/// host allocations happen outside [`LOOSE`]'s write lock without duplicate work.
/// Adapted from `SandBar-developer/VIctory-SandBar@d0132b2` (GPL-3.0).
static MAKING: Mutex<()> = Mutex::new(());

fn loose(address: u64, end: u64, unsized_ask: bool, any: bool) -> Option<Arc<Shadow>> {
    let (cell, _) = window_of(address, end, WINDOW);
    let named = window_of(address, end, if unsized_ask { WINDOW } else { window() });
    let use_tails = unsized_ask && tails();
    let use_holder = any && fine() && !unsized_ask;
    let pick = |map: &BTreeMap<(u64, u64), Arc<Shadow>>| {
        if use_tails {
            let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
            longest_tail(there, address, end).unwrap_or_else(|| tail_of(address, end))
        } else if use_holder {
            // The windows that begin in the ask's cell at or below the ask (one
            // that begins in a cell below and reaches this far is passed over:
            // the ask then makes its own).
            let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
            holder(there, address, end).unwrap_or(named)
        } else {
            named
        }
    };
    // Under the lock, with the handing out: see `let_go_idle`.
    let note = |shadow: &Shadow| {
        // (Read first: the lines are shared by all recording threads.)
        let now = crate::host::moment();
        if shadow.used.load(Ordering::Relaxed) != now {
            shadow.used.store(now, Ordering::Relaxed);
        }
        if shadow.asked[0].load(Ordering::Relaxed) > address {
            shadow.asked[0].fetch_min(address, Ordering::Relaxed);
        }
        if shadow.asked[1].load(Ordering::Relaxed) < end {
            shadow.asked[1].fetch_max(end, Ordering::Relaxed);
        }
        if unsized_ask {
            shadow.unsized_asks.fetch_add(1, Ordering::Relaxed);
        }
    };
    loose_in(&LOOSE, &MAKING, pick, note, made_window)
}

fn loose_in<F>(
    map_lock: &'static crate::listcpu::ReadMostly<BTreeMap<(u64, u64), Arc<Shadow>>>,
    making: &Mutex<()>,
    pick: impl Fn(&BTreeMap<(u64, u64), Arc<Shadow>>) -> (u64, u64),
    note: impl Fn(&Shadow),
    make: F,
) -> Option<Arc<Shadow>>
where
    F: FnOnce(u64, u64) -> Option<Arc<Shadow>>,
{
    // The window is there already (nearly always): readers share the lock.
    {
        let map = map_lock.read();
        let key = pick(&map);
        if let Some(shadow) = map.get(&key) {
            note(shadow);
            return Some(shadow.clone());
        }
    }
    let _making = making.lock().unwrap_or_else(|e| e.into_inner());
    let (start, len) = {
        let map = map_lock.read();
        let key = pick(&map);
        if let Some(shadow) = map.get(&key) {
            note(shadow);
            return Some(shadow.clone());
        }
        key
    };
    let shadow = make(start, len)?;
    note(&shadow);
    map_lock.write().insert((start, len), shadow.clone());
    Some(shadow)
}

/// Allocates or opens the backing host storage for a loose window `[start, start + len)`
/// outside [`LOOSE`]'s write lock.
fn made_window(start: u64, len: u64) -> Option<Arc<Shadow>> {
    // In place, if asked for and the window's memory can be opened: the
    // window is the title's own memory, with nothing to copy.
    if let Some(placed) = crate::port::place_for(start, len, true).or_else(|| crate::inplace::place_for(start, len, true)) {
        return Some(Arc::new(Shadow::placed(placed, start, len, true)));
    }
    // One buffer in the card's memory, filled by the CPU through the bus.
    if let Some((buffer, data)) = window_mapped_for(len) {
        crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x} mapped on the card"));
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new(buffer, data, gpu, start, len);
        shadow.window = true;
        shadow.mapped = true;
        return Some(Arc::new(shadow));
    }
    // With room for windows on the card (`window_card_most`): shaders get a
    // buffer there, and the CPU-side staging buffer skips per-buffer `mapped()`.
    let on_card = window_card_for(len);
    let host = host()?;
    let (buffer, data, card) = match on_card {
        Some(on_card) => {
            let Some((staging, data)) = allocate_card_cpu(host, len, || {
                format!("title memory {start:#x}+{len:#x}, the CPU's side")
            }) else {
                WINDOW_CARD_BYTES.fetch_sub(len, Ordering::Relaxed);
                return None;
            };
            crate::host::name(&on_card, || format!("title memory {start:#x}+{len:#x} on the card"));
            let card = Card::new(staging, len, true, false, 0);
            (on_card, data, Some(card))
        }
        None => {
            let (buffer, data) = host.shared_buffer(len)?;
            crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x}"));
            (buffer, data, None)
        }
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    tracing::debug!(
        start = format_args!("{start:#x}"),
        len,
        "loose memory copied to the host"
    );
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.card = card;
    let shadow = Arc::new(shadow);
    if shadow.card.is_some() {
        carded(&shadow);
    }
    Some(shadow)
}

/// Copies of single buffer views' own bytes ([`exact`]), by (start,
/// bytes), each with the asking that last took it; and the askings so far.
#[allow(clippy::type_complexity)]
static EXACT: Mutex<(u64, BTreeMap<(u64, u64), (Arc<Shadow>, u64)>)> = Mutex::new((0, BTreeMap::new()));

/// Since the last frame line: askings for such copies, and copies made.
static EXACT_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A copy of the title memory `[address, address + len)` that starts at
/// `address` itself: for a buffer view whose bytes do not start on an
/// element of the copy its buffer has (`descriptor/host.rs` `view_home`).
/// A host view counts its first element from its buffer's start; a console
/// view starts at any address, and the title places views at ring
/// positions inside its big GPU heap. Such a view was refused and its slot
/// read zeros ("buffer view not on an element of its host copy", in every
/// run; upstream VIctory 86a5ed6 found its meshlet culling constants and
/// colour-bake parameter blocks among them and gives each a copy of its
/// own bytes, as here).
///
/// The copy is brought up to date and written back like any other (a list
/// refreshes the copy its view's slot shows, `buffer_copy`). Kept by
/// (start, bytes) for as long as a list or a slot holds it; of the others,
/// those not asked for lately go once there are many (ring positions
/// change every frame).
pub(crate) fn exact(address: u64, len: u64) -> Option<Arc<Shadow>> {
    /// Copies kept before the idle ones are looked for, and the askings an
    /// idle one stays for.
    const MANY: usize = 256;
    const LATELY: u64 = 512;
    /// The largest, and no view the title made on purpose: off its dwords.
    const MOST: u64 = 64 << 20;
    if len == 0 || len > MOST || !address.is_multiple_of(4) {
        return None;
    }
    EXACT_STATS[0].fetch_add(1, Ordering::Relaxed);
    let mut guard = EXACT.lock().unwrap_or_else(|e| e.into_inner());
    let (tick, map) = &mut *guard;
    *tick += 1;
    let now = *tick;
    if let Some((shadow, used)) = map.get_mut(&(address, len)) {
        *used = now;
        shadow.used.store(crate::host::moment(), Ordering::Relaxed);
        return Some(shadow.clone());
    }
    if map.len() >= MANY {
        // Held by the map alone (no list), its buffer by the copy alone (no
        // slot shows it), and not asked for lately.
        map.retain(|_, (shadow, used)| {
            Arc::strong_count(shadow) > 1 || crate::host::references(&shadow.buffer) > 1 || *used + LATELY > now
        });
    }
    let (buffer, data) = host()?.shared_buffer(len.next_multiple_of(256))?;
    crate::host::name(&buffer, || format!("title view {address:#x}+{len:#x}"));
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let shadow = Arc::new(Shadow::new(buffer, data, gpu, address, len));
    map.insert((address, len), (shadow.clone(), now));
    EXACT_STATS[1].fetch_add(1, Ordering::Relaxed);
    OWN_MADE.fetch_add(1, Ordering::Relaxed);
    Some(shadow)
}

/// Copies of single views' bytes made since the start.
pub(crate) static OWN_MADE: AtomicU64 = AtomicU64::new(0);

/// With the frame line: the buffer views that got a copy of their own
/// bytes ([`exact`]), per frame over `frames`, and the copies kept now.
/// Nothing while there are none.
pub(crate) fn exact_line(frames: f64) {
    let [asked, made] = [0, 1].map(|i| EXACT_STATS[i].swap(0, Ordering::Relaxed));
    if asked == 0 {
        return;
    }
    let kept = EXACT.lock().unwrap_or_else(|e| e.into_inner()).1.len();
    tracing::info!(
        "buffer views off their copy's elements (they were refused and read zeros; VICTORY_VIEW_BYTES=0 refuses them again): \
         {:.1} asked for per frame, {:.1} copies of their own bytes made per frame, {kept} kept",
        asked as f64 / frames,
        made as f64 / frames
    );
}

#[cfg(test)]
mod snapshot_copy_tests {
    use super::copy_snapshot;

    #[test]
    fn copy_snapshot_handles_small_large_unaligned_and_tail_ranges() {
        const CANARY: u8 = 0xA5;
        let lengths = [
            0usize,
            1,
            31,
            32,
            1025,
            65535,
            65536,
            65536 + 17,
            65536 + 129,
            65536 + 255,
        ];
        let offsets = [0usize, 1, 7, 15, 31];
        for &len in &lengths {
            let mut src_buf = vec![0u8; len + 64];
            for (idx, b) in src_buf.iter_mut().enumerate() {
                *b = (idx.wrapping_mul(31) ^ (idx >> 5) ^ 0x5A) as u8;
            }
            for &src_off in &offsets {
                for &dst_off in &offsets {
                    for stream in [false, true] {
                        let mut dst_buf = vec![CANARY; len + 64];
                        // SAFETY: `src_off + len` and `dst_off + len` stay inside their distinct buffers.
                        unsafe {
                            copy_snapshot(
                                src_buf.as_ptr().add(src_off),
                                dst_buf.as_mut_ptr().add(dst_off),
                                len,
                                stream,
                            );
                        }
                        assert_eq!(
                            &dst_buf[dst_off..dst_off + len],
                            &src_buf[src_off..src_off + len],
                            "mismatch for len={len} src_off={src_off} dst_off={dst_off} stream={stream}"
                        );
                        assert!(
                            dst_buf[..dst_off].iter().all(|&b| b == CANARY),
                            "leading canary clobbered for len={len} src_off={src_off} dst_off={dst_off} stream={stream}"
                        );
                        assert!(
                            dst_buf[dst_off + len..].iter().all(|&b| b == CANARY),
                            "trailing canary clobbered for len={len} src_off={src_off} dst_off={dst_off} stream={stream}"
                        );
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod write_combined_tests {
    use super::{is_write_combined, title_memory_write_combined, wc_bar_allowed, write_combined_freed};

    #[test]
    fn bar_obeys_write_back_policy_unless_legacy_mode_is_selected() {
        let min = 1 << 20;
        // Kill-switch disables regardless of flags or size.
        assert!(!wc_bar_allowed(Some("0"), Some(min), min, false));
        assert!(!wc_bar_allowed(Some("0"), Some(min), min, true));
        // Default (None) and "1": read-only (!unordered) buffers qualify at any size;
        // unordered buffers qualify only from cutoff up.
        assert!(wc_bar_allowed(None, Some(min), 4, false));
        assert!(wc_bar_allowed(None, None, 4, false));
        assert!(!wc_bar_allowed(None, None, min, true));
        assert!(!wc_bar_allowed(None, Some(min), min - 1, true));
        assert!(wc_bar_allowed(None, Some(min), min, true));
        assert!(!wc_bar_allowed(Some("1"), Some(min), min - 1, true));
        assert!(wc_bar_allowed(Some("1"), Some(min), min, true));
        assert!(wc_bar_allowed(Some("1"), Some(0), 4, true));
        // Legacy "2" allows all sizes and flags.
        assert!(wc_bar_allowed(Some("2"), None, 4, true));
        assert!(wc_bar_allowed(Some("2"), Some(min), 4, false));
    }

    /// A copy counts as write-combined only inside one such region, and not
    /// after the region is let go (part of it or the whole allocation).
    #[test]
    fn write_combined_regions() {
        // Addresses of their own: other tests share the registry.
        let base = 0x7f00_0000_0000usize;
        title_memory_write_combined(base, 0x100_0000);
        assert!(is_write_combined(base as u64, 0x1000));
        assert!(is_write_combined(base as u64 + 0xff_f000, 0x1000));
        assert!(
            !is_write_combined(base as u64 + 0xff_f000, 0x2000),
            "past its end"
        );
        assert!(
            !is_write_combined(base as u64 - 0x1000, 0x2000),
            "before its start"
        );
        write_combined_freed(base + 0x10_0000, 0x1000);
        assert!(
            !is_write_combined(base as u64, 0x1000),
            "part of it decommitted"
        );
        let other = base + 0x1000_0000;
        title_memory_write_combined(other, 0x10_0000);
        write_combined_freed(other, 0);
        assert!(
            !is_write_combined(other as u64, 0x1000),
            "the allocation released"
        );
    }
}

#[cfg(test)]
mod window_tests {
    use super::{
        WINDOW, cover, default_card_limits_mb, grid, holder, longest_tail, resolve_card_limits,
        tail_of, window_of,
    };

    #[test]
    fn card_limits_scale_with_local_vram_budget() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        // Unknown (WARP / query failure): the old baseline. <= 12 GiB: 18% of
        // the budget, 512 to 2048 MiB.
        assert_eq!(default_card_limits_mb(None), (16, 512));
        assert_eq!(default_card_limits_mb(Some(2 * GIB)), (16, 512));
        assert_eq!(default_card_limits_mb(Some(8 * GIB)), (16, 1474));
        assert_eq!(default_card_limits_mb(Some(11229 * MIB)), (16, 2021));
        assert_eq!(default_card_limits_mb(Some(12 * GIB)), (16, 2048));

        // 16 GB tier (> 12 GiB, < 20 GiB), including WDDM budgets around 13.5–15 GiB.
        assert_eq!(default_card_limits_mb(Some(13 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(14 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(15 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(16 * GIB)), (4, 2048));

        // 24–32+ GB tier (>= 20 GiB): 1 MiB min, 25% of budget capped at 8192 MiB.
        assert_eq!(default_card_limits_mb(Some(20 * GIB)), (1, 5120));
        assert_eq!(default_card_limits_mb(Some(24 * GIB)), (1, 6144));
        assert_eq!(default_card_limits_mb(Some(32 * GIB)), (1, 8192));
        assert_eq!(default_card_limits_mb(Some(48 * GIB)), (1, 8192));

        // Explicit env overrides always win, clamp min to >= 1 MiB, and saturate on overflow.
        assert_eq!(resolve_card_limits(Some(32 * GIB), Some(8), Some(4096)), (8 * MIB, 4096 * MIB));
        assert_eq!(resolve_card_limits(Some(12 * GIB), Some(0), Some(1024)), (MIB, 1024 * MIB));
        assert_eq!(resolve_card_limits(None, Some(u64::MAX), Some(u64::MAX)), (u64::MAX, u64::MAX));
        assert_eq!(resolve_card_limits(None, None, None), (16 * MIB, 512 * MIB));
    }

    #[test]
    fn window_room_follows_the_budget() {
        const GIB: u64 = 1 << 30;
        assert_eq!(super::default_window_card_mb(None), 0);
        assert_eq!(super::default_window_card_mb(Some(6 * GIB)), 0);
        assert_eq!(super::default_window_card_mb(Some(8 * GIB)), 737);
        assert_eq!(super::default_window_card_mb(Some(11229 << 20)), 1010);
        assert_eq!(super::default_window_card_mb(Some(24 * GIB)), 1024);
    }

    /// An ask that may take any window takes the longest that holds all of
    /// it, and none that holds only a part.
    #[test]
    fn an_ask_takes_the_longest_window_that_holds_it() {
        let cell = 0xd_1200_0000u64;
        let (ask, end) = (cell + 0x9_0000, cell + 0xb_0000);
        assert_eq!(holder([].into_iter(), ask, end), None);
        let there = [
            (cell, 0x4_0000),            // ends below the ask
            (cell + 0x8_0000, 0x2_0000), // holds its first half only
            (cell + 0x8_0000, 0x4_0000), // holds it
            (cell + 0x4_0000, 0x10_0000), // holds it, longer
            (cell + 0xa_0000, 0x40_0000), // begins above it
        ];
        assert_eq!(holder(there.into_iter(), ask, end), Some((cell + 0x4_0000, 0x10_0000)));
        // Of two as long, the one that begins lower.
        let two = [(cell + 0x8_0000, 0x8_0000), (cell + 0x4_0000, 0x8_0000)];
        assert_eq!(holder(two.into_iter(), ask, end), Some((cell + 0x4_0000, 0x8_0000)));
    }

    /// What windows lie over counts each byte once.
    #[test]
    fn overlapping_windows_cover_their_memory_once() {
        assert_eq!(cover([].into_iter()), 0);
        let apart = [(0x10_0000u64, 0x4_0000u64), (0x20_0000, 0x4_0000)];
        assert_eq!(cover(apart.into_iter()), 0x8_0000);
        // One inside another, one overlapping its end, one touching.
        let over = [
            (0x10_0000u64, 0x10_0000u64),
            (0x14_0000, 0x4_0000),
            (0x1c_0000, 0x8_0000),
            (0x24_0000, 0x4_0000),
        ];
        assert_eq!(cover(over.into_iter()), 0x18_0000);
    }

    /// A tail runs from the ask's page to the end of its 4 MiB cell, and an
    /// ask takes the longest tail there is that holds it.
    #[test]
    fn tails_run_to_the_cells_end_and_the_longest_is_taken() {
        let cell = 0xd_1200_0000u64;
        let ask = cell + 0x12_3456;
        assert_eq!(tail_of(ask, ask + 1), (cell + 0x10_0000, WINDOW - 0x10_0000));
        // The cell's first page: the whole cell, the window there always was.
        assert_eq!(tail_of(cell + 0xffff, cell + 0x1_0000), (cell, WINDOW));
        let end = cell + WINDOW;
        let tail = |from: u64| (cell + from, WINDOW - from);
        // Nothing there, or only tails that begin above the ask.
        assert_eq!(longest_tail([].into_iter(), ask, ask + 1), None);
        assert_eq!(longest_tail([tail(0x20_0000)].into_iter(), ask, ask + 1), None);
        // The longest of those that hold the ask; windows that do not reach
        // the cell's end (cut on a finer grid for asks with a length) and
        // windows of other cells are not tails.
        let there = [
            (cell - WINDOW, WINDOW),
            (cell, 0x4_0000),
            tail(0x8_0000),
            tail(0x10_0000),
            (cell + 0x10_0000, 0x4_0000),
            tail(0x20_0000),
        ];
        assert_eq!(longest_tail(there.into_iter(), ask, ask + 1), Some(tail(0x8_0000)));
        let (start, bytes) = tail(0x8_0000);
        assert!(start <= ask && start + bytes == end);
        // The whole cell's window is the longest tail of all.
        let with_whole = [(cell, WINDOW), tail(0x8_0000)];
        assert_eq!(longest_tail(with_whole.into_iter(), ask, ask + 1), Some((cell, WINDOW)));
    }

    /// The setting takes powers of two from 64 KiB to 4 MiB; anything else
    /// leaves the grid as it was.
    #[test]
    fn the_grid_is_a_power_of_two_or_the_default() {
        assert_eq!(grid(None), WINDOW);
        assert_eq!(grid(Some(4096)), WINDOW);
        assert_eq!(grid(Some(1024)), 1 << 20);
        assert_eq!(grid(Some(256)), 256 << 10);
        assert_eq!(grid(Some(64)), 64 << 10);
        for bad in [0, 32, 100, 1000, 8192] {
            assert_eq!(grid(Some(bad)), WINDOW, "{bad}");
        }
    }

    /// A window holds its ask and is cut on the grid; on the default grid
    /// it is the window there always was.
    #[test]
    fn windows_hold_their_ask_on_the_grid() {
        let (address, end) = (0xd_1234_5678u64, 0xd_1234_5678u64 + 0x9000);
        assert_eq!(window_of(address, end, WINDOW), (0xd_1200_0000, 4 << 20));
        assert_eq!(window_of(address, end, 1 << 20), (0xd_1230_0000, 1 << 20));
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 256 << 10));
        // An ask across a grid line takes both cells.
        let end = address + 0x4_0000;
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 512 << 10));
        for g in [64u64 << 10, 256 << 10, 1 << 20, WINDOW] {
            let (start, len) = window_of(address, end, g);
            assert!(start <= address && start + len >= end);
            assert!(start % g == 0 && len % g == 0);
        }
    }

    #[test]
    fn ranged_lockfree_matches_latest_covering_span() {
        let mut backing = vec![0u8; 0x1000];
        let shadow = super::Shadow::unbacked(0x1000, backing.as_mut_ptr(), 0x1000, true);
        let set_slots = |a: (usize, usize, u64), b: (usize, usize, u64)| {
            shadow.ranged[0].0.store(a.0, super::Ordering::Relaxed);
            shadow.ranged[0].1.store(a.1, super::Ordering::Relaxed);
            shadow.ranged[0].2.store(a.2, super::Ordering::Relaxed);
            shadow.ranged[1].0.store(b.0, super::Ordering::Relaxed);
            shadow.ranged[1].1.store(b.1, super::Ordering::Relaxed);
            shadow.ranged[1].2.store(b.2, super::Ordering::Relaxed);
        };
        set_slots((100, 200, 7), (50, 300, 12));
        assert_eq!(shadow.ranged_lockfree(100, 200), 12);
        assert_eq!(shadow.ranged_lockfree(50, 150), 12);
        assert_eq!(shadow.ranged_lockfree(40, 200), 0);
        set_slots((100, 200, 19), (50, 300, 12));
        assert_eq!(shadow.ranged_lockfree(120, 180), 19);
    }

    #[test]
    fn memory_card_and_snapshot_budgets_scale_with_vram_and_ram() {
        const GIB: u64 = 1 << 30;
        assert_eq!(super::memory_card_budget(Some(8 * GIB), None), (2048 << 20, 85));
        assert_eq!(super::memory_card_budget(Some(6 * GIB), None), (1536 << 20, 85));
        assert_eq!(super::memory_card_budget(Some(12 * GIB), None), (2048 << 20, 90));
        assert_eq!(super::memory_card_budget(Some(24 * GIB), None), (4096 << 20, 97));
        assert_eq!(super::memory_card_budget(None, None), (4096 << 20, 97));
        assert_eq!(super::memory_card_budget(Some(8 * GIB), Some(512)), (512 << 20, 85));
        assert_eq!(super::memory_card_budget(Some(12 * GIB), Some(512)), (512 << 20, 90));
        assert_eq!(super::memory_card_budget(Some(24 * GIB), Some(512)), (512 << 20, 97));

        assert_eq!(super::snapshot_pool_bytes(true, None), 128 << 20);
        assert_eq!(super::snapshot_pool_bytes(false, None), 512 << 20);
        assert_eq!(super::snapshot_pool_bytes(true, Some(64)), 64 << 20);
    }

    #[test]
    fn has_pending_tracks_writing_and_copy_back_done_without_dropping_checks() {
        let mut backing = vec![0u8; 0x1000];
        let shadow = super::Shadow::unbacked(0x1000, backing.as_mut_ptr(), 0x1000, true);
        assert!(!shadow.has_pending.load(super::Ordering::Acquire));
        assert!(!shadow.writes_pending());
        assert!(!shadow.writes_pending_in(0x1000, 0x2000));

        shadow.writing(0x1000, 0x200);
        assert!(shadow.has_pending.load(super::Ordering::Acquire));
        assert!(shadow.writes_pending());
        assert!(shadow.writes_pending_in(0x1100, 0x1300));
        assert!(!shadow.writes_pending_in(0x1300, 0x1500));

        shadow.watched.store(1, super::Ordering::Relaxed);
        assert!(!shadow.nothing_new(0x1000, 0x1000));

        shadow.copy_back_done(&[(0x1000, 0x1200)]);
        assert!(!shadow.has_pending.load(super::Ordering::Acquire));
        assert!(!shadow.writes_pending());
        assert!(!shadow.writes_pending_in(0x1000, 0x2000));
    }

    #[test]
    fn loose_in_shares_read_lock_on_hit_and_creates_once_outside_write_lock() {
        use std::collections::BTreeMap;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Arc, Barrier, Mutex};

        static TEST_MAP: crate::listcpu::ReadMostly<BTreeMap<(u64, u64), Arc<super::Shadow>>> =
            crate::listcpu::ReadMostly::new(BTreeMap::new(), || true, 2);
        static TEST_MAKING: Mutex<()> = Mutex::new(());
        let mut backing = vec![0u8; 0x1000];
        let addr = 0xd_1200_0000u64;
        let win = (addr, 0x1000u64);
        let ptr_addr = backing.as_mut_ptr() as usize;
        let make_calls = Arc::new(AtomicUsize::new(0));
        let noted = Arc::new(AtomicUsize::new(0));

        // 8 threads race on the initial miss: MAKING serializes creation to once,
        // `make` executes with `TEST_MAP` NOT write-locked (verified by taking `TEST_MAP.read()`
        // inside `make`), and every caller gets an Arc to the same Shadow.
        let barrier = Arc::new(Barrier::new(8));
        let results: Vec<Arc<super::Shadow>> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for _ in 0..8 {
                let barrier = barrier.clone();
                let make_calls = make_calls.clone();
                let noted = noted.clone();
                handles.push(scope.spawn(move || {
                    barrier.wait();
                    super::loose_in(
                        &TEST_MAP,
                        &TEST_MAKING,
                        |_| win,
                        |_| {
                            noted.fetch_add(1, Ordering::Relaxed);
                        },
                        |start, len| {
                            make_calls.fetch_add(1, Ordering::SeqCst);
                            let _probe_read = TEST_MAP.read();
                            Some(super::Shadow::unbacked(start, ptr_addr as *mut u8, len, true))
                        },
                    )
                    .expect("loose window")
                }));
            }
            handles.into_iter().map(|h| h.join().expect("worker")).collect()
        });
        assert_eq!(make_calls.load(Ordering::SeqCst), 1);
        assert_eq!(noted.load(Ordering::Relaxed), 8);
        for s in &results {
            assert!(Arc::ptr_eq(s, &results[0]));
        }

        // Subsequent hits share `TEST_MAP.read()` without upgrading to write: holding a read
        // lock on this thread cannot block another thread hitting `loose_in`.
        let held_read = TEST_MAP.read();
        std::thread::scope(|scope| {
            scope
                .spawn(move || {
                    let hit = super::loose_in(
                        &TEST_MAP,
                        &TEST_MAKING,
                        |_| win,
                        |_| {},
                        |_, _| panic!("must not recreate cached loose window"),
                    )
                    .expect("read-locked hit");
                    assert!(Arc::ptr_eq(&hit, &results[0]));
                })
                .join()
                .expect("concurrent reader");
        });
        drop(held_read);
        TEST_MAP.write().clear();
    }
}

/// For device-removed reports: the copy of title memory whose host range
/// starts closest below host GPU address `va`, and where `va` is in it.
pub(crate) fn near(va: u64) -> String {
    let mut all: Vec<(u64, u64, u64)> = buffers_read()
        .map
        .values()
        .filter_map(|e| e.shadow.as_deref().map(|s| (s.gpu, s.start, s.len)))
        .collect();
    all.extend(LOOSE.read().values().map(|s| (s.gpu, s.start, s.len)));
    let below = all.iter().filter(|c| c.0 <= va).max();
    let above = all.iter().filter(|c| c.0 > va).min();
    let mut text = match below {
        Some(&(gpu, start, len)) => format!(
            "; the nearest title memory copy below it: {start:#x}+{len:#x} at host {gpu:#x}, offset {:#x}",
            va - gpu
        ),
        None => "; no title memory copy below it".into(),
    };
    if let Some(&(gpu, start, len)) = above {
        text.push_str(&format!(
            "; the nearest above: {start:#x}+{len:#x} at host {gpu:#x} ({} copies in all)",
            all.len()
        ));
    }
    text
}

#[cfg(test)]
mod hash_pool_tests {
    use super::*;

    /// Slices are powers of two from 256 bytes, up to a shared buffer.
    #[test]
    fn hash_classes() {
        assert_eq!(hash_class(1), Some(0));
        assert_eq!(hash_class(256), Some(0));
        assert_eq!(hash_class(257), Some(1));
        // 288 bytes for a copy of 1 MiB.
        assert_eq!(hash_class(card_hash_bytes(1 << 20)), Some(1));
        // The largest copy in the card's memory is under 1 GiB.
        assert!(hash_class(card_hash_bytes((1 << 30) - 1)).is_some());
        assert_eq!(hash_class(HASH_BLOCK), Some(14));
        assert_eq!(hash_class(HASH_BLOCK + 1), None);
    }

    /// Slices taken at once lie apart in the shared buffers, and one given
    /// back is the next taken of its size. (Slices of 1 MiB, which no copy
    /// in the card's memory asks for, so no other test takes them.)
    #[test]
    fn hash_slices_lie_apart_and_come_back() {
        let Some(host) = host() else { return };
        let make = |bytes| host.uav_buffer(bytes);
        let size = 1u64 << 20;
        let taken: Vec<Before> = (0..6).filter_map(|_| hash_take(size - 100, make)).collect();
        assert_eq!(taken.len(), 6);
        let mut spans: Vec<(u64, u64)> = taken.iter().map(|b| (b.gpu, b.gpu + size)).collect();
        spans.sort_unstable();
        assert!(spans.windows(2).all(|w| w[0].1 <= w[1].0), "{spans:x?}");
        assert!(taken.iter().all(|b| b.class == hash_class(size) && b.gpu.is_multiple_of(HASH_SMALLEST)));
        let mut taken = taken.into_iter();
        let first = taken.next().unwrap();
        let gpu = first.gpu;
        hash_give(first.class.unwrap(), first.buffer, first.gpu);
        let again = hash_take(size, make).unwrap();
        assert_eq!(again.gpu, gpu);
        for b in taken.chain([again]) {
            hash_give(b.class.unwrap(), b.buffer, b.gpu);
        }
    }

    /// The hashes' places of 2,000 copies of 1 MiB: shared slices vs a
    /// buffer each, on this machine's card. `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn bench_hash_places() {
        let Some(host) = host() else { return };
        let bytes = card_hash_bytes(1 << 20);
        for round in 0..3 {
            let started = std::time::Instant::now();
            let own: Vec<ID3D12Resource> = (0..2000).filter_map(|_| host.uav_buffer(bytes)).collect();
            let own_ms = started.elapsed().as_secs_f64() * 1e3;
            let started = std::time::Instant::now();
            let pooled: Vec<Before> = (0..2000).filter_map(|_| hash_take(bytes, |b| host.uav_buffer(b))).collect();
            let pooled_ms = started.elapsed().as_secs_f64() * 1e3;
            println!(
                "round {round}: 2000 places of {bytes} bytes: a buffer each {own_ms:.1} ms ({} made), shared slices {pooled_ms:.2} ms ({} taken, {} shared buffers so far)",
                own.len(),
                pooled.len(),
                hash_blocks()
            );
            for b in pooled {
                hash_give(b.class.unwrap(), b.buffer, b.gpu);
            }
        }
    }

    #[test]
    fn snapshot_pressure_cap_keeps_warm_floor_until_critical() {
        assert_eq!(super::snapshot_pressure_cap(false), (4, 16 << 20));
        assert_eq!(super::snapshot_pressure_cap(true), (0, 0));
    }

    #[test]
    fn snapshot_pressure_budget_tightens_under_pressure_and_empties_when_critical() {
        assert_eq!(super::snapshot_pressure_budget(false, false), None);
        assert_eq!(super::snapshot_pressure_budget(true, false), Some((4, 16 << 20)));
        assert_eq!(super::snapshot_pressure_budget(false, true), Some((0, 0)));
        assert_eq!(super::snapshot_pressure_budget(true, true), Some((0, 0)));
    }

    #[test]
    fn excess_snapshots_skips_oversized_buffers_under_pressure_and_keeps_smaller_ones() {
        const MIB: usize = 1 << 20;
        let alloc = |mb| vec![0u8; mb * MIB];
        let mut pressured = vec![alloc(4), alloc(64), alloc(8), alloc(6)];
        let gone = super::excess_snapshots(&mut pressured, 4, 16 * MIB, true);
        let kept_mb: Vec<usize> = pressured.iter().map(|v| v.capacity() / MIB).collect();
        let mut gone_mb: Vec<usize> = gone.iter().map(|v| v.capacity() / MIB).collect();
        gone_mb.sort_unstable();
        assert_eq!(kept_mb, vec![8, 6]);
        assert_eq!(gone_mb, vec![4, 64]);

        let mut relaxed = vec![alloc(4), alloc(64), alloc(8), alloc(6)];
        let gone_relaxed = super::excess_snapshots(&mut relaxed, 4, 16 * MIB, false);
        assert_eq!(
            relaxed.iter().map(|v| v.capacity() / MIB).collect::<Vec<_>>(),
            vec![64]
        );
        assert_eq!(gone_relaxed.len(), 3);

        let gone_crit = super::excess_snapshots(&mut pressured, 0, 0, true);
        assert!(pressured.is_empty());
        assert_eq!(gone_crit.len(), 2);
    }

    #[test]
    fn unregister_marks_cached_shadow_retired() {
        let Some(_) = host() else { return };
        let mut backing = vec![0u8; 4096];
        let start = backing.as_mut_ptr() as u64;
        let fake_resource = 0xDEAD_C0DE_7777usize;
        super::register_with_flags(fake_resource, start, 4096, false);
        let shadow = super::find(start, 64).expect("registered buffer gets shadow");
        assert!(!shadow.is_retired());
        super::unregister(fake_resource, start);
        assert!(shadow.is_retired());
        drop(shadow);
    }

    #[test]
    fn unregister_retires_shadow_via_host_retire_instead_of_dropping_synchronously() {
        let Some(_) = host() else { return };
        if crate::host::bury_lag() == 0 {
            return;
        }
        let mut backing = vec![0u8; 4096];
        let start = backing.as_mut_ptr() as u64;
        let fake_resource = 0xDEAD_C0DE_8888usize;
        super::register_with_flags(fake_resource, start, 4096, false);
        let shadow = super::find(start, 64).expect("registered buffer gets shadow");
        let weak = std::sync::Arc::downgrade(&shadow);
        drop(shadow);
        super::unregister(fake_resource, start);
        let retired = weak
            .upgrade()
            .expect("unregister must queue shadow in host::retire rather than dropping synchronously");
        assert!(retired.is_retired());
        drop(retired);
    }

    #[test]
    fn drop_forgets_lazy_compare_state() {
        let Some(host) = host() else { return };
        let Some((buffer, data)) = host.shared_buffer(4096) else {
            return;
        };
        let shadow = super::Shadow::new(buffer, data, 0, 0x1000_0000, 4096);
        let id = shadow.id();
        crate::host::lazy::insert_test_state(&shadow);
        assert!(crate::host::lazy::has_state(id));
        drop(shadow);
        assert!(!crate::host::lazy::has_state(id));
    }

    #[test]
    fn range_and_pages_stripe_mask_cover_expected_stripes() {
        use super::{MERGE_STRIPES, PAGE, pages_stripe_mask, range_stripe_mask};
        assert_eq!(range_stripe_mask(0x1000, 0x1000), 0);
        assert_eq!(range_stripe_mask(0x2000, 0x1000), 0);
        // Single page at index 5 -> bit 5.
        assert_eq!(range_stripe_mask(5 * PAGE + 12, 5 * PAGE + 100), 1u64 << 5);
        // Wrap-around across stripes 63 and 0.
        assert_eq!(range_stripe_mask(63 * PAGE, 65 * PAGE), (1u64 << 63) | 1u64);
        // 64+ pages saturates to all stripes.
        assert_eq!(range_stripe_mask(0, MERGE_STRIPES * PAGE), u64::MAX);
        assert_eq!(pages_stripe_mask(&[]), 0);
        assert_eq!(pages_stripe_mask(&[2, 66, 63]), (1u64 << 2) | (1u64 << 63));
    }

    #[test]
    fn merge_contiguous_runs_merges_adjacent_without_bridging_gaps() {
        let mut runs = vec![(12, 16), (0, 4), (4, 8), (6, 9), (20, 24)];
        super::merge_contiguous_runs(&mut runs);
        assert_eq!(runs, vec![(0, 9), (12, 16), (20, 24)]);
    }

    #[test]
    fn stale_pages_in_atomic_all_copied_matches_full_scan() {
        use super::{PAGE, stale_pages_in_atomic, stale_pages_taken_in_atomic};
        use std::sync::atomic::AtomicU64;
        let base = 100usize;
        let copied: Vec<AtomicU64> = [5u64, 10, 5, 8].into_iter().map(AtomicU64::new).collect();
        let written = vec![(99, 99), (100, 5), (101, 11), (103, 9), (105, 50)];
        for (a, e) in [
            (100 * PAGE, 104 * PAGE),
            (100 * PAGE + 16, 102 * PAGE),
            (101 * PAGE, 103 * PAGE + 8),
            (104 * PAGE, 106 * PAGE),
        ] {
            let slow = stale_pages_in_atomic(base, &copied, false, a, e, &written);
            let fast = stale_pages_in_atomic(base, &copied, true, a, e, &written);
            assert_eq!(fast, slow, "mismatch for {a:#x}..{e:#x}");
            let taken_slow = stale_pages_taken_in_atomic(base, &copied, false, a, e, &written);
            let taken_fast = stale_pages_taken_in_atomic(base, &copied, true, a, e, &written);
            assert_eq!(taken_fast, taken_slow, "taken mismatch for {a:#x}..{e:#x}");
        }
        // Uncopied page (taken == 0) is reported with taken == 0 on !all_copied.
        let uncopied: Vec<AtomicU64> = [0u64, 10].into_iter().map(AtomicU64::new).collect();
        assert_eq!(
            stale_pages_taken_in_atomic(base, &uncopied, false, base * PAGE, (base + 2) * PAGE, &written),
            vec![(100, 0), (101, 10)]
        );
    }

    #[test]
    fn word_runs_into_and_joined_inplace_match_reference() {
        let was = vec![0x3Au8; 8 << 10];
        let mut now = was.clone();
        for at in [0, 3, 64, 4095, 4096, 8190] {
            now[at] ^= 0x5C;
        }
        let mut out = vec![(999, 999)];
        super::word_runs_into(0x1000, &now, &was, &mut out);
        assert_eq!(out, super::word_runs(0x1000, &now, &was));

        assert_eq!(
            super::joined(vec![(10, 20), (20, 30), (40, 50)]),
            vec![(10, 30), (40, 50)]
        );
        assert_eq!(
            super::joined(vec![(40, 50), (10, 25), (20, 30)]),
            vec![(10, 30), (40, 50)]
        );
    }

    #[test]
    fn uncopied_pages_fastpath_and_gap_nothing_new() {
        use super::{PAGE, Shadow};
        let mut backing_raw = vec![0x11u8; 5 * PAGE];
        let align_off = backing_raw.as_ptr().align_offset(PAGE);
        let backing = &mut backing_raw[align_off..align_off + 4 * PAGE];
        let mut side = vec![0u8; 4 * PAGE];
        let base_addr = backing.as_ptr() as usize;
        assert_eq!(base_addr % PAGE, 0);
        let shadow = Shadow::unbacked(base_addr as u64, side.as_mut_ptr(), (4 * PAGE) as u64, false);
        assert_eq!(shadow.uncopied_pages.load(super::Ordering::Acquire), 4);

        // Mark all pages copied -> uncopied_pages reaches 0.
        shadow.copy_stale(base_addr, base_addr + 4 * PAGE, 10, &[]);
        assert_eq!(shadow.uncopied_pages.load(super::Ordering::Acquire), 0);

        // Subsequent copy_stale with empty written slice skips all pages and writes 0 bytes.
        assert_eq!(shadow.copy_stale(base_addr, base_addr + 4 * PAGE, 11, &[]), 0);
        // Newly written middle page in `written` is still copied accurately.
        let p2 = base_addr / PAGE + 2;
        backing[2 * PAGE] = 0x5A;
        let copied_bytes = shadow.copy_stale(base_addr, base_addr + 4 * PAGE, 12, &[(p2, 12)]);
        assert_eq!(copied_bytes, PAGE);
        assert_eq!(side[2 * PAGE], 0x5A);

        // With pending writes overlapping [page 1, page 2), `nothing_new_with` checks free gaps
        // outside `pending` rather than blindly bailing out.
        shadow.watched.store(1, super::Ordering::Relaxed);
        shadow.writing(base_addr + PAGE, PAGE);
        let ahead = vec![(base_addr / PAGE, base_addr / PAGE + 4)];
        assert!(shadow.nothing_new_with(&ahead, base_addr, 4 * PAGE));

        // Partial overlap at the start where free gap contains an uncopied page returns false.
        let mut partial_raw = vec![0u8; 4 * PAGE];
        let p_off = partial_raw.as_ptr().align_offset(PAGE);
        let partial_backing = &mut partial_raw[p_off..p_off + 3 * PAGE];
        let mut partial_side = vec![0u8; 3 * PAGE];
        let p_addr = partial_backing.as_mut_ptr() as usize;
        let partial = Shadow::unbacked(p_addr as u64, partial_side.as_mut_ptr(), (3 * PAGE) as u64, false);
        partial.watched.store(1, super::Ordering::Relaxed);
        partial.writing(p_addr + PAGE, PAGE);
        let partial_ahead = vec![(p_addr / PAGE, p_addr / PAGE + 3)];
        assert!(!partial.nothing_new_with(&partial_ahead, p_addr, 3 * PAGE));
    }

    #[test]
    fn nothing_new_with_skips_clean_and_pending_lock_while_retaining_dirty_unwatched_pending_ranged() {
        use super::{NOT_WATCHED, PAGE, Shadow};
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;

        let mut backing_raw = vec![0x11u8; 5 * PAGE];
        let align_off = backing_raw.as_ptr().align_offset(PAGE);
        let backing = &mut backing_raw[align_off..align_off + 4 * PAGE];
        let mut side = vec![0u8; 4 * PAGE];
        let base_addr = backing.as_ptr() as usize;
        let shadow = Shadow::unbacked(base_addr as u64, side.as_mut_ptr(), (4 * PAGE) as u64, false);
        shadow.watched.store(1, super::Ordering::Relaxed);
        shadow.copy_stale(base_addr, base_addr + 4 * PAGE, 10, &[]);
        let ahead = vec![(base_addr / PAGE, base_addr / PAGE + 4)];

        // Clean span is skipped, even when `has_pending` is true and `pending` lock is held.
        shadow.writing(base_addr + PAGE, PAGE);
        {
            let _hold_pending = shadow.pending.lock().unwrap();
            assert!(
                shadow.nothing_new_with(&ahead, base_addr, 4 * PAGE),
                "clean whole range must skip pending.lock()"
            );
        }
        shadow.copy_back_done(&[(base_addr + PAGE, base_addr + 2 * PAGE)]);

        // Unwatched shadow (`NOT_WATCHED`) is always retained.
        shadow.watched.store(NOT_WATCHED, super::Ordering::Relaxed);
        assert!(shadow.unwatched());
        assert!(!shadow.nothing_new_with(&ahead, base_addr, 4 * PAGE));
        shadow.watched.store(1, super::Ordering::Relaxed);

        // Dirty write-watched shadow (written after copy) is retained.
        // SAFETY: dedicated write-watched allocation freed at end of test.
        let watched_addr = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                2 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            ) as usize
        };
        assert_ne!(watched_addr, 0);
        let mut watched_side = vec![0u8; 2 * PAGE];
        let watched = Shadow::unbacked(watched_addr as u64, watched_side.as_mut_ptr(), (2 * PAGE) as u64, false);
        watched.update(watched_addr, 2 * PAGE);
        let watched_ahead = vec![(watched_addr / PAGE, watched_addr / PAGE + 2)];
        // SAFETY: committed allocation.
        unsafe { (watched_addr as *mut u8).write_volatile(0x5A) };
        let _ = crate::watch::writes(watched_addr, watched_addr + 2 * PAGE, false);
        assert!(!watched.nothing_new_with(&watched_ahead, watched_addr, 2 * PAGE));
        // SAFETY: owned allocation.
        unsafe { VirtualFree(watched_addr as *mut _, 0, MEM_RELEASE) };

        // Pending shadow: uncopied gap is retained, while a fully covered pending span is skipped.
        let mut partial_raw = vec![0u8; 4 * PAGE];
        let p_off = partial_raw.as_ptr().align_offset(PAGE);
        let partial_backing = &mut partial_raw[p_off..p_off + 3 * PAGE];
        let mut partial_side = vec![0u8; 3 * PAGE];
        let p_addr = partial_backing.as_mut_ptr() as usize;
        let partial = Shadow::unbacked(p_addr as u64, partial_side.as_mut_ptr(), (3 * PAGE) as u64, false);
        partial.watched.store(1, super::Ordering::Relaxed);
        partial.writing(p_addr + PAGE, PAGE);
        let partial_ahead = vec![(p_addr / PAGE, p_addr / PAGE + 3)];
        assert!(!partial.nothing_new_with(&partial_ahead, p_addr, 3 * PAGE));
        partial.writing(p_addr, 3 * PAGE);
        assert!(partial.nothing_new_with(&partial_ahead, p_addr, 3 * PAGE));

        // Partial-page range covered by `ranged` is skipped until `ranged_seq` publishes a narrower range.
        let mut ranged_raw = vec![0u8; 4 * PAGE];
        let r_off = ranged_raw.as_ptr().align_offset(PAGE);
        let ranged_backing = &mut ranged_raw[r_off..r_off + 3 * PAGE];
        let mut ranged_side = vec![0u8; 3 * PAGE];
        let r_addr = ranged_backing.as_mut_ptr() as usize;
        let ranged = Shadow::unbacked(r_addr as u64, ranged_side.as_mut_ptr(), (3 * PAGE) as u64, false);
        ranged.watched.store(1, super::Ordering::Relaxed);
        ranged.copy_stale(r_addr + 512, r_addr + 2 * PAGE + 512, 20, &[]);
        let ranged_ahead = vec![(r_addr / PAGE, r_addr / PAGE + 3)];
        assert!(ranged.nothing_new_with(&ranged_ahead, r_addr + 512, 2 * PAGE));

        let (tx, rx) = std::sync::mpsc::channel();
        let observed = std::thread::scope(|s| {
            let ranged_ref = &ranged;
            s.spawn(move || {
                let seq = ranged_ref.ranged_seq.load(super::Ordering::Relaxed);
                ranged_ref.ranged_seq.store(seq + 1, super::Ordering::Relaxed);
                std::sync::atomic::fence(super::Ordering::Release);
                tx.send(()).unwrap();
                std::thread::sleep(std::time::Duration::from_millis(2));
                ranged_ref.ranged[0].0.store(r_addr + PAGE, super::Ordering::Relaxed);
                ranged_ref.ranged[0].1.store(r_addr + 2 * PAGE, super::Ordering::Relaxed);
                ranged_ref.ranged[0].2.store(25, super::Ordering::Relaxed);
                ranged_ref.ranged[1].0.store(r_addr + PAGE, super::Ordering::Relaxed);
                ranged_ref.ranged[1].1.store(r_addr + 2 * PAGE, super::Ordering::Relaxed);
                ranged_ref.ranged[1].2.store(25, super::Ordering::Relaxed);
                ranged_ref.ranged_seq.store(seq + 2, super::Ordering::Release);
            });
            rx.recv().unwrap();
            ranged.nothing_new_with(&ranged_ahead, r_addr + 512, 2 * PAGE)
        });
        assert!(!observed, "ranged_seq update to non-covering range must retain span");
    }

    #[test]
    fn memory_card_budget_keeps_tier_ceiling_with_override() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        assert_eq!(super::memory_card_budget(Some(8 * GIB), None), (2048 * MIB, 85));
        assert_eq!(super::memory_card_budget(Some(12 * GIB), None), (2048 * MIB, 90));
        assert_eq!(super::memory_card_budget(Some(16 * GIB), None), (4096 * MIB, 97));
        // Overriding VICTORY_MEMORY_CARD_MB changes the byte cap without relaxing the GPU tier ceiling.
        assert_eq!(super::memory_card_budget(Some(8 * GIB), Some(768)), (768 * MIB, 85));
        assert_eq!(super::memory_card_budget(Some(12 * GIB), Some(1536)), (1536 * MIB, 90));
        assert_eq!(super::memory_card_budget(Some(16 * GIB), Some(2048)), (2048 * MIB, 97));
    }
}

#[cfg(test)]
mod tiered_lookup_tests {
    use super::{Buffers, find_buffer};

    #[test]
    fn tiered_find_answers_as_the_full_scan() {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let base = 0x7d00_0000_0000_u64;
        let sizes = [256, 4096, 4097, 60 << 10, 1 << 20, (1 << 20) + 1, 20 << 20, 174 << 20];
        let mut state = Buffers::new();
        let mut live = Vec::new();
        for round in 0..4000usize {
            if live.len() > 300 && next() % 3 == 0 {
                let (res, start) = live.swap_remove((next() as usize) % live.len());
                assert!(state.remove(res, start).is_some());
            } else {
                let start = base + (next() % (512 << 20)) / 256 * 256;
                let len = sizes[(next() as usize) % sizes.len()];
                state.insert(round, start, len, true);
                live.push((round, start));
            }
            for _ in 0..8 {
                let address = base + next() % (700 << 20);
                let end = address + 1 + next() % 8192;
                assert_eq!(
                    state.find(address, end),
                    find_buffer(&state.map, state.max_size(), address, end),
                    "round {round} at {address:#x}..{end:#x}"
                );
            }
        }
    }

    #[test]
    fn insert_overwrites_same_key_and_unregister_tightens_tier() {
        let mut state = Buffers::new();
        let base = 0x8000_0000_u64;
        // Register a large 16 MiB buffer at key (base, 1), then shrink it in place to 4 KiB.
        state.insert(1, base, 16 << 20, false);
        assert_eq!(state.find(base + (8 << 20), base + (8 << 20) + 64), Some((base, 1)));
        state.insert(1, base, 4096, true);
        assert_eq!(state.find(base + 128, base + 256), Some((base, 1)));
        assert_eq!(state.find(base + 4096, base + 4160), None);
        assert_eq!(state.max_size(), 4096);
        assert!(state.remove(1, base).is_some());
        assert_eq!(state.max_size(), 0);
    }
}

#[cfg(test)]
mod copy_filter_tests {
    use super::block_hash;

    #[test]
    fn block_hash_detects_single_bit_and_length_changes() {
        let base = [0xA5u8; 256];
        let h_base = block_hash(&base);
        assert_eq!(h_base, block_hash(&base));

        // Flip every byte position across full 256-byte block.
        for pos in [0, 1, 7, 8, 15, 31, 32, 63, 127, 128, 254, 255] {
            let mut mutated = base;
            mutated[pos] ^= 1;
            assert_ne!(block_hash(&mutated), h_base, "missed flip at byte {pos}");
        }

        // Tail-byte sensitivity on non-multiple-of-8 short final blocks.
        let short = [0x3Cu8; 37];
        let h_short = block_hash(&short);
        for pos in [0, 7, 31, 32, 36] {
            let mut mutated = short;
            mutated[pos] ^= 0x80;
            assert_ne!(block_hash(&mutated), h_short, "missed short-block flip at byte {pos}");
        }
        assert_ne!(block_hash(&[0u8; 16]), block_hash(&[0u8; 24]));
    }
}

#[cfg(test)]
mod card_staging_tests {
    use super::*;

    #[test]
    fn lazy_card_staging_policy_respects_send_own_upcheck_and_override() {
        assert!(lazy_card_staging_allowed(true, false, None));
        assert!(lazy_card_staging_allowed(true, false, Some("1")));
        assert!(!lazy_card_staging_allowed(true, false, Some("0")));
        assert!(!lazy_card_staging_allowed(true, false, Some(" 0 ")));
        assert!(!lazy_card_staging_allowed(false, false, None));
        assert!(!lazy_card_staging_allowed(false, false, Some("1")));
        assert!(!lazy_card_staging_allowed(true, true, None));
    }

    #[test]
    fn card_mirror_commits_only_touched_pages_and_syncs_cleanly() {
        let len = (PAGE * 4) as u64;
        let mirror = CardMirror::reserve(len).expect("virtual reserve");
        assert_eq!(mirror.committed_pages(), 0);
        assert!(mirror.range_uncommitted(0, PAGE * 4));

        // Commit only page 1 (overlapping [PAGE - 4, PAGE + 8]) and page 3.
        assert!(mirror.ensure_committed(PAGE + 4, PAGE + 12));
        assert_eq!(mirror.committed_pages(), 1);
        assert!(mirror.range_uncommitted(0, PAGE));
        assert!(mirror.range_committed(PAGE, PAGE * 2));
        assert!(mirror.range_uncommitted(PAGE * 2, PAGE * 4));

        // SAFETY: page 1 is committed above.
        unsafe {
            std::slice::from_raw_parts_mut(mirror.base.add(PAGE), 8)
                .copy_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD, 0x11, 0x22, 0x33, 0x44]);
        }

        // Uncommitted pages read as zero in `copy_out` and `sync_range_to`.
        let mut out = vec![0xFFu8; 16];
        // SAFETY: `mirror` spans 4 * PAGE bytes.
        unsafe { mirror.copy_out(PAGE - 8, &mut out) };
        assert_eq!(&out[0..8], &[0u8; 8]);
        assert_eq!(&out[8..16], &[0xAA, 0xBB, 0xCC, 0xDD, 0x11, 0x22, 0x33, 0x44]);

        let mut synced = vec![0xEEu8; PAGE * 4];
        // SAFETY: `synced` covers `len` bytes.
        unsafe { mirror.sync_range_to(synced.as_mut_ptr(), PAGE - 4, PAGE + 12) };
        assert_eq!(&synced[PAGE - 4..PAGE], &[0u8; 4]);
        assert_eq!(&synced[PAGE..PAGE + 8], &[0xAA, 0xBB, 0xCC, 0xDD, 0x11, 0x22, 0x33, 0x44]);
        assert_eq!(&synced[PAGE + 8..PAGE + 12], &[0u8; 4]);
    }

    fn unbacked_virtual_shadow(start: u64, len: u64) -> Arc<Shadow> {
        // SAFETY: dummy handle never called in CPU-only mirror tests.
        let none = || unsafe { std::mem::transmute::<usize, ID3D12Resource>(8) };
        let mirror = CardMirror::reserve(len).expect("virtual reserve");
        let data = mirror.base;
        let mut shadow = Shadow::new(none(), data, 0, start, len);
        shadow.card = Some(Card {
            staging: CardCpu::Virtual(mirror),
            before: std::sync::OnceLock::new(),
            before_lock: Mutex::new(()),
            dirty: Mutex::default(),
            sent: Mutex::default(),
            touched: Default::default(),
            me: std::sync::OnceLock::new(),
            size: len.next_multiple_of(PIECE as u64),
            vram_counted: false,
            by_address_vram: false,
            offset: 0,
        });
        let shadow = Arc::new(shadow);
        std::mem::forget(shadow.clone());
        shadow
    }

    /// Regression for `[P2]` #1: `card_held(at, len)` takes a length, not an end offset.
    #[test]
    fn card_held_returns_exact_len_past_start() {
        let len = (PAGE * 4) as u64;
        let shadow = unbacked_virtual_shadow(0x2000_0000, len);
        let CardCpu::Virtual(mirror) = &shadow.card.as_ref().unwrap().staging else {
            unreachable!();
        };
        assert!(mirror.ensure_committed(PAGE, PAGE * 2));
        // SAFETY: page 1 is committed above.
        unsafe { std::ptr::write_bytes(mirror.base.add(PAGE), 0x5Au8, PAGE) };

        let page1 = shadow.card_held(PAGE, PAGE);
        assert_eq!(page1.len(), PAGE);
        assert!(page1.iter().all(|&b| b == 0x5A));

        let page2 = shadow.card_held(PAGE * 2, PAGE);
        assert_eq!(page2.len(), PAGE);
        assert!(page2.iter().all(|&b| b == 0));
    }

    /// Regression for `[P2]` #2: `Shadow::copy_stale` must not mark `copied` epochs
    /// or update `ranged` for pages whose `CardMirror::ensure_committed` failed.
    #[test]
    fn copy_stale_skips_mark_copied_and_ranged_when_ensure_committed_fails() {
        let mut backing_raw = vec![0x3Cu8; 5 * PAGE];
        let align_off = backing_raw.as_ptr().align_offset(PAGE);
        let backing = &mut backing_raw[align_off..align_off + 4 * PAGE];
        let base_addr = backing.as_ptr() as usize;

        // Path A: chunked `Shadow::take` (`changes_only == true`) fails midway at page 2.
        let shadow = unbacked_virtual_shadow(base_addr as u64, (4 * PAGE) as u64);
        shadow.changes_only.store(true, Ordering::Relaxed);
        let CardCpu::Virtual(mirror) = &shadow.card.as_ref().unwrap().staging else {
            unreachable!();
        };
        mirror.fail_commit_from_page.store(2, Ordering::Release);

        let copied = shadow.copy_stale(base_addr, base_addr + 4 * PAGE, 10, &[]);
        assert_eq!(copied, 2 * PAGE);
        assert_eq!(shadow.copied[0].load(Ordering::Acquire), 10);
        assert_eq!(shadow.copied[1].load(Ordering::Acquire), 10);
        assert_eq!(shadow.copied[2].load(Ordering::Acquire), 0);
        assert_eq!(shadow.copied[3].load(Ordering::Acquire), 0);
        assert_eq!(shadow.uncopied_pages.load(Ordering::Acquire), 2);
        assert_eq!(shadow.ranged[0].2.load(Ordering::Relaxed), 0);

        // Once commit succeeds, the remaining pages are copied and `ranged` advances.
        mirror.fail_commit_from_page.store(usize::MAX, Ordering::Release);
        let copied_retry = shadow.copy_stale(base_addr, base_addr + 4 * PAGE, 11, &[]);
        assert_eq!(copied_retry, 2 * PAGE);
        assert_eq!(shadow.copied[2].load(Ordering::Acquire), 11);
        assert_eq!(shadow.copied[3].load(Ordering::Acquire), 11);
        assert_eq!(shadow.uncopied_pages.load(Ordering::Acquire), 0);
        if crate::watch::light() {
            assert_eq!(shadow.ranged[0].2.load(Ordering::Relaxed), 11);
        }

        // Path B: whole `Shadow::copy` (`changes_only == false`, `!send_changed()`):
        // B1: `< LONG` (3 pages) fails whole single-run `ensure_committed` -> 0 bytes, 0 marked.
        // B2: `>= LONG` (4 pages, split into 2 parts) commits part 0 (`2 * PAGE`) and fails part 1.
        if !send_changed() {
            let seq = unbacked_virtual_shadow(base_addr as u64, (3 * PAGE) as u64);
            let CardCpu::Virtual(seq_mirror) = &seq.card.as_ref().unwrap().staging else {
                unreachable!();
            };
            seq_mirror.fail_commit_from_page.store(2, Ordering::Release);
            let copied_seq = seq.copy_stale(base_addr, base_addr + 3 * PAGE, 15, &[]);
            assert_eq!(copied_seq, 0);
            assert!(seq.copied.iter().all(|c| c.load(Ordering::Acquire) == 0));
            assert_eq!(seq.uncopied_pages.load(Ordering::Acquire), 3);
            assert_eq!(seq.ranged[0].2.load(Ordering::Relaxed), 0);

            let wide = unbacked_virtual_shadow(base_addr as u64, (4 * PAGE) as u64);
            let CardCpu::Virtual(wide_mirror) = &wide.card.as_ref().unwrap().staging else {
                unreachable!();
            };
            wide_mirror.fail_commit_from_page.store(2, Ordering::Release);
            let copied_wide = wide.copy_stale(base_addr, base_addr + 4 * PAGE, 16, &[]);
            let expected_wide = if crate::watch::light() { 2 * PAGE } else { 0 };
            assert_eq!(copied_wide, expected_wide);
            if crate::watch::light() {
                assert_eq!(wide.copied[0].load(Ordering::Acquire), 16);
                assert_eq!(wide.copied[1].load(Ordering::Acquire), 16);
            }
            assert_eq!(wide.copied[2].load(Ordering::Acquire), 0);
            assert_eq!(wide.copied[3].load(Ordering::Acquire), 0);
            assert_eq!(
                wide.uncopied_pages.load(Ordering::Acquire),
                if crate::watch::light() { 2 } else { 4 }
            );
            assert_eq!(wide.ranged[0].2.load(Ordering::Relaxed), 0);
        }
    }

    #[test]
    fn card_copy_vram_fits_caps_8gb_at_85_percent() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let b8 = 6591 * MIB;
        assert!(super::card_copy_vram_fits(b8, 5000 * MIB, 64 * MIB, 0, true));
        assert!(!super::card_copy_vram_fits(b8, 5600 * MIB, 64 * MIB, 0, true));
        assert!(!super::card_copy_vram_fits(b8, 5000 * MIB, 64 * MIB, 600 * MIB, true));

        assert!(super::card_copy_vram_fits(8 * GIB, (8 * GIB) * 90 / 100, 64 * MIB, 0, true));
        assert!(!super::card_copy_vram_fits(8 * GIB, (8 * GIB) * 93 / 100, 64 * MIB, 0, true));
        assert!(super::card_copy_vram_fits(16 * GIB, (16 * GIB) * 95 / 100, 64 * MIB, 0, true));
        assert!(!super::card_copy_vram_fits(16 * GIB, (16 * GIB) * 85 / 100, 64 * MIB, 0, false));
    }

    #[test]
    fn non_carded_shadow_never_quiets_and_recovers_gpu_writes_after_long_idle_streak() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        // SAFETY: dedicated write-watched test allocation freed before return.
        let title_addr = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                2 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            ) as usize
        };
        assert_ne!(title_addr, 0);
        // SAFETY: committed 2 * PAGE bytes above.
        let title = unsafe { std::slice::from_raw_parts_mut(title_addr as *mut u8, 2 * PAGE) };
        let mut host = vec![0u8; 2 * PAGE];
        let shadow = Shadow::unbacked(title_addr as u64, host.as_mut_ptr(), (2 * PAGE) as u64, false);
        let addr = title_addr + 64;
        let len = 4096usize;
        let (from, to) = shadow.inside(addr, len);

        for _ in 0..crate::quiet::QUIET_AFTER + crate::quiet::AUDIT_EVERY + 5 {
            shadow.writing(addr, len);
            assert_eq!(shadow.copy_back_with(addr, len, None), 0);
            shadow.copy_back_done(&[(addr, addr + len)]);
            shadow.note_quiet_compared(from, to, 0);
            shadow.note_quiet_compared_address(addr, addr + len, 0);
            assert!(
                !shadow.quiet.should_skip(from, to),
                "non-carded shadow must never activate Quiet"
            );
        }

        if let Some(gpu_host) = crate::host::host()
            && let Ok(list) = gpu_host.new_list()
        {
            shadow.gpu_writes(&list, addr as u64, len as u64);
            assert!(
                list.has_recorded_work(),
                "non-carded gpu_writes must still record Step::GpuWrite after QUIET_AFTER rounds"
            );
        }

        // `[P0]` 1 regression: a GPU write into `self.data` after an idle streak
        // must be snapshotted before execution and copied back immediately, even off AUDIT_EVERY.
        shadow.writing(addr, len);
        host[64..68].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
        let written = shadow.copy_back_with(addr, len, None);
        assert!(written > 0);
        assert_eq!(&title[64..68], &[0xDE, 0xAD, 0xBE, 0xEF]);
        shadow.copy_back_done(&[(addr, addr + len)]);

        // Non-zero baseline bytes must also be snapshotted before GPU execution so
        // `back_piece` never treats stale/uninitialized snapshot memory as a CPU write.
        title[256..260].fill(0x33);
        host[256..260].fill(0x33);
        shadow.writing(addr, len);
        host[256..260].copy_from_slice(&[0xCA, 0xFE, 0xBA, 0xBE]);
        let written_nonzero = shadow.copy_back_with(addr, len, None);
        assert!(written_nonzero > 0);
        assert_eq!(&title[256..260], &[0xCA, 0xFE, 0xBA, 0xBE]);
        shadow.copy_back_done(&[(addr, addr + len)]);

        // `[P1]` 3 regression: concurrent CPU equality (written == 0 despite non-empty differing)
        // must never arm Quiet on non-carded buffers.
        shadow.writing(addr, len);
        host[128..132].fill(0xAA);
        title[128..132].fill(0xAA);
        assert_eq!(shadow.copy_back_with(addr, len, None), 0);
        shadow.copy_back_done(&[(addr, addr + len)]);
        assert!(!shadow.quiet.should_skip(from, to));

        // SAFETY: dedicated allocation; no further Shadow accesses occur below.
        unsafe { VirtualFree(title_addr as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn non_carded_shadow_retains_pending_protection_against_cpu_refresh_after_quiet_threshold() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        // SAFETY: dedicated write-watched test allocation freed before return.
        let title_addr = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                2 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            ) as usize
        };
        assert_ne!(title_addr, 0);
        // SAFETY: committed 2 * PAGE bytes above.
        let title = unsafe { std::slice::from_raw_parts_mut(title_addr as *mut u8, 2 * PAGE) };
        let mut host = vec![0u8; 2 * PAGE];
        let shadow = Shadow::unbacked(title_addr as u64, host.as_mut_ptr(), (2 * PAGE) as u64, false);

        assert_eq!(shadow.update(title_addr, 2 * PAGE), 2 * PAGE);
        for _ in 0..crate::quiet::QUIET_AFTER + 10 {
            shadow.writing(title_addr, PAGE);
            assert_eq!(shadow.copy_back_with(title_addr, PAGE, None), 0);
            shadow.copy_back_done(&[(title_addr, title_addr + PAGE)]);
            shadow.note_quiet_compared_address(title_addr, title_addr + PAGE, 0);
        }

        // Start a GPU flight writing page 0 while CPU writes both pages.
        shadow.writing(title_addr, PAGE);
        assert!(shadow.writes_pending());
        assert!(shadow.writes_pending_in(title_addr, title_addr + PAGE));

        host[64..68].copy_from_slice(&[0x11, 0x22, 0x33, 0x44]);
        title[256..260].fill(0x99);
        title[PAGE + 256..PAGE + 260].fill(0x88);

        assert!(
            shadow.stale_under_writes(title_addr, PAGE),
            "pending non-carded write must trigger stale_under_writes after QUIET_AFTER rounds"
        );
        // `Shadow::update` must refresh the non-pending page 1 while leaving pending page 0 untouched.
        let refreshed = shadow.update(title_addr, 2 * PAGE);
        assert_eq!(refreshed, PAGE);
        assert_eq!(&host[PAGE + 256..PAGE + 260], &[0x88; 4]);
        assert_eq!(
            &host[64..68],
            &[0x11, 0x22, 0x33, 0x44],
            "CPU refresh must not clobber pending GPU write in non-carded self.data"
        );

        assert!(shadow.copy_back_with(title_addr, PAGE, None) > 0);
        assert_eq!(&title[64..68], &[0x11, 0x22, 0x33, 0x44]);
        shadow.copy_back_done(&[(title_addr, title_addr + PAGE)]);

        // SAFETY: dedicated allocation; no further Shadow accesses occur below.
        unsafe { VirtualFree(title_addr as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn carded_shadow_quiets_speculative_gpu_writes_and_never_skips_gpu_writes_always() {
        let mut side = vec![0u8; 2 * PAGE];
        let start = 0x1_0000_0000u64;
        let shadow = Shadow::unbacked(start, side.as_mut_ptr(), (2 * PAGE) as u64, true);
        let addr = start as usize + 64;
        let len = 4096usize;
        let (from, to) = shadow.inside(addr, len);

        assert!(!shadow.quiet.should_skip(from, to));
        for _ in 0..crate::quiet::QUIET_AFTER {
            shadow.note_quiet_compared_address(addr, addr + len, 0);
        }
        if crate::quiet::on() {
            assert!(shadow.quiet.should_skip(from, to));
            if let Some(gpu_host) = crate::host::host() {
                // Consume declarations until quiet skips a speculative draw write (avoiding AUDIT_EVERY landing on call 1).
                let mut skipped = false;
                for _ in 0..2 {
                    if let Ok(draw_list) = gpu_host.new_list() {
                        shadow.gpu_writes(&draw_list, addr as u64, len as u64);
                        if !draw_list.has_recorded_work() {
                            skipped = true;
                            break;
                        }
                    }
                }
                assert!(skipped, "carded speculative gpu_writes should skip when quiet");
                if let Ok(explicit_list) = gpu_host.new_list() {
                    shadow.gpu_writes_always(&explicit_list, addr as u64, len as u64);
                    assert!(
                        explicit_list.has_recorded_work(),
                        "gpu_writes_always (hwrt/place_copy/card_steps) must never skip even when quiet"
                    );
                }
            }
            // Non-zero GPU-changed notification wakes Quiet immediately.
            shadow.note_quiet_compared(from, to, 1);
            assert!(!shadow.quiet.should_skip(from, to));
        }
    }
}

#[cfg(test)]
mod stream_tests {
    use super::*;

    /// A stream reaches to the next texture (at least 64 KiB) without crossing
    /// its cell end, and returns `None` when no texture lies ahead in range.
    #[test]
    fn a_stream_reaches_to_the_next_texture() {
        let reach = 0;
        let at = 5 * WINDOW + 0x3000;
        let limit = 6 * WINDOW + reach;
        let next = |n: Option<u64>| move |a: u64, l: u64| {
            assert_eq!((a, l), (at, limit));
            n
        };
        assert_eq!(
            stream_len(at, reach, next(Some(at + 0x2_0000))),
            Some(0x2_0000)
        );
        assert_eq!(
            stream_len(at, reach, next(Some(at + 0x100))),
            Some(64 << 10),
            "64 KiB minimum"
        );
        assert_eq!(stream_len(at, reach, next(None)), None);
        // Near cell end: 64 KiB floor is clamped at the cell limit.
        let near = 6 * WINDOW - 0x1000;
        assert_eq!(stream_len(near, 0, |_, l| Some(l - 0x800)), Some(0x1000));
        // Overflow guard near u64::MAX.
        assert_eq!(stream_len(u64::MAX - 0x100, reach, |_, _| Some(u64::MAX)), None);
    }

    #[test]
    fn find_stream_only_uses_bounded_ask_when_enabled_and_sub_cell_grid() {
        // Guard against calling D3D12 while still verifying the gating predicate
        // with TEST_STREAM_BOUND.
        let prev = TEST_STREAM_BOUND.replace(Some(false));
        assert!(!stream_bound());
        TEST_STREAM_BOUND.set(Some(true));
        assert!(stream_bound());
        TEST_STREAM_BOUND.set(prev);
    }

    #[test]
    fn find_stream_hits_registered_buffer_before_stream_bound_fallback() {
        // Place a small registered title buffer `B` (4 KiB) in a cell that also
        // contains a live texture 128 KiB ahead. With `STREAM_BOUND` and a
        // sub-cell grid active, `stream_len` returns 128 KiB (> B's length),
        // so `find_stream` must check `BUFFERS` with `len = 1` first rather
        // than passing the bounded length into `BUFFERS` and missing `B`.
        let start = 0x7100_0000u64;
        let len = 0x1000u64;
        let tex_start = (start + 0x2_0000) as usize;
        let buf_resource = 0xBEEF_0404usize;
        let tex_resource = 0xCAFE_0404usize;

        // SAFETY: dummy handle never dereferenced; test only checks `Arc::ptr_eq`.
        let dummy = unsafe { std::mem::transmute::<usize, ID3D12Resource>(8) };
        let expected = Arc::new(Shadow::new(dummy, std::ptr::null_mut(), 0, start, len));
        // Keep a forgotten ref so Drop never calls COM Release on the dummy handle.
        std::mem::forget(expected.clone());

        {
            let mut state = buffers();
            state.insert(buf_resource, start, len, true);
            state
                .map
                .get_mut(&(start, buf_resource))
                .expect("registered buffer entry")
                .shadow = Some(expected.clone());
        }
        crate::texture::test_live_add(tex_resource, tex_start);

        let prev_bound = TEST_STREAM_BOUND.replace(Some(true));
        let prev_window = TEST_WINDOW.replace(Some(256 << 10));

        let hit1 = find_stream(start + 0x100);
        let hit2 = find_stream(start + 0x100);

        TEST_WINDOW.set(prev_window);
        TEST_STREAM_BOUND.set(prev_bound);
        crate::texture::forget(tex_resource);
        let _ = buffers().remove(buf_resource, start);

        let hit1 = hit1.expect("find_stream must hit registered buffer B");
        let hit2 = hit2.expect("find_stream second call must hit FOUND cache for B");
        assert!(Arc::ptr_eq(&hit1, &expected));
        assert!(Arc::ptr_eq(&hit2, &expected));
    }
}
