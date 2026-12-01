//! Buffers of 64 KiB made ahead of the title's need for them.
//!
//! Every title buffer gets a copy of the host's, rounded up to 64 KiB, and with
//! `VICTORY_CARD_BUFFERS` a second one in the card's memory. Making one pair takes about
//! 0.8 ms (two committed resources, each waited for until its memory is there), and the title
//! asks for thousands in the frame a scene starts in: the first frame with a 3D scene of a new
//! game made 3,450 of them and stood for 2.8 s of its 4 s over them alone (run full1,
//! 2026-11-27, RTX 4070 SUPER + Ryzen 7 7800X3D), and while a scene streams in about a
//! thousand a second are made by the threads a frame waits for.
//!
//! A thread of low priority makes them while the title shows its logos and keeps some in
//! store afterwards (`VICTORY_BUFFERS_AHEAD=<n>`: that many at first, at most 1024 kept
//! afterwards; default 4096; `0`: none, every buffer is made when it is asked for, as before).
//! A buffer taken from here is what [`crate::host::Host::shared_buffer`] or
//! [`crate::host::Host::uav_buffer`] would have made then: new, zeroed, its memory there.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// The size of the buffers made ahead: what a title buffer of up to 64 KiB is rounded to.
pub(crate) const SIZE: u64 = 1 << 16;
const SLOT: u64 = SIZE;
const SHARED_SLOTS: usize = 256;
const SHARED_BLOCK: u64 = (SHARED_SLOTS as u64) * SLOT; // 16 MiB
const SHARED_MAX: u64 = 4 << 20; // 64 slots
const CARD_SLOTS: usize = 64;
const CARD_BLOCK: u64 = (CARD_SLOTS as u64) * SLOT; // 4 MiB
const CARD_MAX: u64 = 1 << 20; // 16 slots
const CARD_MAX_ACTIVE: usize = 2;
const REST_MS: u64 = 2500;
const SHARED_SPARES_NORMAL: usize = 2;

fn parse_buffer_pool(raw: Option<&str>) -> bool {
    raw.is_none_or(|v| v.trim() != "0")
}

/// Whether `shared_buffer` and `uav_buffer` sub-allocate from pooled 16 MiB / 4 MiB
/// `ID3D12Heap` blocks (`VICTORY_BUFFER_POOL=0` restores per-buffer committed resources).
fn buffer_pool_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_buffer_pool(std::env::var("VICTORY_BUFFER_POOL").ok().as_deref()))
}

fn buffer_desc(size: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    }
}

struct SharedBlock {
    id: u64,
    heap: Option<ID3D12Heap>,
    taken: [u64; 4],
    ever_used: [u64; 4],
    live: u16,
    resting: VecDeque<(u64, u16, u16)>,
}

// SAFETY: `ID3D12Heap` is free-threaded and only mutated under `SHARED_POOL`'s mutex.
unsafe impl Send for SharedBlock {}

impl SharedBlock {
    fn new(id: u64, heap: Option<ID3D12Heap>) -> Self {
        Self {
            id,
            heap,
            taken: [0; 4],
            ever_used: [0; 4],
            live: 0,
            resting: VecDeque::new(),
        }
    }

    fn range_bits(first: u16, count: u16, mut f: impl FnMut(usize, u64)) {
        let start = usize::from(first);
        let end = start.saturating_add(usize::from(count)).min(SHARED_SLOTS);
        if start >= end {
            return;
        }
        let first_word = start / 64;
        let last_word = (end - 1) / 64;
        for w in first_word..=last_word {
            let lo = if w == first_word { start & 63 } else { 0 };
            let hi = if w == last_word && (end & 63) != 0 { end & 63 } else { 64 };
            let mask = ((!0u64) << lo) & ((!0u64) >> (64 - hi));
            f(w, mask);
        }
    }

    fn mark_range(words: &mut [u64; 4], first: u16, count: u16) {
        Self::range_bits(first, count, |w, mask| words[w] |= mask);
    }

    fn clear_range(words: &mut [u64; 4], first: u16, count: u16) {
        Self::range_bits(first, count, |w, mask| words[w] &= !mask);
    }

    fn any_set(words: &[u64; 4], first: u16, count: u16) -> bool {
        let mut hit = false;
        Self::range_bits(first, count, |w, mask| hit |= (words[w] & mask) != 0);
        hit
    }

    fn find_run(&self, slots: u16) -> Option<u16> {
        let n = usize::from(slots);
        if n == 0 || n > SHARED_SLOTS {
            return None;
        }
        let mut run = 0usize;
        for (w, &word) in self.taken.iter().enumerate() {
            if word == 0 {
                let run_start = w * 64 - run;
                run += 64;
                if run >= n {
                    return Some(run_start as u16);
                }
            } else if word == u64::MAX {
                run = 0;
            } else {
                let tz = word.trailing_zeros() as usize;
                if run + tz >= n {
                    return Some((w * 64 - run) as u16);
                }
                if n <= 64 {
                    let mut free = (!word) & !((1u64 << tz) - 1);
                    while free != 0 {
                        let bit = free.trailing_zeros() as usize;
                        let len = (!(free >> bit)).trailing_zeros() as usize;
                        if len >= n {
                            return Some((w * 64 + bit) as u16);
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

    fn alloc_slots(&mut self, slots: u16) -> Option<(u16, bool)> {
        let first = self.find_run(slots)?;
        Self::mark_range(&mut self.taken, first, slots);
        let needs_zero = Self::any_set(&self.ever_used, first, slots);
        Self::mark_range(&mut self.ever_used, first, slots);
        self.live += 1;
        Some((first, needs_zero))
    }

    fn retire_rested(&mut self, now_ms: u64) {
        while let Some(&(freed_ms, first, count)) = self.resting.front() {
            if now_ms.saturating_sub(freed_ms) < REST_MS {
                break;
            }
            self.resting.pop_front();
            Self::clear_range(&mut self.taken, first, count);
        }
    }

    fn give(&mut self, first: u16, count: u16, now_ms: u64) {
        self.live = self.live.saturating_sub(1);
        self.resting.push_back((now_ms, first, count));
    }

    fn cancel(&mut self, first: u16, count: u16) {
        self.live = self.live.saturating_sub(1);
        Self::clear_range(&mut self.taken, first, count);
    }

    fn is_empty(&self) -> bool {
        self.live == 0 && self.resting.is_empty()
    }
}

struct SharedPool {
    next_id: u64,
    blocks: Vec<SharedBlock>,
}

impl SharedPool {
    const fn new() -> Self {
        Self {
            next_id: 1,
            blocks: Vec::new(),
        }
    }

    fn take(&mut self, slots: u16, now_ms: u64) -> Option<(u64, u16, ID3D12Heap, bool)> {
        // Retire rested slots and prefer non-empty blocks so truly idle heaps can drain and be trimmed.
        for block in &mut self.blocks {
            block.retire_rested(now_ms);
        }
        for empty_pass in [false, true] {
            for block in &mut self.blocks {
                if block.is_empty() != empty_pass {
                    continue;
                }
                if let Some((first, needs_zero)) = block.alloc_slots(slots) {
                    let heap = block.heap.clone()?;
                    return Some((block.id, first, heap, needs_zero));
                }
            }
        }
        None
    }

    fn insert(&mut self, heap: ID3D12Heap, slots: u16) -> (u64, u16) {
        let id = self.next_id;
        self.next_id += 1;
        let mut block = SharedBlock::new(id, Some(heap));
        let (first, _) = block
            .alloc_slots(slots)
            .expect("fresh shared block must fit requested slot run");
        self.blocks.push(block);
        (id, first)
    }

    fn give(&mut self, block_id: u64, first: u16, count: u16, now_ms: u64) {
        if let Some(block) = self.blocks.iter_mut().find(|b| b.id == block_id) {
            block.give(first, count, now_ms);
        }
    }

    fn cancel(&mut self, block_id: u64, first: u16, count: u16) {
        if let Some(block) = self.blocks.iter_mut().find(|b| b.id == block_id) {
            block.cancel(first, count);
        }
    }

    fn trim(&mut self, now_ms: u64, max_spares: usize) -> Vec<SharedBlock> {
        let mut empty = 0usize;
        let mut dropped = Vec::new();
        let mut i = 0;
        while i < self.blocks.len() {
            self.blocks[i].retire_rested(now_ms);
            if self.blocks[i].is_empty() {
                if empty >= max_spares {
                    dropped.push(self.blocks.swap_remove(i));
                    continue;
                }
                empty += 1;
            }
            i += 1;
        }
        dropped
    }
}

static SHARED_POOL: Mutex<SharedPool> = Mutex::new(SharedPool::new());
static POOL_STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
const STAT_SHARED_HEAPS: usize = 0;
const STAT_SHARED_BUFFERS: usize = 1;
const STAT_CARD_HEAPS: usize = 2;
const STAT_CARD_BUFFERS: usize = 3;

#[repr(C)]
struct SharedReclaim {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    block_id: u64,
    first_slot: u16,
    count: u16,
}

struct SharedReclaimMethods([*const (); 3]);
// SAFETY: function pointers only.
unsafe impl Sync for SharedReclaimMethods {}

static SHARED_RECLAIM_METHODS: SharedReclaimMethods = SharedReclaimMethods([
    shared_reclaim_query as *const (),
    shared_reclaim_add_ref as *const (),
    shared_reclaim_release as *const (),
]);

const SHARED_RECLAIM_KEY: GUID = GUID::from_u128(0x8c1e3a42_7d04_4f9b_a12e_94c51b0e3f21);
const CARD_HEAP_KEY: GUID = GUID::from_u128(0x3a91c804_5f12_4e87_9b63_d41720fa8e19);

unsafe extern "system" fn shared_reclaim_query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    const E_NOINTERFACE: HRESULT = HRESULT(0x8000_4002_u32 as i32);
    // SAFETY: COM query arguments follow D3D12's `SetPrivateDataInterface` contract.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            shared_reclaim_add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    E_NOINTERFACE
}

unsafe extern "system" fn shared_reclaim_add_ref(this: *mut c_void) -> u32 {
    // SAFETY: `this` stays alive while any COM reference remains.
    unsafe { (*this.cast::<SharedReclaim>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn shared_reclaim_release(this: *mut c_void) -> u32 {
    // SAFETY: last release reclaims the `Box` and returns its range to `SHARED_POOL`.
    unsafe {
        let left = (*this.cast::<SharedReclaim>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<SharedReclaim>());
            SHARED_POOL
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .give(gone.block_id, gone.first_slot, gone.count, crate::host::now_ms());
        }
        left
    }
}

fn attach_shared_reclaim(buffer: &ID3D12Resource, block_id: u64, first_slot: u16, count: u16) {
    let made = Box::into_raw(Box::new(SharedReclaim {
        methods: &SHARED_RECLAIM_METHODS.0,
        references: AtomicU32::new(1),
        block_id,
        first_slot,
        count,
    }));
    // SAFETY: `made` is a valid `IUnknown` COM object with refcount 1; `object` drops its
    // stack ref while `buffer` keeps one ref on success.
    unsafe {
        let object = IUnknown::from_raw(made.cast());
        if buffer.SetPrivateDataInterface(&SHARED_RECLAIM_KEY, &object).is_err() {
            // Never return the range if the destructor hook failed to attach.
            std::mem::forget(object);
        }
    }
}

fn note_pool_progress() {
    let sb = POOL_STATS[STAT_SHARED_BUFFERS].load(Ordering::Relaxed);
    let cb = POOL_STATS[STAT_CARD_BUFFERS].load(Ordering::Relaxed);
    let total = sb + cb;
    if total == 1 || total.is_multiple_of(2000) {
        tracing::info!(
            shared_buffers = sb,
            shared_heaps = POOL_STATS[STAT_SHARED_HEAPS].load(Ordering::Relaxed),
            card_buffers = cb,
            card_heaps = POOL_STATS[STAT_CARD_HEAPS].load(Ordering::Relaxed),
            "buffer pools served placed resources without per-buffer MakeResident/mapped stalls"
        );
    }
}

/// Sub-allocates a CPU-visible `WRITE_BACK` `L0` buffer of `size` bytes inside a 16 MiB
/// pooled `ID3D12Heap`, returning `None` to fall back to a committed buffer when outside cap
/// or disabled (`VICTORY_BUFFER_POOL=0`).
pub(crate) fn alloc_pooled_shared(host: &crate::host::Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    if !buffer_pool_on() || size == 0 || size > SHARED_MAX {
        return None;
    }
    let slots = size.div_ceil(SLOT) as u16;
    let now_ms = crate::host::now_ms();
    let existing = {
        let mut pool = SHARED_POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.take(slots, now_ms)
    };
    let (block_id, first_slot, heap, needs_zero) = match existing {
        Some(found) => found,
        None => {
            let desc = D3D12_HEAP_DESC {
                SizeInBytes: SHARED_BLOCK,
                Properties: D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_CUSTOM,
                    CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                    MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                    ..Default::default()
                },
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | crate::host::buffer_not_resident(),
            };
            let mut heap: Option<ID3D12Heap> = None;
            // SAFETY: plain heap creation + residency sync once per 16 MiB block.
            let made_heap = unsafe { host.device.CreateHeap(&desc, &mut heap) }.and_then(|()| {
                let h = heap.as_ref().ok_or_else(windows::core::Error::empty)?;
                crate::host::buffer_resident(&host.device, h)?;
                crate::host::buffer_mapped(&host.device)?;
                Ok(())
            });
            let Ok(()) = made_heap else {
                return None;
            };
            let heap = heap?;
            POOL_STATS[STAT_SHARED_HEAPS].fetch_add(1, Ordering::Relaxed);
            let (block_id, first_slot) = {
                let mut pool = SHARED_POOL.lock().unwrap_or_else(|e| e.into_inner());
                pool.insert(heap.clone(), slots)
            };
            (block_id, first_slot, heap, false)
        }
    };
    let offset = u64::from(first_slot) * SLOT;
    let desc = buffer_desc(size);
    let mut buffer: Option<ID3D12Resource> = None;
    let mut data = std::ptr::null_mut();
    // SAFETY: `offset..offset + slots*SLOT` lies exclusively inside `heap` and is 64 KiB aligned.
    let made = unsafe {
        host.device
            .CreatePlacedResource(&heap, offset, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer)
            .and_then(|()| {
                let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                b.Map(0, None, Some(&mut data))
            })
    };
    match (made, buffer) {
        (Ok(()), Some(b)) => {
            if needs_zero {
                // SAFETY: `b` mapped `[0..size.max(1))` in write-back CPU memory.
                unsafe { std::ptr::write_bytes(data.cast::<u8>(), 0, size.max(1) as usize) };
            }
            attach_shared_reclaim(&b, block_id, first_slot, slots);
            POOL_STATS[STAT_SHARED_BUFFERS].fetch_add(1, Ordering::Relaxed);
            note_pool_progress();
            Some((b, data.cast()))
        }
        _ => {
            SHARED_POOL
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .cancel(block_id, first_slot, slots);
            None
        }
    }
}

struct CardBumpPool {
    active: Vec<(ID3D12Heap, u16)>,
}

// SAFETY: `ID3D12Heap` is free-threaded; entries are accessed only under `CARD_POOL`.
unsafe impl Send for CardBumpPool {}

impl CardBumpPool {
    const fn new() -> Self {
        Self { active: Vec::new() }
    }

    fn take(&mut self, slots: u16) -> Option<(ID3D12Heap, u16)> {
        for (heap, next) in &mut self.active {
            if *next + slots <= CARD_SLOTS as u16 {
                let first = *next;
                *next += slots;
                return Some((heap.clone(), first));
            }
        }
        None
    }

    fn has_room(&self, slots: u16) -> bool {
        self.active.iter().any(|(_, next)| *next + slots <= CARD_SLOTS as u16)
    }

    fn install(&mut self, heap: ID3D12Heap, taken_slots: u16) {
        if self.active.len() >= CARD_MAX_ACTIVE
            && let Some((idx, _)) = self.active.iter().enumerate().max_by_key(|(_, (_, next))| *next)
        {
            self.active.swap_remove(idx);
        }
        self.active.push((heap, taken_slots));
    }
}

static CARD_POOL: Mutex<CardBumpPool> = Mutex::new(CardBumpPool::new());

/// Sub-allocates a device-local UAV buffer of `size` bytes inside a zero-initialized 4 MiB
/// `ID3D12Heap`, attaching the heap to each placed resource so the heap frees automatically
/// when the last buffer placed on it drops.
pub(crate) fn alloc_pooled_card(host: &crate::host::Host, size: u64) -> Option<ID3D12Resource> {
    if !buffer_pool_on() || size == 0 || size > CARD_MAX {
        return None;
    }
    let slots = size.div_ceil(SLOT) as u16;
    let existing = CARD_POOL.lock().unwrap_or_else(|e| e.into_inner()).take(slots);
    let (heap, first_slot) = match existing {
        Some(found) => found,
        None => {
            let desc = D3D12_HEAP_DESC {
                SizeInBytes: CARD_BLOCK,
                Properties: D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                },
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | crate::host::buffer_not_resident(),
            };
            let mut heap: Option<ID3D12Heap> = None;
            // SAFETY: plain heap creation (zero-initialized by D3D12) + residency sync once per 64 slots.
            let made_heap = unsafe { host.device.CreateHeap(&desc, &mut heap) }.and_then(|()| {
                let h = heap.as_ref().ok_or_else(windows::core::Error::empty)?;
                if crate::host::wait_resident_buffers() {
                    crate::host::resident_soon(&host.device, h, true)?;
                }
                Ok(())
            });
            let Ok(()) = made_heap else {
                return None;
            };
            let heap = heap?;
            POOL_STATS[STAT_CARD_HEAPS].fetch_add(1, Ordering::Relaxed);
            CARD_POOL.lock().unwrap_or_else(|e| e.into_inner()).install(heap.clone(), slots);
            (heap, 0)
        }
    };
    let offset = u64::from(first_slot) * SLOT;
    let desc = buffer_desc(size);
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: disjoint 64 KiB-aligned slot inside `heap`; `heap_unk` keeps `heap` alive until `b` drops.
    let made = unsafe {
        host.device
            .CreatePlacedResource(&heap, offset, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer)
    };
    let (Ok(()), Some(b)) = (made, buffer) else {
        return None;
    };
    let Ok(heap_unk) = heap.cast::<IUnknown>() else {
        return None;
    };
    // SAFETY: `b` holds a direct reference to `heap_unk` until `b` is destroyed.
    if unsafe { b.SetPrivateDataInterface(&CARD_HEAP_KEY, &heap_unk) }.is_err() {
        return None;
    }
    POOL_STATS[STAT_CARD_BUFFERS].fetch_add(1, Ordering::Relaxed);
    note_pool_progress();
    Some(b)
}

fn trim_shared_pool(pressured: bool, critical: bool) {
    let max_spares = if pressured || critical { 0 } else { SHARED_SPARES_NORMAL };
    let now_ms = crate::host::now_ms();
    let dropped = SHARED_POOL
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .trim(now_ms, max_spares);
    drop(dropped);
}

/// Kept in store once the first lot is made.
const KEPT: usize = 1024;

/// A buffer the CPU maps, and where.
struct Shared(ID3D12Resource, usize);

// SAFETY: D3D12 objects are free-threaded; the address is of the buffer's own mapping, which
// lives as long as it does.
unsafe impl Send for Shared {}

struct Card(ID3D12Resource);

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Card {}

static SHARED: Mutex<Vec<Shared>> = Mutex::new(Vec::new());
static CARD: Mutex<Vec<Card>> = Mutex::new(Vec::new());
/// Whether the title's buffers get a side in the card's memory (seen by `crate::shadow`).
static CARD_WANTED: AtomicBool = AtomicBool::new(false);
/// Taken from the store: buffers the CPU maps, buffers on the card.
static TAKEN: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];

fn first() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_BUFFERS_AHEAD").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(4096).min(16384)
    })
}

/// Starts the thread that makes the buffers, once. Called when the first title buffer of any
/// size gets a copy in the card's memory ([`want_card`]), which is in a run's first second:
/// the store is full long before the first frame with a scene (started at the first buffer of
/// [`SIZE`], as until run v1q of 2026-11-27, it was 46 s into the run and 2 s before that
/// frame: 1,806 of its 3,674 buffers were still made when asked for).
///
/// Not at the first buffer of ours of any kind: the tools make such buffers too, and `victory
/// warm` starts a process for every 40 pipelines. With 4,096 buffers made in each of them it
/// compiled 18 pipelines a second in place of 350 (2026-11-27, 88,604 pipelines).
pub(crate) fn start() {
    if first() == 0 {
        return;
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        if std::thread::Builder::new().name("victory-ahead".into()).spawn(fill).is_err() {
            tracing::warn!("no thread for the buffers made ahead: each is made when it is asked for");
        }
    });
}

/// Says that the title's buffers get a side in the card's memory, so such buffers are made
/// ahead from now on.
pub(crate) fn want_card() {
    CARD_WANTED.store(true, Ordering::Relaxed);
    start();
}

/// A buffer of [`SIZE`] the CPU maps, if one is in store.
pub(crate) fn shared() -> Option<(ID3D12Resource, *mut u8)> {
    if first() == 0 {
        return None;
    }
    let made = SHARED.lock().unwrap_or_else(|e| e.into_inner()).pop()?;
    TAKEN[0].fetch_add(1, Ordering::Relaxed);
    Some((made.0, made.1 as *mut u8))
}

/// A buffer of [`SIZE`] in the card's memory, if one is in store. Asking says that the
/// title's buffers get such a side, so they are made ahead from now on.
pub(crate) fn card() -> Option<ID3D12Resource> {
    if first() == 0 {
        return None;
    }
    CARD_WANTED.store(true, Ordering::Relaxed);
    let made = CARD.lock().unwrap_or_else(|e| e.into_inner()).pop()?;
    TAKEN[1].fetch_add(1, Ordering::Relaxed);
    Some(made.0)
}

/// A buffer of [`SIZE`] in the card's memory, if [`CARD_WANTED`] is already set and one is
/// in store. Never starts [`fill`], so tools do not spawn the background allocator.
pub(crate) fn card_if_ready() -> Option<ID3D12Resource> {
    if first() == 0 || !CARD_WANTED.load(Ordering::Relaxed) {
        return None;
    }
    let made = CARD.lock().unwrap_or_else(|e| e.into_inner()).pop()?;
    TAKEN[1].fetch_add(1, Ordering::Relaxed);
    Some(made.0)
}

// A failing speculative allocation must not turn the refill worker into a
// tight retry loop. Keep the CPU-visible and card-local lanes independent.
const RETRY_DELAY: Duration = Duration::from_millis(50);
const SHARED_PRESSURE_FLOOR: usize = 64;

fn should_refill_shared(shared: usize, want: usize, pressured: bool, critical: bool) -> bool {
    !pressured && !critical && shared < want
}

fn shared_trim_len(len: usize, pressured: bool, critical: bool) -> usize {
    if critical {
        0
    } else if pressured {
        len.min(SHARED_PRESSURE_FLOOR)
    } else {
        len
    }
}

#[derive(Default)]
struct RetryGate(Option<Instant>);

impl RetryGate {
    fn ready(&self, needed: bool, now: Instant) -> bool {
        needed && self.0.is_none_or(|at| now >= at)
    }

    fn completed(&mut self, now: Instant, success: bool) {
        self.0 = if success { None } else { Some(now + RETRY_DELAY) };
    }
}

fn fill() {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
        // SAFETY: this thread's own priority.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
    }
    // (The first buffer may be asked for while the host is still being set up.)
    let mut waited = 0;
    let host = loop {
        if let Some(host) = crate::host::host() {
            break host;
        }
        waited += 1;
        if waited > 1200 {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    };
    let began = std::time::Instant::now();
    let mut want = first();
    let mut said = false;
    let mut shared_retry = RetryGate::default();
    let mut card_retry = RetryGate::default();
    loop {
        let pressured = crate::residency::pressured();
        let critical = crate::residency::critical_commit();
        trim_shared_pool(pressured, critical);
        let shared = {
            let mut pool = SHARED.lock().unwrap_or_else(|e| e.into_inner());
            let target = shared_trim_len(pool.len(), pressured, critical);
            let dropped = if target < pool.len() {
                pool.drain(target..).collect()
            } else {
                Vec::new()
            };
            let len = pool.len();
            drop(pool);
            drop(dropped);
            len
        };
        let card = CARD.lock().unwrap_or_else(|e| e.into_inner()).len();
        let card_wanted = CARD_WANTED.load(Ordering::Relaxed);
        let card_reserve = if buffer_pool_on() && !CARD_POOL.lock().unwrap_or_else(|e| e.into_inner()).has_room(1) {
            CARD_BLOCK
        } else {
            SIZE
        };
        // On the card only while it has room to spare: a store there must not take what
        // textures need (seven tenths of the budget; the title's own copies stop at eight).
        let card_room = card_wanted
            && host.video_memory().is_none_or(|[budget, used, ..]| used + card_reserve <= budget / 100 * 70);
        let (more_shared, more_card) = (
            should_refill_shared(shared, want, pressured, critical),
            card < want && card_room,
        );
        if !more_shared && !more_card {
            if !said && shared >= want && (card >= want || !card_room) && card_wanted {
                said = true;
                tracing::info!(
                    "buffers of 64 KiB made ahead (VICTORY_BUFFERS_AHEAD={}): {} the CPU maps, {} on the card, in store {:.1} s after \
                     the first title buffer got its copy on the card; taken meanwhile {} and {}; from now on {} are kept",
                    first(),
                    shared,
                    card,
                    began.elapsed().as_secs_f64(),
                    TAKEN[0].load(Ordering::Relaxed),
                    TAKEN[1].load(Ordering::Relaxed),
                    first().min(KEPT)
                );
                want = first().min(KEPT);
            }
            std::thread::sleep(std::time::Duration::from_millis(if said { 20 } else { 50 }));
            continue;
        }
        let try_shared = shared_retry.ready(more_shared, Instant::now());
        if try_shared {
            let made = host.shared_buffer_now(SIZE);
            shared_retry.completed(Instant::now(), made.is_some());
            if let Some((buffer, data)) = made {
                SHARED.lock().unwrap_or_else(|e| e.into_inner()).push(Shared(buffer, data as usize));
            }
        }
        let try_card = card_retry.ready(more_card, Instant::now());
        if try_card {
            let made = host.uav_buffer_resident_now(SIZE);
            card_retry.completed(Instant::now(), made.is_some());
            if let Some(buffer) = made {
                CARD.lock().unwrap_or_else(|e| e.into_inner()).push(Card(buffer));
            }
        }
        if !try_shared && !try_card {
            // Work is wanted, but every eligible lane is cooling down.
            // Sleep instead of polling memory budgets and locks in a spin.
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_refills_are_rate_limited_and_success_clears_the_gate() {
        let start = Instant::now();
        let mut gate = RetryGate::default();
        let mut calls = 0;
        // Deterministic virtual time; no sleeps or GPU needed.
        for ms in 0..1000 {
            let now = start + Duration::from_millis(ms);
            if gate.ready(true, now) {
                calls += 1;
                gate.completed(now, false);
            }
        }
        assert_eq!(calls, 20);
        let now = start + Duration::from_secs(1);
        assert!(gate.ready(true, now));
        gate.completed(now, true);
        assert!(gate.ready(true, now));
        assert!(!gate.ready(false, now));
    }

    #[test]
    fn failing_one_refill_lane_does_not_throttle_the_other() {
        let start = Instant::now();
        let mut shared = RetryGate::default();
        let mut card = RetryGate::default();
        shared.completed(start, false);
        let before = start + RETRY_DELAY - Duration::from_millis(1);
        assert!(!shared.ready(true, before));
        for _ in 0..400 {
            assert!(card.ready(true, before));
            card.completed(before, true);
        }
        assert!(shared.ready(true, start + RETRY_DELAY));
        card.completed(start + RETRY_DELAY, false);
        assert!(!card.ready(true, start + RETRY_DELAY));
        assert!(shared.ready(true, start + RETRY_DELAY));
    }

    #[test]
    fn card_if_ready_stays_inert_without_starting_ahead_thread() {
        if !CARD_WANTED.load(Ordering::Relaxed) {
            assert!(card_if_ready().is_none());
            assert!(!CARD_WANTED.load(Ordering::Relaxed));
        }
    }

    #[test]
    fn shared_refill_pauses_and_trims_under_host_pressure() {
        assert!(should_refill_shared(10, 64, false, false));
        assert!(!should_refill_shared(64, 64, false, false));
        assert!(!should_refill_shared(10, 64, true, false));
        assert!(!should_refill_shared(10, 64, false, true));

        assert_eq!(shared_trim_len(1024, false, false), 1024);
        assert_eq!(shared_trim_len(1024, true, false), SHARED_PRESSURE_FLOOR);
        assert_eq!(shared_trim_len(32, true, false), 32);
        assert_eq!(shared_trim_len(1024, false, true), 0);
        assert_eq!(shared_trim_len(1024, true, true), 0);
    }

    #[test]
    fn shared_block_bitset_alloc_rest_recycle_and_empty_trim() {
        let mut block = SharedBlock::new(1, None);
        assert!(block.is_empty());

        // Word-boundary allocations across all 4 u64 words (256 slots total).
        let (f0, z0) = block.alloc_slots(63).unwrap();
        let (f1, z1) = block.alloc_slots(2).unwrap();
        let (f2, z2) = block.alloc_slots(64).unwrap();
        let (f3, z3) = block.alloc_slots(64).unwrap();
        let (f4, z4) = block.alloc_slots(63).unwrap();
        assert_eq!((f0, f1, f2, f3, f4), (0, 63, 65, 129, 193));
        assert!(!(z0 || z1 || z2 || z3 || z4), "virgin slots must skip zeroing");
        assert!(block.alloc_slots(1).is_none());

        // Returning slots must wait REST_MS before reuse.
        block.give(f1, 2, 1_000);
        block.retire_rested(1_000 + REST_MS - 1);
        assert!(block.alloc_slots(1).is_none());
        block.retire_rested(1_000 + REST_MS);
        let (recycled, needs_zero) = block.alloc_slots(2).unwrap();
        assert_eq!(recycled, 63);
        assert!(needs_zero, "recycled slot must be zeroed before reuse");

        // Cancel immediately returns an unused slot without waiting REST_MS.
        block.cancel(recycled, 2);
        let (reused, needs_zero_2) = block.alloc_slots(2).unwrap();
        assert_eq!(reused, 63);
        assert!(needs_zero_2);
        assert!(!block.is_empty());

        // Retiring every allocation empties the block cleanly.
        for (first, count) in [(0, 63), (63, 2), (65, 64), (129, 64), (193, 63)] {
            block.give(first, count, 10_000);
        }
        assert!(!block.is_empty());
        block.retire_rested(10_000 + REST_MS);
        assert!(block.is_empty());
    }

    #[test]
    fn pooled_shared_and_card_buffers_pass_d3d12_lifecycle_and_zero_on_recycle() {
        assert!(parse_buffer_pool(None));
        assert!(parse_buffer_pool(Some("1")));
        assert!(!parse_buffer_pool(Some("0")));

        let Some(host) = crate::host::host() else {
            return; // no host GPU
        };
        // Fill one full 16 MiB shared block with 64 * 256 KiB allocations, write sentinel bytes,
        // drop them, retire past REST_MS, and confirm reallocated buffers are cleanly zeroed.
        let mut ptrs = Vec::new();
        let before_heaps = POOL_STATS[STAT_SHARED_HEAPS].load(Ordering::Relaxed);
        for _ in 0..64 {
            let (buf, data) = alloc_pooled_shared(&host, 256 << 10).expect("pooled shared 256 KiB");
            // SAFETY: valid 256 KiB write-back mapping.
            unsafe {
                std::ptr::write_bytes(data, 0xA5, 256 << 10);
            }
            ptrs.push(buf);
        }
        assert_eq!(POOL_STATS[STAT_SHARED_HEAPS].load(Ordering::Relaxed), before_heaps + 1);
        drop(ptrs);

        // Advance retire timestamp past REST_MS to recycle all slots immediately under test.
        {
            let mut pool = SHARED_POOL.lock().unwrap_or_else(|e| e.into_inner());
            for block in &mut pool.blocks {
                block.retire_rested(u64::MAX);
            }
        }
        for _ in 0..4 {
            let (buf, data) = alloc_pooled_shared(&host, 256 << 10).expect("recycled shared 256 KiB");
            // SAFETY: valid 256 KiB write-back mapping.
            let slice = unsafe { std::slice::from_raw_parts(data, 256 << 10) };
            assert!(slice.iter().all(|&b| b == 0), "recycled pooled buffer must be zeroed");
            drop(buf);
        }

        // Allocate 70 x 64 KiB card buffers (> 1 x 4 MiB heap = 64 slots) to exercise heap rotation & drop.
        let before_card_heaps = POOL_STATS[STAT_CARD_HEAPS].load(Ordering::Relaxed);
        let mut cards = Vec::new();
        for _ in 0..70 {
            cards.push(alloc_pooled_card(&host, SIZE).expect("pooled card 64 KiB"));
        }
        assert!(POOL_STATS[STAT_CARD_HEAPS].load(Ordering::Relaxed) >= before_card_heaps + 2);
        drop(cards);
    }
}
