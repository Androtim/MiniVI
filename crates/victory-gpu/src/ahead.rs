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

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// The size of the buffers made ahead: what a title buffer of up to 64 KiB is rounded to.
pub(crate) const SIZE: u64 = 1 << 16;
const SLOT: u64 = SIZE;
const POOL_SLOTS: usize = 64;
const SHARED_BLOCK: u64 = (POOL_SLOTS as u64) * SLOT; // 4 MiB
const SHARED_MAX: u64 = 4 << 20; // 64 slots
const CARD_BLOCK: u64 = (POOL_SLOTS as u64) * SLOT; // 4 MiB
const CARD_MAX: u64 = 1 << 20; // 16 slots
const REST_MS: u64 = 500;
const SHARED_SPARES_NORMAL: usize = 1;
const CARD_SPARES_NORMAL: usize = 1;
const SMALL_VRAM_BUDGET: u64 = 12 << 30;
const SMALL_FIRST: usize = 1024;
const SMALL_KEPT: usize = 256;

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

#[derive(Clone, Copy)]
struct Resting {
    fence: u64,
    freed_ms: u64,
    first: u16,
    count: u16,
}

fn rest_elapsed(freed_ms: u64, now_ms: u64) -> bool {
    now_ms.saturating_sub(freed_ms) >= REST_MS
}

fn card_slot_ready(fence: u64, freed_ms: u64, finished: u64, now_ms: u64) -> bool {
    fence <= finished && rest_elapsed(freed_ms, now_ms)
}

struct HeapBlock {
    id: u64,
    heap: Option<ID3D12Heap>,
    taken: u64,
    ever_used: u64,
    live: u16,
    resting: Vec<Resting>,
}

// SAFETY: `ID3D12Heap` is free-threaded and only mutated under its pool's mutex.
unsafe impl Send for HeapBlock {}

impl HeapBlock {
    fn new(id: u64, heap: Option<ID3D12Heap>) -> Self {
        Self {
            id,
            heap,
            taken: 0,
            ever_used: 0,
            live: 0,
            resting: Vec::new(),
        }
    }

    fn range_mask(first: u16, count: u16) -> u64 {
        let start = usize::from(first);
        let n = usize::from(count).min(POOL_SLOTS.saturating_sub(start));
        if n == 0 {
            return 0;
        }
        let bits = if n >= 64 { u64::MAX } else { (1u64 << n) - 1 };
        bits << start
    }

    fn find_run_in(mut free: u64, slots: u16) -> Option<u16> {
        let n = usize::from(slots);
        if n == 0 || n > POOL_SLOTS {
            return None;
        }
        let max_start = POOL_SLOTS - n;
        while free != 0 {
            let first = free.trailing_zeros() as usize;
            if first > max_start {
                break;
            }
            let avail = (!(free >> first)).trailing_zeros() as usize;
            if avail >= n {
                return Some(first as u16);
            }
            let skip = first + avail + 1;
            if skip >= 64 {
                break;
            }
            free &= u64::MAX << skip;
        }
        None
    }

    fn find_run(&self, slots: u16) -> Option<u16> {
        Self::find_run_in(!self.taken, slots)
    }

    fn alloc_slots(&mut self, slots: u16) -> Option<(u16, bool)> {
        // Prefer virgin runs inside the block so reused default-heap slots avoid GPU zeroing until needed.
        let first = Self::find_run_in(!self.taken & !self.ever_used, slots)
            .or_else(|| Self::find_run_in(!self.taken, slots))?;
        let mask = Self::range_mask(first, slots);
        self.taken |= mask;
        let needs_zero = (self.ever_used & mask) != 0;
        self.ever_used |= mask;
        self.live += 1;
        Some((first, needs_zero))
    }

    fn retire_with(&mut self, ready: impl Fn(u64, u64) -> bool) {
        let mut i = 0;
        while i < self.resting.len() {
            let entry = self.resting[i];
            if ready(entry.fence, entry.freed_ms) {
                self.resting.swap_remove(i);
                self.taken &= !Self::range_mask(entry.first, entry.count);
            } else {
                i += 1;
            }
        }
    }

    fn retire_rested(&mut self, now_ms: u64) {
        self.retire_with(|_, freed_ms| rest_elapsed(freed_ms, now_ms));
    }

    fn retire_fenced(&mut self, finished: u64, now_ms: u64) {
        self.retire_with(|fence, freed_ms| card_slot_ready(fence, freed_ms, finished, now_ms));
    }

    fn give(&mut self, first: u16, count: u16, fence: u64, freed_ms: u64) {
        self.live = self.live.saturating_sub(1);
        self.resting.push(Resting {
            fence,
            freed_ms,
            first,
            count,
        });
    }

    fn cancel(&mut self, first: u16, count: u16) {
        self.live = self.live.saturating_sub(1);
        self.taken &= !Self::range_mask(first, count);
    }

    fn is_empty(&self) -> bool {
        self.live == 0 && self.resting.is_empty()
    }
}

struct HeapPool {
    next_id: u64,
    blocks: Vec<HeapBlock>,
}

impl HeapPool {
    const fn new() -> Self {
        Self {
            next_id: 1,
            blocks: Vec::new(),
        }
    }

    fn take_slot_with(
        &mut self,
        slots: u16,
        require_heap: bool,
        ready: impl Fn(u64, u64) -> bool,
    ) -> Option<(u64, u16, Option<ID3D12Heap>, bool)> {
        // Retire ready slots and prefer non-empty blocks so truly idle heaps can drain and be trimmed.
        for block in &mut self.blocks {
            block.retire_with(&ready);
        }
        for empty_pass in [false, true] {
            for block in &mut self.blocks {
                if block.is_empty() != empty_pass || (require_heap && block.heap.is_none()) {
                    continue;
                }
                if let Some((first, needs_zero)) = block.alloc_slots(slots) {
                    return Some((block.id, first, block.heap.clone(), needs_zero));
                }
            }
        }
        None
    }

    fn take(&mut self, slots: u16, now_ms: u64) -> Option<(u64, u16, ID3D12Heap, bool)> {
        let (id, first, heap, needs_zero) =
            self.take_slot_with(slots, true, |_, freed_ms| rest_elapsed(freed_ms, now_ms))?;
        Some((id, first, heap?, needs_zero))
    }

    fn take_fenced(&mut self, slots: u16, finished: u64, now_ms: u64) -> Option<(u64, u16, ID3D12Heap, bool)> {
        let (id, first, heap, needs_zero) = self.take_slot_with(slots, true, |fence, freed_ms| {
            card_slot_ready(fence, freed_ms, finished, now_ms)
        })?;
        Some((id, first, heap?, needs_zero))
    }

    fn has_room_fenced(&mut self, slots: u16, finished: u64, now_ms: u64) -> bool {
        for block in &mut self.blocks {
            block.retire_fenced(finished, now_ms);
        }
        self.blocks.iter().any(|b| b.find_run(slots).is_some())
    }

    fn insert_block(&mut self, heap: Option<ID3D12Heap>, slots: u16) -> (u64, u16) {
        let id = self.next_id;
        self.next_id += 1;
        let mut block = HeapBlock::new(id, heap);
        let (first, _) = block
            .alloc_slots(slots)
            .expect("fresh pooled block must fit requested slot run");
        self.blocks.push(block);
        (id, first)
    }

    fn insert(&mut self, heap: ID3D12Heap, slots: u16) -> (u64, u16) {
        self.insert_block(Some(heap), slots)
    }

    fn give(&mut self, block_id: u64, first: u16, count: u16, fence: u64, freed_ms: u64) {
        if let Some(block) = self.blocks.iter_mut().find(|b| b.id == block_id) {
            block.give(first, count, fence, freed_ms);
        }
    }

    fn cancel(&mut self, block_id: u64, first: u16, count: u16) {
        if let Some(block) = self.blocks.iter_mut().find(|b| b.id == block_id) {
            block.cancel(first, count);
        }
    }

    fn trim_with(&mut self, max_spares: usize, ready: impl Fn(u64, u64) -> bool) -> Vec<HeapBlock> {
        let mut empty = 0usize;
        let mut dropped = Vec::new();
        let mut i = 0;
        while i < self.blocks.len() {
            self.blocks[i].retire_with(&ready);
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

    fn trim(&mut self, now_ms: u64, max_spares: usize) -> Vec<HeapBlock> {
        self.trim_with(max_spares, |_, freed_ms| rest_elapsed(freed_ms, now_ms))
    }

    fn trim_fenced(&mut self, finished: u64, now_ms: u64, max_spares: usize) -> Vec<HeapBlock> {
        self.trim_with(max_spares, |fence, freed_ms| {
            card_slot_ready(fence, freed_ms, finished, now_ms)
        })
    }
}

static SHARED_SMALL_POOL: Mutex<HeapPool> = Mutex::new(HeapPool::new());
static SHARED_LARGE_POOL: Mutex<HeapPool> = Mutex::new(HeapPool::new());
static CARD_POOL: Mutex<HeapPool> = Mutex::new(HeapPool::new());
static CARD_CREATE: Mutex<()> = Mutex::new(());

fn shared_pool_for(large: bool) -> &'static Mutex<HeapPool> {
    if large { &SHARED_LARGE_POOL } else { &SHARED_SMALL_POOL }
}

static POOL_STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
const STAT_SHARED_HEAPS: usize = 0;
const STAT_SHARED_BUFFERS: usize = 1;
const STAT_CARD_HEAPS: usize = 2;
const STAT_CARD_BUFFERS: usize = 3;

#[derive(Clone, Copy)]
enum PoolTarget {
    SharedSmall,
    SharedLarge,
    Card,
}

#[repr(C)]
struct PoolReclaim {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    target: PoolTarget,
    block_id: u64,
    first_slot: u16,
    count: u16,
}

struct PoolReclaimMethods([*const (); 3]);
// SAFETY: function pointers only.
unsafe impl Sync for PoolReclaimMethods {}

static POOL_RECLAIM_METHODS: PoolReclaimMethods = PoolReclaimMethods([
    pool_reclaim_query as *const (),
    pool_reclaim_add_ref as *const (),
    pool_reclaim_release as *const (),
]);

const SHARED_RECLAIM_KEY: GUID = GUID::from_u128(0x8c1e3a42_7d04_4f9b_a12e_94c51b0e3f21);
const CARD_RECLAIM_KEY: GUID = GUID::from_u128(0x3a91c804_5f12_4e87_9b63_d41720fa8e19);

fn card_retire_fence_of(started: u64, queued: u64, bury_lag: u64) -> u64 {
    started.saturating_add(queued).saturating_add(bury_lag.max(1))
}

/// Reads `queue::queued` before `host::submissions().0` so a concurrent submit worker
/// advancing `STARTED` before decrementing `QUEUED` cannot under-count in-flight work.
/// Adds `bury_lag.max(1)` so thin-mode folded batches and idle/recorded lists retain
/// a fence margin alongside the `REST_MS` rest window.
fn card_retire_fence() -> u64 {
    let queued = crate::queue::queued();
    let (started, _) = crate::host::submissions();
    card_retire_fence_of(started, queued, crate::host::bury_lag())
}

fn card_finished_fence() -> u64 {
    crate::host::submissions().1
}

unsafe extern "system" fn pool_reclaim_query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    const E_NOINTERFACE: HRESULT = HRESULT(0x8000_4002_u32 as i32);
    // SAFETY: COM query arguments follow D3D12's `SetPrivateDataInterface` contract.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            pool_reclaim_add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    E_NOINTERFACE
}

unsafe extern "system" fn pool_reclaim_add_ref(this: *mut c_void) -> u32 {
    // SAFETY: `this` stays alive while any COM reference remains.
    unsafe { (*this.cast::<PoolReclaim>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn pool_reclaim_release(this: *mut c_void) -> u32 {
    // SAFETY: last release reclaims the `Box` and returns its range to the matching pool.
    unsafe {
        let left = (*this.cast::<PoolReclaim>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<PoolReclaim>());
            match gone.target {
                PoolTarget::SharedSmall => {
                    let now = crate::host::now_ms();
                    SHARED_SMALL_POOL
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .give(gone.block_id, gone.first_slot, gone.count, 0, now);
                }
                PoolTarget::SharedLarge => {
                    let now = crate::host::now_ms();
                    SHARED_LARGE_POOL
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .give(gone.block_id, gone.first_slot, gone.count, 0, now);
                }
                PoolTarget::Card => {
                    let fence = card_retire_fence();
                    let now = crate::host::now_ms();
                    CARD_POOL
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .give(gone.block_id, gone.first_slot, gone.count, fence, now);
                }
            }
        }
        left
    }
}

fn attach_pool_reclaim(
    buffer: &ID3D12Resource,
    key: &GUID,
    target: PoolTarget,
    block_id: u64,
    first_slot: u16,
    count: u16,
) -> bool {
    let made = Box::into_raw(Box::new(PoolReclaim {
        methods: &POOL_RECLAIM_METHODS.0,
        references: AtomicU32::new(1),
        target,
        block_id,
        first_slot,
        count,
    }));
    // SAFETY: `made` is a valid `IUnknown` COM object with refcount 1; `object` drops its
    // stack ref while `buffer` keeps one ref on success.
    unsafe {
        let object = IUnknown::from_raw(made.cast());
        if buffer.SetPrivateDataInterface(key, &object).is_err() {
            // Reclaim raw allocation directly without invoking `pool_reclaim_release` / `give`.
            std::mem::forget(object);
            drop(Box::from_raw(made));
            return false;
        }
    }
    true
}

fn live_shared_heaps() -> usize {
    let small = SHARED_SMALL_POOL.lock().unwrap_or_else(|e| e.into_inner()).blocks.len();
    let large = SHARED_LARGE_POOL.lock().unwrap_or_else(|e| e.into_inner()).blocks.len();
    small + large
}

fn live_card_heaps() -> usize {
    CARD_POOL.lock().unwrap_or_else(|e| e.into_inner()).blocks.len()
}

fn note_pool_progress() {
    let sb = POOL_STATS[STAT_SHARED_BUFFERS].load(Ordering::Relaxed);
    let cb = POOL_STATS[STAT_CARD_BUFFERS].load(Ordering::Relaxed);
    let total = sb + cb;
    if total == 1 || total.is_multiple_of(2000) {
        tracing::info!(
            shared_buffers = sb,
            shared_heaps = POOL_STATS[STAT_SHARED_HEAPS].load(Ordering::Relaxed),
            live_shared_heaps = live_shared_heaps(),
            card_buffers = cb,
            card_heaps = POOL_STATS[STAT_CARD_HEAPS].load(Ordering::Relaxed),
            live_card_heaps = live_card_heaps(),
            "buffer pools served placed resources without per-buffer MakeResident/mapped stalls"
        );
    }
}

/// Sub-allocates a CPU-visible `WRITE_BACK` `L0` buffer of `size` bytes inside a 4 MiB
/// pooled `ID3D12Heap`, returning `None` to fall back to a committed buffer when outside cap
/// or disabled (`VICTORY_BUFFER_POOL=0`).
pub(crate) fn alloc_pooled_shared(host: &crate::host::Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    if !buffer_pool_on() || size == 0 || size > SHARED_MAX {
        return None;
    }
    let slots = size.div_ceil(SLOT) as u16;
    let large = slots > 1;
    let pool_lock = shared_pool_for(large);
    let now_ms = crate::host::now_ms();
    let existing = {
        let mut pool = pool_lock.lock().unwrap_or_else(|e| e.into_inner());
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
            // SAFETY: plain heap creation + residency sync once per 4 MiB block.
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
                let mut pool = pool_lock.lock().unwrap_or_else(|e| e.into_inner());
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
            let target = if large { PoolTarget::SharedLarge } else { PoolTarget::SharedSmall };
            if !attach_pool_reclaim(&b, &SHARED_RECLAIM_KEY, target, block_id, first_slot, slots) {
                pool_lock
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .cancel(block_id, first_slot, slots);
                return None;
            }
            POOL_STATS[STAT_SHARED_BUFFERS].fetch_add(1, Ordering::Relaxed);
            note_pool_progress();
            Some((b, data.cast()))
        }
        _ => {
            pool_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .cancel(block_id, first_slot, slots);
            None
        }
    }
}

/// Dedicated COPY-queue zeroer for recycled device-local [`CARD_POOL`] slots (`needs_zero`),
/// preserving `Host::uav_buffer`'s zero-initialized memory guarantee across slot reuse.
struct CardZeroer {
    zero_src: ID3D12Resource,
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    event: usize,
    value: u64,
}

// SAFETY: D3D12 objects are free-threaded and `event` is only used under `CARD_ZEROER`'s mutex.
unsafe impl Send for CardZeroer {}

impl Drop for CardZeroer {
    fn drop(&mut self) {
        // SAFETY: `event` was created by `CreateEventW` and owned by `CardZeroer`.
        unsafe {
            let _ = CloseHandle(HANDLE(self.event as *mut c_void));
        }
    }
}

impl CardZeroer {
    fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: CARD_MAX,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut zero_src: Option<ID3D12Resource> = None;
        let mut ptr = std::ptr::null_mut();
        // SAFETY: plain upload buffer creation, zero-fill, and unmap.
        unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut zero_src,
            )?;
            let src = zero_src.as_ref().ok_or_else(windows::core::Error::empty)?;
            src.Map(0, None, Some(&mut ptr))?;
            std::ptr::write_bytes(ptr.cast::<u8>(), 0, CARD_MAX as usize);
            src.Unmap(0, None);
        }
        let zero_src = zero_src.ok_or_else(windows::core::Error::empty)?;
        // SAFETY: plain D3D12 copy queue/list/fence and Win32 event creation.
        unsafe {
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COPY,
                ..Default::default()
            })?;
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
            list.Close()?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let event = CreateEventW(None, false, false, None)?;
            Ok(Self {
                zero_src,
                queue,
                allocator,
                list,
                fence,
                event: event.0 as usize,
                value: 0,
            })
        }
    }

    fn zero(&mut self, dst: &ID3D12Resource, bytes: u64) -> windows::core::Result<()> {
        crate::host::settle();
        // SAFETY: `dst` starts in `COMMON` (implicitly promoting to `COPY_DEST` on COPY queue and
        // decaying back to `COMMON` on completion) and has `Width >= bytes`.
        unsafe {
            self.allocator.Reset()?;
            self.list.Reset(&self.allocator, None)?;
            self.list.CopyBufferRegion(dst, 0, &self.zero_src, 0, bytes);
            self.list.Close()?;
            let cmd: ID3D12CommandList = self.list.cast()?;
            self.queue.ExecuteCommandLists(&[Some(cmd)]);
            self.value += 1;
            self.queue.Signal(&self.fence, self.value)?;
            let completed = self.fence.GetCompletedValue();
            if completed == u64::MAX {
                return Err(windows::core::Error::empty());
            }
            if completed < self.value {
                let handle = HANDLE(self.event as *mut c_void);
                self.fence.SetEventOnCompletion(self.value, handle)?;
                WaitForSingleObject(handle, INFINITE);
                let after = self.fence.GetCompletedValue();
                if after == u64::MAX || after < self.value {
                    return Err(windows::core::Error::empty());
                }
            }
        }
        Ok(())
    }
}

fn zero_card_buffer(device: &ID3D12Device, buffer: &ID3D12Resource, bytes: u64) -> bool {
    static ZEROER: OnceLock<Mutex<Option<CardZeroer>>> = OnceLock::new();
    let mutex = ZEROER.get_or_init(|| Mutex::new(CardZeroer::new(device).ok()));
    let mut guard = mutex.lock().unwrap_or_else(|e| e.into_inner());
    let Some(zeroer) = guard.as_mut() else {
        return false;
    };
    zeroer.zero(buffer, bytes).is_ok()
}

fn create_card_heap(host: &crate::host::Host) -> Option<ID3D12Heap> {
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
    if made_heap.is_err() {
        return None;
    }
    heap
}

/// Sub-allocates a device-local UAV buffer of `size` bytes inside a zero-initialized 4 MiB
/// `ID3D12Heap`, recycling freed slots once in-flight GPU work completes and dropping empty
/// heaps via [`trim_card_pool`].
pub(crate) fn alloc_pooled_card(host: &crate::host::Host, size: u64) -> Option<ID3D12Resource> {
    if !buffer_pool_on() || size == 0 || size > CARD_MAX {
        return None;
    }
    let slots = size.div_ceil(SLOT) as u16;
    let existing = {
        let finished = card_finished_fence();
        let now_ms = crate::host::now_ms();
        CARD_POOL
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take_fenced(slots, finished, now_ms)
    };
    let (block_id, first_slot, heap, needs_zero) = match existing {
        Some(found) => found,
        None => {
            let _creating = CARD_CREATE.lock().unwrap_or_else(|e| e.into_inner());
            let finished = card_finished_fence();
            let now_ms = crate::host::now_ms();
            if let Some(found) = CARD_POOL
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take_fenced(slots, finished, now_ms)
            {
                found
            } else {
                let heap = create_card_heap(host)?;
                let finished = card_finished_fence();
                let now_ms = crate::host::now_ms();
                let mut pool = CARD_POOL.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(found) = pool.take_fenced(slots, finished, now_ms) {
                    drop(pool);
                    drop(heap);
                    found
                } else {
                    POOL_STATS[STAT_CARD_HEAPS].fetch_add(1, Ordering::Relaxed);
                    let (block_id, first_slot) = pool.insert(heap.clone(), slots);
                    (block_id, first_slot, heap, false)
                }
            }
        }
    };
    let offset = u64::from(first_slot) * SLOT;
    let desc = buffer_desc(size);
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: disjoint 64 KiB-aligned slot inside `heap`; `PoolReclaim` keeps `block` alive until `b` drops.
    let made = unsafe {
        host.device
            .CreatePlacedResource(&heap, offset, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer)
    };
    let (Ok(()), Some(b)) = (made, buffer) else {
        CARD_POOL
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .cancel(block_id, first_slot, slots);
        return None;
    };
    if needs_zero && !zero_card_buffer(&host.device, &b, size.max(1)) {
        CARD_POOL
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .cancel(block_id, first_slot, slots);
        return None;
    }
    if !attach_pool_reclaim(&b, &CARD_RECLAIM_KEY, PoolTarget::Card, block_id, first_slot, slots) {
        CARD_POOL
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .cancel(block_id, first_slot, slots);
        return None;
    }
    POOL_STATS[STAT_CARD_BUFFERS].fetch_add(1, Ordering::Relaxed);
    note_pool_progress();
    Some(b)
}

pub(crate) fn trim_card_pool(video_memory: Option<[u64; 4]>, pressured: bool, critical: bool) {
    let vram_high = video_memory.is_some_and(|[budget, used, ..]| {
        budget > 0 && (used.saturating_mul(100) >= budget.saturating_mul(80) || budget.saturating_sub(used) < (512 << 20))
    });
    let max_spares = if pressured || critical || vram_high { 0 } else { CARD_SPARES_NORMAL };
    let finished = card_finished_fence();
    let now_ms = crate::host::now_ms();
    let dropped = CARD_POOL
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .trim_fenced(finished, now_ms, max_spares);
    drop(dropped);
}

fn trim_shared_pool(pressured: bool, critical: bool) {
    let max_spares = if pressured || critical { 0 } else { SHARED_SPARES_NORMAL };
    let now_ms = crate::host::now_ms();
    let dropped_small = SHARED_SMALL_POOL
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .trim(now_ms, max_spares);
    let dropped_large = SHARED_LARGE_POOL
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .trim(now_ms, max_spares);
    drop(dropped_small);
    drop(dropped_large);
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

fn parse_explicit_first(raw: Option<&str>) -> Option<usize> {
    raw.and_then(|v| v.trim().parse::<usize>().ok()).map(|n| n.min(16384))
}

fn explicit_first() -> Option<usize> {
    static N: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *N.get_or_init(|| parse_explicit_first(std::env::var("VICTORY_BUFFERS_AHEAD").ok().as_deref()))
}

fn ahead_limits(budget: Option<u64>, explicit: Option<usize>) -> (usize, usize) {
    match explicit {
        Some(0) => (0, 0),
        Some(n) => (n.min(16384), n.min(KEPT)),
        None if budget.is_some_and(|b| b < SMALL_VRAM_BUDGET) => (SMALL_FIRST, SMALL_KEPT),
        None => (4096, KEPT),
    }
}

fn card_trim_len(len: usize, budget: Option<u64>, used: Option<u64>) -> usize {
    if let (Some(b), Some(u)) = (budget, used)
        && (u.saturating_mul(100) >= b.saturating_mul(75) || b.saturating_sub(u) < (1024 << 20))
    {
        return 0;
    }
    len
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
    if explicit_first() == Some(0) {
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
    if explicit_first() == Some(0) {
        return None;
    }
    let made = SHARED.lock().unwrap_or_else(|e| e.into_inner()).pop()?;
    TAKEN[0].fetch_add(1, Ordering::Relaxed);
    Some((made.0, made.1 as *mut u8))
}

/// A buffer of [`SIZE`] in the card's memory, if one is in store. Asking says that the
/// title's buffers get such a side, so they are made ahead from now on.
pub(crate) fn card() -> Option<ID3D12Resource> {
    if explicit_first() == Some(0) {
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
    if explicit_first() == Some(0) || !CARD_WANTED.load(Ordering::Relaxed) {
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
    let (initial_want, steady_kept) = ahead_limits(host.video_memory().map(|v| v[0]), explicit_first());
    if initial_want == 0 {
        return;
    }
    let mut want = initial_want;
    let mut said = false;
    let mut shared_retry = RetryGate::default();
    let mut card_retry = RetryGate::default();
    loop {
        let pressured = crate::residency::pressured();
        let critical = crate::residency::critical_commit();
        let vm = host.video_memory();
        trim_shared_pool(pressured, critical);
        trim_card_pool(vm, pressured, critical);
        let (budget, used) = (vm.map(|v| v[0]), vm.map(|v| v[1]));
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
        let card = {
            let mut pool = CARD.lock().unwrap_or_else(|e| e.into_inner());
            let target = card_trim_len(pool.len(), budget, used);
            let dropped: Vec<Card> = if target < pool.len() {
                pool.drain(target..).collect()
            } else {
                Vec::new()
            };
            let len = pool.len();
            drop(pool);
            drop(dropped);
            len
        };
        let card_wanted = CARD_WANTED.load(Ordering::Relaxed);
        let card_reserve = if buffer_pool_on()
            && !CARD_POOL
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .has_room_fenced(1, card_finished_fence(), crate::host::now_ms())
        {
            CARD_BLOCK
        } else {
            SIZE
        };
        // On the card only while it has room to spare: a store there must not take what
        // textures need (seven tenths of the budget; the title's own copies stop at eight).
        let card_room = card_wanted
            && card_trim_len(1, budget, used) > 0
            && vm.is_none_or(|[budget, used, ..]| used + card_reserve <= budget / 100 * 70);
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
                    initial_want,
                    shared,
                    card,
                    began.elapsed().as_secs_f64(),
                    TAKEN[0].load(Ordering::Relaxed),
                    TAKEN[1].load(Ordering::Relaxed),
                    steady_kept
                );
                want = steady_kept;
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
        let mut block = HeapBlock::new(1, None);
        assert!(block.is_empty());

        // Allocate across all 64 slots of one 4 MiB block.
        let (f0, z0) = block.alloc_slots(31).unwrap();
        let (f1, z1) = block.alloc_slots(2).unwrap();
        let (f2, z2) = block.alloc_slots(30).unwrap();
        let (f3, z3) = block.alloc_slots(1).unwrap();
        assert_eq!((f0, f1, f2, f3), (0, 31, 33, 63));
        assert!(!(z0 || z1 || z2 || z3), "virgin slots must skip zeroing");
        assert!(block.alloc_slots(1).is_none());

        // Returning slots must wait REST_MS before reuse.
        block.give(f1, 2, 0, 1_000);
        block.retire_rested(1_000 + REST_MS - 1);
        assert!(block.alloc_slots(1).is_none());
        block.retire_rested(1_000 + REST_MS);
        let (recycled, needs_zero) = block.alloc_slots(2).unwrap();
        assert_eq!(recycled, 31);
        assert!(needs_zero, "recycled slot must be zeroed before reuse");

        // Cancel immediately returns an unused slot without waiting REST_MS.
        block.cancel(recycled, 2);
        let (reused, needs_zero_2) = block.alloc_slots(2).unwrap();
        assert_eq!(reused, 31);
        assert!(needs_zero_2);
        assert!(!block.is_empty());

        // Retiring every allocation empties the block cleanly.
        for (first, count) in [(0, 31), (31, 2), (33, 30), (63, 1)] {
            block.give(first, count, 0, 10_000);
        }
        assert!(!block.is_empty());
        block.retire_rested(10_000 + REST_MS);
        assert!(block.is_empty());
    }

    #[test]
    fn card_pool_fenced_retirement_slot_reuse_and_no_heap_pinning() {
        let mut pool = HeapPool::new();
        // Fill block 1 with 64 x 1-slot allocations (simulating 64 x 64 KiB slots in one 4 MiB heap).
        let (b1, first_slot) = pool.insert_block(None, 1);
        assert_eq!(first_slot, 0);
        for expected in 1..POOL_SLOTS as u16 {
            let (bid, slot, _, needs_zero) = pool
                .take_slot_with(1, false, |f, _| f == 0)
                .expect("block 1 must fit 64 slots");
            assert_eq!((bid, slot, needs_zero), (b1, expected, false));
        }
        assert!(pool.take_slot_with(1, false, |f, _| f == 0).is_none());

        // Keep slot 0 alive as a single surviving allocation; return slots 1..64 at fences 20 and 10
        // (intentionally out-of-order so `retire_fenced` cannot assume monotonic arrival).
        let t0 = 1_000u64;
        for slot in (1..POOL_SLOTS as u16).rev() {
            let fence = if slot % 2 == 0 { 20 } else { 10 };
            pool.give(b1, slot, 1, fence, t0);
        }
        // Before fence 10 finishes, zero slots may be reused and block 1 cannot be trimmed even past REST_MS.
        let past_rest = t0 + REST_MS;
        assert!(!pool.has_room_fenced(1, 9, past_rest));
        assert!(pool.trim_fenced(9, past_rest, 0).is_empty());
        // Even once fence 10 finishes, slots must still wait REST_MS before reuse.
        assert!(!pool.has_room_fenced(1, 10, t0 + REST_MS - 1));

        // Once both fence 10 finishes and REST_MS elapses (while fence 20 is still in flight),
        // all odd slots become reusable on block 1.
        assert!(pool.has_room_fenced(1, 10, past_rest));
        let mut odd_reused = Vec::new();
        while let Some((bid, slot, _, needs_zero)) =
            pool.take_slot_with(1, false, |f, t| card_slot_ready(f, t, 10, past_rest))
        {
            assert_eq!(bid, b1);
            assert!(needs_zero, "reused card slot must require zeroing");
            assert_eq!(slot % 2, 1);
            odd_reused.push(slot);
        }
        assert_eq!(odd_reused.len(), 32);

        // Once fence 20 finishes and REST_MS elapses, all 31 even freed slots reuse block 1 too -> still only 1 heap!
        let mut even_reused = Vec::new();
        while let Some((bid, slot, _, needs_zero)) =
            pool.take_slot_with(1, false, |f, t| card_slot_ready(f, t, 20, past_rest))
        {
            assert_eq!(bid, b1);
            assert!(needs_zero);
            assert_eq!(slot % 2, 0);
            even_reused.push(slot);
        }
        assert_eq!(even_reused.len(), 31);
        assert_eq!(pool.blocks.len(), 1);

        // Insert a second block (empty after retiring at fence 30) alongside non-empty block 1 (slot 0 alive,
        // slot 1 freed at fence 30). Allocations must prefer non-empty block 1 so block 2 stays empty and trims.
        let (b2, b2_s0) = pool.insert_block(None, 1);
        assert_ne!(b1, b2);
        let t1 = 2_000u64;
        pool.give(b2, b2_s0, 1, 30, t1);
        pool.give(b1, 1, 1, 30, t1);
        let (chosen_bid, chosen_slot, _, _) = pool
            .take_slot_with(1, false, |f, t| card_slot_ready(f, t, 30, t1 + REST_MS))
            .expect("must pick non-empty block 1 before empty block 2");
        assert_eq!((chosen_bid, chosen_slot), (b1, 1));
        let dropped_idle = pool.trim_fenced(30, t1 + REST_MS, 0);
        assert_eq!(dropped_idle.len(), 1);
        assert_eq!(dropped_idle[0].id, b2);
        assert_eq!(pool.blocks.len(), 1);

        // Return all remaining live slots on block 1 at fence 40; block 1 stays alive until both
        // fence 40 passes and REST_MS elapses, then trims completely so zero heaps remain pinned.
        let t2 = 3_000u64;
        pool.give(b1, 0, 1, 40, t2);
        pool.give(b1, 1, 1, 40, t2);
        for slot in odd_reused.into_iter().filter(|&s| s != 1).chain(even_reused) {
            pool.give(b1, slot, 1, 40, t2);
        }
        assert!(
            pool.trim_fenced(39, t2 + REST_MS, 0).is_empty(),
            "resting slots must pin heap until GPU fence finishes"
        );
        assert!(
            pool.trim_fenced(40, t2 + REST_MS - 1, 0).is_empty(),
            "resting slots must pin heap until REST_MS elapses"
        );
        let dropped_final = pool.trim_fenced(40, t2 + REST_MS, 0);
        assert_eq!(dropped_final.len(), 1);
        assert!(pool.blocks.is_empty(), "no empty heap may stay pinned past fence, rest window, and trim");

        // Multi-slot contiguous runs (e.g. 1 MiB = 16 slots) and virgin-slot preference:
        // allocate 16 slots at [0..16), return them at fence 50, then allocate 16 slots while
        // slots [16..64) are still virgin -> must take virgin [16..32) with needs_zero == false
        // before falling back to recycled [0..16) with needs_zero == true.
        let (b3, s0) = pool.insert_block(None, 16);
        assert_eq!(s0, 0);
        let t3 = 4_000u64;
        pool.give(b3, 0, 16, 50, t3);
        let (_, virgin_a, _, zero_a) = pool
            .take_slot_with(16, false, |f, t| card_slot_ready(f, t, 50, t3 + REST_MS))
            .unwrap();
        let (_, virgin_b, _, zero_b) = pool
            .take_slot_with(16, false, |f, t| card_slot_ready(f, t, 50, t3 + REST_MS))
            .unwrap();
        let (_, virgin_c, _, zero_c) = pool
            .take_slot_with(16, false, |f, t| card_slot_ready(f, t, 50, t3 + REST_MS))
            .unwrap();
        assert_eq!((virgin_a, virgin_b, virgin_c), (16, 32, 48));
        assert!(!(zero_a || zero_b || zero_c));
        let (_, reused_0, _, zero_0) = pool
            .take_slot_with(16, false, |f, t| card_slot_ready(f, t, 50, t3 + REST_MS))
            .unwrap();
        assert_eq!(reused_0, 0);
        assert!(zero_0);
        for slot in [0u16, 16, 32, 48] {
            pool.give(b3, slot, 16, 60, t3 + REST_MS);
        }
        assert_eq!(pool.trim_fenced(60, t3 + 2 * REST_MS, 0).len(), 1);
        assert!(pool.blocks.is_empty());
    }

    #[test]
    fn card_retire_fence_includes_bury_lag_margin() {
        // Even on an idle queue with VICTORY_BURY_LAG=0, bury_lag.max(1) keeps a +1 fence margin
        // so recorded/unsubmitted lists cannot trigger immediate zeroing or heap drop.
        assert_eq!(card_retire_fence_of(100, 0, 0), 101);
        assert_eq!(card_retire_fence_of(100, 0, 1), 101);
        // Under thin-mode folded Job::Lists (queued = 1, unfolded into runs > 1 GPU submissions),
        // bury_lag provides headroom past the first completed unfolded submission.
        assert_eq!(card_retire_fence_of(100, 1, 16), 117);
        assert_eq!(card_retire_fence_of(100, 1, 64), 165);
        assert_eq!(card_retire_fence_of(u64::MAX - 2, 5, 64), u64::MAX);
    }

    #[test]
    fn card_pool_requires_both_fence_and_rest_window() {
        let mut pool = HeapPool::new();
        let (block_id, s0) = pool.insert_block(None, 1);
        assert_eq!(s0, 0);
        // Fill remaining 63 slots so allocation depends strictly on recycling slot 0.
        for _ in 1..POOL_SLOTS {
            assert!(pool.take_slot_with(1, false, |_, _| false).is_some());
        }
        let freed_ms = 5_000u64;
        let retire_fence = card_retire_fence_of(10, 1, 16);
        assert_eq!(retire_fence, 27);
        pool.give(block_id, 0, 1, retire_fence, freed_ms);

        // Fence satisfied, REST_MS not yet elapsed -> must not recycle or have room.
        assert!(!pool.has_room_fenced(1, retire_fence, freed_ms + REST_MS - 1));
        assert!(
            pool.take_slot_with(1, false, |f, t| card_slot_ready(f, t, retire_fence, freed_ms + REST_MS - 1))
                .is_none()
        );
        // REST_MS elapsed, fence not yet satisfied -> must not recycle or have room.
        assert!(!pool.has_room_fenced(1, retire_fence - 1, freed_ms + REST_MS));
        assert!(
            pool.take_slot_with(1, false, |f, t| card_slot_ready(f, t, retire_fence - 1, freed_ms + REST_MS))
                .is_none()
        );
        // Both fence and REST_MS satisfied -> slot recycles cleanly with zeroing required.
        assert!(pool.has_room_fenced(1, retire_fence, freed_ms + REST_MS));
        let (bid, slot, _, needs_zero) = pool
            .take_slot_with(1, false, |f, t| card_slot_ready(f, t, retire_fence, freed_ms + REST_MS))
            .expect("slot must retire once both fence and REST_MS pass");
        assert_eq!((bid, slot, needs_zero), (block_id, 0, true));

        // Return all slots and confirm trim_fenced also enforces both gates.
        for slot in 0..POOL_SLOTS as u16 {
            pool.give(block_id, slot, 1, retire_fence + 1, freed_ms + REST_MS);
        }
        assert!(pool.trim_fenced(retire_fence + 1, freed_ms + 2 * REST_MS - 1, 0).is_empty());
        assert!(pool.trim_fenced(retire_fence, freed_ms + 2 * REST_MS, 0).is_empty());
        assert_eq!(pool.trim_fenced(retire_fence + 1, freed_ms + 2 * REST_MS, 0).len(), 1);
        assert!(pool.blocks.is_empty());
    }

    #[test]
    fn ahead_limits_and_card_trim_react_to_vram_budget() {
        assert_eq!(ahead_limits(Some(7 << 30), None), (SMALL_FIRST, SMALL_KEPT));
        assert_eq!(ahead_limits(Some(15 << 30), None), (4096, KEPT));
        assert_eq!(ahead_limits(None, None), (4096, KEPT));
        assert_eq!(ahead_limits(Some(7 << 30), Some(0)), (0, 0));
        assert_eq!(ahead_limits(Some(7 << 30), Some(2048)), (2048, KEPT));
        assert!(parse_explicit_first(Some("0")) == Some(0));

        let b8 = 6800u64 << 20;
        assert_eq!(card_trim_len(128, Some(b8), Some(4000 << 20)), 128);
        assert_eq!(card_trim_len(128, Some(b8), Some(5200 << 20)), 0);
        let b16 = 15000u64 << 20;
        assert_eq!(card_trim_len(256, Some(b16), Some(14100 << 20)), 0);
        assert_eq!(card_trim_len(256, Some(b16), Some(8000 << 20)), 256);
    }

    #[test]
    fn pooled_shared_and_card_buffers_pass_d3d12_lifecycle_and_zero_on_recycle() {
        assert!(parse_buffer_pool(None));
        assert!(parse_buffer_pool(Some("1")));
        assert!(!parse_buffer_pool(Some("0")));

        let Some(host) = crate::host::host() else {
            return; // no host GPU
        };
        // Fill one full 4 MiB shared block with 16 * 256 KiB allocations, write sentinel bytes,
        // drop them, retire past REST_MS, and confirm reallocated buffers are cleanly zeroed.
        let mut ptrs = Vec::new();
        let before_heaps = POOL_STATS[STAT_SHARED_HEAPS].load(Ordering::Relaxed);
        for _ in 0..16 {
            let (buf, data) = alloc_pooled_shared(&host, 256 << 10).expect("pooled shared 256 KiB");
            // SAFETY: valid 256 KiB write-back mapping.
            unsafe {
                std::ptr::write_bytes(data, 0xA5, 256 << 10);
            }
            ptrs.push(buf);
        }
        assert!(
            POOL_STATS[STAT_SHARED_HEAPS].load(Ordering::Relaxed) > before_heaps,
            "pooled 256 KiB allocations must allocate at least one shared heap"
        );
        drop(ptrs);

        // Advance retire timestamp past REST_MS to recycle all slots immediately under test.
        for pool in [&SHARED_SMALL_POOL, &SHARED_LARGE_POOL] {
            let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
            for block in &mut guard.blocks {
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

        // Allocate 70 x 64 KiB card buffers (> 1 x 4 MiB heap = 64 slots) to exercise heap growth & recycling.
        let before_card_heaps = POOL_STATS[STAT_CARD_HEAPS].load(Ordering::Relaxed);
        let mut cards = Vec::new();
        for _ in 0..70 {
            cards.push(alloc_pooled_card(&host, SIZE).expect("pooled card 64 KiB"));
        }
        assert!(POOL_STATS[STAT_CARD_HEAPS].load(Ordering::Relaxed) >= before_card_heaps + 2);
        // Drop all but 1 survivor from the initial wave, then allocate another 63 card buffers so
        // recycled slots are exercised and zeroed on GPU without D3D12 errors.
        let survivor = cards.swap_remove(0);
        drop(cards);
        // Advance retire fence and timestamp past REST_MS to recycle card slots immediately under test.
        {
            let mut guard = CARD_POOL.lock().unwrap_or_else(|e| e.into_inner());
            for block in &mut guard.blocks {
                block.retire_fenced(u64::MAX, u64::MAX);
            }
        }
        let recycled_cards: Vec<_> = (0..63)
            .map(|_| alloc_pooled_card(&host, SIZE).expect("recycled pooled card 64 KiB"))
            .collect();
        drop(recycled_cards);
        drop(survivor);
        {
            let mut guard = CARD_POOL.lock().unwrap_or_else(|e| e.into_inner());
            for block in &mut guard.blocks {
                block.retire_fenced(u64::MAX, u64::MAX);
            }
        }
        trim_card_pool(None, true, true);
    }
}
