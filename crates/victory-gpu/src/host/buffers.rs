//! Pooled 16 MiB `ID3D12Heap` sub-allocator for medium (`32 KiB ..= < 4 MiB`) buffers.
//!
//! Hardware probes on Windows 11 + NVIDIA WDDM show `CreateCommittedResource`
//! for buffers under 4 MiB places allocations into driver-internal 32 MiB slabs
//! that remain committed permanently across `Release()`. Placing `32 KiB ..= (4 MiB - 64 KiB)`
//! `UPLOAD`, `WRITE_BACK`, and `DEFAULT` buffers inside dedicated 16 MiB
//! `ID3D12Heap`s (`ALLOW_ONLY_BUFFERS`) avoids the 32 MiB slab leak and lets
//! `ID3D12Heap::Release()` return unused 16 MiB blocks to Windows commit.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

pub(super) const MIN_SIZE: u64 = 32 << 10;
pub(super) const MAX_SIZE: u64 = (4 << 20) - (64 << 10);
const BLOCK: u64 = 16 << 20;
const ALIGN: u64 = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64;
const REST_MS: u64 = 1000;
const PRESSURED_REST_MS: u64 = 500;

#[derive(Clone, Copy)]
#[repr(u8)]
pub(super) enum Kind {
    Upload = 0,
    Shared = 1,
    Uav = 2,
    GpuUpload = 3,
}

impl Kind {
    fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Kind::Upload),
            1 => Some(Kind::Shared),
            2 => Some(Kind::Uav),
            3 => Some(Kind::GpuUpload),
            _ => None,
        }
    }

    fn pool(self) -> &'static Mutex<HeapPool> {
        match self {
            Kind::Upload => &UPLOAD,
            Kind::Shared => &SHARED,
            Kind::Uav => &UAV,
            Kind::GpuUpload => &GPU_UPLOAD,
        }
    }

    fn heap_props(self) -> D3D12_HEAP_PROPERTIES {
        match self {
            Kind::Upload => D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_UPLOAD,
                ..Default::default()
            },
            Kind::Shared => D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            },
            Kind::Uav => D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            Kind::GpuUpload => D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_GPU_UPLOAD,
                ..Default::default()
            },
        }
    }

    fn initial_state(self) -> D3D12_RESOURCE_STATES {
        match self {
            Kind::Upload => D3D12_RESOURCE_STATE_GENERIC_READ,
            Kind::Shared | Kind::Uav | Kind::GpuUpload => D3D12_RESOURCE_STATE_COMMON,
        }
    }

    fn resource_flags(self) -> D3D12_RESOURCE_FLAGS {
        match self {
            Kind::Upload => D3D12_RESOURCE_FLAG_NONE,
            Kind::Shared | Kind::Uav | Kind::GpuUpload => D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        }
    }

    fn mapped(self) -> bool {
        matches!(self, Kind::Upload | Kind::Shared | Kind::GpuUpload)
    }
}

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BUFFER_POOL").is_none_or(|v| v != "0"))
}

pub(super) fn fits(size: u64) -> bool {
    enabled() && (MIN_SIZE..=MAX_SIZE).contains(&size)
}

#[derive(Default)]
struct Ranges(BTreeMap<u64, u64>);

impl Ranges {
    fn new(size: u64) -> Self {
        let mut map = BTreeMap::new();
        map.insert(0, size);
        Self(map)
    }

    fn take_from(&mut self, len: u64, align: u64, min_offset: u64) -> Option<u64> {
        let (&start, &size, at) = self.0.iter().find_map(|(k, v)| {
            let at = (*k).max(min_offset).next_multiple_of(align);
            (at + len <= k + v).then_some((k, v, at))
        })?;
        self.0.remove(&start);
        if at > start {
            self.0.insert(start, at - start);
        }
        if at + len < start + size {
            self.0.insert(at + len, start + size - at - len);
        }
        Some(at)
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

#[derive(Clone, Copy)]
struct Piece {
    kind: u8,
    block: usize,
    generation: u64,
    start: u64,
    len: u64,
}

struct Block {
    device: usize,
    generation: u64,
    heap: ID3D12Heap,
    free: Ranges,
    /// High-water offset above which this heap's bytes are untouched since `CreateHeap` (OS-zeroed).
    fresh_from: u64,
}

// SAFETY: `ID3D12Heap` is free-threaded.
unsafe impl Send for Block {}

struct HeapPool {
    blocks: Vec<Option<Block>>,
    resting: VecDeque<(u64, Piece)>,
    next_gen: u64,
    retry_at: u64,
}

impl HeapPool {
    const fn new() -> Self {
        Self {
            blocks: Vec::new(),
            resting: VecDeque::new(),
            next_gen: 1,
            retry_at: 0,
        }
    }

    fn take_existing(
        &mut self,
        kind: Kind,
        device_key: usize,
        len: u64,
        now: u64,
        spare_limit: usize,
        fresh_only: bool,
    ) -> Option<(Piece, ID3D12Heap, bool)> {
        self.reclaim(now, spare_limit, false);
        for (i, slot) in self.blocks.iter_mut().enumerate() {
            if let Some(block) = slot
                && block.device == device_key
                && let min_offset = if fresh_only { block.fresh_from } else { 0 }
                && let Some(start) = block.free.take_from(len, ALIGN, min_offset)
            {
                let reused = start < block.fresh_from;
                block.fresh_from = block.fresh_from.max(start + len);
                return Some((
                    Piece {
                        kind: kind as u8,
                        block: i,
                        generation: block.generation,
                        start,
                        len,
                    },
                    block.heap.clone(),
                    reused,
                ));
            }
        }
        None
    }

    fn insert_new(
        &mut self,
        kind: Kind,
        device_key: usize,
        len: u64,
        heap: ID3D12Heap,
    ) -> Option<(Piece, ID3D12Heap, bool)> {
        let generation = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1).max(1);
        let idx = match self.blocks.iter().position(Option::is_none) {
            Some(i) => i,
            None => {
                self.blocks.push(None);
                self.blocks.len() - 1
            }
        };
        let mut free = Ranges::new(BLOCK);
        let start = free.take_from(len, ALIGN, 0)?;
        let cloned = heap.clone();
        self.blocks[idx] = Some(Block {
            device: device_key,
            generation,
            heap,
            free,
            fresh_from: start + len,
        });
        Some((
            Piece {
                kind: kind as u8,
                block: idx,
                generation,
                start,
                len,
            },
            cloned,
            false,
        ))
    }

    fn take(
        &mut self,
        kind: Kind,
        device_key: usize,
        len: u64,
        now: u64,
        spare_limit: usize,
        fresh_only: bool,
        make: impl FnOnce() -> Option<ID3D12Heap>,
    ) -> Option<(Piece, ID3D12Heap, bool)> {
        if let Some(found) = self.take_existing(kind, device_key, len, now, spare_limit, fresh_only) {
            return Some(found);
        }
        if now < self.retry_at {
            return None;
        }
        let Some(heap) = make() else {
            self.retry_at = now.saturating_add(500);
            return None;
        };
        self.insert_new(kind, device_key, len, heap)
    }

    fn give(&mut self, piece: Piece, ready_at: u64) {
        self.resting.push_back((ready_at, piece));
    }

    fn reclaim(&mut self, now: u64, spare_limit: usize, sweep: bool) {
        let mut any_empty = false;
        while let Some(&(ready, piece)) = self.resting.front()
            && ready <= now
        {
            self.resting.pop_front();
            if let Some(Some(block)) = self.blocks.get_mut(piece.block)
                && block.generation == piece.generation
            {
                block.free.give(piece.start, piece.len);
                any_empty |= block.free.whole(BLOCK);
            }
        }
        if sweep || any_empty {
            let mut empty_kept = 0usize;
            for slot in &mut self.blocks {
                if slot.as_ref().is_some_and(|b| b.free.whole(BLOCK)) {
                    empty_kept += 1;
                    if empty_kept > spare_limit {
                        *slot = None;
                    }
                }
            }
        }
    }
}

static UPLOAD: Mutex<HeapPool> = Mutex::new(HeapPool::new());
static SHARED: Mutex<HeapPool> = Mutex::new(HeapPool::new());
static UAV: Mutex<HeapPool> = Mutex::new(HeapPool::new());
static GPU_UPLOAD: Mutex<HeapPool> = Mutex::new(HeapPool::new());
static FALLBACKS: AtomicU64 = AtomicU64::new(0);

#[repr(C)]
struct Reclaim {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    piece: Piece,
}

struct Methods([*const (); 3]);
// SAFETY: static function pointers only.
unsafe impl Sync for Methods {}

static RECLAIM: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    const E_NOINTERFACE: HRESULT = HRESULT(0x8000_4002_u32 as i32);
    // SAFETY: COM contract.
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
    // SAFETY: `this` is a live `Reclaim`.
    unsafe { (*this.cast::<Reclaim>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: last reference frees the boxed `Reclaim`.
    unsafe {
        let left = (*this.cast::<Reclaim>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Reclaim>());
            if let Some(kind) = Kind::from_u8(gone.piece.kind) {
                let rest = if crate::residency::commit_pressured() { PRESSURED_REST_MS } else { REST_MS };
                let ready = super::now_ms().saturating_add(rest);
                kind.pool().lock().unwrap_or_else(|e| e.into_inner()).give(gone.piece, ready);
            }
        }
        left
    }
}

fn attach_reclaim(resource: &ID3D12Resource, piece: Piece) -> bool {
    const KEY: GUID = GUID::from_u128(0x9a1c_3b7e_4d22_4f8a_b610_8c3e9f1042ab);
    let made = Box::into_raw(Box::new(Reclaim {
        methods: &RECLAIM.0,
        references: AtomicU32::new(1),
        piece,
    }));
    // SAFETY: valid COM `IUnknown` wrapper destroyed if attachment succeeds or forgotten on err.
    unsafe {
        let object = IUnknown::from_raw(made.cast());
        if resource.SetPrivateDataInterface(&KEY, &object).is_err() {
            std::mem::forget(object);
            return false;
        }
    }
    true
}

fn spare_limit() -> usize {
    if crate::residency::commit_pressured() { 0 } else { 1 }
}

fn create_pool_heap(device: &ID3D12Device, kind: Kind) -> Option<ID3D12Heap> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: BLOCK,
        Properties: kind.heap_props(),
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | super::not_resident(),
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: valid heap description.
    let made = unsafe { device.CreateHeap(&desc, &mut heap) }.and_then(|()| {
        let h = heap.as_ref().ok_or_else(windows::core::Error::empty)?;
        super::resident(device, h)?;
        if !matches!(kind, Kind::Upload) {
            super::mapped(device)?;
        }
        Ok(())
    });
    match made {
        Ok(()) => heap,
        Err(e) => {
            crate::residency::allocation_error(&e);
            FALLBACKS.fetch_add(1, Ordering::Relaxed);
            None
        }
    }
}

/// Allocates a buffer of `size` bytes (`MIN_SIZE..=MAX_SIZE`) inside a pooled
/// 16 MiB `ID3D12Heap`, returning `(resource, mapped_ptr_or_null)`.
///
/// When `zero_init` is true, mapped pools (`Shared`, `GpuUpload`) zero reused
/// slices while device-local `Uav` pools only allocate from untouched OS-zeroed
/// heap bytes (`fresh_from..BLOCK`).
pub(super) fn take(device: &ID3D12Device, kind: Kind, size: u64, zero_init: bool) -> Option<(ID3D12Resource, *mut u8)> {
    let aligned = size.max(1).next_multiple_of(ALIGN);
    if aligned > BLOCK {
        return None;
    }
    let now = super::now_ms();
    let device_key = device.as_raw() as usize;
    let spare = spare_limit();
    let fresh_only = zero_init && !kind.mapped();

    let found = {
        let mut pool = kind.pool().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(hit) = pool.take_existing(kind, device_key, aligned, now, spare, fresh_only) {
            Some(hit)
        } else if now < pool.retry_at {
            return None;
        } else {
            None
        }
    };

    let (piece, heap, reused) = match found {
        Some(hit) => hit,
        None => {
            // Release the pool lock across `CreateHeap` / `MakeResident` / `mapped` COPY-fence waits.
            let Some(new_heap) = create_pool_heap(device, kind) else {
                let mut pool = kind.pool().lock().unwrap_or_else(|e| e.into_inner());
                pool.retry_at = now.saturating_add(500);
                return None;
            };
            let mut pool = kind.pool().lock().unwrap_or_else(|e| e.into_inner());
            if let Some(hit) = pool.take_existing(kind, device_key, aligned, now, spare, fresh_only) {
                drop(pool);
                drop(new_heap);
                hit
            } else {
                pool.insert_new(kind, device_key, aligned, new_heap)?
            }
        }
    };

    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: ALIGN,
        Width: aligned,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: kind.resource_flags(),
        ..Default::default()
    };
    let mut resource: Option<ID3D12Resource> = None;
    let mut data = std::ptr::null_mut();
    // SAFETY: `heap` has `[piece.start, piece.start + aligned)` reserved solely for this resource.
    let res = unsafe {
        device
            .CreatePlacedResource(&heap, piece.start, &desc, kind.initial_state(), None, &mut resource)
            .and_then(|()| {
                let b = resource.as_ref().ok_or_else(windows::core::Error::empty)?;
                if kind.mapped() {
                    b.Map(0, None, Some(&mut data))?;
                    if zero_init && reused {
                        std::ptr::write_bytes(data.cast::<u8>(), 0, aligned as usize);
                    }
                }
                Ok(())
            })
    };
    let Ok(()) = res else {
        // Drop `resource` before returning `piece` so no concurrent `take` aliases a live resource.
        drop(resource);
        kind.pool().lock().unwrap_or_else(|e| e.into_inner()).give(piece, now);
        return None;
    };
    let b = resource?;
    if !attach_reclaim(&b, piece) {
        // Leave `piece` unclaimed to avoid aliasing a live resource on error.
        return Some((b, data.cast()));
    }
    Some((b, data.cast()))
}

/// Returns rested pieces and releases empty 16 MiB heaps past [`spare_limit`].
pub(super) fn trim() {
    let now = super::now_ms();
    let spare = spare_limit();
    for kind in [Kind::Upload, Kind::Shared, Kind::Uav, Kind::GpuUpload] {
        if let Ok(mut pool) = kind.pool().try_lock() {
            pool.reclaim(now, spare, true);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_device() -> Option<ID3D12Device> {
        if let Ok(adapter) = super::super::warp_adapter() {
            let mut d: Option<ID3D12Device> = None;
            // SAFETY: valid WARP adapter.
            if unsafe { D3D12CreateDevice(&adapter, super::super::D3D_FEATURE_LEVEL_12_0, &mut d) }.is_ok()
                && let Some(dev) = d
            {
                return Some(dev);
            }
        }
        super::super::host().map(|h| h.device.clone())
    }

    fn gpu_upload_supported(device: &ID3D12Device) -> bool {
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
        // SAFETY: queries `D3D12_FEATURE_D3D12_OPTIONS16` into `options`.
        let ok = unsafe {
            device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS16,
                    (&raw mut options).cast(),
                    size_of_val(&options) as u32,
                )
                .is_ok()
        };
        ok && options.GPUUploadHeapSupported.as_bool()
    }

    #[test]
    fn heap_pool_coalesces_respects_generation_and_drops_empty_blocks() {
        let mut pool = HeapPool::new();
        let made = AtomicU64::new(0);
        let device_a = 0x100usize;
        let device_b = 0x200usize;
        let Some(dev) = test_device() else {
            let mut r = Ranges::new(BLOCK);
            let a = r.take_from(64 << 10, ALIGN, 0).unwrap();
            let b = r.take_from(64 << 10, ALIGN, 0).unwrap();
            assert_ne!(a, b);
            r.give(a, 64 << 10);
            r.give(b, 64 << 10);
            assert!(r.whole(BLOCK));
            return;
        };

        let make_heap = || {
            made.fetch_add(1, Ordering::Relaxed);
            let mut h: Option<ID3D12Heap> = None;
            let desc = D3D12_HEAP_DESC {
                SizeInBytes: BLOCK,
                Properties: Kind::Upload.heap_props(),
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
            };
            // SAFETY: valid descriptor for test device.
            unsafe { dev.CreateHeap(&desc, &mut h) }.unwrap();
            h
        };

        let (p1, _, reused1) = pool.take(Kind::Upload, device_a, 8 << 20, 100, 0, false, make_heap).unwrap();
        let (p2, _, reused2) = pool.take(Kind::Upload, device_a, 8 << 20, 100, 0, false, make_heap).unwrap();
        assert!(!reused1 && !reused2);
        // Different device_key gets its own block without aliasing.
        let (pb, _, _) = pool.take(Kind::Upload, device_b, 8 << 20, 100, 0, false, make_heap).unwrap();
        assert_eq!(p1.block, p2.block);
        assert_ne!(p1.block, pb.block);
        assert_eq!(made.load(Ordering::Relaxed), 2);

        pool.give(p1, 200);
        pool.give(p2, 200);
        // Before ready_at, block stays live.
        pool.reclaim(150, 0, true);
        assert!(pool.blocks[p1.block].is_some());
        // After ready_at with spare_limit=0, empty block is dropped.
        pool.reclaim(250, 0, true);
        assert!(pool.blocks[p1.block].is_none());
        // Clean up remaining test block.
        pool.give(pb, 300);
        pool.reclaim(400, 0, true);
        assert!(pool.blocks[pb.block].is_none());
    }

    #[test]
    fn uav_fresh_only_skips_reused_dirty_ranges() {
        let mut pool = HeapPool::new();
        let Some(dev) = test_device() else { return };
        let make_heap = || {
            let mut h: Option<ID3D12Heap> = None;
            let desc = D3D12_HEAP_DESC {
                SizeInBytes: BLOCK,
                Properties: Kind::Uav.heap_props(),
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
            };
            // SAFETY: valid descriptor for test device.
            unsafe { dev.CreateHeap(&desc, &mut h) }.unwrap();
            h
        };
        let (p1, _, reused1) = pool.take(Kind::Uav, 0x300, 64 << 10, 100, 1, true, make_heap).unwrap();
        assert_eq!(p1.start, 0);
        assert!(!reused1);
        pool.give(p1, 200);
        // With `fresh_only = true`, the returned slice at offset 0 must not be reused.
        let (p2, _, reused2) = pool.take(Kind::Uav, 0x300, 64 << 10, 300, 1, true, make_heap).unwrap();
        assert_eq!(p2.start, 64 << 10);
        assert!(!reused2);
        // With `fresh_only = false` (scratch UAVs), offset 0 is reused.
        let (p3, _, reused3) = pool.take(Kind::Uav, 0x300, 64 << 10, 300, 1, false, make_heap).unwrap();
        assert_eq!(p3.start, 0);
        assert!(reused3);
    }

    #[test]
    fn placed_buffers_work_and_reclaim_on_drop() {
        let Some(dev) = test_device() else { return };
        let mut kinds = vec![Kind::Upload, Kind::Shared, Kind::Uav];
        if gpu_upload_supported(&dev) {
            kinds.push(Kind::GpuUpload);
        }
        assert!(fits(64 << 10));
        assert!(fits(3 << 20));
        assert!(!fits(4 << 20));
        assert!(!fits(16 << 10));
        for kind in kinds {
            let (res, ptr) = take(&dev, kind, 64 << 10, true).expect("placed buffer");
            if kind.mapped() {
                assert!(!ptr.is_null());
                // SAFETY: `res` is a 64 KiB mapped buffer.
                unsafe {
                    assert_eq!(*ptr, 0);
                    *ptr = 0x5A;
                    assert_eq!(*ptr, 0x5A);
                }
            }
            drop(res);
        }
        // Verify `take()` zeroes a `Kind::Shared` slice when reused after `Reclaim::release()`.
        {
            let (res1, ptr1) = take(&dev, Kind::Shared, 128 << 10, true).expect("shared 1");
            // SAFETY: `res1` is a 128 KiB mapped buffer.
            unsafe { std::ptr::write_bytes(ptr1, 0x5A, 128 << 10); }
            drop(res1);
        }
        std::thread::sleep(std::time::Duration::from_millis(REST_MS + 50));
        let (res2, ptr2) = take(&dev, Kind::Shared, 128 << 10, true).expect("shared 2");
        // SAFETY: `res2` is a 128 KiB mapped buffer zeroed on reuse.
        unsafe {
            assert_eq!(*ptr2, 0);
            assert_eq!(*ptr2.add((128 << 10) - 1), 0);
        }
        drop(res2);
        trim();
    }
}
