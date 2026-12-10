//! Host textures for the textures the title places, cut from heaps that
//! stay.
//!
//! A committed texture is an allocation of the graphics kernel's on
//! Microsoft's runtime, and the title places textures by the thousand a
//! second while it streams: a capture of a drive had 171,774 of them in
//! 150 s at 0.31 ms each on the title's render thread, 72% of the time of
//! its long frames. A texture placed in a heap that
//! is there already asks the kernel for nothing.
//!
//! The heaps and their pieces are D3D12 Memory Allocator's (`d3d12ma/`,
//! built by `build.rs`), behind the functions here: heaps of [`block_size`]
//! bytes in two pools of the layer's, by what they may hold
//! (`d3d12ma/shim.cpp` has why the pools are the layer's and their heaps of
//! one size), and a piece taken back when the host destroys the texture
//! placed in it (the piece is the texture's private data).
//!
//! Whether a heap may be made for a texture is the budget's word
//! (`crate::cardmem::may_grow`): while the card's use with one more heap is
//! at or under the target, it may; from there a texture takes free space of
//! the heaps there are, which `crate::mips` holds free by dropping kept
//! textures. A texture that finds no room there has a heap made all the
//! same, counted: it is one the title shows. A texture larger than a heap
//! has a heap of its own, counted.
//!
//! A heap that empties is kept, up to a count (`keep_spares`, which
//! `crate::cardmem` sets dynamically from target headroom with hysteresis,
//! shedding at most 2 oldest empty heaps per tick), and goes back to the
//! driver only past it. A heap given back the moment its last texture went
//! was followed, seconds later, by a read of the title's inside the range
//! given back and a device removal; the title on the console cuts its
//! textures from ranges it owns, where a late read of a texture gone finds
//! old data and never faults. Kept heaps are counted with the budget's line.
//!
//! A texture that takes 128 KiB or less at the default 64 KiB is placed
//! on 4 KiB instead where the host allows it and it then takes less
//! (`d3d12ma/shim.cpp` `on_4k`): the title streams tens of thousands of
//! textures smaller than 64 KiB, and at the default each takes that. They
//! have heaps of their own, so that their coming and going leaves the
//! larger textures' heaps whole spaces.
//! Counted with the budget's line (`crate::cardmem`).
//!
//! The layer lets a texture go only once the submissions that name
//! it have finished, so a piece is not taken again while the card may use
//! it. A piece holds what the texture before it held: the levels a
//! placement shows are uploaded before they are read
//! (`crate::texevents`).

use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_DESC, D3D12_RESOURCE_STATES, ID3D12Resource};
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4};
use windows::core::{HRESULT, Interface};

unsafe extern "C" {
    fn larp_d3d12ma_create(device: *mut c_void, adapter: *mut c_void, block: u64, heaps: *mut *mut c_void) -> HRESULT;
    fn larp_d3d12ma_texture(
        heaps: *mut c_void,
        device: *mut c_void,
        desc: *const D3D12_RESOURCE_DESC,
        state: i32,
        grow: i32,
        texture: *mut *mut c_void,
        bytes: *mut u64,
        how: *mut u32,
        saved: *mut u64,
    ) -> HRESULT;
    fn larp_d3d12ma_bytes(heaps: *mut c_void, all: *mut u64, taken: *mut u64);
    fn larp_d3d12ma_blocks(heaps: *mut c_void, count: *mut u64, bytes: *mut u64, spare: *mut u64);
    fn larp_d3d12ma_spares(heaps: *mut c_void, count: u64, max_release: u64) -> i32;
    fn larp_d3d12ma_tight_alignment(heaps: *mut c_void) -> i32;
}

/// Default size of a heap of the pools' (`64 MiB`): used on adapters with
/// `>= 9 GiB` DXGI budget or when no card budget is reported.
pub(crate) const BLOCK_LARGE: u64 = 64 << 20;
/// Tighter heap size (`32 MiB`) used when live DXGI budget is `< 9 GiB` to
/// cut empty heap fragmentation nearly in half without visual loss.
pub(crate) const BLOCK_TIGHT: u64 = 32 << 20;
/// Ultra-tight heap size (`8 MiB`) used when live DXGI budget is `< 9 GiB`
/// at `> 4 MP` (`4K`) to slash stranded D3D12MA free-block slack (~306 MiB -> ~150 MiB)
/// and halve safety-spare heap overhead without lowering stream-budget or touching
/// 1080p / >= 9 GiB GPUs.
pub(crate) const BLOCK_TIGHT_4K: u64 = 8 << 20;
const BLOCK_TIGHT_UNDER: u64 = 9 << 30;
const BLOCK_4K_PIXELS: u64 = 4_000_000;

static BLOCK_SIZE: OnceLock<u64> = OnceLock::new();

/// Chooses the pool heap block size (`8 MiB` when `0 < budget < 9 GiB` at `> 4 MP`,
/// `32 MiB` when `0 < budget < 9 GiB`, otherwise `64 MiB`).
pub(crate) fn choose_block_size_for_res(budget: u64, pixels: u64) -> u64 {
    if budget > 0 && budget < BLOCK_TIGHT_UNDER {
        if pixels > BLOCK_4K_PIXELS {
            BLOCK_TIGHT_4K
        } else {
            BLOCK_TIGHT
        }
    } else {
        BLOCK_LARGE
    }
}

/// Chooses the pool heap block size (`32 MiB` when `0 < budget < 9 GiB`,
/// otherwise `64 MiB`).
#[cfg(test)]
pub(crate) fn choose_block_size(budget: u64) -> u64 {
    choose_block_size_for_res(budget, 0)
}

/// Active pool heap block size, initialized once from live DXGI budget when
/// creating the D3D12MA allocator (`32 MiB` under `9 GiB`, else `64 MiB`).
pub(crate) fn block_size() -> u64 {
    BLOCK_SIZE.get().copied().unwrap_or(BLOCK_LARGE)
}

/// The allocator and its pools (the shim's `Heaps`), kept for the run.
struct Allocator(*mut c_void);
// SAFETY: D3D12 Memory Allocator's allocator is made for use from any
// thread (its own locks).
unsafe impl Send for Allocator {}
// SAFETY: as above.
unsafe impl Sync for Allocator {}

static ALLOCATOR: OnceLock<Option<Allocator>> = OnceLock::new();

/// Synchronizes desired vs. applied empty-heap retention across allocator
/// initialization and concurrent [`keep_spares`] calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SpareState {
    desired: usize,
    applied: Option<usize>,
    has_excess: bool,
}

impl SpareState {
    const fn new(initial: usize) -> Self {
        Self {
            desired: initial,
            applied: None,
            has_excess: false,
        }
    }

    /// Applies the latest `desired` count once the allocator exists.
    fn apply_initial<T>(&mut self, alloc: T, apply: impl FnOnce(T, usize) -> bool) {
        let count = self.desired;
        self.has_excess = apply(alloc, count);
        self.applied = Some(count);
    }

    /// Updates `desired` and, when an allocator is available and either
    /// `applied != Some(count)` or `has_excess` is set, invokes `apply`
    /// and updates `applied` and `has_excess`.
    fn update<T>(&mut self, count: usize, alloc: Option<T>, apply: impl FnOnce(T, usize) -> bool) -> bool {
        self.desired = count;
        let Some(alloc) = alloc else {
            return false;
        };
        if self.applied == Some(count) && !self.has_excess {
            return false;
        }
        self.has_excess = apply(alloc, count);
        self.applied = Some(count);
        true
    }
}

/// How many empty heaps each pool keeps and whether excess empty heaps
/// remain to shed; serialized so allocator creation and concurrent
/// [`keep_spares`] calls cannot race or apply counts out of order.
static SPARE_STATE: Mutex<SpareState> = Mutex::new(SpareState::new(crate::cardmem::SPARES_TIGHT));
/// Maximum oldest empty heaps released across pools per tick.
const MAX_SHED_PER_TICK: u64 = 2;

fn allocator(host: &crate::host::Host) -> Option<&'static Allocator> {
    if let Some(a) = ALLOCATOR.get() {
        return a.as_ref();
    }
    let block = *BLOCK_SIZE.get_or_init(|| {
        let budget = crate::cardmem::figures().map_or(0, |f| f.budget);
        let pixels = crate::pager::resolved_output_pixels();
        choose_block_size_for_res(budget, pixels)
    });
    ALLOCATOR
        .get_or_init(|| {
            // SAFETY: plain queries and object creation; the allocator
            // holds the device and the adapter it is given.
            let made = unsafe {
                (|| -> windows::core::Result<Allocator> {
                    let adapter: IDXGIAdapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))?
                        .EnumAdapterByLuid(host.device.GetAdapterLuid())?;
                    let mut allocator = std::ptr::null_mut();
                    larp_d3d12ma_create(host.device.as_raw(), adapter.as_raw(), block, &mut allocator).ok()?;
                    let mut state = SPARE_STATE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    state.apply_initial(allocator, |alloc, desired| {
                        larp_d3d12ma_spares(alloc, desired as u64, MAX_SHED_PER_TICK) != 0
                    });
                    Ok(Allocator(allocator))
                })()
            };
            match made {
                Ok(allocator) => {
                    // SAFETY: `allocator.0` was just created and lives for the process.
                    let tight_alignment = unsafe { larp_d3d12ma_tight_alignment(allocator.0) != 0 };
                    tracing::info!(
                        tight_alignment,
                        "placed textures: host textures cut from D3D12 Memory Allocator's heaps of {} MB in the \
                         layer's pools, a heap made while the card's budget allows (LARP_TIGHT_ALIGNMENT=0 to disable tight alignment)",
                        block >> 20
                    );
                    Some(allocator)
                }
                Err(e) => {
                    tracing::error!(error = %e, "placed textures: no allocator for their host textures: none is made");
                    None
                }
            }
        })
        .as_ref()
}

/// A host texture of `desc` (the host's layout) in `state`, placed in a
/// piece of a heap of the allocator's (module comment: whether one may be
/// made for it). `None`, said once, if the allocator or the host refuses
/// it.
#[track_caller]
pub(crate) fn texture(
    host: &crate::host::Host,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    let allocator = allocator(host)?;
    let mut texture = std::ptr::null_mut();
    let (mut bytes, mut how, mut saved) = (0u64, 0u32, 0u64);
    let grow = crate::cardmem::may_grow(block_size());
    // SAFETY: the allocator and the device are live; `desc` is a whole
    // description the caller holds; the out pointers are ours.
    let made = unsafe {
        larp_d3d12ma_texture(
            allocator.0,
            host.device.as_raw(),
            desc,
            state.0,
            grow.into(),
            &mut texture,
            &mut bytes,
            &mut how,
            &mut saved,
        )
    };
    if made.is_err() || texture.is_null() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::error!(
                error = %windows::core::Error::from(made),
                bytes,
                "placed textures: a host texture could not be placed in a heap: none is made (said once)"
            );
        });
        return None;
    }
    match how & 3 {
        1 => crate::cardmem::add(crate::cardmem::PAST_TARGET, 1),
        2 => crate::cardmem::add(crate::cardmem::OWN_HEAP, 1),
        _ => {}
    }
    crate::cardmem::add(crate::cardmem::PLACED, 1);
    if how & 4 != 0 {
        crate::cardmem::add(crate::cardmem::PLACED_SMALL, 1);
        crate::cardmem::add(crate::cardmem::PLACED_SMALL_SAVED, saved);
    }
    crate::made::at("texture placed in a heap", bytes);
    // SAFETY: a reference the call gave us.
    Some(unsafe { ID3D12Resource::from_raw(texture) })
}

/// The bytes of the heaps on the card and, of them, those in pieces taken
/// (the allocator's own counts); `None` before the first texture. A piece
/// given back is free space of its heap, for the next texture: the heap
/// itself goes back to the system only when it is empty, so letting
/// textures go lowers the second figure and, as a rule, not the card's
/// memory in use.
pub(crate) fn bytes() -> Option<[u64; 2]> {
    let allocator = ALLOCATOR.get()?.as_ref()?;
    let (mut heaps, mut taken) = (0u64, 0u64);
    // SAFETY: the allocator is live for the run; the out pointers are ours.
    unsafe { larp_d3d12ma_bytes(allocator.0, &mut heaps, &mut taken) };
    Some([heaps, taken])
}

/// The pools' heaps, their count and bytes, the bytes of all the
/// allocator's heaps (the rest are heaps of one texture), and how many of
/// the pools' heaps are empty and kept; `None` before the first texture. A
/// pass over the heaps: for a line, not a frame.
pub(crate) fn blocks() -> Option<[u64; 4]> {
    let allocator = ALLOCATOR.get()?.as_ref()?;
    let (mut count, mut pooled, mut spare, mut all, mut taken) = (0u64, 0u64, 0u64, 0u64, 0u64);
    // SAFETY: the allocator is live for the run; the out pointers are ours.
    unsafe {
        larp_d3d12ma_blocks(allocator.0, &mut count, &mut pooled, &mut spare);
        larp_d3d12ma_bytes(allocator.0, &mut all, &mut taken);
    }
    Some([count, pooled, all, spare])
}

/// Says how many empty heaps each of the pools keeps; up to
/// [`MAX_SHED_PER_TICK`] oldest empty heaps past `count` are released per
/// tick so VRAM never flushes all excess heaps in one frame. Said once a
/// frame, and passed to the pools only when `count` changes or excess empty
/// heaps remain to shed.
pub(crate) fn keep_spares(count: usize) {
    let mut state = SPARE_STATE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    state.update(count, ALLOCATOR.get().and_then(Option::as_ref), |alloc, target| {
        // SAFETY: the allocator is live for the run and `SPARE_STATE`
        // serializes every `larp_d3d12ma_spares` call.
        unsafe { larp_d3d12ma_spares(alloc.0, target as u64, MAX_SHED_PER_TICK) != 0 }
    });
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::{BLOCK_LARGE, BLOCK_TIGHT, BLOCK_TIGHT_4K, MAX_SHED_PER_TICK, SpareState, choose_block_size, choose_block_size_for_res};

    #[test]
    fn choose_block_size_uses_32mib_under_9gib_and_64mib_otherwise() {
        const GIB: u64 = 1 << 30;
        assert_eq!(choose_block_size(0), BLOCK_LARGE);
        assert_eq!(choose_block_size(6 * GIB), BLOCK_TIGHT);
        assert_eq!(choose_block_size(8 * GIB), BLOCK_TIGHT);
        assert_eq!(choose_block_size((9 * GIB) - 1), BLOCK_TIGHT);
        assert_eq!(choose_block_size(9 * GIB), BLOCK_LARGE);
        assert_eq!(choose_block_size(12 * GIB), BLOCK_LARGE);
        assert_eq!(choose_block_size(16 * GIB), BLOCK_LARGE);
        assert_eq!(choose_block_size_for_res(8 * GIB, 3840 * 2160), BLOCK_TIGHT_4K);
        assert_eq!(choose_block_size_for_res(8 * GIB, 1920 * 1080), BLOCK_TIGHT);
        assert_eq!(choose_block_size_for_res(12 * GIB, 3840 * 2160), BLOCK_LARGE);
    }

    struct MockPools {
        spare_target: AtomicUsize,
        empty_blocks: AtomicUsize,
        calls: AtomicUsize,
    }

    impl MockPools {
        fn new(empty_blocks: usize) -> Self {
            Self {
                spare_target: AtomicUsize::new(1),
                empty_blocks: AtomicUsize::new(empty_blocks),
                calls: AtomicUsize::new(0),
            }
        }

        fn set_spares(&self, count: usize) -> bool {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.spare_target.store(count, Ordering::Relaxed);
            let empty = self.empty_blocks.load(Ordering::Relaxed);
            if empty > count {
                let release = (empty - count).min(MAX_SHED_PER_TICK as usize);
                self.empty_blocks.store(empty - release, Ordering::Relaxed);
                empty - release > count
            } else {
                false
            }
        }
    }

    #[test]
    fn desired_before_init_and_pre_publish_updates_are_not_lost() {
        let mut state = SpareState::new(2);
        let pools = MockPools::new(0);

        // Updates before allocator creation only record `desired`.
        assert!(!state.update(12, None::<&MockPools>, |p, c| p.set_spares(c)));
        assert_eq!(state.desired, 12);
        assert_eq!(state.applied, None);
        assert_eq!(pools.calls.load(Ordering::Relaxed), 0);

        // Allocator init reads `desired` (12) under the lock and records `applied`.
        state.apply_initial(&pools, |p, c| p.set_spares(c));
        assert_eq!(state.applied, Some(12));
        assert_eq!(pools.spare_target.load(Ordering::Relaxed), 12);
        assert!(!state.has_excess);

        // Even if an update arrives while `ALLOCATOR.get()` still reports `None`
        // (between unlocking `SPARE_STATE` in init and `OnceLock` publication),
        // `applied` stays at the old count so the next call does not short-circuit.
        let mut raced = SpareState {
            desired: 2,
            applied: Some(2),
            has_excess: false,
        };
        let pools2 = MockPools::new(0);
        assert!(!raced.update(12, None::<&MockPools>, |p, c| p.set_spares(c)));
        assert_eq!(raced.desired, 12);
        assert_eq!(raced.applied, Some(2));
        assert!(raced.update(12, Some(&pools2), |p, c| p.set_spares(c)));
        assert_eq!(raced.applied, Some(12));
        assert_eq!(pools2.spare_target.load(Ordering::Relaxed), 12);
    }

    #[test]
    fn sheds_gradually_until_has_excess_clears_then_short_circuits() {
        let mut state = SpareState::new(12);
        let pools = MockPools::new(6);
        state.apply_initial(&pools, |p, c| p.set_spares(c));
        assert_eq!(pools.calls.load(Ordering::Relaxed), 1);

        // Drop target from 12 to 2 with 6 empty blocks: sheds 2 per tick (6->4->2).
        assert!(state.update(2, Some(&pools), |p, c| p.set_spares(c)));
        assert_eq!(pools.empty_blocks.load(Ordering::Relaxed), 4);
        assert!(state.has_excess);

        assert!(state.update(2, Some(&pools), |p, c| p.set_spares(c)));
        assert_eq!(pools.empty_blocks.load(Ordering::Relaxed), 2);
        assert!(!state.has_excess);

        // Once `!has_excess` and `applied == Some(2)`, repeated ticks short-circuit.
        let calls_before = pools.calls.load(Ordering::Relaxed);
        assert!(!state.update(2, Some(&pools), |p, c| p.set_spares(c)));
        assert_eq!(pools.calls.load(Ordering::Relaxed), calls_before);
    }

    #[test]
    fn concurrent_updates_stay_serialized_with_backend_state() {
        let state = Mutex::new(SpareState::new(2));
        let pools = MockPools::new(10);
        state
            .lock()
            .unwrap()
            .apply_initial(&pools, |p, c| p.set_spares(c));

        std::thread::scope(|scope| {
            for count in [12usize, 2usize, 8usize, 2usize] {
                let state = &state;
                let pools = &pools;
                scope.spawn(move || {
                    for i in 0..40 {
                        let target = if i % 2 == 0 { count } else { 2 };
                        let mut guard = state.lock().unwrap();
                        guard.update(target, Some(pools), |p, c| {
                            std::thread::yield_now();
                            p.set_spares(c)
                        });
                    }
                });
            }
        });

        let mut guard = state.lock().unwrap();
        assert_eq!(guard.applied, Some(pools.spare_target.load(Ordering::Relaxed)));
        assert_eq!(guard.applied, Some(guard.desired));

        // Draining back to 2 always converges and clears `has_excess`.
        for _ in 0..8 {
            guard.update(2, Some(&pools), |p, c| p.set_spares(c));
        }
        assert_eq!(guard.applied, Some(2));
        assert!(!guard.has_excess);
        assert_eq!(pools.spare_target.load(Ordering::Relaxed), 2);
        assert!(pools.empty_blocks.load(Ordering::Relaxed) <= 2);
    }
}
