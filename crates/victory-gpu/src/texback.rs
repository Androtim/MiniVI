//! Textures shaders write that the title's own code then reads on the CPU.
//! On the console the CPU and the GPU share memory, so what a compute pass
//! stores into a texture is in title memory for the CPU to read. Here it stays
//! in the texture's host copy. The title's ocean is one: its wave passes write
//! a 256x256 height map (R32_FLOAT) and a displacement map (R32G32_FLOAT), and
//! its CPU code samples both, which is what boats float on; it read memory
//! nothing had written (run rw1, `VICTORY_READ_WATCH=1`: about 30 places in
//! the title read those two kinds), and boats sank.
//!
//! For textures of the kinds in `VICTORY_TEXTURE_BACK` (comma-separated
//! `<width>x<height>f<format>`; unset or `1`: the four water formats found by
//! the upstream trace; `0`: none), a list in which shaders write one copies it
//! into a read-back buffer of ours when it closes, and once the list has run
//! the texels are tiled into the texture's title memory in the console's
//! layout, as the console's GPU would have left them.
//!
//! shortcut: by kind, not by texture: textures of those kinds the title never
//! reads are copied back too (about a megabyte per such list). The copy shows
//! what the list's last write left; a title read in between sees the frame
//! before, as it would before the console's GPU has run.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;

use crate::object::This;

/// Maximum retained capacity of a thread's tiling scratch buffer (4 MiB).
const TILED_CAP_MOST: usize = 4 << 20;

/// The kinds copied back: (width, height, format).
fn kinds() -> &'static [(u64, u32, u32)] {
    static KINDS: OnceLock<Vec<(u64, u32, u32)>> = OnceLock::new();
    KINDS.get_or_init(|| {
        const DEFAULT: &str = "256x256f41,256x256f16,64x64f16,128x128f36";
        let list = match std::env::var("VICTORY_TEXTURE_BACK").as_deref() {
            Ok("1") | Err(_) => DEFAULT.to_owned(),
            Ok(spec) => spec.to_owned(),
        };
        let kinds: Vec<(u64, u32, u32)> = list
            .split(',')
            .filter_map(|k| {
                let (size, format) = k.trim().split_once('f')?;
                let (w, h) = size.split_once('x')?;
                Some((w.parse().ok()?, h.parse().ok()?, format.parse().ok()?))
            })
            .collect();
        if !kinds.is_empty() {
            tracing::info!(?kinds, "textures of these kinds that shaders write are copied back into title memory (VICTORY_TEXTURE_BACK)");
        }
        kinds
    })
}

/// Whether title texture `resource` is of a kind copied back.
pub(crate) fn wanted(resource: This) -> bool {
    let kinds = kinds();
    !kinds.is_empty()
        && crate::resource::texture_kind(resource).is_some_and(|k| kinds.contains(&k))
}

/// An outstanding write to a specific allocation. Mapping and resource
/// changes invalidate only the writes that could touch the replaced memory.
struct Ticket {
    owner: usize,
    at: usize,
    end: usize,
    valid: AtomicBool,
}

static TICKETS: Mutex<Vec<Weak<Ticket>>> = Mutex::new(Vec::new());
static TRACKING: AtomicBool = AtomicBool::new(false);

fn track(owner: usize, at: usize, end: usize) -> Arc<Ticket> {
    let ticket = Arc::new(Ticket { owner, at, end, valid: AtomicBool::new(true) });
    let mut tickets = TICKETS.lock().unwrap_or_else(|e| e.into_inner());
    tickets.retain(|weak| weak.strong_count() != 0);
    tickets.push(Arc::downgrade(&ticket));
    TRACKING.store(true, Ordering::Relaxed);
    ticket
}

fn invalidate(matches: impl Fn(&Ticket) -> bool) {
    if !TRACKING.load(Ordering::Relaxed) {
        return;
    }
    TICKETS.lock().unwrap_or_else(|e| e.into_inner()).retain(|weak| {
        let Some(ticket) = weak.upgrade() else { return false };
        if matches(&ticket) {
            ticket.valid.store(false, Ordering::Release);
        }
        true
    });
}

pub(crate) fn released(owner: usize) {
    invalidate(|ticket| ticket.owner == owner);
}

pub(crate) fn replaced(at: usize) {
    invalidate(|ticket| ticket.at == at);
}

pub(crate) fn remapped(at: usize, len: usize) {
    let end = at.saturating_add(len);
    invalidate(|ticket| at < ticket.end && ticket.at < end);
}

pub(crate) struct Target {
    pub(crate) copy: Arc<crate::resource::HostTexture>,
    layout: victory_formats::texture::Layout,
    ticket: Arc<Ticket>,
}

impl Target {
    pub(crate) fn new(resource: This) -> Option<Self> {
        // Keep the host copy independently of the title's resource lifetime.
        let copy = crate::resource::host_copy(resource)?;
        let _mapping = crate::watch::title_memory_reading();
        let (layout, at, size) = crate::resource::title_texture(resource)?;
        let end = at.checked_add(size).filter(|&end| at != 0 && end > at)?;
        let ticket = track(resource as usize, at, end);
        Some(Self { copy, layout, ticket })
    }

    pub(crate) fn owner(&self) -> usize { self.ticket.owner }
}

type FootprintKey = (u64, u32, u16, u16, i32);

struct Footprints {
    subresources: Vec<(D3D12_PLACED_SUBRESOURCE_FOOTPRINT, u32)>,
    mips: u32,
    total: u64,
}

fn footprints_cache() -> &'static RwLock<HashMap<FootprintKey, Arc<Footprints>>> {
    static CACHE: OnceLock<RwLock<HashMap<FootprintKey, Arc<Footprints>>>> = OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(HashMap::new()))
}

fn footprints_of(device: &ID3D12Device, desc: &D3D12_RESOURCE_DESC) -> Option<Arc<Footprints>> {
    let key: FootprintKey = (desc.Width, desc.Height, desc.DepthOrArraySize, desc.MipLevels, desc.Format.0);
    if let Some(found) = footprints_cache().read().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return Some(found.clone());
    }
    let mips = u32::from(desc.MipLevels.max(1));
    let subresources_count = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        mips
    } else {
        mips * u32::from(desc.DepthOrArraySize.max(1))
    };
    let n = subresources_count as usize;
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n];
    let mut rows = vec![0u32; n];
    let mut total = 0u64;
    // SAFETY: out arrays of `n` entries.
    unsafe {
        device.GetCopyableFootprints(
            desc,
            0,
            subresources_count,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            Some(&mut total),
        )
    };
    // The last footprint's advertised extent can omit row-end padding.
    // The tiler reads a pitched slice, so the mapped buffer must include it.
    for (footprint, &row_count) in footprints.iter().zip(&rows) {
        let format = footprint.Footprint;
        let pitched = u64::from(format.RowPitch)
            .checked_mul(u64::from(row_count))?
            .checked_mul(u64::from(format.Depth))?;
        total = total.max(footprint.Offset.checked_add(pitched)?);
    }
    let subresources = footprints.into_iter().zip(rows).collect();
    let entry = Arc::new(Footprints { subresources, mips, total });
    let mut cache = footprints_cache().write().unwrap_or_else(|e| e.into_inner());
    Some(cache.entry(key).or_insert_with(|| entry).clone())
}

/// The readback resources and the allocation the pixels belong to.
pub(crate) struct Back {
    buffer: Option<crate::host::TextureReadback>,
    footprints: Arc<Footprints>,
    layout: victory_formats::texture::Layout,
    ticket: Arc<Ticket>,
}

impl Back {
    pub(crate) fn range(&self) -> (usize, usize) {
        (self.ticket.at, self.ticket.end)
    }

    #[cfg(test)]
    pub(crate) fn test_range(at: usize, end: usize) -> Self {
        use victory_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};
        let tex = Texture::new(&TextureDesc {
            dimension: Dimension::Tex2d,
            width: 1,
            height: 1,
            depth_or_array: 1,
            mips: 1,
            format: 41,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        })
        .expect("1x1 test layout");
        Self {
            buffer: None,
            footprints: Arc::new(Footprints { subresources: Vec::new(), mips: 1, total: 0 }),
            layout: tex.planes.into_iter().next().expect("single plane").layout,
            ticket: track(0, at, end),
        }
    }
}

/// Records a host copy from a texture already in COPY_SOURCE.
pub(crate) fn record(list: &ID3D12GraphicsCommandList, target: Target) -> Option<Back> {
    if !target.ticket.valid.load(Ordering::Acquire) {
        return None;
    }
    let host = crate::host::host()?;
    let texture = &target.copy.texture;
    // SAFETY: a live texture kept through the command list's state tracking.
    let desc = unsafe { texture.GetDesc() };
    let footprints = footprints_of(&host.device, &desc)?;
    let buffer = host.texture_readback_buffer(footprints.total)?;
    let raw_dst = buffer.resource().resource();
    for (i, (footprint, _)) in footprints.subresources.iter().enumerate() {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(raw_dst) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
        };
        // SAFETY: an open list; the texture is in the copy-source state.
        unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
    Some(Back {
        buffer: Some(buffer),
        footprints,
        layout: target.layout,
        ticket: target.ticket,
    })
}

std::thread_local! {
    static TILED: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static TITLE: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn with_scratch<R>(
    cell: &'static std::thread::LocalKey<RefCell<Vec<u8>>>,
    size: usize,
    f: impl FnOnce(&mut [u8]) -> R,
) -> R {
    cell.with(|cell| {
        if let Ok(mut scratch) = cell.try_borrow_mut() {
            if scratch.len() < size {
                scratch.resize(size, 0);
            }
            let out = f(&mut scratch[..size]);
            if scratch.capacity() > TILED_CAP_MOST {
                *scratch = Vec::new();
            }
            out
        } else {
            let mut fallback = vec![0u8; size];
            f(&mut fallback)
        }
    })
}

/// Once the list has run, tile its texels back into the same title allocation.
pub(crate) fn land(back: &Back) {
    static COPIED: AtomicU64 = AtomicU64::new(0);
    static STALE: AtomicU64 = AtomicU64::new(0);
    let _mapping = crate::watch::title_memory_reading();
    let _ticket_guard = TICKETS.lock().unwrap_or_else(|e| e.into_inner());
    if !back.ticket.valid.load(Ordering::Acquire) {
        let skipped = STALE.fetch_add(1, Ordering::Relaxed) + 1;
        if skipped.is_power_of_two() {
            tracing::info!(skipped, "skipping texture readbacks whose title allocation changed");
        }
        return;
    }
    let Some(buffer) = &back.buffer else {
        return;
    };
    let (at, end) = back.range();
    let size = end - at;
    let data = buffer.resource().data();
    let capacity = buffer.capacity() as usize;
    let check_same = same();
    let landed: Option<(usize, usize)> = with_scratch(&TILED, size, |tiled| {
        // Keep title bytes the subresources do not cover.
        if !crate::host::read_into(at as *const u8, tiled) {
            return None;
        }
        let tile_and_write = |tiled: &mut [u8], title: Option<&[u8]>| -> Option<(usize, usize)> {
            for (i, (footprint, rows)) in back.footprints.subresources.iter().enumerate() {
                let mips = back.footprints.mips;
                let (mip, slice) = (i as u32 % mips, i as u32 / mips);
                let f = footprint.Footprint;
                let pitch = f.RowPitch as usize;
                let len = pitch * (*rows as usize) * (f.Depth as usize);
                let offset = footprint.Offset as usize;
                if offset.saturating_add(len) > capacity {
                    return None;
                }
                // SAFETY: persistently mapped `D3D12_HEAP_TYPE_READBACK` buffer of
                // `capacity` bytes, written by the GPU list whose fence has completed.
                let linear = unsafe { std::slice::from_raw_parts(data.add(offset), len) };
                if let Err(e) = back.layout.tile(tiled, mip, slice, linear, pitch, pitch * (*rows as usize)) {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| tracing::warn!(?e, mip, slice, "a texture copied back could not be tiled"));
                    return None;
                }
            }
            // With `same`: only from the first to the last byte that differs from
            // title memory, and nothing when none does.
            let (from, to) = match title {
                Some(title) => diff_range(tiled, title),
                None => (0, size),
            };
            if to > from {
                crate::host::copy_mapped((at + from) as *mut u8, tiled[from..].as_ptr(), to - from, true);
            }
            Some((from, to))
        };
        if check_same {
            with_scratch(&TITLE, size, |title| {
                title.copy_from_slice(tiled);
                tile_and_write(tiled, Some(title))
            })
        } else {
            tile_and_write(tiled, None)
        }
    });
    let Some((from, to)) = landed else {
        return;
    };
    PUT.fetch_add((to - from) as u64, Ordering::Relaxed);
    if to == from {
        SAME.fetch_add(1, Ordering::Relaxed);
    }
    let copied = COPIED.fetch_add(1, Ordering::Relaxed) + 1;
    if copied == 1 || copied.is_multiple_of(128) {
        let stats = buffer.stats();
        if check_same {
            let (put, unchanged) = (PUT.load(Ordering::Relaxed), SAME.load(Ordering::Relaxed));
            tracing::info!(
                copied,
                bytes = size,
                unchanged,
                put_mb = put as f64 / 1e6,
                created = stats.created,
                reused = stats.reused,
                allocation_failures = stats.allocation_failures,
                allocation_us = stats.allocation_us,
                peak_allocation_us = stats.peak_allocation_us,
                active_buffers = stats.active_buffers,
                active_bytes = stats.active_bytes,
                peak_active_bytes = stats.peak_active_bytes,
                idle_bytes = stats.idle_bytes,
                peak_idle_bytes = stats.peak_idle_bytes,
                "texture readback landed (VICTORY_TEXBACK_SAME=1)"
            );
        } else {
            tracing::info!(
                copied,
                bytes = size,
                created = stats.created,
                reused = stats.reused,
                allocation_failures = stats.allocation_failures,
                allocation_us = stats.allocation_us,
                peak_allocation_us = stats.peak_allocation_us,
                active_buffers = stats.active_buffers,
                active_bytes = stats.active_bytes,
                peak_active_bytes = stats.peak_active_bytes,
                idle_bytes = stats.idle_bytes,
                peak_idle_bytes = stats.peak_idle_bytes,
                "texture readback landed"
            );
        }
    }
}

/// Half-open byte span `[from, to)` covering the first to the last byte where
/// `tiled` differs from `title`, or `(0, 0)` when both slices match.
fn diff_range(tiled: &[u8], title: &[u8]) -> (usize, usize) {
    let len = tiled.len().min(title.len());
    let Some(first) = tiled[..len].iter().zip(&title[..len]).position(|(a, b)| a != b) else {
        return (0, 0);
    };
    let tail = tiled[..len]
        .iter()
        .zip(&title[..len])
        .rev()
        .position(|(a, b)| a != b)
        .unwrap_or(0);
    (first, len - tail)
}

/// Bytes put into title memory, and landings that put none.
static PUT: AtomicU64 = AtomicU64::new(0);
static SAME: AtomicU64 = AtomicU64::new(0);

/// Whether a landing puts only the bytes that differ from title memory
/// (`VICTORY_TEXBACK_SAME=1`; off by default). Each landing is tiled and
/// written before the title is told its submission ran.
fn same() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_TEXBACK_SAME"))
}


/// Register the initialized upload row copied by the host's test list as a
/// linear 1x1 readback, so it goes through the real landing/reset path.
#[cfg(test)]
pub(crate) fn buffer_back_for_test(buffer: crate::host::TextureReadback, dst: &mut [u8; 256]) -> Back {
    use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};
    let layout = Layout::new(&Desc {
        dimension: Dimension::Tex2d,
        width: 1,
        height: 1,
        depth: 1,
        mips: 1,
        element_bytes: 4,
        block: 1,
        samples: 1,
        swizzle: Swizzle::LINEAR,
    })
    .unwrap();
    assert_eq!(layout.size, dst.len() as u64);
    let at = dst.as_mut_ptr() as usize;
    Back {
        buffer: Some(buffer),
        footprints: Arc::new(Footprints {
            subresources: vec![(
                D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
                        Width: 1,
                        Height: 1,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
                1,
            )],
            mips: 1,
            total: 256,
        }),
        layout,
        ticket: track(at, at, at + dst.len()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_readbacks_for_changed_allocations_are_invalidated() {
        let first = track(91, 0x1000, 0x2000);
        let next = track(92, 0x2000, 0x3000);
        let far = track(93, 0x4000, 0x5000);

        remapped(0x0f00, 0x200);
        assert!(!first.valid.load(Ordering::Acquire));
        assert!(next.valid.load(Ordering::Acquire));
        replaced(0x2000);
        assert!(!next.valid.load(Ordering::Acquire));
        assert!(far.valid.load(Ordering::Acquire));

        released(93);
        assert!(!far.valid.load(Ordering::Acquire));
        assert!(track(94, 0x2000, 0x3000).valid.load(Ordering::Acquire));
    }

    #[test]
    fn diff_range_finds_minimal_changed_span() {
        let base = vec![0xAAu8; 64];
        assert_eq!(diff_range(&base, &base), (0, 0));

        let mut one = base.clone();
        one[17] = 0x55;
        assert_eq!(diff_range(&one, &base), (17, 18));

        let mut span = base.clone();
        span[8] = 1;
        span[50] = 2;
        assert_eq!(diff_range(&span, &base), (8, 51));

        let mut ends = base.clone();
        ends[0] = 9;
        ends[63] = 9;
        assert_eq!(diff_range(&ends, &base), (0, 64));
    }

    #[test]
    fn tiled_scratch_retains_normal_sizes_and_releases_oversized_buffers() {
        with_scratch(&TILED, 512 << 10, |s| assert_eq!(s.len(), 512 << 10));
        TILED.with(|c| assert!(c.borrow().capacity() >= 512 << 10 && c.borrow().capacity() <= TILED_CAP_MOST));
        with_scratch(&TILED, TILED_CAP_MOST + 4096, |s| assert_eq!(s.len(), TILED_CAP_MOST + 4096));
        TILED.with(|c| assert_eq!(c.borrow().capacity(), 0, "oversized tiling scratch must not stay pinned"));
    }

    #[test]
    fn footprints_of_caches_by_texture_shape() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32_FLOAT,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let a = footprints_of(&host.device, &desc).expect("footprints");
        let b = footprints_of(&host.device, &desc).expect("cached footprints");
        assert!(Arc::ptr_eq(&a, &b));
        assert!(a.total >= 256 * 256 * 8);
    }
}
