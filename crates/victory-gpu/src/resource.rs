//! Heaps, committed and placed resources, and resource sizes.
//!
//! Heaps and resources are host memory and a resource's GPU address is its
//! CPU address, as on the console; textures also get a host copy, and
//! buffers a host copy when a draw reads them (`shadow`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::ptr::NonNull;

use victory_formats::texture;

use crate::object::{
    self, E_INVALIDARG, E_OUTOFMEMORY, HEAP, HRESULT, Iid, Object, RESOURCE, S_OK, Table, This,
    guid,
};

/// The interfaces every device child also answers for.
pub(crate) const PAGEABLE_IIDS: [Iid; 3] = [
    guid(
        0x63ee58fb,
        0x1268,
        0x4835,
        [0x86, 0xda, 0xf0, 0x08, 0xce, 0x62, 0xf0, 0xd6],
    ),
    guid(
        0x905db94b,
        0xa00c,
        0x4140,
        [0x9d, 0xf5, 0x2b, 0x64, 0xca, 0x9e, 0xa3, 0x57],
    ),
    guid(
        0xc4fec28f,
        0x7966,
        0x4e95,
        [0x9f, 0x94, 0xf4, 0x31, 0xcb, 0x56, 0xc3, 0xb8],
    ),
];
const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x6b3b2502,
        0x6e51,
        0x45b3,
        [0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];
const RESOURCE_IIDS: [Iid; 4] = [
    guid(
        0x696442be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const KIB_64: u64 = 64 << 10;
const MIB_4: u64 = 4 << 20;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapProperties {
    kind: u32,
    cpu_pages: u32,
    pool: u32,
    creation_nodes: u32,
    visible_nodes: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    size: u64,
    properties: HeapProperties,
    alignment: u64,
    flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResourceDesc {
    dimension: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
}

#[cfg(windows)]
impl ResourceDesc {
    /// The texture of this one's levels from `base` on.
    fn from_level(&self, base: u32) -> ResourceDesc {
        let mut d = *self;
        if base > 0 {
            d.width = (d.width >> base).max(1);
            d.height = (d.height >> base).max(1);
            d.mip_levels -= base as u16;
        }
        d
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AllocationInfo {
    size: u64,
    alignment: u64,
}

const _: () = assert!(size_of::<HeapProperties>() == 20);
const _: () = assert!(size_of::<HeapDesc>() == 48);
// normal_placed (descriptor.rs) clears the padding words on either side of these spans.
const _: () = assert!(std::mem::offset_of!(ResourceDesc, alignment) == 8);
const _: () = assert!(std::mem::offset_of!(ResourceDesc, flags) == 48);
const _: () = assert!(size_of::<ResourceDesc>() == 56);

const BUFFER: u32 = 1;
const TEXTURE_3D: u32 = 4;

/// Bytes per element and the element's width in texels (4 for block
/// compression), by DXGI format number. `None` for 1-bit and video
/// formats. The console adds 116/117 (10-bit float color), 118-120 (16-bit
/// depth with 8-bit stencil, two planes: 3 bytes per texel), 189 (signed
/// 10-bit color), 190 (two 4-bit channels) and 191 (24/8 color).
pub(crate) fn element(format: u32) -> Option<(u64, u64)> {
    Some(match format {
        1..=4 => (16, 1),
        5..=8 => (12, 1),
        9..=22 => (8, 1),
        23..=47 | 67 | 87..=93 | 116 | 117 | 189 | 191 => (4, 1),
        118..=120 => (3, 1),
        48..=59 | 68 | 69 | 85 | 86 | 115 => (2, 1),
        60..=65 | 190 => (1, 1),
        70..=72 | 79..=81 => (8, 4),
        73..=78 | 82..=84 | 94..=99 => (16, 4),
        _ => return None,
    })
}

/// A texture's layout in console memory, as the console's layout library
/// gives it (`victory-hle`'s `xg` serves the same): the description's
/// layout field is `0x100 | swizzle mode`, 1 linear, 0 the library's pick.
pub(crate) fn texture_layout(desc: &ResourceDesc) -> Option<texture::Texture> {
    use texture::{Dimension, Swizzle, TextureDesc};
    const TEXTURE_1D: u32 = 2;
    const TEXTURE_2D: u32 = 3;
    const RENDER_TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    let dimension = match desc.dimension {
        TEXTURE_1D => Dimension::Tex1d,
        TEXTURE_2D => Dimension::Tex2d,
        TEXTURE_3D => Dimension::Tex3d,
        _ => return None,
    };
    let swizzle = match desc.layout {
        0 if dimension == Dimension::Tex1d => Swizzle::LINEAR,
        0 if desc.flags & DEPTH != 0 => Swizzle::SW_64KB_Z_X,
        0 if desc.flags & RENDER_TARGET != 0 => Swizzle::SW_64KB_R_X,
        0 => Swizzle::SW_4KB_S,
        1 => Swizzle::LINEAR,
        l if l & !0xff == 0x100 => Swizzle(l & 0xff),
        _ => return None,
    };
    texture::Texture::new(&TextureDesc {
        dimension,
        width: u32::try_from(desc.width).ok()?,
        height: desc.height,
        depth_or_array: u32::from(desc.depth_or_array_size),
        mips: u32::from(desc.mip_levels),
        format: desc.format,
        samples: desc.sample_count.max(1),
        swizzle,
    })
    .ok()
}

/// Bytes and alignment a resource takes: buffers their width (64 KiB
/// aligned), textures their console layout (formats it does not know:
/// every mip of every array slice and sample, packed, 64 KiB aligned),
/// rounded up to the alignment.
fn footprint(desc: &ResourceDesc) -> Option<AllocationInfo> {
    if desc.dimension != BUFFER
        && let Some(t) = texture_layout(desc)
    {
        // As the console: the layout's own alignment unless more is asked
        // (4 KiB for 4 KiB modes, where PC says 64 KiB).
        // The title keeps these sizes in its texture tables, and its streaming
        // asserts when they disagree with the streamed layout.
        let alignment = desc.alignment.max(t.alignment);
        if !alignment.is_power_of_two() {
            return None;
        }
        return Some(AllocationInfo {
            size: t.size.checked_next_multiple_of(alignment)?,
            alignment,
        });
    }
    let bytes = if desc.dimension == BUFFER {
        desc.width
    } else {
        let (element, block) = element(desc.format)?;
        let (depth, slices) = if desc.dimension == TEXTURE_3D {
            (u64::from(desc.depth_or_array_size), 1)
        } else {
            (1, u64::from(desc.depth_or_array_size))
        };
        let height = u64::from(desc.height);
        let mips = mip_count(desc);
        let mut chain = 0u64;
        for mip in 0..mips.min(64) {
            let w = (desc.width >> mip).max(1).div_ceil(block);
            let h = (height >> mip).max(1).div_ceil(block);
            let d = (depth >> mip).max(1);
            chain = chain.checked_add(w.checked_mul(h)?.checked_mul(d)?.checked_mul(element)?)?;
        }
        chain
            .checked_mul(slices)?
            .checked_mul(u64::from(desc.sample_count.max(1)))?
    };
    if bytes == 0 {
        return None;
    }
    let minimum = if desc.sample_count > 1 { MIB_4 } else { KIB_64 };
    let alignment = desc.alignment.max(minimum);
    if !alignment.is_power_of_two() {
        return None;
    }
    Some(AllocationInfo {
        size: bytes.checked_next_multiple_of(KIB_64)?,
        alignment,
    })
}

/// A format as the host has it. The console's 16-bit depth with stencil
/// (and its typeless views) has no PC format: the 24-bit ones stand in.
pub(crate) fn pc_format(format: u32) -> u32 {
    match format {
        118 => 45,
        119 => 46,
        120 => 47,
        other => other,
    }
}

/// The format of a texture the host GPU renders to or writes as unordered
/// access, for the title's `format`. The console's GPU does both with the
/// 16-bit colour formats B5G5R5A1 (86) and B4G4R4A4 (115), and
/// the title has full-screen targets in both; a host that refuses either use
/// (NVIDIA) refused the whole texture, so every pass that wrote it drew
/// nothing. There 8-bit RGBA stands in: the same channels in the same
/// order, every 4-bit level exact and every 5-bit level within 1/510.
/// The title also renders to R9G9B9E5 (67), which no PC GPU does: 16-bit
/// float RGBA stands in, with at least R9G9B9E5's precision and range.
/// The title's pipelines and views of such targets name the stand-in too
/// ([`view_format`], the host view checks).
/// shortcut: copies between such a target and a texture the title fills
/// itself in the 16-bit format are skipped ([`stands_in`]); convert them
/// if a pass turns out to need one.
#[cfg(windows)]
fn supports_colour_target(
    support: &windows::Win32::Graphics::Direct3D12::D3D12_FEATURE_DATA_FORMAT_SUPPORT,
) -> bool {
    use windows::Win32::Graphics::Direct3D12::*;
    let views = D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0
        | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0;
    // A typed UAV descriptor may be supported without shader stores.
    support.Support1.0 & views == views
        && support.Support2.0 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0 != 0
}

pub(crate) fn target_format(format: u32) -> u32 {
    const STAND_INS: [(u32, u32); 3] = [(86, 28), (115, 28), (67, 10)];
    let Some(i) = STAND_INS.iter().position(|&(f, _)| f == format) else {
        return format;
    };
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::*;
        static REFUSED: std::sync::OnceLock<[bool; 3]> = std::sync::OnceLock::new();
        let refused = REFUSED.get_or_init(|| {
            STAND_INS.map(|(f, to)| {
                let Some(host) = crate::host::host() else {
                    return false;
                };
                let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
                    Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(f as i32),
                    ..Default::default()
                };
                // SAFETY: a plain query into our own structure.
                let asked = unsafe {
                    host.device.CheckFeatureSupport(
                        D3D12_FEATURE_FORMAT_SUPPORT,
                        (&raw mut support).cast(),
                        size_of_val(&support) as u32,
                    )
                };
                let refused = asked.is_err() || !supports_colour_target(&support);
                if refused {
                    tracing::info!(format = f, stand_in = to, "the host does not render to this format: a stand-in is used");
                }
                refused
            })
        });
        if refused[i] {
            return STAND_INS[i].1;
        }
    }
    format
}

/// Whether the host copy of the title texture `this` is in a stand-in
/// format ([`target_format`]): its texels are not laid out as the title's.
#[cfg(windows)]
pub(crate) fn stands_in(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let own = pc_format(resource(this).desc.format);
    target_format(own) != own
        && host_resource(this)
            // SAFETY: a live resource.
            .is_some_and(|host| unsafe { host.GetDesc() }.Format.0 as u32 == target_format(own))
}

/// Depth textures the title also asks unordered access for (the console
/// allows both; the host copy loses the unordered access): how many were
/// made, and how often such a texture was bound as the depth target,
/// cleared as depth, and asked for an unordered access view the host could
/// not give. Measured to decide what such textures need (a colour twin, or
/// to be colour textures altogether).
pub(crate) static DEPTH_UNORDERED: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Whether the title asked for both depth and unordered access for `this`.
#[cfg(windows)]
pub(crate) fn depth_and_unordered(this: This) -> bool {
    !this.is_null() && {
        let r = resource(this);
        r.desc.dimension != BUFFER && r.desc.flags & 6 == 6
    }
}

/// The colour twin of a depth texture the title also writes as unordered
/// access. The console allows both on one texture; the host gives a depth
/// texture no unordered access, so shaders write a colour texture of the
/// same size and format family instead, and one is copied into the other
/// when a side is used after the other was written
/// (`HostList::twin_use`).
/// shortcut: whole textures are copied, not the mips and slices written.
/// A depth texture with a stencil plane gets a twin for each plane (
/// the title's tiled lighting writes each pixel's material class into
/// the depth plane and masks into the stencil plane, then draws each class
/// with the depth test "equal"): the stencil plane's is copied through a
/// buffer, the depth plane's is drawn into the plane by a pass of ours
/// (`HostList::pass_plane`). Unordered access views of a multisampled
/// texture stay null.
#[cfg(windows)]
pub(crate) struct Twin {
    /// The colour texture and the state it is in, as a host copy's.
    pub(crate) colour: std::sync::Arc<HostTexture>,
    /// Which side lacks what the other was written last, after the lists
    /// submitted so far: bit 0 the depth texture, bit 1 the twin.
    pub(crate) behind: std::sync::atomic::AtomicU32,
    /// For a depth texture with a stencil plane, `colour` is the twin of
    /// that plane (8 bits a texel) and this the buffer the two are copied
    /// through: no colour format shares a family with a depth-stencil
    /// format, but the host copies between a buffer and one plane.
    pub(crate) through: Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
    /// For a depth texture with a stencil plane: the twin of its depth
    /// plane, 16 bits a texel for the console's 16-bit depth-stencil
    /// formats and a 32-bit float otherwise. No host colour format holds
    /// the bits of a 24-bit depth plane, so the two are not copied: a pass
    /// draws the twin into the plane.
    pub(crate) plane: Option<std::sync::Arc<HostTexture>>,
}

#[cfg(windows)]
impl Drop for Twin {
    fn drop(&mut self) {
        TWINS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Colour twins alive, depth textures with unordered access left without
/// one, and the copies recorded into depth textures and into twins since
/// the last frame-rate line.
#[cfg(windows)]
pub(crate) static TWINS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Depth planes drawn from their twins by the pass since the last
/// frame-rate line; and since the start, how often a depth plane's twin
/// lacked what was written to the plane (not given to it), and how often a
/// depth plane was used in the list that had written its twin, before the
/// pass (which runs when the list closes).
#[cfg(windows)]
pub(crate) static PLANES: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(windows)]
enum TwinCell {
    Empty,
    Live(std::sync::Arc<Twin>),
    Retired(std::sync::Weak<Twin>),
}

/// Shared lazy twin state for a depth+UAV texture so open command lists
/// can resolve a later-materialized twin without holding raw `Resource`
/// pointers across `Drop`.
#[cfg(windows)]
pub(crate) struct TwinSlot {
    twin: std::sync::Mutex<TwinCell>,
    has_twin: std::sync::atomic::AtomicBool,
    depth_written: std::sync::atomic::AtomicBool,
    twin_refused: std::sync::atomic::AtomicBool,
}

#[cfg(windows)]
impl TwinSlot {
    fn new() -> Self {
        Self {
            twin: std::sync::Mutex::new(TwinCell::Empty),
            has_twin: std::sync::atomic::AtomicBool::new(false),
            depth_written: std::sync::atomic::AtomicBool::new(false),
            twin_refused: std::sync::atomic::AtomicBool::new(false),
        }
    }

    pub(crate) fn existing_twin(&self) -> Option<std::sync::Arc<Twin>> {
        if !self.has_twin.load(std::sync::atomic::Ordering::SeqCst) {
            return None;
        }
        match &*self.twin.lock().unwrap_or_else(|e| e.into_inner()) {
            TwinCell::Live(t) => Some(t.clone()),
            TwinCell::Retired(w) => w.upgrade(),
            TwinCell::Empty => None,
        }
    }

    fn mark_depth_written(&self) {
        self.depth_written.store(true, std::sync::atomic::Ordering::SeqCst);
    }

    fn retire(&self) {
        let mut guard = self.twin.lock().unwrap_or_else(|e| e.into_inner());
        if let TwinCell::Live(twin) = std::mem::replace(&mut *guard, TwinCell::Empty) {
            *guard = TwinCell::Retired(std::sync::Arc::downgrade(&twin));
            drop(guard);
            crate::host::retire(twin);
        }
    }
}

/// Initial `behind` mask when lazily creating a depth twin: bit 1 set (`2`)
/// when the depth texture was already written as DSV/clear before its twin
/// was materialized, `0` otherwise.
#[cfg(any(windows, test))]
pub(crate) fn initial_twin_behind(depth_written: bool) -> u32 {
    if depth_written { 2 } else { 0 }
}

/// Ensures the colour twin of `this` exists if it can have one (`make`), or
/// returns the already-created twin without allocating (`!make`).
#[cfg(windows)]
fn ensure_twin(this: This, make: bool) -> Option<std::sync::Arc<Twin>> {
    use std::sync::atomic::Ordering::{Acquire, Relaxed, SeqCst};
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    let slot = r.host.twin.as_ref()?;
    if !make {
        return slot.existing_twin();
    }
    if let Some(twin) = slot.existing_twin() {
        return Some(twin);
    }
    if slot.twin_refused.load(Relaxed) {
        return None;
    }
    let host = hosted(this, true)?;
    let mut guard = slot.twin.lock().unwrap_or_else(|e| e.into_inner());
    match &*guard {
        TwinCell::Live(t) => return Some(t.clone()),
        TwinCell::Retired(w) => return w.upgrade(),
        TwinCell::Empty => {}
    }
    if slot.twin_refused.load(Relaxed) {
        return None;
    }
    let depth_written = slot.depth_written.load(Acquire);
    let made = twin_texture(&r.desc, &host.texture, depth_written);
    tracing::info!(
        resource = ?this,
        desc = ?r.desc,
        twin = made.is_some(),
        depth_written,
        "depth texture twin materialized on UAV use"
    );
    if let Some(ref twin) = made {
        *guard = TwinCell::Live(twin.clone());
        slot.has_twin.store(true, SeqCst);
        // Re-check after publishing `has_twin` so a concurrent depth write whose
        // `existing_twin` missed `has_twin` still marks the new twin behind.
        if slot.depth_written.load(SeqCst) {
            twin.behind.fetch_or(2, Relaxed);
        }
    } else {
        slot.twin_refused.store(true, Relaxed);
    }
    made
}

/// Marks a depth+UAV texture as having been written through depth/clear before
/// any lazy twin was created, returning its shared [`TwinSlot`] if applicable.
#[cfg(windows)]
pub(crate) fn mark_depth_written(this: This) -> Option<std::sync::Arc<TwinSlot>> {
    if this.is_null() {
        return None;
    }
    let slot = resource(this).host.twin.as_ref()?.clone();
    slot.mark_depth_written();
    Some(slot)
}

/// The shared [`TwinSlot`] of a depth+UAV texture, if `this` can have a twin.
#[cfg(windows)]
pub(crate) fn twin_slot(this: This) -> Option<std::sync::Arc<TwinSlot>> {
    (!this.is_null()).then(|| resource(this).host.twin.clone()).flatten()
}

/// The colour twin of title texture `this`, created lazily on UAV use.
#[cfg(windows)]
pub(crate) fn twin(this: This) -> Option<std::sync::Arc<Twin>> {
    ensure_twin(this, true)
}

/// The colour twin of title texture `this` if already created, without making one.
#[cfg(windows)]
pub(crate) fn existing_twin(this: This) -> Option<std::sync::Arc<Twin>> {
    ensure_twin(this, false)
}

/// The twin's texture, for the unordered access views of `this` (created lazily).
#[cfg(windows)]
pub(crate) fn twin_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    let twin = ensure_twin(this, true)?;
    // SAFETY: as in `host_resource`: the twin lives until the title
    // releases `this`.
    Some(unsafe { &*std::ptr::from_ref(&twin.colour.texture) })
}

/// The twin's texture if already created, without making one (for barriers).
#[cfg(windows)]
pub(crate) fn existing_twin_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    let twin = ensure_twin(this, false)?;
    // SAFETY: as in `twin_resource`.
    Some(unsafe { &*std::ptr::from_ref(&twin.colour.texture) })
}

/// The texture of the twin of the depth plane of `this`, a depth texture
/// with a stencil plane, for the unordered access views of that plane.
#[cfg(windows)]
pub(crate) fn twin_plane_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    let twin = ensure_twin(this, true)?;
    // SAFETY: as in `twin_resource`.
    twin.plane
        .as_ref()
        .map(|p| unsafe { &*std::ptr::from_ref(&p.texture) })
}

/// The colour twin for a texture described by `desc` whose host copy is
/// `depth`, if the title asks for depth and unordered access both and the
/// host can copy between the two: the same size, mips and slices in the
/// depth format's typeless family (R16 for 16-bit depth, R32 for 32-bit),
/// or R8 for the stencil plane of a format that has one, with unordered
/// access only. A format with a stencil plane gets a twin for its depth
/// plane too, R16 for the console's 16-bit depth-stencil formats and R32
/// otherwise. `VICTORY_DEPTH_TWINS=0` makes none (such views stay null),
/// `VICTORY_DEPTH_TWINS=stencil` only those of formats with a stencil
/// plane, `VICTORY_DEPTH_TWINS=nodepth` none for the depth planes of such
/// formats.
#[cfg(windows)]
fn twin_texture(
    desc: &ResourceDesc,
    depth: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    depth_written: bool,
) -> Option<std::sync::Arc<Twin>> {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Graphics::Direct3D12::*;
    const DEPTH_AND_UNORDERED: u32 = 6;
    const UNORDERED: u32 = 4;
    const UNORDERED_ACCESS: u32 = 0x8;
    // R32 and R16 typeless: the families of the depth formats of one plane.
    const ONE_PLANE: [u32; 2] = [39, 53];
    if desc.dimension == BUFFER || desc.flags & DEPTH_AND_UNORDERED != DEPTH_AND_UNORDERED {
        return None;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_none_or(|v| v != "0")) {
        return None;
    }
    // R32G8X24 and R24G8 typeless: depth with a stencil plane, whose twin
    // is R8 typeless.
    const WITH_STENCIL: [u32; 2] = [19, 44];
    const R8_TYPELESS: u32 = 60;
    let typeless = family(pc_format(desc.format));
    let stencil = WITH_STENCIL.contains(&typeless);
    static STENCIL_ONLY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let stencil_only = *STENCIL_ONLY
        .get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_some_and(|v| v == "stencil"));
    if !stencil && stencil_only {
        return None;
    }
    if !(stencil || ONE_PLANE.contains(&typeless)) || desc.sample_count > 1 {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    }
    let host = crate::host::host()?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags = UNORDERED;
    d.format = if stencil { R8_TYPELESS } else { typeless };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: the description has the host layout, as in `host_texture`;
    // the out pointer is ours.
    let made = unsafe {
        host.device.CreateCommittedResource(
            &heap,
            crate::host::not_resident(),
            (&raw const d).cast(),
            D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
            None,
            &mut texture,
        )
    };
    if let Err(e) = made {
        tracing::warn!(error = %e, desc = ?d, "no colour twin for a depth texture");
    }
    let Some(texture) = texture else {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    };
    let _ = crate::host::resident_soon(&host.device, &texture, false);
    crate::host::name(&texture, || {
        format!("depth twin {}x{} f{}", d.width, d.height, d.format)
    });
    // The buffer a stencil plane and its twin are copied through: as big
    // as the plane's mips and slices laid out for a copy (they follow the
    // depth plane's in the texture's subresources).
    let through = if stencil {
        // SAFETY: a live texture.
        let of = unsafe { depth.GetDesc() };
        let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
        let mut bytes = 0;
        // SAFETY: a plain query; the out pointer is ours.
        unsafe {
            host.device.GetCopyableFootprints(
                &of,
                planes,
                planes,
                0,
                None,
                None,
                None,
                Some(&mut bytes),
            );
        }
        let Some(buffer) = host.uav_buffer(bytes) else {
            TWINS[1].fetch_add(1, Relaxed);
            return None;
        };
        Some(buffer)
    } else {
        None
    };
    // The twin of the depth plane of a format with a stencil plane: R16
    // typeless (53) for the console's 16-bit depth-stencil formats (118 to
    // 120), whose shaders write 16-bit steps, R32 typeless (39) otherwise.
    static NO_PLANE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let no_plane = *NO_PLANE
        .get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_some_and(|v| v == "nodepth"));
    let plane = if stencil && !no_plane {
        d.format = if (118..=120).contains(&desc.format) {
            53
        } else {
            39
        };
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: as for the first twin.
        let made = unsafe {
            host.device.CreateCommittedResource(
                &heap,
                crate::host::not_resident(),
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
                None,
                &mut texture,
            )
        };
        if let Err(e) = made {
            tracing::warn!(error = %e, desc = ?d, "no twin for a depth plane");
        }
        texture.map(|texture| {
            let _ = crate::host::resident_soon(&host.device, &texture, false);
            crate::host::name(&texture, || {
                format!("depth plane twin {}x{} f{}", d.width, d.height, d.format)
            });
            std::sync::Arc::new(HostTexture::new(texture, UNORDERED_ACCESS))
        })
    } else {
        None
    };
    TWINS[0].fetch_add(1, Relaxed);
    Some(std::sync::Arc::new(Twin {
        colour: std::sync::Arc::new(HostTexture::new(texture, UNORDERED_ACCESS)),
        behind: std::sync::atomic::AtomicU32::new(initial_twin_behind(depth_written)),
        through,
        plane,
    }))
}

/// The typeless format of a format's family (itself if it has none).
pub(crate) fn family(format: u32) -> u32 {
    const FAMILIES: [(u32, u32); 22] = [
        (1, 4),
        (5, 8),
        (9, 14),
        (15, 18),
        (19, 22),
        (23, 25),
        (27, 32),
        (33, 38),
        (39, 43),
        (44, 47),
        (48, 52),
        (53, 59),
        (60, 64),
        (70, 72),
        (73, 75),
        (76, 78),
        (79, 81),
        (82, 84),
        (90, 91),
        (92, 93),
        (94, 96),
        (97, 99),
    ];
    match format {
        87 => 90,
        88 => 92,
        f => FAMILIES
            .iter()
            .find(|&&(first, last)| (first..=last).contains(&f))
            .map_or(f, |&(first, _)| first),
    }
}

/// sRGB formats and their linear twins.
pub(crate) const SRGB: [(u32, u32); 3] = [(29, 28), (91, 87), (93, 88)];

/// Views made in another format than their typed host texture's, since the
/// start ([`note_cast`]).
pub(crate) static CAST_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Notes a `kind` of view ("render target", "shader resource", ...) whose
/// title format `view` is not its typed host texture's `own`: D3D12 has
/// such a view read or write in the texture's format (shader views are
/// given it, `descriptor::host::fits`) or leaves it to the driver (render
/// targets), so an sRGB view of UNORM memory loses its conversion - linear
/// light stored in 8 bits without it keeps few steps in the dark. Each pair
/// is said once, with what the host allows of format casts.
/// shortcut: instrumentation for the posterised colours on NVIDIA
/// (2026-11-26); typeless host textures and the same format pass silently.
#[cfg(windows)]
pub(crate) fn note_cast(kind: &'static str, own: u32, view: u32) {
    if view == 0 || view == own || target_format(view) == own {
        return;
    }
    let typeless = family(own) == own && family(own + 1) == own;
    if typeless {
        return;
    }
    CAST_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    static SEEN: std::sync::Mutex<std::collections::BTreeSet<(&'static str, u32, u32)>> =
        std::sync::Mutex::new(std::collections::BTreeSet::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() < 128 && seen.insert((kind, own, view)) {
        let (fully_typed, relaxed) = casting_support();
        tracing::info!(
            kind,
            texture_format = own,
            view_format = view,
            same_family = family(own) == family(view),
            srgb_pair = SRGB.iter().any(|&(s, l)| (s == view && l == own) || (s == own && l == view)),
            host_casts_fully_typed = fully_typed,
            host_relaxed_casts = relaxed,
            "a view in another format than its typed host texture"
        );
    }
}

/// Whether the host may view a typed texture in another format of its
/// family (`CastingFullyTypedFormatSupported`), and in castable formats
/// named at creation (`RelaxedFormatCastingSupported`).
#[cfg(windows)]
pub(crate) fn casting_support() -> (bool, bool) {
    use windows::Win32::Graphics::Direct3D12::*;
    static SUPPORT: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
    *SUPPORT.get_or_init(|| {
        let Some(host) = crate::host::host() else {
            return (false, false);
        };
        let mut o3 = D3D12_FEATURE_DATA_D3D12_OPTIONS3::default();
        let mut o12 = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        // SAFETY: feature structures of their sizes.
        let (a, b) = unsafe {
            (
                host.device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS3,
                    (&raw mut o3).cast(),
                    size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS3>() as u32,
                ),
                host.device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS12,
                    (&raw mut o12).cast(),
                    size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
                ),
            )
        };
        let support = (
            a.is_ok() && o3.CastingFullyTypedFormatSupported.as_bool(),
            b.is_ok() && o12.RelaxedFormatCastingSupported.as_bool(),
        );
        tracing::info!(fully_typed = support.0, relaxed = support.1, "host format casting");
        support
    })
}

/// The format a view of a title texture must name when its host copy is
/// typeless (see [`DEPTH_FORMATS`], [`SRGB`]): the title's own; `None` if
/// the host copy is typed.
pub(crate) fn view_format(this: This) -> Option<u32> {
    // First: a view of no resource (a typed null view) has none.
    let host = host_resource(this)?;
    let own = pc_format(resource(this).desc.format);
    // SAFETY: a live resource.
    let format = unsafe { host.GetDesc() }.Format.0 as u32;
    // A stand-in target is typed.
    (format != own && format != target_format(own)).then_some(own)
}

/// Depth formats with their typeless family: depth textures that shaders
/// read are made typeless on the host, which only allows views of
/// typeless depth resources.
pub(crate) const DEPTH_FORMATS: [(u32, u32); 4] = [(20, 19), (40, 39), (45, 44), (55, 53)];

/// Mip levels, the full chain for 0.
fn mip_count(desc: &ResourceDesc) -> u32 {
    let depth = if desc.dimension == TEXTURE_3D {
        u64::from(desc.depth_or_array_size)
    } else {
        1
    };
    match desc.mip_levels {
        0 => {
            64 - desc
                .width
                .max(u64::from(desc.height))
                .max(depth)
                .max(1)
                .leading_zeros()
        }
        n => u32::from(n),
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlacedFootprint {
    pub(crate) offset: u64,
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    row_pitch: u32,
}

impl PlacedFootprint {
    /// The bytes it spans in a buffer: every row pitched but the last.
    pub(crate) fn bytes(&self) -> Option<u64> {
        let (element, block) = element(self.format)?;
        let lines = u64::from(self.height).div_ceil(block) * u64::from(self.depth);
        let last = u64::from(self.width).div_ceil(block) * element;
        Some(u64::from(self.row_pitch) * lines.saturating_sub(1) + last)
    }

    /// For a read back through a host buffer: this footprint at offset 0
    /// with its rows pitched as the host wants them (multiples of 256
    /// bytes), then the bytes that buffer needs, the bytes of a row, the
    /// rows, and the title's own pitch.
    pub(crate) fn host_rows(&self) -> Option<(PlacedFootprint, [u64; 4])> {
        let (element, block) = element(self.format)?;
        let lines = (u64::from(self.height).div_ceil(block) * u64::from(self.depth)).max(1);
        let row = u64::from(self.width).div_ceil(block) * element;
        let pitch = row.max(1).next_multiple_of(256);
        let host = PlacedFootprint {
            offset: 0,
            row_pitch: u32::try_from(pitch).ok()?,
            ..*self
        };
        Some((host, [pitch * lines, row, lines, u64::from(self.row_pitch)]))
    }
}
const _: () = assert!(size_of::<PlacedFootprint>() == 32);

const NO_FOOTPRINT: PlacedFootprint = PlacedFootprint {
    offset: u64::MAX,
    format: 0,
    width: 0,
    height: 0,
    depth: 0,
    row_pitch: 0,
};

/// One subresource's upload footprint (offset 0), row count and unpadded row size.
fn subresource(desc: &ResourceDesc, index: u32) -> Option<(PlacedFootprint, u32, u64)> {
    const PITCH: u64 = 256;
    if desc.dimension == BUFFER {
        let footprint = PlacedFootprint {
            offset: 0,
            format: 0,
            width: u32::try_from(desc.width).ok()?,
            height: 1,
            depth: 1,
            row_pitch: u32::try_from(desc.width.next_multiple_of(PITCH)).ok()?,
        };
        return (index == 0).then_some((footprint, 1, desc.width));
    }
    let mips = mip_count(desc);
    let slices = if desc.dimension == TEXTURE_3D {
        1
    } else {
        u32::from(desc.depth_or_array_size).max(1)
    };
    let mip = index % mips;
    let plane = index / mips / slices;
    let depth_stencil = matches!(desc.format, 19..=22 | 44..=47);
    // Each plane contains all the mip levels and array slices. Depth and
    // stencil copies use separate formats and 512-byte row alignment.
    let (format, pitch_alignment) = match (depth_stencil, plane) {
        (true, 0) => (39, 512), // DXGI_FORMAT_R32_TYPELESS
        (true, 1) => (60, 512), // DXGI_FORMAT_R8_TYPELESS
        (false, 0) => (desc.format, PITCH),
        _ => return None,
    };
    let (element, block) = element(format)?;
    let width = (desc.width >> mip).max(1).next_multiple_of(block);
    let height = (u64::from(desc.height) >> mip)
        .max(1)
        .next_multiple_of(block);
    let depth = if desc.dimension == TEXTURE_3D {
        (u32::from(desc.depth_or_array_size) >> mip).max(1)
    } else {
        1
    };
    let row_size = width / block * element;
    let footprint = PlacedFootprint {
        offset: 0,
        format,
        width: u32::try_from(width).ok()?,
        height: u32::try_from(height).ok()?,
        depth,
        row_pitch: u32::try_from(row_size.next_multiple_of(pitch_alignment)).ok()?,
    };
    Some((footprint, u32::try_from(height / block).ok()?, row_size))
}

/// Places subresources at 512-byte boundaries in an upload buffer.
/// Row pitch is aligned to 512 bytes for depth/stencil planes and 256 bytes
/// otherwise. Unknown sizes give the documented all-ones values.
pub(crate) extern "system" fn copyable_footprints(
    _: This,
    desc: *const ResourceDesc,
    first: u32,
    count: u32,
    base: u64,
    layouts: *mut PlacedFootprint,
    rows: *mut u32,
    row_sizes: *mut u64,
    total: *mut u64,
) {
    const PLACEMENT: u64 = 512;
    // SAFETY: the title passes a description (null is tolerated).
    let desc = unsafe { desc.as_ref() };
    let mut end = base;
    let mut known = desc.is_some();
    for i in 0..count {
        let one = desc.and_then(|d| subresource(d, first + i));
        let (layout, row_count, row_size) = match one {
            Some((mut footprint, row_count, row_size)) => {
                footprint.offset = end.next_multiple_of(PLACEMENT);
                let pitch = u64::from(footprint.row_pitch);
                let lines = u64::from(row_count) * u64::from(footprint.depth);
                end = footprint.offset + pitch * lines.saturating_sub(1) + row_size;
                (footprint, row_count, row_size)
            }
            None => {
                known = false;
                (NO_FOOTPRINT, u32::MAX, u64::MAX)
            }
        };
        let i = i as usize;
        // SAFETY: each output is null or holds `count` entries.
        unsafe {
            if !layouts.is_null() {
                layouts.add(i).write(layout);
            }
            if !rows.is_null() {
                rows.add(i).write(row_count);
            }
            if !row_sizes.is_null() {
                row_sizes.add(i).write(row_size);
            }
        }
    }
    if !known {
        tracing::warn!(?desc, "no footprint for this resource");
    }
    if !total.is_null() {
        // SAFETY: checked non-null.
        unsafe { total.write(if known { end - base } else { u64::MAX }) };
    }
}

/// Device method: the footprint of resources placed one after another.
/// Returns a 16-byte value, through a hidden first argument. Invalid input
/// gives the documented size `u64::MAX`.
pub(crate) extern "system" fn allocation_info(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(place(descs.iter(), |_, _| ())) };
    out
}

/// The newer description: the plain one, then a sampler feedback mip
/// region (width, height, depth).
#[repr(C)]
pub(crate) struct ResourceDesc1 {
    desc: ResourceDesc,
    mip_region: [u32; 3],
}
const _: () = assert!(size_of::<ResourceDesc1>() == 72);

/// Where one resource goes in [`allocation_info2`]'s placement.
#[repr(C)]
pub(crate) struct AllocationInfo1 {
    offset: u64,
    alignment: u64,
    size: u64,
}

/// Device method 0x360 (`ID3D12Device8`): [`allocation_info`] for newer
/// descriptions, also telling where each resource goes.
pub(crate) extern "system" fn allocation_info2(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc1,
    each: *mut AllocationInfo1,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    let total = place(descs.iter().map(|d| &d.desc), |i, info| {
        if !each.is_null() {
            // SAFETY: the title passes room for `count` entries.
            unsafe { each.add(i).write(info) };
        }
    });
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(total) };
    out
}

/// Resources placed one after another: the whole footprint, telling `each`
/// where every resource goes. Unknown sizes give the documented `u64::MAX`.
fn place<'a>(
    descs: impl Iterator<Item = &'a ResourceDesc>,
    mut each: impl FnMut(usize, AllocationInfo1),
) -> AllocationInfo {
    let mut total = AllocationInfo {
        size: 0,
        alignment: KIB_64,
    };
    for (i, desc) in descs.enumerate() {
        let Some(one) = footprint(desc) else {
            tracing::warn!(?desc, "no size for this resource");
            each(
                i,
                AllocationInfo1 {
                    offset: u64::MAX,
                    alignment: 0,
                    size: u64::MAX,
                },
            );
            return AllocationInfo {
                size: u64::MAX,
                alignment: 0,
            };
        };
        tracing::debug!(?desc, ?one, "allocation info");
        let offset = total.size.next_multiple_of(one.alignment);
        each(
            i,
            AllocationInfo1 {
                offset,
                alignment: one.alignment,
                size: one.size,
            },
        );
        total.size = offset + one.size;
        total.alignment = total.alignment.max(one.alignment);
    }
    total
}

/// Zeroed host memory standing in for GPU memory.
pub(crate) struct Memory {
    ptr: NonNull<u8>,
    layout: Layout,
    /// Set when the memory came from the title's allocator, with these
    /// allocation attributes (it goes back there).
    attributes: Option<u64>,
}

pub type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
pub type FreeRoutine = extern "system" fn(*mut c_void, u64);
static ALLOCATOR: std::sync::OnceLock<(AllocRoutine, FreeRoutine)> = std::sync::OnceLock::new();

/// Committed resources get their memory from the title's general
/// allocator, as on the console, where titles hook it to place graphics
/// memory themselves (the title places its back buffers in a
/// block of its own and checks they fill it). The runtime names it before
/// the device exists.
pub fn use_allocator(alloc: AllocRoutine, free: FreeRoutine) {
    let _ = ALLOCATOR.set((alloc, free));
}

/// Maps the physical pages behind one range of title memory at another,
/// `(to, from, len)` (`from` 0 unmaps); false on failure.
pub type PageMapper = fn(u64, u64, u64) -> bool;
static PAGE_MAPPER: std::sync::OnceLock<PageMapper> = std::sync::OnceLock::new();

/// The runtime's page mapper, for the queues' page-mapping copies (memory
/// is the runtime's, as on the console).
pub fn use_page_mapper(mapper: PageMapper) {
    let _ = PAGE_MAPPER.set(mapper);
}

/// As a [`PageMapper`], many at once: `(to, from, len)` each, in order.
pub type ManyPageMapper = fn(&[(u64, u64, u64)]) -> bool;

static MANY_PAGE_MAPPER: std::sync::OnceLock<ManyPageMapper> = std::sync::OnceLock::new();

/// The runtime's mapper of many pages at once.
pub fn use_many_page_mapper(mapper: ManyPageMapper) {
    let _ = MANY_PAGE_MAPPER.set(mapper);
}

pub(crate) fn many_page_mapper() -> Option<ManyPageMapper> {
    MANY_PAGE_MAPPER.get().copied()
}

pub(crate) fn page_mapper() -> Option<PageMapper> {
    PAGE_MAPPER.get().copied()
}

/// Allocation attributes for resource memory: allocator id, page size
/// (bits 14-15: 2 MiB pages from 2 MiB up, else 64 KiB), alignment as log2
/// (bits 24-28) and memory type (bits 29-32: write-combined for GPU-only
/// heaps, cacheable for the CPU-visible ones).
/// shortcut: the console runtime's own choice of page size and memory type
/// is not known; this is the plausible one.
fn resource_attributes(info: AllocationInfo, heap_kind: u32) -> u64 {
    const GRAPHICS_ALLOCATOR: u64 = 128 << 16;
    const DEFAULT_HEAP: u32 = 1;
    let pages: u64 = if info.size >= 2 << 20 { 2 } else { 1 };
    let memory: u64 = if heap_kind == DEFAULT_HEAP { 1 } else { 3 };
    let alignment = u64::from(info.alignment.max(1).trailing_zeros());
    GRAPHICS_ALLOCATOR | pages << 14 | alignment << 24 | memory << 29
}

impl Memory {
    /// A committed resource's memory: from the title's allocator if the
    /// runtime named one, else our own; zeroed either way.
    fn for_resource(info: AllocationInfo, heap_kind: u32) -> Result<Memory, HRESULT> {
        let Some(&(alloc, _)) = ALLOCATOR.get() else {
            return Memory::new(info);
        };
        let layout = Layout::from_size_align(info.size as usize, info.alignment as usize)
            .map_err(|_| E_INVALIDARG)?;
        let attributes = resource_attributes(info, heap_kind);
        let ptr =
            NonNull::new(alloc(layout.size(), attributes).cast::<u8>()).ok_or(E_OUTOFMEMORY)?;
        // SAFETY: the allocator handed out `size` bytes.
        unsafe { ptr.as_ptr().write_bytes(0, layout.size()) };
        Ok(Memory {
            ptr,
            layout,
            attributes: Some(attributes),
        })
    }

    /// `size` zeroed bytes aligned to `alignment` (a power of two).
    pub(crate) fn zeroed(size: u64, alignment: u64) -> Result<Memory, HRESULT> {
        Memory::new(AllocationInfo { size, alignment })
    }

    pub(crate) fn address(&self) -> u64 {
        self.ptr.as_ptr() as u64
    }

    fn new(info: AllocationInfo) -> Result<Memory, HRESULT> {
        let layout = usize::try_from(info.size)
            .ok()
            .zip(usize::try_from(info.alignment).ok())
            .filter(|&(size, _)| size > 0)
            .and_then(|(size, align)| Layout::from_size_align(size, align).ok())
            .ok_or(E_INVALIDARG)?;
        // SAFETY: the size is non-zero.
        let ptr = NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or(E_OUTOFMEMORY)?;
        // The big ones are named in the log: the memory line counts our own
        // allocations by size, and these are the title's memory given out
        // of ours (a heap it made through the device, a descriptor heap).
        if info.size >= 32 << 20 {
            tracing::info!(mb = info.size >> 20, at = ?ptr, "memory for the title from our allocator (a heap or a descriptor heap)");
        }
        Ok(Memory {
            ptr,
            layout,
            attributes: None,
        })
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        match (self.attributes, ALLOCATOR.get()) {
            (Some(attributes), Some(&(_, free))) => free(self.ptr.as_ptr().cast(), attributes),
            // SAFETY: allocated in `new` with this layout.
            _ => unsafe { dealloc(self.ptr.as_ptr(), self.layout) },
        }
    }
}

#[repr(C)]
struct Heap {
    object: Object,
    desc: HeapDesc,
    memory: Memory,
}

pub(crate) extern "system" fn create_heap(
    _: This,
    desc: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(
        size = desc.size,
        kind = desc.properties.kind,
        flags = format_args!("{:#x}", desc.flags),
        "heap"
    );
    if desc.alignment != 0 && !desc.alignment.is_power_of_two() {
        return E_INVALIDARG;
    }
    let info = AllocationInfo {
        size: desc.size,
        alignment: desc.alignment.max(KIB_64),
    };
    let memory = match Memory::new(info) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    let heap = Box::new(Heap {
        object: Object::new(&HEAP_FUNCTIONS),
        desc,
        memory,
    });
    object::hand_out(HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn heap_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(HEAP, iid, object::is(iid, &HEAP_IIDS).then_some(this), out)
}
extern "system" fn heap_release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn heap_desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: `this` is a heap; the title passes room for a description.
        unsafe { out.write((*this.cast::<Heap>()).desc) };
    }
}

/// A resource's memory: its own, or a range of a heap it holds a reference
/// to.
enum Backing {
    Committed(Memory),
    Placed {
        heap: This,
        offset: u64,
    },
    /// Memory the title mapped itself, at this address.
    Address(*mut u8),
}

impl Drop for Backing {
    fn drop(&mut self) {
        if let Backing::Placed { heap, .. } = *self {
            heap_release(heap);
        }
    }
}

#[repr(C)]
struct Resource {
    object: Object,
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    /// Textures also live on the host GPU (decision 0007); buffers do not
    /// yet. With, for a depth texture the title also writes as unordered
    /// access, the colour texture shaders write instead ([`Twin`]).
    #[cfg(windows)]
    host: Hosted,
}

/// A title texture's host copy and the state it is in. The title's barriers
/// name console states (looser than the host's), so we transition from this
/// one. Lists that use the texture hold it until they are reset: the title
/// may release a resource whose commands it recorded but not yet submitted
/// (console memory outlives the object; a host texture must outlive the
/// lists that name it).
#[cfg(windows)]
pub(crate) struct HostTexture {
    pub(crate) texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    pub(crate) state: std::sync::atomic::AtomicU32,
    /// The bytes the host gives it.
    bytes: u64,
    /// Whether its contents come from title memory ([`fills`]): counted in
    /// [`KINDS`] while it lives.
    filled: bool,
    /// Made without memory of its own (`crate::tiles`): the tiles its
    /// levels have been given. Its `bytes` are 0: what it holds of the card
    /// is counted there.
    pub(crate) tiled: Option<crate::tiles::Tiled>,
    /// The title's level its level 0 is ([`held_only`]): larger levels have
    /// no place in it.
    pub(crate) base: u32,
    /// Tells host copies apart that one texture had one after the other.
    pub(crate) serial: u64,
    /// Made in place of one with fewer levels: the slots that show that one
    /// are made again once this one was filled whole.
    pub(crate) grown: std::sync::atomic::AtomicBool,
    /// What the last submitted upload put in it.
    pub(crate) holds: std::sync::Arc<Holds>,
    /// Who makes its first upload (`crate::texture::ahead`).
    pub(crate) ahead: std::sync::atomic::AtomicU8,
    /// Host submission number carrying its first upload from title memory
    /// (`u64::MAX`: none yet; `0`: completed off-queue ahead), stamped under
    /// `VICTORY_SHOW_UPLOADED=1`.
    pub(crate) uploaded_in: std::sync::atomic::AtomicU64,
    /// Host submission number of the first GPU copy into this host copy (`0` until sent).
    sent: std::sync::atomic::AtomicU64,
    /// The texture's flags (asked once: the runtime takes 100 ns to say, and
    /// every texture of every draw is asked about).
    flags: u32,
}

/// What a host copy was filled with last: the first level of it and the
/// hash of the title memory it was read from.
#[cfg(windows)]
pub(crate) type Holds = std::sync::Mutex<Option<(u32, crate::texture::Digest)>>;

/// [`HostTexture::serial`] of the last one made.
#[cfg(windows)]
static SERIAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// What a title texture has on the host: its host copy.
/// A depth texture's optional colour twin lives separately on [`Hosted::twin`]
/// so it is only allocated when unordered access actually uses it.
#[cfg(windows)]
type Made = std::sync::Arc<HostTexture>;

/// A title texture's host side. The host copy is made when something first
/// uses the texture, not when the title creates it: the title
/// had created 3,871 textures (9.2 GB on the host) before its world's first
/// frame, of which a frame's lists name some hundreds (run 23), on a card
/// with 12 GB. A title texture is memory the title has either way; its host
/// copy is the card's.
#[cfg(windows)]
struct Hosted {
    /// The host copy once made. Taken out again only by
    /// [`let_go_idle`], [`slot_evict`], [`want_level`] and when the title releases the resource.
    made: std::sync::Mutex<Option<Made>>,
    /// Shared lazy twin state for depth+UAV textures (`None` otherwise).
    twin: Option<std::sync::Arc<TwinSlot>>,
    /// The state and clear value the title created the texture with.
    state: u32,
    clear: Option<[u32; 5]>,
    /// When the host copy was last asked for (`crate::host::moment`),
    /// written under `made`'s lock.
    used: std::sync::atomic::AtomicU64,
    /// The host refused to make it: not tried again.
    refused: std::sync::atomic::AtomicBool,
    /// Its host copy was let go as idle once.
    gone: std::sync::atomic::AtomicBool,
    /// A texture of [`PLACED_TEXTURES`].
    placed: std::sync::atomic::AtomicBool,
    /// The lowest level a view asked for since it had no host copy
    /// ([`want_level`]; `u32::MAX`: none said).
    wanted: std::sync::atomic::AtomicU32,
    /// The next host copy takes the place of one with fewer levels.
    grown: std::sync::atomic::AtomicBool,
    /// When [`slot_evict`] last let its host copy go with its slots
    /// (`crate::host::moment`; 0: not since it came back), and when a copy
    /// made after that came back: not taken so again for [`PROTECT_MS`].
    slot_evicted: std::sync::atomic::AtomicU64,
    slot_returned: std::sync::atomic::AtomicU64,
    /// Last millisecond (+1) a sweep saw this placed texture's first page mapped (`0`: never).
    mapped_seen: std::sync::atomic::AtomicU64,
}

/// Whether a texture the title places in memory is read, kept and uploaded
/// from the first level its views show on (`VICTORY_HELD_LEVELS=0`: whole,
/// as before). Such a title describes every level of a texture and views it
/// from the first one it holds; the memory of the larger ones is the next
/// texture's, or nothing. Of two recorded world frames the levels some slot
/// shows are 1.2 and 1.6 GB of the 6.3 and 6.7 GB of such host copies, and
/// most of what was found "changed" and uploaded again was other textures'
/// bytes.
#[cfg(windows)]
pub(crate) fn held_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HELD_LEVELS").is_none_or(|v| v != "0"))
}

/// Top levels left out of host copies of placed textures the title fills
/// (`VICTORY_TEXTURE_MIP_DROP=0..3`, `0` if unset: none). A copy starts at that
/// level, views below it show it (`descriptor::host::from_base`), uploads read from it.
#[cfg(windows)]
pub(crate) fn texture_mip_drop() -> u32 {
    static DROP: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *DROP.get_or_init(|| {
        let drop = std::env::var("VICTORY_TEXTURE_MIP_DROP")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(0)
            .min(3);
        if drop > 0 {
            tracing::info!(
                mip_drop = drop,
                min_size = mip_drop_min_size(),
                levels_on_demand = crate::tiles::wanted(),
                held_levels = held_only(),
                "texture mip drop: host copies of placed textures start that many levels down"
            );
        }
        drop
    })
}

/// Width and height a texture needs for [`texture_mip_drop`]
/// (`VICTORY_TEXTURE_MIP_DROP_MIN_SIZE`, default `1024`).
#[cfg(windows)]
fn mip_drop_min_size() -> u64 {
    static MIN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_MIP_DROP_MIN_SIZE")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(1024)
    })
}

/// First level of a host copy of `desc` under [`texture_mip_drop`]: `0` under
/// the minimum size, at least two levels kept, and valid for [`base_level`].
#[cfg(windows)]
fn mip_drop_base(desc: &ResourceDesc) -> u32 {
    mip_drop_base_with(desc, texture_mip_drop(), mip_drop_min_size())
}

#[cfg(windows)]
fn mip_drop_base_with(desc: &ResourceDesc, drop: u32, min_size: u64) -> u32 {
    if drop == 0 || desc.width < min_size || u64::from(desc.height) < min_size {
        return 0;
    }
    base_level(desc, drop.min(u32::from(desc.mip_levels).saturating_sub(2)))
}

/// The first level a placed texture's view shows: of views of one 2D
/// texture (the others show whole textures). After victory-amd 4436f8f1.
pub(crate) fn first_mip(view: &[u32]) -> u32 {
    const TEXTURE_2D_VIEW: u32 = 4;
    match *view {
        [_, TEXTURE_2D_VIEW, _, _, first, ..] => first.min(15),
        _ => 0,
    }
}

/// The level from which on a texture of layout `layout` is read for a view
/// that starts at `first`: the smallest levels share a block and are read
/// together; 0 where the larger ones lie between the smaller ones.
pub(crate) fn read_from(layout: &victory_formats::texture::Layout, first: u32) -> u32 {
    if layout.slices != 1 || layout.mips.is_empty() {
        return 0;
    }
    let first = first.min(layout.first_tail_mip).min(layout.mips.len() as u32 - 1);
    if layout.bytes_from(first) < layout.size { first } else { 0 }
}

/// The level a host copy begins at for views that start at `first`: one the
/// host can have as a texture's level 0 ([`read_from`]; block-compressed
/// formats in whole blocks).
#[cfg(windows)]
fn base_level(desc: &ResourceDesc, first: u32) -> u32 {
    const TEXTURE_2D: u32 = 3;
    if first == 0
        || !fills(desc)
        || desc.dimension != TEXTURE_2D
        || desc.depth_or_array_size != 1
        || desc.mip_levels <= 1
        || desc.sample_count > 1
    {
        return 0;
    }
    let Some(t) = texture_layout(desc).filter(|t| t.planes.len() == 1) else {
        return 0;
    };
    let layout = &t.planes[0].layout;
    if layout.desc.swizzle.xor() {
        return 0;
    }
    let block = u64::from(layout.desc.block.max(1));
    let mut base = read_from(layout, first).min(u32::from(desc.mip_levels) - 1);
    let whole = |side: u64| side != 0 && side.is_multiple_of(block);
    while base > 0 && !(whole(desc.width >> base) && whole(u64::from(desc.height) >> base)) {
        base -= 1;
    }
    base
}

/// The bytes of title memory a placed texture with the resource description
/// `desc` is read from for a view that starts at level `first`; `None` as
/// [`placed_bytes`]. Remembered: asked for every slot that is looked at.
#[cfg(windows)]
pub(crate) fn placed_bytes_from(desc: &[u32; 14], first: u32) -> Option<u64> {
    if first == 0 || !held_only() {
        return placed_bytes(desc);
    }
    type Known = std::collections::HashMap<([u32; 14], u32), Option<u64>>;
    thread_local! {
        static KNOWN: std::cell::RefCell<Known> = std::cell::RefCell::default();
    }
    KNOWN.with(|known| {
        *known.borrow_mut().entry((*desc, first)).or_insert_with(|| {
            let whole = placed_bytes(desc)?;
            // SAFETY: 56 bytes in the description's layout.
            let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
            let Some(t) = texture_layout(&d).filter(|t| t.planes.len() == 1) else {
                return Some(whole);
            };
            let layout = &t.planes[0].layout;
            Some(layout.bytes_from(read_from(layout, first)).min(whole))
        })
    })
}

/// Host copies replaced by ones with more levels, for as long as a thread
/// that asked for one may still be about to record its use
/// ([`host_resource`]): when, and the copy.
#[cfg(windows)]
static REPLACED: std::sync::Mutex<Vec<(u64, Made)>> = std::sync::Mutex::new(Vec::new());

/// Since the start: host copies made with a first level other than the
/// title's, and their bytes; host copies replaced by one with more levels;
/// bytes of title memory such copies' textures take whole.
#[cfg(windows)]
pub(crate) static HELD: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// A view of the placed texture `this` that starts at level `first` is made
/// or brought up to date: a host copy without that level is replaced by one
/// with it (made and filled at the next use; the slots that show the old
/// one go on showing it until that is done).
#[cfg(windows)]
pub(crate) fn want_level(this: This, first: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() || !(held_only() || texture_mip_drop() > 0) {
        return;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER || !r.host.placed.load(Relaxed) {
        return;
    }
    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    let Some(host) = made.as_ref() else {
        r.host.wanted.fetch_min(first, Relaxed);
        return;
    };
    if host.base == 0 || host.base <= base_level(&r.desc, first).max(mip_drop_base(&r.desc)) {
        return;
    }
    r.host.wanted.store(first, Relaxed);
    // Under the lock, as in `let_go_idle`.
    crate::texture::unstage(this);
    r.host.grown.store(true, Relaxed);
    HELD[2].fetch_add(1, Relaxed);
    if let Some(old) = made.take() {
        REPLACED.lock().unwrap_or_else(|e| e.into_inner()).push((crate::host::moment(), old));
    }
}

/// Counts for the memory line: host copies of textures the title fills
/// alive and their bytes; such copies let go as idle since the start and
/// their bytes; made again after that and their bytes; and host copies made
/// since the start.
#[cfg(windows)]
pub(crate) static KINDS: [std::sync::atomic::AtomicU64; 7] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// Every title texture alive (not buffers), by address: for the sweep and
/// the memory line. A texture leaves the table before it is freed.
#[cfg(windows)]
static TEXTURES: std::sync::Mutex<std::collections::BTreeSet<usize>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

#[cfg(windows)]
fn textures() -> std::sync::MutexGuard<'static, std::collections::BTreeSet<usize>> {
    TEXTURES.lock().unwrap_or_else(|e| e.into_inner())
}

/// A title texture held alive by an owned reference ([`alias_of`]); the
/// reference is let go when this is dropped. Fork PR #1336 (CwWwWwW,
/// f8fab6fb), as carried in CuteBooty/victory-8gb.
#[cfg(windows)]
pub(crate) struct Held(This);

#[cfg(windows)]
impl Held {
    /// The texture the handle keeps alive.
    pub(crate) fn get(&self) -> This {
        self.0
    }
}

#[cfg(windows)]
impl Drop for Held {
    fn drop(&mut self) {
        crate::object::release_boxed::<Resource>(self.0);
    }
}

/// The title textures the host renders to or writes (targets, depth,
/// unordered access), by the address of their memory: what a view the
/// title places in that memory in another format shows ([`alias_of`]). A
/// texture leaves the table before it is freed.
#[cfg(windows)]
static TARGETS_AT: std::sync::Mutex<std::collections::BTreeMap<u64, usize>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// For `this`, a texture made for a view the title placed in memory
/// ([`texture_at`]): the title texture the host writes that lies in the
/// same memory, if there is one of the same size, levels and layers with
/// texels of the same width. The console reads such a texture through the
/// view as it is
/// (the title packs light as R9G9B9E5 into R32_UINT textures
/// with compute shaders, which cannot write R9G9B9E5, and samples them
/// through R9G9B9E5 views placed at the textures' addresses: the sky, the
/// sky and light probes, the bounced light the lighting pass adds). On the
/// host the two are two textures and what the shaders wrote exists in one
/// of them only: the other was filled from title memory, which nothing
/// writes, so everything read through such a view was black.
/// Textures of several levels or layers count too (the screen probes'
/// light atlas has four levels, the camera's sky light cache six layers,
/// the cloud and sky tables are volumes): only textures of one level and
/// one layer were found at first, and the programs behind the others read
/// the title's unwritten memory - the sky light cache's second stage wrote
/// all zeros from a first stage that held light (run 88).
/// `VICTORY_ALIAS_COPY=0`: none is found, as before; `=1`: only textures
/// of one level and one layer, as at first.
///
/// The texture is pinned under the table's lock and handed back held: once
/// the lock is let go the title can drop its last reference, and the
/// caller's alias copy still needs it (use-after-free, or a copy from the
/// next texture at the same address). One already being released is not
/// returned. Fork PR #1336 (CwWwWwW, f8fab6fb).
#[cfg(windows)]
pub(crate) fn alias_of(this: This) -> Option<Held> {
    alias_with(this, |other| crate::object::add_ref_alive(other).then(|| Held(other))).flatten()
}

/// Whether [`alias_of`] would find a texture for `this`, for callers that
/// only ask: nothing is pinned, so none of them can end up dropping the
/// texture's last reference.
#[cfg(windows)]
pub(crate) fn is_aliased(this: This) -> bool {
    alias_with(this, |_| ()).is_some()
}

/// The lookup behind [`alias_of`]: `found` runs on the texture while the
/// table's lock is still held.
#[cfg(windows)]
fn alias_with<R>(this: This, found: impl FnOnce(This) -> R) -> Option<R> {
    use std::sync::atomic::Ordering::Relaxed;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if this.is_null()
        || !*ON.get_or_init(|| std::env::var_os("VICTORY_ALIAS_COPY").is_none_or(|v| v != "0"))
    {
        return None;
    }
    static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let whole =
        *WHOLE.get_or_init(|| std::env::var_os("VICTORY_ALIAS_COPY").is_none_or(|v| v != "1"));
    let r = resource(this);
    // A level count of 0 asks for a full chain: not counted here.
    let one = |d: &ResourceDesc| {
        d.dimension != BUFFER
            && d.mip_levels >= 1
            && d.depth_or_array_size >= 1
            && (whole || (d.mip_levels == 1 && d.depth_or_array_size == 1))
            && d.sample_count <= 1
    };
    if !r.host.placed.load(Relaxed) || !fills(&r.desc) || !one(&r.desc) {
        return None;
    }
    // Under the table's lock: a texture leaves it before it is freed.
    let targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
    let other = *targets.get(&(r.data() as u64))? as This;
    let o = resource(other);
    const DEPTH: u32 = 0x2;
    let same = one(&o.desc)
        && o.desc.dimension == r.desc.dimension
        && o.desc.width == r.desc.width
        && o.desc.height == r.desc.height
        && o.desc.mip_levels == r.desc.mip_levels
        && o.desc.depth_or_array_size == r.desc.depth_or_array_size
        && o.desc.flags & DEPTH == 0
        && target_format(o.desc.format) == o.desc.format
        && element(o.desc.format).is_some_and(|e| e.1 == 1 && Some(e) == element(r.desc.format));
    if !same && r.desc.sample_count <= 1 {
        // What shaders wrote there is on the card in the other texture; this
        // one is filled from title memory, which they never reached. Each
        // kind of pair is said once.
        static SAID: std::sync::Mutex<std::collections::BTreeSet<[u32; 6]>> =
            std::sync::Mutex::new(std::collections::BTreeSet::new());
        let pair = [
            r.desc.width as u32,
            r.desc.height,
            r.desc.format,
            o.desc.width as u32,
            o.desc.height,
            o.desc.format,
        ];
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if said.len() < 64 && said.insert(pair) {
            tracing::warn!(
                view = ?this,
                texture = ?other,
                "a placed texture lies where a texture the host writes does, and is not like it (width, height, format of each): {pair:?}, levels {} and {}, layers {} and {}",
                r.desc.mip_levels, o.desc.mip_levels, r.desc.depth_or_array_size, o.desc.depth_or_array_size
            );
        }
    }
    // (Still under `targets`: a texture leaves the table before it is freed.)
    same.then(|| found(other))
}

/// Says (once per kind of pair, at most 64 lines) that the texture the
/// title placed at `address` ([`texture_at`]), `this`, lies inside the
/// memory of a texture the host renders to or writes without starting
/// where that texture starts. [`alias_of`] finds only a view at the very
/// start; one placed further in (a level, a layer, a corner of an atlas) is
/// filled from title memory, which the host's writes never reach: what
/// lay there before (another texture's bytes) or zeros. Diagnostics for
/// textures that read as noise or black where the title rendered them.
#[cfg(windows)]
fn placed_inside_target(address: u64, this: This) {
    let hit = {
        let targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
        targets.range(..address).next_back().map(|(&start, &other)| (start, other))
    };
    let Some((start, other)) = hit else {
        return;
    };
    let (r, o) = (resource(this), resource(other as This));
    let Some(size) = footprint(&o.desc).map(|f| f.size) else {
        return;
    };
    if address >= start.saturating_add(size) {
        return;
    }
    static SAID: std::sync::Mutex<std::collections::BTreeSet<[u32; 8]>> =
        std::sync::Mutex::new(std::collections::BTreeSet::new());
    let pair = [
        r.desc.width as u32,
        r.desc.height,
        r.desc.format,
        u32::from(r.desc.mip_levels),
        o.desc.width as u32,
        o.desc.height,
        o.desc.format,
        u32::from(o.desc.mip_levels),
    ];
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.len() < 64 && said.insert(pair) {
        tracing::warn!(
            view = ?this,
            texture = ?other,
            offset = format_args!("{:#x}", address - start),
            target_bytes = size,
            target_flags = format_args!("{:#x}", o.desc.flags),
            "a placed texture lies inside the memory of a texture the host writes, not at its start: it is filled from title memory, which the host's writes never reach (width, height, format, levels of each): {pair:?}"
        );
    }
}

/// Whether host copies are made on first use. On by default;
/// `VICTORY_LAZY_TEXTURES=0` makes each when the title creates its texture,
/// as before.
#[cfg(windows)]
fn lazy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAZY_TEXTURES").is_none_or(|v| v != "0"))
}

/// Whether a texture described by `desc` takes its contents from title
/// memory: one the host neither renders to nor writes (no target, depth or
/// unordered access flag). Its host copy can be made again from that
/// memory; any other texture's contents exist on the host alone.
#[cfg(windows)]
fn fills(desc: &ResourceDesc) -> bool {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    desc.dimension != BUFFER && desc.flags & TARGET_DEPTH_UNORDERED == 0
}

/// Whether the title fills texture `this` itself ([`fills`]).
#[cfg(windows)]
pub(crate) fn title_fills(this: This) -> bool {
    !this.is_null() && fills(&resource(this).desc)
}

/// The console `(format, srv_dimension)` when a title shader resource view was
/// created with a null description (`View::Shader(resource, None)`).
#[cfg(windows)]
pub(crate) fn default_view_kind(this: This) -> Option<(u32, u32)> {
    const TEXTURE_1D: u32 = 2;
    const TEXTURE_2D: u32 = 3;
    const SRV_TEXTURE1D: u32 = 2;
    const SRV_TEXTURE1D_ARRAY: u32 = 3;
    const SRV_TEXTURE2D: u32 = 4;
    const SRV_TEXTURE2D_ARRAY: u32 = 5;
    const SRV_TEXTURE2DMS: u32 = 6;
    const SRV_TEXTURE2DMS_ARRAY: u32 = 7;
    const SRV_TEXTURE3D: u32 = 8;
    if this.is_null() {
        return None;
    }
    let desc = resource(this).desc;
    let array = desc.depth_or_array_size > 1;
    let dim = match desc.dimension {
        TEXTURE_1D => if array { SRV_TEXTURE1D_ARRAY } else { SRV_TEXTURE1D },
        TEXTURE_2D if desc.sample_count > 1 => {
            if array { SRV_TEXTURE2DMS_ARRAY } else { SRV_TEXTURE2DMS }
        }
        TEXTURE_2D => if array { SRV_TEXTURE2D_ARRAY } else { SRV_TEXTURE2D },
        TEXTURE_3D => SRV_TEXTURE3D,
        _ => return None,
    };
    Some((desc.format, dim))
}

/// A texture's `(width, height)` (`None` for null or buffer resources).
/// Ported from `ReTerryDavis/ReVIctory` (`cac3d3c`, GPL-3.0).
#[cfg(windows)]
pub(crate) fn texture_size(this: This) -> Option<(u64, u32)> {
    if this.is_null() {
        return None;
    }
    let d = resource(this).desc;
    (d.dimension != BUFFER).then_some((d.width, d.height))
}

/// [`texture_size`] of a texture placed with the description `desc`.
/// Ported from `ReTerryDavis/ReVIctory` (`cac3d3c`, GPL-3.0).
#[cfg(windows)]
pub(crate) fn placed_size(desc: &[u32; 14]) -> Option<(u64, u32)> {
    // SAFETY: 56 bytes in `ResourceDesc` layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    (d.dimension != BUFFER).then_some((d.width, d.height))
}

/// Whether a texture described by `desc` should get its host copy eagerly
/// when a view is written into a view heap instead of waiting for first
/// command-list use: unordered-access textures without render-target or depth
/// flags whose texel storage is at most `most` bytes.
#[cfg(windows)]
fn made_with_view(desc: &ResourceDesc, most: u64) -> bool {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    const UNORDERED: u32 = 0x4;
    if desc.dimension == BUFFER || desc.flags & TARGET_DEPTH_UNORDERED != UNORDERED {
        return false;
    }
    let Some((bytes, block)) = element(desc.format) else {
        return false;
    };
    let first = desc.width.div_ceil(block)
        * u64::from(desc.height).div_ceil(block)
        * bytes
        * u64::from(desc.depth_or_array_size.max(1))
        * u64::from(desc.sample_count.max(1));
    // All mip levels together are bounded by 4/3 of mip 0.
    let all = if desc.mip_levels == 1 { first } else { first + first / 3 };
    all <= most
}

/// Whether texture `this` gets its host copy when a view of it is written
/// into a view heap (`VICTORY_UNORDERED_NOW_KB` KiB limit, 1024 by default;
/// `0` disables).
#[cfg(windows)]
pub(crate) fn made_with_its_view(this: This) -> bool {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| {
        std::env::var("VICTORY_UNORDERED_NOW_KB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(1024)
            << 10
    });
    !this.is_null() && most > 0 && made_with_view(&resource(this).desc, most)
}

/// Whether `this` is a texture whose host copy is not made yet (and may
/// still be): a descriptor slot written with a view of it waits
/// (`crate::descriptor::make_waiting`).
#[cfg(windows)]
pub(crate) fn host_waits(this: This) -> bool {
    if this.is_null() || !lazy() {
        return false;
    }
    let r = resource(this);
    r.desc.dimension != BUFFER
        && !r.host.refused.load(std::sync::atomic::Ordering::Relaxed)
        && r.host.made.lock().unwrap_or_else(|e| e.into_inner()).is_none()
}

/// The host side of title texture `this`: made now if it is not there and
/// `make` says so. `None` for buffers and for textures the host refuses.
#[cfg(windows)]
fn hosted(this: This, make: bool) -> Option<Made> {
    use std::sync::atomic::Ordering::Relaxed;
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    if made.is_none() {
        if !make || r.host.refused.load(Relaxed) {
            return None;
        }
        let clear = r
            .host
            .clear
            .as_ref()
            .map_or(std::ptr::null(), |c| std::ptr::from_ref(c).cast::<c_void>());
        // Levels on demand (`crate::tiles`): a texture the title places in
        // memory and fills, of a megabyte or more, that does not hold all
        // its levels now, is made without memory and given it level by
        // level. It does not hold them all if its memory is not all
        // mapped, if the next texture starts inside its span, or if a
        // view of it starts below level 0. Every other texture, and this
        // one if the card will not have it so, is made as before.
        const TEXTURE_2D: u32 = 3;
        let mut tiled = None;
        let mut texture = None;
        let shape_fits = fills(&r.desc)
            && r.desc.dimension == TEXTURE_2D
            && r.desc.depth_or_array_size == 1
            && r.desc.mip_levels > 1
            && r.desc.sample_count <= 1;
        let all = crate::tiles::all();
        // `VICTORY_TEXTURE_MIP_DROP` ([`mip_drop_base`]): the host copy
        // starts that many levels down instead of level-by-level tiling.
        let dropped = if shape_fits && r.host.placed.load(Relaxed) && !is_aliased(this) {
            mip_drop_base(&r.desc)
        } else {
            0
        };
        if shape_fits
            && r.host.placed.load(Relaxed)
            && crate::tiles::wanted()
            && dropped == 0
            && (!all || !is_aliased(this))
        {
            let bytes = footprint(&r.desc).map_or(0, |f| f.size);
            let start = r.data() as u64;
            // What the upload can read: a console layout, no XOR mode
            // (`crate::texture` `staging`).
            let readable = texture_layout(&r.desc).is_some_and(|t| !t.planes[0].layout.desc.swizzle.xor());
            let partly = readable
                && bytes >= crate::tiles::floor()
                && (all
                    || !crate::texture::committed(r.data().cast_const(), bytes as usize)
                    || crate::descriptor::host::next_start(start, start.saturating_add(bytes)).is_some()
                    || crate::descriptor::host::first_viewed(start).is_some_and(|first| first > 0));
            let reserved = if partly { host_texture_as(&r.desc, r.host.state, clear, true) } else { None };
            let cut = reserved
                .as_ref()
                .zip(crate::host::host())
                .and_then(|(t, host)| crate::tiles::Tiled::make(&host.device, t, u32::from(r.desc.mip_levels)));
            // (Both or neither: a reserved texture the card will not cut
            // into tiles is dropped here, and the old kind is made below.)
            if cut.is_some() {
                tiled = cut;
                texture = reserved;
            }
        }
        // The levels views show ([`held_only`]), combined with any
        // `VICTORY_TEXTURE_MIP_DROP` floor, for non-tiled textures.
        let mut base = dropped;
        if tiled.is_none() && shape_fits && r.host.placed.load(Relaxed) && (held_only() || dropped > 0) && !is_aliased(this) {
            let wanted = r.host.wanted.load(Relaxed);
            let viewed = crate::descriptor::host::first_viewed(r.data() as u64).unwrap_or(u32::MAX);
            let first = wanted.min(viewed);
            if first != u32::MAX {
                base = base.max(base_level(&r.desc, first));
            }
        }
        let texture = match texture {
            Some(texture) => Some(texture),
            None => host_texture(&r.desc.from_level(base), r.host.state, clear),
        };
        let Some(texture) = texture else {
            // (Not one that only waits for a place in a block,
            // `crate::pool::waiting` / `crate::pool::existing_only`: it is asked for again.)
            if !(crate::pool::waits() || crate::pool::is_existing_only()) {
                r.host.refused.store(true, Relaxed);
            }
            return None;
        };
        // One line per depth texture with unordered access when its host copy is made;
        // the twin itself is created lazily on the first UAV view/use.
        if r.desc.flags & 6 == 6 {
            tracing::info!(
                resource = ?this,
                desc = ?r.desc,
                twin = false,
                "depth texture with unordered access"
            );
        }
        let state = crate::host::legal_state(&texture, crate::host::texture_state(r.host.state));
        let mut host = match tiled {
            Some(tiled) => HostTexture::new_tiled(texture, state, tiled),
            None => HostTexture::new(texture, state),
        };
        host.base = base;
        host.grown.store(r.host.grown.swap(false, Relaxed), Relaxed);
        if base > 0 {
            HELD[0].fetch_add(1, Relaxed);
            HELD[1].fetch_add(host.bytes, Relaxed);
            HELD[3].fetch_add(footprint(&r.desc).map_or(0, |f| f.size), Relaxed);
        }
        host.filled = fills(&r.desc);
        if host.filled {
            KINDS[0].fetch_add(1, Relaxed);
            KINDS[1].fetch_add(host.bytes, Relaxed);
        }
        if r.host.gone.load(Relaxed) {
            KINDS[4].fetch_add(1, Relaxed);
            KINDS[5].fetch_add(host.bytes, Relaxed);
        }
        KINDS[6].fetch_add(1, Relaxed);
        *made = Some(std::sync::Arc::new(host));
        // Slots the title wrote with views of it while it had no host copy
        // are made before the next submission runs.
        crate::descriptor::texture_made(this as usize);
        // Let go by `slot_evict` (`VICTORY_SLOT_EVICT=1`) and back: counted,
        // and not taken so again for a while (memory stack by skornuta,
        // skornuta/victory-memory-stack 57fb136, GPL-3.0).
        let evicted = r.host.slot_evicted.swap(0, Relaxed);
        if evicted != 0 {
            let now = crate::host::moment();
            SLOT_EVICT[3].fetch_add(1, Relaxed);
            SLOT_EVICT[4].fetch_add(u64::from(!crate::host::long_ago(evicted, FAST_BACK_MS, 0)), Relaxed);
            SLOT_EVICT[5].fetch_add(now.wrapping_sub(evicted) & 0xffff_ffff, Relaxed);
            r.host.slot_returned.store(now.max(1), Relaxed);
        }
    }
    let now = crate::host::moment();
    if r.host.used.load(Relaxed) != now {
        r.host.used.store(now, Relaxed);
    }
    made.clone()
}

/// The host copy of title texture `this` if it is made, without making it
/// (for diagnostics, which must not count as a use).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn host_made<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let host = hosted(this, false)?;
    // SAFETY: as in `host_resource`.
    Some(unsafe { &*std::ptr::from_ref(&host.texture) })
}

/// Unconditional host-texture floor for a given local VRAM budget (`None` when
/// the adapter does not report one): up to 2 GiB, capped at a quarter of the
/// reported budget so 4–6 GiB cards do not bypass the budget check early.
#[cfg(any(windows, test))]
fn texture_floor_bytes(vram_budget: Option<u64>) -> u64 {
    const MAX_FLOOR: u64 = 2 << 30;
    match vram_budget {
        Some(budget) => MAX_FLOOR.min(budget / 4),
        None => MAX_FLOOR,
    }
}

/// Whether more host copies of textures the title fills may be made for
/// shaders that pick textures by index (`draw.rs` `heap_textures`): always
/// up to [`texture_floor_bytes`] bytes of them, beyond that while the card's
/// memory in use by this process is under nine tenths of the budget the system
/// gives it ([`room_percent`] says another share; `VICTORY_TEXTURE_BUDGET_MB`
/// sets a limit on those copies' bytes instead). Past the budget the system moves the card's memory into the PC's,
/// which ended runs 20 and 24.
#[cfg(windows)]
pub(crate) fn room(memory: Option<[u64; 4]>) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    const WITHOUT_BUDGET: u64 = 4 << 30;
    static LIMIT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        let mb = std::env::var("VICTORY_TEXTURE_BUDGET_MB").ok()?;
        mb.trim().parse::<u64>().ok().map(|mb| mb << 20)
    });
    // (With the tiles of the copies made level by level, whose own bytes
    // count as none: `crate::tiles`.)
    let filled = KINDS[1].load(Relaxed) + crate::tiles::given_total();
    if let Some(limit) = limit {
        return filled < limit;
    }
    let floor = texture_floor_bytes(memory.map(|[budget, ..]| budget));
    if floor_allows_room(filled, floor, memory) {
        return true;
    }
    match memory {
        // What is kept for card copies of title buffers not made yet
        // (`crate::shadow::card_room_kept`) and for the render targets a
        // world makes in its first frame ([`targets_room_kept`]) counts as
        // used.
        Some([budget, used, ..]) => {
            let free = crate::pool::texture_room().saturating_add(crate::tiles::free_room());
            let line = room_line(budget);
            let credited = weighed_with(budget, used, free, false) < line;
            // Guard against fragmented free space in texture blocks letting
            // `used - free` stay below `line` even when process VRAM usage is
            // within 256 MiB of `budget` (or over it), where new heap
            // allocations push card memory into system RAM (`VICTORY_ROOM_REAL`,
            // on by default; `=0` disables).
            if real_budget_blocks(credited, free, budget, used) {
                let n = ROOM_REAL[0].fetch_add(1, Relaxed) + 1;
                let on = crate::toggled!("VICTORY_ROOM_REAL");
                if n == 1 || n.is_multiple_of(20_000) {
                    tracing::info!(
                        times = n,
                        in_use_mb = used >> 20,
                        budget_mb = budget >> 20,
                        free_in_blocks_mb = free >> 20,
                        refused = on,
                        "room for textures by free space in texture blocks alone: card memory in use is at budget (VICTORY_ROOM_REAL, on unless =0)"
                    );
                }
                return room_allowed(credited, free, budget, used, on);
            }
            credited
        }
        None => filled < WITHOUT_BUDGET,
    }
}

/// How near its budget the card's memory in use may come before
/// `VICTORY_ROOM_REAL` says there is no room ([`room`]).
#[cfg(any(windows, test))]
const REAL_MARGIN: u64 = 256 << 20;

/// Since the start: askings of [`room`] that found room by the free space in
/// texture blocks alone, with the card's memory in use at its budget.
#[cfg(windows)]
static ROOM_REAL: [std::sync::atomic::AtomicU64; 1] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 1];

/// Whether `credited` found room only by subtracting fragmented free space in
/// texture blocks (`free_in_blocks > 0`) while process VRAM usage is within
/// [`REAL_MARGIN`] of `budget` (inclusive) or over it.
#[cfg(any(windows, test))]
fn real_budget_blocks(credited: bool, free_in_blocks: u64, budget: u64, used: u64) -> bool {
    credited && free_in_blocks > 0 && used >= budget.saturating_sub(REAL_MARGIN)
}

/// Applies the `VICTORY_ROOM_REAL` guard decision when `guard_on` is enabled.
#[cfg(any(windows, test))]
fn room_allowed(credited: bool, free_in_blocks: u64, budget: u64, used: u64, guard_on: bool) -> bool {
    credited && !(guard_on && real_budget_blocks(credited, free_in_blocks, budget, used))
}

/// Pure calculation of weighed VRAM usage so `room()` and `let_go_idle()` share
/// the same effective pressure when `VICTORY_ROOM_REAL` blocks allocations due
/// to fragmented free space inside texture blocks near or over budget.
#[cfg(any(windows, test))]
fn weighed_bytes(budget: u64, used: u64, free: u64, kept: u64, line: u64, room_real_on: bool) -> u64 {
    let base = used.saturating_sub(free).saturating_add(kept);
    if room_real_on && free > 0 && base < line && used >= budget.saturating_sub(REAL_MARGIN) {
        used.saturating_add(kept).max(line)
    } else {
        base
    }
}

/// What [`room`] and the sweep ([`let_go_idle`]) weigh against the line, in
/// bytes of a budget of `budget` with `used` in use: the card's use less
/// the free part of the texture blocks, with what is kept for buffer copies
/// and render targets, and at least [`blocks_full`] when no block may be made.
#[cfg(windows)]
fn weighed(budget: u64, used: u64) -> u64 {
    weighed_with(
        budget,
        used,
        crate::pool::texture_room().saturating_add(crate::tiles::free_room()),
        crate::toggled!("VICTORY_ROOM_REAL"),
    )
}

#[cfg(windows)]
fn weighed_with(budget: u64, used: u64, free: u64, room_real_on: bool) -> u64 {
    let line = room_line(budget);
    let kept = crate::shadow::card_room_kept() + targets_room_kept(Some(budget));
    let by_use = weighed_bytes(budget, used, free, kept, line, room_real_on);
    if crate::pool::gate() && !block_room(Some([budget, used, 0, 0])) {
        by_use.max(blocks_full(line, free))
    } else {
        by_use
    }
}

/// What is weighed against `line` while no block of textures can be made,
/// with `free` bytes free in the blocks there are.
#[cfg(any(windows, test))]
fn blocks_full(line: u64, free: u64) -> u64 {
    (line + POOL_BLOCK).saturating_sub(free)
}

/// A block of textures (`crate::pool`).
#[cfg(any(windows, test))]
const POOL_BLOCK: u64 = 64 << 20;

#[cfg(any(windows, test))]
fn floor_allows_room(filled: u64, floor: u64, memory: Option<[u64; 4]>) -> bool {
    filled < floor && memory.is_none_or(|[budget, used, ..]| used < budget.saturating_sub(REAL_MARGIN))
}

#[cfg(any(windows, test))]
fn block_room_fits(filled: u64, floor: u64, used: u64, kept: u64, line: u64) -> bool {
    (filled < floor && used.saturating_add(POOL_BLOCK) <= line) || block_fits(used, kept, line)
}

/// Whether the card has room for one more 64 MiB texture block/heap,
/// without mutating `crate::pool`'s full flag.
#[cfg(windows)]
pub(crate) fn has_block_room(memory: Option<[u64; 4]>) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let Some([budget, used, ..]) = memory else {
        return true;
    };
    let filled = KINDS[1].load(Relaxed) + crate::tiles::given_total();
    let line = room_line(budget);
    block_room_fits(
        filled,
        texture_floor_bytes(Some(budget)),
        used,
        crate::shadow::card_room_kept() + targets_to_come(Some(budget)),
        line,
    )
}

/// Whether the card has room for one more block of textures (`crate::pool::gate`).
#[cfg(windows)]
pub(crate) fn block_room(memory: Option<[u64; 4]>) -> bool {
    let room = has_block_room(memory);
    crate::pool::note_full(!room);
    room
}

/// [`block_room`]'s sum: `used` bytes in use and `kept` to come, with one
/// more block, within `line`.
#[cfg(any(windows, test))]
fn block_fits(used: u64, kept: u64, line: u64) -> bool {
    used + kept + POOL_BLOCK <= line
}

/// Whether `len` more bytes of title memory by address (an arena of 64 MiB)
/// fit under `pct` hundredths of `budget` leaving room for render targets to come.
#[cfg(windows)]
pub(crate) fn by_address_room(budget: u64, used: u64, len: u64, pct: u64) -> bool {
    by_address_fits(budget, used, len, targets_to_come(Some(budget)), pct)
}

#[cfg(any(windows, test))]
fn by_address_fits(budget: u64, used: u64, len: u64, to_come: u64, pct: u64) -> bool {
    used.saturating_add(len).saturating_add(to_come) < budget / 100 * pct
}

/// The bytes of render targets and other host copies the host itself writes
/// that are still to come ([`targets_most`] less [`targets_now`]).
#[cfg(windows)]
pub(crate) fn targets_to_come(vram_budget: Option<u64>) -> u64 {
    targets_most(vram_budget).saturating_sub(targets_now())
}

/// `VICTORY_CARD_ROOM_FOR_TARGETS_MB` in bytes, or VRAM-scaled default.
#[cfg(windows)]
fn targets_most(vram_budget: Option<u64>) -> u64 {
    static OVERRIDE_MB: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let override_mb = *OVERRIDE_MB.get_or_init(|| {
        std::env::var("VICTORY_CARD_ROOM_FOR_TARGETS_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
    });
    targets_room_kept_bytes(vram_budget, override_mb)
}

/// Every host texture's bytes less those of the copies the title fills.
#[cfg(windows)]
fn targets_now() -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    HOST_TEXTURES[1].load(Relaxed).saturating_sub(KINDS[1].load(Relaxed))
}

/// The bytes of the card's memory the texture queue leaves free for
/// render targets and other host copies the host itself writes that are
/// not made yet: `VICTORY_CARD_ROOM_FOR_TARGETS_MB` (3,072; 0: none, as
/// before) less what such copies hold now.
///
/// Measured (runs 193, 197, 198): 652 MB of them before the world, 2,255
/// to 2,352 MB right after its first frame, 2,800 to 3,100 MB two minutes
/// on, none of them idle (run 198's census). They are made with no room
/// test, in the same frame as the card copies of title buffers (762 MB),
/// after the texture queue has filled the card to its line with textures
/// written while the world loaded (7.3 GB of them at the first world frame
/// of run 193, of which 2.3 GB were let go again within 13 seconds). The
/// card then stood at 99 to 100.5 % of its budget, buffer copies were
/// turned down for good (31 of 95 made: the frame 355 ms where 95 give
/// 238), and the queue was refused from the first world frame on. With
/// their room kept, the queue stops that much earlier while the world
/// loads and gets it back as the targets are made.
///
/// Once the world's targets are made (half of the reserve or more) and
/// have not grown by 64 MiB for `VICTORY_CARD_ROOM_FOR_TARGETS_SETTLE_MS`
/// (20,000; 0: kept for the run, as before), nothing is kept: at 1440p the
/// targets level off at 2.1-2.9 GB, and the rest of the 3,072 MB (990 MB
/// at the first world frame, 160-640 MB in play) stayed reserved for
/// targets that never came while thousands of textures waited for room
/// (2026-11-26 diag run 16:28, 10:59:54: 8,722 MB in use + 836 MB kept
/// for targets against a line of 9,527 MB). The reserve comes back when
/// the targets grow by 64 MiB again (a new scene's), for as long again.
/// Pure calculation of reserved render-target headroom for [`targets_room_kept`].
/// Defaults to 3,072 MiB on >=12 GiB cards, scaled to at most `budget / 4`
/// on cards with `<= 9 GiB` VRAM unless `VICTORY_CARD_ROOM_FOR_TARGETS_MB` is set.
#[cfg(any(windows, test))]
fn targets_room_kept_bytes(vram_budget: Option<u64>, override_mb: Option<u64>) -> u64 {
    const DEFAULT_MOST: u64 = 3072 << 20;
    const SMALL_BUDGET_CEILING: u64 = 9 << 30;
    if let Some(mb) = override_mb {
        return mb.min(8192) << 20;
    }
    match vram_budget {
        Some(budget) if budget <= SMALL_BUDGET_CEILING => DEFAULT_MOST.min(budget / 4),
        _ => DEFAULT_MOST,
    }
}

#[cfg(windows)]
pub(crate) fn targets_room_kept(vram_budget: Option<u64>) -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    let most = targets_most(vram_budget);
    static SETTLE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let settle = *SETTLE.get_or_init(|| {
        std::env::var("VICTORY_CARD_ROOM_FOR_TARGETS_SETTLE_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(20_000)
    });
    let targets = targets_now();
    // The targets' bytes at their last change of 64 MiB or more, and when
    // they last grew by that much.
    static GREW: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    let now = crate::host::now_ms();
    let (last, since) = (GREW[0].load(Relaxed), GREW[1].load(Relaxed));
    let (last, since) = targets_seen(last, since, targets, now);
    GREW[0].store(last, Relaxed);
    GREW[1].store(since, Relaxed);
    targets_kept(most, targets, now.saturating_sub(since), settle)
}

/// [`targets_room_kept`]'s record of the targets' bytes (`last`) and of
/// when they last grew by 64 MiB (`since`, ms), with `targets` now: a fall
/// of 64 MiB lowers the record (so that growing back counts as growth), a
/// growth of 64 MiB raises it and restarts the clock.
#[cfg(any(windows, test))]
fn targets_seen(last: u64, since: u64, targets: u64, now: u64) -> (u64, u64) {
    const STEP: u64 = 64 << 20;
    if targets >= last.saturating_add(STEP) {
        (targets, now)
    } else if targets.saturating_add(STEP) <= last {
        (targets, since)
    } else {
        (last, since)
    }
}

/// What [`targets_room_kept`] keeps of `most`: what the targets do not
/// hold yet, or nothing once they hold half of it or more and have not
/// grown for `settle` ms (`still_ms`; `settle` 0: always kept).
#[cfg(any(windows, test))]
fn targets_kept(most: u64, targets: u64, still_ms: u64, settle: u64) -> u64 {
    if settle > 0 && targets >= most / 2 && still_ms >= settle {
        0
    } else {
        most.saturating_sub(targets)
    }
}

/// What [`room`] weighs now, in MB, for the log: the card's budget, its
/// use, the free part of the texture blocks, what is kept for card copies
/// of title buffers and for render targets, and the line. `None` without
/// the system's numbers, or under `VICTORY_TEXTURE_BUDGET_MB` (which
/// weighs the textures' own bytes instead).
#[cfg(windows)]
pub(crate) fn room_terms(memory: Option<[u64; 4]>) -> Option<[u64; 9]> {
    if std::env::var_os("VICTORY_TEXTURE_BUDGET_MB").is_some() {
        return None;
    }
    let [budget, used, ..] = memory?;
    let mut terms = [
        budget,
        used,
        crate::pool::texture_room().saturating_add(crate::tiles::free_room()),
        crate::shadow::card_room_kept(),
        targets_room_kept(Some(budget)),
        room_line(budget),
        weighed(budget, used),
        targets_to_come(Some(budget)),
        0,
    ]
    .map(|bytes| bytes >> 20);
    terms[8] = u64::from(block_room(memory));
    Some(terms)
}

/// [`room`] as it was at most a tenth of a second ago, for a question
/// asked of many textures a frame ([`room`] asks the system each time).
#[cfg(windows)]
pub(crate) fn room_lately() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    // The tenth of a second of the last asking, counted from 1, and its
    // answer in the lowest bit.
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let tenth = crate::host::now_ms() / 100 + 1;
    let last = LAST.load(Relaxed);
    if last >> 1 == tenth {
        return last & 1 != 0;
    }
    let room = room(crate::host::host().and_then(|h| h.video_memory()));
    LAST.store((tenth << 1) | u64::from(room), Relaxed);
    room
}

/// The share of the card's budget, in percent, up to which host copies of
/// textures picked by index are made ([`room`]): 90 unless
/// `VICTORY_TEXTURE_ROOM_PERCENT` says another (50 to 97). At 90 about a
/// tenth of the budget, 1,020 MB of 10,200, stays unused while thousands of
/// textures wait (runs 170-174); the card copies of title buffers from
/// 1 MiB up take 449 MB more of the card than before (941 against 492),
/// and 94 gives the textures about that much back.
///
/// Unless that switch is set the line is [`line_for`] the budget instead.
#[cfg(windows)]
pub(crate) fn room_percent() -> u64 {
    static PERCENT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *PERCENT.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_ROOM_PERCENT")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(90, |percent| percent.clamp(50, 97))
    })
}

/// The line [`room`] weighs the card's use against, in bytes of a budget
/// of `budget`: `VICTORY_TEXTURE_ROOM_PERCENT`'s share of it if set, else
/// [`line_for`] it.
#[cfg(windows)]
pub(crate) fn room_line(budget: u64) -> u64 {
    static SET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *SET.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_ROOM_PERCENT").is_some()) {
        budget / 100 * room_percent()
    } else {
        line_for(budget)
    }
}

/// The budget less what is left free for the host's own needs that are
/// made with no room test (render target bursts, buffer copies, upload
/// buffers): 768 MiB or a twentieth of the budget, whichever is more; never
/// under 90 % of it. A flat 90 % left 1,060 MB of a 10,600 MB budget unused
/// while new textures waited (2026-11-26 16:52 run: "no room" at 9,526 to
/// 9,881 MB weighed against 9,519 to 9,583); this gives about 290 MB of it
/// to textures there, and keeps 90 % on cards of 7.5 GB or less.
#[cfg(any(windows, test))]
fn line_for(budget: u64) -> u64 {
    budget.saturating_sub((768u64 << 20).max(budget / 20)).max(budget / 100 * 90)
}

/// For the card accounting line ([`card_accounting`]): the title texture
/// made for a view of memory at `address` with the resource description
/// `desc`, if there is one ([`texture_at`] makes it; this does not).
#[cfg(windows)]
pub(crate) fn placed_known(address: u64, desc: &[u32; 14]) -> Option<This> {
    // Without the filler words and with them: whichever `texture_at` keeps.
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    let map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    map.get(&(address, key)).or_else(|| map.get(&(address, *desc))).map(|&r| r as This)
}

/// For the card accounting line: whether title texture `this` has a host
/// copy now (2), had one that was let go and not made again (1), or never
/// had one (0); the bytes (its host copy's on the card, or without one
/// what its console layout takes in title memory); and where its title
/// memory is. `None` for buffers. Not a use of the texture.
#[cfg(windows)]
pub(crate) fn copy_state(this: This) -> Option<(u8, u64, u64)> {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let memory = r.data() as u64;
    let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    Some(match made.as_ref() {
        Some(host) => (2, host.bytes, memory),
        None => (u8::from(r.host.gone.load(Relaxed)), footprint(&r.desc).map_or(0, |f| f.size), memory),
    })
}

/// One line of where the card's memory is and what the queue of textures
/// picked by index would need (`VICTORY_CARD_ACCOUNTING=1`; `draw.rs`
/// `card_accounting` says when, and hands over the queue's side: `room`
/// as the pass found it, `due` its counts, `never` and `gone` the memory
/// of the due textures without a host copy). The line holds
/// - the host copies of textures the title fills that are alive: how
///   many, their bytes, and the bytes of the levels whose title memory is
///   not mapped (a host copy is made with every level of the description;
///   a texture streaming in has its small levels only). A copy's bytes
///   are shared out to its levels by their texels, so that part is an
///   estimate;
/// - the due slots: how many, and their textures by what they have on
///   the card (a host copy alive: no card memory needed; never one; one
///   that was let go), with the bytes the last two would need and how
///   much of their memory is mapped now;
/// - the host copies let go, made again and made since the line before.
///
/// The textures are noted under the table's lock (their memory, their
/// description, their copy's bytes: about a millisecond for 18,000) and
/// the kernel is asked about their memory on a thread of its own, after
/// the lock is given back: one question for a texture that is all there
/// (up to 256 pages each; 18,000 textures of 5.5 GB are 1.4 million
/// pages, some 20,000 questions), one per level and array slice more for
/// one that is not. Not measured: a tenth to half a second is expected,
/// and the line says what it took. No line is begun while one is walking.
#[cfg(windows)]
pub(crate) fn card_accounting(room: bool, due: [u64; 5], never: Vec<(u64, u64)>, gone: Vec<(u64, u64)>) {
    use std::sync::atomic::Ordering::Relaxed;
    static WALKING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    // Host copies let go and their bytes, made again and their bytes, and
    // made in all, at the line before.
    static BEFORE: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
    if WALKING.swap(true, Relaxed) {
        return;
    }
    let began = std::time::Instant::now();
    // (The last: made level by level, its bytes are those of its tiles.)
    let mut copies: Vec<(usize, ResourceDesc, u64, bool, u32)> = Vec::new();
    // Textures the title fills without a host copy: never one, one let go.
    let mut without = [0u64; 2];
    {
        let all = textures();
        for &at in all.iter() {
            // SAFETY: as in `let_go_idle`.
            let r = unsafe { &*(at as *const Resource) };
            if !fills(&r.desc) {
                continue;
            }
            let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
            match made.as_ref() {
                Some(host) => copies.push(match &host.tiled {
                    Some(tiled) => (r.data() as usize, r.desc, tiled.given_bytes(), true, 0),
                    None => (r.data() as usize, r.desc, host.bytes, false, host.base),
                }),
                None => without[usize::from(r.host.gone.load(Relaxed))] += 1,
            }
        }
    }
    let kinds = KINDS.each_ref().map(|k| k.load(Relaxed));
    let mut since = [0u64; 5];
    for ((slot, now), before) in since.iter_mut().zip([kinds[2], kinds[3], kinds[4], kinds[5], kinds[6]]).zip(&BEFORE) {
        *slot = now.saturating_sub(before.swap(now, Relaxed));
    }
    let video = crate::host::host().and_then(|h| h.video_memory());
    let noted_us = began.elapsed().as_micros() as u64;
    let walk = move || {
        fn texels(m: &texture::Mip) -> u64 {
            u64::from(m.width) * u64::from(m.height) * u64::from(m.depth)
        }
        let began = std::time::Instant::now();
        // Copies; their bytes; the bytes of levels not mapped; copies with
        // a level not mapped; with the largest level not mapped; with no
        // level mapped; copies without a console layout (not asked).
        let mut c = [0u64; 7];
        // Of the copies: made level by level, and the bytes of their tiles.
        let mut on_demand = [0u64; 2];
        for &(memory, desc, bytes, by_level, base) in &copies {
            c[0] += 1;
            c[1] += bytes;
            if by_level {
                on_demand[0] += 1;
                on_demand[1] += bytes;
                continue;
            }
            let Some(layout) = texture_layout(&desc).map(|t| t.planes[0].layout.clone()) else {
                c[6] += 1;
                continue;
            };
            if layout.size == 0
                || layout.mips.is_empty()
                || (base == 0 && crate::texture::committed(memory as *const u8, layout.size as usize))
            {
                continue;
            }
            // Every slice holds the whole chain: the levels of the tail in
            // its first block, the others after it from the smallest up
            // (`victory_formats::texture::Layout`).
            let mips = &layout.mips;
            let tail = (layout.first_tail_mip as usize).min(mips.len());
            let base = (base as usize).min(mips.len().saturating_sub(1));
            let there = |from: u64, to: u64| {
                (0..u64::from(layout.slices)).all(|slice| {
                    let at = memory as u64 + slice * layout.slice_size + from;
                    crate::texture::committed(at as *const u8, (to - from) as usize)
                })
            };
            let all: u64 = mips[base..].iter().map(texels).sum::<u64>().max(1);
            let (mut missing, mut any) = (0u64, false);
            for (level, m) in mips.iter().enumerate().take(tail).skip(base) {
                let end = if level == 0 { layout.slice_size } else { mips[level - 1].offset };
                if end <= m.offset {
                    continue;
                }
                if there(m.offset, end) {
                    any = true;
                } else {
                    missing += texels(m);
                    c[4] += u64::from(level == base);
                }
            }
            if base < mips.len() && tail < mips.len() {
                if there(0, layout.alignment.min(layout.slice_size).max(1)) {
                    any = true;
                } else {
                    missing += mips[tail.max(base)..].iter().map(texels).sum::<u64>();
                }
            }
            if missing > 0 {
                c[3] += 1;
                c[2] += (u128::from(bytes) * u128::from(missing) / u128::from(all)) as u64;
                c[5] += u64::from(!any);
            }
        }
        // Of the due textures without a host copy: how many; the bytes of
        // their memory; with all of it mapped, and those bytes; with part
        // of it mapped, and the bytes that are; with none of it mapped.
        let mapped = |list: &[(u64, u64)]| {
            let mut n = [0u64; 7];
            for &(at, len) in list {
                n[0] += 1;
                n[1] += len;
                let there = crate::texture::mapped_bytes(at as *const u8, len as usize);
                if len > 0 && there >= len {
                    n[2] += 1;
                    n[3] += len;
                } else if there > 0 {
                    n[4] += 1;
                    n[5] += there;
                } else {
                    n[6] += 1;
                }
            }
            n
        };
        let (never, gone) = (mapped(&never), mapped(&gone));
        let [budget_mb, used_mb] = video.map_or([0, 0], |v| [v[0] >> 20, v[1] >> 20]);
        let [copies_n, copies_mb, unmapped_mb, partly, largest, nothing, unknown] =
            [c[0], c[1] >> 20, c[2] >> 20, c[3], c[4], c[5], c[6]];
        let [without_never, without_gone] = without;
        let [due_slots, due_uploaded, due_other, alive_n, alive_mb] = [due[0], due[1], due[2], due[3], due[4] >> 20];
        let [never_n, never_mb, never_whole, never_whole_mb, never_part, never_part_mb, never_none] =
            [never[0], never[1] >> 20, never[2], never[3] >> 20, never[4], never[5] >> 20, never[6]];
        let [gone_n, gone_mb, gone_whole, gone_whole_mb, gone_part, gone_part_mb, gone_none] =
            [gone[0], gone[1] >> 20, gone[2], gone[3] >> 20, gone[4], gone[5] >> 20, gone[6]];
        let [let_go, let_go_mb, again, again_mb, made] = [since[0], since[1] >> 20, since[2], since[3] >> 20, since[4]];
        let walk_ms = began.elapsed().as_millis() as u64;
        let [by_level_n, by_level_mb] = [on_demand[0], on_demand[1] >> 20];
        tracing::info!(
            "card accounting: room {room}, the card {used_mb} MB in use of a budget of {budget_mb} MB; host copies of textures the title \
             fills: {copies_n} alive {copies_mb} MB, of which {unmapped_mb} MB are levels whose title memory is not mapped ({partly} copies \
             with such a level, {largest} of them the largest level, {nothing} with no level mapped; {unknown} without a console layout, not \
             asked); title textures without a host copy: {without_never} never had one, {without_gone} had one let go; due slots: \
             {due_slots} ({due_uploaded} uploaded before, {due_other} of nothing the title fills), their textures: {alive_n} with a host \
             copy alive ({alive_mb} MB, no card memory needed); {never_n} that never had one ({never_mb} MB of title memory: {never_whole} \
             all mapped {never_whole_mb} MB, {never_part} in part {never_part_mb} MB mapped, {never_none} not mapped); {gone_n} whose host \
             copy was let go ({gone_mb} MB: {gone_whole} all mapped {gone_whole_mb} MB, {gone_part} in part {gone_part_mb} MB mapped, \
             {gone_none} not mapped); since the line before: {let_go} host copies let go {let_go_mb} MB, {again} made again {again_mb} MB, \
             {made} made in all; noting took {noted_us} us on the frame's thread, the walk {walk_ms} ms on its own; of the host \
             copies {by_level_n} are made level by level and hold {by_level_mb} MB of tiles (in the MB alive, not in the levels not mapped)"
        );
        WALKING.store(false, Relaxed);
    };
    if std::thread::Builder::new().name("card accounting".into()).spawn(walk).is_err() {
        WALKING.store(false, Relaxed);
    }
}

/// Lets go of the host copies of textures the title fills that nothing
/// names any more: placed textures were never released (one host texture
/// per address and description ever viewed: 18,639 of them, 2.5 GB, after
/// nine minutes of run 24), nor those of texture objects before the title
/// released them. A host copy goes when
/// - the title fills the texture ([`fills`]) and the host never copied
///   into it: its contents are in title memory;
/// - only the resource holds it: no list not yet reset names it (a list
///   holds the copies of the textures it uses, `HostList::transition`);
/// - only the host copy holds the host texture: no descriptor slot views
///   it (a slot keeps what it views, `HostHeap::kept`), so no shader can
///   read it through a slot made earlier, by a table or by an index;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next use makes the host copy anew and uploads the title's memory
/// again (its staging state goes with it). The title resource stays: its
/// address is what views and lists name.
/// shortcut: [`host_resource`] hands out the host texture without holding
/// it; a thread that asked for it and has not yet recorded its use (which
/// makes the list or the slot hold it) is protected by that idle time alone.
/// Every caller uses it at once, within the title's call.
#[cfg(windows)]
const STREAMED_OUT_IDLE_MS: u64 = 6_000;

fn parse_sweep_unmapped(val: Option<&std::ffi::OsStr>) -> bool {
    val.is_none_or(|v| v != "0")
}

#[cfg(windows)]
fn sweep_unmapped_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_sweep_unmapped(std::env::var_os("VICTORY_SWEEP_UNMAPPED").as_deref()))
}

#[cfg(any(windows, test))]
fn streamed_out_candidate(placed: bool, fills: bool, used: u64, idle: bool, host_wrote: bool) -> bool {
    placed && fills && used != 0 && idle && !host_wrote
}

fn parse_mapped_recheck_ms(val: Option<&str>) -> u64 {
    val.and_then(|v| v.trim().parse().ok()).unwrap_or(10_000)
}

#[cfg(windows)]
fn mapped_recheck_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| parse_mapped_recheck_ms(std::env::var("VICTORY_MAPPED_RECHECK_MS").ok().as_deref()))
}

#[cfg(any(windows, test))]
fn mapped_lately_at(seen: u64, now: u64, window: u64) -> bool {
    window > 0 && seen != 0 && now.saturating_add(1) < seen.saturating_add(window)
}

#[cfg(windows)]
fn mapped_lately(r: &Resource) -> bool {
    mapped_lately_at(
        r.host.mapped_seen.load(std::sync::atomic::Ordering::Relaxed),
        crate::host::now_ms(),
        mapped_recheck_ms(),
    )
}

#[cfg(windows)]
fn seen_mapped(r: &Resource, mapped: bool) -> bool {
    if mapped {
        r.host
            .mapped_seen
            .store(crate::host::now_ms().saturating_add(1), std::sync::atomic::Ordering::Relaxed);
    }
    mapped
}

#[cfg(windows)]
fn sweep_budget() -> Option<std::time::Duration> {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let ms = *MS.get_or_init(|| {
        std::env::var("VICTORY_SWEEP_BUDGET_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0)
    });
    (ms > 0).then(|| std::time::Duration::from_millis(ms))
}

#[cfg(windows)]
fn over_budget(began: std::time::Instant) -> bool {
    sweep_budget().is_some_and(|budget| began.elapsed() > budget)
}

#[cfg(windows)]
fn evict_idle_host_with(
    at: usize,
    r: &Resource,
    idle_ms: u64,
    idle_frames: u64,
    require_unreferenced: bool,
) -> Option<u64> {
    use std::sync::atomic::Ordering::Relaxed;
    let gone = {
        let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        let idle = made.as_ref().is_some_and(|host| {
            crate::host::long_ago(r.host.used.load(Relaxed), idle_ms, idle_frames)
                && std::sync::Arc::strong_count(host) == 1
                && (!require_unreferenced || crate::host::references(&host.texture) == 1)
        });
        if idle {
            // Under the lock: the next use must not find the staging
            // state of the texture let go (it says "uploaded").
            crate::texture::unstage(at as This);
            r.host.wanted.store(u32::MAX, Relaxed);
            // Not used since: the looks pass it by (`used == 0`) until
            // a use makes its copy again. The next use stamps it under this lock.
            r.host.used.store(0, Relaxed);
            r.host.mapped_seen.store(0, Relaxed);
            made.take()
        } else {
            None
        }
    };
    let host = gone?;
    let freed = host.card_bytes();
    r.host.gone.store(true, Relaxed);
    KINDS[2].fetch_add(1, Relaxed);
    KINDS[3].fetch_add(freed, Relaxed);
    crate::host::retire(host);
    Some(freed)
}

#[cfg(windows)]
fn evict_idle_host(at: usize, r: &Resource, idle_ms: u64, idle_frames: u64) -> Option<u64> {
    evict_idle_host_with(at, r, idle_ms, idle_frames, true)
}

/// Called before a submission starts, by the thread that submits.
/// `VICTORY_TEXTURE_SWEEP=0` lets nothing go.
#[cfg(windows)]
pub(crate) fn let_go_idle() {
    use std::sync::atomic::Ordering::Relaxed;
    const IDLE_FRAMES: u64 = 4;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SWEEP").is_none_or(|v| v != "0")) {
        return;
    }
    // Copies replaced by ones with more levels, as any let go.
    {
        let mut replaced = REPLACED.lock().unwrap_or_else(|e| e.into_inner());
        let (gone, keep): (Vec<_>, Vec<_>) =
            replaced.drain(..).partition(|(at, _)| crate::host::long_ago(*at, 1000, IDLE_FRAMES));
        *replaced = keep;
        drop(replaced);
        for (_, made) in gone {
            crate::host::retire(made);
        }
    }
    let memory = crate::host::host().and_then(|h| h.video_memory());
    static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let keep = *KEEP
        .get_or_init(|| !matches!(std::env::var("VICTORY_TEXTURE_KEEP").as_deref(), Ok("0") | Ok("1")));
    let (idle_ms, most) = match memory {
        Some([budget, used, ..]) if keep => crate::host::vram_keep_below(budget, weighed(budget, used), room_line(budget)),
        _ => (crate::host::vram_idle_ms(memory), u64::MAX),
    };
    // For the trail (`crate::host::trail`): how many went, their bytes,
    // and the first one.
    let (mut went, mut bytes, mut first) = (0u64, 0u64, None);
    let written = crate::texture::host_written_snapshot();
    let all = textures();
    let began = std::time::Instant::now();
    // First, free copies of placed textures whose title memory is no longer mapped.
    // When VRAM is tight (>= 85% of room line or no block room), scan the full table
    // and accept a larger unmapped batch so stale bindless textures release promptly.
    let tight_vram = memory.is_some_and(|[budget, used, ..]| {
        used >= room_line(budget) / 100 * 85 || !has_block_room(Some([budget, used, 0, 0]))
    });
    let mut unmapped_pinned = crate::host::ByCopy::<usize>::default();
    if sweep_unmapped_on() {
        let unmapped_part = if tight_vram { all.len().max(8192) } else { 8192 };
        let unmapped_cap = if tight_vram { 4096 } else { 512 };
        static UNMAPPED_FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let (mut looked, mut next) = (0, 0);
        let mut cut = false;
        for &at in all.range(UNMAPPED_FROM.load(Relaxed)..).take(unmapped_part) {
            if looked % 64 == 63 && over_budget(began) {
                next = at;
                cut = true;
                break;
            }
            looked += 1;
            next = at + 1;
            // SAFETY: as below.
            let r = unsafe { &*(at as *const Resource) };
            let used = r.host.used.load(Relaxed);
            if !streamed_out_candidate(
                r.host.placed.load(Relaxed),
                fills(&r.desc),
                used,
                used != 0 && crate::host::long_ago(used, STREAMED_OUT_IDLE_MS, IDLE_FRAMES),
                false,
            ) || written.contains(&at)
                || mapped_lately(r)
                || seen_mapped(r, crate::texture::committed(r.data().cast_const(), 1))
            {
                continue;
            }
            if let Some(freed) = evict_idle_host(at, r, STREAMED_OUT_IDLE_MS, IDLE_FRAMES) {
                went += 1;
                bytes += freed;
                if first.is_none() {
                    first = Some(at);
                }
            } else if unmapped_pinned.len() < unmapped_cap {
                // Only reclaim slot-pinned copies when zero bytes across the full
                // mip chain remain mapped, preserving lower mips still in use.
                let extent = footprint(&r.desc).map_or(1, |f| f.size as usize);
                if crate::texture::mapped_bytes(r.data().cast_const(), extent) == 0 {
                    let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(host) = made.as_ref()
                        && std::sync::Arc::strong_count(host) == 1
                    {
                        let raw = windows::core::Interface::as_raw(&host.texture) as usize;
                        unmapped_pinned.insert(raw, at);
                    }
                }
            }
        }
        UNMAPPED_FROM.store(if looked == unmapped_part || cut { next } else { 0 }, Relaxed);
    }
    // With a limit, the longest idle first.
    let mut by_age: Vec<(u64, usize)> = Vec::new();
    if most != u64::MAX {
        for &at in all.iter() {
            // SAFETY: as below.
            let r = unsafe { &*(at as *const Resource) };
            let used = r.host.used.load(Relaxed);
            if used != 0 && fills(&r.desc) && crate::host::long_ago(used, idle_ms, IDLE_FRAMES) {
                by_age.push((used & 0xffff_ffff, at));
            }
        }
        by_age.sort_unstable();
    }
    // Without one, while textures are kept for minutes, a part of them at
    // each look, the next one at the next: a play has over 100,000
    // (`VICTORY_TEXTURE_SWEEP=whole`: all each time, as before).
    const PART: usize = 8192;
    static FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let whole = *WHOLE.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SWEEP").is_some_and(|v| v == "whole"));
    let part = if most != u64::MAX {
        0
    } else if whole || idle_ms < 60_000 {
        usize::MAX
    } else {
        PART
    };
    let from = if part == PART { FROM.load(Relaxed) } else { 0 };
    let mut looked = 0;
    for at in all.range(from..).take(part).copied().chain(by_age.iter().map(|&(_, at)| at)) {
        if bytes >= most {
            break;
        }
        looked += 1;
        if part == PART {
            FROM.store(if looked == PART { at + 1 } else { 0 }, Relaxed);
        }
        // SAFETY: a texture leaves the table before it is freed, under the
        // lock held here (`Drop for Resource`).
        let r = unsafe { &*(at as *const Resource) };
        // (Without its lock first: most were used lately or have none.)
        let used = r.host.used.load(Relaxed);
        if used == 0 || !fills(&r.desc) || !crate::host::long_ago(used, idle_ms, IDLE_FRAMES) || written.contains(&at) {
            continue;
        }
        if let Some(freed) = evict_idle_host(at, r, idle_ms, IDLE_FRAMES) {
            went += 1;
            bytes += freed;
            if first.is_none() {
                first = Some(at);
            }
        }
    }
    // The table of textures is let go first: descriptor calls take `HostHeap::made`
    // while workers in `HostHeap::mirror` call `create_at_address -> textures()`, so
    // holding `textures()` across descriptor calls would create an AB-BA deadlock.
    drop(all);
    if !unmapped_pinned.is_empty() {
        let (evictable, _, _) = crate::descriptor::evictable_slots(&unmapped_pinned, 0, 0, true);
        if !evictable.is_empty() {
            for slots in evictable.values() {
                crate::descriptor::evict_unmapped_resource_slots(slots);
            }
            let all = textures();
            for at in evictable.into_keys() {
                if !all.contains(&at) {
                    continue;
                }
                // SAFETY: `at` is verified live while `all` (`textures()`) lock is held.
                let r = unsafe { &*(at as *const Resource) };
                if let Some(freed) = evict_idle_host_with(at, r, STREAMED_OUT_IDLE_MS, IDLE_FRAMES, false) {
                    went += 1;
                    bytes += freed;
                    if first.is_none() {
                        first = Some(at);
                    }
                }
            }
        }
    }
    SWEPT_US[0].fetch_add(1, Relaxed);
    SWEPT_US[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    SWEPT_US[2].fetch_max(began.elapsed().as_micros() as u64, Relaxed);
    // Memory stack by skornuta (skornuta/victory-memory-stack 57fb136,
    // GPL-3.0): `VICTORY_SLOT_EVICT=1`; without it, nothing.
    slot_evict(memory, idle_ms, IDLE_FRAMES);
    if went > 0 {
        crate::host::trail(|| {
            format!(
                "sweep: {went} host copies of textures the title fills let go ({} KiB), each held by its title texture alone (no list, no slot); the first: title texture {:#x}",
                bytes >> 10,
                first.unwrap_or(0)
            )
        });
    }
}

// Slot eviction: memory stack by skornuta (skornuta/victory-memory-stack 57fb136, GPL-3.0),
// patches 06 and 07 and the slot eviction of their base.

/// Counts of [`slot_evict`]: textures let go though slots showed them,
/// their bytes, slots put back to waiting, textures made again since, of
/// them those back within [`FAST_BACK_MS`] (bad victims), the summed
/// tenths of a second they were away, and attempts given up because a draw
/// used the texture meanwhile.
#[cfg(windows)]
pub(crate) static SLOT_EVICT: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// [`slot_evict`] as of its last pass that looked at textures: whether it
/// is evicting (between its two lines, on the way down); of the
/// idle-looking textures (the last, their count), those it kept because a
/// draw's table showed one of their slots within the idle time, and those
/// it may not take because a slot shaders pick by index (or a dynamic one,
/// or one no table showed lately) shows them.
#[cfg(windows)]
pub(crate) static SLOT_STATE: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// A texture back within this time was a bad victim; one that came back
/// is not a victim again for [`PROTECT_MS`].
#[cfg(windows)]
const FAST_BACK_MS: u64 = 2_000;
#[cfg(windows)]
const PROTECT_MS: u64 = 60_000;

/// Parses budget-reactive slot-eviction settings (`None` only when `VICTORY_SLOT_EVICT=0`),
/// defaulting to tighter thresholds (`88%`/`82%`) on <=8 GiB cards (`planned budget <= 7500 MiB`)
/// so eviction starts below the 90% room line unless explicitly overridden.
fn parse_slot_evict_settings_for(
    enabled: Option<&str>,
    high: Option<u64>,
    low: Option<u64>,
    cap_mb: Option<u64>,
    budget: u64,
) -> Option<(u64, u64, u64)> {
    if enabled.is_some_and(|v| v.trim() == "0") {
        return None;
    }
    let small_card = budget > 0 && (budget >> 20) <= 7_500;
    let default_high = if small_card { 88 } else { 92 };
    let default_span = if small_card { 6 } else { 4 };
    let high = high.unwrap_or(default_high).clamp(50, 97);
    let low = low.unwrap_or(high.saturating_sub(default_span)).clamp(40, high - 1);
    Some((high, low, cap_mb.unwrap_or(256).clamp(16, 2048) << 20))
}

/// Parses budget-reactive slot-eviction settings (`None` only when `VICTORY_SLOT_EVICT=0`).
#[cfg_attr(not(windows), allow(dead_code))]
fn parse_slot_evict_settings(
    enabled: Option<&str>,
    high: Option<u64>,
    low: Option<u64>,
    cap_mb: Option<u64>,
) -> Option<(u64, u64, u64)> {
    parse_slot_evict_settings_for(enabled, high, low, cap_mb, 0)
}

/// Budget-reactive slot eviction: enabled by default (`VICTORY_SLOT_EVICT=0` disables).
/// Eviction starts above `VICTORY_SLOT_EVICT_PERCENT` of the card's budget (92 on >8 GiB,
/// 88 on <=8 GiB, 50 to 97) and evicts up to `VICTORY_SLOT_EVICT_MB` (256, 16 to 2048) per
/// sweep until usage drops below `VICTORY_SLOT_EVICT_LOW_PERCENT`.
#[cfg(windows)]
fn slot_evict_settings(budget: u64) -> Option<(u64, u64, u64)> {
    static S: std::sync::OnceLock<(Option<String>, Option<u64>, Option<u64>, Option<u64>)> =
        std::sync::OnceLock::new();
    let (enabled, high, low, cap_mb) = S.get_or_init(|| {
        let num = |k: &str| std::env::var(k).ok().and_then(|v| v.trim().parse::<u64>().ok());
        (
            std::env::var("VICTORY_SLOT_EVICT").ok(),
            num("VICTORY_SLOT_EVICT_PERCENT"),
            num("VICTORY_SLOT_EVICT_LOW_PERCENT"),
            num("VICTORY_SLOT_EVICT_MB"),
        )
    });
    parse_slot_evict_settings_for(enabled.as_deref(), *high, *low, *cap_mb, budget)
}

/// How many bytes over `percent` of `budget` the card's `used` is.
#[cfg_attr(not(windows), allow(dead_code))]
fn excess(budget: u64, used: u64, percent: u64) -> u64 {
    used.saturating_sub(budget / 100 * percent)
}

/// What a [`slot_evict`] pass does, with the card's `used` bytes of
/// `budget`: whether eviction is on from here (`evicting`: it was on after
/// the last pass) and how many bytes to let go now. It starts once the card
/// is over `high` percent, then lets go of the excess over `low` percent,
/// at most `cap` a pass, until it is under `low`, and stops: the card does
/// not sit on one line, freeing and making copies again every second.
#[cfg_attr(not(windows), allow(dead_code))]
fn slot_plan(evicting: bool, budget: u64, used: u64, high: u64, low: u64, cap: u64) -> (bool, u64) {
    if !evicting && used <= budget / 100 * high {
        return (false, 0);
    }
    match excess(budget, used, low) {
        0 => (false, 0),
        need => (true, need.min(cap)),
    }
}

/// The latest frame of `ring` (frame, milliseconds, oldest first) at or
/// before `at_ms`; `None` if the ring does not reach back that far.
#[cfg_attr(not(windows), allow(dead_code))]
fn frame_at(ring: &std::collections::VecDeque<(u64, u64)>, at_ms: u64) -> Option<u64> {
    ring.iter().rev().find(|&&(_, ms)| ms <= at_ms).map(|&(frame, _)| frame)
}

/// The addresses of `copies` (`(at, last_used, bytes, block_used)`), sorted,
/// preferring idle copies in sparse pool blocks (`block_used < sparse_limit`,
/// least-populated block first then oldest) before dense/non-pooled LRU copies,
/// whose bytes first cover `need`.
#[cfg_attr(not(windows), allow(dead_code))]
fn evict_covering(mut copies: Vec<(usize, u64, u64, u64)>, need: u64, sparse_limit: u64) -> Vec<usize> {
    copies.sort_by_key(|&(_, used, _, block_used)| {
        let sparse = block_used < sparse_limit;
        (!sparse, if sparse { block_used } else { u64::MAX }, used)
    });
    let mut sum = 0u64;
    let mut out: Vec<usize> = copies
        .into_iter()
        .take_while(|&(_, _, bytes, _)| {
            let more = sum < need;
            sum += bytes;
            more
        })
        .map(|(at, ..)| at)
        .collect();
    out.sort_unstable();
    out
}

/// The addresses of the oldest of `copies` (address, last use, bytes),
/// sorted, whose bytes first cover `need`.
#[cfg_attr(not(windows), allow(dead_code))]
fn oldest_covering(copies: Vec<(usize, u64, u64)>, need: u64) -> Vec<usize> {
    let wrapped = copies.into_iter().map(|(at, used, bytes)| (at, used, bytes, u64::MAX)).collect();
    evict_covering(wrapped, need, 0)
}

/// Maximum idle cutoffs for `slot_evict`, clamped well inside `RING`'s 120 s history
/// so `frame_at` never returns `None` while `vram_keep_below` holds `KEPT_MS = 600_000`.
#[cfg_attr(not(windows), allow(dead_code))]
fn slot_evict_idle_ms(budget: u64, used: u64, high: u64) -> u64 {
    const MAX_MS: u64 = 60_000;
    const MIN_MS: u64 = 5_000;
    const TIGHT_PCT: u64 = 96;
    if budget == 0 {
        return MAX_MS;
    }
    let pct_x100 = ((u128::from(used) * 10_000) / u128::from(budget)).min(10_000) as u64;
    let start = high.min(TIGHT_PCT.saturating_sub(1)) * 100;
    let end = TIGHT_PCT * 100;
    if pct_x100 <= start {
        MAX_MS
    } else if pct_x100 >= end {
        MIN_MS
    } else {
        MAX_MS - ((MAX_MS - MIN_MS) * (pct_x100 - start)) / (end - start)
    }
}

/// With [`slot_evict_settings`], under pressure: lets go of idle host
/// copies of textures the title fills that only title slots hold, the ones
/// a draw reads through a table (`crate::descriptor::evictable_slots`).
/// The sweep ([`let_go_idle`]) takes only copies nothing but their title
/// texture holds, and a texture drawn through a table always has a slot
/// that shows it.
///
/// The slots go back to waiting first (null views: nothing reads the
/// resource through them any more; `crate::descriptor::evict_slots`), then
/// the copy is taken under its lock if still idle and held by no list,
/// and retired behind the running submissions; else the slots are made
/// again before the next submission. A list holds a copy by `Arc`
/// (`strong_count`): such a texture is never taken. A draw that reads the
/// texture through a table makes the copy again from title memory, and its
/// slot after the list ([`hosted`], `HostHeap::mirror_after`). A texture
/// any of whose slots a draw's table showed after "idle time ago" is kept:
/// a texture drawn through a table every frame never asks for its host
/// copy again, so its last use says nothing of that, and only its slots'
/// table stamps do. That frame is read from a ring of (frame, time) points
/// kept at most one a second, two minutes of them. A texture that came
/// back is not taken again for [`PROTECT_MS`].
///
/// shortcut: as the sweep's, a thread that took a view of the copy and has
/// not yet recorded its use is protected by the idle time alone.
/// Called by the sweep with the table of textures let go; holds it itself.
/// True when pooled card texture blocks are fragmented (`<= 8 GiB`: >=256 MiB and >=25% free,
/// or >=192 MiB free with >=3 sparse <50% blocks; >8 GiB: >=2 GiB and >50% free, or >=1 GiB
/// free with >=4 sparse blocks).
#[cfg(any(windows, test))]
fn block_wasteful_with(budget: u64, held: u64, free: u64, sparse: usize) -> bool {
    if budget > 0 && (budget >> 20) <= 7_500 {
        (free >= (256 << 20) && free.saturating_mul(4) >= held) || (free >= (192 << 20) && sparse >= 3)
    } else {
        (free >= (2 << 30) && free.saturating_mul(2) > held) || (free >= (1 << 30) && sparse >= 4)
    }
}

/// True when pooled card texture blocks are predominantly holes (`block_wasteful_with` with
/// `sparse == 0`).
#[cfg(any(windows, test))]
#[allow(dead_code)]
fn block_wasteful(budget: u64, held: u64, free: u64) -> bool {
    block_wasteful_with(budget, held, free, 0)
}

/// True when zero bytes across `[at, at + extent)` remain committed/mapped.
#[cfg(windows)]
fn is_fully_unmapped(at: *const u8, extent: usize) -> bool {
    !crate::texture::committed(at, 1) && crate::texture::mapped_bytes(at, extent) == 0
}

/// Clamped idle cutoff used across all phases of `slot_evict`.
#[cfg_attr(not(windows), allow(dead_code))]
fn slot_evict_cutoff_ms(budget: u64, used: u64, high: u64, idle_ms: u64) -> u64 {
    idle_ms.min(slot_evict_idle_ms(budget, used, high))
}

/// Byte budget for `VICTORY_PARK_COMPACT_WASTE` compaction, bounded by `cap`.
#[cfg_attr(not(windows), allow(dead_code))]
fn waste_evict_need(cap: u64, free_blocks: u64, block_bytes: u64) -> u64 {
    (free_blocks / 2).max(block_bytes).min(cap)
}

#[cfg(windows)]
fn slot_evict(video: Option<[u64; 4]>, idle_ms: u64, frames: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let Some([budget, used, ..]) = video else {
        return;
    };
    let Some((high, low, cap)) = slot_evict_settings(budget) else {
        return;
    };
    let evict_idle_ms = slot_evict_cutoff_ms(budget, used, high, idle_ms);
    static RING: std::sync::Mutex<std::collections::VecDeque<(u64, u64)>> =
        std::sync::Mutex::new(std::collections::VecDeque::new());
    let now_ms = crate::host::now_ms();
    let frame = crate::frame::current();
    let cutoff = {
        let mut ring = RING.lock().unwrap_or_else(|e| e.into_inner());
        // (At most a point a second: the sweep runs at every submission.)
        if ring.back().is_none_or(|&(_, ms)| now_ms >= ms + 1000) {
            ring.push_back((frame, now_ms));
        }
        while ring.len() > 120 {
            ring.pop_front();
        }
        frame_at(&ring, now_ms.saturating_sub(evict_idle_ms))
    };
    static EVICTING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    // Above 96% of budget, lift the per-sweep cap so scene-transition bursts
    // drain the full excess over `low` in one sweep rather than trailing behind.
    let effective_cap = if used >= budget / 100 * 96 { u64::MAX } else { cap };
    let (on, mut need) = slot_plan(EVICTING.load(Relaxed), budget, used, high, low, effective_cap);
    EVICTING.store(on, Relaxed);
    SLOT_STATE[0].store(u64::from(on), Relaxed);
    let mut waste_only = false;
    if need == 0 && crate::switch::on("VICTORY_PARK_COMPACT_WASTE") {
        let (held_blocks, free_blocks, sparse_blocks) = crate::pool::block_waste_info();
        if block_wasteful_with(budget, held_blocks, free_blocks, sparse_blocks) {
            waste_only = true;
            need = waste_evict_need(cap, free_blocks, crate::pool::BLOCK_BYTES);
        }
    }
    if need == 0 {
        return;
    }
    // Emergency cutoff when VRAM exceeds 95% before `idle_ms` of history accumulates.
    let Some(cutoff) = cutoff.or_else(|| (!waste_only && used >= budget / 100 * 95).then(|| frame.saturating_sub(frames))) else {
        return;
    };
    struct Candidate {
        at: usize,
        raw: usize,
        used_ts: u64,
        bytes: u64,
        placed: bool,
        unmapped: bool,
    }
    // Phase 1: gather candidates under `textures()` and release it before any
    // `crate::descriptor::*` / `crate::pool::*` call (`HostHeap::mirror` holds
    // `HostHeap::made` when calling `create_at_address -> textures()`, so holding
    // `textures()` across descriptor calls causes an AB-BA deadlock).
    let is_idle = |stamp: u64| stamp != 0 && crate::host::long_ago(stamp, evict_idle_ms, frames);
    let written = crate::texture::host_written_snapshot();
    let mut candidates = Vec::new();
    let mut raws = crate::host::ByCopy::default();
    {
        let all = textures();
        for &at in all.iter() {
            // SAFETY: as in `let_go_idle`.
            let r = unsafe { &*(at as *const Resource) };
            let stamp = r.host.used.load(Relaxed);
            if !is_idle(stamp)
                || !fills(&r.desc)
                || written.contains(&at)
            {
                continue;
            }
            let back = r.host.slot_returned.load(Relaxed);
            if back != 0 && !crate::host::long_ago(back, PROTECT_MS, 0) {
                continue;
            }
            let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(host) = made.as_ref()
                && std::sync::Arc::strong_count(host) == 1
            {
                let raw = windows::core::Interface::as_raw(&host.texture) as usize;
                let placed = r.host.placed.load(Relaxed);
                let unmapped = placed
                    && is_fully_unmapped(
                        r.data().cast_const(),
                        footprint(&r.desc).map_or(1, |f| f.size as usize),
                    );
                candidates.push(Candidate {
                    at,
                    raw,
                    used_ts: stamp & 0xffff_ffff,
                    bytes: host.card_bytes(),
                    placed,
                    unmapped,
                });
                raws.insert(raw, at);
            }
        }
    }
    if candidates.is_empty() {
        return;
    }
    let mut evicted_ats = std::collections::HashSet::<usize>::new();
    let evict_pass = |pass_raws: &crate::host::ByCopy<usize>,
                      allow_bindless: bool,
                      use_waiting: bool,
                      pass_need: u64,
                      filter_waste: bool,
                      evicted_ats: &mut std::collections::HashSet<usize>,
                      record_state: bool| -> (u64, u64) {
        if pass_raws.is_empty() || pass_need == 0 {
            return (0, 0);
        }
        let (slots, kept, blocked) = crate::descriptor::evictable_slots(pass_raws, frame, cutoff, allow_bindless);
        if record_state {
            SLOT_STATE[3].store(pass_raws.len() as u64, Relaxed);
            SLOT_STATE[2].store(blocked, Relaxed);
            SLOT_STATE[1].store(kept, Relaxed);
        }
        if slots.is_empty() {
            return (0, 0);
        }
        let raw_list: Vec<usize> = candidates
            .iter()
            .filter(|c| slots.contains_key(&c.at) && pass_raws.contains_key(&c.raw))
            .map(|c| c.raw)
            .collect();
        let block_used = crate::pool::block_used_bytes(&raw_list);
        let mut prioritized = Vec::new();
        for c in &candidates {
            if evicted_ats.contains(&c.at) || !pass_raws.contains_key(&c.raw) || !slots.contains_key(&c.at) {
                continue;
            }
            let bu = block_used.get(&c.raw).copied().unwrap_or(crate::pool::BLOCK_BYTES);
            if filter_waste && bu >= crate::pool::BLOCK_BYTES / 2 {
                continue;
            }
            prioritized.push((c.at, c.used_ts, c.bytes, bu));
        }
        if prioritized.is_empty() {
            return (0, 0);
        }
        let victims = evict_covering(prioritized, pass_need, crate::pool::BLOCK_BYTES / 2);
        let (mut n_batch, mut bytes_batch) = (0u64, 0u64);
        // Phase 2: unmake descriptor slots without `textures()` held.
        for &at in &victims {
            let reset = if use_waiting {
                crate::descriptor::evict_slots(at, &slots[&at])
            } else {
                crate::descriptor::evict_unmapped_resource_slots(&slots[&at])
            };
            SLOT_EVICT[2].fetch_add(reset, Relaxed);
        }
        // Phase 3: verify resources are still registered under `textures()` and
        // retire idle host copies, deferring `texture_made` until `textures()` is dropped.
        let mut restore = Vec::new();
        {
            let all = textures();
            for at in victims {
                if !all.contains(&at) {
                    continue;
                }
                // SAFETY: `at` is verified live while `all` (`textures()`) lock is held.
                let r = unsafe { &*(at as *const Resource) };
                let gone = {
                    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
                    let idle = made.as_ref().is_some_and(|host| {
                        is_idle(r.host.used.load(Relaxed))
                            && std::sync::Arc::strong_count(host) == 1
                    });
                    if idle {
                        // As the sweep lets a copy go (`let_go_idle`).
                        crate::texture::unstage(at as This);
                        r.host.wanted.store(u32::MAX, Relaxed);
                        r.host.used.store(0, Relaxed);
                        r.host.slot_evicted.store(crate::host::moment().max(1), Relaxed);
                        made.take()
                    } else {
                        None
                    }
                };
                match gone {
                    Some(host) => {
                        let freed = host.card_bytes();
                        r.host.gone.store(true, Relaxed);
                        KINDS[2].fetch_add(1, Relaxed);
                        KINDS[3].fetch_add(freed, Relaxed);
                        SLOT_EVICT[0].fetch_add(1, Relaxed);
                        SLOT_EVICT[1].fetch_add(freed, Relaxed);
                        evicted_ats.insert(at);
                        n_batch += 1;
                        bytes_batch += freed;
                        crate::host::retire(host);
                    }
                    None => {
                        // Used meanwhile: its slots are made again before the next
                        // submission.
                        SLOT_EVICT[6].fetch_add(1, Relaxed);
                        restore.push(at);
                    }
                }
            }
        }
        for at in restore {
            if !use_waiting {
                crate::descriptor::requeue_slots(at, &slots[&at]);
            }
            crate::descriptor::texture_made(at);
        }
        (n_batch, bytes_batch)
    };
    // Tier 0: never evict bindless slots (`stamp == 0`), keeping all shader-indexed textures.
    let (mut n, mut bytes) = evict_pass(&raws, false, true, need, waste_only, &mut evicted_ats, true);
    // Tier 1a: if more headroom is needed, evict placed bindless textures whose full
    // title footprint is unmapped without adding entries to `WAITING`.
    if bytes < need {
        let mut raws_unmapped = crate::host::ByCopy::default();
        for c in &candidates {
            if !evicted_ats.contains(&c.at) && c.placed && c.unmapped {
                raws_unmapped.insert(c.raw, c.at);
            }
        }
        let (dn, dbytes) = evict_pass(
            &raws_unmapped,
            true,
            false,
            need.saturating_sub(bytes),
            waste_only,
            &mut evicted_ats,
            false,
        );
        n += dn;
        bytes += dbytes;
    }
    if n > 0 {
        let total_evicted = SLOT_EVICT[0].load(Relaxed);
        if total_evicted == n || (total_evicted / 1000) != (total_evicted.saturating_sub(n) / 1000) {
            tracing::info!(
                evicted_now = n,
                freed_mb = bytes >> 20,
                total_evicted,
                total_freed_mb = SLOT_EVICT[1].load(Relaxed) >> 20,
                "slot_evict reclaimed host copies under VRAM pressure"
            );
        }
        crate::host::trail(|| format!("sweep: {n} host copies let go with their slots under pressure ({} KiB)", bytes >> 10));
    }
}

/// Since the start: looks of [`let_go_idle`], their microseconds, and the
/// longest one's.
#[cfg(windows)]
pub(crate) static SWEPT_US: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// For the memory line: the host copies the sweep never lets go
/// ([`let_go_idle`] takes only copies of textures the title fills that the
/// host never copied into), by what would say they are dead weight. A
/// count and the bytes (twins included) of: the copies the host renders to
/// or writes; of them, those whose title memory is not mapped now (its
/// first page); those nothing has used for 30 seconds and 60 frames and
/// that no list and no slot holds; those that are both; the copies of
/// textures the title fills that the host copied into; and, of the first,
/// the placed ones. Render-target copies grew from 2,319 MB at the world's
/// first frame to 3,075 MB 150 s later in run 197 and never shrank, while
/// 26,517 copies of filled textures were let go to stay under the card's
/// line.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn targets_census() -> [u64; 12] {
    use std::sync::atomic::Ordering::Relaxed;
    let mut c = [0u64; 12];
    let all = textures();
    for &at in all.iter() {
        // SAFETY: as in `let_go_idle`.
        let r = unsafe { &*(at as *const Resource) };
        let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        let Some(host) = made.as_ref() else {
            continue;
        };
        let copied_into = host.filled && crate::texture::host_wrote(at);
        if host.filled && !copied_into {
            continue;
        }
        let twin_bytes = r
            .host
            .twin
            .as_ref()
            .and_then(|s| s.existing_twin())
            .map_or(0, |t| t.colour.bytes);
        let bytes = host.bytes + twin_bytes;
        let mut add = |i: usize| {
            c[i] += 1;
            c[i + 1] += bytes;
        };
        if copied_into {
            add(8);
            continue;
        }
        add(0);
        let placed = r.host.placed.load(Relaxed);
        // Its first page: what is there of a texture starts there.
        let unmapped = placed && !crate::texture::committed(r.data().cast_const(), 1);
        let idle = crate::host::long_ago(r.host.used.load(Relaxed), 30_000, 60)
            && std::sync::Arc::strong_count(host) == 1
            && crate::host::references(&host.texture) == 1;
        if unmapped {
            add(2);
        }
        if idle {
            add(4);
        }
        if unmapped && idle {
            add(6);
        }
        if placed {
            add(10);
        }
    }
    c
}

/// For the memory line: title textures with a host copy the host renders
/// to or writes and those copies' bytes (twins included); title textures
/// without a host copy and the bytes of title memory they are; host copies
/// of textures the title fills and their bytes; of all title textures,
/// the placed ones with a host copy; the bytes of the twins alone (the
/// layer's own: the console has no second texture for a depth texture
/// shaders write); and, of the host copies of placed textures the title
/// fills, the bytes of those whose title memory is not mapped any more and
/// of those a descriptor slot still shows (the card holds a texture the
/// title has given up for as long as a slot shows it). The last two are
/// estimates from every 16th such texture: asking Windows about the memory
/// of all 16,000 takes too long.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn census() -> [u64; 10] {
    const EVERY: u64 = 16;
    let mut count = [0u64; 10];
    let mut placed_filled = 0u64;
    let all = textures();
    for &at in all.iter() {
        // SAFETY: as in `let_go_idle`.
        let r = unsafe { &*(at as *const Resource) };
        let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        match made.as_ref() {
            Some(host) => {
                let twin_bytes = r
                    .host
                    .twin
                    .as_ref()
                    .and_then(|slot| slot.existing_twin())
                    .map_or(0, |t| t.colour.bytes);
                let kind = if host.filled { 4 } else { 0 };
                count[kind] += 1;
                count[kind + 1] += host.bytes + twin_bytes;
                count[7] += twin_bytes;
                let placed = r.host.placed.load(std::sync::atomic::Ordering::Relaxed);
                if placed {
                    count[6] += 1;
                }
                if placed && host.filled {
                    placed_filled += 1;
                    // Its first page: a texture's smallest mips lie there,
                    // and are mapped first and unmapped last.
                    if placed_filled.is_multiple_of(EVERY) && !crate::texture::committed(r.data().cast_const(), 1) {
                        count[8] += host.bytes * EVERY;
                        if crate::host::references(&host.texture) > 1 {
                            count[9] += host.bytes * EVERY;
                        }
                    }
                }
            }
            None => {
                count[2] += 1;
                count[3] += footprint(&r.desc).map_or(0, |f| f.size);
            }
        }
    }
    count
}

/// Host textures alive (the title's and the twins) and the bytes the host
/// gives them, for the memory line.
#[cfg(windows)]
pub(crate) static HOST_TEXTURES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The bytes the host allocates for `texture`.
#[cfg(windows)]
fn host_bytes(texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource) -> u64 {
    let Some(host) = crate::host::host() else {
        return 0;
    };
    // SAFETY: plain queries on a live resource and device.
    unsafe {
        let desc = texture.GetDesc();
        host.device.GetResourceAllocationInfo(0, &[desc]).SizeInBytes
    }
}

#[cfg(any(windows, test))]
fn note_sent_at(sent: &std::sync::atomic::AtomicU64, submission: u64) {
    use std::sync::atomic::Ordering::{Relaxed, Release};
    let _ = sent.compare_exchange(0, submission.max(1), Release, Relaxed);
}

#[cfg(any(windows, test))]
fn upload_landed(sent: &std::sync::atomic::AtomicU64, ahead_done: bool, finished: u64) -> bool {
    ahead_done || {
        let s = sent.load(std::sync::atomic::Ordering::Acquire);
        s != 0 && s <= finished
    }
}

/// Whether a host copy upload stamped `at` (`HostTexture::uploaded_in`) has run,
/// given the newest submission `finished` whose work has completed.
#[cfg(windows)]
pub(crate) fn upload_stamp_ran(at: u64, finished: u64) -> bool {
    at != u64::MAX && at <= finished
}

#[cfg(windows)]
impl HostTexture {
    pub(crate) fn flags(&self) -> u32 {
        self.flags
    }

    pub(crate) fn filled(&self) -> bool {
        self.filled
    }

    pub(crate) fn upload_ran(&self) -> bool {
        upload_stamp_ran(
            self.uploaded_in.load(std::sync::atomic::Ordering::Acquire),
            crate::host::submissions().1,
        )
    }

    /// Records the host submission number of the first GPU copy into this host copy.
    pub(crate) fn note_sent(&self) {
        note_sent_at(&self.sent, crate::host::submissions().0);
    }

    /// Host submission number of the first recorded GPU upload, or `0` if none yet.
    pub(crate) fn sent_submission(&self) -> u64 {
        self.sent.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Whether the first GPU upload into this host texture has finished executing.
    pub(crate) fn landed(&self) -> bool {
        upload_landed(
            &self.sent,
            crate::texture::ahead::is_done(&self.ahead),
            crate::host::submissions().1,
        )
    }

    /// Card bytes held by this host copy: its own allocation, or the tiles
    /// currently mapped to it if made level by level (`crate::tiles`).
    fn card_bytes(&self) -> u64 {
        match &self.tiled {
            Some(tiled) => tiled.given_bytes(),
            None => self.bytes,
        }
    }

    fn new(texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource, state: u32) -> HostTexture {
        use std::sync::atomic::Ordering::Relaxed;
        let bytes = host_bytes(&texture);
        // SAFETY: a live texture.
        let flags = unsafe { texture.GetDesc() }.Flags.0 as u32;
        HOST_TEXTURES[0].fetch_add(1, Relaxed);
        HOST_TEXTURES[1].fetch_add(bytes, Relaxed);
        HostTexture {
            texture,
            state: std::sync::atomic::AtomicU32::new(state),
            bytes,
            filled: false,
            tiled: None,
            base: 0,
            serial: SERIAL.fetch_add(1, Relaxed) + 1,
            grown: Default::default(),
            holds: Default::default(),
            ahead: crate::texture::ahead::fresh(),
            uploaded_in: std::sync::atomic::AtomicU64::new(u64::MAX),
            sent: std::sync::atomic::AtomicU64::new(0),
            flags,
        }
    }

    /// A texture made without memory of its own (`crate::tiles`): counted
    /// as a host texture of no bytes.
    fn new_tiled(
        texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
        state: u32,
        tiled: crate::tiles::Tiled,
    ) -> HostTexture {
        HOST_TEXTURES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: a live texture.
        let flags = unsafe { texture.GetDesc() }.Flags.0 as u32;
        HostTexture {
            texture,
            state: std::sync::atomic::AtomicU32::new(state),
            bytes: 0,
            filled: false,
            tiled: Some(tiled),
            base: 0,
            serial: SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1,
            grown: Default::default(),
            holds: Default::default(),
            ahead: crate::texture::ahead::fresh(),
            uploaded_in: std::sync::atomic::AtomicU64::new(u64::MAX),
            sent: std::sync::atomic::AtomicU64::new(0),
            flags,
        }
    }
}

#[cfg(windows)]
impl Drop for HostTexture {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        HOST_TEXTURES[0].fetch_sub(1, Relaxed);
        HOST_TEXTURES[1].fetch_sub(self.bytes, Relaxed);
        if self.filled {
            KINDS[0].fetch_sub(1, Relaxed);
            KINDS[1].fetch_sub(self.bytes, Relaxed);
        }
    }
}

/// How many textures placed in title memory have a resource of ours
/// (never released), for the memory line.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn placed_textures() -> u64 {
    PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).len() as u64
}

/// Moves the host texture to `wanted` (a host texture state); the host
/// resource and the state it leaves, if that is a change.
#[cfg(windows)]
pub(crate) fn host_transition(this: This, wanted: u32) -> Option<(*mut c_void, u32)> {
    use windows::core::Interface;
    let host = hosted(this, true)?;
    let before = host
        .state
        .swap(wanted, std::sync::atomic::Ordering::Relaxed);
    (before != wanted).then(|| (host.texture.as_raw(), before))
}

/// The host GPU's copy of a title resource, if it has one: made now if
/// this is the texture's first use ([`Hosted`]). Asking is a use; what must
/// not count as one asks `host_made`.
#[cfg(windows)]
pub(crate) fn host_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let host = hosted(this, true)?;
    // SAFETY: the resource holds the host copy until the title releases it
    // (lists and slots that name the texture hold it past that), or until
    // `let_go_idle` takes it: only from a texture the title fills, that no
    // list and no slot holds and that nothing asked for in seconds (the
    // asking just made is noted under the same lock).
    Some(unsafe { &*std::ptr::from_ref(&host.texture) })
}

/// Whether `this` is a valid title resource created by this runtime.
#[cfg(windows)]
pub(crate) fn is_resource(this: This) -> bool {
    let mut table = [0; size_of::<usize>()];
    crate::host::read_into(this.cast(), &mut table)
        && usize::from_ne_bytes(table) == RESOURCE_FUNCTIONS.0.as_ptr() as usize
}

/// A title texture's host copy, shared, for a list to hold.
#[cfg(windows)]
pub(crate) fn host_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, true)
}

/// A title texture's host copy if it is made; not made here.
#[cfg(windows)]
pub(crate) fn made_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, false)
}

/// A host texture like the title's: same description, in GPU memory,
/// without the console's layout and flags.
#[cfg(windows)]
fn host_texture(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
) -> Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    host_texture_as(desc, state, clear, false)
}

/// Whether a host texture may be placed inside a 64 MiB texture pool block
/// (`crate::pool::texture`). Reserved textures (`crate::tiles`) must never
/// use the pool because `CreatePlacedResource` returns a non-reserved
/// texture that `Tiled::make` rejects, causing double allocation and zero
/// levels-on-demand textures.
#[cfg(any(windows, test))]
fn use_texture_pool(
    reserved: bool,
    filled: bool,
    sample_count: u32,
    has_clear: bool,
    readable_layout: bool,
) -> bool {
    !reserved && filled && sample_count <= 1 && !has_clear && readable_layout
}

/// [`host_texture`]; `reserved`: without memory of its own, to be given
/// tiles level by level (`crate::tiles`).
#[cfg(windows)]
fn host_texture_as(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
    reserved: bool,
) -> Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    use windows::Win32::Graphics::Direct3D12::*;
    const PC_FLAGS: u32 = 0xf; // render target, depth, UAV, no shader access
    if desc.dimension == BUFFER {
        return None;
    }
    let host = crate::host::host()?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags &= PC_FLAGS;
    // PC refuses depth targets that are also unordered-access (the console
    // allows both; the title's shadow maps ask for it).
    // The host copy loses the unordered access: shaders write a colour
    // twin instead ([`Twin`]).
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if d.flags & DEPTH != 0 {
        if d.flags & UNORDERED != 0 {
            DEPTH_UNORDERED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        d.flags &= !UNORDERED;
    }
    d.format = pc_format(d.format);
    const TARGET: u32 = 1;
    if d.flags & (TARGET | UNORDERED) != 0 {
        d.format = target_format(d.format);
    }
    const DENY_SHADER_RESOURCE: u32 = 8;
    if d.flags & DENY_SHADER_RESOURCE == 0
        && let Some(&(_, typeless)) = DEPTH_FORMATS.iter().find(|&&(f, _)| f == d.format)
    {
        d.format = typeless;
    }
    // The host has no sRGB unordered access: such textures are typeless,
    // their unordered access views plain UNORM.
    if d.flags & UNORDERED != 0 && SRGB.iter().any(|&(srgb, _)| srgb == d.format) {
        d.format = family(d.format);
    }
    // The clear value names the format too: format, then color or depth
    // and stencil (5 words).
    let clear_value = (!clear.is_null()).then(|| {
        // SAFETY: the title passes a whole clear value.
        let mut value = unsafe { clear.cast::<[u32; 5]>().read_unaligned() };
        value[0] = pc_format(value[0]);
        if d.flags & (TARGET | UNORDERED) != 0 {
            value[0] = target_format(value[0]);
        }
        value
    });
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    // A texture the title fills, whose every subresource is uploaded before
    // anything reads it: cut from a block (what the piece held before shows
    // in no texel).
    if use_texture_pool(
        reserved,
        fills(desc),
        d.sample_count,
        clear_value.is_some(),
        texture_layout(desc).is_some_and(|t| !t.planes[0].layout.desc.swizzle.xor()),
    )
        // SAFETY: the description has the host layout, as below.
        && let Some(t) = unsafe {
            crate::pool::texture(
                &host.device,
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32),
            )
        }
    {
        crate::host::name(&t, || {
            format!("texture {}x{} f{} flags {:#x} (in a block)", d.width, d.height, d.format, d.flags)
        });
        return Some(t);
    }
    // No block has a place for it and the card has no room for a new one
    // (`crate::pool::gate`) or caller restricted to existing blocks
    // (`crate::pool::existing_only`): not made with memory of its own.
    if crate::pool::waits() || crate::pool::is_existing_only() {
        return None;
    }
    let mut texture: Option<ID3D12Resource> = None;
    let made = if reserved {
        // The card's own layout of 64 KiB tiles, which a reserved texture
        // must have.
        d.layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE.0 as u32;
        // SAFETY: as below; a texture the title fills has no clear value.
        unsafe {
            host.device.CreateReservedResource(
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(
                    crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32,
                ),
                None,
                &mut texture,
            )
        }
    } else {
        // SAFETY: the description has the host layout (checked size, same
        // fields); the out pointer is ours.
        unsafe {
            host.device.CreateCommittedResource(
                &heap,
                crate::host::not_resident(),
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(
                    crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32,
                ),
                // The same layout: format, then color or depth and stencil.
                clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                &mut texture,
            )
        }
    };
    if let Err(e) = &made {
        crate::residency::allocation_error(&e);
        tracing::warn!(error = %e, desc = ?d, reserved, "no host texture");
    }
    if !reserved
        && made.is_ok()
        && let Some(t) = &texture
        && let Err(e) = crate::host::resident_soon(&host.device, t, true)
    {
        tracing::warn!(error = %e, desc = ?d, "a host texture is not resident");
        texture = None;
    }
    if let Some(t) = &texture {
        crate::host::name(t, || {
            format!("texture {}x{} f{} flags {:#x}", d.width, d.height, d.format, d.flags)
        });
    }
    texture
}

/// The host copy of title texture `this` if it is made and was made
/// without memory of its own (`crate::tiles`); it is not made here.
#[cfg(windows)]
pub(crate) fn host_tiled(this: This) -> Option<OnDemand> {
    if this.is_null() || !crate::tiles::wanted() {
        return None;
    }
    hosted(this, false).filter(|host| host.tiled.is_some()).map(OnDemand)
}

/// The first level a view of title texture `this` may show, if its host
/// copy is made level by level and some level is held and has memory
/// (`crate::tiles::Tiled::first_shown`).
#[cfg(windows)]
pub(crate) fn first_shown(this: This) -> Option<u32> {
    host_tiled(this)?.tiled()?.first_shown()
}

/// A host copy made without memory of its own (`crate::tiles`), as a
/// submission-time step of a list holds it.
#[cfg(windows)]
#[derive(Clone)]
pub(crate) struct OnDemand(std::sync::Arc<HostTexture>);

// SAFETY: the host texture is named only in queue calls, which any thread
// may make; what it has been given is behind a lock of its own.
#[cfg(windows)]
unsafe impl Send for OnDemand {}
// SAFETY: as above.
#[cfg(windows)]
unsafe impl Sync for OnDemand {}

#[cfg(windows)]
impl OnDemand {
    pub(crate) fn tiled(&self) -> Option<&crate::tiles::Tiled> {
        self.0.tiled.as_ref()
    }

    /// [`crate::tiles::Tiled::uploaded`]; `memory`: where the texture's
    /// title memory starts (its slots are made again if the first level
    /// they may show changed).
    /// Held levels get tiles only while the card has room ([`room`]).
    /// Returns whether a level is still without its tiles: the caller
    /// records the upload again later.
    pub(crate) fn uploaded(&self, held: u32, memory: u64) -> bool {
        let Some(tiled) = &self.0.tiled else {
            return false;
        };
        let (changed, waiting) = tiled.uploaded(&self.0.texture, held, room(crate::host::host().and_then(|h| h.video_memory())));
        if changed {
            crate::descriptor::host::levels_changed(memory);
        }
        if waiting {
            crate::tiles::STATS[9].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        waiting
    }

    /// [`crate::tiles::Tiled::card_wrote`]; `memory` as above.
    pub(crate) fn card_wrote(&self, levels: u32, memory: u64) {
        if let Some(tiled) = &self.0.tiled
            && tiled.card_wrote(&self.0.texture, levels)
        {
            crate::descriptor::host::levels_changed(memory);
        }
    }
}

/// A texture's console memory and description; `None` for buffers.
pub(crate) fn texture_memory(this: This) -> Option<(*const u8, ResourceDesc)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension != BUFFER).then(|| (r.data().cast_const(), r.desc))
}

/// Whether resource `this` lies in memory the title mapped itself (made at
/// an address): the only resource memory that can be unmapped while the
/// resource lives. A committed resource's memory and a heap's are ours,
/// allocated and zeroed whole when they were made.
pub(crate) fn at_title_address(this: This) -> bool {
    !this.is_null() && matches!(resource(this).backing, Backing::Address(_))
}

/// A buffer's host memory and size; `None` for textures.
pub(crate) fn buffer_bytes(this: This) -> Option<(*mut u8, u64)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension == BUFFER).then(|| (r.data(), r.desc.width))
}

impl Resource {
    fn data(&self) -> *mut u8 {
        match self.backing {
            Backing::Committed(ref memory) => memory.ptr.as_ptr(),
            // SAFETY: placement checked the range lies inside the heap.
            Backing::Placed { heap, offset } => unsafe {
                (*heap.cast::<Heap>())
                    .memory
                    .ptr
                    .as_ptr()
                    .add(offset as usize)
            },
            Backing::Address(at) => at,
        }
    }
}

fn resource<'a>(this: This) -> &'a Resource {
    // SAFETY: called from resource methods only.
    unsafe { &*this.cast::<Resource>() }
}

// The creation methods' own arguments, passed on.
#[allow(clippy::too_many_arguments)]
fn hand_out_resource(
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    #[cfg(not(windows))]
    let _ = (state, clear);
    let resource = Box::new(Resource {
        object: Object::new(&RESOURCE_FUNCTIONS),
        desc,
        heap,
        heap_flags,
        backing,
        #[cfg(windows)]
        host: Hosted {
            made: std::sync::Mutex::new(None),
            twin: (desc.dimension != BUFFER && desc.flags & 6 == 6)
                .then(|| std::sync::Arc::new(TwinSlot::new())),
            state,
            // SAFETY: the title passes a whole clear value (the format,
            // then color or depth and stencil: 5 words) or null.
            clear: (!clear.is_null()).then(|| unsafe { clear.cast::<[u32; 5]>().read_unaligned() }),
            used: std::sync::atomic::AtomicU64::new(0),
            refused: std::sync::atomic::AtomicBool::new(false),
            gone: std::sync::atomic::AtomicBool::new(false),
            placed: std::sync::atomic::AtomicBool::new(false),
            wanted: std::sync::atomic::AtomicU32::new(u32::MAX),
            grown: std::sync::atomic::AtomicBool::new(false),
            slot_evicted: std::sync::atomic::AtomicU64::new(0),
            slot_returned: std::sync::atomic::AtomicU64::new(0),
            mapped_seen: std::sync::atomic::AtomicU64::new(0),
        },
    });
    // The host copy waits for the texture's first use ([`Hosted`]).
    #[cfg(windows)]
    if desc.dimension != BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        textures().insert(at);
        crate::texback::replaced(resource.data() as usize);
        if !fills(&desc) {
            TARGETS_AT
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(resource.data() as u64, at);
        }
        if !lazy() {
            let _ = hosted(at as This, true);
        }
    }
    #[cfg(windows)]
    if desc.dimension == BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        crate::shadow::register_with_flags(at, resource.data() as u64, desc.width, (desc.flags & 0x4) != 0);
    }
    object::hand_out(RESOURCE, resource, iid, &RESOURCE_IIDS, out)
}

#[cfg(windows)]
impl Drop for Resource {
    fn drop(&mut self) {
        // Out of the table of textures first: the sweep looks at the ones
        // in it, under its lock.
        if self.desc.dimension != BUFFER {
            let address = std::ptr::from_ref::<Resource>(self) as usize;
            crate::texback::released(address);
            textures().remove(&address);
            if !fills(&self.desc) {
                let mut targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
                let at = self.data() as u64;
                if targets.get(&at) == Some(&(std::ptr::from_ref::<Resource>(self) as usize)) {
                    targets.remove(&at);
                }
            }
        }
        let made = self
            .host
            .made
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        #[cfg(feature = "diagnostics")]
        if made
            .as_ref()
            .is_some_and(|h| std::sync::Arc::strong_count(h) > 1)
        {
            // Before lists held their textures, this freed a texture that
            // lists not yet run still named (a GPU page fault).
            static OUTLIVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = OUTLIVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!(
                    n,
                    desc = ?self.desc,
                    "a title texture was released while a list not yet reset names its host copy"
                );
            }
        }
        // A running submission may still read the host copy (and a depth
        // texture's colour twin).
        if let Some(host) = made {
            crate::host::retire(host);
        }
        if let Some(slot) = &self.host.twin {
            slot.retire();
        }
        crate::texture::forget(std::ptr::from_ref::<Resource>(self) as usize);
        crate::descriptor::forget(std::ptr::from_ref::<Resource>(self) as usize);
        if self.desc.dimension == BUFFER {
            crate::shadow::unregister(
                std::ptr::from_ref::<Resource>(self) as usize,
                self.data() as u64,
            );
        }
    }
}

pub(crate) extern "system" fn create_committed(
    _: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes both descriptions (null is tolerated).
    let (Some(&heap), Some(&desc)) = (unsafe { (heap.as_ref(), desc.as_ref()) }) else {
        return E_INVALIDARG;
    };
    let Some(info) = footprint(&desc) else {
        tracing::warn!(?desc, "no size for this resource");
        return E_INVALIDARG;
    };
    tracing::debug!(
        dimension = desc.dimension,
        size = info.size,
        heap = heap.kind,
        "committed resource"
    );
    let memory = match Memory::for_resource(info, heap.kind) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    hand_out_resource(
        desc,
        heap,
        heap_flags,
        Backing::Committed(memory),
        state,
        clear,
        iid,
        out,
    )
}

/// Device method 0x3f8, inferred from the title's calls
/// (title+0x193e1b4: its back buffers, heap flag "allow display"): the
/// committed resource creation of the enhanced-barrier interfaces,
/// `(heap, heap flags, desc1, initial layout, clear value, protected
/// session, castable format count, castable formats, iid, out)`. The host
/// copy starts in the common state, as layouts are not tracked.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn create_committed3(
    this: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    _layout: u32,
    clear: *const c_void,
    _protected: This,
    _castable_count: u32,
    _castable: *const u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    const COMMON: u32 = 0;
    create_committed(this, heap, heap_flags, desc, COMMON, clear, iid, out)
}

/// Registered page pools (64 KiB pages the title maps into tiled
/// resources by page index): first address and page count; a handle is an
/// index plus one, a removed pool leaves `None`.
static PAGE_POOLS: std::sync::Mutex<Vec<Option<(u64, u32)>>> = std::sync::Mutex::new(Vec::new());

fn page_pools() -> std::sync::MutexGuard<'static, Vec<Option<(u64, u32)>>> {
    PAGE_POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Device method 0x250: `(address, page count, handle out)`.
pub(crate) extern "system" fn register_page_pool(
    _: This,
    address: u64,
    pages: u32,
    out: *mut usize,
) -> HRESULT {
    if out.is_null() || pages == 0 || !address.is_multiple_of(KIB_64) {
        return E_INVALIDARG;
    }
    tracing::debug!(address = format_args!("{address:#x}"), pages, "page pool");
    let mut pools = page_pools();
    pools.push(Some((address, pages)));
    // SAFETY: checked non-null; the title passes room for a handle.
    unsafe { out.write(pools.len()) };
    S_OK
}

/// Device method 0x258.
pub(crate) extern "system" fn unregister_page_pool(_: This, handle: usize) -> HRESULT {
    match page_pools().get_mut(handle.wrapping_sub(1)) {
        Some(pool @ Some(_)) => {
            *pool = None;
            S_OK
        }
        _ => E_INVALIDARG,
    }
}

/// Device method 0x428, one of the `ID3D12Device9` to `ID3D12Device11`
/// additions. From the title's call: a resource at a virtual
/// address the title mapped itself, `(address, desc1, initial barrier
/// layout, clear value, iid, out)`, as `CreatePlacedResourceX` with
/// enhanced barriers. GPU addresses are CPU addresses, so the resource is
/// a view of that memory. `D3D12_RESOURCE_DESC1` starts like the plain
/// description; its sampler feedback region is not needed.
pub(crate) extern "system" fn create_at_address(
    _: This,
    address: u64,
    desc: *const ResourceDesc,
    layout: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if address == 0 {
        return E_INVALIDARG;
    }
    tracing::debug!(
        address = format_args!("{address:#x}"),
        dimension = desc.dimension,
        width = desc.width,
        layout,
        "resource at an address"
    );
    const COMMON: u32 = 0;
    const DEFAULT: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    hand_out_resource(
        desc,
        DEFAULT,
        0,
        Backing::Address(address as *mut u8),
        COMMON,
        clear,
        iid,
        out,
    )
}

/// Textures the title placed in its own memory and views without a
/// resource object (device 0x230, the title's streamed and
/// interface textures), by address and description: a resource at that
/// address, made the first time a draw reads one.
/// The resource is kept for the run (views and lists name its address);
/// its host texture is let go when nothing names it any more
/// ([`let_go_idle`]) and made again on the next use. Entries are only ever
/// added: `VICTORY_PLACED_SEEN` ([`texture_at`]) lets threads remember them.
#[cfg(windows)]
static PLACED_TEXTURES: std::sync::Mutex<std::collections::BTreeMap<(u64, [u32; 14]), usize>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// The placed textures asked for with filler words set, as asked
/// (address and description): for [`PLACED_TWINS`]. Diagnostics builds
/// only: nothing outside `copystat` (itself diagnostics-only) consumes
/// [`placed_filler_twins`], so a build without that feature carries
/// neither this set nor its own mutex, nor the per-call tracking in
/// [`texture_at`] that would otherwise take it on every placed-texture
/// lookup, hit or not.
#[cfg(all(windows, feature = "diagnostics"))]
static PLACED_RAW: std::sync::Mutex<std::collections::BTreeSet<(u64, [u32; 14])>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Placed textures asked for a second time with other filler words in
/// their description: each was a second resource and host copy before the
/// filler was left out of the key ([`texture_at`]). Diagnostics builds
/// only; see [`PLACED_RAW`].
#[cfg(all(windows, feature = "diagnostics"))]
static PLACED_TWINS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// See [`PLACED_TWINS`].
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn placed_filler_twins() -> u64 {
    PLACED_TWINS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Width, height and format of texture `this` (`None` for a buffer), for
/// `crate::texback`'s kinds.
#[cfg(windows)]
pub(crate) fn texture_kind(this: This) -> Option<(u64, u32, u32)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    const TEXTURE_2D: u32 = 3;
    (r.desc.dimension == TEXTURE_2D && r.desc.sample_count <= 1)
        .then_some((r.desc.width, r.desc.height, r.desc.format))
}

/// Whether `this` is a single-mip, single-slice, single-sample 2D RGBA8/BGRA8
/// render target explicitly created with a linear layout
/// (`D3D12_TEXTURE_LAYOUT_ROW_MAJOR = 1` or console `Swizzle::LINEAR = 0x100`)
/// outside write-combined GPU-only pools. In-game camera/photo and script
/// screenshot capture targets have this shape so CPU code can read pixels back,
/// whereas per-frame GPU-only linear render targets live in write-combined
/// pools or use non-RGBA8 formats.
///
/// Ported from `ReTerryDavis/ReVIctory` `fdc4843` (GPL-3.0).
#[cfg(windows)]
pub(crate) fn is_linear_2d_capture_rt(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let r = resource(this);
    const TEXTURE_2D: u32 = 3;
    const ALLOW_RENDER_TARGET: u32 = 1;
    const R8G8B8A8_UNORM: u32 = 28;
    const R8G8B8A8_UNORM_SRGB: u32 = 29;
    const B8G8R8A8_UNORM: u32 = 87;
    const B8G8R8A8_UNORM_SRGB: u32 = 91;
    if r.desc.dimension != TEXTURE_2D
        || r.desc.sample_count > 1
        || r.desc.mip_levels != 1
        || r.desc.depth_or_array_size != 1
        || r.desc.flags & ALLOW_RENDER_TARGET == 0
        || !matches!(r.desc.layout, 1 | 0x100)
        || !matches!(
            r.desc.format,
            R8G8B8A8_UNORM | R8G8B8A8_UNORM_SRGB | B8G8R8A8_UNORM | B8G8R8A8_UNORM_SRGB
        )
    {
        return false;
    }
    let at = r.data() as usize;
    at != 0 && !crate::shadow::is_write_combined(at as u64, 1)
}

/// Looks up a live 2D, single-sampled, non-stand-in render/depth/UAV target
/// placed at `address` that already has a host GPU texture materialized,
/// returning `(held, host_copy, layout, is_rt)` with an owned reference
/// acquired under `TARGETS_AT` so the resource cannot be dropped concurrently.
/// Used by `CopyMemoryToMemoryX` when the title copies a GPU-rendered texture
/// into a CPU staging buffer (e.g. photo/screenshot readback).
///
/// Ported from `ReTerryDavis/ReVIctory` `fdc4843` (GPL-3.0).
#[cfg(windows)]
pub(crate) fn target_copy_at(
    address: u64,
) -> Option<(Held, std::sync::Arc<HostTexture>, victory_formats::texture::Layout, bool)> {
    if address == 0 {
        return None;
    }
    let held = {
        let targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
        let this = *targets.get(&address)? as This;
        crate::object::add_ref_alive(this).then(|| Held(this))?
    };
    let r = resource(held.get());
    const TEXTURE_2D: u32 = 3;
    if r.desc.dimension != TEXTURE_2D || r.desc.sample_count > 1 {
        return None;
    }
    let copy = r.host.made.lock().unwrap_or_else(|e| e.into_inner()).as_ref()?.clone();
    let own = pc_format(r.desc.format);
    // SAFETY: `copy` holds a live COM reference to the host D3D12 texture.
    if target_format(own) != own && unsafe { copy.texture.GetDesc() }.Format.0 as u32 == target_format(own) {
        return None;
    }
    let t = texture_layout(&r.desc)?;
    let [plane] = &t.planes[..] else {
        return None;
    };
    const ALLOW_RENDER_TARGET: u32 = 1;
    let is_rt = r.desc.flags & ALLOW_RENDER_TARGET != 0;
    Some((held, copy, plane.layout.clone(), is_rt))
}

/// Texture `this`'s console layout (one plane), where it lies in title
/// memory and the bytes that layout takes, for `crate::texback`; `None` for
/// a buffer or a texture with planes.
#[cfg(windows)]
pub(crate) fn title_texture(this: This) -> Option<(victory_formats::texture::Layout, usize, usize)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let t = texture_layout(&r.desc)?;
    let [mut plane]: [_; 1] = t.planes.try_into().ok()?;
    let at = r.data() as usize;
    const R32_FLOAT: u32 = 41;
    if r.desc.format == R32_FLOAT && at.is_multiple_of(65536) {
        use victory_formats::texture::RenderPipeConfig;
        let pipes = match crate::console::current() {
            crate::console::Console::SeriesS => RenderPipeConfig::Pipes8Packers4,
            crate::console::Console::SeriesX => RenderPipeConfig::Pipes32Packers8,
        };
        plane.layout.configure_render_xor(pipes);
    }
    Some((plane.layout, at, t.size as usize))
}

/// The bytes of title memory a texture with the resource description
/// `desc` (as words) takes where the title placed it; `None` for a buffer
/// and for a description without a size.
#[cfg(windows)]
pub(crate) fn placed_bytes(desc: &[u32; 14]) -> Option<u64> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    footprint(&d).map(|f| f.size)
}

/// The resource [`texture_at`] made for a texture placed at `address` with
/// the description `desc`, if it has made one: never made here (for the
/// frame listing, which must not count as a use).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn texture_at_made(address: u64, desc: &[u32; 14]) -> Option<This> {
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    let map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    let found = map.get(&(address, key)).or_else(|| map.get(&(address, *desc)))?;
    Some(*found as This)
}

/// From which level on the title texture's host copy was filled, and from
/// which bytes (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn texture_held(resource: This) -> Option<(u32, crate::texture::Digest)> {
    *made_copy(resource)?.holds.lock().unwrap_or_else(|e| e.into_inner())
}

/// The resource for a texture placed at `address` with the resource
/// description `desc` (as words), made on first use. With
/// `VICTORY_PLACED_SEEN` (on unless `0`, `crate::listcpu::placed_seen`) a
/// thread takes what it was given before for the same place and description
/// without the table: what the table holds for them is kept for the run.
#[cfg(windows)]
pub(crate) fn texture_at(address: u64, desc: &[u32; 14]) -> Option<This> {
    if crate::listcpu::placed_seen() { texture_at_seen(address, desc) } else { texture_at_table(address, desc) }
}

/// [`texture_at`] with `VICTORY_PLACED_SEEN`: remembered by the table's key
/// (no filler words, [`placed_key`]), so that asks that differ only there
/// share one place.
#[cfg(windows)]
fn texture_at_seen(address: u64, desc: &[u32; 14]) -> Option<This> {
    let key = (address, placed_key(desc));
    let hash = crate::listcpu::hash_words(address, &key.1);
    if let Some(r) = PLACED_SEEN.with(|seen| seen.borrow().get(hash, &key)) {
        return Some(r as This);
    }
    let r = texture_at_table(address, desc)?;
    PLACED_SEEN.with(|seen| seen.borrow_mut().put(hash, key, r as usize));
    Some(r)
}

#[cfg(windows)]
thread_local! {
    /// What [`texture_at`] gave this thread lately, by place and description
    /// as asked (`VICTORY_PLACED_SEEN`).
    static PLACED_SEEN: std::cell::RefCell<crate::listcpu::Remembered<(u64, [u32; 14]), usize, 1024>> =
        const { std::cell::RefCell::new(crate::listcpu::Remembered::new()) };
}

/// The description `desc` as [`PLACED_TEXTURES`] keys it: without its
/// filler words, 1 and 13 ([`texture_at_table`] says why), unless
/// `VICTORY_PLACED_FILLER=1`.
#[cfg(windows)]
fn placed_key(desc: &[u32; 14]) -> [u32; 14] {
    static KEPT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let mut key = *desc;
    if !*KEPT.get_or_init(|| std::env::var_os("VICTORY_PLACED_FILLER").is_some_and(|v| v == "1")) {
        key[1] = 0;
        key[13] = 0;
    }
    key
}

/// [`texture_at`] by the table of placed textures ([`PLACED_TEXTURES`]).
#[cfg(windows)]
fn texture_at_table(address: u64, desc: &[u32; 14]) -> Option<This> {
    // Words 1 and 13 of the description are the filler of its layout
    // (after the dimension, and at the end): the title leaves there what
    // its stack held, and two views of one texture that differed only in
    // them each got a resource and a host copy of their own, on a card
    // that fills at world entry. They are not part of what a texture is.
    // `VICTORY_PLACED_FILLER=1`: kept in the key, as before ([`placed_key`]).
    // Only the diagnostics-only filler-twins tracking below reads `raw`;
    // the functional cache key is `key` alone.
    #[cfg(feature = "diagnostics")]
    let raw = *desc;
    let key = placed_key(desc);
    let desc = &key;
    let mut map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    // How many resources the filler alone would have added (a count for
    // the log: `placed_filler_twins`). Diagnostics builds only: without
    // that feature this whole block -- its mutex, its set, and its O(seen
    // so far at this address) scan on every new raw description -- does
    // not exist, not just "does nothing"; see `PLACED_RAW`.
    #[cfg(feature = "diagnostics")]
    if raw != key {
        let mut seen = PLACED_RAW.lock().unwrap_or_else(|e| e.into_inner());
        if seen.insert((address, raw)) {
            let others = seen.range((address, [0; 14])..=(address, [u32::MAX; 14])).filter(|(_, r)| {
                let mut blank = *r;
                blank[1] = 0;
                blank[13] = 0;
                blank == key
            });
            if others.count() > 1 {
                PLACED_TWINS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
    if let Some(&r) = map.get(&(address, *desc)) {
        return Some(r as This);
    }
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let mut out = std::ptr::null();
    let made = create_at_address(
        std::ptr::null(),
        address,
        &d,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    if made != S_OK {
        return None;
    }
    map.insert((address, *desc), out as usize);
    crate::texture::placed_in_host_written(address, desc);
    placed_inside_target(address, out);
    resource(out)
        .host
        .placed
        .store(true, std::sync::atomic::Ordering::Relaxed);
    Some(out)
}

pub(crate) extern "system" fn create_placed(
    _: This,
    heap: This,
    offset: u64,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if heap.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our heaps.
    let h = unsafe { &*heap.cast::<Heap>() };
    let fits = footprint(&desc).is_some_and(|info| {
        offset.is_multiple_of(info.alignment)
            && offset
                .checked_add(info.size)
                .is_some_and(|end| end <= h.desc.size)
    });
    if !fits {
        tracing::warn!(
            ?desc,
            offset,
            heap = h.desc.size,
            "placed resource does not fit"
        );
        return E_INVALIDARG;
    }
    object::add_ref(heap);
    let backing = Backing::Placed { heap, offset };
    hand_out_resource(
        desc,
        h.desc.properties,
        h.desc.flags,
        backing,
        state,
        clear,
        iid,
        out,
    )
}

extern "system" fn resource_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        RESOURCE,
        iid,
        object::is(iid, &RESOURCE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn resource_release(this: This) -> u32 {
    object::release_boxed::<Resource>(this)
}
/// Memory is always mapped (subresources are not told apart yet); a null
/// `out` only asks for residency.
extern "system" fn map(this: This, _sub: u32, _read: *const c_void, out: *mut *mut u8) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(resource(this).data()) };
    }
    S_OK
}
extern "system" fn unmap(_: This, _sub: u32, _written: *const c_void) {}
extern "system" fn resource_desc(this: This, out: *mut ResourceDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(resource(this).desc) };
    }
}
/// Device method `GetCustomHeapProperties`, returning its struct through a
/// hidden first argument: what a standard heap type is as a custom heap.
/// Memory is unified and cache-coherent (as the architecture query says),
/// so every type is in pool L0, default heaps are not CPU-visible and the
/// others are write-back.
pub(crate) extern "system" fn custom_heap_properties(
    out: *mut HeapProperties,
    _: This,
    nodes: u32,
    kind: u32,
) -> *mut HeapProperties {
    const CUSTOM: u32 = 4;
    const NOT_AVAILABLE: u32 = 1;
    const WRITE_BACK: u32 = 3;
    const L0: u32 = 1;
    let nodes = nodes.max(1);
    let cpu_pages = match kind {
        1 => NOT_AVAILABLE,
        2 | 3 => WRITE_BACK,
        _ => 0,
    };
    let properties = HeapProperties {
        kind: CUSTOM,
        cpu_pages,
        pool: if cpu_pages == 0 { 0 } else { L0 },
        creation_nodes: nodes,
        visible_nodes: nodes,
    };
    // SAFETY: the title passes room for the result (null is tolerated).
    if let Some(out) = unsafe { out.as_mut() } {
        *out = properties;
    }
    out
}

extern "system" fn gpu_address(this: This) -> u64 {
    let r = resource(this);
    let at = r.data() as u64;
    // The console's GPU addresses fit in 40 bits; its ray-tracing builder
    // refuses others (diagnostics: which memory breaks that).
    #[cfg(feature = "diagnostics")]
    if at >> 40 != 0 {
        static ONCE: [std::sync::Once; 2] = [std::sync::Once::new(), std::sync::Once::new()];
        let backing = match r.backing {
            Backing::Committed(ref m) => format!("committed, attributes {:?}", m.attributes),
            Backing::Placed { offset, .. } => format!("placed in a heap at {offset:#x}"),
            Backing::Address(_) => "at a title address".into(),
        };
        ONCE[usize::from(r.desc.dimension == BUFFER)].call_once(|| {
            tracing::warn!(address = format_args!("{at:#x}"), backing, desc = ?r.desc, "a GPU address above 40 bits")
        });
    }
    at
}
extern "system" fn heap_properties(
    this: This,
    properties: *mut HeapProperties,
    flags: *mut u32,
) -> HRESULT {
    let r = resource(this);
    // SAFETY: either pointer may be null; otherwise the title passes room.
    unsafe {
        if let Some(p) = properties.as_mut() {
            *p = r.heap;
        }
        if let Some(f) = flags.as_mut() {
            *f = r.heap_flags;
        }
    }
    S_OK
}

/// IUnknown 3, object 4, device child 1, heap 1.
static HEAP_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<HEAP, 24>());
    f[0] = heap_query as *const ();
    f[2] = heap_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = heap_desc as *const (); // 0x40
    Table(f)
};

/// IUnknown 3, object 4, device child 1, resource 10 (7 as on PC, then 3
/// console ones).
static RESOURCE_FUNCTIONS: Table<32> = {
    let mut f = object::d3d12_object(object::missing_table::<RESOURCE, 32>());
    f[0] = resource_query as *const ();
    f[2] = resource_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = map as *const (); // 0x40
    f[9] = unmap as *const (); // 0x48
    f[10] = resource_desc as *const (); // 0x50
    f[11] = gpu_address as *const (); // 0x58
    f[14] = heap_properties as *const (); // 0x70
    Table(f)
};

#[cfg(test)]
pub(crate) fn test_buffer(width: u64) -> This {
    let heap = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };
    let desc = ResourceDesc {
        dimension: BUFFER,
        alignment: 0,
        width,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_count: 1,
        sample_quality: 0,
        layout: 1,
        flags: 0,
    };
    let mut out = std::ptr::null();
    let hr = create_committed(
        std::ptr::null(),
        &heap,
        0,
        &desc,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    assert_eq!(hr, S_OK);
    out
}

#[cfg(all(test, windows))]
pub(crate) fn test_committed_texture(
    width: u64,
    height: u32,
    format: u32,
    flags: u32,
    state: u32,
) -> This {
    let props = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };
    let desc = ResourceDesc {
        dimension: 3,
        alignment: 0,
        width,
        height,
        depth_or_array_size: 1,
        mip_levels: 1,
        format,
        sample_count: 1,
        sample_quality: 0,
        layout: 0,
        flags,
    };
    let mut out = std::ptr::null();
    assert_eq!(
        create_committed(
            std::ptr::null(),
            &props,
            0,
            &desc,
            state,
            std::ptr::null(),
            &RESOURCE_IIDS[0],
            &mut out,
        ),
        S_OK
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    #[cfg(windows)]
    #[test]
    fn a_typed_uav_view_without_shader_stores_is_not_a_writable_target() {
        use windows::Win32::Graphics::Direct3D12::*;
        let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
            Support1: D3D12_FORMAT_SUPPORT1_RENDER_TARGET
                | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW,
            Support2: D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD,
            ..Default::default()
        };
        assert!(!supports_colour_target(&support));
        support.Support2 = D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE;
        assert!(supports_colour_target(&support));
        for view in [
            D3D12_FORMAT_SUPPORT1_RENDER_TARGET,
            D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW,
        ] {
            support.Support1 = view;
            assert!(!supports_colour_target(&support));
        }
    }

    // Slot eviction's tests: memory stack by skornuta (skornuta/victory-memory-stack 57fb136,
    // GPL-3.0).

    /// Between the lines nothing starts; over the high one eviction starts
    /// and takes the excess over the low one, a capped step at a time, until
    /// the card is under the low one.
    #[test]
    fn slot_eviction_starts_high_and_stops_low() {
        let (budget, high, low, cap) = (1000, 85, 75, 50);
        // Idle between the lines: nothing.
        assert_eq!(slot_plan(false, budget, 800, high, low, cap), (false, 0));
        assert_eq!(slot_plan(false, budget, 850, high, low, cap), (false, 0));
        // Over the high line: on, down toward the low one, capped.
        assert_eq!(slot_plan(false, budget, 900, high, low, cap), (true, 50));
        assert_eq!(slot_plan(false, budget, 860, high, low, cap), (true, 50));
        // On, between the lines: it goes on (the line it stops at is the low one).
        assert_eq!(slot_plan(true, budget, 800, high, low, cap), (true, 50));
        assert_eq!(slot_plan(true, budget, 770, high, low, cap), (true, 20));
        // Under the low line: off, and it stays off until the high one again.
        assert_eq!(slot_plan(true, budget, 750, high, low, cap), (false, 0));
        assert_eq!(slot_plan(false, budget, 840, high, low, cap), (false, 0));
    }

    #[test]
    fn the_frame_ring_says_the_frame_at_a_time_back() {
        let ring: std::collections::VecDeque<(u64, u64)> = [(100, 1_000), (114, 2_000), (130, 3_000)].into();
        assert_eq!(frame_at(&ring, 2_500), Some(114));
        assert_eq!(frame_at(&ring, 3_000), Some(130));
        assert_eq!(frame_at(&ring, 999), None, "the ring does not reach back that far");
    }

    /// The oldest copies go first, until their bytes cover the need; the
    /// answer is sorted by address.
    #[test]
    fn the_oldest_copies_covering_the_need_go() {
        let copies = vec![(0x300, 30, 10), (0x100, 10, 10), (0x200, 20, 10), (0x400, 40, 10)];
        assert_eq!(oldest_covering(copies.clone(), 15), vec![0x100, 0x200]);
        assert_eq!(oldest_covering(copies.clone(), 10), vec![0x100]);
        assert_eq!(oldest_covering(copies.clone(), 0), Vec::<usize>::new());
        assert_eq!(oldest_covering(copies, 1000), vec![0x100, 0x200, 0x300, 0x400]);
    }

    #[test]
    fn evict_covering_drains_sparse_blocks_before_dense_lru() {
        let limit = 32;
        // (at, last_used, bytes, block_used):
        // 0x100 is oldest (used=5) in a dense block (block_used=60),
        // while 0x200 (used=50, block_used=8) and 0x300 (used=40, block_used=16) are in sparse blocks.
        let copies = vec![
            (0x100, 5, 10, 60),
            (0x200, 50, 10, 8),
            (0x300, 40, 10, 16),
            (0x400, 20, 10, 48),
        ];
        // Sparsest block (block_used=8) goes first, then next sparse (16), before dense LRU.
        assert_eq!(evict_covering(copies.clone(), 15, limit), vec![0x200, 0x300]);
        // Once sparse blocks are exhausted, dense entries fall back to oldest first (used=5).
        assert_eq!(evict_covering(copies, 25, limit), vec![0x100, 0x200, 0x300]);
    }

    #[test]
    fn reserved_textures_bypass_texture_pool() {
        assert!(!use_texture_pool(true, true, 1, false, true));
        assert!(!use_texture_pool(true, true, 4, true, false));
        assert!(use_texture_pool(false, true, 1, false, true));
        assert!(!use_texture_pool(false, false, 1, false, true));
        assert!(!use_texture_pool(false, true, 4, false, true));
        assert!(!use_texture_pool(false, true, 1, true, true));
        assert!(!use_texture_pool(false, true, 1, false, false));
    }

    #[cfg(windows)]
    #[test]
    fn reserved_host_texture_is_tiled_even_with_texture_pool() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let mut options = windows::Win32::Graphics::Direct3D12::D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        // SAFETY: plain feature query on live device.
        let asked = unsafe {
            host.device.CheckFeatureSupport(
                windows::Win32::Graphics::Direct3D12::D3D12_FEATURE_D3D12_OPTIONS,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
        };
        if asked.is_err() || options.TiledResourcesTier.0 < 2 {
            return;
        }
        assert!(crate::pool::on(), "texture pool should be active by default");
        // 1024x1024 BC7, 10 mips, single slice, 4 KiB blocks.
        let desc = texture(1024, 1024, 98, 10);
        let tex = host_texture_as(&desc, 0, std::ptr::null(), true)
            .expect("reserved host texture should be created");
        let tiled = crate::tiles::Tiled::make(&host.device, &tex, u32::from(desc.mip_levels));
        assert!(
            tiled.is_some(),
            "reserved host texture must support Tiled::make even when pool is enabled"
        );
    }

    /// A slot's table stamp is the frame plus one in 31 bits: "seen since
    /// the cutoff" holds for a frame after it, also across the wrap, and
    /// never for a slot never seen.
    #[test]
    fn a_slot_seen_by_a_table_after_the_cutoff_is_seen_since() {
        use crate::descriptor::host::seen_since;
        let stamp = |frame: u64| (frame as u32).wrapping_add(1) & 0x7fff_ffff;
        assert!(seen_since(stamp(1_000), 900, 1_010));
        assert!(!seen_since(stamp(900), 900, 1_010), "at the cutoff is not after it");
        assert!(!seen_since(stamp(800), 900, 1_010));
        assert!(!seen_since(0, 900, 1_010), "never seen");
        // The read bit set: the same.
        assert!(seen_since(stamp(1_000) | 1 << 31, 900, 1_010));
        // Across the 31-bit wrap.
        let top = (1u64 << 31) - 3;
        assert!(seen_since(stamp(top + 5), top, top + 10));
        assert!(!seen_since(stamp(top - 1), top, top + 10));
    }

    #[test]
    fn a8_unorm_is_not_in_the_r8_typeless_family() {
        // DXGI_FORMAT values: 60 R8_TYPELESS, 61 R8_UNORM, 62 R8_UINT,
        // 63 R8_SNORM, 64 R8_SINT, 65 A8_UNORM. The R8 typeless family is
        // 60..=64; A8_UNORM has no typeless family and cannot be cast to R8,
        // so it must stand alone rather than fold into R8_TYPELESS.
        assert_eq!(family(60), 60);
        for f in 61..=64 {
            assert_eq!(family(f), 60);
        }
        assert_eq!(family(65), 65);
        // Boundaries: 59 belongs to the preceding family, 66 is unmapped.
        assert_eq!(family(59), 53);
        assert_eq!(family(66), 66);
    }

    type Release = extern "system" fn(This) -> u32;
    type Map = extern "system" fn(This, u32, *const c_void, *mut *mut u8) -> HRESULT;
    type Address = extern "system" fn(This) -> u64;

    const PROPERTIES: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };

    fn buffer(width: u64) -> ResourceDesc {
        ResourceDesc {
            dimension: BUFFER,
            alignment: 0,
            width,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 0,
        }
    }

    #[cfg(windows)]
    #[test]
    fn small_unordered_textures_are_made_with_their_views() {
        const MIB: u64 = 1 << 20;
        let with = |d: ResourceDesc, flags: u32| ResourceDesc { flags, ..d };
        let page_table = with(texture(256, 256, 57, 6), 0x4);
        assert!(made_with_view(&page_table, MIB));
        assert!(!made_with_view(&page_table, 0));
        assert!(!made_with_view(&page_table, 170 << 10));
        assert!(made_with_view(&page_table, 175 << 10));
        for flags in [0x1, 0x2, 0x5] {
            assert!(!made_with_view(&with(texture(256, 256, 57, 6), flags), MIB), "flags {flags:#x}");
        }
        assert!(!made_with_view(&texture(256, 256, 57, 6), MIB));
        assert!(!made_with_view(&with(buffer(4096), 0x4), MIB));
        assert!(!made_with_view(&with(texture(2560, 1440, 10, 1), 0x4), MIB));
        assert!(made_with_view(&with(texture(1024, 1024, 71, 1), 0x4), 512 << 10));
        assert!(!made_with_view(&with(texture(1024, 1024, 71, 1), 0x4), (512 << 10) - 1));
    }

    fn texture(width: u64, height: u32, format: u32, mips: u16) -> ResourceDesc {
        ResourceDesc {
            dimension: 3,
            width,
            height,
            format,
            mip_levels: mips,
            layout: 0,
            ..buffer(0)
        }
    }

    fn heap(size: u64) -> This {
        let desc = HeapDesc {
            size,
            properties: PROPERTIES,
            alignment: 0,
            flags: 0,
        };
        let mut heap = std::ptr::null();
        assert_eq!(
            create_heap(std::ptr::null(), &desc, &HEAP_IIDS[0], &mut heap),
            S_OK
        );
        heap
    }

    /// Only a resource made at an address the title mapped can lose its
    /// memory while it lives (`crate::texture::staged` asks only of those).
    #[test]
    fn only_resources_at_a_title_address_may_lose_their_memory() {
        let null = std::ptr::null();
        let committed = test_buffer(256);
        assert!(!at_title_address(committed));
        let heap = heap(KIB_64);
        let mut placed = null;
        assert_eq!(create_placed(null, heap, 0, &texture(64, 64, 28, 1), 0, null.cast(), &RESOURCE_IIDS[0], &mut placed), S_OK);
        assert!(!at_title_address(placed));
        let title = vec![0u8; KIB_64 as usize];
        let mut at = null;
        assert_eq!(
            create_at_address(null, title.as_ptr() as u64, &texture(64, 64, 28, 1), 0, null.cast(), &RESOURCE_IIDS[0], &mut at),
            S_OK
        );
        assert!(at_title_address(at));
        assert!(!at_title_address(null));
        for r in [committed, placed, at, heap] {
            slot::<Release>(r, 0x10)(r);
        }
    }

    #[test]
    fn heaps_are_zeroed_aligned_memory() {
        let heap = heap(1 << 20);
        // SAFETY: a heap we just made.
        let memory = unsafe { &(*heap.cast::<Heap>()).memory };
        assert_eq!(memory.ptr.as_ptr() as u64 % KIB_64, 0);
        let mut back = std::mem::MaybeUninit::<HeapDesc>::uninit();
        slot::<extern "system" fn(This, *mut HeapDesc)>(heap, 0x40)(heap, back.as_mut_ptr());
        // SAFETY: written above.
        assert_eq!(unsafe { back.assume_init() }.size, 1 << 20);
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 0);

        let bad = HeapDesc {
            size: 1 << 20,
            properties: PROPERTIES,
            alignment: 3,
            flags: 0,
        };
        let mut out = std::ptr::null();
        assert_eq!(
            create_heap(std::ptr::null(), &bad, &HEAP_IIDS[0], &mut out),
            E_INVALIDARG
        );
    }

    #[test]
    fn device_setup_heap_properties_and_resources_at_addresses() {
        let device = crate::device::device();
        // GetCustomHeapProperties (0xd0): the struct comes back through the
        // hidden first argument, which is also returned.
        type Custom =
            extern "system" fn(*mut HeapProperties, This, u32, u32) -> *mut HeapProperties;
        let mut p = PROPERTIES;
        let back = slot::<Custom>(device, 0xd0)(&mut p, device, 1, 2);
        assert_eq!(back, &raw mut p);
        assert_eq!(
            (
                p.kind,
                p.cpu_pages,
                p.pool,
                p.creation_nodes,
                p.visible_nodes
            ),
            (4, 3, 1, 1, 1),
            "upload: custom, write-back, L0"
        );
        slot::<Custom>(device, 0xd0)(&mut p, device, 1, 1);
        assert_eq!(p.cpu_pages, 1, "default: not CPU-visible");

        // 0x428: a buffer over memory the title owns, as the title asks.
        type At = extern "system" fn(
            This,
            u64,
            *const ResourceDesc,
            u32,
            *const c_void,
            *const Iid,
            *mut This,
        ) -> HRESULT;
        let memory = vec![0u8; 0x1_0000];
        let address = memory.as_ptr() as u64;
        let mut r = std::ptr::null();
        let create = slot::<At>(device, 0x428);
        let desc = buffer(0x1_0000);
        let null = std::ptr::null();
        assert_eq!(
            create(
                device,
                address,
                &desc,
                u32::MAX,
                null,
                &RESOURCE_IIDS[0],
                &mut r
            ),
            0
        );
        assert_eq!(slot::<Address>(r, 0x58)(r), address);
        assert_eq!(slot::<Release>(r, 0x10)(r), 0);
        // The title's memory is still there after the release.
        assert_eq!(memory[0xffff], 0);
        assert_ne!(
            create(device, 0, &desc, u32::MAX, null, &RESOURCE_IIDS[0], &mut r),
            0
        );
    }

    #[test]
    fn sizes_cover_every_mip() {
        let size = |d: &ResourceDesc| footprint(d).map(|i| i.size);
        assert_eq!(size(&buffer(256)), Some(KIB_64));
        // Textures take their console layout and its alignment (4 KiB
        // standard swizzle when the description leaves it to the library):
        // 512x512 BC7 with 10 mips is 0x56000 bytes, 4 KiB aligned, as on
        // the console.
        let layout = |d: &ResourceDesc| texture_layout(d).unwrap().size;
        let rgba = texture(256, 256, 28, 0);
        assert_eq!(size(&rgba), Some(layout(&rgba).next_multiple_of(4096)));
        let bc7 = footprint(&texture(512, 512, 98, 10));
        let console = AllocationInfo {
            size: 0x56000,
            alignment: 0x1000,
        };
        assert_eq!(bc7, Some(console));
        assert!(layout(&rgba) >= 4 * (256 * 256 * 4) / 3, "every mip");
        // BC1 is 8 bytes per 4x4 block: 1024x1024, one mip = 512 KiB.
        assert_eq!(size(&texture(1024, 1024, 71, 1)), Some(512 << 10));
        assert_eq!(size(&texture(16, 16, 66, 1)), None, "1-bit format");
        // Linear layout (1) and an explicit mode (64 KiB display, 0x10a).
        let linear = ResourceDesc {
            layout: 1,
            ..texture(100, 60, 28, 1)
        };
        assert_eq!(
            texture_layout(&linear).unwrap().planes[0]
                .layout
                .desc
                .swizzle
                .0,
            0
        );
        let display = ResourceDesc {
            layout: 0x10a,
            ..texture(100, 60, 28, 1)
        };
        assert_eq!(
            texture_layout(&display).unwrap().planes[0]
                .layout
                .desc
                .swizzle
                .0,
            10
        );

        let mut info = AllocationInfo {
            size: 0,
            alignment: 0,
        };
        let descs = [buffer(100), texture(256, 256, 28, 0)];
        allocation_info(&mut info, std::ptr::null(), 0, 2, descs.as_ptr());
        assert_eq!(
            info,
            AllocationInfo {
                size: KIB_64 + size(&descs[1]).unwrap(),
                alignment: KIB_64
            }
        );
        allocation_info(&mut info, std::ptr::null(), 0, 1, &texture(1, 1, 999, 1));
        assert_eq!(info.size, u64::MAX);
    }

    #[test]
    fn upload_footprints_follow_the_pc_rules() {
        let null = std::ptr::null();
        let mut layouts = [NO_FOOTPRINT; 2];
        let (mut rows, mut sizes, mut total) = ([0; 2], [0; 2], 0);
        let mut footprints = |desc: &ResourceDesc, first, count| {
            let (l, r, s) = (layouts.as_mut_ptr(), rows.as_mut_ptr(), sizes.as_mut_ptr());
            copyable_footprints(null, desc, first, count, 0, l, r, s, &mut total);
            (layouts, rows, sizes, total)
        };
        // 100x60 RGBA8, 2 mips: 400-byte rows pitched to 512.
        let (l, r, s, t) = footprints(&texture(100, 60, 28, 2), 0, 2);
        assert_eq!((l[0].row_pitch, r[0], s[0]), (512, 60, 400));
        // Mip 1 (50x30, 200-byte rows) starts after 59 pitched rows and one
        // packed row, rounded up to 512.
        assert_eq!(l[1].offset, (512 * 59 + 400u64).next_multiple_of(512));
        assert_eq!((l[1].width, l[1].height, r[1]), (50, 30, 30));
        assert_eq!(t, l[1].offset + 256 * 29 + 200);
        // BC1: rows of 4x4 blocks, 8 bytes each.
        let (_, r, s, _) = footprints(&texture(64, 64, 71, 1), 0, 1);
        assert_eq!((r[0], s[0]), (16, 128));
        let (_, _, _, t) = footprints(&texture(64, 64, 71, 1), 1, 1);
        assert_eq!(t, u64::MAX, "no second subresource");
    }

    #[test]
    fn depth_stencil_footprints_follow_the_pc_plane_order() {
        // Native D3D12 reports the same layout for both depth/stencil families
        // and their view formats. Mips vary fastest, then array slices, then planes.
        let expected = [
            (512, 39, 16, 8),
            (4_608, 39, 8, 4),
            (6_656, 39, 16, 8),
            (10_752, 39, 8, 4),
            (12_800, 60, 16, 8),
            (16_896, 60, 8, 4),
            (18_944, 60, 16, 8),
            (23_040, 60, 8, 4),
        ];
        for format in (19..=22).chain(44..=47) {
            let desc = ResourceDesc {
                depth_or_array_size: 2,
                ..texture(16, 8, format, 2)
            };
            let mut layouts = [NO_FOOTPRINT; 8];
            let (mut rows, mut sizes, mut total) = ([0; 8], [0; 8], 0);
            copyable_footprints(
                std::ptr::null(),
                &desc,
                0,
                8,
                512,
                layouts.as_mut_ptr(),
                rows.as_mut_ptr(),
                sizes.as_mut_ptr(),
                &mut total,
            );

            assert_eq!(
                layouts.map(|l| (l.offset, l.format, l.width, l.height)),
                expected,
                "format {format}"
            );
            assert!(
                layouts.iter().all(|l| l.depth == 1 && l.row_pitch == 512),
                "format {format}"
            );
            assert_eq!(rows, [8, 4, 8, 4, 8, 4, 8, 4], "format {format}");
            assert_eq!(sizes, [64, 32, 64, 32, 16, 8, 16, 8], "format {format}");
            assert_eq!(total, 24_072, "format {format}");
            assert!(subresource(&desc, 8).is_none(), "format {format}");
        }
    }

    /// A 4x4 texture filled from a title buffer through our list and queue,
    /// then read back from the host GPU.
    #[cfg(windows)]
    #[test]
    fn buffer_data_reaches_the_host_texture() {
        use windows::Win32::Graphics::Direct3D12::*;
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        let iid = &RESOURCE_IIDS[0];
        const COPY_DEST: u32 = 0x400;
        let (mut image, mut source) = (null, null);
        let rgba = texture(4, 4, 28, 1);
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &rgba,
                COPY_DEST,
                null.cast(),
                iid,
                &mut image
            ),
            S_OK
        );
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &buffer(1024),
                0,
                null.cast(),
                iid,
                &mut source
            ),
            S_OK
        );
        let (data, _) = buffer_bytes(source).unwrap();
        // SAFETY: the buffer holds 1024 bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut(data, 1024) };
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }

        let queue_iid = guid(
            0x0ec870a6,
            0x5d7e,
            0x4c22,
            [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
        );
        let allocator_iid = guid(
            0x6102dee4,
            0xaf59,
            0x4b09,
            [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
        );
        let list_iid = guid(
            0x5b160d0f,
            0xac1b,
            0x4185,
            [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
        );
        let (mut queue, mut allocator, mut list) = (null, null, null);
        let queue_desc = [0u32; 4];
        assert_eq!(
            crate::queue::create(null, queue_desc.as_ptr().cast(), &queue_iid, &mut queue),
            S_OK
        );
        assert_eq!(
            crate::list::create_allocator(null, 0, &allocator_iid, &mut allocator),
            S_OK
        );
        assert_eq!(
            crate::list::create_list(null, 0, 0, allocator, null, &list_iid, &mut list),
            S_OK
        );

        #[repr(C)]
        struct Location {
            resource: This,
            kind: u32,
            footprint: PlacedFootprint,
        }
        let rows = PlacedFootprint {
            offset: 0,
            format: 28,
            width: 4,
            height: 4,
            depth: 1,
            row_pitch: 256,
        };
        let to = Location {
            resource: image,
            kind: 0,
            footprint: PlacedFootprint { offset: 0, ..rows },
        };
        let from = Location {
            resource: source,
            kind: 1,
            footprint: rows,
        };
        type Copy =
            extern "system" fn(This, *const Location, u32, u32, u32, *const Location, *const u8);
        slot::<Copy>(list, 0x80)(list, &to, 0, 0, 0, &from, null.cast());
        slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list);
        slot::<extern "system" fn(This, u32, *const This)>(queue, 0x50)(queue, 1, &list);

        // Read the host texture back into a readback buffer.
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();
        let host_image = host_resource(image).unwrap();
        let back = host.new_list().unwrap();
        let (_, before) = host_transition(image, 0x800).unwrap();
        // The upload list holds the texture until it is reset.
        assert!(std::sync::Arc::strong_count(&host_copy(image).unwrap()) > 2);
        use windows::core::Interface;
        let out_to = Location {
            resource: readback.as_raw().cast_const().cast(),
            kind: 1,
            footprint: rows,
        };
        let out_from = Location {
            resource: host_image.as_raw().cast_const().cast(),
            kind: 0,
            footprint: to.footprint,
        };
        // SAFETY: an open list, live resources, locations in the host layout.
        unsafe {
            back.list.ResourceBarrier(&[crate::host::transition(
                host_image,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            back.list.CopyTextureRegion(
                (&raw const out_to).cast(),
                0,
                0,
                0,
                (&raw const out_from).cast(),
                None,
            );
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copy finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for row in 0..4 {
            let at = row * 256;
            assert_eq!(read[at..at + 16], bytes[at..at + 16], "row {row}");
        }
    }

    /// A 16-bit depth texture the title also asks unordered access for gets
    /// a colour twin, and the host copies one into the other, both ways: a
    /// pattern put into the twin is copied to the depth texture, the twin
    /// is overwritten with zeros, and the pattern comes back from the depth
    /// texture. A copy the host does not allow ends the test (with the
    /// debug layer's message under `VICTORY_D3D12_DEBUG=1` in a diagnostics
    /// build).
    #[cfg(windows)]
    #[test]
    fn a_depth_texture_and_its_twin_copy_into_each_other() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 55, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(twin) = twin_resource(depth) else {
            return; // twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), twin.GetDesc()) };
        // Both R16 typeless: one a depth texture, one with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (53, 2));
        assert_eq!((t.Format.0, t.Flags.0), (53, 4));

        // Four rows of four 16-bit texels, 256 bytes apart as copies place
        // them: the pattern, then as many zeros.
        let mut pattern = vec![0u8; 1024];
        for row in 0..4 {
            for b in 0..8 {
                pattern[row * 256 + b] = (1 + row * 8 + b) as u8;
            }
        }
        let (upload, data) = host.upload_buffer(2048).unwrap();
        // SAFETY: the buffer's mapping, 2048 bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024);
            std::ptr::write_bytes(data.add(1024), 0, 1024);
        }
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();

        // A texture's one subresource; the four rows of a buffer at `offset`.
        let whole = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let rows = |buffer: &ID3D12Resource, offset: u64| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: offset,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT(53),
                        Width: 4,
                        Height: 4,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        };
        let (written, tested, source, dest) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let moved = crate::host::transition;
        let list = host.new_list().unwrap();
        // SAFETY: an open list and live resources; the two textures are one
        // size in one format family.
        unsafe {
            let l = &list.list;
            // The pattern into the twin, the twin into the depth texture.
            l.ResourceBarrier(&[moved(twin, written, dest), moved(host_depth, tested, dest)]);
            l.CopyTextureRegion(&whole(twin), 0, 0, 0, &rows(&upload, 0), None);
            l.ResourceBarrier(&[moved(twin, dest, source)]);
            l.CopyResource(host_depth, twin);
            // Zeros over the twin, then the depth texture back into it.
            l.ResourceBarrier(&[moved(twin, source, dest)]);
            l.CopyTextureRegion(&whole(twin), 0, 0, 0, &rows(&upload, 1024), None);
            l.ResourceBarrier(&[moved(host_depth, dest, source)]);
            l.CopyResource(twin, host_depth);
            // The twin read back; both textures to the states they had.
            l.ResourceBarrier(&[moved(twin, dest, source)]);
            l.CopyTextureRegion(&rows(&readback, 0), 0, 0, 0, &whole(twin), None);
            l.ResourceBarrier(&[
                moved(twin, source, written),
                moved(host_depth, source, tested),
            ]);
        }
        list.close();
        host.execute(&[&list]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copies finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for row in 0..4 {
            let at = row * 256;
            assert_eq!(read[at..at + 8], pattern[at..at + 8], "row {row}");
        }
    }

    /// A depth texture with a stencil plane that the title also asks
    /// unordered access for gets a twin of the stencil plane, and what
    /// shaders write there is in the stencil plane once the list is closed:
    /// a pattern put into the twin is read back from the plane.
    #[cfg(windows)]
    #[test]
    fn a_stencil_planes_twin_reaches_the_plane() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 45, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(twin) = twin_resource(depth) else {
            return; // twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), twin.GetDesc()) };
        // R24G8 typeless with depth, R8 typeless with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (44, 2));
        assert_eq!((t.Format.0, t.Flags.0), (60, 4));

        // Four rows of four texels, 256 bytes apart as copies place them.
        let mut pattern = vec![0u8; 1024];
        for row in 0..4 {
            for b in 0..4 {
                pattern[row * 256 + b] = (1 + row * 4 + b) as u8;
            }
        }
        let (upload, data) = host.upload_buffer(1024).unwrap();
        // SAFETY: the buffer's mapping, 1024 bytes.
        unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024) };
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            // Room for the rows as the host places them (512 bytes apart
            // for the stencil plane on NVIDIA, not 256).
            Width: 4096,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();
        // How the host lays the stencil plane (subresource 1) out in a buffer.
        let mut plane = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        // SAFETY: a plain query writing one footprint.
        unsafe {
            host.device
                .GetCopyableFootprints(&d, 1, 1, 0, Some(&mut plane), None, None, None);
        }
        let pattern_rows = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT(60),
                Width: 4,
                Height: 4,
                Depth: 1,
                RowPitch: 256,
            },
        };

        // A subresource of a texture; rows of a buffer.
        let whole = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: index,
            },
        };
        let rows = |buffer: &ID3D12Resource, placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| {
            D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: placed,
                },
            }
        };
        let (written, source, dest) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let moved = crate::host::transition;

        // The pattern into the twin, where a shader would write it.
        let fill = host.new_list().unwrap();
        // SAFETY: an open list and live resources.
        unsafe {
            let l = &fill.list;
            l.ResourceBarrier(&[moved(twin, written, dest)]);
            l.CopyTextureRegion(&whole(twin, 0), 0, 0, 0, &rows(&upload, pattern_rows), None);
            l.ResourceBarrier(&[moved(twin, dest, written)]);
        }
        fill.close();
        host.execute(&[&fill]);

        // A list in which a shader writes the twin: closing it copies the
        // twin into the stencil plane.
        let list = host.new_list().unwrap();
        assert!(list.twin_use(depth, true, true));
        list.twins_written();
        list.close();
        host.execute(&[&list]);

        // The stencil plane read back from the state the list left it in.
        let state = host_copy(depth).unwrap().state.load(Relaxed);
        let state = D3D12_RESOURCE_STATES(state as i32);
        let back = host.new_list().unwrap();
        // SAFETY: an open list and live resources; a whole subresource.
        unsafe {
            let l = &back.list;
            l.ResourceBarrier(&[moved(host_depth, state, source)]);
            let (to, from) = (rows(&readback, plane), whole(host_depth, 1));
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            l.ResourceBarrier(&[moved(host_depth, source, state)]);
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copies finished (execute waits); the buffer is 4096 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 4096,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 4096)
        };
        let pitch = plane.Footprint.RowPitch as usize;
        for row in 0..4 {
            let (at, from) = (row * pitch, row * 256);
            assert_eq!(read[at..at + 4], pattern[from..from + 4], "row {row}");
        }
    }

    /// The depth plane of a depth-stencil texture is drawn from the plane's
    /// twin when the list that wrote the twin closes: class numbers are put
    /// into the twin of a texture in the console's 16-bit depth-stencil
    /// format, and draws with the depth test "equal" at the depth the
    /// title's lighting computes for a class (the number times the float
    /// nearest 1/65535) then cover the texels of that class and no other.
    #[cfg(windows)]
    #[test]
    fn a_depth_planes_twin_is_drawn_into_the_plane() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        use windows::core::s;
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 118, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(plane) = twin_plane_resource(depth) else {
            return; // these twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), plane.GetDesc()) };
        // R24G8 typeless with depth, R16 typeless with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (44, 2));
        assert_eq!((t.Format.0, t.Flags.0), (53, 4));

        // Four rows of four class numbers (16 bits each), 256 bytes apart
        // as copies place them. 128 and 129 are the classes whose 24-bit
        // depth lies nearest a half step.
        const CLASSES: [u16; 16] = [
            8, 65, 128, 129, 65, 8, 129, 128, 0, 255, 65, 64, 129, 130, 8, 65,
        ];
        let mut pattern = vec![0u8; 1024];
        for (i, class) in CLASSES.into_iter().enumerate() {
            let at = i / 4 * 256 + i % 4 * 2;
            pattern[at..at + 2].copy_from_slice(&class.to_le_bytes());
        }
        let (upload, data) = host.upload_buffer(1024).unwrap();
        // SAFETY: the buffer's mapping, 1024 bytes.
        unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024) };
        let buffer = |kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES| {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: kind,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 1024,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a buffer.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        state,
                        None,
                        &mut made,
                    )
                    .unwrap();
            }
            made.unwrap()
        };
        let readback = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        // The colour target the draws cover: 4x4, 8 bits a texel.
        let target = {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 4,
                Height: 4,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT(61),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a texture.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        None,
                        &mut made,
                    )
                    .unwrap();
            }
            made.unwrap()
        };
        let rows_of = |format: i32| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT(format),
                Width: 4,
                Height: 4,
                Depth: 1,
                RowPitch: 256,
            },
        };
        // A texture's one subresource; rows of a buffer.
        let whole = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let rows = |buffer: &ID3D12Resource, placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| {
            D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: placed,
                },
            }
        };
        let (written, source, dest, tested, drawn) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        );
        let moved = crate::host::transition;

        // The class numbers into the twin, where a shader would write them.
        let fill = host.new_list().unwrap();
        // SAFETY: an open list and live resources.
        unsafe {
            let l = &fill.list;
            l.ResourceBarrier(&[moved(plane, written, dest)]);
            l.CopyTextureRegion(&whole(plane), 0, 0, 0, &rows(&upload, rows_of(53)), None);
            l.ResourceBarrier(&[moved(plane, dest, written)]);
        }
        fill.close();
        host.execute(&[&fill]);

        // A list in which a shader writes the twins: closing it draws the
        // depth plane's twin into the plane.
        let list = host.new_list().unwrap();
        assert!(list.twin_use(depth, true, true));
        list.twins_written();
        list.close();
        host.execute(&[&list]);

        // The draws: a triangle over the target at the depth of a class,
        // as the title's lighting places its rectangles.
        const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants = 1, b0)"
cbuffer Drawn : register(b0) { uint number; };
[RootSignature(RS)]
float4 corner(uint i : SV_VertexID) : SV_Position {
    float z = float(number) * asfloat(0x37800080);
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, z, 1.0);
}
float4 lit() : SV_Target { return 1.0; }
"#;
        let vs = crate::host::compile(SOURCE, s!("corner"), s!("vs_5_1")).unwrap();
        let ps = crate::host::compile(SOURCE, s!("lit"), s!("ps_5_1")).unwrap();
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0].RenderTargetWriteMask = 0xf;
        let mut formats = [DXGI_FORMAT(0); 8];
        formats[0] = DXGI_FORMAT(61);
        // SAFETY: plain creation; the description points at live data.
        let (signature, pipeline) = unsafe {
            let signature: ID3D12RootSignature =
                host.device.CreateRootSignature(0, &vs[..]).unwrap();
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&signature),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                BlendState: blend,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // As the title's lighting: test "equal", nothing written.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
                    DepthFunc: D3D12_COMPARISON_FUNC_EQUAL,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: formats,
                DSVFormat: DXGI_FORMAT(45),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState =
                host.device.CreateGraphicsPipelineState(&desc).unwrap();
            (signature, pipeline)
        };
        let state = host_copy(depth).unwrap().state.load(Relaxed);
        let state = D3D12_RESOURCE_STATES(state as i32);
        let colour = host.rtv(Some(&target), None);
        let depth_view = host.dsv(
            host_depth,
            Some(&D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: DXGI_FORMAT(45),
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                ..Default::default()
            }),
        );
        let back = host.new_list().unwrap();
        // SAFETY: an open list and live resources and views.
        unsafe {
            let l = &back.list;
            if state != tested {
                l.ResourceBarrier(&[moved(host_depth, state, tested)]);
            }
            l.ClearRenderTargetView(colour, &[0.0; 4], None);
            l.SetGraphicsRootSignature(&signature);
            l.SetPipelineState(&pipeline);
            l.OMSetRenderTargets(1, Some(&colour), false, Some(&depth_view));
            l.RSSetViewports(&[D3D12_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: 4.0,
                Height: 4.0,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            }]);
            l.RSSetScissorRects(&[RECT {
                left: 0,
                top: 0,
                right: 4,
                bottom: 4,
            }]);
            l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(4));
            // Classes 65 and 129 are drawn; the others are not.
            for class in [65u32, 129] {
                l.SetGraphicsRoot32BitConstant(0, class, 0);
                l.DrawInstanced(3, 1, 0, 0);
            }
            l.ResourceBarrier(&[moved(&target, drawn, source)]);
            let (to, from) = (rows(&readback, rows_of(61)), whole(&target));
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copy finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for (i, class) in CLASSES.into_iter().enumerate() {
            let covered = read[i / 4 * 256 + i % 4] != 0;
            let drawn = matches!(class, 65 | 129);
            assert_eq!(covered, drawn, "texel {i}, class {class}");
        }
    }

    #[test]
    fn committed_and_placed_resources_map_at_their_gpu_address() {
        let null = std::ptr::null();
        let mut committed = null;
        let hr = create_committed(
            null,
            &PROPERTIES,
            0,
            &buffer(256),
            0,
            null.cast(),
            &RESOURCE_IIDS[0],
            &mut committed,
        );
        assert_eq!(hr, S_OK);
        let mut data = std::ptr::null_mut();
        assert_eq!(
            slot::<Map>(committed, 0x40)(committed, 0, null.cast(), &mut data),
            S_OK
        );
        assert_eq!(slot::<Address>(committed, 0x58)(committed), data as u64);
        // SAFETY: the buffer is at least 256 zeroed bytes.
        assert_eq!(unsafe { *data.add(255) }, 0);
        assert_eq!(slot::<Release>(committed, 0x10)(committed), 0);

        let heap = heap(4 * KIB_64);
        let place = |offset, desc: &ResourceDesc, out: &mut This| {
            create_placed(
                null,
                heap,
                offset,
                desc,
                0,
                null.cast(),
                &RESOURCE_IIDS[0],
                out,
            )
        };
        let mut placed = null;
        assert_eq!(place(KIB_64, &buffer(KIB_64), &mut placed), S_OK);
        // SAFETY: a heap we made.
        let base = unsafe { (*heap.cast::<Heap>()).memory.ptr.as_ptr() } as u64;
        assert_eq!(slot::<Address>(placed, 0x58)(placed), base + KIB_64);
        let mut other = null;
        assert_eq!(
            place(4 * KIB_64, &buffer(1), &mut other),
            E_INVALIDARG,
            "past the end"
        );
        assert_eq!(
            place(100, &buffer(1), &mut other),
            E_INVALIDARG,
            "misaligned"
        );
        // The resource keeps the heap alive.
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 1);
        assert_eq!(slot::<Release>(placed, 0x10)(placed), 0);
    }

    #[test]
    fn texture_floor_scales_with_vram_budget() {
        const GIB: u64 = 1 << 30;
        assert_eq!(texture_floor_bytes(None), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(4 * GIB)), GIB);
        assert_eq!(texture_floor_bytes(Some(6 * GIB)), 6 * GIB / 4);
        assert_eq!(texture_floor_bytes(Some(8 * GIB)), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(12 * GIB)), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(24 * GIB)), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(32 * GIB)), 2 * GIB);
    }

    #[test]
    fn texture_floor_never_bypasses_real_vram_limits() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let budget = 6750 * MIB;
        let floor = texture_floor_bytes(Some(budget));
        let line = room_line(budget);
        let kept = 2048 * MIB;

        // Early boot with plenty of card headroom allows blocks despite large `kept`.
        assert!(floor_allows_room(500 * MIB, floor, Some([budget, 2000 * MIB, 0, 0])));
        assert!(block_room_fits(500 * MIB, floor, 2000 * MIB, kept, line));

        // Once card usage + one block crosses `room_line`, `block_room_fits` stops growing blocks.
        assert!(!block_room_fits(500 * MIB, floor, line - POOL_BLOCK + 1, kept, line));

        // Once card usage enters the 256 MiB margin below budget, the floor no longer grants room.
        assert!(!floor_allows_room(500 * MIB, floor, Some([budget, budget - REAL_MARGIN, 0, 0])));
        assert!(!floor_allows_room(500 * MIB, floor, Some([budget, budget + 100 * MIB, 0, 0])));
        assert!(!floor_allows_room(floor, floor, Some([budget, GIB, 0, 0])));
    }

    /// The texture queue's line: the budget less 768 MiB or 5 %, never under
    /// 90 % of it.
    #[test]
    fn room_line_follows_the_budget() {
        const MIB: u64 = 1 << 20;
        // 10,600 MB: 768 MiB free (92.8 %), not 1,060 MB.
        assert_eq!(line_for(10_600 * MIB), 9_832 * MIB);
        // 24 GB: 5 % free.
        assert_eq!(line_for(24_000 * MIB), 22_800 * MIB);
        // 6 GB: 90 % (768 MiB would be more than a tenth).
        assert_eq!(line_for(6_000 * MIB), 6_000 * MIB / 100 * 90);
        assert_eq!(line_for(0), 0);
    }

    /// The room kept for render targets goes once the world's targets are
    /// made and have stopped growing, and comes back when they grow again.
    #[test]
    fn room_for_targets_is_given_up_once_they_settle() {
        const MIB: u64 = 1 << 20;
        let most = 3072 * MIB;
        // Before the world: kept, however long.
        assert_eq!(targets_kept(most, 652 * MIB, 60_000, 20_000), 2420 * MIB);
        // The world's first frames: still growing.
        assert_eq!(targets_kept(most, 2083 * MIB, 5_000, 20_000), 989 * MIB);
        // Settled: nothing kept.
        assert_eq!(targets_kept(most, 2432 * MIB, 20_000, 20_000), 0);
        // `VICTORY_CARD_ROOM_FOR_TARGETS_SETTLE_MS=0`: kept as before.
        assert_eq!(targets_kept(most, 2432 * MIB, 600_000, 0), 640 * MIB);

        // Growth of 64 MiB restarts the clock; less does not.
        assert_eq!(targets_seen(2000 * MIB, 1_000, 2050 * MIB, 9_000), (2000 * MIB, 1_000));
        assert_eq!(targets_seen(2000 * MIB, 1_000, 2064 * MIB, 9_000), (2064 * MIB, 9_000));
        // A fall lowers the record without restarting it, so growing back
        // counts as growth.
        let (last, since) = targets_seen(2400 * MIB, 1_000, 1000 * MIB, 9_000);
        assert_eq!((last, since), (1000 * MIB, 1_000));
        assert_eq!(targets_seen(last, since, 2400 * MIB, 30_000), (2400 * MIB, 30_000));
    }

    /// A placed texture viewed from a later level has a host copy of that
    /// and the smaller levels; a view from an earlier one gets another.
    #[cfg(windows)]
    #[test]
    fn a_placed_texture_is_kept_from_the_level_viewed() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        if crate::host::host().is_none() || !held_only() {
            return;
        }
        // 256x256 BC7, nine levels, 4 KiB blocks.
        let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = placed_bytes(&desc).unwrap();
        let part = placed_bytes_from(&desc, 2).unwrap();
        assert!(part * 8 < whole, "{part} of {whole}");
        assert_eq!(placed_bytes_from(&desc, 0), Some(whole));
        // SAFETY: memory of our own that stays.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        let texture = texture_at(at as u64, &desc).unwrap();
        want_level(texture, 2);
        let copy = host_copy(texture).unwrap();
        // SAFETY: a live texture.
        let d = unsafe { copy.texture.GetDesc() };
        assert_eq!((copy.base, d.Width, d.Height, d.MipLevels), (2, 64, 64, 7));
        want_level(texture, 5);
        assert_eq!(host_copy(texture).unwrap().serial, copy.serial);
        want_level(texture, 0);
        let more = host_copy(texture).unwrap();
        // SAFETY: as above.
        let d = unsafe { more.texture.GetDesc() };
        assert_eq!((more.base, d.Width, d.MipLevels), (0, 256, 9));
        assert!(more.serial != copy.serial && more.grown.load(std::sync::atomic::Ordering::Relaxed));
    }

    /// `VICTORY_PLACED_SEEN`: what a thread remembers of the placed textures
    /// is what the table gives, for the same place and description asked
    /// again, with other filler words, at other places, from another thread,
    /// and after many others crowded its table.
    #[cfg(windows)]
    #[test]
    fn a_remembered_placed_texture_is_the_tables() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        if crate::host::host().is_none() {
            return;
        }
        // 64x64 RGBA8, one level (2D), and a buffer (never a texture).
        let texture = [3u32, 0, 0, 0, 64, 0, 64, 0x1_0001, 28, 1, 0, 0, 0, 0];
        let buffer = [BUFFER, 0, 0, 0, 0x1000, 0, 1, 0x10001, 0, 1, 0, 0, 0, 0];
        let bytes = placed_bytes(&texture).unwrap();
        const PLACES: usize = 40;
        // SAFETY: memory of our own that stays.
        let at = unsafe { VirtualAlloc(std::ptr::null(), bytes as usize * PLACES, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        assert_ne!(at, 0);
        let asks: Vec<(u64, [u32; 14])> = (0..PLACES as u64)
            .flat_map(|n| {
                let mut filler = texture;
                (filler[1], filler[13]) = (0x55 + n as u32, 0xaa);
                [(at + n * bytes, texture), (at + n * bytes, filler), (at + n * bytes, buffer)]
            })
            .collect();
        let table: Vec<Option<usize>> = asks.iter().map(|(a, d)| texture_at_table(*a, d).map(|r| r as usize)).collect();
        for round in 0..3 {
            for ((a, d), want) in asks.iter().zip(&table) {
                assert_eq!(texture_at_seen(*a, d).map(|r| r as usize), *want, "round {round} at {a:#x}");
            }
        }
        // Crowded out: with every place of the thread's table taken by
        // others (answers of places never asked), the same answers.
        PLACED_SEEN.with(|seen| {
            let mut seen = seen.borrow_mut();
            for n in 0..4 * 1024u64 {
                let key = (0x7_0000_0000 + n * 0x1000, texture);
                seen.put(crate::listcpu::hash_words(key.0, &key.1), key, usize::MAX);
            }
        });
        let again: Vec<Option<usize>> = asks.iter().map(|(a, d)| texture_at_seen(*a, d).map(|r| r as usize)).collect();
        assert_eq!(again, table);
        // Another thread, its own table, the same answers.
        let other = std::thread::spawn(move || asks.iter().map(|(a, d)| texture_at_seen(*a, d).map(|r| r as usize)).collect::<Vec<_>>());
        assert_eq!(other.join().unwrap(), table);
    }

    #[test]
    fn a_block_of_textures_wants_room_for_itself_and_for_what_is_to_come() {
        const MB: u64 = 1 << 20;
        assert!(block_fits(8909 * MB, 0, 9286 * MB));
        assert!(!block_fits(8909 * MB, 1141 * MB, 9286 * MB));
        assert!(block_fits(1000 * MB, 100 * MB, 1164 * MB));
        assert!(!block_fits(1000 * MB, 100 * MB, 1164 * MB - 1));
        let line = 9520 * MB;
        assert!(blocks_full(line, 65 * MB) < line);
        assert!(blocks_full(line, 64 * MB) >= line);
        assert!(blocks_full(line, 0) >= line);
        let budget = 10288 * MB;
        let step = budget / 100;
        let none_go = |free: u64| crate::host::vram_keep_below(budget, blocks_full(line, free), line).1 == u64::MAX;
        assert!(none_go(64 * MB + 2 * step + MB));
        assert!(!none_go(64 * MB + 2 * step));
        assert_eq!(crate::host::vram_keep_below(budget, blocks_full(line, 64 * MB + 2 * step), line).1, 3 * step);
        assert_eq!(crate::host::vram_keep_below(budget, blocks_full(line, 0), line).1, 64 * MB + 5 * step);
    }

    #[test]
    fn title_memory_by_address_leaves_room_for_the_targets_to_come() {
        const MB: u64 = 1 << 20;
        let budget = 10290 * MB;
        assert!(by_address_fits(budget, 9900 * MB, 64 * MB, 0, 97));
        assert!(!by_address_fits(budget, 9920 * MB, 64 * MB, 0, 97));
        assert!(by_address_fits(budget, 8700 * MB, 64 * MB, 1141 * MB, 97));
        assert!(!by_address_fits(budget, 8800 * MB, 64 * MB, 1141 * MB, 97));
        assert!(!by_address_fits(budget, 8000 * MB, 64 * MB, 1500 * MB, 90));
    }

    #[test]
    fn targets_room_kept_scales_on_8gb_cards() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        assert_eq!(targets_room_kept_bytes(None, None), 3072 * MIB);
        assert_eq!(targets_room_kept_bytes(Some(6 * GIB), None), 1536 * MIB);
        assert_eq!(targets_room_kept_bytes(Some(8 * GIB), None), 2048 * MIB);
        assert_eq!(targets_room_kept_bytes(Some(12 * GIB), None), 3072 * MIB);
        assert_eq!(targets_room_kept_bytes(Some(16 * GIB), None), 3072 * MIB);
        assert_eq!(targets_room_kept_bytes(Some(24 * GIB), None), 3072 * MIB);
        assert_eq!(targets_room_kept_bytes(Some(8 * GIB), Some(1024)), 1024 * MIB);
        assert_eq!(targets_room_kept_bytes(Some(8 * GIB), Some(0)), 0);
        assert_eq!(targets_room_kept_bytes(Some(24 * GIB), Some(10_000)), 8192 * MIB);
    }

    #[cfg(windows)]
    #[test]
    fn mip_drop_starts_a_copy_further_down() {
        let words = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        // SAFETY: 56 bytes matching `ResourceDesc`'s repr(C) layout.
        let desc = unsafe { words.as_ptr().cast::<ResourceDesc>().read_unaligned() };
        assert_eq!(mip_drop_base_with(&desc, 2, 256), 2);
        assert_eq!(mip_drop_base_with(&desc, 0, 256), 0);
        assert_eq!(mip_drop_base_with(&desc, 2, 1024), 0, "under the minimum size");
        let mut two = desc;
        two.mip_levels = 2;
        assert_eq!(mip_drop_base_with(&two, 2, 256), 0, "at least two levels are kept");
    }

    /// Fork PR #1336 (CwWwWwW, f8fab6fb): the source a placed view aliases
    /// is held while the caller copies it: the title may let go of its own
    /// reference between the lookup and the copy (or a recording thread
    /// may), and the copy still needs it.
    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    fn an_alias_source_is_held_after_the_title_releases_it() {
        use std::sync::atomic::Ordering::Relaxed;

        let Some(_host) = crate::host::host() else {
            return;
        };
        let null = std::ptr::null();
        let mut source = null;
        let mut view = null;
        let source_desc = ResourceDesc {
            flags: 4,
            ..texture(4, 4, 42, 1)
        };
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &source_desc,
                0,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut source
            ),
            S_OK
        );
        assert_eq!(
            create_at_address(
                null,
                resource(source).data() as u64,
                &texture(4, 4, 67, 1),
                0,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut view
            ),
            S_OK
        );
        resource(view).host.placed.store(true, Relaxed);
        assert!(is_aliased(view), "the lookup alone finds it too");
        let held = alias_of(view).expect("an alias source");
        assert_eq!(held.get(), source);
        // The title lets go: the pin, not the title's reference, keeps the
        // source (and the copy about to be made from it) alive.
        resource_release(source);
        assert!(
            host_resource(held.get()).is_some(),
            "a held source is still copyable"
        );
        assert!(
            textures().contains(&(source as usize)),
            "the held source is not freed"
        );
        drop(held);
        assert!(
            !textures().contains(&(source as usize)),
            "the last reference frees it"
        );
        resource_release(view);
    }

    #[test]
    fn real_budget_blocks_near_or_over_vram_budget() {
        const MIB: u64 = 1 << 20;
        let budget = 11_013 * MIB;
        let line = budget / 100 * 90;
        let free = 1_500 * MIB;
        let kept = 300 * MIB;
        let just_under = budget - super::REAL_MARGIN - 1;
        let at_margin = budget - super::REAL_MARGIN;
        // Normal headroom (> 256 MiB below budget): allowed whether guard is on or off.
        assert!(!super::real_budget_blocks(true, free, budget, just_under));
        assert!(!super::real_budget_blocks(true, free, budget, 9_500 * MIB));
        assert!(super::room_allowed(true, free, budget, just_under, true));
        assert!(super::room_allowed(true, free, budget, just_under, false));
        assert_eq!(
            super::weighed_bytes(budget, 9_500 * MIB, free, kept, line, true),
            9_500 * MIB - free + kept
        );
        // With zero free bytes in texture blocks, credit did not come from blocks alone.
        assert!(!super::real_budget_blocks(true, 0, budget, at_margin));
        assert!(super::room_allowed(true, 0, budget, at_margin, true));
        assert_eq!(
            super::weighed_bytes(budget, at_margin, 0, kept, line, true),
            at_margin + kept
        );
        // Inclusive 256 MiB boundary and over-budget with fragmented block headroom:
        // blocked when enabled and `weighed_bytes` reaches >= `line` so `let_go_idle` evicts too.
        assert!(super::real_budget_blocks(true, free, budget, at_margin));
        assert!(!super::room_allowed(true, free, budget, at_margin, true));
        assert!(super::room_allowed(true, free, budget, at_margin, false));
        assert!(super::weighed_bytes(budget, at_margin, free, kept, line, true) >= line);
        assert!(super::weighed_bytes(budget, at_margin, free, kept, line, false) < line);
        assert!(super::real_budget_blocks(true, free, budget, 11_350 * MIB));
        assert!(!super::room_allowed(true, free, budget, 11_350 * MIB, true));
        assert!(super::room_allowed(true, free, budget, 11_350 * MIB, false));
        // Already refused by `credited == false`: refused regardless of `VICTORY_ROOM_REAL`.
        assert!(!super::real_budget_blocks(false, free, budget, 11_350 * MIB));
        assert!(!super::room_allowed(false, free, budget, 11_350 * MIB, false));
        // Extreme u64::MAX and 0 boundaries must not overflow or underflow.
        assert!(super::real_budget_blocks(true, free, u64::MAX, u64::MAX - 1));
        assert!(super::real_budget_blocks(true, free, 0, 0));
        assert_eq!(
            super::weighed_bytes(u64::MAX, u64::MAX, free, kept, u64::MAX, true),
            u64::MAX
        );
    }

    #[test]
    #[cfg(windows)]
    fn ocean_height_map_layout_is_addressed_at_64kib_boundary() {
        for (swizzle, bias, addressable) in [
            (0x105, 0, true),
            (0x11b, 0, true),
            (0x11b, 256, false),
            (0x119, 0, false),
        ] {
            let desc = ResourceDesc {
                layout: swizzle,
                flags: 4,
                ..texture(256, 256, 41, 1)
            };
            let bytes = footprint(&desc).unwrap().size as usize;
            let memory = vec![0u8; bytes + 65536 + bias];
            let at = (memory.as_ptr() as usize).next_multiple_of(65536) + bias;
            let mut r = std::ptr::null();
            assert_eq!(
                create_at_address(
                    std::ptr::null(),
                    at as u64,
                    &desc,
                    0,
                    std::ptr::null(),
                    &PAGEABLE_IIDS[0],
                    &mut r
                ),
                object::S_OK
            );
            let destination =
                title_texture(r).map(|(layout, base, extent)| (layout.addressable(), base, extent));
            assert_eq!(
                destination,
                Some((addressable, at, bytes)),
                "layout {swizzle:#x}, {bias} bytes off"
            );
            assert_eq!(slot::<Release>(r, 0x10)(r), 0);
        }
    }

    #[test]
    fn streamed_out_candidates_are_idle_placed_filled_copies() {
        assert!(super::streamed_out_candidate(true, true, 7, true, false));
        assert!(!super::streamed_out_candidate(false, true, 7, true, false));
        assert!(!super::streamed_out_candidate(true, false, 7, true, false));
        assert!(!super::streamed_out_candidate(true, true, 7, true, true));
        assert!(!super::streamed_out_candidate(true, true, 0, true, false));
        assert!(!super::streamed_out_candidate(true, true, 7, false, false));
    }

    #[test]
    fn mapped_recheck_ms_defaults_to_10s_and_allows_zero_opt_out() {
        use std::ffi::OsStr;
        assert!(super::parse_sweep_unmapped(None));
        assert!(super::parse_sweep_unmapped(Some(OsStr::new("1"))));
        assert!(!super::parse_sweep_unmapped(Some(OsStr::new("0"))));
        assert_eq!(super::parse_mapped_recheck_ms(None), 10_000);
        assert_eq!(super::parse_mapped_recheck_ms(Some("invalid")), 10_000);
        assert_eq!(super::parse_mapped_recheck_ms(Some(" 0 ")), 0);
        assert_eq!(super::parse_mapped_recheck_ms(Some("2500")), 2_500);
    }

    #[test]
    fn mapped_lately_respects_window_and_zero_opt_out() {
        let seen = 1_000 + 1;
        assert!(super::mapped_lately_at(seen, 1_000, 10_000));
        assert!(super::mapped_lately_at(seen, 10_999, 10_000));
        assert!(!super::mapped_lately_at(seen, 11_000, 10_000));
        assert!(!super::mapped_lately_at(0, 1_000, 10_000));
        assert!(!super::mapped_lately_at(seen, 1_000, 0));
    }

    #[test]
    fn slot_evict_defaults_on_and_honors_zero_override() {
        assert_eq!(super::parse_slot_evict_settings(None, None, None, None), Some((92, 88, 256 << 20)));
        assert_eq!(super::parse_slot_evict_settings(Some("1"), None, None, None), Some((92, 88, 256 << 20)));
        assert_eq!(super::parse_slot_evict_settings(Some("0"), None, None, None), None);
        assert_eq!(super::parse_slot_evict_settings(Some(" 0 "), Some(82), Some(75), Some(512)), None);
        assert_eq!(
            super::parse_slot_evict_settings(None, Some(82), Some(75), Some(512)),
            Some((82, 75, 512 << 20))
        );
        // Above 90%, passing u64::MAX drains the entire excess over `low` in one pass.
        assert_eq!(super::slot_plan(true, 10_000, 9_200, 80, 74, u64::MAX), (true, 1_800));
    }

    #[test]
    fn slot_evict_idle_ms_stays_within_ring_and_scales_under_pressure() {
        let budget = 10_000;
        assert_eq!(super::slot_evict_idle_ms(budget, 8_500, 92), 60_000);
        assert_eq!(super::slot_evict_idle_ms(budget, 9_200, 92), 60_000);
        assert_eq!(super::slot_evict_idle_ms(budget, 9_400, 92), 32_500);
        assert_eq!(super::slot_evict_idle_ms(budget, 9_600, 92), 5_000);
        assert_eq!(super::slot_evict_idle_ms(budget, 10_500, 92), 5_000);
        assert!(600_000u64.min(super::slot_evict_idle_ms(budget, 9_300, 92)) <= 60_000);
    }

    #[test]
    fn texture_safe_show_tracks_first_sent_submission_and_completion() {
        use std::sync::atomic::AtomicU64;
        let sent = AtomicU64::new(0);
        assert!(!super::upload_landed(&sent, false, 100));
        assert!(super::upload_landed(&sent, true, 0));

        super::note_sent_at(&sent, 0);
        assert_eq!(sent.load(std::sync::atomic::Ordering::Acquire), 1);

        let sent2 = AtomicU64::new(0);
        super::note_sent_at(&sent2, 42);
        super::note_sent_at(&sent2, 99);
        assert_eq!(sent2.load(std::sync::atomic::Ordering::Acquire), 42);
        assert!(!super::upload_landed(&sent2, false, 41));
        assert!(super::upload_landed(&sent2, false, 42));
        assert!(super::upload_landed(&sent2, false, 50));
    }

    #[test]
    fn sparse_texture_blocks_trigger_waste_compaction_over_half_free() {
        const MB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        // 16 GB+ card: 2 GiB waste floor & >50% free, or >= 1 GiB free across >= 4 sparse blocks.
        assert!(super::block_wasteful(14 * GIB, 8768 * MB, 6672 * MB));
        assert!(!super::block_wasteful(14 * GIB, 3000 * MB, 1900 * MB));
        assert!(!super::block_wasteful(14 * GIB, 4200 * MB, 2100 * MB));
        assert!(super::block_wasteful_with(14 * GIB, 4096 * MB, 1024 * MB, 4));
        // <= 8 GiB planned budget (<= 7500 MiB): triggers at >= 256 MiB & >= 25% free,
        // or >= 192 MiB with >= 3 sparse blocks, matching observed 565-722 MiB pool holes.
        assert!(super::block_wasteful(6654 * MB, 2048 * MB, 1280 * MB));
        assert!(super::block_wasteful(6073 * MB, 2368 * MB, 722 * MB));
        assert!(super::block_wasteful_with(5951 * MB, 2752 * MB, 565 * MB, 4));
        assert!(!super::block_wasteful_with(5951 * MB, 2752 * MB, 565 * MB, 2));
        assert!(!super::block_wasteful_with(5951 * MB, 2048 * MB, 180 * MB, 5));
    }

    #[test]
    fn slot_evict_defaults_scale_for_8gb() {
        const MIB: u64 = 1 << 20;
        assert_eq!(
            super::parse_slot_evict_settings_for(None, None, None, None, 6073 * MIB),
            Some((88, 82, 256 << 20))
        );
        assert_eq!(
            super::parse_slot_evict_settings_for(None, None, None, None, 12_000 * MIB),
            Some((92, 88, 256 << 20))
        );
    }

    #[test]
    fn initial_twin_behind_tracks_prior_depth_write() {
        assert_eq!(super::initial_twin_behind(false), 0);
        assert_eq!(super::initial_twin_behind(true), 2);
    }

    #[test]
    #[cfg(windows)]
    fn lazy_depth_twins_stay_unallocated_until_uav_use() {
        use std::sync::atomic::Ordering::Relaxed;
        const DEPTH_WRITE: u32 = 1;
        let Some(_host) = crate::host::host() else { return };
        let null: This = std::ptr::null();
        let mut depth: This = null;
        let desc = ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 64,
            height: 64,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 53,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 6,
        };
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let twins_before = TWINS[0].load(Relaxed);
        assert!(host_resource(depth).is_some());
        assert!(existing_twin(depth).is_none());
        assert!(existing_twin_resource(depth).is_none());
        assert_eq!(TWINS[0].load(Relaxed), twins_before);

        // Recording a depth write does not materialize a twin, only remembers depth is dirty.
        mark_depth_written(depth);
        assert!(existing_twin(depth).is_none());

        // First UAV access lazily allocates the twin with `behind == 2` so depth syncs first.
        if let Some(_uav_tex) = twin_resource(depth) {
            let made_twin = existing_twin(depth).expect("twin present after twin_resource");
            assert_eq!(made_twin.behind.load(Relaxed), 2);
            assert!(TWINS[0].load(Relaxed) > twins_before);
        }
        assert_eq!(slot::<Release>(depth, 0x10)(depth), 0);
    }

    #[test]
    #[cfg(windows)]
    fn lazy_depth_twin_syncs_mid_list_when_depth_written_before_uav_use() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        let Some(host) = crate::host::host() else { return };
        let null: This = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        const COPY_DEST: u32 = 0x400;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 55, 1)
        };
        let mut depth: This = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let mut pattern = vec![0u8; 1024];
        for row in 0..4 {
            for b in 0..8 {
                pattern[row * 256 + b] = (0x20 + row * 8 + b) as u8;
            }
        }
        let (upload, data) = host.upload_buffer(2048).unwrap();
        // SAFETY: `upload` holds 2048 mapped bytes: zeros at 0..1024, pattern at 1024..2048.
        unsafe {
            std::ptr::write_bytes(data, 0, 1024);
            std::ptr::copy_nonoverlapping(pattern.as_ptr(), data.add(1024), 1024);
        }
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback_twin: Option<ID3D12Resource> = None;
        let mut readback_depth: Option<ID3D12Resource> = None;
        // SAFETY: plain readback buffers on `host.device`.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback_twin,
                )
                .unwrap();
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback_depth,
                )
                .unwrap();
        }
        let (readback_twin, readback_depth) = (readback_twin.unwrap(), readback_depth.unwrap());
        let whole = |tex: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed pointer; location never releases it.
            pResource: unsafe { std::mem::transmute_copy(tex) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let rows = |buffer: &ID3D12Resource, offset: u64| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed pointer; location never releases it.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: offset,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT(53),
                        Width: 4,
                        Height: 4,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        };

        // Pre-fill `depth` with zeros before any twin exists.
        let init = host.new_list().unwrap();
        if let Some((_, before)) = init.transition(depth, COPY_DEST) {
            // SAFETY: open list and live texture.
            unsafe {
                init.list.ResourceBarrier(&[crate::host::transition(
                    host_depth,
                    D3D12_RESOURCE_STATES(before as i32),
                    D3D12_RESOURCE_STATE_COPY_DEST,
                )]);
            }
        }
        // SAFETY: open list and live resources.
        unsafe { init.list.CopyTextureRegion(&whole(host_depth), 0, 0, 0, &rows(&upload, 0), None) };
        init.close();
        host.execute(&[&init]);
        assert!(existing_twin(depth).is_none());

        // Same list writes fresh depth while `has_twin == false`, then accesses UAV.
        let list = host.new_list().unwrap();
        assert!(!list.twin_use(depth, false, true));
        assert!(existing_twin(depth).is_none());
        if let Some((_, before)) = list.transition(depth, COPY_DEST) {
            // SAFETY: open list and live texture.
            unsafe {
                list.list.ResourceBarrier(&[crate::host::transition(
                    host_depth,
                    D3D12_RESOURCE_STATES(before as i32),
                    D3D12_RESOURCE_STATE_COPY_DEST,
                )]);
            }
        }
        // SAFETY: open list and live resources.
        unsafe { list.list.CopyTextureRegion(&whole(host_depth), 0, 0, 0, &rows(&upload, 1024), None) };

        let copies_before = TWINS[3].load(Relaxed);
        if !list.twin_use(depth, true, true) {
            list.close();
            assert_eq!(slot::<Release>(depth, 0x10)(depth), 0);
            return; // twins disabled
        }
        assert!(TWINS[3].load(Relaxed) > copies_before, "mid-list depth -> twin copy must be recorded");
        let twin_tex = existing_twin_resource(depth).expect("twin materialized on UAV use");
        // SAFETY: `twin_use` leaves `twin_tex` in `UNORDERED_ACCESS`.
        unsafe {
            let l = &list.list;
            l.ResourceBarrier(&[crate::host::transition(
                twin_tex,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            l.CopyTextureRegion(&rows(&readback_twin, 0), 0, 0, 0, &whole(twin_tex), None);
            l.ResourceBarrier(&[crate::host::transition(
                twin_tex,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
        list.twins_written();
        list.close();
        host.execute(&[&list]);

        // Read back depth after close/execute to verify `twins_to_depth` kept the pattern too.
        let back = host.new_list().unwrap();
        if let Some((_, before)) = back.transition(depth, 0x800) {
            // SAFETY: open list and live texture.
            unsafe {
                back.list.ResourceBarrier(&[crate::host::transition(
                    host_depth,
                    D3D12_RESOURCE_STATES(before as i32),
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
            }
        }
        // SAFETY: open list and live resources.
        unsafe { back.list.CopyTextureRegion(&rows(&readback_depth, 0), 0, 0, 0, &whole(host_depth), None) };
        back.close();
        host.execute(&[&back]);

        for (label, rb) in [("twin", &readback_twin), ("depth", &readback_depth)] {
            let mut mapped = std::ptr::null_mut();
            // SAFETY: GPU completed (`execute` waits); buffer is 1024 bytes.
            let read = unsafe {
                rb.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 1024 }), Some(&mut mapped)).unwrap();
                std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
            };
            for row in 0..4 {
                let at = row * 256;
                assert_eq!(read[at..at + 8], pattern[at..at + 8], "{label} row {row}");
            }
        }
        assert_eq!(slot::<Release>(depth, 0x10)(depth), 0);
    }

    #[test]
    #[cfg(windows)]
    fn lazy_depth_twin_marks_cross_list_pending_depth_write_when_twin_materializes_later() {
        use std::sync::atomic::Ordering::Relaxed;
        const DEPTH_WRITE: u32 = 0x10;
        let Some(host) = crate::host::host() else { return };
        let null: This = std::ptr::null();
        let mut depth: This = null;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 55, 1)
        };
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let _ = host_resource(depth).unwrap();
        assert!(existing_twin(depth).is_none());

        // List 1 writes depth before any twin exists (`pending_depth_writes` populated).
        let l1 = host.new_list().unwrap();
        assert!(!l1.twin_use(depth, false, true));
        assert!(!l1.untouched());
        assert!(!l1.has_twins_work());
        l1.close();

        // List 2 later materializes the twin and clears `twin.behind` to 0 in its own prelude.
        let l2 = host.new_list().unwrap();
        if !l2.twin_use(depth, true, true) {
            l2.close();
            assert_eq!(slot::<Release>(depth, 0x10)(depth), 0);
            return; // twins disabled
        }
        assert!(l1.has_twins_work());
        let twin = existing_twin(depth).expect("twin materialized by L2");
        l2.twins_written();
        l2.close();
        let _ = l2.plan_prelude(Vec::new());
        assert_eq!(twin.behind.load(Relaxed), 0);

        // When List 1's prelude is planned later, it must set bit 1 (`2`) on `twin.behind`.
        let _ = l1.plan_prelude(Vec::new());
        assert_eq!(twin.behind.load(Relaxed) & 2, 2);

        // Subsequent List 3 using UAV must schedule `depth -> twin` sync in its prelude.
        let l3 = host.new_list().unwrap();
        assert!(l3.twin_use(depth, true, true));
        l3.close();
        let plan3 = l3.plan_prelude(Vec::new()).expect("L3 prelude must sync L1 depth write");
        assert!(
            plan3.syncs.iter().any(|(_, t, colour)| *colour && std::sync::Arc::ptr_eq(t, &twin)),
            "expected depth -> twin sync in L3 prelude"
        );

        // Reset clears pending writes; dropping a resource before `plan_prelude` does not UAF.
        l1.reset();
        assert!(l1.untouched());
        let mut temp_depth: This = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut temp_depth
            ),
            S_OK
        );
        assert!(!l1.twin_use(temp_depth, false, true));
        assert_eq!(slot::<Release>(temp_depth, 0x10)(temp_depth), 0);
        l1.close();
        let _ = l1.plan_prelude(Vec::new());
        assert_eq!(slot::<Release>(depth, 0x10)(depth), 0);
    }

    #[test]
    #[cfg(windows)]
    fn is_fully_unmapped_rejects_partially_mapped_tail_pages() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let extent = 128 * 1024usize;
        // SAFETY: reserves an isolated 128 KiB virtual region owned solely by this test.
        let base = unsafe { VirtualAlloc(std::ptr::null(), extent, MEM_RESERVE, PAGE_READWRITE) } as *mut u8;
        assert!(!base.is_null());
        // SAFETY: commits only the second 64 KiB half (leaving page 0 unmapped).
        let tail = unsafe { VirtualAlloc(base.add(64 * 1024).cast(), 64 * 1024, MEM_COMMIT, PAGE_READWRITE) };
        assert!(!tail.is_null());
        assert!(!crate::texture::committed(base.cast_const(), 1));
        assert!(!super::is_fully_unmapped(base.cast_const(), extent));
        // SAFETY: decommits the tail pages so the entire footprint is unmapped.
        assert_ne!(unsafe { VirtualFree(base.add(64 * 1024).cast(), 64 * 1024, MEM_DECOMMIT) }, 0);
        assert!(super::is_fully_unmapped(base.cast_const(), extent));
        // SAFETY: releases the reserved region.
        assert_ne!(unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn slot_evict_waste_compaction_uses_clamped_cutoff_and_respects_cap() {
        const MB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let budget = 16 * GIB;
        let healthy_used = 8 * GIB;
        // Healthy VRAM keeps `let_go_idle` at 600s and `slot_plan` inactive, while
        // `slot_evict` clamps its single shared Phase 1/3 cutoff to <= 60s.
        assert_eq!(super::slot_plan(false, budget, healthy_used, 92, 88, 256 * MB), (false, 0));
        assert_eq!(super::slot_evict_cutoff_ms(budget, healthy_used, 92, 600_000), 60_000);
        // Under pressure, `slot_evict_cutoff_ms` scales down to 5s..60s cleanly.
        let pressure_budget = 10_000 * MB;
        assert_eq!(super::slot_evict_cutoff_ms(pressure_budget, 9_400 * MB, 92, 600_000), 32_500);
        assert_eq!(super::slot_evict_cutoff_ms(pressure_budget, 9_600 * MB, 92, 600_000), 5_000);
        assert_eq!(super::slot_evict_cutoff_ms(budget, healthy_used, 92, 15_000), 15_000);
        // `VICTORY_PARK_COMPACT_WASTE` target stays bounded by `VICTORY_SLOT_EVICT_MB` even
        // when `cap` (e.g. 32 MiB) is smaller than one 64 MiB pool block.
        let block = 64 * MB;
        assert_eq!(super::waste_evict_need(256 * MB, 4 * GIB, block), 256 * MB);
        assert_eq!(super::waste_evict_need(256 * MB, 100 * MB, block), block);
        assert_eq!(super::waste_evict_need(32 * MB, 4 * GIB, block), 32 * MB);
        assert_eq!(super::waste_evict_need(32 * MB, 100 * MB, block), 32 * MB);
    }

    #[cfg(windows)]
    #[test]
    fn placed_size_distinguishes_buffers_and_textures() {
        let mut buf_desc = [0u32; 14];
        buf_desc[0] = super::BUFFER;
        buf_desc[4] = 128;
        buf_desc[6] = 72;
        assert_eq!(super::placed_size(&buf_desc), None);

        let mut tex_desc = [0u32; 14];
        tex_desc[0] = 3; // TEXTURE_2D
        tex_desc[4] = 128;
        tex_desc[5] = 0;
        tex_desc[6] = 72;
        assert_eq!(super::placed_size(&tex_desc), Some((128, 72)));
    }
}
