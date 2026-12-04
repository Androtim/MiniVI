//! Geometry input descriptors, format translation, postbuild size alignment,
//! and compute sanitization shaders for host DXR 1.1 builds.
//!
//! References: `TrustNo1-Coder/Darner` (`crates/darner-gpu/src/hwrt.rs`, GPL-3.0).

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

/// Console meshlet-compressed index buffer format (`DXGI_FORMAT_R16_TYPELESS`).
/// Decoded by the format decoders in `decoders` (stubbed inactive until added).
pub(super) const TITLE_MESHLET_IFMT: u32 = 53;

/// Console 24-24-16 quantized 3D position vertex buffer format (`DXGI_FORMAT_R32G32_FLOAT`).
/// Decoded by the format decoders in `decoders` (stubbed inactive until added).
pub(super) const TITLE_QUANT24_VFMT: u32 = 16;

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxBuildInputs {
    /// 0 = TOP_LEVEL, 1 = BOTTOM_LEVEL.
    pub kind: u32,
    pub flags: u32,
    pub num_descs: u32,
    /// 0 = ARRAY, 1 = ARRAY_OF_POINTERS.
    pub descs_layout: u32,
    /// `InstanceDescs` (GPU VA) for TLAS, or `pGeometryDescs` / `ppGeometryDescs` for BLAS.
    pub descs: u64,
}
const _: () = assert!(size_of::<XboxBuildInputs>() == 0x18);

/// `D3D12_RAYTRACING_GEOMETRY_DESC` (56 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxGeometryDesc {
    /// 0 = TRIANGLES, 1 = PROCEDURAL_PRIMITIVE_AABBS.
    pub kind: u32,
    pub flags: u32,
    /// Triangles or AABBs payload (48 bytes).
    pub data: [u64; 6],
}
const _: () = assert!(size_of::<XboxGeometryDesc>() == 0x38);

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxBuildDesc {
    pub dest_va: u64,
    pub inputs: XboxBuildInputs,
    pub source_va: u64,
    pub scratch_va: u64,
}
const _: () = assert!(size_of::<XboxBuildDesc>() == 0x30);

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxPostbuildDesc {
    pub dest_buffer: u64,
    pub info_type: u32,
    pub _pad: u32,
}
const _: () = assert!(size_of::<XboxPostbuildDesc>() == 0x10);

/// `D3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2` (80 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxBatchedBuildDesc2 {
    pub desc: XboxBuildDesc,
    pub num_postbuild_info_descs: u32,
    pub _pad: u32,
    pub postbuild_info_descs: *const XboxPostbuildDesc,
    pub stream_desc: [u64; 2],
}
const _: () = assert!(size_of::<XboxBatchedBuildDesc2>() == 0x50);

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct XboxPrebuildInfo {
    pub result_data_max_size: u64,
    pub scratch_data_size: u64,
    pub update_scratch_data_size: u64,
}
const _: () = assert!(size_of::<XboxPrebuildInfo>() == 0x18);

/// Owned geometry description captured during command-list recording so
/// `VICTORY_THIN=1` worker replay stays pointer-free.
#[derive(Clone)]
pub(crate) enum OwnedGeometry {
    Triangles {
        flags: u32,
        transform3x4: u64,
        index_format: u32,
        vertex_format: u32,
        index_count: u32,
        vertex_count: u32,
        index_buffer: u64,
        vertex_buffer: u64,
        vertex_stride: u64,
        /// The 12 floats of `transform3x4` snapshotted when the build was recorded,
        /// and the frame number it was recorded in (`TrustNo1/Darner` `fa84f7e`, GPL-3.0).
        tx_copy: Option<[u32; 12]>,
        asked: u64,
    },
    Aabbs {
        flags: u32,
        count: u64,
        start_address: u64,
        stride: u64,
    },
}

/// Owned acceleration-structure build captured during recording.
#[derive(Clone)]
pub(crate) struct OwnedBuild {
    pub dest_va: u64,
    pub source_va: u64,
    pub is_tlas: bool,
    pub is_rehydrate: bool,
    pub flags: u32,
    pub num_descs: u32,
    pub instance_descs_va: u64,
    pub geometries: Vec<OwnedGeometry>,
    pub postbuild: Vec<(u64, u32)>,
}

/// Copies one `Copy` value from title/host memory via [`crate::host::read_into`]
/// so raw pointers are never dereferenced in-place or exposed to TOCTOU aliasing.
pub(super) fn read_value<T: Copy>(src: *const T) -> Option<T> {
    if src.is_null() {
        return None;
    }
    let len = size_of::<T>();
    let mut buf = [0u8; 128];
    if let Some(slot) = buf.get_mut(..len) {
        if !crate::host::read_into(src.cast::<u8>(), slot) {
            return None;
        }
        // SAFETY: `slot` has `size_of::<T>()` initialized bytes copied by `read_into`.
        return Some(unsafe { slot.as_ptr().cast::<T>().read_unaligned() });
    }
    let mut heap = vec![0u8; len];
    if !crate::host::read_into(src.cast::<u8>(), &mut heap) {
        return None;
    }
    // SAFETY: `heap` has `size_of::<T>()` initialized bytes.
    Some(unsafe { heap.as_ptr().cast::<T>().read_unaligned() })
}

/// Copies `count` `Copy` elements from `src` into an owned `Vec<T>`.
pub(super) fn read_values<T: Copy>(src: *const T, count: usize) -> Option<Vec<T>> {
    if count == 0 {
        return Some(Vec::new());
    }
    if src.is_null() {
        return None;
    }
    let elem = size_of::<T>();
    let bytes = count.checked_mul(elem)?;
    let mut buf = vec![0u8; bytes];
    if !crate::host::read_into(src.cast::<u8>(), &mut buf) {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    for chunk in buf.chunks_exact(elem) {
        // SAFETY: `chunk` has `size_of::<T>()` initialized bytes.
        out.push(unsafe { chunk.as_ptr().cast::<T>().read_unaligned() });
    }
    Some(out)
}

/// Captures `XboxGeometryDesc` array or array-of-pointers into owned data via
/// [`crate::host::read_into`]. Null or unreadable entries keep their
/// `GeometryIndex` slot as inactive geometry.
pub(super) fn read_geometries(inputs: &XboxBuildInputs) -> Vec<OwnedGeometry> {
    if inputs.kind != 1 || inputs.num_descs == 0 || inputs.descs == 0 {
        return Vec::new();
    }
    let n = inputs.num_descs as usize;
    let empty_tri = OwnedGeometry::Triangles {
        flags: 0,
        transform3x4: 0,
        index_format: 0,
        vertex_format: 0,
        index_count: 0,
        vertex_count: 0,
        index_buffer: 0,
        vertex_buffer: 0,
        vertex_stride: 0,
        tx_copy: None,
        asked: 0,
    };
    let mut out = Vec::with_capacity(n);
    let mut nulls = Vec::new();
    let descs: Vec<Option<XboxGeometryDesc>> = if inputs.descs_layout == 1 {
        let Some(ptrs) = read_values(inputs.descs as *const u64, n) else {
            return Vec::new();
        };
        ptrs.into_iter()
            .map(|p| {
                if p == 0 {
                    None
                } else {
                    read_value(p as *const XboxGeometryDesc)
                }
            })
            .collect()
    } else {
        let Some(arr) = read_values(inputs.descs as *const XboxGeometryDesc, n) else {
            return Vec::new();
        };
        arr.into_iter().map(Some).collect()
    };
    for maybe_g in descs {
        let Some(g) = maybe_g else {
            nulls.push(out.len());
            out.push(empty_tri.clone());
            continue;
        };
        if g.kind == 0 {
            let transform3x4 = g.data[0];
            let tx_copy = (transform3x4 != 0)
                .then(|| read_value::<[u32; 12]>(transform3x4 as *const [u32; 12]))
                .flatten();
            out.push(OwnedGeometry::Triangles {
                flags: g.flags & 0x3,
                transform3x4,
                index_format: g.data[1] as u32,
                vertex_format: (g.data[1] >> 32) as u32,
                index_count: g.data[2] as u32,
                vertex_count: (g.data[2] >> 32) as u32,
                index_buffer: g.data[3],
                vertex_buffer: g.data[4],
                vertex_stride: g.data[5],
                tx_copy,
                asked: crate::frame::current(),
            });
        } else {
            out.push(OwnedGeometry::Aabbs {
                flags: g.flags & 0x3,
                count: g.data[0],
                start_address: g.data[1],
                stride: g.data[2],
            });
        }
    }
    if out.iter().any(|g| matches!(g, OwnedGeometry::Aabbs { .. })) {
        for i in nulls {
            out[i] = OwnedGeometry::Aabbs {
                flags: 0,
                count: 0,
                start_address: 0,
                stride: 0,
            };
        }
    }
    out
}

/// Masks console build flags to PC-valid DXR build flags.
pub(super) fn pc_build_flags(
    flags: u32,
    want_compaction: bool,
) -> D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS {
    let mut f = flags & 0x3F;
    if want_compaction {
        f |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0 as u32;
    }
    // D3D12 forbids PREFER_FAST_TRACE and PREFER_FAST_BUILD together.
    if (f & 0x4) != 0 && (f & 0x8) != 0 {
        f &= !0x8;
    }
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(f as i32)
}

/// Maps console vertex formats to PC DXR formats.
pub(super) fn pc_vertex_format(console_fmt: u32) -> DXGI_FORMAT {
    match crate::resource::pc_format(console_fmt) {
        1 | 2 | 5 | TITLE_QUANT24_VFMT => DXGI_FORMAT_R32G32B32_FLOAT,
        15 => DXGI_FORMAT_R32G32_FLOAT,
        f => DXGI_FORMAT(f as i32),
    }
}

/// Required byte alignment for a DXR 1.1 triangle vertex format.
pub(super) fn dxr_vertex_align(fmt: DXGI_FORMAT) -> Option<u64> {
    match fmt {
        DXGI_FORMAT_R32G32B32_FLOAT
        | DXGI_FORMAT_R32G32_FLOAT
        | DXGI_FORMAT_R10G10B10A2_UNORM => Some(4),
        DXGI_FORMAT_R16G16B16A16_FLOAT
        | DXGI_FORMAT_R16G16_FLOAT
        | DXGI_FORMAT_R16G16B16A16_SNORM
        | DXGI_FORMAT_R16G16_SNORM
        | DXGI_FORMAT_R16G16B16A16_UNORM
        | DXGI_FORMAT_R16G16_UNORM => Some(2),
        DXGI_FORMAT_R8G8B8A8_UNORM
        | DXGI_FORMAT_R8G8_UNORM
        | DXGI_FORMAT_R8G8B8A8_SNORM
        | DXGI_FORMAT_R8G8_SNORM => Some(1),
        _ => None,
    }
}

/// Maps console index formats to PC DXR formats.
pub(super) fn pc_index_format(console_fmt: u32) -> DXGI_FORMAT {
    match crate::resource::pc_format(console_fmt) {
        0 => DXGI_FORMAT_UNKNOWN,
        39 | 42 => DXGI_FORMAT_R32_UINT,
        TITLE_MESHLET_IFMT | 57 => DXGI_FORMAT_R16_UINT,
        other => DXGI_FORMAT(other as i32),
    }
}

/// Byte width of one element of `fmt` (defaults to 12 bytes for unknown float3).
pub(super) fn format_bytes(fmt: DXGI_FORMAT) -> u64 {
    crate::resource::element(fmt.0 as u32).map_or(12, |(b, _)| b)
}

/// Estimated input byte footprint for per-frame BLAS build throttling.
pub(super) fn input_bytes(b: &OwnedBuild) -> u64 {
    b.geometries
        .iter()
        .map(|g| match *g {
            OwnedGeometry::Triangles {
                index_format,
                index_count,
                vertex_format,
                vertex_count,
                vertex_stride,
                ..
            } => {
                let index = match pc_index_format(index_format) {
                    DXGI_FORMAT_R16_UINT => 2,
                    _ => 4,
                };
                let stride = if vertex_format == TITLE_QUANT24_VFMT {
                    12
                } else {
                    (vertex_stride & 0x7FFF).max(12)
                };
                u64::from(index_count)
                    .saturating_mul(index)
                    .saturating_add(u64::from(vertex_count).saturating_mul(stride))
            }
            OwnedGeometry::Aabbs { count, stride, .. } => count.saturating_mul(stride.max(24)),
        })
        .fold(0u64, u64::saturating_add)
}

/// Pads `stage` to 16-byte alignment and returns the offset for the next write.
#[inline]
pub(super) fn align_stage(stage: &mut Vec<u8>) -> u64 {
    let rem = stage.len() & 15;
    if rem != 0 {
        stage.resize(stage.len() + (16 - rem), 0);
    }
    stage.len() as u64
}

/// Alignment-safe size returned to the title for prebuild/compacted size queries
/// so subsequent console sub-allocations remain 256-byte aligned.
pub(super) fn told_size(host: u64) -> u64 {
    host.max(256).next_multiple_of(256)
}

/// How a title postbuild info query is fulfilled on the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PostbuildAnswer {
    /// Written via compute UAV shader (`write_postbuild`) as a constant byte size.
    Size(u64),
    /// Emitted natively by `EmitRaytracingAccelerationStructurePostbuildInfo`.
    Host(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_TYPE, u64),
    Skip,
}

/// Chooses the postbuild response for console `info_type`: compacted/current
/// sizes return the aligned prebuild size to preserve sub-allocation alignment.
pub(super) fn postbuild_answer(info_type: u32, told: u64) -> PostbuildAnswer {
    match info_type {
        0 | 3 => PostbuildAnswer::Size(told_size(told)),
        2 => PostbuildAnswer::Host(
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_SERIALIZATION,
            16,
        ),
        _ => PostbuildAnswer::Skip,
    }
}

/// Bit representation of `1e10f32` (`copy_vb` rejects larger magnitudes/NaNs/Infs).
pub(super) const FAR_BITS: u32 = 0x5015_02F9;

/// Quiet NaN bits; DXR treats NaN triangle vertices as inactive primitives.
pub(super) const NAN_BITS: u32 = 0x7FC0_0000;

/// Normalizes extreme/non-finite vertex coordinates to quiet NaN for safe BLAS builds.
pub(super) fn sane_position(p: [f32; 3]) -> [f32; 3] {
    if p.iter().any(|c| c.to_bits() & 0x7FFF_FFFF > FAR_BITS) {
        [f32::from_bits(NAN_BITS); 3]
    } else {
        p
    }
}

/// Degenerates any triangle referencing an out-of-range vertex index in place so
/// remaining triangles preserve their `PrimitiveIndex`.
pub(super) fn sane_triangle(t: [u32; 3], vertex_count: u32) -> [u32; 3] {
    if t.iter().any(|&i| i >= vertex_count) {
        [0; 3]
    } else {
        t
    }
}

/// GPU compute shaders that sanitize and decode untrusted title index/vertex buffers before
/// BLAS builds (`clamp_ib` clamps out-of-range indices to 0; `copy_vb` filters NaN/Inf/huge floats;
/// `decode_quant24_vb` unpacks 24-24-16 quantized vertex buffers directly from shadow SRVs into
/// sanitized `R32G32B32_FLOAT` UAV buffers).
pub(super) const SANITIZE_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), SRV(t0), UAV(u0)"
#define RS_QUANT24 "RootConstants(num32BitConstants=4, b1), SRV(t0), UAV(u0)"

cbuffer Params : register(b0) {
    uint count;     // triangles (clamp_ib) or vertices (copy_vb)
    uint limit;     // vertex count (clamp_ib) or source stride in bytes (copy_vb)
    uint src_bias;
    uint mode;      // clamp_ib: 1 for 32-bit indices; copy_vb: components (2 or 3)
};
cbuffer Quant24Params : register(b1) {
    uint q_count;
    uint q_stride;
    uint q_hdr_bias;
    uint q_vb_offset;
};
ByteAddressBuffer g_src : register(t0);
RWByteAddressBuffer g_dst : register(u0);

uint index_at(uint i) {
    if (mode == 1) {
        return g_src.Load(src_bias + i * 4);
    }
    uint at = src_bias + i * 2;
    uint w = g_src.Load(at & ~3u);
    return (at & 2u) != 0 ? (w >> 16) : (w & 0xFFFFu);
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void clamp_ib(uint3 tid : SV_DispatchThreadID) {
    uint t = tid.x;
    if (t >= count) {
        return;
    }
    uint3 tri = uint3(index_at(t * 3), index_at(t * 3 + 1), index_at(t * 3 + 2));
    if (tri.x >= limit || tri.y >= limit || tri.z >= limit) {
        tri = uint3(0, 0, 0);
    }
    g_dst.Store3(t * 12, tri);
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void copy_vb(uint3 tid : SV_DispatchThreadID) {
    uint v = tid.x;
    if (v >= count) {
        return;
    }
    uint at = src_bias + v * limit;
    uint3 p = uint3(g_src.Load(at), g_src.Load(at + 4), mode >= 3 ? g_src.Load(at + 8) : 0u);
    uint3 m = p & 0x7FFFFFFFu;
    if (m.x > 0x501502F9u || m.y > 0x501502F9u || m.z > 0x501502F9u) {
        p = uint3(0x7FC00000u, 0x7FC00000u, 0x7FC00000u);
    }
    g_dst.Store3(v * 12, p);
}

[RootSignature(RS_QUANT24)]
[numthreads(64, 1, 1)]
void decode_quant24_vb(uint3 tid : SV_DispatchThreadID) {
    uint v = tid.x;
    if (v >= q_count) {
        return;
    }
    uint4 h0 = g_src.Load4(q_hdr_bias);
    uint3 h1 = g_src.Load3(q_hdr_bias + 16u);
    uint3 b_mag = h0.xyz & 0x7FFFFFFFu;
    uint3 s_mag = h1 & 0x7FFFFFFFu;
    if (b_mag.x >= 0x7F800000u || b_mag.y >= 0x7F800000u || b_mag.z >= 0x7F800000u ||
        s_mag.x >= 0x7F800000u || s_mag.y >= 0x7F800000u || s_mag.z >= 0x7F800000u) {
        g_dst.Store3(v * 12u, uint3(0x7FC00000u, 0x7FC00000u, 0x7FC00000u));
        return;
    }
    uint at = q_vb_offset + v * q_stride;
    uint2 w = g_src.Load2(at);
    uint q0 = w.x >> 8u;
    uint q1 = ((w.y & 0xFFFFu) << 8u) | (w.x & 0xFFu);
    uint q2 = w.y >> 16u;
    float3 q_bias = asfloat(h0.xyz);
    float3 q_scale = asfloat(h1);
    uint q_swizzle = h0.w;
    float a = mad(q_scale.x, (float)q0, q_bias.x);
    float b = mad(q_scale.y, (float)q1, q_bias.y);
    float c = mad(q_scale.z, (float)q2, q_bias.z);
    float3 pos;
    if (q_swizzle == 0u) {
        pos = float3(c, b, a);
    } else if (q_swizzle == 1u) {
        pos = float3(b, c, a);
    } else {
        pos = float3(a, b, c);
    }
    uint3 p = asuint(pos);
    uint3 m = p & 0x7FFFFFFFu;
    if (m.x > 0x501502F9u || m.y > 0x501502F9u || m.z > 0x501502F9u) {
        p = uint3(0x7FC00000u, 0x7FC00000u, 0x7FC00000u);
    }
    g_dst.Store3(v * 12u, p);
}
"#;

/// Builds the 4 root-constant dwords for `decode_quant24_vb` (`Quant24Params` at `b1`).
pub(super) fn quant24_root_params(
    batch: u32,
    stride: u32,
    hdr_bias: u32,
    vb_offset: u32,
) -> [u32; 4] {
    [batch, stride, hdr_bias, vb_offset]
}

/// Checks whether a shadow buffer covering `[sh_start, sh_start + sh_len)` with resolved
/// header GPU VA `host_hdr` is eligible for direct GPU `decode_quant24_vb` dispatch.
///
/// Fails closed (returns `false`, triggering the CPU fallback) if `vb_va < 0x20`,
/// `host_hdr == 0`, `host_hdr` or `actual_stride` is not 4-byte aligned for
/// `ByteAddressBuffer::Load2`/`Load3`/`Load4`, `actual_stride < 8`, `vbytes == 0`,
/// byte offsets exceed `u32` addressing, or the shadow buffer does not cover the full
/// `[vb_va - 0x20, vb_va + vbytes)` byte range (header + packed vertices).
pub(super) fn quant24_shadow_eligible(
    vb_va: u64,
    vbytes: u64,
    actual_stride: u64,
    sh_start: u64,
    sh_len: u64,
    host_hdr: u64,
) -> bool {
    let Some(hdr_va) = vb_va.checked_sub(0x20) else {
        return false;
    };
    if host_hdr == 0
        || !host_hdr.is_multiple_of(4)
        || actual_stride < 8
        || !actual_stride.is_multiple_of(4)
        || actual_stride > u64::from(u32::MAX)
        || vbytes == 0
        || vbytes > u64::from(u32::MAX) - 0x30
    {
        return false;
    }
    let Some(vb_end) = vb_va.checked_add(vbytes) else {
        return false;
    };
    let Some(sh_end) = sh_start.checked_add(sh_len) else {
        return false;
    };
    hdr_va >= sh_start && vb_end <= sh_end
}

/// 1-thread compute shader that writes an 8-byte size (`mode == 0`) or copies
/// `mode` dwords from `g_pb` into a shadow buffer UAV so `Shadow::buffer` stays
/// implicitly promoted from `COMMON`.
pub(super) const POSTBUILD_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), UAV(u0), UAV(u1)"

cbuffer Params : register(b0) {
    uint lo;
    uint hi;
    uint dst_bias;
    uint mode;
};
RWByteAddressBuffer g_dst : register(u0);
RWByteAddressBuffer g_pb : register(u1);

[RootSignature(RS)]
[numthreads(1, 1, 1)]
void write_postbuild() {
    if (mode == 0u) {
        g_dst.Store2(dst_bias, uint2(lo, hi));
    } else {
        for (uint i = 0u; i < mode; ++i) {
            g_dst.Store(dst_bias + i * 4u, g_pb.Load(i * 4u));
        }
    }
}
"#;

/// Maximum elements sanitized in a single 1D dispatch (65535 groups * 64 threads).
pub(super) const SANITIZE_MOST: u32 = 65_535 * 64;

/// Splits `total` sanitized elements into `(done, count)` batches obeying the
/// 1D dispatch limit, `u32` shader byte-offset bounds, and 16-byte UAV alignment
/// on `g_dst` (`done * 12` is always a multiple of 48 -> 16 bytes).
pub(super) fn sanitize_chunks(total: u32, elem_src_bytes: u64) -> Vec<(u32, u32)> {
    if total == 0 {
        return Vec::new();
    }
    let raw_cap = (u64::from(u32::MAX) - 32) / elem_src_bytes.max(1);
    let u32_cap = u32::try_from(raw_cap).unwrap_or(SANITIZE_MOST).min(SANITIZE_MOST);
    let step = if u32_cap >= 64 {
        u32_cap & !63
    } else {
        u32_cap.max(4) & !3
    };
    let mut out = Vec::with_capacity((total.div_ceil(step)) as usize);
    let mut done = 0u32;
    while done < total {
        let count = (total - done).min(step);
        out.push((done, count));
        done += count;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_size_told_to_the_title_is_a_multiple_of_256() {
        for host in [0, 1, 8, 200, 256, 257, 0x1234_5678, 0x1_0000_0008] {
            let told = told_size(host);
            assert!(
                told >= host.max(256) && told.is_multiple_of(256) && told - host.max(256) < 256,
                "{host:#x} -> {told:#x}"
            );
            for kind in [0, 3] {
                assert_eq!(
                    postbuild_answer(kind, host),
                    PostbuildAnswer::Size(told),
                    "kind {kind}"
                );
            }
        }
        assert_eq!(
            postbuild_answer(0, told_size(1000)),
            PostbuildAnswer::Size(told_size(1000))
        );
        assert!(matches!(
            postbuild_answer(2, 0x1234),
            PostbuildAnswer::Host(_, 16)
        ));
        for kind in [1, 0x10, 7] {
            assert_eq!(postbuild_answer(kind, 0x1234), PostbuildAnswer::Skip);
        }
    }

    #[test]
    fn positions_not_finite_or_past_1e10_become_nan_and_others_stay() {
        assert_eq!(FAR_BITS, 1e10f32.to_bits(), "the bound is 1e10");
        let kept = [
            [0.0, -0.0, 1.0],
            [1e10, -1e10, 5e9],
            [f32::MIN_POSITIVE, -3.5, 123_456.78],
        ];
        for p in kept {
            assert_eq!(
                sane_position(p).map(f32::to_bits),
                p.map(f32::to_bits),
                "{p:?} kept as is"
            );
        }
        let far = f32::from_bits(FAR_BITS + 1);
        for p in [
            [f32::INFINITY, 0.0, 0.0],
            [0.0, f32::NEG_INFINITY, 0.0],
            [0.0, 0.0, f32::NAN],
            [far, 0.0, 0.0],
            [0.0, -far, 0.0],
            [1.0, 2.0, -3e38],
        ] {
            let s = sane_position(p);
            assert!(
                s.iter().all(|c| c.to_bits() == NAN_BITS),
                "{p:?} becomes NaN, got {s:?}"
            );
        }
    }

    #[test]
    fn triangles_naming_a_vertex_past_the_count_become_0_0_0_in_their_place() {
        assert_eq!(sane_triangle([0, 1, 2], 3), [0, 1, 2]);
        assert_eq!(sane_triangle([2, 2, 2], 3), [2, 2, 2]);
        assert_eq!(sane_triangle([0, 1, 3], 3), [0, 0, 0]);
        assert_eq!(sane_triangle([u32::MAX, 0, 1], 3), [0, 0, 0]);
        assert_eq!(sane_triangle([0, 0, 0], 0), [0, 0, 0]);
        let ib = [0u32, 1, 2, 7, 1, 2, 3, 4, 5];
        let out: Vec<[u32; 3]> = ib
            .chunks(3)
            .map(|t| sane_triangle([t[0], t[1], t[2]], 6))
            .collect();
        assert_eq!(out, [[0, 1, 2], [0, 0, 0], [3, 4, 5]]);
    }

    #[test]
    fn sanitize_hlsl_compiles_for_all_entry_points() {
        assert!(SANITIZE_HLSL.contains("0x501502F9u"));
        assert!(SANITIZE_HLSL.contains("0x7F800000u"));
        assert!(SANITIZE_HLSL.contains("0x7FC00000u"));
        assert!(SANITIZE_HLSL.contains("tri.x >= limit || tri.y >= limit || tri.z >= limit"));
        for entry in [
            windows::core::s!("clamp_ib"),
            windows::core::s!("copy_vb"),
            windows::core::s!("decode_quant24_vb"),
        ] {
            let code = crate::host::compile(SANITIZE_HLSL, entry, windows::core::s!("cs_5_1"));
            assert!(code.is_ok_and(|c| !c.is_empty()), "SANITIZE_HLSL compiles");
        }
        let pb_code = crate::host::compile(
            POSTBUILD_HLSL,
            windows::core::s!("write_postbuild"),
            windows::core::s!("cs_5_1"),
        );
        assert!(pb_code.is_ok_and(|c| !c.is_empty()), "POSTBUILD_HLSL compiles");
    }

    #[test]
    fn quant24_shadow_eligibility_enforces_alignment_and_full_range() {
        // Exact full coverage of `[vb_va - 0x20, vb_va + vbytes)` with 4-byte aligned VA and stride passes.
        assert!(quant24_shadow_eligible(0x2000, 100, 8, 0x1000, 0x2000, 0x8000_1FE0));
        assert!(quant24_shadow_eligible(0x1024, 16, 12, 0x1000, 0x34, 0x8000_1004));
        // Header at `vb_va - 0x20` starting before `sh_start` fails closed even when vertices fit.
        assert!(!quant24_shadow_eligible(0x1004, 16, 12, 0x1000, 0x100, 0x8000_0FE4));
        assert!(!quant24_shadow_eligible(0x101C, 16, 8, 0x1000, 0x100, 0x8000_0FFC));
        // `vb_va < 0x20` underflows header address and fails closed.
        assert!(!quant24_shadow_eligible(0x1C, 16, 8, 0, 0x100, 0x8000_0000));
        // Zero host VA or unaligned host VA fails closed to CPU decode.
        assert!(!quant24_shadow_eligible(0x2000, 100, 8, 0x1000, 0x2000, 0));
        assert!(!quant24_shadow_eligible(0x2002, 100, 8, 0x1000, 0x2000, 0x8000_1FE2));
        // Unaligned stride or stride < 8 fails closed.
        assert!(!quant24_shadow_eligible(0x2000, 100, 4, 0x1000, 0x2000, 0x8000_1FE0));
        assert!(!quant24_shadow_eligible(0x2000, 100, 10, 0x1000, 0x2000, 0x8000_1FE0));
        assert!(!quant24_shadow_eligible(0x2000, 100, 14, 0x1000, 0x2000, 0x8000_1FE0));
        // Shadow shorter by even 1 byte at the tail fails closed.
        assert!(!quant24_shadow_eligible(0x1024, 16, 8, 0x1000, 0x33, 0x8000_1004));
        // Zero vbytes, u32 offset overflow, or address overflow fails closed.
        assert!(!quant24_shadow_eligible(0x2000, 0, 8, 0x1000, 0x2000, 0x8000_1FE0));
        assert!(!quant24_shadow_eligible(
            0x2000,
            u64::from(u32::MAX),
            8,
            0x1000,
            u64::from(u32::MAX) + 0x2000,
            0x8000_1FE0,
        ));
        assert!(!quant24_shadow_eligible(u64::MAX - 4, 16, 8, 0, u64::MAX, 0x8000_0000));
    }

    #[test]
    fn quant24_root_params_pack_four_dwords_matching_hlsl_cbuffer() {
        let p = quant24_root_params(128, 12, 4, 0x24);
        assert_eq!(p, [128, 12, 4, 0x24]);
    }

    #[test]
    fn sanitize_chunks_split_large_inputs_with_aligned_offsets() {
        assert!(sanitize_chunks(0, 12).is_empty());
        assert_eq!(sanitize_chunks(100, 12), vec![(0, 100)]);
        let chunks = sanitize_chunks(SANITIZE_MOST + 17, 12);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0], (0, SANITIZE_MOST));
        assert_eq!(chunks[1], (SANITIZE_MOST, 17));
        for &(done, _) in &chunks {
            assert_eq!((u64::from(done) * 12) % 16, 0);
        }
    }

    #[test]
    fn read_geometries_copies_array_and_handles_null_pointers() {
        let g0 = XboxGeometryDesc {
            kind: 0,
            flags: 1,
            data: [0, 0x0001_0000_0002, 0x0004_0000_0003, 0x1000, 0x2000, 12],
        };
        let ptrs: [*const XboxGeometryDesc; 2] = [&raw const g0, std::ptr::null()];
        let inputs = XboxBuildInputs {
            kind: 1,
            flags: 0,
            num_descs: 2,
            descs_layout: 1,
            descs: ptrs.as_ptr() as u64,
        };
        let out = read_geometries(&inputs);
        assert_eq!(out.len(), 2);
        assert!(matches!(
            out[0],
            OwnedGeometry::Triangles {
                index_count: 3,
                vertex_count: 4,
                vertex_stride: 12,
                ..
            }
        ));
        assert!(matches!(
            out[1],
            OwnedGeometry::Triangles {
                vertex_count: 0,
                vertex_buffer: 0,
                ..
            }
        ));
    }

    #[test]
    fn read_geometries_snapshots_transform3x4_at_queue_time() {
        let mut matrix = [
            1.0f32.to_bits(),
            0,
            0,
            10.0f32.to_bits(),
            0,
            1.0f32.to_bits(),
            0,
            20.0f32.to_bits(),
            0,
            0,
            1.0f32.to_bits(),
            30.0f32.to_bits(),
        ];
        let g0 = XboxGeometryDesc {
            kind: 0,
            flags: 1,
            data: [
                matrix.as_ptr() as u64,
                57 | (2u64 << 32),
                3 | (4u64 << 32),
                0x2000,
                0x3000,
                12,
            ],
        };
        let ptrs: [*const XboxGeometryDesc; 1] = [&raw const g0];
        let inputs = XboxBuildInputs {
            kind: 1,
            flags: 0,
            num_descs: 1,
            descs_layout: 1,
            descs: ptrs.as_ptr() as u64,
        };
        let out = read_geometries(&inputs);
        // Simulate title reusing the transform buffer in a later frame.
        matrix.fill(0xDEAD_BEEF);
        let OwnedGeometry::Triangles { tx_copy, .. } = out[0] else {
            panic!("expected Triangles");
        };
        let snap = tx_copy.expect("transform3x4 should be snapshotted at queue time");
        assert_eq!(snap[3], 10.0f32.to_bits());
        assert_eq!(snap[7], 20.0f32.to_bits());
        assert_eq!(snap[11], 30.0f32.to_bits());
    }
}
