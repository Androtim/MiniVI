//! Format decoders and caches for console-specific geometry representations:
//! - Compact meshlet index buffers (`IndexFormat == 53`, `R16_TYPELESS`)
//! - 24-24-16 quantized 3D position vertex buffers (`VertexFormat == 16`, `R32G32_FLOAT`)
//! - Page-safe virtual memory readability checks (`VirtualQuery` + `watch::materialize`)
//!
//! References: `TrustNo1-Coder/Darner` (`crates/darner-gpu/src/hwrt.rs`, GPL-3.0).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::retire_resource;

use super::sanitize::{align_stage, sane_position, sane_triangle};

/// Default committed upload budget for cached decoded meshlet index buffers (256 MiB).
pub(super) const MESHLET_CACHE_BYTES: u64 = 256 << 20;

/// Cache key `(aligned_ib_va, icount, vertex_count, flip_winding)` for dynamic meshlet IBs.
pub(super) type MeshletKey = (u64, u32, u32, bool);

/// Cached GPU upload buffer containing decoded standard `DXGI_FORMAT_R16_UINT` indices.
pub(super) struct DecodedIb {
    pub(super) buffer: ID3D12Resource,
    pub(super) gpu_va: u64,
    pub(super) icount: u32,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for DecodedIb {}
// SAFETY: as above.
unsafe impl Sync for DecodedIb {}

impl Drop for DecodedIb {
    fn drop(&mut self) {
        retire_resource(self.buffer.clone());
    }
}

pub(super) struct MeshletCacheEntry<T> {
    pub(super) value: T,
    pub(super) bytes: u64,
    used_at: AtomicU64,
}

/// Bounded LRU-by-frame cache for decoded meshlet index buffers.
pub(super) struct MeshletCache<T> {
    pub(super) entries: HashMap<MeshletKey, MeshletCacheEntry<T>>,
    pub(super) bytes: u64,
    limit: u64,
    pub(super) generation: u64,
}

impl<T> MeshletCache<T> {
    pub(super) fn new(limit: u64) -> Self {
        Self {
            entries: HashMap::new(),
            bytes: 0,
            limit,
            generation: 0,
        }
    }

    pub(super) fn get(&self, key: &MeshletKey, frame: u64) -> Option<&T> {
        let entry = self.entries.get(key)?;
        entry.used_at.fetch_max(frame, Ordering::Relaxed);
        Some(&entry.value)
    }

    /// Inserts `value` (`bytes`) into the cache and returns displaced/rejected entries to retire
    /// outside the cache lock.
    pub(super) fn insert(
        &mut self,
        key: MeshletKey,
        value: T,
        bytes: u64,
        frame: u64,
        generation: u64,
    ) -> Vec<T> {
        debug_assert!(!self.entries.contains_key(&key));
        if bytes > self.limit || generation != self.generation {
            return vec![value];
        }
        let mut retired = Vec::new();
        if self.bytes > self.limit - bytes {
            let target = (self.limit - self.limit / 4).min(self.limit - bytes);
            let mut oldest: Vec<_> = self
                .entries
                .iter()
                .filter_map(|(&key, entry)| {
                    let used_at = entry.used_at.load(Ordering::Relaxed);
                    (used_at < frame).then_some((used_at, key))
                })
                .collect();
            oldest.sort_unstable();
            for (_, key) in oldest {
                if self.bytes <= target {
                    break;
                }
                if let Some(entry) = self.entries.remove(&key) {
                    self.bytes -= entry.bytes;
                    retired.push(entry.value);
                }
            }
            if self.bytes > self.limit - bytes {
                retired.push(value);
                return retired;
            }
        }
        self.bytes += bytes;
        self.entries.insert(
            key,
            MeshletCacheEntry {
                value,
                bytes,
                used_at: AtomicU64::new(frame),
            },
        );
        retired
    }

    /// Evicts entries whose VA satisfies `gone` when title memory is freed or unmapped.
    ///
    /// Ported from `TrustNo1/Darner` (`GPL-3.0`, `https://git.gtahub.st/TrustNo1/Darner`),
    /// commit `775a0c7` (PR #92).
    pub(super) fn forget(&mut self, gone: impl Fn(u64) -> bool) -> Vec<T> {
        self.generation = self.generation.wrapping_add(1);
        self.entries
            .extract_if(|&(va, ..), _| gone(va))
            .map(|(_, entry)| {
                self.bytes -= entry.bytes;
                entry.value
            })
            .collect()
    }
}

fn le_u16(bytes: &[u8], byte_off: usize) -> Option<u16> {
    let slice = bytes.get(byte_off..byte_off + 2)?;
    Some(u16::from_le_bytes([slice[0], slice[1]]))
}

fn le_u32(bytes: &[u8], byte_off: usize) -> Option<u32> {
    let slice = bytes.get(byte_off..byte_off + 4)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

pub(super) const MAX_DECODE_READ_BYTES: usize = 64 << 20;

/// Allocates `bytes` zero-initialized bytes when bounded and memory is available,
/// returning `None` on oversized/untrusted counts instead of aborting on OOM.
pub(super) fn alloc_zeroed(bytes: usize) -> Option<Vec<u8>> {
    if bytes > MAX_DECODE_READ_BYTES {
        return None;
    }
    let mut out = Vec::new();
    out.try_reserve_exact(bytes).ok()?;
    out.resize(bytes, 0);
    Some(out)
}

fn try_reserve_stage(stage: &mut Vec<u8>, extra: usize) -> Option<()> {
    if extra > MAX_DECODE_READ_BYTES {
        return None;
    }
    stage.try_reserve(extra).ok()
}

/// Copies the longest readable contiguous prefix up to `max_bytes` from `addr`
/// via [`crate::host::read_into`] so later parsing runs on an owned buffer.
fn read_prefix_into(addr: u64, max_bytes: usize) -> Vec<u8> {
    if addr == 0 || max_bytes == 0 {
        return Vec::new();
    }
    let Some(mut out) = alloc_zeroed(max_bytes) else {
        return Vec::new();
    };
    if crate::host::read_into(addr as *const u8, &mut out) {
        return out;
    }
    const PAGE: usize = 4096;
    let mut done = 0usize;
    while done < max_bytes {
        let cur = (addr as usize).wrapping_add(done);
        let to_page_end = PAGE - (cur & (PAGE - 1));
        let chunk = (max_bytes - done).min(to_page_end);
        if !crate::host::read_into(cur as *const u8, &mut out[done..done + chunk]) {
            break;
        }
        done += chunk;
    }
    out.truncate(done);
    out
}

/// Decodes a console meshlet-compressed index buffer (`IndexFormat == 53`,
/// `DXGI_FORMAT_R16_TYPELESS`) into standard `DXGI_FORMAT_R16_UINT` triangle indices
/// appended into `stage`. Out-of-range triangles become `0,0,0` in place.
///
/// Header layout:
/// - `[0..4]`: `num_meshlets = w0 & 0x1FFFF`
/// - `[4..8]`: `num_packed_tris = w1`
/// - `[12 .. 12 + num_meshlets * 16]`: meshlet headers (`base_vi = ((m0 << 2) & 0x10000) | (m1 & 0xFFFF)`)
/// - `[packed_tris_off .. packed_tris_off + num_packed_tris * 4]`: `(i0:7, i1:7, i2:7, meshlet:11)`
/// - `[vertex_indices_off ..]`: `u16` local vertex indices
pub(super) fn decode_title_meshlet_ib(
    ib_va: u64,
    icount: u32,
    vertex_count: u32,
    flip_winding: bool,
    stage: &mut Vec<u8>,
) -> Option<(u64, u32)> {
    let ib = ib_va & !3;
    let req_tris = icount / 3;
    if ib == 0 || req_tris == 0 || vertex_count == 0 {
        return None;
    }
    let mut hdr = [0u8; 12];
    if !crate::host::read_into(ib as *const u8, &mut hdr) {
        return None;
    }
    let w0 = le_u32(&hdr, 0)?;
    let w1 = le_u32(&hdr, 4)?;
    let num_meshlets = w0 & 0x1_FFFF;
    let num_packed_tris = w1;
    let tris = req_tris.min(num_packed_tris);
    if num_meshlets == 0 || tris == 0 {
        return None;
    }
    let packed_tris_off = 12usize.checked_add((num_meshlets as usize).checked_mul(16)?)?;
    let vertex_indices_off =
        packed_tris_off.checked_add((num_packed_tris as usize).checked_mul(4)?)?;
    let mut header_and_tris = alloc_zeroed(vertex_indices_off)?;
    if !crate::host::read_into(ib as *const u8, &mut header_and_tris) {
        return None;
    }

    const MAX_VI_U16S: u32 = 0x1_FFFF + 0x7F + 1;
    let mut needed_u16s = 0u32;
    for t in 0..tris as usize {
        let packed = le_u32(&header_and_tris, packed_tris_off + t * 4)?;
        let max_loc = (packed & 0x7F)
            .max((packed >> 7) & 0x7F)
            .max((packed >> 14) & 0x7F);
        let meshlet_id = (packed >> 21) & 0x7FF;
        if meshlet_id >= num_meshlets {
            continue;
        }
        let m_off = 12usize + (meshlet_id as usize) * 16;
        let m0 = le_u32(&header_and_tris, m_off)?;
        let m1 = le_u32(&header_and_tris, m_off + 4)?;
        let base_vi = ((m0 << 2) & 0x1_0000) | (m1 & 0xFFFF);
        let end = base_vi.saturating_add(max_loc).saturating_add(1).min(MAX_VI_U16S);
        needed_u16s = needed_u16s.max(end);
    }
    let vi_addr = ib.checked_add(vertex_indices_off as u64)?;
    let vi_bytes = read_prefix_into(vi_addr, (needed_u16s as usize).checked_mul(2)?);
    let max_vi_u16s = (vi_bytes.len() / 2) as u32;
    if max_vi_u16s == 0 {
        return None;
    }

    let stage_bytes = (tris as usize).checked_mul(6)?;
    try_reserve_stage(stage, stage_bytes)?;
    let stage_off = align_stage(stage);
    let mut bad_tris = 0u32;

    for t in 0..tris as usize {
        let packed = le_u32(&header_and_tris, packed_tris_off + t * 4)?;
        let i0_loc = packed & 0x7F;
        let i1_loc = (packed >> 7) & 0x7F;
        let i2_loc = (packed >> 14) & 0x7F;
        let meshlet_id = (packed >> 21) & 0x7FF;
        if meshlet_id >= num_meshlets {
            bad_tris += 1;
            stage.extend_from_slice(&[0u8; 6]);
            continue;
        }
        let m_off = 12usize + (meshlet_id as usize) * 16;
        let m0 = le_u32(&header_and_tris, m_off)?;
        let m1 = le_u32(&header_and_tris, m_off + 4)?;
        let base_vi = ((m0 << 2) & 0x1_0000) | (m1 & 0xFFFF);
        let max_loc = i0_loc.max(i1_loc).max(i2_loc);
        if base_vi + max_loc >= max_vi_u16s {
            bad_tris += 1;
            stage.extend_from_slice(&[0u8; 6]);
            continue;
        }
        let mut v0 = le_u16(&vi_bytes, ((base_vi + i0_loc) as usize) * 2)?;
        let v1 = le_u16(&vi_bytes, ((base_vi + i1_loc) as usize) * 2)?;
        let mut v2 = le_u16(&vi_bytes, ((base_vi + i2_loc) as usize) * 2)?;
        if flip_winding {
            std::mem::swap(&mut v0, &mut v2);
        }
        let tri = [u32::from(v0), u32::from(v1), u32::from(v2)];
        if sane_triangle(tri, vertex_count) != tri {
            bad_tris += 1;
            stage.extend_from_slice(&[0u8; 6]);
            continue;
        }
        stage.extend_from_slice(&v0.to_le_bytes());
        stage.extend_from_slice(&v1.to_le_bytes());
        stage.extend_from_slice(&v2.to_le_bytes());
    }
    if bad_tris > 0 {
        static BAD_MESHLET: AtomicU64 = AtomicU64::new(0);
        if BAD_MESHLET.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::warn!(
                ib = format_args!("{ib_va:#x}"),
                tris,
                bad_tris,
                num_meshlets,
                vertex_count,
                "hwrt: meshlet IB had out-of-range triangles (degenerated)"
            );
        }
    }
    Some((stage_off, tris * 3))
}

/// Decodes a console 24-24-16 quantized 3D vertex buffer (`VertexFormat == 16`,
/// `DXGI_FORMAT_R32G32_FLOAT`, 8 bytes/vertex) into `DXGI_FORMAT_R32G32B32_FLOAT`
/// (`stride = 12`) appended into `stage`.
///
/// The 32-byte quantization header sits at `vb_va - 0x20`:
/// - `vb - 0x20`: `bias: [f32; 3]`, `swizzle: u32`
/// - `vb - 0x10`: `scale: [f32; 3]`
pub(super) fn decode_title_quant24_vb(
    vb_va: u64,
    vcount: u32,
    stride: u64,
    stage: &mut Vec<u8>,
) -> Option<(u64, [f32; 3], [f32; 3], u32, [f32; 3])> {
    let actual_stride = (stride & 0x7FFF).max(8);
    if vb_va < 0x20 || vcount == 0 {
        return None;
    }
    let vbytes = usize::try_from(
        u64::from(vcount.saturating_sub(1))
            .checked_mul(actual_stride)?
            .checked_add(8)?,
    )
    .ok()?;
    let mut hdr = [0u8; 32];
    if !crate::host::read_into((vb_va - 0x20) as *const u8, &mut hdr) {
        return None;
    }
    let mut vb_bytes = alloc_zeroed(vbytes)?;
    if !crate::host::read_into(vb_va as *const u8, &mut vb_bytes) {
        return None;
    }
    let bias = [
        f32::from_bits(le_u32(&hdr, 0)?),
        f32::from_bits(le_u32(&hdr, 4)?),
        f32::from_bits(le_u32(&hdr, 8)?),
    ];
    let swizzle = le_u32(&hdr, 12)?;
    let scale = [
        f32::from_bits(le_u32(&hdr, 16)?),
        f32::from_bits(le_u32(&hdr, 20)?),
        f32::from_bits(le_u32(&hdr, 24)?),
    ];
    if !bias.iter().all(|f| f.is_finite()) || !scale.iter().all(|f| f.is_finite()) {
        return None;
    }

    let stage_bytes = (vcount as usize).checked_mul(12)?;
    try_reserve_stage(stage, stage_bytes)?;
    let stage_off = align_stage(stage);
    let mut first_pos = [0.0f32; 3];
    let stride_usize = actual_stride as usize;
    for i in 0..vcount as usize {
        let off = i * stride_usize;
        let w0 = le_u32(&vb_bytes, off)?;
        let w1 = le_u32(&vb_bytes, off + 4)?;
        let q0 = w0 >> 8;
        let q1 = ((w1 & 0xFFFF) << 8) | (w0 & 0xFF);
        let q2 = w1 >> 16;
        let a = scale[0].mul_add(q0 as f32, bias[0]);
        let b = scale[1].mul_add(q1 as f32, bias[1]);
        let c = scale[2].mul_add(q2 as f32, bias[2]);
        let pos = sane_position(match swizzle {
            0 => [c, b, a],
            1 => [b, c, a],
            _ => [a, b, c],
        });
        if i == 0 {
            first_pos = pos;
        }
        stage.extend_from_slice(&pos[0].to_le_bytes());
        stage.extend_from_slice(&pos[1].to_le_bytes());
        stage.extend_from_slice(&pos[2].to_le_bytes());
    }
    Some((stage_off, bias, scale, swizzle, first_pos))
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::sanitize::NAN_BITS;

    #[test]
    fn decoders_reject_null_addresses_without_faulting() {
        let mut stage = Vec::new();
        assert!(decode_title_meshlet_ib(0, 6, 5, false, &mut stage).is_none());
        assert!(decode_title_meshlet_ib(0x1000, 6, 5, false, &mut stage).is_none());
        assert!(decode_title_quant24_vb(0, 1, 8, &mut stage).is_none());
        assert!(decode_title_quant24_vb(0x1020, 1, 8, &mut stage).is_none());
        assert!(stage.is_empty());
    }

    #[test]
    fn decode_meshlet_ib_unpacks_triangles_and_degenerates_oob_and_flips_winding() {
        let pack_tri = |i0: u32, i1: u32, i2: u32, meshlet: u32| -> u32 {
            (i0 & 0x7F) | ((i1 & 0x7F) << 7) | ((i2 & 0x7F) << 14) | ((meshlet & 0x7FF) << 21)
        };
        let mut blob = Vec::<u32>::new();
        // Header: w0 = num_meshlets (1), w1 = num_packed_tris (2), w2 = 0.
        blob.extend_from_slice(&[1, 2, 0]);
        // Meshlet[0]: m0 = 0, m1 = 2 (base_vi = 2).
        blob.extend_from_slice(&[0, 2, 0, 0]);
        blob.push(pack_tri(0, 1, 2, 0));
        blob.push(pack_tri(0, 1, 3, 0));

        // Flip winding case: indices [1, 2, 4] and [1, 2, 3] become [4, 2, 1] and [3, 2, 1].
        let mut flipped_bytes: Vec<u8> = blob.iter().flat_map(|w| w.to_le_bytes()).collect();
        for v in [9u16, 9, 1, 2, 4, 3] {
            flipped_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut stage_flipped = vec![0xAAu8; 1];
        let (off, count) =
            decode_title_meshlet_ib(flipped_bytes.as_ptr() as u64, 6, 5, true, &mut stage_flipped)
                .unwrap();
        assert_eq!(off, 16);
        assert_eq!(count, 6);
        let out: Vec<u16> = stage_flipped[off as usize..]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(out, [4, 2, 1, 3, 2, 1]);

        // Out-of-range vertex index (7 >= 5) degenerates triangle in place to [0, 0, 0].
        let mut oob_bytes: Vec<u8> = blob.iter().flat_map(|w| w.to_le_bytes()).collect();
        for v in [9u16, 9, 1, 2, 4, 7] {
            oob_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut stage_oob = Vec::new();
        let (off3, count3) =
            decode_title_meshlet_ib(oob_bytes.as_ptr() as u64, 6, 5, false, &mut stage_oob)
                .unwrap();
        let out3: Vec<u16> = stage_oob[off3 as usize..]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(count3, 6);
        assert_eq!(out3, [1, 2, 4, 0, 0, 0]);
    }

    #[test]
    fn decode_quant24_vb_unpacks_header_swizzles_and_sanitizes_far() {
        // 32-byte header followed by 2 packed vertices (8 bytes each).
        let mut words = Vec::<u32>::new();
        // bias = [1.0, 2.0, 3.0], swizzle = 2 ([a, b, c])
        words.extend_from_slice(&[
            1.0f32.to_bits(),
            2.0f32.to_bits(),
            3.0f32.to_bits(),
            2,
        ]);
        // scale = [1.0, 2.0, 4.0], pad
        words.extend_from_slice(&[
            1.0f32.to_bits(),
            2.0f32.to_bits(),
            4.0f32.to_bits(),
            0,
        ]);
        // vertex 0: q0 = 10, q1 = 20, q2 = 30
        // w0 = (q0 << 8) | (q1 & 0xFF) = (10 << 8) | 20
        // w1 = (q2 << 16) | (q1 >> 8) = (30 << 16) | 0
        words.push((10 << 8) | 20);
        words.push(30 << 16);
        // vertex 1 with q0 large when huge scale not applied -> let's keep second valid and check swizzle=0 separately
        words.push((1 << 8) | 2);
        words.push(3 << 16);

        let base = words.as_ptr() as u64;
        let vb_va = base + 0x20;
        let mut stage = vec![0u8; 5];
        let (off, bias, scale, swizzle, first) =
            decode_title_quant24_vb(vb_va, 2, 8, &mut stage).unwrap();
        assert_eq!(off, 16);
        assert_eq!(bias, [1.0, 2.0, 3.0]);
        assert_eq!(scale, [1.0, 2.0, 4.0]);
        assert_eq!(swizzle, 2);
        assert_eq!(first, [11.0, 42.0, 123.0]);

        // Huge scale causes sane_position to replace coordinates with quiet NaN.
        words[4] = 1e10f32.to_bits();
        let mut stage2 = Vec::new();
        let (off2, _, _, _, first2) =
            decode_title_quant24_vb(vb_va, 1, 8, &mut stage2).unwrap();
        assert_eq!(off2, 0);
        assert!(first2.iter().all(|c| c.to_bits() == NAN_BITS));
    }

    #[test]
    fn the_meshlet_cache_releases_cold_buffers_and_keeps_hot_ones() {
        let allocation = 64 << 10;
        let mut cache = MeshletCache::new(4 * allocation);
        let generation = cache.generation;
        let key = |va| (va, 3, 3, false);
        for i in 1..=4 {
            assert!(cache.insert(key(i), i, allocation, i, generation).is_empty());
        }
        assert_eq!(cache.get(&key(1), 5), Some(&1));
        assert_eq!(cache.insert(key(5), 5, allocation, 5, generation), [2]);
        assert!(cache.get(&key(2), 5).is_none());
        assert_eq!(cache.get(&key(1), 5), Some(&1));
        assert_eq!(cache.get(&key(3), 5), Some(&3));
        assert_eq!(cache.get(&key(4), 5), Some(&4));
        assert_eq!(cache.insert(key(6), 6, allocation, 5, generation), [6]);
        assert!(cache.get(&key(6), 5).is_none());
        assert_eq!(cache.bytes, 4 * allocation);
    }

    #[test]
    fn the_meshlet_cache_releases_freed_ranges_and_skips_unusable_misses() {
        let allocation = 64 << 10;
        let mut cache = MeshletCache::new(2 * allocation);
        let key = (64, 3, 3, false);
        let generation = cache.generation;
        assert!(cache.insert(key, 1, allocation, 1, generation).is_empty());
        assert_eq!(cache.forget(|va| (64..128).contains(&va)), [1]);
        assert_eq!(cache.bytes, 0);
        assert_eq!(cache.insert(key, 2, allocation, 2, generation), [2]);
        assert_eq!(
            cache.insert(key, 3, 3 * allocation, 2, cache.generation),
            [3]
        );
        assert!(cache.get(&key, 2).is_none());
        assert_eq!(cache.bytes, 0);
    }

    #[test]
    fn decode_allocations_are_bounded_against_oom_aborts() {
        assert!(alloc_zeroed(0).is_some());
        assert!(alloc_zeroed(MAX_DECODE_READ_BYTES + 1).is_none());
        assert!(alloc_zeroed(usize::MAX).is_none());
        let mut stage = Vec::new();
        assert!(try_reserve_stage(&mut stage, MAX_DECODE_READ_BYTES + 1).is_none());
        assert!(try_reserve_stage(&mut stage, usize::MAX).is_none());
        // Extreme vertex count must cleanly return None before allocating staging.
        assert!(decode_title_quant24_vb(0x1000, u32::MAX, 8, &mut stage).is_none());
        assert!(read_prefix_into(0x1000, usize::MAX).is_empty());
    }
}
