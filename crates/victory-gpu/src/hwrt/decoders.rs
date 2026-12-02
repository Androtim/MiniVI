//! Format decoders and caches for console-specific geometry representations:
//! - Compact meshlet index buffers (`IndexFormat == 53`, `R16_TYPELESS`)
//! - 24-24-16 quantized 3D position vertex buffers (`VertexFormat == 16`, `R32G32_FLOAT`)
//! - Page-safe virtual memory readability checks (`VirtualQuery` + `watch::materialize`)
//!
//! References: `TrustNo1-Coder/Darner` (`crates/darner-gpu/src/hwrt.rs`, GPL-3.0).

use std::collections::HashMap;
use std::ffi::c_void;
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

    /// Evicts entries keyed inside `[lo, hi)` when title memory is freed or unmapped.
    pub(super) fn forget(&mut self, lo: u64, hi: u64) -> Vec<T> {
        self.generation = self.generation.wrapping_add(1);
        self.entries
            .extract_if(|&(va, ..), _| lo <= va && va < hi)
            .map(|(_, entry)| {
                self.bytes -= entry.bytes;
                entry.value
            })
            .collect()
    }
}

/// Returns how many contiguous committed, CPU-readable bytes exist starting at `addr`
/// (capped at `max_bytes`), materializing lazy placeholder views first.
pub(super) fn readable_len(addr: u64, max_bytes: u64) -> u64 {
    #[repr(C)]
    #[derive(Default)]
    struct MemBasicInfo {
        base_address: usize,
        allocation_base: usize,
        allocation_protect: u32,
        partition_id: u16,
        _pad: u16,
        region_size: usize,
        state: u32,
        protect: u32,
        ty: u32,
        _pad2: u32,
    }
    unsafe extern "system" {
        fn VirtualQuery(
            address: *const c_void,
            buffer: *mut MemBasicInfo,
            length: usize,
        ) -> usize;
    }
    const MEM_COMMIT: u32 = 0x1000;
    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_GUARD: u32 = 0x100;

    if addr == 0 || max_bytes == 0 {
        return 0;
    }
    crate::watch::materialize(addr as usize, max_bytes as usize);
    let mut cur = addr;
    let end = addr.saturating_add(max_bytes);
    while cur < end {
        let mut mbi = MemBasicInfo::default();
        // SAFETY: plain `VirtualQuery` inspection of virtual address range.
        let got = unsafe { VirtualQuery(cur as *const c_void, &mut mbi, size_of::<MemBasicInfo>()) };
        if got == 0 || mbi.state != MEM_COMMIT {
            break;
        }
        if (mbi.protect & 0xFF) == PAGE_NOACCESS || (mbi.protect & PAGE_GUARD) != 0 {
            break;
        }
        let next = (mbi.base_address as u64).saturating_add(mbi.region_size as u64);
        if next <= cur {
            break;
        }
        cur = next.min(end);
    }
    cur.saturating_sub(addr)
}

/// Returns `true` when `[addr, addr + len)` is non-empty and backed by committed readable pages.
pub(super) fn title_readable(addr: u64, len: u64) -> bool {
    len > 0 && readable_len(addr, len) >= len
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
    if ib == 0 || req_tris == 0 || vertex_count == 0 || !title_readable(ib, 12) {
        return None;
    }
    // SAFETY: `title_readable(ib, 12)` verified 12 readable bytes at `ib`.
    let (w0, w1) = unsafe {
        let p = ib as *const u32;
        (p.read_unaligned(), p.add(1).read_unaligned())
    };
    let num_meshlets = w0 & 0x1_FFFF;
    let num_packed_tris = w1;
    let tris = req_tris.min(num_packed_tris);
    if num_meshlets == 0 || tris == 0 {
        return None;
    }
    let packed_tris_off = 12u64.checked_add(u64::from(num_meshlets) * 16)?;
    let vertex_indices_off = packed_tris_off.checked_add(u64::from(num_packed_tris) * 4)?;
    if !title_readable(ib, vertex_indices_off) {
        return None;
    }
    let vi_addr = ib.checked_add(vertex_indices_off)?;
    let max_vi_u16s = readable_len(vi_addr, (0x1_FFFF + 0x7F + 1) * 2) / 2;
    if max_vi_u16s == 0 {
        return None;
    }

    let stage_off = align_stage(stage);
    stage.reserve((tris as usize) * 6);
    let base_ptr = ib as *const u8;
    let packed_ptr = (ib + packed_tris_off) as *const u32;
    let vi_ptr = vi_addr as *const u16;
    let mut bad_tris = 0u32;

    for t in 0..tris as usize {
        // SAFETY: `title_readable(ib, vertex_indices_off)` covers all packed tris.
        let packed = unsafe { packed_ptr.add(t).read_unaligned() };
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
        // SAFETY: `meshlet_id < num_meshlets` is inside `[12, packed_tris_off)`.
        let (m0, m1) = unsafe {
            let mp = base_ptr.add(m_off).cast::<u32>();
            (mp.read_unaligned(), mp.add(1).read_unaligned())
        };
        let base_vi = ((m0 << 2) & 0x1_0000) | (m1 & 0xFFFF);
        let max_loc = i0_loc.max(i1_loc).max(i2_loc);
        if u64::from(base_vi + max_loc) >= max_vi_u16s {
            bad_tris += 1;
            stage.extend_from_slice(&[0u8; 6]);
            continue;
        }
        // SAFETY: `base_vi + max_loc < max_vi_u16s` verified by `readable_len`.
        let (mut v0, v1, mut v2) = unsafe {
            (
                vi_ptr.add((base_vi + i0_loc) as usize).read_unaligned(),
                vi_ptr.add((base_vi + i1_loc) as usize).read_unaligned(),
                vi_ptr.add((base_vi + i2_loc) as usize).read_unaligned(),
            )
        };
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
    if vb_va < 0x20 || vcount == 0 || !title_readable(vb_va - 0x20, 0x20) {
        return None;
    }
    let vbytes = u64::from(vcount.saturating_sub(1))
        .checked_mul(actual_stride)?
        .checked_add(8)?;
    if !title_readable(vb_va, vbytes) {
        return None;
    }
    // SAFETY: `title_readable(vb_va - 0x20, 0x20)` verified header readability.
    let (bias, swizzle, scale) = unsafe {
        let h = (vb_va - 0x20) as *const u32;
        (
            [
                f32::from_bits(h.read_unaligned()),
                f32::from_bits(h.add(1).read_unaligned()),
                f32::from_bits(h.add(2).read_unaligned()),
            ],
            h.add(3).read_unaligned(),
            [
                f32::from_bits(h.add(4).read_unaligned()),
                f32::from_bits(h.add(5).read_unaligned()),
                f32::from_bits(h.add(6).read_unaligned()),
            ],
        )
    };
    if !bias.iter().all(|f| f.is_finite()) || !scale.iter().all(|f| f.is_finite()) {
        return None;
    }

    let stage_off = align_stage(stage);
    stage.reserve((vcount as usize) * 12);
    let mut first_pos = [0.0f32; 3];
    for i in 0..vcount as usize {
        // SAFETY: `title_readable(vb_va, vbytes)` verified vertex array readability.
        let (w0, w1) = unsafe {
            let p = (vb_va + (i as u64) * actual_stride) as *const u32;
            (p.read_unaligned(), p.add(1).read_unaligned())
        };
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
    fn readable_len_reads_committed_buffer_and_stops_at_null() {
        let buf = vec![0xA5u8; 256];
        assert_eq!(readable_len(0, 64), 0);
        assert_eq!(readable_len(buf.as_ptr() as u64, 0), 0);
        assert_eq!(readable_len(buf.as_ptr() as u64, 128), 128);
        assert!(title_readable(buf.as_ptr() as u64, 256));
        assert!(!title_readable(0, 16));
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
        assert_eq!(cache.forget(64, 128), [1]);
        assert_eq!(cache.bytes, 0);
        assert_eq!(cache.insert(key, 2, allocation, 2, generation), [2]);
        assert_eq!(
            cache.insert(key, 3, 3 * allocation, 2, cache.generation),
            [3]
        );
        assert!(cache.get(&key, 2).is_none());
        assert_eq!(cache.bytes, 0);
    }
}
