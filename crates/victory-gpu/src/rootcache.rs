//! Per-command-list cache of host D3D12 root bindings and input-assembler state
//! (`VICTORY_STATE_CACHE=0`: emit every binding call unconditionally).
//!
//! Draws and dispatches often re-bind the same pipeline, root signature,
//! descriptor tables, root buffer addresses, constant words, and vertex/index
//! buffers across consecutive calls on one open host list. Eliding redundant
//! host `Set*Root*` and `IASet*` calls cuts command-recording CPU overhead
//! while preserving exact host D3D12 command-list state.

use windows::Win32::Graphics::Direct3D12::{D3D12_INDEX_BUFFER_VIEW, D3D12_VERTEX_BUFFER_VIEW};

/// Maximum root parameter slots tracked inline per pipeline stage side
/// (D3D12 caps a root signature at 64 DWORDs total cost).
const MAX_ROOT_PARAMS: usize = 64;

/// Maximum root constant DWORDs cached inline per pipeline stage side.
const MAX_CONST_DWORDS: usize = 64;

/// Maximum input-assembler vertex buffer slots tracked by D3D12.
const MAX_VERTEX_SLOTS: usize = 32;

/// Whether redundant host root and input-assembler calls are elided
/// (`VICTORY_STATE_CACHE=0`: disable caching and emit every call).
pub(crate) fn enabled() -> bool {
    crate::toggled!("VICTORY_STATE_CACHE")
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum RootEntry {
    #[default]
    Empty,
    Cbv(u64),
    Srv(u64),
    Uav(u64),
    Table(u64),
    Constants {
        offset: u16,
        len: u16,
    },
    Uncached,
}

#[derive(Clone, Copy)]
struct RootSide {
    entries: [RootEntry; MAX_ROOT_PARAMS],
    constants: [u32; MAX_CONST_DWORDS],
    const_used: u16,
}

impl Default for RootSide {
    fn default() -> Self {
        Self {
            entries: [RootEntry::Empty; MAX_ROOT_PARAMS],
            constants: [0; MAX_CONST_DWORDS],
            const_used: 0,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct CachedVertex {
    location: u64,
    size: u32,
    stride: u32,
}

impl From<&D3D12_VERTEX_BUFFER_VIEW> for CachedVertex {
    fn from(v: &D3D12_VERTEX_BUFFER_VIEW) -> Self {
        Self {
            location: v.BufferLocation,
            size: v.SizeInBytes,
            stride: v.StrideInBytes,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct CachedIndex {
    location: u64,
    size: u32,
    format: i32,
}

impl From<&D3D12_INDEX_BUFFER_VIEW> for CachedIndex {
    fn from(v: &D3D12_INDEX_BUFFER_VIEW) -> Self {
        Self {
            location: v.BufferLocation,
            size: v.SizeInBytes,
            format: v.Format.0,
        }
    }
}

/// Shadow of the host D3D12 command list's root arguments and input-assembler
/// bindings for one command recording.
#[derive(Clone, Copy, Default)]
pub(crate) struct StateCache {
    was_enabled: bool,
    /// `[0]`: graphics root slots, `[1]`: compute root slots.
    sides: [RootSide; 2],
    topology: Option<i32>,
    vertex: [Option<CachedVertex>; MAX_VERTEX_SLOTS],
    index: Option<CachedIndex>,
}

impl StateCache {
    /// Checks `enabled()` and clears stale entries if diagnostics A/B toggled
    /// the cache off after prior recordings.
    fn active(&mut self) -> bool {
        if enabled() {
            self.was_enabled = true;
            true
        } else {
            if self.was_enabled {
                self.invalidate_all();
                self.was_enabled = false;
            }
            false
        }
    }

    /// Discards all cached host bindings (after list reset, cut, or external work).
    pub(crate) fn invalidate_all(&mut self) {
        self.sides = [RootSide::default(); 2];
        self.topology = None;
        self.vertex = [None; MAX_VERTEX_SLOTS];
        self.index = None;
    }

    /// Discards cached root slots on the graphics (`compute == false`) or
    /// compute (`compute == true`) side (e.g. after `Set*RootSignature`,
    /// `SetDescriptorHeaps`, or internal compute passes).
    pub(crate) fn invalidate_root(&mut self, compute: bool) {
        self.sides[usize::from(compute)] = RootSide::default();
    }

    /// Discards one cached vertex buffer slot after internal host-only substitution.
    pub(crate) fn invalidate_vertex(&mut self, slot: usize) {
        if let Some(entry) = self.vertex.get_mut(slot) {
            *entry = None;
        }
    }

    /// Returns `true` if `IASetPrimitiveTopology(host_topology)` must be emitted.
    pub(crate) fn set_topology(&mut self, host_topology: i32) -> bool {
        if !self.active() {
            return true;
        }
        if self.topology == Some(host_topology) {
            return false;
        }
        self.topology = Some(host_topology);
        true
    }

    fn set_entry(&mut self, compute: bool, param: u32, entry: RootEntry) -> bool {
        if !self.active() {
            return true;
        }
        let Some(slot) = self.sides[usize::from(compute)].entries.get_mut(param as usize) else {
            return true;
        };
        if *slot == entry {
            return false;
        }
        *slot = entry;
        true
    }

    /// Returns `true` if `Set{Graphics,Compute}RootConstantBufferView` must be emitted.
    pub(crate) fn set_cbv(&mut self, compute: bool, param: u32, gpu: u64) -> bool {
        self.set_entry(compute, param, RootEntry::Cbv(gpu))
    }

    /// Returns `true` if `Set{Graphics,Compute}RootShaderResourceView` must be emitted.
    pub(crate) fn set_srv(&mut self, compute: bool, param: u32, gpu: u64) -> bool {
        self.set_entry(compute, param, RootEntry::Srv(gpu))
    }

    /// Returns `true` if `Set{Graphics,Compute}RootUnorderedAccessView` must be emitted.
    pub(crate) fn set_uav(&mut self, compute: bool, param: u32, gpu: u64) -> bool {
        self.set_entry(compute, param, RootEntry::Uav(gpu))
    }

    /// Returns `true` if `Set{Graphics,Compute}RootDescriptorTable` must be emitted.
    pub(crate) fn set_table(&mut self, compute: bool, param: u32, handle: u64) -> bool {
        self.set_entry(compute, param, RootEntry::Table(handle))
    }

    /// Returns `true` if `Set{Graphics,Compute}Root32BitConstants(..., 0)` must be emitted.
    pub(crate) fn set_constants(&mut self, compute: bool, param: u32, values: &[u32]) -> bool {
        if !self.active() {
            return true;
        }
        let side = &mut self.sides[usize::from(compute)];
        let Some(slot) = side.entries.get_mut(param as usize) else {
            return true;
        };
        match *slot {
            RootEntry::Constants { offset, len } if usize::from(len) == values.len() => {
                let start = usize::from(offset);
                let dst = &mut side.constants[start..start + values.len()];
                if dst == values {
                    return false;
                }
                dst.copy_from_slice(values);
                true
            }
            RootEntry::Empty => {
                let start = usize::from(side.const_used);
                if start + values.len() <= MAX_CONST_DWORDS {
                    side.constants[start..start + values.len()].copy_from_slice(values);
                    side.const_used = (start + values.len()) as u16;
                    *slot = RootEntry::Constants {
                        offset: start as u16,
                        len: values.len() as u16,
                    };
                } else {
                    *slot = RootEntry::Uncached;
                }
                true
            }
            _ => {
                *slot = RootEntry::Uncached;
                true
            }
        }
    }

    /// Returns `true` if a single-dword `Set{Graphics,Compute}Root32BitConstant`
    /// update at `(param, word)` must be emitted.
    pub(crate) fn set_constant_word(
        &mut self,
        compute: bool,
        param: u32,
        word: u32,
        value: u32,
    ) -> bool {
        if !self.active() {
            return true;
        }
        let side = &mut self.sides[usize::from(compute)];
        let Some(slot) = side.entries.get_mut(param as usize) else {
            return true;
        };
        if let RootEntry::Constants { offset, len } = *slot
            && word < u32::from(len)
        {
            let dst = &mut side.constants[usize::from(offset) + word as usize];
            if *dst == value {
                return false;
            }
            *dst = value;
            return true;
        }
        *slot = RootEntry::Uncached;
        true
    }

    /// Compares `views` starting at `start` against cached vertex buffer slots
    /// and returns the minimal contiguous index range in `views` to pass to
    /// `IASetVertexBuffers(start + range.start as u32, Some(&views[range]))`, or
    /// `None` if every slot already matches.
    pub(crate) fn set_vertex_buffers(
        &mut self,
        start: u32,
        views: &[D3D12_VERTEX_BUFFER_VIEW],
    ) -> Option<std::ops::Range<usize>> {
        if views.is_empty() {
            return None;
        }
        if !self.active() || start as usize + views.len() > self.vertex.len() {
            return Some(0..views.len());
        }
        let base = start as usize;
        let mut first = None;
        let mut last = 0;
        for (i, view) in views.iter().enumerate() {
            let cand = CachedVertex::from(view);
            if self.vertex[base + i] != Some(cand) {
                first.get_or_insert(i);
                last = i;
            }
        }
        let first = first?;
        for (i, view) in views.iter().enumerate().take(last + 1).skip(first) {
            self.vertex[base + i] = Some(CachedVertex::from(view));
        }
        Some(first..last + 1)
    }

    /// Returns `true` if `IASetIndexBuffer` must be emitted.
    pub(crate) fn set_index_buffer(&mut self, view: &D3D12_INDEX_BUFFER_VIEW) -> bool {
        if !self.active() {
            return true;
        }
        let cand = CachedIndex::from(view);
        if self.index == Some(cand) {
            return false;
        }
        self.index = Some(cand);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

    fn vb(location: u64, size: u32, stride: u32) -> D3D12_VERTEX_BUFFER_VIEW {
        D3D12_VERTEX_BUFFER_VIEW {
            BufferLocation: location,
            SizeInBytes: size,
            StrideInBytes: stride,
        }
    }

    fn ib(location: u64, size: u32, format: i32) -> D3D12_INDEX_BUFFER_VIEW {
        D3D12_INDEX_BUFFER_VIEW {
            BufferLocation: location,
            SizeInBytes: size,
            Format: DXGI_FORMAT(format),
        }
    }

    #[test]
    fn caches_and_invalidates_root_descriptors_independently_by_side() {
        let mut cache = StateCache::default();
        assert!(cache.set_srv(false, 1, 0x1000));
        assert!(!cache.set_srv(false, 1, 0x1000));
        assert!(cache.set_srv(true, 1, 0x1000));
        assert!(!cache.set_srv(true, 1, 0x1000));
        assert!(cache.set_cbv(false, 2, 0x2000));
        assert!(!cache.set_cbv(false, 2, 0x2000));
        assert!(cache.set_uav(true, 3, 0x3000));
        assert!(!cache.set_uav(true, 3, 0x3000));
        assert!(cache.set_table(false, 4, 0x4000));
        assert!(!cache.set_table(false, 4, 0x4000));
        // Changing entry kind in same slot triggers re-emit.
        assert!(cache.set_table(false, 1, 0x1000));

        // Invalidating compute leaves graphics intact.
        cache.invalidate_root(true);
        assert!(cache.set_srv(true, 1, 0x1000));
        assert!(!cache.set_table(false, 4, 0x4000));

        cache.invalidate_all();
        assert!(cache.set_table(false, 4, 0x4000));
    }

    #[test]
    fn caches_root_constants_and_single_word_updates() {
        let mut cache = StateCache::default();
        assert!(cache.set_constants(true, 0, &[10, 20, 30]));
        assert!(!cache.set_constants(true, 0, &[10, 20, 30]));
        assert!(!cache.set_constant_word(true, 0, 1, 20));
        assert!(cache.set_constant_word(true, 0, 1, 99));
        // Cached slice reflects the single-word mutation.
        assert!(!cache.set_constants(true, 0, &[10, 99, 30]));
        assert!(cache.set_constants(true, 0, &[10, 99, 31]));
    }

    #[test]
    fn trims_vertex_buffer_ranges_and_caches_index_and_topology() {
        let mut cache = StateCache::default();
        assert!(cache.set_topology(4));
        assert!(!cache.set_topology(4));
        assert!(cache.set_topology(1));

        let v0 = vb(0x100, 64, 16);
        let v1 = vb(0x200, 128, 32);
        let v2 = vb(0x300, 256, 12);
        let v2_next = vb(0x400, 256, 12);

        assert_eq!(cache.set_vertex_buffers(0, &[v0, v1, v2]), Some(0..3));
        assert_eq!(cache.set_vertex_buffers(0, &[v0, v1, v2]), None);
        assert_eq!(cache.set_vertex_buffers(0, &[v0, v1, v2_next]), Some(2..3));
        assert_eq!(cache.set_vertex_buffers(0, &[v0, v1, v2_next]), None);

        cache.invalidate_vertex(1);
        assert_eq!(cache.set_vertex_buffers(0, &[v0, v1, v2_next]), Some(1..2));

        let idx = ib(0x500, 512, 42);
        assert!(cache.set_index_buffer(&idx));
        assert!(!cache.set_index_buffer(&idx));
        cache.invalidate_all();
        assert!(cache.set_index_buffer(&idx));
    }
}
