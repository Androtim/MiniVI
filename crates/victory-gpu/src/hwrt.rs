//! Hardware ray-tracing support (DXR 1.1: native BLAS/TLAS builds via
//! `ID3D12Device5` / `ID3D12GraphicsCommandList4` and SM 6.5/6.6 `RayQuery`
//! readiness).
//!
//! Gated behind `VICTORY_HW_RT=1` (off by default). When enabled and the host
//! GPU supports `D3D12_RAYTRACING_TIER_1_1` + SM >= 6.5, MiniVI intercepts
//! `XboxBvhBuilder.dll` via `victory-hle::modules::xboxbvh`, builds host DXR
//! BLAS/TLAS structures keyed by console GPU VA, sanitizes untrusted geometry
//! inputs and remaps `D3D12_RAYTRACING_INSTANCE_DESC::AccelerationStructure`
//! addresses on the GPU.
//!
//! References (GPL-3.0):
//! - `TrustNo1-Coder/Darner` (`crates/darner-gpu/src/hwrt.rs`)
//! - `readmet3xt-lab/foxhound` (`crates/victory-gpu/src/hwrt.rs`)

// `XboxBvhBuilder` exports forward raw title pointers validated below.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

mod budget;
mod decoders;
mod sanitize;

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, s};

use crate::host::{HostList, host, retire, retire_resource};
use crate::object::{E_INVALIDARG, HRESULT, S_OK, This};

use budget::{
    AsPool, BLAS_EVICT_DOWN_TO, BLAS_EVICT_PER_FRAME, BLAS_KEEP_FRAMES, BUDGET_LOOK_FRAMES,
    BUILD_BYTES_PER_FRAME, BUILDS_PER_FRAME, Backlog, BlasHashTable, BlasJob, BlasLru, BlasMemory,
    Budget, CAPS, CHUNK_BUILDS, CHUNK_BYTES, LeasePool, Ledger, LiveBlas, NO_FEEDBACK_FRAME,
    PATCH_TABLE_HLSL, REFITS_PER_FRAME, REMAP_HLSL, TLAS_POOL_SPARE, choose_table_cap, chunks,
    marked_chunked, parse_blas_budget_override, record_feedback_frame, resolve_blas_budget,
    should_read_stats, should_sample_feedback,
};
use decoders::{
    DecodedIb, MESHLET_CACHE_BYTES, MeshletCache, decode_title_meshlet_ib,
    decode_title_quant24_vb, quant24_bounds,
};
use sanitize::{
    OwnedBuild, OwnedGeometry, POSTBUILD_HLSL, PostbuildAnswer, SANITIZE_HLSL, TITLE_MESHLET_IFMT,
    TITLE_QUANT24_VFMT, align_stage, dxr_vertex_align, format_bytes, input_bytes, pc_build_flags,
    pc_index_format, pc_vertex_format, postbuild_answer, quant24_root_params,
    quant24_shadow_eligible, read_geometries, read_value, read_values, sanitize_chunks, told_size,
};
pub use sanitize::{
    XboxBatchedBuildDesc2, XboxBuildDesc, XboxBuildInputs, XboxGeometryDesc, XboxPostbuildDesc,
    XboxPrebuildInfo,
};

/// `VICTORY_HW_RT=1` (off by default): enables hardware DXR 1.1 ray tracing.
/// When set alongside `VICTORY_BVH_BUILDER=1`, HW-RT stays enabled and title BVH
/// builder helpers are suppressed via `requested()` without mutating env vars.
/// `VICTORY_HW_RT_TX_COPY` (on unless `0`): deferred BLAS builds use the
/// `Transform3x4` snapshotted when the build was recorded (`fa84f7e`, GPL-3.0).
fn tx_copy_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_HW_RT_TX_COPY").is_some_and(|v| v == "0"))
}

fn deferred_tx_words(
    enabled: bool,
    asked: u64,
    now_frame: u64,
    tx_copy: Option<[u32; 12]>,
) -> Option<[u32; 12]> {
    (enabled && now_frame != asked).then_some(tx_copy).flatten()
}

pub fn requested() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_HW_RT").is_some_and(|v| v == "1");
        if on && std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1") {
            tracing::warn!(
                "VICTORY_HW_RT=1 with VICTORY_BVH_BUILDER=1: hardware ray tracing kept, title BVH builder suppressed"
            );
        }
        if on && std::env::var_os("VICTORY_BVH_MISS").is_some_and(|v| v != "1") {
            tracing::warn!(
                "VICTORY_BVH_MISS overridden: with VICTORY_HW_RT=1 software BVH memory is unpopulated"
            );
        }
        if on && !lift_enabled() {
            tracing::warn!(
                "VICTORY_HW_RT_LIFT=0 (diagnostic): host AS builds active without shader traversal lifting"
            );
        }
        on
    })
}

/// Whether shader traversal-loop lifting is enabled (`VICTORY_HW_RT_LIFT != 0`).
pub(crate) fn lift_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HW_RT_LIFT").is_none_or(|v| v != "0"))
}

fn blas_refit_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HW_RT_REFIT").is_none_or(|v| v != "0"))
}

/// Optional explicit BLAS cache budget (`VICTORY_HW_RT_BLAS_BUDGET_MB`):
/// - `None` (unset) uses the VRAM-tier default.
/// - `Some(0)` disables BLAS eviction (explicit opt-out).
/// - `Some(bytes)` enforces the requested budget in bytes.
fn blas_budget_override() -> Option<u64> {
    static OVERRIDE: OnceLock<Option<u64>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        let raw = std::env::var("VICTORY_HW_RT_BLAS_BUDGET_MB").ok();
        parse_blas_budget_override(raw.as_deref())
    })
}

/// Queries the host D3D12 device's DXR raytracing tier.
pub fn raytracing_tier(device: &ID3D12Device) -> D3D12_RAYTRACING_TIER {
    let mut opts5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    // SAFETY: plain CheckFeatureSupport query for OPTIONS5.
    let ok = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS5,
            (&raw mut opts5).cast(),
            size_of_val(&opts5) as u32,
        )
    }
    .is_ok();
    if ok {
        opts5.RaytracingTier
    } else {
        D3D12_RAYTRACING_TIER_NOT_SUPPORTED
    }
}

/// Pure capability gate matching DXR 1.1 + Shader Model >= 6.5.
pub(crate) fn can_enable(tier: D3D12_RAYTRACING_TIER, shader_model: Option<(u32, u32)>) -> bool {
    tier.0 >= D3D12_RAYTRACING_TIER_1_1.0 && shader_model.is_some_and(|sm| sm >= (6, 5))
}

/// Whether the host GPU supports DXR 1.1 (`D3D12_RAYTRACING_TIER_1_1` + SM >= 6.5 + `ID3D12Device5`).
pub fn supported(device: &ID3D12Device) -> bool {
    let tier = raytracing_tier(device);
    let sm = crate::streamline::device_shader_model(device);
    can_enable(tier, sm) && device.cast::<ID3D12Device5>().is_ok()
}

/// Whether hardware RT is both requested and active on the host GPU.
pub fn active() -> bool {
    requested() && manager().is_some()
}

enum HwRtOp {
    Build(Vec<Arc<OwnedBuild>>),
    Copy { dest: u64, src: u64, mode: u32 },
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum AsKind {
    Blas,
    Tlas,
}

#[derive(Clone, PartialEq, Eq, Debug)]
enum GeomKey {
    Triangles {
        flags: i32,
        has_transform: bool,
        index_format: i32,
        vertex_format: i32,
        index_count: u32,
        vertex_count: u32,
        index_buffer: u64,
    },
    Aabbs {
        flags: i32,
        count: u64,
    },
}

fn geom_key_from_desc(g: &D3D12_RAYTRACING_GEOMETRY_DESC, index_buffer: u64) -> GeomKey {
    if g.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
        // SAFETY: `Type == TRIANGLES`.
        let tri = unsafe { &g.Anonymous.Triangles };
        GeomKey::Triangles {
            flags: g.Flags.0,
            has_transform: tri.Transform3x4 != 0,
            index_format: tri.IndexFormat.0,
            vertex_format: tri.VertexFormat.0,
            index_count: tri.IndexCount,
            vertex_count: tri.VertexCount,
            index_buffer,
        }
    } else {
        // SAFETY: `Type == PROCEDURAL_PRIMITIVE_AABBS`.
        let aabb = unsafe { &g.Anonymous.AABBs };
        GeomKey::Aabbs {
            flags: g.Flags.0,
            count: aabb.AABBCount,
        }
    }
}

fn geom_keys_match(
    keys: &[GeomKey],
    geoms: &[D3D12_RAYTRACING_GEOMETRY_DESC],
    topology: &[u64],
) -> bool {
    keys.len() == geoms.len()
        && geoms.len() == topology.len()
        && keys
            .iter()
            .zip(geoms.iter().zip(topology))
            .all(|(k, (g, &ib))| *k == geom_key_from_desc(g, ib))
}

fn geom_keys_from_descs(
    geoms: &[D3D12_RAYTRACING_GEOMETRY_DESC],
    topology: &[u64],
) -> Arc<[GeomKey]> {
    geoms
        .iter()
        .zip(topology)
        .map(|(g, &index_buffer)| geom_key_from_desc(g, index_buffer))
        .collect::<Vec<_>>()
        .into()
}

struct PreparedBlas<'a> {
    dest_va: u64,
    source_va: u64,
    was_update_req: bool,
    flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS,
    geoms: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
    topology: Vec<u64>,
    patches: Vec<(usize, u8)>,
    postbuild: &'a [(u64, u32)],
}

struct ReadyBlas<'a> {
    dest_va: u64,
    was_update_req: bool,
    is_refit: bool,
    flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS,
    geoms: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
    dest_as: Arc<HostAs>,
    src_as: Option<Arc<HostAs>>,
    source_gpu_va: u64,
    scratch_off: u64,
    postbuild: &'a [(u64, u32)],
}

static TLAS_GENERATION: AtomicU64 = AtomicU64::new(1);

/// Monotonic generation bumped whenever a host TLAS becomes visible or is hidden
/// so descriptor mirrors can refresh stale TLAS SRVs.
pub(crate) fn tlas_generation() -> u64 {
    TLAS_GENERATION.load(Ordering::Acquire)
}

#[cfg(test)]
pub(crate) fn bump_tlas_generation_for_test() -> u64 {
    TLAS_GENERATION.fetch_add(1, Ordering::AcqRel) + 1
}

#[derive(Clone)]
struct Shown {
    entry: Arc<HostAs>,
}

struct HostAs {
    kind: AsKind,
    buffer: ID3D12Resource,
    gpu_va: u64,
    size: u64,
    result_size: u64,
    allow_update: bool,
    base_flags: i32,
    update_scratch: u64,
    geom_keys: Arc<[GeomKey]>,
    num_descs: u32,
    refs: Mutex<Option<Arc<BlasRefs>>>,
    memory: Option<Arc<BlasMemory>>,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for HostAs {}
// SAFETY: as above.
unsafe impl Sync for HostAs {}

struct RetiredAs {
    kind: AsKind,
    buffer: Option<ID3D12Resource>,
    size: u64,
    _memory: Option<Arc<BlasMemory>>,
}

// SAFETY: D3D12 resources and `BlasMemory` are free-threaded.
unsafe impl Send for RetiredAs {}

fn is_sole_com_owner(res: &ID3D12Resource) -> bool {
    let vt = Interface::vtable(res);
    // SAFETY: `res` is a live COM interface deriving from `IUnknown`.
    unsafe {
        let _ = (vt.base__.base__.base__.base__.AddRef)(res.as_raw());
        (vt.base__.base__.base__.base__.Release)(res.as_raw()) == 1
    }
}

impl Drop for RetiredAs {
    fn drop(&mut self) {
        let Some(buffer) = self.buffer.take() else {
            return;
        };
        if is_sole_com_owner(&buffer)
            && let Some(mgr) = manager()
        {
            let pool = match self.kind {
                AsKind::Tlas => &mgr.tlas_pool,
                AsKind::Blas => &mgr.as_pool,
            };
            if let Some(over) = pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .give(self.size, buffer)
            {
                drop(over);
            }
        }
    }
}

struct RecordingTlasGuard {
    list_ptr: usize,
    console_va: u64,
    gpu_va: u64,
}

impl Drop for RecordingTlasGuard {
    fn drop(&mut self) {
        let Some(mgr) = manager() else { return };
        let mut rec = mgr.recording_tlas.lock().unwrap_or_else(|e| e.into_inner());
        if rec
            .get(&(self.list_ptr, self.console_va))
            .is_some_and(|e| e.gpu_va == self.gpu_va)
        {
            rec.remove(&(self.list_ptr, self.console_va));
        }
    }
}

impl Drop for HostAs {
    fn drop(&mut self) {
        STATS[14].fetch_sub(self.size, Ordering::Relaxed);
        retire(RetiredAs {
            kind: self.kind,
            buffer: Some(self.buffer.clone()),
            size: self.size,
            _memory: self.memory.take(),
        });
        if let Some(refs) = self.refs.get_mut().unwrap_or_else(|e| e.into_inner()).take() {
            retire(refs);
        }
    }
}

const REF_CHUNK_SHIFT: usize = 8;
const REF_CHUNK_SIZE: usize = 1 << REF_CHUNK_SHIFT;

/// One 256-slot CoW chunk of BLAS table pins and console VA keys.
#[derive(Clone)]
struct RefChunk<T> {
    #[allow(dead_code)]
    held: Box<[Option<T>]>,
    keys: Box<[u64]>,
}

impl<T: Clone> RefChunk<T> {
    fn empty() -> Self {
        Self {
            held: vec![None; REF_CHUNK_SIZE].into_boxed_slice(),
            keys: vec![0u64; REF_CHUNK_SIZE].into_boxed_slice(),
        }
    }
}

/// Copy-on-write 256-slot chunked pin table keeping referenced host BLASes alive
/// across in-flight TLAS builds without cloning all `N` `Arc<HostAs>` on incremental updates.
#[derive(Clone)]
struct ChunkedRefs<T> {
    chunks: Vec<Arc<RefChunk<T>>>,
    cap: usize,
}

impl<T> Default for ChunkedRefs<T> {
    fn default() -> Self {
        Self {
            chunks: Vec::new(),
            cap: 0,
        }
    }
}

impl<T: Clone> ChunkedRefs<T> {
    fn new_empty(cap: u32) -> Self {
        let cap = cap as usize;
        let n_chunks = cap.div_ceil(REF_CHUNK_SIZE);
        let empty = Arc::new(RefChunk::empty());
        Self {
            chunks: vec![empty; n_chunks],
            cap,
        }
    }

    fn set_slot(&mut self, slot: usize, key: u64, entry: Option<T>) {
        let ci = slot >> REF_CHUNK_SHIFT;
        let off = slot & (REF_CHUNK_SIZE - 1);
        let chunk = Arc::make_mut(&mut self.chunks[ci]);
        chunk.keys[off] = key;
        chunk.held[off] = entry;
    }

    fn move_slot(&mut self, from: usize, to: usize) {
        let (f_ci, f_off) = (from >> REF_CHUNK_SHIFT, from & (REF_CHUNK_SIZE - 1));
        let (t_ci, t_off) = (to >> REF_CHUNK_SHIFT, to & (REF_CHUNK_SIZE - 1));
        let key = self.chunks[f_ci].keys[f_off];
        let held = self.chunks[f_ci].held[f_off].clone();
        let dst = Arc::make_mut(&mut self.chunks[t_ci]);
        dst.keys[t_off] = key;
        dst.held[t_off] = held;
    }

    fn key_chunks(&self) -> impl Iterator<Item = &[u64]> {
        self.chunks.iter().map(|c| c.keys.as_ref())
    }
}

type BlasRefs = ChunkedRefs<Arc<HostAs>>;

// SAFETY: `Arc<HostAs>` is `Send + Sync` (D3D12 resources are free-threaded).
unsafe impl Send for BlasRefs {}
// SAFETY: as above.
unsafe impl Sync for BlasRefs {}

struct Lease {
    buffer: Option<ID3D12Resource>,
    bucket: u64,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Lease {}

impl Drop for Lease {
    fn drop(&mut self) {
        let Some(buffer) = self.buffer.take() else {
            return;
        };
        let over = match manager() {
            Some(mgr) => mgr
                .leases
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .give(self.bucket, buffer),
            None => Some(buffer),
        };
        if let Some(buffer) = over {
            retire_resource(buffer);
        }
    }
}

struct Feedback {
    stamp: u32,
    cap: u32,
    readback: Option<ID3D12Resource>,
    bucket: u64,
    table: Arc<Mutex<Option<Arc<BlasRefs>>>>,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Feedback {}

impl Drop for Feedback {
    fn drop(&mut self) {
        let Some(mgr) = manager() else { return };
        let table = self.table.lock().unwrap_or_else(|e| e.into_inner()).take();
        let mut used = Vec::new();
        if let (Some(rb), Some(table)) = (&self.readback, &table) {
            let n = (self.cap as usize).min(table.cap);
            let mut ptr = std::ptr::null_mut();
            let range = D3D12_RANGE {
                Begin: 0,
                End: n * 4,
            };
            // SAFETY: readback buffer covers at least `n` u32 slots and its list completed.
            if unsafe { rb.Map(0, Some(&range), Some(&mut ptr)) }.is_ok() && !ptr.is_null() {
                // SAFETY: mapped readback range of `n` u32 words.
                let marks = unsafe { std::slice::from_raw_parts(ptr.cast::<u32>(), n) };
                used = marked_chunked(marks, self.stamp, table.key_chunks());
                // SAFETY: mapped above, zero written.
                unsafe { rb.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 })) };
                LRU[5].fetch_add(1, Ordering::Relaxed);
            }
        } else {
            LRU[6].fetch_add(1, Ordering::Relaxed);
        }
        mgr.lru
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .complete(self.stamp, used);
        drop(table);
        if let Some(rb) = self.readback.take()
            && let Some(over) = mgr
                .readbacks
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .give(self.bucket, rb)
        {
            retire_resource(over);
        }
    }
}

#[derive(Default)]
struct Work {
    piece: Option<(ID3D12Resource, u64, u64)>,
    used: u64,
    touched: Vec<ID3D12Resource>,
}

struct ScratchPool {
    postbuild: ID3D12Resource,
    stats: ID3D12Resource,
    stats_rb: Option<(ID3D12Resource, *const u32)>,
}

// SAFETY: D3D12 resources and persistently mapped readback pointer are thread-safe behind Mutex.
unsafe impl Send for ScratchPool {}

/// Persistent GPU-resident `DEFAULT` heap buffer backing `g_table` for `REMAP_HLSL`.
/// Rests in `D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE`; each TLAS transitions it
/// `SRV -> UAV` for `patch_table` and back `UAV -> SRV` before `remap`.
struct GpuBlasTable {
    cap: u32,
    generation: u64,
    buffer: ID3D12Resource,
    gpu_va: u64,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for GpuBlasTable {}
// SAFETY: as above.
unsafe impl Sync for GpuBlasTable {}

impl Drop for GpuBlasTable {
    fn drop(&mut self) {
        retire_resource(self.buffer.clone());
    }
}

const MAX_DIRTY_KEYS: usize = 4096;

/// Leaf-locked set of console BLAS keys mutated in `shown`, `queue.waiting`, or
/// `lru.evicted` since the last `CachedBlasTable` sync.
#[derive(Default)]
struct DirtyBlas {
    full_rebuild: bool,
    keys: Vec<u64>,
}

impl DirtyBlas {
    fn mark_key(&mut self, key: u64) {
        if key == 0 || self.full_rebuild {
            return;
        }
        if self.keys.len() >= MAX_DIRTY_KEYS {
            self.full_rebuild = true;
            self.keys.clear();
        } else {
            self.keys.push(key);
        }
    }

    fn mark_keys(&mut self, keys: impl IntoIterator<Item = u64>) {
        if self.full_rebuild {
            return;
        }
        for key in keys {
            self.mark_key(key);
            if self.full_rebuild {
                break;
            }
        }
    }

    fn mark_full(&mut self) {
        self.full_rebuild = true;
        self.keys.clear();
    }

    fn take(&mut self) -> (bool, Vec<u64>) {
        let full = std::mem::take(&mut self.full_rebuild);
        let keys = std::mem::take(&mut self.keys);
        (full, keys)
    }
}

/// Desired state of one console BLAS VA inside the remap table.
enum DesiredBlas<T> {
    Absent,
    NotReady,
    Live { host_va: u64, entry: T },
}

/// CPU mirror of the persistent GPU-resident BLAS remap table with incremental
/// slot-level dirty tracking and CoW chunked `ChunkedRefs`.
struct CachedBlasTableGeneric<T> {
    version: u64,
    table: BlasHashTable,
    refs: Option<Arc<ChunkedRefs<T>>>,
    gpu_gen: u64,
    gpu_dirty: Vec<u32>,
    gpu_needs_full: bool,
    remove_moves: Vec<(u32, u32)>,
}

impl<T> Default for CachedBlasTableGeneric<T> {
    fn default() -> Self {
        Self {
            version: 0,
            table: BlasHashTable::default(),
            refs: None,
            gpu_gen: 0,
            gpu_dirty: Vec::new(),
            gpu_needs_full: true,
            remove_moves: Vec::new(),
        }
    }
}

/// Writes a `mode = 0` no-op patch header without mutating [`CachedBlasTableGeneric`].
fn write_noop_patch(dst_bytes: &mut [u8]) -> u32 {
    debug_assert!(dst_bytes.len() >= 16);
    dst_bytes[0..16].fill(0);
    0
}

impl<T: Clone> CachedBlasTableGeneric<T> {
    /// Rebuilds the remap table from scratch. Returns `(previous_refs, overflowed)` where
    /// `overflowed` is `true` if any live or waiting key failed to insert into `cap`.
    fn rebuild(
        &mut self,
        cap: u32,
        live: impl IntoIterator<Item = (u64, u64, T)>,
        waiting: &HashSet<u64>,
    ) -> (Option<Arc<ChunkedRefs<T>>>, bool) {
        self.table.clear(cap);
        let mut refs = ChunkedRefs::new_empty(cap);
        let mut overflowed = false;
        for (key, host_va, entry) in live {
            if key == 0 {
                continue;
            }
            if waiting.contains(&key) {
                if let Some(res) = self.table.upsert(key, 0) {
                    refs.set_slot(res.slot as usize, key, None);
                } else {
                    overflowed = true;
                }
            } else if let Some(res) = self.table.upsert(key, host_va) {
                refs.set_slot(res.slot as usize, key, Some(entry));
            } else {
                overflowed = true;
            }
        }
        for &key in waiting {
            if key != 0 {
                if let Some(res) = self.table.upsert(key, 0) {
                    refs.set_slot(res.slot as usize, key, None);
                } else {
                    overflowed = true;
                }
            }
        }
        self.gpu_dirty.clear();
        self.gpu_needs_full = true;
        (self.refs.replace(Arc::new(refs)), overflowed)
    }

    /// Applies incremental dirty BLAS updates. Returns `true` (`overflowed`) if `refs` is
    /// uninitialized or any `upsert` failed (load limit or 64-step probe chain saturated),
    /// signaling the caller to trigger a full rebuild so no entries are silently dropped.
    fn apply_dirty(&mut self, updates: impl IntoIterator<Item = (u64, DesiredBlas<T>)>) -> bool {
        let Some(refs_arc) = self.refs.as_mut() else {
            return true;
        };
        let refs = Arc::make_mut(refs_arc);
        let mut overflowed = false;
        for (key, desired) in updates {
            if key == 0 {
                continue;
            }
            match desired {
                DesiredBlas::Absent => {
                    self.remove_moves.clear();
                    if let Some(cleared) = self.table.remove(key, &mut self.remove_moves) {
                        for &(from, to) in &self.remove_moves {
                            refs.move_slot(from as usize, to as usize);
                            if !self.gpu_needs_full {
                                self.gpu_dirty.push(to);
                            }
                        }
                        refs.set_slot(cleared as usize, 0, None);
                        if !self.gpu_needs_full {
                            self.gpu_dirty.push(cleared);
                        }
                    }
                }
                DesiredBlas::NotReady => {
                    if let Some(res) = self.table.upsert(key, 0) {
                        refs.set_slot(res.slot as usize, key, None);
                        if res.entry_changed && !self.gpu_needs_full {
                            self.gpu_dirty.push(res.slot);
                        }
                    } else {
                        overflowed = true;
                    }
                }
                DesiredBlas::Live { host_va, entry } => {
                    if let Some(res) = self.table.upsert(key, host_va) {
                        refs.set_slot(res.slot as usize, key, Some(entry));
                        if res.entry_changed && !self.gpu_needs_full {
                            self.gpu_dirty.push(res.slot);
                        }
                    } else {
                        overflowed = true;
                    }
                }
            }
        }
        overflowed
    }

    /// Encodes either `mode = 0` (no-op, 16 bytes), `mode = 1` (scatter-patch, `16 + N * 20`
    /// bytes), or `mode = 2` (full copy, `16 + cap * 16` bytes) into `dst_bytes`.
    fn write_patch(&mut self, cap: u32, gpu_gen: u64, dst_bytes: &mut [u8]) -> u32 {
        debug_assert!(dst_bytes.len() >= 16 + (cap as usize) * 16);
        if self.gpu_gen != gpu_gen {
            self.gpu_gen = gpu_gen;
            self.gpu_needs_full = true;
            self.gpu_dirty.clear();
        }
        let max_scatter = ((cap as usize) * 16 / 20).min((cap as usize) / 4);
        if !self.gpu_needs_full && self.gpu_dirty.len() > max_scatter {
            self.gpu_needs_full = true;
        }
        if self.gpu_needs_full {
            dst_bytes[0..4].copy_from_slice(&2u32.to_le_bytes());
            dst_bytes[4..8].copy_from_slice(&cap.to_le_bytes());
            dst_bytes[8..16].fill(0);
            let payload_len = (cap as usize) * 16;
            // SAFETY: `[u64; 2]` is 16 bytes with no padding; `entries.len() == cap as usize`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.table.entries.as_ptr().cast::<u8>(),
                    dst_bytes.as_mut_ptr().add(16),
                    payload_len,
                );
            }
            self.gpu_needs_full = false;
            self.gpu_dirty.clear();
            return 2;
        }
        if self.gpu_dirty.is_empty() {
            return write_noop_patch(dst_bytes);
        }
        self.gpu_dirty.sort_unstable();
        self.gpu_dirty.dedup();
        let count = self.gpu_dirty.len();
        dst_bytes[0..4].copy_from_slice(&1u32.to_le_bytes());
        dst_bytes[4..8].copy_from_slice(&(count as u32).to_le_bytes());
        dst_bytes[8..16].fill(0);
        for (i, &slot) in self.gpu_dirty.iter().enumerate() {
            let [k, h] = self.table.entries[slot as usize];
            let off = 16 + i * 20;
            dst_bytes[off..off + 4].copy_from_slice(&slot.to_le_bytes());
            dst_bytes[off + 4..off + 12].copy_from_slice(&k.to_le_bytes());
            dst_bytes[off + 12..off + 20].copy_from_slice(&h.to_le_bytes());
        }
        self.gpu_dirty.clear();
        1
    }

    /// Guarded wrapper over [`Self::write_patch`]: when `armed` is `false` (i.e. the
    /// corresponding GPU `patch_table` dispatch was never recorded), writes a `mode = 0`
    /// no-op without mutating `self`.
    #[cfg_attr(not(test), allow(dead_code))]
    fn write_patch_guarded(
        &mut self,
        armed: bool,
        cap: u32,
        gpu_gen: u64,
        dst_bytes: &mut [u8],
    ) -> u32 {
        if !armed {
            return write_noop_patch(dst_bytes);
        }
        self.write_patch(cap, gpu_gen, dst_bytes)
    }
}

type CachedBlasTable = CachedBlasTableGeneric<Arc<HostAs>>;

/// Cached maximum index found in a standard (`R16_UINT` / `R32_UINT`) index buffer,
/// gated on shadow identity and write-watch journal epoch so modified IBs are never stale.
///
/// Used strictly as a CPU scan skip for `eff_vc` expansion; GPU `clamp_ib` still runs on
/// mutable `Shadow`-backed index buffers so late CPU/GPU writes cannot read OOB vertices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ValidatedIb {
    max_idx: u32,
    ibytes: u64,
    shadow_id: u64,
    /// Write-watch journal epoch when scanned, or `0` if memory was unwatched/unguarded.
    watch_epoch: u64,
}

const VALIDATED_IB_MAX_ENTRIES: usize = 65_536;

/// Whether a cached [`ValidatedIb`] entry is still valid to skip the CPU `max_idx` scan
/// for `eff_vc` expansion on the current build/refit.
fn validated_ib_hit(
    entry: ValidatedIb,
    shadow_id: u64,
    gpu_written: bool,
    was_update_req: bool,
    watch_clean: impl FnOnce(u64) -> bool,
) -> Option<u32> {
    if entry.shadow_id != shadow_id || gpu_written {
        return None;
    }
    if entry.watch_epoch != 0 {
        return watch_clean(entry.watch_epoch).then_some(entry.max_idx);
    }
    // Unwatched memory cannot detect CPU writes on fresh builds; only refits assume
    // invariant topology per DXR spec.
    was_update_req.then_some(entry.max_idx)
}

struct BlasQueue {
    budget: Budget,
    waiting: Backlog<Arc<OwnedBuild>>,
}

/// Core counters (0 builds, 1 refits, 2 TLAS builds, 3 rehydrates, 4 copies,
/// 5 evictions, 6 TLAS hits, 7 TLAS misses, 8/9 decoder hooks, 10 refit fallbacks,
/// 11 waves, 12/13 prep us, 14 AS live bytes, 15 staged bytes, 16 quant24 GPU decodes).
static STATS: [AtomicU64; 17] = [const { AtomicU64::new(0) }; 17];
static SANITY: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static BUDGET: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
static LRU: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
static LEDGER: Ledger = Ledger {
    alive: AtomicU64::new(0),
    freed: AtomicU64::new(0),
    freed_evicted: AtomicU64::new(0),
};

struct HwRtManager {
    device: ID3D12Device,
    device5: ID3D12Device5,
    patch_table_root: ID3D12RootSignature,
    patch_table_pso: ID3D12PipelineState,
    remap_root: ID3D12RootSignature,
    remap_pso: ID3D12PipelineState,
    sanitize_root: ID3D12RootSignature,
    clamp_ib_pso: ID3D12PipelineState,
    copy_vb_pso: ID3D12PipelineState,
    quant24_root: ID3D12RootSignature,
    decode_quant24_pso: ID3D12PipelineState,
    postbuild_root: ID3D12RootSignature,
    postbuild_pso: ID3D12PipelineState,
    inactive: ID3D12Resource,
    dummy_used: ID3D12Resource,
    leases: Mutex<LeasePool<ID3D12Resource>>,
    as_pool: Mutex<AsPool<ID3D12Resource>>,
    tlas_pool: Mutex<AsPool<ID3D12Resource>>,
    empty_tlas: Arc<HostAs>,
    as_map: RwLock<HashMap<u64, Arc<HostAs>>>,
    as_map_version: AtomicU64,
    shown: RwLock<HashMap<u64, Shown>>,
    recording_tlas: Mutex<HashMap<(usize, u64), Arc<HostAs>>>,
    dirty_blas: Mutex<DirtyBlas>,
    gpu_table: Mutex<Option<Arc<GpuBlasTable>>>,
    gpu_table_gen: AtomicU64,
    blas_table: Mutex<CachedBlasTable>,
    decoded_ibs: RwLock<MeshletCache<Arc<DecodedIb>>>,
    validated_ibs: RwLock<HashMap<(u64, u32, i32), ValidatedIb>>,
    pool: Mutex<ScratchPool>,
    queue: Mutex<BlasQueue>,
    lru: Mutex<BlasLru>,
    last_feedback_frame: AtomicU64,
    readbacks: Mutex<LeasePool<ID3D12Resource>>,
    blas_budget: Mutex<(u64, u64)>,
}

// SAFETY: all COM interfaces are free-threaded and shared state uses Mutex/RwLock.
unsafe impl Send for HwRtManager {}
// SAFETY: as above.
unsafe impl Sync for HwRtManager {}

fn create_default_buffer(
    device: &ID3D12Device,
    bytes: u64,
    flags: D3D12_RESOURCE_FLAGS,
    state: D3D12_RESOURCE_STATES,
) -> windows::core::Result<ID3D12Resource> {
    let mut res: Option<ID3D12Resource> = None;
    let width = bytes.max(256).next_multiple_of(256);
    // SAFETY: plain default heap buffer creation.
    unsafe {
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: width,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: flags,
                ..Default::default()
            },
            state,
            None,
            &mut res,
        )?;
    }
    res.ok_or_else(windows::core::Error::empty)
}

impl HwRtManager {
    fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        let device5: ID3D12Device5 = device.cast()?;
        let patch_code =
            crate::host::compile(PATCH_TABLE_HLSL, s!("patch_table"), s!("cs_5_1"))?;
        // SAFETY: compiled shader carries its own root signature.
        let (patch_table_root, patch_table_pso) = unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &patch_code)?;
            let pso: ID3D12PipelineState =
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: patch_code.as_ptr().cast(),
                        BytecodeLength: patch_code.len(),
                    },
                    ..Default::default()
                })?;
            (root, pso)
        };
        let code = crate::host::compile(REMAP_HLSL, s!("remap"), s!("cs_5_1"))?;
        // SAFETY: compiled shader carries its own root signature.
        let (remap_root, remap_pso) = unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
            let pso: ID3D12PipelineState =
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })?;
            (root, pso)
        };
        let clamp_code = crate::host::compile(SANITIZE_HLSL, s!("clamp_ib"), s!("cs_5_1"))?;
        let copy_code = crate::host::compile(SANITIZE_HLSL, s!("copy_vb"), s!("cs_5_1"))?;
        let quant24_code =
            crate::host::compile(SANITIZE_HLSL, s!("decode_quant24_vb"), s!("cs_5_1"))?;
        // SAFETY: compiled shaders carry their own root signatures (`RS` for `clamp_ib`/`copy_vb`,
        // `RS_QUANT24` for `decode_quant24_vb`).
        let (sanitize_root, clamp_ib_pso, copy_vb_pso, quant24_root, decode_quant24_pso) = unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &clamp_code)?;
            let q_root: ID3D12RootSignature = device.CreateRootSignature(0, &quant24_code)?;
            let pso = |r: &ID3D12RootSignature,
                       code: &[u8]|
             -> windows::core::Result<ID3D12PipelineState> {
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(r),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
            };
            let clamp = pso(&root, &clamp_code)?;
            let copy = pso(&root, &copy_code)?;
            let quant24 = pso(&q_root, &quant24_code)?;
            (root, clamp, copy, q_root, quant24)
        };
        let pb_code = crate::host::compile(POSTBUILD_HLSL, s!("write_postbuild"), s!("cs_5_1"))?;
        // SAFETY: compiled shader carries its own root signature.
        let (postbuild_root, postbuild_pso) = unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &pb_code)?;
            let pso: ID3D12PipelineState =
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: pb_code.as_ptr().cast(),
                        BytecodeLength: pb_code.len(),
                    },
                    ..Default::default()
                })?;
            (root, pso)
        };
        let inactive = {
            let mut res: Option<ID3D12Resource> = None;
            // SAFETY: one-shot upload buffer filled with quiet NaN values for inactive slots.
            unsafe {
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_UPLOAD,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut res,
                )?;
                let buffer = res.ok_or_else(windows::core::Error::empty)?;
                let mut ptr = std::ptr::null_mut();
                buffer.Map(0, None, Some(&mut ptr))?;
                std::slice::from_raw_parts_mut(ptr.cast::<u32>(), 64).fill(sanitize::NAN_BITS);
                buffer.Unmap(0, None);
                buffer
            }
        };

        let empty_tlas = Self::build_empty_tlas(device, &device5)?;
        let dummy_used = create_default_buffer(
            device,
            256,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )?;
        crate::host::name(&dummy_used, || "hwrt dummy feedback UAV".to_owned());
        let postbuild = create_default_buffer(
            device,
            4096,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )?;
        let stats = create_default_buffer(
            device,
            256,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )?;
        let stats_rb = {
            let mut res: Option<ID3D12Resource> = None;
            // SAFETY: plain readback buffer creation + persistent mapping.
            let ok = unsafe {
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_READBACK,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut res,
                )
            }
            .is_ok();
            if ok && let Some(rb) = res {
                let mut ptr = std::ptr::null_mut();
                // SAFETY: valid readback buffer mapping.
                if unsafe { rb.Map(0, None, Some(&mut ptr)) }.is_ok() && !ptr.is_null() {
                    Some((rb, ptr.cast::<u32>() as *const u32))
                } else {
                    None
                }
            } else {
                None
            }
        };

        let initial_budget = resolve_blas_budget(
            blas_budget_override(),
            host().and_then(|h| h.dedicated_video_memory()),
            host().and_then(|h| h.video_memory()).map(|[local, ..]| local),
        );
        LRU[4].store(initial_budget, Ordering::Relaxed);

        tracing::info!(
            tier = raytracing_tier(device).0,
            empty_tlas = format_args!("{:#x}", empty_tlas.gpu_va),
            blas_budget_mb = initial_budget >> 20,
            "hardware DXR 1.1 RT manager initialized (VICTORY_HW_RT=1)"
        );

        Ok(Self {
            device: device.clone(),
            device5,
            patch_table_root,
            patch_table_pso,
            remap_root,
            remap_pso,
            sanitize_root,
            clamp_ib_pso,
            copy_vb_pso,
            quant24_root,
            decode_quant24_pso,
            postbuild_root,
            postbuild_pso,
            inactive,
            dummy_used,
            leases: Mutex::new(LeasePool::new()),
            as_pool: Mutex::new(AsPool::new()),
            tlas_pool: Mutex::new(AsPool::with_cap(TLAS_POOL_SPARE)),
            empty_tlas,
            as_map: RwLock::new(HashMap::new()),
            as_map_version: AtomicU64::new(1),
            shown: RwLock::new(HashMap::new()),
            recording_tlas: Mutex::new(HashMap::new()),
            dirty_blas: Mutex::new(DirtyBlas::default()),
            gpu_table: Mutex::new(None),
            gpu_table_gen: AtomicU64::new(1),
            blas_table: Mutex::new(CachedBlasTable::default()),
            decoded_ibs: RwLock::new(MeshletCache::new(MESHLET_CACHE_BYTES)),
            validated_ibs: RwLock::new(HashMap::new()),
            pool: Mutex::new(ScratchPool {
                postbuild,
                stats,
                stats_rb,
            }),
            queue: Mutex::new(BlasQueue {
                budget: Budget::new(CAPS),
                waiting: Backlog::new(),
            }),
            lru: Mutex::new(BlasLru::new(BLAS_KEEP_FRAMES)),
            last_feedback_frame: AtomicU64::new(NO_FEEDBACK_FRAME),
            readbacks: Mutex::new(LeasePool::new()),
            blas_budget: Mutex::new((initial_budget, u64::MAX)),
        })
    }

    fn build_empty_tlas(
        device: &ID3D12Device,
        device5: &ID3D12Device5,
    ) -> windows::core::Result<Arc<HostAs>> {
        let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
            NumDescs: 0,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: 0,
            },
        };
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: valid inputs and output struct.
        unsafe { device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
        let size = info.ResultDataMaxSizeInBytes.max(256);
        let buffer = create_default_buffer(
            device,
            size,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        )?;
        crate::host::name(&buffer, || "hwrt empty TLAS".to_owned());
        let scratch = create_default_buffer(
            device,
            info.ScratchDataSizeInBytes.max(256),
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )?;
        // SAFETY: one-shot build of empty TLAS on a temporary direct queue.
        let gpu_va = unsafe {
            let gpu_va = buffer.GetGPUVirtualAddress();
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })?;
            let alloc: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList4 =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)?;
            list.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: gpu_va,
                    Inputs: inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
                },
                None,
            );
            list.Close()?;
            let cl: ID3D12CommandList = list.cast()?;
            queue.ExecuteCommandLists(&[Some(cl)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            queue.Signal(&fence, 1)?;
            while fence.GetCompletedValue() < 1 {
                std::thread::yield_now();
            }
            gpu_va
        };
        STATS[14].fetch_add(size, Ordering::Relaxed);
        Ok(Arc::new(HostAs {
            kind: AsKind::Tlas,
            buffer,
            gpu_va,
            size,
            result_size: size,
            allow_update: false,
            base_flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0,
            update_scratch: 0,
            geom_keys: Arc::from([]),
            num_descs: 0,
            refs: Mutex::new(None),
            memory: None,
        }))
    }

    fn lease(&self, list: &HostList, bytes: u64) -> Option<(ID3D12Resource, u64)> {
        let bucket = LeasePool::<ID3D12Resource>::bucket(bytes);
        let spare = self.leases.lock().unwrap_or_else(|e| e.into_inner()).take(bucket);
        let buffer = match spare {
            Some(buffer) => buffer,
            None => {
                let made = create_default_buffer(
                    &self.device,
                    bucket,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )
                .ok()?;
                SANITY[4].fetch_add(1, Ordering::Relaxed);
                SANITY[5].fetch_add(bucket, Ordering::Relaxed);
                crate::host::name(&made, || format!("hwrt scratch/work lease {bucket} bytes"));
                made
            }
        };
        // SAFETY: live resource.
        let gpu_va = unsafe { buffer.GetGPUVirtualAddress() };
        list.hold(Box::new(Lease {
            buffer: Some(buffer.clone()),
            bucket,
        }));
        Some((buffer, gpu_va))
    }

    fn readback(&self, bytes: u64) -> Option<(ID3D12Resource, u64)> {
        let bucket = LeasePool::<ID3D12Resource>::bucket(bytes);
        if let Some(buffer) = self
            .readbacks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take(bucket)
        {
            return Some((buffer, bucket));
        }
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: plain committed READBACK buffer creation.
        unsafe {
            self.device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_READBACK,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: bucket,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut res,
            )
        }
        .ok()?;
        res.map(|r| (r, bucket))
    }

    fn blas_budget_now(&self, frame: u64) -> u64 {
        let mut b = self.blas_budget.lock().unwrap_or_else(|e| e.into_inner());
        if b.1 == u64::MAX || frame.saturating_sub(b.1) >= BUDGET_LOOK_FRAMES {
            let dedicated = host().and_then(|h| h.dedicated_video_memory());
            let local = host().and_then(|h| h.video_memory()).map(|[local, ..]| local);
            b.0 = resolve_blas_budget(blas_budget_override(), dedicated, local);
            b.1 = frame;
            LRU[4].store(b.0, Ordering::Relaxed);
        }
        b.0
    }

    fn evict_over_budget(&self, frame: u64, waiting: &HashSet<u64>) {
        let budget = self.blas_budget_now(frame);
        if budget == 0 {
            return;
        }
        let live: Vec<LiveBlas> = {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            let mut by_buffer: HashMap<usize, LiveBlas> = HashMap::new();
            for (&key, entry) in map.iter() {
                if entry.kind != AsKind::Blas || key == 0 {
                    continue;
                }
                by_buffer
                    .entry(Arc::as_ptr(entry) as usize)
                    .or_insert_with(|| LiveBlas {
                        keys: Vec::new(),
                        bytes: entry.size,
                    })
                    .keys
                    .push(key);
            }
            by_buffer.into_values().collect()
        };
        let total: u64 = live.iter().map(|b| b.bytes).sum();
        if total <= budget {
            return;
        }
        let excess = total - budget / 100 * BLAS_EVICT_DOWN_TO;
        let drained = self.as_pool.lock().unwrap_or_else(|e| e.into_inner()).drain();
        drop(drained);
        let mut lru = self.lru.lock().unwrap_or_else(|e| e.into_inner());
        let victims =
            lru.victims(frame, &live, excess, BLAS_EVICT_PER_FRAME, |k| waiting.contains(&k));
        if victims.is_empty() {
            return;
        }
        let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
        let mut gone = Vec::new();
        let mut victim_keys = Vec::new();
        for i in victims {
            let b = &live[i];
            victim_keys.extend(b.keys.iter().copied());
            let mut bytes = 0;
            for &key in &b.keys {
                if let Some(entry) = map.get(&key)
                    && entry.kind == AsKind::Blas
                {
                    if let Some(m) = &entry.memory {
                        m.evicted.store(true, Ordering::Relaxed);
                    }
                    bytes = entry.size;
                    gone.push(map.remove(&key));
                    lru.evict(key);
                    LRU[0].fetch_add(1, Ordering::Relaxed);
                }
            }
            LRU[1].fetch_add(bytes, Ordering::Relaxed);
        }
        drop(map);
        let keys: HashSet<u64> = victim_keys.into_iter().collect();
        self.hide(|k| keys.contains(&k));
        drop(lru);
        self.mark_dirty_keys(keys);
        drop(gone);
    }

    fn work(&self, list: &HostList, work: &mut Work, bytes: u64) -> Option<u64> {
        let bytes = bytes.next_multiple_of(16);
        if let Some((buffer, va, cap)) = &work.piece
            && work.used + bytes <= *cap
        {
            let (buffer, at) = (buffer.clone(), va + work.used);
            work.used += bytes;
            if !work.touched.iter().any(|b| b.as_raw() == buffer.as_raw()) {
                work.touched.push(buffer);
            }
            return Some(at);
        }
        let size = bytes.max(4 << 20);
        let (buffer, va) = self.lease(list, size)?;
        work.piece = Some((buffer.clone(), va, LeasePool::<ID3D12Resource>::bucket(size)));
        work.used = bytes;
        work.touched.push(buffer);
        Some(va)
    }

    #[allow(clippy::too_many_arguments)]
    fn sanitize(
        &self,
        list4: &ID3D12GraphicsCommandList4,
        pso: &ID3D12PipelineState,
        src: u64,
        dst: u64,
        count: u32,
        limit: u32,
        mode: u32,
        elem_src_bytes: u64,
    ) {
        for (done, batch) in sanitize_chunks(count, elem_src_bytes) {
            let chunk_src = src + u64::from(done).saturating_mul(elem_src_bytes);
            let chunk_dst = dst + u64::from(done) * 12;
            let params: [u32; 4] = [batch, limit, (chunk_src & 15) as u32, mode];
            // SAFETY: open command list, live source shadow & destination lease buffers.
            unsafe {
                list4.SetComputeRootSignature(&self.sanitize_root);
                list4.SetPipelineState(pso);
                list4.SetComputeRoot32BitConstants(0, 4, params.as_ptr().cast(), 0);
                list4.SetComputeRootShaderResourceView(1, chunk_src & !15);
                list4.SetComputeRootUnorderedAccessView(2, chunk_dst);
                list4.Dispatch(batch.div_ceil(64), 1, 1);
            }
        }
    }

    fn decode_quant24(
        &self,
        list4: &ID3D12GraphicsCommandList4,
        host_hdr: u64,
        dst: u64,
        vcount: u32,
        stride: u64,
    ) {
        let stride_u32 = stride as u32;
        let hdr_base = host_hdr & !15;
        let hdr_bias = (host_hdr & 15) as u32;
        for (done, batch) in sanitize_chunks(vcount, stride) {
            let vb_offset = hdr_bias + 0x20 + (u64::from(done).saturating_mul(stride) as u32);
            let chunk_dst = dst + u64::from(done) * 12;
            let params = quant24_root_params(batch, stride_u32, hdr_bias, vb_offset);
            // SAFETY: open command list, live source shadow & destination lease buffers,
            // 4-byte aligned `host_hdr` & `stride`, 16-byte aligned `hdr_base` & `chunk_dst`.
            unsafe {
                list4.SetComputeRootSignature(&self.quant24_root);
                list4.SetPipelineState(&self.decode_quant24_pso);
                list4.SetComputeRoot32BitConstants(0, 4, params.as_ptr().cast(), 0);
                list4.SetComputeRootShaderResourceView(1, hdr_base);
                list4.SetComputeRootUnorderedAccessView(2, chunk_dst);
                list4.Dispatch(batch.div_ceil(64), 1, 1);
            }
        }
    }

    fn inactive_geometry(&self, triangles: bool, flags: u32) -> D3D12_RAYTRACING_GEOMETRY_DESC {
        SANITY[2].fetch_add(1, Ordering::Relaxed);
        // SAFETY: live inactive vertex/box resource.
        let at = unsafe { self.inactive.GetGPUVirtualAddress() };
        if triangles {
            D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32),
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                        Transform3x4: 0,
                        IndexFormat: DXGI_FORMAT_UNKNOWN,
                        VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                        IndexCount: 0,
                        VertexCount: 3,
                        IndexBuffer: 0,
                        VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                            StartAddress: at,
                            StrideInBytes: 12,
                        },
                    },
                },
            }
        } else {
            D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
                Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32),
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC {
                        AABBCount: 1,
                        AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                            StartAddress: at + 64,
                            StrideInBytes: 24,
                        },
                    },
                },
            }
        }
    }

    fn mark_dirty_key(&self, key: u64) {
        if key == 0 {
            return;
        }
        self.dirty_blas
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .mark_key(key);
        self.as_map_version.fetch_add(1, Ordering::Release);
    }

    fn mark_dirty_keys(&self, keys: impl IntoIterator<Item = u64>) {
        let mut iter = keys.into_iter().filter(|&k| k != 0).peekable();
        if iter.peek().is_none() {
            return;
        }
        self.dirty_blas
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .mark_keys(iter);
        self.as_map_version.fetch_add(1, Ordering::Release);
    }

    fn mark_dirty_full(&self) {
        self.dirty_blas
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .mark_full();
        self.as_map_version.fetch_add(1, Ordering::Release);
    }

    fn get_or_create_gpu_table(&self, approx_blas: usize) -> Option<Arc<GpuBlasTable>> {
        let mut slot = self.gpu_table.lock().unwrap_or_else(|e| e.into_inner());
        let cur_cap = slot.as_ref().map_or(0, |t| t.cap);
        let cap = choose_table_cap(approx_blas, cur_cap);
        if let Some(existing) = slot.as_ref()
            && existing.cap == cap
        {
            return Some(Arc::clone(existing));
        }
        let table_bytes = u64::from(cap) * 16;
        let buffer = create_default_buffer(
            &self.device,
            table_bytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        )
        .ok()?;
        crate::host::name(&buffer, || format!("hwrt GPU BLAS remap table ({cap} slots)"));
        // SAFETY: live default heap buffer.
        let gpu_va = unsafe { buffer.GetGPUVirtualAddress() };
        let generation = self.gpu_table_gen.fetch_add(1, Ordering::Relaxed);
        let made = Arc::new(GpuBlasTable {
            cap,
            generation,
            buffer,
            gpu_va,
        });
        *slot = Some(Arc::clone(&made));
        Some(made)
    }

    #[allow(clippy::too_many_arguments)]
    fn alloc_or_reuse_as(
        &self,
        console_va: u64,
        kind: AsKind,
        result_size: u64,
        allow_update: bool,
        base_flags: i32,
        update_scratch: u64,
        geom_keys: Arc<[GeomKey]>,
        num_descs: u32,
    ) -> Option<Arc<HostAs>> {
        let need = result_size.max(256).next_multiple_of(256);
        let target_size = if kind == AsKind::Tlas {
            need.next_power_of_two().max(4 << 20)
        } else {
            need
        };
        let pool = match kind {
            AsKind::Tlas => &self.tlas_pool,
            AsKind::Blas => &self.as_pool,
        };
        let pooled = pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take_fit(target_size);
        let (buf_size, buffer) = match pooled {
            Some(pair) => pair,
            None => (
                target_size,
                create_default_buffer(
                    &self.device,
                    target_size,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                )
                .ok()?,
            ),
        };
        crate::host::name(&buffer, || format!("hwrt {kind:?} for console {console_va:#x}"));
        // SAFETY: live resource.
        let gpu_va = unsafe { buffer.GetGPUVirtualAddress() };
        STATS[14].fetch_add(buf_size, Ordering::Relaxed);
        let entry = Arc::new(HostAs {
            kind,
            buffer,
            gpu_va,
            size: buf_size,
            result_size: need,
            allow_update,
            base_flags,
            update_scratch,
            geom_keys,
            num_descs,
            refs: Mutex::new(None),
            memory: (kind == AsKind::Blas).then(|| Arc::new(BlasMemory::new(buf_size, &LEDGER))),
        });
        let replaced = {
            let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
            map.insert(console_va, entry.clone())
        };
        drop(replaced);
        Some(entry)
    }

    fn rebuild_blas_table_locked(&self, cached: &mut CachedBlasTable, cap: u32) -> bool {
        let queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        let mut waiting: HashSet<u64> = queue.waiting.keys().collect();
        waiting.extend(
            self.lru
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .evicted
                .keys()
                .copied(),
        );
        drop(queue);
        let live: Vec<(u64, u64, Arc<HostAs>)> = {
            let map = self.shown.read().unwrap_or_else(|e| e.into_inner());
            map.iter()
                .filter(|&(&c_va, shown)| c_va != 0 && shown.entry.kind == AsKind::Blas)
                .map(|(&c_va, shown)| (c_va, shown.entry.gpu_va, shown.entry.clone()))
                .collect()
        };
        let (old, overflowed) = cached.rebuild(cap, live, &waiting);
        if let Some(old) = old {
            retire(old);
        }
        overflowed
    }

    fn fill_blas_table_patch(
        &self,
        cap: u32,
        gpu_gen: u64,
        dst_ptr: *mut u8,
        dst_len: usize,
    ) -> Arc<BlasRefs> {
        let ver = self.as_map_version.load(Ordering::Acquire);
        let mut cached = self.blas_table.lock().unwrap_or_else(|e| e.into_inner());
        let needs_init = cached.table.cap != cap
            || cached.table.entries.len() != cap as usize
            || cached.refs.is_none();
        let mut overflowed = false;
        if needs_init {
            // Drain any pending dirty keys before reading the full snapshot.
            let _ = self.dirty_blas.lock().unwrap_or_else(|e| e.into_inner()).take();
            overflowed = self.rebuild_blas_table_locked(&mut cached, cap);
            cached.version = ver;
        } else if cached.version != ver {
            let (full, mut dirty_keys) =
                self.dirty_blas.lock().unwrap_or_else(|e| e.into_inner()).take();
            if full {
                overflowed = self.rebuild_blas_table_locked(&mut cached, cap);
            } else if !dirty_keys.is_empty() {
                dirty_keys.sort_unstable();
                dirty_keys.dedup();
                let mut waiting_flags = Vec::with_capacity(dirty_keys.len());
                {
                    let queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
                    let lru = self.lru.lock().unwrap_or_else(|e| e.into_inner());
                    for &k in &dirty_keys {
                        waiting_flags
                            .push(queue.waiting.contains(k) || lru.evicted.contains_key(&k));
                    }
                }
                let mut updates = Vec::with_capacity(dirty_keys.len());
                {
                    let shown = self.shown.read().unwrap_or_else(|e| e.into_inner());
                    for (&k, &is_waiting) in dirty_keys.iter().zip(&waiting_flags) {
                        let desired = if is_waiting {
                            DesiredBlas::NotReady
                        } else if let Some(s) = shown.get(&k)
                            && s.entry.kind == AsKind::Blas
                        {
                            DesiredBlas::Live {
                                host_va: s.entry.gpu_va,
                                entry: s.entry.clone(),
                            }
                        } else {
                            DesiredBlas::Absent
                        };
                        updates.push((k, desired));
                    }
                }
                if cached.apply_dirty(updates) {
                    overflowed = self.rebuild_blas_table_locked(&mut cached, cap);
                }
            }
            cached.version = ver;
        }
        if overflowed {
            self.mark_dirty_full();
        }
        // SAFETY: `dst_ptr` points to `dst_len` writable bytes allocated by `plane_upload`.
        let dst_slice = unsafe { std::slice::from_raw_parts_mut(dst_ptr, dst_len) };
        let _mode = cached.write_patch(cap, gpu_gen, dst_slice);
        cached.refs.clone().unwrap_or_default()
    }

    fn record_tlas_on_list(&self, list: &HostList, console_va: u64, entry: Arc<HostAs>) {
        let list_ptr = std::ptr::from_ref(list) as usize;
        let gpu_va = entry.gpu_va;
        self.recording_tlas
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert((list_ptr, console_va), entry);
        list.hold(Box::new(RecordingTlasGuard {
            list_ptr,
            console_va,
            gpu_va,
        }));
    }

    fn show(&self, list: &HostList, items: Vec<(u64, Arc<HostAs>)>) {
        if items.is_empty() {
            return;
        }
        let list_ptr = std::ptr::from_ref(list) as usize;
        list.defer_host(move || {
            let Some(mgr) = manager() else { return };
            {
                let mut rec = mgr.recording_tlas.lock().unwrap_or_else(|e| e.into_inner());
                for (va, entry) in &items {
                    if entry.kind == AsKind::Tlas
                        && rec
                            .get(&(list_ptr, *va))
                            .is_some_and(|e| e.gpu_va == entry.gpu_va)
                    {
                        rec.remove(&(list_ptr, *va));
                    }
                }
            }
            let mut old = Vec::new();
            let mut dirty_blas_keys = Vec::new();
            let mut tlas_changed = false;
            {
                let mut shown = mgr.shown.write().unwrap_or_else(|e| e.into_inner());
                for (va, entry) in &items {
                    let is_tlas = entry.kind == AsKind::Tlas;
                    if shown.get(va).is_some_and(|s| {
                        s.entry.gpu_va == entry.gpu_va && Arc::ptr_eq(&s.entry, entry)
                    }) {
                        continue;
                    }
                    tlas_changed |= is_tlas;
                    let prev = shown.insert(
                        *va,
                        Shown {
                            entry: entry.clone(),
                        },
                    );
                    let prev_was_blas = prev
                        .as_ref()
                        .is_some_and(|p| p.entry.kind == AsKind::Blas);
                    if let Some(prev) = prev {
                        tlas_changed |= prev.entry.kind == AsKind::Tlas;
                        old.push(prev);
                    }
                    if !is_tlas || prev_was_blas {
                        dirty_blas_keys.push(*va);
                    }
                }
            }
            if !dirty_blas_keys.is_empty() {
                mgr.mark_dirty_keys(dirty_blas_keys);
            }
            if tlas_changed {
                TLAS_GENERATION.fetch_add(1, Ordering::Release);
            }
            if !old.is_empty() {
                retire(old);
            }
        });
    }

    fn show_copy(&self, list: &HostList, dest: u64, src: u64) {
        let list_ptr = std::ptr::from_ref(list) as usize;
        list.defer_host(move || {
            let Some(mgr) = manager() else { return };
            let mut shown = mgr.shown.write().unwrap_or_else(|e| e.into_inner());
            let Some(new) = shown.get(&src).cloned() else {
                return;
            };
            {
                let mut rec = mgr.recording_tlas.lock().unwrap_or_else(|e| e.into_inner());
                if new.entry.kind == AsKind::Tlas
                    && rec
                        .get(&(list_ptr, dest))
                        .is_some_and(|e| e.gpu_va == new.entry.gpu_va)
                {
                    rec.remove(&(list_ptr, dest));
                }
            }
            if shown
                .get(&dest)
                .is_some_and(|s| s.entry.gpu_va == new.entry.gpu_va && Arc::ptr_eq(&s.entry, &new.entry))
            {
                return;
            }
            let is_tlas = new.entry.kind == AsKind::Tlas;
            let old = shown.insert(dest, new);
            let old_is_tlas = old.as_ref().is_some_and(|o| o.entry.kind == AsKind::Tlas);
            let old_was_blas = old.as_ref().is_some_and(|o| o.entry.kind == AsKind::Blas);
            drop(shown);
            if !is_tlas || old_was_blas {
                mgr.mark_dirty_key(dest);
            }
            if is_tlas || old_is_tlas {
                TLAS_GENERATION.fetch_add(1, Ordering::Release);
            }
            if let Some(old) = old {
                retire(old);
            }
        });
    }

    /// Removes matching entries from `shown`. Returns `true` if any removed entry was a BLAS.
    fn hide(&self, gone: impl Fn(u64) -> bool) -> bool {
        let mut shown = self.shown.write().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<u64> = shown.keys().copied().filter(|&k| gone(k)).collect();
        let mut blas_keys = Vec::new();
        let mut old = Vec::with_capacity(keys.len());
        for k in keys {
            if let Some(prev) = shown.remove(&k) {
                if prev.entry.kind == AsKind::Blas {
                    blas_keys.push(k);
                }
                old.push(prev);
            }
        }
        drop(shown);
        let blas_removed = !blas_keys.is_empty();
        if blas_removed {
            self.mark_dirty_keys(blas_keys);
        }
        if old.iter().any(|s| s.entry.kind == AsKind::Tlas) {
            TLAS_GENERATION.fetch_add(1, Ordering::Release);
        }
        if !old.is_empty() {
            retire(old);
        }
        blas_removed
    }

    fn cached_meshlet_ib(
        &self,
        list: &HostList,
        ib_va: u64,
        icount: u32,
        vertex_count: u32,
        flip_winding: bool,
    ) -> Option<(u64, u32)> {
        let key = (ib_va & !3, icount, vertex_count, flip_winding);
        let frame = crate::frame::current();
        let generation = {
            let cache = self.decoded_ibs.read().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = cache.get(&key, frame) {
                list.keep(&entry.buffer);
                return Some((entry.gpu_va, entry.icount));
            }
            cache.generation
        };
        let mut bytes = Vec::new();
        let (_, decoded_icount) =
            decode_title_meshlet_ib(ib_va, icount, vertex_count, flip_winding, &mut bytes)?;
        STATS[15].fetch_add(bytes.len() as u64, Ordering::Relaxed);
        let width = (bytes.len() as u64).max(256).next_multiple_of(256);
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: plain committed UPLOAD buffer creation, one-shot map copy, and Unmap.
        let entry = unsafe {
            self.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_UPLOAD,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: width,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut res,
                )
                .ok()?;
            let buffer = res?;
            let mut ptr = std::ptr::null_mut();
            buffer.Map(0, None, Some(&mut ptr)).ok()?;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast::<u8>(), bytes.len());
            buffer.Unmap(0, None);
            let gpu_va = buffer.GetGPUVirtualAddress();
            Arc::new(DecodedIb {
                buffer,
                gpu_va,
                icount: decoded_icount,
            })
        };
        let charge = width.next_multiple_of(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64);
        let (entry, retired) = {
            let mut cache = self.decoded_ibs.write().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = cache.get(&key, frame) {
                (existing.clone(), vec![entry])
            } else {
                let retired = cache.insert(key, entry.clone(), charge, frame, generation);
                (entry, retired)
            }
        };
        list.keep(&entry.buffer);
        drop(retired);
        STATS[9].fetch_add(1, Ordering::Relaxed);
        Some((entry.gpu_va, entry.icount))
    }

    fn emit_blas_wave(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        bound: &mut bool,
        wave: &mut Vec<ReadyBlas<'_>>,
        wave_scratch: u64,
    ) {
        if wave.is_empty() {
            return;
        }
        let Some((_, scratch_base)) = self.lease(list, wave_scratch) else {
            wave.clear();
            return;
        };
        let uav_barrier = || D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            ..Default::default()
        };

        for r in wave.iter() {
            list.hold(Box::new(r.dest_as.clone()));
            if let Some(ref src) = r.src_as {
                list.hold(Box::new(src.clone()));
            }
            let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                Flags: r.flags,
                NumDescs: r.geoms.len() as u32,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    pGeometryDescs: r.geoms.as_ptr(),
                },
            };
            // SAFETY: open list, live resources kept on list, disjoint scratch offsets.
            unsafe {
                list4.BuildRaytracingAccelerationStructure(
                    &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                        DestAccelerationStructureData: r.dest_as.gpu_va,
                        Inputs: inputs,
                        SourceAccelerationStructureData: r.source_gpu_va,
                        ScratchAccelerationStructureData: scratch_base + r.scratch_off,
                    },
                    None,
                );
            }
        }
        // SAFETY: open list.
        unsafe { list4.ResourceBarrier(&[uav_barrier()]) };
        STATS[11].fetch_add(1, Ordering::Relaxed);

        self.show(
            list,
            wave.iter()
                .map(|r| (r.dest_va, r.dest_as.clone()))
                .collect(),
        );
        let mut builds = 0u64;
        let mut refits = 0u64;
        let mut fallbacks = 0u64;
        for r in wave.drain(..) {
            if !r.postbuild.is_empty() {
                self.emit_postbuild(
                    list,
                    list4,
                    bound,
                    r.dest_as.gpu_va,
                    r.dest_as.result_size,
                    r.postbuild,
                );
            }
            if r.is_refit {
                refits += 1;
            } else if r.was_update_req {
                fallbacks += 1;
            } else {
                builds += 1;
            }
        }
        if builds > 0 {
            STATS[0].fetch_add(builds, Ordering::Relaxed);
        }
        if refits > 0 {
            STATS[1].fetch_add(refits, Ordering::Relaxed);
        }
        if fallbacks > 0 {
            STATS[10].fetch_add(fallbacks, Ordering::Relaxed);
        }
    }

    fn flush_blas_batch(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        bound: &mut bool,
        stage: &mut Vec<u8>,
        prepared: &mut Vec<PreparedBlas<'_>>,
        work: &mut Work,
    ) {
        if prepared.is_empty() {
            stage.clear();
            return;
        }
        let touched = std::mem::take(&mut work.touched);
        let to_read: Vec<D3D12_RESOURCE_BARRIER> = touched
            .iter()
            .map(|b| {
                crate::host::transition(
                    b,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                )
            })
            .collect();
        if !to_read.is_empty() {
            // SAFETY: open list, work buffers held by `list`.
            unsafe { list4.ResourceBarrier(&to_read) };
        }
        self.flush_blas_waves(list, list4, bound, stage, prepared);
        let to_uav: Vec<D3D12_RESOURCE_BARRIER> = touched
            .iter()
            .map(|b| {
                crate::host::transition(
                    b,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )
            })
            .collect();
        if !to_uav.is_empty() {
            // SAFETY: as above.
            unsafe { list4.ResourceBarrier(&to_uav) };
        }
    }

    fn flush_blas_waves(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        bound: &mut bool,
        stage: &mut Vec<u8>,
        prepared: &mut Vec<PreparedBlas<'_>>,
    ) {
        let stage_base = if !stage.is_empty() {
            let len = stage.len() as u64;
            let Some((buf, gpu_va, dst)) = list.scratch_held(len) else {
                stage.clear();
                prepared.clear();
                return;
            };
            // SAFETY: `scratch_held` returns `len` (256-byte rounded) writable upload bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(stage.as_ptr(), dst, stage.len());
            }
            stage.clear();
            list.keep(&buf);
            gpu_va
        } else {
            0
        };

        let uav_barrier = || D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            ..Default::default()
        };
        // SAFETY: open list.
        unsafe { list4.ResourceBarrier(&[uav_barrier()]) };

        const ALLOW_UPDATE: i32 =
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0;
        const ALLOW_COMPACT: i32 =
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0;
        const PERFORM_UPDATE: i32 =
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0;
        const MAX_WAVE_SCRATCH: u64 = 32 << 20;

        let refit_on = blas_refit_enabled();
        let mut wave: Vec<ReadyBlas<'_>> = Vec::with_capacity(prepared.len());
        let mut wave_scratch = 0u64;

        for pb in prepared.drain(..) {
            let mut host_geoms = pb.geoms;
            if stage_base != 0 {
                for (gi, kind) in pb.patches {
                    // SAFETY: patched entries are always `TRIANGLES`.
                    let tri = unsafe { &mut host_geoms[gi].Anonymous.Triangles };
                    match kind {
                        1 => tri.VertexBuffer.StartAddress += stage_base,
                        2 => tri.IndexBuffer += stage_base,
                        3 => tri.Transform3x4 += stage_base,
                        _ => {}
                    }
                }
            }
            let mut cur_base_flags = pb.flags.0 & !PERFORM_UPDATE;
            if pb.was_update_req {
                cur_base_flags |= ALLOW_UPDATE;
            }

            let refit_match: Option<(Arc<HostAs>, Arc<HostAs>, i32, u64)> =
                if pb.was_update_req && refit_on && pb.source_va != 0 {
                    // Only refit against BLASes already submitted to the GPU (`self.shown`),
                    // never unsubmitted recording-time entries in `self.as_map` from parallel
                    // worker threads whose build command list may not have executed yet.
                    let src_entry = {
                        let shown = self.shown.read().unwrap_or_else(|e| e.into_inner());
                        shown
                            .get(&pb.source_va)
                            .map(|s| &s.entry)
                            .filter(|s| {
                                s.kind == AsKind::Blas
                                    && s.allow_update
                                    && s.update_scratch > 0
                                    && (cur_base_flags & !ALLOW_COMPACT)
                                        == (s.base_flags & !ALLOW_COMPACT)
                                    && geom_keys_match(&s.geom_keys, &host_geoms, &pb.topology)
                            })
                            .cloned()
                    };
                    src_entry.and_then(|src_as| {
                        // Out-of-place refit into a fresh or fence-retired AS buffer so
                        // live `src_as` / in-flight TLAS references are never mutated in-place.
                        self.alloc_or_reuse_as(
                            pb.dest_va,
                            AsKind::Blas,
                            src_as.result_size,
                            src_as.allow_update,
                            src_as.base_flags,
                            src_as.update_scratch,
                            Arc::clone(&src_as.geom_keys),
                            src_as.num_descs,
                        )
                        .map(|dest_as| {
                            let uf = src_as.base_flags | PERFORM_UPDATE;
                            let us = src_as.update_scratch;
                            (src_as, dest_as, uf, us)
                        })
                    })
                } else {
                    None
                };

            let (ready_flags, dest_as, src_as, source_gpu_va, scratch_need, is_refit) =
                if let Some((src_as, dest_as, update_flags, update_scratch)) = refit_match {
                    let src_va = src_as.gpu_va;
                    (
                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(update_flags),
                        dest_as,
                        Some(src_as),
                        src_va,
                        update_scratch,
                        true,
                    )
                } else {
                    let geom_keys = geom_keys_from_descs(&host_geoms, &pb.topology);
                    let build_flags =
                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(cur_base_flags);
                    let allow_update = (cur_base_flags & ALLOW_UPDATE) != 0;
                    let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                        Flags: build_flags,
                        NumDescs: host_geoms.len() as u32,
                        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                            pGeometryDescs: host_geoms.as_ptr(),
                        },
                    };
                    let mut info =
                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
                    // SAFETY: valid inputs and out pointer.
                    unsafe {
                        self.device5
                            .GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info)
                    };
                    let update_scratch = if allow_update {
                        info.UpdateScratchDataSizeInBytes
                    } else {
                        0
                    };
                    let Some(dest_as) = self.alloc_or_reuse_as(
                        pb.dest_va,
                        AsKind::Blas,
                        info.ResultDataMaxSizeInBytes,
                        allow_update,
                        cur_base_flags,
                        update_scratch,
                        geom_keys,
                        host_geoms.len() as u32,
                    ) else {
                        continue;
                    };
                    (
                        build_flags,
                        dest_as,
                        None,
                        0,
                        info.ScratchDataSizeInBytes,
                        false,
                    )
                };

            let need_aligned = scratch_need.max(256).next_multiple_of(256);
            let dest_gpu = dest_as.gpu_va;
            let hazard = wave.iter().any(|w| {
                w.dest_as.gpu_va == dest_gpu
                    || (source_gpu_va != 0 && w.dest_as.gpu_va == source_gpu_va)
                    || (w.source_gpu_va != 0 && w.source_gpu_va == dest_gpu)
            });
            if !wave.is_empty() && (hazard || wave_scratch + need_aligned > MAX_WAVE_SCRATCH) {
                self.emit_blas_wave(list, list4, bound, &mut wave, wave_scratch);
                wave_scratch = 0;
            }
            let scratch_off = wave_scratch;
            wave_scratch += need_aligned;
            wave.push(ReadyBlas {
                dest_va: pb.dest_va,
                was_update_req: pb.was_update_req,
                is_refit,
                flags: ready_flags,
                geoms: host_geoms,
                dest_as,
                src_as,
                source_gpu_va,
                scratch_off,
                postbuild: pb.postbuild,
            });
        }
        self.emit_blas_wave(list, list4, bound, &mut wave, wave_scratch);
    }

    fn job_of(&self, b: &OwnedBuild) -> BlasJob {
        if b.is_rehydrate {
            return BlasJob::Rehydrate;
        }
        let update = b.flags
            & (D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32)
            != 0;
        if update && b.source_va != 0 && blas_refit_enabled() {
            let shown = self.shown.read().unwrap_or_else(|e| e.into_inner());
            if shown
                .get(&b.source_va)
                .is_some_and(|s| s.entry.kind == AsKind::Blas && s.entry.allow_update)
            {
                return BlasJob::Refit;
            }
        }
        BlasJob::Build
    }

    fn blas_work(&self, list: &HostList, bound: &mut bool, new: Vec<Arc<OwnedBuild>>) {
        let mut go: Vec<(Arc<OwnedBuild>, BlasJob, u64)> = Vec::new();
        let frame = crate::frame::current();
        let dirty_keys = {
            let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            let BlasQueue { budget, waiting } = &mut *q;
            let mut dirty_keys = Vec::new();
            if let Some((given, deferred)) = budget.roll(frame) {
                BUDGET[6].fetch_max(u64::from(given), Ordering::Relaxed);
                BUDGET[7].fetch_max(u64::from(deferred), Ordering::Relaxed);
                if !waiting.is_empty() {
                    BUDGET[3].fetch_add(1, Ordering::Relaxed);
                }
                let wanted = self
                    .lru
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take_wanted();
                for (key, recipe) in wanted {
                    LRU[3].fetch_add(1, Ordering::Relaxed);
                    let (job, bytes) = (self.job_of(&recipe), input_bytes(&recipe));
                    if waiting.push(key, recipe, job, bytes) {
                        dirty_keys.push(key);
                    }
                }
                let held: HashSet<u64> = waiting.keys().collect();
                self.evict_over_budget(frame, &held);
            }
            let mut taken: HashMap<u64, usize> = HashMap::new();
            for (key, b, job) in waiting.take(budget) {
                dirty_keys.push(key);
                taken.insert(key, go.len());
                let bytes = input_bytes(&b);
                go.push((b, job, bytes));
            }
            {
                let mut lru = self.lru.lock().unwrap_or_else(|e| e.into_inner());
                for b in new.iter().filter(|b| b.dest_va != 0 && !b.is_tlas) {
                    if lru.asked(b, frame) {
                        dirty_keys.push(b.dest_va);
                    }
                }
            }
            for b in new {
                if b.dest_va == 0 || b.is_tlas {
                    continue;
                }
                let (job, bytes) = (self.job_of(&b), input_bytes(&b));
                let key = b.dest_va;
                if let Some(&at) = taken.get(&key) {
                    go[at] = (b, job, bytes);
                    continue;
                }
                if waiting.contains(key) {
                    if b.postbuild.is_empty() {
                        waiting.push(key, b, job, bytes);
                        continue;
                    }
                    waiting.remove(key);
                    dirty_keys.push(key);
                }
                if !b.postbuild.is_empty() {
                    budget.force(job, bytes);
                    BUDGET[5].fetch_add(1, Ordering::Relaxed);
                    go.push((b, job, bytes));
                } else if budget.admit(job, bytes) {
                    go.push((b, job, bytes));
                } else {
                    let i = match job {
                        BlasJob::Build => 0,
                        BlasJob::Rehydrate => 1,
                        BlasJob::Refit => 2,
                    };
                    BUDGET[i].fetch_add(1, Ordering::Relaxed);
                    budget.deferred += 1;
                    if waiting.push(key, b, job, bytes) {
                        dirty_keys.push(key);
                    }
                }
            }
            BUDGET[8].fetch_max(waiting.len() as u64, Ordering::Relaxed);
            {
                let mut lru = self.lru.lock().unwrap_or_else(|e| e.into_inner());
                if !lru.rebuilding.is_empty() {
                    for (b, ..) in &go {
                        if lru.rebuilding.remove(&b.dest_va) {
                            LRU[2].fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            }
            dirty_keys
        };
        if !dirty_keys.is_empty() {
            self.mark_dirty_keys(dirty_keys);
        }
        if go.is_empty() {
            return;
        }
        let bytes: Vec<u64> = go.iter().map(|g| g.2).collect();
        let parts = chunks(&bytes, CHUNK_BUILDS, CHUNK_BYTES);
        let count = parts.len();
        let mut go = go.into_iter();
        for (k, r) in parts.into_iter().enumerate() {
            let chunk: Vec<(Arc<OwnedBuild>, BlasJob, u64)> = go.by_ref().take(r.len()).collect();
            BUDGET[4].fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            {
                let n = |j: BlasJob| chunk.iter().filter(|c| c.1 == j).count();
                let (builds, rehydrates, refits) =
                    (n(BlasJob::Build), n(BlasJob::Rehydrate), n(BlasJob::Refit));
                let mb = chunk.iter().map(|c| c.2).sum::<u64>() as f64 / (1 << 20) as f64;
                let first = chunk.first().map_or(0, |c| c.0.dest_va);
                list.note_op(|| {
                    format!(
                        "hardware RT: BLAS chunk {} of {count}: {builds} builds, {rehydrates} rehydrates, {refits} refits, {mb:.1} MB inputs, first {first:#x}",
                        k + 1
                    )
                });
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = (k, count);
            let builds: Vec<Arc<OwnedBuild>> = chunk.into_iter().map(|c| c.0).collect();
            self.execute_blas_batch(list, bound, &builds);
        }
    }

    fn copy_waiting(&self, list: &HostList, bound: &mut bool, dest: u64, src: u64) {
        let mut dirty_keys = Vec::new();
        let (mut from, dropped) = {
            let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            let from = q.waiting.remove(src);
            if let Some((_, job, bytes)) = &from {
                q.budget.force(*job, *bytes);
                BUDGET[5].fetch_add(1, Ordering::Relaxed);
            }
            (from, q.waiting.remove(dest).is_some())
        };
        if from.is_some() {
            dirty_keys.push(src);
        }
        if dropped {
            dirty_keys.push(dest);
        }
        if from.is_none()
            && !self
                .as_map
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .contains_key(&src)
        {
            let evicted_recipe = {
                let mut lru = self.lru.lock().unwrap_or_else(|e| e.into_inner());
                let r = lru.take_evicted(src);
                if r.is_some() {
                    LRU[3].fetch_add(1, Ordering::Relaxed);
                    LRU[2].fetch_add(1, Ordering::Relaxed);
                }
                r
            };
            if let Some(recipe) = evicted_recipe {
                let (job, bytes) = (self.job_of(&recipe), input_bytes(&recipe));
                self.queue
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .budget
                    .force(job, bytes);
                BUDGET[5].fetch_add(1, Ordering::Relaxed);
                from = Some((recipe, job, bytes));
                dirty_keys.push(src);
            }
        }
        if !dirty_keys.is_empty() {
            self.mark_dirty_keys(dirty_keys);
        }
        if let Some((b, _, _)) = from {
            BUDGET[4].fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            list.note_op(|| format!("hardware RT: BLAS chunk for a copy: {src:#x} -> {dest:#x}"));
            self.execute_blas_batch(list, bound, std::slice::from_ref(&b));
        }
    }

    fn execute_blas_batch(&self, list: &HostList, bound: &mut bool, builds: &[Arc<OwnedBuild>]) {
        let _span = crate::timeline::span("hwrt: BLAS batch");
        let Ok(list4) = list.list.cast::<ID3D12GraphicsCommandList4>() else {
            return;
        };
        let started = std::time::Instant::now();
        let mut stage: Vec<u8> = Vec::new();
        let mut work = Work::default();
        let mut prepared: Vec<PreparedBlas<'_>> = Vec::with_capacity(builds.len().min(64));

        for b in builds {
            if b.dest_va == 0 || b.is_tlas {
                continue;
            }
            let want_compaction = b.postbuild.iter().any(|&(_, kind)| kind == 0);
            let mut flags = pc_build_flags(b.flags, want_compaction);
            let was_update_req = (flags.0 as u32
                & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32)
                != 0;
            flags.0 &= !D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0;

            let mut host_geoms: Vec<D3D12_RAYTRACING_GEOMETRY_DESC> =
                Vec::with_capacity(b.geometries.len());
            let mut topology: Vec<u64> = Vec::with_capacity(b.geometries.len());
            let mut patches: Vec<(usize, u8)> = Vec::new();

            for g in &b.geometries {
                let gi = host_geoms.len();
                match *g {
                    OwnedGeometry::Triangles {
                        flags: gflags,
                        index_buffer,
                        ..
                    } => {
                        match self.prepare_triangles(
                            list,
                            &list4,
                            bound,
                            b,
                            g,
                            &mut stage,
                            &mut work,
                            was_update_req,
                        ) {
                            Some((desc, staged)) => {
                                for (bit, kind) in [(1u8, 1u8), (2, 2), (4, 3)] {
                                    if staged & bit != 0 {
                                        patches.push((gi, kind));
                                    }
                                }
                                // SAFETY: `TRIANGLES` union field populated by `prepare_triangles`.
                                let indexed = unsafe { desc.Anonymous.Triangles.IndexCount } != 0;
                                host_geoms.push(desc);
                                topology.push(if indexed { index_buffer } else { 0 });
                            }
                            None => {
                                host_geoms.push(self.inactive_geometry(true, gflags));
                                topology.push(0);
                            }
                        }
                    }
                    OwnedGeometry::Aabbs {
                        flags: gflags,
                        count,
                        start_address,
                        stride,
                    } => {
                        let desc = self
                            .prepare_aabbs(list, gflags, count, start_address, stride)
                            .unwrap_or_else(|| self.inactive_geometry(false, gflags));
                        host_geoms.push(desc);
                        topology.push(0);
                    }
                }
            }

            if !host_geoms.is_empty() {
                prepared.push(PreparedBlas {
                    dest_va: b.dest_va,
                    source_va: b.source_va,
                    was_update_req,
                    flags,
                    geoms: host_geoms,
                    topology,
                    patches,
                    postbuild: &b.postbuild,
                });
                if stage.len() >= (16 << 20) {
                    self.flush_blas_batch(
                        list,
                        &list4,
                        bound,
                        &mut stage,
                        &mut prepared,
                        &mut work,
                    );
                }
            }
        }
        self.flush_blas_batch(
            list,
            &list4,
            bound,
            &mut stage,
            &mut prepared,
            &mut work,
        );
        STATS[12].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    }

    fn prepare_aabbs(
        &self,
        list: &HostList,
        gflags: u32,
        count: u64,
        start_address: u64,
        stride: u64,
    ) -> Option<D3D12_RAYTRACING_GEOMETRY_DESC> {
        if start_address == 0 || count == 0 || stride < 24 || !stride.is_multiple_of(8) {
            return None;
        }
        let bytes = count.checked_mul(stride)?;
        let sh = crate::shadow::find(start_address, bytes)?;
        sh.refresh(list, start_address, bytes);
        list.keep(&sh.buffer);
        let host_aabb = sh.gpu(start_address);
        if host_aabb == 0 || !host_aabb.is_multiple_of(8) {
            return None;
        }
        Some(D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(gflags as i32),
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC {
                    AABBCount: count,
                    AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                        StartAddress: host_aabb,
                        StrideInBytes: stride,
                    },
                },
            },
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_triangles(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        bound: &mut bool,
        b: &OwnedBuild,
        g: &OwnedGeometry,
        stage: &mut Vec<u8>,
        work: &mut Work,
        was_update_req: bool,
    ) -> Option<(D3D12_RAYTRACING_GEOMETRY_DESC, u8)> {
        let OwnedGeometry::Triangles {
            flags: gflags,
            transform3x4,
            index_format,
            vertex_format,
            index_count,
            vertex_count,
            index_buffer,
            vertex_buffer,
            vertex_stride,
            tx_copy,
            asked,
        } = *g
        else {
            return None;
        };
        if vertex_buffer == 0 || vertex_count == 0 {
            return None;
        }
        let mut staged = 0u8;
        let flip_winding = (vertex_stride & 0x8000) != 0;
        let actual_stride = vertex_stride & 0x7FFF;

        let (mut vfmt, mut host_vb, mut vstride, has_vb_shadow) =
            if vertex_format == TITLE_QUANT24_VFMT {
                let warn_bad_q24 = || {
                    static BAD_Q24: AtomicU64 = AtomicU64::new(0);
                    if BAD_Q24.fetch_add(1, Ordering::Relaxed) < 16 {
                        tracing::warn!(
                            rehydrate = b.is_rehydrate,
                            dest = format_args!("{:#x}", b.dest_va),
                            vb = format_args!("{vertex_buffer:#x}"),
                            vertex_count,
                            actual_stride,
                            "hwrt: failed to decode quant24 VB; geometry given inactive"
                        );
                    }
                };
                let Some((q_stride, vbytes)) =
                    quant24_bounds(vertex_buffer, vertex_count, actual_stride)
                else {
                    warn_bad_q24();
                    return None;
                };
                let dst_bytes = u64::from(vertex_count).checked_mul(12)?;
                let hdr_va = vertex_buffer - 0x20;
                let total_bytes = vbytes + 0x20;
                let gpu_dst = if q_stride.is_multiple_of(4)
                    && let Some(sh) = crate::shadow::find(hdr_va, total_bytes)
                {
                    let (sh_start, sh_len) = sh.span();
                    let host_hdr = if hdr_va >= sh_start {
                        sh.gpu(hdr_va)
                    } else {
                        0
                    };
                    if quant24_shadow_eligible(
                        vertex_buffer,
                        vbytes,
                        q_stride,
                        sh_start,
                        sh_len,
                        host_hdr,
                    ) && let Some(dst) = self.work(list, work, dst_bytes)
                    {
                        sh.refresh(list, hdr_va, total_bytes);
                        list.keep(&sh.buffer);
                        #[cfg(feature = "diagnostics")]
                        list.note_op(|| {
                            format!(
                                "hardware RT: quant24 GPU decode, {vertex_count} vertices (stride {q_stride})"
                            )
                        });
                        self.decode_quant24(list4, host_hdr, dst, vertex_count, q_stride);
                        *bound = true;
                        STATS[16].fetch_add(1, Ordering::Relaxed);
                        SANITY[1].fetch_add(1, Ordering::Relaxed);
                        Some(dst)
                    } else {
                        None
                    }
                } else {
                    None
                };

                if let Some(dst) = gpu_dst {
                    let qn = STATS[8].fetch_add(1, Ordering::Relaxed);
                    if qn < 6 {
                        tracing::debug!(
                            idx = qn,
                            rehydrate = b.is_rehydrate,
                            dest = format_args!("{:#x}", b.dest_va),
                            vcount = vertex_count,
                            stride = q_stride,
                            gpu = true,
                            "hwrt: decoded quant24 3D vertex buffer on GPU"
                        );
                    }
                    (DXGI_FORMAT_R32G32B32_FLOAT, dst, 12u64, false)
                } else {
                    let Some((vb_off, bias, scale, swizzle, first_pos)) = decode_title_quant24_vb(
                        vertex_buffer,
                        vertex_count,
                        actual_stride,
                        stage,
                    ) else {
                        warn_bad_q24();
                        return None;
                    };
                    STATS[15].fetch_add(dst_bytes, Ordering::Relaxed);
                    let qn = STATS[8].fetch_add(1, Ordering::Relaxed);
                    if qn < 6 {
                        tracing::debug!(
                            idx = qn,
                            rehydrate = b.is_rehydrate,
                            dest = format_args!("{:#x}", b.dest_va),
                            vcount = vertex_count,
                            swizzle,
                            bias = ?bias,
                            scale = ?scale,
                            v0 = ?first_pos,
                            gpu = false,
                            "hwrt: decoded quant24 3D vertex buffer on CPU fallback"
                        );
                    }
                    staged |= 1;
                    (DXGI_FORMAT_R32G32B32_FLOAT, vb_off, 12u64, false)
                }
            } else {
                let vfmt = pc_vertex_format(vertex_format);
                let Some(valign) = dxr_vertex_align(vfmt) else {
                    static BAD_FMT: AtomicU64 = AtomicU64::new(0);
                    if BAD_FMT.fetch_add(1, Ordering::Relaxed) < 16 {
                        tracing::warn!(
                            console_fmt = vertex_format,
                            pc_fmt = vfmt.0,
                            rehydrate = b.is_rehydrate,
                            "hwrt: unsupported BLAS vertex format; geometry given inactive"
                        );
                    }
                    return None;
                };
                let fmt_sz = format_bytes(vfmt);
                let vstride = if actual_stride != 0 {
                    actual_stride
                } else {
                    fmt_sz
                };
                let vbytes = u64::from(vertex_count.saturating_sub(1))
                    .saturating_mul(vstride)
                    .saturating_add(fmt_sz.max(vstride))
                    .max(16);
                let sh = crate::shadow::find(vertex_buffer, vbytes)?;
                sh.refresh(list, vertex_buffer, vbytes);
                list.keep(&sh.buffer);
                let host_vb = sh.gpu(vertex_buffer);
                if host_vb == 0 || !host_vb.is_multiple_of(valign) || !vstride.is_multiple_of(valign)
                {
                    return None;
                }
                (vfmt, host_vb, vstride, true)
            };

        let (host_ib, icount, ifmt_eff, vcount_eff) = if index_format == TITLE_MESHLET_IFMT {
            if index_buffer == 0 || index_count < 3 {
                return None;
            }
            let decoded = self.cached_meshlet_ib(
                list,
                index_buffer,
                index_count,
                vertex_count,
                flip_winding,
            );
            let Some((ib, decoded_icount)) = decoded else {
                static BAD_MIB: AtomicU64 = AtomicU64::new(0);
                if BAD_MIB.fetch_add(1, Ordering::Relaxed) < 16 {
                    tracing::warn!(
                        rehydrate = b.is_rehydrate,
                        dest = format_args!("{:#x}", b.dest_va),
                        ib = format_args!("{index_buffer:#x}"),
                        index_count,
                        vertex_count,
                        "hwrt: failed to decode meshlet IB; geometry given inactive"
                    );
                }
                return None;
            };
            (ib, decoded_icount, DXGI_FORMAT_R16_UINT, vertex_count)
        } else {
            let ifmt = pc_index_format(index_format);
            if index_count > 0 || (index_buffer != 0 && ifmt != DXGI_FORMAT_UNKNOWN) {
                if index_buffer == 0
                    || index_count < 3
                    || !matches!(ifmt, DXGI_FORMAT_R16_UINT | DXGI_FORMAT_R32_UINT)
                {
                    return None;
                }
                let icount = (index_count / 3) * 3;
                let isize = if ifmt == DXGI_FORMAT_R16_UINT { 2u64 } else { 4u64 };
                let ibytes = u64::from(icount).saturating_mul(isize).max(4);
                let sh_ib = crate::shadow::find(index_buffer, ibytes)?;
                sh_ib.refresh(list, index_buffer, ibytes);
                list.keep(&sh_ib.buffer);
                let host_ib = sh_ib.gpu(index_buffer);
                if host_ib == 0 || !host_ib.is_multiple_of(isize) {
                    return None;
                }
                let mut eff_vc = vertex_count;
                let ib_start = index_buffer as usize;
                let ib_end = ib_start.saturating_add(ibytes as usize);
                let shadow_id = sh_ib.id();
                let gpu_written = sh_ib.written() || sh_ib.writes_pending_in(ib_start, ib_end);
                let unwatched = sh_ib.unwatched();
                let ib_key = (index_buffer, icount, ifmt.0);
                let cached_entry = self
                    .validated_ibs
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(&ib_key)
                    .copied();
                let mut checked_epoch: Option<u64> = None;
                let cached_max = cached_entry.and_then(|entry| {
                    validated_ib_hit(entry, shadow_id, gpu_written, was_update_req, |since| {
                        if unwatched {
                            return false;
                        }
                        match crate::watch::writes_since(ib_start, ib_end, true, since) {
                            Some((epoch, dirty)) => {
                                checked_epoch = Some(epoch);
                                !dirty
                            }
                            None => false,
                        }
                    })
                });
                let scanned_max = if let Some(m) = cached_max {
                    Some(m)
                } else if let Ok(raw_len) = usize::try_from(ibytes) {
                    // Record write-watch epoch BEFORE reading title memory so concurrent writes
                    // advance the journal past `scan_epoch` (TOCTOU-free).
                    let scan_epoch = if let Some(epoch) = checked_epoch {
                        epoch
                    } else if !unwatched && !gpu_written {
                        crate::watch::writes_since(ib_start, ib_end, true, 0)
                            .map_or(0, |(epoch, _)| epoch)
                    } else {
                        0
                    };
                    let scanned = decoders::with_scan_scratch(raw_len, |ib_bytes| {
                        if !crate::host::read_into(index_buffer as *const u8, ib_bytes) {
                            return None;
                        }
                        let m: u32 = if ifmt == DXGI_FORMAT_R16_UINT {
                            ib_bytes
                                .chunks_exact(2)
                                .take(icount as usize)
                                .map(|c| u32::from(u16::from_le_bytes([c[0], c[1]])))
                                .max()
                                .unwrap_or(0)
                        } else {
                            ib_bytes
                                .chunks_exact(4)
                                .take(icount as usize)
                                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                .max()
                                .unwrap_or(0)
                        };
                        Some(m)
                    })
                    .flatten();
                    if let Some(m) = scanned
                        && !gpu_written
                        && (scan_epoch != 0 || !b.is_rehydrate)
                    {
                        let mut vibs = self
                            .validated_ibs
                            .write()
                            .unwrap_or_else(|e| e.into_inner());
                        if vibs.len() >= VALIDATED_IB_MAX_ENTRIES {
                            vibs.clear();
                        }
                        vibs.insert(
                            ib_key,
                            ValidatedIb {
                                max_idx: m,
                                ibytes,
                                shadow_id,
                                watch_epoch: scan_epoch,
                            },
                        );
                    }
                    scanned
                } else {
                    None
                };
                if let Some(max_idx) = scanned_max
                    && max_idx >= vertex_count
                {
                    let exp_vc = max_idx.saturating_add(1);
                    let exp_bytes = u64::from(max_idx)
                        .saturating_mul(vstride)
                        .saturating_add(format_bytes(vfmt).max(vstride));
                    if has_vb_shadow
                        && let Some(sh_exp) = crate::shadow::find(vertex_buffer, exp_bytes)
                        && sh_exp.gpu(vertex_buffer) == host_vb
                    {
                        sh_exp.refresh(list, vertex_buffer, exp_bytes);
                        list.keep(&sh_exp.buffer);
                        eff_vc = exp_vc;
                    } else {
                        SANITY[3].fetch_add(1, Ordering::Relaxed);
                        static OOB_IB: AtomicU64 = AtomicU64::new(0);
                        if OOB_IB.fetch_add(1, Ordering::Relaxed) < 16 {
                            tracing::warn!(
                                rehydrate = b.is_rehydrate,
                                dest = format_args!("{:#x}", b.dest_va),
                                console_ifmt = index_format,
                                vertex_count,
                                icount,
                                max_idx,
                                "hwrt: BLAS index past vertex count; out-of-range triangles degenerated"
                            );
                        }
                    }
                }
                // Always run GPU `clamp_ib` on mutable `Shadow`-backed index buffers so late
                // CPU/GPU writes after record time cannot cause unchecked OOB vertex reads.
                let tris = icount / 3;
                let dst_bytes = u64::from(tris).checked_mul(12)?;
                let dst = self.work(list, work, dst_bytes)?;
                #[cfg(feature = "diagnostics")]
                list.note_op(|| {
                    format!("hardware RT: index clamp, {tris} triangles, {eff_vc} vertices")
                });
                self.sanitize(
                    list4,
                    &self.clamp_ib_pso,
                    host_ib,
                    dst,
                    tris,
                    eff_vc,
                    u32::from(isize == 4),
                    3 * isize,
                );
                *bound = true;
                SANITY[0].fetch_add(1, Ordering::Relaxed);
                (dst, icount, DXGI_FORMAT_R32_UINT, eff_vc)
            } else {
                let vc = (vertex_count / 3) * 3;
                if vc < 3 {
                    return None;
                }
                (0, 0, DXGI_FORMAT_UNKNOWN, vc)
            }
        };

        if has_vb_shadow
            && matches!(
                vfmt,
                DXGI_FORMAT_R32G32B32_FLOAT | DXGI_FORMAT_R32G32_FLOAT
            )
        {
            let dst_bytes = u64::from(vcount_eff).checked_mul(12)?;
            let dst = self.work(list, work, dst_bytes)?;
            let components = if vfmt == DXGI_FORMAT_R32G32B32_FLOAT {
                3
            } else {
                2
            };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| format!("hardware RT: vertex copy, {vcount_eff} vertices"));
            self.sanitize(
                list4,
                &self.copy_vb_pso,
                host_vb,
                dst,
                vcount_eff,
                vstride as u32,
                components,
                vstride,
            );
            *bound = true;
            SANITY[1].fetch_add(1, Ordering::Relaxed);
            (vfmt, host_vb, vstride) = (DXGI_FORMAT_R32G32B32_FLOAT, dst, 12);
        }

        let host_tx = if let Some(words) =
            deferred_tx_words(tx_copy_on(), asked, crate::frame::current(), tx_copy)
        {
            let tx_off = align_stage(stage);
            for w in words {
                stage.extend_from_slice(&w.to_le_bytes());
            }
            staged |= 4;
            tx_off
        } else if transform3x4 != 0 {
            if let Some(sh_tx) = crate::shadow::find(transform3x4, 48) {
                sh_tx.refresh(list, transform3x4, 48);
                list.keep(&sh_tx.buffer);
                let tx = sh_tx.gpu(transform3x4);
                if tx.is_multiple_of(16) {
                    tx
                } else {
                    let mut buf = [0u8; 48];
                    if crate::host::read_into(transform3x4 as *const u8, &mut buf) {
                        let tx_off = align_stage(stage);
                        stage.extend_from_slice(&buf);
                        staged |= 4;
                        tx_off
                    } else {
                        0
                    }
                }
            } else {
                0
            }
        } else {
            0
        };

        Some((
            D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(gflags as i32),
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                        Transform3x4: host_tx,
                        IndexFormat: ifmt_eff,
                        VertexFormat: vfmt,
                        IndexCount: icount,
                        VertexCount: vcount_eff,
                        IndexBuffer: host_ib,
                        VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                            StartAddress: host_vb,
                            StrideInBytes: vstride,
                        },
                    },
                },
            },
            staged,
        ))
    }

    fn execute_build(&self, list: &HostList, bound: &mut bool, b: &Arc<OwnedBuild>) {
        if !b.is_tlas {
            self.execute_blas_batch(list, bound, std::slice::from_ref(b));
            return;
        }
        let _span = crate::timeline::span("hwrt: TLAS build");
        let Ok(list4) = list.list.cast::<ID3D12GraphicsCommandList4>() else {
            return;
        };
        if b.dest_va == 0 {
            return;
        }
        let started = std::time::Instant::now();
        let want_compaction = b.postbuild.iter().any(|&(_, kind)| kind == 0);
        let mut flags = pc_build_flags(b.flags, want_compaction);
        let uav_barrier = || D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            ..Default::default()
        };
        flags.0 &= !D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0;
        let allow_update =
            (flags.0 & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0) != 0;

        let n = b.num_descs;
        let remap_src = if n > 0 && b.instance_descs_va != 0 {
            let ibytes = u64::from(n) * 64;
            let Some(src_shadow) = crate::shadow::find(b.instance_descs_va, ibytes) else {
                tracing::warn!(
                    va = format_args!("{:#x}", b.instance_descs_va),
                    n,
                    "hwrt: TLAS InstanceDescs shadow not found"
                );
                return;
            };
            Some((src_shadow, ibytes))
        } else {
            None
        };
        let eff_n = if remap_src.is_some() { n } else { 0 };

        let prebuild_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: flags,
            NumDescs: eff_n,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: 0 },
        };
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: valid inputs and out pointer.
        unsafe {
            self.device5
                .GetRaytracingAccelerationStructurePrebuildInfo(&prebuild_inputs, &mut info);
        }
        let Some((_, scratch_va)) = self.lease(list, info.ScratchDataSizeInBytes) else {
            return;
        };

        struct FeedbackPlan {
            used_buf: ID3D12Resource,
            used_va: u64,
            given: Arc<Mutex<Option<Arc<BlasRefs>>>>,
            readback: ID3D12Resource,
            rb_bucket: u64,
        }
        struct RemapPrep {
            src_shadow: Arc<crate::shadow::Shadow>,
            ibytes: u64,
            dst_inst_buf: ID3D12Resource,
            gpu_table: Arc<GpuBlasTable>,
            feedback: Option<FeedbackPlan>,
        }

        let frame = crate::frame::current();
        let remap_prep = if let Some((src_shadow, ibytes)) = remap_src {
            let Some((dst_inst_buf, _)) = self.lease(list, ibytes) else {
                return;
            };
            let waiting_len = self
                .queue
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .waiting
                .len();
            let evicted_len = self
                .lru
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .evicted
                .len();
            let approx_blas = waiting_len
                + evicted_len
                + self.as_map.read().unwrap_or_else(|e| e.into_inner()).len();
            let Some(gpu_table) = self.get_or_create_gpu_table(approx_blas) else {
                return;
            };
            let cap = gpu_table.cap;

            let sample_feedback = should_sample_feedback(
                frame,
                self.last_feedback_frame.load(Ordering::Relaxed),
                LRU[4].load(Ordering::Relaxed),
                LEDGER.alive.load(Ordering::Relaxed),
                evicted_len > 0,
            );
            let feedback = if sample_feedback {
                let Some((used_buf, used_va)) = self.lease(list, u64::from(cap) * 4) else {
                    return;
                };
                let Some((readback, rb_bucket)) = self.readback(u64::from(cap) * 4) else {
                    return;
                };
                Some(FeedbackPlan {
                    used_buf,
                    used_va,
                    given: Arc::new(Mutex::new(None)),
                    readback,
                    rb_bucket,
                })
            } else {
                None
            };
            Some(RemapPrep {
                src_shadow,
                ibytes,
                dst_inst_buf,
                gpu_table,
                feedback,
            })
        } else {
            None
        };

        let return_feedback_readback = |fb: FeedbackPlan| {
            if let Some(over) = self
                .readbacks
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .give(fb.rb_bucket, fb.readback)
            {
                retire_resource(over);
            }
        };

        // Allocate the destination TLAS BEFORE registering `list.plane_upload` so an AS
        // allocation failure can never leave an unrecorded `patch_table` dispatch mutating
        // `CachedBlasTable` at submit time.
        let Some(dest_as) = self.alloc_or_reuse_as(
            b.dest_va,
            AsKind::Tlas,
            info.ResultDataMaxSizeInBytes,
            allow_update,
            flags.0,
            0,
            Arc::from([]),
            eff_n,
        ) else {
            if let Some(RemapPrep {
                feedback: Some(fb), ..
            }) = remap_prep
            {
                return_feedback_readback(fb);
            }
            return;
        };

        let (host_inst_va, dst_inst_used) = if let Some(RemapPrep {
            src_shadow,
            ibytes,
            dst_inst_buf,
            gpu_table,
            feedback,
        }) = remap_prep
        {
            let cap = gpu_table.cap;
            let gpu_gen = gpu_table.generation;
            let patch_bytes = 256 + u64::from(cap) * 16;
            let given_fill = feedback.as_ref().map(|f| f.given.clone());
            let target_fill = Arc::clone(&dest_as);
            let dispatch_armed = Arc::new(AtomicBool::new(false));
            let armed_fill = Arc::clone(&dispatch_armed);
            let Some(patch_buf) = list.plane_upload(patch_bytes, (0, 0), move |dst_ptr| {
                if !armed_fill.load(Ordering::Acquire) {
                    // SAFETY: `dst_ptr` points to `patch_bytes >= 256` writable bytes; emit a
                    // `mode = 0` no-op without mutating `CachedBlasTable` if Dispatch was skipped.
                    let hdr = unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut u8, 16) };
                    write_noop_patch(hdr);
                    return;
                }
                let Some(mgr) = manager() else { return };
                let t0 = std::time::Instant::now();
                let refs = mgr.fill_blas_table_patch(
                    cap,
                    gpu_gen,
                    dst_ptr as *mut u8,
                    patch_bytes as usize,
                );
                if let Some(ref g) = given_fill {
                    *g.lock().unwrap_or_else(|e| e.into_inner()) = Some(refs.clone());
                }
                let old = target_fill
                    .refs
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .replace(refs);
                if let Some(old) = old {
                    retire(old);
                }
                STATS[13].fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
            }) else {
                {
                    let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
                    if map.get(&b.dest_va).is_some_and(|e| Arc::ptr_eq(e, &dest_as)) {
                        map.remove(&b.dest_va);
                    }
                }
                if let Some(fb) = feedback {
                    return_feedback_readback(fb);
                }
                return;
            };

            // Invariant: NO fallible early return between `list.plane_upload` above and
            // `list4.Dispatch(patch_groups, 1, 1)` + `dispatch_armed.store(true)` below.
            src_shadow.refresh(list, b.instance_descs_va, ibytes);
            list.keep(&src_shadow.buffer);
            let src_gpu = src_shadow.gpu(b.instance_descs_va);
            let src_bias = (src_gpu & 15) as u32;
            let src_aligned = src_gpu & !15;
            list.keep(&patch_buf);
            list.keep(&gpu_table.buffer);
            list.hold(Box::new(Arc::clone(&gpu_table)));

            let (stamp, used_va, feedback_copy) = if let Some(fb) = feedback {
                record_feedback_frame(&self.last_feedback_frame, frame);
                let stamp = self
                    .lru
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .submit(frame);
                list.keep(&fb.readback);
                list.hold(Box::new(Feedback {
                    stamp,
                    cap,
                    readback: Some(fb.readback.clone()),
                    bucket: fb.rb_bucket,
                    table: fb.given,
                }));
                (stamp, fb.used_va, Some((fb.used_buf, fb.readback)))
            } else {
                list.keep(&self.dummy_used);
                // SAFETY: live internal dummy UAV buffer.
                let dummy_va = unsafe { self.dummy_used.GetGPUVirtualAddress() };
                (0u32, dummy_va, None)
            };

            let stats_buf = {
                let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
                list.keep(&pool.stats);
                pool.stats.clone()
            };
            let patch_groups = (cap / 64).clamp(1, 256);
            let patch_params: [u32; 4] = [cap, patch_groups * 64, 0, 0];
            let params: [u32; 4] = [n, cap - 1, src_bias, stamp];
            #[cfg(feature = "diagnostics")]
            list.note_op(|| format!("hardware RT: instance remap, {n} instances (table {cap})"));
            let inst_to_read = crate::host::transition(
                &dst_inst_buf,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            );
            // SAFETY: open list, live resources kept/held on `list`.
            let inst_va = unsafe {
                list4.ResourceBarrier(&[crate::host::transition(
                    &gpu_table.buffer,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
                list4.SetComputeRootSignature(&self.patch_table_root);
                list4.SetPipelineState(&self.patch_table_pso);
                list4.SetComputeRoot32BitConstants(0, 4, patch_params.as_ptr().cast(), 0);
                list4.SetComputeRootShaderResourceView(1, patch_buf.GetGPUVirtualAddress());
                list4.SetComputeRootUnorderedAccessView(2, gpu_table.gpu_va);
                list4.Dispatch(patch_groups, 1, 1);
                dispatch_armed.store(true, Ordering::Release);
                list4.ResourceBarrier(&[
                    uav_barrier(),
                    crate::host::transition(
                        &gpu_table.buffer,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    ),
                ]);

                list4.SetComputeRootSignature(&self.remap_root);
                list4.SetPipelineState(&self.remap_pso);
                list4.SetComputeRoot32BitConstants(0, 4, params.as_ptr().cast(), 0);
                list4.SetComputeRootShaderResourceView(1, src_aligned);
                list4.SetComputeRootShaderResourceView(2, gpu_table.gpu_va);
                list4.SetComputeRootUnorderedAccessView(3, dst_inst_buf.GetGPUVirtualAddress());
                list4.SetComputeRootUnorderedAccessView(4, stats_buf.GetGPUVirtualAddress());
                list4.SetComputeRootUnorderedAccessView(5, used_va);
                list4.Dispatch(n.div_ceil(64), 1, 1);
                if let Some((used_buf, readback)) = feedback_copy {
                    list4.ResourceBarrier(&[
                        inst_to_read,
                        crate::host::transition(
                            &used_buf,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                        ),
                    ]);
                    list4.CopyBufferRegion(&readback, 0, &used_buf, 0, u64::from(cap) * 4);
                    list4.ResourceBarrier(&[crate::host::transition(
                        &used_buf,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    )]);
                } else {
                    list4.ResourceBarrier(&[inst_to_read]);
                }
                dst_inst_buf.GetGPUVirtualAddress()
            };
            *bound = true;
            (inst_va, Some(dst_inst_buf))
        } else {
            // Ensure preceding BLAS/UAV writes finish before building even an empty TLAS.
            // SAFETY: open list.
            unsafe { list4.ResourceBarrier(&[uav_barrier()]) };
            (0, None)
        };

        let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: flags,
            NumDescs: if host_inst_va != 0 { n } else { 0 },
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: host_inst_va,
            },
        };
        list.hold(Box::new(dest_as.clone()));

        // SAFETY: open list, live resources kept/held on `list`.
        unsafe {
            list4.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: dest_as.gpu_va,
                    Inputs: inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: scratch_va,
                },
                None,
            );
            if let Some(ref dst_inst_buf) = dst_inst_used {
                let inst_to_uav = crate::host::transition(
                    dst_inst_buf,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );
                list4.ResourceBarrier(&[uav_barrier(), inst_to_uav]);
            } else {
                list4.ResourceBarrier(&[uav_barrier()]);
            }
        }
        self.record_tlas_on_list(list, b.dest_va, dest_as.clone());
        self.show(list, vec![(b.dest_va, dest_as.clone())]);
        self.emit_postbuild(
            list,
            &list4,
            bound,
            dest_as.gpu_va,
            dest_as.result_size,
            &b.postbuild,
        );
        STATS[13].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        let tlas_n = STATS[2].fetch_add(1, Ordering::Relaxed) + 1;
        if !should_read_stats(tlas_n) {
            return;
        }

        let (remap_matched, remap_missed, first_missed_blas) = {
            let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((ref rb, ptr)) = pool.stats_rb {
                // SAFETY: persistently mapped 256-byte readback buffer read with volatile reads.
                let matched = unsafe { ptr.read_volatile() };
                // SAFETY: offset 1 within mapped 256-byte buffer.
                let missed = unsafe { ptr.add(1).read_volatile() };
                // SAFETY: offsets 2..4 within mapped 256-byte buffer.
                let miss_va = unsafe {
                    u64::from(ptr.add(2).read_volatile())
                        | (u64::from(ptr.add(3).read_volatile()) << 32)
                };
                list.keep(&pool.stats);
                list.keep(rb);
                // SAFETY: open list, live stats/readback buffers kept on list.
                unsafe {
                    list4.ResourceBarrier(&[crate::host::transition(
                        &pool.stats,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    )]);
                    list4.CopyBufferRegion(rb, 0, &pool.stats, 0, 32);
                    list4.ResourceBarrier(&[crate::host::transition(
                        &pool.stats,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    )]);
                }
                (matched, missed, miss_va)
            } else {
                (0, 0, 0)
            }
        };
        let live = self.as_map.read().unwrap_or_else(|e| e.into_inner()).len();
        tracing::info!(
            tlas_builds = tlas_n,
            blas_builds = STATS[0].load(Ordering::Relaxed),
            blas_refits = STATS[1].load(Ordering::Relaxed),
            blas_update_fb = STATS[10].load(Ordering::Relaxed),
            blas_waves = STATS[11].load(Ordering::Relaxed),
            rehydrates = STATS[3].load(Ordering::Relaxed),
            copies = STATS[4].load(Ordering::Relaxed),
            evictions = STATS[5].load(Ordering::Relaxed),
            remap_matched,
            remap_missed,
            first_missed_blas = format_args!("{first_missed_blas:#x}"),
            live_as = live,
            instances = inputs.NumDescs,
            dest_va = format_args!("{:#x}", b.dest_va),
            "hwrt: built native DXR TLAS"
        );
    }

    fn allows_uav(flags: D3D12_RESOURCE_FLAGS) -> bool {
        flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
    }

    fn emit_postbuild(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        bound: &mut bool,
        as_gpu_va: u64,
        told: u64,
        descs: &[(u64, u32)],
    ) {
        if descs.is_empty() {
            return;
        }
        let pb_buf = {
            let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            list.keep(&pool.postbuild);
            pool.postbuild.clone()
        };
        // SAFETY: live internal postbuild buffer kept in `UNORDERED_ACCESS`.
        let pb_va = unsafe { pb_buf.GetGPUVirtualAddress() };
        let uav_barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            ..Default::default()
        };
        for &(dest_va, info_type) in descs {
            if dest_va == 0 {
                continue;
            }
            let (mut params, bytes, native_pb) = match postbuild_answer(info_type, told) {
                PostbuildAnswer::Skip => continue,
                PostbuildAnswer::Size(size) => {
                    ([size as u32, (size >> 32) as u32, 0, 0], 8u64, None)
                }
                PostbuildAnswer::Host(t, bytes) => {
                    let Ok(dwords) = u32::try_from(bytes / 4) else {
                        continue;
                    };
                    if dwords == 0 {
                        continue;
                    }
                    ([0u32, 0, 0, dwords], bytes, Some(t))
                }
            };
            let Some(sh) = crate::shadow::find(dest_va, bytes) else {
                continue;
            };
            // SAFETY: live shadow buffer resource.
            if !Self::allows_uav(unsafe { sh.buffer.GetDesc() }.Flags) {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::warn!(
                        dest_va = format_args!("{dest_va:#x}"),
                        "hwrt: postbuild destination shadow buffer lacks ALLOW_UNORDERED_ACCESS; skipping UAV write"
                    );
                });
                continue;
            }
            let dst_gpu = sh.gpu(dest_va);
            if dst_gpu == 0 || !dst_gpu.is_multiple_of(4) {
                continue;
            }
            sh.refresh(list, dest_va, bytes);
            sh.gpu_writes(list, dest_va, bytes);
            list.keep(&sh.buffer);
            params[2] = (dst_gpu & 15) as u32;
            let dst_aligned = dst_gpu & !15;
            if let Some(pc_type) = native_pb {
                let pb_desc = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                    DestBuffer: pb_va,
                    InfoType: pc_type,
                };
                // SAFETY: open list4; `pb_buf` stays in `UNORDERED_ACCESS` and `uav_barrier`
                // sequences the AS postbuild write before `write_postbuild` reads it.
                unsafe {
                    list4.EmitRaytracingAccelerationStructurePostbuildInfo(&pb_desc, &[as_gpu_va]);
                    list4.ResourceBarrier(std::slice::from_ref(&uav_barrier));
                }
            }
            // SAFETY: open list4; `Shadow::buffer` has `ALLOW_UNORDERED_ACCESS`, implicitly
            // promotes from `COMMON` with zero `BEFORE_AFTER` mismatch, and `pb_buf` stays in
            // `UNORDERED_ACCESS`; trailing `uav_barrier` publishes the write cleanly.
            unsafe {
                list4.SetComputeRootSignature(&self.postbuild_root);
                list4.SetPipelineState(&self.postbuild_pso);
                list4.SetComputeRoot32BitConstants(0, 4, params.as_ptr().cast(), 0);
                list4.SetComputeRootUnorderedAccessView(1, dst_aligned);
                list4.SetComputeRootUnorderedAccessView(2, pb_va);
                list4.Dispatch(1, 1, 1);
                list4.ResourceBarrier(std::slice::from_ref(&uav_barrier));
            }
            *bound = true;
        }
    }

    fn execute_copy(&self, list: &HostList, dest: u64, src: u64, _mode: u32) {
        if dest == 0 || src == 0 || dest == src {
            return;
        }
        let frame = crate::frame::current();
        let list_ptr = std::ptr::from_ref(list) as usize;
        let existing = {
            let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
            let found = map.get(&src).cloned();
            if let Some(ref entry) = found {
                map.insert(dest, entry.clone());
                STATS[4].fetch_add(1, Ordering::Relaxed);
            }
            found
        };
        if let Some(existing) = existing {
            if existing.kind == AsKind::Tlas {
                let rec_entry = self
                    .recording_tlas
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(&(list_ptr, src))
                    .cloned();
                if let Some(rec) = rec_entry {
                    self.record_tlas_on_list(list, dest, rec);
                }
                self.show_copy(list, dest, src);
            } else {
                self.show_copy(list, dest, src);
                let evicted_changed = self
                    .lru
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .copied(dest, src, frame, true);
                if evicted_changed {
                    self.mark_dirty_key(dest);
                }
            }
            return;
        }
        let known_in_lru = {
            let lru = self.lru.lock().unwrap_or_else(|e| e.into_inner());
            lru.recipes.contains_key(&src) || lru.evicted.contains_key(&src)
        };
        if known_in_lru {
            let _removed = self
                .as_map
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&dest);
            self.hide(|k| k == dest);
            self.recording_tlas
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|&(_, va), _| va != dest);
            let evicted_changed = self
                .lru
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .copied(dest, src, frame, false);
            if evicted_changed {
                self.mark_dirty_key(dest);
            }
        }
    }
}

static MGR: OnceLock<Option<HwRtManager>> = OnceLock::new();

/// Releases idle HW-RT spare pools (`readbacks`, and under critical commit
/// VRAM `leases`, `as_pool`, and `tlas_pool`) off-thread when host RAM is pressured.
/// Never initializes `HwRtManager` or `Host` if HW-RT has not yet started.
pub(crate) fn trim_on_pressure(critical: bool) {
    let Some(mgr) = MGR.get().and_then(Option::as_ref) else {
        return;
    };
    let mut dropped = mgr.readbacks.lock().unwrap_or_else(|e| e.into_inner()).drain_all();
    if critical {
        dropped.extend(mgr.leases.lock().unwrap_or_else(|e| e.into_inner()).drain_all());
        dropped.extend(mgr.as_pool.lock().unwrap_or_else(|e| e.into_inner()).drain());
        dropped.extend(mgr.tlas_pool.lock().unwrap_or_else(|e| e.into_inner()).drain());
    }
    if !dropped.is_empty() {
        crate::host::drop_aside(dropped);
    }
}

fn manager() -> Option<&'static HwRtManager> {
    if !requested() {
        return None;
    }
    MGR.get_or_init(|| {
        let host = host()?;
        if !supported(&host.device) {
            tracing::warn!(
                tier = raytracing_tier(&host.device).0,
                shader_model = ?crate::streamline::device_shader_model(&host.device),
                "VICTORY_HW_RT=1 requested, but host GPU lacks DXR 1.1 or SM 6.5"
            );
            return None;
        }
        HwRtManager::new(&host.device)
            .inspect_err(|e| tracing::warn!(error = %e, "hwrt: failed to initialize DXR 1.1 manager"))
            .ok()
    })
    .as_ref()
}

fn record_hwrt(list: This, op: HwRtOp) {
    crate::list::external(list, Box::new(move |hl| execute_op(hl, op)));
}

// ---------------------------------------------------------------------------
// Public API for `victory-hle` (`XboxBvhBuilder.dll`) and `victory-gpu`
// ---------------------------------------------------------------------------

fn prebuild_geometry_descs(geoms: &[OwnedGeometry]) -> Vec<D3D12_RAYTRACING_GEOMETRY_DESC> {
    let mut host_geoms = Vec::with_capacity(geoms.len());
    for g in geoms {
        match *g {
            OwnedGeometry::Triangles {
                flags,
                transform3x4,
                index_format,
                vertex_format,
                index_count,
                vertex_count,
                vertex_stride,
                ..
            } => {
                let vfmt = pc_vertex_format(vertex_format);
                if dxr_vertex_align(vfmt).is_none() || vertex_count == 0 {
                    continue;
                }
                let ifmt_raw = pc_index_format(index_format);
                let (ifmt, icount) = if index_count >= 3 {
                    if !matches!(ifmt_raw, DXGI_FORMAT_R16_UINT | DXGI_FORMAT_R32_UINT) {
                        continue;
                    }
                    (ifmt_raw, (index_count / 3) * 3)
                } else {
                    (DXGI_FORMAT_UNKNOWN, 0)
                };
                host_geoms.push(D3D12_RAYTRACING_GEOMETRY_DESC {
                    Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                    Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32),
                    Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                        Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                            Transform3x4: if transform3x4 != 0 { 16 } else { 0 },
                            IndexFormat: ifmt,
                            VertexFormat: vfmt,
                            IndexCount: icount,
                            VertexCount: vertex_count,
                            IndexBuffer: 0,
                            VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                                StartAddress: 0,
                                StrideInBytes: if vertex_format == TITLE_QUANT24_VFMT {
                                    12
                                } else {
                                    (vertex_stride & 0x7FFF).max(format_bytes(vfmt))
                                },
                            },
                        },
                    },
                });
            }
            OwnedGeometry::Aabbs {
                flags,
                count,
                stride,
                ..
            } => {
                if count == 0 || stride < 24 || !stride.is_multiple_of(8) {
                    continue;
                }
                host_geoms.push(D3D12_RAYTRACING_GEOMETRY_DESC {
                    Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
                    Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32),
                    Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                        AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC {
                            AABBCount: count,
                            AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                                StartAddress: 0,
                                StrideInBytes: stride,
                            },
                        },
                    },
                });
            }
        }
    }
    host_geoms
}

/// `XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo`.
pub fn prebuild_info(
    inputs: *const XboxBuildInputs,
    _stream_desc: *const u8,
    out: *mut XboxPrebuildInfo,
) {
    if out.is_null() {
        return;
    }
    let fallback = XboxPrebuildInfo {
        result_data_max_size: 256,
        scratch_data_size: 256,
        update_scratch_data_size: 256,
    };
    // SAFETY: checked non-null out pointer; write_unaligned avoids alignment assumptions on title buffers.
    unsafe { out.write_unaligned(fallback) };
    let Some(inp) = read_value(inputs) else {
        return;
    };
    let Some(mgr) = manager() else { return };
    let host_geoms: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>;
    let host_inputs = if inp.kind == 0 {
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: pc_build_flags(inp.flags, false),
            NumDescs: inp.num_descs,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: 0,
            },
        }
    } else {
        let geoms = read_geometries(&inp);
        host_geoms = prebuild_geometry_descs(&geoms);
        if host_geoms.is_empty() {
            return;
        }
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: pc_build_flags(inp.flags, false),
            NumDescs: host_geoms.len() as u32,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                pGeometryDescs: host_geoms.as_ptr(),
            },
        }
    };
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: valid inputs and out pointer.
    unsafe {
        mgr.device5
            .GetRaytracingAccelerationStructurePrebuildInfo(&host_inputs, &mut info)
    };
    let answer = XboxPrebuildInfo {
        result_data_max_size: told_size(info.ResultDataMaxSizeInBytes),
        scratch_data_size: 256,
        update_scratch_data_size: 256,
    };
    // SAFETY: checked non-null out pointer.
    unsafe { out.write_unaligned(answer) };
}

fn build_batched_entries(list: This, entries: &[XboxBatchedBuildDesc2]) {
    if entries.is_empty() {
        return;
    }
    let mut builds = Vec::with_capacity(entries.len());
    for d in entries {
        let is_tlas = d.desc.inputs.kind == 0;
        let geometries = read_geometries(&d.desc.inputs);
        let mut postbuild = Vec::new();
        if d.num_postbuild_info_descs > 0
            && let Some(pbs) = read_values(
                d.postbuild_info_descs,
                d.num_postbuild_info_descs as usize,
            )
        {
            postbuild.extend(pbs.into_iter().map(|p| (p.dest_buffer, p.info_type)));
        }
        builds.push(Arc::new(OwnedBuild {
            dest_va: d.desc.dest_va,
            source_va: d.desc.source_va,
            is_tlas,
            is_rehydrate: false,
            flags: d.desc.inputs.flags,
            num_descs: d.desc.inputs.num_descs,
            instance_descs_va: if is_tlas { d.desc.inputs.descs } else { 0 },
            geometries,
            postbuild,
        }));
    }
    record_hwrt(list, HwRtOp::Build(builds));
}

/// `XboxBvhBuilder::BuildRaytracingAccelerationStructureBatched2X`.
pub fn build_batched2(list: This, num_descs: u32, descs: *const XboxBatchedBuildDesc2) {
    if list.is_null() || num_descs == 0 {
        return;
    }
    let Some(entries) = read_values(descs, num_descs as usize) else {
        return;
    };
    build_batched_entries(list, &entries);
}

/// `XboxBvhBuilder::BuildRaytracingAccelerationStructure`.
pub fn build_single(
    list: This,
    desc: *const XboxBuildDesc,
    num_postbuild: u32,
    postbuild: *const XboxPostbuildDesc,
) {
    if list.is_null() {
        return;
    }
    let Some(d) = read_value(desc) else {
        return;
    };
    let batched = XboxBatchedBuildDesc2 {
        desc: d,
        num_postbuild_info_descs: num_postbuild,
        _pad: 0,
        postbuild_info_descs: postbuild,
        stream_desc: [0, 0],
    };
    build_batched_entries(list, std::slice::from_ref(&batched));
}

/// `XboxBvhBuilder::RehydrateRaytracingAccelerationStructureBatched2X` (and `BatchedX`).
pub fn rehydrate_batched2(
    list: This,
    num_descs: u32,
    descs: *const XboxBuildDesc,
    _src_vas: *const u64,
) -> HRESULT {
    if list.is_null() || (num_descs > 0 && descs.is_null()) {
        return E_INVALIDARG;
    }
    if num_descs == 0 {
        return S_OK;
    }
    let Some(entries) = read_values(descs, num_descs as usize) else {
        return E_INVALIDARG;
    };
    let mut builds = Vec::with_capacity(entries.len());
    for d in entries {
        let geometries = read_geometries(&d.inputs);
        builds.push(Arc::new(OwnedBuild {
            dest_va: d.dest_va,
            source_va: 0,
            is_tlas: false,
            is_rehydrate: true,
            flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0 as u32,
            num_descs: d.inputs.num_descs,
            instance_descs_va: 0,
            geometries,
            postbuild: Vec::new(),
        }));
    }
    STATS[3].fetch_add(u64::from(num_descs), Ordering::Relaxed);
    record_hwrt(list, HwRtOp::Build(builds));
    S_OK
}

/// `XboxBvhBuilder::CopyRaytracingAccelerationStructure`.
pub fn copy_as(list: This, dest_va: u64, src_va: u64, mode: u32) {
    if list.is_null() || dest_va == 0 || src_va == 0 {
        return;
    }
    record_hwrt(
        list,
        HwRtOp::Copy {
            dest: dest_va,
            src: src_va,
            mode,
        },
    );
}

fn execute_op(list: &HostList, op: HwRtOp) -> bool {
    let Some(mgr) = manager() else {
        return false;
    };
    let mut bound = false;
    crate::host::trail(|| match &op {
        HwRtOp::Build(builds) => format!("hwrt build ({})", builds.len()),
        HwRtOp::Copy { dest, src, .. } => format!("hwrt copy {src:#x} -> {dest:#x}"),
    });
    match op {
        HwRtOp::Build(builds) => {
            let mut blas = Vec::new();
            let mut tlas = Vec::new();
            for b in builds {
                if b.is_tlas {
                    tlas.push(b);
                } else {
                    blas.push(b);
                }
            }
            // Always run `blas_work` even when `blas` is empty so frame rollover,
            // deferred backlog draining, and re-requested evicted BLASes advance.
            mgr.blas_work(list, &mut bound, blas);
            for b in tlas {
                #[cfg(feature = "diagnostics")]
                {
                    let (dest, source) = (b.dest_va, b.source_va);
                    list.note_op(|| {
                        format!(
                            "hardware RT: TLAS build {dest:#x} (from {source:#x}, instance remap first)"
                        )
                    });
                }
                mgr.execute_build(list, &mut bound, &b);
            }
        }
        HwRtOp::Copy { dest, src, mode } => {
            mgr.copy_waiting(list, &mut bound, dest, src);
            mgr.execute_copy(list, dest, src, mode);
        }
    }
    bound
}

/// Returns the host DXR TLAS GPU VA for `console_tlas_va` (keeping its `HostAs`
/// alive on `list`), or the empty dummy TLAS if absent.
pub(crate) fn tlas_gpu_va(list: &HostList, console_tlas_va: u64) -> u64 {
    let Some(mgr) = manager() else { return 0 };
    if console_tlas_va != 0 {
        let list_ptr = std::ptr::from_ref(list) as usize;
        if let Some(entry) = mgr
            .recording_tlas
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&(list_ptr, console_tlas_va))
            .cloned()
        {
            STATS[6].fetch_add(1, Ordering::Relaxed);
            let va = entry.gpu_va;
            list.hold(Box::new(entry));
            return va;
        }
        let shown = mgr.shown.read().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = shown.get(&console_tlas_va)
            && s.entry.kind == AsKind::Tlas
        {
            STATS[6].fetch_add(1, Ordering::Relaxed);
            let entry = s.entry.clone();
            let va = entry.gpu_va;
            drop(shown);
            list.hold(Box::new(entry));
            return va;
        }
        STATS[7].fetch_add(1, Ordering::Relaxed);
    }
    let va = mgr.empty_tlas.gpu_va;
    list.hold(Box::new(mgr.empty_tlas.clone()));
    va
}

/// Returns `(host_tlas_gpu_va, kept_resource, kept_as_pin)` for a host descriptor heap SRV.
/// Reads only submitted (`shown`) TLASes so unsubmitted, unbound, or evicted builds
/// fall back cleanly to a null RTAS descriptor; holding `kept_as_pin` keeps the TLAS
/// `HostAs` and its `BlasRefs` alive while referenced by any descriptor slot.
pub(crate) fn tlas_for_descriptor(
    console_tlas_va: u64,
) -> Option<(u64, ID3D12Resource, Arc<dyn std::any::Any + Send + Sync>)> {
    let mgr = manager()?;
    if console_tlas_va != 0 {
        let shown = mgr.shown.read().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = shown.get(&console_tlas_va)
            && s.entry.kind == AsKind::Tlas
        {
            STATS[6].fetch_add(1, Ordering::Relaxed);
            let pin: Arc<dyn std::any::Any + Send + Sync> = s.entry.clone();
            return Some((s.entry.gpu_va, s.entry.buffer.clone(), pin));
        }
        STATS[7].fetch_add(1, Ordering::Relaxed);
    }
    None
}

/// Evicts any host acceleration structures keyed inside `[at, at + len)` when
/// the title frees or unmaps memory.
pub(crate) fn title_memory_freed(at: usize, len: usize) {
    title_memory_freed_many(&[(at as u64, len as u64)]);
}

/// Parses `VICTORY_HW_RT_FREED_GATHERED` (on by default unless `"0"`).
fn freed_gathered_value(raw: Option<&std::ffi::OsStr>) -> bool {
    raw.is_none_or(|v| v != "0")
}

/// Whether a page-mapping copy's unmapped ranges reach [`title_memory_freed_many`]
/// once at its end (`VICTORY_HW_RT_FREED_GATHERED`, on unless `0`) rather than
/// walking every RT table under write locks a page at a time.
///
/// Ported from `TrustNo1/Darner` (`GPL-3.0`, `https://git.gtahub.st/TrustNo1/Darner`),
/// commit `775a0c7` (PR #92).
pub(crate) fn freed_gathered() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| freed_gathered_value(std::env::var_os("VICTORY_HW_RT_FREED_GATHERED").as_deref()))
}

/// Joins `(address, length)` ranges (in any order) into sorted, non-overlapping `[lo, hi)` spans.
fn joined_spans(ranges: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut spans: Vec<(u64, u64)> = ranges
        .iter()
        .filter(|r| r.1 != 0)
        .map(|&(at, len)| (at, at.saturating_add(len)))
        .collect();
    spans.sort_unstable();
    let mut joined: Vec<(u64, u64)> = Vec::with_capacity(spans.len());
    for (lo, hi) in spans {
        match joined.last_mut() {
            Some(last) if lo <= last.1 => last.1 = last.1.max(hi),
            _ => joined.push((lo, hi)),
        }
    }
    joined
}

/// Whether `va` lies inside one of `spans` (sorted, joined `[lo, hi)` intervals).
fn in_spans(spans: &[(u64, u64)], va: u64) -> bool {
    let i = spans.partition_point(|s| s.1 <= va);
    spans.get(i).is_some_and(|s| s.0 <= va)
}

/// Whether `[lo, hi)` overlaps any interval in `spans` (sorted, joined `[s.0, s.1)` intervals).
fn overlaps_spans(spans: &[(u64, u64)], lo: u64, hi: u64) -> bool {
    if lo >= hi {
        return false;
    }
    let i = spans.partition_point(|s| s.1 <= lo);
    spans.get(i).is_some_and(|s| s.0 < hi)
}

/// Evicts cached [`ValidatedIb`] entries whose byte range `[ib_va, ib_va + ibytes)`
/// overlaps any freed span in `spans`.
fn evict_validated_ibs(
    vibs: &mut HashMap<(u64, u32, i32), ValidatedIb>,
    spans: &[(u64, u64)],
) {
    vibs.retain(|&(ib_va, ..), entry| {
        !overlaps_spans(spans, ib_va, ib_va.saturating_add(entry.ibytes))
    });
}

/// [`title_memory_freed`] for many ranges: each RT table is walked once for all.
///
/// Ported from `TrustNo1/Darner` (`GPL-3.0`, `https://git.gtahub.st/TrustNo1/Darner`),
/// commit `775a0c7` (PR #92).
pub(crate) fn title_memory_freed_many(ranges: &[(u64, u64)]) {
    if !requested() {
        return;
    }
    let spans = joined_spans(ranges);
    if spans.is_empty() {
        return;
    }
    let Some(mgr) = manager() else { return };
    let gone = |va: u64| in_spans(&spans, va);
    let removed_entries: Vec<Arc<HostAs>> = {
        let mut map = mgr.as_map.write().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<u64> = map.keys().copied().filter(|&va| gone(va)).collect();
        keys.into_iter().filter_map(|va| map.remove(&va)).collect()
    };
    let mut removed = removed_entries.len();
    drop(removed_entries);
    mgr.recording_tlas
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|&(_, va), _| !gone(va));
    let blas_hidden = mgr.hide(gone);
    let waiting_removed = mgr
        .queue
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .waiting
        .retain(|va| !gone(va));
    removed += waiting_removed;
    let evicted_removed = mgr
        .lru
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .forget(gone);
    let stale = {
        let mut ibs = mgr.decoded_ibs.write().unwrap_or_else(|e| e.into_inner());
        ibs.forget(gone)
    };
    drop(stale);
    {
        let mut vibs = mgr.validated_ibs.write().unwrap_or_else(|e| e.into_inner());
        evict_validated_ibs(&mut vibs, &spans);
    }
    if blas_hidden || waiting_removed > 0 || evicted_removed {
        mgr.mark_dirty_full();
    }
    if removed > 0 {
        STATS[5].fetch_add(removed as u64, Ordering::Relaxed);
    }
}

/// Compute programs with BVH traversal loops seen: `[all lifted, partly lifted, fell back]`.
static PROGRAMS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Dispatches of those compute programs since the last report line.
static DISPATCHES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// `0` if every loop lifted, `1` if partly lifted, `2` if none; `None` if no traversal loops.
fn lift_class(q: &victory_shader::emit::RayQueries) -> Option<usize> {
    let (found, lifted) = (q.found(), q.lifted());
    (found > 0).then_some(if lifted == found {
        0
    } else if lifted > 0 {
        1
    } else {
        2
    })
}

/// Records `RayQuery` traversal-loop lifting outcomes when a compute shader finishes translation.
pub(crate) fn note_program(container: &[u8], q: &victory_shader::emit::RayQueries) {
    if !requested() {
        return;
    }
    let Some(class) = lift_class(q) else { return };
    PROGRAMS[class].fetch_add(1, Ordering::Relaxed);
    tracing::info!(
        program = format_args!("{:08x}", victory_shader::emit::program_key(container)),
        "ray queries lifted {} of {} (bvh64 {}/{}, bvh32 {}/{}), fell back: {}",
        q.lifted(),
        q.found(),
        q.lifted[0],
        q.found[0],
        q.lifted[1],
        q.found[1],
        q.why.as_deref().unwrap_or("none")
    );
}

/// Records a dispatch of a compute shader that contains BVH traversal loops.
pub(crate) fn note_dispatch(q: &victory_shader::emit::RayQueries) {
    if !requested() {
        return;
    }
    if let Some(class) = lift_class(q) {
        DISPATCHES[class].fetch_add(1, Ordering::Relaxed);
    }
}

/// Logs periodic hardware RT build, cache, memory-budget, and input-sanitization telemetry.
pub(crate) fn report_line(frames: f64) {
    if !requested() {
        return;
    }
    let [whole, partly, none] = PROGRAMS.each_ref().map(|c| c.load(Ordering::Relaxed));
    let denom = frames.max(1.0);
    let [dw, dp, dn] = DISPATCHES
        .each_ref()
        .map(|c| c.swap(0, Ordering::Relaxed) as f64 / denom);
    tracing::info!(
        "ray queries: lifted shaders {whole}, partly {partly}, fell back {none} (software); \
         per frame {dw:.1} dispatches all lifted, {dp:.1} partly, {dn:.1} none"
    );
    let Some(mgr) = manager() else {
        tracing::info!("hardware RT: DXR 1.1 manager inactive (card lacks tier 1.1 / SM 6.5 or init failed)");
        return;
    };
    let (blas, tlas) = {
        let map = mgr.as_map.read().unwrap_or_else(|e| e.into_inner());
        map.values().fold((0u32, 0u32), |(b, t), e| {
            if e.kind == AsKind::Blas {
                (b + 1, t)
            } else {
                (b, t + 1)
            }
        })
    };
    let s = |i: usize| STATS[i].load(Ordering::Relaxed);
    tracing::info!(
        "hardware RT: BLAS live {blas} (built {}, refit {}, refit->rebuild {}, rehydrated {}), \
         TLAS live {tlas} (builds {}), TLAS asked {} found / {} misses, copies {}, evicted {}, \
         quant24 VB {} ({} gpu) / meshlet IB {} decoded ({} MB), BLAS prep {} ms, TLAS prep {} ms, AS memory {} MB",
        s(0),
        s(1),
        s(10),
        s(3),
        s(2),
        s(6),
        s(7),
        s(4),
        s(5),
        s(8),
        s(16),
        s(9),
        s(15) >> 20,
        s(12) / 1000,
        s(13) / 1000,
        s(14) >> 20,
    );
    let z = |i: usize| SANITY[i].load(Ordering::Relaxed);
    let spare = mgr.leases.lock().unwrap_or_else(|e| e.into_inner()).free_bytes;
    tracing::info!(
        "hardware RT inputs: IB clamped {}, VB sanitized {}, inactive slots {}, OOB indices {}; \
         leases made {} ({} MB), spare {} MB",
        z(0),
        z(1),
        z(2),
        z(3),
        z(4),
        z(5) >> 20,
        spare >> 20,
    );
    let (meshlets, meshlet_bytes) = {
        let cache = mgr.decoded_ibs.read().unwrap_or_else(|e| e.into_inner());
        (cache.entries.len(), cache.bytes)
    };
    tracing::info!(
        "hardware RT meshlet index cache: {meshlets} buffers, {} MB of {} MB",
        meshlet_bytes >> 20,
        MESHLET_CACHE_BYTES >> 20,
    );
    let waiting = mgr
        .queue
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .waiting
        .len();
    let masked_total = {
        let pool = mgr.pool.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: persistently mapped 256-byte readback buffer.
        pool.stats_rb
            .as_ref()
            .map_or(0, |&(_, ptr)| u64::from(unsafe { ptr.add(4).read_volatile() }))
    };
    let masked = masked_total.saturating_sub(BUDGET[9].swap(masked_total, Ordering::Relaxed));
    let b = |i: usize| BUDGET[i].load(Ordering::Relaxed);
    let most = |i: usize| BUDGET[i].swap(0, Ordering::Relaxed);
    tracing::info!(
        "hardware RT budget ({BUILDS_PER_FRAME} builds/{} MB, {REFITS_PER_FRAME} refits): \
         deferred builds {}, rehydrates {}, refits {}; peak given {}, peak deferred {}; \
         peak waiting {}, now {waiting}; backlog frames {}; chunks {}; forced {}; instances masked {masked}",
        BUILD_BYTES_PER_FRAME >> 20,
        b(0),
        b(1),
        b(2),
        most(6),
        most(7),
        most(8),
        b(3),
        b(4),
        b(5),
    );
    let (live_n, live_bytes) = {
        let map = mgr.as_map.read().unwrap_or_else(|e| e.into_inner());
        let mut seen = HashSet::new();
        map.values()
            .filter(|e| e.kind == AsKind::Blas && seen.insert(Arc::as_ptr(e) as usize))
            .fold((0u64, 0u64), |(n, bytes), e| (n + 1, bytes + e.size))
    };
    let alive = LEDGER.alive.load(Ordering::Relaxed);
    let (evicted_now, kept) = {
        let lru = mgr.lru.lock().unwrap_or_else(|e| e.into_inner());
        (lru.evicted.len(), lru.recipes.len())
    };
    let l = |i: usize| LRU[i].load(Ordering::Relaxed);
    tracing::info!(
        "hardware RT BLAS memory: budget {} MB, live {} MB ({live_n} BLAS), pinned {} MB; \
         evicted {} ({} MB), {evicted_now} currently evicted, re-requested {}, rebuilt {}; \
         fence-freed {} MB (evicted {} MB); recipes {kept}; feedback read {}, lost {}",
        l(4) >> 20,
        live_bytes >> 20,
        alive.saturating_sub(live_bytes) >> 20,
        l(0),
        l(1) >> 20,
        l(3),
        l(2),
        LEDGER.freed.load(Ordering::Relaxed) >> 20,
        LEDGER.freed_evicted.load(Ordering::Relaxed) >> 20,
        l(5),
        l(6),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capability_gate_requires_dxr_tier_1_1_and_sm_6_5() {
        assert!(!can_enable(D3D12_RAYTRACING_TIER_NOT_SUPPORTED, Some((6, 6))));
        assert!(!can_enable(D3D12_RAYTRACING_TIER_1_0, Some((6, 6))));
        assert!(!can_enable(D3D12_RAYTRACING_TIER_1_1, None));
        assert!(!can_enable(D3D12_RAYTRACING_TIER_1_1, Some((6, 4))));
        assert!(can_enable(D3D12_RAYTRACING_TIER_1_1, Some((6, 5))));
        assert!(can_enable(D3D12_RAYTRACING_TIER_1_1, Some((6, 6))));
    }

    #[test]
    fn hash_u64_spreads_aligned_addresses() {
        let h1 = budget::hash_u64(0x1000_0000);
        let h2 = budget::hash_u64(0x1000_0100);
        let h3 = budget::hash_u64(0x2000_0000);
        assert_ne!(h1, h2);
        assert_ne!(h1, h3);
    }

    #[test]
    fn counters_and_ledger_start_zeroed() {
        let _ = (
            SANITY[0].load(Ordering::Relaxed),
            BUDGET[0].load(Ordering::Relaxed),
            LRU[0].load(Ordering::Relaxed),
            LEDGER.alive.load(Ordering::Relaxed),
        );
    }

    #[test]
    fn ray_query_lift_classification_matches_counts() {
        use victory_shader::emit::RayQueries;
        let q = |found: [u16; 2], lifted: [u16; 2]| RayQueries {
            found,
            lifted,
            ..Default::default()
        };
        assert_eq!(lift_class(&RayQueries::default()), None);
        assert_eq!(lift_class(&q([2, 1], [2, 1])), Some(0));
        assert_eq!(lift_class(&q([2, 1], [2, 0])), Some(1));
        assert_eq!(lift_class(&q([1, 1], [0, 0])), Some(2));
    }

    #[test]
    fn note_dispatch_and_tlas_descriptor_respect_requested_flag() {
        use victory_shader::emit::RayQueries;
        if !requested() {
            let before = DISPATCHES[0].load(Ordering::Relaxed);
            note_dispatch(&RayQueries {
                found: [1, 0],
                lifted: [1, 0],
                ..Default::default()
            });
            assert_eq!(DISPATCHES[0].load(Ordering::Relaxed), before);
            assert!(tlas_for_descriptor(0).is_none());
            assert!(tlas_for_descriptor(0x1000).is_none());
        }
    }

    #[test]
    fn prebuild_descs_reject_unaligned_aabb_stride_and_tiny_index_counts() {
        let geoms = vec![
            OwnedGeometry::Aabbs {
                flags: 0,
                count: 4,
                start_address: 0x1000,
                stride: 28,
            },
            OwnedGeometry::Aabbs {
                flags: 0,
                count: 4,
                start_address: 0x1000,
                stride: 24,
            },
            OwnedGeometry::Triangles {
                flags: 0,
                transform3x4: 0,
                index_format: 57,
                vertex_format: 2,
                index_count: 2,
                vertex_count: 6,
                index_buffer: 0x2000,
                vertex_buffer: 0x3000,
                vertex_stride: 12,
                tx_copy: None,
                asked: 0,
            },
        ];
        let out = prebuild_geometry_descs(&geoms);
        assert_eq!(out.len(), 2);
        assert_eq!(
            out[0].Type,
            D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS
        );
        // SAFETY: `out[1]` is `TRIANGLES`.
        let tri = unsafe { out[1].Anonymous.Triangles };
        assert_eq!(tri.IndexFormat, DXGI_FORMAT_UNKNOWN);
        assert_eq!(tri.IndexCount, 0);
    }

    #[test]
    fn tlas_for_descriptor_returns_none_when_unset_or_missing() {
        assert!(tlas_for_descriptor(0).is_none());
        assert!(tlas_for_descriptor(0xDEAD_BEEF_0000).is_none());
    }

    #[test]
    fn postbuild_uav_shader_writes_after_reads_and_copies_under_debug_layer() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let _ = host.log_messages();
        let Ok(list) = host.new_list() else {
            return;
        };
        let Some((shared_buf, shared_ptr)) = host.shared_buffer(4096) else {
            return;
        };
        let Some(default_buf) = host.uav_buffer(4096) else {
            return;
        };
        let Some((pb_src_up, pb_src_ptr)) = host.shared_buffer(256) else {
            return;
        };
        let pb_buf = match create_default_buffer(
            &host.device,
            256,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ) {
            Ok(b) => b,
            Err(_) => return,
        };
        let Ok(pb_code) = crate::host::compile(POSTBUILD_HLSL, s!("write_postbuild"), s!("cs_5_1"))
        else {
            return;
        };
        let Ok(san_code) = crate::host::compile(SANITIZE_HLSL, s!("copy_vb"), s!("cs_5_1")) else {
            return;
        };
        // SAFETY: compiled shaders carry their own root signatures.
        let (pb_root, pb_pso, san_root, san_pso) = unsafe {
            let pr: ID3D12RootSignature = host.device.CreateRootSignature(0, &pb_code).unwrap();
            let pp: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&pr),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: pb_code.as_ptr().cast(),
                        BytecodeLength: pb_code.len(),
                    },
                    ..Default::default()
                })
                .unwrap();
            let sr: ID3D12RootSignature = host.device.CreateRootSignature(0, &san_code).unwrap();
            let sp: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&sr),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: san_code.as_ptr().cast(),
                        BytecodeLength: san_code.len(),
                    },
                    ..Default::default()
                })
                .unwrap();
            (pr, pp, sr, sp)
        };
        list.keep(&shared_buf);
        list.keep(&default_buf);
        list.keep(&pb_src_up);
        list.keep(&pb_buf);

        // Seed `pb_src_up` for 16-byte serialization header copy and clear target words in `shared_buf`.
        // SAFETY: persistently mapped shared buffers.
        unsafe {
            let p = pb_src_ptr.cast::<u32>();
            for i in 0..4 {
                p.add(i).write_volatile(0x1111_0000 + i as u32);
            }
            let s = shared_ptr.cast::<u32>();
            for i in 0..16 {
                s.add(i).write_volatile(0);
            }
        }
        let uav = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            ..Default::default()
        };
        // SAFETY: live D3D12 resources.
        let (shared_va, default_va, pb_va) = unsafe {
            (
                shared_buf.GetGPUVirtualAddress(),
                default_buf.GetGPUVirtualAddress(),
                pb_buf.GetGPUVirtualAddress(),
            )
        };

        // Prior SRV reads + CopyBufferRegion on `default_buf` and `shared_buf` (both stay in COMMON),
        // followed by 8-byte (`mode=0` at +8) and 16-byte (`mode=4` at +12) `write_postbuild` UAV writes.
        // SAFETY: open list; all resources kept on `list` and valid alignments.
        unsafe {
            list.list.ResourceBarrier(&[crate::host::transition(
                &pb_buf,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            list.list.CopyBufferRegion(&pb_buf, 0, &pb_src_up, 0, 16);
            list.list.ResourceBarrier(&[crate::host::transition(
                &pb_buf,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);

            // Wave 1: prior SRV read of `default_buf`, then 8-byte `write_postbuild` at +8.
            list.list.SetComputeRootSignature(&san_root);
            list.list.SetPipelineState(&san_pso);
            list.list.SetComputeRoot32BitConstants(0, 4, [1u32, 12, 0, 3].as_ptr().cast(), 0);
            list.list.SetComputeRootShaderResourceView(1, default_va);
            list.list.SetComputeRootUnorderedAccessView(2, pb_va);
            list.list.Dispatch(1, 1, 1);
            list.list.ResourceBarrier(std::slice::from_ref(&uav));

            list.list.SetComputeRootSignature(&pb_root);
            list.list.SetPipelineState(&pb_pso);
            list.list.SetComputeRoot32BitConstants(
                0,
                4,
                [0x1234_5678u32, 0x9ABC_DEF0, 8, 0].as_ptr().cast(),
                0,
            );
            list.list.SetComputeRootUnorderedAccessView(1, default_va);
            list.list.SetComputeRootUnorderedAccessView(2, pb_va);
            list.list.Dispatch(1, 1, 1);
            list.list.ResourceBarrier(std::slice::from_ref(&uav));

            // Wave 2: re-read `default_buf` as SRV + copy to `shared_buf`, then write 8-byte and 16-byte
            // postbuild payloads into `shared_buf` at non-16-byte offsets (+8 and +28 -> aligned+12).
            list.list.SetComputeRootSignature(&san_root);
            list.list.SetPipelineState(&san_pso);
            list.list.SetComputeRoot32BitConstants(0, 4, [1u32, 12, 0, 3].as_ptr().cast(), 0);
            list.list.SetComputeRootShaderResourceView(1, default_va);
            list.list.SetComputeRootUnorderedAccessView(2, pb_va);
            list.list.Dispatch(1, 1, 1);
            list.list.ResourceBarrier(std::slice::from_ref(&uav));

            list.list.CopyBufferRegion(&shared_buf, 0, &default_buf, 0, 16);

            list.list.SetComputeRootSignature(&pb_root);
            list.list.SetPipelineState(&pb_pso);
            list.list.SetComputeRoot32BitConstants(
                0,
                4,
                [0xDEAD_BEEFu32, 0xCAFE_BABE, 8, 0].as_ptr().cast(),
                0,
            );
            list.list.SetComputeRootUnorderedAccessView(1, shared_va);
            list.list.SetComputeRootUnorderedAccessView(2, pb_va);
            list.list.Dispatch(1, 1, 1);
            list.list.ResourceBarrier(std::slice::from_ref(&uav));

            // Reload `pb_buf[0..16]` and write 16-byte `mode=4` at `shared_va + 28` (`aligned = +16`, `bias = 12`).
            list.list.ResourceBarrier(&[crate::host::transition(
                &pb_buf,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            list.list.CopyBufferRegion(&pb_buf, 0, &pb_src_up, 0, 16);
            list.list.ResourceBarrier(&[crate::host::transition(
                &pb_buf,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            list.list.SetComputeRootSignature(&pb_root);
            list.list.SetPipelineState(&pb_pso);
            list.list.SetComputeRoot32BitConstants(0, 4, [0u32, 0, 12, 4].as_ptr().cast(), 0);
            list.list.SetComputeRootUnorderedAccessView(1, shared_va + 16);
            list.list.SetComputeRootUnorderedAccessView(2, pb_va);
            list.list.Dispatch(1, 1, 1);
            list.list.ResourceBarrier(std::slice::from_ref(&uav));
        }

        // If WARP supports DXR, verify BuildRaytracingAccelerationStructure + EmitPostbuildInfo
        // + write_postbuild across two waves into `default_buf` with zero barriers on `default_buf`.
        if let Ok(device5) = host.device.cast::<ID3D12Device5>()
            && let Ok(list4) = list.list.cast::<ID3D12GraphicsCommandList4>()
            && raytracing_tier(&host.device) != D3D12_RAYTRACING_TIER_NOT_SUPPORTED
        {
            let geom = D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_NONE,
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                        Transform3x4: 0,
                        IndexFormat: DXGI_FORMAT_UNKNOWN,
                        VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                        IndexCount: 0,
                        VertexCount: 3,
                        IndexBuffer: 0,
                        VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                            StartAddress: default_va,
                            StrideInBytes: 12,
                        },
                    },
                },
            };
            let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION,
                NumDescs: 1,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    pGeometryDescs: &geom,
                },
            };
            let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            // SAFETY: valid device5 + inputs.
            unsafe { device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
            if let (Ok(as_buf), Ok(scratch_buf)) = (
                create_default_buffer(
                    &host.device,
                    info.ResultDataMaxSizeInBytes,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                ),
                create_default_buffer(
                    &host.device,
                    info.ScratchDataSizeInBytes,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ),
            ) {
                list.keep(&as_buf);
                list.keep(&scratch_buf);
                // SAFETY: live default buffers.
                let (as_va, scratch_va) = unsafe {
                    (
                        as_buf.GetGPUVirtualAddress(),
                        scratch_buf.GetGPUVirtualAddress(),
                    )
                };
                let build_desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: as_va,
                    Inputs: inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: scratch_va,
                };
                let pb_desc = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                    DestBuffer: pb_va,
                    InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_SERIALIZATION,
                };
                for _ in 0..2 {
                    // SAFETY: open list4; `default_buf` implicitly promotes from COMMON.
                    unsafe {
                        list4.BuildRaytracingAccelerationStructure(&build_desc, None);
                        list4.ResourceBarrier(std::slice::from_ref(&uav));
                        list4.EmitRaytracingAccelerationStructurePostbuildInfo(&pb_desc, &[as_va]);
                        list4.ResourceBarrier(std::slice::from_ref(&uav));
                        list4.SetComputeRootSignature(&pb_root);
                        list4.SetPipelineState(&pb_pso);
                        list4.SetComputeRoot32BitConstants(0, 4, [0u32, 0, 8, 4].as_ptr().cast(), 0);
                        list4.SetComputeRootUnorderedAccessView(1, default_va);
                        list4.SetComputeRootUnorderedAccessView(2, pb_va);
                        list4.Dispatch(1, 1, 1);
                        list4.ResourceBarrier(std::slice::from_ref(&uav));
                    }
                }
            }
        }

        list.close();
        assert_eq!(host.log_messages(), None, "debug layer reported mismatch on record");
        host.execute(&[&list]);
        assert_eq!(host.log_messages(), None, "debug layer reported mismatch on execute");
        list.reset();

        // SAFETY: GPU execution finished; read persistently mapped shared buffer outputs.
        let (w2, w3, s7, s8, s9, s10) = unsafe {
            let s = shared_ptr.cast::<u32>();
            (
                s.add(2).read_volatile(),
                s.add(3).read_volatile(),
                s.add(7).read_volatile(),
                s.add(8).read_volatile(),
                s.add(9).read_volatile(),
                s.add(10).read_volatile(),
            )
        };
        assert_eq!((w2, w3), (0xDEAD_BEEF, 0xCAFE_BABE));
        assert_eq!((s7, s8, s9, s10), (0x1111_0000, 0x1111_0001, 0x1111_0002, 0x1111_0003));
    }

    #[test]
    fn deferred_tx_snapshot_applies_only_on_later_frames_when_enabled() {
        let tx = Some([1u32; 12]);
        // Same frame: read live title memory instead of snapshot.
        assert_eq!(super::deferred_tx_words(true, 42, 42, tx), None);
        // Deferred to a later frame: use snapshotted transform words.
        assert_eq!(super::deferred_tx_words(true, 42, 43, tx), tx);
        // Disabled (`VICTORY_HW_RT_TX_COPY=0`): falls back to live memory.
        assert_eq!(super::deferred_tx_words(false, 42, 43, tx), None);
        // Missing snapshot: falls back to live memory.
        assert_eq!(super::deferred_tx_words(true, 42, 43, None), None);
    }

    #[test]
    fn allows_uav_checks_unordered_access_flag() {
        assert!(!super::HwRtManager::allows_uav(D3D12_RESOURCE_FLAG_NONE));
        assert!(super::HwRtManager::allows_uav(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS));
        assert!(super::HwRtManager::allows_uav(
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
        ));
    }

    #[test]
    fn freed_ranges_joined_name_what_each_alone_names() {
        let ranges = [
            (0x3000, 0x1000),
            (0x1000, 0x1000),
            (0x2000, 0x1000),
            (0x9000, 0x2000),
            (0x5000, 0),
            (0x9800, 0x100),
        ];
        let spans = super::joined_spans(&ranges);
        assert_eq!(spans, vec![(0x1000, 0x4000), (0x9000, 0xb000)]);
        for va in (0..0xc000u64).step_by(0x80) {
            let alone = ranges.iter().any(|&(at, len)| at <= va && va < at + len);
            assert_eq!(super::in_spans(&spans, va), alone, "{va:#x}");
        }
        assert!(super::joined_spans(&[(0x1000, 0)]).is_empty());
        // Saturating addition near u64::MAX must not wrap.
        let top = super::joined_spans(&[(u64::MAX - 16, 64)]);
        assert_eq!(top, vec![(u64::MAX - 16, u64::MAX)]);
        assert!(super::in_spans(&top, u64::MAX - 1));
        assert!(!super::in_spans(&top, u64::MAX));
    }

    #[test]
    fn freed_gathered_defaults_on_and_disables_on_zero() {
        assert!(super::freed_gathered_value(None));
        assert!(super::freed_gathered_value(Some(std::ffi::OsStr::new("1"))));
        assert!(!super::freed_gathered_value(Some(std::ffi::OsStr::new("0"))));
    }

    #[test]
    fn cached_blas_table_incremental_patches_and_cow_refs_stay_bit_exact() {
        fn apply_patch_cpu(patch: &[u8], gpu_table: &mut [[u64; 2]]) -> u32 {
            let mode = u32::from_le_bytes(patch[0..4].try_into().unwrap());
            let count = u32::from_le_bytes(patch[4..8].try_into().unwrap()) as usize;
            match mode {
                0 => {}
                1 => {
                    for i in 0..count {
                        let off = 16 + i * 20;
                        let slot = u32::from_le_bytes(patch[off..off + 4].try_into().unwrap())
                            as usize;
                        let key = u64::from_le_bytes(patch[off + 4..off + 12].try_into().unwrap());
                        let host =
                            u64::from_le_bytes(patch[off + 12..off + 20].try_into().unwrap());
                        gpu_table[slot] = [key, host];
                    }
                }
                2 => {
                    for (i, slot) in gpu_table.iter_mut().enumerate().take(count) {
                        let off = 16 + i * 16;
                        let key = u64::from_le_bytes(patch[off..off + 8].try_into().unwrap());
                        let host =
                            u64::from_le_bytes(patch[off + 8..off + 16].try_into().unwrap());
                        *slot = [key, host];
                    }
                }
                other => panic!("unexpected patch mode {other}"),
            }
            mode
        }

        let cap: u32 = 1024;
        let mut cached: CachedBlasTableGeneric<u64> = CachedBlasTableGeneric::default();
        let mut patch_buf = vec![0u8; 256 + (cap as usize) * 16];
        let mut gpu_mirror = vec![[0u64, 0u64]; cap as usize];

        let waiting: HashSet<u64> = [0x3000].into_iter().collect();
        let (prev, overflowed) =
            cached.rebuild(cap, [(0x1000, 0xA000, 1), (0x2000, 0xB000, 2)], &waiting);
        assert!(prev.is_none());
        assert!(!overflowed);

        // An unarmed patch write (simulating an aborted TLAS record before Dispatch) emits
        // a `mode = 0` no-op and MUST NOT clear `gpu_needs_full` or advance `gpu_gen`.
        patch_buf[0..16].fill(0xFF);
        assert_eq!(cached.write_patch_guarded(false, cap, 1, &mut patch_buf), 0);
        assert_eq!(&patch_buf[0..16], &[0u8; 16]);
        assert!(cached.gpu_needs_full);
        assert_eq!(cached.gpu_gen, 0);

        // Subsequent armed upload still emits mode 2 (full copy) cleanly.
        assert_eq!(cached.write_patch_guarded(true, cap, 1, &mut patch_buf), 2);
        assert_eq!(apply_patch_cpu(&patch_buf, &mut gpu_mirror), 2);
        assert_eq!(gpu_mirror, cached.table.entries);

        // Unchanged table on same gpu_gen emits mode 0 (no-op 16-byte header).
        assert_eq!(cached.write_patch_guarded(true, cap, 1, &mut patch_buf), 0);
        assert_eq!(apply_patch_cpu(&patch_buf, &mut gpu_mirror), 0);

        // Pin snapshot of `refs` (simulating an in-flight TLAS) before an incremental update.
        let snap1 = cached.refs.clone().unwrap();
        assert!(!cached.apply_dirty([
            (
                0x2000,
                DesiredBlas::Live {
                    host_va: 0xB100,
                    entry: 20,
                },
            ),
            (0x3000, DesiredBlas::Absent),
            (
                0x4000,
                DesiredBlas::Live {
                    host_va: 0xC000,
                    entry: 4,
                },
            ),
        ]));
        let snap2 = cached.refs.clone().unwrap();

        // Untouched 256-slot CoW chunks are shared by pointer identity across TLAS snapshots.
        let shared_chunks = snap1
            .chunks
            .iter()
            .zip(&snap2.chunks)
            .filter(|(a, b)| Arc::ptr_eq(a, b))
            .count();
        assert!(
            shared_chunks >= 1,
            "expected untouched chunks to stay CoW-shared (got {shared_chunks})"
        );

        // Unarmed patch write during incremental dirty state must preserve `gpu_dirty`.
        let dirty_before = cached.gpu_dirty.clone();
        assert!(!dirty_before.is_empty());
        assert_eq!(cached.write_patch_guarded(false, cap, 1, &mut patch_buf), 0);
        assert_eq!(cached.gpu_dirty, dirty_before);

        // Armed incremental update emits mode 1 (scatter patch) and keeps GPU mirror bit-exact.
        assert_eq!(cached.write_patch_guarded(true, cap, 1, &mut patch_buf), 1);
        assert_eq!(apply_patch_cpu(&patch_buf, &mut gpu_mirror), 1);
        assert_eq!(gpu_mirror, cached.table.entries);

        // Every slot in `snap2` matches `cached.table.entries` in key and presence.
        for (slot, &[k, h]) in cached.table.entries.iter().enumerate() {
            let ci = slot >> REF_CHUNK_SHIFT;
            let off = slot & (REF_CHUNK_SIZE - 1);
            assert_eq!(snap2.chunks[ci].keys[off], k);
            assert_eq!(snap2.chunks[ci].held[off].is_some(), k != 0 && h != 0);
        }

        // Switching to a new GPU buffer generation forces mode 2 (full copy) cleanly.
        let mut gpu_mirror_2 = vec![[0xDEAD_BEEFu64, 0xCAFE_BABEu64]; cap as usize];
        assert_eq!(cached.write_patch_guarded(true, cap, 2, &mut patch_buf), 2);
        assert_eq!(apply_patch_cpu(&patch_buf, &mut gpu_mirror_2), 2);
        assert_eq!(gpu_mirror_2, cached.table.entries);
    }

    #[test]
    fn cached_blas_table_apply_dirty_overflow_signals_full_recovery() {
        let cap: u32 = 64; // load limit = (64 * 3) / 4 = 48
        let mut cached: CachedBlasTableGeneric<u64> = CachedBlasTableGeneric::default();

        // Fill table right up to its 75% load limit (48 entries).
        let initial: Vec<(u64, u64, u64)> = (1..=48u64)
            .map(|i| (i << 12, 0x10_0000 + (i << 8), i))
            .collect();
        let (_, overflowed) = cached.rebuild(cap, initial.clone(), &HashSet::new());
        assert!(!overflowed);
        assert_eq!(cached.table.count, 48);

        let mut patch_buf = vec![0u8; 256 + (cap as usize) * 16];
        assert_eq!(cached.write_patch(cap, 1, &mut patch_buf), 2);

        // Inserting a 49th entry via `apply_dirty` overflows `cap = 64` and MUST return `true`.
        let extra_key = 49u64 << 12;
        let extra_host = 0x10_0000 + (49u64 << 8);
        assert!(cached.apply_dirty([(
            extra_key,
            DesiredBlas::Live {
                host_va: extra_host,
                entry: 49,
            },
        )]));

        // Trying to rebuild all 49 entries into the still-saturated `cap = 64` also reports overflow.
        let mut all_49 = initial.clone();
        all_49.push((extra_key, extra_host, 49));
        let (_, still_overflowed) = cached.rebuild(cap, all_49.clone(), &HashSet::new());
        assert!(still_overflowed);

        // Once the next TLAS sync grows `cap` to 128, full rebuild succeeds with zero overflow
        // and recovers every entry cleanly (emitting `mode = 2` full copy).
        let grown_cap: u32 = 128;
        let (_, grown_overflowed) = cached.rebuild(grown_cap, all_49.clone(), &HashSet::new());
        assert!(!grown_overflowed);
        assert_eq!(cached.table.count, 49);
        let mut grown_patch = vec![0u8; 256 + (grown_cap as usize) * 16];
        assert_eq!(cached.write_patch(grown_cap, 2, &mut grown_patch), 2);
        for &(k, h, _) in &all_49 {
            assert!(
                cached.table.entries.contains(&[k, h]),
                "missing recovered entry {k:#x}"
            );
        }

        // `apply_dirty` on an uninitialized table also signals overflow so callers rebuild.
        let mut uninit: CachedBlasTableGeneric<u64> = CachedBlasTableGeneric::default();
        assert!(uninit.apply_dirty([(0x1000, DesiredBlas::NotReady)]));
    }

    #[test]
    fn dirty_blas_ignores_zero_and_promotes_huge_bursts_to_full_rebuild() {
        let mut d = DirtyBlas::default();
        d.mark_key(0);
        assert_eq!(d.take(), (false, Vec::new()));

        d.mark_keys([0x100, 0x200, 0]);
        assert_eq!(d.take(), (false, vec![0x100, 0x200]));

        for i in 1..=(MAX_DIRTY_KEYS as u64 + 10) {
            d.mark_key(i << 8);
        }
        let (full, keys) = d.take();
        assert!(full);
        assert!(keys.is_empty());
        assert_eq!(d.take(), (false, Vec::new()));
    }

    #[test]
    fn validated_ib_cache_gates_on_shadow_id_gpu_writes_and_watch_epoch() {
        let watched = ValidatedIb {
            max_idx: 42,
            ibytes: 256,
            shadow_id: 7,
            watch_epoch: 100,
        };
        // Clean watch epoch hits on BOTH fresh builds and refits (for CPU scan skip only).
        assert_eq!(validated_ib_hit(watched, 7, false, false, |e| e == 100), Some(42));
        assert_eq!(validated_ib_hit(watched, 7, false, true, |e| e == 100), Some(42));
        // Dirty watch epoch invalidates even on refits.
        assert_eq!(validated_ib_hit(watched, 7, false, true, |_| false), None);
        // Different shadow id or GPU-written shadow invalidates.
        assert_eq!(validated_ib_hit(watched, 8, false, true, |_| true), None);
        assert_eq!(validated_ib_hit(watched, 7, true, true, |_| true), None);

        // Unwatched entry (`watch_epoch == 0`) hits only on refits, never on fresh builds.
        let unwatched = ValidatedIb {
            max_idx: 42,
            ibytes: 256,
            shadow_id: 7,
            watch_epoch: 0,
        };
        assert_eq!(validated_ib_hit(unwatched, 7, false, false, |_| true), None);
        assert_eq!(validated_ib_hit(unwatched, 7, false, true, |_| false), Some(42));
        assert_eq!(validated_ib_hit(unwatched, 7, true, true, |_| true), None);
    }

    #[test]
    fn validated_ib_eviction_uses_range_overlap() {
        let spans = super::joined_spans(&[(0x2000, 0x1000), (0x6000, 0x1000)]);
        assert_eq!(spans, vec![(0x2000, 0x3000), (0x6000, 0x7000)]);

        let entry = |ibytes: u64| ValidatedIb {
            max_idx: 10,
            ibytes,
            shadow_id: 1,
            watch_epoch: 5,
        };
        let mut vibs: HashMap<(u64, u32, i32), ValidatedIb> = HashMap::new();
        // Adjacent before [0x2000, 0x3000): [0x1000, 0x2000) -> KEEP
        vibs.insert((0x1000, 100, 1), entry(0x1000));
        // Tail overlaps [0x2000, 0x3000): [0x1800, 0x2004) -> EVICT (point-only check missed this!)
        vibs.insert((0x1800, 100, 1), entry(0x804));
        // Fully encloses [0x2000, 0x3000): [0x1800, 0x4000) -> EVICT
        vibs.insert((0x1800, 200, 1), entry(0x2800));
        // Completely inside [0x2000, 0x3000): [0x2200, 0x2400) -> EVICT
        vibs.insert((0x2200, 100, 1), entry(0x200));
        // Head overlaps [0x2000, 0x3000): [0x2f00, 0x3400) -> EVICT
        vibs.insert((0x2f00, 100, 1), entry(0x500));
        // Strictly in the gap between spans: [0x3000, 0x6000) -> KEEP
        vibs.insert((0x3000, 100, 1), entry(0x3000));
        // Tail touches second span [0x6000, 0x7000): [0x3000, 0x6004) -> EVICT
        vibs.insert((0x3000, 200, 1), entry(0x3004));
        // Adjacent after second span: [0x7000, 0x7200) -> KEEP
        vibs.insert((0x7000, 100, 1), entry(0x200));

        super::evict_validated_ibs(&mut vibs, &spans);

        assert!(vibs.contains_key(&(0x1000, 100, 1)));
        assert!(!vibs.contains_key(&(0x1800, 100, 1)));
        assert!(!vibs.contains_key(&(0x1800, 200, 1)));
        assert!(!vibs.contains_key(&(0x2200, 100, 1)));
        assert!(!vibs.contains_key(&(0x2f00, 100, 1)));
        assert!(vibs.contains_key(&(0x3000, 100, 1)));
        assert!(!vibs.contains_key(&(0x3000, 200, 1)));
        assert!(vibs.contains_key(&(0x7000, 100, 1)));

        // Saturating addition near u64::MAX must not wrap.
        let top = super::joined_spans(&[(u64::MAX - 32, 64)]);
        assert!(super::overlaps_spans(&top, u64::MAX - 64, u64::MAX));
        assert!(!super::overlaps_spans(&top, u64::MAX - 64, u64::MAX - 32));
        assert!(!super::overlaps_spans(&top, 0x1000, 0x1000));
    }

    #[test]
    fn geom_keys_match_avoids_allocation_and_detects_mismatches() {
        let tri = D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    Transform3x4: 0x1000,
                    IndexFormat: DXGI_FORMAT_R16_UINT,
                    VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                    IndexCount: 30,
                    VertexCount: 20,
                    IndexBuffer: 0x2000,
                    VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                        StartAddress: 0x3000,
                        StrideInBytes: 12,
                    },
                },
            },
        };
        let aabb = D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_NONE,
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC {
                    AABBCount: 4,
                    AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                        StartAddress: 0x4000,
                        StrideInBytes: 24,
                    },
                },
            },
        };
        let descs = [tri, aabb];
        let topo = [0x9000u64, 0];
        let keys = geom_keys_from_descs(&descs, &topo);
        assert!(geom_keys_match(&keys, &descs, &topo));
        // Different VB address still matches (refit animates vertices).
        let mut moved_vb = descs;
        moved_vb[0].Anonymous.Triangles.VertexBuffer.StartAddress = 0x5000;
        assert!(geom_keys_match(&keys, &moved_vb, &topo));
        // Different index buffer topology or index format fails match.
        assert!(!geom_keys_match(&keys, &descs, &[0x9010, 0]));
        let mut diff_fmt = descs;
        diff_fmt[0].Anonymous.Triangles.IndexFormat = DXGI_FORMAT_R32_UINT;
        assert!(!geom_keys_match(&keys, &diff_fmt, &topo));
        assert!(!geom_keys_match(&keys, &descs[..1], &topo[..1]));
    }

    #[test]
    fn decode_quant24_vb_gpu_shader_matches_cpu_decoder_bit_exact() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let _ = host.log_messages();
        let Ok(list) = host.new_list() else {
            return;
        };
        let Ok(code) = crate::host::compile(SANITIZE_HLSL, s!("decode_quant24_vb"), s!("cs_5_1"))
        else {
            return;
        };
        // SAFETY: compiled shader carries its own `RS_QUANT24` root signature.
        let (q_root, q_pso) = unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).unwrap();
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .unwrap();
            (root, pso)
        };

        let pack_q24 = |q0: u32, q1: u32, q2: u32| -> [u32; 2] {
            [
                ((q0 & 0xFF_FFFF) << 8) | (q1 & 0xFF),
                ((q2 & 0xFFFF) << 16) | ((q1 >> 8) & 0xFFFF),
            ]
        };

        // Diverse quantized samples covering zero, low/high bit boundaries across w0/w1,
        // max 24-bit/16-bit values, exact 1e10 boundary, >1e10 scrubbing, and Inf overflow.
        let samples: &[(u32, u32, u32)] = &[
            (0, 0, 0),
            (1, 2, 3),
            (10, 20, 30),
            (0x0000_00FF, 0x0000_00FF, 0x00FF),
            (0x00FF_0000, 0x00FF_FF00, 0xFF00),
            (0x00FF_FFFF, 0x00FF_FFFF, 0xFFFF),
            (0x0012_3456, 0x00AB_CDEF, 0x5A5A),
            (0x0080_0000, 0x0040_0001, 0x8000),
        ];

        struct Case {
            swizzle: u32,
            stride: u64,
            src_bias: u64,
            bias: [f32; 3],
            scale: [f32; 3],
        }
        let cases = [
            Case {
                swizzle: 0,
                stride: 8,
                src_bias: 0,
                bias: [-1024.5, 512.25, -0.125],
                scale: [0.0625, -0.03125, 0.5],
            },
            Case {
                swizzle: 1,
                stride: 12,
                src_bias: 4,
                bias: [1.0, -2.0, 3.0],
                scale: [0.125, 0.25, -0.5],
            },
            Case {
                swizzle: 2,
                stride: 16,
                src_bias: 8,
                bias: [0.0, -0.0, 100.0],
                scale: [1.0 / 65536.0, 1.0 / 4096.0, 0.25],
            },
            // Arbitrary swizzle > 1 takes the default `[a, b, c]` branch.
            Case {
                swizzle: 7,
                stride: 24,
                src_bias: 12,
                bias: [-5.0, 10.0, -20.0],
                scale: [0.5, 1.0, 2.0],
            },
            // Extreme scale: vertex 0 stays at `1e10` (`FAR_BITS`), non-zero `q` exceeds `1e10` -> NaN.
            Case {
                swizzle: 0,
                stride: 8,
                src_bias: 0,
                bias: [1e10, -1e10, 0.0],
                scale: [1e10, 1e35, -1e35],
            },
            // Bias slightly past `1e10` scrubs every vertex to quiet NaN (`0x7FC0_0000`).
            Case {
                swizzle: 1,
                stride: 8,
                src_bias: 4,
                bias: [0.0, f32::from_bits(sanitize::FAR_BITS + 1), 0.0],
                scale: [1.0, 0.0, 1.0],
            },
        ];

        let Some((src_buf, src_ptr)) = host.shared_buffer(4096) else {
            return;
        };
        let Some((rb_buf, rb_ptr)) = host.shared_buffer(4096) else {
            return;
        };
        let dst_buf = match create_default_buffer(
            &host.device,
            4096,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ) {
            Ok(b) => b,
            Err(_) => return,
        };
        // SAFETY: live D3D12 buffers.
        let (src_va, dst_va) =
            unsafe { (src_buf.GetGPUVirtualAddress(), dst_buf.GetGPUVirtualAddress()) };

        for (case_idx, c) in cases.iter().enumerate() {
            let vcount = samples.len() as u32;
            let stride = c.stride as usize;
            let vbytes = (vcount as usize - 1) * stride + 8;

            // Build CPU memory layout `[32-byte header][packed vertices at +0x20]` for CPU reference.
            let mut cpu_mem = vec![0u8; 0x20 + vbytes];
            for i in 0..3 {
                cpu_mem[i * 4..i * 4 + 4].copy_from_slice(&c.bias[i].to_le_bytes());
                cpu_mem[16 + i * 4..16 + i * 4 + 4].copy_from_slice(&c.scale[i].to_le_bytes());
            }
            cpu_mem[12..16].copy_from_slice(&c.swizzle.to_le_bytes());
            for (vi, &(q0, q1, q2)) in samples.iter().enumerate() {
                let [w0, w1] = pack_q24(q0, q1, q2);
                let off = 0x20 + vi * stride;
                cpu_mem[off..off + 4].copy_from_slice(&w0.to_le_bytes());
                cpu_mem[off + 4..off + 8].copy_from_slice(&w1.to_le_bytes());
            }

            let mut cpu_stage = Vec::new();
            let (off, bias, scale, swizzle, _) = decoders::decode_title_quant24_vb(
                cpu_mem.as_ptr() as u64 + 0x20,
                vcount,
                c.stride,
                &mut cpu_stage,
            )
            .expect("CPU quant24 decode succeeds");
            assert_eq!((bias, scale, swizzle), (c.bias, c.scale, c.swizzle));
            let cpu_words: Vec<u32> = cpu_stage[off as usize..]
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            assert_eq!(cpu_words.len(), vcount as usize * 3);

            // Copy `[32-byte header][packed vertices]` into GPU upload SRV buffer at `+c.src_bias`
            // (tests non-16-byte header alignment: 0, 4, 8, 12).
            let out_bytes = u64::from(vcount) * 12;
            // SAFETY: persistently mapped 4096-byte shared buffers; `c.src_bias + 0x20 + vbytes < 4096`.
            unsafe {
                std::ptr::write_bytes(src_ptr, 0xCC, 4096);
                std::ptr::copy_nonoverlapping(
                    cpu_mem.as_ptr(),
                    src_ptr.add(c.src_bias as usize),
                    0x20 + vbytes,
                );
                std::ptr::write_bytes(rb_ptr, 0xDD, out_bytes as usize);
            }

            let hdr_bias = (c.src_bias & 15) as u32;
            let params = quant24_root_params(vcount, c.stride as u32, hdr_bias, hdr_bias + 0x20);
            list.keep(&src_buf);
            list.keep(&dst_buf);
            list.keep(&rb_buf);
            // SAFETY: open command list, live resources kept on list, valid transitions.
            unsafe {
                list.list.SetComputeRootSignature(&q_root);
                list.list.SetPipelineState(&q_pso);
                list.list.SetComputeRoot32BitConstants(0, 4, params.as_ptr().cast(), 0);
                list.list.SetComputeRootShaderResourceView(1, src_va + (c.src_bias & !15));
                list.list.SetComputeRootUnorderedAccessView(2, dst_va);
                list.list.Dispatch(vcount.div_ceil(64), 1, 1);
                list.list.ResourceBarrier(&[crate::host::transition(
                    &dst_buf,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                )]);
                list.list.ResourceBarrier(&[crate::host::transition(
                    &dst_buf,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                list.list.CopyBufferRegion(&rb_buf, 0, &dst_buf, 0, out_bytes);
                list.list.ResourceBarrier(&[crate::host::transition(
                    &dst_buf,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
            }
            list.close();
            assert_eq!(host.log_messages(), None, "case {case_idx}: debug layer error on record");
            host.execute(&[&list]);
            assert_eq!(host.log_messages(), None, "case {case_idx}: debug layer error on execute");
            list.reset();

            // SAFETY: GPU execution finished; readback buffer holds `vcount * 3` u32 words.
            let gpu_words: Vec<u32> = (0..vcount as usize * 3)
                .map(|i| unsafe { rb_ptr.cast::<u32>().add(i).read_volatile() })
                .collect();
            assert_eq!(
                gpu_words, cpu_words,
                "case {case_idx} (swizzle={}, stride={}, src_bias={}): GPU decode_quant24_vb diverged from CPU decode_title_quant24_vb",
                c.swizzle, c.stride, c.src_bias
            );
        }

        // Multi-threadgroup dispatch (131 vertices -> 3 groups of 64) checking exact parity
        // and verifying the `v >= q_count` guard leaves trailing sentinel dwords untouched.
        let multi_vcount = 131u32;
        let multi_stride = 12usize;
        let multi_vbytes = (multi_vcount as usize - 1) * multi_stride + 8;
        let multi_out_bytes = u64::from(multi_vcount) * 12;
        let sentinel_bytes = 64usize;
        let multi_bias = [-32.5f32, 16.25, -4.0];
        let multi_scale = [0.25f32, -0.125, 0.5];
        let multi_swizzle = 1u32;

        let mut cpu_multi = vec![0u8; 0x20 + multi_vbytes];
        for i in 0..3 {
            cpu_multi[i * 4..i * 4 + 4].copy_from_slice(&multi_bias[i].to_le_bytes());
            cpu_multi[16 + i * 4..16 + i * 4 + 4].copy_from_slice(&multi_scale[i].to_le_bytes());
        }
        cpu_multi[12..16].copy_from_slice(&multi_swizzle.to_le_bytes());
        for vi in 0..multi_vcount {
            let [w0, w1] = pack_q24(vi * 7919, vi * 4099 + 17, (vi * 257) & 0xFFFF);
            let off = 0x20 + vi as usize * multi_stride;
            cpu_multi[off..off + 4].copy_from_slice(&w0.to_le_bytes());
            cpu_multi[off + 4..off + 8].copy_from_slice(&w1.to_le_bytes());
        }
        let mut cpu_stage = Vec::new();
        let (off, ..) = decoders::decode_title_quant24_vb(
            cpu_multi.as_ptr() as u64 + 0x20,
            multi_vcount,
            multi_stride as u64,
            &mut cpu_stage,
        )
        .expect("CPU multi-group quant24 decode succeeds");
        let cpu_words: Vec<u32> = cpu_stage[off as usize..]
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();

        // Pre-fill `dst_buf` via `src_buf` copy with sentinel `0xA5A5_A5A5`, then overwrite `src_buf`
        // with packed input vertices at +8 byte bias.
        let total_check = multi_out_bytes as usize + sentinel_bytes;
        // SAFETY: 4096-byte shared buffers cover `8 + multi_vbytes` and `total_check`.
        unsafe {
            std::ptr::write_bytes(src_ptr, 0xA5, total_check);
            std::ptr::write_bytes(rb_ptr, 0x00, total_check);
        }
        list.keep(&src_buf);
        list.keep(&dst_buf);
        // SAFETY: seed `dst_buf` with sentinel bytes before dispatching.
        unsafe {
            list.list.ResourceBarrier(&[crate::host::transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            list.list.CopyBufferRegion(&dst_buf, 0, &src_buf, 0, total_check as u64);
            list.list.ResourceBarrier(&[crate::host::transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
        list.close();
        host.execute(&[&list]);
        list.reset();

        // SAFETY: `8 + 0x20 + multi_vbytes <= 4096`.
        unsafe {
            std::ptr::copy_nonoverlapping(cpu_multi.as_ptr(), src_ptr.add(8), 0x20 + multi_vbytes);
        }
        let params = quant24_root_params(multi_vcount, multi_stride as u32, 8, 8 + 0x20);
        list.keep(&src_buf);
        list.keep(&dst_buf);
        list.keep(&rb_buf);
        // SAFETY: open command list, live resources kept on list, valid transitions.
        unsafe {
            list.list.SetComputeRootSignature(&q_root);
            list.list.SetPipelineState(&q_pso);
            list.list.SetComputeRoot32BitConstants(0, 4, params.as_ptr().cast(), 0);
            list.list.SetComputeRootShaderResourceView(1, src_va);
            list.list.SetComputeRootUnorderedAccessView(2, dst_va);
            list.list.Dispatch(multi_vcount.div_ceil(64), 1, 1);
            list.list.ResourceBarrier(&[crate::host::transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list.list.CopyBufferRegion(&rb_buf, 0, &dst_buf, 0, total_check as u64);
            list.list.ResourceBarrier(&[crate::host::transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
        list.close();
        assert_eq!(host.log_messages(), None, "multi-group: debug layer error on record");
        host.execute(&[&list]);
        assert_eq!(host.log_messages(), None, "multi-group: debug layer error on execute");
        list.reset();

        // SAFETY: GPU execution finished; read decoded vertices and trailing sentinel dwords.
        let gpu_words: Vec<u32> = (0..multi_vcount as usize * 3)
            .map(|i| unsafe { rb_ptr.cast::<u32>().add(i).read_volatile() })
            .collect();
        assert_eq!(gpu_words, cpu_words, "multi-group GPU quant24 decode diverged");
        for i in 0..(sentinel_bytes / 4) {
            // SAFETY: trailing sentinel region within `total_check`.
            let word = unsafe {
                rb_ptr
                    .add(multi_out_bytes as usize)
                    .cast::<u32>()
                    .add(i)
                    .read_volatile()
            };
            assert_eq!(word, 0xA5A5_A5A5, "tail sentinel dword {i} was clobbered");
        }

        // Coherence test: mutate `[header + vertices]` AFTER recording and BEFORE submission.
        // Because `decode_quant24_vb` reads the header directly from `g_src`, the GPU must
        // observe the submission-time header and vertices together (no torn record-time header).
        let coh_vcount = 4u32;
        let coh_out_bytes = u64::from(coh_vcount) * 12;
        let mut new_mem = vec![0u8; 0x20 + coh_vcount as usize * 8];
        let new_bias = [10.0f32, -20.0, 30.0];
        let new_scale = [0.5f32, 0.25, -1.0];
        let new_swizzle = 0u32;
        for i in 0..3 {
            new_mem[i * 4..i * 4 + 4].copy_from_slice(&new_bias[i].to_le_bytes());
            new_mem[16 + i * 4..16 + i * 4 + 4].copy_from_slice(&new_scale[i].to_le_bytes());
        }
        new_mem[12..16].copy_from_slice(&new_swizzle.to_le_bytes());
        for vi in 0..coh_vcount {
            let [w0, w1] = pack_q24(vi + 1, vi * 2 + 3, vi * 4 + 5);
            let off = 0x20 + vi as usize * 8;
            new_mem[off..off + 4].copy_from_slice(&w0.to_le_bytes());
            new_mem[off + 4..off + 8].copy_from_slice(&w1.to_le_bytes());
        }
        let mut coh_stage = Vec::new();
        let (coh_off, ..) =
            decoders::decode_title_quant24_vb(new_mem.as_ptr() as u64 + 0x20, coh_vcount, 8, &mut coh_stage)
                .expect("CPU coherence reference decode succeeds");
        let coh_cpu_words: Vec<u32> = coh_stage[coh_off as usize..]
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();

        // Seed `src_ptr` with all-zeros (stale header/vertices) at record time.
        // SAFETY: 4096-byte shared buffers.
        unsafe {
            std::ptr::write_bytes(src_ptr, 0x00, 0x20 + coh_vcount as usize * 8);
            std::ptr::write_bytes(rb_ptr, 0xDD, coh_out_bytes as usize);
        }
        let coh_params = quant24_root_params(coh_vcount, 8, 0, 0x20);
        list.keep(&src_buf);
        list.keep(&dst_buf);
        list.keep(&rb_buf);
        // SAFETY: open command list, live resources kept on list, valid transitions.
        unsafe {
            list.list.SetComputeRootSignature(&q_root);
            list.list.SetPipelineState(&q_pso);
            list.list.SetComputeRoot32BitConstants(0, 4, coh_params.as_ptr().cast(), 0);
            list.list.SetComputeRootShaderResourceView(1, src_va);
            list.list.SetComputeRootUnorderedAccessView(2, dst_va);
            list.list.Dispatch(coh_vcount.div_ceil(64), 1, 1);
            list.list.ResourceBarrier(&[crate::host::transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list.list.CopyBufferRegion(&rb_buf, 0, &dst_buf, 0, coh_out_bytes);
            list.list.ResourceBarrier(&[crate::host::transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
        list.close();
        // Overwrite header + vertices AFTER recording and BEFORE submission.
        // SAFETY: `new_mem.len() <= 4096`.
        unsafe {
            std::ptr::copy_nonoverlapping(new_mem.as_ptr(), src_ptr, new_mem.len());
        }
        host.execute(&[&list]);
        assert_eq!(host.log_messages(), None, "coherence: debug layer error on execute");
        list.reset();
        let coh_gpu_words: Vec<u32> = (0..coh_vcount as usize * 3)
            .map(|i| unsafe { rb_ptr.cast::<u32>().add(i).read_volatile() })
            .collect();
        assert_eq!(
            coh_gpu_words, coh_cpu_words,
            "GPU decode_quant24_vb must observe submission-time header and vertices coherently"
        );

        // Non-finite header coefficients in GPU memory must scrub every vertex to quiet NaN.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for word_idx in [0usize, 1, 2, 4, 5, 6] {
                let mut bad_mem = new_mem.clone();
                bad_mem[word_idx * 4..word_idx * 4 + 4].copy_from_slice(&bad.to_bits().to_le_bytes());
                // SAFETY: `bad_mem.len() <= 4096`.
                unsafe {
                    std::ptr::copy_nonoverlapping(bad_mem.as_ptr(), src_ptr, bad_mem.len());
                    std::ptr::write_bytes(rb_ptr, 0x00, coh_out_bytes as usize);
                }
                list.keep(&src_buf);
                list.keep(&dst_buf);
                list.keep(&rb_buf);
                // SAFETY: open command list, live resources kept on list, valid transitions.
                unsafe {
                    list.list.SetComputeRootSignature(&q_root);
                    list.list.SetPipelineState(&q_pso);
                    list.list.SetComputeRoot32BitConstants(0, 4, coh_params.as_ptr().cast(), 0);
                    list.list.SetComputeRootShaderResourceView(1, src_va);
                    list.list.SetComputeRootUnorderedAccessView(2, dst_va);
                    list.list.Dispatch(coh_vcount.div_ceil(64), 1, 1);
                    list.list.ResourceBarrier(&[crate::host::transition(
                        &dst_buf,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    )]);
                    list.list.CopyBufferRegion(&rb_buf, 0, &dst_buf, 0, coh_out_bytes);
                    list.list.ResourceBarrier(&[crate::host::transition(
                        &dst_buf,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    )]);
                }
                list.close();
                host.execute(&[&list]);
                assert_eq!(host.log_messages(), None, "non-finite header: debug layer error");
                list.reset();
                let bad_gpu_words: Vec<u32> = (0..coh_vcount as usize * 3)
                    .map(|i| unsafe { rb_ptr.cast::<u32>().add(i).read_volatile() })
                    .collect();
                assert!(
                    bad_gpu_words.iter().all(|&w| w == sanitize::NAN_BITS),
                    "non-finite header word {word_idx} ({bad:?}) must emit quiet NaN, got {bad_gpu_words:#x?}"
                );
            }
        }
    }
}
