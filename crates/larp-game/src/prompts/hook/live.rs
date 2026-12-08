//! Live real-time Scaleform icon swapping for already-loaded UI movies (supported build).

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use larp_loader::LoadedImage;

use super::super::{HookOffsets, Style, active_style};
use super::Refused;

const SUPPORTED_BUILDER: u32 = 0x62f_3388;
const DEFINE_SHAPE_SLOTS: [u32; 4] = [0x6d3_2b10, 0x6d3_2bb0, 0x6d3_2c00, 0x6d3_2d98];
const HAL_BEGIN_SLOTS: [u32; 3] = [0x656_8e48, 0x659_0068, 0x663_1618];
const PROVIDER_DTOR_SLOT: u32 = 0x663_21a0;
const PROVIDER_DTOR_THUNK_SLOT: u32 = 0x663_21b0;

// Supported build Scaleform code & vtable RVAs (validated at install time):
// 0..8: ConstShape::Read, ShapeDef ctor, AddResource, Resource::Release, AddRef, Release, Stream::Populate, Stream(mem) ctor, Stream dtor
// 9..16: Provider::ReleaseCache, AttachShape, GetRenderData, updateCache, AddToUpdate, ChainUpdates, UpdateTreeData, forceUpdateImages
const CODE_RVAS: [u32; 17] = [
    0x07d_6180, 0x077_3170, 0x07d_4e40, 0x0d0_7710, 0x503_e5b0, 0x503_e5c0, 0x07d_6ce0, 0x087_f030,
    0x1ae_95f0, 0x0dd_cbd0, 0x456_b500, 0x503_e0d0, 0x018_29c0, 0x503_d720, 0x503_d750, 0x503_d800,
    0x456_a6c0,
];
// 0..3: ConstShapeWithStyles, TreeShape::NodeData, TreeCacheShape, TreeCacheShapeLayer vtables
const DATA_RVAS: [u32; 4] = [0x663_6ef0, 0x663_fb60, 0x663_2990, 0x663_2a00];

#[derive(Clone, PartialEq, Eq)]
struct RawShapeTag {
    tag_code: u16,
    body: Vec<u8>,
}

type DiffShapeMap = HashMap<u16, [Option<RawShapeTag>; 3]>;
type DtorFn = unsafe extern "system" fn(*mut c_void, i32) -> *mut c_void;
type PtrVoidFn = unsafe extern "system" fn(*mut c_void);
type PtrPtrFn = unsafe extern "system" fn(*mut c_void, *mut c_void) -> *mut c_void;

struct LiveTitle {
    base: usize,
    orig_define: unsafe extern "system" fn(*mut c_void, *const i32) -> i64,
    orig_hal_begin: unsafe extern "system" fn(*mut c_void) -> u8,
    orig_dtor: DtorFn,
    orig_dtor_thunk: DtorFn,
}

impl LiveTitle {
    fn data(&self, i: usize) -> usize {
        self.base + DATA_RVAS[i] as usize
    }
    fn code(&self, i: usize) -> usize {
        self.base + CODE_RVAS[i] as usize
    }
    unsafe fn fn_at<F: Copy>(&self, i: usize) -> F {
        let addr = self.code(i);
        unsafe { std::mem::transmute_copy(&addr) }
    }
}

struct TrackedIcon {
    provider: usize,
    shapes: [usize; 3],
    applied: Style,
}

static LIVE: OnceLock<LiveTitle> = OnceLock::new();
static INDEXED: Mutex<Vec<Arc<DiffShapeMap>>> = Mutex::new(Vec::new());
static ICONS: Mutex<Vec<TrackedIcon>> = Mutex::new(Vec::new());
static APPLIED_STYLE: AtomicU8 = AtomicU8::new(u8::MAX);
static ICONS_GEN: AtomicU64 = AtomicU64::new(0);
static LOGGED_TRACK: AtomicBool = AtomicBool::new(false);

fn shape_tags(movie: &[u8]) -> Option<HashMap<u16, RawShapeTag>> {
    if movie.len() < 13 || !matches!(&movie[..3], b"GFX" | b"FWS") {
        return None;
    }
    let mut pos = 8 + (5 + 4 * usize::from(movie[8] >> 3)).div_ceil(8) + 4;
    let mut out = HashMap::new();
    while pos + 2 <= movie.len() {
        let hdr = u16::from_le_bytes([movie[pos], movie[pos + 1]]);
        pos += 2;
        let (code, short) = (hdr >> 6, usize::from(hdr & 0x3F));
        let len = if short == 0x3F {
            let b: [u8; 4] = movie.get(pos..pos + 4)?.try_into().ok()?;
            pos += 4;
            u32::from_le_bytes(b) as usize
        } else {
            short
        };
        let body = movie.get(pos..pos.checked_add(len)?)?;
        pos += len;
        if code == 0 {
            break;
        }
        if matches!(code, 2 | 22 | 32 | 83) && body.len() >= 2 {
            out.insert(
                u16::from_le_bytes([body[0], body[1]]),
                RawShapeTag {
                    tag_code: code,
                    body: body[2..].to_vec(),
                },
            );
        }
    }
    Some(out)
}

pub(super) fn index_shapes(
    original: &[u8],
    key_caps: Option<&[u8]>,
    playstation: Option<&[u8]>,
) {
    let (Some(_), Some(xb_map)) = (LIVE.get(), shape_tags(original)) else {
        return;
    };
    let (kc_map, ps_map) = (
        key_caps.and_then(shape_tags),
        playstation.and_then(shape_tags),
    );
    let diff: DiffShapeMap = xb_map
        .into_iter()
        .filter_map(|(id, xb)| {
            let (kc, ps) = (
                kc_map.as_ref().and_then(|m| m.get(&id).cloned()),
                ps_map.as_ref().and_then(|m| m.get(&id).cloned()),
            );
            (kc.as_ref().is_some_and(|t| t != &xb) || ps.as_ref().is_some_and(|t| t != &xb))
                .then_some((id, [Some(xb), kc, ps]))
        })
        .collect();
    if diff.is_empty() {
        return;
    }
    tracing::info!(shapes = diff.len(), "prompts: indexed live-swappable icon shapes");
    let mut indexed = INDEXED.lock().unwrap_or_else(PoisonError::into_inner);
    if indexed.len() >= 8 {
        indexed.remove(0);
    }
    indexed.push(Arc::new(diff));
    ICONS_GEN.fetch_add(1, Ordering::Release);
    APPLIED_STYLE.store(u8::MAX, Ordering::Release);
}

fn match_shape(id: u16, remaining: usize, peek: &[u8]) -> Option<(Style, [Option<RawShapeTag>; 3])> {
    for map in INDEXED.lock().unwrap_or_else(PoisonError::into_inner).iter().rev() {
        let Some(variants) = map.get(&id) else {
            continue;
        };
        for (idx, raw) in variants.iter().enumerate() {
            if let Some(r) = raw
                && r.body.len() == remaining
                && r.body.starts_with(peek)
            {
                return Some((Style::from_u8(idx as u8), variants.clone()));
            }
        }
    }
    None
}

fn check_slots(image: &LoadedImage, slots: &[u32]) -> Result<usize, Refused> {
    let check = |rva: u32| -> Result<usize, Refused> {
        let ptr = unsafe { image.read_pointer(rva) }?;
        let off = ptr
            .checked_sub(image.base())
            .and_then(|o| u32::try_from(o).ok())
            .ok_or(Refused::NotATitlePointer)?;
        image.code_address(off).map_err(|_| Refused::NotATitlePointer)?;
        Ok(ptr)
    };
    let first = check(slots[0])?;
    slots[1..]
        .iter()
        .try_fold(true, |ok, &s| Ok::<_, Refused>(ok && check(s)? == first))?
        .then_some(first)
        .ok_or(Refused::NotATitlePointer)
}

pub(super) unsafe fn install(image: &LoadedImage, offsets: HookOffsets) -> Result<(), Refused> {
    if offsets.movie_address_builder.0 != SUPPORTED_BUILDER {
        return Ok(());
    }
    let orig_define = check_slots(image, &DEFINE_SHAPE_SLOTS)?;
    let orig_hal = check_slots(image, &HAL_BEGIN_SLOTS)?;
    let orig_dtor = check_slots(image, &[PROVIDER_DTOR_SLOT])?;
    let orig_dtor_thunk = check_slots(image, &[PROVIDER_DTOR_THUNK_SLOT])?;
    for rva in CODE_RVAS {
        image.code_address(rva)?;
    }
    for rva in DATA_RVAS {
        let _ = unsafe { image.read_pointer(rva) }?;
    }
    let title = unsafe {
        LiveTitle {
            base: image.base(),
            orig_define: std::mem::transmute_copy(&orig_define),
            orig_hal_begin: std::mem::transmute_copy(&orig_hal),
            orig_dtor: std::mem::transmute_copy(&orig_dtor),
            orig_dtor_thunk: std::mem::transmute_copy(&orig_dtor_thunk),
        }
    };
    LIVE.set(title).map_err(|_| Refused::AlreadyPlaced)?;
    unsafe {
        for s in DEFINE_SHAPE_SLOTS {
            image.write_pointer(s, define_shape_loader_hook as *const () as usize)?;
        }
        for s in HAL_BEGIN_SLOTS {
            image.write_pointer(s, hal_begin_frame_hook as *const () as usize)?;
        }
        image.write_pointer(PROVIDER_DTOR_SLOT, provider_dtor_hook as *const () as usize)?;
        image.write_pointer(
            PROVIDER_DTOR_THUNK_SLOT,
            provider_dtor_thunk_hook as *const () as usize,
        )?;
    }
    tracing::info!("prompts: installed live Scaleform keycap switching hooks");
    Ok(())
}

#[repr(C, align(16))]
struct AlignedRect([f32; 4]);
#[repr(C, align(16))]
struct AlignedStream([u64; 128]);

unsafe fn heap_alloc(p_heap: *mut c_void, size: usize) -> *mut c_void {
    if p_heap.is_null() {
        return std::ptr::null_mut();
    }
    unsafe {
        let vt = *(p_heap as *const *const usize);
        if vt.is_null() {
            return std::ptr::null_mut();
        }
        let alloc: unsafe extern "system" fn(*mut c_void, usize, usize) -> *mut c_void =
            std::mem::transmute(*vt.byte_add(80));
        alloc(p_heap, size, 0)
    }
}

unsafe fn alloc_const_shape(t: &LiveTitle, p_heap: *mut c_void) -> *mut c_void {
    unsafe {
        let cs = heap_alloc(p_heap, 80).cast::<u8>();
        if !cs.is_null() {
            cs.write_bytes(0, 80);
            *(cs as *mut usize) = t.data(0);
            *(cs.add(8) as *mut i32) = 1;
        }
        cs.cast()
    }
}

extern "system" fn define_shape_loader_hook(load_process: *mut c_void, tag_info: *const i32) -> i64 {
    let Some(t) = LIVE.get() else {
        return 0;
    };
    if load_process.is_null()
        || tag_info.is_null()
        || INDEXED
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_empty()
    {
        return unsafe { (t.orig_define)(load_process, tag_info) };
    }
    unsafe {
        let alt = *(load_process.byte_add(1048) as *const *mut u8);
        let stream = if alt.is_null() {
            load_process.byte_add(80) as *mut u8
        } else {
            alt
        };
        let f = stream as *const i32;
        let populate: unsafe extern "system" fn(*mut c_void, i32) = t.fn_at(6);
        *stream.add(41) = 0;
        if (*f.add(20)).wrapping_sub(*f.add(19)) <= 1 {
            populate(stream.cast(), 2);
        }
        let tag_end = (*tag_info.add(3)).wrapping_add(*tag_info.add(2));
        let abs = (*f.add(21)).wrapping_sub(*f.add(20)).wrapping_add(*f.add(19));
        let remaining = tag_end.wrapping_sub(abs).wrapping_sub(2);
        let Ok(rem_len) = usize::try_from(remaining) else {
            return (t.orig_define)(load_process, tag_info);
        };
        let wanted = 2 + rem_len.min(32);
        if usize::try_from((*f.add(20)).wrapping_sub(*f.add(19))).unwrap_or(0) < wanted {
            populate(stream.cast(), wanted as i32);
        }
        let (Ok(pos), Ok(data_size)) = (usize::try_from(*f.add(19)), usize::try_from(*f.add(20)))
        else {
            return (t.orig_define)(load_process, tag_info);
        };
        let buf = *(stream.add(96) as *const *const u8);
        let Some(end2) = pos.checked_add(2).filter(|&e| e <= data_size && !buf.is_null()) else {
            return (t.orig_define)(load_process, tag_info);
        };
        let shape_id = u16::from_le_bytes([*buf.add(pos), *buf.add(pos + 1)]);
        let peek = std::slice::from_raw_parts(
            buf.add(end2),
            (data_size - end2).min(rem_len).min(32),
        );
        let Some((loaded_style, variants)) = match_shape(shape_id, rem_len, peek) else {
            return (t.orig_define)(load_process, tag_info);
        };
        let load_task = *(load_process.byte_add(56) as *const *mut c_void);
        if load_task.is_null() {
            return (t.orig_define)(load_process, tag_info);
        }
        let p_heap = *(load_task.byte_add(56) as *const *mut c_void);
        if p_heap.is_null() {
            return (t.orig_define)(load_process, tag_info);
        }
        let Ok(next_pos) = u32::try_from(end2) else {
            return (t.orig_define)(load_process, tag_info);
        };
        *(stream.add(76) as *mut u32) = next_pos;
        let read_shape: unsafe extern "system" fn(*mut c_void, *mut c_void, i32, i32, u8) -> u8 =
            t.fn_at(0);
        let loaded_cs = alloc_const_shape(t, p_heap);
        if loaded_cs.is_null() {
            return 0;
        }
        read_shape(loaded_cs, load_process, *tag_info, remaining, 1);

        let def = heap_alloc(p_heap, 48);
        if def.is_null() {
            (t.fn_at::<PtrVoidFn>(5))(loaded_cs);
            return 0;
        }
        (t.fn_at::<PtrPtrFn>(1))(def, loaded_cs);
        let get_bounds: unsafe extern "system" fn(*mut c_void, *mut [f32; 4], f32) =
            std::mem::transmute(*(*(def as *const *const usize)).byte_add(56));
        let mut rect = AlignedRect([0.0; 4]);
        get_bounds(def, &raw mut rect.0, 0.0);
        let (res_release, add_ref, rel): (PtrVoidFn, PtrVoidFn, PtrVoidFn) =
            (t.fn_at(3), t.fn_at(4), t.fn_at(5));
        let added = *(load_process.byte_add(952) as *const u32) == 0;
        if !added {
            res_release(def);
            rel(loaded_cs);
            return 0;
        }
        let char_id = u32::from(shape_id);
        let add_res: unsafe extern "system" fn(*mut c_void, *const u32, *mut c_void) -> i64 =
            t.fn_at(2);
        add_res(load_task, &raw const char_id, def);
        let provider = *(def.byte_add(32) as *const *mut c_void);
        if !provider.is_null() {
            add_ref(provider);
        }
        res_release(def);
        if provider.is_null() {
            rel(loaded_cs);
            return 0;
        }
        if (*(provider.byte_add(8) as *const AtomicI32)).load(Ordering::Acquire) <= 1 {
            rel(loaded_cs);
            rel(provider);
            return 0;
        }

        let mut cs_ptrs = [0usize; 3];
        cs_ptrs[loaded_style as usize] = loaded_cs as usize;
        let (log, parse_ctrl) = (
            *(load_process.byte_add(88) as *const *mut c_void),
            *(load_process.byte_add(96) as *const *mut c_void),
        );
        let mem_ctor: unsafe extern "system" fn(
            *mut c_void,
            *const u8,
            i32,
            *mut c_void,
            *mut c_void,
            *mut c_void,
        ) -> *mut c_void = t.fn_at(7);
        let stream_dtor: PtrVoidFn = t.fn_at(8);
        for (idx, maybe_raw) in variants.iter().enumerate() {
            if idx == loaded_style as usize {
                continue;
            }
            let (Some(raw), Ok(len)) = (
                maybe_raw,
                maybe_raw
                    .as_ref()
                    .map_or(Err(()), |r| i32::try_from(r.body.len()).map_err(|_| ())),
            ) else {
                continue;
            };
            let cs = alloc_const_shape(t, p_heap);
            if cs.is_null() {
                continue;
            }
            let mut alt_s = AlignedStream([0u64; 128]);
            let alt_ptr = alt_s.0.as_mut_ptr().cast::<c_void>();
            mem_ctor(alt_ptr, raw.body.as_ptr(), len, p_heap, log, parse_ctrl);
            let old_alt = *(load_process.byte_add(1048) as *const *mut c_void);
            *(load_process.byte_add(1048) as *mut *mut c_void) = alt_ptr;
            read_shape(cs, load_process, i32::from(raw.tag_code), len, 1);
            *(load_process.byte_add(1048) as *mut *mut c_void) = old_alt;
            stream_dtor(alt_ptr);
            cs_ptrs[idx] = cs as usize;
        }
        let (tracked, old_shapes) = {
            let mut icons = ICONS.lock().unwrap_or_else(PoisonError::into_inner);
            let old = icons
                .iter()
                .position(|i| i.provider == provider as usize)
                .map(|p| icons.swap_remove(p).shapes);
            icons.push(TrackedIcon {
                provider: provider as usize,
                shapes: cs_ptrs,
                applied: loaded_style,
            });
            (icons.len(), old)
        };
        if let Some(shapes) = old_shapes {
            for ptr in shapes.into_iter().filter(|&p| p != 0) {
                rel(ptr as *mut c_void);
            }
        }
        rel(provider);
        ICONS_GEN.fetch_add(1, Ordering::Release);
        APPLIED_STYLE.store(u8::MAX, Ordering::Release);
        if !LOGGED_TRACK.swap(true, Ordering::Relaxed) {
            tracing::info!(
                shape_id,
                ?loaded_style,
                tracked,
                "prompts: tracking live-swappable icon shapes"
            );
        }
    }
    0
}

fn untrack(t: &LiveTitle, provider: usize) {
    let removed = {
        let mut icons = ICONS.lock().unwrap_or_else(PoisonError::into_inner);
        icons
            .iter()
            .position(|i| i.provider == provider)
            .map(|p| icons.swap_remove(p))
    };
    if let Some(icon) = removed {
        let release: PtrVoidFn = unsafe { t.fn_at(5) };
        for ptr in icon.shapes.into_iter().filter(|&p| p != 0) {
            unsafe { release(ptr as *mut c_void) };
        }
    }
}

extern "system" fn provider_dtor_hook(provider: *mut c_void, flags: i32) -> *mut c_void {
    let Some(t) = LIVE.get() else {
        return provider;
    };
    untrack(t, provider as usize);
    unsafe { (t.orig_dtor)(provider, flags) }
}

extern "system" fn provider_dtor_thunk_hook(subobj: *mut c_void, flags: i32) -> *mut c_void {
    let Some(t) = LIVE.get() else {
        return subobj;
    };
    untrack(t, (subobj as usize).wrapping_sub(16));
    unsafe { (t.orig_dtor_thunk)(subobj, flags) }
}

#[derive(Clone, Copy)]
enum PrevRef {
    Raw(usize),
    Rebuilt(usize),
}

struct PendingRebuild {
    root: usize,
    cont: usize,
    entry: usize,
    nd: usize,
    depth: u16,
    prev: PrevRef,
}

// Offsets read from supported build Scaleform TreeCacheNode/Container/Root
// (gated at install() by SUPPORTED_BUILDER + vtable/code RVA validation):
// +16 prev, +24 next, +40 entry/pRenderer, +64 pMaskNode (TreeCacheNode*),
// +72 depth, +96 Children sentinel, +120 Children.pFirst, +144 ShapeMeshProvider,
// +176/+200 pending updates.
//
// Phase 1 destroys matching `TreeCacheShape` / `TreeCacheShapeLayer` nodes
// BEFORE `ShapeMeshProvider::ReleaseCache` tears down their `MeshKeySet`, so
// `TreeCacheShapeLayer::~TreeCacheShapeLayer -> MeshKey::Release` never
// touches a freed `MeshKeySet`.
unsafe fn detach_swapped_nodes(
    t: &LiveTitle,
    root: usize,
    swapped: &HashSet<usize>,
    cont: usize,
    out: &mut Vec<PendingRebuild>,
) {
    debug_assert!(root != 0 && cont != 0);
    let mut visit = |node: usize, prev: PrevRef| -> Option<usize> {
        if node == 0 {
            return None;
        }
        unsafe {
            let vt = *(node as *const usize);
            debug_assert!(vt != 0);
            if vt == t.data(2) || vt == t.data(3) {
                let entry = *((node + 40) as *const usize);
                if entry == 0 {
                    return None;
                }
                let get_rd: unsafe extern "system" fn(*mut c_void) -> *mut c_void = t.fn_at(11);
                let nd = get_rd(entry as *mut c_void) as usize;
                if nd == 0
                    || *(nd as *const usize) != t.data(1)
                    || !swapped.contains(&*((nd + 144) as *const usize))
                {
                    return None;
                }
                let depth = *((node + 72) as *const u16);
                // SAFETY: `entry` (`TreeNode`) owns its `TreeCacheNode` (`node`) via `+40`
                // (`pRenderer`) and outlives `~TreeCacheNode()`.
                *((entry + 40) as *mut usize) = 0;
                let dtor: DtorFn = std::mem::transmute(*(vt as *const usize));
                dtor(node as *mut c_void, 1);
                let idx = out.len();
                out.push(PendingRebuild {
                    root,
                    cont,
                    entry,
                    nd,
                    depth,
                    prev,
                });
                Some(idx)
            } else if vt != 0 && *((vt + 0x60) as *const usize) == t.code(16) {
                detach_swapped_nodes(t, root, swapped, node, out);
                None
            } else {
                None
            }
        }
    };
    unsafe {
        let _ = visit(*((cont + 64) as *const usize), PrevRef::Raw(0));
        let sentinel = cont + 96;
        let mut child = *((cont + 120) as *const usize);
        let mut last_rebuilt = None;
        while child != 0 && child != sentinel {
            let next = *((child + 24) as *const usize);
            let prev = match last_rebuilt {
                Some(idx) => PrevRef::Rebuilt(idx),
                None => PrevRef::Raw(*((child + 16) as *const usize)),
            };
            last_rebuilt = visit(child, prev);
            child = next;
        }
    }
}

extern "system" fn hal_begin_frame_hook(hal: *mut c_void) -> u8 {
    let Some(t) = LIVE.get() else {
        return 0;
    };
    let ok = unsafe { (t.orig_hal_begin)(hal) };
    let want = active_style();
    if ok == 0 || hal.is_null() || APPLIED_STYLE.load(Ordering::Acquire) == want as u8 {
        return ok;
    }
    let epoch = ICONS_GEN.load(Ordering::Acquire);
    let mut to_swap = Vec::new();
    unsafe {
        let (add_ref, rel, rel_cache, attach): (PtrVoidFn, PtrVoidFn, PtrVoidFn, PtrPtrFn) =
            (t.fn_at(4), t.fn_at(5), t.fn_at(9), t.fn_at(10));
        // Snapshot under `ICONS` with owned RefCountBase refs (`[provider+8]` > 0
        // and `new_cs`), then drop the lock before calling into Scaleform.
        {
            let mut icons = ICONS.lock().unwrap_or_else(PoisonError::into_inner);
            if icons.is_empty() {
                return ok;
            }
            for icon in icons.iter_mut() {
                if icon.applied == want {
                    continue;
                }
                let new_cs = icon.shapes[want as usize];
                if new_cs == 0 {
                    continue;
                }
                let rc = &*((icon.provider + 8) as *const AtomicI32);
                if rc
                    .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                        (n > 0).then(|| n.checked_add(1)).flatten()
                    })
                    .is_err()
                {
                    continue;
                }
                add_ref(new_cs as *mut c_void);
                icon.applied = want;
                to_swap.push((icon.provider, new_cs));
            }
        }
        let swapped: HashSet<usize> = to_swap.iter().map(|&(p, _)| p).collect();
        let (chain, upd_tree): (PtrVoidFn, unsafe extern "system" fn(*mut c_void, *mut c_void)) =
            (t.fn_at(14), t.fn_at(15));
        let mut pending = Vec::new();
        if !swapped.is_empty() {
            // Phase 1: drain pending tree updates and destroy old shape cache nodes
            // while each provider's `MeshKeySet` is still alive.
            let sentinel = (hal as usize) + 304;
            let mut root = *((hal as usize + 328) as *const usize);
            while root != 0 && root != sentinel {
                let next = *((root + 24) as *const usize);
                if *((root + 176) as *const usize) != 0 || *((root + 200) as *const u32) != 0 {
                    chain(root as *mut c_void);
                    upd_tree(root as *mut c_void, hal);
                }
                detach_swapped_nodes(t, root, &swapped, root, &mut pending);
                root = next;
            }
        }
        // Phase 2: release old `MeshKeySet` caches and attach the new shapes.
        let mut held_providers = Vec::with_capacity(to_swap.len());
        for (provider, new_cs) in to_swap {
            rel_cache((provider + 0x18) as *mut c_void);
            attach(provider as *mut c_void, new_cs as *mut c_void);
            rel(new_cs as *mut c_void);
            held_providers.push(provider);
        }
        // Phase 3: rebuild the detached shape cache nodes against the new shapes.
        let mut dirty_roots = HashSet::new();
        if !pending.is_empty() {
            let upd: unsafe extern "system" fn(
                *mut c_void,
                *mut c_void,
                *mut c_void,
                *mut c_void,
                *mut c_void,
                u16,
            ) -> *mut c_void = t.fn_at(12);
            let add: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) -> u32 = t.fn_at(13);
            let mut rebuilt = vec![0usize; pending.len()];
            for (i, item) in pending.iter().enumerate() {
                let prev = match item.prev {
                    PrevRef::Raw(p) => p,
                    PrevRef::Rebuilt(idx) => rebuilt[idx],
                };
                let child = upd(
                    item.nd as *mut c_void,
                    hal,
                    item.cont as *mut c_void,
                    prev as *mut c_void,
                    item.entry as *mut c_void,
                    item.depth,
                );
                if !child.is_null() {
                    rebuilt[i] = child as usize;
                    add(item.root as *mut c_void, child, 1 | 0x100_0000);
                    add(item.root as *mut c_void, item.cont as *mut c_void, 0x100_0000);
                    dirty_roots.insert(item.root);
                } else {
                    rebuilt[i] = prev;
                }
            }
            for &root in &dirty_roots {
                chain(root as *mut c_void);
                upd_tree(root as *mut c_void, hal);
            }
        }
        if !swapped.is_empty() {
            tracing::info!(
                ?want,
                icons = swapped.len(),
                rebuilt_roots = dirty_roots.len(),
                "prompts: live-switched icon shapes"
            );
        }
        for provider in held_providers {
            rel(provider as *mut c_void);
        }
        APPLIED_STYLE.store(
            if ICONS_GEN.load(Ordering::Acquire) == epoch {
                want as u8
            } else {
                u8::MAX
            },
            Ordering::Release,
        );
    }
    ok
}
