//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! The title creates some 60,000 pipelines in its first 20
//! seconds and draws with a few dozen (decision 0007, step 3). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! shortcut: only vertex plus pixel pipelines from streams and compute
//! pipelines get host pipelines; mesh, tessellation and geometry stages,
//! and the plain graphics description, keep their containers only. The 32-byte
//! packet after the header stays zero: titles only copy it inline, which
//! our null command-list limits keep from running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
use std::sync::{Arc, Mutex, OnceLock};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, PIPELINE, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    container: Vec<u8>,
    /// Its part in the stand-in for the indirect light.
    #[cfg(windows)]
    pub(crate) ambient: Option<crate::ambient::Role>,
    /// A pixel program's part in a mirror's view.
    #[cfg(windows)]
    pub(crate) mirror: Option<crate::mirror::Part>,
    #[cfg(windows)]
    translated: OnceLock<Option<Translated>>,
    /// Masked pixel-shader form (`OMSetSampleMaskX`), `None` for the plain shader.
    #[cfg(windows)]
    pub(crate) mask: Option<victory_shader::emit::PixelMask>,
    #[cfg(windows)]
    masked_twins: Mutex<Vec<Arc<Shader>>>,
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

/// Every container seen, by full content hash.
static SHADERS: Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>> = Mutex::new(None);

/// For the memory lines: containers kept and their bytes, translations
/// kept and the bytes of their host code. None of them is ever let go.
static KEPT: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the shader table and the pipeline library keep in memory:
/// containers and their bytes, translations and their bytes, the bytes of
/// the library's file (kept whole while the library lives) and what its
/// last save wrote.
#[cfg(windows)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn kept() -> [u64; 7] {
    use std::sync::atomic::Ordering::Relaxed;
    [
        KEPT[0].load(Relaxed),
        KEPT[1].load(Relaxed),
        KEPT[2].load(Relaxed),
        KEPT[3].load(Relaxed),
        library::BLOB.load(Relaxed),
        library::SAVED.load(Relaxed),
        library::TRIMMED_BYTES.load(Relaxed),
    ]
}

/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    let full = blake3::hash(bytes);
    let mut shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    shaders
        .get_or_insert_with(HashMap::new)
        .entry(*full.as_bytes())
        .or_insert_with(|| {
            KEPT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            KEPT[1].fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
            Arc::new(Shader {
                stage,
                hash: full.to_hex()[..16].to_owned(),
                container: bytes.to_vec(),
                #[cfg(windows)]
                ambient: (stage == "compute").then(|| crate::ambient::role(bytes)).flatten(),
                #[cfg(windows)]
                mirror: (stage == "pixel").then(|| crate::mirror::part(bytes)).flatten(),
                #[cfg(windows)]
                translated: OnceLock::new(),
                #[cfg(windows)]
                mask: None,
                #[cfg(windows)]
                masked_twins: Mutex::new(Vec::new()),
            })
        })
        .clone()
}

/// A translated shader and the console resources its code reads.
#[cfg(windows)]
pub(crate) struct Translated {
    pub(crate) host: victory_shader::emit::HostShader,
    /// Host DXIL bytecode extracted from `host.dxil` so idle shaders can
    /// drop their heap bytes after pipeline creation (`trim_shader_bytecode`).
    dxil: Mutex<Option<Arc<[u8]>>>,
    dxil_used_ms: std::sync::atomic::AtomicU64,
    /// Output row used for `SV_Position` in the translated DXIL (`OSG1`),
    /// cached here so masked pixel-shader twins can read it without reloading
    /// trimmed bytecode.
    pub(crate) position_row: Option<u32>,
    /// A compute program's threads in a group.
    pub(crate) threads: Option<[u32; 3]>,
    pub(crate) used: Vec<victory_shader::UsedResource>,
    pub(crate) tables: crate::draw::TablePlan,
    /// Whether the shader's code can store to buffer memory ([`stores`]);
    /// true when its code is not known.
    pub(crate) stores: bool,
    /// Whether it can store through raw addresses ([`stores_by_address`]).
    pub(crate) stores_by_address: bool,
    /// Whether it stores through a view it picks from the heap by an index,
    /// once asked (`crate::picked`).
    pub(crate) picks: std::sync::atomic::AtomicU8,
}

#[cfg(windows)]
impl Shader {
    /// The translation, made on first use; a shader that does not
    /// translate is logged once.
    pub(crate) fn translated(&self) -> Option<&Translated> {
        self.translated
            .get_or_init(|| {
                // Time spent here is part of a slow pipeline's time
                // (`slow-pipelines.txt`); this tells it from the driver's.
                let began = std::time::Instant::now();
                let done = translate(&self.container, self.mask);
                let ms = began.elapsed().as_millis() as u64;
                // `VICTORY_SHADER_SAVE=<dir>`: each shader as the title gave it (`.cdxil`) and as
                // translated (`.dxil`), by the hash crash reports name it with
                if let Some(dir) = std::env::var_os("VICTORY_SHADER_SAVE") {
                    let dir = std::path::PathBuf::from(dir);
                    let _ = std::fs::create_dir_all(&dir);
                    let suffix = self.mask.map(|m| format!(".mask{:?}", m.position_row)).unwrap_or_default();
                    let stem = format!("{}.{}{suffix}", self.hash, self.stage);
                    let _ = std::fs::write(dir.join(format!("{stem}.cdxil")), &self.container);
                    if let Ok(t) = &done
                        && let Some(dxil) = t.dxil.lock().unwrap_or_else(|e| e.into_inner()).as_deref()
                    {
                        let _ = std::fs::write(dir.join(format!("{stem}.dxil")), dxil);
                    }
                }
                if let Ok(t) = &done {
                    KEPT[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if let Some(dxil) = t.dxil.lock().unwrap_or_else(|e| e.into_inner()).as_deref() {
                        KEPT[3].fetch_add(dxil.len() as u64, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                match &done {
                    Ok(t) => tracing::info!(
                        stage = self.stage,
                        hash = %self.hash,
                        user_data = t.host.user_data.len(),
                        samplers = t.host.samplers.len(),
                        ms,
                        "shader translated"
                    ),
                    Err(e) => tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        ms,
                        "shader does not translate; its pipelines' draws are dropped"
                    ),
                }
                done.ok()
            })
            .as_ref()
    }

    /// Returns the host DXIL bytecode for pipeline compilation, reloading from
    /// `shader_cache` transparently if trimmed during an earlier sweep.
    pub(crate) fn dxil(&self) -> Option<Arc<[u8]>> {
        let t = self.translated()?;
        let now = crate::host::now_ms();
        t.dxil_used_ms.store(now, std::sync::atomic::Ordering::Relaxed);
        {
            let guard = t.dxil.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(ref bytes) = *guard {
                return Some(Arc::clone(bytes));
            }
        }
        let reloaded: Arc<[u8]> = match self.mask {
            Some(mask) => crate::shader_cache::host_shader_masked(&self.container, mask),
            None => crate::shader_cache::host_shader(&self.container),
        }
        .ok()?
        .dxil
        .into();
        let mut guard = t.dxil.lock().unwrap_or_else(|e| e.into_inner());
        let bytes = match guard.as_ref() {
            Some(existing) => Arc::clone(existing),
            None => {
                KEPT[3].fetch_add(reloaded.len() as u64, std::sync::atomic::Ordering::Relaxed);
                *guard = Some(Arc::clone(&reloaded));
                reloaded
            }
        };
        t.dxil_used_ms.store(crate::host::now_ms(), std::sync::atomic::Ordering::Relaxed);
        Some(bytes)
    }
}

#[cfg(windows)]
impl Shader {
    /// The translation if it is already made, without starting it.
    fn translation_made(&self) -> Option<&Translated> {
        self.translated.get()?.as_ref()
    }

    /// This pixel shader as translated for draws under the console's sample
    /// mask, in the form `mask` (`victory_shader::emit::with_pixel_mask`):
    /// another shader to pipelines and to the pipeline library, made once for
    /// each form.
    ///
    /// Ported from `ReTerryDavis/ReVIctory` PR `#31` (`4a783e4`, GPL-3.0).
    pub(crate) fn masked(&self, mask: victory_shader::emit::PixelMask) -> Arc<Shader> {
        let mut twins = self.masked_twins.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(twin) = twins.iter().find(|t| t.mask == Some(mask)) {
            return twin.clone();
        }
        let twin = Arc::new(Shader {
            stage: self.stage,
            hash: self.hash.clone(),
            container: self.container.clone(),
            ambient: self.ambient,
            mirror: self.mirror,
            translated: OnceLock::new(),
            mask: Some(mask),
            masked_twins: Mutex::new(Vec::new()),
        });
        twins.push(twin.clone());
        twin
    }

    /// The console programs of the container; `None` if they are not known.
    pub(crate) fn programs(&self) -> Option<Vec<victory_shader::NativeProgram>> {
        use victory_shader::{Container, FourCC};
        let c = Container::parse(&self.container).ok()?;
        let part = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC))?;
        victory_shader::native_programs(part.data).ok()
    }
}

#[cfg(windows)]
fn translate(container: &[u8], mask: Option<victory_shader::emit::PixelMask>) -> Result<Translated, String> {
    use victory_shader::{Container, FourCC, HwStage};
    // The translation depends on it (a view index past a capped heap).
    crate::descriptor::host::probe_view_limit();
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let programs = match c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) {
        Some(part) => victory_shader::native_programs(part.data).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    let mut host = match mask {
        Some(mask) => crate::shader_cache::host_shader_masked(container, mask)?,
        None => crate::shader_cache::host_shader(container)?,
    };
    if programs.iter().any(|p| p.stage == HwStage::Cs) {
        crate::hwrt::note_program(container, &host.ray_queries);
    }
    let position_row = victory_shader::emit::position_row(&host.dxil);
    let dxil: Arc<[u8]> = std::mem::take(&mut host.dxil).into();
    let stores = programs.is_empty() || programs.iter().any(stores);
    let threads = programs.iter().find_map(|p| match &p.io {
        victory_shader::native::StageIo::Cs(cs) if cs.threads.iter().all(|&n| n > 0) => Some(cs.threads),
        _ => None,
    });
    let stores_by_address = programs.is_empty() || programs.iter().any(stores_by_address);
    let used = programs
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
            )
        })
        .map(|p| p.used)
        .unwrap_or_default();
    let tables = crate::draw::TablePlan::new(&used, &host.root_indexed_views);
    Ok(Translated {
        host,
        dxil: Mutex::new(Some(dxil)),
        dxil_used_ms: std::sync::atomic::AtomicU64::new(crate::host::now_ms()),
        position_row,
        threads,
        used,
        tables,
        stores,
        stores_by_address,
        picks: Default::default(),
    })
}

/// The compute pipelines of the console's ray-tracing structure builder
/// (`XboxBvhBuilder.dll`; its programs are the ones with a spilled
/// user-data table) run **all or none**. Its stages feed each other
/// through memory: a stage that runs on what a dropped stage never wrote
/// computes its store offsets from garbage. The structures lie in plain
/// title memory, between the title's own objects, and a root view has no
/// size, so those stores land on the neighbours (run 98, with 14 of 35
/// stages translated: the title died within a second of the first builder
/// submission, on pointers that had become bounding-box bit patterns).
///
/// So a builder dispatch runs only while every builder pipeline the title
/// has created has a host pipeline; the first builder dispatch makes them
/// all on the spot instead of over the next frames (a stage "still being
/// made" would be a dropped stage). While one cannot be made the builder
/// is off; it is looked at again when the title creates another. A stage
/// that could not be bound stops the stages after it for the rest of that
/// frame and the next ([`builder_rests`]); it turned the builder off for the
/// rest of the run at first.
///
/// shortcut: and only with `VICTORY_BVH_BUILDER=1`, until a run has shown
/// the whole builder and the host side of title memory by address
/// (`memory.rs`) working on a card; nothing reads the structures before
/// the programs that walk them translate.
#[cfg(windows)]
struct Builder {
    pipelines: Vec<Arc<make::Pending>>,
    /// Every one of `pipelines` has a host pipeline.
    whole: bool,
    /// One could not be made, of so many (0: none).
    off: usize,
    /// No stage runs before this frame.
    rests: u64,
}

#[cfg(windows)]
static BUILDER: Mutex<Builder> = Mutex::new(Builder {
    pipelines: Vec::new(),
    whole: false,
    off: 0,
    rests: 0,
});

/// Whether `shaders` are a pipeline of the structure builder.
#[cfg(windows)]
fn of_builder(shaders: &[Arc<Shader>]) -> bool {
    use victory_shader::{Container, FourCC};
    let [shader] = shaders else { return false };
    if shader.stage != "compute" {
        return false;
    }
    let Ok(c) = Container::parse(&shader.container) else {
        return false;
    };
    c.part(FourCC::DXIL)
        .and_then(|part| victory_shader::native_programs(part.data).ok())
        .is_some_and(|programs| programs.iter().any(victory_shader::spill::is_spilled))
}

/// `VICTORY_BVH_QUARANTINE=1`: what the structure builder's stages store
/// stays in the host's copies and is not copied back into title memory. A
/// check for a first run of the whole builder: a stage that stores where
/// it should not can then not reach the title's own objects (run 98), and
/// the programs that walk the structures read the host's copies anyway.
/// shortcut: not a way to run: the title also reads results back (sizes,
/// counters) and gets none, and a copy's pages are overwritten from title
/// memory when the title writes them.
#[cfg(windows)]
pub(crate) fn builder_quarantined(this: This) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    is_builder(this) && *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_QUARANTINE").is_some_and(|v| v == "1"))
}

/// Whether the title's pipeline `this` is one of the structure builder's.
#[cfg(windows)]
pub(crate) fn is_builder(this: This) -> bool {
    !this.is_null() && pipeline(this).builder
}

/// Dead ray-tracing compute passes that only feed unused RT outputs/BVHs when
/// ray tracing is completely off (`upsidedownstack/VIctory-Performance`
/// `487fc68`, GPL-3.0). Opt-in only (`=1`) because skipping resolve/trace
/// passes breaks diffuse/reflection radiance buffers and ambient stand-ins on
/// titles/profiles that still read them.
#[cfg(windows)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeadRt {
    /// `CS_RaytracingResolve` (`VICTORY_RT_SKIP_RESOLVE=1`, default off).
    Resolve,
    /// BVH-feeding / BVH-only compute passes (`CSGenerateHairVB`,
    /// `CS_ScreenProbes_TraceRays*`, `CS_RaytraceVBuffer*` without
    /// `Voxels`/`Fallback`; `VICTORY_RT_SKIP_DEAD=1`, default off).
    /// `CSComputeSkinning` is intentionally excluded because it drives live
    /// character mesh deformation.
    Feeds,
}

#[cfg(windows)]
fn bytes_contain(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

#[cfg(windows)]
fn dead_rt_of_bytes(container: &[u8]) -> Option<DeadRt> {
    if bytes_contain(container, b"CS_RaytracingResolve") {
        return Some(DeadRt::Resolve);
    }
    if bytes_contain(container, b"CSGenerateHairVB") {
        return Some(DeadRt::Feeds);
    }
    if (bytes_contain(container, b"CS_ScreenProbes_TraceRays") || bytes_contain(container, b"CS_RaytraceVBuffer"))
        && !bytes_contain(container, b"Voxels")
        && !bytes_contain(container, b"Fallback")
    {
        return Some(DeadRt::Feeds);
    }
    None
}

#[cfg(windows)]
fn dead_rt_of(shaders: &[Arc<Shader>]) -> Option<DeadRt> {
    let [shader] = shaders else { return None };
    if shader.stage != "compute" {
        return None;
    }
    dead_rt_of_bytes(&shader.container)
}

#[cfg(windows)]
fn dead_rt_skip_policy(
    kind: DeadRt,
    hwrt: bool,
    bvh_builder: bool,
    rays: bool,
    skip_resolve: Option<&str>,
    skip_dead: Option<&str>,
) -> bool {
    if hwrt || bvh_builder || rays {
        return false;
    }
    match kind {
        DeadRt::Resolve => skip_resolve.is_some_and(|v| v.trim() == "1"),
        DeadRt::Feeds => skip_dead.is_some_and(|v| v.trim() == "1"),
    }
}

#[cfg(windows)]
fn dead_rt_skip_enabled(kind: DeadRt) -> bool {
    static POLICY: OnceLock<(bool, bool)> = OnceLock::new();
    let &(resolve, dead) = POLICY.get_or_init(|| {
        let hwrt = crate::hwrt::requested();
        let bvh_builder = std::env::var_os("VICTORY_BVH_BUILDER")
            .is_some_and(|v| v.to_str().is_some_and(|s| s.trim() == "1"));
        let rays = std::env::var_os("VICTORY_RAYS")
            .is_some_and(|v| v.to_str().is_some_and(|s| s.trim() == "1"));
        let skip_resolve = std::env::var("VICTORY_RT_SKIP_RESOLVE").ok();
        let skip_dead = std::env::var("VICTORY_RT_SKIP_DEAD").ok();
        let resolve = dead_rt_skip_policy(DeadRt::Resolve, hwrt, bvh_builder, rays, skip_resolve.as_deref(), skip_dead.as_deref());
        let dead = dead_rt_skip_policy(DeadRt::Feeds, hwrt, bvh_builder, rays, skip_resolve.as_deref(), skip_dead.as_deref());
        tracing::info!(
            skip_resolve = resolve,
            skip_dead = dead,
            rt_active = hwrt || bvh_builder || rays,
            "RT-off dead compute skip policy"
        );
        (resolve, dead)
    });
    match kind {
        DeadRt::Resolve => resolve,
        DeadRt::Feeds => dead,
    }
}

/// Whether `this` is a dead ray-tracing compute pipeline that should be left
/// out because ray tracing is completely off (`DeadRt`).
#[cfg(windows)]
pub(crate) fn dead_rt_left_out(this: This) -> bool {
    !this.is_null() && pipeline(this).dead_rt.is_some_and(dead_rt_skip_enabled)
}

/// Whether `this` is a compute pipeline that may dispatch a `[1, 1, 1]`
/// BVH compacted-size query (`memory::asks_size`), used during thin recording.
#[cfg(windows)]
pub(crate) fn maybe_size_query(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let p = pipeline(this);
    let [shader] = p.shaders.as_slice() else {
        return false;
    };
    if shader.stage != "compute" {
        return false;
    }
    match shader.translated.get() {
        Some(Some(t)) => {
            t.threads == Some([1, 1, 1])
                && t.host.root_srvs.contains(&victory_shader::emit::SLOT_MEMORY)
                && (p.builder || (t.stores && t.stores_by_address))
        }
        Some(None) => false,
        // Untranslated compute shader on first use: keep conservative until translated.
        None => true,
    }
}

/// A stage of the builder was dropped after all: none runs for the rest of
/// this frame and the next (what it fed is not there).
#[cfg(windows)]
pub(crate) fn builder_rests(why: &'static str) {
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    b.rests = crate::frame::current() + 2;
    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20 {
        tracing::warn!(why, "the ray-tracing structure builder rests for this frame and the next: its stages run all or none");
    }
}

/// At a dispatch of a builder pipeline: whether the builder runs (see
/// [`Builder`]).
#[cfg(windows)]
pub(crate) fn builder_runs() -> bool {
    static ALLOWED: OnceLock<bool> = OnceLock::new();
    if crate::hwrt::requested()
        || !*ALLOWED.get_or_init(|| std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1"))
    {
        return false;
    }
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    if b.off == b.pipelines.len() || crate::frame::current() < b.rests {
        return false;
    }
    if b.whole {
        return true;
    }
    let missing: Vec<String> = b.pipelines.iter().filter(|p| !make::now(p)).map(|p| make::hashes(p)).collect();
    if !missing.is_empty() {
        b.off = b.pipelines.len();
        tracing::warn!(
            missing = missing.len(),
            of = b.pipelines.len(),
            which = ?missing,
            "the ray-tracing structure builder stays off: not all of its programs have a host pipeline, and its stages run all or none"
        );
        return false;
    }
    b.off = 0;
    tracing::info!(
        pipelines = b.pipelines.len(),
        "the ray-tracing structure builder runs: all of its programs have host pipelines"
    );
    b.whole = true;
    true
}

/// Whether a console program can store to buffer memory: it has a buffer,
/// typed-buffer, scalar-memory, flat or global store or atomic, or code
/// that is not all known (an instruction of those kinds outside our table,
/// an indirect jump, code that does not decode). Stores to textures
/// (image instructions) and to the program's own scratch memory do not
/// count: neither reaches a buffer's host copy. After upstream #413,
/// which leaves scalar-memory stores out and counts image stores.
#[cfg(windows)]
fn stores(program: &victory_shader::NativeProgram) -> bool {
    use victory_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        let name = i.name();
        match i.encoding {
            Encoding::Mubuf
            | Encoding::Mtbuf
            | Encoding::Smem
            | Encoding::Flat
            | Encoding::Global => name.is_none_or(|n| {
                (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
            }),
            Encoding::Sop1 => name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")),
            _ => false,
        }
    })
}

/// Whether a console program can store to memory through raw addresses
/// (`crate::memory`): a flat or global store or atomic, or code that does
/// not decode. The programs that only walk ray-tracing structures do not,
/// whatever they store through views.
#[cfg(windows)]
fn stores_by_address(program: &victory_shader::NativeProgram) -> bool {
    use victory_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        matches!(i.encoding, Encoding::Flat | Encoding::Global)
            && i.name()
                .is_none_or(|n| (n.contains("store") || n.contains("atomic")) && !n.contains("scratch"))
    })
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// What its host pipeline is made from, and the host pipeline once made
    /// (by a worker: the title may release the pipeline meanwhile).
    #[cfg(windows)]
    host: Arc<make::Pending>,
    /// Guarded masked twin created lazily on the first draw under a partial
    /// `OMSetSampleMaskX` mask.
    #[cfg(windows)]
    masked: OnceLock<Option<Arc<make::Pending>>>,
    /// One of the ray-tracing structure builder's ([`Builder`]).
    #[cfg(windows)]
    builder: bool,
    /// Dead RT-only compute pass (`DeadRt`) when ray tracing is off.
    #[cfg(windows)]
    dead_rt: Option<DeadRt>,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    if p.bound.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let frame = crate::frame::current();
    for shader in &p.shaders {
        tracing::info!(pipeline = ?this, frame, stage = shader.stage, size = shader.container.len(), hash = %shader.hash, "first bind");
    }
}

/// The host pipeline of a title pipeline; `None` if one of its shaders does
/// not translate, the host refuses it, or it is still being made (its first
/// use starts that, see [`make`]).
#[cfg(windows)]
pub(crate) fn host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    make::ready(&pipeline(this).host)
}

/// The host pipeline of a title pipeline for a draw under the console's sample
/// mask (as [`host_pipeline`]): its pixel shader discards the pixels the mask
/// leaves out (`victory_shader::emit::with_pixel_mask`). `None` while it is
/// being made (its first use starts that, and the draw does not wait), when the
/// title's pipeline has no pixel shader, or when it cannot be made; the draw
/// then takes the title's pipeline, which draws every pixel. Asked only once
/// the title's pipeline is made: the masked pixel shader reads the position
/// where the vertex or mesh shader writes it, which that translation records.
///
/// Ported from `ReTerryDavis/ReVIctory` PR `#31` (`4a783e4`, GPL-3.0).
#[cfg(windows)]
pub(crate) fn host_pipeline_masked<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    let masked = match p.masked.get() {
        Some(masked) => masked.as_ref()?,
        None => {
            let ps = p.shaders.iter().position(|s| s.stage == "pixel");
            let before = p.shaders.iter().find(|s| matches!(s.stage, "vertex" | "mesh"));
            // (Not on this thread: a stage not translated yet leaves it for a later draw.)
            let position_row = match (ps, before) {
                (Some(_), Some(before)) => before.translation_made()?.position_row,
                _ => None,
            };
            p.masked
                .get_or_init(|| {
                    let mut shaders = p.shaders.clone();
                    shaders[ps?] = shaders[ps?].masked(victory_shader::emit::PixelMask { position_row });
                    let graphics = p.host.graphics.as_deref().map(|g| Box::new(g.clone()));
                    Some(Arc::new(make::Pending::new(shaders, graphics)))
                })
                .as_ref()?
        }
    };
    make::ready(masked)
}

/// Whether any shader stage in title pipeline `this` satisfies `pred`.
#[cfg(windows)]
pub(crate) fn shaders_any(this: This, mut pred: impl FnMut(&Shader) -> bool) -> bool {
    !this.is_null() && pipeline(this).shaders.iter().any(|s| pred(s))
}

/// Host pipelines queued and not made yet.
#[cfg(windows)]
pub(crate) fn making() -> u64 {
    make::waiting()
}

/// Draws and dispatches asked of pipelines left out on purpose since the last
/// call (ray-tracing passes without the structure builder).
#[cfg(windows)]
pub(crate) fn take_left_out() -> u64 {
    make::take_left_out()
}

/// Draws and dispatches whose wait was skipped on repeat frames after
/// exhausting an earlier frame's wait budget while still compiling.
#[cfg(windows)]
pub(crate) fn take_skipped_repeat() -> u64 {
    make::take_skipped_repeat()
}

/// Draws and dispatches dropped since the last [`take_drops`], by reason.
#[cfg(windows)]
static DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Shader hashes as printed in the pipeline diagnostics.
#[cfg(all(windows, feature = "diagnostics"))]
fn parse_skip_hashes(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|hash| !hash.is_empty())
        .filter_map(|hash| {
            if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(hash.to_ascii_lowercase())
            } else {
                tracing::warn!(
                    hash,
                    "VICTORY_SKIP_PIPELINES expects 16-digit shader hashes"
                );
                None
            }
        })
        .collect()
}

#[cfg(all(windows, feature = "diagnostics"))]
fn skipped_shader(p: &Pipeline) -> Option<&str> {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    let hashes = HASHES.get_or_init(|| {
        let value = std::env::var("VICTORY_SKIP_PIPELINES").unwrap_or_default();
        parse_skip_hashes(&value)
    });
    if hashes.is_empty() {
        return None;
    }
    p.shaders
        .iter()
        .find(|shader| hashes.contains(&shader.hash))
        .map(|shader| shader.hash.as_str())
}

#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn is_skipped(this: This) -> bool {
    !this.is_null() && skipped_shader(pipeline(this)).is_some()
}

/// Counts a draw or dispatch of `this` intentionally skipped or dropped
/// for want of a host pipeline. Release builds count them too: the frame
/// line's "dropped ... without a host pipeline" is otherwise all a log says.
#[cfg(windows)]
pub(crate) fn note_drop(this: This) {
    let why = if this.is_null() {
        "no pipeline set".to_owned()
    } else {
        let p = pipeline(this);
        #[cfg(feature = "diagnostics")]
        let skipped = skipped_shader(p).map(|hash| format!("skipped shader {hash}"));
        #[cfg(not(feature = "diagnostics"))]
        let skipped: Option<String> = None;
        skipped
            .or_else(|| make::missing(&p.host))
            .unwrap_or_else(|| "its host pipeline was made (dropped at binding)".to_owned())
    };
    note_why(why);
}

/// Counts a draw or dispatch dropped for `why`.
#[cfg(windows)]
pub(crate) fn note_why(why: String) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(0, || format!("DROPPED {why}"));
    let mut drops = DROPS.lock().unwrap_or_else(|e| e.into_inner());
    *drops.get_or_insert_with(HashMap::new).entry(why).or_default() += 1;
}

/// The drops counted since the last call, most first.
#[cfg(windows)]
pub(crate) fn take_drops() -> Vec<(String, u64)> {
    let drops = DROPS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut drops: Vec<(String, u64)> = drops.into_iter().flatten().collect();
    // Frame reports only show the first 40 reasons. Keep ties ordered so
    // a HashMap iteration order change cannot change which reasons appear.
    drops.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    drops
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    if code.code.is_null() || code.size == 0 {
        return None;
    }
    // SAFETY: the title passes `size` bytes of shader code.
    Some(shader(stage, unsafe {
        std::slice::from_raw_parts(code.code, code.size)
    }))
}

fn hand_out(
    shaders: Vec<Arc<Shader>>,
    #[cfg(windows)] graphics: Option<Box<host::GraphicsState>>,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::trace!(?shaders, "pipeline state");
    #[cfg(windows)]
    let host = Arc::new(make::Pending::new(shaders.clone(), graphics));
    #[cfg(windows)]
    known::note(host.key(), &shaders, host.graphics.as_deref());
    #[cfg(windows)]
    make::early(&host);
    #[cfg(windows)]
    let builder = of_builder(&shaders);
    #[cfg(windows)]
    let dead_rt = dead_rt_of(&shaders);
    #[cfg(windows)]
    if builder {
        // Another stage: the group is looked at again at its next dispatch.
        let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
        b.pipelines.push(host.clone());
        b.whole = false;
    }
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        #[cfg(windows)]
        host,
        #[cfg(windows)]
        masked: OnceLock::new(),
        #[cfg(windows)]
        builder,
        #[cfg(windows)]
        dead_rt,
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
    });
    object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out)
}

/// Device method.
pub(crate) extern "system" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders = stages.filter_map(|(s, c)| copy(s, c)).collect();
    hand_out(
        shaders,
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// Device method.
pub(crate) extern "system" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    hand_out(
        copy("compute", &desc.stage).into_iter().collect(),
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) extern "system" fn create_compute_x(
    this: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "system" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    let mut shaders = Vec::new();
    #[cfg(windows)]
    let mut graphics = host::GraphicsState::default();
    let mut at = 0;
    while at + 8 <= desc.size {
        // SAFETY: inside the stream the title passes.
        let kind = unsafe { desc.stream.add(at).cast::<u32>().read_unaligned() };
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject of unknown size; the rest is ignored"
            );
            break;
        };
        if let Some(stage) = stage {
            // SAFETY: a shader subobject has its bytecode at +8, which the
            // stream slice does not promise to be aligned.
            let code = unsafe { desc.stream.add(at + 8).cast::<Bytecode>().read_unaligned() };
            shaders.extend(copy(stage, &code));
        }
        #[cfg(windows)]
        // SAFETY: a whole subobject of this kind lies at `at`.
        unsafe {
            graphics.read(kind, desc.stream.add(at))
        };
        at += size;
    }
    hand_out(
        shaders,
        #[cfg(windows)]
        Some(Box::new(graphics)),
        iid,
        out,
    )
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Pipeline>(this)
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

#[cfg(windows)]
pub(crate) mod host;
#[cfg(windows)]
pub mod known;
#[cfg(windows)]
mod library;
#[cfg(windows)]
mod make;
#[cfg(windows)]
pub(crate) mod samplers;

/// Lets the pipeline library's mapped file go from memory when no pipeline
/// has loaded for a while (`library::trim`); called by the host's sweep.
#[cfg(windows)]
pub(crate) fn trim_library() {
    library::trim();
}

/// Milliseconds since pipeline loading or compilation last completed, or `None`
/// while any pipeline call is in flight or before the first call completes.
#[cfg(windows)]
pub(crate) fn quiet_ms() -> Option<u64> {
    library::quiet_ms()
}

#[cfg(windows)]
fn shader_trim_enabled(raw: Option<&str>) -> bool {
    raw.is_none_or(|v| v.trim() != "0")
}

#[cfg(windows)]
fn shader_dxil_idle_ms(pressured: bool, critical: bool) -> u64 {
    if critical {
        5_000
    } else if pressured {
        10_000
    } else {
        30_000
    }
}

/// Releases compiled DXIL bytecode from `Translated` entries that have not been
/// consumed for `shader_dxil_idle_ms(pressured, critical)` (`VICTORY_SHADER_TRIM=0`
/// disables). Subsequent pipeline compilations reload transparently via [`Shader::dxil`].
#[cfg(windows)]
pub(crate) fn trim_shader_bytecode(pressured: bool, critical: bool) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| shader_trim_enabled(std::env::var("VICTORY_SHADER_TRIM").ok().as_deref())) {
        return;
    }
    const SCAN_INTERVAL_MS: u64 = 5_000;
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Relaxed);
    if now < last + SCAN_INTERVAL_MS || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    let idle_ms = shader_dxil_idle_ms(pressured, critical);
    let candidates: Vec<Arc<Shader>> = {
        let shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = shaders.as_ref() else {
            return;
        };
        map.values()
            .filter(|s| s.translated.get().is_some_and(Option::is_some))
            .cloned()
            .collect()
    };
    let mut freed = Vec::new();
    for shader in candidates {
        let Some(t) = shader.translated.get().and_then(Option::as_ref) else {
            continue;
        };
        if now.saturating_sub(t.dxil_used_ms.load(Relaxed)) < idle_ms {
            continue;
        }
        let mut guard = t.dxil.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(bytes) = guard.take() {
            KEPT[3].fetch_sub(bytes.len() as u64, Relaxed);
            freed.push(bytes);
        }
    }
    if !freed.is_empty() {
        crate::host::drop_aside(freed);
    }
}

/// The pipeline library's part of the report when the host device is
/// removed (`library::removal_note`).
#[cfg(windows)]
pub(crate) fn library_removal_note() -> String {
    library::removal_note()
}

/// Keeps compiled host pipelines, and the list of title pipelines to start
/// early, in `dir` (a folder of the cache) across runs.
#[cfg(windows)]
pub fn use_pipeline_cache(dir: std::path::PathBuf) {
    library::use_pipeline_cache(dir);
}

/// Saves the pipeline cache now if anything was added (at the end of a run).
#[cfg(windows)]
pub fn save_pipeline_cache() {
    library::save(true);
}

#[cfg(test)]
mod tests {
    #[cfg(windows)]
    #[test]
    fn shader_trim_enabled_defaults_on_and_honors_zero_kill_switch() {
        assert!(super::shader_trim_enabled(None));
        assert!(super::shader_trim_enabled(Some("1")));
        assert!(!super::shader_trim_enabled(Some("0")));
        assert!(!super::shader_trim_enabled(Some(" 0 ")));
    }

    #[cfg(windows)]
    #[test]
    fn shader_dxil_idle_ms_tightens_under_pressure() {
        assert_eq!(super::shader_dxil_idle_ms(false, false), 30_000);
        assert_eq!(super::shader_dxil_idle_ms(true, false), 10_000);
        assert_eq!(super::shader_dxil_idle_ms(true, true), 5_000);
    }

    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    fn skip_hashes_accepts_full_hashes_only() {
        assert!(super::parse_skip_hashes(" , ").is_empty());
        assert_eq!(
            super::parse_skip_hashes(" 0123456789ABCDEF, 0123456789abcde, xyz, 0011223344556677,"),
            ["0123456789abcdef", "0011223344556677"]
        );
    }

    use super::*;
    use crate::object::{S_OK, slot};

    fn shaders(p: This) -> Vec<(&'static str, Vec<u8>)> {
        pipeline(p)
            .shaders
            .iter()
            .map(|s| (s.stage, s.container.clone()))
            .collect()
    }

    #[test]
    fn pipelines_keep_their_shaders() {
        let (vs, ps) = ([1u8, 2, 3], [4u8; 5]);
        let none = || Bytecode {
            code: std::ptr::null(),
            size: 0,
        };
        let desc = GraphicsHead {
            root: std::ptr::null(),
            stages: [
                Bytecode {
                    code: vs.as_ptr(),
                    size: vs.len(),
                },
                Bytecode {
                    code: ps.as_ptr(),
                    size: ps.len(),
                },
                none(),
                none(),
                none(),
            ],
        };
        let mut p = std::ptr::null();
        assert_eq!(
            create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        assert_eq!(
            shaders(p),
            [("vertex", vs.to_vec()), ("pixel", ps.to_vec())]
        );
        // A second pipeline with the same pixel shader shares its container.
        let mut q = std::ptr::null();
        create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut q);
        assert!(Arc::ptr_eq(
            &pipeline(p).shaders[1],
            &pipeline(q).shaders[1]
        ));
        assert_eq!(slot::<extern "system" fn(This) -> u32>(p, 0x10)(p), 0);
    }

    /// The stream layout the title builds (title+0x86f090): root
    /// signature, five shader slots (the first a mesh shader), blend, sample
    /// mask, rasterizer, depth-stencil 1, sample description, input layout,
    /// topology, render target and depth formats: 0x2b0 bytes.
    #[test]
    fn streams_yield_their_shaders() {
        let (ms, ps) = ([9u8; 7], [4u8; 5]);
        let mut stream = vec![0u8; 0x2b0];
        let mut put = |at: usize, v: u64| stream[at..at + 8].copy_from_slice(&v.to_le_bytes());
        for (at, kind) in [
            (0x10, 24),
            (0x28, 2),
            (0x40, 3),
            (0x58, 4),
            (0x70, 5),
            (0x88, 8),
            (0x1d8, 9),
            (0x1e0, 10),
            (0x210, 21),
            (0x250, 17),
            (0x260, 12),
            (0x278, 14),
            (0x280, 15),
            (0x2a8, 16),
        ] {
            put(at, kind);
        }
        put(0x18, ms.as_ptr() as u64);
        put(0x20, ms.len() as u64);
        put(0x30, ps.as_ptr() as u64);
        put(0x38, ps.len() as u64);
        // Topology type 3 (triangles), one render target of format 28.
        put(0x278, 14 | 3 << 32);
        put(0x280, 15 | 28 << 32);
        put(0x2a0, 1 << 32);
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut p = std::ptr::null();
        let hr = create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p);
        assert_eq!(hr, S_OK);
        assert_eq!(shaders(p), [("mesh", ms.to_vec()), ("pixel", ps.to_vec())]);
        #[cfg(windows)]
        {
            let g = pipeline(p).host.graphics.as_deref().unwrap();
            assert_eq!(g.topology.0, 3);
            assert_eq!(
                (g.targets.NumRenderTargets, g.targets.RTFormats[0].0),
                (1, 28)
            );
        }
    }

    /// The slice a title's stream (or a pre-build's) is in need not be
    /// 8-aligned: its bytecode is read as it lies.
    #[test]
    fn a_stream_of_any_alignment_is_read() {
        let vs = [1u8, 2, 3];
        let mut backing = [0u64; 5];
        // SAFETY: the 32 bytes inside `backing`, one byte past its aligned start.
        let stream = unsafe { std::slice::from_raw_parts_mut(backing.as_mut_ptr().cast::<u8>().add(1), 24) };
        stream[..4].copy_from_slice(&1u32.to_le_bytes()); // vertex shader
        stream[8..16].copy_from_slice(&(vs.as_ptr() as usize).to_le_bytes());
        stream[16..24].copy_from_slice(&vs.len().to_le_bytes());
        assert_ne!(stream.as_ptr() as usize % 8, 0);
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut p = std::ptr::null();
        let hr = create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p);
        assert_eq!(hr, S_OK);
        assert_eq!(shaders(p), [("vertex", vs.to_vec())]);
    }

    #[cfg(windows)]
    #[test]
    fn dead_rt_identifies_rt_only_shaders_and_preserves_skinning_voxels_and_fallbacks() {
        assert_eq!(dead_rt_of_bytes(b"xx_CS_RaytracingResolve_yy"), Some(DeadRt::Resolve));
        assert_eq!(dead_rt_of_bytes(b"CSGenerateHairVB"), Some(DeadRt::Feeds));
        assert_eq!(dead_rt_of_bytes(b"CS_ScreenProbes_TraceRays"), Some(DeadRt::Feeds));
        assert_eq!(dead_rt_of_bytes(b"CS_ScreenProbes_TraceRays_BVH"), Some(DeadRt::Feeds));
        assert_eq!(dead_rt_of_bytes(b"CS_RaytraceVBuffer"), Some(DeadRt::Feeds));

        // Character skinning, voxel, and fallback variants must stay alive when RT is off.
        assert_eq!(dead_rt_of_bytes(b"CSComputeSkinning_0"), None);
        assert_eq!(dead_rt_of_bytes(b"CS_ScreenProbes_TraceRays_Voxels"), None);
        assert_eq!(dead_rt_of_bytes(b"CS_ScreenProbes_TraceRays_Fallback"), None);
        assert_eq!(dead_rt_of_bytes(b"CS_RaytraceVBuffer_Voxels"), None);
        assert_eq!(dead_rt_of_bytes(b"CS_RaytraceVBuffer_Fallback"), None);
        assert_eq!(dead_rt_of_bytes(b"CS_ScreenProbes_TemporalResolve"), None);

        let ps_bytes = b"CS_RaytracingResolve";
        let ps = copy("pixel", &Bytecode { code: ps_bytes.as_ptr(), size: ps_bytes.len() }).unwrap();
        assert_eq!(dead_rt_of(&[ps]), None);
    }

    #[cfg(windows)]
    #[test]
    fn dead_rt_skip_policy_defaults_off_and_stays_disabled_when_rt_active() {
        // Default off: neither resolve nor feeds skip unless explicitly opted in with `=1`.
        assert!(!dead_rt_skip_policy(DeadRt::Resolve, false, false, false, None, None));
        assert!(!dead_rt_skip_policy(DeadRt::Feeds, false, false, false, None, None));
        assert!(!dead_rt_skip_policy(DeadRt::Resolve, false, false, false, Some("0"), Some("0")));
        assert!(!dead_rt_skip_policy(DeadRt::Feeds, false, false, false, Some("0"), Some("0")));

        // Opt-in flags work independently.
        assert!(dead_rt_skip_policy(DeadRt::Resolve, false, false, false, Some("1"), None));
        assert!(!dead_rt_skip_policy(DeadRt::Feeds, false, false, false, Some("1"), None));
        assert!(!dead_rt_skip_policy(DeadRt::Resolve, false, false, false, None, Some(" 1 ")));
        assert!(dead_rt_skip_policy(DeadRt::Feeds, false, false, false, None, Some(" 1 ")));

        // Any active RT mode keeps all DeadRt passes running even when opted in.
        for (hwrt, builder, rays) in [(true, false, false), (false, true, false), (false, false, true)] {
            assert!(!dead_rt_skip_policy(DeadRt::Resolve, hwrt, builder, rays, Some("1"), Some("1")));
            assert!(!dead_rt_skip_policy(DeadRt::Feeds, hwrt, builder, rays, Some("1"), Some("1")));
        }
    }

    #[cfg(windows)]
    #[test]
    fn create_compute_populates_dead_rt_on_pipeline() {
        for (bytes, expected) in [
            (b"CS_RaytracingResolve_pdb".as_slice(), Some(DeadRt::Resolve)),
            (b"CSGenerateHairVB_pdb".as_slice(), Some(DeadRt::Feeds)),
            (b"CSComputeSkinning_pdb".as_slice(), None),
            (b"CS_ScreenProbes_TraceRays_Voxels".as_slice(), None),
        ] {
            let desc = ComputeHead {
                root: std::ptr::null(),
                stage: Bytecode { code: bytes.as_ptr(), size: bytes.len() },
            };
            let mut p = std::ptr::null();
            assert_eq!(create_compute(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p), S_OK);
            assert_eq!(pipeline(p).dead_rt, expected);
        }
    }
}
