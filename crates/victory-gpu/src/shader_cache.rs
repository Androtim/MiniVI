//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content and by the translator
//! (the BLAKE3 of its sources) and its settings, so a changed translator
//! never serves an old translation. Entries go through
//! `victory-pipeline`'s content-addressed cache, which writes them
//! atomically; an entry that does not read back is translated again.
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` too (entries of older builds
//! are ignored anyway).

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use victory_pipeline::{Cache, Converter};
use victory_shader::emit::{HostShader, PixelMask, RayQueries, StaticSampler, UserData};
use victory_shader::resource::RootIndexedView;
use victory_shader::{HwStage, RootType};

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    #[cfg(windows)]
    crate::pipeline::samplers::use_folder(dir.with_file_name("pipelines"));
    match Cache::open(dir) {
        Ok(cache) => {
            let _ = CACHE.set(cache);
        }
        Err(e) => tracing::warn!(error = %e, "no shader cache"),
    }
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

const TRANSLATOR_ENV_KEYS: &[&str] = &[
    "VICTORY_WAVE_WIDE",
    "VICTORY_WAVE_DEEP_SKIPS",
    "VICTORY_WAVE_OWN_BITS",
    "VICTORY_WAVE_LOCAL",
    "VICTORY_EXACT64",
    "VICTORY_F16_NEAREST",
    "VICTORY_FILTER_3D",
    "VICTORY_HELPER_OWN",
    "VICTORY_FIRSTLANE_OWN",
    "VICTORY_FIRST_HALF",
    "VICTORY_STRICT_JOINS",
    "VICTORY_MESH_OUTPUT_STRICT",
    "VICTORY_BVH_FENCES",
    "VICTORY_BVH_BOUNDS",
    "VICTORY_BVH_BUILDER",
    "VICTORY_BVH_MISS",
    "VICTORY_BVH_NO_HIT",
    "VICTORY_SHADOW_RAYS_LIT",
    "VICTORY_MEMORY_NEAR",
    "VICTORY_THREAD_TICKET",
    "VICTORY_LDS_LOOP_ATOMICS",
    "VICTORY_LDS_BOUNDS",
    "VICTORY_LDS_BOUNDS_EXEMPT",
    "VICTORY_HDR_CLAMP",
    "VICTORY_NAN_SCRUB",
    "VICTORY_NAN_SCRUB_INF",
    "VICTORY_NAN_SCRUB_STORE_INF",
    "VICTORY_NAN_EXACT",
    "VICTORY_CODE_TABLE_PRIVATE",
    // Exact rewrites in `victory_shader::emit::cost` and legacy-mul mode.
    "VICTORY_MINMAX_NONZERO",
    "VICTORY_MED3_CLAMP",
    "VICTORY_LEGACY_MUL",
    "VICTORY_OPT_INTERP_LIVE",
    "VICTORY_KILL_CONTINUE",
];

fn append_translator_env(bytes: &mut Vec<u8>, get_env: impl Fn(&str) -> Option<std::ffi::OsString>) {
    for &name in TRANSLATOR_ENV_KEYS {
        bytes.extend_from_slice(name.as_bytes());
        bytes.push(b'=');
        if let Some(value) = get_env(name) {
            bytes.extend_from_slice(value.as_encoded_bytes());
        }
        bytes.push(0);
    }
}

/// What identifies a translation beside its container: the translator
/// (the BLAKE3 of its sources, `build.rs`), the settings it runs with, and
/// what it was told of the host. Not our executable: a rebuild of anything
/// else used to translate every shader again.
/// Normalizes `VICTORY_BVH_BUILDER` when `VICTORY_HW_RT=1` suppresses it so
/// parallel precompile workers share cache keys without `std::env::set_var`.
fn normalize_env_value<'a>(
    name: &str,
    value: Option<&'a std::ffi::OsStr>,
    hw_rt: bool,
) -> Option<&'a std::ffi::OsStr> {
    if hw_rt && name == "VICTORY_BVH_BUILDER" {
        return Some(std::ffi::OsStr::new("0"));
    }
    value
}

fn build() -> [u8; 32] {
    // The view heap's null slot differs by host GPU: a translation cached
    // without the clamp must not be served (`host_settings` below).
    crate::descriptor::host::probe_view_limit();
    static FIXED: OnceLock<Vec<u8>> = OnceLock::new();
    let fixed = FIXED.get_or_init(|| {
        let limit = victory_shader::emit::loop_limit();
        if limit != victory_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::warn!(
                limit,
                "VICTORY_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        let mut bytes = env!("VICTORY_TRANSLATOR").as_bytes().to_vec();
        bytes.extend_from_slice(&limit.to_le_bytes());
        // Which group barriers wait is part of the translation too.
        bytes.push(victory_shader::emit::group_sync());
        #[cfg(windows)]
        let hw_rt = crate::hwrt::requested();
        #[cfg(not(windows))]
        let hw_rt = victory_shader::emit::hw_rt();
        // So are the switches that pick the form of a wave64 program:
        // without them here a run with `VICTORY_WAVE_WIDE=0` was
        // served the translations an earlier run of the same
        // executable had cached with the switch unset.
        append_translator_env(&mut bytes, |name| {
            let raw = std::env::var_os(name);
            normalize_env_value(name, raw.as_deref(), hw_rt).map(std::ffi::OsStr::to_os_string)
        });
        // So is whether pixel programs keep the console's early depth test
        // (`VICTORY_EARLY_DEPTH=1`): only while it is on, so that the
        // translations cached without it are still served without it.
        if victory_shader::emit::early_depth() {
            tracing::info!(
                "VICTORY_EARLY_DEPTH=1: pixel programs whose console code tests depth before them get the host's early depth-stencil test"
            );
            bytes.extend_from_slice(b"VICTORY_EARLY_DEPTH=1");
            bytes.push(0);
        }
        if hw_rt {
            bytes.extend_from_slice(b"VICTORY_HW_RT=1\0");
            #[cfg(windows)]
            let lift = crate::hwrt::lift_enabled();
            #[cfg(not(windows))]
            let lift = victory_shader::emit::hw_rt_lift();
            if !lift {
                bytes.extend_from_slice(b"VICTORY_HW_RT_LIFT=0\0");
            }
        }
        // And which clean-up passes ran over the translated code.
        bytes.extend_from_slice(&victory_shader::emit::shader_opt().to_le_bytes());
        bytes
    });
    let mut hash = blake3::Hasher::new();
    hash.update(fixed);
    for value in victory_shader::emit::host_settings() {
        hash.update(&value.to_le_bytes());
    }
    *hash.finalize().as_bytes()
}

/// What tells one set of translations from another ([`build`]).
pub(crate) fn translation() -> [u8; 32] {
    build()
}

/// The build-time fingerprint of the shader translator (`env!("VICTORY_TRANSLATOR")`).
pub(crate) fn translator_id() -> &'static str {
    env!("VICTORY_TRANSLATOR")
}

/// Puts the translation of `container` into the cache before any title asks
/// for it (`victory shaders`): whether it was there already, or why it does
/// not translate. The host is opened first, as a run does: what the card
/// can do decides the form of some programs.
pub fn precompile(container: &[u8]) -> Result<bool, String> {
    let _ = crate::host::host();
    let misses = MISSES.load(Ordering::Relaxed);
    host_shader(container)?;
    // (Counts other threads' misses too: the caller only adds them up.)
    Ok(MISSES.load(Ordering::Relaxed) == misses)
}

/// The translation of a console shader container, from the cache when
/// there is one.
pub(crate) fn host_shader(container: &[u8]) -> Result<HostShader, String> {
    host_shader_as(container, None)
}

/// The translation of a console pixel shader container for draws under the
/// console's sample mask (`OMSetSampleMaskX`), from the cache when there is
/// one.
///
/// Ported from `ReTerryDavis/ReVIctory` PR `#31` (`4a783e4`, GPL-3.0).
#[cfg(windows)]
pub(crate) fn host_shader_masked(container: &[u8], mask: PixelMask) -> Result<HostShader, String> {
    host_shader_as(container, Some(mask))
}

fn host_shader_as(container: &[u8], mask: Option<PixelMask>) -> Result<HostShader, String> {
    let translate = |c: &[u8]| {
        let run = || victory_shader::emit::translate(c);
        match mask {
            Some(mask) => victory_shader::emit::with_pixel_mask(mask, run),
            None => run(),
        }
        .map_err(|e| e.to_string())
    };
    let shader = match CACHE.get() {
        Some(cache) => cached(cache, &mask_key(build(), mask), container, translate),
        None => translate(container),
    }?;
    // Its static samplers into the list every process makes them from.
    #[cfg(windows)]
    crate::pipeline::samplers::know(&shader.static_samplers);
    Ok(shader)
}

/// The cache's key for a translation in the masked form `mask`
/// ([`host_shader_masked`]): `key` itself for the plain form (every entry made
/// before stays valid), else a distinct key for each row the position is read
/// from, so masked and plain translations never share an entry.
/// (`VICTORY_SAMPLE_MASK` is not in `TRANSLATOR_ENV_KEYS`: it only selects
/// whether draws request the masked twin, without changing any translation.)
///
/// Ported from `ReTerryDavis/ReVIctory` PR `#31` (`4a783e4`, GPL-3.0).
fn mask_key(key: [u8; 32], mask: Option<PixelMask>) -> [u8; 32] {
    let Some(mask) = mask else {
        return key;
    };
    let mut hash = blake3::Hasher::new();
    hash.update(&key);
    hash.update(b"pixel program under the console's sample mask");
    hash.update(&mask.position_row.map_or(u64::MAX, u64::from).to_le_bytes());
    *hash.finalize().as_bytes()
}

/// The cache entry's converter: the build and the container in, the
/// encoded translation out. `ran` tells a miss from a hit.
struct Translate<F> {
    translate: F,
    ran: AtomicBool,
}

/// Disk cache format version passed into [`Converter::version`].
///
/// Bump whenever translator codegen or cache-key semantics change so older
/// cached DXIL blobs (for example from pre-`#370` / `#356` / `#358`,
/// pre-image-store-`VICTORY_NAN_SCRUB`, pre-`#401` loop-header-pinning, or
/// pre-`VICTORY_LDS_BOUNDS_EXEMPT` builds) are never reused even if env
/// defaults match.
pub(crate) const SHADER_CACHE_VERSION: u32 = 5;

impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<F> {
    fn id(&self) -> &'static str {
        "shader.dxil"
    }
    fn version(&self) -> u32 {
        SHADER_CACHE_VERSION
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        let shader = (self.translate)(&input[32..]).map_err(anyhow::Error::msg)?;
        Ok(encode(&shader))
    }
}

fn cached(
    cache: &Cache,
    build: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    let input = [&build[..], container].concat();
    let converter = Translate {
        translate,
        ran: AtomicBool::new(false),
    };
    for _ in 0..2 {
        let path = cache
            .get_or_convert(&converter, &input)
            .map_err(|e| format!("{e:#}"))?;
        if let Some(shader) = std::fs::read(&path).ok().and_then(|b| decode(&b)) {
            let (counter, what) = if converter.ran.load(Ordering::Relaxed) {
                (&MISSES, "translated and cached")
            } else {
                (&HITS, "from the cache")
            };
            counter.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(path = %path.display(), "shader {what}");
            return Ok(shader);
        }
        tracing::debug!(path = %path.display(), "unreadable shader cache entry; translating again");
        let _ = std::fs::remove_file(&path);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    (converter.translate)(container)
}

const MAGIC: &[u8; 4] = b"VSH1";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Little-endian words and length-prefixed lists.
fn encode(s: &HostShader) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    // Last, and only when non-empty: entries written before it existed still read.
    if !s.code_table.is_empty() || s.ray_queries != RayQueries::default() {
        word(&mut out, s.code_table.len() as u32);
        for &v in &s.code_table {
            word(&mut out, v);
        }
        if s.ray_queries != RayQueries::default() {
            let rq = &s.ray_queries;
            word(&mut out, rq.tlas_srvs.len() as u32);
            for &(tlas_slot, table_root, table_dword) in &rq.tlas_srvs {
                word(&mut out, u32::from(tlas_slot));
                word(&mut out, u32::from(table_root));
                word(&mut out, table_dword);
            }
            for &v in &rq.found {
                word(&mut out, u32::from(v));
            }
            for &v in &rq.lifted {
                word(&mut out, u32::from(v));
            }
            match &rq.why {
                Some(why) => {
                    word(&mut out, why.len() as u32);
                    out.extend_from_slice(why.as_bytes());
                }
                None => word(&mut out, 0),
            }
        }
    }
    out
}

fn decode(bytes: &[u8]) -> Option<HostShader> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    let mut code_table = Vec::new();
    if !r.0.is_empty() {
        let n = r.word()? as usize;
        code_table.reserve(n.min(1 << 16));
        for _ in 0..n {
            code_table.push(r.word()?);
        }
    }
    let mut ray_queries = RayQueries::default();
    if !r.0.is_empty() {
        let n = r.word()? as usize;
        ray_queries.tlas_srvs.reserve(n.min(256));
        for _ in 0..n {
            ray_queries.tlas_srvs.push((
                u8::try_from(r.word()?).ok()?,
                u8::try_from(r.word()?).ok()?,
                r.word()?,
            ));
        }
        ray_queries.found = [
            u16::try_from(r.word()?).ok()?,
            u16::try_from(r.word()?).ok()?,
        ];
        ray_queries.lifted = [
            u16::try_from(r.word()?).ok()?,
            u16::try_from(r.word()?).ok()?,
        ];
        let why_len = r.word()? as usize;
        if why_len > 0 {
            let bytes = r.take(why_len)?;
            ray_queries.why = Some(String::from_utf8(bytes.to_vec()).ok()?);
        }
    }
    r.0.is_empty().then_some(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
        code_table,
        ray_queries,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shader() -> HostShader {
        HostShader {
            stage: HwStage::Ps,
            dxil: b"DXBC and the rest".to_vec(),
            user_data: vec![UserData {
                index: 8,
                slot: 1,
                root: RootType::Table,
                dword: 0,
            }],
            samplers: vec![[0x400, 0xc0_0000, 0x18f0_0000, 0]],
            static_samplers: vec![StaticSampler::from_words([
                0x400,
                0xc0_0000,
                0x18f0_0000,
                0,
            ])],
            root_cbvs: vec![2],
            root_srvs: vec![0, 3],
            root_uavs: vec![1],
            root_indexed_views: vec![RootIndexedView {
                table_slot: 1,
                constant_slot: 2,
                constant_dword: 3,
                byte_offset: 32,
                shift: 5,
            }],
            code_table: vec![7, 0xdead_beef],
            ray_queries: Default::default(),
        }
    }

    #[test]
    fn translations_come_back_from_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let container = b"a console container".as_slice();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 1, "the second came from disk");

        // Another build translates again.
        assert_eq!(cached(&cache, &[8; 32], container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        // A damaged entry is a miss, translated and stored again.
        for e in walk(dir.path()) {
            std::fs::write(e, b"VSH1 broken").unwrap();
        }
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);

        // Failures are not stored.
        let fail = |_: &[u8]| Err::<HostShader, _>("unsupported".to_owned());
        assert!(cached(&cache, &build, b"other", fail).is_err());
    }

    fn walk(dir: &std::path::Path) -> Vec<PathBuf> {
        let mut files = Vec::new();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            if e.path().is_dir() {
                files.extend(walk(&e.path()));
            } else {
                files.push(e.path());
            }
        }
        files
    }

    #[test]
    fn entries_round_trip_and_reject_damage() {
        let bytes = encode(&shader());
        assert_eq!(decode(&bytes), Some(shader()));
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode(&[bytes.as_slice(), &[0]].concat()), None);
        assert_eq!(decode(b"VSH0"), None);

        // Older cache entries without a code_table suffix decode with an empty table.
        let mut legacy = shader();
        legacy.code_table.clear();
        let legacy_bytes = encode(&legacy);
        assert_eq!(decode(&legacy_bytes), Some(legacy));

        let mut with_rq = shader();
        with_rq.code_table.clear();
        with_rq.ray_queries = RayQueries {
            tlas_srvs: vec![(230, 1, 4), (231, 2, 0)],
            found: [2, 1],
            lifted: [2, 0],
            why: Some("bvh32: skipped".to_owned()),
        };
        let rq_bytes = encode(&with_rq);
        assert_eq!(decode(&rq_bytes), Some(with_rq));
        assert_eq!(decode(&rq_bytes[..rq_bytes.len() - 1]), None);
    }

    #[test]
    fn hw_rt_normalizes_bvh_builder_env_without_mutation() {
        use std::ffi::OsStr;
        assert_eq!(
            normalize_env_value("VICTORY_BVH_BUILDER", Some(OsStr::new("1")), true),
            Some(OsStr::new("0"))
        );
        assert_eq!(
            normalize_env_value("VICTORY_BVH_BUILDER", None, true),
            Some(OsStr::new("0"))
        );
        assert_eq!(
            normalize_env_value("VICTORY_BVH_BUILDER", Some(OsStr::new("1")), false),
            Some(OsStr::new("1"))
        );
        assert_eq!(
            normalize_env_value("VICTORY_WAVE_WIDE", Some(OsStr::new("1")), true),
            Some(OsStr::new("1"))
        );
    }

    fn translator_env_key_for(target: &str, val: Option<&str>) -> Vec<u8> {
        let mut bytes = Vec::new();
        append_translator_env(&mut bytes, |name| {
            (name == target)
                .then_some(val)
                .flatten()
                .map(std::ffi::OsString::from)
        });
        bytes
    }

    #[test]
    fn legacy_mul_env_changes_shader_cache_key() {
        assert!(TRANSLATOR_ENV_KEYS.contains(&"VICTORY_LEGACY_MUL"));
        let unset = translator_env_key_for("VICTORY_LEGACY_MUL", None);
        let zero = translator_env_key_for("VICTORY_LEGACY_MUL", Some("0"));
        let exact = translator_env_key_for("VICTORY_LEGACY_MUL", Some("exact"));
        assert_ne!(unset, zero);
        assert_ne!(unset, exact);
        assert_ne!(zero, exact);
    }

    #[test]
    fn shader_cache_version_auto_invalidates_prior_entries() {
        const { assert!(SHADER_CACHE_VERSION >= 5) };
        let t = Translate {
            translate: |_: &[u8]| Ok(shader()),
            ran: AtomicBool::new(false),
        };
        assert_eq!(t.version(), SHADER_CACHE_VERSION);
        assert_ne!(t.version(), 1);
        assert_ne!(t.version(), 2);
        assert_ne!(t.version(), 3);
        assert_ne!(t.version(), 4);
    }

    #[test]
    fn lds_bounds_exempt_env_changes_shader_cache_key() {
        assert!(TRANSLATOR_ENV_KEYS.contains(&"VICTORY_LDS_BOUNDS_EXEMPT"));
        let unset = translator_env_key_for("VICTORY_LDS_BOUNDS_EXEMPT", None);
        let zero = translator_env_key_for("VICTORY_LDS_BOUNDS_EXEMPT", Some("0"));
        let all = translator_env_key_for("VICTORY_LDS_BOUNDS_EXEMPT", Some("all"));
        assert_ne!(unset, zero);
        assert_ne!(unset, all);
        assert_ne!(zero, all);
    }

    #[test]
    fn exact64_env_changes_shader_cache_key() {
        assert!(TRANSLATOR_ENV_KEYS.contains(&"VICTORY_EXACT64"));
        let unset = translator_env_key_for("VICTORY_EXACT64", None);
        let one = translator_env_key_for("VICTORY_EXACT64", Some("71883e40620a567a+7168dd781ca7efb9"));
        let partial = translator_env_key_for("VICTORY_EXACT64", Some("71883e40620a567a"));
        assert_ne!(unset, one);
        assert_ne!(unset, partial);
        assert_ne!(one, partial);
    }

    #[test]
    fn opt_interp_live_env_changes_shader_cache_key() {
        assert!(TRANSLATOR_ENV_KEYS.contains(&"VICTORY_OPT_INTERP_LIVE"));
        let unset = translator_env_key_for("VICTORY_OPT_INTERP_LIVE", None);
        let off = translator_env_key_for("VICTORY_OPT_INTERP_LIVE", Some("0"));
        assert_ne!(unset, off);
    }

    #[test]
    fn kill_continue_env_changes_shader_cache_key() {
        assert!(TRANSLATOR_ENV_KEYS.contains(&"VICTORY_KILL_CONTINUE"));
        let unset = translator_env_key_for("VICTORY_KILL_CONTINUE", None);
        let off = translator_env_key_for("VICTORY_KILL_CONTINUE", Some("0"));
        assert_ne!(unset, off);
    }

    #[test]
    fn nan_scrub_env_keys_change_shader_cache_key_and_bump_version() {
        const { assert!(SHADER_CACHE_VERSION >= 3) };
        for key in [
            "VICTORY_NAN_SCRUB",
            "VICTORY_NAN_SCRUB_INF",
            "VICTORY_NAN_SCRUB_STORE_INF",
            "VICTORY_NAN_EXACT",
        ] {
            assert!(TRANSLATOR_ENV_KEYS.contains(&key), "missing {key}");
        }
        assert_ne!(
            translator_env_key_for("VICTORY_NAN_SCRUB", None),
            translator_env_key_for("VICTORY_NAN_SCRUB", Some("1"))
        );
        assert_ne!(
            translator_env_key_for("VICTORY_NAN_SCRUB", Some("1")),
            translator_env_key_for("VICTORY_NAN_SCRUB", Some("2"))
        );
    }

    /// The masked form of a pixel program (`host_shader_masked`) has keys of
    /// its own, one for each row its position is read from, under every build
    /// and form; the plain one keeps its key.
    #[test]
    fn the_masked_form_never_shares_a_key_with_the_plain_one() {
        let rows = [None, Some(0), Some(1), Some(2)];
        let mut seen = Vec::new();
        for build in [[7u8; 32], [8u8; 32]] {
            for settings in [0u8, 1u8] {
                let mut plain = build;
                plain[0] = settings;
                assert_eq!(mask_key(plain, None), plain);
                seen.push(plain);
                for position_row in rows {
                    seen.push(mask_key(plain, Some(PixelMask { position_row })));
                }
            }
        }
        for (i, k) in seen.iter().enumerate() {
            assert!(seen[..i].iter().all(|other| other != k), "key {i} is another's");
        }
    }
}
