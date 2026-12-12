//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content, by the translator
//! that translated it (the BLAKE3 of its sources and settings, [`build`]),
//! and by the rules by hash that apply to the container's program
//! (`larp_shader::emit::rules_for`), so a changed translator never serves
//! an old translation, one that did not change keeps its translations
//! through a rebuild, and a rule by hash edited, added or removed translates
//! again only the programs it applies to. Entries go through
//! `larp-pipeline`'s content-addressed cache, which writes them
//! atomically; an entry that does not read back is translated again.
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` too, bumping
//! [`SHADER_CACHE_ENCODE_VERSION`] when the binary layout changes.

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use larp_pipeline::{Cache, Converter};
use larp_shader::emit::{DirectConstant, HostShader, StaticSampler, UserData};
use larp_shader::resource::RootIndexedView;
use larp_shader::{HwStage, RootType};

static CACHE: OnceLock<Cache> = OnceLock::new();
static SHADERS_DIR: OnceLock<PathBuf> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    let _ = SHADERS_DIR.set(dir.clone());
    match Cache::open(dir) {
        Ok(cache) => {
            let _ = CACHE.set(cache);
        }
        Err(e) => tracing::warn!(error = %e, "shader cache: cannot be opened, every shader is translated afresh"),
    }
}

/// The folder translated shaders are kept in, if configured.
pub(crate) fn dir() -> Option<&'static PathBuf> {
    SHADERS_DIR.get()
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// Binary encoding format version for [`HostShader`] entries written by
/// [`encode`] and read by [`decode`].
///
/// Bump ONLY when the binary format of `HostShader` changes so editing comments,
/// telemetry, logging, or unrelated code in this file never invalidates cached shaders.
const SHADER_CACHE_ENCODE_VERSION: u32 = 2;

/// Explicit cache epoch for translated shaders.
///
/// Bump ONLY to force-invalidate translated shader caches across releases;
/// Cargo package version bumps must NOT wipe cached shaders when the translator
/// sources and settings have not changed.
const SHADER_CACHE_EPOCH: u32 = 1;

struct BuildInputs<'a> {
    sources: &'a [&'a str],
    encode_version: u32,
    epoch: u32,
    loop_limit: u32,
    view_heap_limit: u32,
    view_title_limit: u32,
    host_uses_wave32: bool,
    w32_barrier_opt: bool,
    host_nvidia: bool,
    host_amd: bool,
    mesh_ls32: u8,
    host_wave64: bool,
    bvh_fences: bool,
    coherent_views: bool,
    heap_first_lane: &'a str,
    quad_live: bool,
    loop_exit: bool,
    join_edges: bool,
    early_depth: bool,
    loop_limit_keep: bool,
    host_uses_native_f16: bool,
    host_rdna_float: u32,
    heap_nonuniform: &'a str,
    switches: &'a [(&'a str, Option<&'a [u8]>)],
    shader_opt: u32,
}

fn build_key(inputs: &BuildInputs<'_>) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    for source in inputs.sources {
        hash.update(&(source.len() as u64).to_le_bytes());
        hash.update(source.as_bytes());
    }
    hash.update(&inputs.encode_version.to_le_bytes());
    hash.update(&inputs.epoch.to_le_bytes());
    hash.update(&inputs.loop_limit.to_le_bytes());
    // So are the view heap's null slot (it differs by host GPU) and the
    // null slot that ends the title's slots there (it follows from the
    // host's own regions, `descriptor/host.rs`): a translation cached
    // with another clamp must not be served.
    hash.update(&inputs.view_heap_limit.to_le_bytes());
    hash.update(&inputs.view_title_limit.to_le_bytes());
    // Host translation configuration: wave width, AMD workarounds, and RDNA float forms
    // (NVIDIA leaves every AMD workaround off).
    hash.update(&[
        u8::from(inputs.host_uses_wave32),
        u8::from(inputs.host_uses_wave32 && inputs.w32_barrier_opt),
        u8::from(inputs.host_nvidia),
        u8::from(inputs.host_amd),
        inputs.mesh_ls32,
        u8::from(inputs.host_wave64),
        u8::from(inputs.bvh_fences),
        u8::from(inputs.coherent_views),
        u8::from(inputs.quad_live),
        u8::from(inputs.loop_exit),
        u8::from(inputs.join_edges),
        u8::from(inputs.early_depth),
        u8::from(inputs.loop_limit_keep),
        u8::from(inputs.host_uses_native_f16),
    ]);
    hash.update(&inputs.host_rdna_float.to_le_bytes());
    hash.update(&(inputs.heap_first_lane.len() as u32).to_le_bytes());
    hash.update(inputs.heap_first_lane.as_bytes());
    hash.update(&(inputs.heap_nonuniform.len() as u32).to_le_bytes());
    hash.update(inputs.heap_nonuniform.as_bytes());
    // So are the switches a translation reads: without them here a
    // run with a translator switch set is served the translations an
    // earlier run of the same executable cached with the switch unset.
    for &(name, value) in inputs.switches {
        hash.update(name.as_bytes());
        hash.update(b"=");
        if let Some(value) = value {
            hash.update(value);
        }
        hash.update(&[0]);
    }
    // And which clean-up passes ran over the translated code.
    hash.update(&inputs.shader_opt.to_le_bytes());
    *hash.finalize().as_bytes()
}

/// What identifies this translator: the BLAKE3 of `sources`
/// (`larp_shader::sources`: the rules by hash are not among them, each
/// program's key takes its own, [`cached`]), `encode_version`, `epoch`, and
/// the active translation settings (loop limit, view heap bounds, host wave
/// width and GPU workarounds, clean-up passes, and `larp_shader::SWITCHES`).
fn build_with(sources: &[&str], encode_version: u32, epoch: u32) -> [u8; 32] {
    let limit = larp_shader::emit::loop_limit();
    if limit != larp_shader::emit::DEFAULT_LOOP_LIMIT {
        tracing::info!(
            limit,
            "LARP_SHADER_LOOP_LIMIT: translated loops stop sooner"
        );
    }
    crate::descriptor::host::probe_view_limit();
    let nonuniform = larp_shader::emit::heap_nonuniform().describe();
    let switch_values: Vec<(&str, Option<std::ffi::OsString>)> = larp_shader::SWITCHES
        .iter()
        .map(|&name| (name, std::env::var_os(name)))
        .collect();
    let switches: Vec<(&str, Option<&[u8]>)> = switch_values
        .iter()
        .map(|(name, value)| (*name, value.as_ref().map(|v| v.as_encoded_bytes())))
        .collect();
    build_key(&BuildInputs {
        sources,
        encode_version,
        epoch,
        loop_limit: limit,
        view_heap_limit: larp_shader::emit::view_heap_limit(),
        view_title_limit: larp_shader::emit::view_title_limit(),
        host_uses_wave32: larp_shader::emit::host_uses_wave32(),
        w32_barrier_opt: larp_shader::emit::w32_barrier_opt(),
        host_nvidia: larp_shader::emit::host_nvidia(),
        host_amd: larp_shader::emit::host_amd(),
        mesh_ls32: larp_shader::emit::mesh_ls32() as u8,
        host_wave64: larp_shader::emit::host_wave64(),
        bvh_fences: larp_shader::emit::bvh_fences_enabled(),
        coherent_views: larp_shader::emit::coherent_views_enabled(),
        heap_first_lane: larp_shader::emit::heap_first_lane().describe(),
        quad_live: larp_shader::emit::quad_live_on(),
        loop_exit: larp_shader::emit::loop_exit(),
        join_edges: larp_shader::emit::join_edges(),
        early_depth: larp_shader::emit::early_depth_on(),
        loop_limit_keep: larp_shader::emit::loop_limit_keep(),
        host_uses_native_f16: larp_shader::emit::host_uses_native_f16(),
        host_rdna_float: larp_shader::emit::host_rdna_float(),
        heap_nonuniform: &nonuniform,
        switches: &switches,
        shader_opt: larp_shader::emit::shader_opt(),
    })
}

fn build() -> &'static [u8; 32] {
    static BUILD: OnceLock<[u8; 32]> = OnceLock::new();
    BUILD.get_or_init(|| {
        build_with(
            larp_shader::sources(),
            SHADER_CACHE_ENCODE_VERSION,
            SHADER_CACHE_EPOCH,
        )
    })
}

/// The translation of a console shader container, from the cache when
/// there is one.
pub(crate) fn host_shader(container: &[u8]) -> Result<HostShader, String> {
    let translate = |c: &[u8]| larp_shader::emit::translate(c).map_err(|e| e.to_string());
    translation(container, "shader.dxil", translate)
}

/// The translation of a console shader container with every table constant
/// view read through the lists (`larp_shader::emit::translate_with_lists`).
pub(crate) fn host_shader_with_lists(container: &[u8]) -> Result<HostShader, String> {
    let translate = |c: &[u8]| larp_shader::emit::translate_with_lists(c).map_err(|e| e.to_string());
    translation(container, "shader-lists.dxil", translate)
}

/// The quad mask variant of a pixel program's translation
/// (`larp_shader::emit::translate_quad_masked`), from the cache when there
/// is one: an entry of its own, beside the program's translation.
pub(crate) fn host_shader_quad_masked(container: &[u8]) -> Result<HostShader, String> {
    let translate = |c: &[u8]| larp_shader::emit::translate_quad_masked(c).map_err(|e| e.to_string());
    translation(container, "shader-quad-mask.dxil", translate)
}

/// The quad mask variant with every table constant view read through the lists
/// (`larp_shader::emit::translate_quad_masked_with_lists`), for quad-masked
/// pipelines whose direct constant root SRVs would exceed 64 root dwords.
pub(crate) fn host_shader_quad_masked_with_lists(container: &[u8]) -> Result<HostShader, String> {
    let translate =
        |c: &[u8]| larp_shader::emit::translate_quad_masked_with_lists(c).map_err(|e| e.to_string());
    translation(container, "shader-quad-lists.dxil", translate)
}

fn translation(
    container: &[u8],
    id: &'static str,
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    match CACHE.get() {
        Some(cache) => cached(
            cache,
            id,
            build(),
            larp_shader::emit::host_uses_wave32(),
            larp_shader::emit::differs_by_diagnostics(container),
            &larp_shader::emit::rules_for(container),
            container,
            translate,
        ),
        None => translate(container),
    }
}

/// The cache entry's converter: the build, host wave mode, diagnostics mark,
/// rules and container in ([`KEYED`] bytes before the container), the encoded
/// translation out. `ran` tells a miss from a hit.
struct Translate<F> {
    /// The converter's name: the translation or its quad mask variant.
    id: &'static str,
    translate: F,
    ran: AtomicBool,
}

impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<F> {
    fn id(&self) -> &'static str {
        self.id
    }
    fn version(&self) -> u32 {
        // Version 1 did not distinguish translations made for 32-lane hosts; 2 had no direct_constants.
        3
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        let shader = (self.translate)(&input[KEYED..]).map_err(anyhow::Error::msg)?;
        let _zone = larp_tracy::zone!("shader cache: encode");
        Ok(encode(&shader))
    }
}

/// The key's bytes before the container: the build, the host wave mode, the
/// diagnostics mark and the rules.
const KEYED: usize = 32 + 1 + 1 + 32;

/// `diagnostics`: whether this build's translation of the container is one a
/// build without the diagnostics feature does not make
/// (`larp_shader::emit::differs_by_diagnostics`). Only those entries are
/// kept apart: every other translation is the same in both builds, which
/// share them. `rules`: the digest of the rules by hash that apply to the
/// container's program (`larp_shader::emit::rules_for`).
fn cached(
    cache: &Cache,
    id: &'static str,
    build: &[u8; 32],
    wave32: bool,
    diagnostics: bool,
    rules: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    let input = [&build[..], &[u8::from(wave32)], &[u8::from(diagnostics)], &rules[..], container].concat();
    debug_assert_eq!(input.len(), KEYED + container.len());
    let converter = Translate {
        id,
        translate,
        ran: AtomicBool::new(false),
    };
    for _ in 0..2 {
        let path = cache
            .get_or_convert(&converter, &input)
            .map_err(|e| format!("{e:#}"))?;
        let read = {
            let _zone = larp_tracy::zone!("shader cache: read");
            std::fs::read(&path).ok().and_then(|b| decode(&b))
        };
        if let Some(shader) = read {
            let (counter, what) = if converter.ran.load(Ordering::Relaxed) {
                (&MISSES, "translated and cached")
            } else {
                crate::cacheprune::touch_if_stale(&path);
                (&HITS, "from the cache")
            };
            counter.fetch_add(1, Ordering::Relaxed);
            tracing::trace!(path = %path.display(), "shader cache: {what}");
            return Ok(shader);
        }
        tracing::debug!(path = %path.display(), "shader cache: entry unreadable, translated again");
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
    word(&mut out, s.half_views.len() as u32);
    for &(slot, dword) in &s.half_views {
        word(&mut out, u32::from(slot));
        word(&mut out, dword);
    }
    word(&mut out, s.half_accesses);
    for n in s.lds_meetings {
        word(&mut out, n);
    }
    word(&mut out, s.constant_reads.len() as u32);
    for &(slot, dword, end, computed) in &s.constant_reads {
        for value in [u32::from(slot), dword, end, computed] {
            word(&mut out, value);
        }
    }
    word(&mut out, s.slot_views.len() as u32);
    for &(slot, entry) in &s.slot_views {
        word(&mut out, u32::from(slot));
        word(&mut out, entry);
    }
    word(&mut out, s.direct_constants.len() as u32);
    for d in &s.direct_constants {
        for value in [u32::from(d.root_slot), u32::from(d.table_param), d.entry, d.end] {
            word(&mut out, value);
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
    let n = r.word()? as usize;
    let mut half_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        half_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    let half_accesses = r.word()?;
    let lds_meetings = [r.word()?, r.word()?];
    let n = r.word()? as usize;
    let mut constant_reads = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        constant_reads.push((u8::try_from(r.word()?).ok()?, r.word()?, r.word()?, r.word()?));
    }
    let n = r.word()? as usize;
    let mut slot_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        slot_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    let n = r.word()? as usize;
    let mut direct_constants = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        direct_constants.push(DirectConstant {
            root_slot: u8::try_from(r.word()?)
                .ok()
                .filter(|&s| larp_shader::emit::is_direct_constant_slot(s))?,
            table_param: u8::try_from(r.word()?).ok()?,
            entry: r.word()?,
            end: r.word().filter(|end| (1..=1 << 16).contains(end))?,
        });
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
        half_views,
        half_accesses,
        lds_meetings,
        constant_reads,
        slot_views,
        direct_constants,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_inputs<'a>(
        sources: &'a [&'a str],
        switches: &'a [(&'a str, Option<&'a [u8]>)],
    ) -> BuildInputs<'a> {
        BuildInputs {
            sources,
            encode_version: SHADER_CACHE_ENCODE_VERSION,
            epoch: SHADER_CACHE_EPOCH,
            loop_limit: larp_shader::emit::DEFAULT_LOOP_LIMIT,
            view_heap_limit: 1_500_000,
            view_title_limit: 1_400_000,
            host_uses_wave32: true,
            w32_barrier_opt: true,
            host_nvidia: false,
            host_amd: false,
            mesh_ls32: 1,
            host_wave64: false,
            bvh_fences: false,
            coherent_views: false,
            heap_first_lane: "0",
            quad_live: true,
            loop_exit: false,
            join_edges: false,
            early_depth: true,
            loop_limit_keep: false,
            host_uses_native_f16: false,
            host_rdna_float: 0,
            heap_nonuniform: "none",
            switches,
            shader_opt: 0x7f,
        }
    }

    #[test]
    fn build_key_is_stable_and_sensitive_to_semantic_inputs() {
        let switches = [("LARP_SHADER_OPT", None), ("LARP_BVH_FENCES", None)];
        let base_inputs = sample_inputs(&["translator_a", "translator_b"], &switches);
        let base = build_key(&base_inputs);
        assert_eq!(base, build_key(&base_inputs));

        // Encoding version and explicit epoch invalidate cache.
        let mut changed_encode = sample_inputs(&["translator_a", "translator_b"], &switches);
        changed_encode.encode_version += 1;
        assert_ne!(base, build_key(&changed_encode));

        let mut changed_epoch = sample_inputs(&["translator_a", "translator_b"], &switches);
        changed_epoch.epoch += 1;
        assert_ne!(base, build_key(&changed_epoch));

        // Genuine translator source changes invalidate cache.
        let changed_sources = sample_inputs(&["translator_a_v2", "translator_b"], &switches);
        assert_ne!(base, build_key(&changed_sources));

        // Wave width flags distinguish NVIDIA Wave32 vs AMD Wave64 so they never collide.
        let mut nvidia_wave32 = sample_inputs(&["translator_a", "translator_b"], &switches);
        nvidia_wave32.host_uses_wave32 = true;
        nvidia_wave32.host_wave64 = false;

        let mut amd_wave64 = sample_inputs(&["translator_a", "translator_b"], &switches);
        amd_wave64.host_uses_wave32 = false;
        amd_wave64.host_wave64 = true;

        let mut amd_forced_wave32 = sample_inputs(&["translator_a", "translator_b"], &switches);
        amd_forced_wave32.host_uses_wave32 = true;
        amd_forced_wave32.host_wave64 = true;

        assert_ne!(build_key(&nvidia_wave32), build_key(&amd_wave64));
        assert_ne!(build_key(&amd_wave64), build_key(&amd_forced_wave32));
        assert_ne!(build_key(&nvidia_wave32), build_key(&amd_forced_wave32));

        // Switch values invalidate cache.
        let switches_opt0 = [("LARP_SHADER_OPT", Some(b"0".as_slice())), ("LARP_BVH_FENCES", None)];
        let changed_switches = sample_inputs(&["translator_a", "translator_b"], &switches_opt0);
        assert_ne!(base, build_key(&changed_switches));

        // Other semantic translation settings invalidate cache.
        let mut changed_limit = sample_inputs(&["translator_a", "translator_b"], &switches);
        changed_limit.loop_limit = 1024;
        assert_ne!(base, build_key(&changed_limit));

        let mut changed_heap = sample_inputs(&["translator_a", "translator_b"], &switches);
        changed_heap.view_heap_limit += 1;
        assert_ne!(base, build_key(&changed_heap));

        let mut changed_rdna = sample_inputs(&["translator_a", "translator_b"], &switches);
        changed_rdna.host_rdna_float = 0xf;
        assert_ne!(base, build_key(&changed_rdna));

        let mut changed_first_lane = sample_inputs(&["translator_a", "translator_b"], &switches);
        changed_first_lane.heap_first_lane = "pixel";
        assert_ne!(base, build_key(&changed_first_lane));

        let mut changed_nonuniform = sample_inputs(&["translator_a", "translator_b"], &switches);
        changed_nonuniform.heap_nonuniform = "compute";
        assert_ne!(base, build_key(&changed_nonuniform));

        let mut changed_coherent = sample_inputs(&["translator_a", "translator_b"], &switches);
        changed_coherent.coherent_views = true;
        assert_ne!(base, build_key(&changed_coherent));

        let mut changed_f16 = sample_inputs(&["translator_a", "translator_b"], &switches);
        changed_f16.host_uses_native_f16 = true;
        assert_ne!(base, build_key(&changed_f16));
    }

    #[test]
    fn build_matches_explicit_inputs_without_pkg_version_or_file_hash() {
        assert_eq!(
            build(),
            &build_with(
                larp_shader::sources(),
                SHADER_CACHE_ENCODE_VERSION,
                SHADER_CACHE_EPOCH,
            )
        );
        assert_ne!(
            build_with(larp_shader::sources(), SHADER_CACHE_ENCODE_VERSION + 1, SHADER_CACHE_EPOCH),
            *build()
        );
        assert_ne!(
            build_with(larp_shader::sources(), SHADER_CACHE_ENCODE_VERSION, SHADER_CACHE_EPOCH + 1),
            *build()
        );
    }

    fn sample_host_shader() -> HostShader {
        HostShader {
            stage: HwStage::Ps,
            dxil: vec![0x44, 0x58, 0x42, 0x43],
            user_data: vec![UserData { index: 0, slot: 2, root: RootType::Table, dword: 4 }],
            samplers: vec![[1, 2, 3, 4]],
            static_samplers: vec![StaticSampler {
                filter: 0x15,
                address: [1, 1, 1],
                mip_lod_bias: -0.5,
                max_anisotropy: 16,
                comparison: 0,
                border: 0,
                min_lod: 0.0,
                max_lod: 13.0,
            }],
            root_cbvs: vec![0, 3],
            root_srvs: vec![1],
            root_uavs: vec![2],
            root_indexed_views: vec![RootIndexedView {
                table_slot: 0,
                constant_slot: 1,
                constant_dword: 2,
                byte_offset: 16,
                shift: 4,
            }],
            half_views: vec![(5, 8)],
            half_accesses: 12,
            lds_meetings: [3, 1],
            constant_reads: vec![(0, 0, 4, 1)],
            slot_views: vec![(7, 9)],
            direct_constants: vec![DirectConstant {
                root_slot: larp_shader::emit::SLOT_DIRECT_BASE,
                table_param: 1,
                entry: 2,
                end: 64,
            }],
        }
    }

    #[test]
    fn encode_decode_round_trips_host_shader() {
        let shader = sample_host_shader();
        let encoded = encode(&shader);
        let decoded = decode(&encoded).expect("encoded HostShader must decode");
        assert_eq!(decoded.stage, shader.stage);
        assert_eq!(decoded.dxil, shader.dxil);
        assert_eq!(decoded.user_data.len(), 1);
        assert_eq!(decoded.user_data[0].root, RootType::Table);
        assert_eq!(decoded.samplers, shader.samplers);
        assert_eq!(decoded.static_samplers.len(), 1);
        assert_eq!(decoded.static_samplers[0].mip_lod_bias, -0.5);
        assert_eq!(decoded.root_cbvs, shader.root_cbvs);
        assert_eq!(decoded.root_srvs, shader.root_srvs);
        assert_eq!(decoded.root_uavs, shader.root_uavs);
        assert_eq!(decoded.root_indexed_views.len(), 1);
        assert_eq!(decoded.half_views, shader.half_views);
        assert_eq!(decoded.half_accesses, shader.half_accesses);
        assert_eq!(decoded.lds_meetings, shader.lds_meetings);
        assert_eq!(decoded.constant_reads, shader.constant_reads);
        assert_eq!(decoded.slot_views, shader.slot_views);
    }

    #[test]
    fn disk_cache_reuses_entries_for_stable_build_key_and_separates_changed_keys() {
        struct TempDir(PathBuf);
        impl Drop for TempDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let dir = TempDir(std::env::temp_dir().join(format!(
            "minivi-shader-cache-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        )));
        let cache = Cache::open(&dir.0).expect("temp cache outside repo");
        let container = b"synthetic-dxbc-container";
        let rules = [0u8; 32];
        let switches = [("LARP_SHADER_OPT", None)];
        let key_v1 = build_key(&sample_inputs(&["translator_v1"], &switches));
        let mut inputs_v2 = sample_inputs(&["translator_v1"], &switches);
        inputs_v2.epoch += 1;
        let key_v2 = build_key(&inputs_v2);

        let calls = std::sync::atomic::AtomicUsize::new(0);
        let translate = |_: &[u8]| -> Result<HostShader, String> {
            calls.fetch_add(1, Ordering::Relaxed);
            Ok(sample_host_shader())
        };

        // First lookup translates and writes entry.
        let s1 = cached(&cache, "shader.dxil", &key_v1, true, false, &rules, container, translate).unwrap();
        assert_eq!(s1.dxil, sample_host_shader().dxil);
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        // Repeated lookup with the same stable build key hits cache without translating.
        let s2 = cached(&cache, "shader.dxil", &key_v1, true, false, &rules, container, |_| {
            panic!("stable build key must hit shader cache on disk")
        })
        .unwrap();
        assert_eq!(s2.dxil, sample_host_shader().dxil);

        // Changed wave mode or changed epoch misses and re-translates safely.
        let _ = cached(&cache, "shader.dxil", &key_v1, false, false, &rules, container, translate).unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        let _ = cached(&cache, "shader.dxil", &key_v2, true, false, &rules, container, translate).unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 3);
    }
}

#[cfg(test)]
#[path = "../../larp-shader/tests/page_boundaries/dispatch.rs"]
mod page_boundary;

#[cfg(test)]
#[test]
#[ignore = "requires D3D12 with shader model 6.6"]
fn page_boundary_shader_cache_replays_dispatch() {
    use larp_shader::emit::{self, host::Host};

    let host = Host::new().expect("D3D12 host");
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("larp-shader-boundary-{}-{unique}", std::process::id()));
    let cache = Cache::open(&dir).expect("create empty shader cache");
    let lookup = |cache: &Cache, container: &[u8], translate: fn(&[u8]) -> Result<HostShader, String>| {
        let build = build();
        cached(
            cache,
            "shader.dxil",
            build,
            emit::host_uses_wave32(),
            emit::differs_by_diagnostics(container),
            &emit::rules_for(container),
            container,
            translate,
        )
        .expect("load shader translation")
    };

    let before = counts();
    page_boundary::resident_boundary_load(&host, |container| {
        lookup(&cache, container, |bytes| emit::translate(bytes).map_err(|e| e.to_string()))
    });
    assert_eq!(counts(), (before.0, before.1 + 1), "cold dispatch must translate");

    let cache = Cache::open(&dir).expect("reopen populated shader cache");
    page_boundary::resident_boundary_load(&host, |container| {
        lookup(&cache, container, |_| panic!("disk cache did not serve the translation"))
    });
    assert_eq!(counts(), (before.0 + 1, before.1 + 1), "warm dispatch must load from disk");
    std::fs::remove_dir_all(dir).expect("remove test shader cache");
}
