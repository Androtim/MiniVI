//! A stand-in for the indirect light the title traces rays for.
//!
//! With the ray-tracing structure builder off (`crate::pipeline::builder_runs`)
//! the title's rays find nothing. Its program that resolves the diffuse light
//! of its screen probes (`CS_ScreenProbes_TemporalResolve_*`) then leaves the
//! sky's light outdoors, nothing indoors (walls are black where no lamp or
//! sun reaches) and, in blocks of the picture's tiles, what the probes'
//! memory held. Right after that program the light is raised to an estimate
//! and bounded by a multiple of it.
//!
//! That a stand-in can be put there, and in which of the program's images,
//! is beloooo's find (VIctory-Belobug-AMD, 06031237, 4f45ab88, cd9f78ce,
//! GPL-3.0-or-later), which puts a constant there, shaded in creases from the
//! scene's depth. The estimate here is worked out from the frame instead, so
//! it follows the hour, the room and its lamps by itself: the light the
//! visible surfaces send out (the title keeps it for its own screen traces:
//! `CS_CacheScreenSpaceRadiance`, the frame before) is averaged in 64x36
//! cells, and every point gets the mean of the cells weighted by the share of
//! its surroundings they cover, as a directional value (first-order harmonics
//! at 160x90 points, taken between them by depth).
//!
//! What it assumes: what is not on screen sends out what is (with a slow
//! mean of the last seconds, so that turning into a dark corner is not black
//! at once). No occlusion but the creases'.
//!
//! `VICTORY_AMBIENT`:
//! - unset or `0`/`off`: the title's own output.
//! - a number: that share of the estimate (1: all of it).
//! - `constant:<level>`: the constant, as beloooo's fork has it.
//!
//! `VICTORY_AMBIENT_SHADE=<strength>,<radius in metres>` sets the creases.
//! `VICTORY_AMBIENT_ONCE=1`: one bounce of the title's own light, without the
//! stand-in's light coming back to it ([`once`]).
//!
//! The air of a room is lit by the same probes: without rays they hold the
//! sky's light indoors too, a brown veil at sunset. `VICTORY_AMBIENT_AIR`
//! bounds what the air scatters by a multiple of the light around.
//!
//! Transparent surfaces and particles take their light from a 32x16x64 volume
//! (`CS_SpatialFilterAlpha`): without rays it holds sky radiance everywhere,
//! turning indoor dust, smoke, and glass into white specks and pale haze.
//! `VICTORY_AMBIENT_ALPHA` bounds that volume as the air's (ported from
//! `lobomfz/VIctory-xmem` PR #186 and `ReTerryDavis/ReVIctory` commit
//! `40b5f9c`, GPL-3.0).
//!
//! Reflections are traced too, at half the picture's size: rays the
//! title's screen-space march resolves (`CS_ResolveScreenSpace`) take the
//! light seen on screen; the others go to the structures, find nothing, and
//! `CS_RayMiss` gives each the sky's light from the sky's cube maps (in a
//! cutscene frame, capture haze2: 10 to 30 against 0.01 to 0.1 for the room
//! the eyes and floors are in, and blue). `VICTORY_AMBIENT_SPECULAR` puts in,
//! right after that program, the same estimate taken along the reflected
//! direction ([`Role::Miss`]); the screen-space resolve that comes next
//! still writes what it found over it.

use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

use crate::host::{HostList, host};

/// Programs of the title the stand-in follows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Role {
    /// Resolves the diffuse light.
    Resolve,
    /// Keeps the light visible surfaces send out.
    Radiance,
    /// Adds the lamps' light to what the air scatters (the last program
    /// that writes that volume before it is summed up along the view).
    Air,
    /// Filters the light transparent surfaces and particles get from their
    /// 32x16x64 volume (`CS_SpatialFilterAlpha`, `VICTORY_AMBIENT_ALPHA`).
    /// Ported from `lobomfz/VIctory-xmem` PR #186 (GPL-3.0).
    Alpha,
    /// Gives the reflection rays that found nothing the sky's light
    /// (`CS_RayMiss`, not `CS_RayMiss_Volumetrics` nor the screen probes').
    Miss,
}

/// The program's part in this, by its name in the container.
///
/// One pass over the container, looking only where `CS_` starts instead of
/// scanning every byte once per candidate name. The first name in precedence
/// order (`Resolve > Radiance > Air > Alpha > Miss`) found anywhere in the
/// container wins, as before.
pub(crate) fn role(container: &[u8]) -> Option<Role> {
    let mut found = [false; 5];
    for rest in tails(container, b"CS_") {
        found[0] |= rest.starts_with(b"CS_ScreenProbes_TemporalResolve");
        if found[0] {
            break;
        }
        found[1] |= rest.starts_with(b"CS_CacheScreenSpaceRadiance");
        found[2] |= rest.starts_with(b"CS_AccumulateLocalLightInscatteringVolume");
        found[3] |= rest.starts_with(b"CS_SpatialFilterAlpha");
        found[4] |= is_miss(rest);
    }
    let roles = [Role::Resolve, Role::Radiance, Role::Air, Role::Alpha, Role::Miss];
    found.iter().zip(roles).find_map(|(&found, role)| found.then_some(role))
}

/// Whether `rest` starts with `CS_RayMiss_` and the eight hex digits of a
/// variant's hash.
fn is_miss(rest: &[u8]) -> bool {
    const NAME: &[u8] = b"CS_RayMiss_";
    rest.len() >= NAME.len() + 9
        && rest.starts_with(NAME)
        && rest[NAME.len()..NAME.len() + 8].iter().all(u8::is_ascii_hexdigit)
        && rest[NAME.len() + 8] == b'_'
}

/// Each tail of `container` that starts with `prefix` (not empty), in order.
fn tails<'a>(container: &'a [u8], prefix: &'static [u8]) -> impl Iterator<Item = &'a [u8]> {
    let first = prefix[0];
    let mut at = 0;
    std::iter::from_fn(move || {
        while let Some(i) = container.get(at..)?.iter().position(|&b| b == first) {
            let rest = &container[at + i..];
            at += i + 1;
            if rest.starts_with(prefix) {
                return Some(rest);
            }
        }
        None
    })
}

/// Where the resolve writes the diffuse light (R9G9B9E5 as 32-bit integers)
/// and reads the scene's depth, and where the other writes the light of
/// visible surfaces: root parameter and place in its table, in dwords.
pub(crate) const LIGHT: (u8, u32) = (1, 176);
pub(crate) const DEPTH: (u8, u32) = (0, 464);
pub(crate) const RADIANCE: (u8, u32) = (1, 16);
/// Where the light the air scatters is.
pub(crate) const AIR: (u8, u32) = (1, 32);
/// Where `CS_SpatialFilterAlpha` writes the light of transparent surfaces and
/// particles (32x16x64 volume of R11G11B10_FLOAT).
pub(crate) const ALPHA: (u8, u32) = (1, 24);
/// Where the miss program writes the reflected light (R11G11B10, half the
/// picture's size) and where it reads the depth it is given (a 32-bit depth
/// of the picture's size).
pub(crate) const MISS_LIGHT: (u8, u32) = (1, 104);
pub(crate) const MISS_DEPTH: (u8, u32) = (0, 1000);
/// The miss program's first root constant: which surfaces its rays are of.
pub(crate) const MISS_OPAQUE: u32 = 0;
pub(crate) const MISS_ALPHA: u32 = 1;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Set {
    Off,
    Estimate(f32),
    Constant(f32),
}

fn parse(set: &str) -> Set {
    let set = set.trim();
    let number = |t: &str| t.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0);
    match set.strip_prefix("constant:") {
        Some(level) => number(level).map_or(Set::Off, Set::Constant),
        None => number(set).map_or(Set::Off, Set::Estimate),
    }
}

fn set() -> Set {
    static SET: OnceLock<Set> = OnceLock::new();
    *SET.get_or_init(|| parse(&std::env::var("VICTORY_AMBIENT").unwrap_or_default()))
}

/// With software ray tracing (`VICTORY_AMBIENT_RT=<least>[,<most>[,<level>]]`;
/// unset or `0`: disabled when `builder_runs()` is active so clean SW/HW RT is
/// untouched): bounds the diffuse light resolved by the title's tracer between
/// `least` and `most` times the screen-space irradiance estimate. When SW-RT
/// pages are exhausted or miss indoors, `least` prevents unlit blocks from
/// collapsing to black stipple (`Aleksesipenko/VIctory-RTX` / `lobomfz/VIctory-xmem`,
/// GPL-3.0).
#[derive(Clone, Copy, PartialEq, Debug)]
struct Band {
    least: f32,
    most: f32,
    level: f32,
}

fn parse_band(set: &str) -> Option<Band> {
    if set.trim() == "0" {
        return None;
    }
    let mut parts = set
        .split(',')
        .map(|p| p.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v >= 0.0));
    let least = parts.next().flatten()?;
    let most = parts.next().flatten().unwrap_or(4.0).max(least).max(1e-3);
    let level = parts.next().flatten().filter(|v| *v > 0.0).unwrap_or(0.8);
    Some(Band { least, most, level })
}

fn rt_band_from(asked: Option<&str>) -> Option<Band> {
    parse_band(asked?)
}

fn rt_band() -> Option<Band> {
    static SET: OnceLock<Option<Band>> = OnceLock::new();
    *SET.get_or_init(|| {
        let asked = std::env::var("VICTORY_AMBIENT_RT").ok();
        let band = rt_band_from(asked.as_deref())?;
        tracing::info!(
            least = band.least,
            most = band.most,
            level = band.level,
            "the stand-in keeps the traced indirect light in a band (VICTORY_AMBIENT_RT)"
        );
        Some(band)
    })
}

/// Whether the title's own ray tracing is active (software BVH builder or
/// DXR 1.1 hardware ray tracing).
pub(crate) fn title_rt_active() -> bool {
    crate::pipeline::builder_runs() || crate::hwrt::active()
}

fn standin_enabled(
    set: Set,
    specular_on: bool,
    rt_band: Option<Band>,
    builder_runs: bool,
    hwrt_active: bool,
) -> bool {
    !hwrt_active
        && if builder_runs {
            rt_band.is_some()
        } else {
            set != Set::Off || specular_on
        }
}

/// Whether a stand-in is on (for the diffuse light, for reflections, or
/// bounded SW-RT resolve via `VICTORY_AMBIENT_RT`).
pub(crate) fn on() -> bool {
    standin_enabled(
        set(),
        specular().is_some(),
        rt_band(),
        crate::pipeline::builder_runs(),
        crate::hwrt::active(),
    )
}

fn bounds_for(rt_band: Option<Band>, builder_runs: bool, most: f32) -> (f32, f32) {
    match rt_band {
        Some(b) if builder_runs => (b.least, b.most),
        _ => (1.0, most),
    }
}

/// `VICTORY_AMBIENT_SPECULAR=<share>[,<sky>]`: reflections whose rays found
/// nothing take `share` of the estimate along the reflected direction
/// instead of the sky's light; `sky` (0 to 1, 0 if not given) of them stays
/// the title's sky, made no brighter than the estimate. Unset or 0: the
/// title's sky.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Specular {
    share: f32,
    sky: f32,
}

fn parse_specular(set: &str) -> Option<Specular> {
    let mut parts = set.split(',').map(|t| t.trim().parse::<f32>().ok().filter(|v| v.is_finite()));
    let share = parts.next().flatten().filter(|v| *v > 0.0)?;
    let sky = parts.next().flatten().map_or(0.0, |v| v.clamp(0.0, 1.0));
    Some(Specular { share, sky })
}

fn specular() -> Option<Specular> {
    static SET: OnceLock<Option<Specular>> = OnceLock::new();
    *SET.get_or_init(|| parse_specular(&std::env::var("VICTORY_AMBIENT_SPECULAR").unwrap_or_default()))
}

pub(crate) fn specular_on() -> bool {
    specular().is_some()
}

/// `VICTORY_AMBIENT_ONCE=1`: the estimate is one bounce of the light the
/// title's own lighting put there, not of the stand-in's too.
///
/// The light the visible surfaces send out (the estimate's source) is that of
/// the frame before, which the stand-in had raised: its own light comes back
/// to it, reflected. With a share `level` of what surfaces send out, and
/// surfaces sending out a share `a` of the light they get (`e` their own),
/// the light settles at `level * e / (1 - level * a)` instead of
/// `level * (a * l + e)`: at 0.8 and walls that send out 0.6, 1.9 times
/// one bounce, more near pale surfaces and lamps (the overexposed rooms).
/// With this switch the raise notes, at the 25 places of each cell that the
/// next keep reads, which share of the light there is the title's own; the
/// keep counts each place's light by that share. Light that is the
/// surface's own (lamps) is counted down as well where the stand-in raised
/// it: shortcut, no albedo to tell the two apart.
fn once() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_AMBIENT_ONCE").is_some_and(|v| v == "1"))
}

/// The most the air scatters, as a multiple of the light around
/// (`VICTORY_AMBIENT_AIR=<multiple>`; unset or 0: what the title has).
/// `VICTORY_AMBIENT_FLOOR=<level>` (with `VICTORY_AMBIENT` a number): the
/// estimate of the diffuse light is at least that constant, shaded in
/// creases as the constant stand-in is. The estimate follows the light the
/// visible surfaces send out, which is direct light only: a room lit mostly
/// by light that bounced (the prologue's cell, lit from one window) gets
/// almost none and its people stay silhouettes. Unset or 0: no floor.
fn parse_floor(raw: &str) -> f32 {
    raw.trim()
        .parse::<f32>()
        .ok()
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(0.0)
}

fn floor() -> f32 {
    static FLOOR: OnceLock<f32> = OnceLock::new();
    *FLOOR.get_or_init(|| {
        std::env::var("VICTORY_AMBIENT_FLOOR")
            .ok()
            .map_or(0.0, |v| parse_floor(&v))
    })
}

fn air() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        let set = std::env::var("VICTORY_AMBIENT_AIR").unwrap_or_default();
        set.trim().parse().ok().filter(|v: &f32| v.is_finite() && *v > 0.0).unwrap_or(0.0)
    })
}

/// Upper-bound multiple for transparent surfaces and particles in their
/// 32x16x64 volume (`VICTORY_AMBIENT_ALPHA=<multiple>`; unset or `on`: `1`,
/// `0` or `off`: disabled; [`Role::Alpha`]).
///
/// Ported from `lobomfz/VIctory-xmem` PR #186 (GPL-3.0).
fn alpha() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        let set = std::env::var("VICTORY_AMBIENT_ALPHA").unwrap_or_else(|_| "1".into());
        alpha_from(&set)
    })
}

/// [`alpha`] from its setting: a finite multiple over `0` (or `on` -> `1`), else `0` (off).
fn alpha_from(set: &str) -> f32 {
    let trimmed = set.trim();
    if trimmed.eq_ignore_ascii_case("on") {
        return 1.0;
    }
    trimmed
        .parse()
        .ok()
        .filter(|v: &f32| v.is_finite() && *v > 0.0)
        .unwrap_or(0.0)
}

fn alpha_enabled(set: Set, alpha: f32, builder_runs: bool, hwrt_active: bool) -> bool {
    matches!(set, Set::Estimate(_)) && alpha > 0.0 && !builder_runs && !hwrt_active
}

/// Whether the alpha volume bound (`VICTORY_AMBIENT_ALPHA`) is enabled.
pub(crate) fn alpha_on() -> bool {
    alpha_enabled(set(), alpha(), crate::pipeline::builder_runs(), crate::hwrt::active())
}

/// How many times the estimate the title's own ambient result may keep
/// (`VICTORY_AMBIENT_MOST=<multiple>`, `4.0` when unset).
fn parse_most(raw: &str) -> f32 {
    raw.trim()
        .parse()
        .ok()
        .filter(|v: &f32| v.is_finite() && *v > 0.0)
        .unwrap_or(4.0)
}

fn most() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| parse_most(&std::env::var("VICTORY_AMBIENT_MOST").unwrap_or_default()))
}

/// Garbage probe filter level (`VICTORY_AMBIENT_FILTER=<level>`, `2.0` when unset):
/// `0` disables filtering, `1` filters magenta and neon green garbage probes,
/// `2` also filters bluer violet probes.
fn parse_filter(raw: &str) -> f32 {
    raw.trim()
        .parse()
        .ok()
        .filter(|v: &f32| v.is_finite() && *v >= 0.0)
        .unwrap_or(2.0)
}

fn filter() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| parse_filter(&std::env::var("VICTORY_AMBIENT_FILTER").unwrap_or_default()))
}

/// How the slow mean of the light around follows the frames
/// (`VICTORY_AMBIENT_SETTLE=<time constant in ms>[,<jump factor>[,<fresh
/// seconds>]]`; unset: 250,3; 0: 0.04 of the way a frame, as before, which is
/// 25 frames: 0.8 s at 30 fps, 2-4 s at 7-13 fps). Set, it settles by wall
/// time regardless of frame rate, and a brightness jump past `jump` snaps at
/// once. Adapted from VIctory-7900XTX (`b4ba4bb` / `9576c45`, GPL-3.0).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Settle {
    ms: f32,
    jump: f32,
    fresh: f32,
}

fn parse_settle(set: &str) -> Option<Settle> {
    let mut parts = set.split(',').map(|p| p.trim().parse::<f32>().ok());
    let ms = parts.next().flatten().filter(|v| v.is_finite() && *v > 0.0)?;
    let jump = parts.next().flatten().filter(|v| v.is_finite() && *v >= 0.0).unwrap_or(3.0);
    let fresh = parts.next().flatten().filter(|v| v.is_finite() && *v >= 0.0).unwrap_or(0.0);
    Some(Settle { ms, jump, fresh })
}

fn settle() -> Option<Settle> {
    static SET: OnceLock<Option<Settle>> = OnceLock::new();
    *SET.get_or_init(|| {
        let raw = std::env::var("VICTORY_AMBIENT_SETTLE").unwrap_or_else(|_| "250,3".to_owned());
        let parsed = parse_settle(&raw)?;
        tracing::info!(
            ms = parsed.ms,
            jump = parsed.jump,
            fresh = parsed.fresh,
            "the stand-in's mean of the light around settles by the clock (VICTORY_AMBIENT_SETTLE)"
        );
        Some(parsed)
    })
}

fn follow_for(dt_ms: f32, settle: Option<Settle>) -> f32 {
    match settle {
        Some(s) => 1.0 - (-dt_ms / s.ms).exp(),
        None => 0.04,
    }
}

/// The share of the way the slow mean goes at this frame's keeping
/// ([`Role::Radiance`]; the other passes do not read it).
fn follow(role: Role) -> f32 {
    match settle() {
        Some(s) => follow_for(frame_ms(role), Some(s)),
        None => 0.04,
    }
}

/// Milliseconds since the last keeping ([`Role::Radiance`], once a frame);
/// the first, and after a pause of over a second, as a frame of 30. Other
/// roles: the last answer.
fn frame_ms(role: Role) -> f32 {
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    static LAST: AtomicU64 = AtomicU64::new(u64::MAX);
    static ASKED: AtomicU64 = AtomicU64::new(u64::MAX);
    static DT: AtomicU32 = AtomicU32::new(0x4204_0000); // 33.0
    if role != Role::Radiance {
        return f32::from_bits(DT.load(Relaxed));
    }
    let now = EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64;
    if ASKED.swap(now, Relaxed) == now {
        return f32::from_bits(DT.load(Relaxed));
    }
    let last = LAST.swap(now, Relaxed);
    let dt = if last == u64::MAX {
        33.0
    } else {
        match now.saturating_sub(last) {
            0 => 1.0,
            dt if dt > 1000 => 33.0,
            dt => dt as f32,
        }
    };
    DT.store(dt.to_bits(), Relaxed);
    dt
}

/// Strength and radius of the creases' shade.
fn shade() -> [f32; 2] {
    static SET: OnceLock<[f32; 2]> = OnceLock::new();
    *SET.get_or_init(|| {
        let mut shade = [1.0, 0.6];
        let set = std::env::var("VICTORY_AMBIENT_SHADE").unwrap_or_default();
        for (to, v) in shade.iter_mut().zip(set.split(',')) {
            if let Ok(v) = v.trim().parse() {
                *to = v;
            }
        }
        shade
    })
}

const SOURCE: &str = r#"
// The depth range is volatile: keep and mean do not read depth and pass the
// image UAV handle in that table slot instead.
#define RS "RootConstants(num32BitConstants=18, b0), DescriptorTable(SRV(t0, flags=DESCRIPTORS_VOLATILE)), DescriptorTable(UAV(u0)), UAV(u1), UAV(u2)"
#define CX 64
#define CY 36
#define CELLS (CX * CY)
#define PX 160
#define PY 90
cbuffer Set : register(b0) {
    float level; float constant; float strength; float radius;
    float near; float tan_y; uint width; uint height;
    float follow; float most; float air; float once;
    float jump; float fresh; float dt; float fill;
    float filter; float least;
};
#ifndef BOUND
Texture2D<float> depth : register(t0);
#endif
// Cells: the light they send out (then, at CELLS, the slow mean), from
// CELLS + 1 on where they are, from SHARES on the share of the title's own
// light at each of the 25 places of a cell the keep reads (x; y: written).
#define SHARES (2 * CELLS + 1)
RWStructuredBuffer<float4> cells : register(u1);
// Three a point: red, green and blue, each a mean and a direction.
RWStructuredBuffer<float4> points : register(u2);
static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);
// cos/sin(2.399963) for golden-angle spiral stepping without per-tap trig.
static const float CA = -0.7373688780783201;
static const float SA = 0.6754902942615237;

#ifndef BOUND
// The point seen at a texel, in metres from the eye (x right, y up, z away).
float3 seen_fast(int2 p, int2 max_p, float2 inv_size, float tan_x) {
    float d = depth.Load(int3(clamp(p, int2(0, 0), max_p), 0));
    float z = min(near / max(d, 1e-7), 1000.0);
    float2 ndc = (float2(p) + 0.5) * inv_size * 2.0 - 1.0;
    return float3(ndc.x * tan_x * z, -ndc.y * tan_y * z, z);
}

float seen_z(int2 p, int2 max_p) {
    float d = depth.Load(int3(clamp(p, int2(0, 0), max_p), 0));
    return min(near / max(d, 1e-7), 1000.0);
}
#endif

#ifdef KEEP
RWTexture2D<float3> radiance : register(u0);
[RootSignature(RS)]
[numthreads(8, 4, 1)]
void keep(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    radiance.GetDimensions(w, h);
    float3 sum = 0;
    for (uint y = 0; y < 5; y++) for (uint x = 0; x < 5; x++) {
        uint2 p = uint2((float2(at.xy) + (float2(x, y) + 0.5) / 5.0) * float2(w, h) / float2(CX, CY));
        float3 c = max(radiance[p], 0.0);
        c = any(isnan(c)) || any(isinf(c)) ? 0.0 : c;
        // Lamps and glints count, but not for everything.
        c /= max(1.0, dot(c, LUMA) / 20.0);
        // Not the stand-in's own light, reflected (`once`).
        float4 share = cells[SHARES + (at.y * CX + at.x) * 25 + y * 5 + x];
        sum += once > 0.0 && share.y > 0.0 ? c * saturate(share.x) : c;
    }
    cells[at.y * CX + at.x] = float4(sum / 25.0, 1.0);
}
groupshared float3 mean_sum[64];
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void mean(uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    float3 s = 0.0;
    for (uint i = tid; i < CELLS; i += 64) {
        s += cells[i].rgb;
    }
    mean_sum[tid] = s;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 32; stride > 0; stride >>= 1) {
        if (tid < stride) mean_sum[tid] += mean_sum[tid + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0) {
        float4 was = cells[CELLS];
        float3 now = mean_sum[0] / CELLS;
        // (`jump` > 0: a change of more than that factor either way is
        // followed at once, as a new room is.)
        float a = max(dot(now, LUMA), 1e-5), b = max(dot(was.rgb, LUMA), 1e-5);
        bool jumped = jump > 0.0 && max(a / b, b / a) > jump;
        // Its fourth part: seconds since the light around last jumped (from
        // 0.001; 0: nothing kept yet).
        float age = was.a > 0.0 && !jumped ? was.a + dt : 0.001;
        cells[CELLS] = float4(was.a > 0.0 ? lerp(was.rgb, now, jumped ? 1.0 : follow) : now, age);
    }
}
#endif

#ifdef PLACE
[RootSignature(RS)]
[numthreads(8, 4, 1)]
void place(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    int2 max_p = int2(width - 1, height - 1);
    float2 inv_size = 1.0 / size;
    float tan_x = tan_y * size.x * inv_size.y;
    float3 p = seen_fast(int2((float2(at.xy) + 0.5) * size / float2(CX, CY)), max_p, inv_size, tan_x);
    cells[CELLS + 1 + at.y * CX + at.x] = float4(p, p.z * p.z);
}
#endif

#ifdef GATHER
groupshared float4 tile_pos[64];
groupshared float3 tile_lit[64];
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void gather(uint3 at : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.y * 8 + gtid.x;
    bool active = at.x < PX && at.y < PY;
    uint2 safe_at = min(at.xy, uint2(PX - 1, PY - 1));
    float2 size = float2(width, height);
    int2 max_p = int2(width - 1, height - 1);
    float2 inv_size = 1.0 / size;
    float tan_x = tan_y * size.x * inv_size.y;
    float3 p = seen_fast(int2((float2(safe_at) + 0.5) * size / float2(PX, PY)), max_p, inv_size, tan_x);
    float r2 = 0.25 + 0.0025 * p.z * p.z;
    float r2q = 0.25 * r2;
    float whole = 0;
    float3 toward = 0, light = 0, red = 0, green = 0, blue = 0;
    for (uint base = 0; base < CELLS; base += 64) {
        tile_pos[tid] = cells[CELLS + 1 + base + tid];
        tile_lit[tid] = cells[base + tid].rgb;
        GroupMemoryBarrierWithGroupSync();
        [unroll(8)] for (uint j = 0; j < 64; j++) {
            float4 c = tile_pos[j];
            float3 L = tile_lit[j];
            float3 d = c.xyz - p;
            float dd = dot(d, d);
            float w = c.w / (dd + r2);
            float3 dir = d * rsqrt(dd + r2q);
            whole += w;
            toward += w * dir;
            light += w * L;
            red += w * L.r * dir;
            green += w * L.g * dir;
            blue += w * L.b * dir;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (active) {
        whole = max(whole, 1e-6);
        light /= whole;
        toward /= whole;
        uint at0 = (safe_at.y * PX + safe_at.x) * 3;
        points[at0] = float4(red / whole - light.r * toward, light.r);
        points[at0 + 1] = float4(green / whole - light.g * toward, light.g);
        points[at0 + 2] = float4(blue / whole - light.b * toward, light.b);
    }
}
#endif

#ifdef AIR
RWTexture3D<float3> scattered : register(u0);
// No more than a multiple of the light around: of the room as the last
// seconds showed it, and of the surface seen in this direction (towards a
// window the air outside may be as bright as the sky is). In dark interiors
// or menus, near-field air must not exceed local surface luminance.
[RootSignature(RS)]
[numthreads(8, 8, 2)]
void clear_air(uint3 at : SV_DispatchThreadID) {
    uint w, h, d;
    scattered.GetDimensions(w, h, d);
    if (at.x >= w || at.y >= h || at.z >= d) return;
    uint2 q = min(uint2((float2(at.xy) + 0.5) / float2(w, h) * float2(PX, PY)), uint2(PX - 1, PY - 1));
    uint at0 = (q.y * PX + q.x) * 3;
    float3 seen_there = float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
    float seen_luma = max(dot(seen_there, LUMA), 0.0);
    float cells_luma = max(dot(cells[CELLS].rgb, LUMA), 0.0);
    float room = min(cells_luma, seen_luma);
    float far = float(at.z) / float(d);
    float cap = air * lerp(room, seen_luma, far);
    float3 c = scattered[at];
    float has = dot(c, LUMA);
    if (has > cap) scattered[at] = c * (cap / has);
}
#endif

#ifdef ALPHA
RWTexture3D<float3> alpha_light : register(u0);
groupshared uint gs_sky_cells[64];
groupshared float gs_alpha_sky;

// Effective brightness matching `LUMA` on neutral/warm hues while avoiding
// under-counting saturated blue/violet sky misses.
float energy(float3 c) {
    return max(dot(c, LUMA), 0.65 * max(c.r, max(c.g, c.b)));
}

// Bound transparent surfaces and particles in their 32x16x64 volume
// (`CS_SpatialFilterAlpha`): without RT structures, missed rays fill indoor
// dust/smoke/glass with bright blue sky radiance (`VICTORY_AMBIENT_ALPHA`).
// Ported from `lobomfz/VIctory-xmem` PR #186 + `ReTerryDavis/ReVIctory`
// `40b5f9c` (GPL-3.0).
[RootSignature(RS)]
[numthreads(8, 4, 2)]
void bound_alpha(uint3 at : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    uint sky_cnt = 0u;
    for (uint i = gi; i < CELLS; i += 64u) {
        if (cells[CELLS + 1 + i].z > 900.0) {
            sky_cnt += 1u;
        }
    }
    gs_sky_cells[gi] = sky_cnt;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 32u; s > 0u; s >>= 1u) {
        if (gi < s) {
            gs_sky_cells[gi] += gs_sky_cells[gi + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (gi == 0u) {
        gs_alpha_sky = smoothstep(0.03, 0.15, float(gs_sky_cells[0]) / float(CELLS));
    }
    GroupMemoryBarrierWithGroupSync();

    uint w, h, d;
    alpha_light.GetDimensions(w, h, d);
    if (at.x >= w || at.y >= h || at.z >= d) return;
    float3 c = alpha_light[at];
    if (any(isnan(c)) || any(isinf(c))) {
        alpha_light[at] = 0.0;
        return;
    }
    c = max(c, 0.0);
    float has = energy(c);
    if (has <= 0.0) return;

    float2 g = (float2(at.xy) + 0.5) / float2(w, h) * float2(PX, PY) - 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float3 seen_there = 0;
    for (int k = 0; k < 4; k++) {
        int2 pt = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX, PY) - 1);
        float bw = (k & 1 ? f.x : 1.0 - f.x) * (k >> 1 ? f.y : 1.0 - f.y);
        uint at0 = uint(pt.y * PX + pt.x) * 3u;
        seen_there += bw * float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
    }

    // Out of doors (open sky seen in the frame), any froxel column that sees
    // sky behind trees/foliage is open air, not a dark indoor room: do not let
    // shadowed tree silhouettes clamp sky froxels into 32x16 rectangular blocks.
    float2 cg = (float2(at.xy) + 0.5) / float2(w, h) * float2(CX, CY) - 0.5;
    int2 c0 = int2(round(cg));
    float sky_w = 0.0, tot_w = 0.0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            int2 cell = clamp(c0 + int2(dx, dy), int2(0, 0), int2(CX, CY) - 1);
            float wt = (dx == 0 && dy == 0) ? 2.0 : ((dx == 0 || dy == 0) ? 1.0 : 0.5);
            if (cells[CELLS + 1 + uint(cell.y * CX + cell.x)].z > 900.0) {
                sky_w += wt;
            }
            tot_w += wt;
        }
    }
    float local_sky = sky_w / max(tot_w, 1.0);

    float far = (float(at.z) + 0.5) / float(d);
    float3 slow = max(cells[CELLS].rgb, 0.0);
    float3 near_room = dot(slow, LUMA) > dot(seen_there, LUMA) ? seen_there : slow;
    float3 est = lerp(near_room, seen_there, far);
    float est_luma = max(dot(est, LUMA), 0.0);
    float cap = air * est_luma;

    float sky_open = local_sky * max(far, gs_alpha_sky);
    float tree_open = (local_sky > 0.0 && gs_alpha_sky > 0.0)
        ? smoothstep(0.02, 0.12, local_sky) * gs_alpha_sky
        : 0.0;
    float open = max(sky_open, tree_open);
    float top = lerp(cap, max(has, cap), open);
    if (has > top) {
        float scale = top / max(has, 1e-6);
        float3 clamped = c * scale;
        // When heavily clamped (sky miss indoors), shift the sky's blue/red
        // tint toward the room's own ambient hue without ever brightening past
        // the clamped luminance (`energy(c)` exceeds `LUMA` on saturated sky).
        if (est_luma > 1e-5) {
            float target_luma = min(top, dot(clamped, LUMA));
            float3 room_tint = est * (target_luma / est_luma);
            clamped = lerp(clamped, room_tint, saturate(1.0 - scale));
        }
        alpha_light[at] = clamped;
    }
}
#endif

#ifdef REFLECT
RWTexture2D<float3> reflected : register(u0);
// Each texel of the reflections' image (half the picture's size): the light
// the points around send along the reflected direction, as `raise` takes it
// along the normal; `level` is the share, `constant` the share of the
// title's sky kept, made no brighter than that.
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void reflect_light(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    reflected.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    float2 size = float2(width, height);
    int2 max_p = int2(width - 1, height - 1);
    float2 inv_size = 1.0 / size;
    float tan_x = tan_y * size.x * inv_size.y;
    int2 p = int2((float2(at.xy) + 0.5) * size / float2(w, h));
    float3 c = seen_fast(p, max_p, inv_size, tan_x);
    // Nothing is reflected by the sky.
    if (c.z >= 999.0) return;
    float3 l = seen_fast(p + int2(-1, 0), max_p, inv_size, tan_x), r = seen_fast(p + int2(1, 0), max_p, inv_size, tan_x);
    float3 u = seen_fast(p + int2(0, -1), max_p, inv_size, tan_x), d = seen_fast(p + int2(0, 1), max_p, inv_size, tan_x);
    float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
    float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;
    float3 n = normalize(cross(dy, dx) + float3(0, 0, -1e-9));
    if (dot(n, c) > 0.0) n = -n;
    float3 v = normalize(c);
    float3 ray = v - 2.0 * dot(v, n) * n;
    float2 g = (float2(p) + 0.5) * inv_size * float2(PX, PY) - 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float4 sr = 0, sg = 0, sb = 0;
    float sum = 0;
    for (int k = 0; k < 4; k++) {
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX, PY) - 1);
        float z = seen_z(int2((float2(q) + 0.5) * size / float2(PX, PY)), max_p);
        float2 b = float2(k & 1 ? f.x : 1 - f.x, k >> 1 ? f.y : 1 - f.y);
        float wgt = (b.x * b.y + 1e-3) / (0.02 + abs(z - c.z) / c.z);
        uint at0 = (q.y * PX + q.x) * 3;
        sr += wgt * points[at0];
        sg += wgt * points[at0 + 1];
        sb += wgt * points[at0 + 2];
        sum += wgt;
    }
    float3 all = float3(sr.w, sg.w, sb.w) / sum;
    // Radiance from the first moments: three times the direction's share
    // for an even spread of directions, a little less for a smooth image.
    float3 found = all + 2.0 * float3(dot(sr.xyz, ray), dot(sg.xyz, ray), dot(sb.xyz, ray)) / sum;
    found = clamp(found, 0.1 * all, 3.0 * all);
    found = lerp(found, cells[CELLS].rgb, 0.2) * level;
    found = any(isnan(found)) || any(isinf(found)) ? 0.0 : max(found, 0.0);
    float3 was = reflected[at.xy];
    was = any(isnan(was)) || any(isinf(was)) ? 0.0 : max(was, 0.0);
    float has = dot(was, LUMA);
    was *= min(1.0, dot(found, LUMA) / max(has, 1e-6));
    reflected[at.xy] = lerp(found, was, constant);
}
#endif

#ifdef BOUND
#define RS_BOUND "RootConstants(num32BitConstants=18, b0), DescriptorTable(UAV(u0)), UAV(u1), UAV(u2)"
RWTexture2D<float3> reflected : register(u0);
// Fallback when the miss program has no scene depth among its tables:
// use the gathered screen points around the surface texel regardless of direction,
// falling back to the slow room mean before any points are gathered.
[RootSignature(RS_BOUND)]
[numthreads(8, 8, 1)]
void bound_light(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    reflected.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    float3 found = cells[CELLS].rgb;
    if (strength > 0.0) {
        uint2 q = min(uint2((float2(at.xy) + 0.5) / float2(w, h) * float2(PX, PY)), uint2(PX - 1, PY - 1));
        uint at0 = (q.y * PX + q.x) * 3;
        float3 seen_there = float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
        found = lerp(seen_there, found, 0.2);
    }
    found *= level;
    found = any(isnan(found)) || any(isinf(found)) ? 0.0 : max(found, 0.0);
    float3 was = reflected[at.xy];
    was = any(isnan(was)) || any(isinf(was)) ? 0.0 : max(was, 0.0);
    float has = dot(was, LUMA);
    was *= min(1.0, dot(found, LUMA) / max(has, 1e-6));
    reflected[at.xy] = lerp(found, was, constant);
}
#endif

#if defined(RAISE) || defined(RAISE_OUTLIERS)
RWTexture2D<uint> light : register(u0);
float3 unpack(uint v) {
    return float3(v & 511, (v >> 9) & 511, (v >> 18) & 511) * exp2(float(v >> 27) - 24.0);
}
uint pack(float3 c) {
    c = clamp(c, 0.0, 65408.0);
    float top = max(c.r, max(c.g, c.b));
    int e = clamp(int(floor(log2(max(top, 1e-9)))) + 16, 0, 31);
    float scale = exp2(float(24 - e));
    if (top * scale >= 511.5) { e = min(e + 1, 31); scale = exp2(float(24 - e)); }
    uint3 m = min(uint3(c * scale + 0.5), 511u);
    return m.r | (m.g << 9) | (m.b << 18) | (uint(e) << 27);
}
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void raise(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    if (at.x >= width || at.y >= height) return;
    int2 max_p = int2(width - 1, height - 1);
    float2 inv_size = 1.0 / size;
    float tan_x = tan_y * size.x * inv_size.y;
    int2 p = int2(at.xy);
    float3 c = seen_fast(p, max_p, inv_size, tan_x);
    // Skip distant sky pixels (>900 m) to avoid unnecessary neighbor depth/gather
    // work and leave sky diffuse output untouched (ReVIctory 40b5f9c, GPL-3.0).
    if (c.z > 900.0) {
        if (once > 0.0) {
            float2 gc = (float2(p) + 0.5) * inv_size * float2(CX, CY);
            uint2 cell = min(uint2(gc), uint2(CX - 1, CY - 1));
            uint2 k = min(uint2((gc - float2(cell)) * 5.0), uint2(4, 4));
            uint2 q = uint2((float2(cell) + (float2(k) + 0.5) / 5.0) * size / float2(CX, CY));
            if (q.x == uint(p.x) && q.y == uint(p.y)) {
                cells[SHARES + (cell.y * CX + cell.x) * 25 + k.y * 5 + k.x] = float4(1.0, 0.0, 0.0, 0.0);
            }
        }
        return;
    }
    float3 l = seen_fast(p + int2(-1, 0), max_p, inv_size, tan_x), r = seen_fast(p + int2(1, 0), max_p, inv_size, tan_x);
    float3 u = seen_fast(p + int2(0, -1), max_p, inv_size, tan_x), d = seen_fast(p + int2(0, 1), max_p, inv_size, tan_x);
    float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
    float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;
    float3 n = normalize(cross(dy, dx) + float3(0, 0, -1e-9));
    if (dot(n, c) > 0.0) n = -n;
    // How open it is (as in beloooo's cd9f78ce).
    float open = 1.0;
    float px = min(radius * size.y / (2.0 * tan_y * c.z), 128.0);
    float noise = frac(52.9829189 * frac(dot(float2(p), float2(0.06711056, 0.00583715))));
    if (strength > 0.0 && px >= 1.5 && c.z < 400.0) {
        float sum = 0.0;
        const int N = 12;
        float inv_r2 = 1.0 / (radius * radius);
        float bias = 0.004 * c.z + 0.005;
        float a0 = noise * 6.2831853;
        float2 dir = float2(cos(a0), sin(a0));
        for (int i = 0; i < N; i++) {
            float2 o = dir * (sqrt((i + 0.5) / N) * px);
            float3 v = seen_fast(p + int2(round(o)), max_p, inv_size, tan_x) - c;
            float vv = dot(v, v);
            float over = dot(v, n) - bias;
            sum += max(over, 0.0) * rsqrt(vv + 1e-6) * saturate(1.0 - vv * inv_r2);
            dir = float2(dir.x * CA - dir.y * SA, dir.x * SA + dir.y * CA);
        }
        open = saturate(1.0 - strength * 2.0 * sum / N);
    }
    float3 found;
    if (constant > 0.0) {
        found = float3(1.0, 0.98, 0.94) * constant * open;
        light[p] = pack(found);
        return;
    }
    // Between the four points around, those at its own depth first; which
    // four is dithered a little.
    float2 g = (float2(p) + 0.5) * inv_size * float2(PX, PY) - 0.5 + (noise - 0.5) * 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float4 sr = 0, sg = 0, sb = 0;
    float sum = 0;
    for (int k = 0; k < 4; k++) {
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX, PY) - 1);
        float z = seen_z(int2((float2(q) + 0.5) * size / float2(PX, PY)), max_p);
        float2 b = float2(k & 1 ? f.x : 1 - f.x, k >> 1 ? f.y : 1 - f.y);
        float w = (b.x * b.y + 1e-3) / (0.02 + abs(z - c.z) / c.z);
        uint at0 = (q.y * PX + q.x) * 3;
        sr += w * points[at0];
        sg += w * points[at0 + 1];
        sb += w * points[at0 + 2];
        sum += w;
    }
    float3 all = float3(sr.w, sg.w, sb.w) / sum;
    found = all + 1.2 * float3(dot(sr.xyz, n), dot(sg.xyz, n), dot(sb.xyz, n)) / sum;
    found = clamp(found, 0.2 * all, 2.5 * all);
    found = lerp(found, cells[CELLS].rgb, 0.2) * level * open;
    found = ((asuint(found) & 0x7f800000u) == 0x7f800000u) ? 0.0 : max(found, 0.0);
    // At least the floor (`VICTORY_AMBIENT_FLOOR`), shaded in creases as the rest.
    found = max(found, float3(1.0, 0.98, 0.94) * fill * open);
    float3 was = unpack(light[p]);
    was = ((asuint(was) & 0x7f800000u) == 0x7f800000u) ? 0.0 : max(was, 0.0);
    // Magenta/violet and neon green garbage the probes' memory held: dropped when
    // `filter > 0.5`. Seen as a purple-blue glow on a lit sheet of paper in the
    // prison cell; not an AMD-only fault.
    if (filter > 0.5 && was.g < 0.5 * min(was.r, was.b) && max(was.r, was.b) > 0.02) was = 0.0;
    if (filter > 0.5 && was.g > 2.5 * max(was.r, was.b) && was.g > 0.02) was = 0.0;
    // And the bluer kind of it (blue over 2.5x green and over red): left as
    // a faint violet by the line above. The sky's light keeps green above
    // 0.4x blue, sunsets keep blue low, so neither is touched.
    if (filter > 1.5 && was.b > 2.5 * was.g && was.b > was.r && was.b > 0.02) was = 0.0;
    // What the program left counts as far as it can be true: the sky's light
    // outdoors, not the blocks of other memory.
    // For `fresh` seconds after the light around jumped (a new room) the
    // title's leftover counts for no more than the estimate, then up to
    // `most` times it again: its history holds the place before.
    float bound = fresh > 0.0 ? lerp(1.0, most, saturate(cells[CELLS].a / fresh)) : most;
    float top = max(dot(found, LUMA) * bound, 1e-6);
    float has = dot(was, LUMA);
#ifdef RAISE_OUTLIERS
    float predicted = max(dot(found, LUMA), 1e-6);
    float dim = 1.0 - smoothstep(0.06, 0.18, predicted);
    float reject = dim * smoothstep(2.0, 5.0, has / predicted);
    float capScale = min(1.0, top / max(has, 1e-6));
    float3 retained = (was * capScale) * (1.0 - reject);
    was = lerp(was, min(was, found / capScale), reject);
#endif
    was *= min(1.0, top / max(has, 1e-6));
    float3 now = max(was, found * least);
    light[p] = pack(now);
    if (once > 0.0) {
        // At the places the next keep reads, the share of the light that is
        // the title's own.
        float2 gc = (float2(p) + 0.5) / size * float2(CX, CY);
        uint2 cell = min(uint2(gc), uint2(CX - 1, CY - 1));
        uint2 k = min(uint2((gc - float2(cell)) * 5.0), uint2(4, 4));
        uint2 q = uint2((float2(cell) + (float2(k) + 0.5) / 5.0) * size / float2(CX, CY));
        if (q.x == uint(p.x) && q.y == uint(p.y)) {
#ifdef RAISE_OUTLIERS
            was = retained;
#endif
            float share = dot(was, LUMA) / max(dot(now, LUMA), 1e-6);
            cells[SHARES + (cell.y * CX + cell.x) * 25 + k.y * 5 + k.x] = float4(share, 1.0, 0.0, 0.0);
        }
    }
}
#endif
"#;

/// Bytes of the cells' buffer and of the points'.
const CELLS: u64 = 64 * 36;
const CELL_BYTES: u64 = (2 * CELLS + 1 + 25 * CELLS) * 16;
const POINT_BYTES: u64 = 160 * 90 * 48;

struct Pass {
    root: ID3D12RootSignature,
    keep: ID3D12PipelineState,
    mean: ID3D12PipelineState,
    place: ID3D12PipelineState,
    gather: ID3D12PipelineState,
    raise: ID3D12PipelineState,
    raise_untraced_outliers: Option<ID3D12PipelineState>,
    air: ID3D12PipelineState,
    alpha: ID3D12PipelineState,
    reflect: ID3D12PipelineState,
    /// `None`: it did not compile (the remaining stand-in passes stay active).
    bound: Option<(ID3D12RootSignature, ID3D12PipelineState)>,
    cells: ID3D12Resource,
    points: ID3D12Resource,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn make(device: &ID3D12Device, buffer: impl Fn(u64) -> Option<ID3D12Resource>) -> windows::core::Result<Pass> {
    let mut root: Option<ID3D12RootSignature> = None;
    let mut pipeline = |part: &str, entry| -> windows::core::Result<ID3D12PipelineState> {
        let code = crate::host::compile(&format!("#define {part}\n{SOURCE}"), entry, s!("cs_5_1"))?;
        // SAFETY: the root signature is inside the shader; plain creations.
        unsafe {
            if root.is_none() {
                root = Some(device.CreateRootSignature(0, &code)?);
            }
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            };
            device.CreateComputePipelineState(&desc)
        }
    };
    let keep = pipeline("KEEP", s!("keep"))?;
    let mean = pipeline("KEEP", s!("mean"))?;
    let place = pipeline("PLACE", s!("place"))?;
    let gather = pipeline("GATHER", s!("gather"))?;
    let raise = pipeline("RAISE", s!("raise"))?;
    let raise_untraced_outliers = if std::env::var_os("VICTORY_AMBIENT_PROBE_OUTLIERS").is_some_and(|v| v == "1") {
        pipeline("RAISE_OUTLIERS", s!("raise"))
            .inspect_err(|e| tracing::warn!(%e, "could not build the diffuse probe outlier filter"))
            .ok()
    } else {
        None
    };
    let air = pipeline("AIR", s!("clear_air"))?;
    let alpha = pipeline("ALPHA", s!("bound_alpha"))?;
    let reflect = pipeline("REFLECT", s!("reflect_light"))?;
    let bound = (|| -> windows::core::Result<(ID3D12RootSignature, ID3D12PipelineState)> {
        let code = crate::host::compile(&format!("#define BOUND\n{SOURCE}"), s!("bound_light"), s!("cs_5_1"))?;
        // SAFETY: the root signature is embedded in the compiled shader; plain creations.
        unsafe {
            let bound_root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&bound_root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            };
            let bound_pso = device.CreateComputePipelineState(&desc)?;
            Ok((bound_root, bound_pso))
        }
    })()
    .inspect_err(|e| tracing::warn!(error = %e, "no stand-in for reflections without the scene's depth"))
    .ok();
    let made = |bytes| buffer(bytes).ok_or_else(windows::core::Error::empty);
    Ok(Pass {
        root: root.ok_or_else(windows::core::Error::empty)?,
        keep,
        mean,
        place,
        gather,
        raise,
        raise_untraced_outliers,
        air,
        alpha,
        reflect,
        bound,
        cells: made(CELL_BYTES)?,
        points: made(POINT_BYTES)?,
    })
}

fn pass() -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = host()?;
        make(&host.device, |bytes| host.uav_buffer(bytes))
            .inspect_err(|e| tracing::warn!(error = %e, "no stand-in for the indirect light"))
            .ok()
    })
    .as_ref()
}

fn uav_barrier(list: &ID3D12GraphicsCommandList) {
    let barrier = D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() };
    // SAFETY: an open list; the barrier names no resource.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

fn uav_barrier_for(list: &ID3D12GraphicsCommandList, resource: &ID3D12Resource) {
    let mut barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(Some(resource.clone())),
            }),
        },
    };
    // SAFETY: `resource` is a live D3D12 buffer; `pResource` is dropped right after.
    unsafe {
        list.ResourceBarrier(std::slice::from_ref(&barrier));
        std::mem::ManuallyDrop::drop(&mut (*barrier.Anonymous.UAV).pResource);
        std::mem::ManuallyDrop::drop(&mut barrier.Anonymous.UAV);
    }
}

/// Whether the light of a frame has been kept: the estimate has something
/// to begin with.
static KEPT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether screen points have been gathered at least once (`without_depth`).
static GATHERED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn parse_bound(set: Option<&str>) -> bool {
    set.map(str::trim) != Some("0")
}

/// Enables the reflections fallback when a miss dispatch has no scene depth
/// (default on; `VICTORY_AMBIENT_SPECULAR_BOUND=0` disables).
fn bound_asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_bound(std::env::var("VICTORY_AMBIENT_SPECULAR_BOUND").ok().as_deref()))
}

/// For mirror views ([`crate::mirror`]): room cells/points buffers, active
/// ambient estimate settings, and whether screen points were gathered, or `None`
/// when disabled or not yet kept.
pub(crate) fn around() -> Option<(&'static ID3D12Resource, &'static ID3D12Resource, f32, f32, bool)> {
    if title_rt_active() {
        return None;
    }
    let (level, constant) = match set() {
        Set::Off => return None,
        Set::Estimate(level) => (level, 0.0),
        Set::Constant(level) => (0.0, level),
    };
    let gathered = GATHERED.load(std::sync::atomic::Ordering::Relaxed);
    if constant == 0.0 && !KEPT.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    let pass = pass()?;
    Some((&pass.cells, &pass.points, level, constant, gathered))
}

/// What the passes read and write, as views in the heap the list has set.
pub(crate) struct Views {
    /// The image the title's program just wrote.
    pub(crate) image: D3D12_GPU_DESCRIPTOR_HANDLE,
    /// The scene's depth, for [`Role::Resolve`].
    pub(crate) depth: D3D12_GPU_DESCRIPTOR_HANDLE,
    /// The size of the image, and how many slices it has.
    pub(crate) size: [u32; 2],
    pub(crate) slices: u32,
    /// The size of the depth (the image's but for [`Role::Miss`]).
    pub(crate) depth_size: [u32; 2],
}

/// For the line every ten seconds: what the stand-in for reflections did.
struct Said {
    /// Dispatches of the miss program it followed, frames they were in,
    /// and those it left as they were: of water, and before a frame's
    /// light was kept (or no tables).
    ran: AtomicU64,
    frames: AtomicU64,
    water: AtomicU64,
    not_ready: AtomicU64,
    /// Dispatches followed without scene depth (`without_depth`).
    bound: AtomicU64,
    last_frame: AtomicU64,
    /// Bit 0 opaque surfaces, 1 alpha, 2 water, 3 others.
    layers: AtomicU64,
}

static SAID_MISS: Said = Said {
    ran: AtomicU64::new(0),
    frames: AtomicU64::new(0),
    water: AtomicU64::new(0),
    not_ready: AtomicU64::new(0),
    bound: AtomicU64::new(0),
    last_frame: AtomicU64::new(u64::MAX),
    layers: AtomicU64::new(0),
};

/// What came of a dispatch of the miss program, counted for the line.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum MissNote {
    Ran(u32),
    Water,
    NotReady,
    /// Followed without scene depth (`without_depth`).
    Bound,
}

/// Counts what came of a dispatch of the miss program; every ten seconds an
/// info line says it, so a run shows that the stand-in ran and where.
pub(crate) fn note_miss(note: MissNote) {
    use AtomicOrdering::Relaxed;
    if specular().is_none() {
        return;
    }
    let s = &SAID_MISS;
    match note {
        MissNote::Ran(layer) => {
            s.ran.fetch_add(1, Relaxed);
            s.layers.fetch_or(1 << layer.min(3), Relaxed);
            let frame = crate::frame::current();
            if s.last_frame.swap(frame, Relaxed) != frame {
                s.frames.fetch_add(1, Relaxed);
            }
        }
        MissNote::Water => {
            s.water.fetch_add(1, Relaxed);
        }
        MissNote::NotReady => {
            s.not_ready.fetch_add(1, Relaxed);
        }
        MissNote::Bound => {
            s.bound.fetch_add(1, Relaxed);
        }
    }
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    let Some(since) = *last else {
        *last = Some(now);
        return;
    };
    if now.duration_since(since).as_secs_f32() < 10.0 {
        return;
    }
    *last = Some(now);
    let layers = s.layers.swap(0, Relaxed);
    let named: Vec<&str> = [(1, "opaque"), (2, "alpha"), (4, "water"), (8, "other")]
        .iter()
        .filter(|(bit, _)| layers & bit != 0)
        .map(|(_, name)| *name)
        .collect();
    let Specular { share, sky } = specular().unwrap_or(Specular { share: 0.0, sky: 0.0 });
    tracing::info!(
        "a stand-in for reflections (VICTORY_AMBIENT_SPECULAR={share},{sky}) in the last {:.0} s: \
         {} frames, {} dispatches of CS_RayMiss followed (surfaces: {}), each by an estimate along \
         the reflected direction put in right after it (before CS_ResolveScreenSpace); {} of water or the alpha layer \
         and {} before a frame's light was kept left as the title had them; {} without depth \
         given room ambient instead (VICTORY_AMBIENT_SPECULAR_BOUND=0 disables: now {})",
        now.duration_since(since).as_secs_f32(),
        s.frames.swap(0, Relaxed),
        s.ran.swap(0, Relaxed),
        if named.is_empty() { "none".to_owned() } else { named.join(", ") },
        s.water.swap(0, Relaxed),
        s.not_ready.swap(0, Relaxed),
        s.bound.swap(0, Relaxed),
        if bound_asked() { "on" } else { "off" },
    );
}

/// Reflections fallback after a miss dispatch that bound the reflection output
/// image without a usable scene depth (default on; `VICTORY_AMBIENT_SPECULAR_BOUND=0` disables).
pub(crate) fn without_depth(list: &HostList, image: D3D12_GPU_DESCRIPTOR_HANDLE, size: [u32; 2]) -> bool {
    use std::sync::atomic::Ordering;
    if title_rt_active() {
        return false;
    }
    let Some(Specular { share, sky }) = specular() else {
        return false;
    };
    if !bound_asked() || !KEPT.load(Ordering::Relaxed) {
        return false;
    }
    let Some(pass) = pass() else {
        return false;
    };
    let Some((bound_root, bound_pso)) = &pass.bound else {
        return false;
    };
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::info!(
            size = ?size,
            share,
            sky,
            "a stand-in for reflections without the scene's depth (VICTORY_AMBIENT_SPECULAR_BOUND=0 disables)"
        );
    });
    list.keep(&pass.cells);
    list.keep(&pass.points);
    let gathered = if GATHERED.load(Ordering::Relaxed) { 1.0f32 } else { 0.0 };
    let mut words = [0u32; 18];
    for (to, v) in words.iter_mut().zip([share, sky, gathered]) {
        *to = v.to_bits();
    }
    let l = &list.list;
    // SAFETY: an open list with the view heap set; image is already in UAV state
    // and RS_BOUND matches bound_light's UAV/root-UAV slots with no unused SRV table.
    unsafe {
        uav_barrier(l);
        l.SetComputeRootSignature(bound_root);
        l.SetComputeRoot32BitConstants(0, 18, words.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, image);
        l.SetComputeRootUnorderedAccessView(2, pass.cells.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(3, pass.points.GetGPUVirtualAddress());
        l.SetPipelineState(bound_pso);
        l.Dispatch(size[0].div_ceil(8), size[1].div_ceil(8), 1);
        uav_barrier(l);
    }
    true
}

#[derive(Clone, Copy)]
struct RolePolicy {
    set: Set,
    rt_band: Option<Band>,
    specular: Option<Specular>,
    air: f32,
    alpha: f32,
    kept: bool,
    gathered: bool,
    builder_runs: bool,
    hwrt_active: bool,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum RoleDecision {
    Run { level: f32, constant: f32 },
    Skip { note_miss_not_ready: bool },
}

fn role_decision(role: Role, policy: RolePolicy) -> RoleDecision {
    if !standin_enabled(
        policy.set,
        policy.specular.is_some(),
        policy.rt_band,
        policy.builder_runs,
        policy.hwrt_active,
    ) {
        return RoleDecision::Skip {
            note_miss_not_ready: false,
        };
    }
    if policy.builder_runs {
        // Under software RT (`VICTORY_AMBIENT_RT`), bound diffuse radiance/resolve
        // only; leave reflections, air, and alpha volumes to the title's tracer.
        if !matches!(role, Role::Radiance | Role::Resolve) {
            return RoleDecision::Skip {
                note_miss_not_ready: false,
            };
        }
        if role == Role::Resolve && !policy.kept {
            return RoleDecision::Skip {
                note_miss_not_ready: false,
            };
        }
        let level = policy.rt_band.map_or(0.0, |b| b.level);
        return RoleDecision::Run { level, constant: 0.0 };
    }
    // The share of the estimate, and the constant (for reflections: the
    // share of the title's sky kept); the keep runs for either stand-in.
    let (level, constant) = match (role, policy.set, policy.specular) {
        (Role::Miss, _, Some(s)) => (s.share, s.sky),
        (Role::Miss, _, None) => {
            return RoleDecision::Skip {
                note_miss_not_ready: false,
            };
        }
        (Role::Radiance, Set::Off, Some(_)) => (0.0, 0.0),
        (_, Set::Off, _) => {
            return RoleDecision::Skip {
                note_miss_not_ready: false,
            };
        }
        (_, Set::Estimate(level), _) => (level, 0.0f32),
        (_, Set::Constant(level), _) => (0.0, level),
    };
    let estimate = role == Role::Miss || constant == 0.0;
    if role != Role::Radiance && estimate && !policy.kept {
        return RoleDecision::Skip {
            note_miss_not_ready: role == Role::Miss,
        };
    }
    if role == Role::Air && (constant > 0.0 || policy.air == 0.0) {
        return RoleDecision::Skip {
            note_miss_not_ready: false,
        };
    }
    if role == Role::Alpha && (constant > 0.0 || policy.alpha == 0.0 || !policy.gathered) {
        return RoleDecision::Skip {
            note_miss_not_ready: false,
        };
    }
    RoleDecision::Run { level, constant }
}

/// After the title's program of that role, in `list` with the program's view
/// heap set. Replaces the list's compute root signature and pipeline; false
/// if it recorded nothing.
pub(crate) fn after(list: &HostList, role: Role, views: &Views) -> bool {
    use std::sync::atomic::Ordering;
    let builder_runs = crate::pipeline::builder_runs();
    let hwrt_active = crate::hwrt::active();
    let rt_band = rt_band();
    let (level, constant) = match role_decision(
        role,
        RolePolicy {
            set: set(),
            rt_band,
            specular: specular(),
            air: air(),
            alpha: alpha(),
            kept: KEPT.load(Ordering::Relaxed),
            gathered: GATHERED.load(Ordering::Relaxed),
            builder_runs,
            hwrt_active,
        },
    ) {
        RoleDecision::Run { level, constant } => (level, constant),
        RoleDecision::Skip {
            note_miss_not_ready,
        } => {
            if note_miss_not_ready && pass().is_some() {
                note_miss(MissNote::NotReady);
            }
            return false;
        }
    };
    let Some(pass) = pass() else {
        return false;
    };
    static SAID: Mutex<u32> = Mutex::new(0);
    {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if *said < 5 {
            *said += 1;
            tracing::info!(?role, size = ?views.size, level, constant, "a stand-in for the indirect light");
        }
    }
    list.keep(&pass.cells);
    list.keep(&pass.points);
    let [strength, radius] = shade();
    let floats = [level, constant, strength, radius, 0.1, 0.45];
    let mut words = [0u32; 18];
    for (to, v) in words.iter_mut().zip(floats) {
        *to = v.to_bits();
    }
    words[6] = views.depth_size[0];
    words[7] = views.depth_size[1];
    words[8] = follow(role).to_bits();
    let (least, most) = bounds_for(rt_band, builder_runs, most());
    words[9] = most.to_bits();
    words[10] = if role == Role::Alpha { alpha() } else { air() }.to_bits();
    words[11] = if once() { 1.0f32 } else { 0.0 }.to_bits();
    words[12] = settle().map_or(0.0, |s| s.jump).to_bits();
    words[13] = settle().map_or(0.0, |s| s.fresh).to_bits();
    words[14] = (frame_ms(role) / 1000.0).to_bits();
    if role == Role::Resolve {
        words[15] = floor().to_bits();
    }
    words[16] = filter().to_bits();
    words[17] = least.to_bits();
    let l = &list.list;
    // SAFETY: an open list with the heap of the views set; the title's
    // program has just used both views, so their textures are in the states
    // these views need; buffers the list keeps.
    unsafe {
        uav_barrier(l);
        l.SetComputeRootSignature(&pass.root);
        l.SetComputeRoot32BitConstants(0, 18, words.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, views.depth);
        l.SetComputeRootDescriptorTable(2, views.image);
        l.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
        match role {
            Role::Radiance => {
                l.SetPipelineState(&pass.keep);
                l.Dispatch(8, 9, 1);
                uav_barrier_for(l, &pass.cells);
                l.SetPipelineState(&pass.mean);
                l.Dispatch(1, 1, 1);
                uav_barrier_for(l, &pass.cells);
                KEPT.store(true, Ordering::Relaxed);
            }
            Role::Air => {
                l.SetPipelineState(&pass.air);
                l.Dispatch(views.size[0].div_ceil(8), views.size[1].div_ceil(8), views.slices.div_ceil(2));
                uav_barrier(l);
            }
            Role::Alpha => {
                l.SetPipelineState(&pass.alpha);
                l.Dispatch(views.size[0].div_ceil(8), views.size[1].div_ceil(4), views.slices.div_ceil(2));
                uav_barrier(l);
            }
            Role::Resolve => {
                if constant == 0.0 {
                    l.SetPipelineState(&pass.place);
                    l.Dispatch(8, 9, 1);
                    uav_barrier_for(l, &pass.cells);
                    l.SetPipelineState(&pass.gather);
                    l.Dispatch(20, 12, 1);
                    uav_barrier_for(l, &pass.points);
                    GATHERED.store(true, Ordering::Relaxed);
                }
                let raise = if builder_runs {
                    &pass.raise
                } else {
                    pass.raise_untraced_outliers.as_ref().unwrap_or(&pass.raise)
                };
                l.SetPipelineState(raise);
                l.Dispatch(views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1);
                uav_barrier(l);
            }
            Role::Miss => {
                // The points afresh, from this frame's depth: the diffuse
                // stand-in makes them later in the frame.
                l.SetPipelineState(&pass.place);
                l.Dispatch(8, 9, 1);
                uav_barrier_for(l, &pass.cells);
                l.SetPipelineState(&pass.gather);
                l.Dispatch(20, 12, 1);
                uav_barrier_for(l, &pass.points);
                GATHERED.store(true, Ordering::Relaxed);
                l.SetPipelineState(&pass.reflect);
                l.Dispatch(views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1);
                uav_barrier(l);
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings() {
        assert_eq!(parse(""), Set::Off);
        assert_eq!(parse("off"), Set::Off);
        assert_eq!(parse("0"), Set::Off);
        assert_eq!(parse("0.8"), Set::Estimate(0.8));
        assert_eq!(parse("constant:0.3"), Set::Constant(0.3));
        assert_eq!(parse("constant:nan"), Set::Off);
    }

    #[test]
    fn most_parses_positive_finite_or_defaults_to_four() {
        assert_eq!(parse_most(""), 4.0);
        assert_eq!(parse_most("0"), 4.0);
        assert_eq!(parse_most("-2"), 4.0);
        assert_eq!(parse_most("nan"), 4.0);
        assert_eq!(parse_most("inf"), 4.0);
        assert_eq!(parse_most(" 2.5 "), 2.5);
    }

    #[test]
    fn ambient_filter_parser_defaults_to_two_and_rejects_negative_or_nan() {
        assert_eq!(parse_filter(""), 2.0);
        assert_eq!(parse_filter("-1"), 2.0);
        assert_eq!(parse_filter("nan"), 2.0);
        assert_eq!(parse_filter("inf"), 2.0);
        assert_eq!(parse_filter("0"), 0.0);
        assert_eq!(parse_filter(" 1 "), 1.0);
        assert_eq!(parse_filter("2"), 2.0);
    }

    #[test]
    fn specular_settings() {
        assert_eq!(parse_specular(""), None);
        assert_eq!(parse_specular("0"), None);
        assert_eq!(parse_specular("off"), None);
        assert_eq!(parse_specular("1"), Some(Specular { share: 1.0, sky: 0.0 }));
        assert_eq!(parse_specular("0.6, 0.25"), Some(Specular { share: 0.6, sky: 0.25 }));
        assert_eq!(parse_specular("0.6,7"), Some(Specular { share: 0.6, sky: 1.0 }));
        assert_eq!(parse_specular("0.6,x"), Some(Specular { share: 0.6, sky: 0.0 }));
    }

    #[test]
    fn roles_by_name() {
        assert_eq!(role(b"..CS_ScreenProbes_TemporalResolve_a911b49c_Wrapped.."), Some(Role::Resolve));
        assert_eq!(role(b"..CS_CacheScreenSpaceRadiance_eed2fc35.."), Some(Role::Radiance));
        assert_eq!(role(b"CS_AccumulateLocalLightInscatteringVolume_7e2f5eef"), Some(Role::Air));
        assert_eq!(role(b"CS_TemporalResolve"), None);
        assert_eq!(role(b"..CS_RayMiss_de6b91a6_Wrapped.."), Some(Role::Miss));
        assert_eq!(role(b"..CS_RayMiss_Volumetrics_3c5d8c00_Wrapped.."), None);
        assert_eq!(role(b"..CS_ScreenProbe_RayMiss_80a88544_Wrapped.."), None);
        assert_eq!(
            role(b"..indirect_light_probes:CS_SpatialFilterAlpha_08e7839f_Wrapped.."),
            Some(Role::Alpha)
        );
        assert_eq!(role(b"..CS_VarianceFilterAlpha_b92710bc_Wrapped.."), None);
    }

    #[test]
    fn alpha_setting() {
        assert_eq!(alpha_from(""), 0.0);
        assert_eq!(alpha_from("0"), 0.0);
        assert_eq!(alpha_from("-1"), 0.0);
        assert_eq!(alpha_from("nan"), 0.0);
        assert_eq!(alpha_from("inf"), 0.0);
        assert_eq!(alpha_from("off"), 0.0);
        assert_eq!(alpha_from("on"), 1.0);
        assert_eq!(alpha_from(" 1 "), 1.0);
        assert_eq!(alpha_from("0.75"), 0.75);
    }

    #[test]
    fn standin_and_alpha_stay_disabled_when_rt_active() {
        let base = RolePolicy {
            set: Set::Estimate(0.8),
            rt_band: None,
            specular: Some(Specular { share: 0.6, sky: 0.25 }),
            air: 1.0,
            alpha: 1.0,
            kept: true,
            gathered: true,
            builder_runs: false,
            hwrt_active: false,
        };

        assert!(standin_enabled(base.set, true, None, false, false));
        assert!(!standin_enabled(base.set, true, None, true, false));
        assert!(standin_enabled(
            Set::Off,
            false,
            Some(Band {
                least: 0.5,
                most: 2.0,
                level: 0.8
            }),
            true,
            false
        ));
        assert!(!standin_enabled(
            base.set,
            true,
            Some(Band {
                least: 0.5,
                most: 2.0,
                level: 0.8
            }),
            true,
            true
        ));
        assert!(!standin_enabled(base.set, true, None, false, true));
        assert!(!standin_enabled(Set::Off, false, None, false, false));

        assert!(alpha_enabled(base.set, 1.0, false, false));
        assert!(!alpha_enabled(base.set, 1.0, true, false));
        assert!(!alpha_enabled(base.set, 1.0, false, true));
        assert!(!alpha_enabled(Set::Off, 1.0, false, false));
        assert!(!alpha_enabled(Set::Constant(0.3), 1.0, false, false));
        assert!(!alpha_enabled(base.set, 0.0, false, false));

        for role in [Role::Resolve, Role::Radiance, Role::Air, Role::Alpha, Role::Miss] {
            assert!(
                matches!(role_decision(role, base), RoleDecision::Run { .. }),
                "expected {role:?} active when both SW-RT and DXR 1.1 HW-RT are inactive"
            );
            assert_eq!(
                role_decision(
                    role,
                    RolePolicy {
                        builder_runs: true,
                        ..base
                    }
                ),
                RoleDecision::Skip {
                    note_miss_not_ready: false
                },
                "expected {role:?} disabled when SW-RT builder runs"
            );
            assert_eq!(
                role_decision(
                    role,
                    RolePolicy {
                        hwrt_active: true,
                        ..base
                    }
                ),
                RoleDecision::Skip {
                    note_miss_not_ready: false
                },
                "expected {role:?} disabled when VICTORY_HW_RT=1 (DXR 1.1) is active"
            );
        }

        // Alpha additionally requires gathered points and an estimate (not constant) ambient mode.
        assert_eq!(
            role_decision(
                Role::Alpha,
                RolePolicy {
                    gathered: false,
                    ..base
                }
            ),
            RoleDecision::Skip {
                note_miss_not_ready: false
            }
        );
        assert_eq!(
            role_decision(
                Role::Alpha,
                RolePolicy {
                    set: Set::Constant(0.3),
                    ..base
                }
            ),
            RoleDecision::Skip {
                note_miss_not_ready: false
            }
        );
    }

    /// The keep and raise as they act on the light, frame after frame, for
    /// surfaces that send out `a` of the light they get and the title's own
    /// light `title` on each (`VICTORY_AMBIENT_ONCE`'s model): the light it
    /// settles at on each surface.
    fn settle(level: f32, a: f32, title: &[f32], once: bool) -> Vec<f32> {
        let mut light = title.to_vec();
        let mut share = vec![1.0f32; title.len()];
        for _ in 0..500 {
            // Keep: what the surfaces sent out (the frame before), counted by
            // the share of the title's own light there with `once`.
            let sent: f32 = light
                .iter()
                .zip(&share)
                .map(|(l, s)| a * l * if once { *s } else { 1.0 })
                .sum::<f32>()
                / title.len() as f32;
            // Raise: never below the title's own light.
            for (i, t) in title.iter().enumerate() {
                light[i] = t.max(level * sent);
                share[i] = t / light[i].max(1e-6);
            }
        }
        light
    }

    /// Without it the stand-in's own light comes back to it: a lit wall and a
    /// dark one settle at `level a t / 2 / (1 - level a / 2)` on the dark one,
    /// a third more than one bounce at walls that send out 0.6, three
    /// quarters more at 0.9. With it, one bounce of the title's light.
    #[test]
    fn once_is_one_bounce_of_the_titles_light() {
        for a in [0.6f32, 0.9] {
            let one_bounce = 0.8 * a * 1.0 / 2.0;
            let fed = settle(0.8, a, &[1.0, 0.0], false)[1];
            let once = settle(0.8, a, &[1.0, 0.0], true)[1];
            assert!(
                (fed - one_bounce / (1.0 - 0.8 * a / 2.0)).abs() < 1e-4,
                "a={a}: fed back {fed}"
            );
            assert!((once - one_bounce).abs() < 1e-4, "a={a}: once {once}");
            assert!(fed > 1.3 * once);
        }
        // Where the title's light is above the estimate nothing changes.
        assert_eq!(settle(0.8, 0.6, &[1.0, 1.0], true), vec![1.0, 1.0]);
    }

    #[test]
    fn settle_settings() {
        assert_eq!(parse_settle("0"), None);
        assert_eq!(parse_settle("-10"), None);
        assert_eq!(parse_settle("nan"), None);
        assert_eq!(
            parse_settle("250,3"),
            Some(Settle {
                ms: 250.0,
                jump: 3.0,
                fresh: 0.0,
            })
        );
        assert_eq!(
            parse_settle("400, 2.5, 1.5"),
            Some(Settle {
                ms: 400.0,
                jump: 2.5,
                fresh: 1.5,
            })
        );
    }

    #[test]
    fn floor_settings() {
        assert_eq!(parse_floor(""), 0.0);
        assert_eq!(parse_floor("0"), 0.0);
        assert_eq!(parse_floor("-0.4"), 0.0);
        assert_eq!(parse_floor("nan"), 0.0);
        assert_eq!(parse_floor("inf"), 0.0);
        assert!((parse_floor(" 0.4 ") - 0.4).abs() < 1e-6);
    }

    #[test]
    fn follow_is_frame_rate_independent() {
        let s = Some(Settle {
            ms: 250.0,
            jump: 3.0,
            fresh: 0.0,
        });
        assert!((follow_for(33.3, None) - 0.04).abs() < 1e-6);
        let expected = (-1000.0f32 / 250.0).exp();
        for (frames, dt_ms) in [(10, 100.0), (30, 1000.0 / 30.0), (60, 1000.0 / 60.0)] {
            let f = follow_for(dt_ms, s);
            let remaining = (1.0 - f).powi(frames);
            assert!(
                (remaining - expected).abs() < 1e-5,
                "{frames} fps: remaining {remaining} != {expected}"
            );
        }
    }

    /// The passes compile with the system's compiler and the host takes them.
    #[test]
    fn the_passes_build() {
        let Some(host) = host() else {
            return;
        };
        make(&host.device, |bytes| host.uav_buffer(bytes)).expect("the passes");
    }

    #[test]
    fn clear_air_cap_bounds_dark_interiors() {
        let luma = [0.2126f32, 0.7152, 0.0722];
        let dot_luma = |rgb: [f32; 3]| rgb[0] * luma[0] + rgb[1] * luma[1] + rgb[2] * luma[2];

        // Dark interior wall vs inflated screen mean (e.g. menu or nearby lamp).
        let cells_luma = dot_luma([0.8, 0.8, 0.8]);
        let seen_luma = dot_luma([0.01, 0.01, 0.01]);
        let room = cells_luma.min(seen_luma);
        let air = 1.0f32;
        let cap_near = air * (room + (seen_luma - room) * 0.0);
        let cap_far = air * (room + (seen_luma - room) * 1.0);
        assert!((cap_near - air * seen_luma).abs() < 1e-6);
        assert!((cap_far - air * seen_luma).abs() < 1e-6);
        assert!(cap_near < 0.02);

        // Dark room looking toward a bright window interpolates near -> far smoothly.
        let r_luma = dot_luma([0.03, 0.03, 0.03]);
        let w_luma = dot_luma([2.0, 2.0, 2.0]);
        let room_win = r_luma.min(w_luma);
        let cap_room_near = air * (room_win + (w_luma - room_win) * 0.0);
        let cap_room_far = air * (room_win + (w_luma - room_win) * 1.0);
        assert!((cap_room_near - air * r_luma).abs() < 1e-6);
        assert!((cap_room_far - air * w_luma).abs() < 1e-6);
    }

    #[test]
    fn scrub_channel_keeps_valid_channels() {
        let scrub = |v: [f32; 3]| -> [f32; 3] {
            v.map(|c| if (c.to_bits() & 0x7f80_0000) == 0x7f80_0000 { 0.0 } else { c.max(0.0) })
        };
        assert_eq!(scrub([f32::NAN, 0.4, 0.8]), [0.0, 0.4, 0.8]);
        assert_eq!(scrub([0.3, f32::INFINITY, 0.7]), [0.3, 0.0, 0.7]);
        assert_eq!(scrub([0.2, -0.5, 0.9]), [0.2, 0.0, 0.9]);
    }

    #[test]
    fn bound_fallback_defaults_on_with_zero_kill_switch() {
        assert!(parse_bound(None));
        assert!(parse_bound(Some("")));
        assert!(parse_bound(Some("1")));
        assert!(!parse_bound(Some("0")));
        assert!(!parse_bound(Some(" 0 ")));
    }

    #[test]
    fn diffuse_probe_outlier_and_core_shaders_compile() {
        for (part, entry) in [
            ("KEEP", s!("keep")),
            ("KEEP", s!("mean")),
            ("PLACE", s!("place")),
            ("GATHER", s!("gather")),
            ("RAISE", s!("raise")),
            ("RAISE_OUTLIERS", s!("raise")),
            ("AIR", s!("clear_air")),
            ("ALPHA", s!("bound_alpha")),
            ("REFLECT", s!("reflect_light")),
            ("BOUND", s!("bound_light")),
        ] {
            let code = format!("#define {part}\n{SOURCE}");
            crate::host::compile(&code, entry, s!("cs_5_1")).unwrap();
        }
    }

    /// Mirrors `bound_alpha`'s tree-silhouette relaxation and luminance-preserving
    /// room-hue tinting (`ReTerryDavis/ReVIctory` `40b5f9c`).
    #[test]
    fn bound_alpha_outdoor_trees_and_luminance_preservation() {
        let luma = [0.2126f32, 0.7152, 0.0722];
        let dot_luma = |c: [f32; 3]| c[0] * luma[0] + c[1] * luma[1] + c[2] * luma[2];
        let energy = |c: [f32; 3]| {
            dot_luma(c).max(0.65 * c[0].max(c[1]).max(c[2]))
        };
        let smoothstep = |edge0: f32, edge1: f32, x: f32| {
            let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let clamp_alpha = |c: [f32; 3], est: [f32; 3], alpha_mult: f32, far: f32, local_sky: f32, gs_alpha_sky: f32| -> [f32; 3] {
            let has = energy(c);
            let est_luma = dot_luma(est).max(0.0);
            let cap = alpha_mult * est_luma;
            let sky_open = local_sky * far.max(gs_alpha_sky);
            let tree_open = if local_sky > 0.0 && gs_alpha_sky > 0.0 {
                smoothstep(0.02, 0.12, local_sky) * gs_alpha_sky
            } else {
                0.0
            };
            let open = sky_open.max(tree_open);
            let top = cap + (has.max(cap) - cap) * open;
            if has <= top {
                return c;
            }
            let scale = top / has.max(1e-6);
            let mut clamped = [c[0] * scale, c[1] * scale, c[2] * scale];
            if est_luma > 1e-5 {
                let clamped_luma = dot_luma(clamped);
                let target_luma = top.min(clamped_luma);
                let t = (1.0 - scale).clamp(0.0, 1.0);
                for i in 0..3 {
                    let room_tint = est[i] * (target_luma / est_luma);
                    clamped[i] += (room_tint - clamped[i]) * t;
                }
            }
            clamped
        };

        // Saturated blue sky miss indoors (no open sky): clamped by `energy` and shifted toward warm
        // room hue without brightening past clamped luminance (`dot(clamped, LUMA)`).
        let sky_miss = [0.2, 0.5, 4.0];
        let warm_room = [0.08, 0.05, 0.02];
        let indoor = clamp_alpha(sky_miss, warm_room, 1.0, 0.25, 0.0, 0.0);
        let top_in = dot_luma(warm_room);
        let naive_scale = top_in / energy(sky_miss);
        let naive_clamped_luma = dot_luma([sky_miss[0] * naive_scale, sky_miss[1] * naive_scale, sky_miss[2] * naive_scale]);
        assert!(dot_luma(indoor) <= naive_clamped_luma + 1e-6);
        assert!(indoor[0] > sky_miss[0] * naive_scale, "tint should warm toward room red");
        assert!(indoor[2] < sky_miss[2] * naive_scale, "tint should reduce sky blue spike");

        // Outdoors with trees silhouetted against open sky: `local_sky > 0` + `gs_alpha_sky = 1.0`
        // keeps sky radiance intact instead of clamping into 32x16 rectangular blocks.
        let tree_edge = clamp_alpha(sky_miss, warm_room, 1.0, 0.2, 0.15, 1.0);
        assert_eq!(tree_edge, sky_miss);
    }

    fn role_before(container: &[u8]) -> Option<Role> {
        let has = |name: &[u8]| container.windows(name.len()).any(|w| w == name);
        const NAME: &[u8] = b"CS_RayMiss_";
        let miss = container.windows(NAME.len() + 9).any(|w| {
            w.starts_with(NAME) && w[NAME.len()..NAME.len() + 8].iter().all(u8::is_ascii_hexdigit) && w[NAME.len() + 8] == b'_'
        });
        if has(b"CS_ScreenProbes_TemporalResolve") {
            Some(Role::Resolve)
        } else if has(b"CS_CacheScreenSpaceRadiance") {
            Some(Role::Radiance)
        } else if has(b"CS_AccumulateLocalLightInscatteringVolume") {
            Some(Role::Air)
        } else if has(b"CS_SpatialFilterAlpha") {
            Some(Role::Alpha)
        } else if miss {
            Some(Role::Miss)
        } else {
            None
        }
    }

    /// The one-pass scan answers as the old multi-pass scan did on random
    /// generated containers with names inserted, overlapping, cut short, or at the end.
    #[test]
    fn names_are_found_as_before() {
        const NAMES: [&[u8]; 9] = [
            b"CS_ScreenProbes_TemporalResolve",
            b"CS_CacheScreenSpaceRadiance",
            b"CS_AccumulateLocalLightInscatteringVolume",
            b"CS_SpatialFilterAlpha",
            b"CS_RayMiss_0123abCD_x",
            b"CS_RayMiss_0123abcg_x",
            b"CS_RayMiss_0123abcd",
            b"CS_",
            b"CS_CS_RayMiss_ffffffff_",
        ];
        let mut x = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for round in 0..20_000 {
            let len = (next() % 400) as usize;
            let mut c: Vec<u8> = (0..len).map(|_| b"CS_RayMis0aZ"[(next() % 12) as usize]).collect();
            for _ in 0..round % 4 {
                let name = NAMES[(next() % NAMES.len() as u64) as usize];
                let at = next() as usize % (c.len() + 1);
                c.splice(at..at, name.iter().copied());
            }
            if round % 7 == 0 {
                c.truncate(c.len().saturating_sub((next() % 5) as usize));
            }
            assert_eq!(role(&c), role_before(&c), "role of {:?}", String::from_utf8_lossy(&c));
        }
        assert_eq!(role(b""), None);
        assert_eq!(role(b"CS_RayMiss_0123abcd_"), Some(Role::Miss));
        assert_eq!(role(b"CS_RayMiss_0123abcd"), None);
        assert_eq!(role(b"..CS_RayMiss_00000000_..CS_CacheScreenSpaceRadiance"), Some(Role::Radiance));
    }

    /// The scans on 256 KiB of bytes that name nothing, before and now.
    #[test]
    #[ignore = "a measurement, not a check"]
    fn name_scans_time() {
        let mut x = 0x2545_f491_4f6c_dd1d_u64;
        let c: Vec<u8> = (0..256 << 10)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 24) as u8
            })
            .collect();
        let time = |f: &dyn Fn(&[u8]) -> bool| {
            let began = std::time::Instant::now();
            for _ in 0..100 {
                std::hint::black_box(f(std::hint::black_box(&c)));
            }
            began.elapsed().as_secs_f64() * 1e4
        };
        println!(
            "compute: {:.1} us before, {:.1} us now",
            time(&|c| role_before(c).is_some()),
            time(&|c| role(c).is_some()),
        );
    }

    #[test]
    fn rt_band_parses_and_bounds_diffuse_resolve_under_sw_rt() {
        assert_eq!(rt_band_from(None), None);
        assert_eq!(rt_band_from(Some("0")), None);
        let band = rt_band_from(Some("0.5, 2.0, 0.8")).expect("parses VICTORY_AMBIENT_RT");
        assert_eq!(band, Band { least: 0.5, most: 2.0, level: 0.8 });
        assert_eq!(rt_band_from(Some("0.7,1.5")), Some(Band { least: 0.7, most: 1.5, level: 0.8 }));
        assert_eq!(bounds_for(Some(band), true, 4.0), (0.5, 2.0));
        assert_eq!(bounds_for(Some(band), false, 4.0), (1.0, 4.0));
        assert_eq!(bounds_for(None, true, 4.0), (1.0, 4.0));

        let policy = RolePolicy {
            set: Set::Off,
            rt_band: Some(band),
            specular: Some(Specular { share: 1.0, sky: 0.0 }),
            air: 1.5,
            alpha: 1.0,
            kept: true,
            gathered: true,
            builder_runs: true,
            hwrt_active: false,
        };
        assert_eq!(role_decision(Role::Radiance, policy), RoleDecision::Run { level: 0.8, constant: 0.0 });
        assert_eq!(role_decision(Role::Resolve, policy), RoleDecision::Run { level: 0.8, constant: 0.0 });
        assert_eq!(role_decision(Role::Miss, policy), RoleDecision::Skip { note_miss_not_ready: false });
        assert_eq!(role_decision(Role::Air, policy), RoleDecision::Skip { note_miss_not_ready: false });
        assert_eq!(role_decision(Role::Alpha, policy), RoleDecision::Skip { note_miss_not_ready: false });
        assert_eq!(
            role_decision(Role::Resolve, RolePolicy { kept: false, ..policy }),
            RoleDecision::Skip { note_miss_not_ready: false }
        );
    }
}
