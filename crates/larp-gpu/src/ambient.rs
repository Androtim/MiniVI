//! A stand-in for the indirect light the title traces rays for.
//!
//! When hardware ray tracing is inactive (`!crate::rt::active()`, e.g.
//! `LARP_HW_RT=0` or a GPU without DXR 1.1) the title's rays find nothing. Its
//! program that resolves the diffuse light of its screen probes
//! (`CS_ScreenProbes_TemporalResolve_*`) then leaves the sky's light outdoors,
//! nothing indoors (walls are black where no lamp or sun reaches) and, in
//! blocks of the picture's tiles, what the probes' memory held. Right after
//! that program the light is raised to an estimate and bounded by a multiple of
//! it.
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
//! `LARP_AMBIENT`:
//! - unset: `0.8` when `!crate::rt::active()`.
//! - `0` or `off`: the title's own output.
//! - a number: that share of the estimate (`1`: all of it).
//! - `constant:<level>`: the constant, as beloooo's fork has it.
//!
//! `LARP_AMBIENT_SHADE=<strength>,<radius in metres>` sets the creases.
//! `LARP_AMBIENT_ONCE=1`: one bounce of the title's own light, without the
//! stand-in's light coming back to it ([`once`]).
//!
//! The air of a room is lit by the same probes: without rays they hold the
//! sky's light indoors too, a brown veil at sunset. `LARP_AMBIENT_AIR` bounds
//! what the air scatters by a multiple of the light around (`1.5` when unset).
//!
//! Transparent surfaces and particles take their light from a 32x16x64 volume
//! (`CS_SpatialFilterAlpha`): without rays it holds sky radiance everywhere,
//! turning indoor dust, smoke, and glass into white specks and pale haze.
//! `LARP_AMBIENT_ALPHA` bounds that volume as the air's (`1.0` when unset; ported
//! from `lobomfz/VIctory-xmem` PR #186 and `ReTerryDavis/ReVIctory` commit
//! `40b5f9c`, GPL-3.0).
//!
//! Reflections are traced too, at half the picture's size: rays the
//! title's screen-space march resolves (`CS_ResolveScreenSpace`) take the
//! light seen on screen; the others go to the structures, find nothing, and
//! `CS_RayMiss` gives each the sky's light from the sky's cube maps (in an
//! indoor scene: 10 to 30 against 0.01 to 0.1 for the room the eyes and
//! floors are in, and blue). `LARP_AMBIENT_SPECULAR` (`0.6,0.25` when unset)
//! puts in, right after that program, the same estimate taken along the
//! reflected direction ([`Role::Miss`]); the screen-space resolve that comes
//! next still writes what it found over it.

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
    /// 32x16x64 volume (`CS_SpatialFilterAlpha`, `LARP_AMBIENT_ALPHA`).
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
    if set.is_empty() {
        return Set::Estimate(0.8);
    }
    if set == "0" || set.eq_ignore_ascii_case("off") {
        return Set::Off;
    }
    let number = |t: &str| t.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0);
    match set.strip_prefix("constant:") {
        Some(level) => number(level).map_or(Set::Off, Set::Constant),
        None => number(set).map_or(Set::Off, Set::Estimate),
    }
}

fn set() -> Set {
    static SET: OnceLock<Set> = OnceLock::new();
    *SET.get_or_init(|| parse(&std::env::var("LARP_AMBIENT").unwrap_or_default()))
}

fn standin_enabled(set: Set, specular_on: bool, rt_active: bool) -> bool {
    !rt_active && (set != Set::Off || specular_on)
}

/// Whether a stand-in is on (for the diffuse light or for reflections).
pub(crate) fn on() -> bool {
    standin_enabled(set(), specular().is_some(), crate::rt::active())
}

/// `LARP_AMBIENT_SPECULAR=<share>[,<sky>]`: reflections whose rays found
/// nothing take `share` of the estimate along the reflected direction
/// instead of the sky's light; `sky` (0 to 1, 0 if not given) of them stays
/// the title's sky, made no brighter than the estimate. Unset: `0.6,0.25`;
/// `0` or `off`: the title's sky.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Specular {
    share: f32,
    sky: f32,
}

fn parse_specular(set: &str) -> Option<Specular> {
    let trimmed = set.trim();
    if trimmed.is_empty() {
        return Some(Specular { share: 0.6, sky: 0.25 });
    }
    if trimmed == "0" || trimmed.eq_ignore_ascii_case("off") {
        return None;
    }
    let mut parts = trimmed.split(',').map(|t| t.trim().parse::<f32>().ok().filter(|v| v.is_finite()));
    let share = parts.next().flatten().filter(|v| *v > 0.0)?;
    let sky = parts.next().flatten().map_or(0.0, |v| v.clamp(0.0, 1.0));
    Some(Specular { share, sky })
}

fn specular() -> Option<Specular> {
    static SET: OnceLock<Option<Specular>> = OnceLock::new();
    *SET.get_or_init(|| parse_specular(&std::env::var("LARP_AMBIENT_SPECULAR").unwrap_or_default()))
}

pub(crate) fn specular_on() -> bool {
    specular().is_some()
}

/// What the start-up line says of the stand-ins when ray tracing is off:
/// which of the two is on, and the switch that turns each off. The diffuse
/// one (`LARP_AMBIENT`) and the reflections' (`LARP_AMBIENT_SPECULAR`) are
/// switched apart, and one alone keeps stand-ins being made ([`on`]).
fn rt_off_note_for(diffuse: bool, specular: bool) -> &'static str {
    match (diffuse, specular) {
        (true, true) => "ambient fallback active; LARP_AMBIENT=0 and LARP_AMBIENT_SPECULAR=0 disable it",
        (true, false) => {
            "ambient fallback active, LARP_AMBIENT=0 disables; its reflections are off (LARP_AMBIENT_SPECULAR)"
        }
        (false, true) => {
            "ambient fallback off (LARP_AMBIENT) but for reflections, LARP_AMBIENT_SPECULAR=0 disables those"
        }
        (false, false) => "ambient fallback off (LARP_AMBIENT, LARP_AMBIENT_SPECULAR)",
    }
}

/// [`rt_off_note_for`] with this run's `LARP_AMBIENT` and `LARP_AMBIENT_SPECULAR`.
pub fn rt_off_note() -> &'static str {
    rt_off_note_for(set() != Set::Off, specular_on())
}

/// `LARP_AMBIENT_ONCE=1`: the estimate is one bounce of the light the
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
    *ON.get_or_init(|| std::env::var_os("LARP_AMBIENT_ONCE").is_some_and(|v| v == "1"))
}

/// `LARP_AMBIENT_FLOOR=<level>` (with `LARP_AMBIENT` a number): the estimate
/// of the diffuse light is at least that constant, shaded in creases as the
/// constant stand-in is. The estimate follows the light the visible surfaces
/// send out, which is direct light only: a dimly lit interior mostly lit by
/// bounced light gets almost none without a floor. Unset or `0`: no floor.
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
        std::env::var("LARP_AMBIENT_FLOOR")
            .ok()
            .map_or(0.0, |v| parse_floor(&v))
    })
}

/// The most the air scatters, as a multiple of the light around
/// (`LARP_AMBIENT_AIR=<multiple>`; unset: `1.5`; `0` or `off`: disabled).
fn parse_air(set: &str) -> f32 {
    let trimmed = set.trim();
    if trimmed.is_empty() {
        return 1.5;
    }
    if trimmed == "0" || trimmed.eq_ignore_ascii_case("off") {
        return 0.0;
    }
    trimmed
        .parse()
        .ok()
        .filter(|v: &f32| v.is_finite() && *v > 0.0)
        .unwrap_or(0.0)
}

fn air() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| parse_air(&std::env::var("LARP_AMBIENT_AIR").unwrap_or_default()))
}

/// Upper-bound multiple for transparent surfaces and particles in their
/// 32x16x64 volume (`LARP_AMBIENT_ALPHA=<multiple>`; unset or `on`: `1.0`,
/// `0` or `off`: disabled; [`Role::Alpha`]).
///
/// Ported from `lobomfz/VIctory-xmem` PR #186 (GPL-3.0).
fn alpha() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        let set = std::env::var("LARP_AMBIENT_ALPHA").unwrap_or_default();
        alpha_from(&set)
    })
}

/// [`alpha`] from its setting: a finite multiple over `0` (or unset/`on` -> `1`), else `0` (off).
fn alpha_from(set: &str) -> f32 {
    let trimmed = set.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("on") {
        return 1.0;
    }
    if trimmed == "0" || trimmed.eq_ignore_ascii_case("off") {
        return 0.0;
    }
    trimmed
        .parse()
        .ok()
        .filter(|v: &f32| v.is_finite() && *v > 0.0)
        .unwrap_or(0.0)
}

fn alpha_enabled(set: Set, alpha: f32, rt_active: bool) -> bool {
    matches!(set, Set::Estimate(_)) && alpha > 0.0 && !rt_active
}

/// Whether the alpha volume bound (`LARP_AMBIENT_ALPHA`) is enabled.
pub(crate) fn alpha_on() -> bool {
    alpha_enabled(set(), alpha(), crate::rt::active())
}

/// How many times the estimate the title's own ambient result may keep
/// (`LARP_AMBIENT_MOST=<multiple>`, `4.0` when unset).
fn parse_most(raw: &str) -> f32 {
    raw.trim()
        .parse::<f32>()
        .ok()
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(4.0)
}

fn most() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| parse_most(&std::env::var("LARP_AMBIENT_MOST").unwrap_or_default()))
}

/// Garbage probe filter level (`LARP_AMBIENT_FILTER=<level>`, `2.0` when unset):
/// `0` disables filtering, `1` filters magenta and neon green garbage probes,
/// `2` also filters bluer violet probes.
fn parse_filter(raw: &str) -> f32 {
    raw.trim()
        .parse::<f32>()
        .ok()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(2.0)
}

fn filter() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| parse_filter(&std::env::var("LARP_AMBIENT_FILTER").unwrap_or_default()))
}

/// How the slow mean of the light around follows the frames
/// (`LARP_AMBIENT_SETTLE=<time constant in ms>[,<jump factor>[,<fresh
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
        let raw = std::env::var("LARP_AMBIENT_SETTLE").unwrap_or_else(|_| "250,3".to_owned());
        let parsed = parse_settle(&raw)?;
        tracing::info!(
            ms = parsed.ms,
            jump = parsed.jump,
            fresh = parsed.fresh,
            "the stand-in's mean of the light around settles by the clock (LARP_AMBIENT_SETTLE)"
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
        let set = std::env::var("LARP_AMBIENT_SHADE").unwrap_or_default();
        for (to, v) in shade.iter_mut().zip(set.split(',')) {
            if let Ok(v) = v.trim().parse() {
                *to = v;
            }
        }
        shade
    })
}

fn parse_clean(raw: Option<&str>) -> bool {
    raw.map(str::trim) != Some("0")
}

/// Caps specular reflection stand-in luminance (`min(found, 1.5)`) via
/// `#define CLEAN` (default on; `LARP_AMBIENT_CLEAN=0` disables).
/// Ported from `HUAXIANs/VIctory-RTX` (`e49340b`, GPL-3.0).
fn clean_define() -> &'static str {
    static ON: OnceLock<bool> = OnceLock::new();
    if *ON.get_or_init(|| parse_clean(std::env::var("LARP_AMBIENT_CLEAN").ok().as_deref())) {
        "#define CLEAN\n"
    } else {
        ""
    }
}

fn parse_chroma_scrub(raw: Option<&str>) -> bool {
    raw.map(str::trim) != Some("0")
}

/// Chromatic probe-garbage scrub for reflections and diffuse resolves
/// (default on; `LARP_AMBIENT_CHROMA_SCRUB=0` disables): drops acid-green
/// and electric-cyan probe spikes alongside magenta/blue-violet garbage.
/// Ported from `HUAXIANs/VIctory-RTX` (`e49340b`, GPL-3.0).
fn chroma_scrub() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_chroma_scrub(std::env::var("LARP_AMBIENT_CHROMA_SCRUB").ok().as_deref()))
}

const WORDS: usize = 19;

const SOURCE: &str = r#"
// The depth range is volatile: keep and mean do not read depth and pass the
// image UAV handle in that table slot instead.
#define RS "RootConstants(num32BitConstants=19, b0), DescriptorTable(SRV(t0, flags=DESCRIPTORS_VOLATILE)), DescriptorTable(UAV(u0)), UAV(u1), UAV(u2)"
// Stencil-aware place/gather root signature (`t1`: scene stencil SRV).
// Adapted from `ReTerryDavis/ReVIctory` (`cac3d3c`, GPL-3.0).
#define RS_STENCIL "RootConstants(num32BitConstants=19, b0), DescriptorTable(SRV(t0, flags=DESCRIPTORS_VOLATILE)), DescriptorTable(SRV(t1, flags=DESCRIPTORS_VOLATILE)), DescriptorTable(UAV(u0)), UAV(u1), UAV(u2)"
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
    float filter; uint chroma_scrub; float least;
};
#ifndef BOUND
Texture2D<float> depth : register(t0);
#endif
// Cells: the light they send out (then, at CELLS, the slow mean), from
// CELLS + 1 on where they are (sign of `.w` encodes interior stencil when
// `place_stencil` runs), from SHARES on the share of the title's own light at
// each of the 25 places of a cell the keep reads (x; y: written), followed by
// `INT_MEAN_IDX` (`float4(slow_int, int_scale)`) and `INT_META_IDX`
// (`float4(has_int, int_frac, gscale, stencil_ready)`).
#define SHARES (2 * CELLS + 1)
#define INT_MEAN_IDX (SHARES + 25 * CELLS)
#define INT_META_IDX (SHARES + 25 * CELLS + 1)
RWStructuredBuffer<float4> cells : register(u1);
// Three a point: red, green and blue, each a mean and a direction.
RWStructuredBuffer<float4> points : register(u2);
static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);
// cos/sin(2.399963) for golden-angle spiral stepping without per-tap trig.
static const float CA = -0.7373688780783201;
static const float SA = 0.6754902942615237;

bool ok1(float x) {
    return !isnan(x) && !isinf(x);
}

bool ok3(float3 v) {
    return !any(isnan(v)) && !any(isinf(v));
}

// Effective brightness matching `LUMA` on neutral/warm hues while avoiding
// under-counting saturated blue/violet sky misses.
float energy(float3 c) {
    return max(dot(c, LUMA), 0.65 * max(c.r, max(c.g, c.b)));
}

bool is_sky_tinted(float3 c) {
    return c.b > 1.15 * max(c.r, c.g) && dot(c, LUMA) > 1e-5;
}

// Drops magenta, neon-green, electric blue/violet, and cyan probe-memory
// spikes controlled by `filter` and `chroma_scrub`.
float3 scrub_probe_chroma(float3 c) {
    if (filter > 0.5 && c.g < 0.5 * min(c.r, c.b) && max(c.r, c.b) > 0.02) c = 0.0;
    if (filter > 0.5 && c.g > 2.5 * max(c.r, c.b) && c.g > 0.02) c = 0.0;
    if (filter > 1.5 && c.b > 2.5 * c.g && c.b > c.r && c.b > 0.02) c = 0.0;
    if (filter > 0.5 && chroma_scrub != 0 && c.r < 0.35 * min(c.g, c.b) && max(c.g, c.b) > 0.02) c = 0.0;
    return c;
}

// Clamps extreme chromatic spikes on an indirect estimate `found` without
// darkening neutral or warm bounce.
float3 scrub_found_estimate(float3 c) {
    c = ok3(c) ? max(c, 0.0) : float3(0.0, 0.0, 0.0);
    if (filter > 0.5 && c.g < 0.5 * min(c.r, c.b) && max(c.r, c.b) > 0.02) {
        float cap_rb = max(c.g * 2.0, 0.02);
        c.r = min(c.r, cap_rb);
        c.b = min(c.b, cap_rb);
    }
    if (filter > 0.5 && c.g > 2.5 * max(c.r, c.b) && c.g > 0.02) {
        c.g = min(c.g, max(max(c.r, c.b) * 2.5, 0.02));
    }
    if (filter > 1.5 && c.b > 2.5 * c.g && c.b > c.r && c.b > 0.02) {
        c.b = min(c.b, max(max(c.r, c.g) * 2.5, 0.02));
    }
    if (filter > 0.5 && chroma_scrub != 0 && c.r < 0.35 * min(c.g, c.b) && max(c.g, c.b) > 0.02) {
        float cap_gb = max(c.r / 0.35, 0.02);
        c.g = min(c.g, cap_gb);
        c.b = min(c.b, cap_gb);
    }
    if (c.b > 2.5 * max(c.r, c.g) && c.b > 0.25) {
        c.b = max(max(c.r, c.g) * 2.5, 0.25);
    }
    return c;
}

// Warm/neutral interior room bounce floor from the interior-only temporal mean
// (falling back to global slow mean when no interior cells are present).
float3 room_bounce_base() {
    float4 im = cells[INT_MEAN_IDX];
    float3 slow_int = ok3(im.rgb) ? max(im.rgb, 0.0) : float3(0, 0, 0);
    float3 slow_glob = max(cells[CELLS].rgb, 0.0);
    float3 base = dot(slow_int, LUMA) > 1e-6 ? slow_int : slow_glob;
    float bl = dot(base, LUMA);
    if (base.b > 1.12 * max(base.r, base.g) && bl > 1e-5) {
        float3 neutral = float3(1.02, 0.99, 0.94) * bl;
        base = lerp(base, neutral, 0.65);
    }
    return max(base, float3(0.018, 0.017, 0.015));
}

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
        // Scrub raw untraced probe spikes and sanity-clamp residual blue/violet
        // excess before capping by `energy(c)` so saturated blue cannot poison cells.
        c = scrub_probe_chroma(c);
        if (c.b > 2.5 * max(c.r, c.g) && c.b > 0.25) {
            c.b = max(max(c.r, c.g) * 2.5, 0.25);
        }
        // Lamps and glints count, but not for everything.
        c /= max(1.0, energy(c) / 20.0);
        // Not the stand-in's own light, reflected (`once`).
        float4 share = cells[SHARES + (at.y * CX + at.x) * 25 + y * 5 + x];
        sum += once > 0.0 && share.y > 0.0 ? c * saturate(share.x) : c;
    }
    cells[at.y * CX + at.x] = float4(sum / 25.0, 1.0);
}
groupshared float4 mean_sum[64];
groupshared float4 mean_isum[64];
groupshared uint mean_icnt[64];
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void mean(uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    float3 s = 0.0;
    float wsum = 0.0;
    float3 isum = 0.0;
    float iwsum = 0.0;
    uint icnt = 0u;
    for (uint i = tid; i < CELLS; i += 64) {
        float3 c = cells[i].rgb;
        float4 prev_p = cells[CELLS + 1 + i];
        bool is_sky = prev_p.z > 900.0;
        bool is_int = prev_p.w < 0.0 && !is_sky;
        // Down-weight distant sky cells so a bright window never tints the room mean.
        float w = is_sky ? 0.05 : 1.0;
        s += c * w;
        wsum += w;
        if (is_int) {
            isum += c;
            iwsum += 1.0;
            icnt += 1u;
        }
    }
    mean_sum[tid] = float4(s, wsum);
    mean_isum[tid] = float4(isum, iwsum);
    mean_icnt[tid] = icnt;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 32; stride > 0; stride >>= 1) {
        if (tid < stride) {
            mean_sum[tid] += mean_sum[tid + stride];
            mean_isum[tid] += mean_isum[tid + stride];
            mean_icnt[tid] += mean_icnt[tid + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0) {
        float4 was = cells[CELLS];
        float3 now = mean_sum[0].rgb / max(mean_sum[0].a, 1.0);
        uint int_cnt = mean_icnt[0];
        bool in_room = int_cnt >= (CELLS / 8u);
        // (`jump` > 0: a change of more than that factor either way is
        // followed at once, as a new room is.)
        float a = max(dot(now, LUMA), 1e-5), b = max(dot(was.rgb, LUMA), 1e-5);
        float eff_jump = in_room && jump > 0.0 ? max(jump, 12.0) : jump;
        bool jumped = eff_jump > 0.0 && max(a / b, b / a) > eff_jump;
        // Its fourth part: seconds since the light around last jumped (from
        // 0.001; 0: nothing kept yet).
        float age = was.a > 0.0 && !jumped ? was.a + dt : 0.001;
        float3 slow = was.a > 0.0 ? lerp(was.rgb, now, jumped ? 1.0 : follow) : now;
        cells[CELLS] = float4(slow, age);
        float gscale = min(1.0, max(dot(slow, LUMA), 1e-9) / a);
        if (in_room) gscale = max(gscale, 0.35);

        // Separate interior-only temporal mean so rotating toward or away
        // from bright exterior windows does not collapse indoor bounce.
        float4 prev_im = cells[INT_MEAN_IDX];
        float3 prev_rgb = ok3(prev_im.rgb) ? max(prev_im.rgb, 0.0) : float3(0, 0, 0);
        float prev_il = dot(prev_rgb, LUMA);
        float step_dt = clamp(dt > 0.0 ? dt : 0.016, 0.001, 0.1);
        float3 slow_int = prev_rgb;
        float int_scale = 1.0;
        if (int_cnt >= 64u) {
            float3 now_int = mean_isum[0].rgb / max(mean_isum[0].a, 1.0);
            float ai = max(dot(now_int, LUMA), 1e-5);
            float bi = max(prev_il, 1e-5);
            bool init_int = prev_il <= 1e-6;
            bool cut_int = !init_int && max(ai / bi, bi / ai) > 16.0;
            float tau = ai > bi ? 0.45 : 2.0;
            float alpha_i = (init_int || cut_int) ? 1.0 : saturate(1.0 - exp(-step_dt / tau));
            slow_int = lerp(prev_rgb, now_int, alpha_i);
            int_scale = clamp(max(dot(slow_int, LUMA), 1e-5) / ai, 0.55, 1.45);
        } else {
            float3 seed = min(now, 0.35);
            float alpha_o = prev_il <= 1e-6 ? 1.0 : saturate(1.0 - exp(-step_dt / 1.5));
            slow_int = lerp(prev_rgb, seed, alpha_o);
            int_scale = 1.0;
        }
        cells[INT_MEAN_IDX] = float4(slow_int, int_scale);
        float stencil_ready = cells[INT_META_IDX].w;
        cells[INT_META_IDX] = float4(
            int_cnt >= 64u ? 1.0 : 0.0,
            float(int_cnt) / float(CELLS),
            gscale,
            stencil_ready
        );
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
    if (at.x == 0u && at.y == 0u) {
        cells[INT_META_IDX].w = 0.0;
    }
}
#endif

#ifdef PLACE_STENCIL
// Stencil-aware `place` (64x36): encodes interior stencil bit (`& 8u`) into
// the sign of `cells[CELLS + 1 + i].w` (`-(z^2)` for interior, `+(z^2)` for
// exterior/sky) so `mean`, `gather_stencil`, `bound_alpha`, and `clear_air`
// separate interior rooms from bright exterior/sky regions.
// Adapted from `ReTerryDavis/ReVIctory` (`cac3d3c`, GPL-3.0).
Texture2D<uint2> stencil_tex : register(t1);
[RootSignature(RS_STENCIL)]
[numthreads(8, 4, 1)]
void place_stencil(uint3 at : SV_DispatchThreadID) {
    if (at.x >= CX || at.y >= CY) return;
    float2 size = float2(width, height);
    int2 max_p = int2(width - 1, height - 1);
    float2 inv_size = 1.0 / size;
    float tan_x = tan_y * size.x * inv_size.y;
    float2 cell = size / float2(CX, CY);
    int2 center = clamp(int2((float2(at.xy) + 0.5) * cell), int2(0, 0), max_p);
    float3 p = seen_fast(center, max_p, inv_size, tan_x);
    bool is_int = false;
    if (p.z < 900.0) {
        uint hits = 0u;
        for (uint k = 0u; k < 4u; k++) {
            int2 q = clamp(int2((float2(at.xy) + float2(k & 1u, k >> 1u) * 0.5 + 0.25) * cell), int2(0, 0), max_p);
            if ((stencil_tex.Load(int3(q, 0)).g & 8u) != 0u) hits += 1u;
        }
        is_int = hits >= 2u;
    }
    float zz = p.z * p.z;
    cells[CELLS + 1 + at.y * CX + at.x] = float4(p, is_int ? -zz : zz);
    if (at.x == 0u && at.y == 0u) {
        cells[INT_META_IDX].w = 1.0;
    }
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
            float inv_dr = rcp(dd + r2);
            bool is_sky = c.z > 900.0;
            float w_raw = abs(c.w) * inv_dr;
            float w = is_sky ? (w_raw * 0.04) : w_raw;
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

#ifdef GATHER_STENCIL
// Stencil-aware 160x90 directional SH gather: keeps interior probes anchored
// to interior surfaces and bounded warm window portals so exterior surfaces
// seen through openings do not cause indoor brightness swings.
// Adapted from `ReTerryDavis/ReVIctory` (`cac3d3c`, GPL-3.0).
Texture2D<uint2> stencil_tex : register(t1);
groupshared float4 gs_pos[64];
groupshared float3 gs_lit[64];
groupshared float gs_gscale;
groupshared float gs_gint_scale;
groupshared float3 gs_gint_base;
groupshared float gs_gint_base_l;
[RootSignature(RS_STENCIL)]
[numthreads(8, 8, 1)]
void gather_stencil(uint3 at : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.y * 8 + gtid.x;
    if (tid == 0u) {
        float sc = cells[INT_META_IDX].z;
        gs_gscale = (ok1(sc) && sc > 0.0 && sc <= 1.0) ? sc : 1.0;
        float isc = cells[INT_MEAN_IDX].w;
        gs_gint_scale = (ok1(isc) && isc >= 0.4 && isc <= 2.0) ? isc : 1.0;
        gs_gint_base = room_bounce_base();
        gs_gint_base_l = max(dot(gs_gint_base, LUMA), 0.02);
    }
    bool active = at.x < PX && at.y < PY;
    uint2 safe_at = min(at.xy, uint2(PX - 1, PY - 1));
    float2 size = float2(width, height);
    int2 max_p = int2(width - 1, height - 1);
    float2 inv_size = 1.0 / size;
    float tan_x = tan_y * size.x * inv_size.y;
    int2 center = clamp(int2((float2(safe_at) + 0.5) * size / float2(PX, PY)), int2(0, 0), max_p);
    float3 p = seen_fast(center, max_p, inv_size, tan_x);
    bool p_int = active && p.z < 900.0 && ((stencil_tex.Load(int3(center, 0)).g & 8u) != 0u);
    float r2 = 0.25 + 0.0025 * p.z * p.z;
    float r2q = 0.25 * r2;
    float whole = 0;
    float3 toward = 0, light = 0, red = 0, green = 0, blue = 0;
    GroupMemoryBarrierWithGroupSync();
    float ext_cap = max(3.5 * gs_gint_base_l, 0.45);
    for (uint base = 0; base < CELLS; base += 64) {
        gs_pos[tid] = cells[CELLS + 1 + base + tid];
        gs_lit[tid] = cells[base + tid].rgb;
        GroupMemoryBarrierWithGroupSync();
        if (active) {
            [unroll(8)] for (uint j = 0; j < 64; j++) {
                float4 c = gs_pos[j];
                float3 L = gs_lit[j];
                float3 d = c.xyz - p;
                float dd = dot(d, d);
                float inv_dr = rcp(dd + r2);
                bool is_sky = c.z > 900.0;
                bool cell_int = (c.w < 0.0) && !is_sky;
                float cw = abs(c.w);
                float w_raw = cw * inv_dr;
                float w = w_raw;
                if (p_int) {
                    if (is_sky) {
                        w = w_raw * 0.02;
                    } else if (!cell_int) {
                        w = min(cw, 25.0) * inv_dr * 0.12;
                        float ll = energy(L);
                        if (ll > ext_cap) {
                            L *= ext_cap / max(ll, 1e-6);
                        }
                        if (is_sky_tinted(L)) {
                            float l_luma = dot(L, LUMA);
                            L = lerp(L, float3(1.02, 0.99, 0.94) * l_luma, 0.60);
                        }
                    }
                } else if (is_sky) {
                    w = w_raw * 0.04;
                }
                float3 dir = d * rsqrt(dd + r2q);
                whole += w;
                toward += w * dir;
                light += w * L;
                red += w * L.r * dir;
                green += w * L.g * dir;
                blue += w * L.b * dir;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (active) {
        float scale = p_int ? gs_gint_scale : gs_gscale;
        whole = max(whole, 1e-6);
        toward /= whole;
        whole /= scale;
        light /= whole;
        if (p_int) {
            light = max(light, gs_gint_base * 0.50);
        }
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
// window the air outside may be as bright as the sky is). When interior
// stencil is active, leave exterior/underwater froxels untouched and blend
// smoothly across doorway edges (`ReTerryDavis/ReVIctory` `cac3d3c`, GPL-3.0).
[RootSignature(RS)]
[numthreads(8, 8, 2)]
void clear_air(uint3 at : SV_DispatchThreadID) {
    uint w, h, d;
    scattered.GetDimensions(w, h, d);
    if (at.x >= w || at.y >= h || at.z >= d) return;
    float3 c = scattered[at];
    if (any(isnan(c)) || any(isinf(c))) {
        scattered[at] = 0.0;
        return;
    }
    c = max(c, 0.0);
    float has = energy(c);
    if (has <= 0.0) return;

    float2 uv = (float2(at.xy) + 0.5) / float2(w, h);
    bool has_st = cells[INT_META_IDX].w > 0.5;
    float int_w = 1.0;
    if (has_st) {
        int2 c0 = int2(round(uv * float2(CX, CY) - 0.5));
        float int_acc = 0.0, tot_w = 0.0;
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                int2 cell = clamp(c0 + int2(dx, dy), int2(0, 0), int2(CX, CY) - 1);
                float wt = (dx == 0 && dy == 0) ? 2.0 : ((dx == 0 || dy == 0) ? 1.0 : 0.5);
                float4 cp = cells[CELLS + 1 + uint(cell.y * CX + cell.x)];
                if (cp.w < 0.0 && cp.z <= 900.0) {
                    int_acc += wt;
                }
                tot_w += wt;
            }
        }
        float col_int = int_acc / max(tot_w, 1.0);
        int_w = smoothstep(0.25, 0.65, col_int);
        if (int_w <= 0.0) return;
    }
    uint2 q = min(uint2(uv * float2(PX, PY)), uint2(PX - 1, PY - 1));
    uint at0 = (q.y * PX + q.x) * 3;
    float3 seen_there = float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
    seen_there = ok3(seen_there) ? max(seen_there, 0.0) : float3(0.0, 0.0, 0.0);
    float seen_luma = max(dot(seen_there, LUMA), 0.0);
    float3 room_base = room_bounce_base();
    float base_luma = max(dot(room_base, LUMA), 1e-5);
    float3 cells_rgb = ok3(cells[CELLS].rgb) ? max(cells[CELLS].rgb, 0.0) : float3(0.0, 0.0, 0.0);
    float3 ref_rgb = has_st ? room_base : cells_rgb;
    float cells_luma = max(dot(ref_rgb, LUMA), 0.0);
    float room = min(cells_luma, seen_luma);
    float far = float(at.z) / float(d);
    float cap = air * lerp(room, seen_luma, far);
    if (has > cap || (has_st && is_sky_tinted(c) && has > base_luma * 1.15)) {
        float scale = min(cap / max(has, 1e-6), 1.0);
        float3 clamped = c * scale;
        if (has_st || cells_luma > 1e-5) {
            float3 tint_ref = has_st ? room_base : ref_rgb;
            float tint_luma = has_st ? base_luma : cells_luma;
            float target_luma = min(cap, max(dot(clamped, LUMA), 0.0));
            float3 room_tint = tint_ref * (target_luma / tint_luma);
            float tint_w = (has_st && is_sky_tinted(c)) ? 0.90 : saturate(1.0 - scale);
            clamped = lerp(clamped, room_tint, tint_w);
        }
        scattered[at] = lerp(c, clamped, int_w);
    }
}
#endif

#ifdef ALPHA
RWTexture3D<float3> alpha_light : register(u0);
groupshared uint gs_sky_cells[64];
groupshared float gs_alpha_sky;

// Bound transparent surfaces and particles in their 32x16x64 volume
// (`CS_SpatialFilterAlpha`): without RT structures, missed rays fill indoor
// dust/smoke/glass with bright blue sky radiance (`LARP_AMBIENT_ALPHA`).
// When interior stencil is active, leave exterior/underwater/sky froxels
// untouched to prevent 32x16 blocky artifacts and blend smoothly across
// doorway edges. Ported from `lobomfz/VIctory-xmem` PR #186 +
// `ReTerryDavis/ReVIctory` `40b5f9c` & `cac3d3c` (GPL-3.0).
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

    float2 uv = (float2(at.xy) + 0.5) / float2(w, h);
    bool has_st = cells[INT_META_IDX].w > 0.5;

    // Sample 3x3 cell neighborhood for both sky visibility and interior stencil fraction.
    float2 cg = uv * float2(CX, CY) - 0.5;
    int2 c0 = int2(round(cg));
    float sky_w = 0.0, int_acc = 0.0, tot_w = 0.0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            int2 cell = clamp(c0 + int2(dx, dy), int2(0, 0), int2(CX, CY) - 1);
            float wt = (dx == 0 && dy == 0) ? 2.0 : ((dx == 0 || dy == 0) ? 1.0 : 0.5);
            float4 cp = cells[CELLS + 1 + uint(cell.y * CX + cell.x)];
            if (cp.z > 900.0) {
                sky_w += wt;
            } else if (cp.w < 0.0) {
                int_acc += wt;
            }
            tot_w += wt;
        }
    }
    float local_sky = sky_w / max(tot_w, 1.0);
    float col_int = has_st ? (int_acc / max(tot_w, 1.0)) : 0.0;
    float int_w = has_st ? smoothstep(0.25, 0.65, col_int) : 0.0;
    if (has_st && int_w <= 0.0) return;

    float2 g = uv * float2(PX, PY) - 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float3 seen_there = 0;
    for (int k = 0; k < 4; k++) {
        int2 pt = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX, PY) - 1);
        float bw = (k & 1 ? f.x : 1.0 - f.x) * (k >> 1 ? f.y : 1.0 - f.y);
        uint at0 = uint(pt.y * PX + pt.x) * 3u;
        seen_there += bw * float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
    }

    float far = (float(at.z) + 0.5) / float(d);
    if (has_st) {
        float3 est = lerp(room_bounce_base(), seen_there, far * 0.7);
        float est_luma = max(dot(est, LUMA), 1e-5);
        float cap = max(air * est_luma, 0.04);
        float top = lerp(cap, max(has, cap), local_sky * far * 0.5);
        if (has > top || (is_sky_tinted(c) && has > est_luma * 1.15)) {
            float scale = min(top / max(has, 1e-6), 1.0);
            float3 clamped = c * scale;
            float target_luma = min(top, max(dot(clamped, LUMA), 0.0));
            float3 room_tint = est * (target_luma / est_luma);
            float tint_w = is_sky_tinted(c) ? 0.90 : saturate(1.0 - scale);
            float3 out_c = lerp(clamped, room_tint, tint_w);
            alpha_light[at] = lerp(c, out_c, int_w);
        }
        return;
    }

    // Fallback when interior stencil is unavailable: keep sky/foliage froxels untouched.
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
#ifdef CLEAN
    found = min(found, 1.5);
#endif
    float3 was = reflected[at.xy];
    was = any(isnan(was)) || any(isinf(was)) ? 0.0 : max(was, 0.0);
    // Drop magenta/violet/blue/chromatic probe garbage before mixing sky reflections
    // so specular reflections never tint surfaces green or purple.
    if (filter > 0.5 && was.g < 0.5 * min(was.r, was.b) && max(was.r, was.b) > 0.02) was = 0.0;
    if (filter > 1.5 && was.b > 2.5 * was.g && was.b > was.r && was.b > 0.02) was = 0.0;
    if (chroma_scrub != 0) {
        if (was.g > 2.5 * max(was.r, was.b) && was.g > 0.02) was = 0.0;
        if (was.r < 0.35 * min(was.g, was.b) && max(was.g, was.b) > 0.02) was = 0.0;
    }
    float has = dot(was, LUMA);
    was *= min(1.0, dot(found, LUMA) / max(has, 1e-6));
    reflected[at.xy] = lerp(found, was, constant);
}
#endif

#ifdef BOUND
#define RS_BOUND "RootConstants(num32BitConstants=19, b0), DescriptorTable(UAV(u0)), UAV(u1), UAV(u2)"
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
#ifdef CLEAN
    found = min(found, 1.5);
#endif
    float3 was = reflected[at.xy];
    was = any(isnan(was)) || any(isinf(was)) ? 0.0 : max(was, 0.0);
    if (filter > 0.5 && was.g < 0.5 * min(was.r, was.b) && max(was.r, was.b) > 0.02) was = 0.0;
    if (filter > 1.5 && was.b > 2.5 * was.g && was.b > was.r && was.b > 0.02) was = 0.0;
    if (chroma_scrub != 0) {
        if (was.g > 2.5 * max(was.r, was.b) && was.g > 0.02) was = 0.0;
        if (was.r < 0.35 * min(was.g, was.b) && max(was.g, was.b) > 0.02) was = 0.0;
    }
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
    float d_raw = depth.Load(int3(clamp(p, int2(0, 0), max_p), 0));
    // Skip only true sky (`d <= 0.0` in reversed-Z); distant geometry (`c.z > 900.0`)
    // skips neighbor/AO sampling below while still running the scrub/clamp on `light[p]`.
    if (!ok1(d_raw) || d_raw <= 0.0) {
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
    float z_raw = min(near / max(d_raw, 1e-7), 1000.0);
    float2 ndc_p = (float2(p) + 0.5) * inv_size * 2.0 - 1.0;
    float3 c = float3(ndc_p.x * tan_x * z_raw, -ndc_p.y * tan_y * z_raw, z_raw);
    float3 n = float3(0.0, 0.0, -1.0);
    // How open it is (as in beloooo's cd9f78ce).
    float open = 1.0;
    float noise = frac(52.9829189 * frac(dot(float2(p), float2(0.06711056, 0.00583715))));
    if (c.z <= 900.0) {
        float3 l = seen_fast(p + int2(-1, 0), max_p, inv_size, tan_x), r = seen_fast(p + int2(1, 0), max_p, inv_size, tan_x);
        float3 u = seen_fast(p + int2(0, -1), max_p, inv_size, tan_x), d = seen_fast(p + int2(0, 1), max_p, inv_size, tan_x);
        float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
        float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;
        n = normalize(cross(dy, dx) + float3(0, 0, -1e-9));
        if (dot(n, c) > 0.0) n = -n;
        float px = min(radius * size.y / (2.0 * tan_y * c.z), 128.0);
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
    }
    float3 found;
    if (constant > 0.0) {
        found = float3(1.0, 0.98, 0.94) * constant * open;
        if (level <= 0.0) {
            light[p] = pack(found);
            return;
        }
        // Frame-1 fallback before `Role::Radiance` has populated `cells`/`points`:
        // keep scrubbing/clamping `was` against the neutral fallback `found`.
        found = max(found, float3(1.0, 0.98, 0.94) * fill * open);
    } else {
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
        found = scrub_found_estimate(found);
        // At least the floor (`LARP_AMBIENT_FLOOR`), shaded in creases as the rest.
        found = max(found, float3(1.0, 0.98, 0.94) * fill * open);
    }
    float3 was = unpack(light[p]);
    was = ((asuint(was) & 0x7f800000u) == 0x7f800000u) ? 0.0 : max(was, 0.0);
    // Magenta/violet, neon green, electric blue, and cyan garbage the probes'
    // memory held: dropped before bounding by `energy(...)`.
    was = scrub_probe_chroma(was);
    // What the program left counts as far as it can be true: the sky's light
    // outdoors, not the blocks of other memory.
    // For `fresh` seconds after the light around jumped (a new room) the
    // title's leftover counts for no more than the estimate, then up to
    // `most` times it again: its history holds the place before.
    float bound = fresh > 0.0 ? lerp(1.0, most, saturate(cells[CELLS].a / fresh)) : most;
    float top = max(energy(found) * bound, 1e-6);
    float has = energy(was);
#ifdef RAISE_OUTLIERS
    float predicted = max(energy(found), 1e-6);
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
            float share = energy(was) / max(energy(now), 1e-6);
            cells[SHARES + (cell.y * CX + cell.x) * 25 + k.y * 5 + k.x] = float4(share, 1.0, 0.0, 0.0);
        }
    }
}
#endif
"#;

/// Bytes of the cells' buffer and of the points'.
const CELLS: u64 = 64 * 36;
const CELL_BYTES: u64 = (2 * CELLS + 1 + 25 * CELLS + 2) * 16;
const POINT_BYTES: u64 = 160 * 90 * 48;

struct Pass {
    root: ID3D12RootSignature,
    keep: ID3D12PipelineState,
    mean: ID3D12PipelineState,
    place: ID3D12PipelineState,
    gather: ID3D12PipelineState,
    /// Optional stencil-aware `(root, place_stencil, gather_stencil)` passes.
    stencil: Option<(ID3D12RootSignature, ID3D12PipelineState, ID3D12PipelineState)>,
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
    let clean = clean_define();
    let mut root: Option<ID3D12RootSignature> = None;
    let mut pipeline = |part: &str, entry| -> windows::core::Result<ID3D12PipelineState> {
        let code = crate::host::compile(&format!("#define {part}\n{clean}{SOURCE}"), entry, s!("cs_5_1"))?;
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
    let raise_untraced_outliers = if std::env::var_os("LARP_AMBIENT_PROBE_OUTLIERS").is_some_and(|v| v == "1") {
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
        let code = crate::host::compile(&format!("#define BOUND\n{clean}{SOURCE}"), s!("bound_light"), s!("cs_5_1"))?;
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
    let stencil = (|| -> windows::core::Result<(ID3D12RootSignature, ID3D12PipelineState, ID3D12PipelineState)> {
        let place_code =
            crate::host::compile(&format!("#define PLACE_STENCIL\n{clean}{SOURCE}"), s!("place_stencil"), s!("cs_5_1"))?;
        let gather_code = crate::host::compile(
            &format!("#define GATHER_STENCIL\n{clean}{SOURCE}"),
            s!("gather_stencil"),
            s!("cs_5_1"),
        )?;
        // SAFETY: the root signature is embedded in the compiled shaders; plain creations.
        unsafe {
            let st_root: ID3D12RootSignature = device.CreateRootSignature(0, &place_code)?;
            let place_pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&st_root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: place_code.as_ptr().cast(),
                    BytecodeLength: place_code.len(),
                },
                ..Default::default()
            })?;
            let gather_pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&st_root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: gather_code.as_ptr().cast(),
                    BytecodeLength: gather_code.len(),
                },
                ..Default::default()
            })?;
            Ok((st_root, place_pso, gather_pso))
        }
    })()
    .inspect_err(|e| tracing::warn!(error = %e, "stencil-aware ambient passes unavailable; falling back"))
    .ok();
    let made = |bytes| buffer(bytes).ok_or_else(windows::core::Error::empty);
    Ok(Pass {
        root: root.ok_or_else(windows::core::Error::empty)?,
        keep,
        mean,
        place,
        gather,
        stencil,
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
        make(&host.device, |bytes| host.uav_buffer(crate::hostmem::Pool::Bind, bytes))
            .inspect_err(|e| tracing::warn!(error = %e, "no stand-in for the indirect light"))
            .ok()
    })
    .as_ref()
}

/// Whether the light of a frame has been kept: the estimate has something
/// to begin with.
static KEPT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether screen points have been gathered at least once (`Role::Alpha`).
static GATHERED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Frame index on which `place` + `gather` last populated `cells`/`points`
/// (`u64::MAX` before the first gather). Prevents `Role::Miss` and `without_depth`
/// from reading stale or uninitialized screen points when `Role::Resolve` did not
/// run on the current frame.
static GATHERED_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);

fn parse_bound(set: Option<&str>) -> bool {
    set.map(str::trim) != Some("0")
}

/// Enables the reflections fallback when a miss dispatch has no scene depth
/// (default on; `LARP_AMBIENT_SPECULAR_BOUND=0` disables).
fn bound_asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_bound(std::env::var("LARP_AMBIENT_SPECULAR_BOUND").ok().as_deref()))
}

/// What the passes read and write, as views in the heap the list has set.
pub(crate) struct Views {
    /// The image the title's program just wrote.
    pub(crate) image: D3D12_GPU_DESCRIPTOR_HANDLE,
    /// The scene's depth, for [`Role::Resolve`].
    pub(crate) depth: D3D12_GPU_DESCRIPTOR_HANDLE,
    /// Optional scene stencil plane (`Texture2D<uint2>`) matching `depth_size`.
    pub(crate) stencil: Option<D3D12_GPU_DESCRIPTOR_HANDLE>,
    /// The size of the image, and how many slices it has.
    pub(crate) size: [u32; 2],
    pub(crate) slices: u32,
    /// The size of the depth (the image's but for [`Role::Miss`]).
    pub(crate) depth_size: [u32; 2],
    /// Root `(slot, table_offset_dwords)` of the bound image UAV.
    pub(crate) image_at: (u8, u32),
    /// Root `(slot, table_offset_dwords)` of the bound depth SRV.
    pub(crate) depth_at: (u8, u32),
    /// Root `(slot, table_offset_dwords)` of the bound stencil SRV when resolved.
    pub(crate) stencil_at: Option<(u8, u32)>,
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
            let frame = crate::queue::presented();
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
        "a stand-in for reflections (LARP_AMBIENT_SPECULAR={share},{sky}) in the last {:.0} s: \
         {} frames, {} dispatches of CS_RayMiss followed (surfaces: {}), each by an estimate along \
         the reflected direction put in right after it (before CS_ResolveScreenSpace); {} of water or the alpha layer \
         and {} before a frame's light was kept left as the title had them; {} without depth \
         given room ambient instead (LARP_AMBIENT_SPECULAR_BOUND=0 disables: now {})",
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
/// image without a usable scene depth (default on; `LARP_AMBIENT_SPECULAR_BOUND=0` disables).
pub(crate) fn without_depth(list: &HostList, image: D3D12_GPU_DESCRIPTOR_HANDLE, size: [u32; 2]) -> bool {
    use std::sync::atomic::Ordering;
    if crate::rt::active() {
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
            "a stand-in for reflections without the scene's depth (LARP_AMBIENT_SPECULAR_BOUND=0 disables)"
        );
    });
    list.keep(&pass.cells);
    list.keep(&pass.points);
    let gathered = if gathered_points_fresh(GATHERED_FRAME.load(Ordering::Relaxed), crate::queue::presented()) {
        1.0f32
    } else {
        0.0
    };
    let mut words = [0u32; WORDS];
    for (to, v) in words.iter_mut().zip([share, sky, gathered]) {
        *to = v.to_bits();
    }
    words[16] = filter().to_bits();
    words[17] = u32::from(chroma_scrub());
    let l = &list.list;
    crate::barriers::compute_uav_sync(list);
    // SAFETY: an open list with the view heap set; image is already in UAV state
    // and RS_BOUND matches bound_light's UAV/root-UAV slots with no unused SRV table.
    unsafe {
        l.SetComputeRootSignature(bound_root);
        l.SetComputeRoot32BitConstants(0, WORDS as u32, words.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, image);
        l.SetComputeRootUnorderedAccessView(2, pass.cells.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(3, pass.points.GetGPUVirtualAddress());
        l.SetPipelineState(bound_pso);
        l.Dispatch(size[0].div_ceil(8), size[1].div_ceil(8), 1);
    }
    crate::barriers::compute_uav_sync(list);
    true
}

/// Whether `points` holds a recent gather (current or immediately preceding
/// frame) safe for `bound_light` (`without_depth`) instead of falling back to
/// `cells[CELLS].rgb`.
fn gathered_points_fresh(gathered_frame: u64, current_frame: u64) -> bool {
    gathered_frame != u64::MAX && current_frame.saturating_sub(gathered_frame) <= 1
}

/// Whether `Role::Miss` must run `place` + `gather` before `reflect_light`.
///
/// In `Set::Estimate` mode, reuses `cells`/`points` gathered on the current or
/// immediately preceding frame ([`gathered_points_fresh`]), matching the
/// per-frame dispatch order (`Air -> Radiance -> Miss -> Alpha -> Resolve`)
/// without running non-stencil `place` right before `Role::Alpha`. If
/// `Role::Resolve` was skipped for more than one frame, has never run, or
/// ambient is not in `Set::Estimate` mode, `Role::Miss` refreshes
/// `cells`/`points` so `reflect_light` never reads stale or uninitialized buffers.
fn miss_needs_gather(set: Set, gathered_frame: u64, current_frame: u64) -> bool {
    !(matches!(set, Set::Estimate(_)) && gathered_points_fresh(gathered_frame, current_frame))
}

#[derive(Clone, Copy)]
struct RolePolicy {
    set: Set,
    specular: Option<Specular>,
    air: f32,
    alpha: f32,
    kept: bool,
    gathered: bool,
    rt_active: bool,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum RoleDecision {
    Run { level: f32, constant: f32 },
    Skip { note_miss_not_ready: bool },
}

const MAX_ROLE_LOGS: u32 = 5;

fn role_index(role: Role) -> usize {
    match role {
        Role::Resolve => 0,
        Role::Radiance => 1,
        Role::Air => 2,
        Role::Alpha => 3,
        Role::Miss => 4,
    }
}

fn take_role_log_slot(counts: &[std::sync::atomic::AtomicU32; 5], role: Role) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let slot = &counts[role_index(role)];
    slot.fetch_update(Relaxed, Relaxed, |n| (n < MAX_ROLE_LOGS).then_some(n + 1))
        .is_ok()
}

fn role_decision(role: Role, policy: RolePolicy) -> RoleDecision {
    if !standin_enabled(policy.set, policy.specular.is_some(), policy.rt_active) {
        return RoleDecision::Skip {
            note_miss_not_ready: false,
        };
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
    if role == Role::Resolve && constant == 0.0 && !policy.kept {
        // Frame-1 parallel-recording race: `Role::Resolve` may record before
        // `Role::Radiance` has kept any frame. Run `raise` with a neutral
        // fallback `constant > 0` and `level > 0` so `place`/`gather` stay
        // skipped while raw untraced probe garbage in `light[p]` is scrubbed.
        let fallback = (level * 0.2).clamp(1e-4, 0.25);
        return RoleDecision::Run {
            level,
            constant: fallback,
        };
    }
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
    let rt_active = crate::rt::active();
    let (level, constant) = match role_decision(
        role,
        RolePolicy {
            set: set(),
            specular: specular(),
            air: air(),
            alpha: alpha(),
            kept: KEPT.load(Ordering::Relaxed),
            gathered: GATHERED.load(Ordering::Relaxed),
            rt_active,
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
    static SAID: [std::sync::atomic::AtomicU32; 5] = [const { std::sync::atomic::AtomicU32::new(0) }; 5];
    if take_role_log_slot(&SAID, role) {
        tracing::info!(
            ?role,
            size = ?views.size,
            depth_size = ?views.depth_size,
            stencil = views.stencil.is_some(),
            image_slot = ?views.image_at,
            depth_slot = ?views.depth_at,
            stencil_slot = ?views.stencil_at,
            level,
            constant,
            "a stand-in for the indirect light"
        );
    }
    list.keep(&pass.cells);
    list.keep(&pass.points);
    let [strength, radius] = shade();
    let floats = [level, constant, strength, radius, 0.1, 0.45];
    let mut words = [0u32; WORDS];
    for (to, v) in words.iter_mut().zip(floats) {
        *to = v.to_bits();
    }
    words[6] = views.depth_size[0];
    words[7] = views.depth_size[1];
    words[8] = follow(role).to_bits();
    words[9] = most().to_bits();
    words[10] = if role == Role::Alpha { alpha() } else { air() }.to_bits();
    words[11] = if once() { 1.0f32 } else { 0.0 }.to_bits();
    words[12] = settle().map_or(0.0, |s| s.jump).to_bits();
    words[13] = settle().map_or(0.0, |s| s.fresh).to_bits();
    words[14] = (frame_ms(role) / 1000.0).to_bits();
    if role == Role::Resolve {
        words[15] = floor().to_bits();
    }
    words[16] = filter().to_bits();
    words[17] = u32::from(chroma_scrub());
    words[18] = 1.0f32.to_bits();
    let l = &list.list;
    crate::barriers::compute_uav_sync(list);
    // SAFETY: an open list with the heap of the views set; the title's
    // program has just used both views, so their textures are in the states
    // these views need; buffers the list keeps.
    unsafe {
        l.SetComputeRootSignature(&pass.root);
        l.SetComputeRoot32BitConstants(0, WORDS as u32, words.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, views.depth);
        l.SetComputeRootDescriptorTable(2, views.image);
        l.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
        match role {
            Role::Radiance => {
                l.SetPipelineState(&pass.keep);
                l.Dispatch(8, 9, 1);
                crate::barriers::compute_uav_sync(list);
                l.SetPipelineState(&pass.mean);
                l.Dispatch(1, 1, 1);
                crate::barriers::compute_uav_sync(list);
                KEPT.store(true, Ordering::Relaxed);
            }
            Role::Air => {
                l.SetPipelineState(&pass.air);
                l.Dispatch(views.size[0].div_ceil(8), views.size[1].div_ceil(8), views.slices.div_ceil(2));
                crate::barriers::compute_uav_sync(list);
            }
            Role::Alpha => {
                l.SetPipelineState(&pass.alpha);
                l.Dispatch(views.size[0].div_ceil(8), views.size[1].div_ceil(4), views.slices.div_ceil(2));
                crate::barriers::compute_uav_sync(list);
            }
            Role::Resolve => {
                if constant == 0.0 {
                    if let (Some(stencil), Some((st_root, place_st, gather_st))) =
                        (views.stencil, pass.stencil.as_ref())
                    {
                        l.SetComputeRootSignature(st_root);
                        l.SetComputeRoot32BitConstants(0, WORDS as u32, words.as_ptr().cast(), 0);
                        l.SetComputeRootDescriptorTable(1, views.depth);
                        l.SetComputeRootDescriptorTable(2, stencil);
                        l.SetComputeRootDescriptorTable(3, views.image);
                        l.SetComputeRootUnorderedAccessView(4, pass.cells.GetGPUVirtualAddress());
                        l.SetComputeRootUnorderedAccessView(5, pass.points.GetGPUVirtualAddress());
                        l.SetPipelineState(place_st);
                        l.Dispatch(8, 9, 1);
                        crate::barriers::compute_uav_sync(list);
                        l.SetPipelineState(gather_st);
                        l.Dispatch(20, 12, 1);
                        crate::barriers::compute_uav_sync(list);
                        // Rebind the main root signature before `raise`.
                        l.SetComputeRootSignature(&pass.root);
                        l.SetComputeRoot32BitConstants(0, WORDS as u32, words.as_ptr().cast(), 0);
                        l.SetComputeRootDescriptorTable(1, views.depth);
                        l.SetComputeRootDescriptorTable(2, views.image);
                        l.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
                        l.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
                    } else {
                        l.SetPipelineState(&pass.place);
                        l.Dispatch(8, 9, 1);
                        crate::barriers::compute_uav_sync(list);
                        l.SetPipelineState(&pass.gather);
                        l.Dispatch(20, 12, 1);
                        crate::barriers::compute_uav_sync(list);
                    }
                    GATHERED.store(true, Ordering::Relaxed);
                    GATHERED_FRAME.store(crate::queue::presented(), Ordering::Relaxed);
                }
                let raise = pass.raise_untraced_outliers.as_ref().unwrap_or(&pass.raise);
                l.SetPipelineState(raise);
                l.Dispatch(views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1);
                crate::barriers::compute_uav_sync(list);
            }
            Role::Miss => {
                // Reuse the room points already gathered on this frame or the
                // immediately preceding frame when `LARP_AMBIENT` is an estimate
                // (preserving interior stencil flags for `Role::Alpha` under the
                // `Air -> Radiance -> Miss -> Alpha -> Resolve` dispatch order and
                // saving a redundant ~5 ms gather pass). If `Role::Resolve` was
                // skipped for 2+ frames or has never run yet, run `place` + `gather`
                // so `reflect_light` never reads stale or uninitialized buffers.
                let frame = crate::queue::presented();
                if miss_needs_gather(set(), GATHERED_FRAME.load(Ordering::Relaxed), frame) {
                    l.SetPipelineState(&pass.place);
                    l.Dispatch(8, 9, 1);
                    crate::barriers::compute_uav_sync(list);
                    l.SetPipelineState(&pass.gather);
                    l.Dispatch(20, 12, 1);
                    crate::barriers::compute_uav_sync(list);
                    GATHERED.store(true, Ordering::Relaxed);
                    GATHERED_FRAME.store(frame, Ordering::Relaxed);
                }
                l.SetPipelineState(&pass.reflect);
                l.Dispatch(views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1);
                crate::barriers::compute_uav_sync(list);
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn warp_turn() -> std::sync::MutexGuard<'static, ()> {
        static TURN: Mutex<()> = Mutex::new(());
        TURN.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn settings() {
        assert_eq!(parse(""), Set::Estimate(0.8));
        assert_eq!(parse("off"), Set::Off);
        assert_eq!(parse("OFF"), Set::Off);
        assert_eq!(parse("0"), Set::Off);
        assert_eq!(parse("0.8"), Set::Estimate(0.8));
        assert_eq!(parse("constant:0.3"), Set::Constant(0.3));
        assert_eq!(parse("constant:nan"), Set::Off);
    }

    #[test]
    fn rt_off_note_names_what_is_still_on() {
        // `LARP_AMBIENT=0` alone leaves the reflections' stand-in: the note must not say all is off (#536).
        let diffuse_off = rt_off_note_for(parse("0") != Set::Off, parse_specular("").is_some());
        assert!(diffuse_off.contains("LARP_AMBIENT_SPECULAR=0 disables"), "{diffuse_off}");
        assert!(!diffuse_off.contains("fallback active"), "{diffuse_off}");
        let both_off = rt_off_note_for(parse("off") != Set::Off, parse_specular("0").is_some());
        assert!(both_off.starts_with("ambient fallback off") && !both_off.contains("disable"), "{both_off}");
        let unset = rt_off_note_for(parse("") != Set::Off, parse_specular("").is_some());
        assert!(unset.contains("LARP_AMBIENT=0") && unset.contains("LARP_AMBIENT_SPECULAR=0"), "{unset}");
        let reflections_off = rt_off_note_for(parse("0.8") != Set::Off, parse_specular("off").is_some());
        assert!(reflections_off.contains("fallback active, LARP_AMBIENT=0 disables"), "{reflections_off}");
        // A stand-in is made exactly when the note says something is on.
        for (set, specular) in [("", ""), ("0", ""), ("", "0"), ("0", "0")] {
            let (diffuse, specular) = (parse(set) != Set::Off, parse_specular(specular).is_some());
            let made = standin_enabled(parse(set), specular, false);
            assert_eq!(made, diffuse || specular);
            assert_eq!(made, rt_off_note_for(diffuse, specular).contains("disable"));
        }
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
        assert_eq!(parse_specular(""), Some(Specular { share: 0.6, sky: 0.25 }));
        assert_eq!(parse_specular("0"), None);
        assert_eq!(parse_specular("off"), None);
        assert_eq!(parse_specular("OFF"), None);
        assert_eq!(parse_specular("1"), Some(Specular { share: 1.0, sky: 0.0 }));
        assert_eq!(parse_specular("0.6, 0.25"), Some(Specular { share: 0.6, sky: 0.25 }));
        assert_eq!(parse_specular("0.6,7"), Some(Specular { share: 0.6, sky: 1.0 }));
        assert_eq!(parse_specular("0.6,x"), Some(Specular { share: 0.6, sky: 0.0 }));
    }

    #[test]
    fn air_setting() {
        assert_eq!(parse_air(""), 1.5);
        assert_eq!(parse_air("0"), 0.0);
        assert_eq!(parse_air("off"), 0.0);
        assert_eq!(parse_air("2.0"), 2.0);
        assert_eq!(parse_air("-1"), 0.0);
        assert_eq!(parse_air("nan"), 0.0);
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
        assert_eq!(alpha_from(""), 1.0);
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
            specular: Some(Specular { share: 0.6, sky: 0.25 }),
            air: 1.5,
            alpha: 1.0,
            kept: true,
            gathered: true,
            rt_active: false,
        };

        assert!(standin_enabled(base.set, true, false));
        assert!(!standin_enabled(base.set, true, true));
        assert!(!standin_enabled(Set::Off, false, false));

        assert!(alpha_enabled(base.set, 1.0, false));
        assert!(!alpha_enabled(base.set, 1.0, true));
        assert!(!alpha_enabled(Set::Off, 1.0, false));
        assert!(!alpha_enabled(Set::Constant(0.3), 1.0, false));
        assert!(!alpha_enabled(base.set, 0.0, false));

        for role in [Role::Resolve, Role::Radiance, Role::Air, Role::Alpha, Role::Miss] {
            assert!(
                matches!(role_decision(role, base), RoleDecision::Run { .. }),
                "expected {role:?} active when RT is inactive"
            );
            assert_eq!(
                role_decision(
                    role,
                    RolePolicy {
                        rt_active: true,
                        ..base
                    }
                ),
                RoleDecision::Skip {
                    note_miss_not_ready: false
                },
                "expected {role:?} disabled when RT is active"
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

    #[test]
    fn resolve_runs_neutral_fallback_when_kept_is_false() {
        let unkept = RolePolicy {
            set: Set::Estimate(0.8),
            specular: Some(Specular { share: 0.6, sky: 0.25 }),
            air: 1.5,
            alpha: 1.0,
            kept: false,
            gathered: false,
            rt_active: false,
        };
        assert_eq!(
            role_decision(Role::Resolve, unkept),
            RoleDecision::Run {
                level: 0.8,
                constant: 0.8 * 0.2,
            }
        );
        assert!(matches!(
            role_decision(Role::Radiance, unkept),
            RoleDecision::Run { .. }
        ));
        assert_eq!(
            role_decision(
                Role::Resolve,
                RolePolicy {
                    set: Set::Constant(0.3),
                    ..unkept
                }
            ),
            RoleDecision::Run {
                level: 0.0,
                constant: 0.3,
            }
        );
        assert_eq!(
            role_decision(
                Role::Resolve,
                RolePolicy {
                    set: Set::Off,
                    ..unkept
                }
            ),
            RoleDecision::Skip {
                note_miss_not_ready: false,
            }
        );
        assert_eq!(
            role_decision(
                Role::Resolve,
                RolePolicy {
                    rt_active: true,
                    ..unkept
                }
            ),
            RoleDecision::Skip {
                note_miss_not_ready: false,
            }
        );
        assert_eq!(
            role_decision(Role::Miss, unkept),
            RoleDecision::Skip {
                note_miss_not_ready: true,
            }
        );
        for role in [Role::Air, Role::Alpha] {
            assert_eq!(
                role_decision(role, unkept),
                RoleDecision::Skip {
                    note_miss_not_ready: false,
                }
            );
        }
    }

    #[test]
    fn said_log_slots_are_tracked_per_role_without_starvation() {
        use std::sync::atomic::AtomicU32;
        let counts: [AtomicU32; 5] = [const { AtomicU32::new(0) }; 5];
        for i in 0..10 {
            assert_eq!(
                take_role_log_slot(&counts, Role::Radiance),
                i < MAX_ROLE_LOGS,
                "Radiance call {i}"
            );
        }
        for role in [Role::Resolve, Role::Air, Role::Alpha, Role::Miss] {
            for i in 0..7 {
                assert_eq!(
                    take_role_log_slot(&counts, role),
                    i < MAX_ROLE_LOGS,
                    "{role:?} must have its own {MAX_ROLE_LOGS}-log budget (call {i})"
                );
            }
        }
    }

    /// The keep and raise as they act on the light, frame after frame, for
    /// surfaces that send out `a` of the light they get and the title's own
    /// light `title` on each (`LARP_AMBIENT_ONCE`'s model): the light it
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
        make(&host.device, |bytes| host.uav_buffer(crate::hostmem::Pool::Bind, bytes)).expect("the passes");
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
    fn clear_air_scrubs_nan_and_desaturates_blue_fog() {
        let luma = [0.2126f32, 0.7152, 0.0722];
        let dot_luma = |c: [f32; 3]| c[0] * luma[0] + c[1] * luma[1] + c[2] * luma[2];
        let energy = |c: [f32; 3]| dot_luma(c).max(0.65 * c[0].max(c[1]).max(c[2]));
        let is_sky_tinted = |c: [f32; 3]| c[2] > 1.15 * c[0].max(c[1]) && dot_luma(c) > 1e-5;

        let sim_clear_air = |c_in: [f32; 3],
                             room_base: [f32; 3],
                             seen_there: [f32; 3],
                             air_mult: f32,
                             far: f32,
                             has_st: bool,
                             int_w: f32|
         -> [f32; 3] {
            if c_in.iter().any(|v| v.is_nan() || v.is_infinite()) {
                return [0.0; 3];
            }
            let c = c_in.map(|v| v.max(0.0));
            let has = energy(c);
            if has <= 0.0 || (has_st && int_w <= 0.0) {
                return c;
            }
            let seen_luma = dot_luma(seen_there).max(0.0);
            let base_luma = dot_luma(room_base).max(1e-5);
            let cells_luma = if has_st { base_luma } else { dot_luma(room_base).max(0.0) };
            let room = cells_luma.min(seen_luma);
            let cap = air_mult * (room + (seen_luma - room) * far);
            if has > cap || (has_st && is_sky_tinted(c) && has > base_luma * 1.15) {
                let scale = (cap / has.max(1e-6)).min(1.0);
                let mut clamped = [c[0] * scale, c[1] * scale, c[2] * scale];
                if has_st || cells_luma > 1e-5 {
                    let target_luma = cap.min(dot_luma(clamped).max(0.0));
                    let tint_w = if has_st && is_sky_tinted(c) {
                        0.90
                    } else {
                        (1.0 - scale).clamp(0.0, 1.0)
                    };
                    for i in 0..3 {
                        let room_tint = room_base[i] * (target_luma / base_luma);
                        clamped[i] += (room_tint - clamped[i]) * tint_w;
                    }
                }
                return [
                    c[0] + (clamped[0] - c[0]) * int_w,
                    c[1] + (clamped[1] - c[1]) * int_w,
                    c[2] + (clamped[2] - c[2]) * int_w,
                ];
            }
            c
        };

        let warm_room = [0.08, 0.05, 0.02];
        // 1. NaN / Inf scrubbed to zero even in exterior (`int_w = 0.0`).
        assert_eq!(sim_clear_air([f32::NAN, 0.2, 0.5], warm_room, [0.1; 3], 1.5, 0.5, true, 0.0), [0.0; 3]);
        assert_eq!(sim_clear_air([0.1, f32::INFINITY, 0.5], warm_room, [0.1; 3], 1.5, 0.5, true, 1.0), [0.0; 3]);

        // 2. Saturated blue fog indoors (`dot(c, LUMA) = 0.0578 < cap = 0.075`, yet `energy(c) = 0.52 > cap`)
        //    is caught by `energy(c)` and desaturated toward `room_bounce_base()` without brightening past `clamped`.
        let blue_fog = [0.0, 0.0, 0.8];
        let seen_blue = [0.05, 0.05, 0.05];
        let out_blue = sim_clear_air(blue_fog, warm_room, seen_blue, 1.5, 0.2, true, 1.0);
        let cap_blue = 1.5 * dot_luma(seen_blue);
        let scale_blue = cap_blue / energy(blue_fog);
        let naive_blue = [blue_fog[0] * scale_blue, blue_fog[1] * scale_blue, blue_fog[2] * scale_blue];
        assert!(dot_luma(out_blue) <= dot_luma(naive_blue) + 1e-6);
        assert!(out_blue[0] > naive_blue[0], "room tint must warm red channel, got {out_blue:?}");
        assert!(out_blue[2] < naive_blue[2], "room tint must reduce blue spike, got {out_blue:?}");
        assert!(out_blue[2] < 0.03, "saturated blue fog must be clamped & desaturated, got {out_blue:?}");

        // 3. Indoor/outdoor doorway transition looking toward bright sky (`has < cap`, yet sky-tinted):
        //    desaturated toward `room_base` while leaving exterior froxels (`int_w = 0`) intact.
        let doorway_sky_fog = [0.2, 0.3, 1.4];
        let out_door = sim_clear_air(doorway_sky_fog, warm_room, [1.8, 1.8, 1.8], 1.5, 0.8, true, 1.0);
        assert!(out_door[2] < 0.45, "doorway interior sky fog must desaturate, got {out_door:?}");
        assert!(out_door[0] > out_door[2], "doorway interior fog must take room hue, got {out_door:?}");
        let exterior = sim_clear_air(doorway_sky_fog, warm_room, [1.8, 1.8, 1.8], 1.5, 0.8, true, 0.0);
        assert_eq!(exterior, doorway_sky_fog);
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
    fn clean_and_chroma_scrub_default_on_with_zero_kill_switch() {
        assert!(parse_clean(None));
        assert!(parse_clean(Some("")));
        assert!(parse_clean(Some("1")));
        assert!(!parse_clean(Some("0")));
        assert!(!parse_clean(Some(" 0 ")));

        assert!(parse_chroma_scrub(None));
        assert!(parse_chroma_scrub(Some("")));
        assert!(parse_chroma_scrub(Some("1")));
        assert!(!parse_chroma_scrub(Some("0")));
        assert!(!parse_chroma_scrub(Some(" 0 ")));
    }

    #[test]
    fn miss_reuses_gathered_points_across_frame_order() {
        // Same frame or immediately preceding frame (`Air -> Radiance -> Miss -> Alpha -> Resolve`
        // order where frame N's `Resolve` ran on N-1) in Estimate mode: reuse gathered points
        // so non-stencil `place` does not wipe interior stencil flags right before `Role::Alpha`.
        assert!(!miss_needs_gather(Set::Estimate(0.8), 0, 0));
        assert!(!miss_needs_gather(Set::Estimate(0.8), 0, 1));
        assert!(!miss_needs_gather(Set::Estimate(0.8), 42, 42));
        assert!(!miss_needs_gather(Set::Estimate(0.8), 41, 42));
        // Uninitialized or stale (skipped 2+ frames): must refresh.
        assert!(miss_needs_gather(Set::Estimate(0.8), u64::MAX, 0));
        assert!(miss_needs_gather(Set::Estimate(0.8), u64::MAX, u64::MAX));
        assert!(miss_needs_gather(Set::Estimate(0.8), 0, 2));
        assert!(miss_needs_gather(Set::Estimate(0.8), 40, 42));
        assert!(miss_needs_gather(Set::Estimate(0.8), 1, 100));
        // Non-estimate modes always gather for reflections.
        assert!(miss_needs_gather(Set::Constant(0.4), 42, 42));
        assert!(miss_needs_gather(Set::Constant(0.4), 41, 42));
        assert!(miss_needs_gather(Set::Off, 42, 42));
        assert!(miss_needs_gather(Set::Off, 41, 42));

        // `without_depth` (`bound_light`) rejects uninitialized or stale points.
        assert!(!gathered_points_fresh(u64::MAX, 0));
        assert!(!gathered_points_fresh(u64::MAX, u64::MAX));
        assert!(gathered_points_fresh(42, 42));
        assert!(gathered_points_fresh(41, 42));
        assert!(!gathered_points_fresh(40, 42));
    }

    #[test]
    fn diffuse_probe_outlier_and_core_shaders_compile() {
        for (define, entry) in [
            ("#define KEEP\n", s!("keep")),
            ("#define KEEP\n", s!("mean")),
            ("#define PLACE\n", s!("place")),
            ("#define PLACE_STENCIL\n", s!("place_stencil")),
            ("#define GATHER\n", s!("gather")),
            ("#define GATHER_STENCIL\n", s!("gather_stencil")),
            ("#define RAISE\n", s!("raise")),
            ("#define RAISE_OUTLIERS\n", s!("raise")),
            ("#define AIR\n", s!("clear_air")),
            ("#define ALPHA\n", s!("bound_alpha")),
            ("#define REFLECT\n", s!("reflect_light")),
            ("#define REFLECT\n#define CLEAN\n", s!("reflect_light")),
            ("#define BOUND\n", s!("bound_light")),
            ("#define BOUND\n#define CLEAN\n", s!("bound_light")),
        ] {
            let code = format!("{define}{SOURCE}");
            crate::host::compile(&code, entry, s!("cs_5_1")).unwrap();
        }
    }

    /// Executes `reflect_light` and `bound_light` on the WARP software D3D12
    /// device to verify `#define CLEAN`'s `1.5` luminance cap and chromatic
    /// probe-garbage scrubbing (`magenta`, `blue-violet`, `acid-green`,
    /// `electric-cyan`) while keeping natural colors intact.
    #[test]
    fn reflect_and_bound_clean_cap_and_chroma_scrub_on_gpu() {
        use std::mem::ManuallyDrop;
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
        };
        use windows::Win32::Graphics::Dxgi::{
            CreateDXGIFactory2, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIAdapter1, IDXGIFactory4,
        };
        use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
        use windows::core::Interface;

        let _turn = warp_turn();
        // SAFETY: self-contained WARP device creation and resource readback.
        unsafe {
            let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)) else { return };
            let Ok(adapter) = factory.EnumWarpAdapter::<IDXGIAdapter>() else { return };
            let Ok(desc) = adapter.cast::<IDXGIAdapter1>().and_then(|a| a.GetDesc1()) else { return };
            if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
                return;
            }
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
                return;
            }
            let device = device.unwrap();
            let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
            if device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS,
                    (&raw mut opts).cast(),
                    std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS>() as u32,
                )
                .is_err()
                || !opts.TypedUAVLoadAdditionalFormats.as_bool()
            {
                return;
            }

            let make_buf = |size: u64, heap_type: D3D12_HEAP_TYPE, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES| {
                let mut res: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: heap_type, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Width: size,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: DXGI_FORMAT_UNKNOWN,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            Flags: flags,
                            ..Default::default()
                        },
                        state,
                        None,
                        &mut res,
                    )
                    .unwrap();
                res.unwrap()
            };
            let make_tex = |format, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES| {
                let mut res: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            Width: 8,
                            Height: 8,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: format,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Flags: flags,
                            ..Default::default()
                        },
                        state,
                        None,
                        &mut res,
                    )
                    .unwrap();
                res.unwrap()
            };

            let cells_bytes = ((CELLS as usize + 4) * 16) as u64;
            let points_bytes = (160 * 90 * 3 * 16) as u64;
            let tex_row_pitch = 256u64;
            let tex_bytes = tex_row_pitch * 8;

            let cells_up = make_buf(cells_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
            let mut ptr = std::ptr::null_mut();
            cells_up.Map(0, None, Some(&mut ptr)).unwrap();
            let cells_slice = std::slice::from_raw_parts_mut(ptr.cast::<[f32; 4]>(), CELLS as usize + 4);
            cells_slice.fill([0.0; 4]);
            cells_slice[CELLS as usize] = [2.0, 2.0, 2.0, 1.0];
            cells_up.Unmap(0, None);

            let points_up = make_buf(points_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
            points_up.Map(0, None, Some(&mut ptr)).unwrap();
            let points_slice = std::slice::from_raw_parts_mut(ptr.cast::<[f32; 4]>(), 160 * 90 * 3);
            points_slice.fill([0.0, 0.0, 0.0, 4.0]);
            points_up.Unmap(0, None);

            let depth_up = make_buf(tex_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
            depth_up.Map(0, None, Some(&mut ptr)).unwrap();
            for row in 0..8usize {
                let row_ptr = ptr.cast::<u8>().add(row * tex_row_pitch as usize).cast::<f32>();
                std::slice::from_raw_parts_mut(row_ptr, 8).fill(0.5);
            }
            depth_up.Unmap(0, None);

            let seed_pixels: [[f32; 4]; 8] = [
                [1.0, 0.1, 1.0, 1.0],   // (0,0) magenta probe garbage
                [0.1, 0.05, 1.0, 1.0],  // (1,0) blue-violet probe garbage
                [0.1, 1.0, 0.1, 1.0],   // (2,0) acid-green probe spike
                [0.05, 1.0, 1.0, 1.0],  // (3,0) electric-cyan probe spike
                [0.6, 0.45, 0.25, 1.0], // (4,0) natural warm surface
                [0.3, 0.6, 0.2, 1.0],   // (5,0) natural foliage green
                [0.4, 0.65, 0.9, 1.0],  // (6,0) natural sky blue
                [0.8, 0.8, 0.8, 1.0],   // (7,0) natural neutral
            ];
            let refl_up = make_buf(tex_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
            refl_up.Map(0, None, Some(&mut ptr)).unwrap();
            for row in 0..8usize {
                let row_ptr = ptr.cast::<u8>().add(row * tex_row_pitch as usize).cast::<[f32; 4]>();
                std::slice::from_raw_parts_mut(row_ptr, 8).copy_from_slice(&seed_pixels);
            }
            refl_up.Unmap(0, None);
            let readback = make_buf(tex_bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);

            let cells = make_buf(cells_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
            let points = make_buf(points_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
            let depth = make_tex(DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            let reflected = make_tex(DXGI_FORMAT_R32G32B32A32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);

            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 2,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    ..Default::default()
                })
                .unwrap();
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let cpu0 = heap.GetCPUDescriptorHandleForHeapStart();
            let cpu1 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0.ptr + step };
            let gpu0 = heap.GetGPUDescriptorHandleForHeapStart();
            let gpu1 = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu0.ptr + step as u64 };
            device.CreateShaderResourceView(
                &depth,
                Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_FLOAT,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                    },
                }),
                cpu0,
            );
            device.CreateUnorderedAccessView(
                &reflected,
                None,
                Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                    ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                    ..Default::default()
                }),
                cpu1,
            );

            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            let mut fence_val = 0u64;

            let transition = |res: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES| {
                D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                            pResource: ManuallyDrop::new(Some(res.clone())),
                            Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            StateBefore: before,
                            StateAfter: after,
                        }),
                    },
                }
            };

            let copy_tex = |dst: &ID3D12Resource, dst_is_buf: bool, src: &ID3D12Resource, src_is_buf: bool, format| {
                let buf_loc = |res: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
                    pResource: ManuallyDrop::new(Some(res.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: format,
                                Width: 8,
                                Height: 8,
                                Depth: 1,
                                RowPitch: tex_row_pitch as u32,
                            },
                        },
                    },
                };
                let tex_loc = |res: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
                    pResource: ManuallyDrop::new(Some(res.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                let d = if dst_is_buf { buf_loc(dst) } else { tex_loc(dst) };
                let s = if src_is_buf { buf_loc(src) } else { tex_loc(src) };
                list.CopyTextureRegion(&d, 0, 0, 0, &s, None);
            };

            // Upload cells, points, depth once.
            list.CopyBufferRegion(&cells, 0, &cells_up, 0, cells_bytes);
            list.CopyBufferRegion(&points, 0, &points_up, 0, points_bytes);
            copy_tex(&depth, false, &depth_up, true, DXGI_FORMAT_R32_FLOAT);
            list.ResourceBarrier(&[
                transition(&cells, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                transition(&points, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                transition(&depth, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
            ]);
            list.Close().unwrap();
            queue.ExecuteCommandLists(&[Some(list.clone().into())]);
            fence_val += 1;
            queue.Signal(&fence, fence_val).unwrap();
            if fence.GetCompletedValue() < fence_val {
                fence.SetEventOnCompletion(fence_val, event).unwrap();
                WaitForSingleObject(event, INFINITE);
            }

            let make_pass = |define: &str, entry| {
                let code = crate::host::compile(&format!("{define}{SOURCE}"), entry, s!("cs_5_1")).unwrap();
                let root: ID3D12RootSignature = device.CreateRootSignature(0, &code).unwrap();
                let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: ManuallyDrop::new(Some(root.clone())),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                    ..Default::default()
                };
                let pso: ID3D12PipelineState = device.CreateComputePipelineState(&pso_desc).unwrap();
                (root, pso)
            };

            let reflect_raw = make_pass("#define REFLECT\n", s!("reflect_light"));
            let reflect_clean = make_pass("#define REFLECT\n#define CLEAN\n", s!("reflect_light"));
            let bound_clean = make_pass("#define BOUND\n#define CLEAN\n", s!("bound_light"));

            let mut run = |(root, pso): &(ID3D12RootSignature, ID3D12PipelineState), bound: bool, constant_mix: f32, filter_val: f32, scrub_val: u32| -> [[f32; 4]; 8] {
                let mut words = [0u32; WORDS];
                words[0] = 1.0f32.to_bits(); // level
                words[1] = constant_mix.to_bits(); // constant
                words[2] = 1.0f32.to_bits(); // strength
                words[4] = 1.0f32.to_bits(); // near
                words[5] = 1.0f32.to_bits(); // tan_y
                words[6] = 8u32; // width
                words[7] = 8u32; // height
                words[16] = filter_val.to_bits();
                words[17] = scrub_val;

                alloc.Reset().unwrap();
                list.Reset(&alloc, None).unwrap();
                list.ResourceBarrier(&[transition(&reflected, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
                copy_tex(&reflected, false, &refl_up, true, DXGI_FORMAT_R32G32B32A32_FLOAT);
                list.ResourceBarrier(&[transition(&reflected, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);

                list.SetDescriptorHeaps(&[Some(heap.clone())]);
                list.SetComputeRootSignature(root);
                list.SetComputeRoot32BitConstants(0, WORDS as u32, words.as_ptr().cast(), 0);
                if bound {
                    list.SetComputeRootDescriptorTable(1, gpu1);
                    list.SetComputeRootUnorderedAccessView(2, cells.GetGPUVirtualAddress());
                    list.SetComputeRootUnorderedAccessView(3, points.GetGPUVirtualAddress());
                } else {
                    list.SetComputeRootDescriptorTable(1, gpu0);
                    list.SetComputeRootDescriptorTable(2, gpu1);
                    list.SetComputeRootUnorderedAccessView(3, cells.GetGPUVirtualAddress());
                    list.SetComputeRootUnorderedAccessView(4, points.GetGPUVirtualAddress());
                }
                list.SetPipelineState(pso);
                list.Dispatch(1, 1, 1);

                list.ResourceBarrier(&[transition(&reflected, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                copy_tex(&readback, true, &reflected, false, DXGI_FORMAT_R32G32B32A32_FLOAT);
                list.ResourceBarrier(&[transition(&reflected, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
                list.Close().unwrap();
                queue.ExecuteCommandLists(&[Some(list.clone().into())]);
                fence_val += 1;
                queue.Signal(&fence, fence_val).unwrap();
                if fence.GetCompletedValue() < fence_val {
                    fence.SetEventOnCompletion(fence_val, event).unwrap();
                    WaitForSingleObject(event, INFINITE);
                }

                let mut out_ptr = std::ptr::null_mut();
                readback.Map(0, None, Some(&mut out_ptr)).unwrap();
                let mut row0 = [[0.0f32; 4]; 8];
                std::ptr::copy_nonoverlapping(out_ptr.cast::<[f32; 4]>(), row0.as_mut_ptr(), 8);
                readback.Unmap(0, None);
                row0
            };

            // 1. #define CLEAN caps stand-in reflection `found` from 3.6 down to 1.5.
            let uncap = run(&reflect_raw, false, 0.0, 2.0, 1);
            assert!((uncap[0][0] - 3.6).abs() < 1e-3, "expected uncapped 3.6, got {:?}", uncap[0]);
            for (name, pass, bound) in [("reflect_light", &reflect_clean, false), ("bound_light", &bound_clean, true)] {
                let capped = run(pass, bound, 0.0, 2.0, 1);
                assert!((capped[4][0] - 1.5).abs() < 1e-3, "{name}: expected CLEAN cap 1.5, got {:?}", capped[4]);
                assert!((capped[4][1] - 1.5).abs() < 1e-3 && (capped[4][2] - 1.5).abs() < 1e-3);

                // 2. With chroma_scrub = 1, magenta + blue-violet + acid-green + electric-cyan are zeroed;
                //    natural warm / foliage / sky / neutral pixels remain intact.
                let scrubbed = run(pass, bound, 1.0, 2.0, 1);
                for (idx, label) in [(0, "magenta"), (1, "blue-violet"), (2, "acid-green"), (3, "electric-cyan")] {
                    assert!(
                        scrubbed[idx][0] < 1e-4 && scrubbed[idx][1] < 1e-4 && scrubbed[idx][2] < 1e-4,
                        "{name}: expected {label} scrubbed to zero, got {:?}",
                        scrubbed[idx]
                    );
                }
                for (idx, label) in [(4, "warm"), (5, "foliage"), (6, "sky"), (7, "neutral")] {
                    assert!(
                        (scrubbed[idx][0] - seed_pixels[idx][0]).abs() < 1e-3
                            && (scrubbed[idx][1] - seed_pixels[idx][1]).abs() < 1e-3
                            && (scrubbed[idx][2] - seed_pixels[idx][2]).abs() < 1e-3,
                        "{name}: expected {label} preserved {:?}, got {:?}",
                        seed_pixels[idx],
                        scrubbed[idx]
                    );
                }

                // 3. With chroma_scrub = 0, magenta & blue-violet are still filtered by `filter = 2.0`,
                //    while acid-green and electric-cyan are left untouched.
                let no_chroma = run(pass, bound, 1.0, 2.0, 0);
                assert!(no_chroma[0][0] < 1e-4 && no_chroma[1][2] < 1e-4, "{name}: expected filter to still catch magenta/blue");
                assert!((no_chroma[2][1] - 1.0).abs() < 1e-3, "{name}: expected acid-green kept when chroma_scrub=0, got {:?}", no_chroma[2]);
                assert!((no_chroma[3][1] - 1.0).abs() < 1e-3 && (no_chroma[3][2] - 1.0).abs() < 1e-3, "{name}: expected cyan kept when chroma_scrub=0, got {:?}", no_chroma[3]);
            }
            let _ = windows::Win32::Foundation::CloseHandle(event);
        }
    }

    /// Executes `keep` and `raise` on WARP D3D12 to verify:
    /// 1. `keep()` eliminates `(0, 0, 277)` saturated-blue cache poisoning even with `filter = 0`.
    /// 2. `raise()` Frame-1 fallback (`constant > 0 && level > 0`) scrubs probe garbage without
    ///    touching true sky (`d == 0.0`), while distant geometry (`d > 0.0`, `c.z > 900.0`) still runs scrub/clamp.
    /// 3. `raise()` `scrub_found_estimate` + `energy()` upper bound prevent chromatic spikes on `found`/`was`.
    #[test]
    fn keep_and_raise_harden_blue_poison_and_distant_geometry_on_gpu() {
        use std::mem::ManuallyDrop;
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_UNKNOWN,
            DXGI_SAMPLE_DESC,
        };
        use windows::Win32::Graphics::Dxgi::{
            CreateDXGIFactory2, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIAdapter1,
            IDXGIFactory4,
        };
        use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
        use windows::core::Interface;

        let pack_r9g9b9e5 = |c: [f32; 3]| -> u32 {
            let c = c.map(|v| v.clamp(0.0, 65408.0));
            let top = c[0].max(c[1]).max(c[2]);
            let mut e = ((top.max(1e-9).log2().floor() as i32) + 16).clamp(0, 31);
            let mut scale = ((24 - e) as f32).exp2();
            if top * scale >= 511.5 {
                e = (e + 1).min(31);
                scale = ((24 - e) as f32).exp2();
            }
            let r = ((c[0] * scale + 0.5) as u32).min(511);
            let g = ((c[1] * scale + 0.5) as u32).min(511);
            let b = ((c[2] * scale + 0.5) as u32).min(511);
            r | (g << 9) | (b << 18) | ((e as u32) << 27)
        };
        let unpack_r9g9b9e5 = |v: u32| -> [f32; 3] {
            let s = (((v >> 27) as f32) - 24.0).exp2();
            [
                (v & 511) as f32 * s,
                ((v >> 9) & 511) as f32 * s,
                ((v >> 18) & 511) as f32 * s,
            ]
        };

        let _turn = warp_turn();
        // SAFETY: self-contained WARP device creation and resource readback.
        unsafe {
            let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)) else { return };
            let Ok(adapter) = factory.EnumWarpAdapter::<IDXGIAdapter>() else { return };
            let Ok(desc) = adapter.cast::<IDXGIAdapter1>().and_then(|a| a.GetDesc1()) else { return };
            if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
                return;
            }
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
                return;
            }
            let device = device.unwrap();
            let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
            if device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS,
                    (&raw mut opts).cast(),
                    std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS>() as u32,
                )
                .is_err()
                || !opts.TypedUAVLoadAdditionalFormats.as_bool()
            {
                return;
            }

            let make_buf = |size: u64, heap_type: D3D12_HEAP_TYPE, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES| {
                let mut res: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: heap_type, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Width: size,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: DXGI_FORMAT_UNKNOWN,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            Flags: flags,
                            ..Default::default()
                        },
                        state,
                        None,
                        &mut res,
                    )
                    .unwrap();
                res.unwrap()
            };
            let make_tex = |w: u64, h: u32, format, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES| {
                let mut res: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            Width: w,
                            Height: h,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: format,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Flags: flags,
                            ..Default::default()
                        },
                        state,
                        None,
                        &mut res,
                    )
                    .unwrap();
                res.unwrap()
            };

            let cells_bytes = CELL_BYTES;
            let points_bytes = POINT_BYTES;
            let rad_pitch = (64u64 * 16).next_multiple_of(256);
            let rad_bytes = rad_pitch * 36;
            let tex_pitch = 256u64;
            let tex_bytes = tex_pitch * 8;

            let cells_up = make_buf(cells_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
            let mut ptr = std::ptr::null_mut();
            cells_up.Map(0, None, Some(&mut ptr)).unwrap();
            let cells_slice = std::slice::from_raw_parts_mut(ptr.cast::<[f32; 4]>(), (cells_bytes / 16) as usize);
            cells_slice.fill([0.0; 4]);
            cells_slice[CELLS as usize] = [0.5, 0.5, 0.5, 1.0];
            cells_up.Unmap(0, None);

            let points_up = make_buf(points_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
            points_up.Map(0, None, Some(&mut ptr)).unwrap();
            let points_slice = std::slice::from_raw_parts_mut(ptr.cast::<[f32; 4]>(), (points_bytes / 16) as usize);
            points_slice.fill([0.0, 0.0, 0.0, 20.0]);
            for i in 0..160 * 90 {
                // Red & green at 0.0, blue at 20.0 -> extreme chromatic spike in points
                points_slice[i * 3] = [0.0, 0.0, 0.0, 0.0];
                points_slice[i * 3 + 1] = [0.0, 0.0, 0.0, 0.0];
                points_slice[i * 3 + 2] = [0.0, 0.0, 0.0, 20.0];
            }
            points_up.Unmap(0, None);

            let rad_up = make_buf(rad_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
            rad_up.Map(0, None, Some(&mut ptr)).unwrap();
            for row in 0..36usize {
                let row_ptr = ptr.cast::<u8>().add(row * rad_pitch as usize).cast::<[f32; 4]>();
                let slice = std::slice::from_raw_parts_mut(row_ptr, 64);
                slice.fill([0.5, 0.5, 0.5, 1.0]);
                if row == 0 {
                    slice[0] = [0.0, 0.0, 277.0, 1.0]; // pure blue poison
                    slice[1] = [0.4, 0.65, 0.9, 1.0];  // natural sky blue
                    slice[2] = [0.6, 0.45, 0.25, 1.0]; // natural warm
                }
            }
            rad_up.Unmap(0, None);

            let depth_up = make_buf(tex_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
            depth_up.Map(0, None, Some(&mut ptr)).unwrap();
            for row in 0..8usize {
                let row_ptr = ptr.cast::<u8>().add(row * tex_pitch as usize).cast::<f32>();
                let slice = std::slice::from_raw_parts_mut(row_ptr, 8);
                slice.fill(0.5);
                if row == 0 {
                    slice[0] = 0.0;     // true sky
                    slice[1] = 0.00005; // distant geometry (c.z = 1000 > 900)
                }
            }
            depth_up.Unmap(0, None);

            let light_seed: [u32; 8] = [
                pack_r9g9b9e5([0.4, 0.6, 0.9]),   // (0,0) true sky -> untouched
                pack_r9g9b9e5([0.1, 0.05, 10.0]), // (1,0) distant geometry blue-violet poison -> scrubbed!
                pack_r9g9b9e5([0.1, 0.05, 10.0]), // (2,0) near geometry blue-violet poison -> scrubbed!
                pack_r9g9b9e5([2.0, 2.0, 4.0]),   // (3,0) bright near spike -> energy-clamped
                pack_r9g9b9e5([0.0, 0.0, 0.0]),   // (4,0) dark corner -> raised to fallback
                pack_r9g9b9e5([0.0, 0.0, 0.0]),   // (5,0) unused
                pack_r9g9b9e5([0.0, 0.0, 0.0]),
                pack_r9g9b9e5([0.0, 0.0, 0.0]),
            ];
            let light_up = make_buf(tex_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
            light_up.Map(0, None, Some(&mut ptr)).unwrap();
            for row in 0..8usize {
                let row_ptr = ptr.cast::<u8>().add(row * tex_pitch as usize).cast::<u32>();
                std::slice::from_raw_parts_mut(row_ptr, 8).copy_from_slice(&light_seed);
            }
            light_up.Unmap(0, None);

            let cells_rb = make_buf(cells_bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            let light_rb = make_buf(tex_bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);

            let cells = make_buf(cells_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
            let points = make_buf(points_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
            let rad_tex = make_tex(64, 36, DXGI_FORMAT_R32G32B32A32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
            let depth_tex = make_tex(8, 8, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            let light_tex = make_tex(8, 8, DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);

            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 3,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    ..Default::default()
                })
                .unwrap();
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let cpu0 = heap.GetCPUDescriptorHandleForHeapStart();
            let cpu1 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0.ptr + step };
            let cpu2 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0.ptr + step * 2 };
            let gpu0 = heap.GetGPUDescriptorHandleForHeapStart();
            let gpu1 = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu0.ptr + step as u64 };
            let gpu2 = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu0.ptr + (step * 2) as u64 };
            device.CreateShaderResourceView(
                &depth_tex,
                Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_FLOAT,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                    },
                }),
                cpu0,
            );
            device.CreateUnorderedAccessView(
                &rad_tex,
                None,
                Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                    ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                    ..Default::default()
                }),
                cpu1,
            );
            device.CreateUnorderedAccessView(
                &light_tex,
                None,
                Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_UINT,
                    ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                    ..Default::default()
                }),
                cpu2,
            );

            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            let mut fence_val = 0u64;

            let transition = |res: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES| {
                D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                            pResource: ManuallyDrop::new(Some(res.clone())),
                            Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            StateBefore: before,
                            StateAfter: after,
                        }),
                    },
                }
            };
            let copy_tex = |dst: &ID3D12Resource, dst_is_buf: bool, src: &ID3D12Resource, src_is_buf: bool, w: u32, h: u32, pitch: u32, format| {
                let buf_loc = |res: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
                    pResource: ManuallyDrop::new(Some(res.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: format,
                                Width: w,
                                Height: h,
                                Depth: 1,
                                RowPitch: pitch,
                            },
                        },
                    },
                };
                let tex_loc = |res: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
                    pResource: ManuallyDrop::new(Some(res.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                let d = if dst_is_buf { buf_loc(dst) } else { tex_loc(dst) };
                let s = if src_is_buf { buf_loc(src) } else { tex_loc(src) };
                list.CopyTextureRegion(&d, 0, 0, 0, &s, None);
            };

            list.CopyBufferRegion(&cells, 0, &cells_up, 0, cells_bytes);
            list.CopyBufferRegion(&points, 0, &points_up, 0, points_bytes);
            copy_tex(&rad_tex, false, &rad_up, true, 64, 36, rad_pitch as u32, DXGI_FORMAT_R32G32B32A32_FLOAT);
            copy_tex(&depth_tex, false, &depth_up, true, 8, 8, tex_pitch as u32, DXGI_FORMAT_R32_FLOAT);
            list.ResourceBarrier(&[
                transition(&cells, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                transition(&points, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                transition(&rad_tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                transition(&depth_tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
            ]);
            list.Close().unwrap();
            queue.ExecuteCommandLists(&[Some(list.clone().into())]);
            fence_val += 1;
            queue.Signal(&fence, fence_val).unwrap();
            if fence.GetCompletedValue() < fence_val {
                fence.SetEventOnCompletion(fence_val, event).unwrap();
                WaitForSingleObject(event, INFINITE);
            }

            let make_pass = |define: &str, entry| {
                let code = crate::host::compile(&format!("{define}{SOURCE}"), entry, s!("cs_5_1")).unwrap();
                let root: ID3D12RootSignature = device.CreateRootSignature(0, &code).unwrap();
                let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: ManuallyDrop::new(Some(root.clone())),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                    ..Default::default()
                };
                let pso: ID3D12PipelineState = device.CreateComputePipelineState(&pso_desc).unwrap();
                (root, pso)
            };
            let keep_pso = make_pass("#define KEEP\n", s!("keep"));
            let raise_pso = make_pass("#define RAISE\n", s!("raise"));

            let mut run_keep = |filter_val: f32| -> [[f32; 4]; 3] {
                let mut words = [0u32; WORDS];
                words[16] = filter_val.to_bits();
                words[17] = 1;
                alloc.Reset().unwrap();
                list.Reset(&alloc, None).unwrap();
                list.SetDescriptorHeaps(&[Some(heap.clone())]);
                list.SetComputeRootSignature(&keep_pso.0);
                list.SetComputeRoot32BitConstants(0, WORDS as u32, words.as_ptr().cast(), 0);
                list.SetComputeRootDescriptorTable(1, gpu0);
                list.SetComputeRootDescriptorTable(2, gpu1);
                list.SetComputeRootUnorderedAccessView(3, cells.GetGPUVirtualAddress());
                list.SetComputeRootUnorderedAccessView(4, points.GetGPUVirtualAddress());
                list.SetPipelineState(&keep_pso.1);
                list.Dispatch(8, 9, 1);
                list.ResourceBarrier(&[transition(&cells, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                list.CopyBufferRegion(&cells_rb, 0, &cells, 0, 3 * 16);
                list.ResourceBarrier(&[transition(&cells, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                list.Close().unwrap();
                queue.ExecuteCommandLists(&[Some(list.clone().into())]);
                fence_val += 1;
                queue.Signal(&fence, fence_val).unwrap();
                if fence.GetCompletedValue() < fence_val {
                    fence.SetEventOnCompletion(fence_val, event).unwrap();
                    WaitForSingleObject(event, INFINITE);
                }
                let mut out_ptr = std::ptr::null_mut();
                cells_rb.Map(0, None, Some(&mut out_ptr)).unwrap();
                let mut res = [[0.0f32; 4]; 3];
                std::ptr::copy_nonoverlapping(out_ptr.cast::<[f32; 4]>(), res.as_mut_ptr(), 3);
                cells_rb.Unmap(0, None);
                res
            };

            let kept_default = run_keep(2.0);
            assert!(kept_default[0][2] < 1e-4, "expected (0,0,277) scrubbed in keep(), got {:?}", kept_default[0]);
            assert!((kept_default[1][2] - 0.9).abs() < 1e-3, "expected natural sky preserved in keep(), got {:?}", kept_default[1]);
            assert!((kept_default[2][0] - 0.6).abs() < 1e-3, "expected natural warm preserved in keep(), got {:?}", kept_default[2]);

            let kept_nofilter = run_keep(0.0);
            assert!(kept_nofilter[0][2] <= 0.251, "expected sanity clamp on (0,0,277) even with filter=0, got {:?}", kept_nofilter[0]);

            let mut run_raise = |level_val: f32, constant_val: f32| -> [[f32; 3]; 8] {
                let mut words = [0u32; WORDS];
                words[0] = level_val.to_bits();
                words[1] = constant_val.to_bits();
                words[2] = 0.0f32.to_bits(); // strength = 0 so AO open = 1
                words[4] = 0.1f32.to_bits(); // near
                words[5] = 0.45f32.to_bits(); // tan_y
                words[6] = 8u32;
                words[7] = 8u32;
                words[9] = 4.0f32.to_bits(); // most
                words[16] = 2.0f32.to_bits(); // filter
                words[17] = 1u32; // chroma_scrub
                words[18] = 1.0f32.to_bits(); // least

                alloc.Reset().unwrap();
                list.Reset(&alloc, None).unwrap();
                list.ResourceBarrier(&[transition(&light_tex, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
                copy_tex(&light_tex, false, &light_up, true, 8, 8, tex_pitch as u32, DXGI_FORMAT_R32_UINT);
                list.ResourceBarrier(&[transition(&light_tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);

                list.SetDescriptorHeaps(&[Some(heap.clone())]);
                list.SetComputeRootSignature(&raise_pso.0);
                list.SetComputeRoot32BitConstants(0, WORDS as u32, words.as_ptr().cast(), 0);
                list.SetComputeRootDescriptorTable(1, gpu0);
                list.SetComputeRootDescriptorTable(2, gpu2);
                list.SetComputeRootUnorderedAccessView(3, cells.GetGPUVirtualAddress());
                list.SetComputeRootUnorderedAccessView(4, points.GetGPUVirtualAddress());
                list.SetPipelineState(&raise_pso.1);
                list.Dispatch(1, 1, 1);

                list.ResourceBarrier(&[transition(&light_tex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                copy_tex(&light_rb, true, &light_tex, false, 8, 8, tex_pitch as u32, DXGI_FORMAT_R32_UINT);
                list.ResourceBarrier(&[transition(&light_tex, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
                list.Close().unwrap();
                queue.ExecuteCommandLists(&[Some(list.clone().into())]);
                fence_val += 1;
                queue.Signal(&fence, fence_val).unwrap();
                if fence.GetCompletedValue() < fence_val {
                    fence.SetEventOnCompletion(fence_val, event).unwrap();
                    WaitForSingleObject(event, INFINITE);
                }

                let mut out_ptr = std::ptr::null_mut();
                light_rb.Map(0, None, Some(&mut out_ptr)).unwrap();
                let raw = std::slice::from_raw_parts(out_ptr.cast::<u32>(), 8);
                let mut unpacked = [[0.0f32; 3]; 8];
                for i in 0..8 {
                    unpacked[i] = unpack_r9g9b9e5(raw[i]);
                }
                light_rb.Unmap(0, None);
                unpacked
            };

            // Frame-1 fallback (`level=0.8, constant=0.16`):
            let f1 = run_raise(0.8, 0.16);
            assert!((f1[0][2] - 0.9).abs() < 0.02, "true sky d=0 must remain untouched, got {:?}", f1[0]);
            assert!(f1[1][2] < 0.25, "distant geometry (c.z > 900) must scrub blue-violet poison, got {:?}", f1[1]);
            assert!(f1[2][2] < 0.25, "near geometry must scrub blue-violet poison, got {:?}", f1[2]);
            assert!(f1[3][2] < 1.0, "bright spike must be energy-clamped on Frame 1, got {:?}", f1[3]);
            assert!((f1[4][0] - 0.16).abs() < 0.02, "dark corner must rise to neutral fallback, got {:?}", f1[4]);

            // Estimate mode (`level=0.8, constant=0.0`) with poisoned blue points (`[0, 0, 20]`):
            let est = run_raise(0.8, 0.0);
            assert!(est[1][2] < 0.3, "scrub_found_estimate must prevent points blue poison on distant geo, got {:?}", est[1]);
            assert!(est[2][2] < 0.3, "scrub_found_estimate must prevent points blue poison on near geo, got {:?}", est[2]);

            let _ = windows::Win32::Foundation::CloseHandle(event);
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
}
