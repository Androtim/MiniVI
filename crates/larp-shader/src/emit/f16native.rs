//! `LARP_F16_NATIVE`: the console's 16-bit float results, narrowed from the
//! f32 the lowering computes them in, by a shorter sequence that gives the
//! same bits as the emulation (`Lower::f16_emulated`) for every input.
//!
//! What the emulation costs: 43 operations per narrowing (round to nearest
//! even; 27 toward zero), most of them the path of results below the
//! smallest normal half (a variable shift with a sticky bit and a tie test),
//! and the infinity, overflow and NaN selects.
//!
//! The short form uses only operations whose result D3D fixes exactly:
//! integer arithmetic, bit casts, `Round_ne` / `Round_z` (to an integer,
//! exact by definition) and `fptoui` of an integer-valued float under 2^11.
//! It needs no device feature beyond SM 6.6. (When VODKA's `FAST_FP` path is
//! active, `Lower::f16_bits` keeps its 1-op `legacyF32ToF16` fast path.)
//!
//! Modes (unset, `1`, `on`: short exact form by default; `0`, `off`: 43-op emulation):
//! - `report`: emulation unchanged; every narrowing the lowering emits is
//!   counted by its producing operation, per program and in total.
//! - `1` (default): the short exact form (19–24 ops) at every non-`FAST_FP`
//!   narrowing; the same counts.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::Mutex;

use crate::native::HwStage;

/// The mode of [`f16_native`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum F16Native {
    Off,
    Report,
    Live,
}

impl F16Native {
    /// The switch's value for this mode.
    pub fn name(self) -> &'static str {
        match self {
            F16Native::Off => "0",
            F16Native::Report => "report",
            F16Native::Live => "1",
        }
    }
}

/// The mode of a switch value (`None`: unset -> ON by default); the second is
/// the value when it is none of the known ones (then off).
fn parse(v: Option<&str>) -> (F16Native, Option<String>) {
    let Some(v) = v else {
        return (F16Native::Live, None);
    };
    let v = v.trim().to_ascii_lowercase();
    match v.as_str() {
        "0" | "off" => (F16Native::Off, None),
        "report" => (F16Native::Report, None),
        "" | "1" | "on" => (F16Native::Live, None),
        _ => (F16Native::Off, Some(v)),
    }
}

/// The switch as set (read once), and the value it was set to when that is
/// none of the known ones (then off).
pub fn f16_native_setting() -> (F16Native, Option<&'static str>) {
    static SET: std::sync::OnceLock<(F16Native, Option<&'static str>)> = std::sync::OnceLock::new();
    *SET.get_or_init(|| {
        let v = std::env::var_os("LARP_F16_NATIVE");
        let (mode, unknown) = parse(v.as_ref().map(|v| v.to_string_lossy()).as_deref());
        (mode, unknown.map(|u| &*Box::leak(u.into_boxed_str())))
    })
}

/// The mode translations run in (`LARP_F16_NATIVE`).
pub fn f16_native() -> F16Native {
    f16_native_setting().0
}

/// Whether translations take the short form: the only value that changes
/// the DXIL, so the only one in the shader cache's key.
pub fn f16_native_live() -> bool {
    f16_native() == F16Native::Live
}

/// Operations per narrowing (code count, before the clean-up passes): the
/// emulation, and the short form (rounded; exact).
pub const OPS_EMULATED: [u64; 2] = [43, 27];
pub const OPS_SHORT: [u64; 2] = [24, 22];
pub const OPS_SHORT_EXACT: u64 = 19;

/// One kind's narrowings in a lowering.
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct Kind {
    pub sites: u64,
    /// Of them: results that are already a half (the exact form).
    pub exact: u64,
    /// Of them: rounded toward zero (MODE, or `v_cvt_pkrtz`).
    pub rtz: u64,
    /// Operations emitted at them (counted in the module).
    pub ops: u64,
    /// Of them: taken in the short form (`1`), else kept in the emulation.
    pub short: u64,
    /// The per-site code counts of the two forms at them: emulation, short form.
    pub code: [u64; 2],
}

impl Kind {
    fn merge(&mut self, k: &Kind) {
        self.sites += k.sites;
        self.exact += k.exact;
        self.rtz += k.rtz;
        self.ops += k.ops;
        self.short += k.short;
        self.code[0] += k.code[0];
        self.code[1] += k.code[1];
    }
}

/// A lowering's narrowings by producing operation.
#[derive(Default, Clone, Debug)]
pub(crate) struct Sites {
    pub by_kind: BTreeMap<String, Kind>,
}

impl Sites {
    pub fn add(&mut self, kind: &str, exact: bool, rtz: bool, short: bool, ops: u64) {
        let k = match self.by_kind.get_mut(kind) {
            Some(k) => k,
            None => self.by_kind.entry(kind.to_owned()).or_default(),
        };
        k.sites += 1;
        k.exact += u64::from(exact);
        k.rtz += u64::from(rtz);
        k.ops += ops;
        k.short += u64::from(short);
        k.code[0] += OPS_EMULATED[usize::from(rtz)];
        k.code[1] += if exact { OPS_SHORT_EXACT } else { OPS_SHORT[usize::from(rtz)] };
    }

    fn total(&self) -> Kind {
        let mut t = Kind::default();
        for k in self.by_kind.values() {
            t.merge(k);
        }
        t
    }
}

thread_local! {
    /// The lowerings of the program being emitted on this thread (several forms may be
    /// tried): by a hash of their DXIL, so the one that stands is the one counted.
    static ATTEMPTS: RefCell<Vec<(u64, Sites)>> = const { RefCell::new(Vec::new()) };
}

#[allow(dead_code)]
fn dxil_key(dxil: &[u8]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    dxil.hash(&mut h);
    h.finish()
}

/// Before a program's forms are tried.
#[allow(dead_code)]
pub(super) fn begin() {
    if f16_native() != F16Native::Off {
        ATTEMPTS.with_borrow_mut(Vec::clear);
    }
}

/// A lowering that produced `dxil`, with its narrowings.
#[allow(dead_code)]
pub(super) fn attempt(dxil: &[u8], sites: Sites) {
    if f16_native() != F16Native::Off {
        let key = dxil_key(dxil);
        ATTEMPTS.with_borrow_mut(|a| a.push((key, sites)));
    }
}

struct Program {
    hash: u64,
    stage: HwStage,
    sites: Sites,
}

#[allow(dead_code)]
#[derive(Default)]
struct Tally {
    seen: HashSet<u64>,
    programs: u64,
    total: Sites,
    with_sites: Vec<Program>,
    /// Programs whose standing form was not found among the attempts (the last one taken).
    unmatched: u64,
}

static TALLY: Mutex<Option<Tally>> = Mutex::new(None);

/// The program (hash `hash`, of `stage`) was emitted as `dxil`: its standing
/// lowering's narrowings counted, once per program.
#[allow(dead_code)]
pub(super) fn settle(hash: u64, stage: HwStage, dxil: &[u8]) {
    if f16_native() == F16Native::Off {
        return;
    }
    let key = dxil_key(dxil);
    let (sites, matched) = ATTEMPTS.with_borrow_mut(|a| {
        let found = a.iter().rposition(|(k, _)| *k == key);
        let r = match found {
            Some(i) => (a.swap_remove(i).1, true),
            None => (a.pop().map(|x| x.1).unwrap_or_default(), false),
        };
        a.clear();
        r
    });
    let mut t = TALLY.lock().unwrap_or_else(|e| e.into_inner());
    let t = t.get_or_insert_with(Tally::default);
    if !t.seen.insert(hash) {
        return;
    }
    t.programs += 1;
    t.unmatched += u64::from(!matched);
    for (name, k) in &sites.by_kind {
        t.total.by_kind.entry(name.clone()).or_default().merge(k);
    }
    if !sites.by_kind.is_empty() {
        t.with_sites.push(Program { hash, stage, sites });
    }
}

fn kinds_text(s: &Sites) -> String {
    let mut kinds: Vec<(&String, &Kind)> = s.by_kind.iter().collect();
    kinds.sort_by(|a, b| b.1.sites.cmp(&a.1.sites).then(a.0.cmp(b.0)));
    kinds
        .iter()
        .map(|(name, k)| format!("{name} {}", k.sites))
        .collect::<Vec<_>>()
        .join(", ")
}

/// The tally as one line (`None` with the switch off): narrowings by
/// producing operation, how many the short form takes, the operations
/// emitted and the top 20 programs by narrowings.
pub fn summary() -> Option<String> {
    let mode = f16_native();
    if mode == F16Native::Off {
        return None;
    }
    let t = TALLY.lock().unwrap_or_else(|e| e.into_inner());
    let empty = Tally::default();
    let t = t.as_ref().unwrap_or(&empty);
    let total = t.total.total();
    let [emulated, short] = total.code;
    let mut top: Vec<&Program> = t.with_sites.iter().collect();
    top.sort_by(|a, b| b.sites.total().sites.cmp(&a.sites.total().sites).then(a.hash.cmp(&b.hash)));
    let top: Vec<String> = top
        .iter()
        .take(20)
        .map(|p| format!("{:016x} {:?} {}", p.hash, p.stage, p.sites.total().sites))
        .collect();
    Some(format!(
        "f16 narrowing (LARP_F16_NATIVE={}, {}): programs translated this run {} ({} with a narrowing{}); \
         narrowings {} (exact-valued {}, toward zero {}); would be replaced {}, replaced {}, kept in the emulation 0 \
         (no reason left: every kind has an exact short form); operations at them emitted {} (emulation {} / short \
         form {} by the per-site code count); by producing operation: {}; top 20 programs by narrowings (hash stage \
         count): {}",
        mode.name(),
        if mode == F16Native::Live { "short exact form emitted" } else { "count only, output unchanged" },
        t.programs,
        t.with_sites.len(),
        if t.unmatched > 0 { format!(", {} counted from their last form tried", t.unmatched) } else { String::new() },
        total.sites,
        total.exact,
        total.rtz,
        total.sites,
        total.short,
        total.ops,
        emulated,
        short,
        if t.total.by_kind.is_empty() { "none".to_owned() } else { kinds_text(&t.total) },
        if top.is_empty() { "none".to_owned() } else { top.join("; ") },
    ))
}

/// One line per program translated this run with a narrowing, most first
/// (`larp translate` prints them with the switch set).
pub fn program_lines() -> Vec<String> {
    if f16_native() == F16Native::Off {
        return Vec::new();
    }
    let t = TALLY.lock().unwrap_or_else(|e| e.into_inner());
    let Some(t) = t.as_ref() else { return Vec::new() };
    let mut ps: Vec<&Program> = t.with_sites.iter().collect();
    ps.sort_by(|a, b| b.sites.total().sites.cmp(&a.sites.total().sites).then(a.hash.cmp(&b.hash)));
    ps.iter()
        .map(|p| {
            let k = p.sites.total();
            format!(
                "f16 narrowing  {:016x} {:?}: {} (exact-valued {}, toward zero {}, short {}, ops {}): {}",
                p.hash,
                p.stage,
                k.sites,
                k.exact,
                k.rtz,
                k.short,
                k.ops,
                kinds_text(&p.sites)
            )
        })
        .collect()
}

/// Producing operations whose f32 result is always a half (or an infinity or
/// a NaN) when no output modifier scales it.
#[allow(dead_code)]
pub(crate) const EXACT_KINDS: &[&str] = &[
    "v_max_f16",
    "v_min_f16",
    "v_max3_f16",
    "v_min3_f16",
    "v_med3_f16",
    "v_trunc_f16",
    "v_floor_f16",
    "v_ceil_f16",
    "v_rndne_f16",
    "v_pk_max_f16",
    "v_pk_min_f16",
];

/// CPU models of the two emitted sequences, operation for operation as
/// `Lower::f16_emulated` and `Lower::f16_short` emit them (u32 wrapping
/// arithmetic; shifts as the hardware takes them, by the low 5 bits).
#[cfg(test)]
pub(crate) mod model {
    pub fn emulated(x: u32, rtz: bool) -> u32 {
        let t = x >> 16;
        let sign = t & 0x8000;
        let a = x & 0x7FFF_FFFF;
        let rebased = a.wrapping_sub(0x3800_0000);
        let normal = if rtz {
            rebased >> 13
        } else {
            let lsb = (rebased >> 13) & 1;
            let up = rebased.wrapping_add(0xFFF).wrapping_add(lsb);
            up >> 13
        };
        let (inf, big) = (0x7C00, if rtz { 0x7BFF } else { 0x7C00 });
        let normal = if normal >= inf { big } else { normal };
        let normal = if a == 0x7F80_0000 { inf } else { normal };
        let e = a >> 23;
        let s = 126u32.wrapping_sub(e);
        let s = if s > 31 { 31 } else { s };
        let mant = (a & 0x7F_FFFF) | 0x80_0000;
        let mant = if e == 0 { 0 } else { mant };
        let q = mant.wrapping_shr(s);
        let den = if rtz {
            q
        } else {
            let s1 = s.wrapping_sub(1);
            let half = mant.wrapping_shr(s1) & 1;
            let below = 1u32.wrapping_shl(s1).wrapping_sub(1);
            let rest = u32::from(mant & below != 0);
            let lsb = q & 1;
            let tie = rest | lsb;
            let up = half & tie;
            q.wrapping_add(up)
        };
        let small = a < 0x3880_0000;
        let r = if small { den } else { normal };
        let is_nan = a > 0x7F80_0000;
        let nan = ((a >> 13) & 0x3FF) | 0x7E00;
        let r = if is_nan { nan } else { r };
        r | sign
    }

    pub fn short(x: u32, rtz: bool, exact: bool) -> u32 {
        let t = x >> 16;
        let sign = t & 0x8000;
        let a = x & 0x7FFF_FFFF;
        let rebased = a.wrapping_sub(0x3800_0000);
        let normal = if exact || rtz {
            rebased >> 13
        } else {
            let lsb = (rebased >> 13) & 1;
            let up = rebased.wrapping_add(0xFFF).wrapping_add(lsb);
            up >> 13
        };
        let inf = 0x7C00;
        let over = normal >= inf;
        let normal = if rtz && !exact {
            let big = if over { 0x7BFF } else { normal };
            if a == 0x7F80_0000 { inf } else { big }
        } else if over {
            inf
        } else {
            normal
        };
        let f = f32::from_bits(a.wrapping_add(0x0C00_0000));
        let f = if exact {
            f
        } else if rtz {
            f.trunc()
        } else {
            f.round_ties_even()
        };
        let den = f as u32;
        let small = a < 0x3880_0000;
        let r = if small { den } else { normal };
        let is_nan = a > 0x7F80_0000;
        let nan = ((a >> 13) & 0x3FF) | 0x7E00;
        let r = if is_nan { nan } else { r };
        r | sign
    }
}

#[cfg(test)]
mod tests {
    use super::model::{emulated, short};
    use super::{F16Native, parse};

    #[test]
    fn the_switch_parses_with_live_default() {
        assert_eq!(parse(None).0, F16Native::Live);
        assert_eq!(parse(Some("0")).0, F16Native::Off);
        assert_eq!(parse(Some("off")).0, F16Native::Off);
        assert_eq!(parse(Some(" Report ")).0, F16Native::Report);
        assert_eq!(parse(Some("1")).0, F16Native::Live);
        let (mode, unknown) = parse(Some("yes"));
        assert_eq!(mode, F16Native::Off);
        assert_eq!(unknown.as_deref(), Some("yes"));
    }

    /// The f32 of half `h`, exactly, built in f64 (independent of both forms).
    fn widen(h: u32) -> u32 {
        let sign = (h & 0x8000) << 16;
        let e = (h >> 10) & 0x1F;
        let m = h & 0x3FF;
        if e == 0x1F {
            return sign | 0x7F80_0000 | m << 13;
        }
        let v = if e == 0 {
            f64::from(m) * 2f64.powi(-24)
        } else {
            f64::from(m + 1024) * 2f64.powi(e as i32 - 25)
        };
        (v as f32).to_bits() | sign
    }

    /// IEEE binary16 of the f32 `x`, from its exact value in f64: to nearest
    /// even, or toward zero (`rtz`: an overflow gives the largest half). As the
    /// console narrows: an f32 denormal reads as zero; a NaN keeps the top of
    /// its payload, quieted.
    fn ieee(x: u32, rtz: bool) -> u32 {
        let sign = (x >> 16) & 0x8000;
        let a = x & 0x7FFF_FFFF;
        if a > 0x7F80_0000 {
            return sign | 0x7E00 | ((a >> 13) & 0x3FF);
        }
        if a == 0x7F80_0000 {
            return sign | 0x7C00;
        }
        if a < 0x80_0000 {
            return sign;
        }
        sign | ieee_magnitude(f64::from(f32::from_bits(a)), rtz)
    }

    /// The binary16 bits of a finite `v >= 0` (no sign), rounded once from `v`.
    fn ieee_magnitude(v: f64, rtz: bool) -> u32 {
        let sign = 0;
        if v.is_infinite() {
            return 0x7C00;
        }
        let round = |q: f64| if rtz { q.trunc() } else { q.round_ties_even() };
        if v < 2f64.powi(-14) {
            return sign | round(v * 2f64.powi(24)) as u32;
        }
        let mut e = v.log2().floor() as i32;
        // (log2 of a value just under a power of two may round up)
        if 2f64.powi(e) > v {
            e -= 1;
        }
        let mut m = round(v / 2f64.powi(e - 10)) as u32;
        if m == 2048 {
            m = 1024;
            e += 1;
        }
        if e > 15 {
            return sign | if rtz { 0x7BFF } else { 0x7C00 };
        }
        sign | ((e + 15) as u32) << 10 | (m - 1024)
    }

    /// Every half, widened, narrows back to itself in every form; NaNs as the console's.
    #[test]
    fn every_half_round_trips_in_every_form() {
        for h in 0..=0xFFFFu32 {
            let x = widen(h);
            let nan = (h & 0x7FFF) > 0x7C00;
            let want = if nan { (h & 0x8000) | 0x7E00 | (h & 0x3FF) } else { h };
            for rtz in [false, true] {
                assert_eq!(ieee(x, rtz), want, "reference h={h:#06x} rtz={rtz}");
                assert_eq!(emulated(x, rtz), want, "emulation h={h:#06x} rtz={rtz}");
                assert_eq!(short(x, rtz, false), want, "short h={h:#06x} rtz={rtz}");
                assert_eq!(short(x, rtz, true), want, "short exact h={h:#06x} rtz={rtz}");
            }
        }
    }

    /// A fixed sample of f32 bit patterns: every top 19 bits (sign, exponent,
    /// top 10 mantissa bits) with the low 13 bits at the rounding edges and
    /// two pseudo-random values.
    fn sample() -> impl Iterator<Item = u32> {
        const LOW: [u32; 12] = [0, 1, 0x7FF, 0x800, 0x801, 0xFFE, 0xFFF, 0x1000, 0x1001, 0x17FF, 0x1800, 0x1FFF];
        let mut seed = 0x9E37_79B9u32;
        (0..1u32 << 19).flat_map(move |hi| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let r = seed >> 19;
            LOW.iter().copied().chain([r, r ^ 0x1555]).map(move |lo| hi << 13 | lo)
        })
    }

    /// The emulation is IEEE (to nearest even and toward zero) and the short
    /// form is the emulation, bit for bit, on the sample.
    #[test]
    fn sampled_f32_short_form_is_the_emulation_is_ieee() {
        for x in sample() {
            for rtz in [false, true] {
                let e = emulated(x, rtz);
                assert_eq!(e, ieee(x, rtz), "emulation vs IEEE x={x:#010x} rtz={rtz}");
                assert_eq!(short(x, rtz, false), e, "short vs emulation x={x:#010x} rtz={rtz}");
            }
        }
    }

    /// The exact form equals the emulation on every NaN payload (sampled) and infinity.
    #[test]
    fn exact_form_on_nans_and_infinities() {
        for m in (1..0x80_0000u32).step_by(7).chain([0x40_0000, 0x7F_FFFF, 0x1FFF, 0x2000]) {
            for s in [0, 0x8000_0000] {
                let x = s | 0x7F80_0000 | m;
                for rtz in [false, true] {
                    assert_eq!(short(x, rtz, true), emulated(x, rtz), "x={x:#010x} rtz={rtz}");
                }
            }
        }
        for x in [0x7F80_0000u32, 0xFF80_0000] {
            for rtz in [false, true] {
                assert_eq!(short(x, rtz, true), emulated(x, rtz));
            }
        }
    }

    /// Per producing operation: f32 results made as the lowering makes them
    /// (from halves, in f32), narrowed by both forms; the IEEE half operation
    /// on the exact values for sums, differences and products.
    #[test]
    fn per_operation_kind_sampled() {
        let f = |h: u32| f32::from_bits(widen(h));
        let mut seed = 0x1234_5678u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 16
        };
        for _ in 0..400_000 {
            let (ha, hb, hc) = (next(), next(), next());
            let (a, b, c) = (f(ha), f(hb), f(hc));
            let nan_in = [ha, hb, hc].iter().any(|h| (h & 0x7FFF) > 0x7C00);
            let rounded: [(&str, f32); 7] = [
                ("v_add_f16", a + b),
                ("v_sub_f16", a - b),
                ("v_mul_f16", a * b),
                ("v_fma_f16", a.mul_add(b, c)),
                ("v_mad_f16", a * b + c),
                ("v_rcp_f16", 1.0 / a),
                ("v_sqrt_f16", a.abs().sqrt()),
            ];
            for (kind, r) in rounded {
                let x = r.to_bits();
                for rtz in [false, true] {
                    assert_eq!(short(x, rtz, false), emulated(x, rtz), "{kind} x={x:#010x} rtz={rtz}");
                }
                // Sums, differences and products of halves are exact in f64; f32 holds
                // 2 x 11 + 2 bits, so its rounding then ours is the IEEE half result.
                if !nan_in && matches!(kind, "v_add_f16" | "v_sub_f16" | "v_mul_f16") {
                    let (a, b) = (f64::from(a), f64::from(b));
                    let exact = match kind {
                        "v_add_f16" => a + b,
                        "v_sub_f16" => a - b,
                        _ => a * b,
                    };
                    if !exact.is_nan() {
                        let s = if exact.is_sign_negative() { 0x8000 } else { 0 };
                        let want = s | ieee_magnitude(exact.abs(), false);
                        assert_eq!(short(x, false, false), want, "{kind} IEEE x={x:#010x}");
                    }
                }
            }
            let exact_kinds: [(&str, f32); 7] = [
                ("v_max_f16", a.max(b)),
                ("v_min_f16", a.min(b)),
                ("v_med3_f16", a.max(b).min(a.min(b).max(c))),
                ("v_trunc_f16", a.trunc()),
                ("v_floor_f16", a.floor()),
                ("v_ceil_f16", a.ceil()),
                ("v_rndne_f16", a.round_ties_even()),
            ];
            for (kind, r) in exact_kinds {
                let x = r.to_bits();
                for rtz in [false, true] {
                    let e = emulated(x, rtz);
                    assert_eq!(short(x, rtz, true), e, "{kind} exact x={x:#010x} rtz={rtz}");
                    assert_eq!(short(x, rtz, false), e, "{kind} x={x:#010x} rtz={rtz}");
                }
            }
            // Any f32 (v_cvt_f16_f32, d16 loads, interpolation, v_cvt_pkrtz toward zero).
            let any = next() << 16 | next();
            for rtz in [false, true] {
                assert_eq!(short(any, rtz, false), emulated(any, rtz), "any x={any:#010x} rtz={rtz}");
            }
        }
    }

    /// Every f32 bit pattern, both roundings: `cargo test --release -p larp-shader
    /// -- --ignored f16_every_f32`.
    #[test]
    #[ignore = "2^32 inputs; run with --release"]
    fn f16_every_f32() {
        for x in 0..=u32::MAX {
            for rtz in [false, true] {
                assert_eq!(short(x, rtz, false), emulated(x, rtz), "x={x:#010x} rtz={rtz}");
            }
        }
    }
}
