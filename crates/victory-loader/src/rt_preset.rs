//! PC ray-tracing GI preset tuning (`VICTORY_RT_PRESET`).
//!
//! Ported from `ReTerryDavis/ReVIctory` commit `40b5f9c` (GPL-3.0).
//!
//! On the supported retail build, the runtime's GI quality preset table holds
//! 256-byte entries, with Preset 1 (`globalIlluminationQuality = 1`, Series X
//! live) at image RVA [`PRESET1_AT`]. Documented fields:
//! - `+0x04` (`u32`): max depth layers / probes per 32x32 tile (`4` in P1, `2` in P0)
//! - `+0x08` (`f32`): ScreenProbe ray-count multiplier (`1.0` in stock presets)
//! - `+0x20/+0x24/+0x28` (`[u32; 3]`): RT VBuffer / Reflection / Alpha resolution
//!   divisor shifts (`1` = half-res in stock, `2` = quarter-res)
//! - `+0x40` (`u32`): GI ray/probe budget (`24` in P1, `12` in P0)
//! - `+0x50..+0x5c` (`[f32; 4]`): glossy reflection roughness cutoff `[0.3, 0.4, 0.3, 0.3]`
//! - `+0x80..+0xac` (`[f32; 12]`): specular roughness ramps (`0.75..1.0` in P1, `0.5..1.0` in P0)
//! - `+0xbc..+0xc0` (`[u8; 5]`): GI pass/feature enable flags (`1` in P1, `0` in P0)
//!   (`+0xbc/+0xbd/+0xbe` Opaque/Water/Alpha reflection flags; `+0xbf/+0xc0` RT shadow subpasses)
//! - `+0xdc..+0xe4` (`[f32; 3]`): far trace distances (`50.0` in P1, `0.0` in P0)
//! - `+0xf8` (`u32`): GI cache buffer capacity tier (`5` in P1, `3` in P0)
//!
//! By default (`VICTORY_RT_PRESET` unset or empty), [`Preset::NoRt`] is
//! automatically enabled whenever ray tracing is off (`VICTORY_BVH_BUILDER != 1`
//! and `VICTORY_HW_RT != 1`), and can be disabled with the kill switch
//! `VICTORY_RT_PRESET=off` (`0` / `stock`).
//!
//! Clean-room verification: instead of embedding stock binary table bytes,
//! all 256 bytes at [`PRESET1_AT`] are verified against both the build hash
//! (`b99f876b74d4a77f`) and [`EXPECTED_PRESET1_HASH`] (BLAKE3) plus the stock
//! field invariants before patching. Another build is left untouched.

/// Image RVA of GI Preset 1 (`globalIlluminationQuality = 1`, Series X live).
pub const PRESET1_AT: usize = 0x6b4d860;
/// Size of one GI preset entry in bytes.
pub const PRESET_LEN: usize = 256;
/// BLAKE3 hex digest of the exact 256-byte stock Preset 1 entry.
pub const EXPECTED_PRESET1_HASH: &str =
    "10cdf268f23c7e72757502a4917fc44c7ebc8061086bf5611b29b8cb32a3fa2f";

/// Selected PC RT tuning profile (`VICTORY_RT_PRESET`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preset {
    Balanced,
    Performance,
    /// Minimal ScreenProbe / RT overhead when ray tracing is off (ambient
    /// stand-in supplies diffuse/specular lighting, so ScreenProbe GI rays and
    /// RT shadow subpasses are wasted while half-res SSR/water flags stay stock).
    NoRt,
}

impl Preset {
    pub fn name(self) -> &'static str {
        match self {
            Preset::Balanced => "balanced",
            Preset::Performance => "performance",
            Preset::NoRt => "nort",
        }
    }

    /// Applies this profile's overrides onto a verified 256-byte stock Preset 1 buffer.
    pub fn apply_to(self, out: &mut [u8; PRESET_LEN]) {
        let put_u32 = |buf: &mut [u8; PRESET_LEN], off: usize, v: u32| {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        let put_f32 = |buf: &mut [u8; PRESET_LEN], off: usize, v: f32| {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        match self {
            Preset::Balanced => {
                // Halve probes per tile (+0x04: 4 -> 2), ScreenProbe rays (+0x08: 1.0 -> 0.5),
                // and GI budget (+0x40: 24 -> 12) while keeping half-res VBuffer
                // (+0x20/+0x24/+0x28 = 1) and all P1 feature flags (+0xbc..+0xc0).
                // Tighten glossy roughness cutoff to P0's [0.2, 0.3] and trim trace distance 50 -> 35.
                put_u32(out, 0x04, 2);
                put_f32(out, 0x08, 0.5);
                put_u32(out, 0x40, 12);
                for (off, v) in [(0x50, 0.2f32), (0x54, 0.3), (0x58, 0.2), (0x5c, 0.2)] {
                    put_f32(out, off, v);
                }
                for off in [0xdc, 0xe0, 0xe4] {
                    put_f32(out, off, 35.0);
                }
            }
            Preset::Performance => {
                // Halve probes per tile (4 -> 2) and GI budget (24 -> 12), cut ScreenProbe
                // rays (+0x08: 1.0 -> 0.35), and drop RT VBuffer / Reflection / Alpha targets
                // from half-res (1) to quarter-res (2). Apply tighter glossy cutoff
                // [0.15, 0.25], P0 specular ramps, P0 extra-subpass flags off, and P0's
                // smaller GI cache tier (5 -> 3).
                put_u32(out, 0x04, 2);
                put_f32(out, 0x08, 0.35);
                for off in [0x20, 0x24, 0x28] {
                    put_u32(out, off, 2);
                }
                put_u32(out, 0x40, 12);
                for (off, v) in [(0x50, 0.15f32), (0x54, 0.25), (0x58, 0.15), (0x5c, 0.15)] {
                    put_f32(out, off, v);
                }
                for base in [0x80, 0x90, 0xa0] {
                    put_f32(out, base, 0.5);
                    put_f32(out, base + 4, 1.0);
                    put_f32(out, base + 8, 0.5);
                    put_f32(out, base + 12, 0.5);
                }
                for off in 0xbc..=0xc0 {
                    out[off] = 0;
                }
                for off in [0xdc, 0xe0, 0xe4] {
                    put_f32(out, off, 0.0);
                }
                put_u32(out, 0xf8, 3);
            }
            Preset::NoRt => {
                // When ray tracing is off, keep stock half-res reflection targets
                // (+0x20/+0x24/+0x28 = 1) and Opaque/Water/Alpha reflection flags
                // (+0xbc/+0xbd/+0xbe = 1) so SSR and water temporal resolve stay
                // aligned (quarter-res +0x24=2 causes a 50% screen seam and water
                // trailing). Cut unused ScreenProbe GI rays 8x, shrink tile layers
                // (4 -> 1) and GI budget (24 -> 4), disable RT shadow subpasses
                // (+0xbf/+0xc0 = 0), zero GI far-trace distances, and shrink the
                // GI cache tier (5 -> 3).
                put_u32(out, 0x04, 1);
                put_f32(out, 0x08, 0.125);
                put_u32(out, 0x40, 4);
                out[0xbf] = 0;
                out[0xc0] = 0;
                for off in [0xdc, 0xe0, 0xe4] {
                    put_f32(out, off, 0.0);
                }
                put_u32(out, 0xf8, 3);
            }
        }
    }
}

fn u32_at(buf: &[u8; PRESET_LEN], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().expect("4-byte u32 slice"))
}

fn f32_at(buf: &[u8; PRESET_LEN], off: usize) -> f32 {
    f32::from_le_bytes(buf[off..off + 4].try_into().expect("4-byte f32 slice"))
}

/// Verifies the documented stock Preset 1 field values before patching.
pub fn stock_fields_ok(buf: &[u8; PRESET_LEN]) -> bool {
    u32_at(buf, 0x00) == 32
        && u32_at(buf, 0x04) == 4
        && f32_at(buf, 0x08) == 1.0
        && u32_at(buf, 0x20) == 1
        && u32_at(buf, 0x24) == 1
        && u32_at(buf, 0x28) == 1
        && u32_at(buf, 0x40) == 24
        && buf[0xbc..=0xc0] == [1, 1, 1, 1, 1]
        && f32_at(buf, 0xdc) == 50.0
        && f32_at(buf, 0xe0) == 50.0
        && f32_at(buf, 0xe4) == 50.0
        && u32_at(buf, 0xf8) == 5
}

/// Parses an explicit `VICTORY_RT_PRESET` value (`balanced` / `performance` / `nort`;
/// `0` / `off` / `stock` / unset: `None`).
pub fn parse(set: Option<&str>) -> Option<Preset> {
    match set.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("balanced" | "1") => Some(Preset::Balanced),
        Some("performance" | "perf" | "2") => Some(Preset::Performance),
        Some("nort" | "no_rt" | "minimal" | "3") => Some(Preset::NoRt),
        _ => None,
    }
}

fn env_flag_enabled(val: Option<&str>) -> bool {
    val.map(str::trim).is_some_and(|v| !v.is_empty() && v != "0")
}

/// Resolves the effective preset from `VICTORY_RT_PRESET`, `VICTORY_BVH_BUILDER`,
/// and `VICTORY_HW_RT`.
///
/// When `VICTORY_RT_PRESET` is unset or empty and ray tracing is off, [`Preset::NoRt`]
/// is selected automatically; `VICTORY_RT_PRESET=off` (`0` / `stock`) disables it.
pub fn resolve_preset(
    rt_preset: Option<&str>,
    bvh_builder: Option<&str>,
    hw_rt: Option<&str>,
) -> Option<Preset> {
    let trimmed = rt_preset.map(str::trim).filter(|s| !s.is_empty());
    match trimmed.map(str::to_ascii_lowercase).as_deref() {
        None => {
            let rt_on = env_flag_enabled(bvh_builder) || env_flag_enabled(hw_rt);
            (!rt_on).then_some(Preset::NoRt)
        }
        Some("0" | "off" | "stock" | "false" | "none") => None,
        Some(other) => {
            let parsed = parse(Some(other));
            if parsed.is_none() {
                tracing::warn!(
                    value = other,
                    "rt preset: unknown VICTORY_RT_PRESET value; leaving stock preset"
                );
            }
            parsed
        }
    }
}

/// Returns the requested or auto-selected preset for this process.
pub fn asked() -> Option<Preset> {
    let rt_preset = std::env::var("VICTORY_RT_PRESET").ok();
    let bvh_builder = std::env::var("VICTORY_BVH_BUILDER").ok();
    let hw_rt = std::env::var("VICTORY_HW_RT").ok();
    resolve_preset(
        rt_preset.as_deref(),
        bvh_builder.as_deref(),
        hw_rt.as_deref(),
    )
}

/// What became of the patch site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Patched {
    Done,
    /// Image build or bytes at [`PRESET1_AT`] do not match expected stock: left alone.
    Differs,
    Failed(&'static str),
}

/// Checks `hash` and `image` (`size` bytes at `base`) and patches Preset 1 at
/// `base + PRESET1_AT` when all 256 stock bytes match [`EXPECTED_PRESET1_HASH`]
/// and [`stock_fields_ok`].
///
/// # Safety
/// The image stays mapped and no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn apply(base: usize, size: usize, hash: &blake3::Hash, preset: Preset) -> Patched {
    if !hash.to_hex().starts_with(crate::hooks::SUPPORTED_RETAIL_BUILD) {
        tracing::warn!("rt preset: not patched, title build hash does not match supported retail build");
        return Patched::Differs;
    }
    // SAFETY: caller's contract.
    unsafe { apply_at(base, size, PRESET1_AT, EXPECTED_PRESET1_HASH, preset) }
}

#[cfg(windows)]
unsafe fn apply_at(
    base: usize,
    size: usize,
    site_at: usize,
    expected_hash: &str,
    preset: Preset,
) -> Patched {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};

    let done = (|| {
        if base.checked_add(site_at).is_none()
            || site_at.checked_add(PRESET_LEN).is_none_or(|end| end > size)
        {
            return Patched::Failed("outside the image");
        }
        let at = base + site_at;
        // SAFETY: inside the mapped image (checked above).
        let there = unsafe { std::slice::from_raw_parts(at as *const u8, PRESET_LEN) };
        let Ok(stock): Result<[u8; PRESET_LEN], _> = there.try_into() else {
            return Patched::Failed("unexpected preset length");
        };
        if blake3::hash(&stock).to_hex().as_str() != expected_hash || !stock_fields_ok(&stock) {
            return Patched::Differs;
        }
        let mut patched = stock;
        preset.apply_to(&mut patched);
        let mut old = 0;
        // SAFETY: the 256-byte preset in `.data`, made writable for this write
        // and restored before any title code runs.
        unsafe {
            if VirtualProtect(at as *const _, PRESET_LEN, PAGE_READWRITE, &mut old) == 0 {
                return Patched::Failed("Windows would not make it writable");
            }
            std::ptr::copy_nonoverlapping(patched.as_ptr(), at as *mut u8, PRESET_LEN);
            VirtualProtect(at as *const _, PRESET_LEN, old, &mut old);
        }
        Patched::Done
    })();

    let offset = format_args!("{site_at:#x}");
    match done {
        Patched::Done => tracing::info!(
            site = %offset,
            preset = preset.name(),
            "rt preset: patched GI preset 1 table (VICTORY_RT_PRESET)"
        ),
        Patched::Differs => tracing::warn!(
            site = %offset,
            "rt preset: not patched, GI preset 1 bytes differ from expected (another build?)"
        ),
        Patched::Failed(why) => tracing::warn!(site = %offset, why, "rt preset: not patched"),
    }
    done
}

/// Applies the asked (or auto-selected RT-off `nort`) preset if enabled.
///
/// # Safety
/// Same as [`apply`].
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize, hash: &blake3::Hash) -> Option<(Preset, Patched)> {
    let preset = asked()?;
    // SAFETY: caller's contract.
    Some((preset, unsafe { apply(base, size, hash, preset) }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Constructs the 256-byte stock Preset 1 structure from typed field values
    /// (clean-room representation; verified against [`EXPECTED_PRESET1_HASH`]).
    fn synthetic_stock_preset1() -> [u8; PRESET_LEN] {
        let mut b = [0u8; PRESET_LEN];
        let put_u32 = |buf: &mut [u8; PRESET_LEN], off: usize, v: u32| {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        let put_f32 = |buf: &mut [u8; PRESET_LEN], off: usize, v: f32| {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        put_u32(&mut b, 0x00, 32);
        put_u32(&mut b, 0x04, 4);
        put_f32(&mut b, 0x08, 1.0);
        put_f32(&mut b, 0x0c, 2.0);
        b[0x10] = 1;
        b[0x11] = 1;
        for (off, val) in [
            (0x20, 1u32),
            (0x24, 1),
            (0x28, 1),
            (0x2c, 2),
            (0x30, 2),
            (0x34, 1),
            (0x38, 4),
            (0x3c, 1),
            (0x40, 24),
        ] {
            put_u32(&mut b, off, val);
        }
        for (off, val) in [
            (0x50, 0.3f32),
            (0x54, 0.4),
            (0x58, 0.3),
            (0x5c, 0.3),
            (0x60, 0.5),
            (0x64, 1.0),
            (0x68, 0.5),
            (0x6c, 0.5),
            (0x70, 0.25),
            (0x74, 0.75),
            (0x78, 0.25),
            (0x7c, 0.25),
        ] {
            put_f32(&mut b, off, val);
        }
        for base in [0x80, 0x90, 0xa0] {
            put_f32(&mut b, base, 0.75);
            put_f32(&mut b, base + 4, 1.0);
            put_f32(&mut b, base + 8, 0.75);
            put_f32(&mut b, base + 12, 0.75);
        }
        for off in [0xb0, 0xb4, 0xb8] {
            put_f32(&mut b, off, 1.0);
        }
        for off in 0xbc..=0xc0 {
            b[off] = 1;
        }
        for (off, val) in [
            (0xc4, 1u32),
            (0xc8, 1),
            (0xcc, 4),
            (0xd0, 4),
            (0xd4, 3),
            (0xd8, 4),
        ] {
            put_u32(&mut b, off, val);
        }
        for off in [0xdc, 0xe0, 0xe4] {
            put_f32(&mut b, off, 50.0);
        }
        put_u32(&mut b, 0xf0, 16);
        put_u32(&mut b, 0xf8, 5);
        b
    }

    #[test]
    fn parses_presets_and_auto_nort() {
        assert_eq!(parse(None), None);
        assert_eq!(parse(Some("")), None);
        assert_eq!(parse(Some("0")), None);
        assert_eq!(parse(Some("off")), None);
        assert_eq!(parse(Some("stock")), None);
        assert_eq!(parse(Some("balanced")), Some(Preset::Balanced));
        assert_eq!(parse(Some("1")), Some(Preset::Balanced));
        assert_eq!(parse(Some("performance")), Some(Preset::Performance));
        assert_eq!(parse(Some("perf")), Some(Preset::Performance));
        assert_eq!(parse(Some("2")), Some(Preset::Performance));
        assert_eq!(parse(Some("nort")), Some(Preset::NoRt));
        assert_eq!(parse(Some("no_rt")), Some(Preset::NoRt));
        assert_eq!(parse(Some("minimal")), Some(Preset::NoRt));
        assert_eq!(parse(Some("3")), Some(Preset::NoRt));

        // Auto-enabled when RT is off; suppressed when RT is on or kill switch is set.
        assert_eq!(resolve_preset(None, None, None), Some(Preset::NoRt));
        assert_eq!(resolve_preset(Some(""), Some("0"), Some("0")), Some(Preset::NoRt));
        assert_eq!(resolve_preset(None, Some("1"), None), None);
        assert_eq!(resolve_preset(None, None, Some("1")), None);
        assert_eq!(resolve_preset(Some("off"), None, None), None);
        assert_eq!(resolve_preset(Some("0"), Some("0"), Some("0")), None);
        assert_eq!(resolve_preset(Some("stock"), None, None), None);
        assert_eq!(resolve_preset(Some("balanced"), Some("1"), None), Some(Preset::Balanced));
        assert_eq!(resolve_preset(Some("nort"), Some("1"), None), Some(Preset::NoRt));
        assert_eq!(resolve_preset(Some("invalid"), None, None), None);
    }

    #[test]
    fn preset_fields_match_expected_layout() {
        let stock = synthetic_stock_preset1();
        assert_eq!(blake3::hash(&stock).to_hex().as_str(), EXPECTED_PRESET1_HASH);
        assert!(stock_fields_ok(&stock));

        let mut bal = stock;
        Preset::Balanced.apply_to(&mut bal);
        assert_eq!(u32_at(&bal, 0x04), 2);
        assert_eq!(f32_at(&bal, 0x08), 0.5);
        assert_eq!(u32_at(&bal, 0x20), 1);
        assert_eq!(u32_at(&bal, 0x24), 1);
        assert_eq!(u32_at(&bal, 0x28), 1);
        assert_eq!(u32_at(&bal, 0x40), 12);
        assert_eq!(f32_at(&bal, 0x50), 0.2);
        assert_eq!(f32_at(&bal, 0x54), 0.3);
        assert_eq!(bal[0xbc..=0xc0], [1, 1, 1, 1, 1]);
        assert_eq!(f32_at(&bal, 0xdc), 35.0);
        assert_eq!(u32_at(&bal, 0xf8), 5);

        let mut perf = stock;
        Preset::Performance.apply_to(&mut perf);
        assert_eq!(u32_at(&perf, 0x04), 2);
        assert_eq!(f32_at(&perf, 0x08), 0.35);
        assert_eq!(u32_at(&perf, 0x20), 2);
        assert_eq!(u32_at(&perf, 0x24), 2);
        assert_eq!(u32_at(&perf, 0x28), 2);
        assert_eq!(u32_at(&perf, 0x40), 12);
        assert_eq!(f32_at(&perf, 0x50), 0.15);
        assert_eq!(f32_at(&perf, 0x54), 0.25);
        assert_eq!(perf[0xbc..=0xc0], [0, 0, 0, 0, 0]);
        assert_eq!(f32_at(&perf, 0xdc), 0.0);
        assert_eq!(u32_at(&perf, 0xf8), 3);

        let mut nort = stock;
        Preset::NoRt.apply_to(&mut nort);
        assert_eq!(u32_at(&nort, 0x04), 1);
        assert_eq!(f32_at(&nort, 0x08), 0.125);
        // Half-res reflection targets and Opaque/Water/Alpha flags stay stock.
        assert_eq!(u32_at(&nort, 0x20), 1);
        assert_eq!(u32_at(&nort, 0x24), 1);
        assert_eq!(u32_at(&nort, 0x28), 1);
        assert_eq!(u32_at(&nort, 0x40), 4);
        assert_eq!(nort[0xbc..=0xc0], [1, 1, 1, 0, 0]);
        assert_eq!(f32_at(&nort, 0xdc), 0.0);
        assert_eq!(f32_at(&nort, 0xe0), 0.0);
        assert_eq!(f32_at(&nort, 0xe4), 0.0);
        assert_eq!(u32_at(&nort, 0xf8), 3);
    }

    #[cfg(windows)]
    #[test]
    fn patches_matching_image_and_rejects_mismatched() {
        let stock = synthetic_stock_preset1();
        let mut fake = vec![0u8; 512];
        fake[64..64 + PRESET_LEN].copy_from_slice(&stock);

        // SAFETY: `fake` is a live writable buffer of 512 bytes.
        let r1 = unsafe {
            apply_at(
                fake.as_mut_ptr() as usize,
                fake.len(),
                64,
                EXPECTED_PRESET1_HASH,
                Preset::NoRt,
            )
        };
        assert_eq!(r1, Patched::Done);
        let mut expected = stock;
        Preset::NoRt.apply_to(&mut expected);
        assert_eq!(&fake[64..64 + PRESET_LEN], &expected);

        // Applying a second time must refuse because bytes no longer match stock.
        // SAFETY: same buffer.
        let r2 = unsafe {
            apply_at(
                fake.as_mut_ptr() as usize,
                fake.len(),
                64,
                EXPECTED_PRESET1_HASH,
                Preset::Balanced,
            )
        };
        assert_eq!(r2, Patched::Differs);

        // Unknown executable build hash must refuse before dereferencing `base`.
        let other = blake3::hash(b"other-build");
        // SAFETY: unknown build hash returns before touching `base`.
        assert_eq!(unsafe { apply(0, 0, &other, Preset::NoRt) }, Patched::Differs);

        // Out-of-bounds site fails safely without writing.
        // SAFETY: checked against `fake.len()`.
        assert_eq!(
            unsafe {
                apply_at(
                    fake.as_mut_ptr() as usize,
                    fake.len(),
                    400,
                    EXPECTED_PRESET1_HASH,
                    Preset::NoRt,
                )
            },
            Patched::Failed("outside the image")
        );
    }
}
