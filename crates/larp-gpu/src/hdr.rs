//! HDR10 presentation (`LARP_HDR=1`): queries the host display's HDR luminance
//! via `IDXGIOutput6::GetDesc1` for `XDisplayTryEnableHdrMode` and configures
//! the swap chain color space (`DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020`).
//!
//! Ported from Darner (`host/hdr.rs`, GPL-3.0-or-later).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709,
    DXGI_FORMAT, DXGI_FORMAT_R10G10B10A2_UNORM,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_OUTPUT_DESC1, IDXGIFactory1, IDXGIOutput6, IDXGISwapChain3,
};
use windows::core::Interface;

static HDR_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Whether HDR10 output was opted in via `LARP_HDR=1`.
pub fn hdr_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("LARP_HDR").is_some_and(|v| v == "1")
            || std::env::var_os("DARNER_HDR").is_some_and(|v| v == "1")
    })
}

/// Whether the swap chain is currently presenting in HDR10 (PQ / BT.2020).
pub fn hdr_active() -> bool {
    HDR_ACTIVE.load(Ordering::Relaxed)
}

/// The title's paper white slider (`graphics.hdrIntensity`, 0..=100), once
/// its settings have been applied; `u32::MAX` before.
static TITLE_INTENSITY: AtomicU32 = AtomicU32::new(u32::MAX);

/// Sets the title's paper white slider (0..=100) as its settings carry it.
pub fn set_title_intensity(v: u32) {
    let v = v.min(100);
    if TITLE_INTENSITY.swap(v, Ordering::Relaxed) != v {
        tracing::info!(
            slider = v,
            nits = intensity_nits(v),
            "HDR: the title's paper white slider sets the interface's white"
        );
    }
}

/// Interface white in nits for the title's paper white slider.
///
/// Measured on the title's scene (PQ screenshots at 0, 50 and 100): the
/// slider multiplies the scene's brightness by about 5.8 from 0 to 50, a
/// straight line `1 + 0.096 * slider`. Anchored by eye so the title's
/// default (50) gives 300 nits: 52 nits at 0, 226 at 35, 548 at 100.
fn intensity_nits(slider: u32) -> f32 {
    const DEFAULT_SLIDER: f32 = 50.0;
    const WHITE_AT_DEFAULT: f32 = 300.0;
    const SLOPE: f32 = 0.096;
    let scale = |x: f32| 1.0 + SLOPE * x;
    WHITE_AT_DEFAULT * scale(slider as f32) / scale(DEFAULT_SLIDER)
}

/// SDR interface white in nits on an HDR10 output: `LARP_HDR_PAPER_WHITE`
/// (80..=500) if set, else the title's paper white slider
/// ([`set_title_intensity`]), else 150 until the title's settings are read.
pub fn paper_white() -> f32 {
    static OVERRIDE: OnceLock<Option<f32>> = OnceLock::new();
    let forced = *OVERRIDE.get_or_init(|| {
        std::env::var("LARP_HDR_PAPER_WHITE")
            .or_else(|_| std::env::var("DARNER_HDR_PAPER_WHITE"))
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .map(|v| v.clamp(80.0, 500.0))
    });
    if let Some(nits) = forced {
        return nits;
    }
    match TITLE_INTENSITY.load(Ordering::Relaxed) {
        u32::MAX => 150.0,
        v => intensity_nits(v),
    }
}

/// White in nits for the layer's own panels (F1/F10 menu, F3 and the
/// other corner panels) on an HDR10 output: `LARP_HDR_OVERLAY_NITS`
/// (80..=1000) if set, else twice the interface's [`paper_white`] (grey
/// text on a near-black panel reads dim at the interface's own white), at
/// most the display's peak.
pub fn overlay_white() -> f32 {
    static OVERRIDE: OnceLock<Option<f32>> = OnceLock::new();
    OVERRIDE
        .get_or_init(|| {
            std::env::var("LARP_HDR_OVERLAY_NITS")
                .ok()
                .and_then(|s| s.trim().parse::<f32>().ok())
                .filter(|v| v.is_finite())
                .map(|v| v.clamp(80.0, 1000.0))
        })
        .unwrap_or_else(|| {
            let peak = display_info().map_or(1000.0, |[_, max, _]| max);
            (2.0 * paper_white()).min(peak)
        })
}

/// Logs the panels' white when it changes: what
/// [`overlay_white`] gives and where from.
pub(crate) fn log_overlay_white(nits: f32) {
    static LAST: AtomicU32 = AtomicU32::new(0);
    if LAST.swap(nits.to_bits(), Ordering::Relaxed) != nits.to_bits() {
        let from = if std::env::var_os("LARP_HDR_OVERLAY_NITS").is_some() {
            "LARP_HDR_OVERLAY_NITS"
        } else {
            "twice the interface's paper white"
        };
        tracing::info!(nits, from, "HDR: the layer's panels are drawn at this white");
    }
}

fn output_desc() -> Option<DXGI_OUTPUT_DESC1> {
    unsafe {
        let factory: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
        let adapter = factory.EnumAdapters1(0).ok()?;
        let output = adapter.EnumOutputs(0).ok()?;
        let output6: IDXGIOutput6 = output.cast().ok()?;
        output6.GetDesc1().ok()
    }
}

/// Host display HDR luminance `[min, max, max_full_frame]` in nits when
/// `LARP_HDR=1` and the Windows display is in HDR mode.
pub fn display_info() -> Option<[f32; 3]> {
    static INFO: OnceLock<Option<[f32; 3]>> = OnceLock::new();
    *INFO.get_or_init(|| {
        if !hdr_enabled() {
            return None;
        }
        let Some(d) = output_desc() else {
            tracing::warn!("HDR: could not query DXGI output; falling back to SDR");
            return None;
        };
        tracing::info!(
            color_space = d.ColorSpace.0,
            min_nits = d.MinLuminance,
            max_nits = d.MaxLuminance,
            max_full_nits = d.MaxFullFrameLuminance,
            "HDR display output queried via DXGI"
        );
        if d.ColorSpace != DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020 {
            tracing::warn!(
                color_space = d.ColorSpace.0,
                "HDR: Windows display is not in HDR mode; falling back to SDR"
            );
            return None;
        }
        let override_max = std::env::var("LARP_HDR_MAX_NITS")
            .or_else(|_| std::env::var("DARNER_HDR_MAX_NITS"))
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .map(|n| n.clamp(200.0, 10_000.0));
        let min = if d.MinLuminance > 0.0 && d.MinLuminance.is_finite() {
            d.MinLuminance
        } else {
            0.001
        };
        let mut max = if d.MaxLuminance > 100.0 && d.MaxLuminance.is_finite() {
            d.MaxLuminance
        } else {
            1000.0
        };
        let mut max_full = if d.MaxFullFrameLuminance > 100.0 && d.MaxFullFrameLuminance.is_finite() {
            d.MaxFullFrameLuminance
        } else {
            max
        };
        if let Some(m) = override_max {
            max = m;
            max_full = max_full.min(m);
        }
        Some([min, max, max_full])
    })
}

/// Configures the swap chain color space for HDR10 when `LARP_HDR=1` is active
/// and the back buffer is 10-bit (`DXGI_FORMAT_R10G10B10A2_UNORM`).
pub(crate) fn apply_swap_chain(swap_chain: &IDXGISwapChain3, format: DXGI_FORMAT) {
    let want_hdr = display_info().is_some() && format == DXGI_FORMAT_R10G10B10A2_UNORM;
    let cs = if want_hdr {
        DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020
    } else {
        DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709
    };
    let ok = unsafe { swap_chain.SetColorSpace1(cs) }.is_ok();
    HDR_ACTIVE.store(want_hdr && ok, Ordering::Relaxed);
    if want_hdr {
        if ok {
            tracing::info!("swap chain: HDR10 (DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020) active");
        } else {
            tracing::warn!("swap chain: SetColorSpace1(HDR10) failed; presenting SDR");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paper_white_follows_the_title_slider() {
        assert!((intensity_nits(50) - 300.0).abs() < 0.5);
        assert!((intensity_nits(0) - 51.7).abs() < 0.5);
        assert!((intensity_nits(35) - 225.5).abs() < 0.5);
        assert!((intensity_nits(100) - 548.3).abs() < 0.5);
        assert!(intensity_nits(100) > intensity_nits(95));
    }
}
