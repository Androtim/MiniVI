//! Host card adapter identity, driver version, and D3D12 capability checks,
//! logged once at startup. Ported from DropItLikeItsHot (`hostcaps.rs`,
//! GPL-3.0-or-later).

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::core::Interface;

/// The device features the translated programs use, as the host device reports them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Caps {
    /// Shader model 6.6 or later (`createHandleFromHeap`, `WaveSize`).
    pub sm66: bool,
    /// Resource binding tier 3: heaps indexed from shaders.
    pub binding_tier3: bool,
    /// 64-bit integers in shaders.
    pub int64: bool,
    /// Wave operations.
    pub wave_ops: bool,
    /// Typed unordered-access loads of additional formats.
    pub typed_uav_loads: bool,
    /// The narrowest and widest wave.
    pub waves: (u32, u32),
}

impl Caps {
    /// Queries the host device capabilities; failed queries leave features false.
    pub(crate) fn of(device: &ID3D12Device) -> Caps {
        let mut caps = Caps::default();
        let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
            HighestShaderModel: D3D_SHADER_MODEL_6_6,
        };
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        // SAFETY: feature structures of the asked kinds and sizes.
        unsafe {
            if device
                .CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, (&raw mut model).cast(), size_of_val(&model) as u32)
                .is_ok()
            {
                caps.sm66 = model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
            }
            if device
                .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut o).cast(), size_of_val(&o) as u32)
                .is_ok()
            {
                caps.binding_tier3 = o.ResourceBindingTier.0 >= D3D12_RESOURCE_BINDING_TIER_3.0;
                caps.typed_uav_loads = o.TypedUAVLoadAdditionalFormats.as_bool();
            }
            if device
                .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut o1).cast(), size_of_val(&o1) as u32)
                .is_ok()
            {
                caps.int64 = o1.Int64ShaderOps.as_bool();
                caps.wave_ops = o1.WaveOps.as_bool();
                caps.waves = (o1.WaveLaneCountMin, o1.WaveLaneCountMax);
            }
        }
        caps
    }

    /// The required host features missing on this card.
    pub(crate) fn missing(&self) -> Vec<&'static str> {
        [
            (self.sm66, "shader model 6.6"),
            (self.binding_tier3, "resource binding tier 3 (heaps indexed from shaders)"),
            (self.int64, "64-bit integer shader operations"),
            (self.wave_ops, "wave operations"),
            (self.typed_uav_loads, "typed unordered-access loads of additional formats"),
        ]
        .into_iter()
        .filter(|(has, _)| !has)
        .map(|(_, what)| what)
        .collect()
    }
}

/// Formats a DXGI driver UMD version (`a.b.c.d`) and vendor-friendly NVIDIA version.
pub(crate) fn driver_version(umd: i64, vendor: u32) -> String {
    let part = |k: u32| (umd >> (48 - 16 * k)) as u16;
    let dotted = format!("{}.{}.{}.{}", part(0), part(1), part(2), part(3));
    if vendor != 0x10de {
        return dotted;
    }
    let nv = u32::from(part(2)) % 10 * 10_000 + u32::from(part(3));
    format!("{}.{:02} ({dotted})", nv / 100, nv % 100)
}

/// Logs the host GPU adapter, driver version, and translated-shader feature readiness.
pub(crate) fn report(device: &ID3D12Device, adapter: Option<&IDXGIAdapter3>) {
    let caps = Caps::of(device);
    let (name, driver, memory_mb) = adapter
        .and_then(|a| {
            // SAFETY: plain queries of a live adapter.
            let desc = unsafe { a.GetDesc1() }.ok()?;
            let umd = unsafe { a.CheckInterfaceSupport(&IDXGIDevice::IID) }.ok();
            let name = String::from_utf16_lossy(&desc.Description).trim_end_matches('\0').to_owned();
            let driver = umd.map_or_else(|| "not known".to_owned(), |v| driver_version(v, desc.VendorId));
            Some((name, driver, desc.DedicatedVideoMemory / (1 << 20)))
        })
        .unwrap_or_else(|| ("not known".to_owned(), "not known".to_owned(), 0));
    tracing::info!(
        adapter = %name,
        driver = %driver,
        memory_mb,
        waves = ?caps.waves,
        sm66 = caps.sm66,
        binding_tier3 = caps.binding_tier3,
        int64 = caps.int64,
        wave_ops = caps.wave_ops,
        typed_uav_loads = caps.typed_uav_loads,
        "host card"
    );
    let missing = caps.missing();
    if !missing.is_empty() {
        tracing::error!(
            code = "MXS-402",
            adapter = %name,
            driver = %driver,
            ?missing,
            "[MXS-402] host card: lacks what the translated programs use; affected pipelines may be refused \
             (a newer driver or D3D12 SM 6.6 / Binding Tier 3 GPU is required)"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_card_with_everything_misses_nothing() {
        let all = Caps {
            sm66: true,
            binding_tier3: true,
            int64: true,
            wave_ops: true,
            typed_uav_loads: true,
            waves: (32, 32),
        };
        assert!(all.missing().is_empty());
        let old = Caps { sm66: false, int64: false, ..all };
        assert_eq!(old.missing(), ["shader model 6.6", "64-bit integer shader operations"]);
        assert_eq!(Caps::default().missing().len(), 5);
    }

    #[test]
    fn driver_versions_read_as_their_vendors_show_them() {
        let umd = |a: i64, b: i64, c: i64, d: i64| a << 48 | b << 32 | c << 16 | d;
        assert_eq!(driver_version(umd(32, 0, 15, 7642), 0x10de), "576.42 (32.0.15.7642)");
        assert_eq!(driver_version(umd(32, 0, 16, 1742), 0x10de), "617.42 (32.0.16.1742)");
        assert_eq!(driver_version(umd(31, 0, 101, 5590), 0x8086), "31.0.101.5590");
    }
}
