use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::Interface;

use super::{FastSet, retire_release};

/// Whether `(vendor_id, device_id, description)` identifies a Turing or Ampere NVIDIA GPU
/// lacking Ada/Blackwell FP8 Tensor Cores.
pub(crate) fn is_pre_ada_nvidia_adapter(vendor_id: u32, device_id: u32, description: &str) -> bool {
    if vendor_id != 0x10de {
        return false;
    }
    if device_id != 0 {
        return matches!(
            device_id,
            0x1e00..=0x1fff // Turing TU102/TU104/TU106/TU117
                | 0x2000..=0x20ff // Ampere GA100/A100
                | 0x2180..=0x21ff // Turing TU116
                | 0x2200..=0x22ff // Ampere GA102
                | 0x2400..=0x25ff // Ampere GA103/GA104/GA106/GA107
        );
    }
    let upper = description.to_ascii_uppercase();
    if upper.contains("BLACKWELL")
        || upper.contains("RTX 40")
        || upper.contains("RTX 50")
        || upper.split(|c: char| !c.is_ascii_alphanumeric()).any(|w| w == "ADA")
    {
        return false;
    }
    upper.contains("RTX 20")
        || upper.contains("RTX 30")
        || upper.contains("TITAN RTX")
        || upper.contains("QUADRO RTX")
        || upper
            .match_indices("RTX A")
            .any(|(i, m)| upper.as_bytes().get(i + m.len()).is_some_and(u8::is_ascii_digit))
}

/// Whether `(vendor_id, device_id)` identifies an AMD RDNA 2 GPU by PCI id (RX 6000:
/// Navi 21/22/23 `0x1002:0x73a0..=0x73ef | 0x73ff`, Navi 24 `0x1002:0x7420..=0x743f`).
pub(crate) fn is_amd_rdna2_adapter(vendor_id: u32, device_id: u32) -> bool {
    vendor_id == 0x1002 && matches!(device_id, 0x73a0..=0x73ef | 0x73ff | 0x7420..=0x743f)
}

/// Whether `(vendor_id, device_id, description)` identifies an AMD RDNA 4 GPU
/// (RX 9000 / Radeon AI PRO R9000, PCI `0x1002:0x75xx` or adapter name).
pub(crate) fn is_amd_rdna4_adapter(vendor_id: u32, device_id: u32, description: &str) -> bool {
    if vendor_id != 0x1002 {
        return false;
    }
    if device_id & 0xff00 == 0x7500 {
        return true;
    }
    is_rdna4_name(description)
}

/// Matches "AMD Radeon RX 9070 XT", "RX 9060 XT", "Radeon RX9070", "Radeon AI PRO R9700".
fn is_rdna4_name(name: &str) -> bool {
    let up = name.to_ascii_uppercase();
    let has_num = |marker: &str, len: usize, prefix: &str| {
        up.match_indices(marker).any(|(at, m)| {
            let digits: String = up[at + m.len()..]
                .trim_start()
                .chars()
                .take_while(char::is_ascii_digit)
                .collect();
            digits.len() == len && digits.starts_with(prefix)
        })
    };
    has_num("RX", 4, "90") || has_num("AI PRO R", 4, "9")
}

/// Deduplicates upload buffers by key and sums each unique buffer's width once.
pub(super) fn dedup_buffers_by_key<T>(
    buffers: impl IntoIterator<Item = T>,
    mut key_of: impl FnMut(&T) -> usize,
    mut bytes_of: impl FnMut(&T) -> usize,
) -> (Vec<T>, usize) {
    let mut seen = FastSet::default();
    let mut unique = Vec::new();
    let mut total_bytes = 0usize;
    for buffer in buffers {
        if seen.insert(key_of(&buffer)) {
            total_bytes = total_bytes.saturating_add(bytes_of(&buffer));
            unique.push(buffer);
        }
    }
    (unique, total_bytes)
}

/// Deduplicates upload `ID3D12Resource` handles by raw COM pointer and retires
/// them in one `retire_release` batch weighted by unique buffer bytes.
pub(super) fn retire_unique_upload_buffers(buffers: impl IntoIterator<Item = ID3D12Resource>) {
    let (unique, bytes) = dedup_buffers_by_key(
        buffers,
        |b| b.as_raw() as usize,
        |b| {
            // SAFETY: live D3D12 buffer resource.
            usize::try_from(unsafe { b.GetDesc() }.Width).unwrap_or(usize::MAX)
        },
    );
    if !unique.is_empty() {
        retire_release(bytes, unique);
    }
}

/// Whether overlapping copy runs on the `COPY` queue may be batched into a
/// single command list with `D3D12_BARRIER_TYPE_GLOBAL` enhanced barriers.
///
/// Explicit `LARP_COPY_ENHANCED_BARRIER=1|0` overrides. Defaults to `false` on
/// AMD GPUs (avoiding `0x887A0006` SDMA `COPY`-queue hangs on Windows AMD
/// drivers; `larpcity/larp#2593`), and `true` on NVIDIA/Intel.
pub(super) fn copy_enhanced_barrier_enabled_for(asked: Option<bool>, is_amd: bool) -> bool {
    asked.unwrap_or(!is_amd)
}

pub(super) fn copy_enhanced_barrier_enabled(is_amd: bool) -> bool {
    static ASKED: OnceLock<Option<bool>> = OnceLock::new();
    let asked = *ASKED.get_or_init(|| {
        std::env::var_os("LARP_COPY_ENHANCED_BARRIER").and_then(|v| {
            let s = v.to_string_lossy();
            match s.trim().to_ascii_lowercase().as_str() {
                "1" | "on" | "true" | "yes" => Some(true),
                "0" | "off" | "false" | "no" => Some(false),
                _ => None,
            }
        })
    });
    copy_enhanced_barrier_enabled_for(asked, is_amd)
}
