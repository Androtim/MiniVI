//! D3D12 Device Removed Extended Data (DRED) policy and controls (`VICTORY_D3D12_DRED`).
//!
//! Adapted cleanly from `TrustNo1/Darner` PR #293 (GPL-3.0): under hardware ray tracing
//! (`VICTORY_HW_RT=1`), page-fault tracking stays enabled while auto-breadcrumbs remain
//! strictly OFF unless explicitly requested via `VICTORY_D3D12_DRED=1` or `light`.

use std::sync::OnceLock;

/// Whether full device-removed data (breadcrumbs + markers + fault tracking) is on
/// (`VICTORY_D3D12_DRED`, diagnostics builds).
pub(crate) fn dred_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_DRED") && !dred_faults() && !dred_light()
    })
}

/// Breadcrumbs and the faulting address without command markers (`VICTORY_D3D12_DRED=light`,
/// diagnostics builds).
pub(crate) fn dred_light() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(feature = "diagnostics") && std::env::var_os("VICTORY_D3D12_DRED").is_some_and(|v| v == "light")
    })
}

/// Whether only the faulting address of a removed device is kept (`VICTORY_D3D12_DRED=faults`,
/// diagnostics builds).
pub(crate) fn dred_faults() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(feature = "diagnostics") && std::env::var_os("VICTORY_D3D12_DRED").is_some_and(|v| v == "faults")
    })
}

/// Pure policy deciding `(faults, breadcrumbs)` from `VICTORY_D3D12_DRED` and `VICTORY_HW_RT`.
pub(super) fn dred_policy(
    asked: Option<&std::ffi::OsStr>,
    diag_breadcrumbs: bool,
    diag_faults: bool,
    hw_rt: bool,
) -> (bool, bool) {
    if asked.is_some_and(|v| v == "0") {
        return (false, false);
    }
    let rt_crumbs = hw_rt && asked.is_some_and(|v| v == "1" || v == "light");
    let breadcrumbs = diag_breadcrumbs || rt_crumbs;
    let faults = breadcrumbs || diag_faults || hw_rt || asked.is_some_and(|v| v == "faults");
    (faults, breadcrumbs)
}

/// Device-removed data settings: `(faults, breadcrumbs)`.
pub(crate) fn dred_kept() -> (bool, bool) {
    static KEPT: OnceLock<(bool, bool)> = OnceLock::new();
    *KEPT.get_or_init(|| {
        dred_policy(
            std::env::var_os("VICTORY_D3D12_DRED").as_deref(),
            dred_on() || dred_light(),
            dred_faults(),
            crate::hwrt::requested(),
        )
    })
}

/// Whether any DRED facility (fault tracking or breadcrumbs) is kept.
pub(crate) fn dred_any() -> bool {
    let (faults, breadcrumbs) = dred_kept();
    faults || breadcrumbs
}

#[cfg(test)]
mod tests {
    use super::dred_policy;
    use std::ffi::OsStr;

    #[test]
    fn dred_policy_keeps_breadcrumbs_off_under_hw_rt_unless_asked() {
        // Under VICTORY_HW_RT=1, faults stay enabled while breadcrumbs stay strictly OFF
        // unless VICTORY_D3D12_DRED=1 or light is explicitly requested.
        assert_eq!(dred_policy(None, false, false, true), (true, false));
        assert_eq!(dred_policy(Some(OsStr::new("faults")), false, false, true), (true, false));
        assert_eq!(dred_policy(Some(OsStr::new("0")), true, true, true), (false, false));
        assert_eq!(dred_policy(Some(OsStr::new("1")), false, false, true), (true, true));
        assert_eq!(dred_policy(Some(OsStr::new("light")), false, false, true), (true, true));
        // Without HW_RT in release builds (`diag_* == false`), DRED stays off unless asked.
        assert_eq!(dred_policy(None, false, false, false), (false, false));
        assert_eq!(dred_policy(None, true, false, false), (true, true));
    }
}
