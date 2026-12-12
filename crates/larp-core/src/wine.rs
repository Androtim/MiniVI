//! Runtime signals that distinguish Wine from native Windows.

/// Wine's version exports can be hidden by compatibility-layer settings.
/// The path-conversion exports in `kernel32` are a separate Wine-specific
/// signal and remain available when `HideWineExports` hides the `ntdll`
/// version exports.
pub const fn is_wine(ntdll_version_export: bool, kernel32_path_export: bool) -> bool {
    ntdll_version_export || kernel32_path_export
}

#[cfg(test)]
mod tests {
    use super::is_wine;

    #[test]
    fn recognizes_either_independent_wine_signal() {
        assert!(is_wine(true, false));
        assert!(is_wine(false, true));
        assert!(is_wine(true, true));
        assert!(!is_wine(false, false));
    }
}
