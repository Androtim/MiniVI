//! Two-way settings sync between the desktop launcher and the in-game F1/F10
//! overlay (`LARP_LAUNCHER_SYNC=1`, auto-enabled by `MiniXS play` unless set
//! to `0`/`off`/`false`/`no`).
//!
//! When enabled:
//! - Launcher-passed `LARP_*` environment variables and CLI flags seed the
//!   initial values shown in F10 instead of locking those rows read-only.
//! - Live-safe settings apply immediately in-game; startup-only settings
//!   (resolution, console profile, HDR, streaming budget, etc.) save cleanly
//!   for the next launch without touching live D3D12 resources.
//! - Every setting edited in F10 is recorded in `<data_dir>/f10-sync.json`
//!   (or `LARP_F10_SYNC_PATH`) via atomic `.tmp` + rename, containing ONLY the
//!   keys changed during this session so the launcher can update its own
//!   config and UI cleanly on exit/focus without stale-value conflicts.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const SYNC_ENV: &str = "LARP_LAUNCHER_SYNC";
const SYNC_PATH_ENV: &str = "LARP_F10_SYNC_PATH";

pub(super) fn parse_enabled(raw: Option<&str>) -> bool {
    let Some(v) = raw else { return false };
    matches!(
        v.trim().to_ascii_lowercase().as_str(),
        "1" | "on" | "true" | "yes"
    )
}

/// Whether Launcher <-> F10 two-way sync is active for this process.
pub(super) fn enabled() -> bool {
    parse_enabled(std::env::var(SYNC_ENV).ok().as_deref())
}

/// Resolves the `f10-sync.json` output path from `LARP_F10_SYNC_PATH` or the
/// data directory above `settings_path` (`<data_dir>/<title_id>/settings.ini`).
pub(super) fn resolve_path(settings_path: &Path, explicit_env: Option<&str>) -> PathBuf {
    if let Some(raw) = explicit_env.map(str::trim).filter(|s| !s.is_empty()) {
        return PathBuf::from(raw);
    }
    if let Some(title_dir) = settings_path.parent()
        && let Some(data_dir) = title_dir.parent()
        && !data_dir.as_os_str().is_empty()
    {
        return data_dir.join("f10-sync.json");
    }
    settings_path.with_file_name("f10-sync.json")
}

pub(super) fn sync_path(settings_path: &Path) -> PathBuf {
    resolve_path(
        settings_path,
        std::env::var(SYNC_PATH_ENV).ok().as_deref(),
    )
}

/// Escapes a string as a JSON string literal (including quotes).
fn json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn format_sync_json(updated_unix_ms: u64, changes: &BTreeMap<String, String>) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str("  \"version\": 1,\n");
    out.push_str(&format!("  \"updated_unix_ms\": {updated_unix_ms},\n"));
    out.push_str("  \"changes\": {\n");
    let len = changes.len();
    for (idx, (k, v)) in changes.iter().enumerate() {
        let comma = if idx + 1 < len { "," } else { "" };
        out.push_str(&format!(
            "    {}: {}{comma}\n",
            json_string(k),
            json_string(v)
        ));
    }
    out.push_str("  }\n}\n");
    out
}

/// Tracks F10 edits made during this session and persists them atomically to
/// `f10-sync.json` whenever a setting changes.
pub(super) struct SyncLog {
    path: PathBuf,
    active: bool,
    changes: BTreeMap<String, String>,
}

impl SyncLog {
    pub(super) fn new(settings_path: &Path, active: bool) -> Self {
        Self {
            path: sync_path(settings_path),
            active,
            changes: BTreeMap::new(),
        }
    }

    #[cfg(test)]
    pub(super) fn with_path(path: PathBuf, active: bool) -> Self {
        Self {
            path,
            active,
            changes: BTreeMap::new(),
        }
    }

    pub(super) fn active(&self) -> bool {
        self.active
    }

    /// Records a user-initiated F10 change and atomically updates `f10-sync.json`.
    pub(super) fn record(&mut self, key: &str, value: &str) {
        if !self.active {
            return;
        }
        self.changes.insert(key.to_owned(), value.to_owned());
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;
        let payload = format_sync_json(now_ms, &self.changes);
        if let Some(parent) = self.path.parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut tmp_os = self.path.as_os_str().to_os_string();
        tmp_os.push(".tmp");
        let tmp = PathBuf::from(tmp_os);
        if let Err(e) = std::fs::write(&tmp, &payload).and_then(|()| std::fs::rename(&tmp, &self.path))
        {
            let _ = std::fs::remove_file(&tmp);
            tracing::warn!(path = %self.path.display(), error = %e, "settings: could not write f10-sync.json");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_enabled_handles_switch_words() {
        assert!(!parse_enabled(None));
        assert!(!parse_enabled(Some("")));
        assert!(!parse_enabled(Some("0")));
        assert!(!parse_enabled(Some("off")));
        assert!(!parse_enabled(Some("false")));
        assert!(parse_enabled(Some("1")));
        assert!(parse_enabled(Some(" 1 ")));
        assert!(parse_enabled(Some("true")));
        assert!(parse_enabled(Some("ON")));
        assert!(parse_enabled(Some("yes")));
    }

    #[test]
    fn resolve_path_uses_explicit_override_or_data_dir_parent() {
        let settings = Path::new(r"C:\Users\Test\AppData\Local\victory\data\TITLE001\settings.ini");
        assert_eq!(
            resolve_path(settings, None),
            PathBuf::from(r"C:\Users\Test\AppData\Local\victory\data\f10-sync.json")
        );
        assert_eq!(
            resolve_path(settings, Some(r"D:\custom\sync.json")),
            PathBuf::from(r"D:\custom\sync.json")
        );
    }

    #[test]
    fn sync_log_writes_only_edited_keys_atomically_and_escapes_json() {
        let dir = std::env::temp_dir().join(format!(
            "minixs-f10-sync-test-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("f10-sync.json");

        // Inactive sync log writes nothing.
        let mut off = SyncLog::with_path(path.clone(), false);
        off.record("frame_generation", "4x");
        assert!(!path.exists());

        // Active sync log writes only on record and updates existing keys cleanly.
        let mut on = SyncLog::with_path(path.clone(), true);
        assert!(!path.exists());
        on.record("frame_generation", "2x");
        on.record("frame_generation", "4x");
        on.record("upscaler_mode", "ultra quality");
        on.record("quote_test", "a\"b\\c");

        let raw = std::fs::read_to_string(&path).expect("sync file written");
        assert!(raw.contains("\"version\": 1"));
        assert!(raw.contains("\"frame_generation\": \"4x\""));
        assert!(!raw.contains("\"2x\""));
        assert!(raw.contains("\"upscaler_mode\": \"ultra quality\""));
        assert!(raw.contains("\"quote_test\": \"a\\\"b\\\\c\""));
        assert!(!path.with_extension("json.tmp").exists());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
