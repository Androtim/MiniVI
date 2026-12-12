//! Automatic background pruning for stale shader and pipeline cache files.
//!
//! Keeps `%LOCALAPPDATA%\larp\cache` bounded across builds and GPU driver
//! updates without ever touching `used-pipelines.txt`, `quad-pipelines.txt`,
//! `created-*.bin`, or any file written recently:
//!
//! 1. On native Windows, removes the legacy unscoped `pipelines/blobs/` folder
//!    (never read once scoped `blobs-windows-v1-...` directories are active)
//!    and removes stale-driver `blobs-windows-v1-<same_adapter>-<old_driver>-<same_mode>`
//!    folders that D3D12 would reject with `D3D12_ERROR_DRIVER_VERSION_MISMATCH`.
//! 2. Removes orphaned `.tmp*` files older than 1 hour inside `00..ff` shards.
//! 3. Enforces soft size caps (`LARP_PIPELINE_CACHE_MAX_GB`, default 3 GiB;
//!    `LARP_SHADER_CACHE_MAX_GB`, default 2 GiB) via oldest-mtime eviction down
//!    to 75% of the cap, skipping any entry modified within the last 10 minutes.
//! 4. On cache hits, [`touch_if_stale`] lazily bumps a file's mtime at most
//!    once every 24 hours so actively used entries across builds stay warm.
//!
//! Set `LARP_CACHE_PRUNE=0` to disable automatic pruning completely.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock, RwLock};
use std::time::{Duration, SystemTime};

const DEFAULT_PIPELINE_MAX_GB: u64 = 8;
const DEFAULT_SHADER_MAX_GB: u64 = 4;
/// Never evict cache entries modified within the last 10 minutes so active
/// sessions and concurrent compiles are never raced.
const MIN_PRUNE_AGE: Duration = Duration::from_secs(10 * 60);
/// Remove orphaned `.tmp*` files older than 1 hour.
const STALE_TMP_AGE: Duration = Duration::from_secs(60 * 60);
/// Minimum age before a cache hit refreshes mtime (avoids write amplification).
const TOUCH_INTERVAL: Duration = Duration::from_secs(24 * 60 * 60);
/// Wait briefly after startup before scanning disk so initial title load and
/// `scan_known_on_disk` get uncontested I/O.
const STARTUP_DELAY: Duration = Duration::from_secs(5);

#[derive(Debug, Default, PartialEq, Eq)]
struct PruneStats {
    removed_dirs: u64,
    removed_files: u64,
    freed_bytes: u64,
}

fn parse_bool_env(val: Option<&str>, default: bool) -> bool {
    match val.map(str::trim).filter(|s| !s.is_empty()) {
        None => default,
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") => false,
        Some(_) => true,
    }
}

fn parse_gb_env(val: Option<&str>, default_gb: u64) -> Option<u64> {
    match val.map(str::trim).filter(|s| !s.is_empty()) {
        None => Some(default_gb << 30),
        Some(v) => match v.parse::<u64>() {
            Ok(0) => None,
            Ok(gb) => Some(gb.min(128) << 30),
            Err(_) => Some(default_gb << 30),
        },
    }
}

fn is_lower_hex(s: &str, expected_len: usize) -> bool {
    s.len() == expected_len && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Parses `blobs-windows-v1-<64-hex-adapter>-<16-hex-driver>-<mode>` into
/// `(adapter, driver, mode)`.
fn parse_windows_blobs_dir(name: &str) -> Option<(&str, &str, &str)> {
    let rest = name.strip_prefix("blobs-windows-v1-")?;
    let mut parts = rest.splitn(3, '-');
    let adapter = parts.next()?;
    let driver = parts.next()?;
    let mode = parts.next()?;
    if is_lower_hex(adapter, 64) && is_lower_hex(driver, 16) && matches!(mode, "plain" | "pix") {
        Some((adapter, driver, mode))
    } else {
        None
    }
}

/// Lazily refreshes `path`'s modification time when older than [`TOUCH_INTERVAL`]
/// so actively-hit shader and pipeline cache entries remain hot for LRU pruning.
/// Uses `FILE_WRITE_ATTRIBUTES` on Windows so metadata-only touches never trigger
/// antivirus write-close real-time scans.
pub(crate) fn touch_if_stale(path: &Path) {
    let Ok(meta) = std::fs::metadata(path) else {
        return;
    };
    let Ok(mtime) = meta.modified() else {
        return;
    };
    let now = SystemTime::now();
    if now.duration_since(mtime).is_ok_and(|age| age >= TOUCH_INTERVAL) {
        #[cfg(windows)]
        let opened = {
            use std::os::windows::fs::OpenOptionsExt;
            const FILE_WRITE_ATTRIBUTES: u32 = 0x0100;
            std::fs::OpenOptions::new().access_mode(FILE_WRITE_ATTRIBUTES).open(path)
        };
        #[cfg(not(windows))]
        let opened = std::fs::OpenOptions::new().write(true).open(path);
        if let Ok(file) = opened {
            let _ = file.set_modified(now);
        }
    }
}

/// Removes guaranteed-dead pipeline directories under `pipelines_root` on native
/// Windows: legacy unscoped `blobs/` and stale-driver directories for the same
/// adapter + capture mode.
fn prune_dead_windows_pipeline_dirs(
    pipelines_root: &Path,
    active_dir_name: &str,
    stop: &dyn Fn() -> bool,
) -> PruneStats {
    let mut stats = PruneStats::default();
    let Some((active_adapter, active_driver, active_mode)) = parse_windows_blobs_dir(active_dir_name) else {
        return stats;
    };
    let Ok(entries) = std::fs::read_dir(pipelines_root) else {
        return stats;
    };
    for entry in entries.flatten() {
        if stop() {
            break;
        }
        if !entry.file_type().is_ok_and(|ft| ft.is_dir()) {
            continue;
        }
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            continue;
        };
        let should_remove = if name == "blobs" {
            true
        } else if let Some((adapter, driver, mode)) = parse_windows_blobs_dir(name) {
            adapter == active_adapter && mode == active_mode && driver != active_driver
        } else {
            false
        };
        if !should_remove {
            continue;
        }
        let path = entry.path();
        let (files, bytes) = remove_dir_tree_counted(&path, stop);
        if !path.exists() {
            stats.removed_dirs += 1;
        }
        stats.removed_files += files;
        stats.freed_bytes += bytes;
    }
    stats
}

fn remove_dir_tree_counted(dir: &Path, stop: &dyn Fn() -> bool) -> (u64, u64) {
    let mut files = 0u64;
    let mut bytes = 0u64;
    let Ok(entries) = std::fs::read_dir(dir) else {
        return (0, 0);
    };
    for entry in entries.flatten() {
        if stop() {
            return (files, bytes);
        }
        let path = entry.path();
        if let Ok(ft) = entry.file_type() {
            if ft.is_dir() {
                let (sub_f, sub_b) = remove_dir_tree_counted(&path, stop);
                files += sub_f;
                bytes += sub_b;
            } else if ft.is_file() {
                let len = entry.metadata().map_or(0, |m| m.len());
                if std::fs::remove_file(&path).is_ok() {
                    files += 1;
                    bytes += len;
                }
            }
        }
    }
    if !stop() {
        let _ = std::fs::remove_dir(dir);
    }
    (files, bytes)
}

struct CachedEntry {
    mtime: SystemTime,
    len: u64,
    path: PathBuf,
    full_hex: String,
}

/// Prunes stale `.tmp*` files and, when `cap_bytes` is exceeded, evicts the
/// oldest hex-named cache entries inside `00..ff` subdirectories down to 75% of
/// `cap_bytes` (skipping entries younger than `min_age`).
/// `before_remove_hex` is invoked immediately *before* deleting each file so
/// callers can remove keys from in-memory indexes (`known_on_disk`) without
/// racing concurrent re-writes.
fn prune_sharded_hex_dir(
    dir: &Path,
    expected_rest_len: usize,
    cap_bytes: Option<u64>,
    now: SystemTime,
    min_age: Duration,
    tmp_age: Duration,
    stop: &dyn Fn() -> bool,
    mut before_remove_hex: impl FnMut(&str),
) -> PruneStats {
    let mut stats = PruneStats::default();
    let Ok(subdirs) = std::fs::read_dir(dir) else {
        return stats;
    };
    let mut entries = Vec::new();
    let mut total_bytes: u64 = 0;
    let mut seen: u64 = 0;

    for subdir in subdirs.flatten() {
        if stop() {
            return stats;
        }
        let prefix_os = subdir.file_name();
        let Some(prefix) = prefix_os.to_str() else {
            continue;
        };
        if !is_lower_hex(prefix, 2) || !subdir.file_type().is_ok_and(|ft| ft.is_dir()) {
            continue;
        }
        let Ok(files) = std::fs::read_dir(subdir.path()) else {
            continue;
        };
        for file in files.flatten() {
            seen += 1;
            if seen.is_multiple_of(256) && stop() {
                return stats;
            }
            let name_os = file.file_name();
            let Some(name) = name_os.to_str() else {
                continue;
            };
            let Ok(meta) = file.metadata() else {
                continue;
            };
            if !meta.is_file() {
                continue;
            }
            // Fail safe: unreadable mtime is treated as brand new (never deleted).
            let mtime = meta.modified().unwrap_or(now);
            let age = now.duration_since(mtime).unwrap_or(Duration::ZERO);
            if name.starts_with(".tmp") || name.ends_with(".tmp") {
                if age >= tmp_age && std::fs::remove_file(file.path()).is_ok() {
                    stats.removed_files += 1;
                    stats.freed_bytes += meta.len();
                }
                continue;
            }
            if !is_lower_hex(name, expected_rest_len) {
                continue;
            }
            let len = meta.len();
            total_bytes = total_bytes.saturating_add(len);
            if cap_bytes.is_some() && age >= min_age {
                let mut full_hex = String::with_capacity(2 + name.len());
                full_hex.push_str(prefix);
                full_hex.push_str(name);
                entries.push(CachedEntry {
                    mtime,
                    len,
                    path: file.path(),
                    full_hex,
                });
            }
        }
    }

    let Some(cap) = cap_bytes else {
        return stats;
    };
    if total_bytes <= cap || entries.is_empty() {
        return stats;
    }
    let target = cap * 3 / 4;
    entries.sort_by_key(|e| e.mtime);
    for e in entries {
        if total_bytes <= target || stop() {
            break;
        }
        // Re-check current mtime right before deletion so a file touched by a
        // cache hit or rewritten during the scan window is never evicted.
        let check_now = SystemTime::now();
        let fresh_enough = std::fs::metadata(&e.path)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|mt| check_now.duration_since(mt).ok())
            .is_none_or(|age| age < min_age);
        if fresh_enough {
            continue;
        }
        before_remove_hex(&e.full_hex);
        if std::fs::remove_file(&e.path).is_ok() {
            total_bytes = total_bytes.saturating_sub(e.len);
            stats.removed_files += 1;
            stats.freed_bytes += e.len;
        }
    }
    stats
}

fn parse_hex_key_16(name: &str) -> Option<[u8; 16]> {
    let bytes = name.as_bytes();
    if bytes.len() != 32 {
        return None;
    }
    let nibble = |b: u8| match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        _ => None,
    };
    let mut out = [0u8; 16];
    for (i, pair) in bytes.chunks_exact(2).enumerate() {
        out[i] = (nibble(pair[0])? << 4) | nibble(pair[1])?;
    }
    Some(out)
}

/// Spawns the background stale-cache pruner once per process (unless
/// `LARP_CACHE_PRUNE=0`). Never blocks startup.
pub(crate) fn spawn_background(
    pipelines_root: PathBuf,
    active_blobs_dir: Option<PathBuf>,
    is_native_windows: bool,
    shaders_dir: Option<PathBuf>,
    known_on_disk: Arc<RwLock<HashSet<[u8; 16]>>>,
) {
    static STARTED: OnceLock<()> = OnceLock::new();
    if !parse_bool_env(std::env::var("LARP_CACHE_PRUNE").ok().as_deref(), true) {
        return;
    }
    if STARTED.set(()).is_err() {
        return;
    }
    let pipeline_cap = parse_gb_env(
        std::env::var("LARP_PIPELINE_CACHE_MAX_GB").ok().as_deref(),
        DEFAULT_PIPELINE_MAX_GB,
    );
    let shader_cap = parse_gb_env(
        std::env::var("LARP_SHADER_CACHE_MAX_GB").ok().as_deref(),
        DEFAULT_SHADER_MAX_GB,
    );
    let _ = std::thread::Builder::new()
        .name("larp-cache-prune".into())
        .spawn(move || {
            crate::thread_hooks::background_thread();
            // Run at lowest priority so we never compete with title or compile threads.
            unsafe {
                use windows::Win32::System::Threading::*;
                let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
            }
            // Delay briefly in small steps so shutdown stays instant.
            for _ in 0..(STARTUP_DELAY.as_millis() / 250) {
                if crate::pipeline::exiting() {
                    return;
                }
                std::thread::sleep(Duration::from_millis(250));
            }
            let stop = || crate::pipeline::exiting();
            let now = SystemTime::now();

            let mut dead_stats = PruneStats::default();
            if is_native_windows
                && let Some(active_name) = active_blobs_dir
                    .as_deref()
                    .and_then(|p| p.file_name())
                    .and_then(|n| n.to_str())
            {
                dead_stats = prune_dead_windows_pipeline_dirs(&pipelines_root, active_name, &stop);
            }

            let mut pipe_stats = PruneStats::default();
            if let Some(active_dir) = active_blobs_dir.as_deref()
                && !stop()
            {
                pipe_stats = prune_sharded_hex_dir(
                    active_dir,
                    30,
                    pipeline_cap,
                    now,
                    MIN_PRUNE_AGE,
                    STALE_TMP_AGE,
                    &stop,
                    |hex| {
                        if let Some(k) = parse_hex_key_16(hex) {
                            let mut known = known_on_disk.write().unwrap_or_else(|e| e.into_inner());
                            known.remove(&k);
                        }
                    },
                );
            }

            let mut shader_stats = PruneStats::default();
            if let Some(sdir) = shaders_dir.as_deref()
                && !stop()
            {
                shader_stats = prune_sharded_hex_dir(
                    sdir,
                    62,
                    shader_cap,
                    now,
                    MIN_PRUNE_AGE,
                    STALE_TMP_AGE,
                    &stop,
                    |_| {},
                );
            }

            let total_bytes = dead_stats.freed_bytes + pipe_stats.freed_bytes + shader_stats.freed_bytes;
            let total_files = dead_stats.removed_files + pipe_stats.removed_files + shader_stats.removed_files;
            if total_bytes > 0 || dead_stats.removed_dirs > 0 || total_files > 0 {
                tracing::info!(
                    freed_mb = format_args!("{:.1}", total_bytes as f64 / (1024.0 * 1024.0)),
                    removed_dirs = dead_stats.removed_dirs,
                    removed_files = total_files,
                    pipeline_files = pipe_stats.removed_files,
                    shader_files = shader_stats.removed_files,
                    "cache prune: reclaimed stale shader/pipeline cache files"
                );
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("larp-cacheprune-{tag}-{}-{id}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_with_age(path: &Path, len: usize, now: SystemTime, age: Duration) {
        if let Some(p) = path.parent() {
            std::fs::create_dir_all(p).unwrap();
        }
        std::fs::write(path, vec![0xAB; len]).unwrap();
        let f = std::fs::OpenOptions::new().write(true).open(path).unwrap();
        f.set_modified(now - age).unwrap();
    }

    #[test]
    fn removes_legacy_blobs_and_old_driver_only() {
        let root = temp_dir("dead-dirs");
        let a1 = "1".repeat(64);
        let a2 = "2".repeat(64);
        let active = format!("blobs-windows-v1-{a1}-002000000010084c-plain");
        let old_drv = format!("blobs-windows-v1-{a1}-001f000000090001-plain");
        let other_adapter = format!("blobs-windows-v1-{a2}-001f000000090001-plain");
        let pix_mode = format!("blobs-windows-v1-{a1}-001f000000090001-pix");

        for d in ["blobs", &active, &old_drv, &other_adapter, &pix_mode] {
            let p = root.join(d).join("00").join("a".repeat(30));
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, b"blobdata").unwrap();
        }
        std::fs::write(root.join("used-pipelines.txt"), b"0123456789abcdef0123456789abcdef\n").unwrap();
        std::fs::write(root.join("quad-pipelines.txt"), b"fedcba9876543210fedcba9876543210\n").unwrap();

        let stats = prune_dead_windows_pipeline_dirs(&root, &active, &|| false);
        assert_eq!(stats.removed_dirs, 2);
        assert!(!root.join("blobs").exists(), "legacy unscoped blobs removed");
        assert!(!root.join(&old_drv).exists(), "old driver dir removed");
        assert!(root.join(&active).exists(), "active dir preserved");
        assert!(root.join(&other_adapter).exists(), "other GPU adapter preserved");
        assert!(root.join(&pix_mode).exists(), "other capture mode preserved");
        assert!(root.join("used-pipelines.txt").exists(), "used-pipelines.txt preserved");
        assert!(root.join("quad-pipelines.txt").exists(), "quad-pipelines.txt preserved");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn lru_prunes_oldest_down_to_75_percent_and_protects_recent_files() {
        let dir = temp_dir("lru");
        let now = SystemTime::now();
        let old1 = dir.join("00").join("0".repeat(30));
        let old2 = dir.join("01").join("1".repeat(30));
        let fresh = dir.join("02").join("2".repeat(30));
        let stale_tmp = dir.join("00").join(".tmp-123-0");
        let recent_tmp = dir.join("00").join(".tmp-123-1");

        write_with_age(&old1, 600, now, Duration::from_secs(7200));
        write_with_age(&old2, 600, now, Duration::from_secs(3600));
        write_with_age(&fresh, 600, now, Duration::from_secs(60));
        write_with_age(&stale_tmp, 100, now, Duration::from_secs(7200));
        write_with_age(&recent_tmp, 100, now, Duration::from_secs(60));

        // Total hex files = 1800 bytes; cap = 1000 bytes -> target = 750 bytes.
        // Evicting old1 (1200 left) and old2 (600 left <= 750) leaves fresh untouched.
        let mut removed = Vec::new();
        let stats = prune_sharded_hex_dir(
            &dir,
            30,
            Some(1000),
            now,
            MIN_PRUNE_AGE,
            STALE_TMP_AGE,
            &|| false,
            |hex| removed.push(hex.to_owned()),
        );
        assert!(!old1.exists());
        assert!(!old2.exists());
        assert!(fresh.exists(), "file younger than MIN_PRUNE_AGE must never be pruned");
        assert!(!stale_tmp.exists(), "stale tmp file removed");
        assert!(recent_tmp.exists(), "recent tmp file preserved");
        assert_eq!(removed.len(), 2);
        assert_eq!(stats.removed_files, 3);
        assert_eq!(stats.freed_bytes, 1300);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn env_parsers_respect_defaults_and_disable_flags() {
        assert!(parse_bool_env(None, true));
        assert!(!parse_bool_env(Some("0"), true));
        assert!(!parse_bool_env(Some("off"), true));
        assert!(parse_bool_env(Some("1"), true));
        assert_eq!(parse_gb_env(None, 3), Some(3 << 30));
        assert_eq!(parse_gb_env(Some("0"), 3), None);
        assert_eq!(parse_gb_env(Some("5"), 3), Some(5 << 30));
    }
}
