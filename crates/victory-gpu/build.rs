//! Fingerprints the shader translator, so that cached translations
//! (`src/shader_cache.rs`) last until the translator itself changes and not
//! only until the next build of anything.

use std::path::{Path, PathBuf};
use std::process::Command;

fn files(dir: &Path, out: &mut Vec<PathBuf>, dirs: &mut Vec<PathBuf>) {
    dirs.push(dir.to_path_buf());
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            files(&path, out, dirs);
        } else {
            out.push(path);
        }
    }
}

fn resolve_git_dir(root: &Path) -> Option<PathBuf> {
    let dot_git = root.join(".git");
    if dot_git.is_dir() {
        return Some(dot_git);
    }
    let text = std::fs::read_to_string(&dot_git).ok()?;
    let rest = text.trim().strip_prefix("gitdir:")?.trim();
    let path = PathBuf::from(rest);
    Some(if path.is_absolute() { path } else { root.join(path) })
}

fn watch_ref(base: &Path, ref_name: &str) {
    let ref_path = base.join(ref_name);
    if ref_path.is_file() {
        println!("cargo:rerun-if-changed={}", ref_path.display());
    } else if let Some(parent) = ref_path.parent()
        && parent.is_dir()
    {
        println!("cargo:rerun-if-changed={}", parent.display());
    }
}

fn watch_git_head(root: &Path) -> bool {
    let Some(git_dir) = resolve_git_dir(root) else { return false };
    let common_dir = std::fs::read_to_string(git_dir.join("commondir"))
        .ok()
        .map(|rel| git_dir.join(rel.trim()));
    let head = git_dir.join("HEAD");
    if head.is_file() {
        println!("cargo:rerun-if-changed={}", head.display());
        if let Ok(contents) = std::fs::read_to_string(&head)
            && let Some(ref_name) = contents.trim().strip_prefix("ref:")
        {
            let ref_name = ref_name.trim();
            watch_ref(&git_dir, ref_name);
            if let Some(ref common) = common_dir {
                watch_ref(common, ref_name);
            }
        }
    }
    for dir in std::iter::once(&git_dir).chain(common_dir.as_ref()) {
        let packed = dir.join("packed-refs");
        if packed.is_file() {
            println!("cargo:rerun-if-changed={}", packed.display());
        }
        let tags = dir.join("refs").join("tags");
        if tags.is_dir() {
            println!("cargo:rerun-if-changed={}", tags.display());
        }
    }
    true
}

fn git_output(root: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git").arg("-C").arg(root).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8(out.stdout).ok()?;
    let trimmed = s.trim();
    if trimmed.is_empty() { None } else { Some(trimmed.to_owned()) }
}

fn sanitize_version(raw: &str) -> Option<String> {
    let clean: String = raw
        .trim()
        .chars()
        .filter(|c| c.is_ascii_graphic())
        .take(32)
        .collect();
    if clean.is_empty() { None } else { Some(clean) }
}

fn build_version(root: &Path) -> String {
    println!("cargo:rerun-if-env-changed=MINIVI_BUILD_VERSION");
    println!("cargo:rerun-if-env-changed=GITHUB_REF");
    println!("cargo:rerun-if-env-changed=GITHUB_REF_NAME");
    let has_git = watch_git_head(root);

    if let Ok(v) = std::env::var("MINIVI_BUILD_VERSION")
        && let Some(clean) = sanitize_version(&v)
    {
        return clean;
    }
    if std::env::var("GITHUB_REF").is_ok_and(|r| r.starts_with("refs/tags/"))
        && let Ok(v) = std::env::var("GITHUB_REF_NAME")
        && let Some(clean) = sanitize_version(&v)
    {
        return clean;
    }
    if has_git {
        if let Some(tag) = git_output(root, &["describe", "--tags", "--exact-match"])
            && let Some(clean) = sanitize_version(&tag)
        {
            return clean;
        }
        if let Some(sha) = git_output(root, &["rev-parse", "--short=7", "HEAD"])
            && let Some(clean) = sanitize_version(&sha)
        {
            return clean;
        }
    }
    std::env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| "unknown".to_owned())
}

fn main() {
    let here = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap_or_default());
    let crates = here.join("..");
    let root = crates.join("..");
    // The translator, what it is built from, and the form entries are kept in.
    let mut all = vec![
        crates.join("victory-shader/Cargo.toml"),
        here.join("src/shader_cache.rs"),
        root.join("Cargo.lock"),
        root.join("rust-toolchain.toml"),
    ];
    let source = crates.join("victory-shader/src");
    let mut dirs = Vec::new();
    files(&source, &mut all, &mut dirs);
    dirs.sort();
    for dir in dirs {
        println!("cargo:rerun-if-changed={}", dir.display());
    }
    all.sort();
    let mut hash = blake3::Hasher::new();
    for path in &all {
        println!("cargo:rerun-if-changed={}", path.display());
        // Names and line endings as they are in every checkout.
        let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
        let bytes: Vec<u8> = std::fs::read(path).unwrap_or_default().into_iter().filter(|&b| b != 13).collect();
        hash.update(name.as_bytes());
        hash.update(&(bytes.len() as u64).to_le_bytes());
        hash.update(&bytes);
    }
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rustc-env=VICTORY_TRANSLATOR={}", hash.finalize().to_hex());
    println!("cargo:rustc-env=VICTORY_BUILD_VERSION={}", build_version(&root));
}
