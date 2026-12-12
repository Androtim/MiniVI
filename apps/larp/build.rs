//! Exports the two data symbols the D3D12 loader reads to pick the Agility
//! SDK's runtime (`src/agility.rs`), embeds git metadata, compiles the
//! replacement shaders into `target/shader-replace/`, and generates the embedded
//! `shader-replace` table in `OUT_DIR` so `MiniXS.exe` runs single-file.
//!
//! An adjacent `shader-replace\` folder on disk (or `LARP_SHADER_REPLACE`)
//! still overrides the embedded table when present.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::SystemTime;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=agility-gnu.def");
    println!("cargo:rerun-if-env-changed=MINIXS_GIT_SHA");
    println!("cargo:rerun-if-env-changed=MINIVI_GIT_SHA");
    println!("cargo:rerun-if-env-changed=MINIXS_VERSION");
    println!("cargo:rerun-if-env-changed=GITHUB_REF");
    println!("cargo:rerun-if-env-changed=GITHUB_REF_NAME");
    let target_env = std::env::var("CARGO_CFG_TARGET_ENV");
    if target_env.as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKVersion,DATA");
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKPath,DATA");
        // A `winmm.dll` proxy beside the program is loaded by `mods::load_all`,
        // not while Windows starts the process: mods that read the host's
        // name then see `LARP_HOST_NAME` (`src/host_name.rs`).
        println!("cargo:rustc-link-arg-bins=/DELAYLOAD:winmm.dll");
        // Windows reads `D3D12SDKVersion` when `d3d12.dll` is loaded: on
        // its first use, after `agility::choose` set it at startup.
        println!("cargo:rustc-link-arg-bins=/DELAYLOAD:d3d12.dll");
        println!("cargo:rustc-link-arg-bins=delayimp.lib");
    } else if target_env.as_deref() == Ok("gnu") {
        let def = Path::new(env!("CARGO_MANIFEST_DIR")).join("agility-gnu.def");
        println!("cargo:rustc-link-arg-bins={}", def.display());
    }
    emit_git_sha();
    replacements();
}

fn emit_git_sha() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
    let git_head = repo.join(".git");
    if git_head.exists() {
        println!("cargo:rerun-if-changed={}", git_head.display());
    }
    let sha = std::env::var("MINIXS_GIT_SHA")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            std::env::var("MINIVI_GIT_SHA")
                .ok()
                .filter(|s| !s.trim().is_empty())
        })
        .or_else(|| {
            Command::new("git")
                .args(["rev-parse", "--short=7", "HEAD"])
                .current_dir(&repo)
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_else(|| "dev".to_owned());
    println!("cargo:rustc-env=MINIXS_GIT_SHA={sha}");
    println!("cargo:rustc-env=MINIVI_GIT_SHA={sha}");

    let raw_ver = std::env::var("MINIXS_VERSION")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            let is_tag = std::env::var("GITHUB_REF")
                .ok()
                .is_some_and(|r| r.starts_with("refs/tags/v"));
            if !is_tag {
                return None;
            }
            std::env::var("GITHUB_REF_NAME")
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
        })
        .or_else(|| {
            Command::new("git")
                .args(["describe", "--tags", "--exact-match", "--match", "v[0-9]*", "HEAD"])
                .current_dir(&repo)
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
                .filter(|s| !s.is_empty())
        })
        .or_else(|| {
            Command::new("git")
                .args(["describe", "--tags", "--abbrev=0", "--match", "v[0-9]*", "HEAD"])
                .current_dir(&repo)
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_else(|| "2.1.2".to_owned());
    let ver = raw_ver
        .strip_prefix('v')
        .or_else(|| raw_ver.strip_prefix('V'))
        .unwrap_or(&raw_ver);
    let ver = if ver.is_empty() { "2.1.2" } else { ver };
    println!("cargo:rustc-env=MINIXS_VERSION={ver}");
}

/// A replacement's stage names and dxc's target profiles.
const STAGES: [(&str, &str); 4] = [
    ("compute", "cs_6_6"),
    ("pixel", "ps_6_6"),
    ("vertex", "vs_6_6"),
    ("mesh", "ms_6_6"),
];

/// The target profile of a file named `<16 hex>.<stage>` (without its
/// extension); `None` for any other name.
fn profile(name: &str) -> Option<&'static str> {
    let (hash, stage) = name.split_once('.')?;
    if hash.len() != 16
        || !hash
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return None;
    }
    STAGES.iter().find(|(s, _)| *s == stage).map(|(_, p)| *p)
}

fn modified(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

/// The newest include under `dir`, by modification time.
fn newest_include(dir: &Path, newest: &mut Option<SystemTime>) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            newest_include(&path, newest);
        } else if matches!(
            path.extension().and_then(|e| e.to_str()),
            Some("hlsli" | "h")
        ) {
            *newest = (*newest).max(modified(&path));
        }
    }
}

fn dxc() -> PathBuf {
    if let Some(named) = std::env::var_os("DXC").filter(|d| !d.is_empty()) {
        return named.into();
    }
    #[cfg(windows)]
    {
        let kits = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
        let mut found: Vec<PathBuf> = std::fs::read_dir(kits)
            .into_iter()
            .flatten()
            .flatten()
            .map(|version| version.path().join("x64").join("dxc.exe"))
            .filter(|exe| exe.is_file())
            .collect();
        found.sort();
        if let Some(newest) = found.pop() {
            return newest;
        }
    }
    "dxc".into()
}

/// One file compiled; written beside the output and renamed, so a reader
/// never sees half a file, and on failure the old output stays.
fn compile(dxc: &Path, from: &Path, to: &Path, profile: &str, extra_args: &[&str]) -> Result<(), String> {
    let part = to.with_extension("dxil.part");
    let run = Command::new(dxc)
        .args([
            "-nologo",
            "-T",
            profile,
            "-E",
            "main",
            "-HV",
            "2021",
            "-O3",
            "-Qstrip_reflect",
        ])
        .args(extra_args)
        .arg(from)
        .arg("-Fo")
        .arg(&part)
        .output()
        .map_err(|e| {
            format!(
                "dxc ({}) did not start: {e}; name the compiler in DXC",
                dxc.display()
            )
        })?;
    if !run.status.success() {
        return Err(format!(
            "{}:\n{}",
            from.display(),
            String::from_utf8_lossy(&run.stderr)
        ));
    }
    std::fs::rename(&part, to).map_err(|e| format!("{}: {e}", to.display()))
}

fn parallel_jobs() -> usize {
    if let Ok(val) = std::env::var("LARP_DXC_JOBS")
        && let Ok(n) = val.trim().parse::<usize>()
    {
        return n.clamp(1, 16);
    }
    std::thread::available_parallelism().map_or(2, |n| n.get().min(4))
}

fn supports_quad_mask(path: &Path) -> bool {
    let Ok(src) = std::fs::read_to_string(path) else {
        return false;
    };
    if src.contains("LARP_QUAD_MASK") {
        return true;
    }
    let Some(dir) = path.parent() else {
        return false;
    };
    for line in src.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("#include")
            && let Some(start) = rest.find('"')
            && let Some(end) = rest[start + 1..].find('"')
        {
            let inc = dir.join(&rest[start + 1..start + 1 + end]);
            if std::fs::read_to_string(&inc).is_ok_and(|s| s.contains("LARP_QUAD_MASK")) {
                return true;
            }
        }
    }
    false
}

fn copy_if_newer(from: &Path, to: &Path) -> Result<(), String> {
    if modified(to) >= modified(from) && to.is_file() {
        return Ok(());
    }
    std::fs::copy(from, to)
        .map(|_| ())
        .map_err(|e| format!("{}: {e}", to.display()))
}

fn replacements() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
    let shaders = repo.join("shaders");
    let sources = shaders.join("replace");
    let out = repo.join("target").join("shader-replace");
    let cargo_out = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR"));
    let embedded_dir = cargo_out.join("shader-replace");
    println!("cargo:rerun-if-changed={}", shaders.display());
    println!("cargo:rerun-if-changed={}", out.display());
    println!("cargo:rerun-if-env-changed=DXC");
    println!("cargo:rerun-if-env-changed=LARP_DXC_JOBS");
    std::fs::create_dir_all(&embedded_dir)
        .unwrap_or_else(|e| panic!("{}: {e}", embedded_dir.display()));

    let mut embedded_files: Vec<String> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&sources) {
        let mut files: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        files.sort();
        std::fs::create_dir_all(&out).unwrap_or_else(|e| panic!("{}: {e}", out.display()));
        let mut include = None;
        newest_include(&shaders, &mut include);
        let mut failed: Vec<String> = Vec::new();
        let mut jobs: Vec<(&Path, PathBuf, &'static str, &'static [&'static str])> = Vec::new();
        let mut embed_dxil: Vec<(PathBuf, String)> = Vec::new();
        for path in &files {
            let (Some(name), Some(kind)) = (
                path.file_stem().and_then(|s| s.to_str()),
                path.extension().and_then(|e| e.to_str()),
            ) else {
                continue;
            };
            if !matches!(kind, "hlsl" | "views" | "interface") {
                continue;
            }
            let Some(profile) = profile(name) else {
                failed.push(format!(
                    "{}: not named <16 hex digits>.<compute|pixel|vertex|mesh>.{kind}",
                    path.display()
                ));
                continue;
            };
            let from = modified(path);
            if kind != "hlsl" {
                let file_name = format!("{name}.{kind}");
                let to = out.join(&file_name);
                if modified(&to) < from
                    && let Err(e) = std::fs::copy(path, &to)
                {
                    failed.push(format!("{}: {e}", to.display()));
                    continue;
                }
                if let Err(e) = copy_if_newer(&to, &embedded_dir.join(&file_name)) {
                    failed.push(e);
                } else {
                    embedded_files.push(file_name);
                }
                continue;
            }
            let file_name = format!("{name}.dxil");
            let to = out.join(&file_name);
            let up_to_date =
                modified(&to).is_some_and(|made| Some(made) >= from && Some(made) >= include);
            if !up_to_date {
                jobs.push((path.as_path(), to.clone(), profile, &[]));
            }
            embed_dxil.push((to, file_name));
            if profile == "ps_6_6" && supports_quad_mask(path) {
                let quad_name = format!("{name}.quad.dxil");
                let quad_to = out.join(&quad_name);
                let quad_up = modified(&quad_to)
                    .is_some_and(|made| Some(made) >= from && Some(made) >= include);
                if !quad_up {
                    jobs.push((path.as_path(), quad_to.clone(), profile, &["-DLARP_QUAD_MASK=1"]));
                }
                embed_dxil.push((quad_to, quad_name));
            }
        }
        if !jobs.is_empty() {
            let compiler = dxc();
            // Keep large compute shaders (>150 KiB such as 191ecaed66eea3b1)
            // serialized so peak compiler RAM never stacks across parallel workers (#249).
            const HEAVY_SHADER_BYTES: u64 = 150 * 1024;
            let (serial_jobs, parallel_jobs_list): (Vec<_>, Vec<_>) = jobs
                .into_iter()
                .partition(|(from, _, _, _)| std::fs::metadata(from).is_ok_and(|m| m.len() > HEAVY_SHADER_BYTES));
            for (from, to, profile, extra) in serial_jobs {
                if let Err(e) = compile(&compiler, from, &to, profile, extra) {
                    failed.push(e);
                }
            }
            if !parallel_jobs_list.is_empty() {
                let workers = parallel_jobs().min(parallel_jobs_list.len());
                let next = AtomicUsize::new(0);
                let compile_failed = Mutex::new(Vec::new());
                std::thread::scope(|scope| {
                    for _ in 0..workers {
                        scope.spawn(|| {
                            loop {
                                let index = next.fetch_add(1, Ordering::Relaxed);
                                let Some(&(from, ref to, profile, extra)) = parallel_jobs_list.get(index) else {
                                    break;
                                };
                                if let Err(e) = compile(&compiler, from, to, profile, extra) {
                                    compile_failed.lock().unwrap().push((index, e));
                                }
                            }
                        });
                    }
                });
                let mut compile_failed = compile_failed.into_inner().unwrap();
                compile_failed.sort_by_key(|(index, _)| *index);
                failed.extend(compile_failed.into_iter().map(|(_, e)| e));
            }
        }
        assert!(
            failed.is_empty(),
            "replacement shaders:\n{}",
            failed.join("\n")
        );
        for (to, file_name) in embed_dxil {
            if let Err(e) = copy_if_newer(&to, &embedded_dir.join(&file_name)) {
                failed.push(e);
            } else {
                embedded_files.push(file_name);
            }
        }
        assert!(
            failed.is_empty(),
            "replacement shaders:\n{}",
            failed.join("\n")
        );
    }

    embedded_files.sort();
    embedded_files.dedup();
    let mut table = String::from("pub static EMBEDDED_SHADER_REPLACE: &[(&str, &[u8])] = &[\n");
    for name in &embedded_files {
        let _ = writeln!(
            table,
            "    ({name:?}, include_bytes!(concat!(env!(\"OUT_DIR\"), \"/shader-replace/{name}\"))),"
        );
    }
    table.push_str("];\n");
    let generated = cargo_out.join("embedded_shader_replace.rs");
    if std::fs::read_to_string(&generated).ok().as_deref() != Some(&table) {
        std::fs::write(&generated, table)
            .unwrap_or_else(|e| panic!("{}: {e}", generated.display()));
    }
}
