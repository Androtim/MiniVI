//! Repository maintenance. Run with `cargo xtask <command>`.

mod policy;

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "xtask")]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Enforce the asset policy: the repository holds only small text files
    /// we wrote. Checks tracked and untracked-but-not-ignored files.
    Policy {
        /// Check only what is staged for commit (used by the pre-commit hook).
        #[arg(long)]
        staged: bool,
    },
    /// Point git at .githooks/ so every commit runs the policy check.
    InstallHooks,
}

fn main() -> Result<()> {
    let root = workspace_root();
    match Cli::parse().command {
        Cmd::Policy { staged } => policy::run(&root, staged),
        Cmd::InstallHooks => {
            let status = Command::new("git")
                .args(["config", "core.hooksPath", ".githooks"])
                .current_dir(&root)
                .status()
                .context("running git")?;
            anyhow::ensure!(
                status.success(),
                "git config failed (is this a git repository?)"
            );
            println!("hooks installed: commits now run `cargo xtask policy --staged`");
            Ok(())
        }
    }
}

fn workspace_root_from(runtime_manifest: Option<&Path>, compile_manifest: &Path) -> PathBuf {
    runtime_manifest
        .filter(|p| !p.as_os_str().is_empty())
        .and_then(Path::parent)
        .or_else(|| compile_manifest.parent())
        .expect("xtask lives in the workspace")
        .into()
}

fn workspace_root() -> PathBuf {
    let runtime = std::env::var_os("CARGO_MANIFEST_DIR").map(PathBuf::from);
    workspace_root_from(runtime.as_deref(), Path::new(env!("CARGO_MANIFEST_DIR")))
}

#[cfg(test)]
mod tests {
    use super::workspace_root_from;
    use std::path::Path;

    #[test]
    fn workspace_root_prefers_runtime_manifest_dir_over_compile_time() {
        let compile = Path::new("/repo-a/xtask");
        let worktree = Path::new("/repo-b/xtask");
        assert_eq!(workspace_root_from(Some(worktree), compile), Path::new("/repo-b"));
        assert_eq!(workspace_root_from(Some(Path::new("")), compile), Path::new("/repo-a"));
        assert_eq!(workspace_root_from(None, compile), Path::new("/repo-a"));
    }
}
