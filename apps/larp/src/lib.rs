//! `larp`: the command-line front end.
//!
//! Every command reads the user's own files and writes only to stdout or to
//! the user's cache directory (outside the repository).

mod advisor;
mod agility;
mod census;
mod copyback;
mod deps;
mod heap_events;
mod hooks;
mod host_name;
mod inspect;
mod mips;
mod mods;
#[cfg(windows)]
mod nvprofile;
mod pieces;
mod play;
mod run;
mod shader;
mod subrender;
#[cfg(windows)]
mod tdr_cmd;
mod translate;
mod weather;
mod ziplogs;

mod embedded_shaders {
    include!(concat!(env!("OUT_DIR"), "/embedded_shader_replace.rs"));
}

use std::num::NonZeroUsize;
use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

#[derive(Parser)]
#[command(
    name = "MiniXS",
    version = concat!(env!("MINIXS_VERSION"), " (", env!("MINIXS_GIT_SHA"), ")"),
    about = concat!("MiniXS v", env!("MINIXS_VERSION"), " - Windows Direct3D 12 console compatibility runtime")
)]
struct Cli {
    /// Display language (e.g. en, de, fr, es, pl, pt-BR, tr, zh-CN, zh-TW, auto).
    #[arg(long, global = true, value_name = "TAG")]
    lang: Option<String>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Summarise one PE image: headers, sections, imports, TLS, build id.
    Inspect {
        file: PathBuf,
        /// List every imported function.
        #[arg(long)]
        imports: bool,
        /// List every exported function.
        #[arg(long)]
        exports: bool,
    },
    /// Aggregate the imports of every PE image under the given paths and
    /// show which ones our runtime covers. Defaults to the game directory
    /// (`LARP_GAME_DIR`).
    Census {
        paths: Vec<PathBuf>,
        /// Do not count host pass-through as covered.
        #[arg(long)]
        strict: bool,
        /// List every missing `dll!function`, most used first.
        #[arg(long)]
        missing: bool,
    },
    /// List the `dll!export` pairs an import library describes.
    LibExports {
        lib: PathBuf,
        /// List every export, not just per-DLL counts.
        #[arg(long)]
        list: bool,
    },
    /// Find shader containers in files or directories (also inside engine
    /// archives, if uncompressed) and report their layout.
    ShaderInfo {
        paths: Vec<PathBuf>,
        /// Print one line per container found.
        #[arg(long)]
        verbose: bool,
        /// Also list the decoded native instructions (implies --verbose).
        #[arg(long)]
        disasm: bool,
    },
    /// Run every shader found (containers, SGD5 files) through the
    /// translator and report what it cannot handle yet.
    Translate {
        paths: Vec<PathBuf>,
        /// Check emitted DXIL with dxil.dll's validator (`LARP_DXIL`,
        /// else the newest Windows SDK's).
        #[arg(long)]
        validate: bool,
        /// Also create a host D3D12 pipeline for each emitted shader.
        #[arg(long)]
        pipelines: bool,
        /// Print one line per program and outcome.
        #[arg(long)]
        list: bool,
        /// Worker threads (default: every logical core).
        #[arg(long)]
        jobs: Option<usize>,
    },
    /// Compatibility entry point for `MiniXS-Launcher` v1 shader warmup (`shaders <dir>`).
    /// Runs offline diagnostics only when `--validate`, `--pipelines`, or `--list` is passed.
    Shaders {
        paths: Vec<PathBuf>,
        /// Check emitted DXIL with dxil.dll's validator.
        #[arg(long)]
        validate: bool,
        /// Also create a host D3D12 pipeline for each emitted shader.
        #[arg(long)]
        pipelines: bool,
        /// Print one line per program and outcome.
        #[arg(long)]
        list: bool,
        /// Worker threads (default: every logical core).
        #[arg(long)]
        jobs: Option<usize>,
    },
    /// Prepare, map and bind a title executable; with --execute, run it.
    Run {
        exe: PathBuf,
        /// What unimplemented imports do when called.
        #[arg(long, value_enum, default_value_t = Unimplemented::Trap)]
        unimplemented: Unimplemented,
        /// Disable host pass-through (everything must be implemented by us).
        #[arg(long)]
        strict: bool,
        /// Actually start the title. Without it, stop after binding.
        #[arg(long)]
        execute: bool,
        /// The console model the title sees (device type, memory). Without
        /// it, the one chosen in the settings menu, else Series X.
        #[arg(long, value_enum)]
        console: Option<Console>,
        /// The title's budget for streamed memory (texture levels and
        /// geometry) in MB (or `title`/`off`/`0` to keep the title's own), in
        /// place of the one it sets for the console it sees: for a card with
        /// less memory than that console. Lower only; the title drops levels to fit.
        #[arg(long, value_name = "MB|title|off", value_parser = parse_cli_stream_budget_mb)]
        stream_budget: Option<u64>,
        /// The budget of the card's memory the layer goes by, in MB, in
        /// place of the system's where it is lower: for a card other
        /// programs share, or to run as a smaller card.
        #[arg(long, value_name = "MB")]
        card_budget: Option<u64>,
        /// Arguments for the title, after `--` (it reads the whole command
        /// line; a title that relaunches itself passes some).
        #[arg(last = true)]
        title_args: Vec<String>,
    },
    /// Launch a title with MiniXS-Launcher / GTAVI-Bench CLI flags and `VICTORY_*` compatibility.
    Play(play::PlayArgs),
    /// Download and install Microsoft Direct3D 12 Agility SDK 1.620.2 (`D3D12Core.dll` and
    /// `d3d12SDKLayers.dll`) into `D3D12\` beside `MiniXS.exe`.
    GetD3d12 {
        /// Optional destination folder override (defaults to `<exe_dir>\D3D12`).
        #[arg(long, value_name = "PATH")]
        dir: Option<PathBuf>,
    },
    /// Download NVIDIA Streamline + DLSS / DLSS-G DLLs for `MiniXS-Launcher` setup compatibility.
    GetDlss {
        /// Optional destination folder override.
        #[arg(long, value_name = "PATH")]
        dir: Option<PathBuf>,
    },
    /// Download AMD FidelityFX SDK DX12 DLLs for `MiniXS-Launcher` setup compatibility.
    GetFsr {
        /// Optional destination folder override.
        #[arg(long, value_name = "PATH")]
        dir: Option<PathBuf>,
    },
    /// Download MFG Unlocker v1.7.2 for `MiniXS-Launcher` setup compatibility.
    GetMfg {
        /// Optional destination folder override.
        #[arg(long, value_name = "PATH")]
        dir: Option<PathBuf>,
    },
    /// Translate shaders across title files (`MiniXS-Launcher` preload compatibility).
    Preload {
        paths: Vec<PathBuf>,
        /// Worker threads (default: every logical core).
        #[arg(long)]
        jobs: Option<NonZeroUsize>,
    },
    /// Compatibility entry point for `MiniXS-Launcher` v1 pipeline warming (`warm --used`).
    Warm {
        #[arg(long)]
        jobs: Option<NonZeroUsize>,
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long)]
        again: bool,
        #[arg(long)]
        used: bool,
        #[arg(long)]
        these: Option<String>,
    },
    /// Show the paths the environment gives (`LARP_GAME_DIR`,
    /// `LARP_CACHE_DIR`, `LARP_DATA_DIR`) and check them.
    Config,
    /// Bundle the latest logs and settings into a `.zip` with the Windows
    /// username stripped out for safe bug reports.
    ZipLogs,
    /// Show or set Windows' GPU timeout (`TdrDelay`, `TdrDdiDelay`) so slow
    /// frames are not reset as a hung GPU. Setting needs Administrator and a
    /// restart of Windows.
    #[cfg(windows)]
    Tdr {
        /// Seconds the GPU may take before Windows resets it (5 to 60). Only
        /// raises: a value already at or above it is kept.
        #[arg(long, value_name = "SECONDS")]
        delay: Option<u32>,
        /// Delete both values, back to Windows' defaults.
        #[arg(long, conflicts_with = "delay")]
        reset: bool,
    },
    /// Inspect or set NVIDIA's shader heap (driver setting `0x001ABC0F`) to
    /// 1024 or 2048 MiB to prevent `0x887A0005` Device Lost crashes.
    #[cfg(windows)]
    NvProfile {
        /// Set the shader heap to 1024 or 2048 MiB (requires Administrator).
        #[arg(long, value_name = "MB")]
        mb: Option<u32>,
        /// Remove the "Larp (shader heap)" profile (requires Administrator).
        #[arg(long)]
        remove: bool,
        /// Extra executable names to include alongside `MiniXS.exe`, `MiniVI.exe`, and `larp.exe`.
        #[arg(long = "exe", value_name = "EXE")]
        exes: Vec<String>,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum Unimplemented {
    Trap,
    Zero,
}

pub(crate) const MAX_BUDGET_MB: u64 = 1_048_576;

pub(crate) fn parse_cli_stream_budget_mb(value: &str) -> Result<u64, String> {
    let trimmed = value.trim();
    if matches!(
        trimmed.to_ascii_lowercase().as_str(),
        "0" | "off" | "none" | "unlimited" | "uncapped" | "title"
    ) {
        return Ok(0);
    }
    let mb = trimmed.parse::<u64>().map_err(|_| {
        format!("stream budget must be 0..={MAX_BUDGET_MB}, 'title', or 'off'")
    })?;
    if mb > MAX_BUDGET_MB {
        return Err(format!("stream budget must be 0..={MAX_BUDGET_MB}"));
    }
    Ok(mb)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub(crate) enum Console {
    SeriesX,
    SeriesS,
}

struct RunOptions<'a> {
    exe: &'a std::path::Path,
    unimplemented: Unimplemented,
    strict: bool,
    execute: bool,
    console: Option<Console>,
    stream_budget: Option<u64>,
    card_budget: Option<u64>,
    auto_vram_stream_budget: bool,
    play_auto_stream_budget: bool,
    title_args: &'a [String],
}

fn resolve_run_auto_stream_budget_res<F>(
    auto_vram: bool,
    execute: bool,
    hw_rt_enabled: bool,
    pixels: Option<u64>,
    stream_budget: Option<u64>,
    adapter_spec: Option<&str>,
    query_vram: F,
) -> (Option<u64>, Option<String>)
where
    F: FnOnce(Option<&str>) -> Option<(String, u64)>,
{
    if !auto_vram || !execute || stream_budget.is_some() {
        return (stream_budget, None);
    }
    let Some((adapter_name, vram_bytes)) = query_vram(adapter_spec) else {
        return (None, None);
    };
    let budget = play::auto_stream_budget_for_vram_rt_res(vram_bytes, hw_rt_enabled, pixels);
    let note = budget.map(|mb| {
        let vram_gib = vram_bytes as f64 / ((1u64 << 30) as f64);
        let rt_label = if hw_rt_enabled { "RT on" } else { "RT off" };
        format!(
            "stream budget  auto-estimated {mb} MB for '{adapter_name}' ({vram_gib:.2} GiB VRAM, {rt_label}; live DXGI refines at init)"
        )
    });
    (budget, note)
}

#[cfg_attr(not(test), allow(dead_code))]
fn resolve_run_auto_stream_budget<F>(
    auto_vram: bool,
    execute: bool,
    hw_rt_enabled: bool,
    stream_budget: Option<u64>,
    adapter_spec: Option<&str>,
    query_vram: F,
) -> (Option<u64>, Option<String>)
where
    F: FnOnce(Option<&str>) -> Option<(String, u64)>,
{
    resolve_run_auto_stream_budget_res(
        auto_vram,
        execute,
        hw_rt_enabled,
        None,
        stream_budget,
        adapter_spec,
        query_vram,
    )
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ShaderHeapLog {
    WarnUnset(String),
    InfoSet(String),
}

fn classify_shader_heap_startup(own: &str, heap: Option<Option<u32>>) -> Option<ShaderHeapLog> {
    match heap? {
        None => Some(ShaderHeapLog::WarnUnset(format!(
            "NVIDIA shader heap is not set for {own} (using driver default 512 MiB, which can cause 0x887A0005 device-removed crashes); run {own} nv-profile --mb 2048 in an Administrator terminal to raise it"
        ))),
        Some(mb) => Some(ShaderHeapLog::InfoSet(format!(
            "NVIDIA shader heap for {own}: {mb} MiB"
        ))),
    }
}

fn log_shader_heap_startup(own: &str, heap: Option<Option<u32>>) {
    match classify_shader_heap_startup(own, heap) {
        Some(ShaderHeapLog::WarnUnset(msg)) => tracing::warn!("{msg}"),
        Some(ShaderHeapLog::InfoSet(msg)) => tracing::info!("{msg}"),
        None => {}
    }
}

fn execute_run(opts: RunOptions<'_>) -> Result<()> {
    // Capture the real profile name, then apply the mod alias before querying
    // the driver. Loading `nvapi64.dll` can pull in a `winmm.dll` proxy beside
    // the executable as its own dependency. A proxy or mod reads the process'
    // name once, in its `DllMain`, so `LARP_HOST_NAME` (see `host_name::apply`)
    // has to be in place by then, or a patch gated on that name stays off.
    #[cfg(windows)]
    let own = nvprofile::own_name();
    #[cfg(not(windows))]
    let own = "MiniXS.exe".to_owned();
    let host = opts.execute.then(host_name::apply);
    #[cfg(windows)]
    let heap = nvprofile::query_heap_mb(&own);
    #[cfg(not(windows))]
    let heap = None;
    larp_hle::settings::shader_heap_is(heap);
    log_shader_heap_startup(&own, heap);
    // The start options chosen in the settings menu, where the
    // environment and the command line leave them.
    let cli_or_explicit_stream = if opts.play_auto_stream_budget {
        None
    } else {
        opts.stream_budget
    };
    let (menu_stream_budget, card_budget) =
        run::menu_choices(opts.exe, cli_or_explicit_stream, opts.card_budget);
    let (stream_budget, menu_overrode_play_auto) = if opts.play_auto_stream_budget {
        match menu_stream_budget {
            Some(explicit) => (Some(explicit), true),
            None => (opts.stream_budget, false),
        }
    } else {
        (menu_stream_budget, false)
    };
    if menu_overrode_play_auto {
        larp_hle::pager::mark_budget_auto(false);
        if let Some(mb) = stream_budget {
            let label = if mb == 0 {
                "uncapped (title)".to_owned()
            } else {
                format!("{mb} MB")
            };
            larp_core::logging::out_line(&format!(
                "stream budget  settings override auto-selected budget: {label}"
            ));
        }
    }
    let adapter_env = std::env::var("LARP_ADAPTER").ok();
    let adapter_spec = adapter_env
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let hw_rt_enabled = std::env::var("LARP_HW_RT")
        .ok()
        .as_deref()
        .map(str::trim)
        != Some("0");
    let (stream_budget, auto_budget_note) = resolve_run_auto_stream_budget_res(
        opts.auto_vram_stream_budget,
        opts.execute,
        hw_rt_enabled,
        play::env_resolution_pixels(),
        stream_budget,
        adapter_spec,
        play::query_adapter_dedicated_vram,
    );
    if opts.auto_vram_stream_budget {
        larp_hle::pager::mark_budget_auto(auto_budget_note.is_some());
    }
    if let Some(note) = auto_budget_note {
        larp_core::logging::out_line(&note);
    }
    if let Some(host) = host {
        advisor::check(&own, heap);
        mods::load_all(host);
    }
    run::run(
        opts.exe,
        opts.unimplemented,
        opts.strict,
        opts.execute,
        opts.console,
        stream_budget,
        card_budget,
        opts.title_args,
    )
}

pub fn run_cli() -> Result<()> {
    larp_hle::modules::d3d12x::shader_replace::set_embedded(
        embedded_shaders::EMBEDDED_SHADER_REPLACE,
    );
    larp_hle::set_build_label(play::build_stamp());
    let cli = Cli::parse();
    let play_plan = match &cli.command {
        Command::Play(args) => Some(play::prepare_before_logging(args)?),
        _ => {
            play::apply_victory_env_process();
            None
        }
    };
    agility::choose();
    larp_core::logging::init();
    larp_tracy::thread_name("larp-main");
    larp_tracy::wait_for_profiler();
    larp_core::i18n::initialize(cli.lang.as_deref());
    match cli.command {
        Command::Inspect {
            file,
            imports,
            exports,
        } => inspect::run(&file, imports, exports),
        Command::Census {
            paths,
            strict,
            missing,
        } => census::run(paths, strict, missing),
        Command::LibExports { lib, list } => inspect::lib_exports(&lib, list),
        Command::ShaderInfo {
            paths,
            verbose,
            disasm,
        } => shader::run(paths, verbose || disasm, disasm),
        Command::Translate {
            paths,
            validate,
            pipelines,
            list,
            jobs,
        } => {
            // `LARP_VIEW_LIMIT=<null slot>`: translate as on a host whose view heap is capped
            // there, with the end of the title's slots that follows from it.
            if let Some(n) = std::env::var("LARP_VIEW_LIMIT").ok().and_then(|v| v.parse().ok()) {
                larp_hle::translate_as_host(n);
            }
            translate::run(paths, validate, pipelines, list, jobs)
        }
        Command::Shaders {
            paths,
            validate,
            pipelines,
            list,
            jobs,
        } => {
            if validate || pipelines || list {
                if let Some(n) = std::env::var("LARP_VIEW_LIMIT").ok().and_then(|v| v.parse().ok()) {
                    larp_hle::translate_as_host(n);
                }
                translate::run(paths, validate, pipelines, list, jobs)
            } else {
                deps::shaders()
            }
        }
        Command::Run {
            exe,
            unimplemented,
            strict,
            execute,
            console,
            stream_budget,
            card_budget,
            title_args,
        } => execute_run(RunOptions {
            exe: &exe,
            unimplemented,
            strict,
            execute,
            console,
            stream_budget,
            card_budget,
            auto_vram_stream_budget: true,
            play_auto_stream_budget: false,
            title_args: &title_args,
        }),
        Command::Play(args) => {
            let plan = play_plan.expect("prepared above");
            let exe = play::resolve_play_exe(&args)?;
            execute_run(RunOptions {
                exe: &exe,
                unimplemented: Unimplemented::Trap,
                strict: false,
                execute: true,
                console: plan.console,
                stream_budget: plan.stream_budget,
                card_budget: plan.card_budget,
                auto_vram_stream_budget: false,
                play_auto_stream_budget: plan.auto_stream_budget,
                title_args: &args.title_args,
            })
        }
        Command::GetD3d12 { dir } => deps::get_d3d12(dir),
        Command::GetDlss { dir } => deps::get_dlss(dir),
        Command::GetFsr { dir } => deps::get_fsr(dir),
        Command::GetMfg { dir } => deps::get_mfg(dir),
        Command::Preload { paths, jobs } => deps::preload(paths, jobs.map(NonZeroUsize::get)),
        Command::Warm { used, .. } => deps::warm(used),
        Command::Config => show_config(),
        Command::ZipLogs => ziplogs::run(),
        #[cfg(windows)]
        Command::Tdr { delay, reset } => tdr_cmd::command(delay, reset),
        #[cfg(windows)]
        Command::NvProfile { mb, remove, exes } => {
            let names = nvprofile::exe_names(Some(&nvprofile::own_name()), &exes);
            if remove {
                nvprofile::remove()
            } else if let Some(mb) = mb {
                nvprofile::install(mb, &names)
            } else {
                nvprofile::status(&names)
            }
        }
    }
}

fn show_config() -> Result<()> {
    let cfg = larp_core::Config::load()?;
    let game = match &cfg.game_dir {
        Some(p) if p.exists() => format!("{}", p.display()),
        Some(p) => format!("{}  (does not exist)", p.display()),
        None => "(not set)".to_owned(),
    };
    let tag = larp_core::i18n::language();
    let lang_name = larp_core::i18n::language_name(tag).unwrap_or(tag);
    println!("language    : {tag} ({lang_name})");
    println!("game_dir    : {game}");
    println!("cache_dir   : {}", cfg.cache_dir.display());
    println!("data_dir    : {}", cfg.data_dir.display());
    for p in cfg.game_dir.iter().chain([&cfg.cache_dir, &cfg.data_dir]) {
        if let Err(e) = larp_core::ensure_outside_repo(p) {
            println!("POLICY VIOLATION: {e}");
        }
    }
    Ok(())
}

/// Paths given on the command line, or the game directory (`LARP_GAME_DIR`).
pub(crate) fn default_paths(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    if !paths.is_empty() {
        return Ok(paths);
    }
    let game = larp_core::Config::load()?.game_dir;
    anyhow::ensure!(game.is_some(), "no paths given and LARP_GAME_DIR is not set");
    Ok(game.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_and_compat_subcommands_parse() {
        assert!(matches!(
            Cli::try_parse_from(["MiniXS", "run", "title.exe", "--execute"]).map(|c| c.command),
            Ok(Command::Run { .. })
        ));
        assert!(matches!(
            Cli::try_parse_from(["MiniXS", "shaders", "shaders_dir"]).map(|c| c.command),
            Ok(Command::Shaders { validate: false, pipelines: false, list: false, .. })
        ));
        assert!(matches!(
            Cli::try_parse_from(["MiniXS", "shaders", "--validate", "shaders_dir"]).map(|c| c.command),
            Ok(Command::Shaders { validate: true, .. })
        ));
        assert!(matches!(
            Cli::try_parse_from(["MiniXS", "translate", "shaders_dir"]).map(|c| c.command),
            Ok(Command::Translate { .. })
        ));
        assert!(matches!(
            Cli::try_parse_from(["MiniXS", "play", "title.exe", "--series-s"]).map(|c| c.command),
            Ok(Command::Play(_))
        ));
        assert!(matches!(
            Cli::try_parse_from(["MiniXS", "get-d3d12"]).map(|c| c.command),
            Ok(Command::GetD3d12 { dir: None })
        ));
        assert!(matches!(
            Cli::try_parse_from(["MiniXS", "get-d3d12", "--dir", "custom"]).map(|c| c.command),
            Ok(Command::GetD3d12 { dir: Some(_) })
        ));
        assert!(matches!(
            Cli::try_parse_from(["MiniXS", "get-dlss"]).map(|c| c.command),
            Ok(Command::GetDlss { dir: None })
        ));
        assert!(matches!(
            Cli::try_parse_from(["MiniXS", "get-fsr"]).map(|c| c.command),
            Ok(Command::GetFsr { dir: None })
        ));
        assert!(matches!(
            Cli::try_parse_from(["MiniXS", "get-mfg"]).map(|c| c.command),
            Ok(Command::GetMfg { dir: None })
        ));
        assert!(matches!(
            Cli::try_parse_from(["MiniXS", "preload", "game_dir"]).map(|c| c.command),
            Ok(Command::Preload { .. })
        ));
        assert!(matches!(
            Cli::try_parse_from(["MiniXS", "warm", "--used"]).map(|c| c.command),
            Ok(Command::Warm { used: true, .. })
        ));
    }

    #[test]
    fn embedded_shader_replace_assets_are_compiled_and_non_empty() {
        assert!(
            embedded_shaders::EMBEDDED_SHADER_REPLACE
                .iter()
                .any(|(name, bytes)| name.ends_with(".dxil") && !bytes.is_empty()),
            "expected compiled .dxil shader replacements to be embedded"
        );
    }

    #[test]
    fn run_auto_stream_budget_uses_continuous_formula_without_double_probing_play() {
        // Non-execute and Play paths never probe DXGI here.
        assert_eq!(
            resolve_run_auto_stream_budget(true, false, true, None, None, |_| {
                panic!("must not probe when execute=false")
            }),
            (None, None)
        );
        assert_eq!(
            resolve_run_auto_stream_budget(false, true, true, None, None, |_| {
                panic!("must not double-probe Command::Play")
            }),
            (None, None)
        );
        // Explicit `Some(0)` (uncapped) and `Some(mb)` bypass probing and stay intact.
        assert_eq!(
            resolve_run_auto_stream_budget(true, true, true, Some(0), None, |_| {
                panic!("must preserve explicit Some(0)")
            }),
            (Some(0), None)
        );
        assert_eq!(
            resolve_run_auto_stream_budget(true, true, true, Some(3000), None, |_| {
                panic!("must preserve explicit Some(3000)")
            }),
            (Some(3000), None)
        );
        for (name, vram, spec) in [
            ("RTX 4050 6GB", 6u64 << 30, None),
            ("AMD Radeon RX 6600", 8u64 << 30, Some("RX 6600")),
            ("RTX 3080 10GB", 10u64 << 30, None),
            ("RTX 3080 Ti 12GB", 12u64 << 30, None),
            ("RX 7900 XTX", 24u64 << 30, None),
        ] {
            let (b_on, note_on) = resolve_run_auto_stream_budget(true, true, true, None, spec, |s| {
                assert_eq!(s, spec);
                Some((name.to_owned(), vram))
            });
            let (b_off, note_off) = resolve_run_auto_stream_budget(true, true, false, None, spec, |s| {
                assert_eq!(s, spec);
                Some((name.to_owned(), vram))
            });
            assert_eq!(b_on, play::auto_stream_budget_for_vram_rt_res(vram, true, None));
            assert_eq!(b_off, play::auto_stream_budget_for_vram_rt_res(vram, false, None));
            assert!(b_off.unwrap() >= b_on.unwrap());
            assert!(
                note_on
                    .as_deref()
                    .is_some_and(|s| s.contains("RT on") && s.contains(name) && s.contains("live DXGI"))
            );
            assert!(
                note_off
                    .as_deref()
                    .is_some_and(|s| s.contains("RT off") && s.contains(name) && s.contains("live DXGI"))
            );
        }
        // `run --stream-budget title` parses as `Some(0)` (explicit uncapped).
        let parsed = Cli::try_parse_from(["MiniXS", "run", "title.exe", "--stream-budget", "title"])
            .expect("parse --stream-budget title");
        assert!(matches!(parsed.command, Command::Run { stream_budget: Some(0), .. }));
    }

    #[test]
    fn shader_heap_startup_classification_distinguishes_non_nvidia_unset_and_set() {
        assert_eq!(classify_shader_heap_startup("MiniXS.exe", None), None);
        assert_eq!(
            classify_shader_heap_startup("MiniXS.exe", Some(None)),
            Some(ShaderHeapLog::WarnUnset(
                "NVIDIA shader heap is not set for MiniXS.exe (using driver default 512 MiB, which can cause 0x887A0005 device-removed crashes); run MiniXS.exe nv-profile --mb 2048 in an Administrator terminal to raise it".to_owned()
            ))
        );
        assert_eq!(
            classify_shader_heap_startup("MiniXS.exe", Some(Some(2048))),
            Some(ShaderHeapLog::InfoSet(
                "NVIDIA shader heap for MiniXS.exe: 2048 MiB".to_owned()
            ))
        );
    }

    #[test]
    fn run_auto_stream_budget_res_scales_4k_and_1440p() {
        let vram_8gb = |_: Option<&str>| Some(("RTX 4060 Ti 8GB".to_owned(), 8u64 << 30));
        let vram_12gb = |_: Option<&str>| Some(("RTX 3080 Ti 12GB".to_owned(), 12u64 << 30));
        let b_8_4k = resolve_run_auto_stream_budget_res(true, true, true, Some(3840 * 2160), None, None, vram_8gb).0.unwrap();
        let b_8_1440 = resolve_run_auto_stream_budget_res(true, true, true, Some(2560 * 1440), None, None, vram_8gb).0.unwrap();
        let b_8_1080 = resolve_run_auto_stream_budget_res(true, true, true, Some(1920 * 1080), None, None, vram_8gb).0.unwrap();
        assert!(b_8_1080 > b_8_1440 && b_8_1440 >= b_8_4k && b_8_4k == 2400);
        assert_eq!(
            resolve_run_auto_stream_budget_res(true, true, true, Some(3840 * 2160), None, None, vram_12gb)
                .0,
            Some(4437)
        );
        assert_eq!(
            resolve_run_auto_stream_budget_res(true, true, false, Some(3840 * 2160), None, None, vram_12gb)
                .0,
            Some(4761)
        );
        let b_12_1440_on = resolve_run_auto_stream_budget_res(true, true, true, Some(2560 * 1440), None, None, vram_12gb).0.unwrap();
        let b_12_1440_off = resolve_run_auto_stream_budget_res(true, true, false, Some(2560 * 1440), None, None, vram_12gb).0.unwrap();
        assert!(b_12_1440_off > b_12_1440_on && b_12_1440_on > 4437);
        // Explicit overrides remain untouched even at 4K.
        assert_eq!(
            resolve_run_auto_stream_budget_res(true, true, true, Some(3840 * 2160), Some(0), None, |_| {
                panic!("must preserve explicit uncapped")
            })
            .0,
            Some(0)
        );
    }
}
