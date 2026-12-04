//! `victory play`, and `victory` started with no command at all (a double
//! click): launches the configured GDK title with this fork's settings, so
//! that placing this program in a GDK title folder (containing
//! `MicrosoftGame.config`) is all there is to start. What
//! `scripts\play-foxhound.ps1` does, built in.
//!
//! Nothing is written beside the program or into the title's folder: the
//! settings the F1 menu saves (`victory-settings.txt`), the logs and NVIDIA's
//! files are kept under `%LOCALAPPDATA%\victory`, where the caches and the
//! saves already are.
//!
//! NVIDIA's DLSS and frame generation files are NVIDIA's and are not part of
//! this program. Where they are missing, the first start asks once whether to
//! fetch them from NVIDIA's own GitHub (`victory get-dlss` does it later);
//! without them the title runs with its own upscaling.
//!
//! AMD's FSR 3 frame generation files are AMD's, likewise: on a card without
//! DLSS Frame Generation (or with FSR 3 chosen in F1) the first start asks
//! once whether to fetch them from AMD's own GitHub (`victory get-fsr`).
//!
//! The one thing that goes beside the program: on a PC whose Direct3D 12 runs
//! no shader model 6.6 (Windows 10's own stops at 6.5), Microsoft's newer
//! runtime, `D3D12\D3D12Core.dll` from Microsoft's NuGet package, after asking
//! (`victory get-d3d12`). Windows loads it only from there (main.rs).
//!
//! MFG Unlocker, someone else's mod that unlocks DLSS Frame Generation on RTX
//! 20 and 30 cards, is an option (F1, MFG UNLOCKER; off by default, asked once
//! on such a card): on, it is fetched from its author's GitHub release into
//! `%LOCALAPPDATA%\victory\mfg-unlocker` and loaded by this program at the
//! start (`victory get-mfg` fetches it by hand). It writes its own logs and
//! settings beside the program.

use std::collections::BTreeMap;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

/// `scripts\get-nvidia-sdks.ps1`, run by Windows PowerShell.
const FETCH: &str = include_str!("../../../scripts/get-nvidia-sdks.ps1");

/// `scripts\get-amd-fsr.ps1`, run by Windows PowerShell.
const FETCH_FSR: &str = include_str!("../../../scripts/get-amd-fsr.ps1");

/// `scripts\get-d3d12.ps1`, run by Windows PowerShell.
const FETCH_D3D12: &str = include_str!("../../../scripts/get-d3d12.ps1");

/// The two AMD files FSR 3 frame generation loads.
const FSR_FILES: [&str; 2] = ["amd_fidelityfx_loader_dx12.dll", "amd_fidelityfx_framegeneration_dx12.dll"];

/// The settings the title is started with (`scripts\play-foxhound.ps1` has
/// the same, with what each is for).
const SETTINGS: &[(&str, &str)] = &[
    // Submission and copy machinery
    ("VICTORY_THIN", "1"),
    ("VICTORY_JOIN_PARTS", "8"),
    ("VICTORY_RELAY", "2"),
    ("VICTORY_RELAY_COPY", "1"),
    ("VICTORY_WIDE_BACK", "1"),
    ("VICTORY_CARD_REHASH_RUNS", "1"),
    ("VICTORY_JOIN_COPIES", "1"),
    ("VICTORY_CARD_STEPS", "2"),
    ("VICTORY_CARD_BUFFERS_MIN_KB", "64"),
    ("VICTORY_INDIRECT_WINDOW", "1"),
    ("VICTORY_INDIRECT_BATCH", "2"),
    ("VICTORY_UPLOAD_AHEAD", "1"),
    ("VICTORY_SHOW_AFTER", "1"),
    ("VICTORY_MAP_THREADS", "1"),
    // The title's present goes on once the frame ahead has at most two submissions left to
    // send (in-run A/B: the frame's p90 4.2 +- 1.4 ms shorter, its median 1.0 +- 0.6)
    ("VICTORY_PRESENT_RELEASE", "2"),
    // A frame's texture passes within 8 ms together; helpers woken at each submission's start
    // (foxhound 0.2.0-pre.4, from its PR #13; its launcher sets 8 and 1)
    ("VICTORY_TEXSPK_PASS_MS", "8"),
    ("VICTORY_PASSES_HOT", "1"),
    // The layer's threads a frame waits for, above normal priority (foxhound: cutscene worst second 74.8 -> 63.8 ms)
    ("VICTORY_HELPER_PRIORITY", "1"),
    // Hold the title's "highest" job threads at normal for the whole run while keeping
    // time-critical audio priority untouched (`TrustNo1/Darner` 2a8566e, GPL-3.0).
    ("VICTORY_TITLE_PRIORITY_MAX", "0"),
    // Shader writes into big write-combined copies stay on the card
    ("VICTORY_WC_NO_BACK", "1"),
    ("VICTORY_WC_NO_BACK_MIN_KB", "1024"),
    // The title's page-mapping copies kept without Windows views
    ("VICTORY_SOFT_VIEWS", "copies"),
    // Textures
    ("VICTORY_TEXTURE_POOL", "1"),
    ("VICTORY_RIPE_BLOCKS", "0"),
    ("VICTORY_TEXTURE_NO_WAIT", "1"),
    ("VICTORY_TEXTURE_CATCHUP", "1"),
    ("VICTORY_TEXTURE_STAGE_MS", "24"),
    ("VICTORY_LEVELS_ON_DEMAND", "0"),
    ("VICTORY_READBACK_POOL", "1"),
    ("VICTORY_READBACK_POOL_MB", "64"),
    ("VICTORY_NAN_SCRUB", "1"),
    ("VICTORY_PRELUDE_UPLOADS", "1"),
    ("VICTORY_SHOW_NEW_LATER", "1"),
    ("VICTORY_SHOW_UPLOADED", "1"),
    ("VICTORY_PARK_COMPACT_WASTE", "1"),
    ("VICTORY_TABLED_REREAD", "1"),
    ("VICTORY_QUEUE_HOST_TEXTURES", "0"),
    // Descriptor heaps' records
    ("VICTORY_HEAP_SYNC_FIRST", "1"),
    ("VICTORY_SYNC_IN_PLACE", "1"),
    ("VICTORY_SPANS_QUICK", "1"),
    ("VICTORY_SYNC_FINE", "1"),
    ("VICTORY_HEAP_SYNC_AT_SUBMIT", "1"),
    ("VICTORY_DYNAMIC_CHUNK", "256"),
    // Light without the title's ray tracing
    ("VICTORY_AMBIENT", "0.8"),
    ("VICTORY_AMBIENT_AIR", "1"),
    // Rays miss nodes while the structure builder is off (avoids garbage light from unbuilt structures)
    ("VICTORY_BVH_MISS", "1"),
    // Pixel programs keep the console's early depth test
    ("VICTORY_EARLY_DEPTH", "1"),
    // Left out: the decal heap's defragmentation and the heat-haze pass
    ("VICTORY_LEAVE_OUT", "02384a60fda6f2d0,731a39171b568298"),
    // Reflections temporal-resolve wide-wave shaders folded for exact 64-lane wave semantics
    // (`TrustNo1/Darner` #74/#210/#267, GPL-3.0; SSR pre-pass stays excluded)
    ("VICTORY_EXACT64", "71883e40620a567a+7168dd781ca7efb9"),
    // Pipelines the title makes are written down, for `victory warm`
    ("VICTORY_PIPELINE_BOOK", "1"),
    // Memory stack (skornuta): texture slots left unused are given back under pressure,
    // old command allocators are taken anew, and small indirect budgets share card memory
    ("VICTORY_SLOT_EVICT", "1"),
    ("VICTORY_ALLOCATOR_TRIM", "1"),
    ("VICTORY_BUDGET_PACK", "1"),
    // Loose sub-cell windows and stream bounding (`SandBar-developer/VIctory-SandBar` e414204/9de6e35, GPL-3.0)
    ("VICTORY_WINDOW_KB", "256"),
    ("VICTORY_WINDOW_TAILS", "1"),
    ("VICTORY_STREAM_BOUND", "1"),
];

/// Path settings a start keeps from its surroundings; every other
/// `VICTORY_...` variable is cleared before the settings are put in (a
/// restart from the menu inherits the last run's).
const KEPT: &[&str] = &[
    "VICTORY_HOME",
    "VICTORY_ADAPTER",
    "VICTORY_CONFIG",
    "VICTORY_GAME_DIR",
    "VICTORY_CACHE_DIR",
    "VICTORY_DATA_DIR",
    "VICTORY_STREAMLINE_DIR",
    "VICTORY_FIDELITYFX_DIR",
    "VICTORY_LOG",
    "VICTORY_INPUT_RECORD",
    "VICTORY_INPUT_PLAY",
    "VICTORY_NO_CONSOLE",
    "VICTORY_RESTART_EXIT_CODE",
];

const FG_TYPES: [&str; 3] = ["auto", "dlss", "fsr"];
/// The default mouse and keyboard bindings, written beside the settings on first use.
const MNK_BINDINGS: &str = include_str!("../../../bindings.ini");

const RESOLUTIONS: [&str; 3] = ["1440", "1080to1440", "4k"];
const DLSS_MODES: [&str; 5] = ["off", "dlaa", "quality", "balanced", "performance"];
/// The Series S scene heights the F1 menu offers and the DLSS mode of each: the picture
/// is 1920x1080, the scene that mode's share of it (720: the game's own size, and what
/// it stays at without DLSS: the title's own FidelityFX path from 540 stopped it at the
/// start, 0xc0000094, a division by zero in the title, 2026-11-28).
const S_SIZES: [(&str, &str); 4] = [
    ("1080", "dlaa"),
    ("720", "quality"),
    ("626", "balanced"),
    ("540", "performance"),
];

#[derive(clap::Args, Clone, Debug)]
pub(crate) struct Play {
    /// The title's executable (or GDK title folder). Without it: discovered
    /// from `MicrosoftGame.config` or a single non-runner `.exe` beside this
    /// program, in `VICTORY_GAME_DIR`, or in the current folder.
    exe: Option<PathBuf>,
    /// The Series S profile (1280x720 inside: faster, softer).
    #[arg(long)]
    series_s: bool,
    /// 1440: output and scene 2560x1440; 1080to1440: scene 1920x1080
    /// upscaled by the title; 4k: the stock 3840x2160 output.
    #[arg(long, default_value = "1440", value_parser = RESOLUTIONS)]
    res: String,
    /// DLSS in place of the title's upscaling (needs NVIDIA's files).
    #[arg(long, default_value = "quality", value_parser = DLSS_MODES)]
    dlss: String,
    /// DLSS frame generation on from the start: frames shown for each one
    /// rendered, 2 to 6. Without it, it is off (see `--framegen-ready`).
    #[arg(long, value_parser = clap::value_parser!(u32).range(2..=6))]
    framegen: Option<u32>,
    /// Frame generation made ready but off at the start, so that the F1 menu
    /// switches it while playing. Not by default: ready but off, frames go
    /// through Streamline's swap chain, which can cap non-framegen frame rate.
    #[arg(long)]
    framegen_ready: bool,
    /// (The default now; still accepted.)
    #[arg(long)]
    no_framegen_ready: bool,
    /// Which frame generation: auto (DLSS frame generation where the card has
    /// it, RTX 40 and later, else AMD FSR 3), dlss, or fsr (2X at most). FSR 3
    /// needs AMD's FidelityFX DLLs (`VICTORY_FIDELITYFX_DIR`, else a
    /// `fidelityfx` folder beside this program) and, on Series X, DLSS.
    #[arg(long, default_value = "auto", value_parser = FG_TYPES)]
    fg_type: String,
    /// Frames a second at most (30: the title's own rate; 1000: no cap).
    #[arg(long, default_value_t = 1000, value_parser = clap::value_parser!(u32).range(1..=1000))]
    fps: u32,
    /// Add or override a switch, as often as needed: `--set VICTORY_X=1`.
    #[arg(long = "set", value_name = "NAME=VALUE")]
    more: Vec<String>,
    /// Make every shader before the title starts (`victory preload`, as the
    /// F1 menu's "PRELOAD SHADERS" does): a while, maybe long.
    #[arg(long)]
    pub(crate) preload: bool,
}

/// What a preload is, said before it begins.
pub(crate) fn explain_preload() {
    println!();
    println!("Preloading shaders: every shader of the title is translated, then the pipelines the game");
    println!("made in earlier runs are built, and those it needs while loading are stored where it loads");
    println!("them from at the start, so it does not stop to make them while you play.");
    println!("This takes a while, and possibly a long time, depending on your hardware (CPU above all).");
    println!("What is done is kept: stopped (close this window), the next preload goes on from there.");
    println!("A later update of this build, or a new graphics driver, may need a new preload.");
    println!();
}

/// Runs `victory preload` over the title's folder with this start's settings
/// (the translations depend on them), then lets the start go on, whatever came of it.
pub(crate) fn preload(exe: &Path) {
    let folder = exe.parent().map(Path::to_path_buf).unwrap_or_default();
    let began = std::time::Instant::now();
    let done = std::env::current_exe().and_then(|program| {
        std::process::Command::new(program)
            .arg("preload")
            .arg(&folder)
            // Its own lines in this window; the start's log is the title's.
            .env_remove("VICTORY_LOG_FILE")
            .status()
    });
    let minutes = began.elapsed().as_secs_f64() / 60.0;
    match done {
        Ok(s) if s.success() => println!("Shaders preloaded in {minutes:.1} min. Starting the game."),
        Ok(s) => println!("The preload stopped ({s}) after {minutes:.1} min; what it did is kept. Starting the game."),
        Err(e) => println!("The preload did not start ({e}). Starting the game."),
    }
}

/// `%LOCALAPPDATA%\victory`, or the folder `VICTORY_HOME` names.
fn home() -> Result<PathBuf> {
    if let Some(home) = victory_core::config::home_override() {
        return Ok(home);
    }
    let base = std::env::var_os("LOCALAPPDATA").context("no %LOCALAPPDATA% to keep settings and logs in")?;
    Ok(PathBuf::from(base).join("victory"))
}

/// Where `victory get-dlss` puts NVIDIA's files.
fn nvidia_home() -> Result<PathBuf> {
    Ok(home()?.join("nvidia-sdk"))
}

fn has_streamline(dir: &Path) -> bool {
    dir.join("sl.interposer.dll").is_file()
}

/// The folder with NVIDIA's files: the one `VICTORY_STREAMLINE_DIR` names,
/// where `get-dlss` puts them, or beside this program (a repository's
/// `nvidia-sdk`, or the files themselves).
fn streamline_dir(here: &Path) -> Option<PathBuf> {
    let named = std::env::var_os("VICTORY_STREAMLINE_DIR").filter(|v| !v.is_empty()).map(PathBuf::from);
    let ours = nvidia_home().ok().map(|d| d.join("Streamline").join("bin").join("x64"));
    let beside = [here.join("nvidia-sdk").join("Streamline").join("bin").join("x64"), here.to_path_buf()];
    named.into_iter().chain(ours).chain(beside).find(|d| has_streamline(d))
}

/// Where `victory get-fsr` puts AMD's files.
fn amd_home() -> Result<PathBuf> {
    Ok(home()?.join("amd-fidelityfx"))
}

fn has_fsr(dir: &Path) -> bool {
    FSR_FILES.iter().all(|f| dir.join(f).is_file())
}

/// The folder with AMD's FSR 3 files: the one `VICTORY_FIDELITYFX_DIR` names,
/// where `get-fsr` puts them, or beside this program (a `fidelityfx` folder,
/// a repository's `amd-sdk`, or the files themselves).
fn fidelityfx_dir(here: &Path) -> Option<PathBuf> {
    let named = std::env::var_os("VICTORY_FIDELITYFX_DIR").filter(|v| !v.is_empty()).map(PathBuf::from);
    let ours = amd_home().ok();
    let beside = [here.join("fidelityfx"), here.join("amd-sdk").join("FidelityFX").join("bin"), here.to_path_buf()];
    named.into_iter().chain(ours).chain(beside).find(|d| has_fsr(d))
}

/// The lines `NAME=value` of the menu's file.
fn parse_menu(text: &str) -> Vec<(String, String)> {
    text.lines()
        .filter_map(|l| l.split_once('='))
        .map(|(k, v)| (k.trim().to_owned(), v.trim().to_owned()))
        .filter(|(k, _)| {
            k.starts_with("VICTORY_") && k.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
        })
        .collect()
}

/// Dedicated VRAM ceiling (MiB) at or below which `victory play` applies
/// 8 GiB VRAM headroom guards so 1440p / Series X / RT stay within budget.
const LOW_VRAM_THRESHOLD_MB: u64 = 9216;

/// The settings of a start and whether it is the Series S profile: the
/// options, what the menu saved over them (`menu`), `--set` over both.
/// `streamline`: the folder with NVIDIA's files, if there is one.
#[cfg_attr(not(test), allow(dead_code))]
fn settings(o: &Play, menu: &[(String, String)], streamline: Option<&Path>) -> (BTreeMap<String, String>, bool) {
    settings_with_vram(o, menu, streamline, None)
}

/// [`settings`] with optional dedicated VRAM (MiB) used to select 8 GiB headroom guards.
fn settings_with_vram(
    o: &Play,
    menu: &[(String, String)],
    streamline: Option<&Path>,
    vram_mb: Option<u64>,
) -> (BTreeMap<String, String>, bool) {
    let saved = |k: &str| menu.iter().rev().find(|(n, _)| n == k).map(|(_, v)| v.as_str());
    let series_s = saved("VICTORY_MENU_CONSOLE").map_or(o.series_s, |c| c == "series-s");
    let res = saved("VICTORY_MENU_RES").filter(|r| RESOLUTIONS.contains(r)).unwrap_or(&o.res);
    let mut dlss = saved("VICTORY_MENU_DLSS").filter(|d| DLSS_MODES.contains(d)).unwrap_or(&o.dlss);
    // Series S picture: the scene's size, which with DLSS on is its mode (the menu keeps the
    // two matched); not saved yet, it is the DLSS mode's.
    let s_res = saved("VICTORY_MENU_S_RES")
        .and_then(|r| S_SIZES.iter().find(|(h, _)| *h == r))
        .or_else(|| S_SIZES.iter().find(|(_, m)| *m == dlss))
        .map_or("720", |(h, _)| *h);
    if series_s
        && dlss != "off"
        && let Some((_, mode)) = S_SIZES.iter().find(|(h, _)| *h == s_res)
    {
        dlss = *mode;
    }
    // 0: off; 2 to 6: that many frames shown for each one rendered (1, from an older file: 2).
    let (mut framegen, mut times) = (o.framegen.is_some(), o.framegen.unwrap_or(2));
    if let Some(saved) = saved("VICTORY_MENU_FRAMEGEN") {
        let n = saved.parse::<u32>().ok().filter(|n| (1..=6).contains(n));
        framegen = n.is_some();
        if let Some(n) = n.filter(|n| *n >= 2) {
            times = n;
        }
    }
    let fg_type = saved("VICTORY_MENU_FG_TYPE").filter(|t| FG_TYPES.contains(t)).unwrap_or(&o.fg_type);
    let fps = saved("VICTORY_MENU_FPS")
        .and_then(|f| f.parse::<u32>().ok())
        .filter(|f| (1..=1000).contains(f))
        .unwrap_or(o.fps);

    let mut s: BTreeMap<String, String> = SETTINGS.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect();
    let mut set = |k: &str, v: &str| drop(s.insert(k.to_owned(), v.to_owned()));
    if !series_s {
        match res {
            "1440" => set("VICTORY_NATIVE_1440P", "1"),
            "1080to1440" => set("VICTORY_RENDER_1080P", "1"),
            _ => {}
        }
    }
    let ready = o.framegen_ready && !o.no_framegen_ready;
    let (mut dlss_on, mut framegen_x) = (false, None);
    if dlss != "off"
        && let Some(dir) = streamline
    {
        dlss_on = true;
        set("VICTORY_DLSS", "1");
        set("VICTORY_DLSS_MODE", dlss);
        set("VICTORY_STREAMLINE_DIR", &dir.to_string_lossy());
        if framegen {
            framegen_x = Some(times);
        } else if ready {
            framegen_x = Some(0); // ready, off
        }
        if let Some(x) = framegen_x {
            set("VICTORY_FRAMEGEN", "1");
            set("VICTORY_FRAMEGEN_X", &x.to_string());
            // Frame generation takes 1.5 to 2 GB of the card's memory, which the layer
            // otherwise fills with textures: on from the start it is left a fifth of the
            // budget; ready but off, a little less is held back.
            set("VICTORY_TEXTURE_ROOM_PERCENT", if framegen { "80" } else { "86" });
        }
    }
    // AMD FSR 3 frame generation, only with DLSS on (otherwise FidelityFX left with AMD's
    // files stops at boot), made ready as DLSS frame generation is: auto, the layer uses
    // it only where DLSS frame generation does not run; fsr, DLSS frame generation is not asked.
    // The layer checks the files and the card and says at the start what runs and why not.
    if dlss_on && fg_type != "dlss" && (framegen || ready) {
        set("VICTORY_FSR_FRAMEGEN", "1");
        if fg_type == "fsr" {
            s.remove("VICTORY_FRAMEGEN");
        }
        let mut set = |k: &str, v: &str| drop(s.insert(k.to_owned(), v.to_owned()));
        let x = *framegen_x.get_or_insert(if framegen { times } else { 0 });
        set("VICTORY_FRAMEGEN_X", &x.to_string());
        if !s.contains_key("VICTORY_TEXTURE_ROOM_PERCENT") {
            s.insert("VICTORY_TEXTURE_ROOM_PERCENT".to_owned(), if framegen { "80" } else { "86" }.to_owned());
        }
    }
    let low_vram = vram_mb.is_some_and(|mb| mb <= LOW_VRAM_THRESHOLD_MB);
    if low_vram && s.contains_key("VICTORY_TEXTURE_ROOM_PERCENT") {
        // On 8 GiB cards, 80% sits below the active FG + render-target working set
        // (~85.5%), starving new texture uploads; raise the ceiling and pair it with
        // earlier slot eviction.
        s.insert(
            "VICTORY_TEXTURE_ROOM_PERCENT".to_owned(),
            if framegen { "86" } else { "88" }.to_owned(),
        );
    }
    let room_pct: u32 = s
        .get("VICTORY_TEXTURE_ROOM_PERCENT")
        .and_then(|v| v.parse().ok())
        .unwrap_or(90);

    let mut set = |k: &str, v: &str| drop(s.insert(k.to_owned(), v.to_owned()));
    set("VICTORY_FRAME_INTERVAL_US", &(1_000_000.0 / f64::from(fps)).round().to_string());
    set("VICTORY_NO_WATCHDOG", "1");

    // Detect if software or hardware RT was requested via menu or `--set` so memory caps stay bounded.
    let effective_var = |name: &str| {
        o.more
            .iter()
            .rev()
            .filter_map(|m| m.split_once('='))
            .find(|(k, _)| k.trim() == name)
            .map(|(_, v)| v.trim())
            .or_else(|| {
                menu.iter()
                    .rev()
                    .find(|(k, _)| k == name)
                    .map(|(_, v)| v.as_str())
            })
    };
    let bvh_on = effective_var("VICTORY_BVH_BUILDER").is_some_and(|v| !v.is_empty() && v != "0");
    let hw_rt_on = effective_var("VICTORY_HW_RT").is_some_and(|v| v == "1");
    let rt_on = bvh_on || hw_rt_on;

    if low_vram {
        let is_4k = !series_s && res == "4k";
        if is_4k {
            // `host::planned_budget()` already reserves 640 MiB off DXGI's budget,
            // so 84% collapsed below 4K render-target+scene demand and deadlocked uploads.
            // Pair a reachable 90% (86% FG) room line with earlier eviction and smaller card caps.
            set("VICTORY_TEXTURE_ROOM_PERCENT", if framegen { "86" } else { "90" });
            set("VICTORY_CARD_BUFFERS_MIN_KB", "512");
        }
        set(
            "VICTORY_SLOT_EVICT_PERCENT",
            if is_4k {
                if framegen { "84" } else { "86" }
            } else if framegen {
                "84"
            } else {
                "86"
            },
        );
        set(
            "VICTORY_SLOT_EVICT_LOW_PERCENT",
            if is_4k {
                if framegen { "76" } else { "80" }
            } else if framegen {
                "78"
            } else {
                "80"
            },
        );
        if !series_s {
            // Burst catch-up on 8 GB Series X (1440p) overshoots the tighter budget
            // before DXGI updates headroom, triggering WDDM paging.
            set("VICTORY_TEXTURE_CATCHUP", "0");
            set("VICTORY_TEXTURE_STAGE_MS", "16");
        }
        set("VICTORY_CARD_BUFFERS_MB", if is_4k { "320" } else if rt_on { "512" } else { "1024" });
        set("VICTORY_CARD_WINDOWS_MB", if is_4k { "64" } else { "256" });
        set("VICTORY_CARD_ROOM_FOR_TARGETS_MB", if is_4k { "2048" } else { "512" });
        set("VICTORY_DSTORAGE_STAGING_MB", "64");
        if rt_on {
            set("VICTORY_RT_MEMORY_MB", "768");
            set("VICTORY_BVH_FAULTS_ALL", "8192");
        }
    } else {
        if room_pct <= 80 {
            set("VICTORY_SLOT_EVICT_PERCENT", "79");
            set("VICTORY_SLOT_EVICT_LOW_PERCENT", "75");
        }
        if rt_on && vram_mb.is_some_and(|mb| mb <= 13 * 1024) {
            // Mid-VRAM GPUs (~10-12 GiB): cap RT arena memory while letting
            // `shadow.rs`'s `resolve_card_limits()` manage buffer VRAM by tier.
            // High-VRAM GPUs (>= 14 GiB) leave both unset so `memory.rs` and
            // `shadow.rs` use their natural VRAM-scaled budgets.
            set("VICTORY_RT_MEMORY_MB", "1024");
            set("VICTORY_BVH_FAULTS_ALL", "8192");
        }
    }

    for (k, v) in menu.iter().filter(|(k, _)| !k.starts_with("VICTORY_MENU_")) {
        if v.is_empty() {
            s.remove(k);
        } else {
            s.insert(k.clone(), v.clone());
        }
    }
    for (k, v) in o.more.iter().filter_map(|m| m.split_once('=')) {
        s.insert(k.trim().to_owned(), v.trim().to_owned());
    }
    // For the menu: what it shows as the current choices.
    let mut set = |k: &str, v: &str| drop(s.insert(k.to_owned(), v.to_owned()));
    set("VICTORY_MENU_CONSOLE", if series_s { "series-s" } else { "series-x" });
    set("VICTORY_MENU_RES", res);
    set("VICTORY_MENU_S_RES", if dlss_on { s_res } else { "720" });
    set("VICTORY_MENU_DLSS", if dlss_on { dlss } else { "off" });
    set("VICTORY_MENU_FRAMEGEN", &framegen_x.unwrap_or(0).to_string());
    set("VICTORY_MENU_FG_TYPE", fg_type);
    set("VICTORY_MENU_FPS", &fps.to_string());
    (s, series_s)
}

/// `year-month-day-hour-minute-second` (UTC) of `seconds` since 1970.
fn stamp(seconds: u64) -> String {
    let (days, rest) = (seconds / 86_400, seconds % 86_400);
    // (Howard Hinnant's civil-from-days.)
    let z = days as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (day, month) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}{month:02}{day:02}-{:02}{:02}{:02}", rest / 3600, rest % 3600 / 60, rest % 60)
}

/// A new log file's name under `logs`, the ten newest of ours kept. The
/// process id is part of it: two starts in one second (a test beside a
/// player's own start, 2026-11-26) had the same name, and one of them was
/// left without a log.
fn log_order_key(name: &str) -> (&str, bool, &str) {
    for prefix in [LOG_PREFIX, "victory-nvidia-play-", "play-"] {
        if let Some(rest) = name.strip_prefix(prefix) {
            return (rest, prefix == LOG_PREFIX, name);
        }
    }
    (name, false, name)
}

/// The file a `play` run logs to, under `logs` (`minivi-play-<date>-<time>-<pid>.log`),
/// keeping the nine newest so repeated starts neither fill the disk nor leave a player
/// left without a log.
fn log_file(logs: &Path) -> Result<PathBuf> {
    std::fs::create_dir_all(logs).with_context(|| format!("creating {}", logs.display()))?;
    let mut old: Vec<PathBuf> = std::fs::read_dir(logs)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        // ("play-": earlier prefix; keep cleaning up old logs too.)
        .filter(|p| {
            p.file_name().is_some_and(|n| {
                let s = n.to_string_lossy();
                s.starts_with(LOG_PREFIX)
                    || s.starts_with("victory-nvidia-play-")
                    || s.starts_with("play-")
            })
        })
        .collect();
    old.sort_by(|a, b| {
        let an = a.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let bn = b.file_name().and_then(|n| n.to_str()).unwrap_or("");
        log_order_key(an).cmp(&log_order_key(bn))
    });
    for gone in old.iter().rev().skip(9) {
        let _ = std::fs::remove_file(gone);
    }
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    Ok(logs.join(format!("{LOG_PREFIX}{}-{}.log", stamp(now), std::process::id())))
}

/// The start of the built-in launcher's log names.
const LOG_PREFIX: &str = "minivi-play-";

/// Runs the fetcher: NVIDIA's files from NVIDIA's GitHub into `to`.
fn fetch(to: &Path) -> Result<()> {
    std::fs::create_dir_all(to).with_context(|| format!("creating {}", to.display()))?;
    let script = to.join("get-nvidia-sdks.ps1");
    std::fs::write(&script, FETCH).with_context(|| format!("writing {}", script.display()))?;
    let status = std::process::Command::new("powershell.exe")
        .args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"])
        .arg(&script)
        .arg("-To")
        .arg(to)
        .status()
        .context("starting Windows PowerShell")?;
    let _ = std::fs::remove_file(&script);
    anyhow::ensure!(
        status.success() && has_streamline(&to.join("Streamline").join("bin").join("x64")),
        "NVIDIA's files did not arrive (see above); the title runs without DLSS and frame generation"
    );
    Ok(())
}

/// `victory get-dlss`.
pub(crate) fn get_dlss() -> Result<()> {
    let to = nvidia_home()?;
    let _ = std::fs::remove_file(to.join("declined"));
    fetch(&to)
}

/// Whether this process has an attached console window (false in a `CREATE_NO_WINDOW`
/// windowless console session, where `stdin().is_terminal()` still reports true on `CONIN$`).
#[cfg(windows)]
fn has_console_window() -> bool {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetConsoleWindow() -> *mut std::ffi::c_void;
    }
    // SAFETY: plain Win32 query returning the console HWND (or null when headless).
    unsafe { !GetConsoleWindow().is_null() }
}

#[cfg(not(windows))]
fn has_console_window() -> bool {
    true
}

/// Pure gate for interactive stdin prompts: requires a terminal stdin, a visible
/// console window, and that `VICTORY_NO_CONSOLE=1` is not set.
fn is_interactive_console(
    stdin_is_terminal: bool,
    no_console: Option<&std::ffi::OsStr>,
    has_console_window: bool,
) -> bool {
    stdin_is_terminal && has_console_window && !no_console.is_some_and(|v| v == "1")
}

/// Whether a human can actually see and answer an interactive stdin prompt.
fn interactive_console() -> bool {
    is_interactive_console(
        std::io::stdin().is_terminal(),
        std::env::var_os("VICTORY_NO_CONSOLE").as_deref(),
        has_console_window(),
    )
}

/// Asks once, at a start without NVIDIA's files, whether to fetch them.
fn offer_dlss() {
    let Ok(to) = nvidia_home() else { return };
    let declined = to.join("declined");
    if declined.exists() || !interactive_console() {
        println!("No NVIDIA files: running without DLSS and frame generation (`MiniVI get-dlss` fetches them).");
        return;
    }
    println!("NVIDIA's DLSS and frame generation files are not on this PC yet. They are NVIDIA's own,");
    println!("under NVIDIA's licences, and come from github.com/NVIDIA-RTX/Streamline (about 70 MB, once).");
    print!("Download them now? [Y/n] ");
    let _ = std::io::stdout().flush();
    let mut answer = String::new();
    let _ = std::io::stdin().read_line(&mut answer);
    if answer.trim().to_ascii_lowercase().starts_with('n') {
        let _ = std::fs::create_dir_all(&to);
        let _ = std::fs::write(&declined, "asked once; `MiniVI get-dlss` fetches them\r\n");
        println!("Not downloaded. `MiniVI get-dlss` does it later; the title runs with its own upscaling.");
    } else if let Err(e) = fetch(&to) {
        println!("{e:#}");
    }
}

/// Runs the AMD fetcher: AMD's FSR 3 files from AMD's GitHub into `to`.
fn fetch_fsr(to: &Path) -> Result<()> {
    std::fs::create_dir_all(to).with_context(|| format!("creating {}", to.display()))?;
    let script = to.join("get-amd-fsr.ps1");
    std::fs::write(&script, FETCH_FSR).with_context(|| format!("writing {}", script.display()))?;
    let status = std::process::Command::new("powershell.exe")
        .args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"])
        .arg(&script)
        .arg("-To")
        .arg(to)
        .status()
        .context("starting Windows PowerShell")?;
    let _ = std::fs::remove_file(&script);
    anyhow::ensure!(
        status.success() && has_fsr(to),
        "AMD's files did not arrive (see above); the title runs without FSR 3 frame generation"
    );
    Ok(())
}

/// `victory get-fsr`.
pub(crate) fn get_fsr() -> Result<()> {
    let to = amd_home()?;
    let _ = std::fs::remove_file(to.join("declined"));
    fetch_fsr(&to)
}

/// Asks once, at a start that would use FSR 3 without AMD's files, whether to fetch them.
fn offer_fsr(card: &str) {
    let Ok(to) = amd_home() else { return };
    let declined = to.join("declined");
    if declined.exists() || !interactive_console() {
        println!("No AMD FSR 3 files: frame generation stays off on this card (`MiniVI get-fsr` fetches them).");
        return;
    }
    if card.is_empty() {
        println!("FSR 3 frame generation is chosen, and AMD's files for it are not on this PC yet.");
    } else {
        println!("This card ({card}) has no DLSS frame generation (it needs an RTX 40 or later), but AMD's");
        println!("FSR 3 frame generation runs on it (2x). AMD's files for it are not on this PC yet.");
    }
    println!("They are AMD's own, under AMD's licence, and come from github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK");
    println!("(about 30 MB, once).");
    print!("Download them now? [Y/n] ");
    let _ = std::io::stdout().flush();
    let mut answer = String::new();
    let _ = std::io::stdin().read_line(&mut answer);
    if answer.trim().to_ascii_lowercase().starts_with('n') {
        let _ = std::fs::create_dir_all(&to);
        let _ = std::fs::write(&declined, "asked once; `MiniVI get-fsr` fetches them\r\n");
        println!("Not downloaded. `MiniVI get-fsr` does it later; the title runs without frame generation.");
    } else if let Err(e) = fetch_fsr(&to) {
        println!("{e:#}");
    }
}

/// `scripts\get-mfg-unlocker.ps1`, run by Windows PowerShell.
const FETCH_MFG: &str = include_str!("../../../scripts/get-mfg-unlocker.ps1");

/// The mod's DLL, under its own name: loaded by this program (main.rs, [`load_mfg`]), not by
/// Windows in place of one of its own, so nothing is renamed or put beside the game.
const MFG_DLL: &str = "MFGUnlocker.dll";

/// Where `victory get-mfg` puts MFG Unlocker.
fn mfg_home() -> Result<PathBuf> {
    Ok(home()?.join("mfg-unlocker"))
}

/// A GeForce RTX of the 20 or 30 series ("NVIDIA GeForce RTX 3080", "... RTX 2060 SUPER"): DLSS
/// runs, DLSS Frame Generation only with MFG Unlocker.
fn older_rtx(name: &str) -> bool {
    let name = name.to_ascii_uppercase();
    let Some(at) = name.find("RTX") else { return false };
    let model: String = name[at + 3..].trim_start().chars().take_while(char::is_ascii_digit).collect();
    model.len() == 4 && (model.starts_with("20") || model.starts_with("30"))
}

/// Runs the fetcher: MFG Unlocker from its author's GitHub release into `to`.
fn fetch_mfg(to: &Path) -> Result<()> {
    std::fs::create_dir_all(to).with_context(|| format!("creating {}", to.display()))?;
    let script = to.join("get-mfg-unlocker.ps1");
    std::fs::write(&script, FETCH_MFG).with_context(|| format!("writing {}", script.display()))?;
    let status = std::process::Command::new("powershell.exe")
        .args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"])
        .arg(&script)
        .arg("-To")
        .arg(to)
        .status()
        .context("starting Windows PowerShell")?;
    let _ = std::fs::remove_file(&script);
    anyhow::ensure!(
        status.success() && to.join(MFG_DLL).is_file(),
        "MFG Unlocker did not arrive (see above); the game runs without it"
    );
    Ok(())
}

/// `victory get-mfg`: fetches it (F1's MFG UNLOCKER turns it on).
pub(crate) fn get_mfg() -> Result<()> {
    let to = mfg_home()?;
    let _ = std::fs::remove_file(to.join("declined"));
    fetch_mfg(&to)?;
    println!("Turn it on in the game: F1, MFG UNLOCKER, ON (or `MiniVI play --set VICTORY_MFG_UNLOCKER=1`).");
    Ok(())
}

/// Asks once, on an RTX 20 or 30 card, whether to turn MFG Unlocker on. No is the default: it is
/// someone else's mod, NVIDIA does not support what it does, and it was not tested here.
/// `true`: turned on (saved in `menu_file`, as the F1 menu would).
fn offer_mfg(card: &str, menu_file: &Path) -> bool {
    let Ok(to) = mfg_home() else { return false };
    let declined = to.join("declined");
    if declined.exists() || !interactive_console() {
        return false;
    }
    println!("This card ({card}) runs DLSS, but NVIDIA's DLSS frame generation only on RTX 40 and later.");
    println!("MFG Unlocker, someone else's mod (github.com/dashdogy/MFG-Unlocker, MIT licence, about 5 MB),");
    println!("unlocks it on RTX 20 and 30 cards. NVIDIA does not support that, and it was not tested with");
    println!("this game. On, it is downloaded now and at every start loaded by MiniVI.exe; F1, MFG UNLOCKER");
    println!("turns it off again. Off, the game uses AMD's FSR 3 frame generation (2x) on this card.");
    print!("Turn MFG Unlocker on? [y/N] ");
    let _ = std::io::stdout().flush();
    let mut answer = String::new();
    let _ = std::io::stdin().read_line(&mut answer);
    let _ = std::fs::create_dir_all(&to);
    if !answer.trim().to_ascii_lowercase().starts_with('y') {
        let _ = std::fs::write(&declined, "asked once; F1, MFG UNLOCKER turns it on\r\n");
        println!("Left off. F1, MFG UNLOCKER turns it on later.");
        return false;
    }
    let mut text = std::fs::read_to_string(menu_file).unwrap_or_default();
    if !text.is_empty() && !text.ends_with('\n') {
        text.push_str("\r\n");
    }
    text.push_str("VICTORY_MFG_UNLOCKER=1\r\n");
    if let Err(e) = std::fs::write(menu_file, text) {
        println!("Could not save the choice ({e}); on for this start only.");
    }
    true
}

/// With MFG Unlocker on: the DLL, fetched first where it is missing (no question: turning it on
/// was the choice). `None`: not there (the reason said).
fn mfg_dll() -> Option<PathBuf> {
    let to = mfg_home().ok()?;
    let dll = to.join(MFG_DLL);
    if !dll.is_file() {
        println!("MFG UNLOCKER is on and not on this PC yet: downloading it.");
        if let Err(e) = fetch_mfg(&to) {
            println!("{e:#}");
            return None;
        }
    }
    Some(dll)
}

/// Loads MFG Unlocker (`VICTORY_MFG_UNLOCKER_DLL`, set by [`prepare`] with the option on) into
/// this process, before the layer makes its device or loads Streamline: it wraps NVIDIA's frame
/// generation from there, as it would loaded by Windows in place of `winmm.dll`. It writes its
/// own logs and settings (`RTXMFG-...`) beside the program; Backspace opens its menu.
pub(crate) fn load_mfg() {
    let Some(dll) = std::env::var_os("VICTORY_MFG_UNLOCKER_DLL").filter(|v| !v.is_empty()).map(PathBuf::from) else {
        return;
    };
    match victory_hle::streamline::load_mod("MFG Unlocker (F1, MFG UNLOCKER)", &dll) {
        Ok(()) => println!("MFG Unlocker loaded ({}). Backspace opens its menu.", dll.display()),
        Err(code) => println!("MFG Unlocker did not load (Windows error {code}): running without it."),
    }
}

/// `D3D12` beside this program: where Windows looks for Microsoft's newer
/// Direct3D 12 runtime (main.rs's `D3D12SDKPath`).
fn d3d12_dir() -> Result<PathBuf> {
    let program = std::env::current_exe().context("this program's own path")?;
    Ok(program.parent().map(Path::to_path_buf).unwrap_or_default().join("D3D12"))
}

/// The highest shader model the default GPU runs, asked by a process of our
/// own (`victory shader-model`: a process keeps the first Direct3D 12 runtime
/// it loads, and this one is yet to choose). `None`: no answer.
fn shader_model() -> Option<(u32, u32)> {
    let program = std::env::current_exe().ok()?;
    let out = std::process::Command::new(program)
        .arg("shader-model")
        .env_remove("VICTORY_LOG_FILE")
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let (major, minor) = text.lines().rev().find_map(|l| l.trim().split_once('.'))?;
    Some((major.parse().ok()?, minor.parse().ok()?))
}

/// Runs the fetcher: Microsoft's D3D12Core.dll from nuget.org into `to`.
fn fetch_d3d12(to: &Path) -> Result<()> {
    std::fs::create_dir_all(to).with_context(|| format!("creating {} (beside MiniVI.exe)", to.display()))?;
    let script = std::env::temp_dir().join(format!("victory-get-d3d12-{}.ps1", std::process::id()));
    std::fs::write(&script, FETCH_D3D12).with_context(|| format!("writing {}", script.display()))?;
    let status = std::process::Command::new("powershell.exe")
        .args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"])
        .arg(&script)
        .arg("-To")
        .arg(to)
        .status()
        .context("starting Windows PowerShell")?;
    let _ = std::fs::remove_file(&script);
    anyhow::ensure!(
        status.success() && to.join("D3D12Core.dll").is_file(),
        "Microsoft's Direct3D 12 runtime did not arrive (see above)"
    );
    Ok(())
}

/// `victory get-d3d12`.
pub(crate) fn get_d3d12() -> Result<()> {
    fetch_d3d12(&d3d12_dir()?)
}

/// Makes sure the GPU runs the translated shaders' model (6.6) before the
/// title starts: where Windows' own Direct3D 12 does not (Windows 10),
/// Microsoft's newer runtime is fetched beside this program, after asking.
/// Below 6.6 every pipeline is refused and the title closes within seconds,
/// so a start that still cannot run it stops here, saying why.
///
/// On Windows 10 the runtime is fetched even where its own reports 6.6 or
/// more (an up-to-date driver says 6.8): Windows 10's own Direct3D 12
/// refuses the root signatures the translated shaders need (descriptor
/// heaps indexed directly), and the title closed a second after its first
/// frame (2026-11-27, Windows 10 21H2 LTSC with an RTX 4060, issue #290;
/// #123 and discussion #186 found the same refusal).
fn check_shader_model() -> Result<()> {
    let needed = victory_hle::streamline::SHADER_MODEL_NEEDED;
    let Some(found) = shader_model() else { return Ok(()) };
    let to = d3d12_dir()?;
    let had = to.join("D3D12Core.dll").is_file();
    let windows_10 = !had && crate::windows_build().is_some_and(|build| build < 22000);
    if found >= needed && !windows_10 {
        return Ok(());
    }
    if !had {
        if found < needed {
            println!("This PC's Direct3D 12 runs shader model {}.{}, and the game's translated shaders need 6.6.", found.0, found.1);
            println!("Windows 10's own Direct3D 12 stops at 6.5; Microsoft's newer runtime (the D3D12 Agility SDK)");
            println!("runs 6.6.");
        } else {
            println!("This is Windows 10: its own Direct3D 12 refuses root signatures the game's translated shaders");
            println!("need, and the game would close at the start. Microsoft's newer runtime (the D3D12 Agility SDK)");
            println!("takes them.");
        }
        println!("It is Microsoft's own, under Microsoft's licence, from nuget.org (about 22 MB, once),");
        println!("and goes into {}.", to.display());
        let yes = if interactive_console() {
            print!("Download it now? [Y/n] ");
            let _ = std::io::stdout().flush();
            let mut answer = String::new();
            let _ = std::io::stdin().read_line(&mut answer);
            !answer.trim().to_ascii_lowercase().starts_with('n')
        } else {
            true
        };
        if yes {
            match fetch_d3d12(&to) {
                Ok(()) => {
                    // This process is yet to load Direct3D 12: it asks for the file now there.
                    crate::match_d3d12_core();
                    let res = shader_model();
                    match res {
                        Some(now) if now >= needed => {
                            println!("Shader model {}.{} with Microsoft's runtime. Starting the game.", now.0, now.1);
                            return Ok(());
                        }
                        now => {
                            let now = now.unwrap_or(found);
                            println!("With Microsoft's runtime the GPU still runs shader model {}.{}.", now.0, now.1);
                        }
                    }
                }
                Err(e) => println!("{e:#}"),
            }
        }
    }
    if found >= needed {
        println!("Starting with Windows 10's own Direct3D 12: the game may close at the start.");
        println!("`MiniVI get-d3d12` fetches Microsoft's newer runtime later.");
        return Ok(());
    }
    let now = shader_model().unwrap_or(found);
    anyhow::bail!(
        "this PC's Direct3D 12 runs shader model {}.{}, and the game needs 6.6: every shader would be \
         refused and the game would close at once. {}",
        now.0,
        now.1,
        if to.join("D3D12Core.dll").is_file() {
            "Microsoft's newer runtime is in place (D3D12 beside MiniVI.exe), so it is the graphics \
             driver: update it, or use Windows 11"
        } else {
            "`MiniVI get-d3d12` fetches Microsoft's newer runtime into D3D12 beside MiniVI.exe; \
             or use Windows 11"
        }
    )
}

/// DLLs beside this program under the names of Windows' own that it loads (a
/// mod's proxy: MFG Unlocker as `winmm.dll` unlocks DLSS Frame Generation on
/// RTX 20 and 30 cards), for the log: a report then says what else ran.
fn mod_dlls(here: &Path) -> Vec<String> {
    const NAMES: [&str; 7] = ["winmm.dll", "version.dll", "dxgi.dll", "d3d12.dll", "xinput1_4.dll", "dinput8.dll", "winhttp.dll"];
    NAMES.iter().filter(|n| here.join(n).is_file()).map(|n| (*n).to_owned()).collect()
}

/// How long the first start of a new victory.exe plays before it restarts.
const WARMUP_SECONDS: u32 = 30;

/// The file that says this victory.exe (its bytes) had its warm-up start:
/// `%LOCALAPPDATA%\victory\warmed\<hash>`. `None`: the exe could not be read.
fn warmup_mark(home: &Path, program: &Path) -> Option<PathBuf> {
    let bytes = std::fs::read(program).ok()?;
    let hash = blake3::hash(&bytes).to_hex();
    Some(home.join("warmed").join(&hash.as_str()[..16]))
}

/// What a start needs once its settings are in the environment.
pub(crate) struct Ready {
    pub(crate) exe: PathBuf,
    pub(crate) series_s: bool,
}

/// Finds the title, puts the settings into the environment and names the
/// log file (`VICTORY_LOG_FILE`). Called first thing, before any thread of
/// ours is started and before logging is set up.
pub(crate) fn prepare(o: &Play) -> Result<Ready> {
    let program = std::env::current_exe().context("this program's own path")?;
    let here = program.parent().map(Path::to_path_buf).unwrap_or_default();
    let exe = match &o.exe {
        Some(exe) if exe.is_dir() => crate::run::discover_title_exe(exe, Some(&program))
            .with_context(|| {
                format!(
                    "no GDK title executable found in {}: pass the title executable path explicitly (`MiniVI play <path-to-title.exe>`)",
                    exe.display()
                )
            })?,
        Some(exe) => exe.clone(),
        None => {
            let mut dirs = vec![here.clone()];
            if let Some(dir) = std::env::var_os("VICTORY_GAME_DIR").filter(|v| !v.is_empty()) {
                dirs.push(PathBuf::from(dir));
            }
            if let Ok(cwd) = std::env::current_dir()
                && cwd != here
            {
                dirs.push(cwd);
            }
            dirs.into_iter()
                .find_map(|dir| crate::run::discover_title_exe(&dir, Some(&program)))
                .with_context(|| {
                    format!(
                        "no GDK title executable found beside this program ({}): place MiniVI in a folder with MicrosoftGame.config, set VICTORY_GAME_DIR, or pass the title executable explicitly (`MiniVI play <path-to-title.exe>`)",
                        here.display()
                    )
                })?
        }
    };
    anyhow::ensure!(exe.is_file(), "no {}", exe.display());
    let exe = std::fs::canonicalize(&exe).unwrap_or(exe);
    // (Windows' own long form `\\?\C:\...` back to the plain one.)
    let exe = PathBuf::from(exe.to_string_lossy().trim_start_matches(r"\\?\").to_owned());

    check_shader_model()?;

    let home = home()?;
    std::fs::create_dir_all(&home).with_context(|| format!("creating {}", home.display()))?;
    let menu_file = home.join("victory-settings.txt");
    let menu = parse_menu(&std::fs::read_to_string(&menu_file).unwrap_or_default());
    let wants_dlss = menu
        .iter()
        .rev()
        .find(|(k, _)| k == "VICTORY_MENU_DLSS")
        .map_or(o.dlss.as_str(), |(_, v)| v.as_str())
        != "off";
    if wants_dlss && streamline_dir(&here).is_none() {
        offer_dlss();
    }
    let streamline = streamline_dir(&here);
    let vram_mb = victory_hle::streamline::adapter_vram_mb();
    let (mut s, series_s) = settings_with_vram(o, &menu, streamline.as_deref(), vram_mb);
    // Mouse and keyboard (F1, MOUSE AND KEYBOARD): write default `bindings.ini` beside the
    // settings on first use; a `VICTORY_MNK_BINDINGS` already set (--set) names another file.
    if s.get("VICTORY_MNK").is_some_and(|v| v == "1") && !s.contains_key("VICTORY_MNK_BINDINGS") {
        let file = home.join("bindings.ini");
        if !file.is_file() {
            let _ = std::fs::write(&file, MNK_BINDINGS);
        }
        if file.is_file() {
            println!("mouse/keyboard on: keys and sensitivity in {}", file.display());
            s.insert("VICTORY_MNK_BINDINGS".to_owned(), file.to_string_lossy().into_owned());
        }
    }
    // FSR 3 made ready: AMD's files, asked for only where they would be used (FSR 3 chosen,
    // or a card without DLSS Frame Generation).
    if s.contains_key("VICTORY_FSR_FRAMEGEN") {
        if fidelityfx_dir(&here).is_none() {
            let chosen = s.get("VICTORY_MENU_FG_TYPE").is_some_and(|t| t == "fsr");
            let card = victory_hle::streamline::adapter_name().unwrap_or_default();
            if chosen || !victory_hle::streamline::dlss_framegen_card(&card) {
                offer_fsr(if chosen { "" } else { &card });
            }
        }
        if let Some(dir) = fidelityfx_dir(&here) {
            s.insert("VICTORY_FIDELITYFX_DIR".to_owned(), dir.to_string_lossy().into_owned());
        }
    }
    // MFG Unlocker (F1, MFG UNLOCKER): DLSS frame generation on RTX 20 and 30 cards. Asked once
    // on such a card with DLSS on, where the choice was never made and no mod DLL is beside us.
    let mods = mod_dlls(&here);
    if s.contains_key("VICTORY_DLSS")
        && !menu.iter().any(|(k, _)| k == "VICTORY_MFG_UNLOCKER")
        && !s.contains_key("VICTORY_MFG_UNLOCKER")
        && mods.is_empty()
        && let Some(card) = victory_hle::streamline::adapter_name().filter(|c| older_rtx(c))
        && offer_mfg(&card, &menu_file)
    {
        s.insert("VICTORY_MFG_UNLOCKER".to_owned(), "1".to_owned());
    }
    if s.get("VICTORY_MFG_UNLOCKER").is_some_and(|v| v == "1")
        && let Some(dll) = mfg_dll()
    {
        s.insert("VICTORY_MFG_UNLOCKER_DLL".to_owned(), dll.to_string_lossy().into_owned());
    }
    // The first start of this victory.exe (no mark for its bytes yet): the game plays a little
    // and starts again by itself (crates\victory-gpu\src\host\menu.rs, `warmup`), since a new
    // exe's first run stays at about 14 fps. `--set VICTORY_WARMUP_RESTART=0`: not done.
    // Only with DLSS Frame Generation ready or on: its swap chain (Streamline's) is what held
    // a first run at 14 fps (#515, #574); without it a first run plays at full speed.
    if !s.contains_key("VICTORY_WARMUP_RESTART")
        && s.get("VICTORY_FRAMEGEN").is_some_and(|v| v == "1")
        && let Some(mark) = warmup_mark(&home, &program)
        && !mark.exists()
    {
        println!("First start of this version of MiniVI.exe: the game restarts by itself {WARMUP_SECONDS} seconds after it");
        println!("loads into the game (press A at the title screen), once (a new version's first run otherwise stays at about 14 fps).");
        s.insert("VICTORY_WARMUP_RESTART".to_owned(), WARMUP_SECONDS.to_string());
        s.insert("VICTORY_WARMUP_MARK".to_owned(), mark.to_string_lossy().into_owned());
    }
    // Where the menu saves, and how it restarts the title preserving launcher flags and `--set`.
    s.insert("VICTORY_MENU_FILE".to_owned(), menu_file.to_string_lossy().into_owned());
    s.insert("VICTORY_MENU_PLAY".to_owned(), program.to_string_lossy().into_owned());
    s.insert("VICTORY_MENU_ARGS".to_owned(), restart_args(&exe, o));
    let log = log_file(&home.join("logs"))?;
    let console = if series_s { "series-s" } else { "series-x" };
    let line: Vec<String> = s.iter().map(|(k, v)| format!("{k}={v}")).collect();
    let mods_line = if mods.is_empty() {
        String::new()
    } else {
        println!("Beside this program, loaded in its place by Windows: {} (a mod, e.g. MFG Unlocker).", mods.join(", "));
        format!("# beside MiniVI.exe (mods, loaded instead of Windows' own): {}\n", mods.join(" "))
    };
    let version = victory_hle::BUILD_VERSION;
    std::fs::write(&log, format!("# version={version} console={console} build=release switches: {}\n{mods_line}", line.join(" ")))
        .with_context(|| format!("writing {}", log.display()))?;
    println!("MiniVI {version} | Log: {}", log.display());
    s.insert("VICTORY_LOG_FILE".to_owned(), log.to_string_lossy().into_owned());

    let leftover: Vec<String> = std::env::vars_os()
        .filter_map(|(k, _)| k.into_string().ok())
        .filter(|k| k.starts_with("VICTORY_") && !KEPT.contains(&k.as_str()))
        .collect();
    // SAFETY: the first thing this process does: no other thread of ours runs yet.
    unsafe {
        for k in leftover {
            std::env::remove_var(k);
        }
        for (k, v) in &s {
            std::env::set_var(k, v);
        }
    }
    Ok(Ready { exe, series_s })
}

/// Builds the PowerShell-quoted `VICTORY_MENU_ARGS` command tail so F1 menu restarts and
/// warm-up restarts preserve console profile, resolution, DLSS, framegen, FPS, and `--set` overrides.
fn restart_args(exe: &Path, o: &Play) -> String {
    let ps_quote = |s: &str| format!("'{}'", s.replace('\'', "''"));
    let mut parts = vec!["play".to_owned(), ps_quote(&exe.to_string_lossy())];
    if o.series_s {
        parts.push("--series-s".to_owned());
    }
    if o.res != "1440" {
        parts.push("--res".to_owned());
        parts.push(o.res.clone());
    }
    if o.dlss != "quality" {
        parts.push("--dlss".to_owned());
        parts.push(o.dlss.clone());
    }
    if let Some(n) = o.framegen {
        parts.push("--framegen".to_owned());
        parts.push(n.to_string());
    }
    if o.framegen_ready && !o.no_framegen_ready {
        parts.push("--framegen-ready".to_owned());
    }
    if o.fg_type != "auto" {
        parts.push("--fg-type".to_owned());
        parts.push(o.fg_type.clone());
    }
    if o.fps != 1000 {
        parts.push("--fps".to_owned());
        parts.push(o.fps.to_string());
    }
    for entry in &o.more {
        parts.push("--set".to_owned());
        parts.push(ps_quote(entry));
    }
    parts.join(" ")
}

/// After a start that went wrong in a window of its own (a double click):
/// the text stays until a key is pressed.
pub(crate) fn hold_window() {
    if interactive_console() {
        print!("Press Enter to close this window.");
        let _ = std::io::stdout().flush();
        let _ = std::io::stdin().read_line(&mut String::new());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options() -> Play {
        Play {
            exe: None,
            series_s: false,
            res: "1440".to_owned(),
            dlss: "quality".to_owned(),
            framegen: None,
            framegen_ready: false,
            no_framegen_ready: false,
            fg_type: "auto".to_owned(),
            fps: 1000,
            more: Vec::new(),
            preload: false,
        }
    }

    #[test]
    fn a_plain_start_is_the_launchers() {
        let dir = Path::new(r"C:\nvidia");
        let (s, series_s) = settings(&options(), &[], Some(dir));
        assert!(!series_s);
        for (k, v) in SETTINGS {
            assert_eq!(s.get(*k).map(String::as_str), Some(*v), "{k}");
        }
        let get = |k: &str| s.get(k).map(String::as_str);
        assert_eq!(get("VICTORY_NATIVE_1440P"), Some("1"));
        assert_eq!((get("VICTORY_DLSS"), get("VICTORY_DLSS_MODE")), (Some("1"), Some("quality")));
        assert_eq!(get("VICTORY_STREAMLINE_DIR"), Some(r"C:\nvidia"));
        // frame generation stays off and uninitialized unless asked for
        assert_eq!(
            (get("VICTORY_FRAMEGEN"), get("VICTORY_FSR_FRAMEGEN"), get("VICTORY_FRAMEGEN_X")),
            (None, None, None)
        );
        assert_eq!(get("VICTORY_TEXTURE_ROOM_PERCENT"), None);
        assert_eq!(get("VICTORY_FRAME_INTERVAL_US"), Some("1000"));
        assert_eq!(get("VICTORY_CARD_AWAKE"), None);
        assert_eq!(get("VICTORY_AMBIENT_SPECULAR"), None);
        assert_eq!(get("VICTORY_TEXTURE_CATCHUP"), Some("1"));
        assert_eq!(get("VICTORY_TEXTURE_STAGE_MS"), Some("24"));
        assert!(KEPT.contains(&"VICTORY_HOME"));
        assert!(KEPT.contains(&"VICTORY_ADAPTER"));
        assert_eq!((get("VICTORY_MENU_DLSS"), get("VICTORY_MENU_FRAMEGEN")), (Some("quality"), Some("0")));
        assert_eq!((get("VICTORY_MENU_CONSOLE"), get("VICTORY_MENU_FPS")), (Some("series-x"), Some("1000")));
    }

    #[test]
    fn without_nvidias_files_there_is_no_dlss() {
        let (s, _) = settings(&options(), &[], None);
        let get = |k: &str| s.get(k).map(String::as_str);
        assert!(!s.contains_key("VICTORY_DLSS") && !s.contains_key("VICTORY_FRAMEGEN"));
        assert_eq!(get("VICTORY_MENU_DLSS"), Some("off"));
        assert_eq!(
            (get("VICTORY_FSR_FRAMEGEN"), get("VICTORY_FRAMEGEN_X"), get("VICTORY_TEXTURE_ROOM_PERCENT")),
            (None, None, None)
        );
        assert_eq!(get("VICTORY_MENU_FG_TYPE"), Some("auto"));
    }

    #[test]
    fn framegen_ready_prepares_frame_generation_off() {
        let mut o = options();
        o.framegen_ready = true;
        let (s, _) = settings(&o, &[], Some(Path::new("x")));
        let get = |k: &str| s.get(k).map(String::as_str);
        assert_eq!(
            (get("VICTORY_FRAMEGEN"), get("VICTORY_FSR_FRAMEGEN"), get("VICTORY_FRAMEGEN_X")),
            (Some("1"), Some("1"), Some("0"))
        );
        assert_eq!(get("VICTORY_TEXTURE_ROOM_PERCENT"), Some("86"));

        o.no_framegen_ready = true;
        let (s, _) = settings(&o, &[], Some(Path::new("x")));
        let get = |k: &str| s.get(k).map(String::as_str);
        assert_eq!(
            (get("VICTORY_FRAMEGEN"), get("VICTORY_FSR_FRAMEGEN"), get("VICTORY_FRAMEGEN_X"), get("VICTORY_TEXTURE_ROOM_PERCENT")),
            (None, None, None, None)
        );
    }

    #[test]
    fn fsr_chosen_leaves_dlss_frame_generation_unasked() {
        let mut o = options();
        o.framegen = Some(3);
        let menu = parse_menu("VICTORY_MENU_FG_TYPE=fsr\r\n");
        let (s, _) = settings(&o, &menu, Some(Path::new("x")));
        let get = |k: &str| s.get(k).map(String::as_str);
        assert_eq!((get("VICTORY_DLSS"), get("VICTORY_FRAMEGEN")), (Some("1"), None));
        assert_eq!((get("VICTORY_FSR_FRAMEGEN"), get("VICTORY_FRAMEGEN_X")), (Some("1"), Some("3")));
        assert_eq!((get("VICTORY_MENU_FG_TYPE"), get("VICTORY_MENU_FRAMEGEN")), (Some("fsr"), Some("3")));
        // dlss: no FSR 3
        o.fg_type = "dlss".to_owned();
        let (s, _) = settings(&o, &[], Some(Path::new("x")));
        assert_eq!((s.get("VICTORY_FRAMEGEN").map(String::as_str), s.get("VICTORY_FSR_FRAMEGEN")), (Some("1"), None));
    }

    #[test]
    fn what_the_menu_saved_goes_over_the_options() {
        let menu = parse_menu(
            "# Saved by the F1 menu\r\nVICTORY_MENU_FRAMEGEN=6\r\nVICTORY_MENU_CONSOLE=series-s\r\n\
             VICTORY_MENU_DLSS=performance\r\nVICTORY_MENU_FPS=60\r\nVICTORY_BVH_BUILDER=\r\n\
             VICTORY_AMBIENT=0.5\r\nVICTORY_EARLY_DEPTH=\r\nnot a setting=1\r\n",
        );
        let (s, series_s) = settings(&options(), &menu, Some(Path::new("x")));
        let get = |k: &str| s.get(k).map(String::as_str);
        assert!(series_s);
        // the Series S profile has no picture size of its own
        assert_eq!(get("VICTORY_NATIVE_1440P"), None);
        assert_eq!((get("VICTORY_DLSS_MODE"), get("VICTORY_FRAMEGEN_X")), (Some("performance"), Some("6")));
        assert_eq!(get("VICTORY_TEXTURE_ROOM_PERCENT"), Some("80"));
        assert_eq!(get("VICTORY_FRAME_INTERVAL_US"), Some("16667"));
        // a switch with a value is set, an empty one unset; the menu's own choices are not switches
        assert_eq!((get("VICTORY_AMBIENT"), get("VICTORY_EARLY_DEPTH")), (Some("0.5"), None));
        assert_eq!(get("VICTORY_BVH_BUILDER"), None);
        assert_eq!(get("VICTORY_MENU_FRAMEGEN"), Some("6"));
    }

    #[test]
    fn the_series_s_picture_sets_the_scene() {
        let get = |s: &BTreeMap<String, String>, k: &str| s.get(k).cloned();
        let s_menu = |more: &str| parse_menu(&format!("VICTORY_MENU_CONSOLE=series-s\r\n{more}"));
        // not saved yet: the DLSS mode's size, and the mode as it was
        let (s, _) = settings(&options(), &s_menu("VICTORY_MENU_DLSS=balanced\r\n"), Some(Path::new("x")));
        assert_eq!(get(&s, "VICTORY_MENU_S_RES").as_deref(), Some("626"));
        assert_eq!(get(&s, "VICTORY_DLSS_MODE").as_deref(), Some("balanced"));
        // 540 with DLSS: its performance mode, whatever the DLSS line held
        let (s, _) = settings(
            &options(),
            &s_menu("VICTORY_MENU_DLSS=quality\r\nVICTORY_MENU_S_RES=540\r\n"),
            Some(Path::new("x")),
        );
        assert_eq!(get(&s, "VICTORY_DLSS_MODE").as_deref(), Some("performance"));
        assert_eq!(get(&s, "VICTORY_MENU_DLSS").as_deref(), Some("performance"));
        assert_eq!(get(&s, "VICTORY_FSR_PATH"), None);
        // DLAA is 1080
        let (s, _) = settings(&options(), &s_menu("VICTORY_MENU_DLSS=dlaa\r\n"), Some(Path::new("x")));
        assert_eq!(
            (get(&s, "VICTORY_DLSS_MODE").as_deref(), get(&s, "VICTORY_MENU_S_RES").as_deref()),
            (Some("dlaa"), Some("1080"))
        );
        // without DLSS (off, or no NVIDIA files): the game's 720, never the title's FidelityFX path
        for (more, dir) in [
            ("VICTORY_MENU_DLSS=off\r\nVICTORY_MENU_S_RES=540\r\n", Some(Path::new("x"))),
            ("VICTORY_MENU_S_RES=540\r\n", None),
        ] {
            let (s, _) = settings(&options(), &s_menu(more), dir);
            assert_eq!(
                (get(&s, "VICTORY_DLSS"), get(&s, "VICTORY_FSR_PATH"), get(&s, "VICTORY_DLSS_MODE")),
                (None, None, None)
            );
            assert_eq!(get(&s, "VICTORY_MENU_S_RES").as_deref(), Some("720"));
        }
        // 720 without DLSS: the game as it is
        let (s, _) = settings(&options(), &s_menu("VICTORY_MENU_DLSS=off\r\nVICTORY_MENU_S_RES=720\r\n"), None);
        assert_eq!((get(&s, "VICTORY_FSR_PATH"), get(&s, "VICTORY_DLSS_MODE")), (None, None));
        // Series X: the Series S size changes nothing
        let (s, series_s) = settings(&options(), &parse_menu("VICTORY_MENU_S_RES=540\r\n"), Some(Path::new("x")));
        assert!(!series_s);
        assert_eq!(
            (get(&s, "VICTORY_DLSS_MODE").as_deref(), get(&s, "VICTORY_FSR_PATH")),
            (Some("quality"), None)
        );
    }

    #[test]
    fn options_and_set_are_applied() {
        let mut o = options();
        (o.res, o.dlss, o.framegen, o.fps) = ("1080to1440".to_owned(), "off".to_owned(), Some(4), 30);
        o.more = vec!["VICTORY_AMBIENT=0".to_owned(), "VICTORY_NEW = 2".to_owned()];
        let (s, _) = settings(&o, &[], Some(Path::new("x")));
        let get = |k: &str| s.get(k).map(String::as_str);
        assert_eq!((get("VICTORY_RENDER_1080P"), get("VICTORY_NATIVE_1440P")), (Some("1"), None));
        // no DLSS, so no frame generation either
        assert_eq!((get("VICTORY_DLSS"), get("VICTORY_FRAMEGEN")), (None, None));
        assert_eq!(get("VICTORY_FRAME_INTERVAL_US"), Some("33333"));
        assert_eq!((get("VICTORY_AMBIENT"), get("VICTORY_NEW")), (Some("0"), Some("2")));
    }

    /// AMD's files are offered only to cards without DLSS Frame Generation (or FSR 3 chosen).
    #[test]
    fn cards_with_dlss_frame_generation() {
        use victory_hle::streamline::dlss_framegen_card as fg;
        assert!(fg("NVIDIA GeForce RTX 5070") && fg("NVIDIA GeForce RTX 4070 SUPER") && fg("NVIDIA GeForce RTX 5090 Laptop GPU"));
        assert!(!fg("NVIDIA GeForce RTX 3080 Ti") && !fg("NVIDIA GeForce RTX 2060") && !fg("NVIDIA GeForce GTX 1080"));
        assert!(!fg("AMD Radeon RX 7900 XTX") && !fg("Intel(R) Arc(TM) A770 Graphics") && !fg(""));
    }

    /// MFG Unlocker is offered only to RTX 20 and 30 cards.
    #[test]
    fn cards_offered_mfg_unlocker() {
        assert!(older_rtx("NVIDIA GeForce RTX 3080 Ti") && older_rtx("NVIDIA GeForce RTX 2060 SUPER") && older_rtx("NVIDIA GeForce RTX 3050 Laptop GPU"));
        assert!(!older_rtx("NVIDIA GeForce RTX 5070") && !older_rtx("NVIDIA GeForce RTX 4090") && !older_rtx("NVIDIA GeForce GTX 1080"));
        assert!(!older_rtx("NVIDIA RTX A2000") && !older_rtx("AMD Radeon RX 7900 XTX") && !older_rtx(""));
    }

    #[test]
    fn stamps_are_dates() {
        assert_eq!(stamp(0), "19700101-000000");
        assert_eq!(stamp(1_795_753_200), "20261127-042000");
        assert_eq!(stamp(951_782_400), "20000229-000000");
    }

    #[test]
    fn memory_stack_defaults_on_and_overridable() {
        let (s, _) = settings(&options(), &[], Some(Path::new("x")));
        for k in ["VICTORY_SLOT_EVICT", "VICTORY_ALLOCATOR_TRIM", "VICTORY_BUDGET_PACK"] {
            assert_eq!(s.get(k).map(String::as_str), Some("1"), "{k}");
        }
        let mut o = options();
        o.more = vec![
            "VICTORY_SLOT_EVICT=0".to_owned(),
            "VICTORY_ALLOCATOR_TRIM=0".to_owned(),
            "VICTORY_BUDGET_PACK=0".to_owned(),
        ];
        let (overridden, _) = settings(&o, &[], Some(Path::new("x")));
        for k in ["VICTORY_SLOT_EVICT", "VICTORY_ALLOCATOR_TRIM", "VICTORY_BUDGET_PACK"] {
            assert_eq!(overridden.get(k).map(String::as_str), Some("0"), "{k}");
        }
    }

    #[test]
    fn low_vram_series_x_sets_headroom_and_eviction_guards() {
        let (s, series_s) = settings_with_vram(&options(), &[], Some(Path::new("x")), Some(7949));
        assert!(!series_s);
        let get = |k: &str| s.get(k).map(String::as_str);
        assert_eq!(get("VICTORY_NO_WATCHDOG"), Some("1"));
        assert_eq!(get("VICTORY_LEVELS_ON_DEMAND"), Some("0"));
        assert_eq!(get("VICTORY_TEXTURE_MIP_DROP"), None);
        assert_eq!(get("VICTORY_CARD_BUFFERS_MB"), Some("1024"));
        assert_eq!(get("VICTORY_CARD_WINDOWS_MB"), Some("256"));
        assert_eq!(get("VICTORY_CARD_ROOM_FOR_TARGETS_MB"), Some("512"));
        assert_eq!(get("VICTORY_DSTORAGE_STAGING_MB"), Some("64"));
        assert_eq!(get("VICTORY_READBACK_POOL"), Some("1"));
        assert_eq!(get("VICTORY_READBACK_POOL_MB"), Some("64"));
        assert_eq!(get("VICTORY_NAN_SCRUB"), Some("1"));
        assert_eq!(get("VICTORY_SLOT_EVICT_PERCENT"), Some("86"));
        assert_eq!(get("VICTORY_SLOT_EVICT_LOW_PERCENT"), Some("80"));
        assert_eq!(get("VICTORY_TEXTURE_CATCHUP"), Some("0"));
        assert_eq!(get("VICTORY_TEXTURE_STAGE_MS"), Some("16"));
        assert_eq!(get("VICTORY_RT_MEMORY_MB"), None);

        let mut fg = options();
        fg.framegen = Some(2);
        let (fg_s, _) = settings_with_vram(&fg, &[], Some(Path::new("x")), Some(7949));
        assert_eq!(fg_s.get("VICTORY_TEXTURE_ROOM_PERCENT").map(String::as_str), Some("86"));
        assert_eq!(fg_s.get("VICTORY_SLOT_EVICT_PERCENT").map(String::as_str), Some("84"));
        assert_eq!(fg_s.get("VICTORY_SLOT_EVICT_LOW_PERCENT").map(String::as_str), Some("78"));
    }

    #[test]
    fn low_vram_series_s_keeps_native_mips_and_bounds_rt_caps() {
        let mut o = options();
        o.series_s = true;
        let (s, series_s) = settings_with_vram(&o, &[], Some(Path::new("x")), Some(7949));
        assert!(series_s);
        assert_eq!(s.get("VICTORY_TEXTURE_MIP_DROP"), None);
        assert_eq!(s.get("VICTORY_CARD_BUFFERS_MB").map(String::as_str), Some("1024"));
        assert_eq!(s.get("VICTORY_TEXTURE_CATCHUP").map(String::as_str), Some("1"));
        assert_eq!(s.get("VICTORY_TEXTURE_STAGE_MS").map(String::as_str), Some("24"));
        assert_eq!(s.get("VICTORY_RT_MEMORY_MB"), None);

        let rt_menu = parse_menu("VICTORY_BVH_BUILDER=1\r\n");
        let (rt, _) = settings_with_vram(&o, &rt_menu, Some(Path::new("x")), Some(7949));
        assert_eq!(rt.get("VICTORY_TEXTURE_MIP_DROP"), None);
        assert_eq!(rt.get("VICTORY_CARD_BUFFERS_MB").map(String::as_str), Some("512"));
        assert_eq!(rt.get("VICTORY_RT_MEMORY_MB").map(String::as_str), Some("768"));
        assert_eq!(rt.get("VICTORY_BVH_FAULTS_ALL").map(String::as_str), Some("8192"));
    }

    #[test]
    fn hw_rt_without_bvh_builder_applies_rt_vram_caps_and_honors_overrides() {
        let mut o = options();
        o.more.push("VICTORY_HW_RT=1".to_owned());

        // 8 GiB card: tighter card buffers and 768 MiB RT memory cap.
        let (low, _) = settings_with_vram(&o, &[], Some(Path::new("x")), Some(8018));
        assert_eq!(low.get("VICTORY_HW_RT").map(String::as_str), Some("1"));
        assert_eq!(low.get("VICTORY_CARD_BUFFERS_MB").map(String::as_str), Some("512"));
        assert_eq!(low.get("VICTORY_RT_MEMORY_MB").map(String::as_str), Some("768"));
        assert_eq!(low.get("VICTORY_BVH_FAULTS_ALL").map(String::as_str), Some("8192"));

        // 12 GiB card: keep 1024 MiB RT memory cap without overriding card buffer VRAM tier.
        let (mid, _) = settings_with_vram(&o, &[], Some(Path::new("x")), Some(12288));
        assert_eq!(mid.get("VICTORY_CARD_BUFFERS_MB"), None);
        assert_eq!(mid.get("VICTORY_RT_MEMORY_MB").map(String::as_str), Some("1024"));
        assert_eq!(mid.get("VICTORY_BVH_FAULTS_ALL").map(String::as_str), Some("8192"));

        // 16 GiB+ card: leave card buffer and RT memory caps unset so adapter-scaled defaults apply.
        let (high, _) = settings_with_vram(&o, &[], Some(Path::new("x")), Some(16384));
        assert_eq!(high.get("VICTORY_CARD_BUFFERS_MB"), None);
        assert_eq!(high.get("VICTORY_RT_MEMORY_MB"), None);
        assert_eq!(high.get("VICTORY_BVH_FAULTS_ALL"), None);

        // Explicit --set overrides still win on both low- and high-VRAM cards.
        let mut custom = o.clone();
        custom.more.push("VICTORY_RT_MEMORY_MB=512".to_owned());
        custom.more.push("VICTORY_HW_RT_BLAS_BUDGET_MB=0".to_owned());
        let (overridden, _) = settings_with_vram(&custom, &[], Some(Path::new("x")), Some(8018));
        assert_eq!(overridden.get("VICTORY_RT_MEMORY_MB").map(String::as_str), Some("512"));
        assert_eq!(overridden.get("VICTORY_HW_RT_BLAS_BUDGET_MB").map(String::as_str), Some("0"));

        let mut high_custom = o.clone();
        high_custom.more.push("VICTORY_CARD_BUFFERS_MB=1024".to_owned());
        high_custom.more.push("VICTORY_RT_MEMORY_MB=2048".to_owned());
        let (high_overridden, _) = settings_with_vram(&high_custom, &[], Some(Path::new("x")), Some(16384));
        assert_eq!(high_overridden.get("VICTORY_CARD_BUFFERS_MB").map(String::as_str), Some("1024"));
        assert_eq!(high_overridden.get("VICTORY_RT_MEMORY_MB").map(String::as_str), Some("2048"));

        // Explicit VICTORY_HW_RT=0 via --set cancels a menu-saved VICTORY_HW_RT=1.
        let mut off = options();
        off.more.push("VICTORY_HW_RT=0".to_owned());
        let menu_hwrt = parse_menu("VICTORY_HW_RT=1\r\n");
        let (disabled, _) = settings_with_vram(&off, &menu_hwrt, Some(Path::new("x")), Some(8018));
        assert_eq!(disabled.get("VICTORY_RT_MEMORY_MB"), None);
        assert_eq!(disabled.get("VICTORY_CARD_BUFFERS_MB").map(String::as_str), Some("1024"));
    }

    #[test]
    fn high_vram_keeps_stock_defaults() {
        let (s, _) = settings_with_vram(&options(), &[], Some(Path::new("x")), Some(16384));
        let get = |k: &str| s.get(k).map(String::as_str);
        assert_eq!(get("VICTORY_LEVELS_ON_DEMAND"), Some("0"));
        assert_eq!(get("VICTORY_READBACK_POOL"), Some("1"));
        assert_eq!(get("VICTORY_READBACK_POOL_MB"), Some("64"));
        assert_eq!(get("VICTORY_NAN_SCRUB"), Some("1"));
        assert_eq!(get("VICTORY_TEXTURE_CATCHUP"), Some("1"));
        assert_eq!(get("VICTORY_TEXTURE_STAGE_MS"), Some("24"));
        assert_eq!(get("VICTORY_TEXTURE_MIP_DROP"), None);
        assert_eq!(get("VICTORY_CARD_BUFFERS_MB"), None);
        assert_eq!(get("VICTORY_DYNAMIC_CHUNK"), Some("256"));
    }

    #[test]
    fn low_vram_4k_reserves_target_headroom_while_high_vram_4k_stays_unthrottled() {
        let mut o = options();
        o.res = "4k".to_owned();
        let (low_s, _) = settings_with_vram(&o, &[], Some(Path::new("x")), Some(7949));
        let get_low = |k: &str| low_s.get(k).map(String::as_str);
        assert_eq!(get_low("VICTORY_CARD_BUFFERS_MB"), Some("320"));
        assert_eq!(get_low("VICTORY_CARD_WINDOWS_MB"), Some("64"));
        assert_eq!(get_low("VICTORY_CARD_BUFFERS_MIN_KB"), Some("512"));
        assert_eq!(get_low("VICTORY_CARD_ROOM_FOR_TARGETS_MB"), Some("2048"));
        assert_eq!(get_low("VICTORY_TEXTURE_ROOM_PERCENT"), Some("90"));
        assert_eq!(get_low("VICTORY_SLOT_EVICT_PERCENT"), Some("86"));
        assert_eq!(get_low("VICTORY_SLOT_EVICT_LOW_PERCENT"), Some("80"));

        let mut low_fg = o.clone();
        low_fg.framegen = Some(2);
        let (low_fg_s, _) = settings_with_vram(&low_fg, &[], Some(Path::new("x")), Some(7949));
        let get_fg = |k: &str| low_fg_s.get(k).map(String::as_str);
        assert_eq!(get_fg("VICTORY_TEXTURE_ROOM_PERCENT"), Some("86"));
        assert_eq!(get_fg("VICTORY_SLOT_EVICT_PERCENT"), Some("84"));
        assert_eq!(get_fg("VICTORY_SLOT_EVICT_LOW_PERCENT"), Some("76"));

        let (high_s, _) = settings_with_vram(&o, &[], Some(Path::new("x")), Some(16384));
        let get_high = |k: &str| high_s.get(k).map(String::as_str);
        assert_eq!(get_high("VICTORY_CARD_BUFFERS_MB"), None);
        assert_eq!(get_high("VICTORY_CARD_BUFFERS_MIN_KB"), Some("64"));
        assert_eq!(get_high("VICTORY_CARD_ROOM_FOR_TARGETS_MB"), None);
        assert_eq!(get_high("VICTORY_TEXTURE_ROOM_PERCENT"), None);
        assert_eq!(get_high("VICTORY_SLOT_EVICT_PERCENT"), None);
        assert_eq!(get_high("VICTORY_SLOT_EVICT_LOW_PERCENT"), None);
    }

    #[test]
    fn user_set_overrides_low_vram_defaults() {
        let mut o = options();
        o.more = vec![
            "VICTORY_CARD_BUFFERS_MB=2048".to_owned(),
            "VICTORY_TEXTURE_MIP_DROP=0".to_owned(),
            "VICTORY_NO_WATCHDOG=0".to_owned(),
        ];
        let (s, _) = settings_with_vram(&o, &[], Some(Path::new("x")), Some(7949));
        assert_eq!(s.get("VICTORY_CARD_BUFFERS_MB").map(String::as_str), Some("2048"));
        assert_eq!(s.get("VICTORY_TEXTURE_MIP_DROP").map(String::as_str), Some("0"));
        assert_eq!(s.get("VICTORY_NO_WATCHDOG").map(String::as_str), Some("0"));
    }

    #[test]
    fn restart_args_defaults_and_preserves_cli_flags() {
        let exe = Path::new(r"C:\Game's Dir\game.exe");
        assert_eq!(
            restart_args(exe, &options()),
            "play 'C:\\Game''s Dir\\game.exe'"
        );

        let mut o = options();
        o.series_s = true;
        o.res = "1080to1440".to_owned();
        o.dlss = "balanced".to_owned();
        o.framegen = Some(2);
        o.framegen_ready = true;
        o.fg_type = "dlss".to_owned();
        o.fps = 60;
        o.more = vec![
            "VICTORY_AMBIENT_AIR=1".to_owned(),
            r"VICTORY_HOME=C:\dir with space".to_owned(),
        ];
        assert_eq!(
            restart_args(exe, &o),
            "play 'C:\\Game''s Dir\\game.exe' --series-s --res 1080to1440 --dlss balanced --framegen 2 --framegen-ready --fg-type dlss --fps 60 --set 'VICTORY_AMBIENT_AIR=1' --set 'VICTORY_HOME=C:\\dir with space'"
        );
    }

    #[test]
    fn log_file_prunes_oldest_across_mixed_prefixes() {
        let dir = std::env::temp_dir().join(format!("victory-log-rotate-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        for i in 0..9 {
            let p = dir.join(format!("victory-nvidia-play-20261128-00000{i}-1.log"));
            std::fs::write(p, b"old").unwrap();
        }
        for i in 0..3 {
            let p = dir.join(format!("minivi-play-20261201-00000{i}-1.log"));
            std::fs::write(p, b"new").unwrap();
        }

        let created = log_file(&dir).unwrap();
        assert!(created.file_name().unwrap().to_string_lossy().starts_with(LOG_PREFIX));

        for i in 0..3 {
            assert!(!dir.join(format!("victory-nvidia-play-20261128-00000{i}-1.log")).exists());
            assert!(dir.join(format!("minivi-play-20261201-00000{i}-1.log")).exists());
        }
        for i in 3..9 {
            assert!(dir.join(format!("victory-nvidia-play-20261128-00000{i}-1.log")).exists());
        }

        for i in 0..2 {
            let p = dir.join(format!("play-20261127-00000{i}-1.log"));
            std::fs::write(p, b"legacy").unwrap();
        }
        let _ = log_file(&dir).unwrap();
        for i in 0..2 {
            assert!(!dir.join(format!("play-20261127-00000{i}-1.log")).exists());
        }
        for i in 0..3 {
            assert!(dir.join(format!("minivi-play-20261201-00000{i}-1.log")).exists());
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn kept_preserves_input_script_env_vars() {
        assert!(KEPT.contains(&"VICTORY_INPUT_RECORD"));
        assert!(KEPT.contains(&"VICTORY_INPUT_PLAY"));
    }

    #[test]
    fn settings_enable_stream_bound_subcell_windows() {
        let (s, _) = settings(&options(), &[], Some(Path::new("x")));
        assert_eq!(s.get("VICTORY_WINDOW_KB").map(String::as_str), Some("256"));
        assert_eq!(s.get("VICTORY_WINDOW_TAILS").map(String::as_str), Some("1"));
        assert_eq!(s.get("VICTORY_STREAM_BOUND").map(String::as_str), Some("1"));
    }

    #[test]
    fn kept_preserves_silent_restart_env_vars() {
        assert!(KEPT.contains(&"VICTORY_NO_CONSOLE"));
        assert!(KEPT.contains(&"VICTORY_RESTART_EXIT_CODE"));
    }

    #[test]
    fn interactive_console_blocks_prompts_when_headless_or_non_tty() {
        use std::ffi::OsStr;
        assert!(is_interactive_console(true, None, true));
        assert!(is_interactive_console(true, Some(OsStr::new("0")), true));
        assert!(is_interactive_console(true, Some(OsStr::new("")), true));
        // GUI launcher set VICTORY_NO_CONSOLE=1
        assert!(!is_interactive_console(true, Some(OsStr::new("1")), true));
        // CREATE_NO_WINDOW creates a windowless console where stdin.is_terminal() is true on CONIN$
        assert!(!is_interactive_console(true, None, false));
        // Piped or NUL stdin
        assert!(!is_interactive_console(false, None, true));
        assert!(!is_interactive_console(false, Some(OsStr::new("1")), false));
    }
}
