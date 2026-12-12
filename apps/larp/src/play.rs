//! Compatibility layer for `MiniXS.exe play` (`MiniXS-Launcher` and `GTAVI-Bench`).
//!
//! Translates MiniVI v1 / MiniXS flags (`--series-s`, `--res`, `--dlss`, `--framegen`,
//! `--framegen-ready`, `--fg-type`, `--fps`, `--preload`, `--stream-budget`,
//! repeatable `--set KEY=VAL`) and `VICTORY_*` environment variables into native
//! `LARP_*` settings when explicit `LARP_*` overrides are unset, opens a
//! `minixs-play-YYYYMMDD-HHMMSS.log` session log, and stamps `MiniXS v2.1.x (<sha>)`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use clap::Args;

use crate::Console;

/// Arguments accepted by `MiniXS.exe play`.
#[derive(Args, Debug, Clone)]
pub struct PlayArgs {
    /// Path to the title executable (`LARP_GAME_DIR` / `VICTORY_HOME` searched if omitted).
    pub exe: Option<PathBuf>,
    /// Run using the Series S hardware profile (`1920x1080` base output).
    #[arg(long)]
    pub series_s: bool,
    /// Output resolution preset (`native`, `4k`, `1440p`, `1440`, `1080to1440`, `1080p`, `900p`, `720p`, or `WxH`).
    /// `native` (or `desktop`) is the primary display's own size when the title has an output of it.
    /// A named preset takes the primary display's width when that display is an ultrawide of the
    /// preset's height (`1440p` on `5120x1440` plans `5120x1440`); a `WxH` is taken as written.
    #[arg(long, value_name = "PRESET")]
    pub res: Option<String>,
    /// Upscaler preset (`dlaa`, `quality`, `balanced`, `performance`, `ultra-quality`, `ultra-performance`, `off`).
    #[arg(long, value_name = "MODE")]
    pub dlss: Option<String>,
    /// Frame generation multiplier (`2`, `3`, `4`, `2x`, `3x`, `4x`, `off`).
    #[arg(long, value_name = "N")]
    pub framegen: Option<String>,
    /// Prepare frame generation hooks without forcing a multiplier on startup.
    #[arg(long, conflicts_with = "no_framegen_ready")]
    pub framegen_ready: bool,
    /// Disable automatic frame generation hook preparation override.
    #[arg(long, hide = true)]
    pub no_framegen_ready: bool,
    /// Frame generation backend (`dlss`, `fsr`, `xess`, `mvfg`, `ditto`, `auto`).
    #[arg(long, value_name = "BACKEND")]
    pub fg_type: Option<String>,
    /// Frame-rate cap (`30`, `40`, `60`, etc.).
    #[arg(long, value_name = "FPS")]
    pub fps: Option<u32>,
    /// Warm shader pipelines (`LARP_PRELOAD=1`) and exit cleanly.
    #[arg(long)]
    pub preload: bool,
    /// Streamed memory pool budget in MiB (or `title`/`off`/`0` to keep the title's own).
    #[arg(long, value_name = "MB|title|off", value_parser = crate::parse_cli_stream_budget_mb)]
    pub stream_budget: Option<u64>,
    /// GPU memory budget limit in MiB.
    #[arg(long, value_name = "MB")]
    pub card_budget: Option<u64>,
    /// Repeatable `KEY=VAL` environment overrides (`VICTORY_*` or `LARP_*`).
    #[arg(long = "set", value_name = "KEY=VAL")]
    pub sets: Vec<String>,
    /// Arguments passed through to the title executable after `--`.
    #[arg(last = true)]
    pub title_args: Vec<String>,
}

/// Parses a `<W>x<H>` resolution string (case-insensitive) into output pixel count.
pub(crate) fn parse_resolution_pixels(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    let sep = trimmed.find(['x', 'X'])?;
    let w = trimmed[..sep].trim().parse::<u64>().ok()?;
    let h = trimmed[sep + 1..].trim().parse::<u64>().ok()?;
    (w > 0 && h > 0).then(|| w.saturating_mul(h))
}

/// Reads output pixel count from `LARP_NATIVE_OUTPUT`, `LARP_NATIVE_SIZE`, or
/// `LARP_RESOLUTION` in the current process environment.
pub(crate) fn env_resolution_pixels() -> Option<u64> {
    ["LARP_NATIVE_OUTPUT", "LARP_NATIVE_SIZE", "LARP_RESOLUTION"]
        .into_iter()
        .find_map(|key| {
            std::env::var(key)
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
        })
        .and_then(|res| parse_resolution_pixels(&res))
}

/// Estimates the automatic stream-budget cap (in MiB) from dedicated adapter VRAM
/// (`85%` estimated process availability), hardware ray tracing state (`LARP_HW_RT != 0`),
/// and resolved output pixel count (`None` treated as `1920x1080`) using the continuous
/// DXGI physics formula (`larp_hle::pager::compute_auto_stream_budget_bytes`).
///
/// At runtime, `larp_hle::pager` refines this startup estimate authoritatively from
/// the real live DXGI `process_budget` and leaves the title's own budget uncapped
/// whenever the computed pool meets or exceeds it.
pub fn auto_stream_budget_for_vram_rt_res(
    dedicated_vram_bytes: u64,
    hw_rt_enabled: bool,
    pixels: Option<u64>,
) -> Option<u64> {
    if dedicated_vram_bytes == 0 {
        return None;
    }
    let estimated_available = dedicated_vram_bytes.saturating_mul(85) / 100;
    let pool_bytes = larp_hle::pager::compute_auto_stream_budget_bytes(
        estimated_available,
        hw_rt_enabled,
        pixels.unwrap_or(0),
    );
    Some(pool_bytes >> 20)
}

/// Selects the automatic stream-budget cap (in MiB) from dedicated adapter VRAM and
/// resolved output pixel count, assuming hardware RT is enabled.
#[allow(dead_code)]
pub fn auto_stream_budget_for_vram_res(
    dedicated_vram_bytes: u64,
    pixels: Option<u64>,
) -> Option<u64> {
    auto_stream_budget_for_vram_rt_res(dedicated_vram_bytes, true, pixels)
}

/// Selects the automatic stream-budget cap (in MiB) from dedicated adapter VRAM
/// and whether hardware ray tracing (`LARP_HW_RT != 0`) is enabled.
#[allow(dead_code)]
pub fn auto_stream_budget_for_vram_rt(
    dedicated_vram_bytes: u64,
    hw_rt_enabled: bool,
) -> Option<u64> {
    auto_stream_budget_for_vram_rt_res(dedicated_vram_bytes, hw_rt_enabled, None)
}

/// Selects the automatic stream-budget cap (in MiB) assuming hardware RT is enabled.
#[allow(dead_code)]
pub fn auto_stream_budget_for_vram(dedicated_vram_bytes: u64) -> Option<u64> {
    auto_stream_budget_for_vram_rt_res(dedicated_vram_bytes, true, None)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExplicitStreamBudget {
    Mb(u64),
    Uncapped,
}

fn parse_explicit_stream_budget(raw: &str, source_name: &str) -> Result<ExplicitStreamBudget> {
    let trimmed = raw.trim();
    if matches!(
        trimmed.to_ascii_lowercase().as_str(),
        "0" | "off" | "none" | "unlimited" | "uncapped" | "title"
    ) {
        return Ok(ExplicitStreamBudget::Uncapped);
    }
    let mb = trimmed
        .parse::<u64>()
        .with_context(|| format!("invalid {source_name} '{raw}': expected integer MiB or 'off'/'title'"))?;
    Ok(ExplicitStreamBudget::Mb(mb))
}

/// Picks the best adapter for startup VRAM estimation when DXGI's
/// `HIGH_PERFORMANCE` preference is unavailable: the non-software adapter
/// with the largest dedicated VRAM (so hybrid iGPU + dGPU laptops do not
/// pick adapter 0's small iGPU), falling back to the first adapter if none
/// qualify.
#[cfg(any(windows, test))]
fn pick_preferred_adapter_vram(adapters: &[(String, u64, bool)]) -> Option<(String, u64)> {
    let mut best_hw: Option<(&str, u64)> = None;
    for (name, vram, is_sw) in adapters {
        if !*is_sw && *vram > 0 && best_hw.is_none_or(|(_, best)| *vram > best) {
            best_hw = Some((name.as_str(), *vram));
        }
    }
    if let Some((name, vram)) = best_hw {
        return Some((name.to_owned(), vram));
    }
    adapters.first().map(|(name, vram, _)| (name.clone(), *vram))
}

#[cfg(windows)]
pub(crate) fn query_adapter_dedicated_vram(adapter_spec: Option<&str>) -> Option<(String, u64)> {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
        IDXGIAdapter1, IDXGIFactory1, IDXGIFactory6,
    };
    use windows::core::Interface;

    // SAFETY: standard DXGI factory/adapter enumeration with valid COM smart pointers.
    unsafe {
        let factory: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
        let desc_name = |d: &windows::Win32::Graphics::Dxgi::DXGI_ADAPTER_DESC1| {
            let end = d
                .Description
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(d.Description.len());
            String::from_utf16_lossy(&d.Description[..end])
        };

        if let Some(spec) = adapter_spec.map(str::trim).filter(|s| !s.is_empty()) {
            if let Ok(index) = spec.parse::<u32>()
                && let Ok(adapter) = factory.EnumAdapters1(index)
                && let Ok(desc) = adapter.GetDesc1()
            {
                return Some((desc_name(&desc), desc.DedicatedVideoMemory as u64));
            }
            let needle = spec.to_ascii_lowercase();
            let mut idx = 0u32;
            while let Ok(adapter) = factory.EnumAdapters1(idx) {
                if let Ok(desc) = adapter.GetDesc1() {
                    let name = desc_name(&desc);
                    if name.to_ascii_lowercase().contains(&needle) {
                        return Some((name, desc.DedicatedVideoMemory as u64));
                    }
                }
                idx += 1;
            }
        }

        // Match `larp_gpu::adapter`: ask DXGI for the high-performance GPU
        // first so hybrid/Optimus laptops don't estimate against adapter 0's iGPU.
        if let Ok(factory6) = factory.cast::<IDXGIFactory6>() {
            let mut idx = 0u32;
            while let Ok(adapter) = factory6.EnumAdapterByGpuPreference::<IDXGIAdapter1>(
                idx,
                DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
            ) {
                if let Ok(desc) = adapter.GetDesc1() {
                    let vram = desc.DedicatedVideoMemory as u64;
                    let is_sw = (desc.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32)) != 0;
                    if !is_sw && vram > 0 {
                        return Some((desc_name(&desc), vram));
                    }
                }
                idx += 1;
            }
        }

        let mut adapters = Vec::new();
        let mut idx = 0u32;
        while let Ok(adapter) = factory.EnumAdapters1(idx) {
            if let Ok(desc) = adapter.GetDesc1() {
                let name = desc_name(&desc);
                let vram = desc.DedicatedVideoMemory as u64;
                let is_sw = (desc.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32)) != 0;
                adapters.push((name, vram, is_sw));
            }
            idx += 1;
        }
        pick_preferred_adapter_vram(&adapters)
    }
}

#[cfg(not(windows))]
pub(crate) fn query_adapter_dedicated_vram(_adapter_spec: Option<&str>) -> Option<(String, u64)> {
    None
}

/// Current mode of the primary display in physical pixels, whatever the process's DPI awareness.
#[cfg(windows)]
pub(crate) fn query_primary_display_size() -> Option<(u32, u32)> {
    use windows::Win32::Graphics::Gdi::{DEVMODEW, ENUM_CURRENT_SETTINGS, EnumDisplaySettingsW};
    use windows::core::PCWSTR;

    let mut dm = DEVMODEW {
        dmSize: size_of::<DEVMODEW>() as u16,
        ..Default::default()
    };
    // SAFETY: a null device name asks for the primary display, and `dm.dmSize` is initialized.
    let ok =
        unsafe { EnumDisplaySettingsW(PCWSTR::null(), ENUM_CURRENT_SETTINGS, &mut dm) }.as_bool();
    (ok && dm.dmPelsWidth > 0 && dm.dmPelsHeight > 0).then_some((dm.dmPelsWidth, dm.dmPelsHeight))
}

#[cfg(not(windows))]
pub(crate) fn query_primary_display_size() -> Option<(u32, u32)> {
    None
}

/// Resolved startup plan computed before initializing logging and launching.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlayPlan {
    pub console: Option<Console>,
    pub stream_budget: Option<u64>,
    pub auto_stream_budget: bool,
    pub card_budget: Option<u64>,
    pub vram_preset_note: Option<String>,
    /// Says that a named `--res` preset was widened to the ultrawide display.
    pub display_res_note: Option<String>,
    pub updates: BTreeMap<String, String>,
    pub keys_file: Option<PathBuf>,
    pub live_file: Option<PathBuf>,
}

/// Path updated by `LARP_LIVE_FILE` callbacks when configured.
static LIVE_FILE_PATH: OnceLock<PathBuf> = OnceLock::new();

/// Active play session summary written into `LARP_LIVE_FILE` heartbeats.
static LIVE_HEADER: OnceLock<String> = OnceLock::new();

/// Returns `"MiniXS v<version> (<short-sha>)"` compiled into this binary.
pub fn build_stamp() -> String {
    format!(
        "MiniXS v{} ({})",
        env!("MINIXS_VERSION"),
        env!("MINIXS_GIT_SHA")
    )
}

/// Applies `VICTORY_*` -> `LARP_*` translations for non-`play` invocations too.
pub fn apply_victory_env_process() {
    let snapshot: BTreeMap<String, String> = std::env::vars().collect();
    let translated = translate_victory_vars(&snapshot);
    for (k, v) in translated {
        if snapshot.get(&k).map(String::as_str) != Some(v.as_str()) {
            // SAFETY: invoked at process startup before spawning worker threads.
            unsafe { std::env::set_var(&k, &v) };
        }
    }
    apply_runtime_sdk_discovery();
}

/// Populates `LARP_DLSS_PATH`, `LARP_STREAMLINE_DIR`, and `LARP_FSR_PATH` from
/// launcher-managed `%LOCALAPPDATA%\victory` or adjacent `<exe_dir>` SDK folders
/// when the explicit `LARP_*` variables are unset.
fn apply_runtime_sdk_discovery() {
    let env_map: BTreeMap<String, String> = std::env::vars().collect();
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let vhome = victory_home_dir(&env_map);
    let is_unset = |k: &str| std::env::var_os(k).is_none_or(|v| v.is_empty());

    if is_unset("LARP_DLSS_PATH") || is_unset("LARP_STREAMLINE_DIR") {
        let mut dlss_candidates = Vec::new();
        if let Some(sl) = std::env::var_os("LARP_STREAMLINE_DIR").filter(|v| !v.is_empty()) {
            dlss_candidates.push(PathBuf::from(sl));
        }
        if let Some(ref dir) = exe_dir {
            dlss_candidates.push(dir.join("dlss"));
            dlss_candidates.push(dir.join("streamline"));
            dlss_candidates.push(dir.join("nvidia-sdk").join("Streamline").join("bin").join("x64"));
        }
        if let Some(dlss) = std::env::var_os("LARP_DLSS_PATH").filter(|v| !v.is_empty()) {
            dlss_candidates.push(PathBuf::from(dlss));
        }
        if let Some(ref home) = vhome {
            dlss_candidates.push(home.join("nvidia-sdk").join("Streamline").join("bin").join("x64"));
        }
        if is_unset("LARP_DLSS_PATH") {
            if let Some(found) = dlss_candidates.iter().find(|d| {
                d.join("nvngx_dlss.dll").is_file()
                    || d.join("nvngx_dlssg.dll").is_file()
                    || d.join("sl.interposer.dll").is_file()
            }) {
                // SAFETY: invoked synchronously before worker threads read the environment.
                unsafe { std::env::set_var("LARP_DLSS_PATH", found) };
            }
        }
        if is_unset("LARP_STREAMLINE_DIR") {
            if let Some(found) = dlss_candidates
                .iter()
                .find(|d| d.join("sl.interposer.dll").is_file())
            {
                // SAFETY: invoked synchronously before worker threads read the environment.
                unsafe { std::env::set_var("LARP_STREAMLINE_DIR", found) };
            }
        }
    }

    if is_unset("LARP_FSR_PATH") {
        let mut fsr_candidates = Vec::new();
        if let Some(ref dir) = exe_dir {
            fsr_candidates.push(dir.join("fsr"));
            fsr_candidates.push(dir.join("fidelityfx"));
            fsr_candidates.push(dir.join("amd-sdk").join("FidelityFX").join("bin"));
        }
        if let Some(ref home) = vhome {
            fsr_candidates.push(home.join("amd-fidelityfx"));
        }
        if let Some(found) = fsr_candidates
            .into_iter()
            .find(|d| d.join("amd_fidelityfx_loader_dx12.dll").is_file())
        {
            // SAFETY: invoked synchronously before worker threads read the environment.
            unsafe { std::env::set_var("LARP_FSR_PATH", &found) };
        }
    }
}

/// Resolves `--set` overrides, `VICTORY_*` translations, CLI flags, session log
/// file creation, and `Log: <path>` output before `logging::init()` runs.
pub fn prepare_before_logging(args: &PlayArgs) -> Result<PlayPlan> {
    let base: BTreeMap<String, String> = std::env::vars().collect();
    let mut plan = build_play_plan(args, &base)?;

    maybe_apply_keys_script(&base, &mut plan)?;

    for (k, v) in &plan.updates {
        // SAFETY: invoked synchronously before tracing/runtime threads start.
        unsafe { std::env::set_var(k, v) };
    }
    larp_hle::pager::mark_budget_auto(plan.auto_stream_budget);
    apply_runtime_sdk_discovery();

    let log_dir = resolve_log_dir(&plan.updates, &base);
    let fallback_dir = std::env::temp_dir().join("minixs-logs");
    let (log_path, log_fallback_note) =
        open_play_log_with_fallback(&log_dir, &fallback_dir, local_timestamp())
            .with_context(|| format!("opening session log in {}", log_dir.display()))?;
    if let Some(note) = &log_fallback_note {
        println!("{note}");
    }

    let stamp = build_stamp();
    let console_label = if matches!(plan.console, Some(Console::SeriesS)) {
        "series-s"
    } else {
        "series-x"
    };
    let switches = summarize_switches(args, &plan.updates, plan.stream_budget);
    let header = format!("# version={stamp} console={console_label} build=release switches: {switches}");
    larp_core::logging::write_log_line(&header);

    // Keep explicit `Log: <path>` line on stdout for MiniVI-Launcher & GTAVI-Bench.
    println!("{stamp} | Log: {}", log_path.display());

    if let Some(note) = &plan.vram_preset_note {
        larp_core::logging::write_log_line(&format!("# {note}"));
        println!("{note}");
    }

    if let Some(note) = &plan.display_res_note {
        larp_core::logging::write_log_line(&format!("# {note}"));
        println!("{note}");
    }

    if let Some(live) = &plan.live_file {
        let _ = LIVE_FILE_PATH.set(live.clone());
        let _ = LIVE_HEADER.set(format!("version={stamp}\nconsole={console_label}\nlog={}", log_path.display()));
        write_live_snapshot("starting");
        larp_hle::on_every_report(on_live_report);
    }

    Ok(plan)
}

/// Resolves the target executable for `play`, checking `--exe`, `LARP_GAME_DIR`,
/// or `<VICTORY_HOME>/game-dir.txt`.
pub fn resolve_play_exe(args: &PlayArgs) -> Result<PathBuf> {
    if let Some(exe) = &args.exe {
        return Ok(exe.clone());
    }
    if let Some(dir) = std::env::var_os("LARP_GAME_DIR").filter(|s| !s.is_empty()) {
        let dir = PathBuf::from(dir);
        if dir.is_file() {
            return Ok(dir);
        }
        if let Some(found) = first_manifest_executable(&dir) {
            return Ok(found);
        }
        bail!("LARP_GAME_DIR ({}) does not name an executable or MicrosoftGame.config target", dir.display());
    }
    if let Some(home) = victory_home_dir(&std::env::vars().collect()) {
        let game_dir_txt = home.join("game-dir.txt");
        if let Ok(raw) = std::fs::read_to_string(&game_dir_txt) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                let p = PathBuf::from(trimmed);
                if p.is_file() {
                    return Ok(p);
                }
                if let Some(found) = first_manifest_executable(&p) {
                    return Ok(found);
                }
            }
        }
    }
    bail!(
        "no title executable specified and LARP_GAME_DIR / VICTORY_HOME game-dir.txt resolved none"
    )
}

fn first_manifest_executable(dir: &Path) -> Option<PathBuf> {
    let manifest = std::fs::read_to_string(dir.join("MicrosoftGame.config")).ok()?;
    let needle = "Name=\"";
    let start = manifest.find("<Executable")?.checked_add(1)?;
    let attr = manifest[start..].find(needle)? + start + needle.len();
    let end = manifest[attr..].find('"')? + attr;
    let exe_name = manifest[attr..end].trim();
    (!exe_name.is_empty()).then(|| dir.join(exe_name))
}

fn has_non_empty(map: &BTreeMap<String, String>, key: &str) -> bool {
    map.get(key).is_some_and(|v| !v.trim().is_empty())
}

fn maybe_apply_keys_script(base: &BTreeMap<String, String>, plan: &mut PlayPlan) -> Result<()> {
    // Convert VICTORY_KEYS_FILE into LARP_INPUT_SCRIPT when explicit LARP_INPUT_SCRIPT is unset.
    if !has_non_empty(base, "LARP_INPUT_SCRIPT")
        && !has_non_empty(&plan.updates, "LARP_INPUT_SCRIPT")
        && let Some(keys_path) = &plan.keys_file
        && let Some(script_path) = maybe_convert_keys_file(keys_path)?
    {
        plan.updates.insert(
            "LARP_INPUT_SCRIPT".to_owned(),
            script_path.to_string_lossy().into_owned(),
        );
    }
    Ok(())
}

/// Pure planner translating `--set`, `VICTORY_*`, and `play` flags cleanly.
pub fn build_play_plan(args: &PlayArgs, base_env: &BTreeMap<String, String>) -> Result<PlayPlan> {
    build_play_plan_with_probes(
        args,
        base_env,
        query_adapter_dedicated_vram,
        query_primary_display_size,
    )
}

/// The plan with the adapter's memory given and no display known (named `--res` presets stay 16:9).
#[cfg(test)]
fn build_play_plan_with_vram<F>(
    args: &PlayArgs,
    base_env: &BTreeMap<String, String>,
    query_vram: F,
) -> Result<PlayPlan>
where
    F: FnOnce(Option<&str>) -> Option<(String, u64)>,
{
    build_play_plan_with_probes(args, base_env, query_vram, || None)
}

fn build_play_plan_with_probes<F, D>(
    args: &PlayArgs,
    base_env: &BTreeMap<String, String>,
    query_vram: F,
    query_display: D,
) -> Result<PlayPlan>
where
    F: FnOnce(Option<&str>) -> Option<(String, u64)>,
    D: FnOnce() -> Option<(u32, u32)>,
{
    let mut working = base_env.clone();
    let mut explicit_set = BTreeMap::new();

    for item in &args.sets {
        let Some((k, v)) = item.split_once('=') else {
            bail!("invalid --set argument '{item}': expected KEY=VAL");
        };
        let key = k.trim();
        if key.is_empty() {
            bail!("invalid --set argument '{item}': empty variable name");
        }
        let val = v.trim();
        working.insert(key.to_owned(), val.to_owned());
        explicit_set.insert(key.to_owned(), val.to_owned());
    }

    let mut translated = translate_victory_vars(&working);
    for (k, v) in &translated {
        working.insert(k.clone(), v.clone());
    }
    let mut display_res_note = None;

    // Apply CLI flags; explicit `LARP_*` passed via base env or `--set` wins for `LARP_UPSCALER`.
    if let Some(res) = args.res.as_deref().filter(|res| is_native_preset(res)) {
        // The primary display's own size, when the title has an output of it; otherwise the
        // resolution is left unset (the title's default), as with no `--res`.
        if !has_non_empty(base_env, "LARP_RESOLUTION")
            && !has_non_empty(&explicit_set, "LARP_RESOLUTION")
        {
            let display = query_display();
            match display.and_then(title_output_for) {
                Some(output) => {
                    display_res_note = Some(format!(
                        "play: --res {} planned as {output} (the primary display)",
                        res.trim()
                    ));
                    translated.insert("LARP_RESOLUTION".to_owned(), output.to_owned());
                }
                None => {
                    let found = display.map_or_else(
                        || "the primary display's size is not known".to_owned(),
                        |(w, h)| format!("the title has no {w}x{h} output for the primary display"),
                    );
                    display_res_note = Some(format!(
                        "play: --res {}: {found}; the resolution is left at the title's default",
                        res.trim()
                    ));
                }
            }
        }
    } else if let Some(res) = args.res.as_deref()
        && let Some((larp_res, implied_scale)) = map_resolution_preset(res)?
    {
        if !has_non_empty(base_env, "LARP_RESOLUTION")
            && !has_non_empty(&explicit_set, "LARP_RESOLUTION")
        {
            // A preset named by its height says nothing of the width: on an ultrawide display
            // of that height the 16:9 size would be stretched over it, so the display's is taken.
            let wide = (!is_explicit_size(res))
                .then(query_display)
                .flatten()
                .and_then(|display| widen_to_display(larp_res, display));
            if let Some(wide) = wide {
                display_res_note = Some(format!(
                    "Display {wide} is an ultrawide of this height: --res {} planned as {wide} (pass --res {larp_res} for 16:9)",
                    res.trim()
                ));
            }
            translated.insert(
                "LARP_RESOLUTION".to_owned(),
                wide.unwrap_or(larp_res).to_owned(),
            );
        }
        if let Some(scale) = implied_scale
            && args.dlss.is_none()
            && !has_non_empty(base_env, "LARP_UPSCALER_SCALE")
            && !has_non_empty(&explicit_set, "LARP_UPSCALER_SCALE")
        {
            translated.insert("LARP_UPSCALER_SCALE".to_owned(), scale.to_owned());
        }
    }

    if let Some(dlss) = args.dlss.as_deref() {
        let (upscaler, scale) = map_dlss_mode(dlss)?;
        let victory_upscaler_active = translated
            .get("LARP_UPSCALER")
            .is_some_and(|u| u != "off");
        if !has_non_empty(base_env, "LARP_UPSCALER")
            && !has_non_empty(&explicit_set, "LARP_UPSCALER")
            && !victory_upscaler_active
        {
            translated.insert("LARP_UPSCALER".to_owned(), upscaler.to_owned());
        }
        if let Some(scale) = scale
            && !has_non_empty(base_env, "LARP_UPSCALER_SCALE")
            && !has_non_empty(&explicit_set, "LARP_UPSCALER_SCALE")
        {
            translated.insert("LARP_UPSCALER_SCALE".to_owned(), scale.to_owned());
        }
    }

    let wants_xess_fg = match args.fg_type.as_deref() {
        Some(fg_type) => map_fg_backend(fg_type)? == Some("xess"),
        None => false,
    };

    if wants_xess_fg {
        let xess_mult = match args.framegen.as_deref() {
            Some(fg) => match map_framegen_multiplier(fg)? {
                "off" => None,
                "2x" => Some("2"),
                "3x" => Some("3"),
                "4x" => Some("4"),
                _ => None,
            },
            None => None,
        };
        if let Some(mult) = xess_mult
            && !has_non_empty(base_env, "LARP_XESS_FG")
            && !has_non_empty(&explicit_set, "LARP_XESS_FG")
        {
            translated.insert("LARP_XESS_FG".to_owned(), mult.to_owned());
        }
    } else {
        if let Some(fg) = args.framegen.as_deref() {
            let mapped = map_framegen_multiplier(fg)?;
            if !has_non_empty(base_env, "LARP_FRAME_GENERATION")
                && !has_non_empty(&explicit_set, "LARP_FRAME_GENERATION")
            {
                translated.insert("LARP_FRAME_GENERATION".to_owned(), mapped.to_owned());
            }
        } else if args.framegen_ready
            && !has_non_empty(base_env, "LARP_FRAME_GENERATION")
            && !has_non_empty(&explicit_set, "LARP_FRAME_GENERATION")
        {
            // Keep hooks prepared; if upscaler wasn't forced off, leave generation ready at off unless set.
            translated
                .entry("LARP_FRAME_GENERATION".to_owned())
                .or_insert_with(|| "off".to_owned());
        }

        if let Some(fg_type) = args.fg_type.as_deref()
            && let Some(mapped) = map_fg_backend(fg_type)?
            && !has_non_empty(base_env, "LARP_FRAME_GENERATOR")
            && !has_non_empty(&explicit_set, "LARP_FRAME_GENERATOR")
        {
            translated.insert("LARP_FRAME_GENERATOR".to_owned(), mapped.to_owned());
        }
    }

    if let Some(fps) = args.fps {
        if !(1..=1000).contains(&fps) {
            bail!("invalid --fps '{fps}': expected 1..=1000");
        }
        if !has_non_empty(base_env, "LARP_FRAME_RATE")
            && !has_non_empty(&explicit_set, "LARP_FRAME_RATE")
        {
            translated.insert("LARP_FRAME_RATE".to_owned(), fps.to_string());
        }
    }

    if args.preload
        && !has_non_empty(base_env, "LARP_PRELOAD")
        && !has_non_empty(&explicit_set, "LARP_PRELOAD")
    {
        translated.insert("LARP_PRELOAD".to_owned(), "1".to_owned());
    }

    // Include explicit `--set` entries so caller applies them uniformly alongside translated vars.
    let mut updates = translated;
    for (k, v) in explicit_set {
        updates.insert(k, v);
    }

    // Enable Launcher <-> F10 two-way settings sync by default for `MiniXS play`
    // unless the caller explicitly sets `LARP_LAUNCHER_SYNC` (e.g. `=0` for
    // locked CLI/benchmark runs).
    if !has_non_empty(base_env, "LARP_LAUNCHER_SYNC")
        && !has_non_empty(&updates, "LARP_LAUNCHER_SYNC")
    {
        updates.insert("LARP_LAUNCHER_SYNC".to_owned(), "1".to_owned());
    }

    // Resolve stream-budget: explicit `--stream-budget` or `LARP_STREAM_BUDGET`
    // (`VICTORY_STREAM_BUDGET` normalized above) / `LARP_STREAM_BUDGET_MB` ALWAYS
    // wins over VRAM auto-presets (`settings.ini` overrides auto-preset in `execute_run`).
    let explicit_env_budget = updates
        .get("LARP_STREAM_BUDGET")
        .or_else(|| base_env.get("LARP_STREAM_BUDGET"))
        .or_else(|| updates.get("LARP_STREAM_BUDGET_MB"))
        .or_else(|| base_env.get("LARP_STREAM_BUDGET_MB"))
        .map(|s| s.trim())
        .filter(|s| !s.is_empty());

    let hw_rt_enabled = updates
        .get("LARP_HW_RT")
        .or_else(|| base_env.get("LARP_HW_RT"))
        .map(String::as_str)
        .map(str::trim)
        != Some("0");

    let resolved_res = ["LARP_NATIVE_OUTPUT", "LARP_NATIVE_SIZE", "LARP_RESOLUTION"]
        .into_iter()
        .find_map(|key| {
            updates
                .get(key)
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .or_else(|| base_env.get(key).map(|s| s.trim()).filter(|s| !s.is_empty()))
        })
        .map(str::to_owned);
    let res_pixels = resolved_res.as_deref().and_then(parse_resolution_pixels);

    let adapter_spec = updates
        .get("LARP_ADAPTER")
        .or_else(|| base_env.get("LARP_ADAPTER"))
        .cloned();
    // An explicit budget is kept as given; the card is asked only to say when it is above
    // the automatic estimate for it (`auto_stream_budget_for_vram_rt_res`).
    let over_tier_note = |mb: u64, query_vram: F| {
        let (adapter_name, vram_bytes) = query_vram(adapter_spec.as_deref())?;
        let est_mb = auto_stream_budget_for_vram_rt_res(vram_bytes, hw_rt_enabled, res_pixels)?;
        (mb > est_mb).then(|| {
            let vram_gib = vram_bytes as f64 / ((1u64 << 30) as f64);
            let rt_label = if hw_rt_enabled { "RT on" } else { "RT off" };
            format!(
                "play: explicit stream budget {mb} MB is above the auto estimate ~{est_mb} MB for '{adapter_name}' ({vram_gib:.2} GiB VRAM, {rt_label}): the card's memory may run full; leave the budget unset for the automatic one"
            )
        })
    };

    let (stream_budget, auto_stream_budget, vram_preset_note) = if let Some(mb) = args.stream_budget {
        let resolved = (mb > 0).then_some(mb);
        if resolved.is_none() {
            updates.insert("LARP_STREAM_BUDGET".to_owned(), "0".to_owned());
            (resolved, false, None)
        } else {
            updates.insert("LARP_STREAM_BUDGET".to_owned(), mb.to_string());
            (resolved, false, over_tier_note(mb, query_vram))
        }
    } else if let Some(raw) = explicit_env_budget {
        match parse_explicit_stream_budget(raw, "LARP_STREAM_BUDGET")? {
            ExplicitStreamBudget::Mb(mb) => {
                updates.insert("LARP_STREAM_BUDGET".to_owned(), mb.to_string());
                (Some(mb), false, over_tier_note(mb, query_vram))
            }
            ExplicitStreamBudget::Uncapped => {
                updates.insert("LARP_STREAM_BUDGET".to_owned(), "0".to_owned());
                (None, false, None)
            }
        }
    } else {
        match query_vram(adapter_spec.as_deref()) {
            Some((adapter_name, vram_bytes)) => {
                let est_mb = auto_stream_budget_for_vram_rt_res(vram_bytes, hw_rt_enabled, res_pixels);
                let vram_gib = vram_bytes as f64 / ((1u64 << 30) as f64);
                let rt_label = if hw_rt_enabled { "RT on" } else { "RT off" };
                let res_suffix = resolved_res
                    .as_deref()
                    .filter(|r| parse_resolution_pixels(r).is_some())
                    .map_or_else(String::new, |r| format!(", {r}"));
                let note = est_mb.map(|mb| {
                    format!(
                        "play: auto stream budget estimate ~{mb} MB for '{adapter_name}' ({vram_gib:.2} GiB VRAM{res_suffix}, {rt_label}; live DXGI refines at init)"
                    )
                });
                (est_mb, est_mb.is_some(), note)
            }
            None => (None, false, None),
        }
    };

    let keys_file = updates
        .get("LARP_KEYS_FILE")
        .or_else(|| base_env.get("LARP_KEYS_FILE"))
        .or_else(|| updates.get("VICTORY_KEYS_FILE"))
        .or_else(|| base_env.get("VICTORY_KEYS_FILE"))
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from);
    let live_file = updates
        .get("LARP_LIVE_FILE")
        .or_else(|| base_env.get("LARP_LIVE_FILE"))
        .or_else(|| updates.get("VICTORY_LIVE_FILE"))
        .or_else(|| base_env.get("VICTORY_LIVE_FILE"))
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from);

    let console = if args.series_s {
        Some(Console::SeriesS)
    } else if args
        .res
        .as_deref()
        .is_some_and(|r| matches!(r.trim().to_ascii_lowercase().as_str(), "4k" | "2160p" | "3840x2160"))
    {
        Some(Console::SeriesX)
    } else {
        None
    };

    Ok(PlayPlan {
        console,
        stream_budget,
        auto_stream_budget,
        card_budget: args.card_budget,
        vram_preset_note,
        display_res_note,
        updates,
        keys_file,
        live_file,
    })
}

/// Translates `VICTORY_*` variables in `env` into `LARP_*` equivalents whenever
/// the corresponding explicit `LARP_*` variable is not already present (non-empty).
pub fn translate_victory_vars(env: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let has_larp = |k: &str| has_non_empty(env, k);
    let get_vic = |k: &str| env.get(k).map(|s| s.trim()).filter(|s| !s.is_empty());

    // Direct 1:1 non-empty string mappings.
    for (vic, larp) in [
        ("VICTORY_LOG", "LARP_LOG"),
        ("VICTORY_GAME_DIR", "LARP_GAME_DIR"),
        ("VICTORY_CACHE_DIR", "LARP_CACHE_DIR"),
        ("VICTORY_DATA_DIR", "LARP_DATA_DIR"),
        ("VICTORY_ADAPTER", "LARP_ADAPTER"),
        ("VICTORY_RESTART_EXIT_CODE", "LARP_RESTART_EXIT_CODE"),
        ("VICTORY_KEYS_FILE", "LARP_KEYS_FILE"),
        ("VICTORY_LIVE_FILE", "LARP_LIVE_FILE"),
        ("VICTORY_STREAMLINE_DIR", "LARP_STREAMLINE_DIR"),
        ("VICTORY_FIDELITYFX_DIR", "LARP_FSR_PATH"),
        ("VICTORY_FSR_VERSION", "LARP_FSR_VERSION"),
        ("VICTORY_MFG_UNLOCKER_DLL", "LARP_MFG_UNLOCKER_DLL"),
        ("VICTORY_STREAM_BUDGET", "LARP_STREAM_BUDGET"),
        ("VICTORY_DSTORAGE_WORKERS", "LARP_DSTORAGE_WORKERS"),
        ("VICTORY_AUDIO_OFFLOAD", "LARP_AUDIO_OFFLOAD"),
        ("VICTORY_APU_ASYNC", "LARP_APU_ASYNC"),
        ("VICTORY_APU_THREADS", "LARP_APU_THREADS"),
        ("VICTORY_DSP_ASYNC", "LARP_DSP_ASYNC"),
        ("VICTORY_DSP_THREADS", "LARP_DSP_THREADS"),
        ("VICTORY_DSP_CONVOLVE", "LARP_DSP_CONVOLVE"),
        ("VICTORY_DSP_GAIN", "LARP_DSP_GAIN"),
        ("VICTORY_AMBIENT", "LARP_AMBIENT"),
        ("VICTORY_AMBIENT_SHADE", "LARP_AMBIENT_SHADE"),
        ("VICTORY_AMBIENT_ONCE", "LARP_AMBIENT_ONCE"),
        ("VICTORY_AMBIENT_AIR", "LARP_AMBIENT_AIR"),
        ("VICTORY_AMBIENT_ALPHA", "LARP_AMBIENT_ALPHA"),
        ("VICTORY_AMBIENT_SPECULAR", "LARP_AMBIENT_SPECULAR"),
        ("VICTORY_AMBIENT_SPECULAR_ALPHA", "LARP_AMBIENT_SPECULAR_ALPHA"),
        ("VICTORY_AMBIENT_SPECULAR_BOUND", "LARP_AMBIENT_SPECULAR_BOUND"),
        ("VICTORY_AMBIENT_MOST", "LARP_AMBIENT_MOST"),
        ("VICTORY_AMBIENT_FILTER", "LARP_AMBIENT_FILTER"),
        ("VICTORY_AMBIENT_FLOOR", "LARP_AMBIENT_FLOOR"),
        ("VICTORY_AMBIENT_SETTLE", "LARP_AMBIENT_SETTLE"),
        ("VICTORY_AMBIENT_CLEAN", "LARP_AMBIENT_CLEAN"),
        ("VICTORY_AMBIENT_CHROMA_SCRUB", "LARP_AMBIENT_CHROMA_SCRUB"),
        ("VICTORY_AMBIENT_PROBE_OUTLIERS", "LARP_AMBIENT_PROBE_OUTLIERS"),
        ("VICTORY_RAYMISS_SKIP", "LARP_RAYMISS_SKIP"),
    ] {
        if !has_larp(larp)
            && let Some(val) = get_vic(vic)
        {
            out.insert(larp.to_owned(), val.to_owned());
        }
    }

    if !has_larp("LARP_DLSS_PATH")
        && let Some(sl_dir) = get_vic("VICTORY_STREAMLINE_DIR")
    {
        out.insert("LARP_DLSS_PATH".to_owned(), sl_dir.to_owned());
    }

    if !has_larp("LARP_UPSCALER")
        && let Some(raw) = get_vic("VICTORY_UPSCALER")
    {
        let mapped = match raw.to_ascii_lowercase().as_str() {
            "6" | "7" | "fsr" => Some("fsr"),
            "dlss" => Some("dlss"),
            "ditto" | "dittosr" => Some("dittosr"),
            "0" | "off" | "none" | "taa" | "taa2" => Some("off"),
            _ => None,
        };
        if let Some(u) = mapped {
            out.insert("LARP_UPSCALER".to_owned(), u.to_owned());
        }
    }

    if !has_larp("LARP_OVERLAY_SETTINGS_HINT")
        && let Some(menu_file) = get_vic("VICTORY_MENU_FILE")
    {
        // Retain explicit marker reference for diagnostic inspection & bench detection.
        out.insert("LARP_OVERLAY_SETTINGS_HINT".to_owned(), menu_file.to_owned());
    }

    // Boolean flag mappings (`1`/`0`).
    for (vic, larp) in [
        ("VICTORY_OVERLAY", "LARP_PERF_OVERLAY"),
        ("VICTORY_SKIP_BINK", "LARP_SKIP_BINK"),
        ("VICTORY_NO_CONSOLE", "LARP_NO_CONSOLE"),
        ("VICTORY_MFG_UNLOCKER", "LARP_MFG_UNLOCKER"),
    ] {
        if !has_larp(larp)
            && let Some(val) = get_vic(vic).and_then(parse_bool_flag)
        {
            out.insert(larp.to_owned(), if val { "1" } else { "0" }.to_owned());
        }
    }

    if !has_larp("LARP_D3D12_DRED")
        && let Some(raw) = get_vic("VICTORY_D3D12_DRED")
        && (parse_bool_flag(raw) == Some(true)
            || matches!(raw.to_ascii_lowercase().as_str(), "light" | "full"))
    {
        out.insert("LARP_D3D12_DRED".to_owned(), "1".to_owned());
    }

    if !has_larp("LARP_DISPLAY_MODE")
        && let Some(mode) = get_vic("VICTORY_FULLSCREEN")
    {
        let normalized = match mode.to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" | "borderless" | "borderless-fullscreen"
            | "borderless_fullscreen" => Some("borderless"),
            "borderless-windowed" | "borderless_windowed" | "windowed-borderless"
            | "windowed_borderless" => Some("borderless-windowed"),
            "fullscreen" | "exclusive" => Some("fullscreen"),
            "0" | "false" | "no" | "off" | "windowed" => Some("windowed"),
            _ => None,
        };
        if let Some(mode_val) = normalized {
            out.insert("LARP_DISPLAY_MODE".to_owned(), mode_val.to_owned());
        }
    }

    if !has_larp("LARP_HW_RT") {
        let hw_rt = get_vic("VICTORY_HW_RT").and_then(parse_bool_flag);
        let rays = get_vic("VICTORY_RAYS").map(|raw| {
            parse_bool_flag(raw).unwrap_or_else(|| {
                matches!(
                    raw.to_ascii_lowercase().as_str(),
                    "full" | "min" | "hw" | "sw"
                )
            })
        });
        if hw_rt == Some(false) || (hw_rt.is_none() && rays == Some(false)) {
            out.insert("LARP_HW_RT".to_owned(), "0".to_owned());
        } else if hw_rt == Some(true) || rays == Some(true) {
            out.insert("LARP_HW_RT".to_owned(), "1".to_owned());
        }
    }

    if get_vic("VICTORY_MNK").and_then(parse_bool_flag) == Some(true) {
        if !has_larp("LARP_CONTROLS") {
            out.insert("LARP_CONTROLS".to_owned(), "mnk".to_owned());
        }
        if !has_larp("LARP_PROMPTS") {
            out.insert("LARP_PROMPTS".to_owned(), "keys".to_owned());
        }
    }

    out
}

fn parse_bool_flag(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn map_resolution_preset(preset: &str) -> Result<Option<(&'static str, Option<&'static str>)>> {
    let lower = preset.trim().to_ascii_lowercase();
    let mapped = match lower.as_str() {
        "4k" | "2160p" | "3840x2160" => ("3840x2160", None),
        "3440x1440" | "ultrawide" => ("3440x1440", None),
        "7680x2160" => ("7680x2160", None),
        "5120x2160" => ("5120x2160", None),
        "5120x1440" => ("5120x1440", None),
        "3840x1600" => ("3840x1600", None),
        "2560x1080" => ("2560x1080", None),
        "1440p" | "1440" | "2560x1440" => ("2560x1440", None),
        "1080to1440" => ("2560x1440", Some("0.75")),
        "1080p" | "1080" | "1920x1080" => ("1920x1080", None),
        "936p" | "936" | "900p" | "900" | "1664x936" => ("1664x936", None),
        "720p" | "720" | "1280x720" => ("1280x720", None),
        _ => bail!(
            "unsupported --res '{preset}': expected native, 4k, 1440p, 1080to1440, 1080p, 900p, 720p, or supported WxH"
        ),
    };
    Ok(Some(mapped))
}

/// Whether `--res` asks for the primary display's own size.
fn is_native_preset(res: &str) -> bool {
    matches!(res.trim().to_ascii_lowercase().as_str(), "native" | "desktop")
}

/// The title's output of exactly the display's size (`larp_game::settings`, `resolution`):
/// 16:9, 16:10 and ultrawide ones.
fn title_output_for((width, height): (u32, u32)) -> Option<&'static str> {
    let text = format!("{width}x{height}");
    larp_game::settings::SETTINGS
        .iter()
        .find(|s| matches!(s.target, larp_game::settings::Target::OutputSize { .. }))?
        .choices
        .iter()
        .find(|c| c.text == text)
        .map(|c| c.text)
}

/// Whether `--res` was given as a `WxH` size and not as a named preset.
fn is_explicit_size(res: &str) -> bool {
    parse_resolution_pixels(res).is_some()
}

/// The ultrawide size to plan in place of a named preset's `larp_res`: the display's own, when
/// it has the preset's height, is wider, and is one of the title's ultrawide outputs
/// (`larp_game::settings`, `resolution`).
fn widen_to_display(larp_res: &str, (display_w, display_h): (u32, u32)) -> Option<&'static str> {
    const WIDE: &[(u32, u32, &str)] = &[
        (7680, 2160, "7680x2160"),
        (5120, 2160, "5120x2160"),
        (5120, 1440, "5120x1440"),
        (3440, 1440, "3440x1440"),
        (2560, 1080, "2560x1080"),
    ];
    let (w, h) = larp_res.split_once('x')?;
    let (w, h) = (w.parse::<u32>().ok()?, h.parse::<u32>().ok()?);
    if h != display_h || display_w <= w {
        return None;
    }
    WIDE.iter()
        .find(|&&(ww, wh, _)| (ww, wh) == (display_w, display_h))
        .map(|&(_, _, text)| text)
}

fn map_dlss_mode(mode: &str) -> Result<(&'static str, Option<&'static str>)> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "off" => Ok(("off", None)),
        "dlaa" | "native" => Ok(("dlss", Some("1.0"))),
        "ultra-quality" | "ultra_quality" | "ultraquality" => Ok(("dlss", Some("0.77"))),
        "quality" => Ok(("dlss", Some("0.6667"))),
        "balanced" => Ok(("dlss", Some("0.58"))),
        "performance" | "perf" => Ok(("dlss", Some("0.5"))),
        "ultra-performance" | "ultra_performance" | "ultraperformance" => {
            Ok(("dlss", Some("0.3333")))
        }
        _ => bail!(
            "unsupported --dlss '{mode}': expected dlaa, ultra-quality, quality, balanced, performance, ultra-performance, or off"
        ),
    }
}

fn map_framegen_multiplier(raw: &str) -> Result<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "off" => Ok("off"),
        "2" | "2x" => Ok("2x"),
        "3" | "3x" => Ok("3x"),
        "4" | "4x" | "5" | "5x" | "6" | "6x" => Ok("4x"),
        _ => bail!("unsupported --framegen '{raw}': expected off, 2, 3, or 4 (up to 6)"),
    }
}

fn map_fg_backend(raw: &str) -> Result<Option<&'static str>> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(None),
        "dlss" => Ok(Some("dlss")),
        "fsr" => Ok(Some("fsr")),
        "xess" | "xefg" | "xe_ss" => Ok(Some("xess")),
        "mvfg" => Ok(Some("mvfg")),
        "ditto" | "dittosr" => Ok(Some("ditto")),
        _ => bail!("unsupported --fg-type '{raw}': expected auto, dlss, fsr, xess, mvfg, or ditto"),
    }
}

fn victory_home_dir(env: &BTreeMap<String, String>) -> Option<PathBuf> {
    if let Some(home) = env.get("VICTORY_HOME").filter(|s| !s.trim().is_empty()) {
        return Some(PathBuf::from(home.trim()));
    }
    env.get("LOCALAPPDATA")
        .filter(|s| !s.trim().is_empty())
        .map(|local| PathBuf::from(local.trim()).join("victory"))
}

fn resolve_log_dir(updates: &BTreeMap<String, String>, base: &BTreeMap<String, String>) -> PathBuf {
    let mut merged = base.clone();
    for (k, v) in updates {
        merged.insert(k.clone(), v.clone());
    }
    if let Some(home) = victory_home_dir(&merged) {
        return home.join("logs");
    }
    if let Some(data_dir) = merged.get("LARP_DATA_DIR").filter(|s| !s.trim().is_empty()) {
        return PathBuf::from(data_dir.trim()).join("logs");
    }
    PathBuf::from("logs")
}

/// Formats `minixs-play-YYYYMMDD-HHMMSS.log`.
pub fn format_play_log_filename(ts: LocalTimestamp) -> String {
    format!(
        "minixs-play-{:04}{:02}{:02}-{:02}{:02}{:02}.log",
        ts.year, ts.month, ts.day, ts.hour, ts.minute, ts.second
    )
}

fn format_play_log_filename_suffix(ts: LocalTimestamp, suffix: &str) -> String {
    format!(
        "minixs-play-{:04}{:02}{:02}-{:02}{:02}{:02}-{suffix}.log",
        ts.year, ts.month, ts.day, ts.hour, ts.minute, ts.second
    )
}

/// Opens a unique session log file in `log_dir`, retrying with numeric/PID
/// suffixes on `AlreadyExists` (`os error 183`) so rapid double-clicks or
/// same-second restarts never fail with exit code 1.
fn open_unique_play_log_with(
    log_dir: &Path,
    ts: LocalTimestamp,
    mut open_fn: impl FnMut(&Path) -> std::io::Result<()>,
) -> std::io::Result<PathBuf> {
    let first = log_dir.join(format_play_log_filename(ts));
    match open_fn(&first) {
        Ok(()) => return Ok(first),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(e) => return Err(e),
    }
    for n in 2..=32u32 {
        let candidate = log_dir.join(format_play_log_filename_suffix(ts, &n.to_string()));
        match open_fn(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    let pid_fallback = log_dir.join(format_play_log_filename_suffix(
        ts,
        &format!("pid{}", std::process::id()),
    ));
    open_fn(&pid_fallback)?;
    Ok(pid_fallback)
}

/// Returns the first component of `dir` (checking `dir` and its ancestors)
/// that already exists on disk as a regular file instead of a directory.
fn blocking_file_in_path(dir: &Path) -> Option<PathBuf> {
    dir.ancestors()
        .find(|p| !p.as_os_str().is_empty() && p.is_file())
        .map(Path::to_path_buf)
}

fn open_unique_play_log(log_dir: &Path, ts: LocalTimestamp) -> std::io::Result<PathBuf> {
    if let Err(err) = std::fs::create_dir_all(log_dir) {
        if let Some(blocker) = blocking_file_in_path(log_dir) {
            return Err(std::io::Error::new(
                err.kind(),
                format!(
                    "cannot create log folder {} because {} exists as a file (rename or delete that file): {err}",
                    log_dir.display(),
                    blocker.display()
                ),
            ));
        }
        return Err(err);
    }
    open_unique_play_log_with(log_dir, ts, larp_core::logging::open_log_file)
}

/// Opens a unique session log in `primary_dir`, falling back to `fallback_dir`
/// (e.g. `%TEMP%\minixs-logs`) when `primary_dir` cannot be created or written
/// (for instance `os error 183` when a stray file or broken symlink blocks
/// `%LOCALAPPDATA%\victory\logs`).
fn open_play_log_with_fallback(
    primary_dir: &Path,
    fallback_dir: &Path,
    ts: LocalTimestamp,
) -> std::io::Result<(PathBuf, Option<String>)> {
    match open_unique_play_log(primary_dir, ts) {
        Ok(path) => Ok((path, None)),
        Err(primary_err) if fallback_dir != primary_dir => {
            let path = open_unique_play_log(fallback_dir, ts)?;
            let note = format!(
                "play: warning: could not open session log in {} ({primary_err}); using fallback {}",
                primary_dir.display(),
                path.display()
            );
            Ok((path, Some(note)))
        }
        Err(err) => Err(err),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocalTimestamp {
    pub year: u16,
    pub month: u8,
    pub day: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
}

#[cfg(windows)]
fn local_timestamp() -> LocalTimestamp {
    use windows_sys::Win32::Foundation::SYSTEMTIME;
    use windows_sys::Win32::System::SystemInformation::GetLocalTime;
    let mut st = SYSTEMTIME {
        wYear: 0,
        wMonth: 0,
        wDayOfWeek: 0,
        wDay: 0,
        wHour: 0,
        wMinute: 0,
        wSecond: 0,
        wMilliseconds: 0,
    };
    // SAFETY: valid mutable pointer to stack SYSTEMTIME struct.
    unsafe { GetLocalTime(&mut st) };
    LocalTimestamp {
        year: st.wYear,
        month: st.wMonth as u8,
        day: st.wDay as u8,
        hour: st.wHour as u8,
        minute: st.wMinute as u8,
        second: st.wSecond as u8,
    }
}

#[cfg(not(windows))]
fn local_timestamp() -> LocalTimestamp {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64;
    let days = secs.div_euclid(86_400) + 719_468;
    let rem = secs.rem_euclid(86_400);
    let era = if days >= 0 { days } else { days - 146_096 } / 146_097;
    let doe = (days - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = y + i64::from(m <= 2);
    LocalTimestamp {
        year: y as u16,
        month: m as u8,
        day: d as u8,
        hour: (rem / 3600) as u8,
        minute: ((rem % 3600) / 60) as u8,
        second: (rem % 60) as u8,
    }
}

fn summarize_switches(
    args: &PlayArgs,
    updates: &BTreeMap<String, String>,
    resolved_stream_budget: Option<u64>,
) -> String {
    let mut parts = Vec::new();
    if args.series_s {
        parts.push("series-s".to_owned());
    }
    if let Some(r) = &args.res {
        parts.push(format!("res={r}"));
    }
    if let Some(d) = &args.dlss {
        parts.push(format!("dlss={d}"));
    }
    if let Some(fg) = &args.framegen {
        parts.push(format!("framegen={fg}"));
    } else if args.framegen_ready {
        parts.push("framegen-ready".to_owned());
    }
    if let Some(ft) = &args.fg_type {
        parts.push(format!("fg-type={ft}"));
    }
    if let Some(fps) = args.fps {
        parts.push(format!("fps={fps}"));
    }
    if args.preload {
        parts.push("preload".to_owned());
    }
    if let Some(sb) = resolved_stream_budget {
        parts.push(format!("stream-budget={sb}"));
    }
    for (k, v) in updates {
        if k.starts_with("LARP_") && k != "LARP_OVERLAY_SETTINGS_HINT" {
            parts.push(format!("{k}={v}"));
        }
    }
    parts.push("victory-settings.txt".to_owned());
    parts.join(" ")
}

fn maybe_convert_keys_file(path: &Path) -> Result<Option<PathBuf>> {
    let Ok(text) = std::fs::read_to_string(path) else {
        return Ok(None);
    };
    let converted = convert_keys_file_to_input_script(&text);
    if converted.trim().is_empty() {
        return Ok(None);
    }
    let script_path =
        std::env::temp_dir().join(format!("minivi-keys-{}.script", std::process::id()));
    std::fs::write(&script_path, converted)
        .with_context(|| format!("writing converted input script {}", script_path.display()))?;
    Ok(Some(script_path))
}

/// Converts a `VICTORY_KEYS_FILE` into `larp`'s `LARP_INPUT_SCRIPT` format.
/// Lines already using `larp` (`<t>s ...` / `f<frame> ...`) pass through unchanged.
pub fn convert_keys_file_to_input_script(text: &str) -> String {
    let mut out = String::from("# Generated from VICTORY_KEYS_FILE\n");
    let mut cursor_s = 0.0_f64;

    for raw in text.lines() {
        let line = raw.split(['#', ';']).next().unwrap_or_default().trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(first) = parts.next() else {
            continue;
        };
        let lower_first = first.to_ascii_lowercase();
        let is_larp_when = (lower_first.ends_with('s')
            && lower_first[..lower_first.len() - 1].parse::<f64>().is_ok())
            || (lower_first.starts_with('f') && lower_first[1..].parse::<u64>().is_ok());
        if is_larp_when {
            out.push_str(line);
            out.push('\n');
            continue;
        }
        if lower_first == "wait" || lower_first == "sleep" {
            if let Some(secs) = parts.next().and_then(|s| s.parse::<f64>().ok())
                && secs >= 0.0
            {
                cursor_s += secs;
            }
            continue;
        }
        if let Some(btn) = map_key_token(first) {
            let hold_s = parts
                .next()
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|v| *v > 0.0)
                .unwrap_or(0.15);
            let after_s = parts
                .next()
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|v| *v >= 0.0)
                .unwrap_or(hold_s + 0.25);
            let hold_ms = (hold_s * 1000.0).round() as u64;
            out.push_str(&format!("{cursor_s:.3}s press {btn} {hold_ms}\n"));
            cursor_s += after_s;
        }
    }

    out
}

fn map_key_token(tok: &str) -> Option<&'static str> {
    match tok.trim().to_ascii_uppercase().as_str() {
        "A" | "ENTER" | "RETURN" | "SPACE" => Some("A"),
        "B" | "ESC" | "ESCAPE" | "BACK" => Some("B"),
        "X" => Some("X"),
        "Y" => Some("Y"),
        "MENU" | "START" => Some("MENU"),
        "VIEW" | "SELECT" | "TAB" => Some("VIEW"),
        "UP" | "DPAD_UP" => Some("UP"),
        "DOWN" | "DPAD_DOWN" => Some("DOWN"),
        "LEFT" | "DPAD_LEFT" => Some("LEFT"),
        "RIGHT" | "DPAD_RIGHT" => Some("RIGHT"),
        "LB" | "L1" | "LEFT_SHOULDER" => Some("LEFT_SHOULDER"),
        "RB" | "R1" | "RIGHT_SHOULDER" => Some("RIGHT_SHOULDER"),
        "LS" | "L3" | "LEFT_STICK" => Some("LEFT_STICK"),
        "RS" | "R3" | "RIGHT_STICK" => Some("RIGHT_STICK"),
        _ => None,
    }
}

fn on_live_report() {
    write_live_snapshot("running");
}

fn write_live_snapshot(status: &str) {
    let Some(path) = LIVE_FILE_PATH.get() else {
        return;
    };
    let header = LIVE_HEADER.get().map(String::as_str).unwrap_or("");
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let payload = format!("{header}\nstatus={status}\nupdated_unix={now}\n");
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = std::fs::write(path, payload);
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct TestCli {
        #[command(subcommand)]
        cmd: TestCmd,
    }

    #[derive(clap::Subcommand)]
    enum TestCmd {
        Play(PlayArgs),
    }

    fn base_args() -> PlayArgs {
        let TestCmd::Play(args) = TestCli::parse_from(["MiniXS", "play", "C:\\title\\app.exe"]).cmd;
        args
    }

    fn plan_on_display(res: &str, display: Option<(u32, u32)>) -> PlayPlan {
        let TestCmd::Play(args) =
            TestCli::parse_from(["MiniXS", "play", "title.exe", "--res", res]).cmd;
        build_play_plan_with_probes(&args, &BTreeMap::new(), |_| None, || display).expect("plan")
    }

    fn planned_res(res: &str, display: Option<(u32, u32)>) -> Option<String> {
        plan_on_display(res, display)
            .updates
            .get("LARP_RESOLUTION")
            .cloned()
    }

    #[test]
    fn named_res_preset_widens_to_an_ultrawide_display_of_the_same_height() {
        // 32:9 and 21:9 at 1440 lines (issue #489: `--res 1440p` left 5120x1440 at 2560x1440, stretched).
        assert_eq!(
            planned_res("1440p", Some((5120, 1440))).as_deref(),
            Some("5120x1440")
        );
        assert_eq!(
            planned_res("1440", Some((3440, 1440))).as_deref(),
            Some("3440x1440")
        );
        assert_eq!(
            planned_res("ultrawide", Some((5120, 1440))).as_deref(),
            Some("5120x1440")
        );
        assert_eq!(
            planned_res("1080p", Some((2560, 1080))).as_deref(),
            Some("2560x1080")
        );
        assert_eq!(
            planned_res("4k", Some((5120, 2160))).as_deref(),
            Some("5120x2160")
        );
        assert_eq!(
            planned_res("2160p", Some((7680, 2160))).as_deref(),
            Some("7680x2160")
        );

        // The preset's implied render scale stays with the widened output.
        let plan = plan_on_display("1080to1440", Some((5120, 1440)));
        assert_eq!(
            plan.updates.get("LARP_RESOLUTION").map(String::as_str),
            Some("5120x1440")
        );
        assert_eq!(
            plan.updates.get("LARP_UPSCALER_SCALE").map(String::as_str),
            Some("0.75")
        );
        assert!(
            plan.display_res_note
                .as_deref()
                .is_some_and(|n| n.contains("5120x1440") && n.contains("--res 2560x1440"))
        );
    }

    #[test]
    fn res_preset_stays_as_named_when_the_display_does_not_call_for_widening() {
        // No display known, a 16:9 one, another height, or a wide size the title has no mode for.
        assert_eq!(planned_res("1440p", None).as_deref(), Some("2560x1440"));
        assert_eq!(
            planned_res("1440p", Some((2560, 1440))).as_deref(),
            Some("2560x1440")
        );
        assert_eq!(
            planned_res("1440p", Some((3840, 2160))).as_deref(),
            Some("2560x1440")
        );
        assert_eq!(
            planned_res("1080p", Some((5120, 1440))).as_deref(),
            Some("1920x1080")
        );
        assert_eq!(
            planned_res("1080p", Some((3840, 1080))).as_deref(),
            Some("1920x1080")
        );
        assert_eq!(
            planned_res("720p", Some((5120, 1440))).as_deref(),
            Some("1280x720")
        );
        assert!(
            plan_on_display("1440p", Some((2560, 1440)))
                .display_res_note
                .is_none()
        );

        // An explicit WxH is taken as written, on any display.
        assert_eq!(
            planned_res("2560x1440", Some((5120, 1440))).as_deref(),
            Some("2560x1440")
        );
        assert_eq!(
            planned_res("3440x1440", Some((5120, 1440))).as_deref(),
            Some("3440x1440")
        );
        assert_eq!(
            planned_res("3840x2160", Some((5120, 2160))).as_deref(),
            Some("3840x2160")
        );
        assert!(
            plan_on_display("2560x1440", Some((5120, 1440)))
                .display_res_note
                .is_none()
        );
    }

    #[test]
    fn widened_res_preset_keeps_explicit_resolution_and_uses_its_pixels_for_the_auto_budget() {
        let TestCmd::Play(args) =
            TestCli::parse_from(["MiniXS", "play", "title.exe", "--res", "1440p"]).cmd;
        let mut base = BTreeMap::new();
        base.insert("LARP_RESOLUTION".to_owned(), "1920x1080".to_owned());
        let plan = build_play_plan_with_probes(&args, &base, |_| None, || Some((5120, 1440)))
            .expect("plan");
        assert!(!plan.updates.contains_key("LARP_RESOLUTION"));
        assert!(plan.display_res_note.is_none());

        // The automatic budget is the one `LARP_RESOLUTION=5120x1440` gets, not the 16:9 preset's.
        let vram_8gb = |_: Option<&str>| Some(("Test 8GB".to_owned(), 8u64 << 30));
        let wide =
            build_play_plan_with_probes(&args, &BTreeMap::new(), vram_8gb, || Some((5120, 1440)))
                .expect("plan");
        let TestCmd::Play(set_args) = TestCli::parse_from([
            "MiniXS",
            "play",
            "title.exe",
            "--set",
            "LARP_RESOLUTION=5120x1440",
        ])
        .cmd;
        let set = build_play_plan_with_probes(&set_args, &BTreeMap::new(), vram_8gb, || None)
            .expect("plan");
        assert!(wide.auto_stream_budget);
        assert_eq!(wide.stream_budget, set.stream_budget);
        assert_eq!(
            wide.stream_budget,
            auto_stream_budget_for_vram_rt_res(8u64 << 30, true, Some(5120 * 1440))
        );
    }

    #[test]
    fn res_native_plans_the_display_size_when_the_title_has_that_output() {
        // Ultrawide, 16:10 and 16:9 displays, by either name.
        assert_eq!(planned_res("native", Some((3440, 1440))).as_deref(), Some("3440x1440"));
        assert_eq!(planned_res("Desktop", Some((5120, 1440))).as_deref(), Some("5120x1440"));
        assert_eq!(planned_res("native", Some((2560, 1600))).as_deref(), Some("2560x1600"));
        assert_eq!(planned_res("native", Some((1920, 1080))).as_deref(), Some("1920x1080"));
        assert!(
            plan_on_display("native", Some((3440, 1440)))
                .display_res_note
                .as_deref()
                .is_some_and(|n| n.contains("3440x1440"))
        );

        // Every size the title lists is planned as itself.
        let outputs = larp_game::settings::SETTINGS
            .iter()
            .find(|s| matches!(s.target, larp_game::settings::Target::OutputSize { .. }))
            .expect("the resolution setting");
        assert!(outputs.choices.len() >= 10);
        for c in outputs.choices {
            let (w, h) = larp_game::settings::size_of(c.value);
            assert_eq!(planned_res("native", Some((w, h))).as_deref(), Some(c.text));
        }
    }

    #[test]
    fn res_native_leaves_the_resolution_unset_when_it_cannot_take_the_display_size() {
        // A size the title has no output for, and no display known: as with no `--res`.
        for display in [Some((3840, 1080)), Some((1366, 768)), None] {
            let plan = plan_on_display("native", display);
            assert!(!plan.updates.contains_key("LARP_RESOLUTION"), "{display:?}");
            assert!(
                plan.display_res_note.as_deref().is_some_and(|n| n.contains("title's default")),
                "{display:?}"
            );
        }
        assert!(
            plan_on_display("native", Some((3840, 1080)))
                .display_res_note
                .is_some_and(|n| n.contains("3840x1080"))
        );

        // An explicit `LARP_RESOLUTION` still wins, without a word.
        let TestCmd::Play(args) =
            TestCli::parse_from(["MiniXS", "play", "title.exe", "--res", "native"]).cmd;
        let mut base = BTreeMap::new();
        base.insert("LARP_RESOLUTION".to_owned(), "1920x1080".to_owned());
        let plan = build_play_plan_with_probes(&args, &base, |_| None, || Some((3440, 1440)))
            .expect("plan");
        assert!(!plan.updates.contains_key("LARP_RESOLUTION"));
        assert!(plan.display_res_note.is_none());
    }

    #[test]
    fn res_accepts_every_ultrawide_size_the_title_lists() {
        for size in [
            "2560x1080",
            "3440x1440",
            "3840x1600",
            "5120x1440",
            "5120x2160",
            "7680x2160",
        ] {
            assert_eq!(planned_res(size, None).as_deref(), Some(size));
        }
        let TestCmd::Play(args) =
            TestCli::parse_from(["MiniXS", "play", "title.exe", "--res", "1234x567"]).cmd;
        assert!(build_play_plan_with_probes(&args, &BTreeMap::new(), |_| None, || None).is_err());
    }

    #[test]
    fn victory_dstorage_workers_reaches_the_worker_count_unless_larp_names_one() {
        // v2026.12 launchers set `VICTORY_DSTORAGE_WORKERS`; it was dropped without a word (#442).
        let mut env = BTreeMap::new();
        env.insert("VICTORY_DSTORAGE_WORKERS".to_owned(), " 6 ".to_owned());
        let out = translate_victory_vars(&env);
        assert_eq!(out.get("LARP_DSTORAGE_WORKERS").map(String::as_str), Some("6"));

        env.insert("LARP_DSTORAGE_WORKERS".to_owned(), "3".to_owned());
        assert!(!translate_victory_vars(&env).contains_key("LARP_DSTORAGE_WORKERS"));

        let TestCmd::Play(args) = TestCli::parse_from([
            "MiniXS",
            "play",
            "title.exe",
            "--set",
            "VICTORY_DSTORAGE_WORKERS=4",
        ])
        .cmd;
        let plan = build_play_plan_with_vram(&args, &BTreeMap::new(), |_| None).expect("plan");
        assert_eq!(plan.updates.get("LARP_DSTORAGE_WORKERS").map(String::as_str), Some("4"));
    }

    #[test]
    fn parses_all_minivi_launcher_and_bench_flags() {
        let parsed = TestCli::try_parse_from([
            "MiniXS",
            "play",
            "C:\\game\\title.exe",
            "--series-s",
            "--res",
            "1440p",
            "--dlss",
            "quality",
            "--framegen",
            "2",
            "--fg-type",
            "dlss",
            "--fps",
            "60",
            "--preload",
            "--stream-budget",
            "2500",
            "--set",
            "VICTORY_HW_RT=1",
            "--set",
            "VICTORY_OVERLAY=1",
            "--",
            "-arg1",
        ])
        .expect("parse MiniXS play");
        let TestCmd::Play(a) = parsed.cmd;
        assert_eq!(a.exe.as_deref(), Some(Path::new("C:\\game\\title.exe")));
        assert!(a.series_s);
        assert_eq!(a.res.as_deref(), Some("1440p"));
        assert_eq!(a.dlss.as_deref(), Some("quality"));
        assert_eq!(a.framegen.as_deref(), Some("2"));
        assert_eq!(a.fg_type.as_deref(), Some("dlss"));
        assert_eq!(a.fps, Some(60));
        assert!(a.preload);
        assert_eq!(a.stream_budget, Some(2500));
        assert_eq!(
            a.sets,
            vec!["VICTORY_HW_RT=1".to_owned(), "VICTORY_OVERLAY=1".to_owned()]
        );
        assert_eq!(a.title_args, vec!["-arg1".to_owned()]);
    }

    #[test]
    fn translates_all_victory_env_vars_without_overriding_explicit_larp() {
        let mut env = BTreeMap::new();
        env.insert("VICTORY_HW_RT".into(), "0".into());
        env.insert("VICTORY_RAYS".into(), "0".into());
        env.insert("VICTORY_FULLSCREEN".into(), "1".into());
        env.insert("VICTORY_OVERLAY".into(), "1".into());
        env.insert("VICTORY_CACHE_DIR".into(), "C:\\vcache".into());
        env.insert("VICTORY_DATA_DIR".into(), "C:\\vdata".into());
        env.insert("VICTORY_ADAPTER".into(), "RTX 4060".into());
        env.insert("VICTORY_SKIP_BINK".into(), "1".into());
        env.insert("VICTORY_D3D12_DRED".into(), "1".into());
        env.insert("VICTORY_LOG".into(), "info,larp=debug".into());
        env.insert("VICTORY_NO_CONSOLE".into(), "1".into());
        env.insert("VICTORY_RESTART_EXIT_CODE".into(), "42".into());
        env.insert("VICTORY_KEYS_FILE".into(), "keys.txt".into());
        env.insert("VICTORY_LIVE_FILE".into(), "live.txt".into());

        // Explicit LARP_* wins over VICTORY_*
        env.insert("LARP_ADAPTER".into(), "explicit-adapter".into());

        let out = translate_victory_vars(&env);
        assert_eq!(out.get("LARP_HW_RT").map(String::as_str), Some("0"));
        assert_eq!(out.get("LARP_DISPLAY_MODE").map(String::as_str), Some("borderless"));
        assert_eq!(out.get("LARP_PERF_OVERLAY").map(String::as_str), Some("1"));
        assert_eq!(out.get("LARP_CACHE_DIR").map(String::as_str), Some("C:\\vcache"));
        assert_eq!(out.get("LARP_DATA_DIR").map(String::as_str), Some("C:\\vdata"));
        assert!(!out.contains_key("LARP_ADAPTER"), "explicit LARP_ADAPTER must win");
        assert_eq!(out.get("LARP_SKIP_BINK").map(String::as_str), Some("1"));
        assert_eq!(out.get("LARP_D3D12_DRED").map(String::as_str), Some("1"));
        assert_eq!(out.get("LARP_LOG").map(String::as_str), Some("info,larp=debug"));
        assert_eq!(out.get("LARP_NO_CONSOLE").map(String::as_str), Some("1"));
        assert_eq!(out.get("LARP_RESTART_EXIT_CODE").map(String::as_str), Some("42"));
        assert_eq!(out.get("LARP_KEYS_FILE").map(String::as_str), Some("keys.txt"));
        assert_eq!(out.get("LARP_LIVE_FILE").map(String::as_str), Some("live.txt"));
    }

    #[test]
    fn set_victory_vars_and_cli_flags_build_expected_plan() {
        let TestCmd::Play(args) = TestCli::parse_from([
            "MiniXS",
            "play",
            "title.exe",
            "--series-s",
            "--res",
            "1080to1440",
            "--dlss",
            "balanced",
            "--framegen",
            "4",
            "--fg-type",
            "fsr",
            "--fps",
            "40",
            "--preload",
            "--set",
            "VICTORY_HW_RT=1",
            "--set",
            "VICTORY_CACHE_DIR=C:\\custom_cache",
        ])
        .cmd;
        let base = BTreeMap::new();
        let plan =
            build_play_plan_with_vram(&args, &base, query_adapter_dedicated_vram).expect("plan");
        assert_eq!(plan.console, Some(Console::SeriesS));
        assert_eq!(plan.updates.get("LARP_RESOLUTION").map(String::as_str), Some("2560x1440"));
        assert_eq!(plan.updates.get("LARP_UPSCALER").map(String::as_str), Some("dlss"));
        assert_eq!(plan.updates.get("LARP_UPSCALER_SCALE").map(String::as_str), Some("0.58"));
        assert_eq!(plan.updates.get("LARP_FRAME_GENERATION").map(String::as_str), Some("4x"));
        assert_eq!(plan.updates.get("LARP_FRAME_GENERATOR").map(String::as_str), Some("fsr"));
        assert_eq!(plan.updates.get("LARP_FRAME_RATE").map(String::as_str), Some("40"));
        assert_eq!(plan.updates.get("LARP_PRELOAD").map(String::as_str), Some("1"));
        assert_eq!(plan.updates.get("LARP_HW_RT").map(String::as_str), Some("1"));
        assert_eq!(
            plan.updates.get("LARP_CACHE_DIR").map(String::as_str),
            Some("C:\\custom_cache")
        );
    }

    #[test]
    fn launcher_fsr_upscaler_and_dred_modes_translate_cleanly() {
        let TestCmd::Play(args) = TestCli::parse_from([
            "MiniXS",
            "play",
            "title.exe",
            "--dlss",
            "off",
            "--set",
            "VICTORY_UPSCALER=6",
            "--set",
            "VICTORY_D3D12_DRED=light",
        ])
        .cmd;
        let plan = build_play_plan(&args, &BTreeMap::new()).expect("plan");
        assert_eq!(plan.updates.get("LARP_UPSCALER").map(String::as_str), Some("fsr"));
        assert_eq!(plan.updates.get("LARP_D3D12_DRED").map(String::as_str), Some("1"));
    }

    #[test]
    fn explicit_larp_in_set_prevents_dlss_upscaler_overwrite() {
        let mut args = base_args();
        args.dlss = Some("quality".to_owned());
        args.sets = vec!["LARP_UPSCALER=fsr".to_owned()];
        let plan = build_play_plan(&args, &BTreeMap::new()).expect("plan");
        assert_eq!(plan.updates.get("LARP_UPSCALER").map(String::as_str), Some("fsr"));
        assert_eq!(plan.updates.get("LARP_UPSCALER_SCALE").map(String::as_str), Some("0.6667"));
    }

    #[test]
    fn converts_victory_keys_file_and_formats_log_name() {
        let script = convert_keys_file_to_input_script("# intro skip\nwait 2.0\nA 0.2 1.0\nSTART 0.1 0.5\n5.0s press X 100\n");
        assert!(script.contains("2.000s press A 200"));
        assert!(script.contains("3.000s press MENU 100"));
        assert!(script.contains("5.0s press X 100"));

        let name = format_play_log_filename(LocalTimestamp {
            year: 2026,
            month: 12,
            day: 5,
            hour: 23,
            minute: 45,
            second: 7,
        });
        assert_eq!(name, "minixs-play-20261205-234507.log");
    }

    #[test]
    fn dittosr_upscaler_maps_to_dittosr_while_fg_backend_stays_ditto() {
        for raw in ["ditto", "dittosr", "DittoSR"] {
            let mut env = BTreeMap::new();
            env.insert("VICTORY_UPSCALER".into(), raw.into());
            let translated = translate_victory_vars(&env);
            assert_eq!(
                translated.get("LARP_UPSCALER").map(String::as_str),
                Some("dittosr"),
                "VICTORY_UPSCALER={raw} must match Target::Upscaler choice 'dittosr'"
            );
        }

        let mut args = base_args();
        args.fg_type = Some("dittosr".to_owned());
        let plan = build_play_plan(&args, &BTreeMap::new()).expect("plan");
        assert_eq!(
            plan.updates.get("LARP_FRAME_GENERATOR").map(String::as_str),
            Some("ditto"),
            "--fg-type dittosr must match Target::FrameGenerator choice 'ditto'"
        );
    }

    #[test]
    fn xess_fg_backend_maps_to_larp_xess_fg_without_conflicting_generator() {
        for alias in ["xess", "xefg", "xe_ss"] {
            let mut args = base_args();
            args.fg_type = Some(alias.to_owned());
            args.framegen = Some("2".to_owned());
            let plan = build_play_plan(&args, &BTreeMap::new()).expect("xess plan");
            assert_eq!(plan.updates.get("LARP_XESS_FG").map(String::as_str), Some("2"));
            assert!(!plan.updates.contains_key("LARP_FRAME_GENERATION"));
            assert!(!plan.updates.contains_key("LARP_FRAME_GENERATOR"));
        }

        let mut off = base_args();
        off.fg_type = Some("xess".to_owned());
        off.framegen = Some("off".to_owned());
        let off_plan = build_play_plan(&off, &BTreeMap::new()).expect("xess off plan");
        assert!(!off_plan.updates.contains_key("LARP_XESS_FG"));
        assert!(!off_plan.updates.contains_key("LARP_FRAME_GENERATION"));
    }

    #[test]
    fn empty_larp_env_vars_do_not_suppress_cli_flags_or_keys_file() {
        let TestCmd::Play(args) = TestCli::parse_from([
            "MiniXS",
            "play",
            "title.exe",
            "--res",
            "1080to1440",
            "--dlss",
            "quality",
            "--framegen",
            "2",
            "--fg-type",
            "dlss",
            "--fps",
            "60",
            "--preload",
        ])
        .cmd;

        let mut base = BTreeMap::new();
        base.insert("LARP_RESOLUTION".into(), String::new());
        base.insert("LARP_UPSCALER".into(), "   ".into());
        base.insert("LARP_UPSCALER_SCALE".into(), String::new());
        base.insert("LARP_FRAME_GENERATION".into(), String::new());
        base.insert("LARP_FRAME_GENERATOR".into(), String::new());
        base.insert("LARP_FRAME_RATE".into(), String::new());
        base.insert("LARP_PRELOAD".into(), String::new());

        let plan = build_play_plan_with_vram(&args, &base, query_adapter_dedicated_vram)
            .expect("plan with empty base env");
        assert_eq!(plan.updates.get("LARP_RESOLUTION").map(String::as_str), Some("2560x1440"));
        assert_eq!(plan.updates.get("LARP_UPSCALER").map(String::as_str), Some("dlss"));
        assert_eq!(plan.updates.get("LARP_UPSCALER_SCALE").map(String::as_str), Some("0.6667"));
        assert_eq!(plan.updates.get("LARP_FRAME_GENERATION").map(String::as_str), Some("2x"));
        assert_eq!(plan.updates.get("LARP_FRAME_GENERATOR").map(String::as_str), Some("dlss"));
        assert_eq!(plan.updates.get("LARP_FRAME_RATE").map(String::as_str), Some("60"));
        assert_eq!(plan.updates.get("LARP_PRELOAD").map(String::as_str), Some("1"));

        // Non-empty explicit LARP_RESOLUTION in base_env must still take precedence over --res.
        base.insert("LARP_RESOLUTION".into(), "1920x1080".into());
        let plan_override = build_play_plan_with_vram(&args, &base, query_adapter_dedicated_vram)
            .expect("plan with non-empty override");
        assert!(!plan_override.updates.contains_key("LARP_RESOLUTION"));

        // Empty LARP_INPUT_SCRIPT="" in base_env must not suppress VICTORY_KEYS_FILE conversion.
        let keys_path =
            std::env::temp_dir().join(format!("minivi-empty-env-test-{}.txt", std::process::id()));
        std::fs::write(&keys_path, "wait 0.5\nA 0.1 0.2\n").expect("write temp keys file");
        let mut keys_base = BTreeMap::new();
        keys_base.insert("LARP_INPUT_SCRIPT".into(), String::new());
        keys_base.insert(
            "VICTORY_KEYS_FILE".into(),
            keys_path.to_string_lossy().into_owned(),
        );
        let mut keys_plan = build_play_plan(&base_args(), &keys_base).expect("keys plan");
        maybe_apply_keys_script(&keys_base, &mut keys_plan).expect("apply keys script");
        let generated = keys_plan
            .updates
            .get("LARP_INPUT_SCRIPT")
            .map(PathBuf::from)
            .expect("LARP_INPUT_SCRIPT generated despite empty base env var");
        assert!(generated.is_file());
        let _ = std::fs::remove_file(&generated);
        let _ = std::fs::remove_file(&keys_path);
    }

    #[test]
    fn continuous_auto_stream_budget_estimates_scale_across_vram_resolutions_and_rt() {
        let base = BTreeMap::new();
        let mut rt_off_base = BTreeMap::new();
        rt_off_base.insert("LARP_HW_RT".to_owned(), "0".to_owned());
        let mut victory_rt_off_base = BTreeMap::new();
        victory_rt_off_base.insert("VICTORY_HW_RT".to_owned(), "0".to_owned());
        let args = base_args();

        for (name, gib) in [
            ("RTX 4050 6GB", 6u64),
            ("RTX 4060 Ti 8GB", 8u64),
            ("RTX 3080 10GB", 10u64),
            ("RTX 3080 Ti 12GB", 12u64),
            ("RTX 5080 16GB", 16u64),
        ] {
            let vram = gib << 30;
            let plan_on = build_play_plan_with_vram(&args, &base, |_| Some((name.to_owned(), vram)))
                .expect("plan RT on");
            let plan_off =
                build_play_plan_with_vram(&args, &rt_off_base, |_| Some((name.to_owned(), vram)))
                    .expect("plan RT off");
            let plan_vic_off = build_play_plan_with_vram(&args, &victory_rt_off_base, |_| {
                Some((name.to_owned(), vram))
            })
            .expect("plan VICTORY_HW_RT=0");
            assert_eq!(plan_off.stream_budget, plan_vic_off.stream_budget);
            assert_eq!(plan_on.stream_budget, auto_stream_budget_for_vram(vram));
            assert_eq!(
                plan_off.stream_budget,
                auto_stream_budget_for_vram_rt(vram, false)
            );
            assert!(plan_on.auto_stream_budget);
            assert!(plan_off.auto_stream_budget);
            let mb_on = plan_on.stream_budget.expect("estimated MB");
            let mb_off = plan_off.stream_budget.expect("estimated MB");
            assert!(mb_off >= mb_on, "{name}: RT off ({mb_off}) >= RT on ({mb_on})");
            assert!(
                plan_on
                    .vram_preset_note
                    .as_deref()
                    .is_some_and(|n| n.contains(&format!("~{mb_on} MB")) && n.contains("live DXGI"))
            );
        }

        // Strict monotonic scaling with VRAM (6 -> 8 -> 10 -> 12 -> 16 GiB).
        let est_6 = auto_stream_budget_for_vram_rt(6u64 << 30, false).unwrap();
        let est_8 = auto_stream_budget_for_vram_rt(8u64 << 30, false).unwrap();
        let est_10 = auto_stream_budget_for_vram_rt(10u64 << 30, false).unwrap();
        let est_12 = auto_stream_budget_for_vram_rt(12u64 << 30, false).unwrap();
        let est_16 = auto_stream_budget_for_vram_rt(16u64 << 30, false).unwrap();
        assert!(est_6 < est_8 && est_8 < est_10 && est_10 < est_12 && est_12 < est_16);
        // 16 GB estimate comfortably clears Series X title own (~6236 MiB).
        assert!(est_16 >= 6236);
        // 0 VRAM returns None cleanly.
        assert_eq!(auto_stream_budget_for_vram_rt_res(0, true, None), None);
    }

    #[test]
    fn explicit_stream_budget_cli_and_env_override_vram_auto_preset() {
        let vram_6gb = |_: Option<&str>| Some(("RTX 2060 6GB".to_owned(), 6u64 << 30));
        // What the automatic budget would be, as text for the note (RT on, as with no `LARP_HW_RT`).
        let preset = |vram: u64, pixels: Option<u64>| auto_stream_budget_for_vram_rt_res(vram, true, pixels);
        let preset_6gb = preset(6u64 << 30, None).expect("6 GB has an automatic budget");
        let above = preset_6gb + 1000;

        // Explicit `--stream-budget` wins over a 6 GB GPU's preset, with a note that it is above it.
        let mut cli_args = base_args();
        cli_args.stream_budget = Some(above);
        let plan_cli = build_play_plan_with_vram(&cli_args, &BTreeMap::new(), vram_6gb).expect("cli override plan");
        assert_eq!(plan_cli.stream_budget, Some(above));
        assert_eq!(plan_cli.updates.get("LARP_STREAM_BUDGET"), Some(&above.to_string()));
        assert!(!plan_cli.auto_stream_budget);
        assert!(plan_cli.vram_preset_note.as_deref().is_some_and(|n| {
            n.contains(&above.to_string()) && n.contains(&preset_6gb.to_string()) && n.contains("RTX 2060 6GB")
        }));

        // Explicit `LARP_STREAM_BUDGET` wins over auto-preset.
        let mut env = BTreeMap::new();
        env.insert("LARP_STREAM_BUDGET".to_owned(), above.to_string());
        let plan_env = build_play_plan_with_vram(&base_args(), &env, vram_6gb).expect("env override plan");
        assert_eq!(plan_env.stream_budget, Some(above));
        assert!(!plan_env.auto_stream_budget);
        assert!(plan_env.vram_preset_note.as_deref().is_some_and(|n| n.contains(&preset_6gb.to_string())));

        // At or under the preset, or with no card found: the budget is kept and there is no note.
        for (mb, vram) in [(preset_6gb, Some(6u64 << 30)), (preset_6gb - 1, Some(6u64 << 30)), (above, None)] {
            let mut args = base_args();
            args.stream_budget = Some(mb);
            let plan = build_play_plan_with_vram(&args, &BTreeMap::new(), |_| vram.map(|v| ("Card".to_owned(), v)))
                .expect("explicit plan");
            assert_eq!(plan.stream_budget, Some(mb));
            assert!(plan.vram_preset_note.is_none(), "{mb} MiB on {vram:?}");
        }

        // The preset compared against follows the output size: the note names the 4K one.
        let preset_6gb_4k = preset(6u64 << 30, Some(3840 * 2160)).expect("6 GB at 4K has an automatic budget");
        let mut args_4k = base_args();
        args_4k.res = Some("4k".to_owned());
        args_4k.stream_budget = Some(preset_6gb_4k + 1);
        let plan_4k = build_play_plan_with_vram(&args_4k, &BTreeMap::new(), vram_6gb).expect("4K explicit plan");
        assert!(plan_4k.vram_preset_note.as_deref().is_some_and(|n| n.contains(&preset_6gb_4k.to_string())));

        // Explicit `LARP_STREAM_BUDGET=0` / `off` / `title` uncaps even on a 6 GB GPU.
        for val in ["off", "title", " Title "] {
            env.insert("LARP_STREAM_BUDGET".to_owned(), val.to_owned());
            let plan_uncap = build_play_plan_with_vram(&base_args(), &env, |_| {
                Some(("RTX 2060 6GB".to_owned(), 6u64 << 30))
            })
            .expect("uncapped override plan");
            assert_eq!(plan_uncap.stream_budget, None, "{val}");
            assert!(!plan_uncap.auto_stream_budget, "{val}");
        }

        // `--stream-budget title` parses as `Some(0)` (explicit uncapped).
        let TestCmd::Play(title_args) = TestCli::parse_from([
            "MiniXS",
            "play",
            "title.exe",
            "--stream-budget",
            "title",
        ])
        .cmd;
        assert_eq!(title_args.stream_budget, Some(0));

        // VICTORY_STREAM_BUDGET also translates and overrides auto-preset.
        let mut vic_env = BTreeMap::new();
        vic_env.insert("VICTORY_STREAM_BUDGET".to_owned(), "1800".to_owned());
        let plan_vic = build_play_plan_with_vram(&base_args(), &vic_env, |_| {
            Some(("RTX 4060 8GB".to_owned(), 8u64 << 30))
        })
        .expect("victory env override plan");
        assert_eq!(plan_vic.stream_budget, Some(1800));

        // LARP_ADAPTER is forwarded to the DXGI query closure when auto-selecting.
        let mut adapter_env = BTreeMap::new();
        adapter_env.insert("VICTORY_ADAPTER".to_owned(), "RTX 4060".to_owned());
        let plan_adapter = build_play_plan_with_vram(&base_args(), &adapter_env, |spec| {
            assert_eq!(spec, Some("RTX 4060"));
            Some(("NVIDIA GeForce RTX 4060".to_owned(), 8u64 << 30))
        })
        .expect("adapter forwarded plan");
        assert_eq!(
            plan_adapter.stream_budget,
            auto_stream_budget_for_vram_rt_res(8u64 << 30, true, None)
        );
        assert!(plan_adapter.auto_stream_budget);
    }

    #[test]
    fn audio_and_fsr_victory_env_mappings_populate_larp_vars() {
        let mut base = BTreeMap::new();
        base.insert("VICTORY_AUDIO_OFFLOAD".into(), "0".into());
        base.insert("VICTORY_APU_THREADS".into(), "6".into());
        base.insert("VICTORY_DSP_THREADS".into(), "4".into());
        base.insert("VICTORY_DSP_CONVOLVE".into(), "0".into());
        base.insert("VICTORY_DSP_GAIN".into(), "0.75".into());
        base.insert("VICTORY_FSR_VERSION".into(), "3".into());
        // Explicit LARP_* takes precedence over VICTORY_*.
        base.insert("LARP_DSP_GAIN".into(), "0.5".into());

        let plan = build_play_plan(&base_args(), &base).expect("plan");
        assert_eq!(plan.updates.get("LARP_AUDIO_OFFLOAD").map(String::as_str), Some("0"));
        assert_eq!(plan.updates.get("LARP_APU_THREADS").map(String::as_str), Some("6"));
        assert_eq!(plan.updates.get("LARP_DSP_THREADS").map(String::as_str), Some("4"));
        assert_eq!(plan.updates.get("LARP_DSP_CONVOLVE").map(String::as_str), Some("0"));
        assert_eq!(plan.updates.get("LARP_FSR_VERSION").map(String::as_str), Some("3"));
        assert!(!plan.updates.contains_key("LARP_DSP_GAIN"));
    }

    #[test]
    fn victory_mnk_sets_controls_and_prompts_without_overriding_explicit_larp() {
        let mut on = BTreeMap::new();
        on.insert("VICTORY_MNK".into(), "1".into());
        let out_on = translate_victory_vars(&on);
        assert_eq!(out_on.get("LARP_CONTROLS").map(String::as_str), Some("mnk"));
        assert_eq!(out_on.get("LARP_PROMPTS").map(String::as_str), Some("keys"));

        // `0` and unset leave `LARP_CONTROLS` and `LARP_PROMPTS` untouched.
        let mut off = BTreeMap::new();
        off.insert("VICTORY_MNK".into(), "0".into());
        let out_off = translate_victory_vars(&off);
        assert!(!out_off.contains_key("LARP_CONTROLS"));
        assert!(!out_off.contains_key("LARP_PROMPTS"));

        let out_unset = translate_victory_vars(&BTreeMap::new());
        assert!(!out_unset.contains_key("LARP_CONTROLS"));
        assert!(!out_unset.contains_key("LARP_PROMPTS"));

        // Explicit `LARP_CONTROLS` / `LARP_PROMPTS` take precedence over `VICTORY_MNK=1`.
        let mut explicit = BTreeMap::new();
        explicit.insert("VICTORY_MNK".into(), "1".into());
        explicit.insert("LARP_CONTROLS".into(), "pad".into());
        explicit.insert("LARP_PROMPTS".into(), "xbox".into());
        let out_explicit = translate_victory_vars(&explicit);
        assert!(!out_explicit.contains_key("LARP_CONTROLS"));
        assert!(!out_explicit.contains_key("LARP_PROMPTS"));
    }

    #[test]
    fn dlss_quality_preserves_victory_fsr_upscaler_while_setting_scale() {
        let TestCmd::Play(args) = TestCli::parse_from([
            "MiniXS",
            "play",
            "title.exe",
            "--dlss",
            "quality",
            "--set",
            "VICTORY_UPSCALER=6",
        ])
        .cmd;
        let plan = build_play_plan(&args, &BTreeMap::new()).expect("plan");
        assert_eq!(plan.updates.get("LARP_UPSCALER").map(String::as_str), Some("fsr"));
        assert_eq!(
            plan.updates.get("LARP_UPSCALER_SCALE").map(String::as_str),
            Some("0.6667")
        );
    }

    #[test]
    fn resolution_pixels_and_continuous_physics_scale_smoothly_across_resolutions() {
        assert_eq!(parse_resolution_pixels("3840x2160"), Some(8_294_400));
        assert_eq!(parse_resolution_pixels(" 5120X1440 "), Some(7_372_800));
        assert_eq!(parse_resolution_pixels("2560x1440"), Some(3_686_400));
        assert_eq!(parse_resolution_pixels("3440x1440"), Some(4_953_600));
        assert_eq!(parse_resolution_pixels("1920x1080"), Some(2_073_600));
        assert_eq!(parse_resolution_pixels("0x1080"), None);
        assert_eq!(parse_resolution_pixels("4k"), None);

        let px_4k = Some(3840 * 2160);
        let px_5120x1440 = Some(5120 * 1440);
        let px_1440p = Some(2560 * 1440);
        let px_3440x1440 = Some(3440 * 1440);
        let px_1080p = Some(1920 * 1080);

        for vram in [6u64 << 30, 8u64 << 30, 10u64 << 30, 12u64 << 30] {
            let b_1080 = auto_stream_budget_for_vram_rt_res(vram, false, px_1080p).unwrap();
            let b_none = auto_stream_budget_for_vram_rt_res(vram, false, None).unwrap();
            let b_1440 = auto_stream_budget_for_vram_rt_res(vram, false, px_1440p).unwrap();
            let b_uw1440 = auto_stream_budget_for_vram_rt_res(vram, false, px_3440x1440).unwrap();
            let b_5120 = auto_stream_budget_for_vram_rt_res(vram, false, px_5120x1440).unwrap();
            let b_4k = auto_stream_budget_for_vram_rt_res(vram, false, px_4k).unwrap();
            assert_eq!(b_1080, b_none);
            assert!(b_1080 >= b_1440 && b_1440 >= b_uw1440 && b_uw1440 >= b_5120 && b_5120 >= b_4k);
            assert!(b_4k >= 1024);
        }

        // Exact check on 12 GB startup estimate (`12 GiB * 85% = 10444.8 MiB`) @ 4K RT on vs off:
        let est_12_4k_on = auto_stream_budget_for_vram_rt_res(12u64 << 30, true, px_4k).unwrap();
        let est_12_4k_off = auto_stream_budget_for_vram_rt_res(12u64 << 30, false, px_4k).unwrap();
        assert_eq!(est_12_4k_on, 4437);
        assert_eq!(est_12_4k_off, 4761);
    }

    #[test]
    fn play_plan_resolves_4k_and_1440p_auto_stream_budget_without_overriding_explicit() {
        let vram_8gb = |_: Option<&str>| Some(("RTX 4060 Ti 8GB".to_owned(), 8u64 << 30));
        let vram_12gb = |_: Option<&str>| Some(("RTX 3080 Ti 12GB".to_owned(), 12u64 << 30));
        let base = BTreeMap::new();

        // Stock zero-flag 4K play run on 12 GB GPU -> ~4437 MB (RT on) / ~4761 MB (RT off) startup estimate
        let TestCmd::Play(args_12gb_4k) =
            TestCli::parse_from(["MiniXS", "play", "title.exe", "--res", "4k", "--dlss", "quality"])
                .cmd;
        let plan_12gb_4k = build_play_plan_with_vram(&args_12gb_4k, &base, vram_12gb).expect("12GB 4K plan");
        assert_eq!(
            plan_12gb_4k.stream_budget,
            auto_stream_budget_for_vram_rt_res(12u64 << 30, true, Some(3840 * 2160))
        );
        assert!(plan_12gb_4k.auto_stream_budget);
        assert!(
            plan_12gb_4k
                .vram_preset_note
                .as_deref()
                .is_some_and(|n| n.contains("3840x2160") && n.contains("live DXGI"))
        );
        let mut rt_off_env = BTreeMap::new();
        rt_off_env.insert("LARP_HW_RT".to_owned(), "0".to_owned());
        let plan_12gb_4k_rt_off =
            build_play_plan_with_vram(&args_12gb_4k, &rt_off_env, vram_12gb).expect("12GB 4K RT off plan");
        assert_eq!(
            plan_12gb_4k_rt_off.stream_budget,
            auto_stream_budget_for_vram_rt_res(12u64 << 30, false, Some(3840 * 2160))
        );
        assert!(plan_12gb_4k_rt_off.auto_stream_budget);

        // Stock zero-flag 4K & 1440p & 5120x1440 play runs on 8 GB GPU scale continuously
        let TestCmd::Play(args_4k) =
            TestCli::parse_from(["MiniXS", "play", "title.exe", "--res", "4k", "--dlss", "quality"])
                .cmd;
        let plan_4k = build_play_plan_with_vram(&args_4k, &base, vram_8gb).expect("4K plan");
        assert_eq!(
            plan_4k.stream_budget,
            auto_stream_budget_for_vram_rt_res(8u64 << 30, true, Some(3840 * 2160))
        );
        assert!(plan_4k.auto_stream_budget);

        let TestCmd::Play(args_1440) =
            TestCli::parse_from(["MiniXS", "play", "title.exe", "--res", "1440p"]).cmd;
        let plan_1440 = build_play_plan_with_vram(&args_1440, &base, vram_8gb).expect("1440p plan");
        assert_eq!(
            plan_1440.stream_budget,
            auto_stream_budget_for_vram_rt_res(8u64 << 30, true, Some(2560 * 1440))
        );
        assert!(plan_1440.auto_stream_budget);
        // 4K RT-On on an 8 GB startup estimate resolves cleanly via the continuous formula
        // (1930 MiB startup, refining to ~2087 MiB on live DXGI) so it stays above the
        // 1800 MiB starvation floor without spilling over an 8 GB DXGI budget.
        assert!(plan_1440.stream_budget > plan_4k.stream_budget);
        assert_eq!(plan_4k.stream_budget, Some(1930));

        let TestCmd::Play(args_uw) = TestCli::parse_from([
            "MiniXS",
            "play",
            "title.exe",
            "--set",
            "LARP_RESOLUTION=5120x1440",
        ])
        .cmd;
        let plan_uw = build_play_plan_with_vram(&args_uw, &base, vram_8gb).expect("5120x1440 plan");
        assert_eq!(
            plan_uw.stream_budget,
            auto_stream_budget_for_vram_rt_res(8u64 << 30, true, Some(5120 * 1440))
        );
        assert!(plan_uw.auto_stream_budget);

        // Explicit --stream-budget 2500 on 4K -> preserved (auto=false)
        let TestCmd::Play(args_explicit) = TestCli::parse_from([
            "MiniXS",
            "play",
            "title.exe",
            "--res",
            "4k",
            "--stream-budget",
            "2500",
        ])
        .cmd;
        // The card is asked only for a note, should 2500 be above its 4K preset.
        let plan_explicit = build_play_plan_with_vram(&args_explicit, &base, vram_8gb).expect("explicit plan");
        assert_eq!(plan_explicit.stream_budget, Some(2500));
        assert!(!plan_explicit.auto_stream_budget);
        let preset_8gb_4k = auto_stream_budget_for_vram_rt_res(8u64 << 30, true, Some(3840 * 2160));
        assert_eq!(plan_explicit.vram_preset_note.is_some(), preset_8gb_4k.is_some_and(|p| 2500 > p));

        // Explicit --stream-budget title / LARP_STREAM_BUDGET=0 on 4K -> uncapped (auto=false)
        let TestCmd::Play(args_title) = TestCli::parse_from([
            "MiniXS",
            "play",
            "title.exe",
            "--res",
            "4k",
            "--stream-budget",
            "title",
        ])
        .cmd;
        let plan_title = build_play_plan_with_vram(&args_title, &base, |_| {
            panic!("explicit --stream-budget title must skip VRAM probe")
        })
        .expect("title plan");
        assert_eq!(plan_title.stream_budget, None);
        assert!(!plan_title.auto_stream_budget);
    }

    #[test]
    fn preferred_adapter_vram_picks_discrete_gpu_over_igpu_and_skips_software() {
        let hybrid = vec![
            ("Intel(R) UHD Graphics".to_owned(), 128u64 << 20, false),
            (
                "NVIDIA GeForce RTX 3050 6GB Laptop GPU".to_owned(),
                6001u64 << 20,
                false,
            ),
            ("Microsoft Basic Render Driver".to_owned(), 0, true),
        ];
        assert_eq!(
            pick_preferred_adapter_vram(&hybrid),
            Some((
                "NVIDIA GeForce RTX 3050 6GB Laptop GPU".to_owned(),
                6001u64 << 20
            ))
        );

        let sw_only = vec![("Microsoft Basic Render Driver".to_owned(), 0, true)];
        assert_eq!(
            pick_preferred_adapter_vram(&sw_only),
            Some(("Microsoft Basic Render Driver".to_owned(), 0))
        );

        assert_eq!(pick_preferred_adapter_vram(&[]), None);
    }

    #[test]
    fn unique_play_log_retries_with_suffix_on_already_exists() {
        let ts = LocalTimestamp {
            year: 2026,
            month: 12,
            day: 9,
            hour: 16,
            minute: 27,
            second: 3,
        };
        let mut attempts = Vec::new();
        let chosen = open_unique_play_log_with(Path::new("logs"), ts, |p| {
            attempts.push(p.file_name().unwrap().to_string_lossy().into_owned());
            if attempts.len() < 3 {
                Err(std::io::Error::new(std::io::ErrorKind::AlreadyExists, "exists"))
            } else {
                Ok(())
            }
        })
        .unwrap();
        assert_eq!(
            attempts,
            [
                "minixs-play-20261209-162703.log",
                "minixs-play-20261209-162703-2.log",
                "minixs-play-20261209-162703-3.log",
            ]
        );
        assert_eq!(chosen, Path::new("logs").join("minixs-play-20261209-162703-3.log"));
    }

    #[test]
    fn unique_play_log_real_filesystem_does_not_clobber_and_rejects_file_dir() {
        let ts = LocalTimestamp {
            year: 2026,
            month: 12,
            day: 9,
            hour: 16,
            minute: 27,
            second: 4,
        };
        let base = std::env::temp_dir().join(format!(
            "minixs-play-log-test-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        let first_path = base.join(format_play_log_filename(ts));
        std::fs::write(&first_path, "existing-session-log\n").unwrap();

        let second = open_unique_play_log(&base, ts).unwrap();
        assert_eq!(second, base.join("minixs-play-20261209-162704-2.log"));
        assert_eq!(std::fs::read_to_string(&first_path).unwrap(), "existing-session-log\n");

        let third = open_unique_play_log(&base, ts).unwrap();
        assert_eq!(third, base.join("minixs-play-20261209-162704-3.log"));
        assert!(second.exists() && third.exists());

        // If `log_dir` or an ancestor is a regular file, `create_dir_all` must fail
        // immediately with a clear diagnostic naming the blocking file, while
        // `open_play_log_with_fallback` recovers cleanly into the fallback dir.
        let file_as_dir = base.join("not-a-dir");
        std::fs::write(&file_as_dir, "blocker").unwrap();
        let err = open_unique_play_log(&file_as_dir, ts).unwrap_err();
        assert!(err.to_string().contains("exists as a file"), "unexpected err: {err}");
        let nested_under_file = file_as_dir.join("logs");
        let nested_err = open_unique_play_log(&nested_under_file, ts).unwrap_err();
        assert!(
            nested_err.to_string().contains(&file_as_dir.display().to_string()),
            "missing blocking ancestor path in err: {nested_err}"
        );

        let fallback_dir = base.join("fallback-logs");
        let (recovered, note) = open_play_log_with_fallback(&file_as_dir, &fallback_dir, ts).unwrap();
        assert!(recovered.starts_with(&fallback_dir));
        assert!(recovered.exists());
        assert!(note.as_deref().is_some_and(|n| n.contains("using fallback") && n.contains("exists as a file")));

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn build_stamp_uses_dynamic_version_without_double_v() {
        let stamp = build_stamp();
        assert!(stamp.starts_with("MiniXS v"), "unexpected stamp: {stamp}");
        assert!(!stamp.starts_with("MiniXS vv"), "double v prefix: {stamp}");
        assert!(stamp.contains(env!("MINIXS_VERSION")), "missing version: {stamp}");
        assert!(stamp.contains(env!("MINIXS_GIT_SHA")), "missing sha: {stamp}");
    }

    #[test]
    fn play_plan_enables_launcher_sync_by_default_and_respects_explicit_opt_out() {
        let plan = build_play_plan_with_vram(&base_args(), &BTreeMap::new(), |_| None).expect("plan");
        assert_eq!(
            plan.updates.get("LARP_LAUNCHER_SYNC").map(String::as_str),
            Some("1")
        );

        let mut env_off = BTreeMap::new();
        env_off.insert("LARP_LAUNCHER_SYNC".to_owned(), "0".to_owned());
        let plan_env_off = build_play_plan_with_vram(&base_args(), &env_off, |_| None).expect("plan");
        assert!(!plan_env_off.updates.contains_key("LARP_LAUNCHER_SYNC"));

        let mut args_off = base_args();
        args_off.sets = vec!["LARP_LAUNCHER_SYNC=0".to_owned()];
        let plan_set_off = build_play_plan_with_vram(&args_off, &BTreeMap::new(), |_| None).expect("plan");
        assert_eq!(
            plan_set_off.updates.get("LARP_LAUNCHER_SYNC").map(String::as_str),
            Some("0")
        );
    }
}
