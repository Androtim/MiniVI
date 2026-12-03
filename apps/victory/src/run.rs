use std::path::Path;

use anyhow::{Context, Result};

use crate::{Console, Unimplemented};

#[path = "native_1440p.rs"]
mod native_1440p;

#[cfg(any(windows, test))]
const SKIP_CPU_CHECK_ENV: &str = "VICTORY_SKIP_CPU_CHECK";

#[cfg(any(windows, test))]
fn skip_cpu_check(value: Option<&str>) -> bool {
    value == Some("1")
}

#[cfg(any(windows, test))]
fn check_cpu_features_with(has_avx2: bool, skip_env: Option<&str>) -> Result<()> {
    if has_avx2 || skip_cpu_check(skip_env) {
        return Ok(());
    }
    anyhow::bail!(
        "this CPU does not support AVX2, which Xbox Series titles require; \
         set {SKIP_CPU_CHECK_ENV}=1 to bypass this check (for example under CPU emulation such as Intel SDE)"
    );
}

/// Pre-flight check before executing title code: Xbox Series binaries are
/// compiled for Zen 2 and require AVX2.
#[cfg(windows)]
fn check_cpu_features() -> Result<()> {
    #[cfg(target_arch = "x86_64")]
    let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx2 = true;
    let skip = std::env::var(SKIP_CPU_CHECK_ENV).ok();
    check_cpu_features_with(has_avx2, skip.as_deref())
}

/// The executable a run was pointed at: the file itself, or, given a folder, the one
/// executable in it (of several, the one whose name begins with `game`).
/// What to tell when the executable is not the retail build that the 1440p
/// and DLSS patches know: often it is that build, changed in place by
/// another tool (an FPS unlock changed 6 bytes and kept the stock file as
/// `.exe.bak`: issue #6 of the public repository). A file beside it whose
/// name begins as the executable's, of the same size, that hashes to the
/// retail build is named.
fn changed_copy(exe: &Path) -> String {
    let len = std::fs::metadata(exe).map_or(0, |m| m.len());
    let stem = exe.file_stem().and_then(|s| s.to_str()).unwrap_or_default().to_ascii_lowercase();
    let stock = exe
        .parent()
        .and_then(|dir| std::fs::read_dir(dir).ok())
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.path())
        .filter(|p| {
            p.as_path() != exe
                && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.to_ascii_lowercase().starts_with(&stem))
                && std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() == len)
        })
        .find(|p| std::fs::read(p).is_ok_and(|bytes| blake3::hash(&bytes).to_hex().as_str() == native_1440p::RETAIL_BUILD));
    match stock {
        Some(stock) => format!(
            "{} is not the unchanged retail executable: it was changed in place (for example by an FPS patch). The unchanged one is {}: copy it back over the changed one, or choose the 1080p class or DLSS off. (For more than 30 fps use the launcher's frame-rate setting.)",
            exe.display(),
            stock.display()
        ),
        None => format!(
            "{} is not the unchanged retail executable of the supported retail build (another build, or changed in place, for example by an FPS patch). 1440p output and DLSS need the unchanged file: restore it, or choose the 1080p class or DLSS off.",
            exe.display()
        ),
    }
}

fn decode_xml_entities(raw: &str) -> String {
    [("&lt;", "<"), ("&gt;", ">"), ("&quot;", "\""), ("&apos;", "'"), ("&amp;", "&")]
        .iter()
        .fold(raw.to_owned(), |acc, (entity, ch)| acc.replace(entity, ch))
}

/// Extracts the first safe relative `<Executable Name="..."/>` value from a GDK
/// `MicrosoftGame.config` manifest (ignoring XML comments and rejecting
/// empty, rooted, or parent-traversing paths).
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) fn manifest_executable(text: &str) -> Option<String> {
    let mut rest = text;
    while let Some(open) = rest.find('<') {
        rest = &rest[open..];
        if rest.starts_with("<!--") {
            let end = rest.find("-->")?;
            rest = &rest[end + 3..];
            continue;
        }
        if rest.starts_with("<![CDATA[") {
            let end = rest.find("]]>")?;
            rest = &rest[end + 3..];
            continue;
        }
        let mut quote = None;
        let mut end = None;
        for (at, c) in rest.char_indices() {
            match (quote, c) {
                (None, '"' | '\'') => quote = Some(c),
                (Some(q), _) if c == q => quote = None,
                (None, '>') => {
                    end = Some(at + 1);
                    break;
                }
                _ => {}
            }
        }
        let end = end?;
        let tag = &rest[1..end - 1];
        rest = &rest[end..];
        if tag.starts_with(['!', '?', '/']) {
            continue;
        }
        let tag_body = tag.trim_end_matches('/').trim();
        let mut parts = tag_body.splitn(2, char::is_whitespace);
        let name = parts.next().unwrap_or("");
        if !name.eq_ignore_ascii_case("Executable") {
            continue;
        }
        let attrs = parts.next().unwrap_or("");
        let mut cursor = attrs;
        while !cursor.is_empty() {
            cursor = cursor.trim_start();
            let Some(eq) = cursor.find('=') else {
                break;
            };
            let attr_name = cursor[..eq].trim();
            let after_eq = cursor[eq + 1..].trim_start();
            let Some(q) = after_eq.chars().next().filter(|&c| c == '"' || c == '\'') else {
                break;
            };
            let val_rest = &after_eq[q.len_utf8()..];
            let Some(val_end) = val_rest.find(q) else {
                break;
            };
            let raw_val = &val_rest[..val_end];
            cursor = &val_rest[val_end + q.len_utf8()..];
            if !attr_name.eq_ignore_ascii_case("Name") {
                continue;
            }
            let decoded = decode_xml_entities(raw_val.trim());
            let rel = decoded.replace('\\', "/");
            if rel.is_empty() {
                continue;
            }
            let rel_path = Path::new(&rel);
            let safe = !rel_path.is_absolute()
                && rel_path.components().all(|c| {
                    matches!(c, std::path::Component::Normal(_) | std::path::Component::CurDir)
                });
            if safe {
                return Some(rel);
            }
        }
    }
    None
}

fn is_runner_exe(path: &Path, self_exe: Option<&Path>) -> bool {
    if let Some(self_path) = self_exe {
        if path == self_path {
            return true;
        }
        if let (Ok(a), Ok(b)) = (std::fs::canonicalize(path), std::fs::canonicalize(self_path))
            && a == b
        {
            return true;
        }
        if let (Some(an), Some(bn)) = (path.file_name(), self_path.file_name())
            && an.to_string_lossy().eq_ignore_ascii_case(&bn.to_string_lossy())
        {
            return true;
        }
    }
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "minivi.exe" | "minivi_sm.exe" | "victory.exe" | "victory_sm.exe"
    ) || (lower.ends_with(".exe")
        && (lower.starts_with("victory-") || lower.starts_with("minivi-")))
}

/// Resolves a GDK title executable inside `dir`: prefers `<Executable Name="..."/>`
/// in `MicrosoftGame.config`, otherwise falls back to a single non-runner `.exe`.
pub(crate) fn discover_title_exe(dir: &Path, self_exe: Option<&Path>) -> Option<std::path::PathBuf> {
    if let Ok(manifest) = std::fs::read_to_string(dir.join("MicrosoftGame.config"))
        && let Some(rel) = manifest_executable(&manifest)
    {
        let candidate = dir.join(&rel);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    let mut exes: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_file()
                && p.extension().is_some_and(|x| x.eq_ignore_ascii_case("exe"))
                && !is_runner_exe(p, self_exe)
        })
        .collect();
    exes.sort();
    if exes.len() == 1 {
        return exes.into_iter().next();
    }
    None
}

fn title_executable(given: &Path) -> Result<std::path::PathBuf> {
    if !given.is_dir() {
        anyhow::ensure!(
            given.exists(),
            "{} does not exist: pass the title executable path or a GDK title folder containing MicrosoftGame.config",
            given.display()
        );
        return Ok(given.to_path_buf());
    }
    let self_exe = std::env::current_exe().ok();
    if let Some(found) = discover_title_exe(given, self_exe.as_deref()) {
        return Ok(found);
    }
    anyhow::bail!(
        "{} does not uniquely identify a title executable via MicrosoftGame.config or a single executable: pass `-Exe <path>` / the full executable path explicitly",
        given.display()
    )
}

/// The output the title's FidelityFX path scales its scene from without the
/// 1440p patch: the Series S picture, 1920x1080; on Series X the display mode
/// reported to it (`VICTORY_DISPLAY_MODE`, else 3840x2160).
#[cfg(windows)]
fn title_output(console: Console) -> [u32; 2] {
    if matches!(console, Console::SeriesS) {
        return [1920, 1080];
    }
    std::env::var("VICTORY_DISPLAY_MODE")
        .ok()
        .and_then(|v| {
            let (w, h) = v.trim().split_once(['x', 'X'])?;
            Some([w.trim().parse().ok()?, h.trim().parse().ok()?])
        })
        .unwrap_or([3840, 2160])
}

#[cfg(windows)]
pub fn run(
    exe: &Path,
    unimplemented: Unimplemented,
    strict: bool,
    execute: bool,
    console: Console,
) -> Result<()> {
    use std::sync::Arc;
    use victory_hle::{HleResolver, HostPolicy};
    use victory_loader::{BindReport, UnimplementedPolicy, WithTitleDlls};

    if execute {
        check_cpu_features()?;
    }
    // A title that relaunched itself: the old process must be gone first.
    victory_hle::modules::lifecycle::wait_for_previous();
    let cfg = victory_core::Config::load()?;
    // DLSS and frame generation (`VICTORY_DLSS`, `VICTORY_FRAMEGEN`): Streamline
    // is loaded before anything of the title or the host GPU, and fails soft;
    // only if it offers one of them does the title render through its
    // FidelityFX path, which DLSS takes over (`native_1440p::prepare_upscaler`).
    let mut asked = victory_hle::streamline::Asked::from_env().map_err(anyhow::Error::msg)?;
    asked.series_s = matches!(console, Console::SeriesS);
    let available = victory_hle::streamline::init(&asked);
    // `VICTORY_FSR_PATH=1`: the title's FidelityFX path at VICTORY_DLSS_MODE's
    // scale with its own FidelityFX upscaling (no Streamline): DLSS's
    // comparison, and on Series X what that path alone looks like.
    let fsr_path = std::env::var_os("VICTORY_FSR_PATH").is_some_and(|v| v == "1");
    // (FSR 3 frame generation reads the upscaling's inputs as DLSS Frame
    // Generation does: the title renders through its FidelityFX path too.)
    let upscaler = (available.dlss || available.framegen || available.fsr_framegen || fsr_path).then_some(asked.mode);
    // What this card does for frame generation (also on the picture for the first seconds).
    for (i, line) in victory_hle::streamline::notice_at_start().iter().enumerate() {
        println!("{}{line}", if i == 0 { "frame gen      " } else { "               " });
    }
    if fsr_path && !asked.any() {
        println!("upscaling      the title's own FidelityFX at the {} scale (VICTORY_FSR_PATH=1)", asked.mode.name());
    }
    if asked.any() {
        println!(
            "upscaling      DLSS {}, frame generation {}{}",
            if available.dlss { "on" } else if asked.dlss { "asked, not available" } else { "off" },
            if available.framegen { "on" } else if asked.framegen { "asked, not available" } else { "off" },
            upscaler.map(|m| format!(", scene at the {} scale ({})", m.name(), m.scale())).unwrap_or_default()
        );
    }
    // A folder in place of the executable: the title's executable in it (reading a folder
    // as a file fails with "Access is denied", which says nothing of the mistake).
    let found = title_executable(exe)?;
    let exe = found.as_path();
    let original = std::fs::read(exe).with_context(|| format!("reading {}", exe.display()))?;
    let mut prepared = victory_loader::prepare(&original)?;
    let hash = prepared.original_hash.to_hex();
    match victory_game::identify(&hash) {
        Some(build) => println!("build          {} ({hash})", build.label),
        None => println!("build          unknown ({hash})"),
    }

    // A 1440p output instead of the Series X's 4K one (`native_1440p`): the
    // patched image goes to a folder of its own, beside the stock one.
    let render_1080p = std::env::var("VICTORY_RENDER_1080P").as_deref() == Ok("1");
    let native_1440p = render_1080p || std::env::var("VICTORY_NATIVE_1440P").as_deref() == Ok("1");
    let images = if native_1440p {
        anyhow::ensure!(matches!(console, Console::SeriesX), "1440p output needs the Series X profile");
        if upscaler.is_some() && render_1080p {
            println!("display        VICTORY_RENDER_1080P is left out: VICTORY_DLSS_MODE sets the scene's size");
        }
        let (w, h) = native_1440p::prepare(&mut prepared, render_1080p && upscaler.is_none())
            .map_err(|e| if victory_game::identify(&hash).is_some() { e } else { e.context(changed_copy(exe)) })?;
        // SAFETY: nothing else runs yet; the title and the display mode list
        // read these later.
        unsafe {
            std::env::set_var("VICTORY_DISPLAY_MODE", format!("{}x{}", native_1440p::WIDTH, native_1440p::HEIGHT));
            std::env::set_var("VICTORY_NATIVE_1440P", "1");
        }
        let output = [native_1440p::WIDTH, native_1440p::HEIGHT];
        match upscaler.map(|mode| (mode, native_1440p::prepare_upscaler(&mut prepared, mode, output))) {
            Some((mode, Ok(()))) => {
                let [rw, rh] = mode.render_size_for(output);
                println!(
                    "display        {}x{} SDR, scene {rw}x{rh} through the title's FidelityFX path ({})",
                    native_1440p::WIDTH,
                    native_1440p::HEIGHT,
                    mode.name()
                );
                cfg.cache_subdir(&format!("images/native-1440p-upscaler-{}-sdr", mode.name()))?
            }
            other => {
                if let Some((_, Err(e))) = other {
                    println!("upscaling      the title's FidelityFX path was not patched in: {e:#}");
                }
                println!("display        {}x{} SDR, scene {w}x{h}", native_1440p::WIDTH, native_1440p::HEIGHT);
                cfg.cache_subdir(if render_1080p { "images/1080p-to-1440p-sdr" } else { "images/native-1440p-sdr" })?
            }
        }
    } else if let Some(mode) = upscaler {
        let output = title_output(console);
        match native_1440p::prepare_upscaler(&mut prepared, mode, output) {
            Ok(()) => {
                let [rw, rh] = mode.render_size_for(output);
                println!(
                    "display        the title's output, scene at {} of it ({rw}x{rh} of {}x{}) through its FidelityFX path ({})",
                    mode.scale_for(output),
                    output[0],
                    output[1],
                    mode.name()
                );
                cfg.cache_subdir(&format!("images/upscaler-{}", mode.name()))?
            }
            Err(e) => {
                println!("upscaling      the title's FidelityFX path was not patched in: {e:#}");
                cfg.cache_subdir("images")?
            }
        }
    } else {
        cfg.cache_subdir("images")?
    };
    victory_hle::modules::d3d12x::use_shader_cache(cfg.cache_subdir("shaders")?);
    let image = victory_loader::load(&prepared, &images)?;
    // The program is mapped from the copy `load` wrote: the file's bytes
    // and their patched copy are not read again, and were held for the
    // whole run (two blocks of 114.7 MB each for the title, in
    // physical memory: run 65's memory map).
    let original_hash = prepared.original_hash;
    let image_name = prepared.file_name();
    drop(prepared);
    drop(original);
    victory_hle::runtime::set_main_image(image.base());
    victory_hle::runtime::set_image_path(image.base(), exe);
    println!(
        "mapped at      {:#x} (preferred {:#x})",
        image.base(),
        image.info().image_base
    );
    let resolver = HleResolver::new(if strict {
        HostPolicy::none()
    } else {
        HostPolicy::default()
    });
    let wanted = |dll: &str| title_dll(&resolver.host, dll);
    let title_dir = exe.parent().unwrap_or(Path::new("."));
    // A missing manifest leaves id 0 and no storage quota.
    let manifest =
        std::fs::read_to_string(title_dir.join("MicrosoftGame.config")).unwrap_or_default();
    let title = victory_hle::runtime::Title::from_manifest(&manifest);
    let storage = cfg.data_subdir(&format!("{:08X}/storage", title.id))?;
    println!(
        "title          {:08X}, storage {} ({} MB)",
        title.id,
        storage.display(),
        title.storage_bytes >> 20
    );
    // The console's fixed drives: the package as `G:`, temporary files `T:`.
    victory_hle::modules::files::mount_at('G', title_dir);
    let temp = cfg.data_subdir(&format!("{:08X}/temp", title.id))?;
    victory_hle::modules::files::mount_at('T', &temp);
    victory_hle::runtime::set_title(victory_hle::runtime::Title { storage, ..title });
    victory_hle::console::set(match console {
        Console::SeriesX => victory_hle::console::Console::SeriesX,
        Console::SeriesS => victory_hle::console::Console::SeriesS,
    });
    println!("console        {}", victory_hle::console::current().name());
    let dlls = victory_loader::load_title_dlls(image.info(), title_dir, &images, &wanted)?;
    for (name, dll) in &dlls {
        println!("title dll      {name} at {:#x}", dll.base());
        victory_hle::runtime::set_image_path(dll.base(), &title_dir.join(name));
    }
    let imported: Vec<&str> = image
        .info()
        .imports
        .iter()
        .map(|m| m.dll.as_str())
        .collect();
    let mapped: Vec<&str> = dlls.iter().map(|(name, _)| name.as_str()).collect();
    let absent = absent_title_dlls(&imported, &mapped, &wanted);
    if !absent.is_empty() {
        let message = format!(
            "{} not in {}, and neither the host nor VIctory provides {}: the package is \
             incomplete; copy every file of the package next to the executable",
            absent.join(", "),
            title_dir.display(),
            if absent.len() == 1 { "it" } else { "them" },
        );
        println!("missing dlls   {message}");
        // None of their imports can be bound, so the title stops at its first
        // call into one (supported retail build, at +0x2237178 during
        // System Init, #930) with nothing saying why. Stubs only if asked for.
        if execute && matches!(unimplemented, Unimplemented::Trap) {
            anyhow::bail!(
                "the title's own DLLs are missing: {message} (`--unimplemented zero` runs it anyway)"
            );
        }
    }

    let policy = match unimplemented {
        Unimplemented::Trap => UnimplementedPolicy::Trap,
        Unimplemented::Zero => UnimplementedPolicy::ReturnZero,
    };
    let with_dlls = WithTitleDlls {
        inner: &resolver,
        dlls: &dlls,
    };
    // The title's Bink exports go through the movie skipper when
    // VICTORY_SKIP_BINK asks for it (bound as before otherwise); beneath
    // the FidelityFX interposer, which only looks at its own DLL.
    let with_dlls = victory_hle::modules::bink::SkipMovies { inner: &with_dlls };
    let with_dlls = victory_hle::modules::xboxbvh::Interpose { inner: &with_dlls };
    let show = |name: &str, report: BindReport| {
        println!(
            "bound          {name}: {} hle, {} host, {} title, {} missing",
            report.hle,
            report.host,
            report.title,
            report.missing.len()
        );
        for m in &report.missing {
            println!("  missing      {}!{}", m.dll, m.symbol);
        }
    };
    for (name, dll) in &dlls {
        show(name, dll.bind_imports(&with_dlls, policy)?);
    }
    let exe_name = exe.file_name().unwrap_or_default().to_string_lossy();
    // The title's FidelityFX calls go through ours when DLSS or frame
    // generation is on (bound as before otherwise).
    let interposed = victory_hle::modules::fidelityfx::Interpose { inner: &with_dlls };
    show(&exe_name, image.bind_imports(&interposed, policy)?);
    if execute {
        let size = image.info().size_of_image as usize;
        // SAFETY: the image stays mapped, and nothing of it has run yet.
        unsafe { victory_loader::write_sites::apply_asked(&image_name, image.base(), size) };
        #[cfg(windows)]
        {
            // Opt-in or RT-off automatic GI Preset 1 tuning (`VICTORY_RT_PRESET`; `off` disables).
            // SAFETY: the image stays mapped, and nothing of it has run yet.
            if let Some((preset, patched)) =
                unsafe { victory_loader::rt_preset::apply_asked(image.base(), size, &original_hash) }
            {
                println!("rt preset: {} ({patched:?})", preset.name());
            }
        }
    }
    // The frame rate (VICTORY_FRAME_INTERVAL_MS, off without it): our frame
    // clock ticks at that interval (victory-gpu), and the title is given
    // the matching rate in place of its setting's 30 (VICTORY_TITLE_FPS
    // overrides it; `off` leaves the title alone).
    #[cfg(windows)]
    if execute && let Some(ms) = victory_loader::frame_rate::asked_interval_ms() {
        use victory_loader::frame_rate::{Patched, SITES, apply, title_interval_us, title_rate};
        let asked = std::env::var("VICTORY_TITLE_FPS").ok();
        match title_rate(ms, asked.as_deref()) {
            Some(rate) => {
                let size = image.info().size_of_image as usize;
                // SAFETY: the image stays mapped and nothing of it has run yet.
                let done = unsafe { apply(image.base(), size, rate, &SITES) };
                let patched = done.iter().filter(|d| **d == Patched::Done).count();
                println!(
                    "frame rate: our clock {ms} ms; the title's rate {rate} ({patched} of {} reads of its setting patched; it asks for {} us at 60 Hz)",
                    SITES.len(),
                    title_interval_us(rate, false)
                );
            }
            None => println!("frame rate: our clock {ms} ms; the title's own rate (30) left as it is"),
        }
    }
    if !execute {
        println!("not executing (pass --execute to start the title)");
        return Ok(());
    }
    victory_loader::report_crashes();
    victory_loader::log_crashes_to(temp.with_file_name("crashes.log"));
    victory_hle::runtime::use_console_timers();
    #[cfg(feature = "diagnostics")]
    diagnostics(&image, &cfg);
    let late = LateDlls {
        host: resolver.host.clone(),
        title_dir: title_dir.to_owned(),
        cache_dir: images,
        policy,
        mapped: std::sync::Mutex::new(dlls.clone()),
        lock: LoaderLock::default(),
    };
    victory_hle::runtime::set_title_dll_loader(Box::new(move |file| {
        late.load(file, show).map_err(|e| format!("{e:#}"))
    }));
    // SAFETY: imports are bound; from here on we run title code.
    let main = unsafe { Arc::new(image).spawn_main(dlls)? };
    let code = main
        .join()
        .map_err(|_| anyhow::anyhow!("title main thread panicked"))??;
    println!("title exited with {code}");
    Ok(())
}

/// The debugging aids (README): scheduled stack dumps, watched values and
/// memory saved on a crash.
#[cfg(all(windows, feature = "diagnostics"))]
fn diagnostics(image: &victory_loader::LoadedImage, cfg: &victory_core::Config) {
    victory_loader::dump_stacks_on_schedule();
    victory_loader::profile_on_schedule(victory_hle::frame_phase);
    victory_hle::modules::audio::capture::start();
    watch(image.base(), image.info().size_of_image as usize);
    timers(image.base(), image.info().size_of_image as usize);
    poke(image.base(), image.info().size_of_image as usize);
    // Debugging aid: `VICTORY_CRASH_SAVE=<rva>:<len>,...` (hex) writes those
    // title ranges to `crash-<rva>.bin` in the cache dir on a crash.
    let size = image.info().size_of_image as usize;
    let ranges = std::env::var("VICTORY_CRASH_SAVE").unwrap_or_default();
    let hex = |s: &str| usize::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
    victory_loader::save_on_crash(
        ranges
            .split(',')
            .filter_map(|r| r.split_once(':'))
            .filter_map(|(rva, len)| Some((hex(rva)?, hex(len)?)))
            .filter(|&(rva, len)| rva.checked_add(len).is_some_and(|end| end <= size))
            .map(|(rva, len)| {
                let file = cfg.cache_dir.join(format!("crash-{rva:x}.bin"));
                (image.base() + rva, len, file)
            })
            .collect(),
    );
}

/// Debugging aid: `VICTORY_WATCH=<rva>,...` (hex) logs the u32 at each
/// title+rva whenever it changes, polled every 5 ms (an engine's state, say).
#[cfg(all(windows, feature = "diagnostics"))]
fn watch(base: usize, size: usize) {
    let Ok(list) = std::env::var("VICTORY_WATCH") else {
        return;
    };
    let rvas: Vec<usize> = list
        .split(',')
        .filter_map(|r| usize::from_str_radix(r.trim().trim_start_matches("0x"), 16).ok())
        .filter(|&rva| rva + 4 <= size)
        .collect();
    std::thread::spawn(move || {
        let mut seen = vec![None; rvas.len()];
        loop {
            for (&rva, seen) in rvas.iter().zip(&mut seen) {
                // SAFETY: four bytes inside the mapped image, checked above.
                let value = unsafe { ((base + rva) as *const u32).read_volatile() };
                if *seen != Some(value) {
                    eprintln!("VIctory: title+{rva:#x} = {value:#x}");
                    *seen = Some(value);
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    });
}

/// Debugging aid: `VICTORY_TIMER_LOG=1` logs the title's timers once a
/// second (`victory_loader::frame_rate`): its frame time and limiter flag,
/// and each timer's two times, step in seconds and in milliseconds. Whether
/// game time keeps to the wall clock at any frame rate is read from these.
#[cfg(all(windows, feature = "diagnostics"))]
fn timers(base: usize, size: usize) {
    use victory_loader::frame_rate::{FRAME_US, LIMITER_ON, TIMERS};
    if std::env::var("VICTORY_TIMER_LOG").ok().as_deref() != Some("1") {
        return;
    }
    if TIMERS.iter().chain([&FRAME_US, &LIMITER_ON]).any(|&rva| rva + 0x14 > size) {
        return;
    }
    std::thread::spawn(move || {
        let start = std::time::Instant::now();
        let u32_at = |rva: usize| {
            // SAFETY: inside the mapped image (checked above), title data.
            unsafe { ((base + rva) as *const u32).read_volatile() }
        };
        loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
            let timers: Vec<String> = TIMERS
                .iter()
                .map(|&t| {
                    let step = f32::from_bits(u32_at(t + 0xc));
                    format!("{} {} {step:.4} {}", u32_at(t), u32_at(t + 4), u32_at(t + 0x10))
                })
                .collect();
            eprintln!(
                "VIctory: the title's timers at {} ms: frame_us {} limiter {} frames {}; timers (time ms, frames, step s, step ms): {}",
                start.elapsed().as_millis(),
                u32_at(FRAME_US),
                u32_at(LIMITER_ON) & 0xff,
                victory_hle::frames_begun(),
                timers.join(" | ")
            );
        }
    });
}

/// Debugging aid: `VICTORY_POKE=<rva>:<byte>,...` (hex) writes the byte at
/// each title+rva twice a second. A title that ends itself when its main
/// loop has not ticked for a while (the game: 30 s) runs on
/// through slower frames with its tick flag poked. The address must be
/// writable title data.
#[cfg(all(windows, feature = "diagnostics"))]
fn poke(base: usize, size: usize) {
    let Ok(list) = std::env::var("VICTORY_POKE") else {
        return;
    };
    let hex = |s: &str| usize::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
    let pokes: Vec<(usize, u8)> = list
        .split(',')
        .filter_map(|p| p.split_once(':'))
        .filter_map(|(rva, byte)| Some((hex(rva)?, u8::try_from(hex(byte)?).ok()?)))
        .filter(|&(rva, _)| rva < size)
        .collect();
    std::thread::spawn(move || {
        loop {
            for &(rva, byte) in &pokes {
                // SAFETY: a byte inside the mapped image, checked above.
                unsafe { ((base + rva) as *mut u8).write_volatile(byte) };
            }
            std::thread::sleep(std::time::Duration::from_millis(500));
        }
    });
}

/// DLLs the host or our runtime provide are never taken from the title.
#[cfg(windows)]
fn title_dll(host: &victory_hle::HostPolicy, dll: &str) -> bool {
    !host.allows(dll) && !victory_hle::registry().iter().any(|m| m.serves(dll))
}

/// The DLLs among `imported` (the main image's static imports) that must
/// come from the title's folder (`wanted`) but were not mapped from it:
/// none of their imports can be bound. Each named once, case ignored.
#[cfg(any(windows, test))]
fn absent_title_dlls(
    imported: &[&str],
    mapped: &[&str],
    wanted: &dyn Fn(&str) -> bool,
) -> Vec<String> {
    let mut absent: Vec<String> = Vec::new();
    for &dll in imported {
        let known = |list: &[&str]| list.iter().any(|m| m.eq_ignore_ascii_case(dll));
        if wanted(dll) && !known(mapped) && !absent.iter().any(|a| a.eq_ignore_ascii_case(dll)) {
            absent.push(dll.to_owned());
        }
    }
    absent
}

/// Title DLLs the title loads itself (`LoadLibrary`) that nothing imports,
/// e.g. The title's upscaler behind its FidelityFX loader.
#[cfg(windows)]
struct LateDlls {
    host: victory_hle::HostPolicy,
    title_dir: std::path::PathBuf,
    cache_dir: std::path::PathBuf,
    policy: victory_loader::UnimplementedPolicy,
    /// Every title DLL mapped so far, to bind new ones against.
    mapped: std::sync::Mutex<Vec<(String, victory_loader::LoadedImage)>>,
    lock: LoaderLock,
}

#[cfg(windows)]
impl LateDlls {
    /// Every `LoadLibrary` of the title comes here first. Returns a title
    /// image called `file`, mapping it and the title DLLs it needs first,
    /// binding them and running their `DllMain` on the calling thread, as
    /// the Windows loader would; `None` if `file` is no title image.
    fn load(
        &self,
        file: &str,
        show: impl Fn(&str, victory_loader::BindReport),
    ) -> Result<Option<usize>> {
        use victory_hle::runtime::{forget_image, image_named, set_image_path};
        // Waits while another thread initialises a DLL; a `DllMain` that
        // loads another DLL re-enters.
        self.lock.hold(|| {
            if let Some(base) = image_named(file) {
                return Ok(Some(base));
            }
            let (new, bound_err) = {
                let mut mapped = self.mapped.lock().unwrap_or_else(|e| e.into_inner());
                let wanted = |dll: &str| title_dll(&self.host, dll) && image_named(dll).is_none();
                let new = victory_loader::load_title_dll(
                    file,
                    &self.title_dir,
                    &self.cache_dir,
                    &wanted,
                )?;
                let hle = victory_hle::HleResolver::new(self.host.clone());
                let old = victory_loader::WithTitleDlls {
                    inner: &hle,
                    dlls: &mapped,
                };
                let resolver = victory_loader::WithTitleDlls {
                    inner: &old,
                    dlls: &new,
                };
                // As at startup: Bink imports and RT-off `XboxBvhBuilder.dll`
                // stubs apply to DLLs loaded later too.
                let resolver = victory_hle::modules::bink::SkipMovies { inner: &resolver };
                let resolver = victory_hle::modules::xboxbvh::Interpose { inner: &resolver };
                let mut bound_err = None;
                for (name, dll) in &new {
                    println!(
                        "title dll      {name} at {:#x} (loaded by the title)",
                        dll.base()
                    );
                    match dll.bind_imports(&resolver, self.policy) {
                        Ok(report) => {
                            show(name, report);
                            set_image_path(dll.base(), &self.title_dir.join(name));
                        }
                        Err(err) => {
                            bound_err = Some(err);
                            break;
                        }
                    }
                }
                if bound_err.is_none() {
                    // Visible before their `DllMain`s run, which may load more.
                    mapped.extend(new.iter().cloned());
                }
                (new, bound_err)
            };
            if let Some(error) = bound_err {
                for (_, dll) in new {
                    forget_image(dll.base());
                    // SAFETY: never attached, and no title code holds it yet.
                    unsafe { dll.unload() };
                }
                return Err(error);
            }
            let failed = new.iter().enumerate().find_map(|(i, (name, dll))| {
                // SAFETY: bound above, dependencies attached first.
                let attached = unsafe { dll.attach() };
                attached
                    .err()
                    .map(|e| (i, e.context(format!("attaching {name}"))))
            });
            let Some((i, error)) = failed else {
                return Ok(new.last().map(|(_, dll)| dll.base()));
            };
            // As `LoadLibrary` does when a `DllMain` fails: detach what this
            // load attached (the failed one too) and unmap all of it.
            let bases: Vec<_> = new.iter().map(|(_, d)| d.base()).collect();
            self.mapped
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|(_, d)| !bases.contains(&d.base()));
            for (_, done) in new[..=i].iter().rev() {
                // SAFETY: attached (or failing to) on this thread just now.
                unsafe { done.detach() };
            }
            for (_, dll) in new {
                forget_image(dll.base());
                // SAFETY: detached, and no title code holds it yet.
                unsafe { dll.unload() };
            }
            Err(error)
        })
    }
}

/// The Windows loader lock's shape: one thread at a time, re-entered by
/// the thread that holds it.
#[cfg(windows)]
#[derive(Default)]
struct LoaderLock {
    owner: std::sync::Mutex<(Option<std::thread::ThreadId>, usize)>,
    free: std::sync::Condvar,
}

#[cfg(windows)]
impl LoaderLock {
    fn hold<T>(&self, f: impl FnOnce() -> T) -> T {
        struct Guard<'a>(&'a LoaderLock);
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                let mut owner = self.0.owner.lock().unwrap_or_else(|e| e.into_inner());
                owner.1 -= 1;
                if owner.1 == 0 {
                    owner.0 = None;
                    self.0.free.notify_one();
                }
            }
        }

        let me = std::thread::current().id();
        {
            let mut owner = self.owner.lock().unwrap_or_else(|e| e.into_inner());
            while owner.0.is_some_and(|o| o != me) {
                owner = self.free.wait(owner).unwrap_or_else(|e| e.into_inner());
            }
            *owner = (Some(me), owner.1 + 1);
        }
        let _guard = Guard(self);
        f()
    }
}

#[cfg(all(test, windows))]
mod loader_lock_tests {
    use super::LoaderLock;
    use std::panic::AssertUnwindSafe;
    use std::sync::Arc;

    #[test]
    fn reenters_on_same_thread_and_releases_on_panic() {
        let lock = Arc::new(LoaderLock::default());
        let nested = lock.hold(|| lock.hold(|| 42));
        assert_eq!(nested, 42);

        let panicked = std::panic::catch_unwind(AssertUnwindSafe(|| {
            lock.hold(|| panic!("boom inside loader lock"));
        }));
        assert!(panicked.is_err());

        let other = Arc::clone(&lock);
        let acquired = std::thread::spawn(move || other.hold(|| 7)).join().unwrap();
        assert_eq!(acquired, 7);
    }
}

#[cfg(test)]
mod absent_tests {
    use super::absent_title_dlls;

    #[test]
    fn title_dlls_missing_from_the_folder_are_named_once() {
        // The host provides kernel32, our runtime d3d12_xs; the rest are the
        // title's own (#930: the four DLLs beside the executable missing).
        let wanted = |dll: &str| {
            !["KERNEL32.dll", "d3d12_xs.dll"]
                .iter()
                .any(|h| h.eq_ignore_ascii_case(dll))
        };
        let imported = [
            "KERNEL32.dll",
            "d3d12_xs.dll",
            "XboxBvhBuilder.dll",
            "MSVCP140.dll",
            "Bink2Scarlett.dll",
            "xboxbvhbuilder.dll",
        ];
        let mapped = ["msvcp140.dll"];
        assert_eq!(
            absent_title_dlls(&imported, &mapped, &wanted),
            ["XboxBvhBuilder.dll", "Bink2Scarlett.dll"]
        );
    }

    #[test]
    fn a_complete_package_has_nothing_absent() {
        let wanted = |dll: &str| dll.starts_with("Title");
        assert!(absent_title_dlls(&["Title.dll", "Host.dll"], &["TITLE.DLL"], &wanted).is_empty());
        assert!(absent_title_dlls(&[], &[], &wanted).is_empty());
    }
}

#[cfg(all(test, windows))]
mod tests {
    use std::sync::{Arc, Mutex};

    #[test]
    fn loader_lock_is_reentrant_and_exclusive() {
        let lock = Arc::new(super::LoaderLock::default());
        assert_eq!(lock.hold(|| lock.hold(|| 7)), 7);
        let order = Arc::new(Mutex::new(Vec::new()));
        let other = lock.hold(|| {
            let (theirs, their_order) = (lock.clone(), order.clone());
            let other = std::thread::spawn(move || {
                theirs.hold(|| their_order.lock().unwrap().push(2));
            });
            std::thread::sleep(std::time::Duration::from_millis(50));
            order.lock().unwrap().push(1);
            other
        });
        other.join().unwrap();
        assert_eq!(*order.lock().unwrap(), [1, 2]);
    }

    #[test]
    fn cpu_feature_check_matches_host() {
        let skip = std::env::var(super::SKIP_CPU_CHECK_ENV).ok();
        #[cfg(target_arch = "x86_64")]
        let expected_ok =
            std::arch::is_x86_feature_detected!("avx2") || skip.as_deref() == Some("1");
        #[cfg(not(target_arch = "x86_64"))]
        let expected_ok = true;
        assert_eq!(super::check_cpu_features().is_ok(), expected_ok);
    }
}

#[cfg(test)]
mod cpu_check_tests {
    use super::{SKIP_CPU_CHECK_ENV, check_cpu_features_with};

    #[test]
    fn avx2_present_passes() {
        assert!(check_cpu_features_with(true, None).is_ok());
        assert!(check_cpu_features_with(true, Some("0")).is_ok());
        assert!(check_cpu_features_with(true, Some("1")).is_ok());
    }

    #[test]
    fn avx2_missing_fails_with_clear_error() {
        for skip in [None, Some(""), Some("0"), Some("true")] {
            let err = check_cpu_features_with(false, skip).unwrap_err();
            let msg = err.to_string();
            assert!(msg.contains("AVX2"), "unexpected error: {msg}");
            assert!(msg.contains("Xbox Series"), "unexpected error: {msg}");
            assert!(msg.contains(SKIP_CPU_CHECK_ENV), "unexpected error: {msg}");
        }
    }

    #[test]
    fn skip_env_var_bypasses_missing_avx2() {
        assert!(check_cpu_features_with(false, Some("1")).is_ok());
    }
}

#[cfg(test)]
mod discovery_tests {
    use super::{discover_title_exe, manifest_executable};
    use std::path::PathBuf;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(name: &str) -> Self {
            let mut path = std::env::temp_dir();
            path.push(format!("minivi_discovery_{name}_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn manifest_executable_parses_double_and_single_quotes_and_ignores_comments() {
        let double_q = r#"<?xml version="1.0" encoding="utf-8"?>
<Game configVersion="0">
  <!-- <Executable Name="ignored_comment.exe" /> -->
  <ExecutableList>
    <Executable Name="title_app.exe" Id="Title" />
  </ExecutableList>
</Game>"#;
        assert_eq!(manifest_executable(double_q).as_deref(), Some("title_app.exe"));

        let single_q = "<Game><ExecutableList><executable id='a' name='bin\\sample_title.exe'/></ExecutableList></Game>";
        assert_eq!(
            manifest_executable(single_q).as_deref(),
            Some("bin/sample_title.exe")
        );
    }

    #[test]
    fn manifest_executable_rejects_parent_traversal_and_absolute_paths() {
        assert_eq!(
            manifest_executable(r#"<Game><Executable Name="../escape.exe"/></Game>"#),
            None
        );
        assert_eq!(
            manifest_executable(r#"<Game><Executable Name="/abs/title.exe"/></Game>"#),
            None
        );
        assert_eq!(
            manifest_executable(r#"<Game><Executable Name="C:\abs\title.exe"/></Game>"#),
            None
        );
        assert_eq!(
            manifest_executable(r#"<Game><Executable Name=""/></Game>"#),
            None
        );
    }

    #[test]
    fn discover_title_exe_prefers_microsoft_game_config() {
        let dir = TempDir::new("manifest");
        std::fs::write(
            dir.0.join("MicrosoftGame.config"),
            r#"<Game><ExecutableList><Executable Name="alpha_title.exe"/></ExecutableList></Game>"#,
        )
        .unwrap();
        std::fs::write(dir.0.join("alpha_title.exe"), b"").unwrap();
        std::fs::write(dir.0.join("crashpad.exe"), b"").unwrap();
        std::fs::write(dir.0.join("MiniVI.exe"), b"").unwrap();

        let found = discover_title_exe(&dir.0, Some(&dir.0.join("MiniVI.exe")));
        assert_eq!(found, Some(dir.0.join("alpha_title.exe")));
    }

    #[test]
    fn discover_title_exe_falls_back_to_single_non_runner_exe() {
        let dir = TempDir::new("single_fallback");
        std::fs::write(dir.0.join("MiniVI.exe"), b"").unwrap();
        std::fs::write(dir.0.join("victory.exe"), b"").unwrap();
        std::fs::write(dir.0.join("sample_title.exe"), b"").unwrap();

        let found = discover_title_exe(&dir.0, Some(&dir.0.join("MiniVI.exe")));
        assert_eq!(found, Some(dir.0.join("sample_title.exe")));
    }

    #[test]
    fn discover_title_exe_returns_none_when_ambiguous_or_only_runner() {
        let dir_only_runner = TempDir::new("only_runner");
        std::fs::write(dir_only_runner.0.join("MiniVI.exe"), b"").unwrap();
        assert_eq!(
            discover_title_exe(&dir_only_runner.0, Some(&dir_only_runner.0.join("MiniVI.exe"))),
            None
        );

        let dir_ambiguous = TempDir::new("ambiguous");
        std::fs::write(dir_ambiguous.0.join("first.exe"), b"").unwrap();
        std::fs::write(dir_ambiguous.0.join("second.exe"), b"").unwrap();
        assert_eq!(discover_title_exe(&dir_ambiguous.0, None), None);
    }
}

#[cfg(not(windows))]
pub fn run(_: &Path, _: Unimplemented, _: bool, _: bool, _: Console) -> Result<()> {
    anyhow::bail!("running titles requires Windows")
}
