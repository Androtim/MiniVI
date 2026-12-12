use std::path::Path;

use anyhow::{Context, Result};

use crate::{Console, Unimplemented};

pub fn run(
    exe: &Path,
    unimplemented: Unimplemented,
    strict: bool,
    execute: bool,
    console: Option<Console>,
    stream_budget: Option<u64>,
    card_budget: Option<u64>,
    title_args: &[String],
) -> Result<()> {
    use std::sync::Arc;
    use larp_hle::{HleResolver, HostPolicy};
    use larp_loader::{BindReport, UnimplementedPolicy, WithTitleDlls};

    // The low 4 GiB for the title's 32-bit memory, where the host's own
    // memory would fill it (Windows' bottom-up address randomization off):
    // first, before the title's file is read.
    larp_hle::keep_low_memory();
    // A title that relaunched itself: the old process must be gone first.
    larp_hle::modules::lifecycle::wait_for_previous();
    let cfg = larp_core::Config::load()?;
    let original = std::fs::read(exe).with_context(|| format!("reading {}", exe.display()))?;
    let prepared = larp_loader::prepare(&original)?;
    let original_hash = prepared.original_hash;
    let hash = original_hash.to_hex();
    let build = larp_game::identify(&hash);
    match build {
        Some(build) => larp_core::logging::out_line(&format!("build          {} ({hash})", build.label)),
        None => larp_core::logging::out_line(&format!("build          unknown ({hash})")),
    }

    let images = cfg.cache_subdir("images")?;
    larp_hle::modules::d3d12x::use_shader_cache(cfg.cache_subdir("shaders")?);
    let early = larp_game::early_pipelines(&hash);
    if !early.is_empty() {
        let keys: Vec<String> = early
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty() && !line.starts_with('#'))
            .map(str::to_owned)
            .collect();
        if !keys.is_empty() {
            larp_core::logging::out_line(&format!("pipelines      seeded {} early/used keys", keys.len()));
            larp_hle::modules::d3d12x::seed_used_pipelines(keys);
        }
    }
    // Our replacement shaders, before the title starts.
    larp_hle::modules::d3d12x::shader_replace::open().map_err(anyhow::Error::msg)?;
    // DirectStorage's decoded results, beside the translations.
    larp_hle::modules::dstorage::use_cache(cfg.cache_subdir("dstorage")?);
    // Keep an owner in this scope until the watchdog guard has joined its worker.
    let image = Arc::new(larp_loader::load(&prepared, &images)?);
    // The title's watchdog is fed while a draw or dispatch waits for its
    // pipeline (`larp_gpu::pipeline`, "wait for every pipeline").
    if let Some(heartbeat) = larp_loader::watchdog_heartbeat(image.base(), &original_hash) {
        larp_hle::modules::d3d12x::feed_watchdog_at(heartbeat);
    }
    // The program is mapped from the copy `load` wrote: the file's bytes
    // and their patched copy are not read again, and were held for the
    // whole run (two blocks of 114.7 MB each for the title, in
    // physical memory: one run's memory map).
    drop(prepared);
    drop(original);
    larp_hle::runtime::set_main_image(image.base());
    larp_hle::runtime::set_image_path(image.base(), exe);
    larp_hle::modules::kernel::set_title_args(exe, title_args);
    larp_core::logging::out_line(&format!(
        "mapped at      {:#x} (preferred {:#x})",
        image.base(),
        image.info().image_base
    ));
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
    let title = larp_hle::runtime::Title::from_manifest(&manifest);
    let storage = cfg.data_subdir(&format!("{:08X}/storage", title.id))?;
    larp_core::logging::out_line(&format!(
        "title          {:08X}, storage {} ({} MB)",
        title.id,
        storage.display(),
        title.storage_bytes >> 20
    ));
    // The console's fixed drives: the package as `G:`, temporary files `T:`.
    larp_hle::modules::files::mount_at('G', title_dir);
    let temp = cfg.data_subdir(&format!("{:08X}/temp", title.id))?;
    larp_hle::modules::files::mount_at('T', &temp);
    larp_hle::runtime::set_title(larp_hle::runtime::Title { storage, ..title });
    // The command line's console, else the one chosen in the settings menu
    // (kept beside the settings file), else Series X.
    let chosen = larp_hle::settings::chosen_console(&larp_hle::runtime::title().settings_file());
    larp_hle::settings::console_from_command_line(console.is_some());
    let console = console.unwrap_or(if chosen == Some(true) { Console::SeriesS } else { Console::SeriesX });
    larp_hle::console::set(match console {
        Console::SeriesX => larp_hle::console::Console::SeriesX,
        Console::SeriesS => larp_hle::console::Console::SeriesS,
    });
    larp_core::logging::out_line(&format!("console        {}", larp_hle::console::current().name()));
    larp_hle::cardmem::ask(card_budget.map(|mb| mb.saturating_mul(1 << 20)));
    let dlls = larp_loader::load_title_dlls(image.info(), title_dir, &images, &wanted)?;
    for (name, dll) in &dlls {
        larp_core::logging::out_line(&format!("title dll      {name} at {:#x}", dll.base()));
        larp_hle::runtime::set_image_path(dll.base(), &title_dir.join(name));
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
    // LARP_SKIP_BINK / LARP_SKIP_INTRO ask for it (bound as before otherwise).
    let with_dlls = larp_hle::modules::bink::SkipMovies { inner: &with_dlls };
    // Owned: the closure outlives this function's borrows (the title's later `LoadLibrary`).
    let (show_host, show_dir) = (resolver.host.clone(), title_dir.to_path_buf());
    let show = move |name: &str, report: BindReport| {
        let (wanted, title_dir) = (|dll: &str| title_dll(&show_host, dll), show_dir.as_path());
        larp_core::logging::out_line(&format!(
            "bound          {name}: {} hle, {} host, {} title, {} missing",
            report.hle,
            report.host,
            report.title,
            report.missing.len()
        ));
        for m in &report.missing {
            larp_core::logging::out_line(&format!("  missing      {}!{}", m.dll, m.symbol));
        }
        let dlls = report.missing.iter().map(|m| m.dll.as_str());
        // A Windows DLL outside the host policy is no file of the title's.
        let system = std::env::var_os("SystemRoot").map(|root| Path::new(&root).join("System32"));
        let elsewhere = |dll: &str| title_dir.join(dll).is_file() || system.as_ref().is_some_and(|s| s.join(dll).is_file());
        for (dll, imports) in absent_title_dlls(dlls, &wanted, &elsewhere) {
            larp_core::logging::out_line(&format!(
                "title files    incomplete: {dll} is not in {} ({imports} of {name}'s imports are left unbound, \
                 and the title stops at the first it calls); restore the file from the title's own package",
                title_dir.display()
            ));
        }
    };
    for (name, dll) in &dlls {
        show(name, dll.bind_imports(&with_dlls, policy)?);
    }
    let exe_name = exe.file_name().unwrap_or_default().to_string_lossy();
    show(&exe_name, image.bind_imports(&with_dlls, policy)?);
    if !execute {
        println!("not executing (pass --execute to start the title)");
        return Ok(());
    }
    // Native PlayStation button prompts (Cross / Circle / Square / Triangle / L1-R2 / Touchpad)
    // and PC Keyboard key-cap prompts:
    //   LARP_PROMPTS=auto (default): live-switches between KB+M, Xbox, and PlayStation by last input
    //   LARP_PROMPTS=playstation|ps|dualsense: force PlayStation prompts
    //   LARP_PROMPTS=keys|keycaps|keyboard|kb: force PC keyboard key-cap prompts
    //   LARP_PROMPTS=xbox: keep stock Xbox prompts
    {
        use larp_game::prompts::{Style, hook::Mode};
        let prompts_env = std::env::var("LARP_PROMPTS").ok();
        let env_lc = prompts_env.as_deref().map(|s| s.trim().to_ascii_lowercase());
        let mode = match env_lc.as_deref() {
            Some("xbox") => None,
            Some("playstation" | "ps" | "dualsense") => Some(Mode::Fixed(Style::PlayStation)),
            Some("keys" | "keycaps" | "keyboard" | "kb") => Some(Mode::Fixed(Style::KeyCaps)),
            _ => Some(Mode::Dynamic(auto_prompt_style().unwrap_or(Style::Xbox))),
        };
        if let Some(mode) = mode {
            let label = match mode {
                Mode::Dynamic(_) => "auto (live)",
                Mode::Fixed(Style::PlayStation) => "PlayStation symbols",
                Mode::Fixed(Style::KeyCaps) => "Keyboard key caps",
                Mode::Fixed(Style::Xbox) => "Xbox",
            };

            if matches!(mode, Mode::Dynamic(_) | Mode::Fixed(Style::KeyCaps))
                && larp_hle::modules::gameinput::mouse::mnk_enabled()
            {
                larp_game::prompts::use_bound_keys(
                    larp_hle::modules::gameinput::mouse::bound_keys(),
                );
            }

            if let Some(b) = build {
                match unsafe { larp_game::prompts::hook::install(&image, b.key_prompts, mode) } {
                    Ok(()) => larp_core::logging::out_line(&format!("prompts        {label}: hook placed")),
                    Err(refused) => larp_core::logging::out_line(&format!("prompts        {label}: {refused}")),
                }
            }
        }
        larp_hle::modules::gameinput::install_dualsense_triggers();
    }
    // Release DualSense adaptive triggers and stop pad rumble if `run` returns
    // normally or unwinds after startup.
    struct PadReleaseGuard;
    impl Drop for PadReleaseGuard {
        fn drop(&mut self) {
            larp_hle::modules::gameinput::shutdown();
        }
    }
    let _pad_release = PadReleaseGuard;
    // Which processors title threads run on, before anything starts one.
    larp_hle::modules::placement::start();
    // The settings file before the hooks that read it.
    larp_hle::settings::load(larp_hle::runtime::title().settings_file());
    if let Some(res) = larp_hle::settings::requested_resolution() {
        const STOCK_MODES: [(u32, u32); 5] = [
            (1280, 720),
            (1664, 936),
            (1920, 1080),
            (2560, 1440),
            (3840, 2160),
        ];
        let series_s = matches!(console, Console::SeriesS);
        if !STOCK_MODES.contains(&res) {
            // SAFETY: the mapped image is live and no title thread has started.
            unsafe { crate::hooks::ultrawide_output(&hash, image.base(), series_s, res)? };
            let _ = larp_core::NATIVE_OUTPUT.set(res);
            larp_core::logging::out_line(&format!("resolution     native SDR display mode {}x{}", res.0, res.1));
        } else {
            crate::hooks::ui_pool_for_resolution(&hash, image.base(), series_s, res);
        }
    }
    larp_loader::report_crashes();
    larp_loader::log_crashes_to(temp.with_file_name("crashes.log"));
    larp_hle::modules::kernel::report_host_aborts();
    larp_hle::runtime::use_console_timers();
    // Every thread's stack when the title stops for good (the stall observer).
    larp_hle::modules::d3d12x::stacks_at_stall(larp_loader::dump_stacks);
    #[cfg(feature = "diagnostics")]
    diagnostics();
    // Before any hook: it aims the title's instructions at moved arrays, and a detour's copy of some would not follow.
    crate::subrender::recording_threads(&hash, image.base());
    if std::env::var("LARP_HW_RT").as_deref() != Ok("0") {
        bvh_builder(&image, &hash)?;
    } else {
        larp_core::logging::out_line(&format!(
            "ray tracing    disabled (LARP_HW_RT=0; {})",
            larp_gpu::ambient_rt_off_note()
        ));
    }
    crate::hooks::constant_uploads(&hash, image.base());
    crate::hooks::fence_wait(&hash, image.base());
    crate::hooks::audio_mix_unlock(&hash, image.base());
    crate::hooks::capacities(&hash, image.base());
    crate::hooks::range_allocator(&hash, image.base());
    crate::pieces::install(&hash, image.base()).map_err(anyhow::Error::msg)?;
    crate::hooks::stream_pager(&hash, image.base(), stream_budget.map(|mb| mb.saturating_mul(1 << 20))).map_err(anyhow::Error::msg)?;
    crate::mips::install(&hash, image.base()).map_err(anyhow::Error::msg)?;
    crate::hooks::streamed_final(&hash, image.base());
    crate::hooks::render_phases(&hash, image.base());
    crate::hooks::render_phases_create(&hash, image.base());
    crate::hooks::reflex(&hash, image.base());
    crate::hooks::global_tables(&hash, image.base());
    crate::hooks::descriptor_tables(&hash, image.base());
    crate::hooks::wcheap_final(&hash, image.base());
    dlss(&hash, &image)?;
    crate::hooks::view_pool_free(&hash, image.base());
    crate::hooks::stream_band_choice(&hash, image.base());
    crate::hooks::settings(&hash, image.base());
    crate::hooks::first_person(&hash, image.base());
    // The gameplay camera's field of view (F10), before the title runs.
    // SAFETY: the mapped title image; no title thread runs yet.
    unsafe { larp_hle::fov::install(&hash, image.base()) };
    crate::hooks::rain_height_range(&hash, image.base());
    crate::weather::install(&hash, image.base());
    // The mouse on the world map (supported build only), before the title runs.
    // SAFETY: the mapped title image; no title thread runs yet.
    unsafe { larp_hle::mapmouse::install(image.base()) };
    crate::copyback::install(&hash, image.base()).map_err(anyhow::Error::msg)?;
    #[cfg(feature = "diagnostics")]
    crate::hooks::mip_counts(&hash, image.base());
    #[cfg(feature = "diagnostics")]
    crate::hooks::speech(&hash, image.base());
    crate::hooks::video_planes(&hash, image.base());
    crate::heap_events::heap_events(&hash, image.base());
    // Direct 1:1 mouse camera (`LARP_MOUSE_CAMERA=direct`), before the title runs.
    // SAFETY: the mapped title image; no title thread runs yet.
    unsafe { larp_hle::mousehook::install(image.base()) };
    // Keyboard driving and the vehicle camera auto-center switch (both opt-in).
    // SAFETY: the mapped title image; no title thread runs yet.
    unsafe { larp_hle::vehicle::install(&hash, image.base()) };
    // A child entity gone from memory: skipped, not called (supported build).
    // SAFETY: the mapped title image; no title thread runs yet.
    unsafe { larp_hle::crashguard::install(&hash, image.base()) };
    let late = LateDlls {
        host: resolver.host.clone(),
        title_dir: title_dir.to_owned(),
        cache_dir: images,
        policy,
        mapped: std::sync::Mutex::new(dlls.clone()),
        lock: LoaderLock::default(),
    };
    larp_hle::runtime::set_title_dll_loader(Box::new(move |file| {
        late.load(file, &show).map_err(|e| format!("{e:#}"))
    }));
    if std::env::var("LARP_NO_MODS").as_deref() != Ok("1") {
        crate::mods::title_mapped(image.base(), image.info().size_of_image as u64, exe);
    }
    // Start only after setup succeeds, immediately before title code can run.
    // The guard joins its worker before the mapped image is released.
    let _title_watchdog = quiet_title_watchdog(image.base(), &original_hash);
    // SAFETY: imports are bound; from here on we run title code.
    let main = unsafe { image.clone().spawn_main(dlls, larp_hle::modules::placement::title_thread)? };
    let code = main
        .join()
        .map_err(|_| anyhow::anyhow!("title main thread panicked"))??;
    drop(_title_watchdog);
    larp_core::logging::out_line(&format!("title exited with {code}"));
    larp_hle::modules::lifecycle::end_process_cleanly(code as i32);
}

/// The title's calls into the console's ray-tracing structure builder
/// (`XboxBvhBuilder.dll`) go to `larp_gpu::bvh`, which answers the prebuild with the host's
/// sizes and the build, rehydrate and copy calls with host structures alone (the prebuild with
/// the DLL's own when the host has no ray tracing), and the title's structure memory is the
/// layer's buffers (`crate::hooks::bvh_memory`). Only if all four imports are there and both
/// memory functions are detoured; else no import is touched (a detour placed runs the function
/// as it was), and nothing builds the title's structures.
fn bvh_builder(image: &larp_loader::LoadedImage, hash: &str) -> Result<()> {
    use larp_hle::bvh;
    const DLL: &str = "xboxbvhbuilder";
    const PREBUILD: &str = "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@";
    let imports = [
        (PREBUILD, bvh::prebuild as *const () as usize),
        ("?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@", bvh::build as *const () as usize),
        ("?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@", bvh::rehydrate as *const () as usize),
        ("?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@", bvh::copy as *const () as usize),
    ];
    // All four first: one missing, or bound to nothing (the prebuild's is called without host
    // ray tracing), leaves every slot as it was.
    let bound = |symbol: &str| image.bound_import(DLL, symbol).is_some_and(|(_, at)| at != 0);
    if let Some((missing, _)) = imports.iter().find(|(symbol, _)| !bound(symbol)) {
        tracing::warn!("hook: none for the ray-tracing structure builder: no bound import {missing}");
        return Ok(());
    }
    if !crate::hooks::bvh_memory(hash, image.base()) {
        tracing::warn!("hook: none for the ray-tracing structure builder: its structure memory's functions are not detoured");
        return Ok(());
    }
    let mut console_prebuild = 0;
    for (symbol, entry) in imports {
        let original = image.hook_import(DLL, symbol, entry)?;
        if symbol == PREBUILD {
            console_prebuild = original.unwrap_or(0);
        }
        tracing::debug!("hook: {symbol} (host ray tracing)");
    }
    bvh::now_hooked(console_prebuild);
    Ok(())
}

/// Unless `LARP_UPSCALER=off`: the title's FidelityFX upscaler is answered
/// by DLSS, FSR or DittoSR (`larp_gpu::dlss`, `larp_gpu::fsr`): the four
/// FidelityFX imports go to the layer and the title's upscaler pick is
/// detoured to the FidelityFX path. Everything is checked first (the build's
/// hooks, the imports, NGX, AMD's runtime and DittoSR's on the host device);
/// each one missing is said, and with none the title is left as it is.
fn guard_shipping_fsr4_non_1080p(hash: &str, image: &larp_loader::LoadedImage) {
    let Some((w, h)) = larp_hle::settings::requested_resolution() else {
        return;
    };
    if (w, h) == (1920, 1080) {
        return;
    }
    let Some(mode) = larp_game::hooks::hooks(hash).and_then(|h| h.upscaler_mode) else {
        return;
    };
    if crate::hooks::upscaler_mode_shipping_fsr4_guard(image.base(), &mode) {
        larp_core::logging::out_line(&format!(
            "upscaler       shipping FSR4 guard active at {w}x{h} (Series S non-1080p falls back to title TAA2)"
        ));
    }
}

fn dlss(hash: &str, image: &larp_loader::LoadedImage) -> Result<()> {
    use larp_hle::dlss;
    if !dlss::wanted() {
        guard_shipping_fsr4_non_1080p(hash, image);
        return Ok(());
    }
    let not_used = |why: &str| {
        larp_core::logging::out_line(&format!("dlss           not used: {why}"));
        dlss::not_used(why);
    };
    const DLL: &str = "amd_fidelityfx_loader_xbox";
    let Some(mode) = larp_game::hooks::hooks(hash).and_then(|h| h.upscaler_mode) else {
        not_used("no hooks for this build (the upscaler's pick)");
        return Ok(());
    };
    let imports = [
        ("ffxCreateContext", dlss::create_context as *const () as usize),
        ("ffxDestroyContext", dlss::destroy_context as *const () as usize),
        ("ffxDispatch", dlss::dispatch as *const () as usize),
        ("ffxQuery", dlss::query as *const () as usize),
    ];
    if let Some((missing, _)) = imports.iter().find(|(symbol, _)| image.bound_import(DLL, symbol).is_none()) {
        not_used(&format!("no import {missing}"));
        guard_shipping_fsr4_non_1080p(hash, image);
        return Ok(());
    }
    // Each upscaler readied by itself: one missing leaves the other.
    let mut ready = false;
    let (amd, ditto) = (larp_hle::ffx::Library::Amd, larp_hle::ffx::Library::Ditto);
    for (upscaler, name, prepared) in [
        (dlss::DLSS, "DLSS", dlss::prepare()),
        (dlss::FSR, "FSR", larp_hle::fsr::prepare(amd)),
        (dlss::DITTO, "DittoSR", larp_hle::fsr::prepare(ditto)),
    ] {
        match prepared {
            Ok(line) => {
                larp_core::logging::out_line(&format!("dlss           {name}: {line}"));
                ready = true;
            }
            Err(why) => {
                larp_core::logging::out_line(&format!("dlss           {name} not there: {why}"));
                dlss::missing(upscaler, &why);
            }
        }
    }
    if !ready {
        not_used("neither DLSS, FSR nor DittoSR is there");
        guard_shipping_fsr4_non_1080p(hash, image);
        return Ok(());
    }
    // The imports first: only the FidelityFX path calls them, and it is not
    // taken until the pick is detoured. The console's FidelityFX code is
    // never called.
    for (symbol, entry) in imports {
        image.hook_import(DLL, symbol, entry)?;
        tracing::debug!("hook: {symbol} (LARP_UPSCALER)");
    }
    if crate::hooks::upscaler_mode(image.base(), &mode) {
        // Frame generation goes by the upscaler dispatch's inputs.
        crate::hooks::camera_source(hash, image.base());
        // Each generator's answer: NGX's where DLSS's prepare made it
        // ready, AMD's where its runtime loads (`larp_hle::ffx::prepare`).
        for line in larp_hle::dlssfg::prepare() {
            larp_core::logging::out_line(&format!("dlss           {line}"));
        }
    }
    Ok(())
}

/// The debugging aids (README): scheduled stack dumps.
#[cfg(feature = "diagnostics")]
fn diagnostics() {
    larp_loader::dump_stacks_on_schedule();
    larp_hle::modules::audio::timing_probe();
}

/// The title's own DLLs among an image's unbound imports whose file `found` does not see (in the
/// title's folder, or Windows' own), each with the count of imports it leaves unbound, in the order first met. A copy of
/// the title without one of its DLLs otherwise only shows as a list of `missing` symbols, then
/// stops with "unimplemented import ... called" (the ray-tracing structure builder's: #513).
fn absent_title_dlls<'a>(
    missing: impl Iterator<Item = &'a str>,
    wanted: &dyn Fn(&str) -> bool,
    found: &dyn Fn(&str) -> bool,
) -> Vec<(String, usize)> {
    let mut absent: Vec<(String, usize)> = Vec::new();
    for dll in missing {
        let dll = dll.to_ascii_lowercase();
        if let Some((_, imports)) = absent.iter_mut().find(|(name, _)| *name == dll) {
            *imports += 1;
        } else if wanted(&dll) && !found(&dll) {
            absent.push((dll, 1));
        }
    }
    absent
}

/// DLLs the host or our runtime provide are never taken from the title.
fn title_dll(host: &larp_hle::HostPolicy, dll: &str) -> bool {
    !host.allows(dll) && !larp_hle::registry().iter().any(|m| m.serves(dll))
}

/// Title DLLs the title loads itself (`LoadLibrary`) that nothing imports,
/// e.g. The title's upscaler behind its FidelityFX loader.
struct LateDlls {
    host: larp_hle::HostPolicy,
    title_dir: std::path::PathBuf,
    cache_dir: std::path::PathBuf,
    policy: larp_loader::UnimplementedPolicy,
    /// Every title DLL mapped so far, to bind new ones against.
    mapped: std::sync::Mutex<Vec<(String, larp_loader::LoadedImage)>>,
    lock: LoaderLock,
}

impl LateDlls {
    /// Every `LoadLibrary` of the title comes here first. Returns a title
    /// image called `file`, mapping it and the title DLLs it needs first,
    /// binding them and running their `DllMain` on the calling thread, as
    /// the Windows loader would; `None` if `file` is no title image.
    fn load(
        &self,
        file: &str,
        show: impl Fn(&str, larp_loader::BindReport),
    ) -> Result<Option<usize>> {
        use larp_hle::runtime::{forget_image, image_named, set_image_path};
        // Waits while another thread initialises a DLL; a `DllMain` that
        // loads another DLL re-enters.
        self.lock.hold(|| {
            if let Some(base) = image_named(file) {
                return Ok(Some(base));
            }
            let new = {
                let mut mapped = self.mapped.lock().unwrap_or_else(|e| e.into_inner());
                let wanted = |dll: &str| title_dll(&self.host, dll) && image_named(dll).is_none();
                let new = larp_loader::load_title_dll(
                    file,
                    &self.title_dir,
                    &self.cache_dir,
                    &wanted,
                )?;
                let hle = larp_hle::HleResolver::new(self.host.clone());
                let old = larp_loader::WithTitleDlls {
                    inner: &hle,
                    dlls: &mapped,
                };
                let resolver = larp_loader::WithTitleDlls {
                    inner: &old,
                    dlls: &new,
                };
                // As at startup: Bink imports of DLLs loaded later too.
                let resolver = larp_hle::modules::bink::SkipMovies { inner: &resolver };
                for (name, dll) in &new {
                    println!(
                        "title dll      {name} at {:#x} (loaded by the title)",
                        dll.base()
                    );
                    show(name, dll.bind_imports(&resolver, self.policy)?);
                    set_image_path(dll.base(), &self.title_dir.join(name));
                }
                // Visible before their `DllMain`s run, which may load more.
                mapped.extend(new.iter().cloned());
                new
            };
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
#[derive(Default)]
struct LoaderLock {
    owner: std::sync::Mutex<(Option<std::thread::ThreadId>, usize)>,
    free: std::sync::Condvar,
}

impl LoaderLock {
    fn hold<T>(&self, f: impl FnOnce() -> T) -> T {
        let me = std::thread::current().id();
        let lock = || self.owner.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut owner = lock();
            while owner.0.is_some_and(|o| o != me) {
                owner = self.free.wait(owner).unwrap_or_else(|e| e.into_inner());
            }
            *owner = (Some(me), owner.1 + 1);
        }
        let result = f();
        let mut owner = lock();
        owner.1 -= 1;
        if owner.1 == 0 {
            owner.0 = None;
            self.free.notify_one();
        }
        result
    }
}

/// `LARP_TITLE_WATCHDOG=0`: the title's watchdog is told to quit. It ends
/// the process when its heartbeat has not changed for 30 one-second ticks,
/// by writing to address 0 (`+0x23cf683`, which reads as a crash); larp
/// feeds the heartbeat while a draw waits for its pipeline, but a stall
/// elsewhere (stream-in, a long driver call) still trips it. The flag is
/// set again every half second, as the title may clear it while it starts.
/// Off by default: with it a real hang stays a hang instead of ending.
struct QuietTitleWatchdog {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl Drop for QuietTitleWatchdog {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Release);
        if let Some(worker) = self.worker.take() {
            // Wake the worker immediately; joining guarantees it can no longer
            // touch the mapped image when run returns and drops it.
            worker.thread().unpark();
            let _ = worker.join();
        }
    }
}

fn quiet_title_watchdog(base: usize, hash: &blake3::Hash) -> Option<QuietTitleWatchdog> {
    if !std::env::var("LARP_TITLE_WATCHDOG").is_ok_and(|v| v.trim() == "0") {
        return None;
    }
    let Some(flag) = larp_loader::watchdog_quit_flag(base, hash) else {
        eprintln!("LARP_TITLE_WATCHDOG=0: the title's watchdog is not where it is in the known build; left alone");
        return None;
    };
    eprintln!("LARP_TITLE_WATCHDOG=0: the title's 30 s watchdog is told to quit");
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let worker_stop = std::sync::Arc::clone(&stop);
    let worker = std::thread::Builder::new()
        .name("larp-watchdog-off".to_owned())
        .spawn(move || {
            // SAFETY: the guard joins this worker before the mapped image is
            // dropped, so this writable byte remains valid for the worker's life.
            let byte = unsafe { &*(flag as *const std::sync::atomic::AtomicU8) };
            while !worker_stop.load(std::sync::atomic::Ordering::Acquire) {
                byte.fetch_or(1, std::sync::atomic::Ordering::SeqCst);
                std::thread::park_timeout(std::time::Duration::from_millis(500));
            }
        });
    match worker {
        Ok(worker) => Some(QuietTitleWatchdog {
            stop,
            worker: Some(worker),
        }),
        Err(error) => {
            eprintln!("LARP_TITLE_WATCHDOG=0: the title's watchdog could not be told to quit: {error}");
            None
        }
    }
}

#[cfg(test)]
mod quiet_title_watchdog_tests {
    use super::QuietTitleWatchdog;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    #[test]
    fn dropping_the_guard_stops_and_joins_its_worker() {
        let stop = Arc::new(AtomicBool::new(false));
        let finished = Arc::new(AtomicBool::new(false));
        let worker_stop = Arc::clone(&stop);
        let worker_finished = Arc::clone(&finished);
        let worker = std::thread::spawn(move || {
            while !worker_stop.load(Ordering::Acquire) {
                std::thread::park();
            }
            worker_finished.store(true, Ordering::Release);
        });

        drop(QuietTitleWatchdog {
            stop,
            worker: Some(worker),
        });
        assert!(finished.load(Ordering::Acquire));
    }
}

/// The prompt style `LARP_PROMPTS=auto` picks, once at start: key caps when
/// mouse & keyboard is asked for (`LARP_CONTROLS=mnk`) or no controller is
/// connected, PlayStation symbols for a DualSense/DS4, else the stock Xbox
/// prompts (`None`).
fn auto_prompt_style() -> Option<larp_game::prompts::Style> {
    use larp_hle::modules::gameinput::{self, mouse::ControlsMode};
    let mode = gameinput::mouse::controls_mode();
    let style = pick_prompt_style(
        mode,
        gameinput::playstation_pad_present,
        gameinput::xinput_pad_present,
    );
    tracing::info!(
        controls = match mode {
            ControlsMode::Mnk => "mnk",
            ControlsMode::Pad => "pad",
            ControlsMode::Auto => "auto",
        },
        style = match style {
            Some(larp_game::prompts::Style::KeyCaps) => "key caps",
            Some(larp_game::prompts::Style::PlayStation) => "PlayStation",
            Some(larp_game::prompts::Style::Xbox) | None => "Xbox",
        },
        "prompts: LARP_PROMPTS=auto picked the button style"
    );
    style
}

/// [`auto_prompt_style`]'s choice; the pad checks are asked only when needed
/// (an empty XInput slot is slow to answer).
fn pick_prompt_style(
    mode: larp_hle::modules::gameinput::mouse::ControlsMode,
    playstation_pad: impl FnOnce() -> bool,
    xinput_pad: impl FnOnce() -> bool,
) -> Option<larp_game::prompts::Style> {
    use larp_game::prompts::Style;
    use larp_hle::modules::gameinput::mouse::ControlsMode;
    if mode == ControlsMode::Mnk {
        Some(Style::KeyCaps)
    } else if playstation_pad() {
        Some(Style::PlayStation)
    } else if mode == ControlsMode::Pad || xinput_pad() {
        None
    } else {
        Some(Style::KeyCaps)
    }
}

/// The start options chosen in the settings menu (its own file beside the
/// title's settings file, `larp_hle::settings`): each variable the
/// environment does not set is set from it, each budget the command line
/// does not give is taken from it. Run before the advisor, mods and title.
pub fn menu_choices(exe: &Path, stream: Option<u64>, card: Option<u64>) -> (Option<u64>, Option<u64>) {
    let Ok(cfg) = larp_core::Config::load() else { return (stream, card) };
    let title_dir = exe.parent().unwrap_or(Path::new("."));
    let manifest = std::fs::read_to_string(title_dir.join("MicrosoftGame.config")).unwrap_or_default();
    let title = larp_hle::runtime::Title::from_manifest(&manifest);
    let Ok(storage) = cfg.data_subdir(&format!("{:08X}/storage", title.id)) else { return (stream, card) };
    let settings = storage.with_file_name("settings.ini");
    let value = |key: &str| larp_hle::settings::menu_value(&settings, key);
    let vars: &[(&str, &'static str, fn(&str) -> Option<&'static str>)] = &[
        ("controls", "LARP_CONTROLS", |v| match v {
            "mnk" => Some("mnk"),
            "pad" => Some("pad"),
            _ => None,
        }),
        ("prompts", "LARP_PROMPTS", |v| match v {
            "xbox" => Some("xbox"),
            "playstation" => Some("playstation"),
            "keys" => Some("keys"),
            _ => None,
        }),
        ("hdr", "LARP_HDR", |v| (v == "1").then_some("1")),
        ("ds_triggers", "LARP_DS_TRIGGERS", |v| match v {
            "0" => Some("0"),
            "1" => Some("1"),
            _ => None,
        }),
        ("ds_trigger_strength", "LARP_DS_TRIGGER_STRENGTH", |v| match v {
            "medium" => Some("medium"),
            "weak" => Some("weak"),
            "off" => Some("off"),
            _ => None,
        }),
        ("ds_lightbar", "LARP_DS_LIGHTBAR", |v| match v {
            "off" => Some("off"),
            "blue" => Some("blue"),
            "red" => Some("red"),
            "amber" => Some("amber"),
            "magenta" => Some("magenta"),
            "white" => Some("white"),
            _ => None,
        }),
        ("ds_haptics", "LARP_DS_HAPTICS", |v| match v {
            "0" => Some("0"),
            "1" => Some("1"),
            _ => None,
        }),
        ("haptics_gain", "LARP_HAPTICS_GAIN_DB", |v| match v {
            "0" => Some("0"),
            "4" => Some("4"),
            "6" => Some("6"),
            "8" => Some("8"),
            "10" => Some("10"),
            "12" => Some("12"),
            "14" => Some("14"),
            _ => None,
        }),
        ("mfg_unlocker", "LARP_MFG_UNLOCKER", |v| (v == "1").then_some("1")),
        ("weather_fix", "LARP_WEATHER_FIX", |v| (v == "1").then_some("1")),
        ("fg_backend", "LARP_FG_BACKEND", |v| match v {
            "ngx" => Some("ngx"),
            "streamline" => Some("streamline"),
            _ => None,
        }),
        ("fsr_version", "LARP_FSR_VERSION", |v| match v {
            "3.1" => Some("3.1"),
            "4.0" => Some("4.0"),
            _ => None,
        }),
        ("fsr_fg_version", "LARP_FSR_FG_VERSION", |v| match v {
            "3.1" => Some("3.1"),
            "4.0" => Some("4.0"),
            _ => None,
        }),
        ("reflex_sleep", "LARP_REFLEX_SLEEP", |v| (v == "0").then_some("0")),
        ("perf_overlay", "LARP_PERF_OVERLAY", |v| match v {
            "1" => Some("1"),
            "mini" => Some("mini"),
            _ => None,
        }),
        ("perf_overlay_corner", "LARP_PERF_OVERLAY_CORNER", |v| match v {
            "top-left" => Some("top-left"),
            "top-right" => Some("top-right"),
            "bottom-left" => Some("bottom-left"),
            "bottom-right" => Some("bottom-right"),
            _ => None,
        }),
        ("advisor", "LARP_NO_ADVISOR", |v| (v == "0").then_some("1")),
        ("stretch", "LARP_STRETCH", |v| (v == "1").then_some("1")),
        ("display_mode", "LARP_DISPLAY_MODE", |v| match v {
            "borderless" => Some("borderless"),
            "borderless-windowed" => Some("borderless-windowed"),
            _ => None,
        }),
    ];
    for (key, var, to) in vars {
        if std::env::var_os(var).is_some() {
            continue;
        }
        if let Some(to) = value(key).as_deref().and_then(to) {
            // SAFETY: at the start, before any thread of ours reads the environment.
            unsafe { std::env::set_var(var, to) };
            larp_hle::settings::set_by_menu(var);
            larp_core::logging::out_line(&format!("settings       menu: {var}={to}"));
        }
    }
    let budget = |key: &str| value(key).and_then(|v| v.parse::<u64>().ok()).filter(|&mb| mb > 0);
    let menu_stream = value("stream_budget").and_then(|v| parse_stream_budget_value(&v));
    let env_stream = std::env::var("LARP_STREAM_BUDGET").ok();
    let env_stream_mb = std::env::var("LARP_STREAM_BUDGET_MB").ok();
    let stream = resolve_stream_budget_choice(
        stream,
        env_stream.as_deref(),
        env_stream_mb.as_deref(),
        menu_stream,
    );
    (stream, card.or_else(|| budget("card_budget")))
}

fn parse_stream_budget_value(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if matches!(
        trimmed.to_ascii_lowercase().as_str(),
        "0" | "off" | "none" | "unlimited" | "uncapped" | "title"
    ) {
        Some(0)
    } else {
        trimmed
            .parse::<u64>()
            .ok()
            .filter(|&mb| mb > 0)
            .map(|mb| mb.min(crate::MAX_BUDGET_MB))
    }
}

fn resolve_stream_budget_choice(
    stream: Option<u64>,
    env_primary: Option<&str>,
    env_fallback: Option<&str>,
    menu_budget: Option<u64>,
) -> Option<u64> {
    // Preserve Some(0) so `pager::lower_budget` treats explicit `--stream-budget 0` / `title` as uncapped.
    if let Some(mb) = stream {
        return Some(mb);
    }
    let raw = [env_primary, env_fallback]
        .into_iter()
        .flatten()
        .map(str::trim)
        .find(|s| !s.is_empty());
    match raw {
        Some(raw) => parse_stream_budget_value(raw).or(menu_budget),
        None => menu_budget,
    }
}

#[cfg(test)]
mod prompt_style_tests {
    use super::pick_prompt_style;
    use larp_game::prompts::Style;
    use larp_hle::modules::gameinput::mouse::ControlsMode;

    #[test]
    fn mouse_and_keyboard_asked_for_shows_key_caps_even_with_pads() {
        assert_eq!(pick_prompt_style(ControlsMode::Mnk, || true, || true), Some(Style::KeyCaps));
    }

    #[test]
    fn playstation_pad_shows_playstation_symbols() {
        assert_eq!(pick_prompt_style(ControlsMode::Auto, || true, || false), Some(Style::PlayStation));
        assert_eq!(pick_prompt_style(ControlsMode::Pad, || true, || false), Some(Style::PlayStation));
    }

    #[test]
    fn xbox_pad_or_pad_mode_keeps_xbox_prompts() {
        assert_eq!(pick_prompt_style(ControlsMode::Auto, || false, || true), None);
        assert_eq!(pick_prompt_style(ControlsMode::Pad, || false, || false), None);
    }

    #[test]
    fn no_controller_shows_key_caps() {
        assert_eq!(pick_prompt_style(ControlsMode::Auto, || false, || false), Some(Style::KeyCaps));
    }

    #[test]
    fn mnk_never_asks_about_pads() {
        let style = pick_prompt_style(
            ControlsMode::Mnk,
            || panic!("PlayStation check asked"),
            || panic!("XInput check asked"),
        );
        assert_eq!(style, Some(Style::KeyCaps));
    }
}

#[cfg(test)]
mod stream_budget_env_tests {
    use super::{parse_stream_budget_value, resolve_stream_budget_choice};

    #[test]
    fn cli_and_env_fallbacks_preserve_uncapped_and_accept_mb_alias() {
        assert_eq!(
            resolve_stream_budget_choice(Some(0), Some("2500"), Some("3000"), Some(4000)),
            Some(0)
        );
        assert_eq!(
            resolve_stream_budget_choice(None, Some("2200"), Some("3000"), Some(4000)),
            Some(2200)
        );
        assert_eq!(
            resolve_stream_budget_choice(None, Some("   "), Some("2800"), Some(4000)),
            Some(2800)
        );
        assert_eq!(
            resolve_stream_budget_choice(None, None, Some("off"), Some(4000)),
            Some(0)
        );
        assert_eq!(
            resolve_stream_budget_choice(None, Some("title"), None, Some(4000)),
            Some(0)
        );
        assert_eq!(parse_stream_budget_value(" Title "), Some(0));
        assert_eq!(
            resolve_stream_budget_choice(None, None, None, Some(4000)),
            Some(4000)
        );
        assert_eq!(
            resolve_stream_budget_choice(None, Some("invalid"), Some("2800"), Some(4000)),
            Some(4000)
        );
        assert_eq!(parse_stream_budget_value(&u64::MAX.to_string()), Some(crate::MAX_BUDGET_MB));
        assert_eq!(parse_stream_budget_value("1048577"), Some(crate::MAX_BUDGET_MB));
        assert_eq!(parse_stream_budget_value("1048576"), Some(crate::MAX_BUDGET_MB));
        assert_eq!((crate::MAX_BUDGET_MB).saturating_mul(1 << 20), crate::MAX_BUDGET_MB << 20);
        assert_eq!(u64::MAX.saturating_mul(1 << 20), u64::MAX);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn absent_title_dlls_are_named_once_with_their_unbound_imports() {
        let host = larp_hle::HostPolicy::default();
        let wanted = |dll: &str| title_dll(&host, dll);
        let missing = ["XboxBvhBuilder.dll", "OLEAUT32.dll", "xboxbvhbuilder.dll", "kernel32.dll", "bink2scarlett.dll"];
        // The builder's file is gone; Bink's is there (an export it lacks, not a file), and
        // `oleaut32.dll` is Windows' own.
        let there = |dll: &str| dll == "bink2scarlett.dll" || dll == "oleaut32.dll";
        assert_eq!(
            absent_title_dlls(missing.into_iter(), &wanted, &there),
            [("xboxbvhbuilder.dll".to_owned(), 2)],
        );
        // A DLL the host serves is never looked for in the title's folder.
        assert!(absent_title_dlls(["KERNEL32.dll"].into_iter(), &wanted, &|_| false).is_empty());
        assert!(absent_title_dlls([].into_iter(), &wanted, &|_| false).is_empty());
    }
}
