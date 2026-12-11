//! The new look's rows for what the layer reads at its start from
//! elsewhere than the settings file: the start options kept in the menu's
//! own file (read by `larp run` before the title starts, the environment
//! and the command line going first), the mouse and camera lines of
//! `controls.ini` (read by `crate::modules::gameinput`), and NVIDIA's
//! shader heap (read at the start, set by `larp nv-profile` as
//! Administrator).

use std::sync::Mutex;

use crate::modules::gameinput::mouse;

use super::State;
use super::menu;

/// Where a row gets and sets its value.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Store {
    /// The menu's own file, by its key.
    Menu,
    /// Live controls, shared with key rebinds and mouse hotkeys.
    Sensitivity,
    InvertY,
    WheelInvert,
    ScopeZoom,
    KeyboardLayout,
    VehicleAutoCenter,
    MouseCamera,
}

/// A row backed by the menu file or the live controls store.
pub(super) struct Start {
    pub(super) key: &'static str,
    pub(super) store: Store,
    /// Its values as kept and the message key of each one's name (or the
    /// name itself when it has no key); the first is the default.
    pub(super) values: &'static [(&'static str, &'static str)],
    /// The variable or option of the command line that goes first.
    pub(super) first: Option<&'static str>,
}

const OFF_ON: &[(&str, &str)] = &[("0", "menu.choice.off"), ("1", "menu.choice.on")];
const ON_OFF: &[(&str, &str)] = &[("1", "menu.choice.on"), ("0", "menu.choice.off")];

/// Every start option, by its key in `LAYOUT` (`+key`).
pub(super) const STARTS: &[Start] = &[
    Start {
        key: "vehicle_auto_center",
        store: Store::VehicleAutoCenter,
        values: &[("auto", "menu.choice.auto"), ("1", "menu.choice.on"), ("0", "menu.choice.off")],
        first: None,
    },
    Start {
        key: "mouse_camera",
        store: Store::MouseCamera,
        values: &[("direct", "look.mouse_camera.direct"), ("stick", "look.mouse_camera.stick")],
        first: Some("LARP_MOUSE_CAMERA"),
    },
    Start {
        key: "sensitivity",
        store: Store::Sensitivity,
        values: &[("1", "1"), ("0.25", "0.25"), ("0.5", "0.5"), ("0.75", "0.75"), ("1.25", "1.25"), ("1.5", "1.5"), ("2", "2"), ("3", "3")],
        first: None,
    },
    Start { key: "invert_y", store: Store::InvertY, values: OFF_ON, first: None },
    Start { key: "wheel_invert", store: Store::WheelInvert, values: OFF_ON, first: None },
    Start { key: "scroll_scope_zoom", store: Store::ScopeZoom, values: ON_OFF, first: None },
    Start {
        key: "keyboard_layout",
        store: Store::KeyboardLayout,
        values: &[
            ("auto", "look.keyboard_layout.auto"),
            ("qwerty", "QWERTY"),
            ("azerty", "AZERTY"),
            ("qwertz", "QWERTZ"),
        ],
        first: Some("LARP_KEYBOARD_LAYOUT"),
    },
    Start {
        key: "controls",
        store: Store::Menu,
        values: &[("auto", "menu.choice.auto"), ("mnk", "look.controls.mnk"), ("pad", "look.controls.pad")],
        first: Some("LARP_CONTROLS"),
    },
    Start {
        key: "prompts",
        store: Store::Menu,
        values: &[("auto", "menu.choice.auto"), ("xbox", "Xbox"), ("playstation", "PlayStation"), ("keys", "look.prompts.keys")],
        first: Some("LARP_PROMPTS"),
    },
    Start {
        key: "ds_triggers",
        store: Store::Menu,
        values: &[("auto", "menu.choice.auto"), ("1", "menu.choice.on"), ("0", "menu.choice.off")],
        first: Some("LARP_DS_TRIGGERS"),
    },
    Start {
        key: "ds_trigger_strength",
        store: Store::Menu,
        values: &[
            ("strong", "look.intensity.strong"),
            ("medium", "look.intensity.medium"),
            ("weak", "look.intensity.weak"),
            ("off", "menu.choice.off"),
        ],
        first: Some("LARP_DS_TRIGGER_STRENGTH"),
    },
    Start {
        key: "ds_lightbar",
        store: Store::Menu,
        values: &[
            ("dynamic", "look.lightbar.dynamic"),
            ("off", "menu.choice.off"),
            ("blue", "look.lightbar.blue"),
            ("red", "look.lightbar.red"),
            ("amber", "look.lightbar.amber"),
            ("magenta", "look.lightbar.magenta"),
            ("white", "look.lightbar.white"),
        ],
        first: Some("LARP_DS_LIGHTBAR"),
    },
    Start {
        key: "ds_haptics",
        store: Store::Menu,
        values: &[("auto", "menu.choice.auto"), ("1", "menu.choice.on"), ("0", "menu.choice.off")],
        first: Some("LARP_DS_HAPTICS"),
    },
    Start {
        key: "haptics_gain",
        store: Store::Menu,
        values: &[
            ("8", "+8 dB"),
            ("0", "0 dB"),
            ("4", "+4 dB"),
            ("6", "+6 dB"),
            ("10", "+10 dB"),
            ("12", "+12 dB"),
            ("14", "+14 dB"),
        ],
        first: Some("LARP_HAPTICS_GAIN_DB"),
    },
    Start { key: "mfg_unlocker", store: Store::Menu, values: OFF_ON, first: Some("LARP_MFG_UNLOCKER") },
    Start { key: "weather_fix", store: Store::Menu, values: OFF_ON, first: Some("LARP_WEATHER_FIX") },
    Start {
        key: "fg_backend",
        store: Store::Menu,
        values: &[("auto", "menu.choice.auto"), ("ngx", "NGX"), ("streamline", "Streamline")],
        first: Some("LARP_FG_BACKEND"),
    },
    Start {
        key: "fsr_version",
        store: Store::Menu,
        values: &[("auto", "menu.choice.auto"), ("3.1", "FSR 3.1"), ("4.0", "FSR 4.0")],
        first: Some("LARP_FSR_VERSION"),
    },
    Start {
        key: "fsr_fg_version",
        store: Store::Menu,
        values: &[("auto", "menu.choice.auto"), ("3.1", "FSR 3.1"), ("4.0", "FSR 4.0")],
        first: Some("LARP_FSR_FG_VERSION"),
    },
    Start { key: "reflex_sleep", store: Store::Menu, values: ON_OFF, first: Some("LARP_REFLEX_SLEEP") },
    Start {
        key: "perf_overlay",
        store: Store::Menu,
        values: &[("0", "menu.choice.off"), ("1", "look.perf.full"), ("mini", "look.perf.mini")],
        first: Some("LARP_PERF_OVERLAY"),
    },
    Start {
        key: "perf_overlay_corner",
        store: Store::Menu,
        values: &[
            ("top-left", "look.corner.top_left"),
            ("top-right", "look.corner.top_right"),
            ("bottom-left", "look.corner.bottom_left"),
            ("bottom-right", "look.corner.bottom_right"),
        ],
        first: Some("LARP_PERF_OVERLAY_CORNER"),
    },
    Start { key: "advisor", store: Store::Menu, values: ON_OFF, first: Some("LARP_NO_ADVISOR") },
    Start {
        key: "display_mode",
        store: Store::Menu,
        values: &[
            ("windowed", "look.display.windowed"),
            ("borderless-windowed", "look.display.borderless_windowed"),
            ("borderless", "look.display.borderless"),
        ],
        first: Some("LARP_DISPLAY_MODE"),
    },
    Start { key: "hdr", store: Store::Menu, values: OFF_ON, first: Some("LARP_HDR") },
    Start { key: "stretch", store: Store::Menu, values: OFF_ON, first: Some("LARP_STRETCH") },
    Start {
        key: "stream_budget",
        store: Store::Menu,
        values: &[("", "menu.value.default"), ("2000", "2000 MB"), ("3000", "3000 MB"), ("4000", "4000 MB"), ("5000", "5000 MB"), ("6000", "6000 MB")],
        first: Some("--stream-budget"),
    },
    Start {
        key: "card_budget",
        store: Store::Menu,
        values: &[("", "menu.value.default"), ("4096", "4096 MB"), ("6144", "6144 MB"), ("8192", "8192 MB"), ("10240", "10240 MB"), ("12288", "12288 MB")],
        first: Some("--card-budget"),
    },
];

pub(super) fn start(key: &str) -> Option<usize> {
    STARTS.iter().position(|s| s.key == key)
}

/// A value's name as shown.
pub(super) fn name(text: &'static str) -> &'static str {
    larp_core::i18n::lookup(text).unwrap_or(text)
}

/// The restart hint for a row depends on whether its setting takes effect live.
pub(super) fn live_now(o: &Start) -> bool {
    match o.store {
        Store::VehicleAutoCenter => crate::vehicle::auto_center_hook_active(),
        Store::Sensitivity | Store::InvertY | Store::WheelInvert | Store::ScopeZoom | Store::KeyboardLayout => true,
        Store::MouseCamera => false,
        Store::Menu => matches!(
            o.key,
            "display_mode" | "ds_trigger_strength" | "ds_lightbar" | "haptics_gain" | "perf_overlay" | "perf_overlay_corner" | "reflex_sleep"
        ) || (o.key == "ds_haptics" && crate::modules::gameinput::dualsense_haptics_live()),
    }
}

pub(super) struct Selection {
    /// Where to open the chooser, even when the live value falls between presets.
    pub(super) index: usize,
    pub(super) custom: Option<f32>,
}

impl Selection {
    pub(super) fn selected(&self, index: usize) -> bool {
        self.custom.is_none() && self.index == index
    }
}

/// Reads the startup env/CLI value for a `Store::Menu` start row so F10 reflects
/// what the launcher configured before the user edits the row in-game.
fn startup_menu_index(o: &Start) -> Option<usize> {
    let raw = match o.key {
        "display_mode" => std::env::var("LARP_DISPLAY_MODE")
            .ok()
            .map(|v| match v.trim().to_ascii_lowercase().as_str() {
                "fullscreen" => "borderless".to_owned(),
                "borderless_windowed" | "windowed-borderless" | "windowed_borderless" => {
                    "borderless-windowed".to_owned()
                }
                _ => v,
            })
            .or_else(|| {
                std::env::var("VICTORY_FULLSCREEN")
                    .ok()
                    .filter(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
                    .map(|_| "borderless".to_owned())
            }),
        "stream_budget" => {
            let mut args = std::env::args();
            let mut from_arg = None;
            while let Some(a) = args.next() {
                if a == "--stream-budget" {
                    from_arg = args.next();
                    break;
                }
                if let Some(rest) = a.strip_prefix("--stream-budget=") {
                    from_arg = Some(rest.to_owned());
                    break;
                }
            }
            from_arg.or_else(|| std::env::var("LARP_STREAM_BUDGET").ok())
        }
        "card_budget" => {
            let mut args = std::env::args();
            let mut from_arg = None;
            while let Some(a) = args.next() {
                if a == "--card-budget" {
                    from_arg = args.next();
                    break;
                }
                if let Some(rest) = a.strip_prefix("--card-budget=") {
                    from_arg = Some(rest.to_owned());
                    break;
                }
            }
            from_arg
        }
        "advisor" => std::env::var("LARP_NO_ADVISOR").ok().map(|v| {
            let off = matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes");
            if off { "0".to_owned() } else { "1".to_owned() }
        }),
        "fsr_version" | "fsr_fg_version" => o
            .first
            .and_then(|var| std::env::var(var).ok())
            .map(|v| {
                let lower = v.trim().to_ascii_lowercase();
                if lower.starts_with('4') {
                    "4.0".to_owned()
                } else if lower.starts_with('3') {
                    "3.1".to_owned()
                } else if lower == "default" || lower == "auto" {
                    "auto".to_owned()
                } else {
                    v
                }
            }),
        "fg_backend" => std::env::var("LARP_FG_BACKEND").ok().map(|v| {
            let lower = v.trim().to_ascii_lowercase();
            if lower == "default" || lower == "auto" {
                "auto".to_owned()
            } else {
                lower
            }
        }),
        _ => o.first.filter(|f| !f.starts_with("--")).and_then(|var| std::env::var(var).ok()),
    }?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(idx) = o.values.iter().position(|(v, _)| v.eq_ignore_ascii_case(trimmed)) {
        return Some(idx);
    }
    let normalized = match trimmed.to_ascii_lowercase().as_str() {
        "true" | "on" | "yes" => Some("1"),
        "false" | "off" | "no" => Some("0"),
        _ => None,
    };
    normalized.and_then(|n| o.values.iter().position(|(v, _)| *v == n))
}

/// Read the active value once for both the label and the chooser.
pub(super) fn selection(s: &State, i: usize) -> Selection {
    let o = &STARTS[i];
    let index = match o.store {
        Store::Sensitivity => {
            let sens = mouse::look_sensitivity();
            let (index, distance) = o.values.iter().enumerate()
                .map(|(i, (value, _))| (i, (value.parse::<f32>().expect("numeric sensitivity choice") - sens).abs()))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .expect("sensitivity presets");
            return Selection { index, custom: (distance != 0.0).then_some(sens) };
        }
        Store::InvertY => usize::from(mouse::look_invert_y()),
        Store::WheelInvert => usize::from(mouse::wheel_invert()),
        Store::ScopeZoom => usize::from(!mouse::scope_wheel_zoom()),
        Store::KeyboardLayout => {
            let value = mouse::keyboard_layout().as_str();
            o.values.iter().position(|&(v, _)| v == value).unwrap_or(0)
        }
        Store::VehicleAutoCenter => {
            let value = mouse::vehicle_auto_center_mode().ini_value();
            o.values.iter().position(|&(v, _)| v == value).unwrap_or(0)
        }
        Store::MouseCamera => usize::from(!mouse::mouse_camera_direct()),
        Store::Menu => match o.key {
            "perf_overlay" => {
                let live = larp_gpu::overlay::perf::mode().as_str();
                o.values.iter().position(|(v, _)| *v == live).unwrap_or(0)
            }
            "perf_overlay_corner" => {
                let live = larp_gpu::overlay::corner().as_str();
                o.values.iter().position(|(v, _)| *v == live).unwrap_or(0)
            }
            "reflex_sleep" => usize::from(!larp_gpu::reflex::sleep_enabled()),
            _ => {
                if s.sync.active() && !s.menu.edited_starts.contains(o.key) {
                    if let Some(idx) = startup_menu_index(o) {
                        idx
                    } else if matches!(
                        o.key,
                        "display_mode"
                            | "hdr"
                            | "mfg_unlocker"
                            | "weather_fix"
                            | "fg_backend"
                            | "fsr_version"
                            | "fsr_fg_version"
                            | "controls"
                            | "prompts"
                            | "stream_budget"
                    ) {
                        0
                    } else {
                        menu::value(s, o.key)
                            .and_then(|k| o.values.iter().position(|(v, _)| *v == k))
                            .unwrap_or(0)
                    }
                } else {
                    menu::value(s, o.key)
                        .and_then(|k| o.values.iter().position(|(v, _)| *v == k))
                        .unwrap_or(0)
                }
            }
        },
    };
    Selection { index, custom: None }
}

/// The preset index used by menu navigation.
pub(super) fn current(s: &State, i: usize) -> usize {
    selection(s, i).index
}

/// Whether what goes first (the environment, the command line) fixes the option.
pub(super) fn fixed(s: &State, i: usize) -> bool {
    if s.sync.active() {
        return false;
    }
    match STARTS[i].first {
        Some(first) if first.starts_with("--") => std::env::args().any(|a| a == first || a.starts_with(&format!("{first}="))),
        Some(var) => std::env::var_os(var).is_some_and(|v| !v.is_empty()) && !SET_BY_MENU.lock().unwrap_or_else(|e| e.into_inner()).contains(&var),
        None => false,
    }
}

/// The variables `larp run` set from the menu's file (not fixed by the user).
static SET_BY_MENU: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

/// Notes that `var` was set from the menu's file at the start.
pub fn set_by_menu(var: &'static str) {
    SET_BY_MENU.lock().unwrap_or_else(|e| e.into_inner()).push(var);
}

/// A start option set to its value `to` and kept.
pub(super) fn set(s: &mut State, i: usize, to: usize) {
    let o = &STARTS[i];
    let value = o.values[to].0;
    let saved = match o.store {
        Store::Sensitivity => Some(mouse::set_sensitivity(value.parse().expect("numeric sensitivity choice"))),
        Store::InvertY => Some(mouse::set_invert_y(value == "1")),
        Store::WheelInvert => Some(mouse::set_wheel_invert(value == "1")),
        Store::ScopeZoom => Some(mouse::set_scope_wheel_zoom(value == "1")),
        Store::KeyboardLayout => Some(mouse::set_keyboard_layout(
            mouse::KeyboardLayout::parse(value).unwrap_or(mouse::KeyboardLayout::Auto),
        )),
        Store::VehicleAutoCenter => Some(mouse::set_vehicle_auto_center_mode(
            mouse::AutoCenterMode::parse(value).expect("vehicle auto-center choice"),
        )),
        Store::MouseCamera => Some(mouse::set_mouse_camera_direct(value == "direct")),
        Store::Menu => None,
    };
    if let Some(result) = saved {
        s.sync.record(o.key, value);
        match result {
            Ok(_) => println!(
                "settings       menu: {} -> {}{}",
                o.key,
                name(o.values[to].1),
                if live_now(o) { "" } else { " at the next start" }
            ),
            Err(e) => {
                let note = format!("Could not save controls.ini ({e}).");
                println!("settings       menu: {note}");
                s.menu.note = Some(note);
            }
        }
        return;
    }
    s.menu.edited_starts.insert(o.key);
    menu::set_value(s, o.key, (to != 0 && !value.is_empty()).then_some(value));
    s.sync.record(o.key, value);
    if o.key == "display_mode" {
        // Also at once, as Alt+Enter does.
        let mode = match value {
            "borderless" => larp_gpu::DisplayMode::Borderless,
            "borderless-windowed" => larp_gpu::DisplayMode::BorderlessWindowed,
            _ => larp_gpu::DisplayMode::Windowed,
        };
        let now = larp_gpu::set_display_mode(mode);
        println!("settings       menu: display_mode -> {}{}", name(o.values[to].1), if now { "" } else { " at the next start" });
        return;
    }
    if o.key == "ds_trigger_strength" {
        crate::modules::gameinput::set_dualsense_trigger_intensity(value);
        println!("settings       menu: ds_trigger_strength -> {}", name(o.values[to].1));
        return;
    }
    if o.key == "ds_lightbar" {
        crate::modules::gameinput::set_dualsense_lightbar((value != "dynamic").then_some(value));
        println!("settings       menu: ds_lightbar -> {}", name(o.values[to].1));
        return;
    }
    if o.key == "ds_haptics" {
        let now = crate::modules::gameinput::set_dualsense_haptics(value);
        println!(
            "settings       menu: ds_haptics -> {}{}",
            name(o.values[to].1),
            if now { "" } else { " at the next start" }
        );
        return;
    }
    if o.key == "haptics_gain" {
        if let Ok(db) = value.parse::<f32>() {
            crate::modules::gameinput::set_dualsense_haptics_gain_db(db);
        }
        println!("settings       menu: haptics_gain -> {}", name(o.values[to].1));
        return;
    }
    if o.key == "perf_overlay" {
        larp_gpu::overlay::perf::set_mode(larp_gpu::overlay::perf::Mode::parse(value));
        println!("settings       menu: perf_overlay -> {}", name(o.values[to].1));
        return;
    }
    if o.key == "perf_overlay_corner" {
        if let Some(corner) = larp_gpu::overlay::Corner::parse(value) {
            larp_gpu::overlay::set_corner(corner);
        }
        println!("settings       menu: perf_overlay_corner -> {}", name(o.values[to].1));
        return;
    }
    if o.key == "reflex_sleep" {
        larp_gpu::reflex::set_sleep_enabled(value != "0");
        println!("settings       menu: reflex_sleep -> {}", name(o.values[to].1));
        return;
    }
    println!("settings       menu: {} at the next start -> {}", o.key, name(o.values[to].1));
}

// ---------------------------------------------------------------- restart

/// Starts larp again with the same command line and ends this run. The
/// variables `larp run` set from the menu's file are left out, so the new
/// run reads that file again. False if the new run could not be started.
pub(super) fn restart() -> bool {
    let Ok(exe) = std::env::current_exe() else { return false };
    let mut cmd = std::process::Command::new(exe);
    cmd.args(std::env::args_os().skip(1));
    for var in SET_BY_MENU.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        cmd.env_remove(var);
    }
    match cmd.spawn() {
        Ok(_) => {
            println!("settings       menu: restarting");
            crate::modules::gameinput::shutdown();
            std::process::exit(0);
        }
        Err(e) => {
            println!("settings       menu: restart not started ({e})");
            false
        }
    }
}

// ------------------------------------------------------------ shader heap

/// NVIDIA's shader heap for larp.exe as read at the start: none if it
/// could not be read (no NVIDIA driver), else the profile's size in MiB
/// (none: the driver's default, 512).
static HEAP: Mutex<Option<Option<u32>>> = Mutex::new(None);

/// The shader heap as `larp run` read it at the start.
pub fn shader_heap_is(read: Option<Option<u32>>) {
    *HEAP.lock().unwrap_or_else(|e| e.into_inner()) = read;
}

pub(super) fn heap() -> Option<Option<u32>> {
    *HEAP.lock().unwrap_or_else(|e| e.into_inner())
}

/// The sizes `larp nv-profile` sets.
pub(super) const HEAPS: [u32; 2] = [1024, 2048];

/// The heap's size asked of `larp nv-profile` in this run, if any.
static ASKED: Mutex<Option<u32>> = Mutex::new(None);

pub(super) fn asked() -> Option<u32> {
    *ASKED.lock().unwrap_or_else(|e| e.into_inner())
}

#[link(name = "shell32")]
unsafe extern "system" {
    fn ShellExecuteW(
        hwnd: *mut std::ffi::c_void,
        verb: *const u16,
        file: *const u16,
        params: *const u16,
        dir: *const u16,
        show: i32,
    ) -> isize;
}

/// Runs `larp nv-profile --mb <mb>` as Administrator (Windows asks first)
/// for larp.exe and the title's executable. True if it was started.
pub(super) fn set_heap(mb: u32) -> bool {
    let Ok(exe) = std::env::current_exe() else { return false };
    let mut params = format!("nv-profile --mb {mb}");
    // `larp run <title exe> ...`: the title's executable by its name.
    if let Some(title) = std::env::args().nth(2).as_deref().and_then(|a| std::path::Path::new(a).file_name().map(|n| n.to_string_lossy().into_owned()))
        && title.to_ascii_lowercase().ends_with(".exe")
    {
        params.push_str(&format!(" --exe \"{title}\""));
    }
    let wide = |t: &str| t.encode_utf16().chain([0]).collect::<Vec<u16>>();
    let (verb, file, params) = (wide("runas"), wide(&exe.to_string_lossy()), wide(&params));
    // SAFETY: zero-ended strings that live through the call; no window.
    let r = unsafe { ShellExecuteW(std::ptr::null_mut(), verb.as_ptr(), file.as_ptr(), params.as_ptr(), std::ptr::null(), 0) };
    let started = r > 32;
    if started {
        *ASKED.lock().unwrap_or_else(|e| e.into_inner()) = Some(mb);
    }
    println!("settings       menu: shader heap {mb} MiB {}", if started { "asked as Administrator" } else { "not asked (refused)" });
    started
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hdr_is_a_persistent_start_option() {
        let hdr = STARTS
            .iter()
            .find(|o| o.key == "hdr")
            .expect("HDR start option");
        assert_eq!(hdr.store, Store::Menu);
        assert_eq!(hdr.values, OFF_ON);
        assert_eq!(hdr.first, Some("LARP_HDR"));
    }

    #[test]
    fn every_start_option_has_a_default_first_and_distinct_values() {
        for o in STARTS {
            let mut seen: Vec<&str> = Vec::new();
            for (v, _) in o.values {
                assert!(!seen.contains(v), "{}: {v} twice", o.key);
                seen.push(v);
            }
        }
    }

    #[test]
    fn dualsense_start_options_have_expected_defaults_and_env_vars() {
        let triggers = &STARTS[start("ds_triggers").expect("ds_triggers")];
        assert_eq!(triggers.values.iter().map(|v| v.0).collect::<Vec<_>>(), ["auto", "1", "0"]);
        assert_eq!(triggers.first, Some("LARP_DS_TRIGGERS"));

        let strength = &STARTS[start("ds_trigger_strength").expect("ds_trigger_strength")];
        assert_eq!(
            strength.values.iter().map(|v| v.0).collect::<Vec<_>>(),
            ["strong", "medium", "weak", "off"]
        );
        assert_eq!(strength.first, Some("LARP_DS_TRIGGER_STRENGTH"));

        let lightbar = &STARTS[start("ds_lightbar").expect("ds_lightbar")];
        assert_eq!(
            lightbar.values.iter().map(|v| v.0).collect::<Vec<_>>(),
            ["dynamic", "off", "blue", "red", "amber", "magenta", "white"]
        );
        assert_eq!(lightbar.first, Some("LARP_DS_LIGHTBAR"));

        let haptics = &STARTS[start("ds_haptics").expect("ds_haptics")];
        assert_eq!(haptics.values.iter().map(|v| v.0).collect::<Vec<_>>(), ["auto", "1", "0"]);
        assert_eq!(haptics.first, Some("LARP_DS_HAPTICS"));

        let gain = &STARTS[start("haptics_gain").expect("haptics_gain")];
        assert_eq!(
            gain.values.iter().map(|v| v.0).collect::<Vec<_>>(),
            ["8", "0", "4", "6", "10", "12", "14"]
        );
        assert_eq!(gain.first, Some("LARP_HAPTICS_GAIN_DB"));
    }

    #[test]
    fn user_facing_feature_toggles_are_exposed_in_starts() {
        let weather = &STARTS[start("weather_fix").expect("weather_fix")];
        assert_eq!(weather.values, OFF_ON);
        assert_eq!(weather.first, Some("LARP_WEATHER_FIX"));
        assert!(!live_now(weather));

        let fg_backend = &STARTS[start("fg_backend").expect("fg_backend")];
        assert_eq!(fg_backend.values.iter().map(|v| v.0).collect::<Vec<_>>(), ["auto", "ngx", "streamline"]);
        assert_eq!(fg_backend.first, Some("LARP_FG_BACKEND"));

        let fsr_ver = &STARTS[start("fsr_version").expect("fsr_version")];
        assert_eq!(fsr_ver.values.iter().map(|v| v.0).collect::<Vec<_>>(), ["auto", "3.1", "4.0"]);
        assert_eq!(fsr_ver.first, Some("LARP_FSR_VERSION"));

        let fsr_fg_ver = &STARTS[start("fsr_fg_version").expect("fsr_fg_version")];
        assert_eq!(fsr_fg_ver.values.iter().map(|v| v.0).collect::<Vec<_>>(), ["auto", "3.1", "4.0"]);
        assert_eq!(fsr_fg_ver.first, Some("LARP_FSR_FG_VERSION"));

        let reflex_sleep = &STARTS[start("reflex_sleep").expect("reflex_sleep")];
        assert_eq!(reflex_sleep.values, ON_OFF);
        assert_eq!(reflex_sleep.first, Some("LARP_REFLEX_SLEEP"));
        assert!(live_now(reflex_sleep));
    }
}
