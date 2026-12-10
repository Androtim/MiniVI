# CLI Commands & Environment Variables Reference

---

## 1. CLI Subcommands (`larp.exe`)

| Command | Description |
|---|---|
| `larp.exe run "<game_exe>" --execute [--console series-x\|series-s] [--stream-budget <MB>]` | Runs the title (normally invoked via `series-s.cmd` / `series-x.cmd`). |
| `larp.exe nv-profile` | Shows the current NVIDIA driver shader heap (`0x001ABC0F`) setting for `larp.exe` (no Admin needed). |
| `larp.exe nv-profile --mb 2048` *(or `1024`)* | Creates/updates the `"Larp (shader heap)"` NVIDIA driver profile (run from **Administrator** PowerShell/CMD). |
| `larp.exe nv-profile --remove` | Removes the `"Larp (shader heap)"` NVIDIA profile (requires Administrator). |
| `larp.exe zip-logs` | Bundles `logs/*.log`, `options.ini`, `controls.ini`, `crashes.log`, and `settings.ini` into `Larp\logs\larp-logs-<timestamp>.zip` with your Windows username stripped out. |
| `MiniXS.exe get-d3d12 [--dir <PATH>]` | Downloads and installs Microsoft Direct3D 12 Agility SDK `1.620.2` (`D3D12Core.dll` + `d3d12SDKLayers.dll`) into `<exe_dir>\D3D12\`. |
| `MiniXS.exe get-dlss [--dir <PATH>]` | Downloads NVIDIA Streamline `v2.14.16` + DLSS / DLSS-G DLLs into `%LOCALAPPDATA%\victory\nvidia-sdk\Streamline\bin\x64`. |
| `MiniXS.exe get-fsr [--dir <PATH>]` | Downloads AMD FidelityFX SDK `v2.4.0` DX12 DLLs into `%LOCALAPPDATA%\victory\amd-fidelityfx`. |
| `MiniXS.exe get-mfg [--dir <PATH>]` | Downloads MFG Unlocker `v1.7.2` into `%LOCALAPPDATA%\victory\mfg-unlocker`. |
| `larp.exe config` | Displays active `LARP_GAME_DIR`, `LARP_CACHE_DIR`, and `LARP_DATA_DIR` paths. |

---

## 2. Environment Variables (`LARP_*`)

Set these in `Larp\bin\launch.ps1` (or in your shell before running `larp.exe run`):

### Input, Mouse & DualSense
| Variable | Values | Default | Description |
|---|---|---|---|
| `LARP_CONTROLS` | `auto`, `mnk`, `pad` | `auto` | `mnk` forces PC Mouse & Keyboard mode; `pad` disables Raw Input mouse capture; `auto` uses KB+M until a gamepad is used. |
| `LARP_MOUSE_SENS` | float (e.g. `1.0`, `1.5`) | `1.0` | Mouse look sensitivity multiplier (can also be set in `controls.ini`). |
| `LARP_MOUSE_INVERT_Y` | `0`, `1` | `0` | Inverts vertical mouse look when `1`. |
| `LARP_WHEEL_SCROLL_INVERT` | `0`, `1` | `0` | Inverts scroll-wheel weapon/radio cycling direction. |
| `LARP_VEHICLE_AUTO_CENTER` | `auto`, `0`, `1` | `auto` | Vehicle camera auto-center mode (`auto` re-centers after 1.5 s of idle mouse/stick, `0` keeps the camera where you left it, `1` always centers; cycles live with `F8` and in `F10 -> Controls`, `controls.ini`). |
| `LARP_KEYBOARD_DRIVING` | `0`, `1` | `0` | Set `1` for keyboard driving: at the wheel W / S are gas / brake, Shift / Ctrl lean, Space is handbrake, right / left mouse buttons are LB / RB (toggle live with `F5`, or remap `Mouse1`/`Mouse2` in `controls.ini`). |
| `LARP_PROMPTS` | `auto`, `playstation`, `keys`, `xbox` | `auto` | In-game button icon style, chosen once at start. `auto` = key caps with `LARP_CONTROLS=mnk` or when no controller is connected, PlayStation symbols if a DualSense/DS4 is connected, otherwise Xbox; `keys` = PC keyboard key caps. |
| `LARP_DUALSENSE` | `0`, `1` | `1` | Enables the native PlayStation HID reader (DualSense / DualSense Edge / DualShock 4) over SDL when a Sony pad is connected (`0` falls back to SDL). |
| `LARP_DS_TRIGGERS` | `0`/`off`, `1`/`on`, `2`, `3` | auto (active while a PS pad is connected, including late-connected pads) | `1` forces the title's native PS5 adaptive triggers (`ps5_trigger`), dynamic light bar, R2 vehicle throttle notch, and PS5 rumble curve (supported console build); `0` disables all hooks; `2` fixed strong test; `3` PS5 preset demo. Triggers are automatically released (`0x05`) and motors stopped on disconnect and exit. |
| `LARP_DS_TRIGGER_STRENGTH` | `strong`, `medium`, `weak`, `off` | `strong` | Live adaptive-trigger force intensity scaling, matching the console trigger effect intensity setting. Also adjustable live in `F10 → Controls`. |
| `LARP_DS_TRIGGER_RUMBLE` | `wall` | dynamic vibration (`0x26`) | Scalar trigger rumble fallback style: default uses dynamic 28–80 Hz vibration (`0x26`); set `wall` for rigid feedback (`0x21`). |
| `LARP_DS_LIGHTBAR` | `#RRGGBB`, `off`, `blue`, `red`, `amber`, `magenta`, `white` | dynamic (title-controlled) | Overrides the DualSense/DS4 LED lightbar with a fixed color (or `off` to disable the LED); leave unset to follow the title's live PS5 light bar. Also adjustable live in `F10 → Controls`. |
| `LARP_DS_TOUCHPAD` | `0`/`off`, `map`, `1`/`on`/`auto`, `split` | `auto` (map pan/pinch + gameplay D-pad swipes) | PlayStation capacitive touchpad features over native HID (DualSense USB `0x01`/BT `0x31` and DualShock 4 USB `0x01`/BT `0x11`). `auto`/`on`: world-map 1-finger pan and 2-finger pinch-zoom (supported console build) plus gameplay 4-direction D-pad swipes; `map`: map pan/pinch only; `split`: also maps right-half touchpad clicks to `Menu` while left-half clicks stay `View`; `0`/`off`: disables capacitive gestures (physical click stays `View`). |
| `LARP_DS_HAPTICS` | `0`/`off`, `1`/`on` | auto (starts when a PS pad is connected, including late-connected pads) | Routes the title's `PadHaptics` mixer submix to channels 3–4 (the actuators) of the 4-channel USB DualSense audio endpoint via WASAPI (supported console build). Channels 1–2 are zeroed, so the DualSense built-in speaker stays silent. Also toggleable live in `F10 → Controls`. |
| `LARP_HAPTICS_GAIN_DB` | float dB | `8.0` | Gain in dB applied to the `PadHaptics` USB actuator stream. Also adjustable live (`0` to `+14 dB`) in `F10 → Controls`. |
| `LARP_HAPTICS_LOG` | `0`, `1` | `0` | Logs `PadHaptics` mixer frame rates, drops, and peak levels every 5 seconds. |
| `LARP_PAD_EFFECTS_LOG` | `0`, `1` | `0` | Logs PS5 R2 vehicle throttle notch state transitions. |

### Display, HDR, Upscaling & Frame Generation
| Variable | Values | Default | Description |
|---|---|---|---|
| `LARP_RESOLUTION` | `<WxH>` | title default | Selects the output at startup. On the supported console build, non-stock sizes — including native 16:10 (`1920x1200`, `2560x1600`, `2880x1800`, `3840x2400`) and ultrawide (`2560x1080`, `3440x1440`, `3840x1600`, `5120x1440`, `5120x2160`, `7680x2160`) — enable native non-16:9 output with centered 16:9 HUD letterboxing. `LARP_NATIVE_OUTPUT` and `LARP_NATIVE_SIZE` take precedence, in that order. |
| `LARP_ADAPTER` | unset (`auto`), `<index>`, `<substring>` | `auto` | Chooses the host DXGI adapter at startup (index in the logged `host adapters:` list or case-insensitive name substring). By default on multi-GPU systems, prefers the high-performance discrete GPU via DXGI / DXCore and falls back automatically if enhanced barriers are unsupported. |
| `LARP_DISPLAY_MODE` | `windowed`, `borderless`, `fullscreen` | `windowed` | Automatically enters Borderless or Exclusive Fullscreen at startup. |
| `LARP_DISPLAY_REFRESH` | `<Hz>` (`24..500`) | desktop | Target refresh rate when `LARP_DISPLAY_MODE=fullscreen`. |
| `LARP_NO_TEARING` | `0`, `1` | `0` | Disables `DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING` at swap-chain creation (also disabled automatically when swap-chain dimensions exceed the monitor's physical scanout size measured via `MONITORINFOEXW` / `EnumDisplaySettingsW`). |
| `LARP_BORDERLESS_COMPOSED` | `0`, `1` | `0` | Forces borderless window height 1 px shorter than the monitor (`monitor_height - 1`) so Windows DWM stays in Composed Flip instead of Independent Flip (work around for high-refresh DSC "No Signal" blanking). When unset/`0`, borderless always spans full monitor height (`monitor_height`) — including supersampled back buffers — keeping the Windows taskbar hidden. |
| `LARP_DARK_TITLE` | `auto`, `1`, `0` | `auto` | Applies Windows 10/11 dark title bar (`auto` follows system theme). |
| `LARP_EXPOSURE` | `-2.0` .. `+2.0` | `0.0` | Live brightness offset in EV (also adjustable live in the `F1` / `F10` menu). |
| `LARP_HDR` | `0`, `1` | `0` | Enables native HDR10 (`DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020`) when Windows HDR is on (also toggleable in the `F1` / `F10` menu; takes effect after restarting the game). |
| `LARP_HW_RT` | `0`, `1` | `1` (auto-disabled if GPU lacks DXR 1.1) | Controls DXR hardware ray tracing. When disabled (`LARP_HW_RT=0` or on GPUs without DXR 1.1), the clean-room `ambient` compute fallback activates automatically. |
| `LARP_AMBIENT` | `0`, `off`, `<share>`, `constant:<level>` | `0.8` when RT is inactive | Indirect-lighting fallback strength when DXR ray tracing is inactive (`0` / `off` disables; `VICTORY_AMBIENT` maps here). |
| `LARP_AMBIENT_SPECULAR` | `0`, `off`, `<share>[,<sky>]` | `0.6,0.25` when RT is inactive | Specular ray-miss fallback mixing indirect probe irradiance with bounded sky light (`0` / `off` disables; `VICTORY_AMBIENT_SPECULAR` maps here). |
| `LARP_AMBIENT_AIR` | `0`, `off`, `<multiple>` | `1.5` when RT is inactive | Bounds volumetric fog/air radiance relative to nearby ambient estimate (`0` / `off` disables; `VICTORY_AMBIENT_AIR` maps here). |
| `LARP_AMBIENT_ALPHA` | `0`, `off`, `on`, `<multiple>` | `1.0` when RT is inactive | Bounds translucent/alpha 32x16x64 radiance volume (`0` / `off` disables; `VICTORY_AMBIENT_ALPHA` maps here). |
| `LARP_RAYMISS_SKIP` | `0`, `1` | `1` | Skips opaque/alpha `CS_RayMiss` dispatches when RT and specular fallback are both off (`VICTORY_RAYMISS_SKIP` maps here). |
| `LARP_HDR_MAX_NITS` | `200..10000` | EDID | Overrides display peak luminance reported to the title in HDR10 mode. |
| `LARP_HDR_PAPER_WHITE` | `80..500` | `150` | SDR HUD / UI brightness in nits when `LARP_HDR=1`. |
| `LARP_MFG_UNLOCKER` | `0`, `1` | `0` | Loads `winmm.dll` from `mfg\` before D3D12/NGX init to unlock DLSS Frame Gen on RTX 30-series GPUs. |
| `LARP_MFG_UNLOCKER_DLL` | `<path>` | unset | Explicit path to MFGUnlocker `winmm.dll`. |
| `LARP_CVV` | `0`, `1`, `off`, `on` | `0` (`off`) | Opt-in NVIDIA NVAPI CPU-Visible VRAM (CVV) for NVIDIA GPUs with Resizable BAR / expanded BAR1 (> 256 MiB) when D3D12 `GPU_UPLOAD` is unavailable (e.g. RTX 20 Turing or Windows 10 / pre-24H2 RTX 30/40/50; also toggleable in `F1` / `F10` -> `nvapi_cvv`, applies on next start). |
| `LARP_FSR_FG_VERSION` | a version the AMD runtime offers, by name or part of it (`3.1`, `4.0`, `3.1.6`), or `default` | unset: the newest the runtime offers | FSR frame generation: pins the version its context is made with (`ffxOverrideVersion`). For RX 9000 cards whose 4.x frame generation misbehaves, `3.1` takes the older one. A version not offered, or a pin the runtime refuses, falls back to the newest, with a warning in `play.log`. |
| `LARP_FG_HUDLESS` | `0`, `off`, `false`, `no` to disable | on | Frame generation excludes the title's interface (DLSS-G `HUDLess` / FSR `HUDLessColor`) by capturing the frame before the UI composite. Set to `0` only if that capture misbehaves; frame generation then works as before it existed. |
| `LARP_FG_PACE_MADE` | `0` to disable | on | Frame generation paces the shown frames from when the GPU has made the first generated one, not from the title's present. Before, the generated frame reached the screen a generation's GPU time late while the title's own frame kept its slot, so the gaps alternated short and long (judder at an even frame count). `0` restores the old timing. |
| `LARP_FG_BACKEND` | `ngx`, `streamline` | `ngx` | Backend of DLSS frame generation. `ngx` is larp's own path (Windows and Wine alike). `streamline` is opt-in: NVIDIA Streamline (`sl.interposer.dll` + `sl.dlss_g`/`sl.reflex`/`sl.pcl`/`sl.common`, `nvngx_dlssg.dll`) is loaded before the device, the direct queue and swap chain are made through its proxies, and DLSS-G generates and paces frames at each present; Reflex then goes through Streamline. Without it, nothing of Streamline is loaded. Anything missing: a warning and the plain present. |
| `LARP_STREAMLINE_DIR` | `<path>` | first holding `sl.interposer.dll` of `<exe>\streamline`, `<exe>\dlss`, `LARP_DLSS_PATH` | Streamline's folder (`LARP_FG_BACKEND=streamline` only). |
| `LARP_STREAMLINE_VERIFY` | `0` to skip | on | Authenticode signature check of `sl.interposer.dll` before it is loaded (`LARP_FG_BACKEND=streamline` only). |
| `LARP_STREAMLINE_LOG` | `<folder>` | unset | Streamline's own verbose log in that folder (`LARP_FG_BACKEND=streamline` only). |
| `LARP_SL_BUFFERS` | `2..8` | `4` | Back buffers of the swap chain while Streamline owns it (`LARP_FG_BACKEND=streamline` only). |
| `LARP_DITTOSR_PATH` | `<folder>` | `dittosr\` beside `larp.exe` | Folder holding DittoSR's `amd_fidelityfx_dx12.dll` (and its `dittosr.ini`): the upscaler `dittosr` and the frame generator `ditto` in the `F1` / `F10` menu. DittoSR's frame generation is given the frame without the interface and the interface is put back over its frames unmoved (off with `LARP_FG_HUDLESS=0`). |
| `LARP_MOUSE_CAMERA` | `direct`, `1`, `native` / `stick`, `0`, `off`, `emulated` | `direct` (when MnK is on) | Direct 1:1 mouse camera (no stick deadzone/smoothing, automatic fallback in menus/wheels/unsupported builds); also configurable in `F1` / `F10 -> Controls` / `controls.ini`. Set to `stick` or `0` to restore emulated right-stick camera control; `LARP_MOUSE_CAMERA_SENS` sets radians per mouse count (default `0.0015`). |
| `LARP_WALK_KEY` | key name(s), e.g. `G` | unset (no walk key) | Hold to walk: the left stick is shortened to `LARP_WALK_SCALE`. `walk` in `controls.ini` wins. |
| `LARP_WALK_SCALE` | `0.1`-`0.95` | `0.4` | Left-stick length while the walk key is held (`walk_scale` in `controls.ini`). |
| `LARP_LMB_MELEE` | `0`, `1` | `0` | On foot and unarmed, LMB also presses X (melee); never with a weapon. Needs supported build (`lmb_melee`). |
| `LARP_ADS_SENS` | `0.1`-`2.0` | `1.0` | Look sensitivity multiplier while aiming a weapon on foot, stick and direct camera (`ads_sensitivity`). Needs supported build. |
| `LARP_STICK_DRAG_RANGE` | `50`-`5000` | `400` | Mouse counts from center to a full stick for the puzzle drag keys (`stick_drag_range`; keys `left_stick_drag` / `right_stick_drag`). |
| `LARP_FLIGHT_MOUSE` | `1` to enable | off | In an aircraft's pilot seat, with flight keys bound (`flight_*`), the mouse flies pitch / roll instead of turning the camera (`flight_mouse`). Needs supported build. |
| `LARP_MAP_MOUSE` | `0` to disable | on (mouse & keyboard) | Mouse on the world map: click = waypoint, drag = pan, wheel = zoom, right click = back. |
| `LARP_FIRST_PERSON` | `0`, `1` | `0` | The title's own first-person view (also the `F1` / `F10` `first_person` row and `F7` in game). Supported console build only. |

### Mods, AMD Workarounds, Performance & Diagnostics
| Variable | Values | Default | Description |
|---|---|---|---|
| `LARP_NO_MODS` | `0`, `1` | `0` | Skips loading `.dll`/`.asi` files from `mods\` and skips `victory_on_title_mapped` host extension callbacks when `1`. |
| `LARP_TITLE_MEMORY` | `title`, `process` | `process` | What `XMemGetWorkingSetStatistics` tells the title it uses. `process`: everything the process has committed (larp's own memory included). `title`: only the title's own memory (its `XMemVirtualAlloc` reservations' committed pages, its default-allocator blocks and its physical pages); the `title memory:` info line then shows both. Another value is taken as `process`, with a warning. |
| `LARP_LOAD_DLLS` | `<path>;<path>` | unset | Additional native GDK host extension DLLs to load, by full path. When `LARP_NO_MODS` is not `1`, each DLL loaded here or from `mods\` that exports the C ABI callback `victory_on_title_mapped` receives the mapped title image header (`TitleInfo` v1) before title code runs. `VICTORY_LOAD_DLLS` is read too. |
| `LARP_AGILITY` | `0` (`off`, `system`) | unset (Agility SDK 1.620 from `D3D12\`) | Runs on Windows' own system D3D12 runtime instead of the bundled Agility SDK (buffer views then fall back to by-element). Without a `D3D12\D3D12Core.dll` beside `larp.exe`, or with another version there, larp automatically selects that version. Useful for bisecting `0x887A0005`. |
| `LARP_SKIP_INTRO` | `0`, `1` | `0` | Skips only the intro movie (the first movie, when its size and length are the intro's), straight to the menu. No later movie is skipped, so in-world screens such as the TV keep playing. Ignored when `LARP_SKIP_BINK` is set. |
| `LARP_SKIP_BINK` | `0`, `1`, `all` | `0` | `1` skips every Bink movie that does not loop, for the entire run: logos and intros, but also in-world movies, so the TV shows a solid green screen. `all` skips looping movies too (menu backgrounds then stay dark). To skip just the intro use `LARP_SKIP_INTRO=1`. |
| `LARP_TITLE_WATCHDOG` | `0` | unset (active) | Set `0` to tell the title's 30-second frame-loop watchdog thread on the known build to exit so long stalls do not abort at `+0x23cf683`. |
| `LARP_CHILD_GUARD` | `0`, `1` | `1` (active) | Guards null-vtable child-entity traversal crashes (`0xc0000005` at `+0xdab0f1`/`+0xdab162` on the supported build) via clean-room entry stubs (`0` disables). |
| `LARP_STACKS_AT_KILL` | `0`, `1` | `0` | Prints every thread's unwound stack to stderr on the first intentional zero-address write crash to help diagnose stalled threads. |
| `LARP_IME_DETACH` | `0`, `1` | `1` | Detaches Windows IME context association on the title window so CJK/IME key presses do not stall input (`0` disables). |
| `LARP_SOUND_THREADS` | `0`, `1` | `1` | Registers audio playback/decoder threads in Windows MMCSS `"Pro Audio"` via dynamically loaded `avrt.dll` (with `THREAD_PRIORITY_ABOVE_NORMAL` fallback) and paces 1–2 ms waits (`0` disables). |
| `LARP_HOST_NAME` | `<file name>` (e.g. `host.exe`) | unset | From the start of `run --execute` until the mods are loaded (a `winmm.dll` proxy beside `larp.exe`, MFG Unlocker, `mods\`; a library loaded early, such as NVIDIA's, can pull the proxy in on its own), the process' main module goes by this file name, in the same folder, for mods that only start in a host program they know (`GetModuleFileNameW(NULL)` in their `DllMain`). Put back right after, so larp's own path is unchanged. `winmm.dll` is delay-loaded, so a proxy beside `larp.exe` is loaded by full path at that point instead of at process start; the log and the run summary name the `winmm.dll` in use. |
| `LARP_TRAINER` | `0`, `1` | `0` | Maps Z-ROX shared controller-hold page at `0x5A52_4F58_0000`. |
| `LARP_AMD_GLASS_PREPASS` | `0`, `1` | `0` on native Windows AMD, `1` elsewhere | Keeps breakable-glass shader `cad3ecfdcdcf2a7d` when `1` (`0` skips; defaulted to skipped only on native Windows AMD to prevent `amdxc64` crashes while allowing Wine/Proton RADV to keep it). |
| `LARP_LEAVE_OUT` | `<hash1>,<hash2>` (optional `0x` prefix) | unset | Comma-separated 16-hex-char shader hashes whose pipelines should be skipped. Invalid non-empty entries are ignored and logged. |
| `LARP_PRELOAD_THREADS` | `low`, `medium`, `high`, `max`, `<1..32>` | auto (`<= 16` / `<= 8` during menu warmup; `<= 4` on Windows RDNA 4; `(logical / 6).clamp(1, 3)` in-world) | Worker thread count for background shader/pipeline compilation. When unset, native Windows RDNA 4 GPUs (RX 9000 / Radeon AI PRO R9000) cap default warmup workers at `4` to avoid `amdxc64.dll` hangs, while RDNA 2/3 AMD and other GPUs compile across all available cores within RAM limits (`<= 16` above 16 GiB, `<= 8` otherwise), then throttle to `(logical / 6).clamp(1, 3)` active workers at `THREAD_PRIORITY_LOWEST` once in-world. |
| `LARP_PRELOAD` | `0`, `1` | `0` | Pipeline preload run: makes the pipelines earlier runs listed, saves the list and blobs, then exits before any input, so the next start's menu hold is short. `LARP_PRELOAD_FLUSH_S` (default `10`) is the wait for the blob writer before exiting. |
| `LARP_WORKER_STACK_MB` | `0`, `<1..1024>` | `64` under Wine, Rust default elsewhere | Stack size of the pipeline worker threads. Under Wine, vkd3d-proton's DXIL to SPIR-V translation can recurse past the 2 MiB default. Reserved, not committed. `0` = Rust default (2 MiB). |
| `LARP_GUARD_HOT` | `<ms>`, `0`, `auto` | `auto` under Wine (`20..200` ms adaptive), `0` elsewhere | Controls write-guard cooldown on guarded memory blocks. Under Wine, `auto` adapts the cooldown window dynamically from recent frame times (`0` = off, `<ms>` = fixed ms). |
| `LARP_WINE_NO_SPARSE` | `0`, `1` | `1` on non-AMD under Wine, `0` elsewhere | Disables reserved (tiled) buffers for RT structures, positions pool, and streamed geometry, allocating whole buffers instead. Works around NVIDIA Linux/Proton GPU VA mapping failures (`0` = keep reserved buffers). |
| `LARP_COMPILE_ASYNC` | `0`, `1` (`true`, `on`) | `0` (off — synchronous waits) | Opt-in async in-world PSO compilation: when `1` (`true`/`on`), in-world non-screen graphics & quad PSOs compile asynchronously on workers without blocking draw submission (`screen_pass`, `lasting` compute/bakes, and `LARP_CULL_FIRST` shaders still wait synchronously). Off (`0`) by default so world geometry never turns invisible or pops in on partial caches or slower CPUs. |
| `LARP_CULL_FIRST` | `0`, `1` | `1` | Keeps visibility, depth-pyramid, and batch-cull compute dispatches (`DepthPyramid`, `BatchCull`, `CS_Visibility`, `CullMaskPass`) synchronous even when async graphics compilation is active (`0` disables). |
| `LARP_PIPELINE_WAIT_MS` | `sync`, `<ms>` (e.g. `8`) | unset (synchronous waits; async when `LARP_COMPILE_ASYNC=1`) | Per-frame worker-only wait budget (ms) for in-world non-screen graphics PSOs without compiling on the draw thread (unless `LARP_COMPILE_ASYNC=0`); `sync` disables async deferral and forces blocking waits for every PSO. |
| `LARP_QUAD_VARIANT_WAIT` | `1` | off | Makes draws wait for non-lasting quad mask variants instead of falling back to the base pipeline while workers compile them (`1` restores waiting). Quad mask variant retention automatically pauses if Windows commit/RAM headroom drops below guard thresholds or card VRAM in use reaches the layer's target (budget less a sixteenth, at least 256 MiB), and VRAM-guarded retention resumes once card memory headroom recovers. |
| `LARP_DRAWN_PIPELINE_LIMIT` | `default`/unset, `unlimited`, `none`, `0`, or a count | `5120` | Maximum number of previously-used graphics pipelines (`used-pipelines.txt`) kept resident during warmup before a draw in this run asks for them (`default`, `unlimited`, `none`, or unset use the `5120` cap; `0` disables unasked warmup residency; `N` caps at `N`). Also pauses automatically if free physical RAM falls below 2 GiB or card VRAM in use reaches the layer's target. Never drops an in-use pipeline and leaves disk caches untouched. |
| `LARP_WARM_MANIFEST` | `0`, `off`, `false`, `no` to disable; `verify` | on | Keeps `warm-manifest-v1.bin` beside the compiled pipelines (`pipelines\blobs-*\`): for each pipeline compiled in an earlier run of the same build, the name of its file there, so the next start skips a pipeline whose file is already on disk without translating its shaders first. Only used with compiled pipelines kept on disk. Another build, driver, D3D12 runtime, replacement shaders, translation setting, or any other `LARP_`/`VKD3D_` setting except runtime-only ones (`LARP_LOG`, `LARP_PRELOAD*`, `LARP_KEEP_*`, `LARP_QUAD_PREWARM`, `LARP_DRAWN_PIPELINE_LIMIT`, `LARP_SCREENSHOT_DIR`, `LARP_TRACY_*`, ...) starts a new manifest by itself. `verify` translates each such pipeline anyway, warns of any entry naming a different file, and replaces it. |
| `LARP_SCREENSHOT_DIR` | `<folder>` | `%LOCALAPPDATA%\victory\screenshots` | Output folder for lossless full-resolution `F12` D3D12 swapchain backbuffer screenshots (`minivi-YYYYMMDD-HHMMSS.png`), written atomically via `.png.part` + rename. |
| `LARP_REFUSE_PIPELINES` | `<hash>,...` | unset | Comma-separated 16-hex-char shader hashes whose pipelines are refused (paired with `ExecuteIndirect` compute-refusal argument guarding). |
| `LARP_DRIVER_CACHE_TRIM` | `<seconds>`, `0` | `60` | Background interval in seconds for working-set trimming (`VirtualUnlock`) of mapped NVIDIA `dxcache` files (`0` disables). |
| `LARP_DRIVER_CACHE_PRESSURE_MB` | `<MiB>`, `0` | `3072` | Available physical RAM threshold (MiB) below which an out-of-schedule NVIDIA `dxcache` working-set trim triggers immediately (`0` disables pressure re-trims). |
| `LARP_LIST_KEEP_KB` | `<KiB>` | `64` | Maximum retained capacity per host command-list CPU staging vector across resets (prevents long-session heap growth). |
| `LARP_FILLED_LEVELS` | `0`, `1` | `1` | Clamps texture SRVs to mip levels whose pages are mapped, eliminating black streamed-mip flashes (`0` disables). |
| `LARP_PRESENT_WAIT` | `0`, `1`, `3` | `0` (off) | Opt-in GPU frame completion wait to eliminate black-texture flicker from late CPU overlap (`0` = off, `1` = wait after `present_ahead` in `Host::present`, `3` = record `PRESENT_PENDING` at `present_ahead` and wait after `card_before` before `sends_signal`). |
| `LARP_TITLE_PRIORITY_MAX` | `-1..=2`, `off`, `none` | `1` | Upper clamp for non-`TIME_CRITICAL` title threads in `SetThreadPriority` HLE (`off` or `none` disables clamping; `THREAD_PRIORITY_TIME_CRITICAL` is always preserved). |
| `LARP_LANGUAGE` | `auto`, `en`, `de`, `fr`, `es`, `pl`, `pt-BR`, `tr`, `zh-CN`, `zh-TW` | `auto` (OS UI) | UI/overlay/CLI language (also switchable live in the `F1` / `F10` menu or via `--lang`). |
| `LARP_WAIT_SPIN_US` | `<0..200>` (clamped; `0` disables) | `0` (off) | Opt-in busy-poll window (µs) before blocking for all title-imported non-alertable single-object waits (`WaitForSingleObject` / `WaitForSingleObjectEx`); start at `50` and benchmark since longer spins can hurt frame time. |
| `LARP_DSTORAGE_WORKERS` | `<1..64>` (clamped) | `(cores / 2).clamp(2, 6)` (capped at `4` up to 16 GiB RAM, `4` if core count undetermined) | Worker thread count for DirectStorage decompression (unset default caps <= 16 GiB RAM systems at 4 workers and reserves cores above 6 while sharing RAM with pipeline compilation and staging buffers; explicit values are not RAM-capped). |
| `LARP_DSTORAGE_STAGING_MB` | `<16..512>` | `32` | DirectStorage staging buffer size in MiB for fast NVMe drives. |
| `LARP_DSTORAGE_CACHE_GB` | `0`, `off`, `<GiB>` | `8` (requires >= 20 GiB free space) | Unpacked DirectStorage ring-buffer disk cache cap in GiB (`0`/`off` disables). |
| `LARP_DSTORAGE_HIT_DIRECT` | `0`, `1` | `1` | Streams DirectStorage disk cache hits directly into transient destination buffers (`0` stages first). |
| `LARP_DSTORAGE_CACHE_CHECK` | `0`, `1` | `0` | Diagnostics builds only: re-decodes DirectStorage cache hits to verify cache payload integrity (`1` enables). |
| `LARP_NO_ADVISOR` | `0`, `1` | `0` | Silences startup NVIDIA shader heap and XMP/EXPO RAM speed warnings. |
| `LARP_D3D12_DEBUG` | `0`, `1` (also `off`/`false`/`no`/empty and `on`/`true`/`yes`; case and surrounding whitespace ignored; any other value turns it on with a warning) | `0` | Enables the Windows D3D12 debug layer (requires Graphics Tools optional feature). |
| `LARP_D3D12_GBV` | `0`, `1` (same switch syntax as `LARP_D3D12_DEBUG`) | `0` | Enables D3D12 GPU-based validation when `LARP_D3D12_DEBUG` is on (and keeps the frame watchdog fed during validation). |
| `LARP_D3D12_DRED` | set / unset | unset | Device-removed data: on a device removal the log names the command each list stopped at and the faulting GPU address. Small CPU cost. |
| `LARP_BYTE_VIEWS` | `0` | unset (on where supported) | `0` makes every buffer view by element instead of `ID3D12Device15::TryCreateShaderResourceView` byte-offset views. For bisecting `0x887A0005`. |
| `LARP_SHADER_REPLACE` | `<folder>`, `0` | `bin\shader-replace` | Folder of replacement shaders; `0` runs every shader as translated (no folder needed). For bisecting `0x887A0005`. |
| `LARP_BCPACK_OLD_BC7` | `0`/`off` to opt in to post-`v1.1.2` 32-index BC7 reading | `1` (known-good `v1.1.2` reading) | Defaults to `1` to prevent upstream #285 / #252 all-black world textures regressions. |
| `LARP_FAST_HEAP_TABLES` | `1`/`on` to enable (takes effect on restart) | off | Experimental fast-path `(list.id(), heaps)` cache check in `draw::State::heap_buffers` and `view_shifts`. |
| `LARP_OPT_COPY_BATCH` | `1`/`on` to enable (takes effect on restart) | off | Experimental path unifying disjoint `pieces_send` + `small_send` + `heapfeed` copies into one `copy_send`, sorting/coalescing contiguous copies, and ordering overlapping runs on one `ID3D12GraphicsCommandList7` with a `COPY_DEST` global enhanced barrier. |
| `LARP_OPT_VIEW_MIRROR` | `1`/`on` to enable (takes effect on restart) | off | Experimental path skipping redundant `null_for` D3D12 calls via per-slot `null_kind`, shadowing `strides` to avoid no-op WC GPU memory flushes, and using a lock-free `is_buffer` bitset in `HostHeap::note_buffer`. |
| `LARP_OPT_LIST_REUSE` | `1`/`on` to enable (takes effect on restart) | off | Experimental path skipping redundant `HostList::clear()` in `HostList::reset()` on already-released lists, guarding empty `own_back()`, and batching `SPARE_STATES`/`IDLE` locks in `list::recycle()`. |
| `LARP_OPT_RELEASE_HELD` | `1`/`on` to enable (takes effect on restart) | off | Experimental path skipping contention on `RELEASING` during speculative `queue::release_held` calls (`try_lock` + `RECHECK` handoff), and dropping completed release-only COM uploads/shadows on a bounded low-priority `larp-reaper` thread. |
| `LARP_OPT_SKIP_UNTOUCHED_LISTS` | `0`/`off`/`false` to disable | on | Skips submitting untouched empty title-owned command lists (no deferred work, named textures, buffer/global barriers, or occlusion queries) to `ExecuteCommandLists`. Set to `0` to restore submitting empty lists. |
| `LARP_BVH_FENCES` | `0`, `1` | `1` on AMD, `0` on NVIDIA | Shader translation: emits a UAV memory fence (`dx.op.barrier(2)`) before atomics in spilled BVH builders. Cached in shader key. |
| `LARP_COHERENT_VIEWS` | `0`, `1` | `1` on AMD, `0` on NVIDIA/Intel | Shader translation: marks UAVs globally coherent and adds no-op stores on read-only typed heap UAV loads in barrier-exchanging compute shaders, preventing AMD RDNA WGP dual-CU stale cache reads (open/tearing character mouths / face geometry). Cached in shader key. |
| `LARP_HEAP_FIRST_LANE` | `0`, `1`/`pixel`, `all` | `pixel` on AMD (`RX 6000` / `RX 7000` / `RX 9000`), `0` elsewhere | Shader translation: reads non-constant uniform heap indices once per wave (`WaveReadLaneFirst`) before `createHandleFromHeap` (pixel programs on AMD by default to prevent `device_removed` while keeping compute shaders safe). Cached in shader key. |
| `LARP_VIEW_HEAP` | `uncapped` or unset | unset (`PORTABLE_VIEWS` = `1,000,000` slots) | Host view heaps default to `PORTABLE_VIEWS` on all adapters so embedded replacement HLSLs match `HEAP_VIEW_SLOT`; set `uncapped` to opt in to `UNCAPPED_VIEWS` (`2,097,152` slots) where supported. |
| `LARP_HEAP_NONUNIFORM` | `0`/`none`, `compute`, `all`, `<hash>,...` | `3e28ebd6128bd351,3e7c51f5a390d0f0` on RDNA 2 (RX 6000, also under Proton), `none` elsewhere | Shader translation: marks non-constant heap indices as `NonUniformResourceIndex` for matching programs. Cached in shader key. |
| `LARP_SKIP_PIPELINES` | `<hash>,...` | `06a8af4c912176a2` on RDNA 4 (RX 9000), unset elsewhere | Skips draws and dispatches whose pipeline contains any named 16-digit shader hash. Set empty to draw all pipelines. |
| `LARP_QUAD_LIVE` | `0`, `1` | `1` | Shader translation: controls pixel live-quad helper tests (`0` disables, `1` restores default). Cached in shader key. |
| `LARP_RDNA_FLOAT` | bitmask (`0`..`15` or `0x0`..`0xf`) | `15` on AMD RDNA, `0` elsewhere | Shader translation: RDNA native float forms (`1` max/min, `2` legacy mul, `4` med3, `8` fract). Cached in shader key. |
| `LARP_LOOP_EXIT` | `0`, `1` | `1` on AMD Windows (outside Wine), `0` elsewhere | Shader translation: folds dedicated single-predecessor loop latches through the loop's exit to reduce AMD VGPR register pressure. Cached in shader key. |
| `LARP_JOIN_EDGES` | `0`, `1` | `1` on AMD Windows (outside Wine), `0` elsewhere | Shader translation: omits empty edge blocks leading into joins to reduce AMD VGPR pressure. Cached in shader key. |
| `LARP_EARLY_DEPTH` | `0`, `1` | `1` | Shader translation: controls `ForceEarlyDepthStencil` on eligible pixel programs (`0` disables). Cached in shader key. |
| `LARP_LOOP_LIMIT_KEEP` | `0`, `1` | `0` | Shader translation: pixel lanes reaching the loop iteration limit return without `discard` when `1`. Cached in shader key. |
| `LARP_HOST_MAX_WAVE` | `32`, `64` | GPU max wave width | Overrides the maximum wave width assumed during shader translation when supported by the adapter. |
| `LARP_HOST_RDNA` | `0`, `1` | `0` | `larp translate`: enables AMD RDNA float forms offline without creating a D3D12 device. |
| `LARP_FSR_VERSION` | version prefix (e.g. `3`, `3.1`, `4.0.1`) | runtime default | Forces a specific FidelityFX upscaler provider version via `ffxOverrideVersion` (`VICTORY_FSR_VERSION` maps here). |
| `LARP_AUDIO_OFFLOAD` | `0`, `1` | `1` | Global toggle for asynchronous APU Opus decode and DSP convolution worker threads (`VICTORY_AUDIO_OFFLOAD` maps here). |
| `LARP_APU_ASYNC` | `0`, `1` | `1` | Offloads APU Opus decoding and sample-rate conversion to bounded worker threads (`VICTORY_APU_ASYNC` maps here). |
| `LARP_APU_THREADS` | `1..16` | `4` | Worker thread count for asynchronous APU decoding (`VICTORY_APU_THREADS` maps here). |
| `LARP_DSP_ASYNC` | `0`, `1` | `1` | Offloads mono 1024-sample DSP convolutions to bounded worker threads (`VICTORY_DSP_ASYNC` maps here). |
| `LARP_DSP_THREADS` | `1..8` | `2` | Worker thread count for asynchronous DSP convolution (`VICTORY_DSP_THREADS` maps here). |
| `LARP_DSP_CONVOLVE` | `0`/`off`/`false`/`no` to silence, `1` | `1` | Enables or mutes mono audio DSP convolutions (`VICTORY_DSP_CONVOLVE` maps here). |
| `LARP_DSP_GAIN` | `0.0..4.0` | `1.0` | Linear gain multiplier applied to computed mono DSP convolutions on top of the `1 / FFT_SIZE` IFFT scale (`VICTORY_DSP_GAIN` maps here). |
| `LARP_AUDIO_PRIORITY` | `0`, `1` | `1` | Raises the XMA decoder thread into Windows' `"Pro Audio"` MMCSS class (`0` keeps normal priority). |
| `LARP_AUDIO_BUFFER_MS` | `0..500` | `60` | Lead PCM buffer (ms) kept decoded ahead of each XMA ring; `advance_read` refills freed blocks via non-blocking `try_lock`. |
| `LARP_XMA_HOLD_MS` | `0..1000` | `50` | Hold duration (ms) before flushing an XMA voice's overlap tail when both inputs run dry so late refills continue smoothly. |
| `LARP_XMA_REFILL` | `0`, `1` | `1` | Allows an ended XMA voice to continue decoding if an input buffer is refilled while the context remains enabled. |
| `LARP_XMA_CARRY` | `0`, `1` | `1` | Reads XMA frames that cross an input buffer boundary continuously into the next buffer (`0` drops boundary frames). |
| `LARP_XMA_KEEP_DRY` | `0`, `1` | `0` | Holds a voice dry mid-frame indefinitely until refilled or disabled (`1` enables). |
| `LARP_LOW_MEMORY` | `keep`, `leave` | auto (keeps when host allocations land < 4 GiB outside Wine) | Reserves free low-4 GiB ranges as placeholders at startup so 32-bit title reservations succeed when Windows bottom-up ASLR is disabled. |
| `LARP_NVIDIA_SHADOW_REPLACE` | `0`, `1` | auto (skipped on Windows NVIDIA `616.00..621.00`) | Overrides skipping replacement shader `191ecaed66eea3b1` on affected NVIDIA drivers (`1` forces replacement, `0` forces translated fallback). |
| `LARP_ALIAS_SHARE` | `0`, `1` | auto (`1` if budget < 12 GiB) | Forces alias pool host copies to share memory (`1`) or remain separate (`0`), overriding the automatic 12 GiB budget threshold. |
| `LARP_KEPT_MIPS_MB` | `<MiB>` | `target/32` (`128..256 MiB`) under 11 GiB target; `target/24` (`128..512 MiB`) at/above 11 GiB | Overrides the kept unused mip texture cache ceiling in MiB (`0` disables keeping unused mips), and still applies when no card budget is reported. |
| `LARP_MAX_TEX_DIM` | `0`/`off`/`none`/`unlimited`/`uncapped`, or pixel cap (`>= 64`) | `0` (off) | Explicit maximum width/height in pixels for streamed texture mips; clamps requests down the mip chain and skips unnecessary finer-mip detiling while bypassing CPU-read, shifted cubemap, 3D, and single-mip textures. When `LARP_DYNAMIC_VRAM` is active, the tighter non-zero cap applies. |
| `LARP_DYNAMIC_VRAM` | `0`/`off`/`false`/`no` to disable, `1` | `1` (on) | 4-stage graduated DXGI VRAM pressure governor: steps smoothly (`2048px -> 1024px -> 1024px + -1 band -> 512px + -2 bands`) when VRAM exceeds budget (`>= 2 s`) or target (`>= 5 s`), holds steady in the neutral band, and recovers after `>= 15 s` with sufficient headroom. Respects user texture detail (`F10` / `settings.ini`) as a floor (`max(user, auto)`) and `LARP_MAX_TEX_DIM` as a ceiling (`min`). |
| `LARP_HOST_RAM_FLOOR_MB` | `<MiB>`, `0` | `768` | Least free physical RAM (MiB) for making a new card-side shadow copy; below it copies stay on the host instead (`0` disables). Uploads returning host memory are never gated. |
| `LARP_DXC_JOBS` | `1..16` | `min(cores, 4)` | Build-time worker cap for parallel `dxc` replacement shader compilation (`> 150 KiB` heavy shaders remain serialized). |

### Native-resolution capture bursts

Set `LARP_CAPTURE` to an existing capture folder and `LARP_CAPTURE_NATIVE=1` to save
on-demand numbered PNGs at the presented image's native pixel dimensions. For example,
set `LARP_CAPTURE_FRAMES=8`, then create an empty file named `now` inside the capture
folder during the session. The runtime consumes the file and saves the eight numbered
frames in the burst. This preserves one-pixel details for frame-to-frame comparisons.

Routine numbered captures and render-target dumps keep their half dimensions. F12
screenshots use their existing path. At a given source resolution, a native burst
samples four times as many pixels per frame as an even-sized half-resolution capture.
