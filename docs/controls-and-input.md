# Controls, Mouse & Keyboard, DualSense & Trainer Guide

---

## 1. Mouse & Keyboard (`LARP_CONTROLS=auto|mnk|pad`)

Stock `larp` only supported keyboard-as-gamepad buttons with no mouse input. Our **Enhanced Fork (v2+)** adds Raw Input (`WM_INPUT`) mouse camera look, mouse triggers, scroll-wheel cycling, PC keyboard key-cap prompts, and customizable `controls.ini` keybinds.

### Capturing & Releasing the Mouse
- In `auto`, an active physical controller takes priority. Keyboard/mouse mapping returns after the last active pad has been idle for 300 ms, or immediately when it disconnects. `mnk` keeps the configured bindings available regardless of past controller input.
- While captured, a sampled short button/trigger press remains available to the next current pad reading for up to 100 ms. This does not change key bindings, extend mouse movement or generate repeated presses.
- **Capture mouse:** Wait for startup shader compilation to finish, then **left-click inside the game window** (when no controller is active, or anytime when `LARP_CONTROLS=mnk`).
- **Release mouse:** Press **`F1`** or **`F10`** (opens the settings overlay) or **`Alt+Tab`** out of the window.

### Default PC Keyboard & Mouse Bindings

| Action | Default Key / Mouse Button | Xbox Equivalent |
|---|---|---|
| **Move / Steer** | `W` `A` `S` `D` | Left Stick |
| **Camera Look / Aim** | **Mouse Movement** *(or `I` `J` `K` `L`)* | Right Stick |
| **Shoot / Accelerate (Gas)** | **Left Mouse Button** *(or `X`)* | Right Trigger (`RT`) |
| **Aim / Brake / Reverse** | **Right Mouse Button** *(or `Z`)* | Left Trigger (`LT`) |
| **Sprint** | `Left Shift` | `A` |
| **Confirm / Accept** | `Enter` | `A` |
| **Jump / Handbrake** | `Space` | `X` |
| **Reload / Cancel / Back** | `R` / `Backspace` | `B` |
| **Enter / Exit Vehicle** | `F` | `Y` |
| **Interact / Context** | `E` | D-Pad Right |
| **Weapon Wheel** | `Tab` / **Mouse Side Button 4** | Left Bumper (`LB`) |
| **Take Cover** | `Q` / **Mouse Side Button 5** | Right Bumper (`RB`) |
| **Cycle Weapons / D-Pad Left-Right** | **Mouse Scroll Wheel** | D-Pad Left / Right |
| **Crouch / Stealth** | `Left Ctrl` | Left Stick Click (`L3`) |
| **Look Behind** | `C` / **Middle Mouse Click** | Right Stick Click (`R3`) |
| **Phone / D-Pad** | `1` `2` `3` `4` *(or Arrow Keys)* | D-Pad Up / Down / Left / Right |
| **Camera Mode / View** | `V` | View / Select |
| **Pause / Map** | `Esc` / `P` / `M` | Menu / Start |
| **MiniXS Settings Menu** | **`F1`** / **`F10`** | — |
| **MiniXS Performance Overlay** | **`F3`** | — |
| **Full-Res Backbuffer Screenshot** | **`F12`** | — |
| **Borderless Window Toggle** | **`Alt + Enter`** | — |

- **Screenshots (`F12`):** Press `F12` at any time (with either KB+M or a controller active, with or without the `F1`/`F3`/`F10` overlays visible) to capture the full-resolution D3D12 swapchain backbuffer losslessly to `%LOCALAPPDATA%\victory\screenshots\minixs-YYYYMMDD-HHMMSS.png` (override via `LARP_SCREENSHOT_DIR`).

### Controls profiles
`F1` / `F10` → Controls starts with a **Controls profile** row. **Modern PC (default)** is the built-in layout above (the ini names follow Xbox buttons: `sprint` is A, `jump` is X, `crouch` is L3). **Classic PC** maps traditional PC action-game keys onto the title's Default pad scheme so the in-game *effects* match: `Shift` runs (L3, not A), `Space` jumps (A, not X), `Ctrl` crouches (B, not L3), `F`/`E` interact or enter (Y), `Q` takes cover (RB), `Tab` is the loadout (LB), `C` looks behind (R3), `Caps Lock` is Focus, `Mouse3`/`B` melee (X), `V`/`M` the map (View), `T` the phone, and — in a vehicle — `G` horn (L3), `Q` radio / vehicle menu (D-pad Left), `H` headlights (B), `Space` handbrake (A); in an aircraft's pilot seat the flight keys (below); `Mouse4` / `Mouse5` held for the puzzle drag (below). A `profile = classic` file written before those keys existed stays Classic PC and takes them at the next start. Picking a preset replaces every binding (sensitivity and the other options stay); changing even one binding turns the profile into **Custom**. It is saved as `profile = modern|classic|custom` in `controls.ini`; a file without that line is Modern PC when it binds nothing, Classic PC when it holds exactly that layout, and Custom otherwise, so existing files keep working unchanged. This Classic PC mapping is for the title's **Default** control scheme.

In **F1 / F10 → Controls**, mouse sensitivity, invert Y, wheel direction and vehicle auto-center remain editable even when their environment variables are set. On startup, each row uses the value in `controls.ini` if present. Otherwise it starts from `LARP_MOUSE_SENS`, `LARP_MOUSE_INVERT_Y`, `LARP_WHEEL_SCROLL_INVERT` or `LARP_VEHICLE_AUTO_CENTER`, respectively. Selecting a value saves it in `controls.ini` for the next launch. Mouse and wheel changes take effect immediately. Vehicle auto-center takes effect immediately when its camera hook is active.

### Optional Vehicle Controls (off by default)
- **Keyboard driving** (`keyboard_driving = 1` in `controls.ini`, or `LARP_KEYBOARD_DRIVING=1`): in the driver's seat (not aircraft), `W` / `S` are gas / brake, `Shift` / `Ctrl` lean, and the right / left mouse buttons are `LB` / `RB`.
- **No vehicle camera auto-center** (`vehicle_auto_center = 0`, or `LARP_VEHICLE_AUTO_CENTER=0`): in a vehicle the camera stays where you left it.
- **Horn / radio / headlights** (`horn = G`, `radio_wheel = Q`, `headlights = H` in `controls.ini`; unbound by default): while driving with `keyboard_driving` on, hold to sound the horn (`LS`), send D-pad Left (radio on foot, indicator / vehicle menu at the wheel), or toggle headlights (`B`). The key's on-foot action is replaced at the wheel.
- **Pilot-seat flight keys** (`flight_throttle_up/down`, `flight_yaw_left/right`, `flight_pitch_down/up`, `flight_roll_left/right`, `flight_fire`, `flight_gear`; unbound by default, the **Classic PC** profile binds the keys below): in the pilot's seat of a plane or helicopter the keys send the title's aircraft pad inputs: throttle / climb `RT`, brake / descend `LT`, yaw left / right `X` / `B`, pitch and roll on the left stick, fire `RB`, landing gear `L3`. Classic PC profile defaults: `W` or `Num8` nose down, `S` or `Num5` nose up, `A` or `Num4` roll left, `D` or `Num6` roll right, `Q` or `Num7` yaw left, `E` or `Num9` yaw right, `Num+` / `Num-` throttle up / down (`LMB` / `RMB` are `RT` / `LT` as always), `Space` or `Num0` fire, `G` landing gear. NumLock must be on for the numpad keys. A key bound to flying does only that while flying; `LMB` / `RMB` stay `RT` / `LT` unless claimed by a flight binding. `flight_mouse = 1` (or `LARP_FLIGHT_MOUSE=1`, off by default) flies pitch / roll with the mouse instead of turning the camera.

These require the supported console build (checked at start) and change nothing when left off.

### Puzzle drag (swipe / drag / turn minigames)
Mouse movement normally feeds the right stick as a *speed* (it springs back to the center about 40 ms after the mouse stops) or, with `LARP_MOUSE_CAMERA=direct`, the camera only; the move keys give the left stick eight full-length directions. Minigames that want a stick *held* at an angle, pushed part-way, or turned round smoothly are hard that way.

`left_stick_drag` / `right_stick_drag` (unbound by default; the **Classic PC** profile binds `Mouse4` / `Mouse5`, the side buttons): hold the key and move the mouse; that stick follows the mouse like a thumb on the stick, stays where you leave it while the key is held, and recenters on release. Circling the mouse turns the stick round its rim. The camera pauses while a drag key is held. `stick_drag_range` (mouse counts from center to a full stick, default 400; `LARP_STICK_DRAG_RANGE`) sets how far to move. A side button bound to a drag no longer presses `LB` / `RB` (`Tab` / `Q` still do in the Classic PC profile).

### Customizing Keybinds & Sensitivity (`controls.ini`)
`controls.ini` is **optional** (defaults work automatically without creating it). To customize bindings or sensitivity:
1. Copy [`docs/controls.example.ini`](controls.example.ini) into your main **`Larp\`** folder and rename it to **`controls.ini`** (next to `options.ini`).
2. Edit any key or sensitivity value and restart the game.

F10 saves `controls.ini` as UTF-8. It reads UTF-16 files with a byte order mark and converts them to UTF-8 on the first save. Editing a setting or binding preserves an existing UTF-8 byte order mark. **Reset defaults** in the classic menu writes a fresh UTF-8 file without one.

### Showing PC Key-Cap Button Prompts In-Game
With `LARP_PROMPTS=auto` (the default) key caps are chosen at start when `LARP_CONTROLS=mnk` is set or no controller is connected. To force them anyway (for example with a pad plugged in), set in `Larp\bin\launch.ps1`:
```powershell
$env:LARP_PROMPTS = 'keys'
```

---

## 2. PlayStation DualSense / DualSense Edge / DualShock 4

Enhanced `larp.exe` includes **native HID support** over **both USB and Bluetooth** — no third-party remappers needed!

1. **Close DS4Windows and Steam completely** before launching! Both tools intercept or create virtual Xbox controllers that conflict with native HID polling.
2. Connect your DualSense or DualShock 4 via USB or Bluetooth and launch `series-s.cmd` or `series-x.cmd`.
3. **PlayStation Prompts** (`Cross`, `Circle`, `Square`, `Triangle`, `L1`–`R2`, `Touchpad`) activate **automatically** when `LARP_PROMPTS=auto` detects a PlayStation controller.
4. **Full PS5 DualSense Features** activate **automatically** whenever a PlayStation pad is connected — including pads woken from sleep or plugged in **after** `larp` starts (supported console build; Xbox controllers keep stock Xbox rumble and trigger behavior while no PlayStation pad is connected, and `LARP_PROMPTS=auto` is still chosen once at start):
   - **Adaptive Triggers** (`LARP_DS_TRIGGERS=1`, default auto): byte-accurate PS5 trigger effects (`Weapon`, `Feedback`, `MultiFeedback`, `Slope`, `Vibration`, `MultiVibration`) on L2 & R2 over USB and Bluetooth. Active triggers are automatically released (`0x05`) and rumble motors stopped on disconnect and exit so triggers do not stay stiff.
   - **R2 Vehicle Throttle Notch** & **PS5 Rumble Curve**: PS5 70% R2 car throttle bump and PS5 dual-motor rumble split.
   - **Dynamic Light Bar**: follows the title's live PS5 light bar effects (also on DualShock 4 over USB & Bluetooth) unless overridden via `LARP_DS_LIGHTBAR` or F10.
   - **USB Audio Haptics (`PadHaptics`)** (`LARP_DS_HAPTICS=1`, default auto): streams the title's `PadHaptics` submix to channels 3–4 (the actuators) of the 4-channel USB DualSense audio endpoint when connected over USB. Channels 1–2 are zeroed, so the **DualSense built-in speaker stays silent**.
   - **Capacitive Touchpad** (`LARP_DS_TOUCHPAD`, default `auto`/`on`, USB and Bluetooth): on the world map (supported console build), **1-finger drag** pans the map and **2-finger pinch** zooms smoothly around the center reticle; during gameplay, deliberate **4-direction 1-finger swipes** emit D-pad taps (up/down/left/right) with deadzone and duration filtering to ignore accidental thumb brushes. Set `LARP_DS_TOUCHPAD=map` for map pan/pinch only, `split` to also split right-half clicks to `Menu` (left half stays `View`), or `0`/`off` to disable capacitive gestures (physical click stays `View`).
   - **Not with `SDL3.dll`:** if `SDL3.dll` starts (when no Sony pad was present at launch), SDL handles pads and `larp`'s HID reader is not used for triggers/light bar.
5. **Optional Customization** (live in **`F10 → Controls → Pad`**, or via `Larp\bin\launch.ps1`):
   - **DualSense trigger intensity** (`LARP_DS_TRIGGER_STRENGTH`): scale adaptive trigger strength live between `Strong` (default), `Medium`, `Weak`, or `Off`
   - **DualSense light bar** (`LARP_DS_LIGHTBAR`): switch live between `Dynamic (game)`, `Off`, `Blue`, `Red`, `Amber`, `Magenta`, `White` (or set any `#RRGGBB` hex color in env)
   - **DualSense USB haptics & gain** (`LARP_DS_HAPTICS`, `LARP_HAPTICS_GAIN_DB`): toggle USB actuator haptics and adjust gain (`0` to `+14 dB`, default `+8 dB`) live in `F10 → Controls`
   - `$env:LARP_DS_TRIGGER_RUMBLE = 'wall'` (use rigid wall instead of 28–80 Hz vibration for scalar trigger rumble fallback)
   - `$env:LARP_PROMPTS = 'xbox'` (if you prefer Xbox ABXY icons on a PlayStation pad)

---

## 3. Native `mods\` Loader & Trainers (WorldSmith / Z-ROX / Kerosene)

Enhanced `larp.exe` loads `.dll` and `.asi` mods natively at startup — no `xinput1_4.dll` proxy needed:

1. Create a **`mods`** folder inside your `Larp\` folder (`Larp\mods\`).
2. Drop your trainer `.dll` or `.asi` (e.g., `worldsmith.dll`) into `Larp\mods\`.
3. **Z-ROX Controller Hold (`LARP_TRAINER=1`):** When `LARP_TRAINER=1` is set, `larp.exe` maps the shared Z-ROX memory page (`0x5A52_4F58_0000`) so navigating the Z-ROX menu on a gamepad pauses D-Pad / A / B / LB / RB inputs in-game automatically.
4. Set `$env:LARP_NO_MODS = '1'` if you want to temporarily boot with all mods disabled.
