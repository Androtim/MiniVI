# Setup, Quick Start & Save Migration Guide

> **Notice:** This repository contains **only** the open-source `MiniXS.exe` compatibility layer (`GPL-3.0-or-later`). It contains **no** game files, assets, or proprietary SDK DLLs.

---

## 1. Prerequisites & Folder Layout

Recommended way to install and run: use **[MiniXS-Launcher](https://github.com/Androtim/MiniXS-Launcher/releases/latest)**, which manages the Agility SDK (`D3D12\D3D12Core.dll`), optional upscaler/frame-gen runtimes (`dlss\`, `fsr\`), preset selection, and log export automatically.

For standalone or manual setups, `MiniXS.exe` embeds all compiled replacement shaders (`shader-replace`) directly inside the executable, so no external `shader-replace\` folder is required (an adjacent `shader-replace\` folder or `LARP_SHADER_REPLACE=<dir>` still overrides it if present).

Expected runtime folder layout beside `MiniXS.exe`:
```text
<install-dir>\
├── MiniXS.exe
├── D3D12\                  (Agility SDK 1.620.2 D3D12Core.dll — required)
│   └── D3D12Core.dll
├── dlss\                   (optional — NVIDIA NGX / Streamline DLLs)
├── fsr\                    (optional — AMD FidelityFX DLLs)
├── shader-replace\         (optional — disk override for embedded replacements)
├── mods\                   (optional — .dll / .asi plugins)
├── mfg\                    (optional — proxy winmm.dll)
└── controls.ini            (optional — see docs/controls.example.ini)
```

---

## 2. Step-by-Step First Launch

### Step 1 — Configure NVIDIA Shader Heap (NVIDIA GPUs only)
By default, NVIDIA's D3D12 driver limits the shader heap to **512 MiB**, which can cause **`exit -2005270523` (`0x887A0005` Device Removed)** once several thousand RT/compute pipelines load.

Open **Windows PowerShell as Administrator** and run one command matching your GPU VRAM:

- **For 12 GB+ VRAM cards:**
  ```powershell
  .\MiniXS.exe nv-profile --mb 2048 --exe MiniXS.exe
  ```
- **For 8–10 GB VRAM cards:**
  ```powershell
  .\MiniXS.exe nv-profile --mb 1024 --exe MiniXS.exe
  ```

*(Inspect current state anytime without Admin rights using `.\MiniXS.exe nv-profile --exe MiniXS.exe`.)*

### Step 2 — Laptop / Dual-GPU Systems: Force Dedicated GPU
If your PC has both an integrated GPU and a dedicated RTX / Radeon GPU:
1. Open **Windows Settings > System > Display > Graphics**.
2. Add `MiniXS.exe` and set GPU preference to **High Performance**.

### Step 3 — Launch via `MiniXS.exe play` (or `MiniXS-Launcher`)

```powershell
.\MiniXS.exe play "<title_dir>\<title_exe>" --series-s --dlss quality --fps 60
```

| GPU VRAM | Recommended Profile | Recommended Budget (`--stream-budget`) | Recommended `F1` / `F10` Menu Settings |
|---|---|---|---|
| **16–32 GB** | Series X (`4K` output) | default | DLSS/FSR Quality, Frame Gen 2x–4x, Reflex On |
| **12 GB** | `--series-s` *(or Series X w/ budget)* | `3000` (if Series X) | DLSS/FSR Quality or Balanced, Frame Gen 2x |
| **8–10 GB** | **`--series-s`** | `2500` *(8 GB cards: auto-tuned on direct `run` if unset)* | DLSS Quality or Balanced, Frame Gen 2x, Texture Detail Default / `-1` |
| **6 GB** | **`--series-s`** | `1500` | DLSS Performance, Texture Detail `-2` |

### Step 4 — Wait for Startup Pipeline Compilation
On first launch (or after clearing the cache directory), keyboard, mouse, and gamepad input remain held while queued pipelines compile to disk. Once the startup log prints:
```text
pipelines: every queued one is made, the title gets its input
```
input is handed to the title cleanly.

---

## 3. Updating GPU Drivers or `MiniXS.exe`

Deleting the shader/pipeline cache folder after a GPU driver update ensures old driver-specific pipeline blobs are rebuilt cleanly. *(Clearing cache never removes save data under `%LOCALAPPDATA%\victory\data\<TitleId>\` or `LARP_DATA_DIR`.)*

---

## 4. Migrating Game Saves (`<TitleId>`)

Save data lives under `<data_dir>\<TitleId>\` (both `saves\` and `storage\`). Always keep both directories together at `<data_dir>\<TitleId>\saves\` and `<data_dir>\<TitleId>\storage\`, and do not copy incompatible `settings.ini` or `temp\` files across major runtime revisions.
