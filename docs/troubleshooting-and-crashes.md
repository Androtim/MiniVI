# Troubleshooting & Exit Codes

Use this guide to diagnose startup errors, exit codes, and device removals using the session log (`minixs-play-*.log`, printed as `Log: <path>` on startup) and `<data_dir>\<TitleId>\crashes.log`.

---

## 1. Quick Exit Code Lookup Table

| Exit Code (Decimal) | Hex Code | Meaning | Primary Fix |
|---|---|---|---|
| **`-2005270523`** | `0x887A0005` | `DXGI_ERROR_DEVICE_REMOVED` (GPU hung / driver reset) | **NVIDIA:** Run `MiniXS.exe nv-profile --mb 2048 --exe MiniXS.exe` (or `1024`) as Admin.<br>**AMD / Low VRAM:** Use `--series-s`, set `--stream-budget 2500`, clear cache. |
| **`-1073741819`** | `0xC0000005` | Access Violation (e.g. during driver shader compilation) | Clear the shader cache directory after driver updates and relaunch. |
| **`-1073740791`** | `0xC0000409` | Intentional abort (`WaterTarget: no host copy of the texture; stopping`) | **Laptops / Dual-GPU:** Force `MiniXS.exe` to **High Performance GPU** in Windows Graphics Settings.<br>**8 GB GPUs:** Use `--series-s` and `--stream-budget 2500`. |
| **`-1073741515`** | `0xC0000135` | `STATUS_DLL_NOT_FOUND`: Windows could not start the program, a DLL it needs is not installed (any command, `get-d3d12` included; nothing is logged) | Install the [Visual C++ 2015-2022 x64 redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe). Builds up to `v2.1.1` need `vcruntime140.dll`, `vcruntime140_1.dll` and `msvcp140.dll` from it to start at all; later ones carry their C runtime, and the redistributable serves only what the title imports of it. Also check the launcher's build points at `MiniXS.exe`, not the title's executable. |
| **`-2147483645`** | `0x80000003` | Title assertion / breakpoint (`int3`) | Check the offset in `<data_dir>\<TitleId>\crashes.log` and Section 3 below. |

---

## 2. Detailed Fixes

### A. `exit -2005270523` (`0x887A0005` / `0x887A0006` Device Removed)
- **NVIDIA GPUs:** Often caused by NVIDIA's default 512 MiB driver shader heap filling up right after the loading screen. Run from **Administrator PowerShell**:
  ```powershell
  .\MiniXS.exe nv-profile --mb 2048 --exe MiniXS.exe
  ```
  *(Use `--mb 1024` on 8 GB cards.)* Ensure **Resizable BAR** and Windows **HAGS** are enabled.
- **Isolating device removals:** Set one override at a time:
  1. `LARP_D3D12_DRED=1` (or `VICTORY_D3D12_DRED=1`) — records active command-list breadcrumbs and page faults on removal.
  2. `LARP_BYTE_VIEWS=0` — switches buffer SRVs to element-based views.
  3. `LARP_SHADER_REPLACE=0` — disables replacement shaders to test translated shaders alone.

### B. `exit -1073741819` on AMD RDNA Drivers
1. Delete the cache directory after updating GPU drivers or `MiniXS.exe` so stale cached DXIL blobs are not reused.
2. Skip an offending shader hash for testing with `LARP_LEAVE_OUT=<16-hex-hash>`.

### C. `exit -1073740791` (`WaterTarget`)
- **Dual-GPU / iGPU Systems:** Windows may default to the integrated GPU. Set `MiniXS.exe` to **High Performance** under **Windows Settings > System > Display > Graphics**.
- **Low VRAM (6–8 GB):** Pass `--series-s` and `--stream-budget 2000`, and close VRAM-heavy background apps.

---

## 3. Common Title Breakpoints (`0x80000003`)

Inspect `<data_dir>\<TitleId>\crashes.log` (`#0` at the end of the file):

- **Settings / Resolution assertion after changing `resolution`:** Keep output resolution at the console preset default (`1080p` on `--series-s`, `4K` on Series X) unless running an explicitly supported mode like `3440x1440`, and adjust internal quality with `--dlss` (`quality` / `balanced` / `performance`). Removing the custom `resolution` line in `<data_dir>\<TitleId>\settings.ini` restores defaults.
- **Native DLAA on Series S (`1920x1080` at scale `1.0`):** Switch `upscaler_scale` in `settings.ini` (or `F1` / `F10`) to `quality` (`0.67`) or `performance` (`0.5`), or use Series X mode.
- **Audio device initialization failure:** Ensure a working default Windows audio playback endpoint is available before launch.
- **Missing / corrupted title files in `<title_dir>`:** Verify the integrity of the local title directory passed to `MiniXS.exe play`.
- **30-second stall watchdog:** Usually triggered during heavy first-run compilation or slow disk I/O; cached pipeline blobs persist across runs so a relaunch continues from where it stopped.

---

## 4. Visual, Audio & Input Notes

- **Input unresponsive on title screen:** Normal until queued startup shader pipelines finish compiling.
- **Previously compiled pipelines hitch on first use again (suspect warm manifest):** Menu warmup skips pipelines whose compiled blob is already on disk using `warm-manifest-v1.bin` under `<cache_dir>\pipelines\blobs-*\`. It rebuilds automatically for a new build, driver, D3D12 runtime, replacement shaders, translation setting, or any non-runtime `LARP_`/`VKD3D_` setting, and missing blobs are compiled normally. To verify or reset just the manifest without clearing the rest of your pipeline cache, close `MiniXS.exe` and delete only `warm-manifest-v1.bin`, or launch once with `LARP_WARM_MANIFEST=verify` and check the log for `pipeline warm manifest: an entry names another blob`. `LARP_WARM_MANIFEST=0` disables it.
- **DualSense / DualShock 4:** Close Steam Input and DS4Windows before launching if virtual controllers interfere with native HID polling.
- **Older GPUs without DXR / Shader Model 6.6:** DX12 Ultimate (Shader Model 6.6, hardware ray tracing, tiled resources) is required for the full feature set.

---

## 5. Collecting Bug Reports (`zip-logs`)

Run `.\MiniXS.exe zip-logs` to bundle recent logs and configuration files into a `.zip` with Windows usernames stripped out, and attach it alongside your GPU model, VRAM, driver version, CPU, RAM, and launch arguments.
