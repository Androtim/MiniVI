# MiniVI

**MiniVI** is an experimental, low-footprint **Xbox Series** (**Scarlett** / **GDK**) Windows (`x64`) compatibility layer engineered to minimize VRAM, system RAM, and CPU/GPU overhead without sacrificing visual fidelity — targeting crisp **Series X 1440p** rendering on mid-range GPUs (including **8 GB VRAM** cards) while lowering minimum memory requirements across all hardware tiers. Rebased onto [trustno1-coder/VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA) (`foxhound` lineage), MiniVI combines upstream CPU/texqueue speedups, NVIDIA DLSS Super Resolution, DLSS / AMD FSR 3 Frame Generation, Audio DSP mono convolutions, DualSense + DualShock 4 rumble, the `F1` instant-save settings menu, and the `F3` live telemetry overlay with deep VRAM/commit governance, lock-free descriptor/watch fast paths, and rendering parity fixes.

> **Strictly Clean-Room / Source-Only Repository:** Zero game executables, asset archives, keys, screenshots, or binary artifacts are stored here. Users supply their own legally owned runtime executable and data directory locally. Automated `cargo test -p xtask` and `cargo run -p xtask -- policy` checks block leaked binaries or prohibited content on every commit. See [docs/asset-policy.md](docs/asset-policy.md).

---

## What MiniVI Adds Over Upstream (`main`)

- **Reserved Mip Streaming & Pool Reclamation (`crates/victory-gpu`: `tiles.rs`, `pool.rs`, `resource.rs`, `texture.rs`):** Level-by-level `CreateReservedResource` mip streaming (`VICTORY_LEVELS_ON_DEMAND=1`, `VICTORY_LEVELS_ALL=1`), active free tile-heap hole reuse when VRAM is full (`#205`), opt-in global best-fit texture placement (`VICTORY_POOL_BEST_FIT`, `#206`), streaming unmapped-texture sweeps ahead of active textures (`#217`), skipped redundant staging zero-fills (`#209`), and VRAM-scaled headroom caps.
- **Host Commit & RAM Pressure Governance (`crates/victory-gpu`, `crates/victory-hle`: `residency.rs`, `ahead.rs`, `inplace.rs`, `texback.rs`, `dstorage.rs`, `host.rs`):** Section-view heap opening to prevent WDDM commit leaks (`#199`), bounded `ReadbackPool`, thread-local scratch staging for readback landing and DirectStorage decompression (`#223`, `#228`), speculative shared-buffer pressure trimming (`#226`), coalesced residency waits (`VICTORY_WAIT_RESIDENT=textures`, `VICTORY_RESIDENT_LATER=1`, `#176`), and background graveyard GPU object drops (`#208`).
- **CPU Submission & Descriptor Throughput (`crates/victory-gpu`: `descriptor.rs`, `descriptor/host.rs`, `shadow.rs`, `host.rs`, `indirect.rs`, `watch.rs`):** Lock-free `kept_raw` fast paths in descriptor keep/ref (`#219`), per-thread placed-view shape caching and batched `mirror_range` (`#222`), shared 4 MiB card-hash buffer pooling (`#180`), gap-bounded single-span refresh tracking (`#215`), cached `wide_threads` worker count (`#236`), SSE2 small copies and parallel host sends (`#178`), fast-path whole-group indirect budget claims (`#229`), and bounded submission waits (`#203`).
- **Shader, Rendering & Stability Parity (`crates/victory-shader`, `crates/victory-formats`, `crates/victory-gpu`, `crates/victory-loader`):** Root-SRV shader constant-table loads (`#173`), two-term address lowering (`#167`), widened 64-thread model GPU particle emitter compute kernels (`#218`), GFX10.3 `SW_64KB_R_X` 256×256 R32 render-XOR ocean readback (`#225`), configurable neon-green/garbage ambient probe filter (`VICTORY_AMBIENT_FILTER`, `#221`), DLSS standard scale-factor fallback (`#231`), FSR 3 swapchain API `3.1.7` fallback (`#224`), title hang-watchdog disarmament (`VICTORY_NO_WATCHDOG=1`), and bounded `ExitProcess` reaper so GPU drivers flush shader caches on exit (`#204`).
- **Live Telemetry & Tooling (`apps/victory`, `crates/victory-gpu`, `xtask`):** `F1` instant-save settings menu, `F3` live FPS / CPU / RAM / DXGI VRAM overlay, offline `victory shaders` / `victory warm` cache pre-warming (`#227`), and worktree-aware `xtask policy` enforcement (`#230`).

---

## Architecture & Component Status

| Component | Workspace Crate | Status | Implementation Scope |
|---|---|---|---|
| PE32+ Image & Relocation Loader | `victory-loader`, `victory-pe` | ✅ Working | Parses `PE32+` headers, resolves delayed/static imports, patches IAT, sets up TLS callbacks, applies relocations, and disarms the hang watchdog (`VICTORY_NO_WATCHDOG=1`) |
| Console Runtime & OS HLE | `victory-hle` | ✅ Working | Implements `kernelx` virtual/placeholder memory (`XMemVirtualAlloc`), `XGameRuntime`, DirectStorage staged decompression, `GameInput` + focused-window mouse/IME support, and `Bink` hooks |
| `d3d12_xs` to Host `D3D12` Backend | `victory-gpu` | ✅ Working | Translates `d3d12_xs` command lists (`VICTORY_THIN=1`, `VICTORY_JOIN_PARTS=8`), bindless heaps, pooled readbacks/UAVs, `CreateReservedResource` mip tiling, DLSS / FSR 3 FG, `F1` menu, and `F3` stats |
| Texture Formats & `BCPack` | `victory-formats` | ✅ Working | Converts console texture swizzles (including `SW_64KB_R_X` 256×256 R32) and decodes `BCPack` blocks, paired with GPU memory compare (`VICTORY_WIDE_BACK=1`) |
| `RDNA2` -> `DXIL` Shader Translator | `victory-shader` | ✅ Working | Decodes GFX10 wave64/wave32 microcode, structurizes control flow, restores `-1` BVH instance/procedural returns, widens validated 64-thread kernels, and supports early depth (`VICTORY_EARLY_DEPTH=1`) + NaN scrubbing (`VICTORY_NAN_SCRUB=1`) |
| Telemetry & Clean-Room Policy | `victory`, `xtask` | ✅ Working | Offline `victory shaders` / `victory warm` builders, `F3` live resource overlay, and `cargo test -p xtask` static policy verification |

---

## Measured Results & Verification

**Reference Test Rig:** Intel Core i7-13700F (24 logical CPUs) · NVIDIA GeForce RTX 4060 Ti 8 GB · 32 GB System RAM · Windows 11 (`x64`)

Automated 75-second live-world parity runs (`--release` build, **Ray Tracing: OFF**, **Frame Generation: OFF** — real base rendered FPS only):

| Profile | Render / Output Resolution | Build Profile | Base FPS (No FG) | Peak DXGI VRAM | Stability & Visual Parity |
|---|---|---|---|---|---|
| **Series S** | `720p` internal / `1080p` output | `--release` | **12.6–12.8 fps** | **6.65 / 6.72 GB** (`0 MB` over budget) | `0` crashes · `0.0%` near-black · `0.0%` magenta · `17–20 / 24` lit sectors |
| **Series X** | `1440p` (`2560×1440`) internal | `--release` | **10.0–10.6 fps** | **6.80 / 6.86 GB** (`0 MB` over budget) | `0` crashes · `0.0%` magenta · `18–19 / 24` lit sectors |

> [!NOTE]
> - All frame rates above are **real base rendered FPS with Frame Generation OFF** (optional `2x` DLSS FG / FSR 3 FG is available separately and not counted toward base FPS).
> - An interactive **1440p internal upscaled to 4K (`3840×2160`) with DLSS Quality and no Frame Generation** `--release` playtest benchmark (including peak system RAM telemetry) will be added to this table once the manual playtest completes.

---

## Known Limitations & Active Work

- **Base FPS below 30 fps on mid-range 8 GB GPUs:** Current `--release` base frame rate on an RTX 4060 Ti 8 GB without Frame Generation sits at `10–13 fps`; active optimization targets batched GPU card compares, batched view-memory refresh guards, and parallel submission write-watch overlap.
- **Ray Tracing (`-RayTracing`) is experimental:** Enabling hardware/software ray tracing remains slow and memory-intensive on 8 GB cards.
- **Ongoing Series X 1440p parity & memory tuning:** Active work continues on wave32 volumetric water lighting, small heap-indexed UAV textures, and commit/RAM reduction on 16–32 GB hosts.
- **Source-only repository:** No prebuilt `.exe` releases are shipped; build locally from source with Cargo.

---

## Upscaling & Frame Generation Support

| GPU Tier | Upscaling | Frame Generation | Notes |
|---|---|---|---|
| GeForce RTX 40 / 50 | DLSS Super Resolution (`quality` / `balanced` / `performance` / `dlaa`) | **DLSS Frame Generation** (`2x` on RTX 40, up to `6x` on RTX 50) | Run `.\scripts\get-nvidia-sdks.ps1` or `.\Get-NVIDIA-DLSS.cmd` once to fetch NVIDIA's runtime DLLs (`nvidia-sdk\`, git-ignored) |
| GeForce RTX 20 / 30 | DLSS Super Resolution | **AMD FSR 3 Frame Generation** (`2x`, requires DLSS upscaling) | Run `.\scripts\get-amd-fsr.ps1` / `victory get-fsr` (or optional MFG Unlocker via `F1`) |
| AMD Radeon / Other | Title upscaler (`VICTORY_UPSCALER=6`) | **AMD FSR 3 Frame Generation** (`2x`, Series S profile) | Use `scripts\play-minivi.ps1 -Amd` |

- Press **`F1`** in-game for the live settings menu (changes save immediately to `victory-settings.txt` in `VICTORY_HOME` or `%LOCALAPPDATA%\victory`).
- Press **`F3`** in-game for live FPS, frame time, CPU/submission breakdown, RAM/commit, and DXGI VRAM telemetry.
- Set `VICTORY_HOME` (e.g., `setx VICTORY_HOME D:\victory`) to relocate settings, saves, caches, and logs off `C:`.
- On **Windows 10**, Shader Model 6.6 requires the D3D12 Agility SDK (`.\scripts\get-d3d12.ps1` or `victory get-d3d12`).

---

## Quick Start (Windows 10/11 x64)

### Build (Reproducible `--release`)
```powershell
cargo build --locked --release -p victory
# Optional diagnostics build (for trace capture / F3 extended counters):
# cargo build --locked --profile diag --features diagnostics -p victory
# Optional Windows 10 Agility SDK + NVIDIA DLSS / AMD FSR3 DLLs:
.\scripts\get-nvidia-sdks.ps1
```

### Pre-Warm Shaders & Launch
> [!TIP]
> Pre-warm offline with the exact shader-affecting switches (`VICTORY_EARLY_DEPTH=1` and `VICTORY_NAN_SCRUB=1` for standard presets; add `VICTORY_FIRSTLANE_OWN=1` for Ray Tracing) so runtime launches hit the shader cache 100%.

```powershell
$env:VICTORY_EARLY_DEPTH = '1'
$env:VICTORY_NAN_SCRUB = '1'
.\target\release\victory.exe shaders D:\Path\To\YourDump

# Launch directly with the release binary (Series X 1440p + DLSS Quality, no FG):
.\target\release\victory.exe play D:\Path\To\YourDump\game_scarlett_master.exe --series-x --dlss quality

# Or use the launcher helper (Series S 720p + DLSS Quality; add -FrameGen 2x for 2x DLSS FG):
.\scripts\play-minivi.ps1 -Exe 'D:\Path\To\YourDump\game_scarlett_master.exe' -Preset balanced-720p -Dlss quality
```

---

## Contributing, Bug Reports & Pull Requests

When opening an **Issue** or **Pull Request** (or sharing performance/stability logs), please include both your **hardware rig specs** and the **exact run settings** you used. Behavior and bottlenecks differ substantially across configurations (for example, `1440p + DLSS Quality + FG OFF` vs. `720p + FG 2x`, or `8 GB VRAM` vs. `16+ GB VRAM`).

Please include:
1. **Rig Specs:** CPU, GPU + VRAM size, system RAM, Windows version, and GPU driver version.
2. **Run Settings & Build Profile:** build profile (`release` or `diag`) and commit SHA, console profile (`series-s` / `series-x`), internal/output resolution (`540p` / `720p` / `1080p` / `1440p` / `4K`), Ray Tracing (`off` or `-RayTracing`), Upscaling (`off` / DLSS mode / title upscaler), Frame Generation (`off` / DLSS `2x`–`6x` / FSR 3 `2x`), exact command/preset + any custom `VICTORY_*` overrides, and the scene/area + session duration tested.
3. **Measured Results (for PRs & benchmarks):** **base FPS without Frame Generation** alongside FG FPS, average/peak DXGI VRAM & system RAM usage, and whether crashes/DRED resets occurred.

*(Templates in [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md) and [`.github/ISSUE_TEMPLATE/bug_report.md`](.github/ISSUE_TEMPLATE/bug_report.md) will pre-fill these fields automatically.)*

---

## Credits

Built on [trustno1-coder/VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA), which itself builds on [readmet3xt-lab/foxhound](https://github.com/readmet3xt-lab/foxhound), [Marvisak/VIctory](https://github.com/Marvisak/VIctory), [fxceless/victory-fork](https://github.com/fxceless/victory-fork), [codec-d/cool_fox](https://github.com/codec-d/cool_fox), [avatarmanz/VIctory-7900XTX](https://github.com/avatarmanz/VIctory-7900XTX), [Belobug/VIctory-Belobug-AMD](https://github.com/Belobug/VIctory-Belobug-AMD), and [DexNom/VIctory](https://github.com/DexNom/VIctory).

## License

GPL-3.0-or-later, matching `VIctory`, `foxhound`, and `VIctory-NVIDIA`. See [LICENSE](LICENSE) and [docs/asset-policy.md](docs/asset-policy.md).
