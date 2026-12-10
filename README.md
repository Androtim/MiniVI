# MiniXS

**MiniXS** is an open-source, clean-room Windows D3D12 compatibility runtime built on [`larpcity/larp`](https://github.com/larpcity/larp) (formerly `gamingwithhomie/larp`, GPL-3.0-or-later), tuned for **lowest RAM/VRAM usage**, **highest sustained FPS**, and **smoothest 1% lows** across 8 GB–16 GB GPUs without cutting corners on stability or correctness.

- **Main Repository:** [github.com/Androtim/MiniXS](https://github.com/Androtim/MiniXS)
- **GUI Launcher:** [github.com/Androtim/MiniXS-Launcher](https://github.com/Androtim/MiniXS-Launcher) ([Latest Release](https://github.com/Androtim/MiniXS-Launcher/releases/latest))
- **Community & Support:** [fluxer.gg/uEV5HznW](https://fluxer.gg/uEV5HznW) — hardware telemetry, tester feedback, and setup help

---

## Why MiniXS

- **Lowest memory footprint & smoothest 1% lows:** Low-overhead texture/buffer streaming (`#1256` VRAM trim & eviction caps, zero-rescan `O(1)` slot freeing, and reusable mip-detile scratch buffers) keeps 8 GB and 12 GB cards out of shared system RAM thrashing.
- **Resilient texture & swapchain pipeline:** Clean descriptor slot remakes on mip promotions/drains, keeping the last complete texture mip visible on transient upload failures, swapchain recreation when the window handle changes, queue suspend/resume support, and panic-isolated pipeline worker threads.
- **86 embedded replacement shaders:** Ships 86 clean-room HLSL replacement shaders in `shaders/replace/` compiled directly into `MiniXS.exe` (including wave-intrinsic lighting, water/volumetric mosaic fixes, RT denoising/reflections, and GPU-specific shader tuning).
- **Upscaling & frame generation:** Built-in title upscaler plus DLSS Super Resolution, DLSS Frame Generation (`ngx` / `streamline` + 2x–6x multi-frame gen), FSR 3 Frame Generation (`2x`), dynamic resolution (`LARP_DYNRES`), and console profile selection (`series-s` / `series-x`).
- **Full `MiniXS-Launcher` & `VICTORY_*` compatibility:** Supports all `play` CLI flags, automatic `VICTORY_*` fallback for environment variables, sanitized session logs (`minixs-play-*.log`), `F3` perf / `F1`–`F10` overlays, and DualSense / DS4 / Xbox + Mouse & Keyboard input.

---

## Quickstart

### Option 1 — Recommended (`MiniXS-Launcher`)

1. Download **[MiniXS-Launcher](https://github.com/Androtim/MiniXS-Launcher/releases/latest)**.
2. Let the launcher manage runtime updates, Agility SDK (`D3D12\D3D12Core.dll`), optional upscaler/frame-gen libraries (`dlss\`, `fsr\`), GPU/VRAM-aware presets, and sanitized log bundles automatically.
3. Point the launcher at your local `<title_dir>\<title_exe>` (Xbox Series / GDK title executable) and launch.

### Option 2 — Standalone CLI (`MiniXS.exe`)

1. Download the latest `MiniXS.exe` build from [GitHub Releases](https://github.com/Androtim/MiniXS/releases/latest).
2. Install the D3D12 Agility SDK (`D3D12\D3D12Core.dll`, exported as `D3D12SDKVersion=620`) beside `MiniXS.exe` (plus optional `dlss\` / `fsr\` runtime DLLs if enabling DLSS or FSR frame generation):
   ```powershell
   .\MiniXS.exe get-d3d12
   ```
3. Optional shader cache pre-warming (avoids first-run pipeline compilation hitching):
   ```powershell
   .\MiniXS.exe play "<title_dir>\<title_exe>" --preload
   ```
4. Launch:
   ```powershell
   .\MiniXS.exe play "<title_dir>\<title_exe>" --series-s --dlss quality --fps 60
   ```
   On NVIDIA GPUs, configure the bundled driver shader-cache profile once (Run as Administrator; use `--mb 1024` for 8 GB GPUs, or pass `--exe MiniXS.exe` without `--mb` to inspect status):
   ```powershell
   .\MiniXS.exe nv-profile --mb 2048 --exe MiniXS.exe
   ```

See [Setup & Quickstart](docs/setup-and-quickstart.md) for full CLI flags, Agility SDK / upscaler layout, and preset examples.

---

## Documentation

| Guide | Covers |
|---|---|
| [Setup & Quickstart](docs/setup-and-quickstart.md) | Companion DLL layout, CLI flags, launcher setup, and NVIDIA profile |
| [Environment Variables](docs/environment-variables.md) | `LARP_*` / `VICTORY_*` tunables (`LARP_PRESENT_WAIT`, `LARP_CHILD_GUARD`, `LARP_DYNRES`, RT, DLSS/FSR, VRAM limits) |
| [Controls & Input](docs/controls-and-input.md) | Keyboard & mouse bindings, controller support, overlays (`F1`/`F3`/`F10`), and remapping |
| [Troubleshooting & Crashes](docs/troubleshooting-and-crashes.md) | Log locations, `zip-logs`, black-texture flicker tuning, and common crash diagnostics |
| [Releases](docs/releases.md) | Stable vs pre-release channels and PE verification |
| [FAQ](docs/faq.md) | Frequently asked questions and compatibility scope |
| [Asset Policy](docs/asset-policy.md) | Clean-room boundaries and replacement shader rules |

---

## Building from Source

MiniXS uses Rust `1.98.1` (pinned in `rust-toolchain.toml`) and the DirectX Shader Compiler (`dxc.exe`) to compile the 86 embedded replacement shaders at build time.

```powershell
$env:DXC = "<path-to>\dxc.exe"
$env:MINIXS_GIT_SHA = (git rev-parse --short=7 HEAD)
cargo build --release --locked --bin MiniXS
```

Verify code policy compliance and workspace tests:

```powershell
cargo xtask policy
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
```

---

## Bug Reports

Please open an issue using [the bug report template](.github/ISSUE_TEMPLATE/bug_report.md) with your GPU/RAM specs, run settings, and a sanitized log bundle (`.\MiniXS.exe zip-logs` or `MiniXS-Launcher`), or share feedback in [fluxer.gg/uEV5HznW](https://fluxer.gg/uEV5HznW).

---

## Credits & License

Licensed under **GPL-3.0-or-later** — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for full third-party notices and commit-by-commit upstream attributions. MiniXS stands on the work of the broader open-source compatibility community:

- **Core upstream runtime & PR ecosystem:** [`larpcity/larp`](https://github.com/larpcity/larp) (formerly `gamingwithhomie/larp`), `CNF` / initial `larp`, `Darner`, and upstream PR contributors (including `ZerefDragnee1l`, `brunofgmag`, `MertBak`, `Dr.Jumbled` / `aptenstudio`, `eipastel`, `ExzoTikStyle`, `erdtreefaithful`, `AntoanBG3`, `SnakeD`, `janvitos`, `vMohammad24`, `4ledmt`, `Gauss999`, `Tuxeeee`, `smacket-dev`, `SophieTheDoe`, `beamdotdev`, `RussianSanta12`, `jfmmm`, `dot-mike`, and more — see [`NOTICE`](NOTICE) for every PR and commit).
- **Major community forks & optimizations integrated into MiniXS:**
  - [`skuza-oss/vodka`](https://github.com/skuza-oss/vodka) — (`MiniXS × VODKA` experimental test branch) 107 optimized replacement shaders, zero-GS `TOPO(19)` rect expansion, DXIL bitcode optimizer (`f16native`, `FAST_FP`, `meshexact`/`meshcounts`), and scoped indirect barriers.
  - [`CaullenOmdahl/Boxon`](https://github.com/CaullenOmdahl/Boxon) — 64-way striped write-watch journals, `cold_skip` & off-lock VEH fast paths, MMCSS `"Games"` worker elevation, and hybrid spin-tail frame pacing (`v2.1` branch).
  - [`iceboerg00/larp-amd`](https://github.com/iceboerg00/larp-amd) — AMD Radeon GPU workarounds (`LARP_BVH_FENCES`, `LARP_HEAP_FIRST_LANE`, `PORTABLE_VIEWS` cap, RDNA 2 shadow-ray guards, Wave64 compute retry & `[WaveSize(32)]` replacement shaders, `LARP_FSR_VERSION` / `LARP_FSR_FG_VERSION`).
  - [`RicerBoy/DropItLikeItsHot`](https://github.com/RicerBoy/DropItLikeItsHot) — NVIDIA DXCache working-set trimmer, async in-world PSO compilation, DirectStorage unpacked disk cache, mapped mip-level clamps, and XMA lead-buffer/frame-stitching improvements.
  - [`wizard369op/wizardslop`](https://github.com/wizard369op/wizardslop) — AMD RDNA float fast paths, partial 64-lane reductions, RDNA 2/4 detection, RX 9000 pipeline skip defaults, and low-4 GiB placeholder reservation.
  - [`hawttawtyprincess/CNF-KittyGasm`](https://github.com/hawttawtyprincess/CNF-KittyGasm) — staged descriptor slot nulling on drop and scoping AMD PSO warmup caps strictly to RDNA 4 (`v2.1` branch).
  - [`JustNowaa/JustCity`](https://github.com/JustNowaa/JustCity) — non-`TIME_CRITICAL` title thread-priority clamping (`LARP_TITLE_PRIORITY_MAX`).
  - [`Praisser/DarlingLucia`](https://github.com/Praisser/DarlingLucia) — Streamline Frame Generation integration & pacing inspiration.
  - [`sov87/larp-weather-fix`](https://github.com/sov87/larp-weather-fix) & `maxdoorman` (`larpcity/larp#3715`) — dynamic weather & season clock fixes.
  - [`Tim-van-Oudheusden/VIctory-xmem-RDNA3`](https://github.com/Tim-van-Oudheusden/VIctory-xmem-RDNA3), [`ReTerryDavis/ReVIctory`](https://github.com/ReTerryDavis/ReVIctory), and [`lobomfz/VIctory-xmem`](https://github.com/lobomfz/VIctory-xmem) — APU/DSP audio offloading, RT-off ambient lighting fallback foundations, and DualSense haptics integration.
  - [`Zelbrad/VIda-LARP`](https://github.com/Zelbrad/VIda-LARP) — per-run `LARP_SET_<KEY>` environment overrides.
  - **[Kelvaroq](https://kelvaroq.eu)** — crowdsourced pipeline-hash catalogue concept that inspired MiniXS Playability's zero-quota pipeline warmup catalogue.
  - **Gimzzy contributors** — clean-room design inspiration for unity DSP IFFT normalization and stuck-pipeline safeguards.
  - **Community testers & contributors:** **`arthurvanl`** (static CRT packaging, RT-OFF diagnostics, missing title DLL reporting, `XMemFreeDefault` sentinel guard, gamepad display-timeout fix, and playability crash-cluster triage), **Sott** (DXR 1.1 `TMin`/`rsqrt` & empty-mesh guards on `v2.1`), and everyone submitting logs, crash reports, and hardware telemetry in Fluxer & GitHub Issues.
- **Historical MiniVI v1 (`main` archive):** `trustno1-coder/VIctory-NVIDIA`, `readmet3xt-lab/foxhound`, `Marvisak/VIctory`, `fxceless/victory-fork`, `codec-d/cool_fox`, `avatarmanz/VIctory-7900XTX`, `Belobug/VIctory-Belobug-AMD`, `HUAXIANs/VIctory-RTX`, and `DexNom/VIctory`.
- **Bundled third-party libraries:** AMD Direct3D 12 Memory Allocator (`D3D12MA`, MIT) and Microsoft `mimalloc` (MIT).
---

MiniXS is a strictly non-commercial, clean-room educational and interoperability research project (no donations, ads, or paid access) containing zero proprietary files, binaries, assets, or decryption keys. If any rights holder has concerns or requests removal of any material, please contact `minixs.sports975@passmail.net` and we will comply promptly and without dispute.
