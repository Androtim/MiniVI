# MiniXS

**MiniXS** is an open-source, clean-room Windows D3D12 compatibility runtime built on [`gamingwithhomie/larp`](https://github.com/gamingwithhomie/larp) (GPL-3.0-or-later), tuned for **lowest RAM/VRAM usage**, **highest sustained FPS**, and **smoothest 1% lows** across 8 GB–16 GB GPUs without cutting corners on stability or correctness.

- **Main Repository:** [github.com/Androtim/MiniXS](https://github.com/Androtim/MiniXS)
- **GUI Launcher:** [github.com/Androtim/MiniXS-Launcher](https://github.com/Androtim/MiniXS-Launcher) ([Latest Release](https://github.com/Androtim/MiniXS-Launcher/releases/latest))
- **Community & Support:** [fluxer.gg/uEV5HznW](https://fluxer.gg/uEV5HznW) — hardware telemetry, tester feedback, and setup help

---

## Why MiniXS

- **Lowest memory footprint & smoothest 1% lows:** Low-overhead texture/buffer streaming (`#1256` VRAM trim & eviction caps, zero-rescan `O(1)` slot freeing, and reusable mip-detile scratch buffers) keeps 8 GB and 12 GB cards out of shared system RAM thrashing.
- **Resilient texture & swapchain pipeline:** Clean descriptor slot remakes on mip promotions/drains, keeping the last complete texture mip visible on transient upload failures, swapchain recreation when the window handle changes, queue suspend/resume support, and panic-isolated pipeline worker threads.
- **86 embedded replacement shaders:** Ships 86 clean-room HLSL replacement shaders in `shaders/replace/` compiled directly into `MiniXS.exe` (including wave-intrinsic lighting, water/volumetric mosaic fixes, RT denoising/reflections, and GPU-specific shader tuning).
- **Upscaling & frame generation:** Built-in title upscaler plus DLSS Super Resolution, DLSS Frame Generation (`ngx` / `streamline` + 2x–6x multi-frame gen), FSR 3 Frame Generation (`2x`), dynamic resolution (`LARP_DYNRES`), and console profile selection (`series-s` / `series-x`).
- **Full `MiniXS-Launcher` & `VICTORY_*` compatibility:** Supports all `play` CLI flags, automatic `VICTORY_*` fallback for environment variables, sanitized session logs (`minivi-play-*.log`), `F3` perf / `F1`–`F10` overlays, and DualSense / DS4 / Xbox + Mouse & Keyboard input.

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

Licensed under **GPL-3.0-or-later** — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for full third-party notices and commit-by-commit upstream attributions:

- **Core upstream foundation (`v2.0` branch):** [`gamingwithhomie/larp`](https://github.com/gamingwithhomie/larp), `CNF`, `Darner`, [`iceboerg00/larp-amd`](https://github.com/iceboerg00/larp-amd), [`wizard369op/wizardslop`](https://github.com/wizard369op/wizardslop), [`Tim-van-Oudheusden/VIctory-xmem-RDNA3`](https://github.com/Tim-van-Oudheusden/VIctory-xmem-RDNA3), and community contributors (see [`NOTICE`](NOTICE) for specific PR attributions including `#939`, `#1090`, `#1135`, `#1329`, `#1436`, `#1475`, `#1492`, `#1549`, `#1560`, `#1576`, `#1585`, `#1586`, `#1629`, `#1640`, `#1662`, `#1679`, `#1751`, `#1858`).
- **MiniXS v2.1.0 shader & runtime batch:** Upstream `gamingwithhomie/larp` PRs `#748`, `#1006`, `#1033`, `#1092`, `#1249`, `#1293`, `#1317`, `#1347`, `#1426`, `#1491`, `#1505`, `#1522`, `#1531`, `#1691`, `#1760`, `#1769`, `#1897` (and commits `4e4e005`, `1903165`, `ca51378`, `b7a19c6`, `eae4837`, `3782be1`, `e6a5d54`, `2d63cd7`, `085f157`, `68da316`, `282e5f2`, `44bcc6d`).
- **Historical MiniVI v1 (`main` branch):** `trustno1-coder/VIctory-NVIDIA`, `readmet3xt-lab/foxhound`, `Marvisak/VIctory`, `fxceless/victory-fork`, `codec-d/cool_fox`, `avatarmanz/VIctory-7900XTX`, `Belobug/VIctory-Belobug-AMD`, and `DexNom/VIctory`.

---

MiniXS is a strictly non-commercial, clean-room educational and interoperability research project (no donations, ads, or paid access) containing zero proprietary files, binaries, assets, or decryption keys. If any rights holder has concerns or requests removal of any material, please contact `minivi.landmine288@passmail.com` and we will comply promptly and without dispute.
