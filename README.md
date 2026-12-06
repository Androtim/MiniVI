# MiniXS (v2.0.0)

**MiniXS** (`MiniXS.exe`) is an open-source Xbox Series / GDK Direct3D 12 compatibility runtime built on the audited [`gamingwithhomie/larp`](https://github.com/gamingwithhomie/larp) (`GPL-3.0-or-later`) architecture. Engineered for the **lowest possible VRAM, system RAM, and CPU overhead** across both **NVIDIA** and **AMD** GPUs, it keeps 6–8 GB GPUs and 16 GB PCs rock-solid while giving higher-VRAM systems maximum headroom.

> [!IMPORTANT]
> **Strictly Clean-Room / Source-Only Repository:** Zero executables, asset archives, keys, screenshots, or binary artifacts are included; runtime directories and optional SDKs reside locally outside this repo.
> Automated `cargo xtask policy` checks block leaked binaries or prohibited strings on every commit — see [`docs/asset-policy.md`](docs/asset-policy.md).

## Quick Start

- **Recommended (`MiniVI-Launcher`):** Download **[MiniVI-Launcher](https://github.com/Androtim/MiniVI-Launcher/releases/latest)** for one-click updates, Agility SDK / upscaler management, GPU-aware presets, and sanitized log exports.
- **Manual single-file runtime (`MiniXS.exe`):** All 86 replacement shaders are embedded inside `MiniXS.exe`. Fetch Agility SDK `1.620.2` (`D3D12\D3D12Core.dll`) once if needed and launch:
  ```powershell
  .\MiniXS.exe get-d3d12
  .\MiniXS.exe play "<title_dir>\<title_exe>" --series-s --dlss quality --fps 60
  ```
- **NVIDIA GPUs (prevent `0x887A0005` shader-heap limits):** Run once from an **Administrator** PowerShell:
  ```powershell
  .\MiniXS.exe nv-profile --mb 2048 --exe MiniXS.exe   # or 1024 on 8 GB GPUs
  ```

## Key Features (v2.0.0)

- **Flat `<10 GB` RAM & DXGI VRAM auto-presets:** DirectStorage/host leak fixes and `mimalloc` keep RAM flat, while DXGI VRAM queries auto-tune `--stream-budget` (`1500` MB `<=6.5 GiB`, `2500` MB `<=8.5 GiB`, uncapped above).
- **1st-class NVIDIA & AMD RDNA 2/3/4:** Hardware-gated AMD/RDNA translation and BVH/buffer fixes run alongside DLSS/FSR/DittoSR upscaling, frame generation, and DXR hardware ray tracing.
- **Async audio offload & stable pipeline cache:** Background Opus/DSP threads prevent audio stalls and clipping, while stable cache keys carry compiled shaders cleanly across updates.
- **Single-file `MiniXS.exe` & Agility SDK `1.620.2`:** Embeds 86 compiled replacement shaders at build time with dual MSVC/GNU `D3D12SDKVersion` (`620`) exports and optional `shader-replace\` override.
- **Full `MiniVI-Launcher` & `VICTORY_*` compatibility:** Supports all `play` CLI flags, automatic `VICTORY_*` fallback, session logs, `F3` perf & `F1`/`F10` settings overlays, and DualSense/DS4/Xbox + Mouse & Keyboard input.

## Community & Testing

- **Official MiniXS Fluxer:** [fluxer.gg/uEV5HznW](https://fluxer.gg/uEV5HznW) — tester feedback, hardware telemetry, and community support
- **GUI Launcher:** [github.com/Androtim/MiniVI-Launcher](https://github.com/Androtim/MiniVI-Launcher) — `v2.0` preview builds, SDK setup, and sanitized log exports

## Documentation

[Setup & Quick Start](docs/setup-and-quickstart.md) · [CLI & Env Vars](docs/environment-variables.md) · [Controls & Input](docs/controls-and-input.md) · [FAQ](docs/faq.md) · [Troubleshooting](docs/troubleshooting-and-crashes.md) · [Releases](docs/releases.md) · [Asset Policy](docs/asset-policy.md)

## Build from Source

Requires Rust [`1.98.1`](rust-toolchain.toml), Windows C++ Build Tools, and Windows SDK (`dxc.exe`, or `DXC=<path-to-dxc.exe>`):

```powershell
cargo xtask policy
cargo test --workspace --locked
cargo build --release --locked --bin MiniXS
```

## Bug Reports

Open an issue using [the bug report template](.github/ISSUE_TEMPLATE/bug_report.md) with your hardware specs, run settings, and a sanitized log export (`.\MiniXS.exe zip-logs` or `MiniVI-Launcher`).

## Credits

- **MiniXS v2.0.0 (`v2.0` branch):** [`gamingwithhomie/larp`](https://github.com/gamingwithhomie/larp), `CNF`, `Darner`, [`iceboerg00/larp-amd`](https://github.com/iceboerg00/larp-amd), [`wizard369op/wizardslop`](https://github.com/wizard369op/wizardslop), [`Tim-van-Oudheusden/VIctory-xmem-RDNA3`](https://github.com/Tim-van-Oudheusden/VIctory-xmem-RDNA3), and community contributors (see [`NOTICE`](NOTICE) for full attributions).
- **Historical MiniVI v1 (`main` branch):** `trustno1-coder/VIctory-NVIDIA`, `readmet3xt-lab/foxhound`, `Marvisak/VIctory`, `fxceless/victory-fork`, `codec-d/cool_fox`, `avatarmanz/VIctory-7900XTX`, `Belobug/VIctory-Belobug-AMD`, and `DexNom/VIctory`.

## Non-Commercial & Rights-Holder Notice

MiniXS is a strictly non-commercial, clean-room educational and interoperability research project (no donations, ads, or paid access) containing zero proprietary files, binaries, assets, or decryption keys. If any rights holder has concerns or requests removal of any material, please contact `minivi.landmine288@passmail.com` and we will comply promptly and without dispute.

## License

Licensed under **GPL-3.0-or-later**. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
