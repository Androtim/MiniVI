# MiniVI

**MiniVI** (`MiniVI.exe`) is an open-source Xbox Series / GDK Direct3D 12 compatibility layer for Windows 10/11 across **NVIDIA** and **AMD** GPUs. Built for the **lowest possible VRAM, system RAM, and CPU overhead**, it keeps 6–8 GB GPUs and 16 GB PCs rock-solid while giving higher-VRAM systems maximum headroom and stability.

> [!NOTE]
> **MiniVI v2.0 Preview ([`v2.0`](https://github.com/Androtim/MiniVI/tree/v2.0) branch):** Rebased on [`gamingwithhomie/larp`](https://github.com/gamingwithhomie/larp) with `<10 GB` flat RAM, smart DXGI VRAM auto-presets, 1st-class AMD RDNA 2/3/4 support, and async audio.
> Available via the **[MiniVI-Launcher](https://github.com/Androtim/MiniVI-Launcher)** Tester Program (**Apply to become a tester**) and [Fluxer](https://fluxer.gg/uEV5HznW).

> [!IMPORTANT]
> **Strictly Clean-Room / Source-Only Repository:** Zero executables, asset archives, keys, screenshots, or binary artifacts are included; runtime directories and optional SDKs reside locally outside this repo.
> Automated `cargo xtask policy` checks block leaked binaries or prohibited strings on every commit — see [`docs/asset-policy.md`](docs/asset-policy.md).

## Quick Start

### Recommended: `MiniVI-Launcher`
Use **[MiniVI-Launcher](https://github.com/Androtim/MiniVI-Launcher)** for the easiest Windows setup:
- **One-click updates** directly from [MiniVI Releases](https://github.com/Androtim/MiniVI/releases) (`MiniVI.exe`)
- **GPU/VRAM-aware defaults** with guided NVIDIA DLSS, AMD FSR 3, and D3D12 Agility SDK setup
- **Sanitized log & bug export** for fast troubleshooting

### Manual CLI (`MiniVI.exe`)
Download `MiniVI.exe` from [Releases](https://github.com/Androtim/MiniVI/releases) and place it beside your title executable (`MicrosoftGame.config`), or pass the path explicitly:

```powershell
.\MiniVI.exe play                          # Default (1440p + DLSS Quality)
.\MiniVI.exe play --res 4k --dlss quality  # 4K output / 1440p internal
.\MiniVI.exe play --series-s               # Series S profile (lower VRAM)
.\MiniVI.exe get-dlss                      # Fetch NVIDIA DLSS DLLs (once)
.\MiniVI.exe get-fsr                       # Fetch AMD FSR 3 DLLs (once)
.\MiniVI.exe get-d3d12                     # Fetch D3D12 Agility SDK (Win 10)
```

### Build from Source
```powershell
cargo xtask policy
cargo build --locked --release --bin MiniVI
```

## Key Highlights

- **Minimal VRAM & RAM footprint:** Strict DXGI VRAM budgeting, reserved mip streaming/reclaim, and bounded host pools scale cleanly across 6–8 GB GPUs, 16 GB PCs, and 12–24+ GB cards.
- **NVIDIA DLSS & AMD FSR 3 upscaling/frame generation:** Supports DLSS Super Resolution, `2x–6x` DLSS Frame Generation (RTX 40/50), and `2x` AMD FSR 3 Frame Generation (RTX 20/30 & AMD Radeon).
- **Controller & Mouse/Keyboard input:** Native DualSense, DualShock 4, and Xbox controller support (including rumble) alongside Mouse & Keyboard bindings.
- **Live `F1` settings & `F3` stats overlay:** Configure options live with `F1` (saved under `%LOCALAPPDATA%\victory` or `VICTORY_HOME`) and inspect FPS, VRAM, and RAM with `F3`.
- **Clean-room `cargo xtask policy` verification:** Automated checks validate every commit against leaked binaries, assets, and prohibited identifiers.

## Community & Bug Reports

- **Official MiniVI Fluxer:** [fluxer.gg/uEV5HznW](https://fluxer.gg/uEV5HznW) — support, feedback, and `v2.0` tester preview discussions
- **GUI Launcher:** [github.com/Androtim/MiniVI-Launcher](https://github.com/Androtim/MiniVI-Launcher)
- **Bug reports:** Open an issue with [the bug report template](.github/ISSUE_TEMPLATE/bug_report.md) and include your hardware specs plus a sanitized log export.

## Credits

- **MiniVI v2.0 (`v2.0` branch):** [`gamingwithhomie/larp`](https://github.com/gamingwithhomie/larp), `CNF`, `Darner`, [`iceboerg00/larp-amd`](https://github.com/iceboerg00/larp-amd), [`wizard369op/wizardslop`](https://github.com/wizard369op/wizardslop), [`Tim-van-Oudheusden/VIctory-xmem-RDNA3`](https://github.com/Tim-van-Oudheusden/VIctory-xmem-RDNA3), and community contributors.
- **MiniVI v1 (`main` branch):** `trustno1-coder/VIctory-NVIDIA`, `readmet3xt-lab/foxhound`, `Marvisak/VIctory`, `fxceless/victory-fork`, `codec-d/cool_fox`, `avatarmanz/VIctory-7900XTX`, `Belobug/VIctory-Belobug-AMD`, and `DexNom/VIctory`.

## Non-Commercial & Rights-Holder Notice

MiniVI is a strictly non-commercial, clean-room educational and interoperability research project (no donations, ads, or paid access) containing zero proprietary files, binaries, assets, or decryption keys. If any rights holder has concerns or requests removal of any material, please contact `minivi.landmine288@passmail.com` and we will comply promptly and without dispute.

## License

Licensed under **GPL-3.0-or-later**, matching `VIctory`, `foxhound`, `VIctory-NVIDIA`, and `larp`. See [`LICENSE`](LICENSE) and [`docs/asset-policy.md`](docs/asset-policy.md).
