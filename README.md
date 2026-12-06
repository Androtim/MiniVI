# MiniVI (v2.0)

**MiniVI** (`MiniVI.exe`) is an open-source, clean-room Windows Direct3D 12 compatibility runtime built on the audited [`gamingwithhomie/larp`](https://github.com/gamingwithhomie/larp) (`f782a04`, `GPL-3.0-or-later`) architecture with one core mission: achieving the **lowest possible system resource footprint (VRAM, system RAM, and CPU overhead)** across both **NVIDIA** and **AMD** GPUs — keeping **6–8 GB GPUs and 16 GB PCs** rock-solid while giving **12–24 GB+ systems** maximum headroom and stability, with full **`MiniVI-Launcher`** and automated benchmark harness compatibility.

> [!IMPORTANT]
> **This repository contains no game files, proprietary assets, executable images, decryption keys, or third-party SDK redistributables.** It consists strictly of original open-source Rust/HLSL/C++ source files under **GPL-3.0-or-later**. Runtime title directories and optional third-party SDKs reside locally outside this repository; see [`docs/asset-policy.md`](docs/asset-policy.md).

---

## Quick Start

1. **Recommended:** Download **[MiniVI-Launcher](https://github.com/Androtim/MiniVI-Launcher/releases/latest)**, which manages `MiniVI.exe`, Direct3D 12 Agility SDK (`D3D12\D3D12Core.dll`), optional upscaler/frame-gen packages, presets, and sanitized telemetry logs.
2. **Manual single-file runtime:** `MiniVI.exe` embeds all 85 compiled `shader-replace` shaders directly in the executable (an adjacent `shader-replace\` directory or `LARP_SHADER_REPLACE=<dir>` acts as an optional developer override). Place `D3D12\D3D12Core.dll` (Agility SDK `1.620.2`) next to `MiniVI.exe` and run:
   ```powershell
   .\MiniVI.exe play "<title_dir>\<title_exe>" --series-s --dlss quality --fps 60
   ```
3. **NVIDIA GPUs (prevent `0x887A0005` shader-heap limits):** From an **Administrator PowerShell**, run once:
   ```powershell
   .\MiniVI.exe nv-profile --mb 2048 --exe MiniVI.exe   # or 1024 on 8 GB GPUs
   ```

---

## Key Features (v2.0)

- **Minimal System Resource Footprint:**
  - **Flat System RAM:** Eliminates sustained host memory growth via DirectStorage bounce-buffer & staging-gate leak fixes, idle GPU/host pool reclamation (`staging`, auxiliary command lists, `SPARE` scratch, allocators, descriptor heaps, and snapshot pools), and **Microsoft `mimalloc`** global heap allocation for fast Windows OS memory decommit.
  - **Smart DXGI VRAM Auto-Presets:** Queries dedicated adapter VRAM via DXGI at launch to tune `--stream-budget` automatically (`<= 6.5 GiB` -> `1500` MB, `<= 8.5 GiB` -> `2500` MB, `> 8.5 GiB` -> uncapped), while explicit `--stream-budget`, `VICTORY_STREAM_BUDGET`, or `LARP_STREAM_BUDGET` overrides always win.
- **1st-Class NVIDIA & AMD Radeon (RDNA 2 / 3 / 4) Support:**
  - Hardware-gated AMD/RDNA translation and driver fixes (BVH spilled-atomic fences, wave-uniform first-lane heap reads, RDNA float instruction forms, 4 GiB element-view bounds guards, loop exit/edge compaction, and RDNA 2/3/4 capability detection) leaving NVIDIA DXIL codegen untouched.
  - **DLSS / FSR / DittoSR** upscaling & frame generation and **DXR Tier 1.1+** hardware ray tracing alongside native `larp` Direct GPU heap feed (`heapfeed`), tiled/reserved buffers (`sparse`), pooled `D3D12MemAlloc` textures (`texheap`), and disk-backed PSO release (`pipeline`).
- **Async Audio Offload & Smarter Menu Shader Compilation:**
  - Background **Opus** (`apu`) and **DSP convolution** (`dsp`) worker threads with unity IFFT gain scaling eliminate main-thread audio stalls and overdrive crackling.
  - All-core temporary menu shader compilation workers accelerate initial pipeline warmup with a 90-second stuck-tail timeout so menus never lock indefinitely.
- **Single-File Binary, Dual Exports & Full Compatibility:**
  - **Single-File `MiniVI.exe`:** 85 compiled replacement shaders (`*.dxil`, `*.views`, `*.interface`) are embedded at build time via `OUT_DIR` `include_bytes!`, with optional disk override (`shader-replace\` or `LARP_SHADER_REPLACE`).
  - **Dual MSVC & GNU Agility SDK Exports:** Exports `D3D12SDKVersion` (`620`) and `D3D12SDKPath` (`.\D3D12\`) cleanly across both MSVC (`windows-latest` CI) and GNU/MinGW toolchains.
  - **`MiniVI-Launcher`, `VICTORY_*` & Automated Benchmark Harness Compatibility:** Supports `MiniVI.exe play <title_exe>` with `--series-s`, `--res`, `--dlss`, `--framegen`, `--framegen-ready`, `--fg-type`, `--fps`, `--preload`, `--stream-budget`, `--card-budget`, and repeatable `--set KEY=VAL`; translates `VICTORY_*` environment variables when explicit `LARP_*` overrides are unset; writes timestamped `minivi-play-YYYYMMDD-HHMMSS.log` session logs with `Log: <path>` output; stamps `MiniVI v2.0 (<sha>)` into logs and the `F9` performance overlay; and supports native HID DualSense/DS4, mouse & keyboard capture, and the `F10` localized overlay menu.

---

## Community & Testing

- **Official MiniVI Fluxer Server:** [fluxer.gg/o5Ugo5X2](https://fluxer.gg/o5Ugo5X2) — tester preview feedback, hardware telemetry reports, troubleshooting, and community support.
- **GUI Launcher (`MiniVI-Launcher`):** [github.com/Androtim/MiniVI-Launcher](https://github.com/Androtim/MiniVI-Launcher) — recommended companion for installing `v2.0` preview builds, managing Agility SDK & upscaler DLLs, and exporting sanitized logs.

---

## Documentation

- [Setup & Quick Start](docs/setup-and-quickstart.md)
- [CLI Commands & Environment Variables](docs/environment-variables.md)
- [Controls, Mouse & Keyboard, DualSense & Mods](docs/controls-and-input.md)
- [FAQ](docs/faq.md)
- [Troubleshooting & Exit Codes](docs/troubleshooting-and-crashes.md)
- [Releases & Verification](docs/releases.md)
- [Asset Policy](docs/asset-policy.md)

---

## Building from Source

Install the toolchain specified in [`rust-toolchain.toml`](rust-toolchain.toml) (`1.98.1`), Windows C++ Build Tools, and Windows SDK (`dxc.exe`, or set `DXC=<path-to-dxc.exe>`):

```powershell
cargo xtask policy
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo build --release --locked --bin MiniVI
```

---

## Contributing & Bug Reports

When opening an **Issue** or **Pull Request**, please include both your **hardware rig specs** and the **exact run settings** you used, along with a sanitized log bundle (`.\MiniVI.exe zip-logs` or `MiniVI-Launcher` export):

1. **Rig Specs:** CPU, GPU + VRAM size, system RAM, Windows version, and GPU driver version.
2. **Run Settings & Build:** commit SHA / build profile, console profile (`--series-s` or Series X), resolution preset (`--res`), Ray Tracing (`on` / `LARP_HW_RT=0`), Upscaling & Frame Generation flags, `--stream-budget` (auto or explicit), and any custom `VICTORY_*` / `LARP_*` overrides.
3. **Observed Telemetry:** base FPS (without Frame Gen), FG FPS if enabled, VRAM & system RAM / commit usage (`F9` overlay), and any `minivi-play-*.log` or DRED snippets (clean-room — never upload copyrighted files).

*(Templates in [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md) and [`.github/ISSUE_TEMPLATE/bug_report.md`](.github/ISSUE_TEMPLATE/bug_report.md) pre-fill these fields automatically.)*

---

## Non-Commercial & Rights-Holder Notice

MiniVI is a strictly non-commercial, clean-room educational and interoperability research project (no donations, ads, or paid access) containing zero proprietary software files, binaries, assets, or decryption keys. If any rights holder has concerns or requests removal of any material, please contact `minivi.landmine288@passmail.com` and we will comply promptly and without dispute.

---

## License & Upstream Attribution

Licensed under the **GNU General Public License v3.0 or later** ([`LICENSE`](LICENSE)).

- Upstream runtime architecture by **[gamingwithhomie/larp](https://github.com/gamingwithhomie/larp)** (commit `f782a04`, `GPL-3.0-or-later`), building upon **CNF** (`1c2a608`, `GPL-3.0-or-later`), **Darner** (`GPL-3.0-or-later`), and community patch authors.
- MiniVI v1 compatibility layer, Launcher integration, Clean-Room policy automation, and historical research by **VIctory** and **MiniVI** contributors. See [`NOTICE`](NOTICE) for full attributions.
