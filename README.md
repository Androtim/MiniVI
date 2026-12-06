# MiniVI (v2.0)

**MiniVI** is an open-source, clean-room Windows Direct3D 12 compatibility runtime built on the upstream [`gamingwithhomie/larp`](https://github.com/gamingwithhomie/larp) (`f782a04`) architecture with full `MiniVI-Launcher` and `GTAVI-Bench` CLI/environment compatibility.

> [!IMPORTANT]
> **This repository contains no game files, proprietary assets, executable images, or third-party SDK redistributables.** It consists strictly of original open-source Rust/HLSL/C++ source files under **GPL-3.0-or-later**. You must use your own legally obtained files locally; see [`docs/asset-policy.md`](docs/asset-policy.md).

---

## Quick Start

1. **Recommended:** Download **[MiniVI-Launcher](https://github.com/Androtim/MiniVI-Launcher/releases/latest)**, which manages `MiniVI.exe`, Direct3D 12 Agility SDK (`D3D12\D3D12Core.dll`), optional upscaler/frame-gen packages, presets, and telemetry logs.
2. **Manual single-file runtime:** `MiniVI.exe` embeds all compiled `shader-replace` shaders directly in the executable (an adjacent `shader-replace\` directory or `LARP_SHADER_REPLACE=<dir>` acts as an optional developer override). Place `D3D12\D3D12Core.dll` (Agility SDK `1.620.2`) next to `MiniVI.exe` and run:
   ```powershell
   .\MiniVI.exe play "<title_dir>\<title_exe>" --series-s --dlss quality --fps 60
   ```
3. **NVIDIA GPUs (prevent `0x887A0005` shader-heap limits):** From an **Administrator PowerShell**, run once:
   ```powershell
   .\MiniVI.exe nv-profile --mb 2048 --exe MiniVI.exe   # or 1024 on 8 GB GPUs
   ```

---

## Key Features (v2.0)

- **Single-File Binary (`MiniVI.exe`):** Compiled replacement shaders (`*.dxil`, `*.views`, `*.interface`) are embedded at build time via `OUT_DIR` `include_bytes!`.
- **Dual MSVC & GNU Agility SDK Exports:** Exports `D3D12SDKVersion` (`620`) and `D3D12SDKPath` (`.\D3D12\`) cleanly across both MSVC (`windows-latest` CI) and GNU/MinGW toolchains.
- **`MiniVI-Launcher` & `GTAVI-Bench` Compatibility:**
  - Supports `MiniVI.exe play <title_exe>` with `--series-s`, `--res`, `--dlss`, `--framegen`, `--framegen-ready`, `--fg-type`, `--fps`, `--preload`, `--stream-budget`, and repeatable `--set KEY=VAL`.
  - Translates `VICTORY_*` environment variables to native runtime/`LARP_*` behavior whenever explicit `LARP_*` overrides are unset.
  - Writes timestamped `minivi-play-YYYYMMDD-HHMMSS.log` session logs, prints `Log: <path>` on startup, and stamps `MiniVI v2.0 (<sha>)` into logs and the `F9` performance overlay.
- **Native `larp` Architecture Preserved:** Direct GPU heap feed (`heapfeed`), tiled/reserved buffers (`sparse`), pooled `D3D12MemAlloc` textures (`texheap`), disk-backed PSO release (`pipeline`), DXR Tier 1.1+ ray tracing, DLSS / FSR / DittoSR upscaling & frame generation, native HID DualSense/DS4, mouse & keyboard capture, and `F10` localized overlay menu.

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

## License & Upstream Attribution

Licensed under the **GNU General Public License v3.0 or later** ([`LICENSE`](LICENSE)).

- Upstream runtime architecture by **[gamingwithhomie/larp](https://github.com/gamingwithhomie/larp)** (commit `f782a04`, `GPL-3.0-or-later`), building upon **CNF** (`1c2a608`, `GPL-3.0-or-later`), **Darner** (`GPL-3.0-or-later`), and community patch authors.
- MiniVI v1 compatibility layer, Launcher integration, Clean-Room policy automation, and historical research by **VIctory** and **MiniVI** contributors. See [`NOTICE`](NOTICE) for full attributions.
