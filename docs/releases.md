# Releases — Channels & Verification

Releases are published on [GitHub Releases](https://github.com/Androtim/MiniXS/releases).

## Channels

| Channel | Tag Pattern | Who it's for |
|---|---|---|
| **Stable** | `vX.Y.Z` (or date tag without `-`, marked **Latest**) | General players and `MiniXS-Launcher` auto-updates. |
| **Pre-release / Test** | Tags containing `-` (e.g. `v2.0.0-alpha.1`, `v2.0.0-rc.1`, marked **Pre-release** with a `> [!WARNING]` banner) | Early testing and benchmarking only — ignored by `/releases/latest` and launcher stable auto-updates. |

## Single-File Binary & Optional Companions

`MiniXS.exe` embeds compiled replacement shaders (`shader-replace`) directly inside the executable, so no separate `shader-replace\` folder is required at runtime.

Runtime companion folders beside `MiniXS.exe` (typically managed by **[MiniXS-Launcher](https://github.com/Androtim/MiniXS-Launcher/releases/latest)**):
- `D3D12\D3D12Core.dll` (Direct3D 12 Agility SDK 1.620.2)
- `dlss\` / `fsr\` (optional host upscaler / frame-generation DLLs)

## Shader / Pipeline Cache Notes

Updating GPU drivers or changing crates that affect DXIL translation (`crates/larp-shader/`, `crates/larp-gpu/src/shader_cache.rs`, or `shaders/replace/`) invalidates or regenerates cached pipeline artifacts cleanly under `<cache_dir>`.

## Verifying a Download

Every release publishes `MiniXS.exe.sha256` alongside `MiniXS.exe`:
```powershell
Get-FileHash .\MiniXS.exe -Algorithm SHA256
```
