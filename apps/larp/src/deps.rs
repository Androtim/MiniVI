//! Dependency fetchers and launcher compatibility helpers for `MiniXS.exe`:
//! - `get-d3d12`: Microsoft Direct3D 12 Agility SDK `1.620.2` (`D3D12Core.dll` +
//!   `d3d12SDKLayers.dll`) into `<exe_dir>\D3D12\` (or `--dir <path>`).
//! - `get-dlss`: NVIDIA Streamline `v2.14.16` + DLSS/DLSS-G DLLs into
//!   `%LOCALAPPDATA%\victory\nvidia-sdk\Streamline\bin\x64` (or `--dir <path>`).
//! - `get-fsr`: AMD FidelityFX SDK `v2.4.0` DX12 DLLs into
//!   `%LOCALAPPDATA%\victory\amd-fidelityfx` (or `--dir <path>`).
//! - `get-mfg`: MFG Unlocker `v1.7.2` into `%LOCALAPPDATA%\victory\mfg-unlocker`
//!   (or `--dir <path>`).

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result};

/// PowerShell script for `get-d3d12` (Microsoft.Direct3D.D3D12 1.620.2).
const FETCH_D3D12_PS1: &str = r#"param(
    [Parameter(Mandatory=$true)][string]$To
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

$version = '1.620.2'
$packageHash = '70489669C2BBEAF318B62D72B0AC3E753D521387BFC848C9763791C4E920BFCC'
$targets = [ordered]@{
    'D3D12Core.dll'      = '70A6D47D335B4A15180544C01A35B84474522A369DC582D85FE057313A3AEAA0'
    'd3d12SDKLayers.dll' = '3140822F550003D322B0A0681E0C40AF7364C561296A1D7EEB96B3258C9CD32D'
}
$url = "https://www.nuget.org/api/v2/package/Microsoft.Direct3D.D3D12/$version"

$allPresent = $true
foreach ($name in $targets.Keys) {
    $existing = Join-Path $To $name
    if (-not (Test-Path $existing) -or (Get-FileHash $existing -Algorithm SHA256).Hash -ne $targets[$name]) {
        $allPresent = $false
        break
    }
}
if ($allPresent) {
    Write-Host "Microsoft Direct3D 12 Agility SDK $version (D3D12Core.dll + d3d12SDKLayers.dll) is already installed in $To"
    exit 0
}

Write-Host "Downloading Microsoft Direct3D 12 Agility SDK $version from nuget.org (~33 MB)..."
New-Item -ItemType Directory -Force $To | Out-Null
$part = Join-Path $To "microsoft.direct3d.d3d12.$version.nupkg.part"
try {
    if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
        & curl.exe --location --fail --silent --show-error --output $part $url
        if ($LASTEXITCODE -ne 0) { throw "Failed to download $url" }
    } else {
        Invoke-WebRequest -Uri $url -OutFile $part -UseBasicParsing
    }
    $hash = (Get-FileHash $part -Algorithm SHA256).Hash
    if ($hash -ne $packageHash) {
        throw "Package SHA-256 mismatch ($hash); expected $packageHash"
    }
    Write-Host "Extracting x64 Agility SDK binaries into $To..."
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip = [IO.Compression.ZipFile]::OpenRead($part)
    try {
        $lic = $zip.Entries | Where-Object FullName -eq 'LICENSE.txt' | Select-Object -First 1
        if ($lic) {
            [IO.Compression.ZipFileExtensions]::ExtractToFile($lic, (Join-Path $To 'microsoft-d3d12-license.txt'), $true)
        }
        foreach ($name in $targets.Keys) {
            $entryPath = "build/native/bin/x64/$name"
            $entry = $zip.Entries | Where-Object FullName -eq $entryPath | Select-Object -First 1
            if (-not $entry) { throw "Package is missing $entryPath" }
            $dest = Join-Path $To $name
            $tmp = "$dest.part"
            [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $tmp, $true)
            $dllHash = (Get-FileHash $tmp -Algorithm SHA256).Hash
            if ($dllHash -ne $targets[$name]) {
                Remove-Item $tmp -Force -ErrorAction SilentlyContinue
                throw "$name SHA-256 mismatch ($dllHash); expected $($targets[$name])"
            }
            $sigStatus = 'SHA-256 verified'
            $sig = Get-AuthenticodeSignature $tmp
            if ($sig.Status -eq 'HashMismatch') {
                Remove-Item $tmp -Force -ErrorAction SilentlyContinue
                throw "$name Authenticode signature hash mismatch"
            } elseif ($sig.Status -eq 'Valid' -and $sig.SignerCertificate.Subject -like 'CN=Microsoft Corporation,*') {
                $sigStatus = 'SHA-256 + Microsoft signature verified'
            }
            Move-Item $tmp $dest -Force
            Write-Host ("  {0}  {1:N2} MB ({2})" -f $name, ((Get-Item $dest).Length / 1MB), $sigStatus)
        }
    } finally {
        $zip.Dispose()
    }
} finally {
    Remove-Item $part -Force -ErrorAction SilentlyContinue
}
Write-Host "Installed Direct3D 12 Agility SDK $version into $To"
"#;

/// PowerShell script for `get-dlss` (NVIDIA Streamline v2.14.16 + DLSS / DLSS-G).
const FETCH_DLSS_PS1: &str = r#"param(
    [Parameter(Mandatory=$true)][string]$BinDir,
    [Parameter(Mandatory=$true)][string]$LicenseDir
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

$tag = 'v2.14.16'
$dlls = 'sl.interposer.dll', 'sl.common.dll', 'sl.dlss.dll', 'sl.dlss_g.dll', 'sl.reflex.dll', 'sl.pcl.dll', 'nvngx_dlss.dll', 'nvngx_dlssg.dll'
$url = "https://github.com/NVIDIA-RTX/Streamline/releases/download/$tag/streamline-sdk-$tag.zip"

function Get-File([string]$SrcUrl, [string]$OutPath) {
    New-Item -ItemType Directory -Force (Split-Path $OutPath) | Out-Null
    $part = "$OutPath.part"
    if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
        & curl.exe --location --fail --silent --show-error --output $part $SrcUrl
        if ($LASTEXITCODE -ne 0) { Remove-Item $part -ErrorAction SilentlyContinue; throw "Failed to download $SrcUrl" }
    } else {
        Invoke-WebRequest -Uri $SrcUrl -OutFile $part -UseBasicParsing -ErrorAction Stop
    }
    Move-Item $part $OutPath -Force
}

function Resolve-SafeDest([string]$RootDir, [string]$EntryName) {
    $leaf = [IO.Path]::GetFileName(($EntryName -replace '\\', '/'))
    if ([string]::IsNullOrEmpty($leaf) -or $leaf -eq '.' -or $leaf -eq '..') {
        throw "Refusing archive entry without safe leaf filename: $EntryName"
    }
    $resolvedRoot = [IO.Path]::GetFullPath($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($RootDir))
    New-Item -ItemType Directory -Force $resolvedRoot | Out-Null
    $dest = [IO.Path]::GetFullPath((Join-Path $resolvedRoot $leaf))
    $prefix = $resolvedRoot.TrimEnd([IO.Path]::DirectorySeparatorChar, [IO.Path]::AltDirectorySeparatorChar) + [IO.Path]::DirectorySeparatorChar
    if (-not $dest.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing unsafe archive entry path: $EntryName"
    }
    $dest
}

function Test-NvidiaDllSignature([string]$Path, [string]$DisplayName) {
    $sig = Get-AuthenticodeSignature -FilePath $Path
    $subject = if ($sig.SignerCertificate) { [string]$sig.SignerCertificate.Subject } else { '' }
    if ($sig.Status -ne 'Valid' -or $subject -notlike '*NVIDIA*') {
        Remove-Item $Path -Force -ErrorAction SilentlyContinue
        throw "$DisplayName Authenticode signature verification failed (Status=$($sig.Status), Subject='$subject')"
    }
}

function Get-Range([string]$SrcUrl, [long]$First, [long]$Last) {
    $q = [Net.HttpWebRequest]::Create($SrcUrl)
    $q.UserAgent = 'MiniXS-get-dlss'
    $q.AddRange($First, $Last)
    $r = $q.GetResponse()
    try {
        if ([int]$r.StatusCode -ne 206) { throw 'Server did not return 206 Partial Content' }
        $m = New-Object IO.MemoryStream
        $r.GetResponseStream().CopyTo($m)
        , $m.ToArray()
    } finally { $r.Close() }
}

function Get-FromZip([string]$SrcUrl, [string]$WantRegex) {
    $h = [Net.HttpWebRequest]::Create($SrcUrl); $h.Method = 'HEAD'; $h.UserAgent = 'MiniXS-get-dlss'
    $r = $h.GetResponse(); $real = $r.ResponseUri.AbsoluteUri; $length = $r.ContentLength; $r.Close()
    $tailLen = [Math]::Min($length, 2MB)
    $tail = Get-Range $real ($length - $tailLen) ($length - 1)
    $end = -1
    for ($i = $tail.Length - 22; $i -ge 0; $i--) {
        if ($tail[$i] -eq 0x50 -and $tail[$i + 1] -eq 0x4b -and $tail[$i + 2] -eq 5 -and $tail[$i + 3] -eq 6) { $end = $i; break }
    }
    if ($end -lt 0) { throw 'No zip central directory found' }
    $dirSize = [BitConverter]::ToUInt32($tail, $end + 12)
    $dirAt = [BitConverter]::ToUInt32($tail, $end + 16)
    if ($dirAt -eq [uint32]::MaxValue) { throw 'Zip64 archives are not supported by range reader' }
    $dir = if ($dirAt -ge $length - $tailLen) {
        $from = [int]($dirAt - ($length - $tailLen)); , $tail[$from..($from + $dirSize - 1)]
    } else { Get-Range $real $dirAt ($dirAt + $dirSize - 1) }
    $at = 0
    while ($at + 46 -le $dir.Length -and [BitConverter]::ToUInt32($dir, $at) -eq 0x02014b50) {
        $method = [BitConverter]::ToUInt16($dir, $at + 10)
        $packed = [BitConverter]::ToUInt32($dir, $at + 20)
        $size = [BitConverter]::ToUInt32($dir, $at + 24)
        $nameLen = [BitConverter]::ToUInt16($dir, $at + 28)
        $extraLen = [BitConverter]::ToUInt16($dir, $at + 30)
        $noteLen = [BitConverter]::ToUInt16($dir, $at + 32)
        $headerAt = [BitConverter]::ToUInt32($dir, $at + 42)
        $name = [Text.Encoding]::UTF8.GetString($dir, $at + 46, $nameLen)
        $at += 46 + $nameLen + $extraLen + $noteLen
        $norm = $name -replace '\\', '/'
        if ($norm -notmatch $WantRegex -or $norm -match '(^|/)development/') { continue }
        if ($norm -match '(^|/)\.\.(/|$)') { throw "Refusing unsafe archive entry path: $name" }
        $piece = Get-Range $real $headerAt ($headerAt + 30 + $nameLen + 2048 + $packed - 1)
        if ([BitConverter]::ToUInt32($piece, 0) -ne 0x04034b50) { throw "Missing local file header for $name" }
        $dataAt = 30 + [BitConverter]::ToUInt16($piece, 26) + [BitConverter]::ToUInt16($piece, 28)
        if ($dataAt + $packed -gt $piece.Length) { throw "Unexpected local header size for $name" }
        $out = [IO.MemoryStream]::new()
        if ($method -eq 0) { $out.Write($piece, $dataAt, [int]$packed) }
        elseif ($method -eq 8) {
            $in = [IO.MemoryStream]::new($piece, $dataAt, [int]$packed)
            $z = [IO.Compression.DeflateStream]::new($in, [IO.Compression.CompressionMode]::Decompress)
            $z.CopyTo($out); $z.Close()
        } else { throw "Unsupported zip compression method ($method) for $name" }
        if ($out.Length -ne $size) { throw "Extracted size mismatch for $name" }
        $targetDir = if ($norm -match '(^|/)bin/x64/') { $BinDir } else { $LicenseDir }
        $dest = Resolve-SafeDest $targetDir $norm
        $leaf = [IO.Path]::GetFileName($dest)
        $tmp = "$dest.part"
        try {
            [IO.File]::WriteAllBytes($tmp, $out.ToArray())
            if ($leaf -like '*.dll') {
                Test-NvidiaDllSignature $tmp $leaf
            }
            Move-Item $tmp $dest -Force
        } catch {
            Remove-Item $tmp -Force -ErrorAction SilentlyContinue
            throw
        }
        Write-Host ("  {0}  {1:N1} MB" -f $leaf, ($size / 1MB))
    }
}

Write-Host "NVIDIA Streamline $tag (DLSS + DLSS Frame Generation) -> $BinDir"
$missing = @($dlls | Where-Object { -not (Test-Path (Join-Path $BinDir $_)) })
if (-not $missing) {
    Write-Host "All NVIDIA DLSS / Streamline DLLs are already present in $BinDir"
    exit 0
}

$names = ($dlls | ForEach-Object { [regex]::Escape($_) }) -join '|'
$want = "(^|/)bin/x64/($names|[^/]*license[^/]*\.txt)$|^([^/]+/)?license\.txt$"
try {
    Get-FromZip $url $want
} catch {
    Write-Host "  Partial HTTP range fetch fell back to full archive ($($_.Exception.Message))."
}

if (@($dlls | Where-Object { -not (Test-Path (Join-Path $BinDir $_)) })) {
    Write-Host "Downloading full Streamline SDK archive (~263 MB)..."
    $tempRoot = Join-Path ([IO.Path]::GetTempPath()) ("minixs-sl-" + [Guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Force $tempRoot | Out-Null
    try {
        $zipPath = Join-Path $tempRoot "streamline-sdk-$tag.zip"
        Get-File $url $zipPath
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $zip = [IO.Compression.ZipFile]::OpenRead($zipPath)
        try {
            $hasInterposer = $false
            foreach ($entry in $zip.Entries) {
                if ([string]::IsNullOrEmpty($entry.Name) -or $entry.FullName.EndsWith('/') -or $entry.FullName.EndsWith('\')) { continue }
                $norm = $entry.FullName -replace '\\', '/'
                if ($norm -notmatch $want -or $norm -match '(^|/)development/') { continue }
                if ($norm -match '(^|/)\.\.(/|$)') { throw "Refusing unsafe archive entry path: $($entry.FullName)" }
                $targetDir = if ($norm -match '(^|/)bin/x64/') { $BinDir } else { $LicenseDir }
                $dest = Resolve-SafeDest $targetDir $norm
                $leaf = [IO.Path]::GetFileName($dest)
                $tmp = "$dest.part"
                try {
                    [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $tmp, $true)
                    if ($leaf -like '*.dll') {
                        Test-NvidiaDllSignature $tmp $leaf
                    }
                    Move-Item $tmp $dest -Force
                } catch {
                    Remove-Item $tmp -Force -ErrorAction SilentlyContinue
                    throw
                }
                if ($leaf -eq 'sl.interposer.dll') { $hasInterposer = $true }
                Write-Host ("  {0}  {1:N1} MB" -f $leaf, ($entry.Length / 1MB))
            }
            if (-not $hasInterposer) { throw 'Streamline archive does not contain bin\x64\sl.interposer.dll' }
        } finally {
            $zip.Dispose()
        }
    } finally {
        Remove-Item $tempRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}

$still = @($dlls | Where-Object { -not (Test-Path (Join-Path $BinDir $_)) })
if ($still) { throw "Missing expected NVIDIA DLLs after download: $($still -join ', ')" }
foreach ($name in $dlls) {
    Test-NvidiaDllSignature (Join-Path $BinDir $name) $name
}
Write-Host "Installed NVIDIA Streamline $tag into $BinDir (Authenticode verified)"
"#;

/// PowerShell script for `get-fsr` (AMD FidelityFX SDK v2.4.0).
const FETCH_FSR_PS1: &str = r#"param(
    [Parameter(Mandatory=$true)][string]$To
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

$tag = 'v2.4.0'
$base = "https://raw.githubusercontent.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/$tag/Kits/FidelityFX"
$files = [ordered]@{
    'amd_fidelityfx_loader_dx12.dll'          = 'E2191D3C0828BE45EB8AFFD4E3EC0378F2293ADC345B772A7170EDCF3B021ECB'
    'amd_fidelityfx_upscaler_dx12.dll'        = 'AAD4FCCCCB29084A655F9A4F9F613BD22C8C03FB4A0F8840148CC6543B4CCACE'
    'amd_fidelityfx_framegeneration_dx12.dll' = 'E6843252F58B0341A0D80F6A20BC0D840643EE95BC48C22CAC08745344577BB6'
}

function Get-File([string]$SrcUrl, [string]$OutPath) {
    New-Item -ItemType Directory -Force (Split-Path $OutPath) | Out-Null
    $part = "$OutPath.part"
    if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
        & curl.exe --location --fail --silent --show-error --output $part $SrcUrl
        if ($LASTEXITCODE -ne 0) { Remove-Item $part -ErrorAction SilentlyContinue; throw "Failed to download $SrcUrl" }
    } else {
        Invoke-WebRequest -Uri $SrcUrl -OutFile $part -UseBasicParsing -ErrorAction Stop
    }
    $part
}

Write-Host "Downloading AMD FidelityFX SDK $tag -> $To"
New-Item -ItemType Directory -Force $To | Out-Null
foreach ($name in $files.Keys) {
    $dest = Join-Path $To $name
    if ((Test-Path $dest) -and (Get-FileHash $dest -Algorithm SHA256).Hash -eq $files[$name]) {
        Write-Host "  $name already present (verified)"
        continue
    }
    $part = Get-File "$base/signedbin/$name" $dest
    $hash = (Get-FileHash $part -Algorithm SHA256).Hash
    if ($hash -ne $files[$name]) {
        Remove-Item $part -Force -ErrorAction SilentlyContinue
        throw "$name SHA-256 mismatch ($hash); expected $($files[$name])"
    }
    Move-Item $part $dest -Force
    Write-Host ("  {0}  {1:N2} MB (verified)" -f $name, ((Get-Item $dest).Length / 1MB))
}
try {
    $licDest = Join-Path $To 'amd-fidelityfx-license.md'
    $licPart = Get-File "$base/docs/license.md" $licDest
    Move-Item $licPart $licDest -Force
} catch {
    Write-Host "  (Notice: license file fetch skipped: $($_.Exception.Message))"
}
Write-Host "Installed AMD FidelityFX SDK $tag into $To"
"#;

/// PowerShell script for `get-mfg` (MFG Unlocker v1.7.2).
const FETCH_MFG_PS1: &str = r#"param(
    [Parameter(Mandatory=$true)][string]$To
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

$version = '1.7.2'
$packageHash = 'E002D624E3E7BA5CEDAB7211043C096FE8F555C30FF43500235A0686C7893F22'
$moduleHash = 'A9B1C01727FA72763BEF8F604E44EC165CE1C98272DE00719572B766A11CF28F'
$url = "https://github.com/dashdogy/MFG-Unlocker/releases/download/v$version/MFGUnlocker-v$version.zip"

$target = Join-Path $To 'MFGUnlocker.dll'
if ((Test-Path $target) -and (Get-FileHash $target -Algorithm SHA256).Hash -eq $moduleHash) {
    Write-Host "MFG Unlocker $version is already installed in $To"
    exit 0
}

Write-Host "Downloading MFG Unlocker $version -> $To"
New-Item -ItemType Directory -Force $To | Out-Null
$part = Join-Path $To "MFGUnlocker-v$version.zip.part"
try {
    if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
        & curl.exe --location --fail --silent --show-error --output $part $url
        if ($LASTEXITCODE -ne 0) { throw "Failed to download $url" }
    } else {
        Invoke-WebRequest -Uri $url -OutFile $part -UseBasicParsing
    }
    $hash = (Get-FileHash $part -Algorithm SHA256).Hash
    if ($hash -ne $packageHash) {
        throw "Zip SHA-256 mismatch ($hash); expected $packageHash"
    }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip = [IO.Compression.ZipFile]::OpenRead($part)
    try {
        $entry = $zip.Entries | Where-Object Name -eq 'MFGUnlocker.dll' | Select-Object -First 1
        if (-not $entry) { throw 'Archive does not contain MFGUnlocker.dll' }
        $tmp = "$target.part"
        [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $tmp, $true)
        foreach ($name in 'LICENSE', 'LICENSE.txt', 'NOTICE.md', 'NOTICE.txt', 'README.md', 'README.txt') {
            $doc = $zip.Entries | Where-Object Name -eq $name | Select-Object -First 1
            if ($doc) {
                [IO.Compression.ZipFileExtensions]::ExtractToFile($doc, (Join-Path $To $name), $true)
            }
        }
        $dllHash = (Get-FileHash $tmp -Algorithm SHA256).Hash
        if ($dllHash -ne $moduleHash) {
            Remove-Item $tmp -Force -ErrorAction SilentlyContinue
            throw "MFGUnlocker.dll SHA-256 mismatch ($dllHash); expected $moduleHash"
        }
        Move-Item $tmp $target -Force
    } finally {
        $zip.Dispose()
    }
} finally {
    Remove-Item $part -Force -ErrorAction SilentlyContinue
}
Write-Host "Installed MFG Unlocker $version into $To"
"#;

/// Returns `true` when this process is attached to an interactive console window.
#[cfg(windows)]
fn has_console_window() -> bool {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetConsoleWindow() -> *mut std::ffi::c_void;
    }
    // SAFETY: plain Win32 query returning the console HWND (or null when headless).
    unsafe { !GetConsoleWindow().is_null() }
}

/// Resolves `<exe_dir>\D3D12` unless overridden by `--dir`.
pub fn resolve_d3d12_dir(override_dir: Option<&Path>) -> Result<PathBuf> {
    if let Some(dir) = override_dir {
        return Ok(dir.to_path_buf());
    }
    let exe = std::env::current_exe().context("determining current MiniXS.exe path")?;
    let exe_dir = exe.parent().context("current executable has no parent folder")?;
    Ok(exe_dir.join("D3D12"))
}

/// Resolves `%LOCALAPPDATA%\victory` (or `VICTORY_HOME`).
pub fn victory_home_dir() -> Result<PathBuf> {
    if let Some(home) = std::env::var_os("VICTORY_HOME").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(home));
    }
    let local = std::env::var_os("LOCALAPPDATA")
        .filter(|v| !v.is_empty())
        .context("LOCALAPPDATA is not set")?;
    Ok(PathBuf::from(local).join("victory"))
}

/// Resolves `(bin_dir, license_dir)` for `get-dlss`.
pub fn resolve_dlss_dirs(override_dir: Option<&Path>) -> Result<(PathBuf, PathBuf)> {
    if let Some(dir) = override_dir {
        return Ok((dir.to_path_buf(), dir.to_path_buf()));
    }
    let sl = victory_home_dir()?.join("nvidia-sdk").join("Streamline");
    Ok((sl.join("bin").join("x64"), sl))
}

/// Resolves target directory for `get-fsr`.
pub fn resolve_fsr_dir(override_dir: Option<&Path>) -> Result<PathBuf> {
    if let Some(dir) = override_dir {
        return Ok(dir.to_path_buf());
    }
    Ok(victory_home_dir()?.join("amd-fidelityfx"))
}

/// Resolves target directory for `get-mfg`.
pub fn resolve_mfg_dir(override_dir: Option<&Path>) -> Result<PathBuf> {
    if let Some(dir) = override_dir {
        return Ok(dir.to_path_buf());
    }
    Ok(victory_home_dir()?.join("mfg-unlocker"))
}

#[cfg(windows)]
fn run_powershell_script(tag: &str, script_body: &str, ps_args: &[(&str, &Path)]) -> Result<()> {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    let _ = std::io::stdout().flush();
    let script_path = std::env::temp_dir().join(format!("minixs-{tag}-{}.ps1", std::process::id()));
    std::fs::write(&script_path, script_body)
        .with_context(|| format!("writing temporary script {}", script_path.display()))?;

    let mut cmd = Command::new("powershell.exe");
    cmd.args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"])
        .arg(&script_path);
    for (flag, val) in ps_args {
        cmd.arg(flag).arg(val);
    }
    if !has_console_window() {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let status = cmd.status().context("starting Windows PowerShell (powershell.exe)");
    let _ = std::fs::remove_file(&script_path);
    let status = status?;
    anyhow::ensure!(
        status.success(),
        "{tag} helper script exited with status {status}"
    );
    Ok(())
}

#[cfg(not(windows))]
fn run_powershell_script(tag: &str, _script_body: &str, _ps_args: &[(&str, &Path)]) -> Result<()> {
    anyhow::bail!("`MiniXS {tag}` downloads Windows runtime binaries and requires Windows")
}

/// `MiniXS.exe get-d3d12`: installs Agility SDK `1.620.2` (`D3D12Core.dll` and
/// `d3d12SDKLayers.dll`) into `<exe_dir>\D3D12\` (or `--dir <path>`).
pub fn get_d3d12(dir: Option<PathBuf>) -> Result<()> {
    let target = resolve_d3d12_dir(dir.as_deref())?;
    println!("Target Agility SDK directory: {}", target.display());
    run_powershell_script("get-d3d12", FETCH_D3D12_PS1, &[("-To", &target)])?;
    anyhow::ensure!(
        target.join("D3D12Core.dll").is_file() && target.join("d3d12SDKLayers.dll").is_file(),
        "Agility SDK files were not found in {} after installation",
        target.display()
    );
    Ok(())
}

/// `MiniXS.exe get-dlss`: installs NVIDIA Streamline `v2.14.16` + DLSS/DLSS-G DLLs.
pub fn get_dlss(dir: Option<PathBuf>) -> Result<()> {
    let (bin_dir, lic_dir) = resolve_dlss_dirs(dir.as_deref())?;
    run_powershell_script(
        "get-dlss",
        FETCH_DLSS_PS1,
        &[("-BinDir", &bin_dir), ("-LicenseDir", &lic_dir)],
    )?;
    anyhow::ensure!(
        bin_dir.join("sl.interposer.dll").is_file(),
        "sl.interposer.dll was not found in {} after download",
        bin_dir.display()
    );
    Ok(())
}

/// `MiniXS.exe get-fsr`: installs AMD FidelityFX SDK `v2.4.0` DX12 DLLs.
pub fn get_fsr(dir: Option<PathBuf>) -> Result<()> {
    let target = resolve_fsr_dir(dir.as_deref())?;
    run_powershell_script("get-fsr", FETCH_FSR_PS1, &[("-To", &target)])?;
    anyhow::ensure!(
        target.join("amd_fidelityfx_loader_dx12.dll").is_file()
            && target.join("amd_fidelityfx_framegeneration_dx12.dll").is_file(),
        "AMD FidelityFX DLLs were not found in {} after download",
        target.display()
    );
    Ok(())
}

/// `MiniXS.exe get-mfg`: installs MFG Unlocker `v1.7.2`.
pub fn get_mfg(dir: Option<PathBuf>) -> Result<()> {
    let target = resolve_mfg_dir(dir.as_deref())?;
    run_powershell_script("get-mfg", FETCH_MFG_PS1, &[("-To", &target)])?;
    anyhow::ensure!(
        target.join("MFGUnlocker.dll").is_file(),
        "MFGUnlocker.dll was not found in {} after download",
        target.display()
    );
    Ok(())
}

/// `MiniXS.exe shaders`: fast compatibility no-op for legacy `MiniXS-Launcher` v0.2.x
/// Step 1 of 2 shader warmup (which previously invoked the in-memory diagnostic translator
/// without writing to `%LOCALAPPDATA%\larp\cache`, causing multi-minute stalls on every launch).
pub fn shaders() -> Result<()> {
    println!(
        "MiniXS v2.1 caches translated shaders and compiled GPU pipeline blobs automatically on demand \
         under %LOCALAPPDATA%\\larp\\cache; standalone `shaders` warmup is not required \
         (use `MiniXS.exe translate` for offline diagnostics or `MiniXS.exe play --preload` to warm known pipelines)."
    );
    Ok(())
}

/// `MiniXS.exe preload`: fast compatibility no-op for launcher/CLI preload actions.
pub fn preload(_paths: Vec<PathBuf>, _jobs: Option<usize>) -> Result<()> {
    println!(
        "MiniXS v2.1 caches compiled GPU pipeline blobs automatically on demand under %LOCALAPPDATA%\\larp\\cache \
         (use `MiniXS.exe translate` for offline diagnostics or `MiniXS.exe play --preload` to warm known pipelines and exit)."
    );
    Ok(())
}

/// `MiniXS.exe warm`: compatibility no-op for `MiniVI-Launcher` v1 upgrade migrations.
pub fn warm(used: bool) -> Result<()> {
    if used {
        println!("MiniXS v2.1.0 caches individual GPU pipeline blobs automatically on demand; `warm --used` is not required.");
    } else {
        println!("MiniXS v2.1.0 caches individual GPU pipeline blobs automatically on demand; `warm` is not required.");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_d3d12_dir_honors_override_and_defaults_beside_exe() {
        let custom = Path::new("custom-d3d12");
        assert_eq!(resolve_d3d12_dir(Some(custom)).unwrap(), custom);
        let default = resolve_d3d12_dir(None).unwrap();
        assert_eq!(default.file_name().and_then(|n| n.to_str()), Some("D3D12"));
    }

    #[test]
    fn resolve_sdk_dirs_honor_override() {
        let custom = Path::new("custom-sdk");
        assert_eq!(resolve_dlss_dirs(Some(custom)).unwrap(), (custom.to_path_buf(), custom.to_path_buf()));
        assert_eq!(resolve_fsr_dir(Some(custom)).unwrap(), custom);
        assert_eq!(resolve_mfg_dir(Some(custom)).unwrap(), custom);
    }

    #[test]
    fn fetch_dlss_script_uses_safe_zip_reader_and_nvidia_authenticode() {
        assert!(!FETCH_DLSS_PS1.contains("Expand-Archive"));
        assert!(FETCH_DLSS_PS1.contains("[IO.Compression.ZipFile]::OpenRead"));
        assert!(FETCH_DLSS_PS1.contains("[IO.Path]::GetFileName"));
        assert!(FETCH_DLSS_PS1.contains("Get-AuthenticodeSignature"));
        assert!(FETCH_DLSS_PS1.contains("*NVIDIA*"));
    }
}
