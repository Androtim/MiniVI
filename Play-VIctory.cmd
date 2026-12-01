@echo off
setlocal EnableExtensions DisableDelayedExpansion
if not "%~1"=="" if /i not "%~1"=="pareto-residency" (
  echo Usage: Play-VIctory.cmd pareto-residency 1>&2
  exit /b 2
)
set "title_exe="
if defined VICTORY_GAME_EXE if exist "%VICTORY_GAME_EXE%" set "title_exe=%VICTORY_GAME_EXE%"
if not defined title_exe (
  if not defined VICTORY_GAME_DIR (
    echo Set VICTORY_GAME_DIR to your own GDK title folder containing MicrosoftGame.config ^(or set VICTORY_GAME_EXE^). 1>&2
    exit /b 2
  )
  for /f "usebackq delims=" %%E in (`powershell -NoProfile -Command "$d=$env:VICTORY_GAME_DIR; if(Test-Path (Join-Path $d 'MicrosoftGame.config')){try{[xml]$x=Get-Content (Join-Path $d 'MicrosoftGame.config') -Raw; $n=@($x.Game.ExecutableList.Executable | ForEach-Object{$_.Name} | Where-Object{$_}) | Select-Object -First 1; if($n -and (Test-Path (Join-Path $d $n))){Join-Path $d $n; exit 0}}catch{}}; $c=@(Get-ChildItem -LiteralPath $d -Filter '*.exe' -File -ErrorAction SilentlyContinue | Where-Object{$_.Name -notmatch '^(MiniVI|victory)([_-].*)?\.exe$'}); if($c.Count -eq 1){$c[0].FullName}"`) do set "title_exe=%%E"
)
if not defined title_exe (
  echo Set VICTORY_GAME_DIR to a GDK title folder containing MicrosoftGame.config ^(or set VICTORY_GAME_EXE^). 1>&2
  exit /b 2
)
set "runner=%~dp0MiniVI.exe"
if not exist "%runner%" set "runner=%~dp0target\release\MiniVI.exe"
if not exist "%runner%" set "runner=%~dp0target\release\victory.exe"
if not exist "%runner%" (
  echo Extract the Windows release or run cargo build --release --locked -p victory. 1>&2
  exit /b 2
)
if not defined VICTORY_AMBIENT_AIR set "VICTORY_AMBIENT_AIR=1.5"
if not defined VICTORY_CACHE_DIR set "VICTORY_CACHE_DIR=%LOCALAPPDATA%\VIctory\cache-pareto"
if not defined VICTORY_TEXTURE_NO_WAIT set "VICTORY_TEXTURE_NO_WAIT=1"
if not defined VICTORY_RELAY set "VICTORY_RELAY=2"
if not defined VICTORY_WIDE_BACK set "VICTORY_WIDE_BACK=1"
if not defined VICTORY_CARD_REHASH_RUNS set "VICTORY_CARD_REHASH_RUNS=1"
if not defined VICTORY_JOIN_COPIES set "VICTORY_JOIN_COPIES=1"
if not defined VICTORY_INDIRECT_WINDOW set "VICTORY_INDIRECT_WINDOW=1"
if not defined VICTORY_RELAY_COPY set "VICTORY_RELAY_COPY=1"
if not defined VICTORY_CARD_STEPS set "VICTORY_CARD_STEPS=2"
if not defined VICTORY_INDIRECT_BATCH set "VICTORY_INDIRECT_BATCH=2"
if not defined VICTORY_MAP_THREADS set "VICTORY_MAP_THREADS=1"
if not defined VICTORY_CARD_AWAKE set "VICTORY_CARD_AWAKE=1"
if not defined VICTORY_SHOW_AFTER set "VICTORY_SHOW_AFTER=1"
if not defined VICTORY_AMBIENT set "VICTORY_AMBIENT=0.8"
if not defined VICTORY_THIN set "VICTORY_THIN=1"
if not defined VICTORY_JOIN_PARTS set "VICTORY_JOIN_PARTS=8"
if not defined VICTORY_UPLOAD_AHEAD set "VICTORY_UPLOAD_AHEAD=1"
if not defined VICTORY_LEVELS_ON_DEMAND set "VICTORY_LEVELS_ON_DEMAND=1"
if not defined VICTORY_CARD_BUFFERS_MIN_KB set "VICTORY_CARD_BUFFERS_MIN_KB=64"
if not defined VICTORY_LOG if not defined RUST_LOG set "VICTORY_LOG=warn"
"%runner%" run "%title_exe%" --console series-s --execute
exit /b %errorlevel%
