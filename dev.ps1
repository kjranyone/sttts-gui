#Requires -Version 5.1
<#
.SYNOPSIS
    Development launcher for sttts-gui

.DESCRIPTION
    gui: runs cargo build for the GUI, then launches it. No Python or uv needed (the backend is Rust, in the same process as the GUI).
    say: builds the CLI (sttts-say) on its own, as the release does (without the microphone / ASR code).
    If no command is given, you are asked what to do. With -Mode alone, the command is gui.
    cargo build runs every time (only changed crates are recompiled, so a stale build can't slip through).
    Models (Irodori-TTS / ASR) are downloaded automatically on the first launch.
    The GUI build places the ASIO SDK the same way CI does (downloaded once, then reused).
    dev.sh is the same launcher for macOS / Linux (sttts-say only; the GUI is Windows-only).

.EXAMPLE
    .\dev.ps1                       # choose what to do interactively
    .\dev.ps1 -Mode real            # GUI with the real engine, no prompt
    .\dev.ps1 gui -DebugBuild -Mode mock
    .\dev.ps1 say                   # build target\release\sttts-say.exe
#>
[CmdletBinding()]
param(
    # gui: build and launch the GUI / say: build the CLI (sttts-say).
    # If omitted, gui when -Mode is given, otherwise you are asked to choose.
    [Parameter(Position = 0)]
    [ValidateSet('gui', 'say')]
    [string]$Command,

    # GUI only. mock: no model download / real: runs Irodori + ASR (downloads models on first run).
    # If omitted: real with "gui", otherwise you are asked to choose.
    [ValidateSet('mock', 'real')]
    [string]$Mode,

    # Use the debug profile (target/debug) instead of release
    [switch]$DebugBuild,

    # Extra arguments passed through to the GUI executable
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$AppArgs
)

$ErrorActionPreference = 'Stop'
$Root = if ($PSScriptRoot) { $PSScriptRoot } else { Split-Path -Parent $MyInvocation.MyCommand.Path }

function Fail([string]$Message) {
    Write-Host "[dev.ps1] ERROR: $Message" -ForegroundColor Red
    exit 1
}
function Step([string]$Message) {
    Write-Host "[dev.ps1] $Message" -ForegroundColor Cyan
}
function Select-Task {
    # Ask what to do (empty = GUI with the real engine)
    Write-Host ""
    Write-Host "Choose what to do:" -ForegroundColor Cyan
    Write-Host "  [1] real : launch the GUI with the real engine (Irodori + ASR; models download on first run; default)"
    Write-Host "  [2] mock : launch the GUI without models (for checking the UI and wiring)"
    Write-Host "  [3] say  : build the CLI (sttts-say)"
    while ($true) {
        $choice = Read-Host "Choice [1/2/3] (empty = 1)"
        switch ($choice.Trim().ToLower()) {
            ''     { return 'real' }
            '1'    { return 'real' }
            'real' { return 'real' }
            '2'    { return 'mock' }
            'mock' { return 'mock' }
            '3'    { return 'say' }
            'say'  { return 'say' }
            default {
                Write-Host "  Enter 1, 2 or 3 (real / mock / say)" -ForegroundColor Yellow
            }
        }
    }
}
function Build([string]$Package) {
    # One package per cargo call: building the GUI and sttts-say together would unify their features
    # and put the microphone / ASR code into sttts-say
    Step "Running cargo build -p $Package ($Config) (a few minutes the first time, incremental afterwards)"
    Push-Location $Root
    try {
        if ($DebugBuild) { cargo build -p $Package } else { cargo build --release -p $Package }
        if ($LASTEXITCODE -ne 0) { Fail 'cargo build failed' }
    }
    finally { Pop-Location }
}
function Install-AsioSdk {
    # Same placement as CI (.github/workflows/ci.yml). asio-sys would download the SDK itself and
    # Expand-Archive it; started from PowerShell 7 that leaves an empty %TEMP%\asio_sdk.
    # SDK 2.3.5 headers include from the SDK root (`host/pc/asiolist.h`). asio-sys 0.4.0 only adds
    # host / common / host/pc, so the root goes on the C++ and bindgen include paths.
    # bindgen reads arguments like a shell and drops `\`, so the include path uses `/`.
    if ($env:CPAL_ASIO_DIR) {
        if (-not (Test-Path -LiteralPath (Join-Path $env:CPAL_ASIO_DIR 'common\asio.h'))) {
            Fail "CPAL_ASIO_DIR does not contain the ASIO SDK: $env:CPAL_ASIO_DIR"
        }
        $sdk = Get-Item -LiteralPath $env:CPAL_ASIO_DIR
    } else {
        $cacheRoot = Join-Path $env:LOCALAPPDATA 'sttts-gui\asio'
        $sdk = $null
        if (Test-Path -LiteralPath $cacheRoot) {
            $sdk = Get-ChildItem -LiteralPath $cacheRoot -Directory -ErrorAction SilentlyContinue |
                Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName 'common\asio.h') } |
                Select-Object -First 1
        }
        if (-not $sdk) {
            if (-not (Get-Command tar -ErrorAction SilentlyContinue)) {
                Fail 'tar not found (Windows 11 includes it). It is needed to extract the ASIO SDK.'
            }
            Step 'Fetching the ASIO SDK'
            $stage = Join-Path ([System.IO.Path]::GetTempPath()) ('sttts-asio-' + [guid]::NewGuid().ToString('n'))
            New-Item -ItemType Directory -Force -Path $stage | Out-Null
            $zip = Join-Path $stage 'asio_sdk.zip'
            try {
                $ProgressPreference = 'SilentlyContinue'
                try {
                    # -UseBasicParsing: Windows PowerShell 5.1 otherwise goes through the IE engine
                    Invoke-WebRequest -Uri 'https://www.steinberg.net/asiosdk' -OutFile $zip -UseBasicParsing
                } catch {
                    Fail "Could not download the ASIO SDK: $($_.Exception.Message)"
                }
                & tar -xf $zip -C $stage
                if ($LASTEXITCODE -ne 0) { Fail 'ASIO SDK was not extracted' }
                $extracted = Get-ChildItem -LiteralPath $stage -Directory |
                    Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName 'common\asio.h') } |
                    Select-Object -First 1
                if (-not $extracted) { Fail 'ASIO SDK was not extracted' }
                New-Item -ItemType Directory -Force -Path $cacheRoot | Out-Null
                $dest = Join-Path $cacheRoot $extracted.Name
                if (Test-Path -LiteralPath $dest) { Remove-Item -LiteralPath $dest -Recurse -Force }
                Move-Item -LiteralPath $extracted.FullName -Destination $dest
                $sdk = Get-Item -LiteralPath $dest
                Step "ASIO SDK cached at $($sdk.FullName)"
            } finally {
                if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
            }
        }
    }
    $env:CPAL_ASIO_DIR = $sdk.FullName
    $root = $sdk.FullName -replace '\\', '/'
    # A runner libclang older than the MSVC STL stops bindgen with STL1000. Bindings only, so skip that check.
    foreach ($flag in @(
            @{ Name = 'CXXFLAGS'; Value = "-I$root" }
            @{ Name = 'BINDGEN_EXTRA_CLANG_ARGS'; Value = "-I$root" }
            @{ Name = 'BINDGEN_EXTRA_CLANG_ARGS'; Value = '-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH' }
        )) {
        $cur = [Environment]::GetEnvironmentVariable($flag.Name, 'Process')
        if ([string]::IsNullOrEmpty($cur)) {
            Set-Item -Path "Env:$($flag.Name)" -Value $flag.Value
        } elseif (-not $cur.Contains($flag.Value)) {
            Set-Item -Path "Env:$($flag.Name)" -Value "$cur $($flag.Value)"
        }
    }
}

# --- 0) Prerequisites
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    Fail 'cargo not found. Please install Rust (rustup).'
}

# --- 0.5) What to do (ask if not given)
if (-not $Command) {
    $Task = if ($Mode) { $Mode } else { Select-Task }
    if ($Task -eq 'say') { $Command = 'say' } else { $Command = 'gui'; $Mode = $Task }
}
if ($Command -eq 'say' -and ($Mode -or $AppArgs)) {
    Fail '-Mode and extra arguments are for the GUI. "say" only builds sttts-say.'
}
$Config = if ($DebugBuild) { 'debug' } else { 'release' }

# --- 1) CLI: build only
if ($Command -eq 'say') {
    Build 'sttts-say'
    $Exe = Join-Path $Root "target\$Config\sttts-say.exe"
    # A background sttts-say process of the previous build is replaced by itself on the next call
    Step "Built $Exe"
    exit 0
}

# --- 2) GUI: build every time (cargo's incremental build finishes in seconds when nothing changed), then launch
if (-not $Mode) { $Mode = 'real' }
Install-AsioSdk
Build 'sttts-gui'
$Exe = Join-Path $Root "target\$Config\sttts-gui.exe"
Step "Launching sttts-gui (mode=$Mode, build=$Config)"
& $Exe "--$Mode" @AppArgs
exit $LASTEXITCODE
