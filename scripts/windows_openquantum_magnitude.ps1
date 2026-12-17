<#
.SYNOPSIS
  OpenQuantum Windows 10/11 (x64 CUDA) launcher for Magnitude + Lean-verified Hadamard kernels.

.DESCRIPTION
  Modes:
    -Mode quick      : Install official Win64 Magnitude ICN + download Qwen4-35B UD-IQ4_XS (32 GB) + run 8GB/12GB live benchmark.
    -Mode cuda-bench : Compile cuda_kernels\fwht_kv_hadamard.cu with nvcc and benchmark FP16 vs K8/V4 vs Rotated K4/V4 + MoE Had3 on your Windows NVIDIA GPU.
    -Mode build      : Clone magnitudedev/magnitude, apply patches\magnitude_laptop8_optimizer.patch (+21.2% staging), run Rust unit tests, and build magnitude-inference.exe.
    -Mode all        : Run cuda-bench + build + live Qwen4 benchmark.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\scripts\windows_openquantum_magnitude.ps1 -Mode quick
  powershell -ExecutionPolicy Bypass -File .\scripts\windows_openquantum_magnitude.ps1 -Mode cuda-bench
#>

param(
    [ValidateSet("quick", "cuda-bench", "build", "all")]
    [string]$Mode = "quick",
    [string]$WorkDir = "$PSScriptRoot\..\work_win64",
    [string]$PatchedZip = "",
    [string]$MagnitudeReleaseUrl = "https://github.com/magnitudedev/magnitude/releases/download/%40magnitudedev%2Fcli%400.3.34/magnitude-icn-base-windows-x64-msvc.tar.gz",
    [switch]$EnableHadamardK4V4,
    [switch]$EnableCliffordK2V4,
    [switch]$SkipDownload
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$WorkAbs = [System.IO.Path]::GetFullPath($WorkDir)

$IcnDir = Join-Path $WorkAbs "magnitude-icn"
$PatchedIcnDir = Join-Path $WorkAbs "magnitude-openquantum-win64-icn"
$ModelDir = Join-Path $WorkAbs "models\qwen4-heretic-v3-iq4xs"
$StoreDir = Join-Path $WorkAbs "mag_store"
$CacheDir = Join-Path $WorkAbs "mag_cache"
$LogDir = Join-Path $WorkAbs "mag_logs"
$BuildDir = Join-Path $WorkAbs "build"
$BenchDir = Join-Path $RepoRoot "benchmarks"

New-Item -ItemType Directory -Force -Path $WorkAbs, $IcnDir, $ModelDir, $StoreDir, $CacheDir, $LogDir, $BuildDir, $BenchDir | Out-Null

function Get-PythonExe {
    $py = Get-Command python -ErrorAction SilentlyContinue
    if ($py) { return $py.Source }
    $py3 = Get-Command python3 -ErrorAction SilentlyContinue
    if ($py3) { return $py3.Source }
    throw "Python 3.10+ is required on PATH."
}

function Import-MsvcEnvIfNeeded {
    if (Get-Command cl.exe -ErrorAction SilentlyContinue) { return }
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($vsPath) {
            $vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
            if (Test-Path $vcvars) {
                Write-Host "[OpenQuantum] Loading MSVC x64 environment from $vcvars..."
                $envDump = cmd /c "`"$vcvars`" >nul 2>&1 && set"
                foreach ($line in $envDump) {
                    if ($line -match "^([^=]+)=(.*)$") {
                        [System.Environment]::SetEnvironmentVariable($matches[1], $matches[2], "Process")
                    }
                }
            }
        }
    }
}

function Sync-InstallationJson([string]$TargetIcnDir) {
    $exe = Join-Path $TargetIcnDir "bin\magnitude-inference.exe"
    if (-not (Test-Path $exe)) {
        throw "Missing magnitude-inference.exe in $TargetIcnDir\bin"
    }
    $verJson = & $exe version --json | ConvertFrom-Json
    $instObj = @{
        schemaVersion = 1
        nativeBuild   = $verJson.native_build
    }
    $instPath = Join-Path $TargetIcnDir "installation.json"
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($instPath, ($instObj | ConvertTo-Json) + "`n", $utf8NoBom)
    Write-Host "[OpenQuantum] Synced $instPath -> nativeBuild=$($verJson.native_build)"
}

function Ensure-WindowsNvrtc([string]$TargetIcnDir, [string]$PythonExe) {
    $rtDir = Join-Path $TargetIcnDir "runtime"
    New-Item -ItemType Directory -Force -Path $rtDir | Out-Null
    $existing = Get-ChildItem -Path $rtDir -Filter "nvrtc64_12*.dll" -ErrorAction SilentlyContinue
    if ($existing) { return }

    & $PythonExe -m pip install -q nvidia-cuda-nvrtc-cu12
    $nvrtcDir = & $PythonExe -c "import nvidia.cuda_nvrtc, pathlib; print(pathlib.Path(list(nvidia.cuda_nvrtc.__path__)[0]) / 'bin')"
    if (Test-Path $nvrtcDir) {
        Copy-Item -Path (Join-Path $nvrtcDir "nvrtc*.dll") -Destination $rtDir -Force -ErrorAction SilentlyContinue
    }
}

function Ensure-ModelDownloaded([string]$PythonExe) {
    if ($SkipDownload) { return }
    & $PythonExe -m pip install -q huggingface_hub
    if ($LASTEXITCODE -ne 0) { throw "Failed to install huggingface_hub." }
    $shards = @(Get-ChildItem -Path $ModelDir -Filter "Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-IQ4_XS-*.gguf" -ErrorAction SilentlyContinue)
    if ($shards.Count -ge 2) {
        Write-Host "[OpenQuantum] UD-IQ4_XS shards already present in $ModelDir"
        return
    }
    Write-Host "[OpenQuantum] Downloading Qwen4-35B UD-IQ4_XS (~32 GB, v3 shards only)..."
    $pyCode = @"
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF",
    local_dir=r"$ModelDir",
    allow_patterns=["Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-IQ4_XS-*.gguf"],
)
"@
    $dlScript = Join-Path $WorkAbs "_download_model.py"
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($dlScript, $pyCode, $utf8NoBom)
    try {
        & $PythonExe -u $dlScript
        if ($LASTEXITCODE -ne 0) { throw "HuggingFace model download failed with exit code $LASTEXITCODE." }
    } finally {
        Remove-Item $dlScript -Force -ErrorAction SilentlyContinue
    }
}

$PyExe = Get-PythonExe
Write-Host "[OpenQuantum] Repo=$RepoRoot | Work=$WorkAbs | Mode=$Mode"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

if ($Mode -eq "cuda-bench" -or $Mode -eq "all") {
    Import-MsvcEnvIfNeeded
    if (-not (Get-Command nvcc -ErrorAction SilentlyContinue)) {
        throw "nvcc (NVIDIA CUDA Toolkit for Windows) is required for -Mode cuda-bench."
    }
    $cuSrc = Join-Path $RepoRoot "cuda_kernels\fwht_kv_hadamard.cu"
    $cuExe = Join-Path $BuildDir "fwht_kv_bench.exe"
    $cuJson = Join-Path $BenchDir "windows_cuda_fwht_kv_bench.json"
    Write-Host "[OpenQuantum] Compiling $cuSrc -> $cuExe ..."
    & nvcc -O3 -std=c++17 -I (Join-Path $RepoRoot "cuda_kernels") $cuSrc -o $cuExe
    if ($LASTEXITCODE -ne 0) { throw "nvcc build failed." }
    Write-Host "[OpenQuantum] Running CUDA FWHT K4V4 + K8V4 + FP16 benchmark (4k..128k)..."
    & $cuExe --json-out $cuJson
    if ($LASTEXITCODE -ne 0) { throw "fwht_kv_bench.exe failed." }
    Write-Host "[OpenQuantum] Saved CUDA kernel benchmark -> $cuJson"
}

$ActiveIcn = $IcnDir
if ($PatchedZip -and (Test-Path $PatchedZip)) {
    Write-Host "[OpenQuantum] Extracting prebuilt patched bundle $PatchedZip -> $PatchedIcnDir..."
    Expand-Archive -Path $PatchedZip -DestinationPath $WorkAbs -Force
    Ensure-WindowsNvrtc -TargetIcnDir $PatchedIcnDir -PythonExe $PyExe
    Sync-InstallationJson -TargetIcnDir $PatchedIcnDir
    $ActiveIcn = $PatchedIcnDir
    Ensure-ModelDownloaded -PythonExe $PyExe
} elseif ((Test-Path (Join-Path $PatchedIcnDir "bin\magnitude-inference.exe")) -and $Mode -eq "quick") {
    Write-Host "[OpenQuantum] Using existing patched Win64 ICN in $PatchedIcnDir"
    Ensure-WindowsNvrtc -TargetIcnDir $PatchedIcnDir -PythonExe $PyExe
    Sync-InstallationJson -TargetIcnDir $PatchedIcnDir
    $ActiveIcn = $PatchedIcnDir
    Ensure-ModelDownloaded -PythonExe $PyExe
} elseif ($Mode -eq "quick" -or $Mode -eq "all") {
    $binPath = Join-Path $IcnDir "bin\magnitude-inference.exe"
    if (-not (Test-Path $binPath)) {
        $tgz = Join-Path $WorkAbs "magnitude-icn-win64.tar.gz"
        Write-Host "[OpenQuantum] Downloading official Win64 Magnitude ICN..."
        Invoke-WebRequest -Uri $MagnitudeReleaseUrl -OutFile $tgz
        tar -xzf $tgz -C $IcnDir
        Remove-Item $tgz -Force
    }
    Ensure-WindowsNvrtc -TargetIcnDir $IcnDir -PythonExe $PyExe
    Sync-InstallationJson -TargetIcnDir $IcnDir
    Ensure-ModelDownloaded -PythonExe $PyExe
}

if ($Mode -eq "build" -or $Mode -eq "all") {
    Import-MsvcEnvIfNeeded
    foreach ($tool in @("cargo", "cmake", "git")) {
        if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
            throw "Missing required build tool '$tool' for -Mode build."
        }
    }
    $MagSrc = Join-Path $WorkAbs "magnitude-src"
    if (-not (Test-Path (Join-Path $MagSrc ".git"))) {
        git clone --depth 1 https://github.com/magnitudedev/magnitude.git $MagSrc
    }
    Push-Location $MagSrc
    try {
        git checkout -- .
        $PatchFile = Join-Path $RepoRoot "patches\magnitude_laptop8_optimizer.patch"
        git apply --check $PatchFile
        git apply $PatchFile
        if ($EnableCliffordK2V4) {
            Write-Host "[OpenQuantum] Also applying Double-Hadamard Clifford K2/V4 G64 CUDA patch..."
            $K2V4Patch = Join-Path $RepoRoot "patches\magnitude_hadamard_clifford_k2v4.patch"
            git apply --check $K2V4Patch
            git apply $K2V4Patch
        } elseif ($EnableHadamardK4V4) {
            Write-Host "[OpenQuantum] Also applying Hadamard Rotated K4/V4 CUDA patch..."
            $K4V4Patch = Join-Path $RepoRoot "patches\magnitude_hadamard_rotated_k4v4.patch"
            git apply --check $K4V4Patch
            git apply $K4V4Patch
        }
        Write-Host "[OpenQuantum] Running Magnitude Rust link unit tests..."
        cargo test --release --manifest-path inference\Cargo.toml -p magnitude-executor --lib experts::watcher::link
        if ($LASTEXITCODE -ne 0) { throw "Rust unit tests failed." }
        Write-Host "[OpenQuantum] Building patched magnitude-inference.exe (release)..."
        cargo build --release --manifest-path inference\Cargo.toml -p magnitude-service-server --bin magnitude-inference
        if ($LASTEXITCODE -ne 0) { throw "cargo build failed." }

        New-Item -ItemType Directory -Force -Path (Join-Path $PatchedIcnDir "bin"), (Join-Path $PatchedIcnDir "catalog"), (Join-Path $PatchedIcnDir "runtime") | Out-Null
        Copy-Item (Join-Path $MagSrc "inference\target\release\magnitude-inference.exe") (Join-Path $PatchedIcnDir "bin\magnitude-inference.exe") -Force
        if (Test-Path (Join-Path $IcnDir "catalog")) {
            Copy-Item (Join-Path $IcnDir "catalog\*") (Join-Path $PatchedIcnDir "catalog\") -Force -ErrorAction SilentlyContinue
        }
        Ensure-WindowsNvrtc -TargetIcnDir $PatchedIcnDir -PythonExe $PyExe
        Sync-InstallationJson -TargetIcnDir $PatchedIcnDir
        $ActiveIcn = $PatchedIcnDir
    } finally {
        Pop-Location
    }
    Ensure-ModelDownloaded -PythonExe $PyExe
}

if ($Mode -eq "quick" -or $Mode -eq "build" -or $Mode -eq "all") {
    $BinExe = Join-Path $ActiveIcn "bin\magnitude-inference.exe"
    $InstJson = Join-Path $ActiveIcn "installation.json"
    $BenchScript = Join-Path $RepoRoot "scripts\run_phase_e_real8gb_bench.py"
    $SpeedJson = Join-Path $BenchDir "windows_rtx_8gb_real_magnitude.json"
    $NeedleJson = Join-Path $BenchDir "windows_rtx_8gb_needle_kv.json"

    Write-Host "[OpenQuantum] Running live Windows Qwen4-35B 8GB + Needle benchmark..."
    & $PyExe -u $BenchScript `
        --model-dir $ModelDir `
        --binary $BinExe `
        --installation $InstJson `
        --store $StoreDir `
        --cache $CacheDir `
        --log-dir $LogDir `
        --out-speed $SpeedJson `
        --out-needle $NeedleJson
    if ($LASTEXITCODE -ne 0) { throw "Windows live benchmark failed." }
    Write-Host "[OpenQuantum] Done! Results saved to $SpeedJson and $NeedleJson"
}
