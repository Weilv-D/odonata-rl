# One-click launcher for ODONATA-M200 Digital Twin & 8-CH RC Lab
param(
    [int]$Port = 8090,
    [switch]$NoBrowser,
    [switch]$ForceBuild
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$PY = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $PY)) {
    Write-Error "Virtual environment .venv not found. Create it and install requirements.txt first."
}

$distIndex = ".\frontend\dist\index.html"
$needsBuild = $ForceBuild -or (-not (Test-Path $distIndex))
if (-not $needsBuild) {
    $distTime = (Get-Item $distIndex).LastWriteTimeUtc
    $watchFiles = @()
    if (Test-Path ".\frontend\src") {
        $watchFiles += Get-ChildItem -Path ".\frontend\src" -Recurse -File
    }
    foreach ($cfgFile in @(".\frontend\index.html", ".\frontend\package.json", ".\frontend\vite.config.ts", ".\frontend\tsconfig.json")) {
        if (Test-Path $cfgFile) {
            $watchFiles += Get-Item $cfgFile
        }
    }
    $newerSrc = $watchFiles | Where-Object { $_.LastWriteTimeUtc -gt $distTime } | Select-Object -First 1
    if ($null -ne $newerSrc) {
        $needsBuild = $true
    }
}

# Check whether native Rust extension binary (odonata_fast) is missing or older than backend/rust_core sources
$rustCoreDir = ".\backend\rust_core"
if (Test-Path "$rustCoreDir\Cargo.toml") {
    $rustSources = @()
    if (Test-Path "$rustCoreDir\src") {
        $rustSources += Get-ChildItem -Path "$rustCoreDir\src" -Recurse -File
    }
    foreach ($manifest in @("$rustCoreDir\Cargo.toml", "$rustCoreDir\Cargo.lock")) {
        if (Test-Path $manifest) {
            $rustSources += Get-Item $manifest
        }
    }
    $latestRust = ($rustSources | Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1).LastWriteTimeUtc
    $extPath = ""
    try {
        $probe = & $PY -c "import odonata_fast as m; sub = getattr(m, 'odonata_fast', m); print(getattr(sub, '__file__', '') or '')" 2>$null
        if ($LASTEXITCODE -eq 0 -and $probe) {
            $extPath = ($probe | Select-Object -First 1).Trim()
        }
    } catch {
        $extPath = ""
    }
    $rustNeedsBuild = $ForceBuild -or (-not $extPath) -or (-not (Test-Path $extPath)) -or ((Get-Item $extPath).LastWriteTimeUtc -lt $latestRust)
    if ($rustNeedsBuild) {
        $maturinExe = ".\.venv\Scripts\maturin.exe"
        if (Test-Path $maturinExe) {
            Write-Host "Rebuilding native Rust kernel (odonata_fast)..." -ForegroundColor Yellow
            Push-Location $rustCoreDir
            try {
                & (Resolve-Path "..\..\.venv\Scripts\maturin.exe") develop --release
                if ($LASTEXITCODE -ne 0) {
                    Write-Warning "Rust rebuild failed (exit $LASTEXITCODE); falling back to existing extension or PyTorch."
                }
            } finally {
                Pop-Location
            }
        } else {
            Write-Warning "Rust sources are newer than installed odonata_fast, but maturin is not installed in .venv."
        }
    }
}

if ($needsBuild) {
    Write-Host "Building frontend/dist..." -ForegroundColor Yellow
    Push-Location frontend
    try {
        npm run build
        if ($LASTEXITCODE -ne 0) {
            throw "Frontend build failed with exit code $LASTEXITCODE"
        }
    } finally {
        Pop-Location
    }
}

$url = "http://127.0.0.1:$Port"
Write-Host "Starting ODONATA-M200 Digital Twin & 8-CH RC Console at $url" -ForegroundColor Green
Write-Host "Press Ctrl+C to stop." -ForegroundColor DarkGray

$browserJob = $null
if (-not $NoBrowser) {
    $browserJob = Start-Job -ScriptBlock {
        param($u)
        $health = "$u/api/health"
        for ($i = 0; $i -lt 40; $i++) {
            Start-Sleep -Milliseconds 250
            try {
                $r = Invoke-WebRequest -Uri $health -UseBasicParsing -TimeoutSec 1
                if ($r.StatusCode -eq 200) {
                    Start-Process $u
                    return
                }
            } catch {
                # Server still starting
            }
        }
    } -ArgumentList $url
}

try {
    & $PY -m uvicorn backend.api.server:app --host 127.0.0.1 --port $Port
} finally {
    if ($null -ne $browserJob) {
        Stop-Job $browserJob -ErrorAction SilentlyContinue | Out-Null
        Remove-Job $browserJob -Force -ErrorAction SilentlyContinue | Out-Null
    }
}
