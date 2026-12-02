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
    $newerSrc = Get-ChildItem -Path ".\frontend\src" -Recurse -File | Where-Object { $_.LastWriteTimeUtc -gt $distTime } | Select-Object -First 1
    if ($null -ne $newerSrc) {
        $needsBuild = $true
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

if (-not $NoBrowser) {
    Start-Job -ScriptBlock {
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
    } -ArgumentList $url | Out-Null
}

& $PY -m uvicorn backend.api.server:app --host 127.0.0.1 --port $Port
