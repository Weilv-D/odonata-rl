# One-click launcher for ODONATA-M200 Digital Twin & 8-CH RC Lab
param(
    [int]$Port = 8090,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$PY = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $PY)) {
    Write-Error "Virtual environment .venv not found. Create it and install requirements.txt first."
}

if (-not (Test-Path ".\frontend\dist\index.html")) {
    Write-Host "Building frontend/dist..." -ForegroundColor Yellow
    Push-Location frontend
    npm run build
    Pop-Location
}

$url = "http://127.0.0.1:$Port"
Write-Host "Starting ODONATA-M200 Digital Twin & 8-CH RC Console at $url" -ForegroundColor Green
Write-Host "Press Ctrl+C to stop." -ForegroundColor DarkGray

if (-not $NoBrowser) {
    Start-Job -ScriptBlock { param($u) Start-Sleep -Milliseconds 1400; Start-Process $u } -ArgumentList $url | Out-Null
}

& $PY -m uvicorn backend.api.server:app --host 127.0.0.1 --port $Port
