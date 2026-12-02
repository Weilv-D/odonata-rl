# End-to-end reproducibility pipeline for ODONATA-M200
# Usage:
#   .\experiments\reproduce_all.ps1                 # Reproduce Step 1-2 physics/SysID, tests, figures & PDF using archived RL results
#   .\experiments\reproduce_all.ps1 -RunFullRL      # Also re-run Steps 3-5 (7-variant 300-update ablation, 11-cond OOD, IMU spectrum, flagship diagnostics)

param(
    [switch]$RunFullRL,
    [switch]$SkipPdf
)

$ErrorActionPreference = "Stop"
$PY = ".\.venv\Scripts\python.exe"

function Invoke-Step {
    param(
        [Parameter(Mandatory = $true)][string]$Label,
        [Parameter(Mandatory = $true)][scriptblock]$Action
    )
    $global:LASTEXITCODE = 0
    & $Action
    if ($LASTEXITCODE -ne 0) {
        throw "$Label failed with exit code $LASTEXITCODE"
    }
}

Write-Host "=== [1/9] Step 1: 3D Tandem UVLM Phase Calibration & 12-Point Benchtop SysID ===" -ForegroundColor Cyan
Invoke-Step "UVLM & Benchtop SysID" { & $PY experiments/run_uvlm_and_sysid.py }

Write-Host "`n=== [2/9] Step 1/2: Identifying 8-Airspeed Trim Schedule & WLS Control Effectiveness ===" -ForegroundColor Cyan
Invoke-Step "Base Identification" { & $PY experiments/run_base_identification.py }

Write-Host "`n=== [3/9] Verifying Native Rust Kernel (cargo check & clippy -D warnings) ===" -ForegroundColor Cyan
Push-Location backend/rust_core
try {
    Invoke-Step "Rust cargo check --release" { cargo check --release }
    Invoke-Step "Rust cargo clippy --release" { cargo clippy --release -- -D warnings }
} finally {
    Pop-Location
}

Write-Host "`n=== [4/9] Verifying CUDA & Running Full Backend Pytest Verification Suite ===" -ForegroundColor Cyan
Invoke-Step "PyTorch/CUDA probe" { & $PY -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')" }
Invoke-Step "Backend pytest suite" { & $PY -m pytest backend/tests tests -v }

Write-Host "`n=== [5/9] Running Frontend Typecheck, Vitest Unit Suite & Production Bundle Build ===" -ForegroundColor Cyan
Push-Location frontend
try {
    Invoke-Step "Frontend typecheck" { npm run typecheck }
    Invoke-Step "Frontend Vitest suite" { npm test }
    Invoke-Step "Frontend production build" { npm run build }
} finally {
    Pop-Location
}

Write-Host "`n=== [6/9] Step 2: Standalone Classical Base Acceptance (alpha_RL = 0, 200 eps/task, seed 999) ===" -ForegroundColor Cyan
Invoke-Step "Classical Base Acceptance" { & $PY experiments/run_base_acceptance.py }

if ($RunFullRL) {
    Write-Host "`n=== [7/9] Steps 3-5: Full Controlled 300-Update Ablation, 11-Condition OOD, IMU Spectrum & Flagship Diagnostics ===" -ForegroundColor Cyan
    Invoke-Step "RL Ablation Suite" { & $PY experiments/run_ablation_suite.py --seed 42 --updates 300 --eval-episodes 200 --eval-seed 999 }
    Invoke-Step "OOD Stress Suite" { & $PY experiments/run_ood_stress.py --episodes 200 --seed 999 }
    Invoke-Step "IMU Spectral Analysis" { & $PY experiments/run_imu_spectral_analysis.py }
    Invoke-Step "Flagship Pipeline" { & $PY experiments/run_flagship_pipeline.py --eval-episodes 200 --eval-seed 999 }
} else {
    Write-Host "`n=== [7/9] Skipping GPU RL Retraining (pass -RunFullRL to retrain Steps 3-5 from scratch; using archived verified JSONs & checkpoints) ===" -ForegroundColor Yellow
}

Write-Host "`n=== [8/9] Step 6: Generating Publication Vector Figures (Fig. 2-8 PDF + 300-DPI PNG) ===" -ForegroundColor Cyan
Invoke-Step "Figure Generation" { & $PY experiments/generate_figures.py }

if (-not $SkipPdf) {
    Write-Host "`n=== [9/9] Step 6: Compiling IEEE Journal Manuscript PDF (2-pass pdflatex) ===" -ForegroundColor Cyan
    Push-Location paper
    try {
        Invoke-Step "pdflatex pass 1" { pdflatex -interaction=nonstopmode odonata_m200_paper.tex | Out-Null }
        Invoke-Step "pdflatex pass 2" { pdflatex -interaction=nonstopmode odonata_m200_paper.tex | Out-Null }
        Remove-Item -Force odonata_m200_paper.aux, odonata_m200_paper.log, odonata_m200_paper.out -ErrorAction SilentlyContinue
    } finally {
        Pop-Location
    }
} else {
    Write-Host "`n=== [9/9] Skipping pdflatex PDF build (-SkipPdf) ===" -ForegroundColor Yellow
}

Write-Host "`nAll ODONATA-M200 reproducibility stages completed successfully!" -ForegroundColor Green
