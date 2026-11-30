# One-click reproducibility pipeline for ODONATA-M200 (UVLM + SysID + base identification + RTX 4070 Residual RL + IEEE Figures)
$ErrorActionPreference = "Stop"
$PY = ".\.venv\Scripts\python.exe"

Write-Host "=== [1/6] Running 3D Tandem UVLM Phase Calibration & Benchtop SysID ===" -ForegroundColor Cyan
& $PY experiments/run_uvlm_and_sysid.py

# Writes experiments/results/trim_schedule.json and control_effectiveness.json; the classical base
# controller loads these tables, so this step must precede the tests and every training / evaluation.
Write-Host "`n=== [2/6] Identifying the Classical Base Model (trim schedule, control effectiveness) ===" -ForegroundColor Cyan
& $PY experiments/run_base_identification.py

Write-Host "`n=== [3/6] Verifying CUDA & Running Unit/Integration Tests ===" -ForegroundColor Cyan
& $PY -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
& $PY -m pytest backend/tests -v

Write-Host "`n=== [4/6] Accepting the Classical Base (alpha_RL = 0, 200 episodes per task, GPU throughput) ===" -ForegroundColor Cyan
& $PY experiments/run_base_acceptance.py

Write-Host "`n=== [5/6] Running Asymmetric GRU-H20 Dynamic-Gated Residual PPO ===" -ForegroundColor Cyan
& $PY experiments/run_rl_experiments.py --single-seed --encoder gru --history-len 20 --num-envs 4096 --rollout-steps 64 --updates 90

Write-Host "`n=== [6/6] Generating 300-DPI IEEE Publication Figures (PNG + PDF) ===" -ForegroundColor Cyan
& $PY experiments/generate_figures.py

Write-Host "`nAll ODONATA-M200 experiments and figures reproduced successfully!" -ForegroundColor Green
