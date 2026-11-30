# One-click reproducibility pipeline for ODONATA-M200 (UVLM + SysID + RTX 4070 Residual RL + IEEE Figures)
$ErrorActionPreference = "Stop"
$PY = ".\.venv\Scripts\python.exe"

Write-Host "=== [1/4] Verifying CUDA & Running Unit/Integration Tests ===" -ForegroundColor Cyan
& $PY -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
& $PY -m pytest backend/tests -v

Write-Host "`n=== [2/4] Running 3D Tandem UVLM Phase Calibration & Benchtop SysID ===" -ForegroundColor Cyan
& $PY experiments/run_uvlm_and_sysid.py

Write-Host "`n=== [3/5] Running Temporal Encoder & Window Ablation (TCN-H8 / TCN-H20 / GRU-H20) ===" -ForegroundColor Cyan
& $PY experiments/run_rma_window_ablation.py

Write-Host "`n=== [4/5] Running Asymmetric GRU-H20 Dynamic-Gated Residual PPO ===" -ForegroundColor Cyan
& $PY experiments/run_rl_experiments.py --single-seed --encoder gru --history-len 20 --num-envs 4096 --rollout-steps 64 --updates 90

Write-Host "`n=== [5/5] Generating 300-DPI IEEE Publication Figures (PNG + PDF) ===" -ForegroundColor Cyan
& $PY experiments/generate_figures.py

Write-Host "`nAll ODONATA-M200 experiments and figures reproduced successfully!" -ForegroundColor Green
