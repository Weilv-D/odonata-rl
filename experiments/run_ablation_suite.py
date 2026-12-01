"""Controlled 7-Variant Single-Variable Scientific Comparison Suite (seed 42, 300 updates).

Resumable queue: skips any variant whose evaluation JSON already exists, and skips training if
its checkpoint + run_meta.json already exist. Writes every checkpoint and evaluation JSON
incrementally upon completion.

7 controlled variants (pure 8-DoF residual architecture, parameter-matched ~36.0-36.8K Actor params):
  M0: Proposed (Asymmetric GRU-H20 Residual, est_coef=0.35)
  M1: Pure-RL (GRU-H20, direct full-range 8-DoF mapping, no classical base)
  M2: No-Estimator (est_coef=0.0, with frozen-feature Linear Probe on z_hist)
  M3: Sym-Critic (symmetric Critic without 31-dim privileged vector)
  M4: MLP-H1 (single-frame H=1, parameter-matched 36,020 params)
  M5: TCN-H20 (dilated 1D-TCN, 0.40 s window, 36,808 params)
  M6: TCN-H8 (short-window 1D-TCN, 0.16 s window, 36,004 params)
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
RUNS_DIR = ROOT / "experiments" / "checkpoints" / "runs"
ABL_DIR = ROOT / "experiments" / "results" / "ablation"
UPDATES = 300
SEED = 42

VARIANTS: List[Dict[str, object]] = [
    dict(
        name="M0_proposed_gru_h20", run_dir=RUNS_DIR / "M0_proposed_gru_h20_s42",
        encoder="gru", history_len=20, base_mode="residual",
        est_coef=0.35, critic_mode="asymmetric", linear_probe=True, switch_back=True,
    ),
    dict(
        name="M1_pure_rl_gru_h20", run_dir=RUNS_DIR / "M1_pure_rl_gru_h20_s42",
        encoder="gru", history_len=20, base_mode="pure_rl",
        est_coef=0.35, critic_mode="asymmetric", linear_probe=False, switch_back=False,
    ),
    dict(
        name="M2_no_estimator", run_dir=RUNS_DIR / "M2_no_estimator_s42",
        encoder="gru", history_len=20, base_mode="residual",
        est_coef=0.0, critic_mode="asymmetric", linear_probe=True, switch_back=True,
    ),
    dict(
        name="M3_sym_critic", run_dir=RUNS_DIR / "M3_sym_critic_s42",
        encoder="gru", history_len=20, base_mode="residual",
        est_coef=0.35, critic_mode="symmetric", linear_probe=False, switch_back=True,
    ),
    dict(
        name="M4_mlp_h1", run_dir=RUNS_DIR / "M4_mlp_h1_s42",
        encoder="mlp", history_len=1, base_mode="residual",
        est_coef=0.35, critic_mode="asymmetric", linear_probe=False, switch_back=True,
    ),
    dict(
        name="M5_tcn_h20", run_dir=RUNS_DIR / "M5_tcn_h20_s42",
        encoder="tcn", history_len=20, base_mode="residual",
        est_coef=0.35, critic_mode="asymmetric", linear_probe=False, switch_back=True,
    ),
    dict(
        name="M6_tcn_h8", run_dir=RUNS_DIR / "M6_tcn_h8_s42",
        encoder="tcn", history_len=8, base_mode="residual",
        est_coef=0.35, critic_mode="asymmetric", linear_probe=False, switch_back=True,
    ),
]


def run_cmd(cmd: List[str]) -> None:
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=str(ROOT))


def main() -> None:
    ABL_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    for v in VARIANTS:
        name = str(v["name"])
        run_dir = Path(v["run_dir"])  # type: ignore[arg-type]
        out_json = ABL_DIR / f"{name}.json"
        if out_json.exists():
            print(f"[SKIP] {name} already evaluated -> {out_json}", flush=True)
            continue

        if not (run_dir / "best_policy.pt").exists() or not (run_dir / "run_meta.json").exists():
            train_cmd = [
                PY, "experiments/train_policy.py",
                "--name", name,
                "--save-dir", str(run_dir),
                "--seed", str(SEED),
                "--num-envs", "4096",
                "--rollout-steps", "64",
                "--updates", str(UPDATES),
                "--encoder", str(v["encoder"]),
                "--history-len", str(v["history_len"]),
                "--base-mode", str(v["base_mode"]),
                "--est-coef", str(v["est_coef"]),
                "--critic-mode", str(v["critic_mode"]),
                "--eval-interval", "15",
                "--device", "cuda",
            ]
            run_cmd(train_cmd)

        eval_cmd = [
            PY, "experiments/eval_ablation_model.py",
            "--name", name,
            "--run-dir", str(run_dir),
            "--out-json", str(out_json),
            "--episodes", "200",
            "--seed", "999",
            "--device", "cuda",
        ]
        if v["linear_probe"]:
            eval_cmd.append("--linear-probe")
        if v["switch_back"]:
            eval_cmd.append("--switch-back")
        run_cmd(eval_cmd)

    # Aggregate full 7-variant matrix into a single summary JSON
    matrix = {}
    for v in VARIANTS:
        name = str(v["name"])
        matrix[name] = json.loads((ABL_DIR / f"{name}.json").read_text(encoding="utf-8"))
    summary_path = ROOT / "experiments" / "results" / "ablation_matrix_s42.json"
    summary_path.write_text(
        json.dumps({"seed_train": SEED, "updates": UPDATES, "seed_eval": 999, "episodes_per_task": 200, "variants": matrix}, indent=2),
        encoding="utf-8",
    )
    print(f"=== Controlled 7-Variant Comparison Complete in {(time.perf_counter()-t_all)/60.0:.1f} min -> {summary_path} ===", flush=True)


if __name__ == "__main__":
    main()
