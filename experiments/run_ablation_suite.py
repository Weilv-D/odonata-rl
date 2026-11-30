"""Stage B: Complete 8-Variant Single-Variable Scientific Ablation Matrix (seed 42, 300 updates).

Resumable queue: skips any variant whose evaluation JSON already exists, and skips training if
its checkpoint + run_meta.json already exist. Writes every checkpoint and evaluation JSON
incrementally upon completion.

Canonical M0 (locked in Stage A): GRU-H20, residual, No-Gate (8-DoF), est_coef=0.35, asymmetric Critic.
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
        name="M0_canonical_s42", run_dir=RUNS_DIR / "gru_h20_nogate_s42",
        encoder="gru", history_len=20, base_mode="residual", use_gate=False,
        est_coef=0.35, critic_mode="asymmetric", linear_probe=True,
    ),
    dict(
        name="M1_pure_rl_s42", run_dir=RUNS_DIR / "pure_rl_gru_h20_s42",
        encoder="gru", history_len=20, base_mode="pure_rl", use_gate=False,
        est_coef=0.35, critic_mode="asymmetric", linear_probe=False,
    ),
    dict(
        name="M2_with_gate_s42", run_dir=RUNS_DIR / "gru_h20_gated_s42",
        encoder="gru", history_len=20, base_mode="residual", use_gate=True,
        est_coef=0.35, critic_mode="asymmetric", linear_probe=True,
    ),
    dict(
        name="M3_no_estimator_s42", run_dir=RUNS_DIR / "gru_h20_noest_s42",
        encoder="gru", history_len=20, base_mode="residual", use_gate=False,
        est_coef=0.0, critic_mode="asymmetric", linear_probe=True,
    ),
    dict(
        name="M4_sym_critic_s42", run_dir=RUNS_DIR / "gru_h20_symcritic_s42",
        encoder="gru", history_len=20, base_mode="residual", use_gate=False,
        est_coef=0.35, critic_mode="symmetric", linear_probe=False,
    ),
    dict(
        name="M5_mlp_h1_s42", run_dir=RUNS_DIR / "mlp_h1_nogate_s42",
        encoder="mlp", history_len=1, base_mode="residual", use_gate=False,
        est_coef=0.35, critic_mode="asymmetric", linear_probe=False,
    ),
    dict(
        name="M6_tcn_h20_s42", run_dir=RUNS_DIR / "tcn_h20_nogate_s42",
        encoder="tcn", history_len=20, base_mode="residual", use_gate=False,
        est_coef=0.35, critic_mode="asymmetric", linear_probe=False,
    ),
    dict(
        name="M7_tcn_h8_s42", run_dir=RUNS_DIR / "tcn_h8_nogate_s42",
        encoder="tcn", history_len=8, base_mode="residual", use_gate=False,
        est_coef=0.35, critic_mode="asymmetric", linear_probe=False,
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
                "--use-gate" if v["use_gate"] else "--no-gate",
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
        run_cmd(eval_cmd)

    # Aggregate full 8-variant matrix into a single summary JSON
    matrix = {}
    for v in VARIANTS:
        name = str(v["name"])
        matrix[name] = json.loads((ABL_DIR / f"{name}.json").read_text(encoding="utf-8"))
    summary_path = ROOT / "experiments" / "results" / "ablation_matrix_s42.json"
    summary_path.write_text(
        json.dumps({"seed_train": SEED, "updates": UPDATES, "seed_eval": 999, "episodes_per_task": 200, "variants": matrix}, indent=2),
        encoding="utf-8",
    )
    print(f"=== Stage B Complete in {(time.perf_counter()-t_all)/60.0:.1f} min -> {summary_path} ===", flush=True)


if __name__ == "__main__":
    main()
