"""Acceptance run of the model-based classical base controller alone (alpha_RL = 0).

Settings, evaluation seed 999, 200 episodes per task:
  1. nominal no-wind (nominal plant, all wind removed), onboard sensor noise on
  2. nominal no-wind, sensor noise off (reference)
  3. benchmark (full domain randomization, task wind, sensor noise)
  4. GPU throughput: simulator alone and the full PPO training loop at 4096 environments

Gates:
  nominal Hover+Gust    mean 3D position error <= 0.12 m
  nominal Envelope+dPhi mean 3D position error <= 0.25 m
  nominal AgileTraj     mean 3D position error <= 0.80 m
  benchmark survival >= 98 % on Hover+Gust, Envelope+dPhi, AgileTraj (Stall+Fault: report only)

Writes experiments/results/base_acceptance.json.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.control.classical_controller import CONTROLLER_TAG, SENSING_TAG
from experiments.flight_eval import evaluate_tasks, load_calibrated_config, measure_throughput, measure_training_throughput

OUT_DIR = ROOT / "experiments" / "results"
EPISODES = 200
SEED = 999
GATES = {
    "nominal Hover+Gust pos_err_m <= 0.12": ("nominal_no_wind", "Hover+Gust", "pos_err_m", 0.12, "max"),
    "nominal Envelope+dPhi pos_err_m <= 0.25": ("nominal_no_wind", "Envelope+dPhi", "pos_err_m", 0.25, "max"),
    "nominal AgileTraj pos_err_m <= 0.80": ("nominal_no_wind", "AgileTraj", "pos_err_m", 0.80, "max"),
    "benchmark Hover+Gust survival_% >= 98": ("benchmark", "Hover+Gust", "survival_rate", 98.0, "min"),
    "benchmark Envelope+dPhi survival_% >= 98": ("benchmark", "Envelope+dPhi", "survival_rate", 98.0, "min"),
    "benchmark AgileTraj survival_% >= 98": ("benchmark", "AgileTraj", "survival_rate", 98.0, "min"),
}
SETTINGS = (
    ("nominal_no_wind", True, True),
    ("nominal_no_wind_sensor_noise_off", True, False),
    ("benchmark", False, True),
)


def print_table(name: str, summary: dict) -> None:
    print(f"\n=== {name} ===")
    print("   task              surv% [95% CI]      posErr mean  std   p95   max   final  altErr  ret     power  stall%")
    for tname, r in summary.items():
        ci = r["survival_ci95_pct"]
        print(
            f"   {tname:16s}  {r['survival_rate']:6.2f} [{ci[0]:5.1f}, {ci[1]:5.1f}]   "
            f"{r['pos_err_m']:6.3f}  {r['pos_err_std_m']:5.3f}  {r['pos_err_p95_m']:5.2f}  {r['pos_err_max_m']:5.2f}  "
            f"{r['final_pos_err_m']:5.3f}  {r['alt_err_abs_m']:5.3f}  {r['return_mean']:6.2f}  {r['power_W']:5.2f}  {r['stall_pct']:5.2f}"
        )


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = load_calibrated_config()
    print(f"=== ODONATA-M200 classical base acceptance ({device.upper()}) ===")
    print(f"controller: {CONTROLLER_TAG} / {SENSING_TAG} | seed {SEED} | {EPISODES} episodes per task | alpha_RL = 0")

    results: dict = {}
    for name, nominal, noise in SETTINGS:
        t0 = time.perf_counter()
        summary, _ = evaluate_tasks(cfg, None, 0.0, EPISODES, SEED, device, nominal=nominal, sensor_noise=noise)
        results[name] = summary
        print_table(name, summary)
        print(f"   ({time.perf_counter() - t0:.1f} s)")

    print("\n=== GPU throughput ===")
    tp_sim = measure_throughput(cfg, 4096, 100, device)
    print(f"   simulator, 4096 envs: {tp_sim['rl_steps_per_s']:.0f} RL steps/s = {tp_sim['physics_steps_per_s']:.0f} physics steps/s")
    tp_train = measure_training_throughput(cfg, 4096, 64, 6, device)
    print(f"   training loop, 4096 envs x 64 steps: {tp_train['rl_steps_per_s']:.0f} RL steps/s")

    gates = {}
    for label, (setting, tname, key, limit, sense) in GATES.items():
        value = results[setting][tname][key]
        ok = value <= limit if sense == "max" else value >= limit
        gates[label] = {"value": value, "limit": limit, "pass": bool(ok)}
        print(f"   [{'PASS' if ok else 'FAIL'}] {label}: {value}")

    out = {
        "controller": CONTROLLER_TAG,
        "sensing": SENSING_TAG,
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
        "seed_eval": SEED,
        "episodes_per_task": EPISODES,
        "alpha_rl": 0.0,
        "settings": {"nominal_no_wind": "nominal plant, no wind, sensor noise on",
                     "nominal_no_wind_sensor_noise_off": "nominal plant, no wind, no sensor noise",
                     "benchmark": "full domain randomization + task wind + sensor noise"},
        "results": results,
        "throughput": {"simulator": tp_sim, "training_loop": tp_train},
        "gates": gates,
        "all_gates_pass": bool(all(g["pass"] for g in gates.values())),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "base_acceptance.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_DIR / 'base_acceptance.json'}")
    print(f"ALL GATES {'PASS' if out['all_gates_pass'] else 'FAIL'}")
    if not out["all_gates_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
