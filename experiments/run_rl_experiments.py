"""Experiment 2: Multi-Seed Curriculum Asymmetric Residual PPO Training & Ablation Suite.

Runs rigorous multi-seed experiments on RTX 4070 CUDA across 4 controller variants:
  1. Classical Baseline (alpha_RL = 0.0)
  2. Asymmetric Residual PPO (Full proposed method: privileged Critic + 6-frame Actor)
  3. Symmetric Residual PPO (Ablation: Actor-obs-only Critic)
  4. No-History Residual PPO (Ablation: 1-frame Actor without POMDP history)

Also runs:
  - Continuous safety-fade alpha_RL sweep (0.0 -> 0.25 -> 0.5 -> 0.75 -> 1.0)
  - Welch's t-test statistical significance across seeds
  - Saves best deployable checkpoint to experiments/checkpoints/best_asymmetric_residual.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Dict, List
import numpy as np
from scipy import stats
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.aero.config import OdonataConfig
from backend.rl.env import TASK_NAMES
from backend.rl.ppo import (
    PPOConfig,
    ResidualPPOTrainer,
    evaluate_policy_across_tasks,
    load_policy_checkpoint,
)


def load_calibrated_config() -> OdonataConfig:
    cfg = OdonataConfig()
    cal_path = ROOT / "experiments" / "results" / "calibrated_aero.json"
    if cal_path.exists():
        cal = json.loads(cal_path.read_text(encoding="utf-8"))
        for k, v in cal.items():
            if hasattr(cfg.aero, k):
                setattr(cfg.aero, k, float(v))
    return cfg


def aggregate_seed_evals(seed_evals: List[Dict[str, Dict[str, float]]]) -> Dict[str, Dict[str, float]]:
    agg: Dict[str, Dict[str, float]] = {}
    for tname in TASK_NAMES.values():
        keys = list(seed_evals[0][tname].keys())
        agg[tname] = {}
        for k in keys:
            vals = [e[tname][k] for e in seed_evals]
            agg[tname][f"{k}_mean"] = round(float(np.mean(vals)), 4)
            agg[tname][f"{k}_std"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)
    return agg


def main() -> None:
    parser = argparse.ArgumentParser(description="ODONATA-M200 Asymmetric TCN-RMA Residual RL Training & Evaluation")
    parser.add_argument("--single-seed", action="store_true", help="Train only the primary Asymmetric TCN-RMA policy (1 seed) for rapid iteration")
    parser.add_argument("--seed", type=int, default=42, help="Primary random seed for --single-seed mode")
    parser.add_argument("--encoder", choices=["gru", "tcn"], default="gru", help="Temporal history encoder architecture")
    parser.add_argument("--history-len", type=int, default=20, help="Observation history length H @ 50 Hz")
    parser.add_argument("--num-envs", type=int, default=2048, help="Parallel CUDA environments")
    parser.add_argument("--rollout-steps", type=int, default=64, help="Rollout horizon per update")
    parser.add_argument("--updates", type=int, default=100, help="Total PPO updates")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== ODONATA-M200 Asymmetric TCN-RMA Residual RL Experiments on {device.upper()} ===")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    cfg = load_calibrated_config()
    out_dir = ROOT / "experiments" / "results"
    ckpt_root = ROOT / "experiments" / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    seeds = [args.seed] if args.single_seed else [42, 1024, 2026]
    num_envs = args.num_envs if device == "cuda" else 128
    rollout_steps = args.rollout_steps if device == "cuda" else 48
    total_updates = args.updates if device == "cuda" else 40

    # 1) Evaluate Classical Safety Baseline across seeds
    print("\n--- [1] Evaluating Classical Geometric/PID Safety Baseline ---")
    classical_seed_evals = []
    for s in seeds:
        ev = evaluate_policy_across_tasks(cfg, policy=None, alpha_rl=0.0, num_episodes_per_task=48, device=device, seed=s + 77)
        classical_seed_evals.append(ev)
    classical_agg = aggregate_seed_evals(classical_seed_evals)
    print("Classical Baseline:", json.dumps(classical_agg, indent=2))

    if args.single_seed:
        variants = [("asymmetric_residual_ppo", False, False)]
    else:
        variants = [
            ("asymmetric_residual_ppo", False, False),
            ("symmetric_residual_ppo", True, False),
            ("no_history_residual_ppo", False, True),
        ]

    all_histories: Dict[str, List[List[Dict[str, float]]]] = {}
    all_seed_evals: Dict[str, List[Dict[str, Dict[str, float]]]] = {
        "classical_baseline": classical_seed_evals,
    }
    all_agg: Dict[str, Dict[str, Dict[str, float]]] = {
        "classical_baseline": classical_agg,
    }
    best_overall_return = -1e9
    best_ckpt_src = None

    for v_idx, (v_name, sym_crit, no_hist) in enumerate(variants, start=2):
        print(f"\n--- [{v_idx}] Training Variant: {v_name} (seeds={seeds}, envs={num_envs}, steps={rollout_steps}, updates={total_updates}) ---")
        v_histories = []
        v_evals = []
        for s in seeds:
            print(f"  > Seed {s} ...")
            t0 = time.perf_counter()
            ppo_cfg = PPOConfig(
                seed=s,
                num_envs=num_envs,
                rollout_steps=rollout_steps,
                total_updates=total_updates,
                num_epochs=5,
                minibatch_size=8192 if device == "cuda" else 512,
                history_len=args.history_len,
                encoder_type=args.encoder,
                randomize_alpha=True,
                lr=5.0e-4,
                eval_interval=15,
                symmetric_critic=sym_crit,
                no_history_actor=no_hist,
                device=device,
            )
            trainer = ResidualPPOTrainer(cfg, ppo_cfg)
            run_dir = ckpt_root / f"{v_name}_seed{s}"
            tr_res = trainer.train(save_dir=run_dir, verbose=True)
            v_histories.append(tr_res["history"])

            pol = load_policy_checkpoint(run_dir / "best_policy.pt", device=device)
            ev = evaluate_policy_across_tasks(cfg, pol, alpha_rl=1.0, num_episodes_per_task=48, device=device, seed=s + 77)
            v_evals.append(ev)
            mean_ret_all = float(np.mean([ev[tn]["return_mean"] for tn in TASK_NAMES.values()]))
            print(f"    Seed {s} done in {time.perf_counter()-t0:.1f}s | Mean 4-task Return={mean_ret_all:.2f}")

            if v_name == "asymmetric_residual_ppo" and mean_ret_all > best_overall_return:
                best_overall_return = mean_ret_all
                best_ckpt_src = run_dir / "best_policy.pt"

        all_histories[v_name] = v_histories
        all_seed_evals[v_name] = v_evals
        all_agg[v_name] = aggregate_seed_evals(v_evals)

    # Copy best deployable Asymmetric Residual PPO policy to canonical checkpoint path
    canonical_ckpt = ckpt_root / "best_asymmetric_residual.pt"
    if best_ckpt_src is not None and best_ckpt_src.exists():
        canonical_ckpt.write_bytes(best_ckpt_src.read_bytes())
        print(f"\nExported best deployable policy -> {canonical_ckpt}")

    # 2) Continuous safety-fade alpha_RL sweep on the best deployable policy
    print("\n--- Running Safety-Fade Alpha_RL Sweep (0.0 -> 1.0) ---")
    best_pol = load_policy_checkpoint(canonical_ckpt, device=device)
    alpha_sweep: Dict[str, Dict[str, Dict[str, float]]] = {}
    for a_val in [0.0, 0.25, 0.5, 0.75, 1.0]:
        alpha_sweep[f"{a_val:.2f}"] = evaluate_policy_across_tasks(
            cfg, best_pol, alpha_rl=a_val, num_episodes_per_task=48, device=device, seed=999
        )

    # 3) Statistical significance tests (Welch's t-test: Asymmetric Residual PPO vs Classical & Ablations)
    stat_tests: Dict[str, Dict[str, Dict[str, float]]] = {}
    prop_evals = all_seed_evals["asymmetric_residual_ppo"]
    for baseline_name in ["classical_baseline", "symmetric_residual_ppo", "no_history_residual_ppo"]:
        if baseline_name not in all_seed_evals:
            continue
        stat_tests[baseline_name] = {}
        base_evals = all_seed_evals[baseline_name]
        for tname in TASK_NAMES.values():
            r_prop = [e[tname]["return_mean"] for e in prop_evals]
            r_base = [e[tname]["return_mean"] for e in base_evals]
            p_prop = [e[tname]["pos_err_m"] for e in prop_evals]
            p_base = [e[tname]["pos_err_m"] for e in base_evals]
            t_ret, p_ret = stats.ttest_ind(r_prop, r_base, equal_var=False)
            t_pos, p_pos = stats.ttest_ind(p_prop, p_base, equal_var=False)
            stat_tests[baseline_name][tname] = {
                "return_diff": round(float(np.mean(r_prop) - np.mean(r_base)), 3),
                "return_t": round(float(t_ret) if np.isfinite(t_ret) else 0.0, 3),
                "return_p": round(float(p_ret) if np.isfinite(p_ret) else 1.0, 5),
                "pos_err_reduction_pct": round(
                    float((np.mean(p_base) - np.mean(p_prop)) / max(np.mean(p_base), 1e-6) * 100.0), 2
                ),
                "pos_err_p": round(float(p_pos) if np.isfinite(p_pos) else 1.0, 5),
            }

    # 4) Record detailed rollout trace on each of the 4 tasks (Classical vs Residual RL) for publication plots
    print("\n--- Capturing Representative 4-Task Time-Series Traces ---")
    traces = _capture_comparison_traces(cfg, best_pol, device=device)
    (out_dir / "comparison_traces.json").write_text(json.dumps(traces), encoding="utf-8")

    summary = {
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
        "seeds": seeds,
        "actor_params": best_pol.count_actor_parameters(),
        "aggregated_results": all_agg,
        "per_seed_results": all_seed_evals,
        "statistical_tests": stat_tests,
        "alpha_fade_sweep": alpha_sweep,
    }
    (out_dir / "rl_ablation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "rl_train_histories.json").write_text(json.dumps(all_histories), encoding="utf-8")
    print("\nSaved full RL experiment artifacts ->", out_dir)


@torch.no_grad()
def _capture_comparison_traces(cfg: OdonataConfig, policy, device: str) -> Dict[str, object]:
    from backend.rl.env import OdonataResidualEnv
    from backend.aero.ubet_sim import quat_to_euler_yxz

    out: Dict[str, object] = {}
    for tid, tname in TASK_NAMES.items():
        out[tname] = {}
        for mode_name, alpha in [("classical", 0.0), ("residual_rl", 1.0)]:
            torch.manual_seed(2026)
            env = OdonataResidualEnv(
                cfg, num_envs=1, device=device, history_len=policy.history_len, alpha_rl=alpha, sensor_noise=False
            )
            env.set_curriculum(1.0)
            obs_a, _ = env.reset(forced_task=tid, eval_mode=True)
            trace = {
                "t": [], "pos": [], "target_pos": [], "vel_z": [], "target_speed": [],
                "pitch_deg": [], "roll_deg": [], "power_W": [], "dphi_deg": [], "freq_Hz": [],
                "pos_err": [], "wind_mag": [], "stall_ratio": [], "base_gate": [],
            }
            for _ in range(env.max_steps):
                goal = env._compute_goal()
                act = torch.zeros((1, env.action_dim), device=device) if alpha == 0.0 else policy.act_deterministic(obs_a)
                obs_a, _, _, done, info = env.step(act, auto_reset=False)
                p_u, r_r, _ = quat_to_euler_yxz(env.sim.quat)
                wind = env.sim.wind_base + env.sim.wind_turb + env.sim.wind_gust
                trace["t"].append(round(float(env.ep_time[0].item()), 3))
                trace["pos"].append([round(float(x), 4) for x in env.sim.pos[0].tolist()])
                trace["target_pos"].append([round(float(x), 4) for x in goal.target_pos[0].tolist()])
                trace["vel_z"].append(round(float(env.sim.vel[0, 2].item()), 4))
                trace["target_speed"].append(round(float(goal.target_speed[0].item()), 4))
                trace["pitch_deg"].append(round(float(p_u[0].item() * 180.0 / np.pi), 2))
                trace["roll_deg"].append(round(float(r_r[0].item() * 180.0 / np.pi), 2))
                trace["power_W"].append(round(float(info["power_W"][0].item()), 3))
                trace["dphi_deg"].append(round(float(info["u_total"][0, 1].item()), 2))
                trace["freq_Hz"].append(round(float(info["u_total"][0, 0].item()), 2))
                trace["pos_err"].append(round(float(info["pos_err"][0].item()), 4))
                trace["wind_mag"].append(round(float(torch.linalg.norm(wind[0]).item()), 3))
                trace["stall_ratio"].append(round(float(info["stall_ratio"][0].item()), 4))
                trace["base_gate"].append(round(float(info["base_gate"][0].item()), 3))
                if bool(done[0].item()):
                    break
            out[tname][mode_name] = trace
    return out


if __name__ == "__main__":
    main()
