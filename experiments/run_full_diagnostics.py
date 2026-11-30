"""Full 200-episode evaluation & deep diagnostics for ODONATA-M200 (seed 999).

Generates and updates:
  - experiments/results/policy_diagnostics.json  (benchmark, alpha sweep, checkpoint sufficiency,
                                                  residual/gate synergy, 8-dim estimator R^2/RMSE,
                                                  mid-flight alpha: 1 -> 0 switch-back transient)
  - experiments/results/comparison_traces.json   (classical base vs trained policy traces)
  - experiments/results/rl_ablation_summary.json (200-ep summary with Clopper-Pearson 95% CIs)
  - experiments/results/rl_train_histories.json  (training history from run_dir/train_history.json)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Dict, List, Optional
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.aero.config import RAD2DEG
from backend.aero.ubet_sim import quat_to_euler_yxz
from backend.rl.env import OdonataResidualEnv, TASK_NAMES
from backend.rl.ppo import AsymmetricResidualActorCritic, load_policy_checkpoint
from experiments.flight_eval import (
    ESTIMATOR_NAMES,
    TASK_IDS,
    evaluate_tasks,
    load_calibrated_config,
)

OUT_DIR = ROOT / "experiments" / "results"
CKPT_OUT = ROOT / "experiments" / "checkpoints" / "best_asymmetric_residual.pt"

SWITCH_TIMES = {0: 2.8, 1: 3.5, 2: 5.0, 3: 4.0}
ALPHA_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
SUFFICIENCY_UPDATES = (90, 150, 200, 250, 300)


@torch.no_grad()
def evaluate_pooled_estimator(
    cfg,
    policy: AsymmetricResidualActorCritic,
    n_episodes: int,
    seed: int,
    device: str,
) -> Dict[str, object]:
    """Pooled 8-dim privileged estimator R^2 and RMSE across all 4 tasks + dedicated T3 fault R^2."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_per, n_tot = n_episodes, 4 * n_episodes
    env = OdonataResidualEnv(
        cfg, num_envs=n_tot, device=dev, history_len=policy.history_len,
        alpha_rl=1.0, sensor_noise=True, randomize_alpha=False,
        base_mode=policy.base_mode, use_gate=policy.use_gate,
    )
    env.set_curriculum(1.0)
    for tid in TASK_IDS:
        sl = torch.arange(tid * n_per, (tid + 1) * n_per, device=dev)
        env.reset(env_ids=sl, forced_task=tid, eval_mode=False)
    env.gust_start_t[:n_per] = 2.0
    env.gust_dur_t[:n_per] = 1.6
    obs_a, _ = env._get_obs(env._compute_goal())

    alive = torch.ones(n_tot, dtype=torch.bool, device=dev)
    s_n = torch.zeros(n_tot, device=dev)
    s_y = torch.zeros((n_tot, 8), device=dev)
    s_yh = torch.zeros((n_tot, 8), device=dev)
    s_yy = torch.zeros((n_tot, 8), device=dev)
    s_yhyh = torch.zeros((n_tot, 8), device=dev)
    s_yyh = torch.zeros((n_tot, 8), device=dev)

    for k in range(env.max_steps):
        act = policy.act_deterministic(obs_a)
        est = policy.estimate_privileged(obs_a)
        tgt = env.get_privileged_targets()
        obs_a, _, _, done, _ = env.step(act, auto_reset=False)
        if k >= 25:
            m = alive.float()
            mu = m.unsqueeze(-1)
            s_n += m
            s_y += tgt * mu
            s_yh += est * mu
            s_yy += tgt * tgt * mu
            s_yhyh += est * est * mu
            s_yyh += tgt * est * mu
        alive &= ~done
        if not torch.any(alive):
            break

    def _stats(sl: slice) -> Dict[str, Dict[str, float]]:
        n = s_n[sl].sum()
        sy = s_y[sl].sum(0)
        sse = s_yy[sl].sum(0) + s_yhyh[sl].sum(0) - 2.0 * s_yyh[sl].sum(0)
        sst = s_yy[sl].sum(0) - sy * sy / torch.clamp(n, min=1.0)
        mse = sse / torch.clamp(n, min=1.0)
        r2 = 1.0 - sse / torch.clamp(sst, min=1e-9)
        return {
            nm: {"r2": round(float(r2[i].item()), 4), "rmse": round(float(mse[i].sqrt().item()), 5)}
            for i, nm in enumerate(ESTIMATOR_NAMES)
        }

    pooled = _stats(slice(0, n_tot))
    t3 = _stats(slice(3 * n_per, 4 * n_per))
    wind_r2 = float(np.mean([pooled[k]["r2"] for k in ("wind_x", "wind_y", "wind_z")]))
    t3_fault_r2 = float(np.mean([t3[k]["r2"] for k in ("health_FL", "health_FR", "health_HL", "health_HR")]))
    return {
        "pooled_all_tasks": pooled,
        "task3_fault_only": t3,
        "mean_wind_r2": round(wind_r2, 4),
        "lift_to_weight_r2": pooled["lift_to_weight"]["r2"],
        "task3_fault_health_mean_r2": round(t3_fault_r2, 4),
    }


def analyze_switch_back(
    cfg,
    policy: AsymmetricResidualActorCritic,
    n_episodes: int,
    seed: int,
    device: str,
) -> Dict[str, Dict[str, object]]:
    """Mid-flight alpha: 1.0 -> 0.0 switch-back transient analysis over [-1.0 s, +2.0 s]."""
    summary, traces = evaluate_tasks(
        cfg, policy, alpha_rl=1.0, n_episodes=n_episodes, seed=seed, device=device,
        nominal=False, sensor_noise=True, switch_back=SWITCH_TIMES, alpha_after=0.0, keep_traces=True,
    )
    dt = 0.02
    out: Dict[str, Dict[str, object]] = {}
    for tid, tname in TASK_NAMES.items():
        t_sw = SWITCH_TIMES[tid]
        k_sw = int(round(t_sw / dt))
        k0 = max(0, k_sw - int(round(1.0 / dt)))
        k1 = min(traces[tname]["pos_err"].shape[0], k_sw + int(round(2.0 / dt)))
        tr_rate = traces[tname]["rate_norm"]
        tr_alt = np.abs(traces[tname]["alt_err"])
        tr_err = traces[tname]["pos_err"]
        # Pre-window [-1.0 s, 0), Post-window [0, +2.0 s]
        pre_rate_pk = np.nanmax(tr_rate[k0:k_sw], axis=0)
        post_rate_pk = np.nanmax(tr_rate[k_sw:k1], axis=0)
        post_alt_pk = np.nanmax(tr_alt[k_sw:k1], axis=0)
        post_err_pk = np.nanmax(tr_err[k_sw:k1], axis=0)
        out[tname] = {
            "switch_time_s": t_sw,
            "survival_rate": summary[tname]["survival_rate"],
            "survival_ci95_pct": summary[tname]["survival_ci95_pct"],
            "survived": int(summary[tname]["survived"]),
            "n_crashes": n_episodes - int(summary[tname]["survived"]),
            "pre_peak_rate_mean_rad_s": round(float(np.nanmean(pre_rate_pk)), 3),
            "pre_peak_rate_p95_rad_s": round(float(np.nanpercentile(pre_rate_pk, 95)), 3),
            "post_peak_rate_mean_rad_s": round(float(np.nanmean(post_rate_pk)), 3),
            "post_peak_rate_p95_rad_s": round(float(np.nanpercentile(post_rate_pk, 95)), 3),
            "post_peak_alt_dev_mean_m": round(float(np.nanmean(post_alt_pk)), 4),
            "post_peak_alt_dev_p95_m": round(float(np.nanpercentile(post_alt_pk, 95)), 4),
            "post_peak_pos_err_mean_m": round(float(np.nanmean(post_err_pk)), 4),
            "post_peak_pos_err_p95_m": round(float(np.nanpercentile(post_err_pk, 95)), 4),
            "episode_pos_err_m": summary[tname]["pos_err_m"],
            "episode_return_mean": summary[tname]["return_mean"],
        }
    return out


@torch.no_grad()
def generate_comparison_traces(
    cfg,
    policy: AsymmetricResidualActorCritic,
    device: str,
    seed: int = 999,
) -> Dict[str, object]:
    """Generate clean single-episode comparison traces (classical base vs policy) on all 4 tasks."""
    dev = torch.device(device)
    traces_out: Dict[str, object] = {}
    for label, pol, alpha in [("classical", None, 0.0), ("residual_rl", policy, 1.0)]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        hist_len = pol.history_len if pol is not None else 20
        bmode = pol.base_mode if pol is not None else "residual"
        ugate = pol.use_gate if pol is not None else True
        env = OdonataResidualEnv(
            cfg, num_envs=4, device=dev, history_len=hist_len, alpha_rl=alpha,
            sensor_noise=True, randomize_alpha=False, base_mode=bmode, use_gate=ugate,
        )
        env.set_curriculum(1.0)
        for tid in TASK_IDS:
            sl = torch.tensor([tid], device=dev)
            env.reset(env_ids=sl, forced_task=tid, eval_mode=False)
        env.gust_start_t[0] = 2.0
        env.gust_dur_t[0] = 1.6
        obs_a, _ = env._get_obs(env._compute_goal())

        per_task = {
            tname: {
                "t": [], "pos_err_m": [], "speed_mps": [], "target_speed_mps": [],
                "alt_m": [], "target_alt_m": [], "power_W": [], "stall_pct": [],
                "freq_hz": [], "dphi_deg": [], "base_gate": [], "pitch_deg": [], "roll_deg": [],
                "pos_x": [], "pos_z": [], "target_x": [], "target_z": [],
            }
            for tname in TASK_NAMES.values()
        }
        alive = torch.ones(4, dtype=torch.bool, device=dev)
        for k in range(env.max_steps):
            goal = env._compute_goal()
            act = pol.act_deterministic(obs_a) if pol is not None else torch.zeros((4, env.action_dim), device=dev)
            obs_a, _, _, done, info = env.step(act, auto_reset=False)
            p_up, r_rt, _ = quat_to_euler_yxz(env.sim.quat)
            spd = torch.linalg.norm(env.sim.vel[:, [0, 2]], dim=-1)
            for tid, tname in TASK_NAMES.items():
                if not alive[tid]:
                    continue
                d = per_task[tname]
                d["t"].append(round((k + 1) * 0.02, 3))
                d["pos_err_m"].append(round(float(info["pos_err"][tid].item()), 4))
                d["speed_mps"].append(round(float(spd[tid].item()), 3))
                d["target_speed_mps"].append(round(float(goal.target_speed[tid].item()), 3))
                d["alt_m"].append(round(float(env.sim.pos[tid, 1].item()), 3))
                d["target_alt_m"].append(round(float(goal.target_pos[tid, 1].item()), 3))
                d["power_W"].append(round(float(info["power_W"][tid].item()), 2))
                d["stall_pct"].append(round(float(info["stall_ratio"][tid].item() * 100.0), 2))
                d["freq_hz"].append(round(float(info["u_total"][tid, 0].item()), 2))
                d["dphi_deg"].append(round(float(info["u_total"][tid, 1].item()), 1))
                d["base_gate"].append(round(float(info["base_gate"][tid].item()), 3))
                d["pitch_deg"].append(round(float(p_up[tid].item() * RAD2DEG), 2))
                d["roll_deg"].append(round(float(r_rt[tid].item() * RAD2DEG), 2))
                d["pos_x"].append(round(float(env.sim.pos[tid, 0].item()), 3))
                d["pos_z"].append(round(float(env.sim.pos[tid, 2].item()), 3))
                d["target_x"].append(round(float(goal.target_pos[tid, 0].item()), 3))
                d["target_z"].append(round(float(goal.target_pos[tid, 2].item()), 3))
            alive &= ~done
        traces_out[label] = per_task
    return traces_out


def main() -> None:
    p = argparse.ArgumentParser(description="Run full 200-episode diagnostics for an ODONATA-M200 policy.")
    p.add_argument("--run-dir", type=Path, required=True, help="Trained run directory containing best_policy.pt.")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--seed", type=int, default=999)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out-json", type=Path, default=OUT_DIR / "policy_diagnostics.json")
    p.add_argument("--promote-canonical", action="store_true", help="Also overwrite canonical results & checkpoint.")
    args = p.parse_args()

    device = args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu"
    cfg = load_calibrated_config()
    best_ckpt = args.run_dir / "best_policy.pt"
    policy = load_policy_checkpoint(best_ckpt, device=device)
    print(f"=== Full Diagnostics ({device.upper()}) | {best_ckpt} | {args.episodes} eps/task | seed {args.seed} ===", flush=True)

    t0 = time.perf_counter()
    # 1) Classical base benchmark (alpha=0) — reuse cached 200-ep seed-999 acceptance if matching
    acc_path = OUT_DIR / "base_acceptance.json"
    base_bm = None
    if acc_path.exists():
        acc = json.loads(acc_path.read_text(encoding="utf-8"))
        if acc.get("seed_eval") == args.seed and acc.get("episodes_per_task") == args.episodes:
            base_bm = acc["results"]["benchmark"]
            print("  [1/6] Classical base benchmark loaded from base_acceptance.json.", flush=True)
    if base_bm is None:
        base_bm, _ = evaluate_tasks(cfg, None, 0.0, args.episodes, args.seed, device, nominal=False, sensor_noise=True)
        print("  [1/6] Classical base benchmark done.", flush=True)

    # 2) Policy benchmark (alpha=1)
    pol_bm, _ = evaluate_tasks(cfg, policy, 1.0, args.episodes, args.seed, device, nominal=False, sensor_noise=True)
    print("  [2/6] Policy benchmark (alpha=1.0) done:", {k: (v["survival_rate"], v["pos_err_m"]) for k, v in pol_bm.items()}, flush=True)

    # 3) Alpha sweep (residual policies only)
    alpha_sweep: Dict[str, Dict[str, object]] = {}
    if policy.base_mode == "residual":
        for a in ALPHA_GRID:
            key = f"{a:.2f}"
            if a == 0.0:
                alpha_sweep[key] = base_bm
            elif a == 1.0:
                alpha_sweep[key] = pol_bm
            else:
                sw_res, _ = evaluate_tasks(cfg, policy, a, args.episodes, args.seed, device, nominal=False, sensor_noise=True)
                alpha_sweep[key] = sw_res
        print("  [3/6] Alpha sweep done.", flush=True)

    # 4) Training sufficiency across milestone checkpoints
    sufficiency: Dict[str, Dict[str, object]] = {}
    for upd in SUFFICIENCY_UPDATES:
        ck = args.run_dir / f"ckpt_upd{upd:03d}.pt"
        if ck.exists():
            p_u = load_policy_checkpoint(ck, device=device)
            s_u, _ = evaluate_tasks(cfg, p_u, 1.0, args.episodes, args.seed, device, nominal=False, sensor_noise=True)
            sufficiency[f"upd_{upd}"] = s_u
    sufficiency["best_policy"] = pol_bm
    print(f"  [4/6] Training sufficiency done ({list(sufficiency.keys())}).", flush=True)

    # 5) Pooled 8-dim privileged estimator R^2 & RMSE
    est_summary = evaluate_pooled_estimator(cfg, policy, args.episodes, args.seed, device)
    print(f"  [5/6] Estimator R^2: wind={est_summary['mean_wind_r2']}, tw={est_summary['lift_to_weight_r2']}, T3_fault={est_summary['task3_fault_health_mean_r2']}", flush=True)

    # 6) Mid-flight alpha: 1 -> 0 switch-back (residual policies only)
    switch_back = analyze_switch_back(cfg, policy, args.episodes, args.seed, device) if policy.base_mode == "residual" else {}
    if switch_back:
        print("  [6/6] Switch-back done:", {k: (v["survival_rate"], v["post_peak_rate_mean_rad_s"]) for k, v in switch_back.items()}, flush=True)

    diag = {
        "run_dir": str(args.run_dir),
        "encoder_type": policy.encoder_type,
        "history_len": policy.history_len,
        "base_mode": policy.base_mode,
        "use_gate": policy.use_gate,
        "actor_params": policy.count_actor_parameters(),
        "seed_eval": args.seed,
        "episodes_per_task": args.episodes,
        "wall_s": round(time.perf_counter() - t0, 1),
        "classical_base_benchmark": base_bm,
        "policy_benchmark": pol_bm,
        "alpha_sweep": alpha_sweep,
        "training_sufficiency": sufficiency,
        "estimator_accuracy": est_summary,
        "switch_back_1_to_0": switch_back,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(diag, indent=2), encoding="utf-8")
    print(f"Saved {args.out_json}", flush=True)

    if args.promote_canonical:
        CKPT_OUT.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_ckpt, CKPT_OUT)
        hist_src = args.run_dir / "train_history.json"
        if hist_src.exists():
            hist = json.loads(hist_src.read_text(encoding="utf-8"))
            (OUT_DIR / "rl_train_histories.json").write_text(
                json.dumps({"asymmetric_residual": hist}, indent=2), encoding="utf-8"
            )
        traces = generate_comparison_traces(cfg, policy, device=device, seed=args.seed)
        (OUT_DIR / "comparison_traces.json").write_text(json.dumps(traces, indent=2), encoding="utf-8")
        summary_out = {
            "seed_eval": args.seed,
            "episodes_per_task": args.episodes,
            "actor_params": policy.count_actor_parameters(),
            "encoder_type": policy.encoder_type,
            "history_len": policy.history_len,
            "base_mode": policy.base_mode,
            "use_gate": policy.use_gate,
            "classical_base": base_bm,
            "asymmetric_residual": pol_bm,
            "alpha_sweep": alpha_sweep,
            "estimator_accuracy": est_summary,
            "switch_back_1_to_0": switch_back,
        }
        (OUT_DIR / "rl_ablation_summary.json").write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
        print(f"Promoted canonical checkpoint & updated comparison_traces.json / rl_ablation_summary.json / rl_train_histories.json", flush=True)


if __name__ == "__main__":
    main()
