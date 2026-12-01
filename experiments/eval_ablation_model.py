"""Standalone 200-episode evaluator for each ablation variant and multi-seed run (seed 999).

Evaluates a single trained run directory and writes an independent incremental JSON containing:
  - 4-task benchmark metrics (200 eps/task, Clopper-Pearson 95% CIs)
  - alpha = 0.50 half-blend benchmark metrics (for residual variants)
  - 8-dim privileged estimator R^2 & RMSE (pooled + T3 fault)
  - Frozen-feature linear probe R^2 on latent z_hist (especially for No-Estimator emergent representation test)
  - Sample-efficiency learning curve checkpoints extracted from train_history.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Dict
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.rl.env import OdonataResidualEnv
from backend.rl.ppo import AsymmetricResidualActorCritic, load_policy_checkpoint
from experiments.flight_eval import ESTIMATOR_NAMES, TASK_IDS, evaluate_tasks, load_calibrated_config
from experiments.run_full_diagnostics import analyze_switch_back, evaluate_pooled_estimator


@torch.no_grad()
def run_linear_probe(
    cfg,
    policy: AsymmetricResidualActorCritic,
    device: str,
    seed: int = 999,
    n_per_task: int = 32,
    ridge: float = 1e-2,
) -> Dict[str, object]:
    """Fit a ridge linear probe on frozen 32-dim latent z_hist -> 8 privileged physical targets.

    Uses episode-level 70/30 train/test split across all 4 tasks so generalization across unseen
    DR realizations / gusts / faults is measured honestly.
    """
    dev = torch.device(device)
    torch.manual_seed(seed + 77)
    np.random.seed(seed + 77)
    n_tot = 4 * n_per_task
    env = OdonataResidualEnv(
        cfg, num_envs=n_tot, device=dev, history_len=policy.history_len,
        alpha_rl=1.0, sensor_noise=True, randomize_alpha=False,
        base_mode=policy.base_mode,
    )
    env.set_curriculum(1.0)
    for tid in TASK_IDS:
        sl = torch.arange(tid * n_per_task, (tid + 1) * n_per_task, device=dev)
        env.reset(env_ids=sl, forced_task=tid, eval_mode=False)
    env.gust_start_t[:n_per_task] = 2.0
    env.gust_dur_t[:n_per_task] = 1.6
    obs_a, _ = env._get_obs(env._compute_goal())

    zs, ys, tids = [], [], []
    ep_ids = []
    ep_idx_vec = np.arange(n_tot)
    tid_vec = np.repeat(np.arange(4), n_per_task)
    alive = torch.ones(n_tot, dtype=torch.bool, device=dev)
    for k in range(300):
        act = policy.act_deterministic(obs_a)
        if k >= 25 and (k % 3 == 0):
            z = policy.encode_latent(obs_a).cpu().numpy()
            y = env.get_privileged_targets().cpu().numpy()
            mask = alive.cpu().numpy()
            zs.append(z[mask])
            ys.append(y[mask])
            tids.append(tid_vec[mask])
            ep_ids.append(ep_idx_vec[mask])
        obs_a, _, _, done, _ = env.step(act, auto_reset=False)
        alive &= ~done
        if not torch.any(alive):
            break

    Z = np.concatenate(zs, axis=0).astype(np.float64)
    Y = np.concatenate(ys, axis=0).astype(np.float64)
    T_arr = np.concatenate(tids, axis=0)
    E_arr = np.concatenate(ep_ids, axis=0)

    # Episode-disjoint 70/30 split per task
    n_train_per = int(0.7 * n_per_task)
    is_train = (E_arr % n_per_task) < n_train_per
    is_test = ~is_train

    X_tr = np.hstack([Z[is_train], np.ones((int(is_train.sum()), 1))])
    X_te = np.hstack([Z[is_test], np.ones((int(is_test.sum()), 1))])
    Y_tr, Y_te = Y[is_train], Y[is_test]

    reg = ridge * np.eye(X_tr.shape[1])
    reg[-1, -1] = 0.0
    W = np.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ Y_tr)
    Y_hat = X_te @ W

    def _score(pred: np.ndarray, true: np.ndarray) -> Dict[str, Dict[str, float]]:
        out = {}
        for i, nm in enumerate(ESTIMATOR_NAMES):
            mse = float(np.mean((pred[:, i] - true[:, i]) ** 2))
            var = float(np.var(true[:, i]))
            r2 = 1.0 - mse / max(var, 1e-9)
            out[nm] = {"r2": round(r2, 4), "rmse": round(float(np.sqrt(mse)), 5)}
        return out

    pooled = _score(Y_hat, Y_te)
    t3_mask = T_arr[is_test] == 3
    t3 = _score(Y_hat[t3_mask], Y_te[t3_mask]) if np.any(t3_mask) else {}
    return {
        "pooled_all_tasks": pooled,
        "task3_fault_only": t3,
        "mean_wind_r2": round(float(np.mean([pooled[k]["r2"] for k in ("wind_x", "wind_y", "wind_z")])), 4),
        "lift_to_weight_r2": pooled["lift_to_weight"]["r2"],
        "task3_fault_health_mean_r2": round(
            float(np.mean([t3[k]["r2"] for k in ("health_FL", "health_FR", "health_HL", "health_HR")])), 4
        ) if t3 else 0.0,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate one trained ablation/seed run.")
    p.add_argument("--name", type=str, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--seed", type=int, default=999)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--linear-probe", action="store_true", help="Also run frozen-feature linear probe on z_hist.")
    p.add_argument("--switch-back", action="store_true", help="Also run mid-flight alpha 1->0 switch-back audit.")
    args = p.parse_args()

    device = args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu"
    cfg = load_calibrated_config()
    best_ckpt = args.run_dir / "best_policy.pt"
    policy = load_policy_checkpoint(best_ckpt, device=device)
    t0 = time.perf_counter()

    bm, _ = evaluate_tasks(cfg, policy, 1.0, args.episodes, args.seed, device, nominal=False, sensor_noise=True)
    alpha05 = None
    switch_back = None
    if policy.base_mode == "residual":
        alpha05, _ = evaluate_tasks(cfg, policy, 0.5, args.episodes, args.seed, device, nominal=False, sensor_noise=True)
        if args.switch_back:
            switch_back = analyze_switch_back(cfg, policy, args.episodes, args.seed, device)

    est = evaluate_pooled_estimator(cfg, policy, args.episodes, args.seed, device)
    probe = run_linear_probe(cfg, policy, device=device, seed=args.seed) if args.linear_probe else None

    hist_path = args.run_dir / "train_history.json"
    eval_curve = []
    if hist_path.exists():
        for rec in json.loads(hist_path.read_text(encoding="utf-8")):
            if "eval_return_mean" in rec:
                eval_curve.append({
                    "update": rec["update"],
                    "env_steps": rec["env_steps"],
                    "eval_return_mean": rec["eval_return_mean"],
                    "eval_pos_err_m": rec["eval_pos_err_m"],
                    "eval_survival_pct": rec["eval_survival_pct"],
                    "eval_power_W": rec.get("eval_power_W"),
                    "eval_stall_pct": rec.get("eval_stall_pct"),
                    "action_std_mean": rec.get("action_std_mean"),
                    "lr": rec.get("lr"),
                    "eval_tasks": rec.get("eval_tasks"),
                })

    meta = {}
    meta_path = args.run_dir / "run_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    out = {
        "name": args.name,
        "run_dir": str(args.run_dir),
        "encoder_type": policy.encoder_type,
        "history_len": policy.history_len,
        "base_mode": policy.base_mode,
        "symmetric_critic": policy.symmetric_critic,
        "actor_params": policy.count_actor_parameters(),
        "train_wall_s": meta.get("wall_s"),
        "ppo_config": meta.get("ppo_config"),
        "seed_eval": args.seed,
        "episodes_per_task": args.episodes,
        "eval_wall_s": round(time.perf_counter() - t0, 1),
        "benchmark": bm,
        "alpha_050": alpha05,
        "switch_back_1_to_0": switch_back,
        "estimator_accuracy": est,
        "linear_probe": probe,
        "learning_curve": eval_curve,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    mean_ret = float(np.mean([bm[k]["return_mean"] for k in bm]))
    mean_err = float(np.mean([bm[k]["pos_err_m"] for k in bm]))
    mean_surv = float(np.mean([bm[k]["survival_rate"] for k in bm]))
    print(
        f"=== Eval {args.name}: surv={mean_surv:.2f}% err={mean_err:.4f}m ret={mean_ret:+.1f} "
        f"| est wind={est['mean_wind_r2']:.3f} tw={est['lift_to_weight_r2']:.3f} T3={est['task3_fault_health_mean_r2']:.3f} "
        f"({out['eval_wall_s']}s) -> {args.out_json} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
