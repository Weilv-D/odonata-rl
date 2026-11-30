"""Standardized Out-of-Distribution (OOD) Stress-Test Suite for ODONATA-M200 (seed 999, 200 eps/condition).

Zero extra training — pure GPU-vectorized evaluation across:
  1. T0-OOD: extreme 1-cos discrete gusts at 4.0 m/s and 4.5 m/s (training ceiling: 3.0 m/s)
  2. DR-OOD: extreme parameter drift (mass +-20%, aero +-25%, CG +-12 mm, servo tau +-40%) on T0, T1, T2
  3. Fault-OOD:
     - 85% single-wing servo degradation (health = 0.15)
     - per-wing 70% stuck audit on FL, FR, HL, HR (symmetry & unseen-wing generalization)
     - compound extreme: 3.0 m/s gust + 70% single-wing servo fault simultaneously
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.aero.config import DEG2RAD
from backend.rl.env import OdonataResidualEnv, TASK_NAMES
from backend.rl.ppo import AsymmetricResidualActorCritic, load_policy_checkpoint
from experiments.flight_eval import clopper_pearson, load_calibrated_config


@torch.no_grad()
def _run_condition(
    cfg,
    policy: Optional[AsymmetricResidualActorCritic],
    task_id: int,
    n_episodes: int,
    seed: int,
    device: str,
    setup_fn,
) -> Dict[str, object]:
    dev = torch.device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    hist_len = policy.history_len if policy is not None else 20
    bmode = policy.base_mode if policy is not None else "residual"
    ugate = policy.use_gate if policy is not None else True
    alpha = 1.0 if policy is not None else 0.0
    env = OdonataResidualEnv(
        cfg, num_envs=n_episodes, device=dev, history_len=hist_len,
        alpha_rl=alpha, sensor_noise=True, randomize_alpha=False,
        base_mode=bmode, use_gate=ugate,
    )
    env.set_curriculum(1.0)
    env.reset(forced_task=task_id, eval_mode=False)
    setup_fn(env, n_episodes, dev)
    obs_a, _ = env._get_obs(env._compute_goal())

    alive = torch.ones(n_episodes, dtype=torch.bool, device=dev)
    crashed_ever = torch.zeros(n_episodes, dtype=torch.bool, device=dev)
    ep_ret = torch.zeros(n_episodes, device=dev)
    err_sum = torch.zeros(n_episodes, device=dev)
    steps_alive = torch.zeros(n_episodes, device=dev)
    power_sum = torch.zeros(n_episodes, device=dev)

    for _ in range(env.max_steps):
        if policy is None:
            act = torch.zeros((n_episodes, env.action_dim), device=dev)
        else:
            act = policy.act_deterministic(obs_a)
        obs_a, _, rew, done, info = env.step(act, auto_reset=False)
        m = alive.float()
        ep_ret += rew * m
        err_sum += info["pos_err"] * m
        power_sum += info["power_W"] * m
        steps_alive += m
        crashed_ever |= info["crashed"] & alive
        alive &= ~done
        if not torch.any(alive):
            break

    denom = torch.clamp(steps_alive, min=1.0)
    ep_err = err_sum / denom
    survived = int((~crashed_ever).sum().item())
    lo, hi = clopper_pearson(survived, n_episodes)
    return {
        "episodes": n_episodes,
        "survived": survived,
        "survival_rate": round(survived / n_episodes * 100.0, 2),
        "survival_ci95_pct": [round(lo * 100.0, 2), round(hi * 100.0, 2)],
        "pos_err_m": round(float(ep_err.mean().item()), 4),
        "pos_err_std_m": round(float(ep_err.std().item()), 4),
        "pos_err_p95_m": round(float(np.percentile(ep_err.cpu().numpy(), 95)), 4),
        "return_mean": round(float(ep_ret.mean().item()), 2),
        "power_W": round(float((power_sum / denom).mean().item()), 3),
        "steps_alive_mean": round(float(steps_alive.mean().item()), 1),
    }


def evaluate_ood_suite(
    cfg,
    policy: Optional[AsymmetricResidualActorCritic],
    n_episodes: int = 200,
    seed: int = 999,
    device: str = "cuda",
) -> Dict[str, Dict[str, object]]:
    """Run all OOD stress conditions for one controller (None = classical base)."""
    out: Dict[str, Dict[str, object]] = {}

    # 1) T0-OOD: extreme gusts 4.0 m/s and 4.5 m/s
    for gust_mag, key in [(4.0, "T0_gust_4p0"), (4.5, "T0_gust_4p5")]:
        def _setup_gust(env, n, dev, mag=gust_mag):
            ang = torch.rand(n, device=dev) * 2.0 * math.pi
            env.gust_start_t[:] = 2.0
            env.gust_dur_t[:] = 1.6
            env.gust_vec[:, 0] = mag * torch.cos(ang)
            env.gust_vec[:, 1] = (torch.rand(n, device=dev) * 2.0 - 1.0) * 0.4
            env.gust_vec[:, 2] = mag * torch.sin(ang)
        out[key] = _run_condition(cfg, policy, 0, n_episodes, seed, device, _setup_gust)

    # 2) DR-OOD: mass +-20%, aero +-25%, CG +-12mm, servo tau +-40% on T0, T1, T2
    for tid, tkey in [(0, "DR_OOD_T0"), (1, "DR_OOD_T1"), (2, "DR_OOD_T2")]:
        def _setup_dr(env, n, dev, t_id=tid):
            env.sim.mass_scale[:] = 1.0 + (torch.rand(n, device=dev) * 2.0 - 1.0) * 0.20
            env.sim.aero_scale[:] = 1.0 + (torch.rand(n, device=dev) * 2.0 - 1.0) * 0.25
            env.sim.cg_offset_z[:] = (torch.rand(n, device=dev) * 2.0 - 1.0) * 0.012
            env.sim.servo_tau_scale[:] = 1.0 + (torch.rand(n, device=dev) * 2.0 - 1.0) * 0.40
            if t_id == 0:
                env.gust_start_t[:] = 2.0
                env.gust_dur_t[:] = 1.6
        out[tkey] = _run_condition(cfg, policy, tid, n_episodes, seed, device, _setup_dr)

    # 3a) Fault-OOD: 85% single-wing degradation (health = 0.15)
    def _setup_fault85(env, n, dev):
        env.fault_trigger_t[:] = 1.5
        env.fault_health_val[:] = 0.15
        env.fault_stuck_rad[:] = (torch.rand(n, device=dev) * 2.0 - 1.0) * (12.0 * DEG2RAD)
    out["Fault_85pct"] = _run_condition(cfg, policy, 3, n_episodes, seed, device, _setup_fault85)

    # 3b) Per-wing 70% stuck audit (FL=0, FR=1, HL=2, HR=3)
    for w_idx, w_name in [(0, "FL"), (1, "FR"), (2, "HL"), (3, "HR")]:
        def _setup_wing(env, n, dev, wi=w_idx):
            env.fault_trigger_t[:] = 1.5
            env.fault_wing_idx[:] = wi
            env.fault_health_val[:] = 0.30
            env.fault_stuck_rad[:] = (torch.rand(n, device=dev) * 2.0 - 1.0) * (12.0 * DEG2RAD)
        out[f"Fault_70pct_{w_name}"] = _run_condition(cfg, policy, 3, n_episodes, seed, device, _setup_wing)

    # 3c) Compound extreme: 3.0 m/s gust + 70% single-wing servo fault simultaneously
    def _setup_compound(env, n, dev):
        env.fault_trigger_t[:] = 1.5
        env.fault_health_val[:] = 0.30
        env.fault_stuck_rad[:] = (torch.rand(n, device=dev) * 2.0 - 1.0) * (12.0 * DEG2RAD)
        ang = torch.rand(n, device=dev) * 2.0 * math.pi
        env.gust_start_t[:] = 1.5
        env.gust_dur_t[:] = 1.6
        env.gust_vec[:, 0] = 3.0 * torch.cos(ang)
        env.gust_vec[:, 1] = (torch.rand(n, device=dev) * 2.0 - 1.0) * 0.3
        env.gust_vec[:, 2] = 3.0 * torch.sin(ang)
    out["Fault_70pct_plus_Gust3p0"] = _run_condition(cfg, policy, 3, n_episodes, seed, device, _setup_compound)

    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Run standardized OOD stress tests for a model or classical base.")
    p.add_argument("--name", type=str, required=True)
    p.add_argument("--ckpt", type=Path, default=None, help="Policy checkpoint (omit for classical base).")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--seed", type=int, default=999)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out-json", type=Path, required=True)
    args = p.parse_args()

    device = args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu"
    cfg = load_calibrated_config()
    policy = load_policy_checkpoint(args.ckpt, device=device) if args.ckpt is not None else None
    t0 = time.perf_counter()
    res = evaluate_ood_suite(cfg, policy, n_episodes=args.episodes, seed=args.seed, device=device)
    payload = {
        "name": args.name,
        "ckpt": str(args.ckpt) if args.ckpt is not None else "classical_base",
        "seed_eval": args.seed,
        "episodes_per_condition": args.episodes,
        "wall_s": round(time.perf_counter() - t0, 1),
        "conditions": res,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"=== OOD Stress Summary: {args.name} ({payload['wall_s']}s) ===")
    for k, v in res.items():
        print(f"  {k:26s} surv={v['survival_rate']:6.2f}% err={v['pos_err_m']:.4f}m ret={v['return_mean']:+7.1f}")
    print(f"Saved {args.out_json}")


if __name__ == "__main__":
    main()
