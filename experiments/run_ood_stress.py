"""Standardized Out-of-Distribution (OOD) Stress-Test Suite for ODONATA-M200 (seed 999, 200 eps/condition).

Runs all 11 OOD conditions simultaneously in a single vectorized 2200-env GPU batch (~90s/model):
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
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.aero.config import DEG2RAD
from backend.rl.env import OdonataResidualEnv
from backend.rl.ppo import AsymmetricResidualActorCritic, load_policy_checkpoint
from experiments.flight_eval import clopper_pearson, load_calibrated_config

CONDITIONS: List[Tuple[str, int]] = [
    ("T0_gust_4p0", 0),
    ("T0_gust_4p5", 0),
    ("DR_OOD_T0", 0),
    ("DR_OOD_T1", 1),
    ("DR_OOD_T2", 2),
    ("Fault_85pct", 3),
    ("Fault_70pct_FL", 3),
    ("Fault_70pct_FR", 3),
    ("Fault_70pct_HL", 3),
    ("Fault_70pct_HR", 3),
    ("Fault_70pct_plus_Gust3p0", 3),
]


@torch.no_grad()
def evaluate_ood_suite(
    cfg,
    policy: Optional[AsymmetricResidualActorCritic],
    n_episodes: int = 200,
    seed: int = 999,
    device: str = "cuda",
) -> Dict[str, Dict[str, object]]:
    """Evaluate all 11 OOD stress conditions in one batched GPU rollout (8x faster than sequential)."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_cond = len(CONDITIONS)
    n_tot = n_cond * n_episodes
    hist_len = policy.history_len if policy is not None else 20
    bmode = policy.base_mode if policy is not None else "residual"
    ugate = policy.use_gate if policy is not None else True
    alpha = 1.0 if policy is not None else 0.0

    env = OdonataResidualEnv(
        cfg, num_envs=n_tot, device=dev, history_len=hist_len,
        alpha_rl=alpha, sensor_noise=True, randomize_alpha=False,
        base_mode=bmode, use_gate=ugate,
    )
    env.set_curriculum(1.0)

    for ci, (cname, tid) in enumerate(CONDITIONS):
        s0, s1 = ci * n_episodes, (ci + 1) * n_episodes
        sl = torch.arange(s0, s1, device=dev)
        env.reset(env_ids=sl, forced_task=tid, eval_mode=False)
        if cname == "T0_gust_4p0":
            ang = torch.rand(n_episodes, device=dev) * 2.0 * math.pi
            env.gust_start_t[sl] = 2.0
            env.gust_dur_t[sl] = 1.6
            env.gust_vec[sl, 0] = 4.0 * torch.cos(ang)
            env.gust_vec[sl, 1] = (torch.rand(n_episodes, device=dev) * 2.0 - 1.0) * 0.4
            env.gust_vec[sl, 2] = 4.0 * torch.sin(ang)
        elif cname == "T0_gust_4p5":
            ang = torch.rand(n_episodes, device=dev) * 2.0 * math.pi
            env.gust_start_t[sl] = 2.0
            env.gust_dur_t[sl] = 1.6
            env.gust_vec[sl, 0] = 4.5 * torch.cos(ang)
            env.gust_vec[sl, 1] = (torch.rand(n_episodes, device=dev) * 2.0 - 1.0) * 0.4
            env.gust_vec[sl, 2] = 4.5 * torch.sin(ang)
        elif cname.startswith("DR_OOD_"):
            env.sim.mass_scale[sl] = 1.0 + (torch.rand(n_episodes, device=dev) * 2.0 - 1.0) * 0.20
            env.sim.aero_scale[sl] = 1.0 + (torch.rand(n_episodes, device=dev) * 2.0 - 1.0) * 0.25
            env.sim.cg_offset_z[sl] = (torch.rand(n_episodes, device=dev) * 2.0 - 1.0) * 0.012
            env.sim.servo_tau_scale[sl] = 1.0 + (torch.rand(n_episodes, device=dev) * 2.0 - 1.0) * 0.40
            if tid == 0:
                env.gust_start_t[sl] = 2.0
                env.gust_dur_t[sl] = 1.6
        elif cname == "Fault_85pct":
            env.fault_trigger_t[sl] = 1.5
            env.fault_health_val[sl] = 0.15
            env.fault_stuck_rad[sl] = (torch.rand(n_episodes, device=dev) * 2.0 - 1.0) * (12.0 * DEG2RAD)
        elif cname.startswith("Fault_70pct_") and cname != "Fault_70pct_plus_Gust3p0":
            w_map = {"FL": 0, "FR": 1, "HL": 2, "HR": 3}
            wi = w_map[cname.split("_")[-1]]
            env.fault_trigger_t[sl] = 1.5
            env.fault_wing_idx[sl] = wi
            env.fault_health_val[sl] = 0.30
            env.fault_stuck_rad[sl] = (torch.rand(n_episodes, device=dev) * 2.0 - 1.0) * (12.0 * DEG2RAD)
        elif cname == "Fault_70pct_plus_Gust3p0":
            env.fault_trigger_t[sl] = 1.5
            env.fault_health_val[sl] = 0.30
            env.fault_stuck_rad[sl] = (torch.rand(n_episodes, device=dev) * 2.0 - 1.0) * (12.0 * DEG2RAD)
            ang = torch.rand(n_episodes, device=dev) * 2.0 * math.pi
            env.gust_start_t[sl] = 1.5
            env.gust_dur_t[sl] = 1.6
            env.gust_vec[sl, 0] = 3.0 * torch.cos(ang)
            env.gust_vec[sl, 1] = (torch.rand(n_episodes, device=dev) * 2.0 - 1.0) * 0.3
            env.gust_vec[sl, 2] = 3.0 * torch.sin(ang)

    obs_a, _ = env._get_obs(env._compute_goal())
    alive = torch.ones(n_tot, dtype=torch.bool, device=dev)
    crashed_ever = torch.zeros(n_tot, dtype=torch.bool, device=dev)
    ep_ret = torch.zeros(n_tot, device=dev)
    err_sum = torch.zeros(n_tot, device=dev)
    steps_alive = torch.zeros(n_tot, device=dev)
    power_sum = torch.zeros(n_tot, device=dev)

    for _ in range(env.max_steps):
        if policy is None:
            act = torch.zeros((n_tot, env.action_dim), device=dev)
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
    out: Dict[str, Dict[str, object]] = {}
    for ci, (cname, _) in enumerate(CONDITIONS):
        s0, s1 = ci * n_episodes, (ci + 1) * n_episodes
        survived = int((~crashed_ever[s0:s1]).sum().item())
        lo, hi = clopper_pearson(survived, n_episodes)
        out[cname] = {
            "episodes": n_episodes,
            "survived": survived,
            "survival_rate": round(survived / n_episodes * 100.0, 2),
            "survival_ci95_pct": [round(lo * 100.0, 2), round(hi * 100.0, 2)],
            "pos_err_m": round(float(ep_err[s0:s1].mean().item()), 4),
            "pos_err_std_m": round(float(ep_err[s0:s1].std().item()), 4),
            "pos_err_p95_m": round(float(np.percentile(ep_err[s0:s1].cpu().numpy(), 95)), 4),
            "return_mean": round(float(ep_ret[s0:s1].mean().item()), 2),
            "power_W": round(float((power_sum[s0:s1] / denom[s0:s1]).mean().item()), 3),
            "steps_alive_mean": round(float(steps_alive[s0:s1].mean().item()), 1),
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Run standardized batched OOD stress tests for a model or classical base.")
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
    print(f"=== OOD Stress Summary: {args.name} ({payload['wall_s']}s) ===", flush=True)
    for k, v in res.items():
        print(f"  {k:26s} surv={v['survival_rate']:6.2f}% err={v['pos_err_m']:.4f}m ret={v['return_mean']:+7.1f}", flush=True)
    print(f"Saved {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
