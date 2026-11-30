"""Controlled RMA Window-Length & Encoder Ablation (TCN-H8 vs TCN-H20 vs GRU-H20).

Evaluates all 3 compact (<40K param) temporal encoders under identical CUDA training budgets
with 500 Hz anti-aliased IMU filtering, 8-dim identifiable RMA supervision, dynamic base-mixer
attenuation gate, and alpha_RL safety-fade domain randomization.

Outputs per-component estimator R^2/RMSE, vertical wind vs lift-to-weight confounding correlation,
Stall+Fault base-gate activation & conflict rate, and 4-task control metrics to:
  experiments/results/rma_window_ablation.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Dict, List
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.aero.config import OdonataConfig
from backend.rl.env import OdonataResidualEnv, TASK_NAMES
from backend.rl.ppo import (
    EncoderType,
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


@torch.no_grad()
def evaluate_estimator_and_synergy(
    cfg: OdonataConfig,
    policy,
    device: str,
) -> Dict[str, object]:
    """Measure per-component RMA R^2/RMSE, vertical confounding, and Stall+Fault base-gate synergy."""
    names = ["wind_x", "wind_y", "wind_z", "tw_ratio", "h_FL", "h_FR", "h_HL", "h_HR"]

    # 1) All-task RMA estimator accuracy (wind + tw_ratio across all 4 tasks)
    env = OdonataResidualEnv(
        cfg, num_envs=128, device=device, history_len=policy.history_len,
        alpha_rl=1.0, sensor_noise=True, randomize_alpha=False,
    )
    env.set_curriculum(1.0)
    obs_a, _ = env.reset(eval_mode=False)

    preds, trues = [], []
    for step in range(250):
        act = policy.act_deterministic(obs_a)
        est = policy.estimate_privileged(obs_a)
        tgt = env.get_privileged_targets()
        if step >= 25:
            preds.append(est.cpu().numpy())
            trues.append(tgt.cpu().numpy())
        obs_a, _, _, _, _ = env.step(act, auto_reset=True)

    P = np.concatenate(preds, axis=0)
    T = np.concatenate(trues, axis=0)

    per_dim: Dict[str, Dict[str, float]] = {}
    for i, nm in enumerate(names):
        rmse = float(np.sqrt(np.mean((P[:, i] - T[:, i]) ** 2)))
        t_var = float(np.var(T[:, i]))
        r2 = 1.0 - (rmse ** 2) / max(t_var, 1e-8)
        per_dim[nm] = {"rmse": round(rmse, 4), "r2": round(r2, 4)}

    # Vertical wind (idx 1) vs lift-to-weight ratio (idx 3) cross-correlation
    c_wy_tw = float(np.corrcoef(P[:, 1], T[:, 3])[0, 1]) if (np.std(P[:, 1]) > 1e-6 and np.std(T[:, 3]) > 1e-6) else 0.0
    c_tw_wy = float(np.corrcoef(P[:, 3], T[:, 1])[0, 1]) if (np.std(P[:, 3]) > 1e-6 and np.std(T[:, 1]) > 1e-6) else 0.0

    # 2) Dedicated Task-3 (Stall+Fault) servo-health R^2, base-gate activation & conflict audit
    env3 = OdonataResidualEnv(
        cfg, num_envs=96, device=device, history_len=policy.history_len,
        alpha_rl=1.0, sensor_noise=True, randomize_alpha=False,
    )
    env3.set_curriculum(1.0)
    obs3, _ = env3.reset(forced_task=3, eval_mode=False)

    p3_h, t3_h = [], []
    pre_gate, post_gate = [], []
    pre_cos, post_cos = [], []

    for step in range(300):
        act = policy.act_deterministic(obs3)
        est = policy.estimate_privileged(obs3)
        tgt = env3.get_privileged_targets()
        obs3, _, _, _, info = env3.step(act, auto_reset=False)

        if step >= 25:
            p3_h.append(est[:, 4:8].cpu().numpy())
            t3_h.append(tgt[:, 4:8].cpu().numpy())

        u_base_w = info["u_base"][:, 2:6]
        du_rl_w = act[:, 2:6] * env3.res_scale[2:6]
        dot = (u_base_w * du_rl_w).sum(dim=-1)
        nb = torch.linalg.norm(u_base_w, dim=-1) + 1e-6
        nr = torch.linalg.norm(du_rl_w, dim=-1) + 1e-6
        cos_sim = (dot / (nb * nr)).cpu().numpy()
        g_val = info["base_gate"].cpu().numpy()
        faulted = env3.fault_applied.cpu().numpy()

        if np.any(~faulted):
            pre_gate.append(g_val[~faulted])
            pre_cos.append(cos_sim[~faulted])
        if np.any(faulted):
            post_gate.append(g_val[faulted])
            post_cos.append(cos_sim[faulted])

    P3 = np.concatenate(p3_h, axis=0)
    T3 = np.concatenate(t3_h, axis=0)
    fault_r2s = []
    for k in range(4):
        mse_k = float(np.mean((P3[:, k] - T3[:, k]) ** 2))
        var_k = float(np.var(T3[:, k]))
        fault_r2s.append(1.0 - mse_k / max(var_k, 1e-8))

    return {
        "per_dim": per_dim,
        "mean_wind_r2": round(float(np.mean([per_dim[k]["r2"] for k in ("wind_x", "wind_y", "wind_z")])), 4),
        "tw_ratio_r2": per_dim["tw_ratio"]["r2"],
        "task3_fault_health_mean_r2": round(float(np.mean(fault_r2s)), 4),
        "task3_fault_health_per_wing_r2": [round(x, 4) for x in fault_r2s],
        "confound_corr_pred_wy_vs_true_tw": round(c_wy_tw, 4),
        "confound_corr_pred_tw_vs_true_wy": round(c_tw_wy, 4),
        "pre_fault_gate_mean": round(float(np.mean(np.concatenate(pre_gate))), 4) if pre_gate else 1.0,
        "post_fault_gate_mean": round(float(np.mean(np.concatenate(post_gate))), 4) if post_gate else 1.0,
        "pre_fault_opposing_pct": round(float(np.mean(np.concatenate(pre_cos) < -0.2) * 100.0), 1) if pre_cos else 0.0,
        "post_fault_opposing_pct": round(float(np.mean(np.concatenate(post_cos) < -0.2) * 100.0), 1) if post_cos else 0.0,
    }


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = load_calibrated_config()
    out_dir = ROOT / "experiments" / "results"
    ckpt_root = ROOT / "experiments" / "checkpoints" / "rma_ablation"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    configs: List[tuple[str, EncoderType, int]] = [
        ("tcn_h8_016s", "tcn", 8),
        ("tcn_h20_040s", "tcn", 20),
        ("gru_h20_040s", "gru", 20),
    ]

    summary: Dict[str, object] = {"device": device, "models": {}}
    num_envs = 2048 if device == "cuda" else 128
    updates = 45 if device == "cuda" else 15

    for name, enc, h_len in configs:
        print(f"\n================ [{name}] encoder={enc}, H={h_len} ({h_len*0.02:.2f}s) ================")
        t0 = time.perf_counter()
        ppo_cfg = PPOConfig(
            seed=42,
            num_envs=num_envs,
            rollout_steps=64,
            total_updates=updates,
            num_epochs=5,
            minibatch_size=8192 if device == "cuda" else 512,
            history_len=h_len,
            encoder_type=enc,
            randomize_alpha=True,
            lr=5.0e-4,
            eval_interval=15,
            device=device,
        )
        trainer = ResidualPPOTrainer(cfg, ppo_cfg)
        run_dir = ckpt_root / name
        tr = trainer.train(save_dir=run_dir, verbose=True)
        pol = load_policy_checkpoint(run_dir / "best_policy.pt", device=device)

        ev = evaluate_policy_across_tasks(cfg, pol, alpha_rl=1.0, num_episodes_per_task=48, device=device, seed=119)
        ev_half = evaluate_policy_across_tasks(cfg, pol, alpha_rl=0.5, num_episodes_per_task=32, device=device, seed=119)
        diag = evaluate_estimator_and_synergy(cfg, pol, device=device)

        mean_ret = round(float(np.mean([ev[tn]["return_mean"] for tn in TASK_NAMES.values()])), 2)
        mean_err = round(float(np.mean([ev[tn]["pos_err_m"] for tn in TASK_NAMES.values()])), 4)
        mean_surv = round(float(np.mean([ev[tn]["survival_rate"] for tn in TASK_NAMES.values()])), 2)
        half_ret = round(float(np.mean([ev_half[tn]["return_mean"] for tn in TASK_NAMES.values()])), 2)

        print(
            f"  SUMMARY [{name}] time={time.perf_counter()-t0:.1f}s | params={tr['actor_params']} | "
            f"ret(1.0)={mean_ret:+.1f} ret(0.5)={half_ret:+.1f} | posErr={mean_err:.3f}m | surv={mean_surv:.1f}% | "
            f"windR2={diag['mean_wind_r2']:+.3f} twR2={diag['tw_ratio_r2']:+.3f} faultR2={diag['task3_fault_health_mean_r2']:+.3f} | "
            f"gate(pre/post)={diag['pre_fault_gate_mean']:.2f}/{diag['post_fault_gate_mean']:.2f}"
        )

        summary["models"][name] = {  # type: ignore[index]
            "encoder": enc,
            "history_len": h_len,
            "window_s": round(h_len * 0.02, 2),
            "actor_params": tr["actor_params"],
            "train_time_s": round(time.perf_counter() - t0, 1),
            "mean_4task_return_alpha1": mean_ret,
            "mean_4task_return_alpha05": half_ret,
            "mean_4task_pos_err_m": mean_err,
            "mean_4task_survival_pct": mean_surv,
            "eval_alpha1": ev,
            "eval_alpha05": ev_half,
            "estimator_and_synergy": diag,
        }

    out_path = out_dir / "rma_window_ablation.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSaved RMA window/encoder ablation ->", out_path)


if __name__ == "__main__":
    main()
