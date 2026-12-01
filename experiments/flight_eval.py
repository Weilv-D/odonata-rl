"""Vectorized flight evaluation shared by the base acceptance and the data-collection scripts.

Every evaluation runs N episodes per task in one batch (4 tasks x N environments), in either the
benchmark setting (full domain randomization, task wind, sensor noise; the setting of
evaluate_policy_across_tasks in backend/rl/ppo.py) or the nominal no-wind setting (nominal plant,
all wind removed).

Per task it returns survival with a Clopper-Pearson interval, time-averaged 3D position error,
return, aerodynamic power and stall ratio, hardware feasibility metrics (wing-servo slew rate RMS,
servo saturation %, T1 glide actual flapping frequency), and residual/estimator diagnostics.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Dict, Optional, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.aero.config import OdonataConfig, RAD2DEG
from backend.rl.env import TASK_ENVELOPE_TRANS, TASK_NAMES, TASK_STALL_FAULT, OdonataResidualEnv
from backend.rl.ppo import AsymmetricResidualActorCritic

TASK_IDS = tuple(TASK_NAMES.keys())


def load_calibrated_config() -> OdonataConfig:
    """Default plant with the UVLM / SysID-calibrated aerodynamic and actuator parameters applied."""
    cfg = OdonataConfig()
    cal_path = ROOT / "experiments" / "results" / "calibrated_aero.json"
    if cal_path.exists():
        for k, v in json.loads(cal_path.read_text(encoding="utf-8")).items():
            if hasattr(cfg.aero, k):
                setattr(cfg.aero, k, float(v))
    return cfg


def clopper_pearson(successes: int, trials: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Exact binomial confidence interval (Clopper-Pearson) for a proportion."""
    from scipy import stats

    lo = 0.0 if successes == 0 else float(stats.beta.ppf(alpha / 2.0, successes, trials - successes + 1))
    hi = 1.0 if successes == trials else float(stats.beta.ppf(1.0 - alpha / 2.0, successes + 1, trials - successes))
    return lo, hi


@torch.no_grad()
def evaluate_tasks(
    cfg: OdonataConfig,
    policy: Optional[AsymmetricResidualActorCritic] = None,
    alpha_rl: float = 0.0,
    n_episodes: int = 200,
    seed: int = 999,
    device: str = "cuda",
    nominal: bool = False,
    sensor_noise: bool = True,
    switch_back: Optional[Dict[int, float]] = None,
    alpha_after: float = 0.0,
    keep_traces: bool = False,
) -> Tuple[Dict[str, Dict[str, object]], Dict[str, Dict[str, np.ndarray]]]:
    """Run `n_episodes` episodes of each of the 4 tasks and summarize them.

    Args:
        policy: residual policy, or None for the classical base alone.
        alpha_rl: residual weight at episode start (0 = base alone).
        nominal: True = nominal plant with no wind (eval_mode reset, wind removed).
        sensor_noise: onboard readout noise on / off.
        switch_back: {task_id: switch time [s]} at which alpha steps to `alpha_after` for that task.
        keep_traces: also return per-step traces (position error, altitude error, angular-rate norm,
            gate) for the trajectory figures and the switch-back transient analysis.

    Returns:
        (summary, traces): per-task scalar metrics, and per-task (T, n_episodes) trace arrays.
    """
    dev = torch.device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_per, n_tot = n_episodes, 4 * n_episodes
    hist_len = policy.history_len if policy is not None else 20
    base_mode = policy.base_mode if policy is not None else "residual"
    env = OdonataResidualEnv(
        cfg, num_envs=n_tot, device=dev, history_len=hist_len, alpha_rl=alpha_rl,
        sensor_noise=sensor_noise, randomize_alpha=False, base_mode=base_mode,
    )
    env.set_curriculum(1.0)
    slices = {}
    for tid in TASK_IDS:
        sl = torch.arange(tid * n_per, (tid + 1) * n_per, device=dev)
        slices[tid] = sl
        env.reset(env_ids=sl, forced_task=tid, eval_mode=nominal)
        if nominal:
            env.sim.set_wind(wind_base=torch.zeros((n_per, 3), device=dev), turb_sigma=torch.zeros(n_per, device=dev), env_ids=sl)
            env.gust_start_t[sl] = 999.0
            env.gust_vec[sl] = 0.0
    if not nominal:
        # Benchmark Hover+Gust: the discrete 1-cos gust starts at 2.0 s in every episode
        env.gust_start_t[:n_per] = 2.0
        env.gust_dur_t[:n_per] = 1.6
    obs_a, _ = env._get_obs(env._compute_goal())

    steps = env.max_steps
    dt = env.control_dt
    alive = torch.ones(n_tot, dtype=torch.bool, device=dev)
    crashed_ever = torch.zeros(n_tot, dtype=torch.bool, device=dev)
    ep_ret = torch.zeros(n_tot, device=dev)
    steps_alive = torch.zeros(n_tot, device=dev)
    err_sum = torch.zeros(n_tot, device=dev)
    err_sq_sum = torch.zeros(n_tot, device=dev)
    alt_err_abs_sum = torch.zeros(n_tot, device=dev)
    vel_err_sum = torch.zeros(n_tot, device=dev)
    power_sum = torch.zeros(n_tot, device=dev)
    stall_sum = torch.zeros(n_tot, device=dev)
    rate_sq_sum = torch.zeros(n_tot, device=dev)
    pre_n = torch.zeros(n_tot, device=dev)
    post_n = torch.zeros(n_tot, device=dev)
    rate_pre = torch.zeros(n_tot, device=dev)
    rate_post = torch.zeros(n_tot, device=dev)
    # Hardware feasibility accumulators: wing-root servo slew rate RMS, saturation %, glide f_act
    prev_u_wing: Optional[torch.Tensor] = None
    slew_sq_sum = torch.zeros(n_tot, device=dev)
    slew_n = torch.zeros(n_tot, device=dev)
    sat_sum = torch.zeros(n_tot, device=dev)
    glide_f_act_sum = torch.zeros(n_tot, device=dev)
    glide_f_cmd_sum = torch.zeros(n_tot, device=dev)
    glide_n = torch.zeros(n_tot, device=dev)
    sat_thresh = 0.98 * cfg.pitch_servo_max
    # Residual / base-feedback diagnostics
    res_abs = torch.zeros((n_tot, 8), device=dev)
    fb_abs = torch.zeros((n_tot, 8), device=dev)
    dot_sum = torch.zeros(n_tot, device=dev)
    norm_prod = torch.zeros(n_tot, device=dev)
    opposite = torch.zeros(n_tot, device=dev)
    diag_n = torch.zeros(n_tot, device=dev)
    # Estimator-head accuracy accumulators (target y, prediction yh)
    has_policy = policy is not None
    est_n = torch.zeros(n_tot, device=dev)
    s_y = torch.zeros((n_tot, 8), device=dev)
    s_yh = torch.zeros((n_tot, 8), device=dev)
    s_yy = torch.zeros((n_tot, 8), device=dev)
    s_yhyh = torch.zeros((n_tot, 8), device=dev)
    s_yyh = torch.zeros((n_tot, 8), device=dev)
    switch_back = switch_back or {}
    switched = torch.zeros(4, dtype=torch.bool)
    final_err_sum = torch.zeros(n_tot, device=dev)
    final_err_n = torch.zeros(n_tot, device=dev)
    final_from = steps - int(round(2.0 / dt))
    pol_active = has_policy and alpha_rl > 1e-6

    tr_err = np.zeros((steps, n_tot), dtype=np.float32) if keep_traces else None
    tr_alt = np.zeros((steps, n_tot), dtype=np.float32) if keep_traces else None
    tr_rate = np.zeros((steps, n_tot), dtype=np.float32) if keep_traces else None

    for k in range(steps):
        t_now = k * dt
        for tid, t_sw in switch_back.items():
            if (not switched[tid]) and t_now >= t_sw - 1e-6:
                env.alpha_rl_env[slices[tid]] = alpha_after
                switched[tid] = True
                pol_active = has_policy and float(env.alpha_rl_env.max().item()) > 1e-6
        goal_now = env._compute_goal()
        if pol_active:
            act = policy.act_deterministic(obs_a)
            est = policy.estimate_privileged(obs_a)
            tgt = env.get_privileged_targets()
        else:
            act = torch.zeros((n_tot, env.action_dim), device=dev)
        obs_a, _, rew, done, info = env.step(act, auto_reset=False)

        m = alive.float()
        ep_ret += rew * m
        steps_alive += m
        err = info["pos_err"]
        err_sum += err * m
        err_sq_sum += err * err * m
        alt_err = goal_now.target_pos[:, 1] - env.sim.pos[:, 1]
        alt_err_abs_sum += alt_err.abs() * m
        vel_err_sum += info["vel_err"] * m
        power_sum += info["power_W"] * m
        stall_sum += info["stall_ratio"] * m
        rate_sq = (env.sim.omega * env.sim.omega).sum(dim=-1)
        rate_sq_sum += rate_sq * m

        # Hardware feasibility: wing-root servo slew rate & saturation + T1 glide f_act
        u_wing = info["u_total"][:, 2:6]
        if prev_u_wing is not None:
            du_deg_s = (u_wing - prev_u_wing) * (RAD2DEG / dt)
            slew_sq_sum += (du_deg_s * du_deg_s).mean(dim=-1) * m
            slew_n += m
        prev_u_wing = u_wing.clone()
        sat_sum += (u_wing.abs() >= sat_thresh).float().mean(dim=-1) * m
        in_glide_win = alive & (goal_now.glide_flag > 0.5)
        if torch.any(in_glide_win):
            gm = in_glide_win.float()
            glide_f_act_sum += env.sim.f_act * gm
            glide_f_cmd_sum += info["u_total"][:, 0] * gm
            glide_n += gm

        if k >= final_from:
            final_err_sum += err * m
            final_err_n += m
        # Fault-relative windows for Stall+Fault (exact pre-fault vs post-fault via fault_applied)
        pre = alive & (~env.fault_applied)
        post = alive & env.fault_applied
        pre_n += pre.float()
        post_n += post.float()
        rate_pre += rate_sq.sqrt() * pre.float()
        rate_post += rate_sq.sqrt() * post.float()

        if has_policy:
            mu = m.unsqueeze(-1)
            res = env.alpha_rl_env.unsqueeze(-1) * (env.prev_res_action * env.res_scale)
            base_trim = env.base_ctrl.last_trim if (base_mode == "residual" and env.base_ctrl.last_trim is not None) else torch.zeros_like(info["u_base"])
            fb = info["u_base"][:, 2:8] - base_trim[:, 2:8]
            res_abs[:, 2:8] += res.abs()[:, 2:8] * mu
            res_abs[:, 0:2] += res[:, 0:2].abs() * mu
            fb_abs[:, 2:8] += fb.abs() * mu
            dot = (res[:, 2:8] * fb).sum(dim=-1)
            prod = res[:, 2:8].norm(dim=-1) * fb.norm(dim=-1)
            has = prod > 1e-9
            dot_sum += dot * m
            norm_prod += prod * m
            opposite += ((dot < 0) & has).float() * m
            diag_n += has.float() * m
            if pol_active and k >= 20:
                est_n += m
                s_y += tgt * mu
                s_yh += est * mu
                s_yy += tgt * tgt * mu
                s_yhyh += est * est * mu
                s_yyh += tgt * est * mu
        if keep_traces:
            tr_err[k] = err.cpu().numpy()
            tr_alt[k] = alt_err.cpu().numpy()
            tr_rate[k] = rate_sq.sqrt().cpu().numpy()
        crashed_ever |= info["crashed"] & alive
        alive &= ~done
        if not torch.any(alive):
            break

    def mean_of(x: torch.Tensor, sl: slice) -> float:
        return float(x[sl].mean().item())

    summary: Dict[str, Dict[str, object]] = {}
    traces: Dict[str, Dict[str, np.ndarray]] = {}
    denom = torch.clamp(steps_alive, min=1.0)
    ep_mean_err = err_sum / denom
    ep_slew_rms = (slew_sq_sum / torch.clamp(slew_n, min=1.0)).sqrt()
    for tid, tname in TASK_NAMES.items():
        sl = slice(tid * n_per, (tid + 1) * n_per)
        s0, s1 = tid * n_per, (tid + 1) * n_per
        survived = int((~crashed_ever[s0:s1]).sum().item())
        lo, hi = clopper_pearson(survived, n_per)
        rec: Dict[str, object] = {
            "episodes": n_per,
            "survived": survived,
            "survival_rate": round(survived / n_per * 100.0, 2),
            "survival_ci95_pct": [round(lo * 100.0, 2), round(hi * 100.0, 2)],
            "pos_err_m": round(mean_of(ep_mean_err, sl), 4),
            "pos_err_std_m": round(float(ep_mean_err[sl].std().item()), 4),
            "pos_err_p95_m": round(float(np.percentile(ep_mean_err[s0:s1].cpu().numpy(), 95)), 4),
            "pos_err_max_m": round(float(ep_mean_err[s0:s1].max().item()), 4),
            "pos_rmse_m": round(float((err_sq_sum[s0:s1] / denom[s0:s1]).sqrt().mean().item()), 4),
            "final_pos_err_m": round(float((final_err_sum[s0:s1] / torch.clamp(final_err_n[s0:s1], min=1.0)).mean().item()), 4),
            "alt_err_abs_m": round(mean_of(alt_err_abs_sum / denom, sl), 4),
            "vel_err_mps": round(mean_of(vel_err_sum / denom, sl), 4),
            "return_mean": round(mean_of(ep_ret, sl), 3),
            "return_std": round(float(ep_ret[sl].std().item()), 3),
            "power_W": round(mean_of(power_sum / denom, sl), 3),
            "stall_pct": round(mean_of(stall_sum / denom, sl) * 100.0, 2),
            "mean_rate_rad_s": round(float((rate_sq_sum[s0:s1] / denom[s0:s1]).sqrt().mean().item()), 3),
            "wing_servo_slew_rms_deg_s": round(float(ep_slew_rms[s0:s1].mean().item()), 1),
            "wing_servo_sat_pct": round(float((sat_sum[s0:s1] / denom[s0:s1]).mean().item() * 100.0), 2),
            "steps_alive_mean": round(mean_of(steps_alive, sl), 1),
        }
        if tid == TASK_ENVELOPE_TRANS:
            gn = glide_n[s0:s1]
            has_g = gn > 0.5
            if torch.any(has_g):
                rec["glide_mean_f_act_hz"] = round(float((glide_f_act_sum[s0:s1][has_g] / gn[has_g]).mean().item()), 3)
                rec["glide_mean_f_cmd_hz"] = round(float((glide_f_cmd_sum[s0:s1][has_g] / gn[has_g]).mean().item()), 3)
        if tid == TASK_STALL_FAULT:
            rec["rate_norm_pre_fault"] = round(float((rate_pre[s0:s1] / torch.clamp(pre_n[s0:s1], min=1.0)).mean().item()), 3)
            rec["rate_norm_post_fault"] = round(float((rate_post[s0:s1] / torch.clamp(post_n[s0:s1], min=1.0)).mean().item()), 3)
        summary[tname] = rec
        if keep_traces:
            traces[tname] = {
                "pos_err": tr_err[:, s0:s1], "alt_err": tr_alt[:, s0:s1],
                "rate_norm": tr_rate[:, s0:s1],
            }

    if has_policy:
        res_m = (res_abs / torch.clamp(steps_alive, min=1.0).unsqueeze(-1)).cpu().numpy()
        fb_m = (fb_abs / torch.clamp(steps_alive, min=1.0).unsqueeze(-1)).cpu().numpy()
        cos = (dot_sum / torch.clamp(norm_prod, min=1e-12)).cpu().numpy()
        opp = (opposite / torch.clamp(diag_n, min=1.0)).cpu().numpy()
        est_acc = _estimator_accuracy(est_n, s_y, s_yh, s_yy, s_yhyh, s_yyh, n_per)
        for tid, tname in TASK_NAMES.items():
            s0, s1 = tid * n_per, (tid + 1) * n_per
            rec = summary[tname]
            rec["residual_abs_mean"] = [round(float(v), 5) for v in res_m[s0:s1].mean(axis=0)]
            rec["residual_abs_std"] = [round(float(v), 5) for v in res_m[s0:s1].std(axis=0)]
            rec["base_feedback_abs_mean"] = [round(float(v), 5) for v in fb_m[s0:s1].mean(axis=0)[2:8]]
            ratio = res_m[s0:s1, 2:8].sum(axis=0) / np.maximum(fb_m[s0:s1, 2:8].sum(axis=0), 1e-12)
            rec["residual_share_of_base_feedback"] = [round(float(v), 4) for v in ratio]
            rec["residual_base_direction_cosine"] = round(float(cos[s0:s1].mean()), 4)
            rec["residual_opposite_step_fraction"] = round(float(opp[s0:s1].mean()), 4)
            rec["estimator"] = est_acc[tid]
    return summary, traces


ESTIMATOR_NAMES = ("wind_x", "wind_y", "wind_z", "lift_to_weight", "health_FL", "health_FR", "health_HL", "health_HR")


def _estimator_accuracy(est_n, s_y, s_yh, s_yy, s_yhyh, s_yyh, n_per: int) -> list:
    """Pooled R^2 and RMSE of the 8 estimator outputs per task, from the accumulated sums."""
    out = []
    for tid in TASK_IDS:
        s0, s1 = tid * n_per, (tid + 1) * n_per
        n = est_n[s0:s1].sum()
        if float(n.item()) < 1.0:
            out.append({})
            continue
        sy, sh = s_y[s0:s1].sum(0), s_yh[s0:s1].sum(0)
        sse = s_yy[s0:s1].sum(0) + s_yhyh[s0:s1].sum(0) - 2.0 * s_yyh[s0:s1].sum(0)
        sst = s_yy[s0:s1].sum(0) - sy * sy / n
        mse = sse / n
        r2 = 1.0 - sse / torch.clamp(sst, min=1e-9)
        out.append({
            nm: {"r2": round(float(r2[i].item()), 4), "rmse": round(float(mse[i].sqrt().item()), 5)}
            for i, nm in enumerate(ESTIMATOR_NAMES)
        })
    return out


def measure_throughput(cfg: OdonataConfig, num_envs: int = 4096, sim_steps: int = 100, device: str = "cuda") -> Dict[str, float]:
    """GPU throughput: RL steps/s of the vectorized simulator alone at `num_envs` parallel environments."""
    dev = torch.device(device)
    torch.manual_seed(999)
    env = OdonataResidualEnv(cfg, num_envs=num_envs, device=dev, alpha_rl=1.0, sensor_noise=True)
    env.reset()
    act = torch.zeros((num_envs, env.action_dim), device=dev)
    for _ in range(10):
        env.step(act)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    import time

    t0 = time.perf_counter()
    for _ in range(sim_steps):
        env.step(act)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return {
        "num_envs": num_envs,
        "rl_steps_per_s": round(num_envs * sim_steps / dt, 1),
        "physics_steps_per_s": round(num_envs * sim_steps * env.substeps / dt, 1),
        "wall_s": round(dt, 2),
    }


def measure_training_throughput(
    cfg: OdonataConfig, num_envs: int = 4096, rollout_steps: int = 64, updates: int = 6, device: str = "cuda"
) -> Dict[str, float]:
    """RL steps/s of the full training loop (rollout + PPO update) at `num_envs` environments."""
    from backend.rl.ppo import PPOConfig, ResidualPPOTrainer

    torch.manual_seed(42)
    ppo_cfg = PPOConfig(
        seed=42, num_envs=num_envs, rollout_steps=rollout_steps, total_updates=updates,
        num_epochs=5, minibatch_size=8192, history_len=20, encoder_type="gru",
        randomize_alpha=True, device=device,
    )
    history = ResidualPPOTrainer(cfg, ppo_cfg).train(save_dir=None, verbose=False)["history"]
    return {
        "num_envs": num_envs,
        "rollout_steps": rollout_steps,
        "updates": updates,
        "rl_steps_per_s": round(float(history[-1]["fps"]), 1),
        "physics_steps_per_s": round(float(history[-1]["fps"]) * 10, 1),
    }
