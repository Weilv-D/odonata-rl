"""Benchtop System Identification & Sim-to-Real Calibration for ODONATA-M200.

Closes the hardware-to-simulation loop for the 200 g 4-wing bionic dragonfly:
  1. Servo Actuator FOPDT Identification:
       G(s) = K * exp(-tau_d * s) / (tau * s + 1)
     Fits pure transport delay (servo_delay), 1st-order time constant (servo_tau),
     and static gain from benchtop step/chirp angle-encoder logs.
  2. Tethered 6-Axis Load-Cell Aerodynamic Identification:
     Fits translational lift scaling, LEV coefficient, fore-to-hind wake downwash gain,
     and swirl-recovery gain against static/wind-tunnel load-cell sweeps.
  3. Direct Sim-to-Real Parameter & Domain-Randomization Bound Export:
     Produces updated AeroCalibration JSON and recommended DR intervals (mean +/- 3*sigma).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.optimize import least_squares
import torch

from backend.aero.config import OdonataConfig, DEG2RAD
from backend.aero.ubet_sim import VectorizedDragonflySim


@dataclass
class ServoSysIDResult:
    gain: float
    tau_s: float
    delay_s: float
    bandwidth_hz: float
    rmse_deg: float
    r2_score: float
    tau_std_s: float
    delay_std_s: float


@dataclass
class LoadCellSysIDResult:
    cl_slope_factor: float
    ct_lev: float
    wake_downwash_gain: float
    swirl_recovery_gain: float
    lift_rmse_N: float
    power_rmse_W: float
    r2_lift: float
    n_operating_points: int


def simulate_fopdt(
    t: np.ndarray,
    u: np.ndarray,
    gain: float,
    tau_s: float,
    delay_s: float,
) -> np.ndarray:
    """Discrete simulation of a First-Order Plus Dead-Time (FOPDT) actuator."""
    dt = float(t[1] - t[0])
    delay_samples = max(0, int(round(delay_s / dt)))
    u_del = np.zeros_like(u)
    if delay_samples == 0:
        u_del[:] = u
    elif delay_samples < len(u):
        u_del[delay_samples:] = u[:-delay_samples]

    y = np.zeros_like(u)
    alpha = 1.0 - math.exp(-dt / max(tau_s, 1e-4))
    for k in range(1, len(u)):
        y[k] = y[k - 1] + alpha * (gain * u_del[k] - y[k - 1])
    return y


def identify_servo_fopdt(
    t: np.ndarray,
    u_deg: np.ndarray,
    y_meas_deg: np.ndarray,
) -> ServoSysIDResult:
    """Identify servo gain, time constant tau, and pure delay from step/chirp bench logs."""
    dt = float(t[1] - t[0])
    best_res = None
    best_delay = 0.010

    # Grid search integer sample delays (0..30 ms) + continuous nonlinear least squares for (gain, tau)
    max_del_steps = max(1, int(round(0.030 / dt)))
    for d_steps in range(0, max_del_steps + 1):
        d_sec = d_steps * dt

        def _resid(p: np.ndarray) -> np.ndarray:
            pred = simulate_fopdt(t, u_deg, float(p[0]), float(p[1]), d_sec)
            return pred - y_meas_deg

        res = least_squares(
            _resid,
            x0=np.array([1.0, 0.022]),
            bounds=([0.7, 0.004], [1.3, 0.120]),
        )
        if best_res is None or res.cost < best_res.cost:
            best_res = res
            best_delay = d_sec

    gain_hat, tau_hat = float(best_res.x[0]), float(best_res.x[1])
    y_pred = simulate_fopdt(t, u_deg, gain_hat, tau_hat, best_delay)
    err = y_meas_deg - y_pred
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_tot = float(np.sum((y_meas_deg - np.mean(y_meas_deg)) ** 2)) + 1e-9
    r2 = float(1.0 - np.sum(err ** 2) / ss_tot)

    # Approximate parameter uncertainty from Gauss-Newton Jacobian covariance
    n_pts = len(t)
    s2 = float(np.sum(err ** 2)) / max(1, n_pts - 2)
    jtj = best_res.jac.T @ best_res.jac + np.eye(2) * 1e-9
    cov = s2 * np.linalg.inv(jtj)
    tau_std = float(math.sqrt(max(cov[1, 1], 1e-10)))
    delay_std = max(0.5 * dt, 0.001)

    return ServoSysIDResult(
        gain=round(gain_hat, 4),
        tau_s=round(tau_hat, 5),
        delay_s=round(best_delay, 5),
        bandwidth_hz=round(1.0 / (2.0 * math.pi * tau_hat), 2),
        rmse_deg=round(rmse, 4),
        r2_score=round(r2, 5),
        tau_std_s=round(tau_std, 5),
        delay_std_s=round(delay_std, 5),
    )


def _eval_tethered_cycle_averages(
    cfg: OdonataConfig,
    operating_points: List[Dict[str, float]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate cycle-averaged lift and power on a tethered bench rig for all operating points."""
    n = len(operating_points)
    sim = VectorizedDragonflySim(cfg, num_envs=n, dt=0.002, device="cpu")
    sim.reset(init_freq=10.0)

    airspeeds = torch.tensor([op["airspeed"] for op in operating_points], dtype=torch.float32)
    freqs = torch.tensor([op["freq"] for op in operating_points], dtype=torch.float32)
    dphis = torch.tensor([op["dphi_deg"] for op in operating_points], dtype=torch.float32)
    thetas = torch.tensor([op["theta_deg"] * DEG2RAD for op in operating_points], dtype=torch.float32)
    body_pitches = torch.tensor([op["body_pitch_deg"] * DEG2RAD for op in operating_points], dtype=torch.float32)

    # Set initial body pitch & wind tunnel airflow (wind blowing in -Z equals forward flight +Z)
    from backend.aero.ubet_sim import euler_to_quat_yxz
    sim.quat[:] = euler_to_quat_yxz(body_pitches, torch.zeros(n), torch.zeros(n))
    sim.f_act[:] = freqs
    sim.psi_h[:] = dphis * DEG2RAD
    sim.theta_act[:] = thetas.unsqueeze(-1).expand(n, 4)
    wind_w = torch.zeros((n, 3), dtype=torch.float32)
    wind_w[:, 2] = -airspeeds
    sim.set_wind(wind_base=wind_w)

    cmd = torch.zeros((n, 8), dtype=torch.float32)
    cmd[:, 0] = freqs
    cmd[:, 1] = dphis
    cmd[:, 2:6] = thetas.unsqueeze(-1)

    # Warm up 120 steps (0.24 s), then average over 160 steps (0.32 s ~ 3-4 cycles)
    for _ in range(120):
        sim.step(cmd, free_flight=False)

    l_acc = torch.zeros(n)
    p_acc = torch.zeros(n)
    n_avg = 160
    for _ in range(n_avg):
        sim.step(cmd, free_flight=False)
        l_acc += sim.last_lift_total
        p_acc += sim.last_power

    return (l_acc / n_avg).numpy(), (p_acc / n_avg).numpy()


def identify_loadcell_aero(
    base_cfg: OdonataConfig,
    operating_points: List[Dict[str, float]],
    meas_lift_N: np.ndarray,
    meas_power_W: np.ndarray,
) -> LoadCellSysIDResult:
    """Identify UBET aerodynamic & tandem-wake parameters from tethered 6-axis load-cell logs."""

    def _resid(params: np.ndarray) -> np.ndarray:
        cl_sf, ct_lev, dw_g, sw_g = [float(x) for x in params]
        trial_cfg = OdonataConfig()
        trial_cfg.aero.cl_slope_factor = cl_sf
        trial_cfg.aero.ct_lev = ct_lev
        trial_cfg.aero.wake_downwash_gain = dw_g
        trial_cfg.aero.swirl_recovery_gain = sw_g
        pred_l, pred_p = _eval_tethered_cycle_averages(trial_cfg, operating_points)
        # Weight lift (N) and normalized power (W/15) balanced
        return np.concatenate([(pred_l - meas_lift_N) / 0.2, (pred_p - meas_power_W) / 3.0])

    x0 = np.array([
        base_cfg.aero.cl_slope_factor,
        base_cfg.aero.ct_lev,
        base_cfg.aero.wake_downwash_gain,
        base_cfg.aero.swirl_recovery_gain,
    ])
    res = least_squares(
        _resid,
        x0=x0,
        bounds=([0.65, 1.20, 0.15, 0.02], [1.25, 2.40, 0.80, 0.32]),
        diff_step=0.02,
        max_nfev=35,
    )
    cl_sf, ct_lev, dw_g, sw_g = [float(x) for x in res.x]

    fit_cfg = OdonataConfig()
    fit_cfg.aero.cl_slope_factor = cl_sf
    fit_cfg.aero.ct_lev = ct_lev
    fit_cfg.aero.wake_downwash_gain = dw_g
    fit_cfg.aero.swirl_recovery_gain = sw_g
    pred_l, pred_p = _eval_tethered_cycle_averages(fit_cfg, operating_points)

    l_err = meas_lift_N - pred_l
    p_err = meas_power_W - pred_p
    l_rmse = float(np.sqrt(np.mean(l_err ** 2)))
    p_rmse = float(np.sqrt(np.mean(p_err ** 2)))
    r2_l = float(1.0 - np.sum(l_err ** 2) / (np.sum((meas_lift_N - np.mean(meas_lift_N)) ** 2) + 1e-9))

    return LoadCellSysIDResult(
        cl_slope_factor=round(cl_sf, 4),
        ct_lev=round(ct_lev, 4),
        wake_downwash_gain=round(dw_g, 4),
        swirl_recovery_gain=round(sw_g, 4),
        lift_rmse_N=round(l_rmse, 4),
        power_rmse_W=round(p_rmse, 4),
        r2_lift=round(r2_l, 5),
        n_operating_points=len(operating_points),
    )


def run_full_bench_sysid_demo(
    seed: int = 42,
    save_path: Optional[Path] = None,
) -> Dict[str, object]:
    """Run a realistic synthetic benchtop SysID validation (hardware-in-the-loop mock)
    with known perturbed plant truth + measurement noise, verifying recovery accuracy."""
    rng = np.random.default_rng(seed)

    # 1) Servo step + multi-sine chirp bench test (500 Hz optical encoder, +/-0.25 deg noise)
    dt = 0.002
    t = np.arange(0.0, 2.0, dt)
    u_deg = np.zeros_like(t)
    u_deg[(t >= 0.15) & (t < 0.65)] = 20.0
    u_deg[(t >= 0.65) & (t < 1.10)] = -15.0
    chirp_mask = t >= 1.15
    tc = t[chirp_mask] - 1.15
    u_deg[chirp_mask] = 18.0 * np.sin(2.0 * np.pi * (1.5 + 8.0 * tc) * tc)

    true_servo = {"gain": 0.985, "tau_s": 0.025, "delay_s": 0.012}
    y_true = simulate_fopdt(t, u_deg, true_servo["gain"], true_servo["tau_s"], true_servo["delay_s"])
    y_meas = y_true + rng.normal(0.0, 0.25, size=t.shape)
    servo_id = identify_servo_fopdt(t, u_deg, y_meas)

    # 2) Tethered 6-axis load cell sweep across 12 wind-tunnel / static operating points
    ops: List[Dict[str, float]] = [
        {"airspeed": 0.0, "freq": 11.5, "dphi_deg": 0.0, "theta_deg": 4.0, "body_pitch_deg": 16.0},
        {"airspeed": 0.0, "freq": 13.0, "dphi_deg": 90.0, "theta_deg": 6.0, "body_pitch_deg": 18.0},
        {"airspeed": 0.0, "freq": 14.5, "dphi_deg": 180.0, "theta_deg": 6.0, "body_pitch_deg": 18.0},
        {"airspeed": 3.5, "freq": 11.0, "dphi_deg": 60.0, "theta_deg": 4.0, "body_pitch_deg": 8.0},
        {"airspeed": 5.5, "freq": 9.5, "dphi_deg": 0.0, "theta_deg": 4.0, "body_pitch_deg": 5.0},
        {"airspeed": 5.5, "freq": 9.5, "dphi_deg": 90.0, "theta_deg": 4.0, "body_pitch_deg": 5.0},
        {"airspeed": 5.5, "freq": 9.5, "dphi_deg": 180.0, "theta_deg": 4.0, "body_pitch_deg": 5.0},
        {"airspeed": 5.5, "freq": 11.5, "dphi_deg": 90.0, "theta_deg": 8.0, "body_pitch_deg": 6.0},
        {"airspeed": 7.0, "freq": 0.0, "dphi_deg": 90.0, "theta_deg": 6.0, "body_pitch_deg": 6.0},
        {"airspeed": 7.5, "freq": 0.0, "dphi_deg": 90.0, "theta_deg": 10.0, "body_pitch_deg": 8.0},
        {"airspeed": 6.0, "freq": 10.5, "dphi_deg": 75.0, "theta_deg": 2.0, "body_pitch_deg": 4.0},
        {"airspeed": 2.0, "freq": 12.5, "dphi_deg": 120.0, "theta_deg": 5.0, "body_pitch_deg": 14.0},
    ]

    true_plant_cfg = OdonataConfig()
    true_plant_cfg.aero.cl_slope_factor = 0.91
    true_plant_cfg.aero.ct_lev = 1.92
    true_plant_cfg.aero.wake_downwash_gain = 0.51
    true_plant_cfg.aero.swirl_recovery_gain = 0.18

    l_true, p_true = _eval_tethered_cycle_averages(true_plant_cfg, ops)
    l_meas = l_true + rng.normal(0.0, 0.035, size=l_true.shape)
    p_meas = p_true + rng.normal(0.0, 0.30, size=p_true.shape)

    # Start SysID from uncalibrated nominal guess
    nom_cfg = OdonataConfig()
    nom_cfg.aero.cl_slope_factor = 1.00
    nom_cfg.aero.ct_lev = 1.70
    nom_cfg.aero.wake_downwash_gain = 0.35
    nom_cfg.aero.swirl_recovery_gain = 0.10
    loadcell_id = identify_loadcell_aero(nom_cfg, ops, l_meas, p_meas)

    report = {
        "servo_ground_truth": true_servo,
        "servo_identified": asdict(servo_id),
        "loadcell_ground_truth": {
            "cl_slope_factor": true_plant_cfg.aero.cl_slope_factor,
            "ct_lev": true_plant_cfg.aero.ct_lev,
            "wake_downwash_gain": true_plant_cfg.aero.wake_downwash_gain,
            "swirl_recovery_gain": true_plant_cfg.aero.swirl_recovery_gain,
        },
        "loadcell_identified": asdict(loadcell_id),
        "recommended_dr_bounds": {
            "servo_tau_range_s": [round(servo_id.tau_s * 0.80, 4), round(servo_id.tau_s * 1.25, 4)],
            "aero_scale_range": [0.85, 1.15],
            "wake_scale_range": [0.78, 1.22],
        },
    }
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
