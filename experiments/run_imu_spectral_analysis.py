"""Measure 500 Hz raw IMU above-25 Hz Nyquist spectral energy and 12 Hz Butterworth anti-aliasing attenuation.

Runs the 500 Hz UBET plant under closed-loop hovering and cruising, logs raw body angular velocity
`omega` and onboard 2nd-order Butterworth filtered `imu_omega_filt` (fc = 12.0 Hz) at 500 Hz, and
computes:
  - Total PSD energy above the 25 Hz Nyquist frequency of the 50 Hz RL control loop
  - Residual >25 Hz energy fraction after the 12 Hz 2nd-order Butterworth filter
  - Exact >25 Hz power & RMS attenuation factors (and dB reduction)
  - Fundamental flapping-band (10-16 Hz) and 2nd-harmonic (22-34 Hz) attenuation

Writes experiments/results/imu_spectral_analysis.json.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.rl.env import OdonataResidualEnv
from experiments.flight_eval import load_calibrated_config

OUT_PATH = ROOT / "experiments" / "results" / "imu_spectral_analysis.json"


@torch.no_grad()
def collect_500hz_imu(cfg, task_id: int, duration_s: float = 8.0, warmup_s: float = 2.0) -> dict:
    torch.manual_seed(999)
    env = OdonataResidualEnv(cfg, num_envs=4, device="cpu", alpha_rl=0.0, sensor_noise=False)
    env.set_curriculum(1.0)
    env.reset(forced_task=task_id, eval_mode=True)
    env.sim.set_wind(wind_base=torch.zeros((4, 3)), turb_sigma=torch.zeros(4))
    env.gust_start_t[:] = 999.0
    env.gust_vec[:] = 0.0

    fs = 1.0 / env.physics_dt  # 500 Hz
    n_rl = int(round(duration_s / env.control_dt))
    zero_a = torch.zeros((4, env.action_dim))
    raw_list, filt_list, freq_list = [], [], []
    for _ in range(n_rl):
        goal, u_total, u_base, res_c, g_base = env.begin_control_step(zero_a)
        p_acc = torch.zeros(4)
        s_acc = torch.zeros(4)
        for _ in range(env.substeps):
            env.sim.step(u_total, free_flight=True)
            raw_list.append(env.sim.omega.numpy().copy())
            filt_list.append(env.sim.imu_omega_filt.numpy().copy())
            freq_list.append(env.sim.f_act.numpy().copy())
            p_acc += env.sim.last_power
            s_acc += env.sim.last_stall_ratio
        env.finish_control_step(goal, u_total, u_base, res_c, p_acc / env.substeps, s_acc / env.substeps, g_base, auto_reset=False)

    k0 = int(round(warmup_s * fs))
    raw = np.stack(raw_list[k0:], axis=0)   # (T, B, 3)
    filt = np.stack(filt_list[k0:], axis=0)
    f_act = np.stack(freq_list[k0:], axis=0)
    T = raw.shape[0]
    win = np.hanning(T)[:, None, None]
    raw_dm = (raw - raw.mean(axis=0, keepdims=True)) * win
    filt_dm = (filt - filt.mean(axis=0, keepdims=True)) * win
    freqs = np.fft.rfftfreq(T, d=1.0 / fs)
    psd_raw = (np.abs(np.fft.rfft(raw_dm, axis=0)) ** 2).sum(axis=2).mean(axis=1)
    psd_filt = (np.abs(np.fft.rfft(filt_dm, axis=0)) ** 2).sum(axis=2).mean(axis=1)

    tot_raw = float(psd_raw.sum())
    tot_filt = float(psd_filt.sum())
    m_gt25 = freqs > 25.0
    m_f1 = (freqs >= 8.0) & (freqs <= 16.5)
    m_f2 = (freqs >= 20.0) & (freqs <= 35.0)
    e_raw_gt25 = float(psd_raw[m_gt25].sum())
    e_filt_gt25 = float(psd_filt[m_gt25].sum())

    raw_frac_gt25 = e_raw_gt25 / max(tot_raw, 1e-12)
    filt_frac_gt25_of_filt = e_filt_gt25 / max(tot_filt, 1e-12)
    filt_frac_gt25_of_raw = e_filt_gt25 / max(tot_raw, 1e-12)
    atten_power_gt25 = e_raw_gt25 / max(e_filt_gt25, 1e-12)
    atten_rms_gt25 = float(np.sqrt(atten_power_gt25))
    atten_db_gt25 = float(10.0 * np.log10(max(atten_power_gt25, 1e-12)))

    return {
        "sampling_hz": fs,
        "nyquist_control_hz": 25.0,
        "lpf_cutoff_hz": 12.0,
        "lpf_order": 2,
        "n_samples": T,
        "mean_flap_freq_hz": round(float(f_act.mean()), 2),
        "raw_rms_rad_s": round(float(np.sqrt(np.mean(raw ** 2))), 4),
        "filt_rms_rad_s": round(float(np.sqrt(np.mean(filt ** 2))), 4),
        "raw_above_25hz_energy_pct": round(raw_frac_gt25 * 100.0, 2),
        "filt_above_25hz_energy_pct_of_filtered": round(filt_frac_gt25_of_filt * 100.0, 3),
        "filt_above_25hz_energy_pct_of_raw": round(filt_frac_gt25_of_raw * 100.0, 3),
        "above_25hz_power_attenuation_factor": round(atten_power_gt25, 2),
        "above_25hz_rms_attenuation_factor": round(atten_rms_gt25, 2),
        "above_25hz_attenuation_db": round(atten_db_gt25, 2),
        "band_8_16p5hz_power_attenuation_factor": round(float(psd_raw[m_f1].sum() / max(psd_filt[m_f1].sum(), 1e-12)), 2),
        "band_20_35hz_power_attenuation_factor": round(float(psd_raw[m_f2].sum() / max(psd_filt[m_f2].sum(), 1e-12)), 2),
    }


def main() -> None:
    cfg = load_calibrated_config()
    hover = collect_500hz_imu(cfg, task_id=0)
    envelope = collect_500hz_imu(cfg, task_id=1)
    agile = collect_500hz_imu(cfg, task_id=2)
    out = {
        "hover_nominal": hover,
        "envelope_nominal": envelope,
        "agile_nominal": agile,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
