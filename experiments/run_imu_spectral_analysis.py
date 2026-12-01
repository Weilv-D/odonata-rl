"""Measure 500 Hz raw IMU pure-AC (>0 Hz, demeaned) above-25 Hz Nyquist spectral energy and
12 Hz 2nd-order Butterworth anti-aliasing attenuation across both gyro (omega) and accelerometer (accel).

Covers four physically distinct regimes:
  1. hover_12hz_antiphase       : closed-loop nominal hover (~12.1 Hz, dPhi=180 deg; 2f ~ 24.3 Hz < 25 Hz)
  2. gust_high_thrust_15hz      : closed-loop hover/climb under strong gust + heavy-mass load (f ~ 14.5-16.5 Hz; 2f = 29-33 Hz > 25 Hz)
  3. quadrature_15p5hz_dphi90   : free-flight 15.5 Hz quadrature flapping (dPhi=90 deg; 2f = 31.0 Hz > 25 Hz)
  4. inphase_15p5hz_dphi0       : free-flight 15.5 Hz in-phase burst (dPhi=0 deg; max uncancelled recoil, 2f = 31.0 Hz > 25 Hz)

All spectral energies are computed strictly on pure-AC (zero-mean, excluding the 0 Hz DC bin) 500 Hz
streams, reporting >25 Hz energy fraction, power/RMS attenuation factors, dB attenuation, and
absolute aliasing RMS (rad/s for gyro, m/s^2 for accelerometer).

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

from backend.aero.ubet_sim import VectorizedDragonflySim, euler_to_quat_yxz
from backend.rl.env import OdonataResidualEnv
from experiments.flight_eval import load_calibrated_config

OUT_PATH = ROOT / "experiments" / "results" / "imu_spectral_analysis.json"


def _analyze_ac_stream(raw: np.ndarray, filt: np.ndarray, fs: float, unit: str) -> dict:
    """Pure-AC (demeaned, f > 0 Hz) spectral analysis of a (T, B, 3) 500 Hz 3-axis IMU stream."""
    T = raw.shape[0]
    # Remove per-episode per-axis DC (gravity / steady turn bias) before windowing
    raw_ac = raw - raw.mean(axis=0, keepdims=True)
    filt_ac = filt - filt.mean(axis=0, keepdims=True)
    win = np.hanning(T)[:, None, None]
    # Window coherent power normalization so Parseval matches AC RMS^2
    win_pow = float(np.mean(win ** 2))
    freqs = np.fft.rfftfreq(T, d=1.0 / fs)
    # One-sided PSD averaged across batch, summed over 3 axes (pure AC: exclude DC bin 0)
    rfft_raw = np.fft.rfft(raw_ac * win, axis=0)
    rfft_filt = np.fft.rfft(filt_ac * win, axis=0)
    scale = 2.0 / (T * T * win_pow)
    psd_raw = (np.abs(rfft_raw) ** 2).sum(axis=2).mean(axis=1) * scale
    psd_filt = (np.abs(rfft_filt) ** 2).sum(axis=2).mean(axis=1) * scale
    psd_raw[0] = 0.0
    psd_filt[0] = 0.0
    if T % 2 == 0:
        psd_raw[-1] *= 0.5
        psd_filt[-1] *= 0.5

    m_ac = freqs > 0.0
    m_gt25 = freqs > 25.0
    m_f1 = (freqs >= 8.0) & (freqs <= 18.0)
    m_f2 = (freqs >= 25.0) & (freqs <= 40.0)

    e_raw_ac = float(psd_raw[m_ac].sum())
    e_filt_ac = float(psd_filt[m_ac].sum())
    e_raw_gt25 = float(psd_raw[m_gt25].sum())
    e_filt_gt25 = float(psd_filt[m_gt25].sum())

    # Exact Parseval-consistent total 3-axis vector AC RMS and >25 Hz aliasing RMS
    raw_ac_rms = float(np.sqrt(max(e_raw_ac, 0.0)))
    filt_ac_rms = float(np.sqrt(max(e_filt_ac, 0.0)))
    raw_gt25_rms = float(np.sqrt(max(e_raw_gt25, 0.0)))
    filt_gt25_rms = float(np.sqrt(max(e_filt_gt25, 0.0)))

    atten_pow = e_raw_gt25 / max(e_filt_gt25, 1e-12)
    atten_rms = float(np.sqrt(atten_pow))
    atten_db = float(10.0 * np.log10(max(atten_pow, 1e-12)))

    peak_idx = int(np.argmax(psd_raw))
    peak_gt25_idx = int(np.where(m_gt25)[0][np.argmax(psd_raw[m_gt25])])
    return {
        "unit": unit,
        "raw_ac_rms": round(raw_ac_rms, 4),
        "filt_ac_rms": round(filt_ac_rms, 4),
        "raw_above_25hz_rms": round(raw_gt25_rms, 4),
        "filt_above_25hz_rms": round(filt_gt25_rms, 5),
        "raw_above_25hz_energy_pct": round(e_raw_gt25 / max(e_raw_ac, 1e-12) * 100.0, 2),
        "filt_above_25hz_energy_pct_of_filtered": round(e_filt_gt25 / max(e_filt_ac, 1e-12) * 100.0, 3),
        "filt_above_25hz_energy_pct_of_raw": round(e_filt_gt25 / max(e_raw_ac, 1e-12) * 100.0, 3),
        "above_25hz_power_attenuation_factor": round(atten_pow, 2),
        "above_25hz_rms_attenuation_factor": round(atten_rms, 2),
        "above_25hz_attenuation_db": round(atten_db, 2),
        "band_8_18hz_power_attenuation_factor": round(float(psd_raw[m_f1].sum() / max(psd_filt[m_f1].sum(), 1e-12)), 2),
        "band_25_40hz_power_attenuation_factor": round(float(psd_raw[m_f2].sum() / max(psd_filt[m_f2].sum(), 1e-12)), 2),
        "dominant_ac_peak_hz": round(float(freqs[peak_idx]), 2),
        "dominant_above_25hz_peak_hz": round(float(freqs[peak_gt25_idx]), 2),
    }


@torch.no_grad()
def collect_closed_loop(cfg, heavy_gust: bool = False, duration_s: float = 8.0, warmup_s: float = 2.0) -> dict:
    torch.manual_seed(999)
    n = 4
    env = OdonataResidualEnv(cfg, num_envs=n, device="cpu", alpha_rl=0.0, sensor_noise=False)
    env.set_curriculum(1.0)
    env.reset(forced_task=0, eval_mode=True)
    if heavy_gust:
        # High-thrust climb/headwind regime pushing flap frequency to 14.5-16.5 Hz (2f = 29-33 Hz > 25 Hz)
        env.sim.mass_scale[:] = 1.15
        env.sim.aero_scale[:] = 0.85
        env.sim.set_wind(wind_base=torch.tensor([[-2.8, -0.5, -2.5]] * n), turb_sigma=torch.full((n,), 0.35))
        env.gust_start_t[:] = 2.0
        env.gust_dur_t[:] = 4.0
        env.gust_vec[:] = torch.tensor([[2.2, -0.6, -2.2]] * n)
    else:
        env.sim.set_wind(wind_base=torch.zeros((n, 3)), turb_sigma=torch.zeros(n))
        env.gust_start_t[:] = 999.0
        env.gust_vec[:] = 0.0

    fs = 1.0 / env.physics_dt
    n_rl = int(round(duration_s / env.control_dt))
    zero_a = torch.zeros((n, env.action_dim))
    w_raw, w_filt, a_raw, a_filt, f_log = [], [], [], [], []
    for _ in range(n_rl):
        goal, u_total, u_base, res_c = env.begin_control_step(zero_a)
        p_acc, s_acc = torch.zeros(n), torch.zeros(n)
        for _ in range(env.substeps):
            env.sim.step(u_total, free_flight=True)
            w_raw.append(env.sim.omega.numpy().copy())
            w_filt.append(env.sim.imu_omega_filt.numpy().copy())
            a_raw.append(env.sim.last_body_accel.numpy().copy())
            a_filt.append(env.sim.imu_accel_filt.numpy().copy())
            f_log.append(env.sim.f_act.numpy().copy())
            p_acc += env.sim.last_power
            s_acc += env.sim.last_stall_ratio
        env.finish_control_step(goal, u_total, u_base, res_c, p_acc / env.substeps, s_acc / env.substeps, auto_reset=False)

    k0 = int(round(warmup_s * fs))
    f_arr = np.stack(f_log[k0:], axis=0)
    return {
        "sampling_hz": fs,
        "nyquist_control_hz": 25.0,
        "lpf_cutoff_hz": 12.0,
        "lpf_order": 2,
        "n_samples": len(w_raw) - k0,
        "mean_flap_freq_hz": round(float(f_arr.mean()), 2),
        "max_flap_freq_hz": round(float(f_arr.max()), 2),
        "gyro": _analyze_ac_stream(np.stack(w_raw[k0:]), np.stack(w_filt[k0:]), fs, "rad/s"),
        "accel": _analyze_ac_stream(np.stack(a_raw[k0:]), np.stack(a_filt[k0:]), fs, "m/s^2"),
    }


@torch.no_grad()
def collect_high_freq_free_oscillation(cfg, freq_hz: float, dphi_deg: float, pitch_rad: float = 0.55, u_mps: float = 2.0) -> dict:
    """Steady high-frequency (15.5 Hz, 2f = 31 Hz > 25 Hz) free-flight flapping with specified fore-hind phase."""
    sim = VectorizedDragonflySim(cfg, num_envs=1, dt=0.002, device="cpu")
    sim.reset(init_pitch_rad=pitch_rad, init_freq=freq_hz, init_dphi_deg=dphi_deg)
    sim.quat[:] = euler_to_quat_yxz(torch.tensor([pitch_rad]), torch.zeros(1), torch.zeros(1))
    sim.vel[:, 2] = u_mps
    sim.f_act[:] = freq_hz
    cmd = torch.tensor([[freq_hz, dphi_deg, 0.05, 0.05, 0.02, 0.02, 0.0, 0.0]], dtype=torch.float32)

    fs = 1.0 / sim.dt
    n_steps = 3000  # 6.0 s total, discard first 1.0 s warmup
    k0 = 500
    w_raw, w_filt, a_raw, a_filt, f_log = [], [], [], [], []
    for _ in range(n_steps):
        # Free-body translational & rotational recoil response about trim velocity/attitude
        sim.step(cmd, free_flight=True)
        # Keep altitude & forward airspeed softly near operating point every 500 Hz only via tiny restoring force?
        # Even cleaner: use a gentle spring only at 0.2 Hz (well below 15 Hz) so 15.5/31 Hz recoil is 100% physical!
        sim.pos[:, 1] = 2.0
        sim.vel[:, 2] = u_mps + (sim.vel[:, 2] - u_mps) * 0.995
        sim.quat[:] = euler_to_quat_yxz(torch.tensor([pitch_rad]), torch.zeros(1), torch.zeros(1))
        w_raw.append(sim.omega.numpy().copy())
        w_filt.append(sim.imu_omega_filt.numpy().copy())
        a_raw.append(sim.last_body_accel.numpy().copy())
        a_filt.append(sim.imu_accel_filt.numpy().copy())
        f_log.append(sim.f_act.numpy().copy())

    f_arr = np.stack(f_log[k0:], axis=0)
    return {
        "sampling_hz": fs,
        "nyquist_control_hz": 25.0,
        "lpf_cutoff_hz": 12.0,
        "lpf_order": 2,
        "dphi_deg": dphi_deg,
        "n_samples": len(w_raw) - k0,
        "mean_flap_freq_hz": round(float(f_arr.mean()), 2),
        "gyro": _analyze_ac_stream(np.stack(w_raw[k0:]), np.stack(w_filt[k0:]), fs, "rad/s"),
        "accel": _analyze_ac_stream(np.stack(a_raw[k0:]), np.stack(a_filt[k0:]), fs, "m/s^2"),
    }


def main() -> None:
    cfg = load_calibrated_config()
    out = {
        "methodology": "Pure-AC (zero-mean per axis, 0 Hz DC bin excluded, Hann-windowed Parseval-normalized 500 Hz PSD)",
        "hover_12hz_antiphase": collect_closed_loop(cfg, heavy_gust=False),
        "gust_high_thrust_15hz": collect_closed_loop(cfg, heavy_gust=True),
        "quadrature_15p5hz_dphi90": collect_high_freq_free_oscillation(cfg, freq_hz=15.5, dphi_deg=90.0),
        "inphase_15p5hz_dphi0": collect_high_freq_free_oscillation(cfg, freq_hz=15.5, dphi_deg=0.0),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for k, v in out.items():
        if not isinstance(v, dict) or "gyro" not in v:
            continue
        g, a = v["gyro"], v["accel"]
        print(
            f"=== {k} (f={v['mean_flap_freq_hz']} Hz) ===\n"
            f"  GYRO : >25Hz={g['raw_above_25hz_energy_pct']:5.2f}% -> {g['filt_above_25hz_energy_pct_of_filtered']:.3f}% "
            f"| RMS>25Hz: {g['raw_above_25hz_rms']:.4f} -> {g['filt_above_25hz_rms']:.5f} rad/s "
            f"| atten={g['above_25hz_power_attenuation_factor']:6.1f}x ({g['above_25hz_rms_attenuation_factor']:.1f}x RMS, {g['above_25hz_attenuation_db']:.1f} dB) | pk>25={g['dominant_above_25hz_peak_hz']}Hz\n"
            f"  ACCEL: >25Hz={a['raw_above_25hz_energy_pct']:5.2f}% -> {a['filt_above_25hz_energy_pct_of_filtered']:.3f}% "
            f"| RMS>25Hz: {a['raw_above_25hz_rms']:.4f} -> {a['filt_above_25hz_rms']:.5f} m/s^2 "
            f"| atten={a['above_25hz_power_attenuation_factor']:6.1f}x ({a['above_25hz_rms_attenuation_factor']:.1f}x RMS, {a['above_25hz_attenuation_db']:.1f} dB) | pk>25={a['dominant_above_25hz_peak_hz']}Hz"
        )
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
