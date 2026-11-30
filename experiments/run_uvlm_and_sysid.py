"""Experiment 1: Offline 3D UVLM Phase-Shift Sweep, UBET Calibration & Benchtop SysID Validation.

Saves:
  - experiments/results/uvlm_calibration.json
  - experiments/results/bench_sysid.json
  - experiments/results/calibrated_aero.json
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.aero.config import OdonataConfig
from backend.aero.uvlm import run_uvlm_phase_sweep_and_calibrate
from backend.sysid.bench_sysid import run_full_bench_sysid_demo


def main() -> None:
    out_dir = ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = OdonataConfig()

    print("=== [1/2] Running 3D Tandem UVLM Phase-Shift Sweep (0..180 deg, Cruise & Hover) ===")
    t0 = time.perf_counter()
    uvlm_report = run_uvlm_phase_sweep_and_calibrate(cfg)
    dt_uvlm = time.perf_counter() - t0
    (out_dir / "uvlm_calibration.json").write_text(json.dumps(uvlm_report, indent=2), encoding="utf-8")
    print(f"UVLM sweep & calibration finished in {dt_uvlm:.1f}s")
    print("Calibrated UBET tandem parameters:", json.dumps(uvlm_report["calibrated_params"], indent=2))

    # Print clean summary table
    print("\nCruise UVLM Phase Sweep (U=5.5 m/s, f=10.5 Hz):")
    print("  dPhi(deg) | Lift(N) | Fore(N) | Hind(N) | Thrust(N) | Power(W) | Ripple_RMS(N) | IPF")
    for r in uvlm_report["cruise_sweep"]:
        print(
            f"  {r['dphi_deg']:8.0f}  | {r['mean_lift_total']:7.3f} | {r['mean_lift_fore']:7.3f} | "
            f"{r['mean_lift_hind']:7.3f} | {r['mean_thrust_total']:+9.3f} | {r['mean_power_total']:8.2f} | "
            f"{r['lift_ripple_rms']:13.3f} | {r['induced_power_factor']:.3f}"
        )

    print("\nHover UVLM Phase Sweep (U=0.4 m/s, f=13.0 Hz):")
    print("  dPhi(deg) | Lift(N) | Fore(N) | Hind(N) | Thrust(N) | Power(W) | Ripple_RMS(N) | IPF")
    for r in uvlm_report["hover_sweep"]:
        print(
            f"  {r['dphi_deg']:8.0f}  | {r['mean_lift_total']:7.3f} | {r['mean_lift_fore']:7.3f} | "
            f"{r['mean_lift_hind']:7.3f} | {r['mean_thrust_total']:+9.3f} | {r['mean_power_total']:8.2f} | "
            f"{r['lift_ripple_rms']:13.3f} | {r['induced_power_factor']:.3f}"
        )

    print("\n=== [2/2] Running Benchtop SysID (Servo FOPDT + Tethered 6-Axis Load-Cell) ===")
    t1 = time.perf_counter()
    sysid_report = run_full_bench_sysid_demo(seed=42, save_path=out_dir / "bench_sysid.json")
    dt_sysid = time.perf_counter() - t1
    print(f"Benchtop SysID finished in {dt_sysid:.1f}s")
    print("Servo FOPDT identified:", json.dumps(sysid_report["servo_identified"], indent=2))
    print("Load-Cell aero identified:", json.dumps(sysid_report["loadcell_identified"], indent=2))

    # Save fused calibrated aerodynamic parameters for downstream RL training
    cal = uvlm_report["calibrated_params"]
    fused = {
        "wake_downwash_gain": cal["wake_downwash_gain"],
        "swirl_recovery_gain": cal["swirl_recovery_gain"],
        "optimal_phase_deg": cal["optimal_phase_deg"],
        "phase_bandwidth_deg": cal["phase_bandwidth_deg"],
        "inphase_lift_boost": cal["inphase_lift_boost"],
        "servo_tau": sysid_report["servo_identified"]["tau_s"],
        "servo_delay": sysid_report["servo_identified"]["delay_s"],
    }
    (out_dir / "calibrated_aero.json").write_text(json.dumps(fused, indent=2), encoding="utf-8")
    print("\nSaved fused calibration ->", out_dir / "calibrated_aero.json")


if __name__ == "__main__":
    main()
