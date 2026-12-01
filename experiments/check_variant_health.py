"""Post-training numeric health gate for one ablation variant JSON (handoff doc section 4).

Checks, in order:
  1. JSON parses with NaN/Infinity tokens REJECTED (strict JSON) and no NaN/Inf floats anywhere.
  2. Required sections exist per variant type (benchmark, alpha_050, switch_back_1_to_0,
     estimator_accuracy, linear_probe, learning_curve with the early update milestones).
  3. Benchmark quality vs the classical base acceptance row (seed 999, 200 eps/task):
     the trained residual policy must be clearly better than the base on mean survival
     AND mean position error across the 4 tasks (no per-task NaN).
  4. (M0 only) Privileged estimator R^2 sanity: mean wind R^2, lift-to-weight R^2 and
     T3 fault-health R^2 must be positive.

Exit code 0 = PASS, 5 = FAIL (reasons printed).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

CLASSICAL_BASE = {
    "Hover+Gust": {"survival_rate": 100.0, "pos_err_m": 0.273},
    "Envelope+dPhi": {"survival_rate": 99.0, "pos_err_m": 0.244},
    "AgileTraj": {"survival_rate": 100.0, "pos_err_m": 0.251},
    "Stall+Fault": {"survival_rate": 90.5, "pos_err_m": 0.645},
}
REQUIRED_EARLY_UPDATES = (15, 30, 60, 90)


def _reject_constant(token: str):
    raise ValueError(f"non-strict JSON constant: {token}")


def _scan_nan(obj, path="$") -> list:
    bad = []
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            bad.append(f"{path}={obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_scan_nan(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(_scan_nan(v, f"{path}[{i}]"))
    return bad


def main() -> int:
    p = Path(sys.argv[1])
    is_m0 = "M0" in p.name
    reasons = []

    try:
        data = json.loads(p.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    except Exception as e:
        print(f"[HEALTH][FAIL] {p.name}: invalid JSON: {e}")
        return 5

    nan_hits = _scan_nan(data)
    if nan_hits:
        reasons.append(f"NaN/Inf at {len(nan_hits)} paths (first: {nan_hits[:5]})")

    bm = data.get("benchmark", {})
    # linear_probe is only populated for M0 and M2 (pipeline passes --linear-probe)
    probe_expected = data.get("name", p.stem).startswith(("M0", "M2"))
    missing_sections = [
        k for k in ("benchmark", "alpha_050", "switch_back_1_to_0", "estimator_accuracy", "learning_curve")
        if k not in data
    ]
    if probe_expected and data.get("linear_probe") is None:
        missing_sections.append("linear_probe")
    if missing_sections:
        reasons.append(f"missing sections: {missing_sections}")

    hw_keys = ("wing_servo_slew_rms_deg_s", "wing_servo_sat_pct")
    surv_avgs, err_avgs = [], []
    for task, base in CLASSICAL_BASE.items():
        rec = bm.get(task)
        if not isinstance(rec, dict):
            reasons.append(f"benchmark[{task}] missing")
            continue
        surv, err = rec.get("survival_rate"), rec.get("pos_err_m")
        if not isinstance(surv, (int, float)) or not isinstance(err, (int, float)):
            reasons.append(f"benchmark[{task}] missing survival_rate/pos_err_m")
            continue
        if not all(isinstance(rec.get(k), (int, float)) for k in hw_keys):
            reasons.append(f"benchmark[{task}] missing hardware metrics {hw_keys}")
        surv_avgs.append(float(surv))
        err_avgs.append(float(err))
        if surv < base["survival_rate"]:
            reasons.append(f"{task} survival {surv} < base {base['survival_rate']}")
        if err > base["pos_err_m"]:
            reasons.append(f"{task} pos_err {err} > base {base['pos_err_m']}")

    if surv_avgs and err_avgs:
        mean_surv, mean_err = sum(surv_avgs) / len(surv_avgs), sum(err_avgs) / len(err_avgs)
        base_surv = sum(v["survival_rate"] for v in CLASSICAL_BASE.values()) / 4
        base_err = sum(v["pos_err_m"] for v in CLASSICAL_BASE.values()) / 4
        print(
            f"[HEALTH] {p.name}: mean survival {mean_surv:.2f}% (base {base_surv:.2f}%) | "
            f"mean pos_err {mean_err:.4f} m (base {base_err:.4f} m)"
        )
        if mean_surv <= base_surv:
            reasons.append(f"mean survival {mean_surv:.2f} not clearly better than base {base_surv:.2f}")
        if mean_err >= base_err:
            reasons.append(f"mean pos_err {mean_err:.4f} not clearly better than base {base_err:.4f}")

    lc = data.get("learning_curve") or []
    lc_updates = {rec.get("update") for rec in lc if isinstance(rec, dict)}
    if is_m0 and not set(REQUIRED_EARLY_UPDATES).issubset(lc_updates):
        reasons.append(
            f"learning_curve missing early milestones {sorted(set(REQUIRED_EARLY_UPDATES) - lc_updates)}"
        )

    if is_m0:
        est = data.get("estimator_accuracy") or {}
        r2_checks = {
            "mean_wind_r2": est.get("mean_wind_r2"),
            "lift_to_weight_r2": est.get("lift_to_weight_r2"),
            "t3_fault_r2": est.get("task3_fault_health_mean_r2", est.get("t3_fault_r2")),
        }
        for k, v in r2_checks.items():
            if not isinstance(v, (int, float)) or v <= 0:
                reasons.append(f"estimator {k} not positive: {v}")
            else:
                print(f"[HEALTH] estimator {k} = {v}")

    if reasons:
        print(f"[HEALTH][FAIL] {p.name}:")
        for r in reasons:
            print(f"  - {r}")
        return 5
    print(f"[HEALTH][PASS] {p.name}: strict JSON, no NaN/Inf, sections complete, beats classical base")
    return 0


if __name__ == "__main__":
    sys.exit(main())
