"""Step 5 Autonomous Flagship Selection, Asymptotic Plateau Convergence, and Full Diagnostics.

Strictly adheres to scientific red lines:
  1. Never modifies or overwrites 300-update M0-M6 run directories or experiments/results/ablation/*.json.
  2. Selects strictly among safe-deployable residual variants (M0/M2/M3/M4/M5/M6, excluding M1 Pure-RL).
  3. Checks lr & action_std health against pseudo-convergence before accepting a plateau.
  4. Runs each 50-update resume increment, diagnostics pass, and OOD pass in an independent subprocess.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
RES_DIR = ROOT / "experiments" / "results"
RUNS_DIR = ROOT / "experiments" / "checkpoints" / "runs"
OOD_DIR = RES_DIR / "ood"
FLAGSHIP_DIR = RUNS_DIR / "flagship_s42"

# Variant metadata aligned with experiments/run_ablation_suite.py
SAFE_RESIDUAL_VARIANTS: Dict[str, Dict[str, object]] = {
    "M0_proposed_gru_h20": dict(
        run_dir="M0_proposed_gru_h20_s42", encoder="gru", history_len=20,
        base_mode="residual", est_coef=0.35, critic_mode="asymmetric",
    ),
    "M2_no_estimator": dict(
        run_dir="M2_no_estimator_s42", encoder="gru", history_len=20,
        base_mode="residual", est_coef=0.0, critic_mode="asymmetric",
    ),
    "M3_sym_critic": dict(
        run_dir="M3_sym_critic_s42", encoder="gru", history_len=20,
        base_mode="residual", est_coef=0.35, critic_mode="symmetric",
    ),
    "M4_mlp_h1": dict(
        run_dir="M4_mlp_h1_s42", encoder="mlp", history_len=1,
        base_mode="residual", est_coef=0.35, critic_mode="asymmetric",
    ),
    "M5_tcn_h20": dict(
        run_dir="M5_tcn_h20_s42", encoder="tcn", history_len=20,
        base_mode="residual", est_coef=0.35, critic_mode="asymmetric",
    ),
    "M6_tcn_h8": dict(
        run_dir="M6_tcn_h8_s42", encoder="tcn", history_len=8,
        base_mode="residual", est_coef=0.35, critic_mode="asymmetric",
    ),
}


def run_cmd(cmd: List[str], dry_run: bool = False) -> None:
    print(">>", " ".join(cmd), flush=True)
    if not dry_run:
        subprocess.run(cmd, check=True, cwd=str(ROOT))


def _mean(vals: List[float]) -> float:
    return sum(vals) / max(1, len(vals))


def select_flagship(
    ablation_matrix_path: Path,
    ood_summary_path: Path,
    forced_variant: Optional[str] = None,
    m0_tie_margin: float = 1.5,
) -> Dict[str, object]:
    """Rank safe-deployable residual variants on benchmark + 11-cond OOD metrics."""
    if forced_variant is not None:
        if forced_variant not in SAFE_RESIDUAL_VARIANTS:
            raise ValueError(
                f"Invalid --flagship-variant '{forced_variant}'. "
                f"Must be one of {list(SAFE_RESIDUAL_VARIANTS.keys())}"
            )

    abl = json.loads(ablation_matrix_path.read_text(encoding="utf-8"))
    ood = json.loads(ood_summary_path.read_text(encoding="utf-8"))
    abl_vars = abl.get("variants", abl)
    ood_models = ood.get("models", ood)

    candidates: List[Dict[str, object]] = []
    for name, spec in SAFE_RESIDUAL_VARIANTS.items():
        if name not in abl_vars:
            raise FileNotFoundError(f"Missing variant '{name}' in {ablation_matrix_path}")
        if name not in ood_models:
            raise FileNotFoundError(f"Missing model '{name}' in {ood_summary_path}")

        bm = abl_vars[name]["benchmark"]
        bm_tasks = list(bm.values())
        bench_surv = _mean([float(t["survival_rate"]) for t in bm_tasks])
        bench_err = _mean([float(t["pos_err_m"]) for t in bm_tasks])
        bench_ret = _mean([float(t["return_mean"]) for t in bm_tasks])
        t1_key = next((k for k in bm.keys() if "Envelope" in k or k.startswith("T1")), list(bm.keys())[1])
        t1_power = float(bm[t1_key]["power_W"])

        ood_conds = list(ood_models[name]["conditions"].values())
        ood_surv = _mean([float(c["survival_rate"]) for c in ood_conds])
        ood_err = _mean([float(c["pos_err_m"]) for c in ood_conds])

        err_score = 100.0 * math.exp(-bench_err)
        pwr_score = 100.0 * max(0.0, min(1.0, 1.0 - (t1_power - 6.0) / 10.0))
        composite = 0.35 * bench_surv + 0.35 * ood_surv + 0.20 * err_score + 0.10 * pwr_score

        candidates.append({
            "name": name,
            "spec": spec,
            "bench_survival_mean_pct": round(bench_surv, 2),
            "ood_survival_mean_pct": round(ood_surv, 2),
            "bench_pos_err_mean_m": round(bench_err, 4),
            "ood_pos_err_mean_m": round(ood_err, 4),
            "bench_return_mean": round(bench_ret, 2),
            "t1_power_W": round(t1_power, 3),
            "composite_score": round(composite, 3),
        })

    candidates.sort(key=lambda c: float(c["composite_score"]), reverse=True)
    top = candidates[0]
    m0 = next(c for c in candidates if c["name"] == "M0_proposed_gru_h20")
    margin_vs_m0 = round(float(top["composite_score"]) - float(m0["composite_score"]), 3)

    if forced_variant is not None:
        chosen = next(c for c in candidates if c["name"] == forced_variant)
        reason = f"Explicitly overridden via --flagship-variant={forced_variant}"
    elif top["name"] == "M0_proposed_gru_h20":
        chosen = m0
        reason = "M0_proposed_gru_h20 ranked #1 overall on composite benchmark + OOD score"
    elif margin_vs_m0 < m0_tie_margin:
        chosen = m0
        reason = (
            f"Top variant {top['name']} beat M0 by only {margin_vs_m0:.3f} pts (< {m0_tie_margin:.1f} pt tie-break margin); "
            f"selected M0_proposed_gru_h20 to retain auxiliary physical estimator interpretability"
        )
    else:
        chosen = top
        reason = (
            f"{top['name']} decisively outperformed M0_proposed_gru_h20 by +{margin_vs_m0:.3f} pts "
            f"(>= {m0_tie_margin:.1f} pt threshold)"
        )

    return {
        "selection_policy": {
            "excluded_unsafe_variants": ["M1_pure_rl_gru_h20"],
            "weights": {"bench_survival_pct": 0.35, "ood_survival_pct": 0.35, "bench_err_score": 0.20, "t1_power_score": 0.10},
            "m0_tie_break_margin_pts": m0_tie_margin,
        },
        "selected_variant": chosen["name"],
        "selected_spec": chosen["spec"],
        "selection_reason": reason,
        "top_ranked_variant": top["name"],
        "top_margin_over_m0_pts": margin_vs_m0,
        "candidate_ranking": candidates,
    }


def _eval_snapshot(history: List[Dict[str, object]], target_upd: int) -> Optional[Dict[str, object]]:
    """Find the periodic eval record nearest to target_upd (within +-15 updates)."""
    eval_recs = [r for r in history if "eval_return_mean" in r and "eval_pos_err_m" in r]
    if not eval_recs:
        return None
    best = min(eval_recs, key=lambda r: abs(int(r["update"]) - target_upd))
    if abs(int(best["update"]) - target_upd) > 20:
        return None
    return best


def _t1_power_from_rec(rec: Dict[str, object]) -> float:
    tasks = rec.get("eval_tasks", {})
    if isinstance(tasks, dict):
        for k, v in tasks.items():
            if "Envelope" in k or k.startswith("T1"):
                return float(v["power_W"])
    return float(rec.get("eval_power_W", 0.0))


def check_plateau(history: List[Dict[str, object]], current_upd: int) -> Tuple[bool, Dict[str, object]]:
    """Verify strict 2-consecutive-window asymptotic plateau + lr/std health."""
    if not history:
        return False, {"status": "empty_history"}
    last = history[-1]
    lr_now = float(last.get("lr", 0.0))
    std_now = float(last.get("action_std_mean", 0.0))
    lr_healthy = lr_now > 2.5e-5
    std_healthy = std_now > 0.05

    w_evals = []
    for u_hi in (current_upd - 50, current_upd):
        u_lo = u_hi - 50
        r_lo = _eval_snapshot(history, u_lo)
        r_hi = _eval_snapshot(history, u_hi)
        if r_lo is None or r_hi is None or int(r_lo["update"]) >= int(r_hi["update"]):
            w_evals.append({"window": f"{u_lo}->{u_hi}", "complete": False, "flat": False})
            continue
        ret_lo, ret_hi = float(r_lo["eval_return_mean"]), float(r_hi["eval_return_mean"])
        err_lo, err_hi = float(r_lo["eval_pos_err_m"]), float(r_hi["eval_pos_err_m"])
        pwr_lo, pwr_hi = _t1_power_from_rec(r_lo), _t1_power_from_rec(r_hi)

        ret_gain = (ret_hi - ret_lo) / max(abs(ret_lo), 1.0)
        err_improve = err_lo - err_hi
        pwr_improve = pwr_lo - pwr_hi
        flat = (ret_gain < 0.005) and (err_improve < 0.0015) and (pwr_improve < 0.10)
        w_evals.append({
            "window": f"{int(r_lo['update'])}->{int(r_hi['update'])}",
            "complete": True,
            "ret_lo": round(ret_lo, 2),
            "ret_hi": round(ret_hi, 2),
            "ret_rel_gain_pct": round(ret_gain * 100.0, 3),
            "err_improve_mm": round(err_improve * 1000.0, 2),
            "t1_power_improve_W": round(pwr_improve, 3),
            "flat": flat,
        })

    two_windows_flat = len(w_evals) == 2 and all(w.get("flat", False) for w in w_evals)
    converged = two_windows_flat and lr_healthy and std_healthy
    report = {
        "current_update": current_upd,
        "lr_now": lr_now,
        "action_std_mean": std_now,
        "lr_healthy": lr_healthy,
        "std_healthy": std_healthy,
        "windows": w_evals,
        "converged": converged,
    }
    return converged, report


def seed_flagship_dir(src_run_dir: Path, dst_dir: Path, force: bool = False) -> int:
    """Copy chosen 300-update run dir into flagship_s42/ without touching source artifacts."""
    if dst_dir.exists() and (dst_dir / "train_history.json").exists() and (dst_dir / "final_policy.pt").exists() and not force:
        hist = json.loads((dst_dir / "train_history.json").read_text(encoding="utf-8"))
        return int(hist[-1]["update"]) if hist else 300
    if force and dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_run_dir.iterdir():
        if item.is_file():
            shutil.copy2(item, dst_dir / item.name)
    hist = json.loads((dst_dir / "train_history.json").read_text(encoding="utf-8"))
    return int(hist[-1]["update"]) if hist else 300


def update_ood_summary() -> None:
    """Aggregate all experiments/results/ood/*.json into experiments/results/ood_summary.json."""
    models = {}
    for p in sorted(OOD_DIR.glob("*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        models[data.get("name", p.stem)] = data
    summary = {
        "seed_eval": 999,
        "episodes_per_condition": 200,
        "num_models": len(models),
        "models": models,
    }
    out_p = RES_DIR / "ood_summary.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Updated {out_p} ({len(models)} models)", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Autonomous Step 5 Flagship selection, plateau convergence, and diagnostics.")
    p.add_argument("--flagship-variant", type=str, default=None, help="Optional manual override for selected residual variant.")
    p.add_argument("--max-updates", type=int, default=600)
    p.add_argument("--step-updates", type=int, default=50)
    p.add_argument("--min-verify-updates", type=int, default=350)
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--seed", type=int, default=999)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--force", action="store_true", help="Force re-copying and retraining flagship from 300 updates.")
    p.add_argument("--dry-run", action="store_true", help="Print planned commands without executing.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    abl_path = RES_DIR / "ablation_matrix_s42.json"
    ood_path = RES_DIR / "ood_summary.json"
    sel_path = RES_DIR / "flagship_selection.json"

    if args.dry_run and (not abl_path.exists() or not ood_path.exists()):
        print("[DRY-RUN] ablation_matrix_s42.json / ood_summary.json not present yet; demonstrating planned Step 5 commands:")
        demo_spec = SAFE_RESIDUAL_VARIANTS[args.flagship_variant or "M0_proposed_gru_h20"]
        for target_u in range(350, args.max_updates + 1, args.step_updates):
            run_cmd([
                PY, "experiments/train_policy.py",
                "--name", "flagship_asymptotic",
                "--save-dir", str(FLAGSHIP_DIR),
                "--seed", "42", "--num-envs", "4096", "--rollout-steps", "64",
                "--updates", str(target_u),
                "--encoder", str(demo_spec["encoder"]),
                "--history-len", str(demo_spec["history_len"]),
                "--base-mode", str(demo_spec["base_mode"]),
                "--est-coef", str(demo_spec["est_coef"]),
                "--critic-mode", str(demo_spec["critic_mode"]),
                "--eval-interval", "15", "--resume", "--device", args.device,
            ], dry_run=True)
        run_cmd([
            PY, "experiments/run_full_diagnostics.py",
            "--run-dir", str(FLAGSHIP_DIR),
            "--out-json", str(RES_DIR / "policy_diagnostics_flagship.json"),
            "--episodes", str(args.episodes), "--seed", str(args.seed),
            "--device", args.device, "--promote-canonical",
        ], dry_run=True)
        run_cmd([
            PY, "experiments/run_ood_stress.py",
            "--name", "flagship",
            "--ckpt", str(FLAGSHIP_DIR / "best_policy.pt"),
            "--episodes", str(args.episodes), "--seed", str(args.seed),
            "--device", args.device,
            "--out-json", str(OOD_DIR / "flagship.json"),
        ], dry_run=True)
        return

    t0 = time.perf_counter()
    selection = select_flagship(abl_path, ood_path, forced_variant=args.flagship_variant)
    sel_name = str(selection["selected_variant"])
    spec = selection["selected_spec"]
    assert isinstance(spec, dict)
    print(f"=== Step 5 Flagship Selected: {sel_name} ===", flush=True)
    print(f"  Reason: {selection['selection_reason']}", flush=True)

    src_dir = RUNS_DIR / str(spec["run_dir"])
    cur_upd = 300 if args.dry_run else seed_flagship_dir(src_dir, FLAGSHIP_DIR, force=args.force)
    print(f"  Flagship workspace: {FLAGSHIP_DIR} (starting from update {cur_upd})", flush=True)

    plateau_log: List[Dict[str, object]] = []
    if not args.dry_run and (FLAGSHIP_DIR / "train_history.json").exists():
        hist = json.loads((FLAGSHIP_DIR / "train_history.json").read_text(encoding="utf-8"))
        converged, rep = check_plateau(hist, cur_upd)
        plateau_log.append(rep)
    else:
        converged = False

    while cur_upd < args.max_updates:
        if cur_upd >= args.min_verify_updates and converged:
            print(f"  Strict 2-window asymptotic plateau achieved at update {cur_upd}!", flush=True)
            break
        target_upd = min(args.max_updates, cur_upd + args.step_updates)
        train_cmd = [
            PY, "experiments/train_policy.py",
            "--name", f"flagship_{sel_name}",
            "--save-dir", str(FLAGSHIP_DIR),
            "--seed", "42",
            "--num-envs", "4096",
            "--rollout-steps", "64",
            "--updates", str(target_upd),
            "--encoder", str(spec["encoder"]),
            "--history-len", str(spec["history_len"]),
            "--base-mode", str(spec["base_mode"]),
            "--est-coef", str(spec["est_coef"]),
            "--critic-mode", str(spec["critic_mode"]),
            "--eval-interval", "15",
            "--resume",
            "--device", args.device,
        ]
        run_cmd(train_cmd, dry_run=args.dry_run)
        cur_upd = target_upd
        if args.dry_run:
            continue
        hist = json.loads((FLAGSHIP_DIR / "train_history.json").read_text(encoding="utf-8"))
        converged, rep = check_plateau(hist, cur_upd)
        plateau_log.append(rep)
        print(f"  [Plateau Check @ Upd {cur_upd}] converged={converged} lr={rep.get('lr_now')} std={rep.get('action_std_mean')}", flush=True)

    selection["flagship_run_dir"] = str(FLAGSHIP_DIR.relative_to(ROOT)).replace("\\", "/")
    selection["final_update"] = cur_upd
    selection["plateau_checks"] = plateau_log
    selection["wall_s"] = round(time.perf_counter() - t0, 1)
    if not args.dry_run:
        sel_path.write_text(json.dumps(selection, indent=2), encoding="utf-8")
        print(f"Saved {sel_path}", flush=True)

    # Full 200-ep Flagship diagnostics & canonical promotion (independent subprocess)
    diag_out = RES_DIR / "policy_diagnostics_flagship.json"
    if args.force or args.dry_run or not diag_out.exists():
        run_cmd([
            PY, "experiments/run_full_diagnostics.py",
            "--run-dir", str(FLAGSHIP_DIR),
            "--out-json", str(diag_out),
            "--episodes", str(args.episodes),
            "--seed", str(args.seed),
            "--device", args.device,
            "--promote-canonical",
        ], dry_run=args.dry_run)

    # Flagship 11-condition OOD stress test (independent subprocess)
    ood_flagship_out = OOD_DIR / "flagship.json"
    if args.force or args.dry_run or not ood_flagship_out.exists():
        run_cmd([
            PY, "experiments/run_ood_stress.py",
            "--name", "flagship",
            "--ckpt", str(FLAGSHIP_DIR / "best_policy.pt"),
            "--episodes", str(args.episodes),
            "--seed", str(args.seed),
            "--device", args.device,
            "--out-json", str(ood_flagship_out),
        ], dry_run=args.dry_run)

    if not args.dry_run:
        update_ood_summary()
        print(f"=== Step 5 Flagship Pipeline Complete in {(time.perf_counter()-t0)/60.0:.2f} min ===", flush=True)


if __name__ == "__main__":
    main()
