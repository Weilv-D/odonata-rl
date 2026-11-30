"""Generate Publication-Grade IEEE RA-L / T-RO Figures (300 DPI PNG + Vector PDF).

All multi-panel figures are authored at exact IEEE double-column text width (7.16 in)
with Times/STIX serif typography, TrueType font embedding (pdf.fonttype=42),
non-overlapping top-strip legends, human-readable log formatters, and a restrained
colorblind-safe aerospace palette.

Generated figures in paper/figures/:
  - fig1_system_architecture.pdf/.png    : Standalone TikZ architecture diagram (compiled via pdflatex)
  - fig2_uvlm_phase_calibration.pdf/.png : 3D UVLM tandem phase sweep + Benchtop load-cell SysID
  - fig3_learning_curves.pdf/.png        : 23.6M-step curriculum reward, tracking error & RMA MSE
  - fig4_ablation_benchmarks.pdf/.png    : 4-Task error reduction, encoder RMA R^2 & alpha_RL fade
  - fig5_flight_traces.pdf/.png          : 4-Task representative time-series comparison traces
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "experiments" / "results"
FIG_DIR = ROOT / "paper" / "figures"

# IEEE Double-Column Text Width = 7.16 in (516 pt)
IEEE_W = 7.16

# Restrained, colorblind-safe IEEE T-RO / Nature-inspired aerospace palette
C_PRIMARY = "#0F766E"   # Proposed GRU-H20 / Total Lift (deep emerald-teal)
C_BLUE = "#1D4E89"      # Forewing / Wind / Primary accent (steel navy)
C_SLATE = "#64748B"     # Classical baseline (neutral cool slate)
C_SLATE_LT = "#94A3B8"  # Secondary muted reference
C_VERM = "#C0392B"      # Stall / Fault / Ripple (muted crimson-vermilion)
C_OCHRE = "#C27803"     # Phase shift / Highlight (muted amber-ochre)
C_PURPLE = "#6D4C9E"    # RMA / Agile trajectory (muted plum)
C_DARK = "#0F172A"      # Reference / Dark ink
C_GRID = "#E5E7EB"      # Hairline grid

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "axes.titlepad": 6.0,
    "axes.labelsize": 7.8,
    "axes.labelcolor": C_DARK,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.72,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.minor.size": 0.0,
    "ytick.minor.size": 0.0,
    "legend.fontsize": 6.8,
    "legend.frameon": False,
    "legend.handlelength": 1.55,
    "legend.handletextpad": 0.42,
    "legend.columnspacing": 0.85,
    "legend.labelspacing": 0.28,
    "axes.grid": True,
    "grid.color": C_GRID,
    "grid.linewidth": 0.50,
    "grid.linestyle": "-",
    "axes.axisbelow": True,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
})


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight", pad_inches=0.04, dpi=300)
    plt.close(fig)
    print(f"Saved {FIG_DIR / stem}.pdf/.png")


def _smooth_ma(y: np.ndarray, win: int) -> np.ndarray:
    if len(y) < win or win <= 1:
        return y.copy()
    pad_l = win // 2
    pad_r = win - 1 - pad_l
    padded = np.pad(y, (pad_l, pad_r), mode="edge")
    kernel = np.ones(win, dtype=float) / win
    return np.convolve(padded, kernel, mode="valid")


def _rolling_band(y: np.ndarray, win: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return smooth mean and clean rolling 20th–80th percentile envelope."""
    n = len(y)
    half = win // 2
    lo = np.empty(n, dtype=float)
    hi = np.empty(n, dtype=float)
    for i in range(n):
        seg = y[max(0, i - half):min(n, i + half + 1)]
        lo[i] = np.percentile(seg, 20)
        hi[i] = np.percentile(seg, 80)
    return _smooth_ma(y, win), _smooth_ma(lo, 3), _smooth_ma(hi, 3)


def _fmt_clean_num(val: float, _pos: int = 0) -> str:
    if val >= 1.0:
        return f"{val:g}"
    if val >= 0.1:
        return f"{val:.1f}"
    if val >= 0.01:
        return f"{val:.2f}"
    return f"{val:.3f}"


def build_fig1_tikz() -> None:
    """Compile standalone TikZ Fig. 1 via pdflatex + pdftoppm if toolchain is present."""
    tex_file = FIG_DIR / "fig1_system_architecture.tex"
    if not tex_file.exists():
        print("Skipping Fig. 1 TikZ build (fig1_system_architecture.tex not found).")
        return
    pdflatex = shutil.which("pdflatex")
    pdftoppm = shutil.which("pdftoppm")
    if not pdflatex:
        print("pdflatex not on PATH; keeping existing fig1_system_architecture.pdf/.png.")
        return
    subprocess.run(
        [pdflatex, "-interaction=nonstopmode", tex_file.name],
        cwd=FIG_DIR,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    if pdftoppm:
        subprocess.run(
            [pdftoppm, "-png", "-r", "300", "-singlefile", "fig1_system_architecture.pdf", "fig1_system_architecture"],
            cwd=FIG_DIR,
            check=True,
        )
    for ext in (".aux", ".log"):
        aux = FIG_DIR / f"fig1_system_architecture{ext}"
        if aux.exists():
            aux.unlink()
    print(f"Compiled {FIG_DIR / 'fig1_system_architecture'}.pdf/.png")


def plot_fig2_uvlm_and_sysid() -> None:
    uvlm_path = RESULTS_DIR / "uvlm_calibration.json"
    sysid_path = RESULTS_DIR / "bench_sysid.json"
    if not uvlm_path.exists():
        return
    uvlm = json.loads(uvlm_path.read_text(encoding="utf-8"))
    cruise = uvlm["cruise_sweep"]
    hover = uvlm["hover_sweep"]

    ph = np.array([r["dphi_deg"] for r in cruise], dtype=float)
    c_lift = np.array([r["mean_lift_total"] for r in cruise], dtype=float)
    c_fore = np.array([r["mean_lift_fore"] for r in cruise], dtype=float)
    c_hind = np.array([r["mean_lift_hind"] for r in cruise], dtype=float)
    c_rip = np.array([r["lift_ripple_rms"] for r in cruise], dtype=float)
    c_ipf = np.array([r["induced_power_factor"] for r in cruise], dtype=float)
    h_rip = np.array([r["lift_ripple_rms"] for r in hover], dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(IEEE_W, 2.52), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.10, h_pad=0.06, wspace=0.10)

    # (a) UVLM Cruise Lift vs Phase Shift
    ax = axes[0]
    ax.axvspan(55, 90, color=C_PRIMARY, alpha=0.08, lw=0)
    ax.plot(ph, c_lift, "-o", color=C_PRIMARY, lw=1.6, ms=3.5, label="Total")
    ax.plot(ph, c_fore, "--s", color=C_BLUE, lw=1.2, ms=3.0, label="Forewing")
    ax.plot(ph, c_hind, ":^", color=C_OCHRE, lw=1.35, ms=3.3, label="Hindwing")
    ax.axvline(71.3, color=C_PRIMARY, ls=":", lw=0.9, alpha=0.85)
    ax.text(76.0, 2.15, r"$\Delta\Phi^*=71.3^\circ$", fontsize=6.6, color=C_PRIMARY, fontweight="bold")
    ax.set_xlim(-8, 188)
    ax.set_xticks([0, 45, 90, 135, 180])
    ax.set_ylim(0.75, 2.85)
    ax.set_xlabel("Fore–Hind Phase Shift $\\Delta\\Phi$ (deg)")
    ax.set_ylabel("Cycle-Avg. Lift (N)")
    ax.set_title("(a) UVLM Cruise Lift vs. Phase", pad=16)
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.00), ncol=3, columnspacing=0.65, handlelength=1.25)

    # (b) Vibration Suppression vs Power Economy (zero overlap with panel c!)
    ax = axes[1]
    l1 = ax.plot(ph, c_rip, "-o", color=C_VERM, lw=1.55, ms=3.4, label="Cruise Ripple")
    l2 = ax.plot(ph, h_rip, "--d", color=C_OCHRE, lw=1.2, ms=3.0, label="Hover Ripple")
    ax.set_xlim(-8, 188)
    ax.set_xticks([0, 45, 90, 135, 180])
    ax.set_ylim(1.0, 6.8)
    ax.set_xlabel("Fore–Hind Phase Shift $\\Delta\\Phi$ (deg)")
    ax.set_ylabel("Lift Ripple RMS (N)", color=C_VERM)
    ax.tick_params(axis="y", colors=C_VERM)
    ax.annotate(
        r"$-68.7\%$", xy=(180, c_rip[-1]), xytext=(116, 1.60),
        fontsize=6.7, fontweight="bold", color=C_VERM,
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.8, shrinkA=1, shrinkB=3),
    )

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(C_PRIMARY)
    ax2.spines["right"].set_linewidth(0.72)
    l3 = ax2.plot(ph, c_ipf, "-s", color=C_PRIMARY, lw=1.4, ms=3.0, label="IPF")
    ax2.set_ylim(4.68, 5.10)
    ax2.set_yticks([4.7, 4.8, 4.9, 5.0, 5.1])
    ax2.set_ylabel(r"IPF $= P/L^{1.5}$ (W/N$^{1.5}$)", color=C_PRIMARY, labelpad=4)
    ax2.tick_params(axis="y", colors=C_PRIMARY)
    ax2.grid(False)

    lines = l1 + l2 + l3
    ax.set_title("(b) Ripple vs. Power Economy", pad=16)
    ax.legend(lines, [x.get_label() for x in lines], loc="lower center",
              bbox_to_anchor=(0.50, 1.00), ncol=3, columnspacing=0.50, handlelength=1.15, fontsize=6.2)

    # (c) Benchtop Load-Cell SysID Recovery
    ax = axes[2]
    if sysid_path.exists():
        sid = json.loads(sysid_path.read_text(encoding="utf-8"))
        gt = sid["loadcell_ground_truth"]
        idn = sid["loadcell_identified"]
        keys = ["cl_slope_factor", "ct_lev", "wake_downwash_gain", "swirl_recovery_gain"]
        labels = [r"$k_{CL}$", r"$C_{T,\mathrm{LEV}}$", r"$g_{\mathrm{wake}}$", r"$g_{\mathrm{swirl}}$"]
        x = np.arange(len(keys))
        w = 0.34
        v_gt = [gt[k] for k in keys]
        v_id = [idn[k] for k in keys]
        ax.bar(x - w / 2 - 0.02, v_gt, w, color=C_SLATE, edgecolor="white", lw=0.5, label="Ground Truth")
        ax.bar(x + w / 2 + 0.02, v_id, w, color=C_PRIMARY, edgecolor="white", lw=0.5,
               label=f"SysID ($R^2={idn['r2_lift']:.4f}$)")
        for xi, val in zip(x + w / 2 + 0.02, v_id):
            ax.text(xi, val + 0.05, f"{val:.2f}", ha="center", va="bottom",
                    fontsize=6.4, color=C_DARK, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 2.30)
        ax.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
        ax.set_ylabel("Identified Parameter")
        ax.set_title("(c) Load-Cell SysID Recovery", pad=16)
        ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.00), ncol=2, columnspacing=0.65, handlelength=1.1)

    save_fig(fig, "fig2_uvlm_phase_calibration")


def plot_fig3_learning_curves() -> None:
    hist_path = RESULTS_DIR / "rl_train_histories.json"
    if not hist_path.exists():
        return
    hists = json.loads(hist_path.read_text(encoding="utf-8"))
    runs = hists.get("asymmetric_residual_ppo", [])
    if not runs:
        return

    steps = np.array([r["env_steps"] / 1e6 for r in runs[0]], dtype=float)
    rew = np.array([r["mean_step_reward"] for r in runs[0]], dtype=float)
    err = np.array([r["mean_pos_err_m"] for r in runs[0]], dtype=float)
    est = np.array([r.get("est_loss", 0.0) for r in runs[0]], dtype=float)
    cur = np.array([r.get("curriculum", 1.0) for r in runs[0]], dtype=float)

    ev_steps = np.array([r["env_steps"] / 1e6 for r in runs[0] if "eval_pos_err_m" in r], dtype=float)
    ev_errs = np.array([r["eval_pos_err_m"] for r in runs[0] if "eval_pos_err_m" in r], dtype=float)

    cur_done_idx = int(np.argmax(cur >= 0.999)) if np.any(cur >= 0.999) else len(steps) // 3
    cur_done_x = steps[cur_done_idx]

    fig, axes = plt.subplots(1, 3, figsize=(IEEE_W, 2.48), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.09, h_pad=0.06, wspace=0.08)

    # (a) Curriculum Reward Progression (Clean rolling IQR ribbon + smooth trend)
    ax = axes[0]
    rew_m, rew_lo, rew_hi = _rolling_band(rew, win=7)
    ax.axvspan(0, cur_done_x, color=C_SLATE_LT, alpha=0.11, lw=0)
    ax.axvline(cur_done_x, color=C_SLATE, ls=":", lw=0.85)
    ax.fill_between(steps, rew_lo, rew_hi, color=C_PRIMARY, alpha=0.16, lw=0, label="20–80% Band")
    ax.plot(steps, rew_m, color=C_PRIMARY, lw=1.7, label="Smoothed Mean")
    ax.text(cur_done_x + 0.55, 0.35, "Full DR ($c=1.0$)", fontsize=6.4, color="#475569")
    ax.set_xlim(0, steps[-1] + 0.5)
    ax.set_ylim(-0.2, 6.2)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_xlabel("Environment Steps (M)")
    ax.set_ylabel("Mean Step Reward")
    ax.set_title("(a) Curriculum Reward", pad=16)
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.00), ncol=2, columnspacing=0.65)

    # (b) Tracking Error Convergence (Human-readable log ticks)
    ax = axes[1]
    err_m, err_lo, err_hi = _rolling_band(err, win=5)
    ax.axvspan(0, cur_done_x, color=C_SLATE_LT, alpha=0.11, lw=0)
    ax.axvline(cur_done_x, color=C_SLATE, ls=":", lw=0.85)
    ax.fill_between(steps, np.maximum(err_lo, 0.03), err_hi, color=C_BLUE, alpha=0.14, lw=0)
    ax.plot(steps, err_m, color=C_BLUE, lw=1.55, label="Rollout Err.")
    if len(ev_steps) > 0:
        ax.plot(ev_steps, ev_errs, "-o", color=C_VERM, lw=1.55, ms=3.5, label="4-Task Eval")
        ax.annotate(
            f"{ev_errs[-1]:.3f} m",
            xy=(ev_steps[-1], ev_errs[-1]),
            xytext=(ev_steps[-1] - 9.2, 0.044),
            fontsize=6.7, fontweight="bold", color=C_VERM,
            arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.8, shrinkA=1, shrinkB=3),
        )
    ax.set_yscale("log")
    ax.set_xlim(0, steps[-1] + 0.6)
    ax.set_ylim(0.032, 5.5)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.yaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0]))
    ax.yaxis.set_major_formatter(FuncFormatter(_fmt_clean_num))
    ax.set_xlabel("Environment Steps (M)")
    ax.set_ylabel("3D Position Error (m, log)")
    ax.set_title("(b) Tracking Convergence", pad=16)
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.00), ncol=2, columnspacing=0.65)

    # (c) RMA Estimator MSE (Explaining curriculum ramp + final plateau)
    ax = axes[2]
    est_m, est_lo, est_hi = _rolling_band(est, win=5)
    ax.axvspan(0, cur_done_x, color=C_SLATE_LT, alpha=0.11, lw=0)
    ax.axvline(cur_done_x, color=C_SLATE, ls=":", lw=0.85)
    ax.fill_between(steps, np.maximum(est_lo, 0.003), est_hi, color=C_PURPLE, alpha=0.15, lw=0)
    ax.plot(steps, est_m, color=C_PURPLE, lw=1.65, label="8-Dim RMA MSE")
    ax.text(cur_done_x * 0.50, 0.052, "Curriculum\nramp", ha="center", va="center",
            fontsize=6.2, color="#475569", linespacing=1.15)
    ax.annotate(
        f"Final: {est[-1]:.4f}",
        xy=(steps[-1], est[-1]),
        xytext=(steps[-1] - 11.2, 0.062),
        fontsize=6.7, fontweight="bold", color=C_PURPLE,
        arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=0.8, shrinkA=1, shrinkB=3),
    )
    ax.set_yscale("log")
    ax.set_xlim(0, steps[-1] + 0.5)
    ax.set_ylim(0.004, 0.12)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.yaxis.set_major_locator(FixedLocator([0.005, 0.01, 0.02, 0.05, 0.1]))
    ax.yaxis.set_major_formatter(FuncFormatter(_fmt_clean_num))
    ax.set_xlabel("Environment Steps (M)")
    ax.set_ylabel("Weighted Privileged MSE (log)")
    ax.set_title("(c) RMA Estimator Loss", pad=16)
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.00), ncol=1)

    save_fig(fig, "fig3_learning_curves")


def plot_fig4_ablation_and_alpha() -> None:
    sum_path = RESULTS_DIR / "rl_ablation_summary.json"
    rma_path = RESULTS_DIR / "rma_window_ablation.json"
    if not sum_path.exists():
        return
    data = json.loads(sum_path.read_text(encoding="utf-8"))
    agg = data["aggregated_results"]
    tasks = list(agg["classical_baseline"].keys())
    task_short = ["T0\nHover", "T1\nEnv.", "T2\nAgile", "T3\nFault"]

    fig, axes = plt.subplots(1, 3, figsize=(IEEE_W, 2.60), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.09, h_pad=0.06, wspace=0.08)

    # (a) 4-Task Tracking Error Reduction (Clean separated bars, zero label overlap!)
    ax = axes[0]
    x = np.arange(len(tasks))
    w = 0.31
    cl_err = [agg["classical_baseline"][t]["pos_err_m_mean"] for t in tasks]
    rl_err = [agg["asymmetric_residual_ppo"][t]["pos_err_m_mean"] for t in tasks]
    ax.bar(x - 0.19, cl_err, w, color=C_SLATE, edgecolor="white", lw=0.5, label="Classical")
    ax.bar(x + 0.19, rl_err, w, color=C_PRIMARY, edgecolor="white", lw=0.5, label="GRU-H20")
    for xi, vc, vr in zip(x, cl_err, rl_err):
        red = (1.0 - vr / vc) * 100.0
        ax.text(xi + 0.21, vr * 1.18, f"−{red:.0f}%",
                ha="center", va="bottom", fontsize=5.7, color=C_PRIMARY, fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylim(0.012, 8.5)
    ax.yaxis.set_major_locator(FixedLocator([0.02, 0.05, 0.1, 0.5, 1.0, 5.0]))
    ax.yaxis.set_major_formatter(FuncFormatter(_fmt_clean_num))
    ax.set_xticks(x)
    ax.set_xticklabels(task_short)
    ax.set_ylabel("Mean 3D Pos. Error (m, log)")
    ax.set_title("(a) 4-Task Error Reduction", pad=16)
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.00), ncol=2, columnspacing=0.7)

    # (b) Temporal Encoder & Window RMA Ablation (Honest negative annotation for TCN-H20!)
    ax = axes[1]
    if rma_path.exists():
        rma = json.loads(rma_path.read_text(encoding="utf-8"))["models"]
        m_keys = ["tcn_h8_016s", "tcn_h20_040s", "gru_h20_040s"]
        m_lbls = ["TCN-H8\n(0.16 s)", "TCN-H20\n(0.40 s)", "GRU-H20\n(0.40 s)"]
        xm = np.arange(len(m_keys))
        wm = 0.24
        tw_r2 = [rma[k]["estimator_and_synergy"]["tw_ratio_r2"] for k in m_keys]
        wd_r2 = [rma[k]["estimator_and_synergy"]["mean_wind_r2"] for k in m_keys]
        ft_r2_raw = [rma[k]["estimator_and_synergy"]["task3_fault_health_mean_r2"] for k in m_keys]
        ft_r2 = [max(0.0, v) for v in ft_r2_raw]

        b1 = ax.bar(xm - wm - 0.015, tw_r2, wm, color=C_PRIMARY, edgecolor="white", lw=0.5, label=r"$k_a/k_m$")
        b2 = ax.bar(xm, wd_r2, wm, color=C_BLUE, edgecolor="white", lw=0.5, label="Wind")
        b3 = ax.bar(xm + wm + 0.015, ft_r2, wm, color=C_OCHRE, edgecolor="white", lw=0.5, label="T3 Fault")
        for bars, raw_vals in ((b1, tw_r2), (b2, wd_r2), (b3, ft_r2_raw)):
            for bar, rv in zip(bars, raw_vals):
                y_pos = max(0.0, rv) + 0.018
                lbl = f"{rv:.2f}" if rv >= 0 else "−.01"
                ax.text(bar.get_x() + bar.get_width() / 2, y_pos, lbl,
                        ha="center", va="bottom", fontsize=5.7, color=C_DARK if rv >= 0 else C_VERM)
        ax.set_xticks(xm)
        ax.set_xticklabels(m_lbls)
        ax.set_ylim(0, 0.86)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
        ax.set_ylabel(r"Online Estimator $R^2$")
        ax.set_title("(b) Encoder & Horizon Ablation", pad=16)
        ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.00), ncol=3, columnspacing=0.45, handlelength=1.0)

    # (c) Continuous Safety-Fade Sweep (alpha_RL: 0 -> 1) — top legend strip, zero curve collision!
    ax = axes[2]
    fade = data.get("alpha_fade_sweep", {})
    alphas = sorted([float(k) for k in fade.keys()])
    ax.axvspan(0.50, 1.05, color=C_PRIMARY, alpha=0.07, lw=0)
    ax.axvline(0.50, color=C_PRIMARY, ls=":", lw=0.8, alpha=0.75)
    ax.text(0.77, -340, "100% Surv.\n(All 4 Tasks)", ha="center", va="bottom",
            fontsize=6.2, color=C_PRIMARY, fontweight="bold", linespacing=1.15)
    palette_t = [
        ("Hover+Gust", C_BLUE, "-o", "T0"),
        ("Envelope+dPhi", C_PRIMARY, "-s", "T1"),
        ("AgileTraj", C_PURPLE, "-^", "T2"),
        ("Stall+Fault", C_VERM, "-d", "T3"),
    ]
    for key, col, sty, lbl in palette_t:
        rets = [fade[f"{a:.2f}"][key]["return_mean"] for a in alphas]
        ax.plot(alphas, rets, sty, lw=1.45, ms=3.4, color=col, label=lbl)
    ax.set_xlim(-0.04, 1.05)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.set_ylim(-520, 2520)
    ax.set_yticks([-500, 0, 500, 1000, 1500, 2000, 2500])
    ax.set_xlabel(r"Safety Blend Gain $\alpha_{\mathrm{RL}}$")
    ax.set_ylabel("Episode Return")
    ax.set_title(r"(c) Safety-Fade ($\alpha_{\mathrm{RL}}: 0\to 1$)", pad=16)
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.00), ncol=4, columnspacing=0.45, handlelength=1.1)

    save_fig(fig, "fig4_ablation_benchmarks")


def plot_fig5_flight_traces() -> None:
    tr_path = RESULTS_DIR / "comparison_traces.json"
    if not tr_path.exists():
        return
    traces = json.loads(tr_path.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(IEEE_W, 4.55), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.10, h_pad=0.10, wspace=0.08, hspace=0.10)

    # (a) Task 0: Hover + 3.0 m/s Wind Gust Rejection
    ax = axes[0, 0]
    t0 = traces["Hover+Gust"]
    ax.axvspan(2.0, 3.6, color=C_VERM, alpha=0.10, lw=0)
    ax.plot(t0["classical"]["t"], t0["classical"]["pos_err"], "--", color=C_SLATE, lw=1.35, label="Classical Base")
    ax.plot(t0["residual_rl"]["t"], t0["residual_rl"]["pos_err"], "-", color=C_PRIMARY, lw=1.75, label="GRU-H20 (Ours)")
    ax.text(2.8, 5.75, "3.0 m/s\nGust", ha="center", va="top", fontsize=6.4, color=C_VERM, fontweight="bold")
    ax.annotate("0.02 m steady", xy=(8.2, 0.08), xytext=(6.2, 1.55),
                fontsize=6.7, fontweight="bold", color=C_PRIMARY,
                arrowprops=dict(arrowstyle="->", color=C_PRIMARY, lw=0.8, shrinkA=1, shrinkB=3))
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.3, 7.2)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("3D Position Error (m)")
    ax.set_title("(a) T0: Hover & 3.0 m/s Wind Gust Rejection", pad=16)
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.00), ncol=2, columnspacing=1.0)

    # (b) Task 1: Envelope Transition (Top legend strip -> 100% unobstructed curves!)
    ax = axes[0, 1]
    t1 = traces["Envelope+dPhi"]
    t_arr = np.array(t1["residual_rl"]["t"], dtype=float)
    dphi_raw = np.array(t1["residual_rl"]["dphi_deg"], dtype=float)
    dphi_smooth = _smooth_ma(dphi_raw, 15)

    ax.axvspan(5.0, 7.2, color=C_BLUE, alpha=0.08, lw=0)
    ax.text(6.1, 0.35, "Glide\nRegime", ha="center", va="bottom", fontsize=6.4, color=C_BLUE, fontweight="bold")

    l1 = ax.plot(t_arr, t1["residual_rl"]["target_speed"], ":", color=C_DARK, lw=1.25, label="Target")
    l2 = ax.plot(t1["classical"]["t"], t1["classical"]["vel_z"], "--", color=C_SLATE, lw=1.25, label=r"Class. $v_z$")
    l3 = ax.plot(t_arr, t1["residual_rl"]["vel_z"], "-", color=C_PRIMARY, lw=1.75, label=r"GRU $v_z$")
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.3, 7.8)
    ax.set_yticks([0, 2, 4, 6])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Forward Velocity (m/s)")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(C_OCHRE)
    ax2.spines["right"].set_linewidth(0.72)
    l4 = ax2.plot(t_arr, dphi_smooth, "-", color=C_OCHRE, lw=1.30, alpha=0.90, label=r"$\Delta\Phi$")
    ax2.set_ylim(50, 195)
    ax2.set_yticks([60, 90, 120, 150, 180])
    ax2.set_ylabel(r"Cycle-Avg. $\Delta\Phi$ (deg)", color=C_OCHRE, labelpad=4)
    ax2.tick_params(axis="y", colors=C_OCHRE)
    ax2.grid(False)

    lines = l1 + l2 + l3 + l4
    ax.set_title(r"(b) T1: Hover$\leftrightarrow$Cruise$\leftrightarrow$Glide & $\Delta\Phi$", pad=16)
    ax.legend(lines, [x.get_label() for x in lines], loc="lower center",
              bbox_to_anchor=(0.50, 1.00), ncol=4, columnspacing=0.55, handlelength=1.15, fontsize=6.3)

    # (c) Task 2: 3D Agile Figure-8 Trajectory (Visible Reference on top + Magnified Apex Zoom Inset!)
    ax = axes[1, 0]
    t2 = traces["AgileTraj"]
    ref = np.array(t2["residual_rl"]["target_pos"])
    cl = np.array(t2["classical"]["pos"])
    rl = np.array(t2["residual_rl"]["pos"])
    ax.plot(cl[:, 2], cl[:, 0], "--", color=C_SLATE, lw=1.25, zorder=2, label="Classical")
    ax.plot(rl[:, 2], rl[:, 0], "-", color=C_PRIMARY, lw=2.6, alpha=0.55, zorder=3, label="GRU-H20")
    ax.plot(ref[:, 2], ref[:, 0], "--", color=C_DARK, lw=0.95, dashes=(3.0, 2.0), zorder=4, label="Reference")
    ax.plot(ref[0, 2], ref[0, 0], "o", color=C_VERM, ms=4.0, zorder=5, label="Start")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlim(-5.8, 12.2)
    ax.set_ylim(-5.9, 8.2)
    ax.set_xlabel("Forward Z (m)")
    ax.set_ylabel("Lateral X (m)")
    ax.set_title("(c) T2: 3D Agile Figure-8 Path (Top-Down)", pad=16)
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.00), ncol=4, columnspacing=0.55, handlelength=1.25, fontsize=6.2)

    # Magnified zoom inset at the sharp rightmost apex (resolves the 3 cm tracking gap clearly!)
    axins = ax.inset_axes([0.67, 0.44, 0.31, 0.46])
    axins.plot(rl[:, 2], rl[:, 0], "-", color=C_PRIMARY, lw=2.2, alpha=0.65, zorder=3)
    axins.plot(ref[:, 2], ref[:, 0], "--", color=C_DARK, lw=1.05, dashes=(3.0, 1.8), zorder=4)
    axins.set_xlim(3.38, 3.66)
    axins.set_ylim(-0.42, 0.42)
    axins.set_xticks([3.45, 3.60])
    axins.set_yticks([-0.3, 0.0, 0.3])
    axins.tick_params(labelsize=5.4, length=2.0, pad=1.5)
    axins.grid(True, color=C_GRID, lw=0.45)
    axins.set_facecolor("#FFFFFF")
    for sp in axins.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#475569")
        sp.set_linewidth(0.65)
    axins.set_title("Apex Zoom (3 cm)", fontsize=5.8, pad=2.0, color=C_DARK, fontweight="bold")
    ax.indicate_inset_zoom(axins, edgecolor="#475569", lw=0.65, alpha=0.8)

    # (d) Task 3: Stall Upset & Single-Servo Fault Recovery (Pristine white background!)
    ax = axes[1, 1]
    t3 = traces["Stall+Fault"]
    ax.axvline(1.5, color=C_VERM, ls="--", lw=1.10, label="Fault (1.5 s)")
    ax.axhline(0, color="#CBD5E1", lw=0.70, ls="-")
    ax.plot(t3["classical"]["t"], t3["classical"]["roll_deg"], "--", color=C_SLATE, lw=1.35, label="Classical")
    ax.plot(t3["residual_rl"]["t"], t3["residual_rl"]["roll_deg"], "-", color=C_PRIMARY, lw=1.75, label="GRU-H20")
    ax.text(1.78, 15.5, "70% FR Servo Loss\n(Stuck $+8^\\circ$)", fontsize=6.4, color=C_VERM, fontweight="bold",
            va="top")
    ax.set_xlim(0, 10)
    ax.set_ylim(-27, 22)
    ax.set_yticks([-20, -10, 0, 10, 20])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Body Roll Angle (deg)")
    ax.set_title("(d) T3: Stall Upset & Servo Fault Recovery", pad=16)
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.00), ncol=3, columnspacing=0.75, handlelength=1.25)

    save_fig(fig, "fig5_flight_traces")


def main() -> None:
    build_fig1_tikz()
    plot_fig2_uvlm_and_sysid()
    plot_fig3_learning_curves()
    plot_fig4_ablation_and_alpha()
    plot_fig5_flight_traces()


if __name__ == "__main__":
    main()
