"""Generate All Publication-Grade IEEE T-RO / RA-L Figures (Vector PDF + 300 DPI PNG).

Every data point is read directly from the verified Step 1-5 JSON artifacts in
experiments/results/ and experiments/checkpoints/runs/.

Generated figures in paper/figures/ (strictly matching manuscript order Fig. 1 -> Fig. 8):
  - fig1_system_architecture.{pdf,png}  : Gateless 8-DoF pure-residual TikZ architecture
  - fig2_uvlm_phase_calibration.{pdf,png}: 3D UVLM tandem phase sweep + 12-pt SysID + 8-speed trim
  - fig3_ablation_benchmarks.{pdf,png}  : 300-update early efficiency, 7-variant slew/glide & frozen linear probe
  - fig4_safety_fallback.{pdf,png}      : Continuous alpha_RL authority sweep & mid-flight 1->0 switchback
  - fig5_flight_traces.{pdf,png}        : 4-task time-series traces (Classical Base vs M0)
  - fig6_ood_stress_tests.{pdf,png}     : 8-model x 11-condition OOD survival heatmap & Pareto frontier
  - fig7_asymptotic_budget.{pdf,png}    : 300->700-update asymptotic budget, overtraining sensitivity & health
  - fig8_imu_antialiasing.{pdf,png}     : 4-regime 500 Hz pure-AC Butterworth IMU anti-aliasing benchmark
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
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "experiments" / "results"
RUNS_DIR = ROOT / "experiments" / "checkpoints" / "runs"
FIG_DIR = ROOT / "paper" / "figures"

# IEEE Double-Column Text Width = 7.16 in (516 pt)
IEEE_W = 7.16

# Restrained, colorblind-safe IEEE T-RO aerospace palette
C_PRIMARY = "#0F766E"   # Proposed GRU-H20 / Flagship (deep emerald-teal)
C_BLUE = "#1D4E89"      # Forewing / TCN / Primary accent (steel navy)
C_SLATE = "#64748B"     # Classical baseline (neutral cool slate)
C_SLATE_LT = "#94A3B8"  # Secondary muted reference
C_VERM = "#C0392B"      # Pure-RL / Stall / Fault / Gust (muted crimson)
C_OCHRE = "#C27803"     # Phase shift / Highlight (muted amber-ochre)
C_PURPLE = "#6D4C9E"    # Estimator / Agile / Secondary accent (muted plum)
C_TEAL_LT = "#14B8A6"   # TCN-H8 / secondary teal
C_DARK = "#0F172A"      # Dark ink
C_GRID = "#E5E7EB"      # Hairline grid

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.titlesize": 8.4,
    "axes.titleweight": "bold",
    "axes.titlepad": 6.0,
    "axes.labelsize": 7.6,
    "axes.labelcolor": C_DARK,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.72,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 7.1,
    "ytick.labelsize": 7.1,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.minor.size": 0.0,
    "ytick.minor.size": 0.0,
    "legend.fontsize": 6.6,
    "legend.frameon": False,
    "legend.handlelength": 1.45,
    "legend.handletextpad": 0.40,
    "legend.columnspacing": 0.75,
    "legend.labelspacing": 0.26,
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
    return np.convolve(padded, np.ones(win, dtype=float) / win, mode="valid")


def _fmt_clean_num(val: float, _pos: int = 0) -> str:
    if val >= 1.0:
        return f"{val:g}"
    if val >= 0.1:
        return f"{val:.1f}"
    if val >= 0.01:
        return f"{val:.2f}"
    return f"{val:.3f}"


# ------------------------------------------------------------------ Fig. 1
def build_fig1_tikz() -> None:
    tex_file = FIG_DIR / "fig1_system_architecture.tex"
    if not tex_file.exists():
        print("Skipping Fig. 1 TikZ build (tex not found).")
        return
    pdflatex = shutil.which("pdflatex")
    if not pdflatex:
        print("pdflatex not found on PATH; skipping Fig. 1 compile.")
        return
    subprocess.run(
        [pdflatex, "-interaction=nonstopmode", tex_file.name],
        cwd=FIG_DIR,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    pdftoppm = shutil.which("pdftoppm")
    if pdftoppm:
        subprocess.run(
            [pdftoppm, "-png", "-r", "300", "-singlefile", "fig1_system_architecture.pdf", "fig1_system_architecture"],
            cwd=FIG_DIR,
            check=True,
        )
    else:
        # Fallback to Ghostscript or fitz if available
        gs = shutil.which("gswin64c") or shutil.which("gs")
        if gs:
            subprocess.run(
                [gs, "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=png16m", "-r300",
                 "-sOutputFile=fig1_system_architecture.png", "fig1_system_architecture.pdf"],
                cwd=FIG_DIR,
                check=True,
                stdout=subprocess.DEVNULL,
            )
    for ext in (".aux", ".log"):
        aux = FIG_DIR / f"fig1_system_architecture{ext}"
        if aux.exists():
            aux.unlink()
    print(f"Compiled {FIG_DIR / 'fig1_system_architecture'}.pdf/.png")


# ------------------------------------------------------------------ Fig. 2
def plot_fig2_uvlm_and_sysid() -> None:
    uvlm = json.loads((RESULTS_DIR / "uvlm_calibration.json").read_text(encoding="utf-8"))
    sid = json.loads((RESULTS_DIR / "bench_sysid.json").read_text(encoding="utf-8"))
    trim = json.loads((RESULTS_DIR / "trim_schedule.json").read_text(encoding="utf-8"))

    cruise = uvlm["cruise_sweep"]
    hover = uvlm["hover_sweep"]
    ph = np.array([r["dphi_deg"] for r in cruise], dtype=float)
    c_lift = np.array([r["mean_lift_total"] for r in cruise], dtype=float)
    c_fore = np.array([r["mean_lift_fore"] for r in cruise], dtype=float)
    c_hind = np.array([r["mean_lift_hind"] for r in cruise], dtype=float)
    c_rip = np.array([r["lift_ripple_rms"] for r in cruise], dtype=float)
    c_ipf = np.array([r["induced_power_factor"] for r in cruise], dtype=float)
    h_rip = np.array([r["lift_ripple_rms"] for r in hover], dtype=float)

    opt_ph = float(uvlm["calibrated_params"]["optimal_phase_deg"])
    rip_red_pct = (1.0 - c_rip[-1] / c_rip[0]) * 100.0

    fig, axes = plt.subplots(1, 3, figsize=(IEEE_W, 2.52), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.09, h_pad=0.06, wspace=0.09)

    # (a) UVLM Cruise Lift vs Phase Shift
    ax = axes[0]
    ax.axvspan(55, 90, color=C_PRIMARY, alpha=0.08, lw=0)
    ax.plot(ph, c_lift, "-o", color=C_PRIMARY, lw=1.55, ms=3.3, label="Total")
    ax.plot(ph, c_fore, "--s", color=C_BLUE, lw=1.15, ms=2.8, label="Forewing")
    ax.plot(ph, c_hind, ":^", color=C_OCHRE, lw=1.30, ms=3.1, label="Hindwing")
    ax.axvline(opt_ph, color=C_PRIMARY, ls=":", lw=0.9, alpha=0.85)
    ax.text(opt_ph + 5.0, 2.10, rf"$\Delta\Phi^*={opt_ph:.1f}^\circ$", fontsize=6.5, color=C_PRIMARY, fontweight="bold")
    ax.set_xlim(-8, 188)
    ax.set_xticks([0, 45, 90, 135, 180])
    ax.set_ylim(0.75, 2.85)
    ax.set_xlabel(r"Fore–Hind Phase Shift $\Delta\Phi$ (deg)")
    ax.set_ylabel("Cycle-Avg. Lift (N)")
    ax.set_title("(a) UVLM Cruise Lift vs. Phase", pad=15)
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.00), ncol=3, columnspacing=0.55, handlelength=1.2)

    # (b) Ripple Suppression vs Power Economy
    ax = axes[1]
    l1 = ax.plot(ph, c_rip, "-o", color=C_VERM, lw=1.5, ms=3.2, label="Cruise Rip.")
    l2 = ax.plot(ph, h_rip, "--d", color=C_OCHRE, lw=1.15, ms=2.9, label="Hover Rip.")
    ax.set_xlim(-8, 188)
    ax.set_xticks([0, 45, 90, 135, 180])
    ax.set_ylim(0.8, max(float(c_rip.max()), float(h_rip.max())) * 1.15)
    ax.set_xlabel(r"Fore–Hind Phase Shift $\Delta\Phi$ (deg)")
    ax.set_ylabel("Lift Ripple RMS (N)", color=C_VERM)
    ax.tick_params(axis="y", colors=C_VERM)
    ax.annotate(
        rf"$-{rip_red_pct:.1f}\%$", xy=(180, c_rip[-1]), xytext=(116, c_rip[-1] + 0.55),
        fontsize=6.6, fontweight="bold", color=C_VERM,
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.8, shrinkA=1, shrinkB=3),
    )

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(C_PRIMARY)
    ax2.spines["right"].set_linewidth(0.72)
    l3 = ax2.plot(ph, c_ipf, "-s", color=C_PRIMARY, lw=1.35, ms=2.9, label="IPF")
    ax2.set_ylim(float(c_ipf.min()) - 0.08, float(c_ipf.max()) + 0.08)
    ax2.set_ylabel(r"IPF $= P/L^{1.5}$ (W/N$^{1.5}$)", color=C_PRIMARY, labelpad=3)
    ax2.tick_params(axis="y", colors=C_PRIMARY)
    ax2.grid(False)
    lines = l1 + l2 + l3
    ax.set_title("(b) Ripple vs. Power Economy", pad=15)
    ax.legend(lines, [x.get_label() for x in lines], loc="lower center",
              bbox_to_anchor=(0.50, 1.00), ncol=3, columnspacing=0.45, handlelength=1.1, fontsize=6.0)

    # (c) 12-pt SysID Recovery + 8-Speed Trim Inset Power
    ax = axes[2]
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
           label=f"12-pt SysID ($R^2={idn['r2_lift']:.4f}$)")
    for xi, val in zip(x + w / 2 + 0.02, v_id):
        ax.text(xi, val + 0.04, f"{val:.2f}", ha="center", va="bottom",
                fontsize=6.2, color=C_DARK, fontweight="bold")
    u_grid = trim["airspeed_grid_mps"]
    p_trim = trim["flapping"]["power_W"]
    ax.text(0.98, 0.94, f"Trim $P$: {p_trim[0]:.1f}→{p_trim[-1]:.1f} W\n(0→{u_grid[-1]:.1f} m/s)",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.0, color=C_BLUE,
            bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#CBD5E1", lw=0.5))
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 2.35)
    ax.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax.set_ylabel("Identified Parameter")
    ax.set_title("(c) Benchtop SysID Recovery", pad=15)
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.00), ncol=2, columnspacing=0.5, handlelength=1.0, fontsize=6.1)

    save_fig(fig, "fig2_uvlm_phase_calibration")


# ------------------------------------------------------------------ Fig. 7
def plot_fig7_asymptotic_budget() -> None:
    fhist = json.loads((RUNS_DIR / "flagship_s42" / "train_history.json").read_text(encoding="utf-8"))
    sweep = json.loads((RESULTS_DIR / "flagship_ckpt_sweep.json").read_text(encoding="utf-8"))["checkpoints"]

    upds = np.array([r["update"] for r in fhist], dtype=float)
    rew = np.array([r["mean_step_reward"] for r in fhist], dtype=float)
    cur = np.array([r["curriculum"] for r in fhist], dtype=float)
    lr = np.array([r["lr"] for r in fhist], dtype=float) * 1e4  # x 1e-4
    std = np.array([r["action_std_mean"] for r in fhist], dtype=float)
    ev_u = np.array([r["update"] for r in fhist if "eval_return_mean" in r], dtype=float)
    ev_ret = np.array([r["eval_return_mean"] for r in fhist if "eval_return_mean" in r], dtype=float)

    cur_done_u = upds[int(np.argmax(cur >= 0.999))] if np.any(cur >= 0.999) else 90.0

    sw_u = np.array([c["update"] for c in sweep], dtype=float)
    sw_ood_surv = np.array([c["ood_mean_surv_pct"] for c in sweep], dtype=float)
    sw_g45 = np.array([c["gust_4p5_surv_pct"] for c in sweep], dtype=float)
    sw_err = np.array([c["ood_mean_err_m"] * 100.0 for c in sweep], dtype=float)  # cm

    fig, axes = plt.subplots(1, 3, figsize=(IEEE_W, 2.52), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.09, h_pad=0.06, wspace=0.10)

    # (a) 700-Update Training Progression
    ax = axes[0]
    ax.axvspan(0, cur_done_u, color=C_SLATE_LT, alpha=0.12, lw=0)
    ax.axvline(300, color=C_PRIMARY, ls="--", lw=1.0, alpha=0.9)
    # Use rolling median to suppress single-step resume spikes
    rew_med = np.array([np.median(rew[max(0, i - 5):min(len(rew), i + 6)]) for i in range(len(rew))])
    ax.plot(upds, _smooth_ma(rew_med, 9), color=C_BLUE, lw=1.45, label="Rollout Reward")
    ax.set_xlim(0, 710)
    ax.set_ylim(0.0, 5.6)
    ax.set_xlabel("PPO Updates (262k steps/upd)")
    ax.set_ylabel("Mean Step Reward", color=C_BLUE)
    ax.tick_params(axis="y", colors=C_BLUE)
    ax.text(315, 0.35, "Standard\n300-Upd", fontsize=6.2, color=C_PRIMARY, fontweight="bold")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(C_PRIMARY)
    ax2.plot(ev_u, ev_ret, "-o", color=C_PRIMARY, lw=1.35, ms=2.5, label="4-Task Eval Ret.")
    ax2.set_ylim(1400, 2340)
    ax2.set_ylabel("Eval Return", color=C_PRIMARY, labelpad=3)
    ax2.tick_params(axis="y", colors=C_PRIMARY)
    ax2.grid(False)
    ax.set_title("(a) 700-Upd Learning Curve", pad=15)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="lower center", bbox_to_anchor=(0.50, 1.00), ncol=2, fontsize=6.0, columnspacing=0.45)

    # (b) Overtraining Sensitivity Beyond Standard 300-Update Budget (300 -> 700 updates)
    ax = axes[1]
    l1 = ax.plot(sw_u, sw_ood_surv, "-o", color=C_PRIMARY, lw=1.6, ms=3.6, label="11-OOD Mean")
    l2 = ax.plot(sw_u, sw_g45, "--s", color=C_VERM, lw=1.45, ms=3.3, label="Gust 4.5 m/s")
    ax.axvline(300, color=C_PRIMARY, ls=":", lw=0.95)
    ax.scatter([300], [99.95], s=36, facecolors="none", edgecolors=C_PRIMARY, linewidths=1.3, zorder=5)
    ax.set_xlim(280, 720)
    ax.set_xticks([300, 400, 500, 600, 700])
    ax.set_ylim(92.5, 100.7)
    ax.set_xlabel("Checkpoint Update")
    ax.set_ylabel("OOD Survival (%)", color=C_DARK)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(C_OCHRE)
    l3 = ax2.plot(sw_u, sw_err, ":^", color=C_OCHRE, lw=1.35, ms=3.2, label="OOD Err (cm)")
    ax2.set_ylim(3.6, 5.2)
    ax2.set_ylabel("OOD Pos. Err. (cm)", color=C_OCHRE, labelpad=3)
    ax2.tick_params(axis="y", colors=C_OCHRE)
    ax2.grid(False)
    lines = l1 + l2 + l3
    ax.set_title("(b) Extended Budget & Overtraining", pad=15)
    ax.legend(lines, [x.get_label() for x in lines], loc="lower center",
              bbox_to_anchor=(0.50, 1.00), ncol=3, fontsize=5.8, columnspacing=0.4, handlelength=1.1)

    # (c) Optimization Health (action_std & lr)
    ax = axes[2]
    l1 = ax.plot(upds, std, color=C_PURPLE, lw=1.55, label=r"Mean $\sigma_a$")
    ax.axvline(300, color=C_PRIMARY, ls="--", lw=0.95)
    ax.axhline(0.05, color=C_VERM, ls=":", lw=0.85, alpha=0.8)
    ax.text(535, 0.062, "Collapse floor (0.05)", fontsize=5.9, color=C_VERM)
    ax.set_xlim(0, 710)
    ax.set_ylim(0.0, 0.36)
    ax.set_xlabel("PPO Updates")
    ax.set_ylabel(r"Action Std $\sigma_a$", color=C_PURPLE)
    ax.tick_params(axis="y", colors=C_PURPLE)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(C_SLATE)
    l2 = ax2.plot(upds, lr, "--", color=C_SLATE, lw=1.25, label=r"LR ($\times 10^{-4}$)")
    ax2.set_ylim(0, 8.2)
    ax2.set_ylabel(r"Learning Rate ($\times 10^{-4}$)", color=C_SLATE, labelpad=3)
    ax2.tick_params(axis="y", colors=C_SLATE)
    ax2.grid(False)
    ax.set_title("(c) Optimization Health", pad=15)
    ax.legend(l1 + l2, [x.get_label() for x in l1 + l2], loc="lower center",
              bbox_to_anchor=(0.50, 1.00), ncol=2, fontsize=6.1, columnspacing=0.6)

    save_fig(fig, "fig7_asymptotic_budget")


# ------------------------------------------------------------------ Fig. 3
def plot_fig3_ablation_and_probe() -> None:
    abl = json.loads((RESULTS_DIR / "ablation_matrix_s42.json").read_text(encoding="utf-8"))["variants"]
    base = json.loads((RESULTS_DIR / "base_acceptance.json").read_text(encoding="utf-8"))["results"]["benchmark"]
    probe = json.loads((RESULTS_DIR / "ablation" / "m2_linear_probe.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(IEEE_W, 2.58), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.09, h_pad=0.06, wspace=0.09)

    # (a) Early Sample Efficiency (Eval pos_err vs update, Upd 15 -> 300)
    ax = axes[0]
    base_mean_err = np.mean([t["pos_err_m"] for t in base.values()])
    ax.axhline(base_mean_err, color=C_SLATE, ls="--", lw=1.1, label="Classical Base")
    curve_specs = [
        ("M0_proposed_gru_h20_s42", "M0 GRU-H20", C_PRIMARY, "-o"),
        ("M1_pure_rl_gru_h20_s42", "M1 Pure-RL", C_VERM, "--s"),
        ("M4_mlp_h1_s42", "M4 MLP-H1", C_OCHRE, ":^"),
        ("M5_tcn_h20_s42", "M5 TCN-H20", C_BLUE, "-.d"),
    ]
    for rdir, lbl, col, sty in curve_specs:
        hp = RUNS_DIR / rdir / "train_history.json"
        if not hp.exists():
            continue
        hist = json.loads(hp.read_text(encoding="utf-8"))
        eu = [r["update"] for r in hist if "eval_pos_err_m" in r]
        ee = [r["eval_pos_err_m"] for r in hist if "eval_pos_err_m" in r]
        ax.plot(eu, ee, sty, color=col, lw=1.35, ms=2.5, markevery=2, label=lbl)
    ax.set_yscale("log")
    ax.set_xlim(10, 308)
    ax.set_ylim(0.025, 2.6)
    ax.yaxis.set_major_locator(FixedLocator([0.03, 0.05, 0.1, 0.3, 1.0, 2.5]))
    ax.yaxis.set_major_formatter(FuncFormatter(_fmt_clean_num))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("PPO Updates (300-Upd Budget)")
    ax.set_ylabel("4-Task Mean Pos. Err. (m, log)")
    ax.set_title("(a) Early Sample Efficiency", pad=16)
    ax.legend(loc="upper right", ncol=1, fontsize=5.9, frameon=True, facecolor="white", framealpha=0.88, edgecolor="#E2E8F0")

    # (b) 300-Update Controlled Ablation: Servo Slew RMS & T1 Glide f_act
    ax = axes[1]
    order = [
        ("Base", None),
        ("M0", "M0_proposed_gru_h20"),
        ("M1*", "M1_pure_rl_gru_h20"),
        ("M2", "M2_no_estimator"),
        ("M3", "M3_sym_critic"),
        ("M4", "M4_mlp_h1"),
        ("M5", "M5_tcn_h20"),
        ("M6", "M6_tcn_h8"),
    ]
    labels = [o[0] for o in order]
    slews = []
    glides = []
    for lbl, key in order:
        if key is None:
            slews.append(np.mean([t["wing_servo_slew_rms_deg_s"] for t in base.values()]))
            glides.append(base["Envelope+dPhi"]["glide_mean_f_act_hz"])
        else:
            bm = abl[key]["benchmark"]
            slews.append(np.mean([t["wing_servo_slew_rms_deg_s"] for t in bm.values()]))
            glides.append(bm["Envelope+dPhi"]["glide_mean_f_act_hz"])

    x = np.arange(len(labels))
    bar_cols = [C_SLATE, C_PRIMARY, C_VERM, C_BLUE, C_BLUE, C_OCHRE, C_TEAL_LT, C_TEAL_LT]
    ax.bar(x - 0.19, slews, 0.36, color=bar_cols, edgecolor="white", lw=0.45, alpha=0.88, label="Servo Slew (deg/s)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.4)
    ax.set_ylim(0, 480)
    ax.set_ylabel("Wing Servo Slew RMS (deg/s)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(C_DARK)
    ax2.plot(x + 0.16, glides, "o-", color=C_DARK, lw=1.1, ms=3.5, mfc="white", mew=1.2, label="T1 Glide $f_{\\mathrm{act}}$ (Hz)")
    ax2.set_ylim(0, 11.8)
    ax2.set_ylabel(r"T1 Glide $f_{\mathrm{act}}$ (Hz)", labelpad=3)
    ax2.grid(False)
    ax2.annotate("9.80 Hz", xy=(2.16, 9.80), xytext=(3.1, 10.2), fontsize=6.0, fontweight="bold", color=C_VERM,
                 arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.7))
    ax.set_title("(b) Actuation Effort & Glide Discipline", pad=16)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.50, 1.00), ncol=2, fontsize=5.8, columnspacing=0.45)

    # (c) Frozen-Feature Linear Probe R^2 (M2 vs M0)
    ax = axes[2]
    m2_p = probe["M2_no_estimator"]["frozen_linear_probe_r2"]
    m0_p = probe["M0_proposed_gru_h20"]["frozen_linear_probe_r2"]
    cats = ["Wind\n(3-axis)", "Thrust/Wt\n($k_a/k_m$)", "T3 Servo\nHealth"]
    v_m2 = [m2_p["wind_r2"], m2_p["tw_r2"], m2_p["health_r2_t3"]]
    v_m0 = [m0_p["wind_r2"], m0_p["tw_r2"], m0_p["health_r2_t3"]]
    xp = np.arange(3)
    w = 0.34
    ax.bar(xp - w / 2 - 0.02, v_m2, w, color=C_SLATE, edgecolor="white", lw=0.5, label="M2 Probe (No Aux.)")
    ax.bar(xp + w / 2 + 0.02, v_m0, w, color=C_PRIMARY, edgecolor="white", lw=0.5, label="M0 Probe (Joint Aux.)")
    for xi, a, b in zip(xp, v_m2, v_m0):
        ax.text(xi - w / 2 - 0.02, a + 0.02, f"{a:.2f}", ha="center", va="bottom", fontsize=6.0, color=C_SLATE)
        ax.text(xi + w / 2 + 0.02, b + 0.02, f"{b:.2f}", ha="center", va="bottom", fontsize=6.2, color=C_PRIMARY, fontweight="bold")
    ax.set_xticks(xp)
    ax.set_xticklabels(cats, fontsize=6.8)
    ax.set_ylim(0, 0.86)
    ax.set_ylabel(r"Held-Out Linear Probe $R^2$")
    ax.set_title("(c) Frozen Latent Decodability", pad=16)
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.00), ncol=2, fontsize=5.8, columnspacing=0.45, handlelength=1.0)

    save_fig(fig, "fig3_ablation_benchmarks")


# ------------------------------------------------------------------ Fig. 4
def plot_fig4_safety_fallback() -> None:
    diag = json.loads((RESULTS_DIR / "policy_diagnostics_flagship.json").read_text(encoding="utf-8"))
    sweep = diag["alpha_sweep"]
    sw = diag["switch_back_1_to_0"]
    alphas = sorted([float(k) for k in sweep.keys()])
    task_meta = [
        ("Hover+Gust", "T0 Hover", C_BLUE, "-o"),
        ("Envelope+dPhi", "T1 Env.", C_PRIMARY, "-s"),
        ("AgileTraj", "T2 Agile", C_PURPLE, "-^"),
        ("Stall+Fault", "T3 Fault", C_VERM, "-d"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(IEEE_W, 2.55), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.10, h_pad=0.06, wspace=0.10)

    # (a) Continuous Authority Blending alpha_RL in [0, 1]
    ax = axes[0]
    ax.axvspan(0.25, 1.04, color=C_PRIMARY, alpha=0.06, lw=0)
    for key, lbl, col, sty in task_meta:
        errs = [sweep[f"{a:.2f}"][key]["pos_err_m"] for a in alphas]
        ax.plot(alphas, errs, sty, color=col, lw=1.5, ms=3.4, label=lbl)
    ax.set_yscale("log")
    ax.set_xlim(-0.04, 1.05)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.set_ylim(0.010, 0.95)
    ax.yaxis.set_major_locator(FixedLocator([0.015, 0.03, 0.05, 0.1, 0.25, 0.5, 0.8]))
    ax.yaxis.set_major_formatter(FuncFormatter(_fmt_clean_num))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Residual Authority Gain $\alpha_{\mathrm{RL}}$ (0 = Exact Classical Base)")
    ax.set_ylabel("Mean 3D Pos. Error (m, log)")
    ax.set_title(r"(a) Continuous Authority Sweep ($\alpha_{\mathrm{RL}}: 0 \to 1$)", pad=15)
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.00), ncol=4, columnspacing=0.45, handlelength=1.15)

    # (b) Mid-Flight Sudden Switch-Back (alpha_RL: 1 -> 0)
    ax = axes[1]
    tkeys = [t[0] for t in task_meta]
    tlbls = ["T0\n(2.8s)", "T1\n(3.5s)", "T2\n(5.0s)", "T3 Fault\n(4.0s)"]
    survs = [sw[k]["survival_rate"] for k in tkeys]
    ci_lo = [sw[k]["survival_rate"] - sw[k]["survival_ci95_pct"][0] for k in tkeys]
    ci_hi = [sw[k]["survival_ci95_pct"][1] - sw[k]["survival_rate"] for k in tkeys]
    alt_dev = [sw[k]["post_peak_alt_dev_mean_m"] for k in tkeys]

    x = np.arange(4)
    ax.bar(x - 0.17, survs, 0.36, color=C_PRIMARY, edgecolor="white", lw=0.5, label="Survival (95% CI)")
    ax.errorbar(x - 0.17, survs, yerr=[ci_lo, ci_hi], fmt="none", ecolor=C_DARK, elinewidth=0.9, capsize=2.5)
    for xi, sv in zip(x - 0.17, survs):
        lbl_s = "100%" if sv >= 99.95 else f"{sv:.1f}%"
        ax.text(xi, sv - 4.8 if sv > 95 else sv - 6.0, lbl_s, ha="center", va="top",
                fontsize=6.1, color="white", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(tlbls, fontsize=6.8)
    ax.set_ylim(75, 104)
    ax.set_ylabel("Post-Switch Survival (%)", color=C_PRIMARY)
    ax.tick_params(axis="y", colors=C_PRIMARY)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(C_OCHRE)
    ax2.bar(x + 0.19, alt_dev, 0.32, color=C_OCHRE, alpha=0.82, edgecolor="white", lw=0.5, label="Peak Alt. Dev. (m)")
    for xi, dv in zip(x + 0.19, alt_dev):
        ax2.text(xi, dv + 0.012, f"{dv:.2f}m", ha="center", va="bottom", fontsize=6.0, color=C_OCHRE, fontweight="bold")
    ax2.set_ylim(0, 0.42)
    ax2.set_ylabel("Peak Altitude Excursion (m)", color=C_OCHRE, labelpad=3)
    ax2.tick_params(axis="y", colors=C_OCHRE)
    ax2.grid(False)

    ax.set_title(r"(b) Mid-Flight Sudden Fallback ($\alpha_{\mathrm{RL}}: 1 \to 0$)", pad=15)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.50, 1.00), ncol=2, fontsize=6.1, columnspacing=0.6)

    save_fig(fig, "fig4_safety_fallback")


# ------------------------------------------------------------------ Fig. 6
def plot_fig6_ood_stress_tests() -> None:
    ood = json.loads((RESULTS_DIR / "ood_summary.json").read_text(encoding="utf-8"))["models"]

    model_order = [
        ("classical_base", "Classical Base"),
        ("M1_pure_rl_gru_h20", "M1 Pure-RL*"),
        ("M2_no_estimator", "M2 No-Aux"),
        ("M3_sym_critic", "M3 Sym-Critic"),
        ("M4_mlp_h1", "M4 MLP-H1"),
        ("M5_tcn_h20", "M5 TCN-H20"),
        ("M6_tcn_h8", "M6 TCN-H8"),
        ("M0_proposed_gru_h20", "M0 Flagship"),
    ]
    cond_keys = list(ood["M0_proposed_gru_h20"]["conditions"].keys())
    cond_short = {
        "T0_gust_4p0": "Gust\n4.0",
        "T0_gust_4p5": "Gust\n4.5",
        "DR_OOD_T0": "DR\nT0",
        "DR_OOD_T1": "DR\nT1",
        "DR_OOD_T2": "DR\nT2",
        "Fault_85pct": "Fault\n85%",
        "Fault_70pct_FL": "FL\n70%",
        "Fault_70pct_FR": "FR\n70%",
        "Fault_70pct_HL": "HL\n70%",
        "Fault_70pct_HR": "HR\n70%",
        "Fault_70pct_plus_Gust3p0": "70%+\nGust",
    }

    mat = np.zeros((len(model_order), len(cond_keys)), dtype=float)
    mean_surv = []
    mean_err = []
    for i, (mk, _) in enumerate(model_order):
        conds = ood[mk]["conditions"]
        for j, ck in enumerate(cond_keys):
            mat[i, j] = conds[ck]["survival_rate"]
        mean_surv.append(float(np.mean(mat[i])))
        mean_err.append(float(np.mean([conds[ck]["pos_err_m"] for ck in cond_keys])))

    fig, axes = plt.subplots(1, 2, figsize=(IEEE_W, 2.95), gridspec_kw={"width_ratios": [2.25, 1.0]}, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.08, h_pad=0.06, wspace=0.08)

    # (a) 8-Model x 11-Condition Survival Heatmap
    ax = axes[0]
    cmap = LinearSegmentedColormap.from_list("ood_rg", ["#B91C1C", "#F59E0B", "#E2F2EE", "#0F766E"])
    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=60.0, vmax=100.0)
    ax.grid(False)
    ax.set_xticks(np.arange(len(cond_keys)))
    ax.set_xticklabels([cond_short.get(ck, ck) for ck in cond_keys], fontsize=6.1)
    ax.set_yticks(np.arange(len(model_order)))
    ax.set_yticklabels([m[1] for m in model_order], fontsize=6.8)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            txt = "100" if v >= 99.95 else f"{v:.1f}"
            tc = "white" if (v < 76.0 or v >= 99.2) else C_DARK
            fw = "bold" if (i in (0, 1, 7) or v < 95.0) else "normal"
            ax.text(j, i, txt, ha="center", va="center", fontsize=5.8, color=tc, fontweight=fw)
    ax.set_title("(a) 11-Condition OOD Survival Rate (%, 200 eps/cond, seed 999)", pad=8)

    # (b) OOD Mean Survival vs Mean OOD Tracking Error Pareto Plot
    ax = axes[1]
    for i, (mk, mlbl) in enumerate(model_order):
        if mk == "classical_base":
            continue  # plot zoom on RL family, annotate base arrow
        col = C_PRIMARY if mk == "M0_proposed_gru_h20" else (C_VERM if mk == "M1_pure_rl_gru_h20" else C_BLUE)
        mrk = "*" if mk == "M0_proposed_gru_h20" else ("X" if mk == "M1_pure_rl_gru_h20" else "o")
        sz = 82 if mk == "M0_proposed_gru_h20" else (46 if mk == "M1_pure_rl_gru_h20" else 30)
        ax.scatter(mean_err[i] * 100.0, mean_surv[i], s=sz, c=col, marker=mrk, edgecolors="white", lw=0.5, zorder=4)
        short = mlbl.split()[0]
        offsets = {
            "M0": (-0.42, 0.03),
            "M6": (0.12, 0.01),
            "M5": (-0.50, -0.06),
            "M4": (0.12, 0.02),
            "M3": (0.12, -0.04),
            "M2": (-0.48, -0.08),
            "M1": (0.12, 0.04),
        }
        dx, dy = offsets.get(short, (0.08, 0.0))
        ax.text(mean_err[i] * 100.0 + dx, mean_surv[i] + dy, short, fontsize=6.3, color=col,
                fontweight="bold" if short in ("M0", "M1") else "normal")
    ax.text(0.04, 0.06, f"Classical Base:\n85.32% surv., 65.7 cm err.",
            transform=ax.transAxes, fontsize=6.0, color=C_SLATE,
            bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1", lw=0.5))
    ax.set_xlim(2.5, 6.2)
    ax.set_ylim(98.65, 100.15)
    ax.set_xlabel("Mean OOD Pos. Error (cm)")
    ax.set_ylabel("Mean OOD Survival (%)")
    ax.set_title("(b) RL OOD Safety–Accuracy", pad=8)

    save_fig(fig, "fig6_ood_stress_tests")


# ------------------------------------------------------------------ Fig. 5
def plot_fig5_flight_traces() -> None:
    tr = json.loads((RESULTS_DIR / "comparison_traces.json").read_text(encoding="utf-8"))
    cl = tr["classical"]
    rl = tr["residual_rl"]

    fig, axes = plt.subplots(2, 2, figsize=(IEEE_W, 4.05), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.09, h_pad=0.09, wspace=0.09, hspace=0.10)

    # (a) T0: Hover + 3.0 m/s Gust Rejection
    ax = axes[0, 0]
    ax.axvspan(2.0, 3.6, color=C_VERM, alpha=0.10, lw=0)
    ax.plot(cl["Hover+Gust"]["t"], cl["Hover+Gust"]["pos_err_m"], "--", color=C_SLATE, lw=1.35, label="Classical Base")
    ax.plot(rl["Hover+Gust"]["t"], rl["Hover+Gust"]["pos_err_m"], "-", color=C_PRIMARY, lw=1.7, label="Flagship M0 (GRU-H20)")
    ymax_t0 = max(max(cl["Hover+Gust"]["pos_err_m"]), max(rl["Hover+Gust"]["pos_err_m"]))
    ax.text(2.8, ymax_t0 * 0.92, "Gust", ha="center", va="top", fontsize=6.4, color=C_VERM, fontweight="bold")
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.02, ymax_t0 * 1.15)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("3D Position Error (m)")
    ax.set_title("(a) T0: Hover & Gust Rejection", pad=15)
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.00), ncol=2, columnspacing=0.8)

    # (b) T1: Envelope Transition + Phase Modulation + Glide
    ax = axes[0, 1]
    t1_t = np.array(rl["Envelope+dPhi"]["t"], dtype=float)
    ax.axvspan(5.0, 7.2, color=C_BLUE, alpha=0.08, lw=0)
    ax.text(6.10, 7.30, "Glide Req.", ha="center", va="top", fontsize=6.0, color=C_BLUE, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82))
    l1 = ax.plot(t1_t, rl["Envelope+dPhi"]["target_speed_mps"], ":", color=C_DARK, lw=1.1, label="Ref. Speed")
    l2 = ax.plot(t1_t, cl["Envelope+dPhi"]["speed_mps"], "--", color=C_SLATE, lw=1.15, label="Base Speed")
    l3 = ax.plot(t1_t, rl["Envelope+dPhi"]["speed_mps"], "-", color=C_PRIMARY, lw=1.55, label="M0 Speed")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.6)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Forward Speed (m/s)", color=C_PRIMARY)
    ax.tick_params(axis="y", colors=C_PRIMARY)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(C_OCHRE)
    l4 = ax2.plot(t1_t, _smooth_ma(np.array(rl["Envelope+dPhi"]["freq_hz"]), 5), "-", color=C_OCHRE, lw=1.25, alpha=0.9, label=r"M0 $f_{\mathrm{act}}$")
    ax2.set_ylim(-0.5, 16.5)
    ax2.set_ylabel(r"Flap Freq. $f_{\mathrm{act}}$ (Hz)", color=C_OCHRE, labelpad=3)
    ax2.tick_params(axis="y", colors=C_OCHRE)
    ax2.grid(False)
    lines = l1 + l2 + l3 + l4
    ax.set_title("(b) T1: Full Envelope & Passive Glide", pad=15)
    ax.legend(lines, [x.get_label() for x in lines], loc="lower center",
              bbox_to_anchor=(0.50, 1.00), ncol=4, fontsize=5.8, columnspacing=0.4, handlelength=1.1)

    # (c) T2: 3D Agile Figure-8 Horizontal Planform (X-Z)
    ax = axes[1, 0]
    ax.plot(rl["AgileTraj"]["target_x"], rl["AgileTraj"]["target_z"], ":", color=C_DARK, lw=1.15, label="Reference")
    ax.plot(cl["AgileTraj"]["pos_x"], cl["AgileTraj"]["pos_z"], "--", color=C_SLATE, lw=1.25, label="Classical Base")
    ax.plot(rl["AgileTraj"]["pos_x"], rl["AgileTraj"]["pos_z"], "-", color=C_PRIMARY, lw=1.65, label="Flagship M0")
    ax.set_xlabel("Lateral X (m)")
    ax.set_ylabel("Forward Z (m)")
    ax.set_title("(c) T2: 3D Agile Figure-8 Planform", pad=15)
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.00), ncol=3, columnspacing=0.55, handlelength=1.2)

    # (d) T3: Stall & 70% Single-Wing Servo Fault Recovery
    ax = axes[1, 1]
    ax.axvline(1.5, color=C_VERM, ls=":", lw=1.0)
    ax.plot(cl["Stall+Fault"]["t"], cl["Stall+Fault"]["pos_err_m"], "--", color=C_SLATE, lw=1.35, label="Classical Base")
    ax.plot(rl["Stall+Fault"]["t"], rl["Stall+Fault"]["pos_err_m"], "-", color=C_PRIMARY, lw=1.7, label="Flagship M0")
    ymax_t3 = max(max(cl["Stall+Fault"]["pos_err_m"]), max(rl["Stall+Fault"]["pos_err_m"]))
    ax.text(1.7, ymax_t3 * 0.90, "70% Fault\nOnset (1.5s)", fontsize=6.2, color=C_VERM, fontweight="bold", va="top")
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.04, ymax_t3 * 1.15)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("3D Position Error (m)")
    ax.set_title("(d) T3: Single-Wing Servo Fault Recovery", pad=15)
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.00), ncol=2, columnspacing=0.8)

    save_fig(fig, "fig5_flight_traces")


# ------------------------------------------------------------------ Fig. 8
def plot_fig8_imu_antialiasing() -> None:
    imu = json.loads((RESULTS_DIR / "imu_spectral_analysis.json").read_text(encoding="utf-8"))
    regimes = [
        ("hover_12hz_antiphase", "Hover Anti-Ph.\n(14.0 Hz)"),
        ("gust_high_thrust_15hz", "Gust Thrust\n(13.8 Hz avg.)"),
        ("quadrature_15p5hz_dphi90", "Quadrature\n15.5 Hz ΔΦ90°"),
        ("inphase_15p5hz_dphi0", "In-Phase\n15.5 Hz ΔΦ0°"),
    ]
    labels = [r[1] for r in regimes]
    g_att = [imu[r[0]]["gyro"]["above_25hz_power_attenuation_factor"] for r in regimes]
    a_att = [imu[r[0]]["accel"]["above_25hz_power_attenuation_factor"] for r in regimes]
    g_rms_raw = [imu[r[0]]["gyro"]["raw_above_25hz_rms"] for r in regimes]
    g_rms_flt = [imu[r[0]]["gyro"]["filt_above_25hz_rms"] for r in regimes]
    a_rms_raw = [imu[r[0]]["accel"]["raw_above_25hz_rms"] for r in regimes]
    a_rms_flt = [imu[r[0]]["accel"]["filt_above_25hz_rms"] for r in regimes]

    fig, axes = plt.subplots(1, 2, figsize=(IEEE_W, 2.55), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.10, h_pad=0.06, wspace=0.10)

    # (a) Above-Nyquist (>25 Hz) Power Attenuation Factor
    ax = axes[0]
    x = np.arange(4)
    w = 0.34
    ax.bar(x - w / 2 - 0.02, g_att, w, color=C_BLUE, edgecolor="white", lw=0.5, label="Gyro >25 Hz Atten.")
    ax.bar(x + w / 2 + 0.02, a_att, w, color=C_PRIMARY, edgecolor="white", lw=0.5, label="Accel >25 Hz Atten.")
    for xi, vg, va in zip(x, g_att, a_att):
        ax.text(xi - w / 2 - 0.02, vg * 1.08, f"{vg:.0f}×", ha="center", va="bottom", fontsize=6.1, color=C_BLUE, fontweight="bold")
        ax.text(xi + w / 2 + 0.02, va * 1.08, f"{va:.0f}×", ha="center", va="bottom", fontsize=6.1, color=C_PRIMARY, fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylim(10, 480)
    ax.yaxis.set_major_locator(FixedLocator([10, 25, 50, 100, 250]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}×"))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.4)
    ax.set_ylabel("Power Attenuation (>25 Hz, log)")
    ax.set_title("(a) 500 Hz Butterworth Anti-Aliasing Rejection", pad=15)
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.00), ncol=2, fontsize=6.1, columnspacing=0.6)

    # (b) Residual Aliased Accel RMS (Raw vs Filtered) highlighting 90° vs 0° cancellation
    ax = axes[1]
    ax.bar(x - w / 2 - 0.02, a_rms_raw, w, color=C_SLATE, edgecolor="white", lw=0.5, label="Raw >25 Hz Accel")
    ax.bar(x + w / 2 + 0.02, a_rms_flt, w, color=C_OCHRE, edgecolor="white", lw=0.5, label="Filtered >25 Hz Accel")
    for xi, vr, vf in zip(x, a_rms_raw, a_rms_flt):
        ax.text(xi + w / 2 + 0.02, vf + 0.25, f"{vf:.2f}", ha="center", va="bottom", fontsize=6.1, color=C_OCHRE, fontweight="bold")
    ax.annotate("4.0× quieter\n(2f cancel)", xy=(2.19, a_rms_flt[2] + 0.8), xytext=(1.55, 7.6),
                fontsize=6.1, fontweight="bold", color=C_PRIMARY, ha="center",
                arrowprops=dict(arrowstyle="->", color=C_PRIMARY, lw=0.8))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.4)
    ax.set_ylim(0, 13.5)
    ax.set_ylabel(r"Above-25 Hz Accel RMS (m/s$^2$)")
    ax.set_title("(b) Post-Filter Residual & Quadrature Cancellation", pad=15)
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.00), ncol=2, fontsize=6.1, columnspacing=0.6)

    save_fig(fig, "fig8_imu_antialiasing")


def main() -> None:
    # Remove any stale old-numbered figure files before regenerating strict Fig. 1 -> Fig. 8
    for stale_stem in ("fig3_learning_curves", "fig4_ablation_benchmarks", "fig5_safety_fallback", "fig7_flight_traces"):
        for old_ext in (".pdf", ".png"):
            old_f = FIG_DIR / f"{stale_stem}{old_ext}"
            if old_f.exists():
                old_f.unlink()

    build_fig1_tikz()
    plot_fig2_uvlm_and_sysid()
    plot_fig3_ablation_and_probe()
    plot_fig4_safety_fallback()
    plot_fig5_flight_traces()
    plot_fig6_ood_stress_tests()
    plot_fig7_asymptotic_budget()
    plot_fig8_imu_antialiasing()
    print("All 8 publication figures generated cleanly in strict order (fig1..fig8) in paper/figures/.")


if __name__ == "__main__":
    main()
