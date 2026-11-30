"""Generate Publication-Quality IEEE RA-L / ICRA Figures (300 DPI PNG + PDF).

Figures generated into paper/figures/:
  - fig1_uvlm_phase_calibration.png/.pdf : 3D UVLM tandem phase-shift sweep (Cruise & Hover lift,
                                           ripple suppression, IPF) + Benchtop SysID FOPDT fit
  - fig2_learning_curves.png/.pdf        : Multi-seed curriculum training curves comparing
                                           Asymmetric Residual PPO vs Symmetric & No-History ablations
  - fig3_ablation_benchmarks.png/.pdf    : 4-Task performance comparison (Return, Pos Err, Power, Survival)
                                           + continuous safety-fade alpha_RL sweep
  - fig4_flight_traces.png/.pdf          : Time-series traces across Hover+Gust, Envelope Transition (dPhi*),
                                           3D Agile Figure-8, and Stall+Servo Fault Recovery
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "experiments" / "results"
FIG_DIR = ROOT / "paper" / "figures"

# IEEE publication styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
})


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / stem}.png/.pdf")


def plot_fig1_uvlm_and_sysid() -> None:
    uvlm_path = RESULTS_DIR / "uvlm_calibration.json"
    sysid_path = RESULTS_DIR / "bench_sysid.json"
    if not uvlm_path.exists():
        return
    uvlm = json.loads(uvlm_path.read_text(encoding="utf-8"))
    cruise = uvlm["cruise_sweep"]
    hover = uvlm["hover_sweep"]

    ph = [r["dphi_deg"] for r in cruise]
    c_lift = [r["mean_lift_total"] for r in cruise]
    c_fore = [r["mean_lift_fore"] for r in cruise]
    c_hind = [r["mean_lift_hind"] for r in cruise]
    c_rip = [r["lift_ripple_rms"] for r in cruise]
    c_ipf = [r["induced_power_factor"] for r in cruise]

    h_lift = [r["mean_lift_total"] for r in hover]
    h_rip = [r["lift_ripple_rms"] for r in hover]

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.3))

    # (a) Cruise Fore/Hind/Total Lift vs dPhi
    ax = axes[0]
    ax.plot(ph, c_lift, "-o", color="#0e7490", lw=2.0, label="Total Lift")
    ax.plot(ph, c_fore, "--s", color="#2563eb", lw=1.4, label="Forewing")
    ax.plot(ph, c_hind, "--^", color="#059669", lw=1.4, label="Hindwing")
    ax.set_xlabel(r"Fore-Hind Phase Shift $\Delta\Phi$ (deg)")
    ax.set_ylabel("Cycle-Avg Lift (N)")
    ax.set_title("(a) UVLM Cruise Lift vs. Phase Shift")
    ax.legend(frameon=True, loc="best")

    # (b) Lift Ripple Cancellation & IPF Trade-off
    ax = axes[1]
    l1 = ax.plot(ph, c_rip, "-o", color="#dc2626", lw=1.9, label="Cruise Ripple RMS (N)")
    l2 = ax.plot(ph, h_rip, "--d", color="#ea580c", lw=1.6, label="Hover Ripple RMS (N)")
    ax.set_xlabel(r"Fore-Hind Phase Shift $\Delta\Phi$ (deg)")
    ax.set_ylabel("Lift Oscillation RMS (N)", color="#b91c1c")
    ax2 = ax.twinx()
    l3 = ax2.plot(ph, c_ipf, "-s", color="#0d9488", lw=1.8, label="Cruise Power Factor (IPF)")
    ax2.set_ylabel(r"IPF $= P / L^{1.5}$ (W/N$^{1.5}$)", color="#0f766e")
    ax2.grid(False)
    lines = l1 + l2 + l3
    ax.legend(lines, [x.get_label() for x in lines], loc="upper right", fontsize=7.6)
    ax.set_title("(b) Vibration vs. Power Economy")

    # (c) Benchtop SysID Recovery Bar Comparison
    ax = axes[2]
    if sysid_path.exists():
        sid = json.loads(sysid_path.read_text(encoding="utf-8"))
        gt = sid["loadcell_ground_truth"]
        idn = sid["loadcell_identified"]
        keys = ["cl_slope_factor", "ct_lev", "wake_downwash_gain", "swirl_recovery_gain"]
        labels = [r"$k_{CL}$", r"$C_{T,\mathrm{LEV}}$", r"$g_{\mathrm{wake}}$", r"$g_{\mathrm{swirl}}$"]
        x = np.arange(len(keys))
        w = 0.34
        ax.bar(x - w / 2, [gt[k] for k in keys], w, color="#334155", label="Ground Truth")
        ax.bar(x + w / 2, [idn[k] for k in keys], w, color="#10b981", label=f"SysID ($R^2$={idn['r2_lift']:.4f})")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 2.45)
        ax.set_ylabel("Parameter Value")
        ax.set_title("(c) Benchtop Load-Cell SysID Recovery")
        ax.legend(frameon=True, loc="upper right")

    fig.tight_layout()
    save_fig(fig, "fig1_uvlm_phase_calibration")


def plot_fig2_learning_curves() -> None:
    hist_path = RESULTS_DIR / "rl_train_histories.json"
    if not hist_path.exists():
        return
    hists = json.loads(hist_path.read_text(encoding="utf-8"))

    palette = {
        "asymmetric_residual_ppo": ("#059669", "Asymmetric Residual PPO (Ours)"),
        "symmetric_residual_ppo": ("#2563eb", "Symmetric Critic Ablation"),
        "no_history_residual_ppo": ("#ea580c", "No-History (1-Frame) Ablation"),
    }

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.3))
    metrics = [
        ("mean_step_reward", "Mean Step Reward", "(a) Curriculum Step Reward"),
        ("mean_pos_err_m", "Mean Position Error (m)", "(b) Tracking Error Convergence"),
        ("mean_power_W", "Mean Aero Power (W)", "(c) Aerodynamic Power Economy"),
    ]

    for ax, (mkey, ylabel, title) in zip(axes, metrics):
        for vname, (color, label) in palette.items():
            if vname not in hists or len(hists[vname]) == 0:
                continue
            runs = hists[vname]
            steps = np.array([r["env_steps"] / 1e6 for r in runs[0]])
            mat = np.array([[r[mkey] for r in run] for run in runs])
            mean = mat.mean(axis=0)
            std = mat.std(axis=0)
            ax.plot(steps, mean, color=color, lw=2.0, label=label)
            ax.fill_between(steps, mean - std, mean + std, color=color, alpha=0.18)
        ax.set_xlabel("Environment Steps (Millions)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(frameon=True, fontsize=7.6)

    fig.tight_layout()
    save_fig(fig, "fig2_learning_curves")


def plot_fig3_ablation_and_alpha() -> None:
    sum_path = RESULTS_DIR / "rl_ablation_summary.json"
    if not sum_path.exists():
        return
    data = json.loads(sum_path.read_text(encoding="utf-8"))
    agg = data["aggregated_results"]
    tasks = list(agg["classical_baseline"].keys())

    variants = [
        ("classical_baseline", "#64748b", "Classical Base"),
        ("no_history_residual_ppo", "#ea580c", "No-History RL"),
        ("symmetric_residual_ppo", "#2563eb", "Symmetric RL"),
        ("asymmetric_residual_ppo", "#059669", "Asym. Res. PPO (Ours)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.4))
    x = np.arange(len(tasks))
    w = 0.19

    # (a) Episode Return
    ax = axes[0]
    for i, (vk, col, lbl) in enumerate(variants):
        means = [agg[vk][t]["return_mean_mean"] for t in tasks]
        stds = [agg[vk][t]["return_mean_std"] for t in tasks]
        ax.bar(x + (i - 1.5) * w, means, w, yerr=stds, capsize=2.5, color=col, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels(tasks, rotation=15, ha="right")
    ax.set_ylabel("Episode Return")
    ax.set_title("(a) 4-Task Episode Return (3 Seeds)")
    ax.legend(fontsize=7.2, loc="best")

    # (b) Position Error
    ax = axes[1]
    for i, (vk, col, lbl) in enumerate(variants):
        means = [agg[vk][t]["pos_err_m_mean"] for t in tasks]
        stds = [agg[vk][t]["pos_err_m_std"] for t in tasks]
        ax.bar(x + (i - 1.5) * w, means, w, yerr=stds, capsize=2.5, color=col, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels(tasks, rotation=15, ha="right")
    ax.set_ylabel("Mean Position Error (m)")
    ax.set_title("(b) Tracking Accuracy Across Tasks")

    # (c) Continuous Safety-Fade alpha_RL Sweep
    ax = axes[2]
    fade = data.get("alpha_fade_sweep", {})
    alphas = sorted([float(k) for k in fade.keys()])
    colors_t = ["#0e7490", "#059669", "#7c3aed", "#dc2626"]
    for t, col in zip(tasks, colors_t):
        rets = [fade[f"{a:.2f}"][t]["return_mean"] for a in alphas]
        ax.plot(alphas, rets, "-o", lw=1.9, color=col, label=t)
    ax.set_xlabel(r"Residual Safety Blend Gain $\alpha_{\mathrm{RL}}$")
    ax.set_ylabel("Episode Return")
    ax.set_title(r"(c) Smooth Fallback Sweep ($\alpha_{\mathrm{RL}}: 0 \to 1$)")
    ax.legend(fontsize=7.6, loc="best")

    fig.tight_layout()
    save_fig(fig, "fig3_ablation_benchmarks")


def plot_fig4_flight_traces() -> None:
    tr_path = RESULTS_DIR / "comparison_traces.json"
    if not tr_path.exists():
        return
    traces = json.loads(tr_path.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.2))

    # (a) Hover + Gust Position Error
    ax = axes[0, 0]
    t0 = traces["Hover+Gust"]
    ax.plot(t0["classical"]["t"], t0["classical"]["pos_err"], "--", color="#64748b", lw=1.8, label="Classical Base")
    ax.plot(t0["residual_rl"]["t"], t0["residual_rl"]["pos_err"], "-", color="#059669", lw=2.0, label="Asym. Residual PPO")
    ax.axvspan(2.0, 3.6, color="#ef4444", alpha=0.12, label="3.0 m/s 1-cos Gust")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("3D Position Error (m)")
    ax.set_title("(a) Task 0: Hover & 3.0 m/s Wind Gust Rejection")
    ax.legend(fontsize=7.8)

    # (b) Envelope Transition Speed & Phase Modulation
    ax = axes[0, 1]
    t1 = traces["Envelope+dPhi"]
    ax.plot(t1["residual_rl"]["t"], t1["residual_rl"]["target_speed"], ":", color="#0f172a", lw=1.5, label="Target Speed")
    ax.plot(t1["classical"]["t"], t1["classical"]["vel_z"], "--", color="#64748b", lw=1.6, label="Classical $v_z$")
    ax.plot(t1["residual_rl"]["t"], t1["residual_rl"]["vel_z"], "-", color="#059669", lw=2.0, label="Residual RL $v_z$")
    ax2 = ax.twinx()
    ax2.plot(t1["residual_rl"]["t"], t1["residual_rl"]["dphi_deg"], "-", color="#f59e0b", lw=1.5, alpha=0.85, label=r"RL $\Delta\Phi$ (deg)")
    ax2.set_ylabel(r"Phase Shift $\Delta\Phi$ (deg)", color="#b45309")
    ax2.grid(False)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Forward Velocity (m/s)")
    ax.set_title(r"(b) Task 1: Hover$\leftrightarrow$Cruise$\leftrightarrow$Glide & Learned $\Delta\Phi$")
    ax.legend(loc="upper left", fontsize=7.6)

    # (c) 3D Agile Figure-8 Top-Down X-Z Path
    ax = axes[1, 0]
    t2 = traces["AgileTraj"]
    ref = np.array(t2["residual_rl"]["target_pos"])
    cl = np.array(t2["classical"]["pos"])
    rl = np.array(t2["residual_rl"]["pos"])
    ax.plot(ref[:, 2], ref[:, 0], ":", color="#0f172a", lw=1.6, label="Reference Fig-8")
    ax.plot(cl[:, 2], cl[:, 0], "--", color="#64748b", lw=1.7, label="Classical Base")
    ax.plot(rl[:, 2], rl[:, 0], "-", color="#059669", lw=2.0, label="Asym. Residual PPO")
    ax.set_xlabel("Forward Z (m)")
    ax.set_ylabel("Lateral X (m)")
    ax.set_title("(c) Task 2: 3D Agile Figure-8 Trajectory (Top-Down)")
    ax.legend(fontsize=7.8)

    # (d) Stall Upset + FR Servo 30% Health Fault Recovery
    ax = axes[1, 1]
    t3 = traces["Stall+Fault"]
    ax.plot(t3["classical"]["t"], t3["classical"]["roll_deg"], "--", color="#64748b", lw=1.8, label="Classical Roll (deg)")
    ax.plot(t3["residual_rl"]["t"], t3["residual_rl"]["roll_deg"], "-", color="#059669", lw=2.0, label="Residual RL Roll (deg)")
    ax.axvline(1.5, color="#dc2626", linestyle=":", lw=1.6, label="FR Servo Degraded (30%)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Roll Angle (deg)")
    ax.set_title("(d) Task 3: Stall Upset & Single-Servo Fault Recovery")
    ax.legend(fontsize=7.8)

    fig.tight_layout()
    save_fig(fig, "fig4_flight_traces")


def main() -> None:
    plot_fig1_uvlm_and_sysid()
    plot_fig2_learning_curves()
    plot_fig3_ablation_and_alpha()
    plot_fig4_flight_traces()


if __name__ == "__main__":
    main()
