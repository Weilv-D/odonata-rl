"""Generate Publication-Quality IEEE RA-L / ICRA Figures (300 DPI PNG + PDF).

Figures generated into paper/figures/:
  - fig1_uvlm_phase_calibration.png/.pdf : 3D UVLM tandem phase-shift sweep (Cruise & Hover lift,
                                           ripple suppression, IPF) + Benchtop SysID FOPDT/load-cell fit
  - fig2_learning_curves.png/.pdf        : Curriculum training curves (step reward, tracking error,
                                           and RMA privileged estimator loss over 23.6M steps)
  - fig3_ablation_benchmarks.png/.pdf    : 4-Task benchmark comparison (Classical vs GRU-H20),
                                           encoder/window RMA R^2 ablation (TCN-H8/H20 vs GRU-H20),
                                           and continuous safety-fade alpha_RL sweep (0.0 -> 1.0)
  - fig4_flight_traces.png/.pdf          : Representative 4-task time-series comparison traces
                                           (Hover+Gust, Envelope Transition, 3D Figure-8, Stall+Fault)
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "experiments" / "results"
FIG_DIR = ROOT / "paper" / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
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
    h_rip = [r["lift_ripple_rms"] for r in hover]

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.3))

    ax = axes[0]
    ax.plot(ph, c_lift, "-o", color="#0e7490", lw=2.0, label="Total Lift")
    ax.plot(ph, c_fore, "--s", color="#2563eb", lw=1.4, label="Forewing")
    ax.plot(ph, c_hind, "--^", color="#059669", lw=1.4, label="Hindwing")
    ax.set_xlabel(r"Fore-Hind Phase Shift $\Delta\Phi$ (deg)")
    ax.set_ylabel("Cycle-Avg Lift (N)")
    ax.set_title("(a) UVLM Cruise Lift vs. Phase Shift")
    ax.legend(frameon=True, loc="best")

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
    ax.legend(lines, [x.get_label() for x in lines], loc="upper right", fontsize=7.5)
    ax.set_title("(b) Vibration vs. Power Economy")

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
    runs = hists.get("asymmetric_residual_ppo", [])
    if not runs:
        return

    steps = np.array([r["env_steps"] / 1e6 for r in runs[0]])
    rew_mat = np.array([[r["mean_step_reward"] for r in run] for run in runs])
    err_mat = np.array([[r["mean_pos_err_m"] for r in run] for run in runs])
    est_mat = np.array([[r.get("est_loss", 0.0) for r in run] for run in runs])

    # Extract periodic deterministic 4-task eval points
    ev_steps = np.array([r["env_steps"] / 1e6 for r in runs[0] if "eval_pos_err_m" in r])
    ev_errs = np.array([r["eval_pos_err_m"] for r in runs[0] if "eval_pos_err_m" in r])

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.3))

    ax = axes[0]
    ax.plot(steps, rew_mat.mean(axis=0), color="#059669", lw=2.0, label="GRU-H20 Step Reward")
    if rew_mat.shape[0] > 1:
        ax.fill_between(steps, rew_mat.mean(0) - rew_mat.std(0), rew_mat.mean(0) + rew_mat.std(0), color="#059669", alpha=0.18)
    ax.axvline(steps[min(len(steps) - 1, int(0.35 * len(steps)))], color="#64748b", ls=":", lw=1.2, label="Full Curriculum (1.0)")
    ax.set_xlabel("Environment Steps (Millions)")
    ax.set_ylabel("Mean Step Reward")
    ax.set_title("(a) Curriculum Reward Progression")
    ax.legend(frameon=True, fontsize=7.6)

    ax = axes[1]
    ax.plot(steps, err_mat.mean(axis=0), color="#0e7490", lw=1.8, alpha=0.85, label="Training Rollout Error")
    if len(ev_steps) > 0:
        ax.plot(ev_steps, ev_errs, "-o", color="#dc2626", lw=2.0, ms=5, label="4-Task Det. Eval Error")
    ax.set_xlabel("Environment Steps (Millions)")
    ax.set_ylabel("Mean 3D Position Error (m)")
    ax.set_title("(b) Tracking Error Convergence")
    ax.legend(frameon=True, fontsize=7.6)

    ax = axes[2]
    ax.plot(steps, est_mat.mean(axis=0), color="#7c3aed", lw=2.0, label="8-Dim RMA Estimator MSE")
    ax.set_xlabel("Environment Steps (Millions)")
    ax.set_ylabel("Weighted Privileged MSE")
    ax.set_title("(c) RMA Latent Estimator Convergence")
    ax.legend(frameon=True, fontsize=7.6)

    fig.tight_layout()
    save_fig(fig, "fig2_learning_curves")


def plot_fig3_ablation_and_alpha() -> None:
    sum_path = RESULTS_DIR / "rl_ablation_summary.json"
    rma_path = RESULTS_DIR / "rma_window_ablation.json"
    if not sum_path.exists():
        return
    data = json.loads(sum_path.read_text(encoding="utf-8"))
    agg = data["aggregated_results"]
    tasks = list(agg["classical_baseline"].keys())

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.45))

    # (a) 4-Task Tracking Error: Classical Base vs Asymmetric GRU-H20
    ax = axes[0]
    x = np.arange(len(tasks))
    w = 0.34
    cl_err = [agg["classical_baseline"][t]["pos_err_m_mean"] for t in tasks]
    rl_err = [agg["asymmetric_residual_ppo"][t]["pos_err_m_mean"] for t in tasks]
    ax.bar(x - w / 2, cl_err, w, color="#64748b", label="Classical Safety Base")
    ax.bar(x + w / 2, rl_err, w, color="#059669", label="GRU-H20 Residual RL")
    for xi, v in zip(x + w / 2, rl_err):
        ax.text(xi, v + 0.08, f"{v:.2f}m", ha="center", va="bottom", fontsize=7.5, color="#065f46", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(tasks, rotation=14, ha="right")
    ax.set_ylabel("Mean 3D Position Error (m)")
    ax.set_title("(a) 4-Task Tracking Error Reduction")
    ax.legend(fontsize=7.6, loc="upper left")

    # (b) Temporal Encoder & Window Ablation (TCN-H8 vs TCN-H20 vs GRU-H20)
    ax = axes[1]
    if rma_path.exists():
        rma = json.loads(rma_path.read_text(encoding="utf-8"))["models"]
        m_keys = ["tcn_h8_016s", "tcn_h20_040s", "gru_h20_040s"]
        m_lbls = ["TCN-H8\n(0.16 s)", "TCN-H20\n(0.40 s)", "GRU-H20\n(0.40 s)"]
        xm = np.arange(len(m_keys))
        wm = 0.25
        tw_r2 = [rma[k]["estimator_and_synergy"]["tw_ratio_r2"] for k in m_keys]
        wd_r2 = [rma[k]["estimator_and_synergy"]["mean_wind_r2"] for k in m_keys]
        ft_r2 = [max(0.0, rma[k]["estimator_and_synergy"]["task3_fault_health_mean_r2"]) for k in m_keys]
        ax.bar(xm - wm, tw_r2, wm, color="#059669", label=r"Lift/Weight $R^2$")
        ax.bar(xm, wd_r2, wm, color="#0e7490", label=r"3D Wind $R^2$")
        ax.bar(xm + wm, ft_r2, wm, color="#f59e0b", label=r"Task-3 Fault $R^2$")
        ax.set_xticks(xm)
        ax.set_xticklabels(m_lbls)
        ax.set_ylim(0, 0.85)
        ax.set_ylabel(r"Estimator $R^2$ (Higher is Better)")
        ax.set_title("(b) Encoder & Window Ablation (5.9M Steps)")
        ax.legend(fontsize=7.4, loc="upper left")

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
    ax.set_title(r"(c) Monotonic Safety-Fade ($\alpha_{\mathrm{RL}}: 0 \to 1$)")
    ax.legend(fontsize=7.4, loc="lower right")

    fig.tight_layout()
    save_fig(fig, "fig3_ablation_benchmarks")


def plot_fig4_flight_traces() -> None:
    tr_path = RESULTS_DIR / "comparison_traces.json"
    if not tr_path.exists():
        return
    traces = json.loads(tr_path.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.2))

    ax = axes[0, 0]
    t0 = traces["Hover+Gust"]
    ax.plot(t0["classical"]["t"], t0["classical"]["pos_err"], "--", color="#64748b", lw=1.8, label="Classical Base")
    ax.plot(t0["residual_rl"]["t"], t0["residual_rl"]["pos_err"], "-", color="#059669", lw=2.0, label="GRU-H20 Residual RL")
    ax.axvspan(2.0, 3.6, color="#ef4444", alpha=0.12, label="3.0 m/s 1-cos Gust")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("3D Position Error (m)")
    ax.set_title("(a) Task 0: Hover & 3.0 m/s Wind Gust Rejection")
    ax.legend(fontsize=7.8)

    ax = axes[0, 1]
    t1 = traces["Envelope+dPhi"]
    ax.plot(t1["residual_rl"]["t"], t1["residual_rl"]["target_speed"], ":", color="#0f172a", lw=1.5, label="Target Speed")
    ax.plot(t1["classical"]["t"], t1["classical"]["vel_z"], "--", color="#64748b", lw=1.6, label="Classical $v_z$")
    ax.plot(t1["residual_rl"]["t"], t1["residual_rl"]["vel_z"], "-", color="#059669", lw=2.0, label="GRU-H20 $v_z$")
    ax2 = ax.twinx()
    ax2.plot(t1["residual_rl"]["t"], t1["residual_rl"]["dphi_deg"], "-", color="#f59e0b", lw=1.5, alpha=0.85, label=r"RL $\Delta\Phi$ (deg)")
    ax2.set_ylabel(r"Phase Shift $\Delta\Phi$ (deg)", color="#b45309")
    ax2.grid(False)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Forward Velocity (m/s)")
    ax.set_title(r"(b) Task 1: Hover$\leftrightarrow$Cruise$\leftrightarrow$Glide & $\Delta\Phi$")
    ax.legend(loc="upper left", fontsize=7.6)

    ax = axes[1, 0]
    t2 = traces["AgileTraj"]
    ref = np.array(t2["residual_rl"]["target_pos"])
    cl = np.array(t2["classical"]["pos"])
    rl = np.array(t2["residual_rl"]["pos"])
    ax.plot(ref[:, 2], ref[:, 0], ":", color="#0f172a", lw=1.6, label="Reference Fig-8")
    ax.plot(cl[:, 2], cl[:, 0], "--", color="#64748b", lw=1.7, label="Classical Base")
    ax.plot(rl[:, 2], rl[:, 0], "-", color="#059669", lw=2.0, label="GRU-H20 Residual RL")
    ax.set_xlabel("Forward Z (m)")
    ax.set_ylabel("Lateral X (m)")
    ax.set_title("(c) Task 2: 3D Agile Figure-8 Trajectory (Top-Down)")
    ax.legend(fontsize=7.8)

    ax = axes[1, 1]
    t3 = traces["Stall+Fault"]
    ax.plot(t3["classical"]["t"], t3["classical"]["roll_deg"], "--", color="#64748b", lw=1.8, label="Classical Roll (deg)")
    ax.plot(t3["residual_rl"]["t"], t3["residual_rl"]["roll_deg"], "-", color="#059669", lw=2.0, label="GRU-H20 Roll (deg)")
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
