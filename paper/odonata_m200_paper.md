# ODONATA-M200: Physics-Informed Asymmetric Recurrent Residual Control for an 8-DoF Bionic Four-Wing Dragonfly Ornithopter

> **Compiled IEEE PDF**: [`paper/odonata_m200_paper.pdf`](odonata_m200_paper.pdf) · **LaTeX Source**: [`paper/odonata_m200_paper.tex`](odonata_m200_paper.tex)  
> **Figures**: [`fig1_system_architecture.png`](figures/fig1_system_architecture.png) · [`fig2_uvlm_phase_calibration.png`](figures/fig2_uvlm_phase_calibration.png) · [`fig3_learning_curves.png`](figures/fig3_learning_curves.png) · [`fig4_ablation_benchmarks.png`](figures/fig4_ablation_benchmarks.png) · [`fig5_flight_traces.png`](figures/fig5_flight_traces.png)

## 1. Abstract & Core Contributions
ODONATA-M200 is a unified aerodynamic modeling, system identification, and safety-gated residual reinforcement learning framework for a **0.66 m-span, 200 g, 8-DoF** four-wing bionic dragonfly ornithopter.

1. **Multi-Fidelity Tandem Aerodynamics & SysID**: An offline 3D free-wake Unsteady Vortex Lattice Method (UVLM) calibrates forewing--hindwing downwash ($g_{\mathrm{wake}} = 0.4674$) and swirl-recovery phase optimality ($\Delta\Phi^* = 71.3^\circ$, counter-stroking cruise lift-ripple reduction **68.7%**) inside a 500 Hz CUDA-vectorized 6-DoF UBET simulator. Benchtop servo FOPDT ($R^2 = 0.99961$) and 12-point load-cell SysID ($R^2 = 0.9984$) verify parameter identifiability under sensor noise.
2. **Certifiable Classical Safety Backbone (Schmitt-TECS Glide)**: A cascaded geometric/PD controller with pitch-decoupled world-frame angular rates, hover diagonal X-mix yaw authority, and a Schmitt-trigger glide envelope guard ($y_{\mathrm{pred}} = y + 0.5\min(v_y,0)$, $0.40\text{ m} / 0.6\text{ m/s}$ hysteresis band) paired with a simplified TECS glide pitch law provides chatter-free hover--cruise--glide safety fallback.
3. **Anti-Aliased 50 Hz Cycle-Envelope Control**: A 500 Hz 2nd-order Butterworth anti-aliasing filter ($f_c = 12$ Hz) attenuates above-Nyquist ($>25$ Hz) flapping-recoil IMU energy by **66×** (`23.99% -> 0.36%`). High-frequency crank phase $\psi_f$ is excluded from the 50 Hz actor observation so the policy strictly modulates cycle-envelope commands smoothly realized by a continuous-phase 500 Hz CPG/PLL oscillator.
4. **36,809-Parameter Asymmetric GRU-RMA with Dynamic Base Gating & $\alpha_{\mathrm{RL}}$ DR**: A 1-layer `GRU(42, 64)` over a 20-frame (`0.40 s`) onboard history jointly reconstructs 8 physically identifiable latent targets (3D wind, effective lift-to-weight ratio $k_{\mathrm{aero}}/k_{\mathrm{mass}}$, and 4-wing servo health) and outputs 8-DoF residuals plus a dynamic base-mixer attenuation gate $g_{\mathrm{base}} \in [0.15, 1.0]$ trained under $\alpha_{\mathrm{RL}} \in [0.25, 1.0]$ domain randomization.

---

## 2. Temporal Encoder & History-Window Ablation (`5.90M` RL Steps, RTX 4070)

All three compact ($<40\text{K}$ parameter) temporal encoders were evaluated under identical training budgets (`2048` envs, `45` updates, `48` evaluation episodes/task, $\alpha_{\mathrm{RL}}$ DR enabled):

| Encoder (Window) | Deployable Params | 4-Task Surv. | Mean Return ($\alpha=0.5$) | 3D Wind $R^2$ | Lift/Weight $R^2$ | Task-3 Fault $R^2$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `TCN-H8` (0.16 s) | 30,153 | 91.1% | +1370.3 | +0.280 | +0.670 | +0.149 |
| `TCN-H20` (0.40 s) | 37,113 | 94.8% | +1357.2 | +0.300 | +0.665 | -0.013 |
| **`GRU-H20` (0.40 s)** | **36,809** | **95.8%** | **+1401.9** | **+0.323** | **+0.694** | **+0.302** |

`GRU-H20` outperforms both dilated TCN variants across survival, half-alpha safety-fade return, wind estimation, lift-to-weight estimation, and single-wing fault identification at comparable parameter count.

---

## 3. Full-Convergence 4-Task Benchmark Results (`23.6M` RL Steps, `48` Eps/Task)

Trained on RTX 4070 (`4096` envs × `64` steps × `90` updates = `23.59M` RL steps = `235.9M` 500 Hz physics substeps, steady `~23,000` RL steps/s):

| Task | Controller | Episode Return | Mean Pos Err (m) | Aero Power (W) | Stall (%) | Base Gate $g_{\mathrm{eff}}$ | Survival (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **T0: Hover+Gust** | Classical Base | +389.5 | 2.767 | 15.76 | 5.21 | 1.000 | 81.3 |
| | **GRU-H20 (Ours)** | **+2315.2** | **0.024 (-99.1%)** | **14.73** | **0.42** | 0.836 | **100.0** |
| **T1: Envelope+$\Delta\Phi$** | Classical Base | +1135.2 | 0.383 | 10.06 | 10.90 | 1.000 | 100.0 |
| | **GRU-H20 (Ours)** | **+1834.0** | **0.128 (-66.7%)** | **9.27 (-7.9%)** | **10.04** | 0.740 | **100.0** |
| **T2: AgileTraj** | Classical Base | -391.5 | 3.203 | 12.13 | 19.50 | 1.000 | 97.9 |
| | **GRU-H20 (Ours)** | **+2212.7** | **0.032 (-99.0%)** | 13.96 | **3.23** | 0.811 | **100.0** |
| **T3: Stall+Fault** | Classical Base | +211.4 | 3.671 | 14.41 | 5.98 | 1.000 | 56.3 |
| | **GRU-H20 (Ours)** | **+2216.7** | **0.061 (-98.3%)** | 14.58 | **0.22** | 0.838 | **100.0** |

### RMA Latent Estimator Diagnostics (Converged `GRU-H20`)
- **Effective Lift-to-Weight Ratio ($k_{\mathrm{aero}}/k_{\mathrm{mass}}$)**: $R^2 = \mathbf{+0.8683}$ ($\mathrm{RMSE} = 0.117$), with vertical-wind cross-correlation reduced to $r = 0.080$.
- **Lateral Wind ($w_x$)**: $R^2 = \mathbf{+0.6386}$ ($\mathrm{RMSE} = 0.100$).
- **Task-3 Servo Fault Health ($h_{\mathrm{FL..HR}}$)**: Mean $R^2 = \mathbf{+0.3713}$ across all four wings (`FL: +0.333`, `FR: +0.503`, `HL: +0.302`, `HR: +0.347`).

---

## 4. Continuous Safety-Fade Validation ($\alpha_{\mathrm{RL}}: 0.00 \to 1.00$)

Evaluated on independent test seed (`seed=999`, `48` episodes/task):

| $\alpha_{\mathrm{RL}}$ | T0 Err / Surv | T1 Err / Power | T2 Err / Surv | T3 Err / Surv | 4-Task Mean Return |
| ---: | :---: | :---: | :---: | :---: | ---: |
| `0.00` | `2.653 m` / `85.4%` | `0.384 m` / `10.28 W` | `3.228 m` / `95.8%` | `4.663 m` / `39.6%` | `+291.9` |
| `0.25` | `0.467 m` / `100%` | `0.240 m` / `10.46 W` | `0.897 m` / `100%` | `0.837 m` / `95.8%` | `+1304.4` |
| `0.50` | `0.091 m` / `100%` | `0.160 m` / `10.16 W` | `0.165 m` / `100%` | `0.187 m` / `100%` | `+1906.4` |
| `0.75` | `0.031 m` / `100%` | `0.133 m` / `9.81 W` | `0.046 m` / `100%` | `0.087 m` / `100%` | `+2099.7` |
| **`1.00`** | **`0.019 m` / `100%`** | **`0.128 m` / `9.50 W`** | **`0.032 m` / `100%`** | **`0.061 m` / `100%`** | **`+2150.4`** |

---

## 5. Deployment Architecture & Roadmap
- **Onboard Compute Footprint**: Sliding-window `GRU-H20` (`36,809` params, ~400k MACs / 20 ms step -> 2--3 ms on STM32H7 Cortex-M7 or $<0.15$ ms on companion compute) runs statelessly across RC/autonomous mode transitions.
- **Next-Phase Extensions**: Multi-seed variance replication of the full `GRU-H20` ablation matrix, and episode-sliced **Stateful Persistent-Hidden GRU** export for 20× lower MCU compute ($\sim 20\mathrm{k}$ MACs / $<0.2$ ms per step) and full-flight temporal memory.
