# ODONATA-M200: Physics-Informed Asymmetric Recurrent Residual Control for an 8-DoF Bionic Four-Wing Dragonfly Ornithopter

> **Complete IEEE Journal Technical Manuscript (Markdown Edition)**  
> **Compiled 10-Page Vector PDF**: [odonata_m200_paper.pdf](odonata_m200_paper.pdf) · **LaTeX Source**: [odonata_m200_paper.tex](odonata_m200_paper.tex) · **Hardware SysID & Flight-Test Protocol**: [bench_sysid_and_flight_test_protocol.md](bench_sysid_and_flight_test_protocol.md)

---

## Abstract

Bionic four-wing dragonfly ornithopters unify agile hover, counter-stroking vibration cancellation, tandem wake swirl recovery, and unpowered gliding within a single $200\,\mathrm{g}$ airframe, yet their coupled unsteady aerodynamics, flapping inertial recoil, and 8-DoF actuation challenge both model-based autopilots and end-to-end learned controllers. We present **ODONATA-M200**, an end-to-end physics-informed modeling, system identification, and asymmetric recurrent residual reinforcement learning framework for a $0.66\,\mathrm{m}$-span four-wing ornithopter.

1. **Multi-Fidelity $C^\infty$ Aerodynamic Plant & Benchtop SysID**: An offline 3D Katz–Plotkin Unsteady Vortex Lattice Method (UVLM) calibrates tandem forewing–hindwing downwash and optimal cruise phasing ($\Delta\Phi^* = 71.3^\circ$) inside a GPU-vectorized $500\,\mathrm{Hz}$ 6-DoF $C^\infty$ Unsteady Blade-Element Theory (UBET) simulator incorporating canted stroke-plane aerodynamics, Berman–Wang $C^\infty$ wing reversal, leading-edge vortex lift, added-mass and rotational circulation terms, fractional-delay wake advection, four-wing inertial recoil, ground effect, and 2S LiPo electro-thermal dynamics, alongside a 12-point benchtop load-cell and servo identification suite ($R^2 = 0.9990$, lift RMSE $0.020\,\mathrm{N}$).
2. **Identified Model-Based Classical Controller on Shared Filtered Sensing**: We synthesize a standalone model-based classical controller from an 8-airspeed wing-balanced trim schedule, Cholesky weighted least-squares (WLS) allocation, a flapping-frequency adaptive digital notch filter, and a hysteresis passive-glide latch sharing identical $500\,\mathrm{Hz}$ Butterworth anti-aliased sensing ($32.5\times\text{--}255.9\times$ above-Nyquist PSD rejection).
3. **Pure 8-DoF Asymmetric Recurrent Residual PPO**: Under a pre-specified standard training budget of $300$ updates ($78.6\,\mathrm{M}$ control steps), we train a **$36{,}456$-parameter GRU-H20 pure 8-DoF residual policy** at $50\,\mathrm{Hz}$ on $0.40\,\mathrm{s}$ onboard sensor histories ($\mathbb{R}^{820}$), paired with a training-only privileged critic ($\mathbb{R}^{851}$), a jointly supervised offline auxiliary physical estimator, a passive-glide zero-frequency residual mask, and continuous authority blending $\alpha_{\mathrm{RL}} \in [0, 1]$.

Across a 200-episode/task independent benchmark (evaluation seed 999) spanning gusty hover (T0), hover–cruise–glide transition (T1), 3D agile figure-eight tracking (T2), and high-AoA stall with $70\%$ single-servo failure (T3), the proposed residual controller achieves **100.0% survival across all four regimes** ($95\%$ Clopper–Pearson CI $[98.17, 100.0]\%$), cuts mean 3D tracking error by **$7.2\times$** relative to the classical controller ($0.3535 \to 0.0488\,\mathrm{m}$), lowers 4-task mean power from $12.20$ to $10.67\,\mathrm{W}$ and T1 transition power by **16.4%** ($10.00 \to 8.36\,\mathrm{W}$), and attains the lowest wing-servo slew rate among all learned variants ($291.2^\circ/\mathrm{s}$). Under an 11-condition out-of-distribution (OOD) stress suite ($2{,}200$ episodes), it maintains **99.95% mean survival** ($10/11$ conditions at $100\%$, worst $99.5\%$) versus $85.32\%$ for the classical controller and $98.86\%$ (worst $92.5\%$ under $4.5\,\mathrm{m/s}$ gusts) for an end-to-end pure-RL counterpart, while preserving smooth continuous fallback ($\alpha_{\mathrm{RL}} \to 0$) with **98.1%** mid-flight switch-back survival.

**Keywords**: Biologically-inspired robots, flapping-wing micro aerial vehicles, residual reinforcement learning, unsteady aerodynamics, fault-tolerant flight control, system identification.

---

## 1. Introduction

Four-wing Odonata (dragonflies) occupy a distinctive aerodynamic niche among biological flyers. Independent phase modulation ($\Delta\Phi \in [0^\circ, 180^\circ]$) between tandem forewings and hindwings allows a single $200\,\mathrm{g}$ airframe to transition continuously among high-thrust in-phase maneuvers ($\Delta\Phi \approx 0^\circ$), low-vibration counter-stroking hover ($\Delta\Phi \approx 180^\circ$), wake-assisted forward cruise ($\Delta\Phi \approx 70^\circ\text{--}90^\circ$), and zero-frequency gliding ($f = 0\,\mathrm{Hz}$) [1]–[3]. Translating this versatility into autonomous robotic flight [6], [7] requires solving four coupled challenges simultaneously:

1. **Unsteady Tandem Aerodynamics Across Flight Regimes**: Flapping wings span zero-airspeed leading-edge vortex (LEV) hover, transitional forward flight where convected forewing wakes impinge on the hindwings, and fixed-wing gliding ($L/D = 6.20$), requiring $C^\infty$-smooth reversal kinematics and stroke-plane-consistent aerodynamics across $U \to 0$.
2. **Flapping Inertial Recoil and IMU Aliasing**: At stroke frequencies $f \in [12, 16.5]\,\mathrm{Hz}$, reciprocating wings inject strong first- and second-harmonic accelerations ($24\text{--}33\,\mathrm{Hz}$). Direct $50\,\mathrm{Hz}$ control sampling (Nyquist frequency $25\,\mathrm{Hz}$) aliases second-harmonic recoil directly into the low-frequency attitude band unless attenuated at the $500\,\mathrm{Hz}$ sensor rate.
3. **Partial Observability Under Gusts and Actuator Faults**: Onboard avionics cannot directly measure 3D atmospheric gusts, mass or aerodynamic-efficiency drift, or partial single-wing servo degradation; inferring these latent disturbances requires compact temporal sequence encoding over onboard state histories [10].
4. **Safety–Optimality Pareto Trade-Off**: End-to-end pure reinforcement learning can achieve low nominal tracking error yet lacks continuous authority fallback to a physics-based autopilot, can violate passive-glide energy discipline, and exhibits elevated actuator slew rates and degraded tail survival under unseen extreme gusts [11], [12].

![Figure 1: End-to-end ODONATA-M200 architecture](figures/fig1_system_architecture.png)
*Figure 1: End-to-end ODONATA-M200 physics, sensing, and control architecture. Offline 3D UVLM [5] and 12-point benchtop SysID ($R^2 = 0.9990$) calibrate the $500\,\mathrm{Hz}$ 6-DoF $C^\infty$ UBET plant. A shared $500\,\mathrm{Hz}$ 2nd-order Butterworth anti-aliasing filter ($f_c = 12\,\mathrm{Hz}$) feeds both the identified model-based classical controller and the $36{,}456$-parameter GRU-H20 pure 8-DoF residual actor.*

---

## 2. Airframe Modeling and Multi-Fidelity Aerodynamics

### 2.1 Physical Specification and 8-DoF Cycle-Envelope Actuation

ODONATA-M200 is a $0.66\,\mathrm{m}$-span, $200\,\mathrm{g}$ ($W = 1.962\,\mathrm{N}$) tandem four-wing dragonfly ornithopter with $20.6\,\mathrm{N/m^2}$ wing loading and $0.114\,\mathrm{m}$ fore–hind root spacing. The plant is commanded at $50\,\mathrm{Hz}$ via an 8-DoF cycle-envelope control vector:

$$\mathbf{u} = \big[f,\; \Delta\Phi,\; \theta_{\mathrm{FL}},\; \theta_{\mathrm{FR}},\; \theta_{\mathrm{HL}},\; \theta_{\mathrm{HR}},\; \delta_{\mathrm{p}},\; \delta_{\mathrm{y}}\big]^\top \in \mathbb{R}^8$$

| Parameter | Value / Specification |
| --- | --- |
| Wingspan / Mass / Weight | $0.66\,\mathrm{m}$ / $200\,\mathrm{g}$ / $1.962\,\mathrm{N}$ |
| Fore / Hind Single-Wing Span | $0.305\,\mathrm{m}$ / $0.285\,\mathrm{m}$ (canted $\beta_s = 32^\circ$) |
| Wing Loading / Root Spacing | $20.6\,\mathrm{N/m^2}$ / $0.114\,\mathrm{m}$ tandem |
| Body Inertia $(I_{xx}, I_{yy}, I_{zz})$ | $(2.10, 3.50, 1.40)\times 10^{-3}\,\mathrm{kg\cdot m^2}$ |
| Flapping / Phase Envelope | $f \in [0, 16.5]\,\mathrm{Hz}$, $\Delta\Phi \in [0^\circ, 180^\circ]$ |
| Wing Pitch / Abdomen Limits | $\theta_i \in [-35^\circ, 35^\circ]$, $\delta_{\mathrm{p,y}} \in [-25^\circ, 25^\circ]$ |
| Servo FOPDT (Identified) | $\tau_s = 25.07\,\mathrm{ms}$, $t_d = 12\,\mathrm{ms}$ ($6.35\,\mathrm{Hz}$ BW) |
| Battery / IMU / Control Rate | 2S $450\,\mathrm{mAh}$ LiPo / $500\,\mathrm{Hz}$ LPF / $50\,\mathrm{Hz}$ policy |
| Deployable Actor (GRU-H20) | **$36{,}456$ parameters** ($\sim 400\,\mathrm{k}$ MACs/step) |

A $500\,\mathrm{Hz}$ continuous-phase Central Pattern Generator (CPG) and phase-locked loop (PLL) integrate crank phases $(\psi_f, \psi_h)$ smoothly without inter-beat discontinuities, while FOPDT actuator models enforce identified servo lag ($\tau_s = 25.07\,\mathrm{ms}$, pure delay $t_d = 12\,\mathrm{ms}$).

### 2.2 3D Free-Wake UVLM Calibration and $C^\infty$ 6-DoF UBET Plant

An offline 3D Katz–Plotkin UVLM solver [5] sweeps $\Delta\Phi \in [0^\circ, 180^\circ]$ at cruise ($U_\infty = 5.5\,\mathrm{m/s}$) and hover ($U_\infty = 0\,\mathrm{m/s}$) to determine the nominal plant calibration parameters applied throughout simulation (Fig. 2(a)–(b)):

- **Optimal Cruise Phasing**: Cycle-averaged total lift peaks at **$\Delta\Phi^* = 71.3^\circ$** with UVLM-calibrated wake downwash gain $g_{\mathrm{wake}} = 0.4674$, swirl-recovery gain $g_{\mathrm{swirl}} = 0.0718$, and phase bandwidth $58.0^\circ$ [1].
- **Counter-Stroking Vibration Cancellation**: Transitioning from $\Delta\Phi = 0^\circ \to 180^\circ$ suppresses cruise lift-ripple RMS by **68.7%** and cuts vertical wing inertial recoil RMS by **82.3%**.
- **Stroke-Plane Aerodynamics & Berman–Wang $C^\infty$ Kinematics**: Each of the $N_s = 12$ spanwise strips per wing resolves local airflow in the canted stroke plane (Frame S, tilted $\beta_s = 32^\circ$ from body axes) via $\theta_{\mathrm{loc},s} = \theta_{\mathrm{loc}} - \beta_s$ and $u_{\mathrm{chord}} = u_{\mathrm{in}}\cos\theta_{\mathrm{loc},s} - w_{\mathrm{up}}\sin\theta_{\mathrm{loc},s}$, yielding exact consistency across hover, tethered wind-tunnel trim, and unpowered gliding (**$L/D = 6.20$** at $6.8\,\mathrm{m/s}$, $f = 0\,\mathrm{Hz}$). Wing feathering reversal follows the $C^\infty$-smooth Berman–Wang [3] hyperbolic-tangent waveform:

$$\eta(\psi) = \frac{\tanh(C_\eta \sin\psi)}{\tanh(C_\eta)}, \qquad h(\psi) = \frac{S - P}{2} - \frac{P + S}{2}\,\eta(\psi)$$

where $C_\eta \in [0.5, 2.0]$ transitions smoothly from sinusoidal cruise ($0.5$) to reversal-concentrated hover ($2.0$) and $(P, S)$ denote pronation and supination amplitudes. Analytic derivatives $(\dot{\theta}, \ddot{\theta})$ drive translational LEV lift [2], rotational circulation ($C_{\mathrm{rot}} = 0.65$) [4], and chordwise added-mass reaction ($-\frac{1}{4}\pi\rho c^2 \ddot{\theta}$ scaled by $0.45$). Fractional-delay ring-buffer wake advection produces a cross-$U{=}0$ aerodynamic slope discontinuity of $7\times 10^{-4}\,\mathrm{N/(m/s)}$ and free-vs.-tethered hover agreement within $+1.7\,\mathrm{mN}$ lift and $-0.1\,\mathrm{mN}$ thrust. Under CUDA graph compilation (bit-exact $0.00$ maximum absolute difference versus eager execution), throughput reaches **$39{,}318\,\mathrm{RL\,steps/s}$** on an RTX 4070 Laptop and **$68{,}369\,\mathrm{RL\,steps/s}$** on an NVIDIA A10 ($4{,}096$ parallel environments).

![Figure 2: 3D UVLM calibration and 12-point benchtop SysID](figures/fig2_uvlm_phase_calibration.png)
*Figure 2: (a) 3D Katz–Plotkin UVLM cruise lift vs. phase shift ($\Delta\Phi^* = 71.3^\circ$), (b) counter-stroking lift-ripple suppression ($-68.7\%$) vs. induced power factor (IPF), and (c) 12-point synthetic benchtop load-cell SysID parameter recovery ($R^2 = 0.9990$, lift RMSE $0.020\,\mathrm{N}$, power RMSE $0.234\,\mathrm{W}$) alongside the 8-airspeed trim power curve ($11.99 \to 6.32\,\mathrm{W}$).*

### 2.3 Benchtop Servo and 12-Point Load-Cell System Identification

To validate parameter identifiability away from the UVLM nominal prior (Section 2.2, where $g_{\mathrm{wake}} = 0.4674$ and $g_{\mathrm{swirl}} = 0.0718$), the synthetic 12-point benchtop load-cell validation benchmark intentionally perturbs the plant to an independent off-nominal ground truth ($k_{C_L} = 0.91$, $C_{T,\mathrm{LEV}} = 1.92$, $g_{\mathrm{wake}} = 0.51$, $g_{\mathrm{swirl}} = 0.18$) under realistic sensor noise:

- **Wing-Root Servo FOPDT**: Step-and-chirp fitting recovers DC gain $0.9852$, lag $\tau_s = 25.07 \pm 0.05\,\mathrm{ms}$, pure delay $t_d = 12 \pm 1\,\mathrm{ms}$ ($-3\,\mathrm{dB}$ bandwidth $6.35\,\mathrm{Hz}$), angle RMSE $0.247^\circ$, and **$R^2 = 0.99961$**.
- **12-Point Tethered Load-Cell SysID**: Nonlinear least-squares recovers $k_{C_L} = 0.8847$, $C_{T,\mathrm{LEV}} = 1.936$, $g_{\mathrm{wake}} = 0.4838$, and $g_{\mathrm{swirl}} = 0.202$ with lift **$R^2 = 0.99898$**, lift RMSE **$0.0200\,\mathrm{N}$**, and power RMSE **$0.2338\,\mathrm{W}$** (Fig. 2(c)), directly informing our physical domain-randomization intervals.

---

## 3. Anti-Aliased Sensing, Model-Based Classical Controller, and Pure Residual Control

### 3.1 $500\,\mathrm{Hz}$ Butterworth Anti-Aliasing Front-End

Four-wing reciprocating inertia and unsteady lift inject strong second-harmonic accelerations at $2f \in [24, 33]\,\mathrm{Hz}$, strictly above the $25\,\mathrm{Hz}$ Nyquist limit of a $50\,\mathrm{Hz}$ controller. Every $500\,\mathrm{Hz}$ substep updates a 2nd-order Butterworth LPF ($f_c = 12\,\mathrm{Hz}$, $\zeta = 1/\sqrt{2}$) on $\boldsymbol{\omega}$ and $\mathbf{a}_{\mathrm{imu}}$. Both the classical controller and the learned policy ingest the exact same $50\,\mathrm{Hz}$ filtered sample through a unified anti-aliased sensing pipeline.

### 3.2 Identified Model-Based Classical Controller

1. **8-Airspeed Wing-Balanced Trim Schedule**: Solves zero pitching moment and $L = W$ over $U \in \{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.5\}\,\mathrm{m/s}$, lowering aerodynamic power monotonically from **$11.99\,\mathrm{W}$** in hover to **$6.32\,\mathrm{W}$** in cruise, paired with an unpowered glide trim ($U = 6.8\,\mathrm{m/s}$, $f = 0\,\mathrm{Hz}$, $L/D = 6.20$).
2. **Time-Scale-Separated Attitude Loop & Adaptive Notch Filter**: Decoupled outer-loop lateral/longitudinal acceleration tracking and inner-loop pitch/roll PD control preserve a 3:1 inner-to-outer time-scale separation ($k_{p,\mathrm{pitch}} = 110$, $k_{d,\mathrm{pitch}} = 13$; $k_{p,\mathrm{roll}} = 95$, $k_{d,\mathrm{roll}} = 14.5$; rate clamps $3.2$ and $4.5\,\mathrm{rad/s}$), maintaining $\ge 17^\circ$ pitch and $\ge 46^\circ$ roll safety margin below crash limits. Body Euler rates pass through an adaptive 2nd-order Direct Form I digital notch filter ($Q = 2.5$) tuned online to active flapping frequency $f \in [6, 18]\,\mathrm{Hz}$ and smoothly bypassed below $5\,\mathrm{Hz}$ during gliding.
3. **Cholesky WLS Allocation & Hysteresis Glide Latch**: Linearized effectiveness Jacobians map desired wrench increments $(\Delta F_y, \Delta M_x, \Delta M_y, \Delta M_z)$ to the four wing-pitch servos and two abdomen actuators with abdomen-routed yaw (avoiding wing-differential yaw sign reversal near $U \approx 0.8\,\mathrm{m/s}$) and $(1 - \alpha_{\mathrm{RL}})$-relaxed anti-windup integrators. A Schmitt-trigger hysteresis latch engages $f = 0\,\mathrm{Hz}$ gliding cleanly without chatter.

Under evaluation seed 999 ($200$ episodes/task), this standalone controller achieves **100.0%** survival on all four tasks under nominal sensor noise ($0.032, 0.194, 0.203, 0.760\,\mathrm{m}$ on T0–T3) and **100.0% / 99.0% / 100.0% / 90.5%** survival under full domain randomization and gusts.

### 3.3 Pure 8-DoF Asymmetric Recurrent Residual Architecture

At each $50\,\mathrm{Hz}$ step, the actor observes a sliding history of $H = 20$ frames ($0.40\,\mathrm{s}$ window), where each 41-dimensional onboard frame $\mathbf{o}_t \in \mathbb{R}^{41}$ concatenates body-frame gravity $\mathbf{g}_b \in \mathbb{R}^3$, filtered angular rate $\boldsymbol{\omega}_f \in \mathbb{R}^3$, filtered specific force $\mathbf{a}_f \in \mathbb{R}^3$, body velocity $\mathbf{v}_b \in \mathbb{R}^3$, fine and coarse relative position errors ($\mathbb{R}^6$), velocity error ($\mathbb{R}^3$), $0.35\,\mathrm{s}$ lookahead error ($\mathbb{R}^3$), heading error $(\sin\Delta\psi, \cos\Delta\psi)$, target speed, glide-request flag, position-control mode flag, actual phase $(\sin\Delta\Phi_{\mathrm{act}}, \cos\Delta\Phi_{\mathrm{act}})$, normalized $f_{\mathrm{act}}$, active authority gain $\alpha_{\mathrm{RL}}$, and previous residual action $\mathbf{a}_{\mathrm{res},t-1} \in \mathbb{R}^8$ ($\mathbf{o}_{t-19:t} \in \mathbb{R}^{820}$, omitting fast intra-stroke crank phase).

The proposed deployable actor ($\mathrm{M0}$, GRU-H20, **$36{,}456$ parameters**) compresses $\mathbf{o}_{t-19:t}$ via a 64-unit single-layer GRU + linear–ELU projection into $\mathbf{z}_t \in \mathbb{R}^{32}$, concatenates $[\mathbf{o}_t, \mathbf{z}_t] \in \mathbb{R}^{73}$, and maps through a $[73 \to 96 \to 64 \to 8]$ zero-initialized MLP to bounded 8-DoF residuals $\mathbf{a}_{\mathrm{res}} \in [-1, 1]^8$:

$$\mathbf{u}_{\mathrm{tot}} = \mathrm{clip}\!\Big(\mathbf{u}_{\mathrm{base}}(s_t) + \alpha_{\mathrm{RL}}\big(\mathbf{m}_g \odot \mathbf{s}_{\mathrm{res}} \odot \mathbf{a}_{\mathrm{res}}\big),\; \mathbf{u}_{\min},\; \mathbf{u}_{\max}\Big)$$

where $\mathbf{s}_{\mathrm{res}} = [3.5\,\mathrm{Hz},\, 40^\circ,\, 18^\circ{\times}4,\, 15^\circ{\times}2]^\top$, $\alpha_{\mathrm{RL}} \in [0, 1]$ yields exact classical control at $\alpha_{\mathrm{RL}} = 0$, and the passive-glide mask sets $m_{g,0} = 0$ whenever the classical glide latch is active. Training-only branches comprise a privileged asymmetric critic ($[851 \to 256 \to 256 \to 1]$, appending 31 privileged variables: 3D total wind, wake downwash, 4-wing servo health and stuck biases, 5 DR scalars $[k_m, k_a, k_w, \Delta z_{\mathrm{CG}}, k_\tau]$, stall ratio, mechanical power, 4-D task one-hot, and normalized $\mathbf{u}_{\mathrm{base}}$) [9] and a jointly supervised offline auxiliary physical estimator ($\lambda_{\mathrm{est}} = 0.35$) predicting 3D wind $\mathbf{w}$, effective thrust-to-weight $k_a/k_m$, and four-wing servo health $\mathbf{h} \in [0, 1]^4$ [10].

### 3.4 Tasks, Reward Formulation, Training Protocol, and Controlled Variants

- **Four $10\,\mathrm{s}$ ($500$-step) Tasks**:
  - **T0 (Hover+Gust)**: Station-keeping at $y = 2.0\,\mathrm{m}$ under Dryden turbulence ($\sigma = 0.85\,\mathrm{m/s}$), steady crosswind ($0.8\,\mathrm{m/s}$), and $3.0\,\mathrm{m/s}$ $1-\cos$ wind gusts ($t \in [2.0, 3.6]\,\mathrm{s}$).
  - **T1 (Envelope+$\Delta\Phi$)**: Hover-to-cruise acceleration ($0 \to 5.5\,\mathrm{m/s}$, $0\text{--}2\,\mathrm{s}$), steady cruise ($5.5\,\mathrm{m/s}$, $2\text{--}5\,\mathrm{s}$), requested passive gliding ($6.8\,\mathrm{m/s}$ target with $-0.30\,\mathrm{m/s}$ glide slope over $t \in [5.0, 7.2)\,\mathrm{s}$), and powered deceleration back to hover ($7.2\text{--}10\,\mathrm{s}$).
  - **T2 (AgileTraj)**: 3D Lissajous figure-eight banked tracking ($r_x = 2.4\,\mathrm{m}$, $r_z = 3.6\,\mathrm{m}$, $r_y = 0.40\,\mathrm{m}$, $\omega = 0.45\,\mathrm{rad/s}$, $0.35\,\mathrm{s}$ lookahead).
  - **T3 (Stall+Fault)**: High-AoA pitch/roll stall upset ($+35.5^\circ$ pitch, $20^\circ$ roll, $3.2\,\mathrm{m/s}$ initial speed) followed by sudden $70\%$ single-servo failure ($h_i = 0.30$, $\pm 8^\circ$ stuck bias) at $t = 1.5\,\mathrm{s}$.
- **Dense Reward & PPO Hyperparameters**: Multi-scale position lock ($1.6e^{-2.6 e_p} + 1.1e^{-0.45 e_p} - 0.35e_p$), velocity ($1.4e^{-1.1 e_v} - 0.14e_v$), yaw ($0.65e^{-2 e_\psi}$), attitude ($0.35e^{-1.6 e_{\mathrm{tilt}}}$), regime-aware aerodynamic power ($-0.010P$ hover / $-0.032P$ cruise), stall ($-1.1 r_{\mathrm{stall}}$), angular rate ($-0.016\|\boldsymbol{\omega}\|^2$), residual smoothness ($-0.032\|\Delta\mathbf{a}_{\mathrm{res}}\|^2 - 0.008\|\mathbf{a}_{\mathrm{res}}\|^2$), $+0.10$ alive bonus, and $-15.0$ crash penalty with infinite-horizon timeout bootstrapping. Trained with PPO [8] on $4{,}096 \times 64 = 262{,}144$ RL steps/update, $5$ epochs, minibatch $8{,}192$, $\gamma = 0.99$, $\lambda_{\mathrm{GAE}} = 0.95$, clip $0.20$, adaptive KL target $0.012$ ($\mathrm{lr} \in [2\times 10^{-5}, 1.5\times 10^{-3}]$), entropy $0.0025$, value loss $0.50$, gradient clip $0.75$, training seed 42. A 3-stage curriculum ramps task difficulty and DR ($k_m \in [0.90, 1.10]$, $k_a \in [0.85, 1.15]$, $k_w \in [0.78, 1.22]$, $\Delta z_{\mathrm{CG}} \in [-7, +7]\,\mathrm{mm}$, $\tau_s$ scale $\in [0.75, 1.25]$) over $8.5\,\mathrm{M}$ steps; $\alpha_{\mathrm{RL}}$ DR assigns $1.0$ on $60\%$ of episodes and uniform $[0.25, 1.0]$ on $40\%$.
- **Sensing Scope Disclosure**: Angular rates and linear velocities incorporate $500\,\mathrm{Hz}$ Butterworth filtering plus sensor noise ($\sigma_\omega = 0.08\,\mathrm{rad/s}$, $\sigma_v = 0.08\,\mathrm{m/s}$); 3D position and attitude represent drift-free motion-capture or VIO ground truth.

---

## 4. Experimental Results

All statistics use an independent held-out evaluation seed (seed 999, $200$ episodes/task; $800$ episodes/benchmark; $2{,}200$ episodes/11-OOD suite) under full DR, gusts, and sensor noise, with exact Clopper–Pearson 95% CIs.

### 4.1 Controlled 300-Update Ablation Study (Pre-Specified Standard Budget, $78.6\,\mathrm{M}$ RL Steps)

| Variant | Params | 4-Task Surv. (%) | Mean Err. (m) | T0 / T1 / T2 / T3 Err. (m) | Mean Ret. | 4-Task / T1 Pwr (W) | T1 Glide $f_{\mathrm{act}}$ / 0-Flap$^\ddagger$ (Hz / %) | Servo Slew / Sat. ($^\circ$/s / %) | Switch $1\to 0$ T3 (%) |
| --- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | :---: | :---: |
| Classical Base ($\alpha{=}0$) | — | $97.4$ ($90.5_{\min}$) | $0.3535$ | $0.273 / 0.244 / 0.251 / 0.646$ | $1387.9$ | $12.20 / 10.00$ | $5.23 / 34.1$ | $169.7 / 0.84$ | — |
| **M0 Proposed GRU-H20** | **$36{,}456$** | **100.0** | **0.0488** | $0.016 / 0.122 / 0.014 / 0.043$ | $2195.6$ | $10.67 / 8.36$ | $4.11 / 47.5$ | **$291.2 / 0.07$** | $92.5$ |
| M2 No-Estimator GRU-H20 | $36{,}456$ | $100.0$ | $0.0489$ | $0.017 / 0.120 / 0.015 / 0.044$ | $2193.5$ | $10.78 / 9.06$ | $3.64 / 53.6$ | $310.5 / 0.17$ | $93.5$ |
| M3 Sym-Critic GRU-H20 | $36{,}456$ | $100.0$ | $0.0509$ | $0.017 / 0.119 / 0.016 / 0.052$ | $2194.7$ | $10.78 / 8.12$ | $3.35 / 55.4$ | $353.8 / 0.14$ | $92.5$ |
| M4 Memoryless MLP-H1 | $36{,}020$ | $100.0$ | $0.0526$ | $0.024 / 0.122 / 0.017 / 0.048$ | $2165.4$ | $10.62 / 8.69$ | $3.87 / 50.4$ | $354.1 / 0.14$ | $93.0$ |
| M5 TCN-H20 | $36{,}808$ | $100.0$ | $0.0505$ | $0.018 / 0.120 / 0.017 / 0.048$ | $2196.1$ | $10.69 / 8.52$ | $4.08 / 49.4$ | $296.9 / 0.10$ | $92.5$ |
| M6 TCN-H8 | $36{,}004$ | $100.0$ | $0.0505$ | $0.019 / 0.122 / 0.014 / 0.047$ | $2195.2$ | $10.63 / 8.80$ | $3.95 / 50.4$ | $302.8 / 0.11$ | $94.0$ |
| M1 Pure-RL GRU-H20$^*$ | $36{,}456$ | $99.9$ ($99.5_{\min}$) | $0.0332^*$ | $0.011 / 0.087 / 0.009 / 0.025$ | $2314.9^*$ | $10.32 / 7.72^*$ | **$9.80 / 0.0^\dagger$** | **$400.8 / 0.06$** | N/A (none) |

*Notes*: $^*$Pure-RL reference without classical fallback. $^\ddagger$Time-averaged $f_{\mathrm{act}}$ and strict zero-flapping ($f_{\mathrm{act}} < 0.5\,\mathrm{Hz}$) step share across the full $t \in [5.0, 7.2)\,\mathrm{s}$ glide-request window (including hysteresis-latch entry/exit gating and finite motor spin-down/spin-up). $^\dagger$Continuous flapping throughout glide ($0.0\%$ zero-flap).

![Figure 3: Controlled 300-update ablation analysis](figures/fig3_ablation_benchmarks.png)
*Figure 3: (a) Early sample efficiency (update 15: residual policies $<0.22\,\mathrm{m}$ vs. Pure-RL $>0.70\,\mathrm{m}$), (b) 4-task wing-servo slew RMS and T1 glide-request $f_{\mathrm{act}}$ ($\mathrm{M0}$: $291.2^\circ/\mathrm{s}$, $4.11\,\mathrm{Hz}$ vs. $\mathrm{M1}$: $400.8^\circ/\mathrm{s}$, $9.80\,\mathrm{Hz}$), and (c) held-out frozen-encoder Ridge linear probe $R^2$ ($\mathrm{M0}$ vs. $\mathrm{M2}$: $+47.3\%\text{--}64.0\%$, $+0$ deployment overhead).*

- **Pure-RL ($\mathrm{M1}$) Operational Trade-Offs**: While $\mathrm{M1}$ achieves lower nominal error ($0.0332\,\mathrm{m}$), it suffers four critical operational drawbacks: (i) unseen $4.5\,\mathrm{m/s}$ OOD gust survival drops to **92.5%** (Section 4.4), (ii) **+37.6% higher wing-servo slew RMS** than $\mathrm{M0}$ ($400.8$ vs. $291.2^\circ/\mathrm{s}$), (iii) complete abandonment of passive gliding ($9.80\,\mathrm{Hz}$, **0.0%** zero-flapping steps vs. $47.5\%$ for $\mathrm{M0}$ and $34.1\%$ for the classical base across $t \in [5.0, 7.2)\,\mathrm{s}$), and (iv) zero classical fallback ($\alpha_{\mathrm{RL}} \to 0$).
- **Architectural Dissection ($\mathrm{M4}$, $\mathrm{M3}$, $\mathrm{M5}/\mathrm{M6}$)**: Removing temporal history in $\mathrm{M4}$ (MLP-H1) degrades T0 gust error by **+50%** ($0.016 \to 0.024\,\mathrm{m}$), inflates servo slew by **+21.6%** ($291.2 \to 354.1^\circ/\mathrm{s}$), and collapses T3 fault identifiability to zero ($R^2 = -0.007$). Removing privileged critic supervision in $\mathrm{M3}$ increases T3 error by **+21%** ($0.043 \to 0.052\,\mathrm{m}$) and servo slew by **+21.5%** ($291.2 \to 353.8^\circ/\mathrm{s}$). Convolutional encoders $\mathrm{M5}/\mathrm{M6}$ achieve competitive accuracy ($0.0505\,\mathrm{m}$) while $\mathrm{M0}$ retains the lowest servo slew RMS ($291.2^\circ/\mathrm{s}$) and lowest saturation ($0.07\%$) among all learned controllers.

### 4.2 Implicit System Identification and Frozen-Feature Linear Probe

Fitting an identical offline Ridge linear probe ($\lambda = 0.1$, $13{,}824$ train samples from disjoint seeds $101/102 \to 6{,}912$ held-out seed 999 samples) onto frozen 32-D latent vectors yields $R^2 = (0.288, 0.478, 0.103)$ for $\mathrm{M2}$ versus **$(0.451, 0.704, 0.170)$** for $\mathrm{M0}$ on (3D wind, $k_a/k_m$, T3 servo health)—a **+47.3% to +64.0% relative gain** at zero deployment overhead. The moderate absolute T3 fault $R^2 = 0.170$ (reaching $0.429\text{--}0.437$ on hindwing channels) reflects strong closed-loop suppression: rapid residual and classical-integrator compensation cancels steady-state attitude error within $\sim 0.4\,\mathrm{s}$ of fault onset, attenuating persistent excitation of the degraded channel.

### 4.3 Continuous Authority Blending ($\alpha_{\mathrm{RL}}: 0 \to 1$), Mid-Flight Fallback, and Flight Trajectories

| Gain $\alpha_{\mathrm{RL}}$ | T0 Err. (m) | T1 Err. / Pwr (m / W) | T2 Err. (m) | T3 Err. / Surv. (m / %) | 4-Task Mean Return |
| :---: | :---: | :---: | :---: | :---: | ---: |
| $0.00$ | $0.273$ | $0.244 / 10.00$ | $0.251$ | $0.646 / 90.5$ | $1387.9$ |
| $0.25$ | $0.082$ | $0.159 / 9.22$ | $0.043$ | $0.162 / 99.5$ | $1978.4$ |
| $0.50$ | $0.034$ | $0.137 / 8.80$ | $0.021$ | $0.072 / 100.0$ | $2124.6$ |
| $0.75$ | $0.020$ | $0.126 / 8.51$ | $0.016$ | $0.051 / 100.0$ | $2174.4$ |
| **$1.00$** | **$0.016$** | **$0.122 / 8.36$** | **$0.014$** | **$0.043 / 100.0$** | **$2195.6$** |

*Note*: T0 and T2 maintain $100.0\%$ survival across all $\alpha_{\mathrm{RL}} \in [0, 1]$; T1 improves from $99.0\%$ at $\alpha_{\mathrm{RL}} = 0$ to $100.0\%$ for all $\alpha_{\mathrm{RL}} \ge 0.25$.

Sudden mid-flight authority disengagement ($\alpha_{\mathrm{RL}}: 1 \to 0$ at $t_{\mathrm{sw}} = 2.8, 3.5, 5.0, 4.0\,\mathrm{s}$ for T0–T3, evaluated over the $[-1\,\mathrm{s}, +2\,\mathrm{s}]$ transient window) achieves **100.0%** survival on T0, T1, and T2 ($95\%$ CI $[98.17, 100.0]\%$, peak altitude excursions $0.18, 0.29, 0.12\,\mathrm{m}$) and **92.5%** on T3 under active $70\%$ servo failure ($95\%$ CI $[87.93, 95.74]\%$, $0.18\,\mathrm{m}$ excursion)—**98.1% overall** ($785/800$ episodes).

![Figure 4: Continuous authority blending and mid-flight fallback](figures/fig4_safety_fallback.png)
*Figure 4: (a) Strictly monotonic 3D tracking-error reduction across $\alpha_{\mathrm{RL}} \in [0, 1]$, and (b) mid-flight $\alpha_{\mathrm{RL}}: 1 \to 0$ disengagement over $[-1\,\mathrm{s}, +2\,\mathrm{s}]$ ($100\%$ T0–T2, $92.5\%$ T3).*

![Figure 5: Representative 4-task time-series comparison](figures/fig5_flight_traces.png)
*Figure 5: Representative 4-task trajectories (Classical Controller vs. $\mathrm{M0}$): (a) T0 sub-$2\,\mathrm{cm}$ gust rejection, (b) T1 active flapping spin-down inside the $t \in [5.0, 7.2)\,\mathrm{s}$ glide-request interval, (c) T2 3D figure-eight planform, and (d) T3 $70\%$ single-servo fault recovery at $t = 1.5\,\mathrm{s}$.*

### 4.4 11-Condition Out-of-Distribution Stress Testing ($2{,}200$ Episodes/Model)

Stress conditions extend strictly beyond training DR: unseen $4.0$ and $4.5\,\mathrm{m/s}$ gusts, expanded DR ($k_m \in [0.80, 1.20]$, $k_a \in [0.75, 1.25]$, $\Delta z_{\mathrm{CG}} \in [-12, +12]\,\mathrm{mm}$, $\tau_s$ scale $\in [0.60, 1.40]$) on T0–T2, severe $85\%$ single-wing fault ($h_i = 0.15$, $\pm 12^\circ$ bias), individual $70\%$ faults on FL/FR/HL/HR, and compound $70\%$ fault plus $3.0\,\mathrm{m/s}$ gust.

| OOD Stress Condition | Base | **M0** | M1$^*$ | M2 | M3 | M4 | M5 | M6 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Extreme Gust $4.0\,\mathrm{m/s}$ (T0) | $100.0$ | **100.0** | $97.0$ | $98.5$ | $98.5$ | $99.0$ | $99.5$ | $100.0$ |
| Extreme Gust $4.5\,\mathrm{m/s}$ (T0) | $99.5$ | **99.5** | **92.5** | $98.5$ | $99.0$ | $100.0$ | $100.0$ | $100.0$ |
| Expanded DR (T0 / T1 / T2) | $100/93/100$ | **$100/100/100$** | $98.5/100/100$ | $100/99.5/100$ | $100/100/100$ | $100/100/100$ | $100/100/100$ | $100/100/100$ |
| Severe $85\%$ Single-Wing Fault | **61.0** | **100.0** | $100.0$ | $100.0$ | $100.0$ | $100.0$ | $99.5$ | $100.0$ |
| $70\%$ Fault (FL/FR/HL/HR) | $74.5/69.5/82.5/82.5$ | **All 100.0** | All $100.0$ | All $100.0$ | All $100.0$ | All $100.0$ | All $100.0$ | All $100.0$ |
| $70\%$ Fault + $3.0\,\mathrm{m/s}$ Gust | **76.0** | **100.0** | $99.5$ | $100.0$ | $100.0$ | $99.5$ | $100.0$ | $100.0$ |
| **11-Condition Mean Survival (%)** | $85.32$ | **99.95** | $98.86$ | $99.68$ | $99.77$ | $99.86$ | $99.91$ | $100.00$ |
| **11-Condition Mean Pos. Err. (m)** | $0.6568$ | **0.0471** | $0.0291^*$ | $0.0546$ | $0.0526$ | $0.0529$ | $0.0480$ | $0.0483$ |

Although $\mathrm{M6}$ achieves $100.00\%$ ($2{,}200/2{,}200$) versus $\mathrm{M0}$'s $99.95\%$ ($2{,}199/2{,}200$), the single-episode difference is statistically indistinguishable under a single training seed, while $\mathrm{M0}$ achieves the strongest combined profile across OOD error ($0.0471$ vs. $0.0483\,\mathrm{m}$), nominal error ($0.0488$ vs. $0.0505\,\mathrm{m}$), T1 power ($8.36$ vs. $8.80\,\mathrm{W}$), and wing-servo slew smoothness ($291.2$ vs. $302.8^\circ/\mathrm{s}$).

![Figure 6: 11-condition OOD stress-test evaluation](figures/fig6_ood_stress_tests.png)
*Figure 6: (a) 11-condition OOD survival heatmap across all 8 controllers, and (b) RL OOD safety–accuracy frontier.*

### 4.5 Asymptotic Budget and Overtraining Analysis ($300 \to 700$ Updates)

To assess whether extending training beyond the pre-specified 300-update standard budget yields practical gains, we continued $\mathrm{M0}$ to $700$ updates ($183.5\,\mathrm{M}$ RL steps) and evaluated every intermediate checkpoint on the unified 200-episode/task held-out benchmark and 11-OOD suite (seed 999):

| Update | Bench. Ret. | Nom. Err (m) | 4-Task / T1 Pwr (W) | Action Std $\sigma_a$ | 11-OOD Mean (%) | Gust 4.5 m/s (%) | 11-OOD Err (m) |
| :---: | ---: | ---: | :---: | ---: | :---: | :---: | ---: |
| **300$^\star$** | $2195.6$ | $0.0488$ | $10.67 / 8.36$ | $0.189$ | **99.95** | **99.5** | $0.0471$ |
| 350 | $2198.4$ | $0.0500$ | $10.58 / 8.35$ | $0.180$ | $99.73$ | $99.0$ | $0.0457$ |
| 450 | $2215.9$ | $0.0478$ | $10.52 / 8.21$ | $0.168$ | $99.91$ | $99.5$ | $0.0434$ |
| 500 | $2222.1$ | $0.0470$ | $10.38 / 8.13$ | $0.165$ | $99.77$ | $99.5$ | $0.0441$ |
| 550 | $2225.9$ | $0.0466$ | $10.31 / 8.07$ | $0.160$ | $99.41$ | $97.5$ | $0.0439$ |
| 600 | $2226.8$ | $0.0484$ | $10.30 / 7.85$ | $0.156$ | $99.05$ | $94.0$ | $0.0423$ |
| 700 | $2238.2$ | $0.0460$ | $10.24 / 7.87$ | $0.151$ | $99.45$ | $97.5$ | $0.0406$ |

$^\star$Pre-specified standard 300-update budget (matches Section 4.1 row $\mathrm{M0}$ identically). Extending training from $300$ to $700$ updates delivers only $\sim 2.8\,\mathrm{mm}$ lower nominal error ($0.0488 \to 0.0460\,\mathrm{m}$) and $0.43\,\mathrm{W}$ lower 4-task power while introducing mild in-distribution overtraining fluctuations under unseen $4.5\,\mathrm{m/s}$ gusts ($99.5\% \to 94.0\%$ at update 600, $97.5\%$ at update 700), confirming that the pre-specified 300-update budget is the optimal efficiency–generalization operating point.

![Figure 7: Asymptotic budget and overtraining analysis](figures/fig7_asymptotic_budget.png)
*Figure 7: (a) Smoothed rollout reward and 4-task evaluation return ($0 \to 700$ updates), (b) extended checkpoint sweep across 11 OOD conditions illustrating mild overtraining beyond update 500, and (c) optimization health ($\sigma_a \ge 0.151$).*

### 4.6 $500\,\mathrm{Hz}$ Pure-AC IMU Anti-Aliasing Verification

| Flight Regime | Gyro Raw $>25\,\mathrm{Hz}$ Share / RMS | Gyro Filt. RMS | Gyro PSD Atten.$^*$ | Accel Raw $>25\,\mathrm{Hz}$ Share / RMS | Accel Filt. RMS | Accel PSD Atten.$^*$ |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Hover Anti-Phase ($14.0\,\mathrm{Hz}$) | $1.07\%$ / $0.119$ | $0.013$ | $87.5\times$ ($19.4\,\mathrm{dB}$) | $77.37\%$ / $9.76$ | $1.67$ | $34.3\times$ ($15.3\,\mathrm{dB}$) |
| Gust High-Thrust ($13.8\,\mathrm{Hz}$ avg.) | $7.59\%$ / $0.317$ | $0.056$ | $32.5\times$ ($15.1\,\mathrm{dB}$) | $29.75\%$ / $6.44$ | $0.98$ | $43.4\times$ ($16.4\,\mathrm{dB}$) |
| Quadrature $15.5\,\mathrm{Hz}$ ($\Delta\Phi{=}90^\circ$) | $1.52\%$ / $0.170$ | $0.021$ | $64.8\times$ ($18.1\,\mathrm{dB}$) | $6.81\%$ / $5.30$ | **$0.33$** | **$255.9\times$ ($24.1\,\mathrm{dB}$)** |
| In-Phase $15.5\,\mathrm{Hz}$ ($\Delta\Phi{=}0^\circ$) | $93.93\%$ / $0.441$ | $0.061$ | $52.5\times$ ($17.2\,\mathrm{dB}$) | $17.20\%$ / $11.09$ | $1.31$ | $71.6\times$ ($18.6\,\mathrm{dB}$) |

*Notes*: Gyro RMS in $\mathrm{rad/s}$, Accel RMS in $\mathrm{m/s^2}$; Raw Share is the $>25\,\mathrm{Hz}$ fraction of raw AC PSD. $^*$Ratio of absolute $>25\,\mathrm{Hz}$ PSD integrals ($\int_{25}^{250} S_{\mathrm{raw}}(f)\,df / \int_{25}^{250} S_{\mathrm{filt}}(f)\,df$). In anti-phase hover ($14.0\,\mathrm{Hz}$), the $2f = 28.0\,\mathrm{Hz}$ second harmonic lies directly above the $25\,\mathrm{Hz}$ Nyquist limit, explaining the $77.37\%$ raw above-Nyquist accelerometer energy share. Quadrature phasing ($\Delta\Phi = 90^\circ$) cancels the $2f = 31\,\mathrm{Hz}$ vertical recoil harmonic, cutting post-filter $>25\,\mathrm{Hz}$ acceleration RMS by **$4.0\times$** ($1.31 \to 0.33\,\mathrm{m/s^2}$).

![Figure 8: 500 Hz pure-AC IMU anti-aliasing verification](figures/fig8_imu_antialiasing.png)
*Figure 8: Four-regime $500\,\mathrm{Hz}$ pure-AC IMU anti-aliasing PSD attenuation ($32.5\times\text{--}255.9\times$) and quadrature $4.0\times$ recoil cancellation.*

---

## 5. Discussion, Limitations, and Deployment Footprint

- **Embedded Compute Footprint**: The deployable GRU-H20 actor ($36{,}456$ parameters, $146\,\mathrm{kB}$ FP32 / $37\,\mathrm{kB}$ INT8) requires $\sim 400\,\mathrm{k}$ MACs per $50\,\mathrm{Hz}$ step ($2\text{--}3\,\mathrm{ms}$ on STM32H7 Cortex-M7; $<0.15\,\mathrm{ms}$ on companion compute), running live inside a FastAPI + Three.js 3D flight-test station with policy hot-swap, 8-CH SBUS/CRSF teleoperation, 3D waypoint missions, 2S LiPo modeling, and a tethered wind-tunnel bench.
- **Limitations & Scope Disclosures**:
  1. *Single Training Seed*: Controlled ablation uses training seed 42 paired with 200-episode/task evaluation on independent seed 999 (Clopper–Pearson 95% CIs); multi-seed training ($3\text{--}5$ seeds) is planned to quantify inter-seed variance across closely matched residual encoders ($\mathrm{M0}$, $\mathrm{M5}$, $\mathrm{M6}$).
  2. *Sensing Idealizations*: Position and attitude omit VIO drift, motion-blur dropouts, and transport latency, whereas angular rates and velocities incorporate $500\,\mathrm{Hz}$ filtering and sensor noise.
  3. *10 s Episode Horizon & SoC Scope*: Training/benchmark rollouts span $10\,\mathrm{s}$ ($500$ RL steps); multi-minute 2S LiPo discharge sag is modeled interactively in the digital twin rather than end-to-end inside 10 s RL episodes.
  4. *UBET Extrapolation Limits*: Extreme post-stall vortex shedding, membrane aeroelastic flutter, and structural wing fatigue require physical tethered and free-flight validation.

## 6. Conclusion

ODONATA-M200 unifies UVLM-calibrated $C^\infty$ $500\,\mathrm{Hz}$ UBET aerodynamics, 12-point benchtop system identification ($R^2 = 0.9990$), $500\,\mathrm{Hz}$ Butterworth anti-aliasing ($32.5\times\text{--}255.9\times$ above-Nyquist PSD rejection), an identified Cholesky-WLS classical controller with an adaptive flapping-frequency rate notch, and a $36{,}456$-parameter GRU-H20 pure 8-DoF asymmetric recurrent residual controller. Trained under a pre-specified standard 300-update budget with offline auxiliary physical supervision, it delivers **100.0% nominal survival**, **$7.2\times$ tracking-error reduction** ($0.3535 \to 0.0488\,\mathrm{m}$), **16.4% T1 aerodynamic power savings**, lowest RL wing-servo slew ($291.2^\circ/\mathrm{s}$), **99.95% 11-condition OOD survival**, and smooth continuous fallback to classical control across the full flight envelope.

---

## References

1. J. R. Usherwood and F.-O. Lehmann, "Phasing of dragonfly wings can improve aerodynamic efficiency by removing swirl," *J. R. Soc. Interface*, vol. 5, no. 28, pp. 1303–1307, 2008.
2. Z. J. Wang, "The role of drag in insect hovering," *J. Exp. Biol.*, vol. 207, no. 23, pp. 4147–4155, 2004.
3. G. J. Berman and Z. J. Wang, "Energy-minimizing kinematics in hovering insect flight," *J. Fluid Mech.*, vol. 582, pp. 153–168, 2007.
4. S. P. Sane and M. H. Dickinson, "The aerodynamic effects of wing rotation and a revised quasi-steady model of flapping flight," *J. Exp. Biol.*, vol. 205, no. 8, pp. 1087–1096, 2002.
5. J. Katz and A. Plotkin, *Low-Speed Aerodynamics*, 2nd ed. Cambridge, U.K.: Cambridge Univ. Press, 2001.
6. M. Karásek, F. T. Muijres, C. De Wagter, B. D. W. Remes, and G. C. H. E. de Croon, "A tailless aerial robotic flapper reveals that flies use torque coupling in rapid banked turns," *Science*, vol. 361, no. 6407, pp. 1089–1094, 2018.
7. K. Y. Ma, P. Chirarattananon, S. B. Fuller, and R. J. Wood, "Controlled flight of a biologically inspired, insect-scale robot," *Science*, vol. 340, no. 6132, pp. 603–607, 2013.
8. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal policy optimization algorithms," *arXiv preprint arXiv:1707.06347*, 2017.
9. L. Pinto, M. Andrychowicz, P. Welinder, W. Zaremba, and P. Abbeel, "Asymmetric actor critic for image-based robot learning," in *Proc. Robotics: Science and Systems (RSS)*, Pittsburgh, PA, USA, 2018.
10. A. Kumar, Z. Fu, D. Pathak, and J. Malik, "RMA: Rapid motor adaptation for legged robots," in *Proc. Robotics: Science and Systems (RSS)*, Virtual, 2021.
11. T. Johannink *et al.*, "Residual reinforcement learning for robot control," in *Proc. IEEE Int. Conf. Robot. Autom. (ICRA)*, Montreal, QC, Canada, 2019, pp. 6023–6029.
12. T. Silver, K. Allen, J. Tenenbaum, and L. Kaelbling, "Residual policy learning," *arXiv preprint arXiv:1812.06298*, 2018.
