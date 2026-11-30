# ODONATA-M200 Benchtop System Identification & Staged First-Flight Safety Protocol

> **Target Platform**: ODONATA-M200 Medium Bionic 4-Wing Dragonfly Ornithopter (`b = 0.66 m`, `m = 200 g`, `f = 0–16.5 Hz`, 8-DoF Electronic Phase-Shift Dual Crank + 4 Independent Wing-Root Pitch/Amplitude Servos + 2-DoF Articulated 7-Segment Abdomen)  
> **Control Stack**: Classical Geometric/PD Safety Backbone (with Schmitt-TECS glide envelope guard) + 500 Hz Butterworth Anti-Aliased IMU Front-End (`fc = 12 Hz`) + 36,809-Parameter Asymmetric GRU-H20 Dynamic-Gated Residual PPO with continuous RC transmitter blend gain $\alpha_{\text{RL}} \in [0, 1]$.

---

## Part 1: Benchtop System Identification (SysID) Protocol

To bridge the Sim-to-Real gap before any untethered flight, two structured benchtop identification experiments must be executed and fed directly into `backend/sysid/bench_sysid.py` to regenerate `experiments/results/calibrated_aero.json` and update Domain Randomization bounds.

### 1.1 Stage A — Wing-Root Pitch Servo FOPDT Identification
**Objective**: Identify exact servo gain $K$, first-order lag $\tau_s$, pure transport delay $\tau_d$, and mechanical backlash for all four wing-root servos (`FL, FR, HL, HR`) and abdomen trim servos.

1. **Test Rig Setup**:
   - Rigidly clamp the carbon thorax frame to an optical breadboard; remove wing membranes (or retain unloaded carbon spars) for unloaded bandwidth baseline, then repeat with full wings in still air to capture aerodynamic hinge-moment loading.
   - Attach a lightweight 12-bit magnetic rotary encoder (e.g., AS5600, `<2 g`) or high-speed optical marker (`>= 500 Hz` camera) to the wing-root pitch horn.
2. **Excitation Signal (`500 Hz` logging)**:
   - Multi-step input: `+20°` (0.5 s) → `-15°` (0.45 s) → `0°` (0.05 s).
   - Swept logarithmic chirp: `1.5 Hz -> 10.0 Hz`, amplitude `18°`, duration `1.0 s`.
3. **Parameter Extraction**:
   - Run `identify_servo_fopdt(t, u_deg, y_meas_deg)` in [`backend/sysid/bench_sysid.py`](../backend/sysid/bench_sysid.py).
   - **Pass Criteria**: Fit $R^2 \ge 0.985$, $\text{RMSE} \le 0.5^\circ$, identified bandwidth $f_{-3\text{dB}} = \frac{1}{2\pi\tau_s} \ge 5.5\text{ Hz}$, pure delay $\tau_d \le 16\text{ ms}$.
   - **Sim-to-Real Update**: Update `AeroCalibration.servo_tau` and `servo_delay`; set RL Domain Randomization range to $[0.80\hat{\tau}_s, 1.25\hat{\tau}_s]$.

### 1.2 Stage B — Electronic Phase-Lock Loop (PLL) Verification
**Objective**: Verify fore/hind brushless crank drives maintain commanded phase shift $\Delta\Phi \in [0^\circ, 180^\circ]$ under aerodynamic load.

1. Command step changes in $\Delta\Phi_{\text{cmd}}$: `0° -> 90° -> 180° -> 60°` at $f = 10\text{ Hz}$ and $13\text{ Hz}$.
2. Log dual Hall/AS5048A crank encoders at `500 Hz`.
3. **Pass Criteria**: Steady-state phase tracking error $|\Delta\Phi - \Delta\Phi_{\text{cmd}}| \le 4.0^\circ$; 90% settling time $\le 0.25\text{ s}$ (`~3` wingbeats); zero motor desync or over-current trip.

### 1.3 Stage C — Tethered 6-Axis Load-Cell & Open-Jet Wind-Tunnel Sweep
**Objective**: Identify translational lift slope $k_{CL}$, high-AoA LEV coefficient $C_{T,\text{LEV}}$, fore-to-hind wake downwash gain $g_{\text{wake}}$, and swirl-recovery efficiency $g_{\text{swirl}}$.

1. **Test Rig Setup**:
   - Mount the thorax CG to an ATI Nano17 / Mini40 (or calibrated 6-axis strain-gauge sting, resolution `<= 0.01 N`, sampling `>= 1000 Hz`) inside an open-jet wind tunnel (`U = 0–8 m/s`).
   - Measure bus voltage & phase current (`INA226` / oscilloscope current clamp) simultaneously to compute electrical-to-aerodynamic power efficiency.
2. **12-Point Calibration Matrix** (matching `run_full_bench_sysid_demo`):
   - Hover (`U = 0 m/s`, body pitch `16°–18°`): $f \in \{11.5, 13.0, 14.5\}\text{ Hz}$, $\Delta\Phi \in \{0^\circ, 90^\circ, 180^\circ\}$.
   - Transition (`U = 2.0–3.5 m/s`, pitch `8°–14°`): $\Delta\Phi \in \{60^\circ, 120^\circ\}$.
   - Cruise (`U = 5.5–6.0 m/s`, pitch `4°–6°`): $\Delta\Phi \in \{0^\circ, 75^\circ, 90^\circ, 180^\circ\}$.
   - Glide (`U = 7.0–7.5 m/s`, $f = 0\text{ Hz}$): collective wing incidence $\theta \in \{6^\circ, 10^\circ\}$.
3. **Parameter Extraction & Acceptance**:
   - Run `identify_loadcell_aero(base_cfg, ops, meas_lift_N, meas_power_W)`.
   - **Pass Criteria**: Cycle-averaged lift fit $R^2 \ge 0.98$, lift $\text{RMSE} \le 0.08\text{ N}$ (`<4%` of vehicle weight `1.96 N`), positive thrust-to-weight margin $T/W \ge 1.45$ at $f = 15\text{ Hz}$.
   - **Mandatory Retrain Trigger**: If any identified parameter deviates by more than `±15%` from nominal prior, re-run `experiments/run_rl_experiments.py` with the newly exported `calibrated_aero.json` before flight.

---

## Part 2: Staged First-Flight Safety & Verification Checklist

Every flight test stage requires **explicit sign-off on all gates** before advancing to the next stage. A dedicated **RC Hardware Kill Switch** (cuts motor ESC PWM to zero) and a **3-Position Safety Mode Switch** (`POS 0: Classical Backbone Only (alpha_RL = 0.0)` | `POS 1: Blended Residual (alpha_RL = 0.5)` | `POS 2: Full Residual RL (alpha_RL = 1.0)`) MUST be verified prior to power-on.

### Pre-Flight Hardware & Software Gate (Mandatory Every Session)
- [ ] **Structural & Fastener Check**: Inspect all 4 carbon leading-edge spars, wing-root pitch clevises, crank ball-links, and 7-segment abdomen hinges for cracks or play.
- [ ] **Mass & CG Verification**: Total ready-to-fly mass within `200 g ± 10 g`; longitudinal CG within `±3 mm` of nominal thorax balance point with abdomen neutral.
- [ ] **Battery & Power Bus**: 2S/3S LiPo resting cell voltage `>= 4.10 V/cell`; BEC 5V rail ripple `< 100 mV` under simultaneous 4-servo chirp sweep (prevents MCU brownout!).
- [ ] **Sensor Polarity, Anti-Aliasing & Rate Sanity**: Verify IMU right-handed Y-up signs (nose-up $\to -\omega_x > 0$, right-bank $\to +\omega_z > 0$, left-yaw $\to +\omega_y > 0$); confirm 500 Hz onboard 2nd-order Butterworth LPF (`fc = 12 Hz`) is active before 50 Hz policy downsampling (above-25 Hz flapping recoil attenuation `> 15 dB`); Pitot airspeed zeroed within `±0.2 m/s`.
- [ ] **Policy Inference Timing**: Confirm onboard sliding-window `GRU-H20` Actor forward pass (`36,809` float32 params, `~400k` MACs) executes in `< 3.0 ms` on STM32H7 (`< 0.2 ms` on companion compute), outputs `||a_res||_inf <= 1.0` and bounded gate `g_base in [0.15, 1.0]`, with NaN guard falling back to `alpha_RL = 0.0` (exact `g_eff = 1.0`).
- [ ] **Kill & Fallback Switch Test**: Toggle `alpha_RL` switch (`0.0 -> 0.5 -> 1.0 -> 0.0`) on ground with telemetry confirmation; verify immediate kill-switch motor cutoff `< 20 ms`.

### Stage 1 — 3-DoF Gimbal / Spherical Bearing Attitude Test (Zero Crash Risk)
- **Setup**: Mount CG on a low-friction 3-DoF spherical gimbal stand indoors (`U = 0`).
- **Procedure**:
  1. Arm in `POS 0 (Classical Backbone, alpha_RL = 0)`. Ramp flapping to `11–12.5 Hz`. Verify stable pitch/roll/yaw attitude tracking under hand impulse disturbances.
  2. Switch to `POS 1 (alpha_RL = 0.5)` then `POS 2 (alpha_RL = 1.0)`. Verify zero high-frequency servo chatter (`RMS delta_theta < 4°/step`).
- **Exit Gate**: Pitch/roll settling time `< 0.6 s`, zero divergent oscillation over 60 s continuous run.

### Stage 2 — Vertical Safety-Tethered Hover (1-DoF Guide Line + Slack Tether)
- **Setup**: Indoor netted flight arena (`>= 6 m x 6 m x 4 m`), overhead slack safety tether (`1.5 m` play) + foam floor mats.
- **Procedure**:
  1. Liftoff in `POS 0 (Classical)` to `1.5 m` altitude; verify trim hover frequency (`12–13.5 Hz`) and horizontal drift `< 0.5 m`.
  2. Engage `POS 1 (alpha_RL = 0.5)` and `POS 2 (alpha_RL = 1.0)` in mid-hover; verify smooth transition without altitude jump (`|Delta y| < 0.15 m`).
  3. Trigger an electric floor fan crosswind gust (`2.0 -> 3.0 m/s`) and compare position RMSE (`alpha_RL = 0` vs `1.0`).
- **Exit Gate**: 3 consecutive 30 s hovers with position RMSE `< 0.35 m`, motor temperature `< 65 °C`, servo temp `< 55 °C`.

### Stage 3 — Untethered Indoor Hover & Agile Figure-8 Tracking
- **Setup**: Motion-capture / onboard optical-flow indoor arena (`>= 10 m x 8 m`), safety pilot on standby with instant `POS 0` fallback.
- **Procedure**:
  1. Untethered hover (`20 s`), followed by low-speed forward/lateral box translation (`1.5 m/s`).
  2. Execute 3D Figure-8 banked turns (`2.5–4.0 m/s`), verifying coordinated abdomen yaw bending and wing differential pitch.
  3. Verify mid-flight `POS 2 -> POS 0` instant fallback produces zero attitude transient `> 10°`.

### Stage 4 — Outdoor / Large-Hall Full-Envelope Transition & Fault-Injection Validation
- **Setup**: Calm outdoor field (`wind < 2.5 m/s`) or large hangar (`>= 30 m` runway) with clear emergency landing zone.
- **Procedure**:
  1. Execute continuous `Hover (0 m/s) -> Cruise (5.5 m/s) -> Glide (f = 0 Hz, 2 s) -> Cruise -> Hover` transition while logging onboard power & phase shift $\Delta\Phi(t)$.
  2. **Software-Simulated Servo Degradation Test** (strictly at altitude `>= 3.5 m` with instant restore switch): software-attenuate `FR` servo command gain to `35%` + `+6°` bias for `3.0 s` under `POS 2 (alpha_RL = 1.0)`, confirming bounded roll recovery and safe return to hover.

### Emergency Abort Criteria (Immediate `POS 0` or Kill Switch)
1. Attitude excursion `|roll| > 65°` or `|pitch| > 65°` without immediate recovery rate (`< 0.3 s`).
2. Audible structural flutter / carbon spar delamination or phase-lock slip `> 30°` for `> 0.5 s`.
3. Battery pack voltage under load `< 3.45 V/cell` or telemetry link dropout `> 0.5 s`.
