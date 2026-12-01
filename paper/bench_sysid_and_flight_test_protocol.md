# ODONATA-M200 Benchtop System Identification & Staged First-Flight Safety Protocol

> **Target Platform**: ODONATA-M200 Medium Bionic Four-Wing Dragonfly Ornithopter (`b = 0.66 m`, `m = 200 g`, `W = 1.962 N`, `f = 0–16.5 Hz`, 8-DoF Electronic Phase-Shift Dual Crank + 4 Independent Wing-Root Pitch Servos + 2-DoF Articulated 7-Segment Abdomen)  
> **Control Stack**: Identified Model-Based Classical Controller (`identified_model_base_c1`: 8-airspeed wing-balanced trim schedule + Cholesky WLS allocator + hysteresis passive-glide latch) + $500\,\mathrm{Hz}$ 2nd-Order Butterworth Anti-Aliased IMU Front-End ($f_c = 12\,\mathrm{Hz}$) + $36{,}456$-Parameter Asymmetric `GRU-H20` Pure 8-DoF Residual PPO (`M0@300`) with continuous RC authority blend gain $\alpha_{\mathrm{RL}} \in [0, 1]$.

---

## Part 1: Benchtop System Identification (SysID) Protocol

To anchor simulation parameters and domain randomization bounds directly to physical hardware measurements prior to untethered flight, execute the three benchtop identification stages below and feed the logged datasets into [`backend/sysid/bench_sysid.py`](../backend/sysid/bench_sysid.py) to regenerate `experiments/results/calibrated_aero.json`, `trim_schedule.json`, and `control_effectiveness.json`.

### 1.1 Stage A — Wing-Root Pitch Servo FOPDT Identification
**Objective**: Identify exact DC gain $K$, first-order lag $\tau_s$, pure transport delay $t_d$, and mechanical backlash for all four wing-root pitch servos (`FL, FR, HL, HR`) and the two abdomen trim servos.

1. **Test Rig Setup**:
   - Rigidly clamp the carbon thorax frame to an optical breadboard; run an unloaded baseline without wing membranes, then repeat with full carbon-sparred membranes in still air to capture aerodynamic hinge-moment loading.
   - Instrument the wing-root pitch horn with a lightweight 12-bit magnetic rotary encoder (`AS5600`, `<2 g`) or high-speed optical tracking (`>= 500 Hz`).
2. **Excitation Signal (`500 Hz` logging)**:
   - Multi-step input: `+20°` (`0.50 s`) → `-15°` (`0.45 s`) → `0°` (`0.05 s`).
   - Logarithmic frequency chirp: `1.5 Hz → 10.0 Hz`, amplitude `18°`, duration `1.0 s`.
3. **Parameter Extraction & Benchmark Reference**:
   - Run `identify_servo_fopdt(t, u_deg, y_meas_deg)` in [`backend/sysid/bench_sysid.py`](../backend/sysid/bench_sysid.py).
   - **Verified Reference Fit**: $K = 0.9852$, $\tau_s = 25.07 \pm 0.05\,\mathrm{ms}$, $t_d = 12 \pm 1\,\mathrm{ms}$, $-3\,\mathrm{dB}$ bandwidth $6.35\,\mathrm{Hz}$, RMSE $0.247^\circ$, $R^2 = 0.99961$.
   - **Pass Criteria**: $R^2 \ge 0.985$, $\mathrm{RMSE} \le 0.5^\circ$, $f_{-3\mathrm{dB}} = \frac{1}{2\pi\tau_s} \ge 5.5\,\mathrm{Hz}$, $t_d \le 16\,\mathrm{ms}$.
   - **Sim-to-Real Update**: Update `AeroCalibration.servo_tau` and `servo_delay`; set RL Domain Randomization bounds to $[0.80\hat{\tau}_s, 1.25\hat{\tau}_s]$ (`[20.1, 31.3] ms` at nominal).

### 1.2 Stage B — Electronic Phase-Lock Loop (PLL) Verification
**Objective**: Verify that the dual brushless crank drives maintain commanded fore–hind phase shift $\Delta\Phi \in [0^\circ, 180^\circ]$ continuously without inter-beat jumps under aerodynamic load.

1. Command step transitions in $\Delta\Phi_{\mathrm{cmd}}$: `0° → 90° → 180° → 71°` at $f = 10\,\mathrm{Hz}$ and $13.5\,\mathrm{Hz}$.
2. Log dual crank Hall / `AS5048A` encoders at `500 Hz`.
3. **Pass Criteria**: Steady-state phase tracking error $|\Delta\Phi - \Delta\Phi_{\mathrm{cmd}}| \le 4.0^\circ$; 90% settling time $\le 0.25\,\mathrm{s}$ ($\sim 3$ wingbeats); zero motor desync or over-current trip.

### 1.3 Stage C — Tethered 6-Axis Load-Cell & Open-Jet Wind-Tunnel 12-Point Sweep
**Objective**: Identify translational lift slope $k_{CL}$, high-AoA LEV coefficient $C_{T,\mathrm{LEV}}$, fore-to-hind wake downwash gain $g_{\mathrm{wake}}$, and swirl-recovery efficiency $g_{\mathrm{swirl}}$.

1. **Test Rig Setup**:
   - Mount the thorax CG onto a 6-axis strain-gauge sting (e.g., ATI Nano17 / Mini40, resolution $\le 0.01\,\mathrm{N}$, sampling $\ge 1000\,\mathrm{Hz}$) inside an open-jet wind tunnel ($U = 0\text{--}8\,\mathrm{m/s}$).
   - Simultaneously log 2S LiPo bus voltage and current (`INA226` / current probe) to calibrate electrical-to-aerodynamic efficiency.
2. **12-Point Calibration Matrix** (matching `experiments/run_uvlm_and_sysid.py`):
   - **Hover** ($U = 0\,\mathrm{m/s}$, body pitch $16^\circ\text{--}18^\circ$): $f \in \{11.5, 13.0, 14.5\}\,\mathrm{Hz}$, $\Delta\Phi \in \{0^\circ, 90^\circ, 180^\circ\}$.
   - **Transition** ($U = 2.0\text{--}3.5\,\mathrm{m/s}$, body pitch $8^\circ\text{--}14^\circ$): $\Delta\Phi \in \{60^\circ, 120^\circ\}$.
   - **Cruise** ($U = 5.5\text{--}6.0\,\mathrm{m/s}$, body pitch $4^\circ\text{--}6^\circ$): $\Delta\Phi \in \{0^\circ, 71^\circ, 90^\circ, 180^\circ\}$.
   - **Glide** ($U = 6.8\text{--}7.5\,\mathrm{m/s}$, $f = 0\,\mathrm{Hz}$): collective wing incidence $\theta \in \{6^\circ, 10^\circ\}$ (verify $L/D \approx 6.2$).
3. **Parameter Extraction & Acceptance**:
   - Run `identify_loadcell_aero(base_cfg, ops, meas_lift_N, meas_power_W)` and re-run `experiments/run_base_identification.py` to refresh the 8-airspeed trim table (`U = 0.0 -> 5.5 m/s`, aerodynamic power `11.99 -> 6.32 W`) and linearized Cholesky-WLS control effectiveness matrices.
   - **Verified Reference Fit**: Lift $R^2 = 0.99898$, lift RMSE $= 0.0200\,\mathrm{N}$ (`1.0%` of weight $1.962\,\mathrm{N}$), power RMSE $= 0.2338\,\mathrm{W}$.
   - **Pass Criteria**: Lift fit $R^2 \ge 0.98$, lift $\mathrm{RMSE} \le 0.08\,\mathrm{N}$ (`<4%` of weight), thrust-to-weight margin $T/W \ge 1.45$ at $f = 15\,\mathrm{Hz}$.
   - **Retrain Trigger**: If any identified aerodynamic constant deviates by more than $\pm 15\%$ from nominal calibration, re-run the residual RL training pipeline (`experiments/run_ablation_suite.py`) using the updated `calibrated_aero.json` before untethered flight.

---

## Part 2: Staged First-Flight Safety & Verification Checklist

Every flight stage requires explicit pass sign-off before advancing. Two independent hardware-level RC transmitter switches MUST be verified prior to arming:
- **CH8 Hardware Kill Switch**: Cuts motor ESC PWM immediately to zero (`< 20 ms`).
- **CH6 3-Position Residual Authority Switch ($\alpha_{\mathrm{RL}}$)**:
  - `POS 0`: **Classical Controller Only** ($\alpha_{\mathrm{RL}} = 0.00$, exact model-based autopilot)
  - `POS 1`: **Half-Authority Blended Residual** ($\alpha_{\mathrm{RL}} = 0.50$, verified $100\%$ survival across T0–T3 in simulation)
  - `POS 2`: **Full Pure 8-DoF Residual RL** ($\alpha_{\mathrm{RL}} = 1.00$, `M0@300`)

### Pre-Flight Hardware & Avionics Gate (Mandatory Every Session)
- [ ] **Structural & Linkage Check**: Inspect all 4 carbon leading-edge spars, wing-root pitch clevises, crank ball-links, and 7-segment abdomen hinges for cracks or mechanical play.
- [ ] **Mass & CG Verification**: Ready-to-fly mass within `200 g ± 10 g`; longitudinal CG within `±3 mm` of nominal thorax balance point with abdomen centered.
- [ ] **Battery & BEC Rail**: 2S `450 mAh` LiPo resting voltage $\ge 4.10\,\mathrm{V/cell}$; 5 V servo BEC ripple $< 100\,\mathrm{mV}$ under simultaneous 4-servo chirp sweep.
- [ ] **IMU Sign, $500\,\mathrm{Hz}$ Anti-Aliasing & Pitot Sanity**: Verify right-handed Y-up signs (nose-up $\to -\omega_x > 0$, right-bank $\to +\omega_z > 0$, left-yaw $\to +\omega_y > 0$); confirm the $500\,\mathrm{Hz}$ 2nd-order Butterworth LPF ($f_c = 12\,\mathrm{Hz}$) is active upstream of $50\,\mathrm{Hz}$ decimation (verified $32.5\times\text{--}87.5\times$ gyro and $34.3\times\text{--}255.9\times$ accel above-$25\,\mathrm{Hz}$ power attenuation, with $4.0\times$ lower vibration at $\Delta\Phi = 90^\circ$ vs. $0^\circ$); zero Pitot airspeed within $\pm 0.2\,\mathrm{m/s}$.
- [ ] **Policy Inference Timing & Safety Guard**: Confirm onboard `GRU-H20` actor forward pass ($36{,}456$ FP32 params / $146\,\mathrm{kB}$, $\sim 400\,\mathrm{k}$ MACs) executes in $< 3.0\,\mathrm{ms}$ on STM32H7 (`< 0.15 ms` on companion compute), outputs bounded $\|\mathbf{a}_{\mathrm{res}}\|_\infty \le 1.0$, enforces passive-glide mask $m_{g,0} = 0$ whenever the classical glide latch is active, and reverts automatically to $\alpha_{\mathrm{RL}} = 0.0$ on any NaN/Inf or timeout.
- [ ] **Kill & Blend Switch Bench Test**: Toggle `CH6` (`0.0 → 0.5 → 1.0 → 0.0`) with live telemetry verification and confirm `CH8` kill cutoff `< 20 ms`.

### Stage 1 — 3-DoF Spherical Gimbal Attitude Test (Zero Crash Risk)
- **Setup**: Mount thorax CG on a low-friction 3-DoF spherical gimbal indoors ($U = 0$).
- **Procedure**:
  1. Arm in `POS 0` ($\alpha_{\mathrm{RL}} = 0.0$). Ramp flapping to `11.5–13.0 Hz`. Verify stable pitch/roll/yaw attitude tracking under hand impulses.
  2. Step smoothly to `POS 1` ($\alpha_{\mathrm{RL}} = 0.5$) and `POS 2` ($\alpha_{\mathrm{RL}} = 1.0$). Confirm smooth servo motion (wing-pitch slew RMS comparable to benchmark $291^\circ/\mathrm{s}$, saturation $< 1\%$).
- **Exit Gate**: Pitch/roll settling time $< 0.6\,\mathrm{s}$; zero divergent oscillation over a continuous $60\,\mathrm{s}$ run.

### Stage 2 — Vertical Safety-Tethered Hover (Slack Overhead Line)
- **Setup**: Indoor netted arena ($\ge 6\,\mathrm{m} \times 6\,\mathrm{m} \times 4\,\mathrm{m}$), overhead slack tether ($1.5\,\mathrm{m}$ free play), and foam floor mats.
- **Procedure**:
  1. Liftoff in `POS 0` ($\alpha_{\mathrm{RL}} = 0.0$) to $1.5\,\mathrm{m}$ altitude; verify trim hover frequency ($12\text{--}13.5\,\mathrm{Hz}$) and bounded horizontal drift.
  2. Engage `POS 1` ($\alpha_{\mathrm{RL}} = 0.5$) and `POS 2` ($\alpha_{\mathrm{RL}} = 1.0$) in mid-hover; verify smooth transition without altitude jump ($|\Delta y| < 0.15\,\mathrm{m}$).
  3. Trigger a calibrated floor-fan crosswind gust ($2.0 \to 3.0\,\mathrm{m/s}$) and log tracking RMSE for $\alpha_{\mathrm{RL}} = 0.0$ vs. $1.0$.
- **Exit Gate**: Three consecutive $30\,\mathrm{s}$ hovers with position RMSE $< 0.35\,\mathrm{m}$, motor temperature $< 65\,^\circ\mathrm{C}$, and servo temperature $< 55\,^\circ\mathrm{C}$.

### Stage 3 — Untethered Indoor Hover, Agile Tracking & Mid-Flight Fallback
- **Setup**: Motion-capture / optical-flow arena ($\ge 10\,\mathrm{m} \times 8\,\mathrm{m}$) with safety pilot holding instant `POS 0` switch.
- **Procedure**:
  1. Execute $20\,\mathrm{s}$ untethered hover and low-speed $1.5\,\mathrm{m/s}$ box translation.
  2. Fly 3D figure-eight banked turns ($2.5\text{--}4.0\,\mathrm{m/s}$), verifying coordinated abdomen yaw bending and differential wing pitch.
  3. Perform planned mid-flight `POS 2 → POS 0` ($\alpha_{\mathrm{RL}}: 1 \to 0$) authority disengagement, verifying clean classical recovery with altitude excursion $< 0.30\,\mathrm{m}$ and attitude transient $< 10^\circ$.

### Stage 4 — Full-Envelope Transition, Passive Gliding & Software Fault Validation
- **Setup**: Calm outdoor field ($\mathrm{wind} < 2.5\,\mathrm{m/s}$) or large hangar ($\ge 30\,\mathrm{m}$ runway) with clear emergency landing zone.
- **Procedure**:
  1. Execute continuous `Hover (0 m/s) → Cruise (5.5 m/s, ΔΦ ≈ 71°) → Passive Glide (f = 0 Hz, 2 s) → Cruise → Hover` while logging bus power, $f_{\mathrm{act}}(t)$, and $\Delta\Phi(t)$.
  2. **Software-Simulated Servo Degradation Test** (strictly at altitude $\ge 3.5\,\mathrm{m}$ with instant restore switch): software-attenuate `FR` pitch authority to `30%` (70% authority loss) for $3.0\,\mathrm{s}$ under `POS 2` ($\alpha_{\mathrm{RL}} = 1.0$), verifying bounded roll recovery and safe return to hover.

### Emergency Abort Criteria (Immediate `POS 0` or `CH8` Kill Switch)
1. Attitude excursion $|\mathrm{roll}| > 65^\circ$ or $|\mathrm{pitch}| > 65^\circ$ without immediate restoring rate ($< 0.3\,\mathrm{s}$).
2. Audible structural flutter, carbon spar delamination, or phase-lock slip $> 30^\circ$ sustained for $> 0.5\,\mathrm{s}$.
3. Loaded battery voltage $< 3.45\,\mathrm{V/cell}$ or telemetry/RC link dropout $> 0.5\,\mathrm{s}$ (triggers automatic RC failsafe to `POS 0` / low-voltage auto-landing).
