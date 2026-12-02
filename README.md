# ODONATA-M200 — Physics-Informed Asymmetric Recurrent Residual Control & 3D Digital Twin for an 8-DoF Four-Wing Dragonfly Ornithopter

An end-to-end multi-fidelity aerodynamic simulation, benchtop system identification, pure 8-DoF asymmetric recurrent residual reinforcement learning, 8-channel RC teleoperation, and real-time Three.js 3D digital-twin platform for a **$0.66\,\mathrm{m}$ wingspan, $200\,\mathrm{g}$, 8-DoF** bionic four-wing dragonfly ornithopter.

> **Manuscript**: [English IEEE PDF](paper/odonata_m200_paper.pdf) · [中文版 IEEE PDF](paper/odonata_m200_paper_zh.pdf) · [LaTeX (EN)](paper/odonata_m200_paper.tex) · [LaTeX (ZH)](paper/odonata_m200_paper_zh.tex) · [Markdown Manuscript](paper/odonata_m200_paper.md) · [Hardware SysID & First-Flight Protocol](paper/bench_sysid_and_flight_test_protocol.md)

---

## 1. Headline Verified Results (`seed=999`, 200 Episodes/Task, Full DR + Sensor Noise)

| Metric | Classical Base ($\alpha_{\mathrm{RL}}{=}0$) | **Flagship `M0@300` (`GRU-H20`)** | Pure-RL Reference (`M1`) | Key Takeaway |
| --- | :---: | :---: | :---: | --- |
| **4-Task Mean Survival** (800 eps) | `97.4%` (`90.5%` on T3) | **`100.0%`** (CI `[98.17, 100]%`) | `99.9%` (`99.5%` on T0) | Zero nominal crashes across all 4 regimes |
| **4-Task Mean 3D Pos. Error** | `0.3535 m` | **`0.0488 m`** | `0.0332 m` | **$7.2\times$ tighter tracking** than classical base |
| **T1 Full-Envelope Power** | `10.00 W` | **`8.36 W`** (`-16.4%`) | `7.72 W` | **16.4% power savings** while respecting glide |
| **T1 Glide-Window $f_{\mathrm{act}}$ / 0-Flap** | `5.23 Hz` (`34.1%`) | **`4.11 Hz`** (`47.5%` 0-Hz) | `9.80 Hz` (`0.0%` 0-Hz) | Pure-RL violates passive gliding; `M0` preserves it |
| **4-Task Wing-Servo Slew RMS** | `169.7 °/s` (`0.84%` sat) | **`291.2 °/s`** (`0.07%` sat) | `400.8 °/s` (`0.06%` sat) | Lowest RL actuation burden (`-27.3%` vs. Pure-RL) |
| **11-Condition OOD Survival** (2,200 eps) | `85.32%` (min `61.0%`) | **`99.95%`** (`10/11` at `100%`, min `99.5%`) | `98.86%` (min `92.5%` @ 4.5 m/s) | Dominant extreme-gust + severe-fault survival |
| **Continuous Fallback ($\alpha_{\mathrm{RL}}: 1\to 0$)** | Exact ($\alpha{=}0$) | **`98.1%` overall** (`100%` T0–T2, `92.5%` T3) | N/A (none) | Smooth classical recovery at any blend gain |
| **Deployable Actor Footprint** | — | **`36,456` params** (`146 kB` FP32) | `36,456` params | `~400k` MACs/step (`2–3 ms` on STM32H7) |

- **3D UVLM & 12-Point Benchtop SysID**: Optimal cruise phase shift $\Delta\Phi^* = 71.3^\circ$ (`wake_downwash_gain = 0.4674`, `swirl_recovery_gain = 0.0718`); counter-stroking ($0^\circ \to 180^\circ$) suppresses cruise lift ripple by **68.7%** and vertical recoil by **82.3%**. Benchtop servo FOPDT recovers $\tau = 25.07 \pm 0.05\,\mathrm{ms}$, $t_d = 12 \pm 1\,\mathrm{ms}$ ($R^2 = 0.99961$); 12-point load-cell SysID achieves lift **$R^2 = 0.99898$** (`RMSE = 0.0200 N`, power `RMSE = 0.2338 W`). Static unpowered glide reaches **$L/D = 6.20$** at $6.8\,\mathrm{m/s}$, $f = 0\,\mathrm{Hz}$.
- **$500\,\mathrm{Hz}$ Pure-AC IMU Anti-Aliasing**: 2nd-order Butterworth LPF ($f_c = 12\,\mathrm{Hz}$) rejects above-Nyquist ($>25\,\mathrm{Hz}$) power by **$32.5\times\text{--}87.5\times$** (gyro) and **$34.3\times\text{--}255.9\times$** (accel), with quadrature phasing ($\Delta\Phi = 90^\circ$) cutting residual aliased acceleration RMS by **$4.0\times$** ($1.31 \to 0.33\,\mathrm{m/s^2}$) relative to in-phase flapping.
- **Frozen-Encoder Linear Probe (`M0` vs. `M2`)**: Offline Ridge linear probes ($\lambda = 0.1$, $13{,}824$ train $\to 6{,}912$ held-out `seed=999` samples) confirm joint auxiliary physical supervision increases latent linear decodability $R^2$ from `(0.288, 0.478, 0.103)` (`M2`) to **`(0.451, 0.704, 0.170)`** (`M0`) across (3D wind, $k_a/k_m$, T3 servo health)—a **+47.3% to +64.0% relative gain**.
- **Asymptotic Budget & Overtraining Analysis (`300 → 700` Updates)**: Extending training beyond the pre-specified 300-update standard budget to $700$ updates ($183.5\,\mathrm{M}$ RL steps) trims nominal error by only $2.8\,\mathrm{mm}$ (`0.0488 → 0.0460 m`) while introducing mild in-distribution overtraining fluctuations under unseen $4.5\,\mathrm{m/s}$ gusts (`99.5% → 94.0%` at update 600, `97.5%` at update 700), confirming `300` updates as the optimal efficiency–generalization operating point.

---

## 2. Repository Architecture

```
D:\WORKSPACE\Flydragon
├── start_console.ps1                  # One-click 3D Digital Twin launcher (http://127.0.0.1:8090)
├── requirements.txt                   # Local Python dependencies (PyTorch CUDA + FastAPI + pytest)
├── backend/
│   ├── aero/
│   │   ├── config.py                  # ODONATA-M200 8-DoF airframe, trim & aero spec
│   │   ├── uvlm.py                    # Offline 3D Katz-Plotkin free-wake UVLM solver & calibrator
│   │   └── ubet_sim.py                # GPU-vectorized 500 Hz 6-DoF C-infinity UBET plant (Frame-S,
│   │                                  #   Berman-Wang kinematics, LEV, added mass, delayed wake,
│   │                                  #   Butterworth IMU LPF, inertial recoil, ground effect, 2S LiPo)
│   ├── control/
│   │   ├── classical_controller.py    # Identified model-based classical controller (8-speed trim,
│   │   │                              #   Cholesky WLS allocator, hysteresis glide latch, RC modes)
│   │   └── rc_protocol.py             # 8-CH PWM (1000-2000 us), Futaba 25-byte SBUS &
│   │                                  #   TBS CRSF/ELRS 0x16 CRC8 codecs, Failsafe watchdog
│   ├── rl/
│   │   ├── env.py                     # 4-task GPU-vectorized POMDP (41-D x H=20 -> 820-D obs,
│   │   │                              #   8-DoF pure residual mixer, passive-glide mask, alpha_RL DR)
│   │   └── ppo.py                     # 36,456-param Asymmetric GRU/TCN/MLP Residual PPO trainer,
│   │                                  #   offline auxiliary physical estimator, CUDA Graph compilation
│   ├── sysid/bench_sysid.py           # Wing-root servo FOPDT & 12-point tethered load-cell SysID
│   ├── api/server.py                  # FastAPI + WebSocket real-time station, live policy hot-swap
│   └── tests/                         # Full backend unit, physics, Rust parity, SBUS/CRSF, RL & WS tests
├── frontend/                          # Vite + TypeScript + Three.js Console V3 flight-test station
│   ├── public/                        # Multi-res favicon.ico & vector favicon.svg
│   └── src/
│       ├── state/                     # ConsoleStore.ts & hysteresis-debounced AlertEngine.ts
│       ├── net/SimClient.ts           # Auto-reconnecting WebSocket & REST telemetry client
│       ├── scene/                     # DragonflyScene.ts (4-wing PBR model) & AirflowVisuals.ts
│       ├── ui/                        # TopBar, LeftDock, RightDock, ViewportHud, LogDrawer,
│       │                              #   Mode-2 RCCockpit, Aviation PFD + Zoom Radar, Scopes
│       └── audio/SoundEngine.ts       # WebAudio wingbeat hum & avionics synthesizer
├── experiments/
│   ├── run_uvlm_and_sysid.py          # Step 1: 3D UVLM sweep + 12-pt load-cell & servo FOPDT SysID
│   ├── run_base_identification.py     # Step 1/2: 8-airspeed trim schedule & WLS effectiveness tables
│   ├── run_base_acceptance.py         # Step 2: Standalone classical controller 200-ep/task acceptance
│   ├── run_ablation_suite.py          # Step 3: Controlled 7-variant 300-update ablation suite (M0-M6)
│   ├── run_ood_stress.py              # Step 4: 11-condition OOD stress suite (2,200 eps/model)
│   ├── run_imu_spectral_analysis.py   # Step 4: 4-regime 500 Hz pure-AC IMU anti-aliasing verification
│   ├── run_flagship_pipeline.py       # Step 5: Asymptotic 300->700 study & full 200-ep diagnostics
│   ├── run_cloud_pipeline.sh          # Autonomous Linux GPU end-to-end cloud pipeline (Steps 3-5)
│   ├── generate_figures.py            # Step 6: Publication vector PDF + 300-DPI PNG figures (Fig. 2-8)
│   ├── reproduce_all.ps1              # End-to-end Windows reproducibility orchestrator
│   ├── checkpoints/                   # Canonical M0@300 flagship + all M0-M6 compatible checkpoints
│   └── results/                       # Verified JSON outputs (UVLM, SysID, ablation, OOD, IMU, traces)
└── paper/
    ├── odonata_m200_paper.pdf         # Compiled 10-page English IEEE journal PDF
    ├── odonata_m200_paper_zh.pdf      # Compiled 9-page Chinese IEEE journal PDF (XeLaTeX)
    ├── odonata_m200_paper.tex         # English IEEEtran two-column LaTeX source
    ├── odonata_m200_paper_zh.tex      # Chinese IEEEtran two-column XeLaTeX source
    ├── odonata_m200_paper.md          # Complete Markdown manuscript with embedded figures
    ├── bench_sysid_and_flight_test_protocol.md
    └── figures/                       # Strict Fig. 1–8 vector PDF + 300-DPI PNG suite
```

---

## 3. Quick Start — 3D Digital Twin & Flight-Test Console V3

```powershell
# Recommended one-click launch (builds frontend/dist if needed, serves at http://127.0.0.1:8090)
.\start_console.ps1

# Or direct Uvicorn launch:
.\.venv\Scripts\python.exe -m uvicorn backend.api.server:app --host 127.0.0.1 --port 8090
```

> **Windows Port Note**: Port `8000` is often reserved by Hyper-V / WinNAT (`WinError 10013`). The console defaults to port **`8090`** (`-Port` flag supported).

### Console V3 Highlights
- **Live Policy Hot-Swap**: Instantly switch at runtime across all 10 compatible checkpoints (`Classical Base`, `Canonical Flagship M0@300`, `M0–M6` ablation models, and asymptotic continuation checkpoints) with continuous $\alpha_{\mathrm{RL}} \in [0, 1]$ blending.
- **Ergonomic Mode-2 RC Cockpit & Hardware HIL**: Dual virtual sticks (split-corner or center-docked), keyboard ramping, browser Gamepad API, and standard 8-CH PWM / Futaba SBUS / TBS CRSF-ELRS codecs with failsafe watchdog.
- **Interactive Aviation PFD & Click-to-Fly Zoom Radar**: Live artificial horizon, `±8/12/18 m` zoomable radar with waypoint queue, automatic IDLE/CRASHED takeoff on waypoint/patrol dispatch, and isolated tethered wind-tunnel bench mode.

### 8-Channel RC Mapping
| Channel | Function | Range / Positions | Input Mapping |
| --- | --- | --- | --- |
| **CH1** | Roll / Aileron | `1000–2000 μs` (`-1..+1`) | `A / D` · Right Stick X · Gamepad |
| **CH2** | Pitch / Elevator | `1000–2000 μs` (`-1..+1`) | `W / S` · Right Stick Y · Gamepad |
| **CH3** | Throttle / Climb | `1000–2000 μs` (`0..1`) | `R / F` (`Shift / Ctrl`) · Left Stick Y |
| **CH4** | Yaw / Rudder | `1000–2000 μs` (`-1..+1`) | `Q / E` · Left Stick X |
| **CH5** | Flight Sub-Mode | `POS-HOLD` / `STABILIZE` / `GLIDE (0 Hz)` | 3-pos switch |
| **CH6** | Residual Blend $\alpha_{\mathrm{RL}}$ | `0.0` (Classical) / `0.5` / `1.0` (Full RL) | 3-pos safety switch |
| **CH7** | Manual Phase Shift $\Delta\Phi$ | `0°–180°` (active in `STABILIZE`) | Rotary slider |
| **CH8** | Arm / Return / Kill | `KILL` / `ARMED` / `RTH` | 3-pos safety switch |

---

## 4. Testing, Build & Full Reproducibility

```powershell
# 1. Run full backend & trajectory planner pytest verification suite
.\.venv\Scripts\python.exe -m pytest backend/tests tests -v

# 2. Run frontend strict typecheck, Vitest suite & production bundle build (Vite + TypeScript + Three.js)
cd frontend; npm run typecheck; npm test; npm run build; cd ..

# 3. Reproduce physics calibration, tests, figures & LaTeX PDF (add -RunFullRL to retrain all 7 ablation runs)
.\experiments\reproduce_all.ps1
```

For autonomous Linux cloud GPU execution of Steps 3–5 (7-variant 300-update ablation + 11-condition OOD + 500 Hz IMU spectral verification + asymptotic continuation):

```bash
bash experiments/run_cloud_pipeline.sh
```
