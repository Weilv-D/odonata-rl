# ODONATA-M200 — 8-DoF Bionic Four-Wing Dragonfly Digital Twin, 8-CH RC & Asymmetric GRU-RMA Residual RL Platform

An end-to-end aerodynamic simulation, benchtop system identification, safety-gated residual reinforcement learning, 8-channel RC teleoperation, and Three.js 3D digital twin platform for a **0.66 m wingspan, 200 g, 8-DoF** four-wing bionic dragonfly ornithopter.

---

## 1. System Architecture

```
D:\WORKSPACE\Flydragon
├── start_console.ps1                  # One-click launcher (http://127.0.0.1:8090)
├── requirements.txt                   # Python dependencies (PyTorch CUDA 12.8 + FastAPI)
├── demo.html                          # Original single-file aerodynamic prototype
├── backend/
│   ├── aero/
│   │   ├── config.py                  # ODONATA-M200 8-DoF airframe & aerodynamic spec
│   │   ├── uvlm.py                    # Offline 3D Katz-Plotkin free-wake UVLM solver & calibrator
│   │   └── ubet_sim.py                # PyTorch CUDA 500 Hz 6-DoF UBET engine (LEV, added mass,
│   │                                  #   delayed wake, Butterworth IMU anti-aliasing LPF, recoil,
│   │                                  #   ground effect, landing gear, structural bend, 2S LiPo)
│   ├── control/
│   │   ├── classical_controller.py    # Cascaded geometric/PD safety backbone, Schmitt-TECS glide
│   │   │                              #   guard, hover X-mix yaw, and RC STABILIZE/GLIDE controller
│   │   └── rc_protocol.py             # Standard 8-CH PWM (1000-2000 us), Futaba 25-byte SBUS &
│   │                                  #   TBS CRSF/ELRS 0x16 CRC8 codecs, Failsafe watchdog
│   ├── rl/
│   │   ├── env.py                     # 4-task GPU-vectorized POMDP (H=20 anti-aliased obs,
│   │   │                              #   9-DoF dynamic-gated residual action, alpha_RL DR)
│   │   └── ppo.py                     # 36,809-param Asymmetric GRU/TCN-RMA PPO trainer,
│   │                                  #   Adaptive KL LR, timeout bootstrap, batched 4-task eval
│   ├── sysid/bench_sysid.py           # Servo FOPDT & 12-point tethered load-cell SysID
│   ├── api/server.py                  # FastAPI + WebSocket real-time server & static host
│   └── tests/                         # 20 unit, physics, SBUS/CRSF, Schmitt-glide, RL & WS tests
├── frontend/                          # Vite + TypeScript + Three.js CNC flight-test console
│   └── src/
│       ├── state/ConsoleStore.ts      # Reactive single-source-of-truth store & replay buffer
│       ├── state/AlertEngine.ts       # Hysteresis + minimum-hold debounced annunciator engine
│       ├── net/SimClient.ts           # Exponential-backoff WebSocket & REST telemetry client
│       ├── scene/DragonflyScene.ts    # Twill-carbon/titanium/iridescent 3D model & cameras
│       ├── scene/AirflowVisuals.ts    # Optical vortex ribbons, keep-out wind & Fresnel thermal
│       ├── ui/TopBar.ts               # 4-mode rocker, live link Hz & transport controls
│       ├── ui/LeftDock.ts             # Mode-contextual commands, plant scaling, waypoints & rig
│       ├── ui/RightDock.ts            # OLED KPIs, scopes, collapsible RMA, powertrain & replay
│       ├── ui/ViewportHud.ts          # Inline wind compass, debounced alerts & layer controls
│       ├── ui/LogDrawer.ts            # Collapsible bottom event terminal (filter/search/export)
│       ├── ui/RCCockpit.ts            # Mode-2 dual sticks + keyboard + Gamepad API
│       ├── ui/HudOverlay.ts           # Toggleable artificial horizon & Click-to-Fly radar
│       ├── ui/Scopes.ts               # Real-time lift/recoil, residual, RC PWM & UVLM scopes
│       ├── audio/SoundEngine.ts       # WebAudio wingbeat hum & avionics alert synthesizer
│       └── main.ts                    # Thin modular application bootstrapper
├── experiments/
│   ├── run_uvlm_and_sysid.py          # 3D UVLM tandem phase sweep + benchtop SysID
│   ├── run_rma_window_ablation.py     # Controlled TCN-H8 vs TCN-H20 vs GRU-H20 RMA ablation
│   ├── run_rl_experiments.py          # Asymmetric GRU/TCN-RMA Residual PPO + alpha_RL sweep
│   ├── generate_figures.py            # 300-DPI IEEE publication figures (PNG + PDF)
│   ├── reproduce_all.ps1              # End-to-end reproducibility pipeline
│   ├── checkpoints/                   # Deployed GRU-H20 checkpoint & encoder ablation weights
│   └── results/                       # Verified UVLM, SysID, ablation & trace JSON artifacts
└── paper/
    ├── odonata_m200_paper.pdf         # Compiled 6-page IEEE journal PDF
    ├── odonata_m200_paper.tex         # Strict IEEEtran two-column LaTeX source
    ├── odonata_m200_paper.md          # Complete Markdown technical report
    ├── bench_sysid_and_flight_test_protocol.md
    └── figures/                       # TikZ fig1 + fig2..fig5 (.pdf & 300-DPI .png)
```

---

## 2. Quick Start (3D Digital Twin & 8-CH RC Lab)

```powershell
# Recommended one-click launch (builds frontend/dist if absent, serves at http://127.0.0.1:8090)
.\start_console.ps1

# Or manual launch:
.\.venv\Scripts\python.exe -m uvicorn backend.api.server:app --host 127.0.0.1 --port 8090
```

> **Windows Port Note**: Port `8000` is frequently reserved by Hyper-V / WinNAT (`WinError 10013`). The console defaults to port **`8090`** (`-Port` flag supported).

### 8-Channel RC Channel Mapping (Software + SBUS / CRSF HIL)
| Channel | Function | Range / Positions | Input Mapping |
| --- | --- | --- | --- |
| **CH1** | Roll / Aileron | `1000–2000 μs` (`-1..+1`) | `A / D` · Right Stick X · Gamepad |
| **CH2** | Pitch / Elevator | `1000–2000 μs` (`-1..+1`) | `W / S` · Right Stick Y · Gamepad |
| **CH3** | Throttle / Climb | `1000–2000 μs` (`0..1`) | `R / F` (`Shift / Ctrl`) · Left Stick Y |
| **CH4** | Yaw / Rudder | `1000–2000 μs` (`-1..+1`) | `Q / E` · Left Stick X |
| **CH5** | Flight Sub-Mode | `POS-HOLD` / `STABILIZE` / `GLIDE (0 Hz)` | 3-pos switch |
| **CH6** | Residual Blend $\alpha_{\text{RL}}$ | `0.0` (Classical) / `0.5` / `1.0` (Full RL) | 3-pos safety switch |
| **CH7** | Manual Phase Shift $\Delta\Phi$ | `0°–180°` (active in STABILIZE) | Rotary slider |
| **CH8** | Arm / Return / Kill | `KILL` / `ARMED` / `RTH` | 3-pos safety switch |

---

## 3. Verification, Build & Reproducing Experiments

```powershell
# Run all 20 backend unit, physics, Schmitt-glide, SBUS/CRSF, RL & WebSocket tests
.\.venv\Scripts\python.exe -m pytest backend/tests -v

# Rebuild TypeScript + Three.js production bundle
cd frontend; npm run build; cd ..

# Run full reproducibility pipeline (UVLM + SysID + Encoder Ablation + GRU-H20 RL + Figures)
.\experiments\reproduce_all.ps1
```

---

## 4. Verified Experimental Results (RTX 4070 CUDA)

### 4.1 Multi-Fidelity Aerodynamics & Benchtop SysID
- **3D UVLM Calibration**: Optimal cruise phase shift $\Delta\Phi^* = 71.3^\circ$ (`wake_downwash_gain = 0.4674`, `swirl_recovery_gain = 0.2512`); counter-stroking ($\Delta\Phi = 180^\circ$) cuts cruise lift oscillation RMS by **68.7%** (`4.958 N -> 1.553 N`).
- **500 Hz → 50 Hz IMU Anti-Aliasing**: 2nd-order Butterworth LPF (`fc = 12–14 Hz`) slashes above-Nyquist (`>25 Hz`) flapping-recoil accelerometer energy by **66×** (`23.99% -> 0.36%`).
- **Benchtop SysID**: Servo FOPDT $R^2 = 0.99961$ (`RMSE = 0.247°`); 12-point tethered load-cell $R^2 = 0.9984$ (`Lift RMSE = 0.0219 N`).

### 4.2 Temporal Encoder & Window Ablation (`5.90M` RL Steps, `<40K` Params)
| Encoder (Window) | Actor Params | 4-Task Surv. | Return ($\alpha=0.5$) | 3D Wind $R^2$ | Lift/Weight $R^2$ | Task-3 Fault $R^2$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `TCN-H8` (0.16 s) | 30,153 | 91.1% | +1370.3 | +0.280 | +0.670 | +0.149 |
| `TCN-H20` (0.40 s) | 37,113 | 94.8% | +1357.2 | +0.300 | +0.665 | -0.013 |
| **`GRU-H20` (0.40 s)** | **36,809** | **95.8%** | **+1401.9** | **+0.323** | **+0.694** | **+0.302** |

### 4.3 Full-Convergence `GRU-H20` Benchmarks (`23.6M` RL Steps, 48 Eps/Task, Full DR + Noise)
| Task | Classical Pos Err / Surv | GRU-H20 Pos Err / Surv | Error Reduction | Power / Stall Highlight |
| --- | :---: | :---: | ---: | --- |
| **T0: Hover+Gust** | `2.767 m` / `81.3%` | **`0.024 m` / `100.0%`** | **`-99.1%`** | Stall `5.21% -> 0.42%`, Power `15.76 -> 14.73 W` |
| **T1: Envelope+$\Delta\Phi$** | `0.383 m` / `100.0%` | **`0.128 m` / `100.0%`** | **`-66.7%`** | Power `10.06 -> 9.27 W` (**`-7.9%`**), `g_eff = 0.740` |
| **T2: AgileTraj** | `3.203 m` / `97.9%` | **`0.032 m` / `100.0%`** | **`-99.0%`** | Stall `19.50% -> 3.23%` |
| **T3: Stall+Fault** | `3.671 m` / `56.3%` | **`0.061 m` / `100.0%`** | **`-98.3%`** | Stall `5.98% -> 0.22%`, Survival `56.3% -> 100%` |

- **Disentangled RMA Latent Identification (Converged `GRU-H20`)**: Effective lift-to-weight ratio $R^2 = \mathbf{0.868}$ (`RMSE = 0.117`, vertical-wind cross-correlation $r = 0.080$), lateral wind $R^2 = 0.639$, Task-3 fault health mean $R^2 = 0.371$ (`FL: 0.333`, `FR: 0.503`, `HL: 0.302`, `HR: 0.347`).
- **Continuous Safety-Fade Sweep ($\alpha_{\text{RL}}: 0.00 \to 0.25 \to 0.50 \to 0.75 \to 1.00$)**: Strictly monotonic return gains across all four tasks (`4-Task Mean Return: +291.9 -> +1304.4 -> +1906.4 -> +2099.7 -> +2150.4`), reaching **100.0% survival** across all tasks from $\alpha_{\text{RL}} \ge 0.50$.
