# ODONATA-M200 // Four-Wing Dragonfly Ornithopter Research, Residual RL & 8-CH RC Digital Twin

An end-to-end scientific simulation, benchtop system identification, GPU-accelerated Residual Reinforcement Learning, and real-time 3D teleoperation platform for a **200 g, 0.66 m wingspan, 8-DoF bionic four-wing dragonfly ornithopter** (Festo BionicOpter class).

> The original single-file prototype is preserved untouched at [`demo.html`](./demo.html) as a historical reference baseline.

---

## 1. Repository Structure

```text
D:\WORKSPACE\Flydragon\
├── demo.html                                   # Preserved original single-file prototype
├── README.md                                   # Project guide & quick reference
├── requirements.txt                            # Python dependencies (PyTorch CUDA 12.8)
├── start_console.ps1                           # One-click launcher for the 3D console (port 8090)
├── backend/
│   ├── aero/
│   │   ├── config.py                           # ODONATA-M200 geometry, inertia & AeroCalibration
│   │   ├── uvlm.py                             # Offline 3D Katz-Plotkin free-wake UVLM solver
│   │   └── ubet_sim.py                         # PyTorch CUDA 6-DoF UBET (recoil, GE, gear, LiPo, thermal)
│   ├── control/
│   │   ├── classical_controller.py             # Cascaded geometric/PID backbone + RC STABILIZE/GLIDE
│   │   └── rc_protocol.py                      # 8-CH PWM (1000-2000us), SBUS/CRSF codecs & Failsafe
│   ├── rl/
│   │   ├── env.py                              # 4-task GPU-vectorized Residual POMDP + curriculum + DR
│   │   └── ppo.py                              # Asymmetric Residual PPO (37.6K Actor + Privileged Critic)
│   ├── sysid/
│   │   └── bench_sysid.py                      # Servo FOPDT & 12-point 6-axis load-cell SysID pipeline
│   ├── api/
│   │   └── server.py                           # FastAPI + WebSocket 5-mode real-time server & static host
│   └── tests/                                  # 17 automated unit & integration tests (pytest)
├── frontend/                                   # Vite + TypeScript + Three.js aerospace CNC console
│   ├── src/
│   │   ├── scene/DragonflyScene.ts             # PBR carbon/titanium/iridescent wings, trails, FPV, thermal
│   │   ├── ui/HudOverlay.ts                    # Aviation Artificial Horizon + Click-to-Fly Radar
│   │   ├── ui/RCCockpit.ts                     # Mode-2 dual sticks + Keyboard + Gamepad API
│   │   ├── ui/Scopes.ts                        # Lift/Recoil, Residual RL, 8-CH RC PWM & UVLM scopes
│   │   ├── audio/SoundEngine.ts                # WebAudio bionic wingbeat & alert synthesizer
│   │   ├── main.ts / styles.css / types.ts     # Tabbed anodized console, Recorder, Replay & A/B Ghost
│   └── dist/                                   # Pre-built production bundle served directly on "/"
├── experiments/
│   ├── run_uvlm_and_sysid.py                   # Exp 1: 3D UVLM phase sweep + Benchtop SysID
│   ├── run_rl_experiments.py                   # Exp 2: Multi-seed RTX 4070 Residual PPO & ablations
│   ├── generate_figures.py                     # 300-DPI IEEE PNG + PDF publication figure suite
│   ├── reproduce_all.ps1                       # One-click full scientific reproduction script
│   ├── checkpoints/best_asymmetric_residual.pt # Best trained deployable policy (37,640 Actor params)
│   └── results/                                # UVLM, SysID, multi-seed RL & statistical test JSONs
└── paper/
    ├── odonata_m200_paper.tex                  # IEEE RA-L / ICRA LaTeX manuscript
    ├── odonata_m200_paper.md                   # Companion Markdown manuscript
    ├── bench_sysid_and_flight_test_protocol.md # Benchtop SysID & 4-stage first-flight safety protocol
    └── figures/                                # fig1..fig4 (300-DPI PNG + PDF)
```

---

## 2. Quick Start

### Launch 3D Digital Twin & 8-CH RC Console (One Click)
```powershell
.\start_console.ps1
```
Or manually:
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.api.server:app --host 127.0.0.1 --port 8090
```
Open **`http://127.0.0.1:8090`** in your browser.
*(For frontend TypeScript hot-reload development, run `cd frontend; npm run dev` and open `http://127.0.0.1:5173`, which proxies `/api` and `/ws` to `127.0.0.1:8090`.)*

### 8-Channel RC Mapping (`RC 遥控` Tab / Mode-2)
| Channel | Function | Range / Positions | Keyboard / Input |
| :--- | :--- | :--- | :--- |
| **CH1** | Roll / Aileron | `1000–2000 μs` (`-1..+1`) | `A / D` · Right Stick X · Gamepad |
| **CH2** | Pitch / Elevator | `1000–2000 μs` (`-1..+1`) | `W / S` · Right Stick Y · Gamepad |
| **CH3** | Throttle / Climb | `1000–2000 μs` (`0..1`) | `R / F` (`Shift / Ctrl`) · Left Stick Y |
| **CH4** | Yaw / Rudder | `1000–2000 μs` (`-1..+1`) | `Q / E` · Left Stick X |
| **CH5** | Flight Sub-Mode | `POS-HOLD` / `STABILIZE` / `GLIDE (0 Hz)` | 3-pos switch |
| **CH6** | Residual RL Gain $\alpha_{\text{RL}}$ | `0.0` (Classical) / `0.5` / `1.0` (Full RL) | 3-pos safety switch |
| **CH7** | Manual Phase Shift $\Delta\Phi$ | `0°–180°` (active in STABILIZE) | Rotary slider |
| **CH8** | Arm / Return / Kill | `KILL` / `ARMED` / `RTH` | 3-pos safety switch |

---

## 3. Reproducing Scientific Experiments & Tests

```powershell
# Run all 18 backend unit, physics, SBUS/CRSF, RL & WebSocket integration tests
.\.venv\Scripts\python.exe -m pytest backend/tests -v

# Rebuild TypeScript + Three.js production bundle
cd frontend; npm run build; cd ..

# Reproduce all experiments (UVLM + SysID + 3-seed CUDA Residual RL + IEEE Figures)
.\experiments\reproduce_all.ps1
```

## 4. Key Verified Experimental Results (RTX 4070 CUDA, 3 Seeds)
- **3D UVLM Calibration**: Optimal cruise phase shift $\Delta\Phi^* = 71.3^\circ$; counter-stroking ($\Delta\Phi = 180^\circ$) cuts cruise lift oscillation RMS by **68.7%** (`4.958 N -> 1.553 N`).
- **Benchtop SysID**: Servo FOPDT $R^2 = 0.99961$ (`RMSE = 0.247°`); 12-point tethered load-cell $R^2 = 0.9984$ (`Lift RMSE = 0.0219 N`).
- **Asymmetric Residual PPO (37,640 Actor params)** vs. **Classical Safety Backbone**:
  - `Hover+Gust`: Return `+66.5%` ($p = 6.0\times 10^{-5}$), Survival `61.1% -> 89.6%`, Stall `-70.1%`
  - `Envelope+dPhi`: Return `+37.6%` ($p = 0.0102$), Aero Power `-5.8%`, Survival `95.8%`
  - `AgileTraj`: Return `-29.1 -> +217.5` ($p = 0.0168$), Survival `70.1% -> 91.0%`, Stall `-57.3%`
  - `Stall+Fault` (70% FR servo loss): Return `+206.4%` ($p = 0.0027$), Survival doubled (`38.2% -> 79.2%`)
  - **Safety-Fade Sweep ($\alpha_{\text{RL}}: 0.0 \to 1.0$)**: Strictly monotonic return gains across all 4 tasks.
