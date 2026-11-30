"""FastAPI + WebSocket Real-Time 6-DoF Digital Twin, 8-CH RC & Wind-Tunnel Backend for ODONATA-M200.

Supports 5 integrated operational modes over /ws/sim:
  1. residual_rl : Multi-task autonomous benchmark with trained Asymmetric Residual PPO + alpha_RL blend
  2. classical   : Multi-task autonomous benchmark with classical geometric/PID safety backbone
  3. rc          : Standard 8-Channel RC teleoperation (POS-HOLD w/ Residual RL, STABILIZE, GLIDE,
                   RTH, KILL, SBUS/CRSF HIL frame ingestion & automatic Failsafe watchdog)
  4. waypoint    : Click-to-Fly 3D waypoint & multi-point patrol mission (Classical / Residual RL)
  5. manual      : Full 10-parameter tethered wind-tunnel rig with 6-axis balance readout

Also provides:
  - Multi-speed time scaling (0.1x / 0.25x / 0.5x / 1x / 2x) & freeze-frame single-step debugging
  - Live physics toggles (wing inertial recoil, ground effect, wind shear, thermal updraft, sensor noise)
  - 2S LiPo electrical/thermal powertrain & 4-wing root structural bending envelope telemetry
  - Static hosting of the compiled Vite + TypeScript + Three.js 3D console at "/"
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import torch

logger = logging.getLogger(__name__)

from backend.aero.config import OdonataConfig, DEG2RAD, RAD2DEG
from backend.aero.ubet_sim import euler_to_quat_yxz, quat_to_euler_yxz
from backend.control.classical_controller import FlightGoal
from backend.control.rc_protocol import (
    RCState,
    decode_crsf_rc_frame,
    decode_sbus_frame,
)
from backend.rl.env import OdonataResidualEnv, TASK_NAMES
from backend.rl.ppo import AsymmetricResidualActorCritic, load_policy_checkpoint

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "experiments" / "results"
CKPT_PATH = ROOT / "experiments" / "checkpoints" / "best_asymmetric_residual.pt"
FRONTEND_DIST = ROOT / "frontend" / "dist"

app = FastAPI(title="ODONATA-M200 Dragonfly Aero, RC & Residual RL Digital Twin", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _safe_float(val: Any, default: float, lo: float, hi: float) -> float:
    """Parse finite float and clamp to [lo, hi]; reject NaN/Inf cleanly."""
    try:
        v = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(v):
        return default
    return float(max(lo, min(hi, v)))


DEFAULT_WAYPOINTS: List[List[float]] = [
    [0.0, 2.2, 4.0],
    [3.5, 2.8, 4.5],
    [3.5, 2.2, -2.0],
    [-2.5, 2.0, 0.0],
]

MANUAL_BOUNDS: Dict[str, Tuple[float, float]] = {
    "freq": (0.0, 16.5),
    "dphi_deg": (0.0, 180.0),
    "airspeed": (0.0, 12.0),
    "theta_FL_deg": (-30.0, 30.0),
    "theta_FR_deg": (-30.0, 30.0),
    "theta_HL_deg": (-30.0, 30.0),
    "theta_HR_deg": (-30.0, 30.0),
    "abd_pitch_deg": (-25.0, 25.0),
    "abd_yaw_deg": (-25.0, 25.0),
    "body_pitch_deg": (-20.0, 45.0),
    "body_roll_deg": (-35.0, 35.0),
}

MANUAL_PRESETS: Dict[str, Dict[str, float]] = {
    "hover": {
        "freq": 12.6, "dphi_deg": 170.0, "airspeed": 0.0,
        "theta_FL_deg": 0.0, "theta_FR_deg": 0.0, "theta_HL_deg": 0.0, "theta_HR_deg": 0.0,
        "abd_pitch_deg": 0.0, "abd_yaw_deg": 0.0, "body_pitch_deg": 34.0, "body_roll_deg": 0.0,
    },
    "cruise": {
        "freq": 11.5, "dphi_deg": 90.0, "airspeed": 5.5,
        "theta_FL_deg": 4.0, "theta_FR_deg": 4.0, "theta_HL_deg": 4.0, "theta_HR_deg": 4.0,
        "abd_pitch_deg": 0.0, "abd_yaw_deg": 0.0, "body_pitch_deg": 6.0, "body_roll_deg": 0.0,
    },
    "stall": {
        "freq": 12.0, "dphi_deg": 90.0, "airspeed": 4.2,
        "theta_FL_deg": 18.0, "theta_FR_deg": 18.0, "theta_HL_deg": 18.0, "theta_HR_deg": 18.0,
        "abd_pitch_deg": 0.0, "abd_yaw_deg": 0.0, "body_pitch_deg": 22.0, "body_roll_deg": 0.0,
    },
    "glide": {
        "freq": 0.0, "dphi_deg": 90.0, "airspeed": 6.8,
        "theta_FL_deg": 2.0, "theta_FR_deg": 2.0, "theta_HL_deg": 2.0, "theta_HR_deg": 2.0,
        "abd_pitch_deg": 4.0, "abd_yaw_deg": 0.0, "body_pitch_deg": 4.0, "body_roll_deg": 0.0,
    },
}


def _load_calibrated_cfg() -> OdonataConfig:
    cfg = OdonataConfig()
    cal_path = RESULTS_DIR / "calibrated_aero.json"
    if cal_path.exists():
        try:
            cal = json.loads(cal_path.read_text(encoding="utf-8"))
            for k, v in cal.items():
                if hasattr(cfg.aero, k):
                    setattr(cfg.aero, k, float(v))
        except Exception:
            pass
    return cfg


class LiveDigitalTwinSession:
    """Manages a real-time 6-DoF ODONATA-M200 simulation & RC teleoperation session."""

    def __init__(self) -> None:
        self.cfg = _load_calibrated_cfg()
        self.device = torch.device("cpu")
        self.env = OdonataResidualEnv(
            self.cfg,
            num_envs=1,
            device=self.device,
            alpha_rl=1.0,
            sensor_noise=False,
        )
        self.env.set_curriculum(1.0)

        self.policy: Optional[AsymmetricResidualActorCritic] = None
        self.policy_loaded: bool = False
        self._try_load_policy()

        # Runtime playback & control mode
        self.running: bool = True
        self.time_scale: float = 1.0  # 0.1, 0.25, 0.5, 1.0, 2.0
        self.step_once_requested: bool = False
        self.control_mode: str = "residual_rl" if self.policy_loaded else "classical"
        self.free_flight: bool = True
        self.task_id: int = 0
        self.alpha_rl: float = 1.0

        # Standard 8-Channel RC state & dynamic pilot hold target
        self.rc = RCState()
        self.rc_hold_pos = [0.0, 2.0, 0.0]
        self.rc_hold_yaw = 0.0
        self.rc_home_pos = [0.0, 2.0, 0.0]
        self.rc_prev_armed = True

        # Click-to-Fly 3D Waypoint mission queue
        self.waypoints: List[List[float]] = [list(w) for w in DEFAULT_WAYPOINTS]
        self.waypoint_idx: int = 0
        self.waypoint_patrol: bool = False
        self.active_waypoint: List[float] = list(DEFAULT_WAYPOINTS[0])

        # Full 10-parameter manual tethered wind-tunnel rig overrides
        self.manual_cmd: Dict[str, float] = dict(MANUAL_PRESETS["cruise"])

        # Environment, disturbances & fault injection
        self.gust_remaining_s: float = 0.0
        self.gust_total_s: float = 1.5
        self.gust_vector: List[float] = [0.0, 0.0, 0.0]
        self.wind_user_override: bool = False
        self.wind_base_vec: List[float] = [0.0, 0.0, 0.0]
        self.turb_sigma: float = 0.40
        self.mass_scale_user: float = 1.0
        self.aero_scale_user: float = 1.0
        self.fault_wing: int = -1
        self.fault_health: float = 1.0
        self.fault_stuck_deg: float = 0.0

        self.obs_a, _ = self.env.reset(forced_task=self.task_id, eval_mode=True)
        self._capture_env_wind()
        self.last_cmd = torch.zeros((1, 8))
        self.last_base_cmd = torch.zeros((1, 8))
        self.last_res_action = torch.zeros((1, 8))
        self.last_goal_pos = [0.0, 2.0, 0.0]
        self.last_goal_speed = 0.0
        self.last_glide_flag = False
        self._ref_path_dirty = True
        self._rng = random.Random()
        self._ctrl_sub_idx: int = 0
        self._power_acc: float = 0.0
        self._stall_acc: float = 0.0
        self._auto_step_ctx: Optional[Tuple[FlightGoal, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None
        self._custom_goal: Optional[FlightGoal] = None
        self._custom_eff_alpha: float = 0.0
        self._last_eff_alpha: float = self.alpha_rl if self.policy_loaded else 0.0
        self._waypoint_hold_yaw: float = 0.0
        self._rc_prev_submode: str = self.rc.flight_submode
        self._rc_prev_arm: str = self.rc.arm_state
        self._rc_prev_failsafe: bool = False

    def _try_load_policy(self) -> None:
        if CKPT_PATH.exists():
            try:
                pol = load_policy_checkpoint(CKPT_PATH, device=self.device)
                if pol.actor_obs_dim != self.env.actor_obs_dim or pol.action_dim != self.env.action_dim:
                    logger.warning(
                        "Checkpoint %s obs/act dims (%d/%d) do not match env (%d/%d); falling back to classical.",
                        CKPT_PATH, pol.actor_obs_dim, pol.action_dim, self.env.actor_obs_dim, self.env.action_dim,
                    )
                    self.policy = None
                    self.policy_loaded = False
                    return
                self.policy = pol
                self.policy_loaded = True
            except Exception as exc:
                logger.warning("Failed to load policy checkpoint %s: %s", CKPT_PATH, exc)
                self.policy = None
                self.policy_loaded = False

    def _capture_env_wind(self) -> None:
        self.wind_base_vec = [round(float(x), 3) for x in self.env.sim.wind_base[0].tolist()]
        self.turb_sigma = round(float(self.env.sim.turb_sigma[0].item()), 3)

    def _restore_user_wind(self) -> None:
        self.env.sim.set_wind(
            wind_base=torch.tensor([self.wind_base_vec], dtype=torch.float32),
            turb_sigma=torch.tensor([self.turb_sigma], dtype=torch.float32),
        )

    def _latch_rc_hold(self) -> None:
        sim = self.env.sim
        self.rc_hold_pos = [float(x) for x in sim.pos[0].tolist()]
        if bool(sim.last_on_ground[0].item()) or self.rc_hold_pos[1] < 0.25:
            self.rc_hold_pos[1] = max(0.125, self.rc_hold_pos[1])
        else:
            self.rc_hold_pos[1] = max(0.8, self.rc_hold_pos[1])
        _, _, y_now = quat_to_euler_yxz(sim.quat)
        self.rc_hold_yaw = float(y_now[0].item())

    def _sync_obs_history_snapshot(self, goal: Optional[FlightGoal] = None, resample: bool = True) -> None:
        g = goal if goal is not None else self.env._compute_goal()
        if resample:
            self.env.sense()
        frame = self.env._build_sensor_frame(g)
        self.env.obs_history[:] = frame.unsqueeze(1).expand(-1, self.env.history_len, -1).clone()
        self.obs_a = self.env.obs_history.reshape(1, self.env.actor_obs_dim)

    def reset(self, task_id: Optional[int] = None, ground_start: bool = False) -> None:
        if task_id is not None:
            self.task_id = int(max(0, min(3, task_id)))
        if not self.policy_loaded:
            self._try_load_policy()
        self.obs_a, _ = self.env.reset(forced_task=self.task_id, eval_mode=True)
        if ground_start:
            self.env.sim.pos[0] = torch.tensor([0.0, 0.125, 0.0])
            self.env.sim.vel[0] = 0.0
            self.env.sim.quat[0] = euler_to_quat_yxz(torch.tensor([0.12]), torch.tensor([0.0]), torch.tensor([0.0]))[0]
            self.env.sim.f_act[0] = 0.0
            self.env.sim.last_lift_total[0] = 0.0
            self.env.sim.last_lift_fore[0] = 0.0
            self.env.sim.last_lift_hind[0] = 0.0
            self.env.sim.last_on_ground[0] = True
            self.env.sim.last_body_accel[0, 1] = self.cfg.gravity
            self._sync_obs_history_snapshot()
        self.rc_hold_pos = [float(x) for x in self.env.sim.pos[0].tolist()]
        if ground_start:
            self.rc_hold_pos[1] = 0.125
        _, _, yaw0 = quat_to_euler_yxz(self.env.sim.quat)
        self.rc_hold_yaw = float(yaw0[0].item())
        self._waypoint_hold_yaw = self.rc_hold_yaw
        self.rc.failsafe_forced = False
        self.rc.heartbeat()
        self._rc_prev_submode = self.rc.flight_submode
        self._rc_prev_arm = self.rc.arm_state
        self._rc_prev_failsafe = False
        self.gust_remaining_s = 0.0
        self._ctrl_sub_idx = 0
        self._power_acc = 0.0
        self._stall_acc = 0.0
        self._auto_step_ctx = None
        self._custom_goal = None
        self.last_res_action.zero_()
        if self.wind_user_override:
            self._restore_user_wind()
        else:
            self._capture_env_wind()
        self.env.sim.mass_scale[0] = self.mass_scale_user
        self.env.sim.aero_scale[0] = self.aero_scale_user
        if 0 <= self.fault_wing <= 3:
            self._apply_fault_state()
        self._ref_path_dirty = True

    def _apply_fault_state(self) -> None:
        if 0 <= self.fault_wing <= 3:
            self.env.sim.servo_health[0, self.fault_wing] = float(max(0.0, min(1.0, self.fault_health)))
            self.env.sim.servo_stuck_val[0, self.fault_wing] = float(self.fault_stuck_deg * DEG2RAD)

    def _build_reference_path(self) -> List[List[float]]:
        """Build 3D reference path points for rendering in Three.js."""
        pts: List[List[float]] = []
        if self.control_mode == "waypoint":
            if self.waypoint_patrol and len(self.waypoints) >= 2:
                pts = [list(w) for w in self.waypoints] + [list(self.waypoints[0])]
            else:
                p0 = [round(float(x), 3) for x in self.env.sim.pos[0].tolist()]
                pts = [p0, list(self.active_waypoint)]
        elif self.control_mode in ("residual_rl", "classical"):
            if self.task_id == 2:
                # Full 3D Figure-8 Lissajous reference loop
                for k in range(96):
                    ang = 2.0 * math.pi * k / 95.0
                    pts.append([
                        round(2.4 * math.sin(2.0 * ang), 3),
                        round(2.0 + 0.40 * math.sin(ang), 3),
                        round(3.6 * math.sin(ang), 3),
                    ])
            elif self.task_id == 1:
                # Envelope transition forward corridor (Z: 0 -> 38 m)
                for k in range(40):
                    z = k * 1.0
                    y = 2.5 if z < 20.0 else max(1.5, 2.5 - 0.06 * (z - 20.0))
                    pts.append([0.0, round(y, 3), round(z, 3)])
            elif self.task_id in (0, 3):
                # Hover tolerance ring around [0, 2.0, 0]
                for k in range(41):
                    ang = 2.0 * math.pi * k / 40.0
                    pts.append([round(0.6 * math.cos(ang), 3), 2.0, round(0.6 * math.sin(ang), 3)])
        return pts

    def handle_message(self, msg: Dict[str, Any]) -> None:
        mtype = msg.get("type", "")
        sim = self.env.sim

        if mtype == "set_params":
            if "running" in msg:
                self.running = bool(msg["running"])
            if "slow_mo" in msg:
                self.time_scale = 0.25 if bool(msg["slow_mo"]) else 1.0
            if "time_scale" in msg:
                self.time_scale = _safe_float(msg["time_scale"], self.time_scale, 0.05, 2.0)
            if "control_mode" in msg and msg["control_mode"] in ("manual", "classical", "residual_rl", "rc", "waypoint"):
                new_mode = str(msg["control_mode"])
                if new_mode != self.control_mode:
                    prev_mode = self.control_mode
                    self.control_mode = new_mode
                    self.free_flight = (new_mode != "manual")
                    self._ref_path_dirty = True
                    self._ctrl_sub_idx = 0
                    self._auto_step_ctx = None
                    self._custom_goal = None
                    if prev_mode == "manual" and new_mode != "manual":
                        self._restore_user_wind()
                        self._sync_obs_history_snapshot()
                    if new_mode == "rc":
                        self._latch_rc_hold()
                        self.rc.heartbeat()
                        self._rc_prev_submode = self.rc.flight_submode
                        self._rc_prev_arm = self.rc.arm_state
                        self._rc_prev_failsafe = self.rc.is_failsafe
                    if new_mode in ("residual_rl", "rc", "waypoint") and not self.policy_loaded:
                        self._try_load_policy()
            if "free_flight" in msg:
                self.free_flight = bool(msg["free_flight"])
            if "alpha_rl" in msg:
                self.alpha_rl = _safe_float(msg["alpha_rl"], self.alpha_rl, 0.0, 1.0)
                self.env.alpha_rl = self.alpha_rl
                if self.control_mode == "classical" and self.alpha_rl > 1e-6 and self.policy_loaded:
                    self.control_mode = "residual_rl"
            if "mass_scale" in msg:
                self.mass_scale_user = _safe_float(msg["mass_scale"], self.mass_scale_user, 0.70, 1.40)
                sim.mass_scale[0] = self.mass_scale_user
            if "aero_scale" in msg:
                self.aero_scale_user = _safe_float(msg["aero_scale"], self.aero_scale_user, 0.70, 1.40)
                sim.aero_scale[0] = self.aero_scale_user
            if "turb_sigma" in msg:
                self.turb_sigma = _safe_float(msg["turb_sigma"], self.turb_sigma, 0.0, 3.0)
                self.wind_user_override = True
                sim.set_wind(turb_sigma=torch.tensor([self.turb_sigma]))
            if "wind_base" in msg and isinstance(msg["wind_base"], list) and len(msg["wind_base"]) == 3:
                self.wind_base_vec = [
                    _safe_float(msg["wind_base"][i], self.wind_base_vec[i], -5.0, 5.0)
                    for i in range(3)
                ]
                self.wind_user_override = True
                sim.set_wind(wind_base=torch.tensor([self.wind_base_vec], dtype=torch.float32))
            if "physics" in msg and isinstance(msg["physics"], dict):
                ph = msg["physics"]
                if "inertial_recoil" in ph:
                    sim.enable_inertial_recoil = bool(ph["inertial_recoil"])
                if "ground_effect" in ph:
                    sim.enable_ground_effect = bool(ph["ground_effect"])
                if "boundary_shear" in ph:
                    sim.enable_boundary_shear = bool(ph["boundary_shear"])
                if "thermal" in ph:
                    sim.enable_thermal = bool(ph["thermal"])
                if "sensor_noise" in ph:
                    self.env.sensor_noise = bool(ph["sensor_noise"])
            if "manual" in msg and isinstance(msg["manual"], dict):
                for k, v in msg["manual"].items():
                    if k in self.manual_cmd:
                        lo, hi = MANUAL_BOUNDS[k]
                        self.manual_cmd[k] = _safe_float(v, self.manual_cmd[k], lo, hi)

        elif mtype == "reset_wind":
            self.wind_user_override = False
            # Restore calibrated task wind without resetting craft pose
            if self.task_id == 0:
                self.wind_base_vec = [0.8, 0.0, 0.0]
                self.turb_sigma = 0.85
            elif self.task_id == 1:
                self.wind_base_vec = [0.0, 0.0, 0.0]
                self.turb_sigma = 0.25
            elif self.task_id == 2:
                self.wind_base_vec = [0.0, 0.0, 0.0]
                self.turb_sigma = 0.35
            else:
                self.wind_base_vec = [0.0, 0.0, 0.0]
                self.turb_sigma = 0.45
            self._restore_user_wind()

        elif mtype == "set_manual_preset":
            preset_name = str(msg.get("preset", "cruise"))
            if preset_name in MANUAL_PRESETS:
                self.manual_cmd.update(MANUAL_PRESETS[preset_name])
                if self.control_mode != "manual":
                    self.control_mode = "manual"
                    self.free_flight = False
                    self._ref_path_dirty = True
                    self._ctrl_sub_idx = 0
                    self._auto_step_ctx = None
                    self._custom_goal = None

        elif mtype == "rc_input":
            if "sbus_hex" in msg:
                raw = bytes.fromhex(str(msg["sbus_hex"]))
                pwms, _, fs = decode_sbus_frame(raw)
                self.rc.update_from_pwm(pwms, source="sbus", failsafe_flag=fs)
            elif "crsf_hex" in msg:
                raw = bytes.fromhex(str(msg["crsf_hex"]))
                pwms = decode_crsf_rc_frame(raw)
                self.rc.update_from_pwm(pwms, source="crsf", failsafe_flag=False)
            elif "pwm" in msg and isinstance(msg["pwm"], list):
                self.rc.update_from_pwm([int(x) for x in msg["pwm"]], source=str(msg.get("source", "hil")))
            else:
                self.rc.update_from_normalized(
                    roll=float(msg.get("roll", 0.0)),
                    pitch=float(msg.get("pitch", 0.0)),
                    throttle=float(msg.get("throttle", 0.5)),
                    yaw=float(msg.get("yaw", 0.0)),
                    flight_mode=msg.get("flight_mode", self.rc.flight_submode),
                    alpha_switch=float(msg.get("alpha_switch", self.rc.alpha_rl_switch)),
                    dphi_deg=float(msg.get("dphi_deg", self.rc.dphi_knob_deg)),
                    arm_state=msg.get("arm_state", self.rc.arm_state),
                    source=str(msg.get("source", "virtual")),
                )

        elif mtype == "rc_heartbeat":
            self.rc.heartbeat()

        elif mtype == "trigger_failsafe":
            active = bool(msg.get("active", True))
            self.rc.failsafe_forced = active
            if not active:
                self.rc.heartbeat()

        elif mtype == "set_waypoint":
            pos = msg.get("pos")
            if isinstance(pos, list) and len(pos) == 3:
                wp = [float(max(-20.0, min(20.0, pos[0]))), float(max(0.5, min(9.0, pos[1]))), float(max(-20.0, min(20.0, pos[2])))]
                self.active_waypoint = wp
                if bool(msg.get("append", False)):
                    self.waypoints.append(wp)
                    self.waypoint_patrol = True
                else:
                    self.waypoint_patrol = False
                if self.control_mode == "manual":
                    self._restore_user_wind()
                    self._sync_obs_history_snapshot()
                if self.control_mode != "waypoint":
                    self.control_mode = "waypoint"
                    self.free_flight = True
                dx = wp[0] - float(sim.pos[0, 0])
                dz = wp[2] - float(sim.pos[0, 2])
                if math.hypot(dx, dz) > 0.6:
                    self._waypoint_hold_yaw = math.atan2(dx, dz)
                else:
                    _, _, y_now = quat_to_euler_yxz(sim.quat)
                    self._waypoint_hold_yaw = float(y_now[0].item())
                self._ctrl_sub_idx = 0
                self._auto_step_ctx = None
                self._custom_goal = None
                self._ref_path_dirty = True

        elif mtype == "set_patrol":
            self.waypoint_patrol = bool(msg.get("enabled", True))
            if self.waypoint_patrol and len(self.waypoints) > 0:
                if self.control_mode == "manual":
                    self._restore_user_wind()
                    self._sync_obs_history_snapshot()
                self.control_mode = "waypoint"
                self.free_flight = True
                self.waypoint_idx = 0
                self.active_waypoint = list(self.waypoints[0])
                self._ctrl_sub_idx = 0
                self._auto_step_ctx = None
                self._custom_goal = None
            self._ref_path_dirty = True

        elif mtype == "clear_waypoints":
            self.waypoints = []
            self.waypoint_idx = 0
            self.waypoint_patrol = False
            self._ref_path_dirty = True

        elif mtype == "reset_plant_scale":
            self.mass_scale_user = 1.0
            self.aero_scale_user = 1.0
            sim.mass_scale[0] = 1.0
            sim.aero_scale[0] = 1.0

        elif mtype == "reset_waypoints":
            self.waypoints = [list(w) for w in DEFAULT_WAYPOINTS]
            self.waypoint_idx = 0
            self.active_waypoint = list(self.waypoints[0])
            self._ref_path_dirty = True

        elif mtype == "delete_waypoint":
            idx = int(msg.get("index", -1))
            if 0 <= idx < len(self.waypoints):
                self.waypoints.pop(idx)
                if len(self.waypoints) == 0:
                    self.waypoint_idx = 0
                    self.waypoint_patrol = False
                else:
                    self.waypoint_idx = self.waypoint_idx % len(self.waypoints)
                    if self.waypoint_patrol:
                        self.active_waypoint = list(self.waypoints[self.waypoint_idx])
                self._ref_path_dirty = True

        elif mtype == "goto_waypoint":
            idx = int(msg.get("index", -1))
            if 0 <= idx < len(self.waypoints):
                self.waypoint_idx = idx
                self.active_waypoint = list(self.waypoints[idx])
                if self.control_mode == "manual":
                    self._restore_user_wind()
                    self._sync_obs_history_snapshot()
                self.control_mode = "waypoint"
                self.free_flight = True
                self._ctrl_sub_idx = 0
                self._auto_step_ctx = None
                self._custom_goal = None
                self._ref_path_dirty = True

        elif mtype == "step_once":
            self.running = False
            self.step_once_requested = True

        elif mtype == "reset":
            self.reset(
                task_id=msg.get("task_id", self.task_id),
                ground_start=bool(msg.get("ground_start", False)),
            )

        elif mtype == "reset_battery":
            sim.batt_soc[:] = 1.0
            sim.batt_mah_used[:] = 0.0
            sim.batt_voltage_v[:] = 8.35
            sim.batt_current_a[:] = 0.0
            sim.elec_power_w[:] = 1.4
            sim.motor_temp_c[:] = 26.0
            sim.endurance_min[:] = 12.0

        elif mtype == "trigger_gust":
            mag = float(msg.get("magnitude", 3.2))
            angle_deg = float(msg.get("angle_deg", 75.0))
            rad = angle_deg * DEG2RAD
            self.gust_vector = [mag * math.sin(rad), float(msg.get("vertical", 0.4)), mag * math.cos(rad)]
            self.gust_total_s = float(msg.get("duration_s", 1.5))
            self.gust_remaining_s = self.gust_total_s

        elif mtype == "trigger_stall":
            if self.control_mode == "manual":
                self.manual_cmd["airspeed"] = 4.2
                self.manual_cmd["freq"] = 12.0
                self.manual_cmd["body_pitch_deg"] = 22.0
                for k in ("theta_FL_deg", "theta_FR_deg", "theta_HL_deg", "theta_HR_deg"):
                    self.manual_cmd[k] = 18.0
            else:
                sim.quat[:] = euler_to_quat_yxz(torch.tensor([0.65]), torch.tensor([0.38]), torch.tensor([0.0]))
                sim.vel[0, 2] = 3.5

        elif mtype == "recover_stall":
            if self.control_mode == "manual":
                self.manual_cmd.update({
                    "freq": 10.5, "dphi_deg": 90.0, "airspeed": 5.5,
                    "theta_FL_deg": 4.0, "theta_FR_deg": 4.0, "theta_HL_deg": 4.0, "theta_HR_deg": 4.0,
                    "abd_pitch_deg": 0.0, "abd_yaw_deg": 0.0, "body_pitch_deg": 5.0, "body_roll_deg": 0.0,
                })
            else:
                self.reset(task_id=self.task_id)

        elif mtype == "set_fault":
            self.fault_wing = int(msg.get("wing_idx", -1))
            self.fault_health = _safe_float(msg.get("health", 0.30), 0.30, 0.0, 1.0)
            self.fault_stuck_deg = _safe_float(msg.get("stuck_deg", 8.0), 8.0, -25.0, 25.0)
            self.env.sim.servo_health[:] = 1.0
            self.env.sim.servo_stuck_val[:] = 0.0
            self._apply_fault_state()

    def _build_rc_or_waypoint_goal(self, dt_step: float) -> Tuple[FlightGoal, float, bool]:
        """Compute FlightGoal, effective alpha_RL, and whether direct STABILIZE/KILL overrides goal."""
        sim = self.env.sim
        dev = self.device
        pos_now = sim.pos[0]
        _, _, yaw_now_t = quat_to_euler_yxz(sim.quat)
        yaw_now = float(yaw_now_t[0].item())

        if self.control_mode == "waypoint":
            if self.waypoint_patrol and len(self.waypoints) >= 2:
                wp = self.waypoints[self.waypoint_idx % len(self.waypoints)]
                dist = math.sqrt(
                    (wp[0] - float(pos_now[0])) ** 2
                    + (wp[1] - float(pos_now[1])) ** 2
                    + (wp[2] - float(pos_now[2])) ** 2
                )
                if dist < 0.75:
                    self.waypoint_idx = (self.waypoint_idx + 1) % len(self.waypoints)
                self.active_waypoint = list(self.waypoints[self.waypoint_idx % len(self.waypoints)])

            wp = self.active_waypoint
            dx = wp[0] - float(pos_now[0])
            dz = wp[2] - float(pos_now[2])
            horiz = math.hypot(dx, dz)
            if horiz > 0.6:
                self._waypoint_hold_yaw = math.atan2(dx, dz)
            des_yaw = self._waypoint_hold_yaw
            des_spd = min(4.8, horiz * 0.9)
            vx = (dx / max(horiz, 1e-4)) * des_spd if horiz > 0.35 else 0.0
            vz = (dz / max(horiz, 1e-4)) * des_spd if horiz > 0.35 else 0.0

            next_wp = (
                self.waypoints[(self.waypoint_idx + 1) % len(self.waypoints)]
                if (self.waypoint_patrol and len(self.waypoints) >= 2 and horiz < 1.5)
                else wp
            )
            goal = FlightGoal(
                target_pos=torch.tensor([wp], dtype=torch.float32, device=dev),
                target_vel=torch.tensor([[vx, 0.0, vz]], dtype=torch.float32, device=dev),
                target_yaw=torch.tensor([des_yaw], dtype=torch.float32, device=dev),
                target_speed=torch.tensor([des_spd], dtype=torch.float32, device=dev),
                glide_flag=torch.tensor([0.0], dtype=torch.float32, device=dev),
                use_pos_ctrl=torch.tensor([1.0], dtype=torch.float32, device=dev),
                lookahead_pos=torch.tensor([next_wp], dtype=torch.float32, device=dev),
            )
            eff_alpha = self.alpha_rl if self.policy is not None else 0.0
            return goal, eff_alpha, False

        # --- RC Teleoperation Mode ---
        failsafe = self.rc.is_failsafe
        arm_state = self.rc.arm_state
        submode = self.rc.flight_submode

        # Safety invariant #1: KILL (disarmed) always overrides failsafe and keeps motors off!
        if arm_state == "kill":
            self._rc_prev_submode = submode
            self._rc_prev_arm = arm_state
            self._rc_prev_failsafe = failsafe
            goal = FlightGoal(
                target_pos=sim.pos.clone(),
                target_vel=torch.zeros((1, 3), device=dev),
                target_yaw=yaw_now_t.clone(),
                target_speed=torch.zeros((1,), device=dev),
                glide_flag=torch.ones((1,), device=dev),
                use_pos_ctrl=torch.ones((1,), device=dev),
            )
            return goal, 0.0, True

        if failsafe:
            # Failsafe: latch horizontal pose on entry, force classical backbone (alpha=0) & gentle descent
            if not self._rc_prev_failsafe:
                self._latch_rc_hold()
            self._rc_prev_submode = submode
            self._rc_prev_arm = arm_state
            self._rc_prev_failsafe = True
            self.rc_hold_pos[1] = max(0.15, float(pos_now[1]) - 0.30 * dt_step)
            goal = FlightGoal(
                target_pos=torch.tensor([self.rc_hold_pos], dtype=torch.float32, device=dev),
                target_vel=torch.tensor([[0.0, -0.25, 0.0]], dtype=torch.float32, device=dev),
                target_yaw=torch.tensor([self.rc_hold_yaw], dtype=torch.float32, device=dev),
                target_speed=torch.tensor([0.0], dtype=torch.float32, device=dev),
                glide_flag=torch.tensor([0.0], dtype=torch.float32, device=dev),
                use_pos_ctrl=torch.tensor([1.0], dtype=torch.float32, device=dev),
            )
            return goal, 0.0, False

        if arm_state == "rth":
            self._rc_prev_submode = submode
            self._rc_prev_arm = arm_state
            self._rc_prev_failsafe = False
            dx = self.rc_home_pos[0] - float(pos_now[0])
            dz = self.rc_home_pos[2] - float(pos_now[2])
            horiz = math.hypot(dx, dz)
            des_yaw = math.atan2(dx, dz) if horiz > 0.6 else 0.0
            des_spd = min(4.2, horiz * 0.85)
            vx = (dx / max(horiz, 1e-4)) * des_spd if horiz > 0.35 else 0.0
            vz = (dz / max(horiz, 1e-4)) * des_spd if horiz > 0.35 else 0.0
            goal = FlightGoal(
                target_pos=torch.tensor([self.rc_home_pos], dtype=torch.float32, device=dev),
                target_vel=torch.tensor([[vx, 0.0, vz]], dtype=torch.float32, device=dev),
                target_yaw=torch.tensor([des_yaw], dtype=torch.float32, device=dev),
                target_speed=torch.tensor([des_spd], dtype=torch.float32, device=dev),
                glide_flag=torch.tensor([0.0], dtype=torch.float32, device=dev),
                use_pos_ctrl=torch.tensor([1.0], dtype=torch.float32, device=dev),
            )
            eff_alpha = self.rc.alpha_rl_switch if self.policy is not None else 0.0
            return goal, eff_alpha, False

        if submode in ("stabilize", "glide"):
            self._rc_prev_submode = submode
            self._rc_prev_arm = arm_state
            self._rc_prev_failsafe = False
            goal = FlightGoal(
                target_pos=sim.pos.clone(),
                target_vel=torch.zeros((1, 3), device=dev),
                target_yaw=yaw_now_t.clone(),
                target_speed=torch.tensor([float(torch.linalg.norm(sim.vel[0]).item())], device=dev),
                glide_flag=torch.tensor([1.0 if submode == "glide" else 0.0], device=dev),
                use_pos_ctrl=torch.tensor([0.0], device=dev),
            )
            return goal, 0.0, True

        # --- RC POS-HOLD with live Residual RL Assist (CH6 alpha_RL switch) ---
        # Latch current pose when transitioning from STABILIZE/GLIDE/KILL/FAILSAFE into POS-HOLD
        if (
            self._rc_prev_submode != "pos_hold"
            or self._rc_prev_arm == "kill"
            or self._rc_prev_failsafe
        ):
            self._latch_rc_hold()
        self._rc_prev_submode = submode
        self._rc_prev_arm = arm_state
        self._rc_prev_failsafe = False

        v_fwd_cmd = self.rc.pitch * 6.5            # +pitch stick pushes forward up to 6.5 m/s
        v_left_cmd = -self.rc.roll * 4.0           # +roll stick banks right (-X), -roll goes left (+X)
        v_up_cmd = self.rc.throttle_bipolar * 2.8  # centered 1500 = 0 climb
        yaw_rate_cmd = self.rc.yaw * 1.9           # +yaw stick turns left

        self.rc_hold_yaw = math.atan2(
            math.sin(self.rc_hold_yaw + yaw_rate_cmd * dt_step),
            math.cos(self.rc_hold_yaw + yaw_rate_cmd * dt_step),
        )
        cy, sy = math.cos(self.rc_hold_yaw), math.sin(self.rc_hold_yaw)
        vx_w = v_fwd_cmd * sy + v_left_cmd * cy
        vz_w = v_fwd_cmd * cy - v_left_cmd * sy

        stick_active = (abs(v_fwd_cmd) > 0.08) or (abs(v_left_cmd) > 0.08) or (abs(v_up_cmd) > 0.06)
        if stick_active:
            # Advance carrot target ahead of vehicle smoothly
            self.rc_hold_pos[0] = float(pos_now[0]) + vx_w * 0.45
            self.rc_hold_pos[1] = max(0.35, min(9.5, float(pos_now[1]) + v_up_cmd * 0.45))
            self.rc_hold_pos[2] = float(pos_now[2]) + vz_w * 0.45

        des_spd = math.hypot(vx_w, vz_w)
        goal = FlightGoal(
            target_pos=torch.tensor([self.rc_hold_pos], dtype=torch.float32, device=dev),
            target_vel=torch.tensor([[vx_w, v_up_cmd, vz_w]], dtype=torch.float32, device=dev),
            target_yaw=torch.tensor([self.rc_hold_yaw], dtype=torch.float32, device=dev),
            target_speed=torch.tensor([des_spd], dtype=torch.float32, device=dev),
            glide_flag=torch.tensor([0.0], dtype=torch.float32, device=dev),
            use_pos_ctrl=torch.tensor([1.0], dtype=torch.float32, device=dev),
        )
        eff_alpha = self.rc.alpha_rl_switch if self.policy is not None else 0.0
        return goal, eff_alpha, False

    def _begin_custom_goal_control(self, goal: FlightGoal, eff_alpha: float) -> None:
        """Compute 50 Hz dynamically gated base + Residual RL command for a custom RC/Waypoint FlightGoal."""
        env = self.env
        sim = env.sim
        env.alpha_rl = eff_alpha
        # One onboard sample per control step: the network frame and the classical base read the same one
        env.sense()
        # Refresh latest frame's goal error cleanly before Actor forward pass
        env.obs_history[:, -1, :] = env._build_sensor_frame(goal)
        obs_a = env.obs_history.reshape(1, env.actor_obs_dim)

        sensed = env.sensed
        u_base = env.base_ctrl.compute_action(
            sensed.pos, sensed.vel, sensed.quat, sensed.omega, goal,
            integ_scale=1.0 - env.alpha_rl_env, flap_freq=sensed.f_act,
        )
        env.last_base_trim = env.base_ctrl.last_trim
        if eff_alpha > 1e-6 and self.policy is not None:
            raw_act = torch.clamp(self.policy.act_deterministic(obs_a), -1.0, 1.0)
        else:
            raw_act = torch.zeros((1, env.action_dim), device=self.device)

        u_total, res_8, g_base = env.combine_base_and_residual(u_base, raw_act)

        env.last_base_cmd = u_base
        env.prev_res_action = res_8
        env.prev_base_gate = g_base
        self.last_cmd = u_total
        self.last_base_cmd = u_base
        self.last_res_action = res_8
        self.last_goal_pos = [round(float(x), 4) for x in goal.target_pos[0].tolist()]
        self.last_goal_speed = round(float(goal.target_speed[0].item()), 2)
        self.last_glide_flag = bool(goal.glide_flag[0].item() > 0.5)

    def _effective_alpha_now(self) -> float:
        if self.control_mode in ("manual", "classical"):
            return 0.0
        if self.control_mode == "rc":
            if self.rc.is_failsafe or self.rc.arm_state == "kill":
                return 0.0
            if self.rc.arm_state != "rth" and self.rc.flight_submode in ("stabilize", "glide"):
                return 0.0
            return self.rc.alpha_rl_switch if self.policy is not None else 0.0
        return self.alpha_rl if self.policy is not None else 0.0

    @torch.no_grad()
    def step_and_pack(self) -> Dict[str, Any]:
        sim = self.env.sim
        do_step = self.running or self.step_once_requested
        if self.step_once_requested:
            self.step_once_requested = False

        n_sub = max(1, int(round(self.env.substeps * self.time_scale)))
        dt_eff = n_sub * sim.dt

        # Interactive gust envelope (preserved even in autonomous Task 0!)
        gust_add: Optional[torch.Tensor] = None
        if self.gust_remaining_s > 0.0 and do_step:
            self.gust_remaining_s = max(0.0, self.gust_remaining_s - dt_eff)
            env_fac = math.sin(math.pi * min(1.0, self.gust_remaining_s / max(self.gust_total_s, 0.2)))
            gust_add = torch.tensor([[g * env_fac for g in self.gust_vector]], dtype=torch.float32, device=self.device)
        elif self.gust_remaining_s <= 0.0 and self.control_mode in ("manual", "rc", "waypoint"):
            sim.wind_gust[0] = 0.0

        if 0 <= self.fault_wing <= 3:
            self._apply_fault_state()

        eff_alpha_report = self._effective_alpha_now()

        if do_step:
            if self.control_mode == "manual":
                if gust_add is not None:
                    sim.wind_gust[:] = gust_add
                mc = self.manual_cmd
                cmd = torch.tensor(
                    [[
                        mc["freq"], mc["dphi_deg"],
                        mc["theta_FL_deg"] * DEG2RAD, mc["theta_FR_deg"] * DEG2RAD,
                        mc["theta_HL_deg"] * DEG2RAD, mc["theta_HR_deg"] * DEG2RAD,
                        mc["abd_pitch_deg"] * DEG2RAD, mc["abd_yaw_deg"] * DEG2RAD,
                    ]],
                    dtype=torch.float32,
                )
                if not self.free_flight:
                    sim.quat[:] = euler_to_quat_yxz(
                        torch.tensor([mc["body_pitch_deg"] * DEG2RAD]),
                        torch.tensor([mc["body_roll_deg"] * DEG2RAD]),
                        torch.tensor([0.0]),
                    )
                    sim.vel[:] = 0.0
                    sim.omega[:] = 0.0
                    sim.pos[0] = torch.tensor([0.0, 1.8, 0.0])
                    sim.wind_base[0] = torch.tensor([0.0, 0.0, -mc["airspeed"]])
                for _ in range(n_sub):
                    sim.step(cmd, free_flight=self.free_flight)
                self.last_cmd = cmd
                self.last_base_cmd = cmd
                self.last_res_action = torch.zeros((1, 8))
                self.last_goal_pos = [0.0, 1.8, 0.0]
                self.last_goal_speed = mc["airspeed"]
                self.last_glide_flag = mc["freq"] < 0.1
                eff_alpha_report = 0.0

            elif self.control_mode in ("rc", "waypoint"):
                if gust_add is not None:
                    sim.wind_gust[:] = gust_add
                # Integrate only the first control slice so multi-step time_scale (e.g. 2.0x) never double-counts dt
                dt_first = min(dt_eff, max(1, self.env.substeps - self._ctrl_sub_idx) * sim.dt)
                goal_preview, eff_alpha_preview, use_direct_stab = self._build_rc_or_waypoint_goal(dt_first)
                if use_direct_stab:
                    self._ctrl_sub_idx = 0
                    self._custom_goal = None
                    eff_alpha_report = 0.0
                    # Same filtered (optionally noisy) gyro and velocity as the network front-end
                    self.env.sense()
                    sensed = self.env.sensed
                    cmd = self.env.base_ctrl.compute_stabilize_rc_action(
                        sensed.quat, sensed.omega,
                        throttle_unit=self.rc.throttle_unit,
                        pitch_stick=self.rc.pitch,
                        roll_stick=self.rc.roll,
                        yaw_stick=self.rc.yaw,
                        dphi_deg=self.rc.dphi_knob_deg,
                        glide=(self.rc.flight_submode == "glide"),
                        disarmed=(self.rc.arm_state == "kill"),
                        vel=sensed.vel,
                    )
                    for _ in range(n_sub):
                        sim.step(cmd, free_flight=True)
                    self.last_cmd = cmd
                    self.last_base_cmd = cmd
                    self.last_res_action = torch.zeros((1, 8))
                    self.last_goal_pos = [round(float(x), 4) for x in sim.pos[0].tolist()]
                    self.last_goal_speed = round(float(torch.linalg.norm(sim.vel[0]).item()), 2)
                    self.last_glide_flag = (self.rc.flight_submode == "glide") or (self.rc.arm_state == "kill")
                    self._sync_obs_history_snapshot(goal_preview)
                else:
                    # Run exact 50 Hz (10-substep) RL control cadence regardless of slow-mo time_scale
                    for s_i in range(n_sub):
                        if self._ctrl_sub_idx == 0:
                            if s_i == 0:
                                g_now, a_now = goal_preview, eff_alpha_preview
                            else:
                                dt_rem = min(self.env.control_dt, (n_sub - s_i) * sim.dt)
                                g_now, a_now, _ = self._build_rc_or_waypoint_goal(dt_rem)
                            self._custom_goal = g_now
                            self._custom_eff_alpha = a_now
                            self._begin_custom_goal_control(g_now, a_now)
                        sim.step(self.last_cmd, free_flight=True)
                        self._ctrl_sub_idx += 1
                        if self._ctrl_sub_idx >= self.env.substeps:
                            self._ctrl_sub_idx = 0
                            self.env.ep_time += self.env.control_dt
                            g_ref = self._custom_goal if self._custom_goal is not None else goal_preview
                            self.env.sense()
                            new_frame = self.env._build_sensor_frame(g_ref)
                            self.env.obs_history = torch.cat([self.env.obs_history[:, 1:, :], new_frame.unsqueeze(1)], dim=1)
                            self.obs_a = self.env.obs_history.reshape(1, self.env.actor_obs_dim)
                    eff_alpha_report = self._custom_eff_alpha

            else:
                # Autonomous benchmark modes: classical or residual_rl (exact 50 Hz RL cadence across all time_scale)
                eff_alpha = self.alpha_rl if (self.control_mode == "residual_rl" and self.policy is not None) else 0.0
                eff_alpha_report = eff_alpha
                self.env.alpha_rl = eff_alpha

                for _ in range(n_sub):
                    if self._ctrl_sub_idx == 0:
                        res_act = (
                            self.policy.act_deterministic(self.obs_a)
                            if (eff_alpha > 1e-6 and self.policy is not None)
                            else torch.zeros((1, self.env.action_dim))
                        )
                        self._auto_step_ctx = self.env.begin_control_step(res_act)
                        self._sched_gust = sim.wind_gust.clone()
                        self._power_acc = 0.0
                        self._stall_acc = 0.0
                        self.last_cmd = self._auto_step_ctx[1]
                        self.last_base_cmd = self._auto_step_ctx[2]
                        self.last_res_action = self._auto_step_ctx[3]
                        goal = self._auto_step_ctx[0]
                        self.last_goal_pos = [round(float(x), 4) for x in goal.target_pos[0].tolist()]
                        self.last_goal_speed = round(float(goal.target_speed[0].item()), 2)
                        self.last_glide_flag = bool(goal.glide_flag[0].item() > 0.5)

                    if gust_add is not None:
                        sim.wind_gust = self._sched_gust + gust_add
                    elif hasattr(self, "_sched_gust"):
                        sim.wind_gust = self._sched_gust

                    sim.step(self.last_cmd, free_flight=True)
                    self._power_acc += float(sim.last_power[0].item())
                    self._stall_acc += float(sim.last_stall_ratio[0].item())
                    self._ctrl_sub_idx += 1

                    if self._ctrl_sub_idx >= self.env.substeps:
                        self._ctrl_sub_idx = 0
                        goal_c, u_tot_c, u_base_c, res_clip_c, g_base_c = self._auto_step_ctx
                        mean_p = torch.tensor([self._power_acc / self.env.substeps], dtype=torch.float32, device=self.device)
                        mean_s = torch.tensor([self._stall_acc / self.env.substeps], dtype=torch.float32, device=self.device)
                        self.obs_a, _, _, done, _ = self.env.finish_control_step(
                            goal_c, u_tot_c, u_base_c, res_clip_c, mean_p, mean_s,
                            base_gate=g_base_c, auto_reset=True, forced_task_on_reset=self.task_id,
                        )
                        self._auto_step_ctx = None
                        if bool(done[0].item()):
                            sim.mass_scale[0] = self.mass_scale_user
                            sim.aero_scale[0] = self.aero_scale_user
                            if self.wind_user_override:
                                self._restore_user_wind()
                            else:
                                self._capture_env_wind()
                            if 0 <= self.fault_wing <= 3:
                                self._apply_fault_state()

        self._last_eff_alpha = eff_alpha_report

        pitch_up, roll_right, yaw_left = quat_to_euler_yxz(sim.quat)
        if do_step:
            wind_tot = sim.last_wind_world[0]
        else:
            wind_base_eff = sim.wind_base[0]
            if sim.enable_boundary_shear:
                h_ref = max(0.25, min(12.0, float(sim.pos[0, 1].item())))
                wind_base_eff = wind_base_eff * ((h_ref / 2.0) ** 0.15)
            wind_tot = wind_base_eff + sim.wind_turb[0] + sim.wind_gust[0]
            if sim.enable_thermal:
                wind_tot = wind_tot.clone()
                wind_tot[1] = wind_tot[1] + sim.last_thermal_updraft[0]
        v_rel_air = float(torch.linalg.norm(sim.vel[0] - wind_tot).item())
        dphi_rad = float(torch.remainder(sim.psi_h[0] - sim.psi_f[0], 2.0 * math.pi).item())
        dphi_deg = (2.0 * math.pi - dphi_rad) * RAD2DEG if dphi_rad > math.pi else dphi_rad * RAD2DEG

        sf_list = sim.last_strip_forces[0].tolist()
        aoa_list = sim.last_strip_aoa_deg[0].tolist()
        st_list = sim.last_strip_stalled[0].tolist()
        strips_out: List[Dict[str, Any]] = [
            {
                "w": w_i,
                "j": j,
                "fx": round(float(sf_list[w_i][j][0]), 4),
                "fy": round(float(sf_list[w_i][j][1]), 4),
                "fz": round(float(sf_list[w_i][j][2]), 4),
                "aoa": round(float(aoa_list[w_i][j]), 1),
                "st": bool(st_list[w_i][j]),
            }
            for w_i in range(4)
            for j in range(sim.n_strips)
        ]

        # Onboard IMU comparison: raw truth vs 500 Hz anti-aliased Butterworth (12 Hz) vs noisy readout
        noise_g = 0.08 if self.env.sensor_noise else 0.0
        noise_a = 0.30 if self.env.sensor_noise else 0.0
        omega_list = sim.omega[0].tolist()
        accel_list = sim.last_body_accel[0].tolist()
        omega_filt_list = sim.imu_omega_filt[0].tolist()
        accel_filt_list = sim.imu_accel_filt[0].tolist()
        gyro_true = [round(float(x), 3) for x in omega_list]
        gyro_filt = [round(float(x), 3) for x in omega_filt_list]
        gyro_meas = [round(float(x) + (self._rng.gauss(0.0, noise_g) if noise_g > 0.0 else 0.0), 3) for x in omega_filt_list]
        accel_true = [round(float(x), 2) for x in accel_list]
        accel_filt = [round(float(x), 2) for x in accel_filt_list]
        accel_meas = [round(float(x) + (self._rng.gauss(0.0, noise_a) if noise_a > 0.0 else 0.0), 2) for x in accel_filt_list]

        # Live GRU-H20 RMA online estimator vs privileged ground truth
        true_priv = self.env.get_privileged_targets()[0].tolist()
        rma_payload: Dict[str, Any] = {
            "available": bool(self.policy_loaded and self.policy is not None),
            "encoder": self.policy.encoder_type if self.policy is not None else "none",
            "history_len": self.env.history_len,
            "wind_true_mps": [round(float(true_priv[i] * 4.0), 2) for i in range(3)],
            "wind_est_mps": [0.0, 0.0, 0.0],
            "tw_true": round(float(1.0 + true_priv[3] / 3.0), 3),
            "tw_est": 1.0,
            "health_true": [round(float(true_priv[4 + i]), 2) for i in range(4)],
            "health_est": [1.0, 1.0, 1.0, 1.0],
        }
        if self.policy_loaded and self.policy is not None:
            est_priv = self.policy.estimate_privileged(self.obs_a)[0].tolist()
            rma_payload["wind_est_mps"] = [round(float(est_priv[i] * 4.0), 2) for i in range(3)]
            rma_payload["tw_est"] = round(float(1.0 + est_priv[3] / 3.0), 3)
            rma_payload["health_est"] = [round(float(max(0.0, min(1.0, est_priv[4 + i]))), 2) for i in range(4)]

        glide_latch_tensor = self.env.base_ctrl._glide_latched
        glide_latched = bool(glide_latch_tensor is not None and glide_latch_tensor.numel() > 0 and glide_latch_tensor[0].item())
        base_gate_now = (
            round(float(self.env.prev_base_gate[0].item()), 3)
            if (eff_alpha_report > 1e-6 and self.control_mode != "manual")
            else 1.0
        )

        pos_err_val = math.sqrt(
            (self.last_goal_pos[0] - float(sim.pos[0, 0])) ** 2
            + (self.last_goal_pos[1] - float(sim.pos[0, 1])) ** 2
            + (self.last_goal_pos[2] - float(sim.pos[0, 2])) ** 2
        )

        payload: Dict[str, Any] = {
            "t": round(float(sim.sim_time[0].item()), 3),
            "ep_t": round(float(self.env.ep_time[0].item()), 3),
            "running": self.running,
            "time_scale": self.time_scale,
            "control_mode": self.control_mode,
            "policy_loaded": self.policy_loaded,
            "free_flight": self.free_flight,
            "task_id": self.task_id,
            "task_name": (
                f"RC · {self.rc.flight_submode.upper()}" if self.control_mode == "rc"
                else ("WAYPOINT" if self.control_mode == "waypoint" else TASK_NAMES.get(self.task_id, "Hover+Gust"))
            ),
            "alpha_rl": round(eff_alpha_report, 2),
            "pos": [round(float(x), 4) for x in sim.pos[0].tolist()],
            "vel": [round(float(x), 4) for x in sim.vel[0].tolist()],
            "quat": [round(float(x), 5) for x in sim.quat[0].tolist()],
            "euler_deg": [
                round(float(pitch_up[0].item() * RAD2DEG), 2),
                round(float(roll_right[0].item() * RAD2DEG), 2),
                round(float(yaw_left[0].item() * RAD2DEG), 2),
            ],
            "target_pos": self.last_goal_pos,
            "target_speed": self.last_goal_speed,
            "glide_flag": self.last_glide_flag,
            "psi_f": round(float(sim.psi_f[0].item()), 4),
            "psi_h": round(float(sim.psi_h[0].item()), 4),
            "dphi_actual_deg": round(dphi_deg, 1),
            "f_act_hz": round(float(sim.f_act[0].item()), 2),
            "theta_act_deg": [round(float(x * RAD2DEG), 2) for x in sim.theta_act[0].tolist()],
            "abd_act_deg": [round(float(x * RAD2DEG), 2) for x in sim.abd_act[0].tolist()],
            "servo_health": [round(float(x), 2) for x in sim.servo_health[0].tolist()],
            "cmd_total": [round(float(x), 3) for x in self.last_cmd[0].tolist()],
            "cmd_base": [round(float(x), 3) for x in self.last_base_cmd[0].tolist()],
            "res_action": [round(float(x), 3) for x in self.last_res_action[0].tolist()],
            "wind_world": [round(float(x), 3) for x in wind_tot.tolist()],
            "session": {
                "alpha_rl_setting": round(self.alpha_rl, 2),
                "base_gate": base_gate_now,
                "glide_latched": glide_latched,
                "wind_base": [round(float(x), 2) for x in self.wind_base_vec],
                "turb_sigma": round(float(self.turb_sigma), 2),
                "wind_user_override": self.wind_user_override,
                "mass_scale": round(float(sim.mass_scale[0].item()), 2),
                "aero_scale": round(float(sim.aero_scale[0].item()), 2),
                "fault_wing": self.fault_wing,
                "fault_health": round(float(self.fault_health), 2),
                "fault_stuck_deg": round(float(self.fault_stuck_deg), 1),
                "waypoint_patrol": self.waypoint_patrol,
                "waypoint_idx": self.waypoint_idx,
                "active_waypoint": [round(float(x), 2) for x in self.active_waypoint],
                "waypoints": [[round(float(c), 2) for c in w] for w in self.waypoints],
                "manual": {k: round(float(v), 2) for k, v in self.manual_cmd.items()},
            },
            "rma": rma_payload,
            "telemetry": {
                "lift_total_N": round(float(sim.last_lift_total[0].item()), 3),
                "lift_fore_N": round(float(sim.last_lift_fore[0].item()), 3),
                "lift_hind_N": round(float(sim.last_lift_hind[0].item()), 3),
                "thrust_N": round(float(sim.last_thrust[0].item()), 3),
                "power_W": round(float(sim.last_power[0].item()), 2),
                "airspeed_mps": round(v_rel_air, 2),
                "max_aoa_deg": round(float(sim.last_max_aoa_deg[0].item()), 1),
                "stall_ratio": round(float(sim.last_stall_ratio[0].item()), 3),
                "wake_dw_mps": round(float(sim.last_wake_dw[0].item()), 3),
                "pos_err_m": round(pos_err_val, 3),
                "weight_N": round(self.cfg.weight, 3),
            },
            "physics": {
                "inertial_recoil_on": sim.enable_inertial_recoil,
                "ground_effect_on": sim.enable_ground_effect,
                "boundary_shear_on": sim.enable_boundary_shear,
                "thermal_on": sim.enable_thermal,
                "thermal_center": list(sim.thermal_center),
                "thermal_radius": sim.thermal_radius,
                "thermal_updraft_mps": round(float(sim.last_thermal_updraft[0].item()), 2),
                "recoil_y_N": round(float(sim.last_recoil_y[0].item()), 3),
                "ground_effect_pct": round(float(sim.last_ground_effect_pct[0].item()), 1),
                "on_ground": bool(sim.last_on_ground[0].item()),
                "balance_force_N": [round(float(x), 3) for x in sim.last_force_body[0].tolist()],
                "balance_torque_Nm": [round(float(x), 4) for x in sim.last_torque_body[0].tolist()],
            },
            "structural": {
                "root_bending_Nm": [round(float(x), 4) for x in sim.last_root_bending_nm[0].tolist()],
                "root_twist_Nm": [round(float(x), 4) for x in sim.last_root_twist_nm[0].tolist()],
                "wing_bend_deg": [round(float(x), 2) for x in sim.last_wing_bend_deg[0].tolist()],
                "root_load_pct": round(float(sim.last_root_load_pct[0].item()), 1),
            },
            "powertrain": {
                "soc_pct": round(float(sim.batt_soc[0].item() * 100.0), 1),
                "mah_used": round(float(sim.batt_mah_used[0].item()), 2),
                "cap_mah": sim.batt_cap_mah,
                "voltage_V": round(float(sim.batt_voltage_v[0].item()), 2),
                "current_A": round(float(sim.batt_current_a[0].item()), 2),
                "elec_power_W": round(float(sim.elec_power_w[0].item()), 2),
                "motor_temp_C": round(float(sim.motor_temp_c[0].item()), 1),
                "endurance_min": round(float(sim.endurance_min[0].item()), 1),
                "low_voltage": bool(float(sim.batt_voltage_v[0].item()) < 7.0),
            },
            "rc": self.rc.to_telemetry_dict(),
            "sensors": {
                "noise_on": self.env.sensor_noise,
                "gyro_true": gyro_true,
                "gyro_filt": gyro_filt,
                "gyro_meas": gyro_meas,
                "accel_true": accel_true,
                "accel_filt": accel_filt,
                "accel_meas": accel_meas,
            },
            "strips": strips_out,
        }

        if self._ref_path_dirty:
            payload["ref_path"] = self._build_reference_path()
            self._ref_path_dirty = False

        return payload


@app.get("/api/health")
def api_health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "checkpoint_ready": CKPT_PATH.exists(),
        "uvlm_calibrated": (RESULTS_DIR / "uvlm_calibration.json").exists(),
        "rl_results_ready": (RESULTS_DIR / "rl_ablation_summary.json").exists(),
    }


@app.get("/api/config")
def api_config() -> Dict[str, Any]:
    cfg = _load_calibrated_cfg()
    return {
        "summary": cfg.to_summary_dict(),
        "aero": cfg.aero.__dict__,
        "tasks": TASK_NAMES,
    }


@app.get("/api/experiments/summary")
def api_experiments_summary() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, fname in [
        ("uvlm", "uvlm_calibration.json"),
        ("sysid", "bench_sysid.json"),
        ("rl_ablation", "rl_ablation_summary.json"),
    ]:
        p = RESULTS_DIR / fname
        out[key] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    return out


@app.websocket("/ws/sim")
async def ws_sim(websocket: WebSocket) -> None:
    await websocket.accept()
    session = LiveDigitalTwinSession()

    async def _receiver() -> None:
        try:
            while True:
                raw = await websocket.receive_text()
                try:
                    msg = json.loads(raw)
                    if isinstance(msg, dict):
                        session.handle_message(msg)
                except (json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
                    logger.debug("Ignored malformed WS message: %s", exc)
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            logger.warning("WS receiver stopped unexpectedly: %s", exc)

    recv_task = asyncio.create_task(_receiver())
    try:
        while not recv_task.done():
            t0 = time.perf_counter()
            frame = session.step_and_pack()
            await websocket.send_json(frame)
            elapsed = time.perf_counter() - t0
            await asyncio.sleep(max(0.002, 0.025 - elapsed))  # 40 Hz smooth telemetry stream
    except WebSocketDisconnect:
        pass
    finally:
        recv_task.cancel()
        await asyncio.gather(recv_task, return_exceptions=True)


if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
