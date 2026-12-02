"""FastAPI + WebSocket Real-Time 6-DoF Digital Twin, 8-CH RC & Wind-Tunnel Backend for ODONATA-M200.

Clean 2-Axis Avionics Architecture:
  Axis A — 4 Orthogonal Operating Modes (primary_mode):
    1. auto        : Continuous infinite flight (default) OR explicit Timed Benchmark (10/30/60s)
                     across T0 Hover+Gust, T1 Stadium Envelope Loop (or 10s straight benchmark),
                     T2 3D Agile Figure-8, T3 Stall & Fault Resilience, T4 Free Envelope (live V/H/Glide)
    2. waypoint    : Click-to-Fly 3D single waypoint & multi-point patrol mission
    3. rc          : Standard 8-Channel RC teleoperation (POS-HOLD, STABILIZE, GLIDE, RTH, KILL, Failsafe)
    4. wind_tunnel : Isolated tethered/free aerodynamic wind-tunnel rig with trim-table presets & 6-axis balance
    (Legacy control_mode values residual_rl / classical / manual remain 100% backward compatible.)

  Axis B — Unified Global Control Law & Policy Selector:
    - Hot-swap between Classical Base and any compatible trained policy discovered by GET /api/policies
    - Single authoritative alpha_RL in [0, 1] with explicit alpha_eff & alpha_override_reason reporting

  Lifecycle State Machine (flight_phase):
    IDLE -> TAKEOFF -> FLYING -> RTH / LANDING -> IDLE   (or CRASHED with explicit pause & recovery card)
    + Realistic 2S LiPo battery drain with low-voltage auto-landing (or infinite-battery bench toggle)
"""
from __future__ import annotations

import asyncio
import contextlib
import ctypes
import json
import logging
import math
import os
from pathlib import Path
import random
import re
import sys
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import torch

try:
    import orjson as _orjson
except Exception:
    _orjson = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)
_TORCH_THREADS_CONFIGURED = False
_WIN_TIMER_LOCK = threading.Lock()
_WIN_TIMER_REFS = 0


class _WinHighResTimer:
    """Ref-counted Windows 1 ms OS timer guard acquired ONLY while streaming is active."""

    def __init__(self) -> None:
        self._held = False

    def acquire(self) -> None:
        global _WIN_TIMER_REFS
        if self._held or sys.platform != "win32":
            return
        with _WIN_TIMER_LOCK:
            if _WIN_TIMER_REFS == 0:
                try:
                    # TIMERR_NOERROR == 0; do NOT increment refcount if winmm rejected the call
                    if int(ctypes.windll.winmm.timeBeginPeriod(1)) == 0:
                        _WIN_TIMER_REFS = 1
                        self._held = True
                except Exception:
                    self._held = False
            else:
                _WIN_TIMER_REFS += 1
                self._held = True

    def release(self) -> None:
        global _WIN_TIMER_REFS
        if not self._held or sys.platform != "win32":
            return
        self._held = False
        with _WIN_TIMER_LOCK:
            if _WIN_TIMER_REFS > 0:
                _WIN_TIMER_REFS -= 1
                if _WIN_TIMER_REFS == 0:
                    try:
                        ctypes.windll.winmm.timeEndPeriod(1)
                    except Exception:
                        pass


@contextlib.contextmanager
def _high_res_timer_scope() -> Iterator[None]:
    """Context-manager wrapper around _WinHighResTimer (no-op on POSIX)."""
    guard = _WinHighResTimer()
    guard.acquire()
    try:
        yield
    finally:
        guard.release()


def _configure_realtime_torch_threads() -> None:
    """Apply single-thread CPU tuning only when serving live B=1 WS sessions (not on module import)."""
    global _TORCH_THREADS_CONFIGURED
    if _TORCH_THREADS_CONFIGURED:
        return
    _TORCH_THREADS_CONFIGURED = True
    try:
        torch.set_num_threads(1)
    except Exception:
        pass

from backend.aero.config import OdonataConfig, DEG2RAD, RAD2DEG
from backend.aero.ubet_sim import euler_to_quat_yxz, quat_to_euler_yxz
from backend.control.classical_controller import CONTROLLER_TAG, SENSING_TAG, FlightGoal
from backend.control.rc_protocol import (
    RCState,
    decode_crsf_rc_frame,
    decode_sbus_frame,
)
from backend.control.trajectory_planner import (
    AnisotropicLimits,
    FlightTrajectoryManager,
    LOOKAHEAD_DT_DEFAULT,
)
from backend.fast_bridge import (
    HAS_RUST_CORE,
    FastControllerBridge,
    FastSimBridge,
    build_rust_gru_actor,
    fast_build_sensor_frame,
)
from backend.rl.env import OdonataResidualEnv, TASK_NAMES
from backend.rl.ppo import AsymmetricResidualActorCritic, load_policy_checkpoint

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "experiments" / "results"
CKPT_DIR = ROOT / "experiments" / "checkpoints"
CKPT_PATH = CKPT_DIR / "best_asymmetric_residual.pt"
RUNS_DIR = CKPT_DIR / "runs"
FRONTEND_DIST = ROOT / "frontend" / "dist"

CONSOLE_TASK_NAMES: Dict[int, str] = {
    0: "Hover+Gust",
    1: "Envelope+dPhi",
    2: "AgileTraj",
    3: "Stall+Fault",
    4: "FreeEnvelope",
}

_LOCAL_ORIGIN_REGEX = r"(?i)^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$"
_LOCAL_ORIGIN_RE = re.compile(_LOCAL_ORIGIN_REGEX)
MAX_WS_SESSIONS = 4
_WS_LOCK = threading.Lock()
_ACTIVE_WS_COUNT = 0


def _parse_extra_allowed_origins() -> List[str]:
    raw = os.environ.get("ODONATA_ALLOWED_ORIGINS", "").strip()
    if not raw:
        return []
    return [item.strip().rstrip("/") for item in raw.split(",") if item.strip()]


def _is_origin_allowed(origin: str) -> bool:
    if not origin:
        return True
    if _LOCAL_ORIGIN_RE.fullmatch(origin):
        return True
    norm = origin.strip().rstrip("/").lower()
    for allowed in _parse_extra_allowed_origins():
        if allowed == "*" or allowed.lower() == norm:
            return True
    extra_re = os.environ.get("ODONATA_ALLOWED_ORIGIN_REGEX", "").strip()
    if extra_re:
        try:
            if re.fullmatch(extra_re, origin, re.IGNORECASE):
                return True
        except re.error:
            pass
    return False


def _build_cors_origin_regex() -> str:
    extra_re = os.environ.get("ODONATA_ALLOWED_ORIGIN_REGEX", "").strip()
    if extra_re:
        # Strip leading (?i) inline global flag so combining inside an alternation never raises re.error in Python 3.11+
        normalized = re.sub(r"^\(\?i\)", "", extra_re)
        combined = f"(?i)(?:(?:^https?://(localhost|127\\.0\\.0\\.1|\\[::1\\])(:\\d+)?$)|(?:{normalized}))"
        try:
            re.compile(combined)
            return combined
        except re.error:
            logger.warning("Ignoring invalid ODONATA_ALLOWED_ORIGIN_REGEX: %s", extra_re)
    return _LOCAL_ORIGIN_REGEX


_EXTRA_CORS_ORIGINS = _parse_extra_allowed_origins()
_CORS_ORIGIN_REGEX = _build_cors_origin_regex()
app = FastAPI(title="ODONATA-M200 Dragonfly Aero, RC & Residual RL Digital Twin", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=_EXTRA_CORS_ORIGINS,
    allow_origin_regex=_CORS_ORIGIN_REGEX,
    allow_credentials=False,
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


def _sanitize_payload_numbers(obj: Any) -> Any:
    """Recursively replace any non-finite floats with 0.0 so orjson/json never emits nulls for numbers."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0
    if isinstance(obj, dict):
        return {k: _sanitize_payload_numbers(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_payload_numbers(v) for v in obj]
    return obj


def _default_wind_for_task(task_id: int) -> Tuple[List[float], float]:
    """Canonical default wind base vector & turbulence sigma per console task T0..T4."""
    if task_id == 0:
        return [0.8, 0.0, 0.0], 0.85
    if task_id == 1:
        return [0.0, 0.0, 0.0], 0.25
    if task_id == 2:
        return [0.0, 0.0, 0.0], 0.35
    if task_id == 4:
        return [0.0, 0.0, 0.0], 0.25
    return [0.0, 0.0, 0.0], 0.45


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


def _build_manual_presets() -> Dict[str, Dict[str, float]]:
    """Build wind-tunnel presets directly from identified trim_schedule.json (fallback safe)."""
    presets: Dict[str, Dict[str, float]] = {
        "hover": {
            "freq": 12.0, "dphi_deg": 180.0, "airspeed": 0.0,
            "theta_FL_deg": 4.9, "theta_FR_deg": 4.9, "theta_HL_deg": -2.1, "theta_HR_deg": -2.1,
            "abd_pitch_deg": 0.0, "abd_yaw_deg": 0.0, "body_pitch_deg": 24.5, "body_roll_deg": 0.0,
        },
        "cruise": {
            "freq": 10.5, "dphi_deg": 71.3, "airspeed": 5.5,
            "theta_FL_deg": 12.5, "theta_FR_deg": 12.5, "theta_HL_deg": -1.2, "theta_HR_deg": -1.2,
            "abd_pitch_deg": 0.0, "abd_yaw_deg": 0.0, "body_pitch_deg": 19.7, "body_roll_deg": 0.0,
        },
        "stall": {
            "freq": 12.0, "dphi_deg": 90.0, "airspeed": 4.2,
            "theta_FL_deg": 18.0, "theta_FR_deg": 18.0, "theta_HL_deg": 18.0, "theta_HR_deg": 18.0,
            "abd_pitch_deg": 0.0, "abd_yaw_deg": 0.0, "body_pitch_deg": 22.0, "body_roll_deg": 0.0,
        },
        "glide": {
            "freq": 0.0, "dphi_deg": 71.3, "airspeed": 6.8,
            "theta_FL_deg": 2.0, "theta_FR_deg": 2.0, "theta_HL_deg": 2.0, "theta_HR_deg": 2.0,
            "abd_pitch_deg": 0.0, "abd_yaw_deg": 0.0, "body_pitch_deg": 6.3, "body_roll_deg": 0.0,
        },
    }
    trim_p = RESULTS_DIR / "trim_schedule.json"
    if trim_p.exists():
        try:
            tr = json.loads(trim_p.read_text(encoding="utf-8"))
            u_grid = tr.get("airspeed_grid_mps", [])
            fl = tr.get("flapping", {})
            ds = tr.get("dphi_schedule", {})
            gl = tr.get("glide", {})
            if u_grid and fl:
                # Hover (U=0.0 -> index 0)
                coll0 = float(fl["theta_coll_rad"][0]) * RAD2DEG
                dp0 = float(fl["theta_dp_rad"][0]) * RAD2DEG
                presets["hover"].update({
                    "freq": round(float(fl["f_hz"][0]), 2),
                    "dphi_deg": round(float(ds.get("hover_deg", 180.0)), 1),
                    "airspeed": round(float(u_grid[0]), 2),
                    "theta_FL_deg": round(coll0 + dp0, 2),
                    "theta_FR_deg": round(coll0 + dp0, 2),
                    "theta_HL_deg": round(coll0 - dp0, 2),
                    "theta_HR_deg": round(coll0 - dp0, 2),
                    "body_pitch_deg": round(float(fl["pitch_rad"][0]) * RAD2DEG, 2),
                })
                # Cruise (highest airspeed index)
                ic = len(u_grid) - 1
                collc = float(fl["theta_coll_rad"][ic]) * RAD2DEG
                dpc = float(fl["theta_dp_rad"][ic]) * RAD2DEG
                presets["cruise"].update({
                    "freq": round(float(fl["f_hz"][ic]), 2),
                    "dphi_deg": round(float(ds.get("cruise_deg", 71.3)), 1),
                    "airspeed": round(float(u_grid[ic]), 2),
                    "theta_FL_deg": round(collc + dpc, 2),
                    "theta_FR_deg": round(collc + dpc, 2),
                    "theta_HL_deg": round(collc - dpc, 2),
                    "theta_HR_deg": round(collc - dpc, 2),
                    "body_pitch_deg": round(float(fl["pitch_rad"][ic]) * RAD2DEG, 2),
                })
            if gl:
                cg = float(gl.get("theta_coll", 0.0)) * RAD2DEG
                dg = float(gl.get("theta_dp", 0.0)) * RAD2DEG
                presets["glide"].update({
                    "freq": 0.0,
                    "dphi_deg": round(float(gl.get("dphi_deg", ds.get("cruise_deg", 90.0))), 1),
                    "airspeed": round(float(gl.get("airspeed", gl.get("airspeed_mps", 6.8))), 2),
                    "theta_FL_deg": round(cg + dg, 2),
                    "theta_FR_deg": round(cg + dg, 2),
                    "theta_HL_deg": round(cg - dg, 2),
                    "theta_HR_deg": round(cg - dg, 2),
                    "body_pitch_deg": round(float(gl.get("pitch", 0.11)) * RAD2DEG, 2),
                })
        except Exception as exc:
            logger.debug("Could not parse trim_schedule.json for presets: %s", exc)
    return presets


MANUAL_PRESETS: Dict[str, Dict[str, float]] = _build_manual_presets()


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


_CACHE_LOCK = threading.Lock()
_POLICY_CATALOG_CACHE: Optional[Tuple[int, int, List[Dict[str, Any]]]] = None
_EXP_SUMMARY_CACHE: Optional[Dict[str, Any]] = None
_CONFIG_CACHE: Optional[Dict[str, Any]] = None


def discover_policies(
    expected_frame_dim: int = 41,
    expected_act_dim: int = 8,
    force_refresh: bool = False,
) -> List[Dict[str, Any]]:
    """Inspect available checkpoints and classify compatibility with current physics & base controller."""
    global _POLICY_CATALOG_CACHE
    with _CACHE_LOCK:
        if (
            not force_refresh
            and _POLICY_CATALOG_CACHE is not None
            and _POLICY_CATALOG_CACHE[0] == expected_frame_dim
            and _POLICY_CATALOG_CACHE[1] == expected_act_dim
        ):
            return [dict(item) for item in _POLICY_CATALOG_CACHE[2]]

    out: List[Dict[str, Any]] = [
        {
            "id": "classical",
            "label": "仅经典底座 (α=0)",
            "path": None,
            "compatible": True,
            "encoder": "classical",
            "history_len": 1,
            "base_mode": "classical",
            "actor_params": 0,
            "reason": "",
        }
    ]

    candidates: List[Tuple[str, str, Path]] = []
    if CKPT_PATH.exists():
        candidates.append(("canonical", "旗舰策略 (Canonical)", CKPT_PATH))
    if RUNS_DIR.exists():
        for run_dir in sorted(RUNS_DIR.iterdir()):
            bp = run_dir / "best_policy.pt"
            if run_dir.is_dir() and bp.exists():
                candidates.append((f"run:{run_dir.name}", run_dir.name, bp))

    for pid, label, path in candidates:
        info: Dict[str, Any] = {
            "id": pid,
            "label": label,
            "path": str(path),
            "compatible": False,
            "encoder": "unknown",
            "history_len": 20,
            "base_mode": "residual",
            "actor_params": 0,
            "reason": "",
        }
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            base_mode = str(ckpt.get("base_mode", "residual"))
            got_ctrl = ckpt.get("base_controller")
            got_sens = ckpt.get("sensing")
            exp_ctrl = CONTROLLER_TAG if base_mode == "residual" else "none"
            obs_d = int(ckpt.get("actor_obs_dim", 0))
            act_d = int(ckpt.get("action_dim", 0))
            enc = str(ckpt.get("encoder_type", "gru"))
            hlen = int(ckpt.get("history_len", 20))
            params = int(ckpt.get("actor_params", 0))
            expected_obs = expected_frame_dim * max(1, hlen)
            info.update({
                "encoder": enc,
                "history_len": hlen,
                "base_mode": base_mode,
                "actor_params": params,
            })
            if got_ctrl != exp_ctrl or got_sens != SENSING_TAG:
                info["reason"] = f"旧底座权重 ({got_ctrl or 'legacy'})，等待云端新权重"
            elif act_d != expected_act_dim:
                info["reason"] = f"动作维度不匹配 ({act_d} vs {expected_act_dim})"
            elif obs_d <= 0 or obs_d != expected_obs:
                info["reason"] = f"观测维度不匹配 ({obs_d} vs {expected_obs})"
            else:
                info["compatible"] = True
                info["label"] = f"{label} ({enc.upper()}-H{hlen})"
        except Exception as exc:
            info["reason"] = f"读取失败: {exc}"
        out.append(info)

    with _CACHE_LOCK:
        _POLICY_CATALOG_CACHE = (expected_frame_dim, expected_act_dim, [dict(item) for item in out])
    return out


class LiveDigitalTwinSession:
    """Manages a real-time 6-DoF ODONATA-M200 flight test, RC & wind-tunnel session."""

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

        # Runtime playback, mode & run_mode (initialized BEFORE auto-selecting policy!)
        self.running: bool = True
        self.time_scale: float = 1.0
        self.step_once_requested: bool = False
        self.control_mode: str = "classical"
        self.free_flight: bool = True
        self.task_id: int = 0
        self.alpha_rl: float = 1.0

        # Policy catalog & hot-swap state
        self.policy: Optional[AsymmetricResidualActorCritic] = None
        self._fast_actor: Optional[Any] = None
        self.policy_loaded: bool = False
        self.policy_id: str = "classical"
        self.policy_label: str = "仅经典底座 (α=0)"
        self.policy_status_msg: str = ""
        self.available_policies: List[Dict[str, Any]] = []
        self._user_selected_classical: bool = False
        self._last_est_priv: Optional[List[float]] = None
        self._refresh_policy_catalog(auto_select=True)
        self.control_mode = "residual_rl" if self.policy_loaded else "classical"
        self.alpha_rl = 1.0 if self.policy_loaded else 0.0

        # Continuous vs Timed Benchmark execution
        self.run_mode: str = "continuous"  # "continuous" | "timed"
        self.benchmark_duration_s: float = 10.0
        self.benchmark_result: Optional[Dict[str, Any]] = None
        self._bench_err_sum: float = 0.0
        self._bench_err_max: float = 0.0
        self._bench_pwr_sum: float = 0.0
        self._bench_stall_sum: float = 0.0
        self._bench_steps: int = 0

        # Flight Lifecycle State Machine: IDLE | TAKEOFF | FLYING | LANDING | RTH | CRASHED
        self.flight_phase: str = "FLYING"
        self.crash_reason: str = ""
        self.emergency_killed: bool = False
        self._takeoff_target_y: float = 2.0
        self._land_anchor: List[float] = [0.0, 0.125, 0.0]
        self._land_yaw: float = 0.0
        self._low_batt_landing: bool = False
        self._batt_volt_filt: float = 8.35
        self._low_volt_s: float = 0.0
        self.infinite_battery: bool = False
        self._payload_needs_sanitize: bool = False

        # T4 Free Envelope interactive setpoints
        self.free_env: Dict[str, Any] = {
            "target_speed": 0.0,
            "target_alt": 2.2,
            "target_yaw_deg": 0.0,
            "glide": False,
        }
        self._free_env_anchor: List[float] = [0.0, 2.2, 0.0]
        self._free_env_angle: float = 0.0

        # Standard 8-Channel RC state & dynamic pilot hold target
        self.rc = RCState()
        self.rc_hold_pos = [0.0, 2.0, 0.0]
        self.rc_hold_yaw = 0.0
        self.rc_home_pos = [0.0, 2.0, 0.0]

        # Click-to-Fly 3D Waypoint mission queue & C2 smooth anisotropic trajectory planners
        self.waypoints: List[List[float]] = [list(w) for w in DEFAULT_WAYPOINTS]
        self.waypoint_idx: int = 0
        self.waypoint_patrol: bool = False
        self.active_waypoint: List[float] = list(DEFAULT_WAYPOINTS[0])
        self._wp_planner = FlightTrajectoryManager(
            lookahead_dt=LOOKAHEAD_DT_DEFAULT,
            limits=AnisotropicLimits(
                v_max_powered=3.2,
                v_climb_max=1.15,
                v_descent_max=0.65,
                a_horiz_max=2.6,
                a_acc_max=2.2,
                a_dec_max=1.5,
            ),
        )
        self._rth_planner = FlightTrajectoryManager(
            lookahead_dt=LOOKAHEAD_DT_DEFAULT,
            limits=AnisotropicLimits(
                v_max_powered=3.0,
                v_climb_max=1.0,
                v_descent_max=0.60,
                a_horiz_max=2.4,
                a_acc_max=2.0,
                a_dec_max=1.4,
            ),
        )
        self._rc_vel_filt: List[float] = [0.0, 0.0, 0.0]

        # Isolated wind-tunnel rig overrides (never clobbers free-flight wind_base_vec)
        self.manual_cmd: Dict[str, float] = dict(MANUAL_PRESETS["cruise"])

        # Free-flight atmosphere, disturbances & fault injection
        self.gust_remaining_s: float = 0.0
        self.gust_total_s: float = 1.5
        self.gust_vector: List[float] = [0.0, 0.0, 0.0]
        self._sched_gust = torch.zeros((1, 3), dtype=torch.float32, device=self.device)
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
        self._state_dirty = True
        self.include_strips: bool = True
        self.delta_session: bool = False
        self._last_sent_session_sig: Optional[Tuple[Any, ...]] = None
        self.stream_hz: int = 100
        self._rng = random.Random()
        self._ctrl_sub_idx: int = 0
        self._substep_accum: float = 0.0
        self._power_acc: float = 0.0
        self._stall_acc: float = 0.0
        self._custom_goal: Optional[FlightGoal] = None
        self._custom_eff_alpha: float = 0.0
        self._waypoint_hold_yaw: float = 0.0
        self._rc_prev_submode: str = self.rc.flight_submode
        self._rc_prev_arm: str = self.rc.arm_state
        self._rc_prev_failsafe: bool = False
        self._rc_last_virt_alpha: Optional[float] = None
        self._t3_auto_fault_fired: bool = False
        self._t3_auto_fault_wing: int = -1
        self._sensed_fresh: bool = True

        # Native Rust B=1 acceleration bridges (transparent fallback to PyTorch if unavailable)
        self._fast_sim: Optional[FastSimBridge] = FastSimBridge(self.env.sim) if HAS_RUST_CORE else None
        self._fast_ctrl: Optional[FastControllerBridge] = (
            FastControllerBridge(self.env.base_ctrl) if HAS_RUST_CORE else None
        )
        if self._fast_actor is None and self.policy is not None:
            self._fast_actor = build_rust_gru_actor(self.policy)
        self._fast_act_buf = torch.zeros((1, self.env.action_dim), dtype=torch.float32)

    def _sync_fast_sim(self) -> None:
        """Full mirror reset from PyTorch -> Rust (ONLY for reset() / init; clears delay/wake/IMU buffers)."""
        fs = getattr(self, "_fast_sim", None)
        if fs is not None:
            fs.sync_from_py()

    def _patch_fast_sim(self) -> None:
        """Surgical mid-flight sync of dynamic tensors without wiping Rust delay/wake/IMU history."""
        fs = getattr(self, "_fast_sim", None)
        if fs is not None:
            fs.patch_dynamic_state_from_py()

    def _clear_t3_auto_fault_if_needed(self) -> None:
        """Remove T3's automatic servo fault when leaving T3 without disturbing user-injected faults."""
        if self._t3_auto_fault_wing >= 0:
            w = self._t3_auto_fault_wing
            if self.fault_wing != w:
                self.env.sim.servo_health[0, w] = 1.0
                self.env.sim.servo_stuck_val[0, w] = 0.0
            self._t3_auto_fault_wing = -1
            self._t3_auto_fault_fired = False

    def _reset_base_ctrl(self) -> None:
        self.env.base_ctrl.reset()
        fc = getattr(self, "_fast_ctrl", None)
        if fc is not None:
            fc.reset()

    def _build_obs_frame(self, goal: FlightGoal) -> torch.Tensor:
        if HAS_RUST_CORE:
            return fast_build_sensor_frame(self.env, goal)
        return self.env._build_sensor_frame(goal)

    def _act_policy_with_est(self, obs_a: torch.Tensor) -> Tuple[torch.Tensor, List[float]]:
        if self._fast_actor is not None:
            act_list, est_list = self._fast_actor.act_deterministic_with_est(obs_a.reshape(-1).tolist())
            self._fast_act_buf.numpy()[0, :] = act_list
            return self._fast_act_buf, est_list
        assert self.policy is not None
        raw_act, est_pred = self.policy.act_deterministic_with_est(obs_a)
        return raw_act, est_pred[0].tolist()

    def _step_sim_chunk(
        self,
        cmd: torch.Tensor,
        n_sub: int,
        free_flight: bool = True,
        compute_telemetry_last: bool = True,
    ) -> Tuple[float, float]:
        """Advance physics by `n_sub` 500 Hz substeps via Rust single-FFI call (or PyTorch fallback)."""
        if self._fast_sim is not None:
            c_np = cmd.numpy()
            return self._fast_sim.step_n(
                (
                    float(c_np[0, 0]), float(c_np[0, 1]), float(c_np[0, 2]), float(c_np[0, 3]),
                    float(c_np[0, 4]), float(c_np[0, 5]), float(c_np[0, 6]), float(c_np[0, 7]),
                ),
                n_sub,
                free_flight=free_flight,
                compute_telemetry_last=compute_telemetry_last,
                update_battery=not self.infinite_battery,
                include_strips=self.include_strips,
            )
        sim = self.env.sim
        pwr_sum = 0.0
        stall_sum = 0.0
        for s_i in range(n_sub):
            sim.step(
                cmd,
                free_flight=free_flight,
                update_battery=not self.infinite_battery,
                compute_telemetry=compute_telemetry_last and (s_i == n_sub - 1),
            )
            pwr_sum += float(sim.last_power[0].item())
            stall_sum += float(sim.last_stall_ratio[0].item())
        return pwr_sum, stall_sum

    def is_fast_tick_eligible(self) -> bool:
        """True iff a single tick runs purely in Rust (safe for direct event-loop execution without blocking)."""
        if self._fast_sim is None:
            return False
        if self.policy is not None and self._fast_actor is None:
            eff_a, _ = self._effective_alpha_and_reason()
            if eff_a > 1e-6:
                return False
        return True

    def _sanitize_all_nan_state(self) -> None:
        """Atomically purge all NaN/Inf from Rust + Python physics, telemetry, rings, strips & control buffers."""
        if self._fast_sim is not None:
            self._fast_sim.sanitize_nan_state()
        else:
            self.env.sim.sanitize_nan_state()
        self.last_cmd.zero_()
        self.last_base_cmd.zero_()
        self.last_res_action.zero_()
        self.env.last_base_cmd.zero_()
        self.env.prev_res_action.zero_()
        self._last_est_priv = None
        self._sched_gust.zero_()
        self._power_acc = 0.0
        self._stall_acc = 0.0
        self.env.obs_history.zero_()
        self.obs_a = self.env.obs_history.reshape(1, self.env.actor_obs_dim)
        self._reset_base_ctrl()
        self._sensed_fresh = False
        if not math.isfinite(self._bench_err_sum):
            self._bench_err_sum = 0.0
        if not math.isfinite(self._bench_err_max):
            self._bench_err_max = 0.0
        if not math.isfinite(self._bench_pwr_sum):
            self._bench_pwr_sum = 0.0
        if not math.isfinite(self._bench_stall_sum):
            self._bench_stall_sum = 0.0

    # ------------------------------------------------------------------ Policy management
    def prepare_policy_catalog(self, force_refresh: bool = False) -> List[Dict[str, Any]]:
        """Disk-scan & validate policy catalog WITHOUT holding session lock."""
        return discover_policies(
            self.env.frame_dim, self.env.action_dim, force_refresh=force_refresh
        )

    def apply_policy_catalog(self, catalog: List[Dict[str, Any]]) -> None:
        """Fast atomic swap of available_policies (safe under short session lock)."""
        self.available_policies = catalog
        self._state_dirty = True

    def prepare_policy_load(self, pid: str, force_refresh: bool = False) -> Dict[str, Any]:
        """Load & build policy objects off-lock (disk I/O + torch.load + Rust GRU actor build)."""
        catalog = discover_policies(
            self.env.frame_dim, self.env.action_dim, force_refresh=force_refresh
        )
        resolved_pid = pid
        if pid == "__auto__":
            chosen = next((p for p in catalog if p["id"] == "canonical" and p["compatible"]), None)
            if chosen is None:
                chosen = next((p for p in catalog if p["id"] != "classical" and p["compatible"]), None)
            resolved_pid = str(chosen["id"]) if chosen is not None else "classical"
            return {
                "pid": resolved_pid,
                "auto": True,
                "catalog": catalog,
                "entry": chosen,
                "policy": None if chosen is None else None,
                "fast_actor": None,
                "error": "",
            } if chosen is None else self._load_prepared_entry(resolved_pid, chosen, catalog, auto=True)

        entry = next((p for p in catalog if p["id"] == resolved_pid), None)
        if entry is None or resolved_pid == "classical":
            return {
                "pid": "classical",
                "auto": False,
                "catalog": catalog,
                "entry": entry,
                "policy": None,
                "fast_actor": None,
                "error": "",
            }
        if not entry["compatible"] or not entry["path"]:
            return {
                "pid": resolved_pid,
                "auto": False,
                "catalog": catalog,
                "entry": entry,
                "policy": None,
                "fast_actor": None,
                "error": str(entry.get("reason", "权重不兼容")),
                "incompatible": True,
            }
        return self._load_prepared_entry(resolved_pid, entry, catalog, auto=False)

    def _load_prepared_entry(
        self,
        pid: str,
        entry: Dict[str, Any],
        catalog: List[Dict[str, Any]],
        auto: bool = False,
    ) -> Dict[str, Any]:
        try:
            pol = load_policy_checkpoint(Path(entry["path"]), device=self.device)
            fast_actor = build_rust_gru_actor(pol)
            return {
                "pid": pid,
                "auto": auto,
                "catalog": catalog,
                "entry": entry,
                "policy": pol,
                "fast_actor": fast_actor,
                "error": "",
            }
        except Exception as exc:
            logger.warning("Failed to load policy %s: %s", pid, exc)
            return {
                "pid": pid,
                "auto": auto,
                "catalog": catalog,
                "entry": entry,
                "policy": None,
                "fast_actor": None,
                "error": f"加载失败: {exc}",
            }

    def apply_prepared_policy(self, bundle: Dict[str, Any], *, update_catalog: bool = True) -> bool:
        """Microsecond atomic swap of prepared policy bundle (must be called under session lock)."""
        if update_catalog and bundle.get("catalog") is not None:
            self.available_policies = bundle["catalog"]
        pid = str(bundle["pid"])
        entry = bundle.get("entry")
        is_auto = bool(bundle.get("auto", False))
        self._state_dirty = True

        if is_auto and entry is None:
            incompat = [p for p in self.available_policies if p["id"] != "classical" and not p["compatible"]]
            self.policy = None
            self._fast_actor = None
            self.policy_loaded = False
            self.policy_id = "classical"
            self.policy_label = "仅经典底座 (α=0)"
            self.policy_status_msg = (
                incompat[0]["reason"] if incompat else "未检测到兼容 RL 权重，当前由经典底座全权控制"
            )
            return False

        if entry is None or pid == "classical":
            self.policy = None
            self._fast_actor = None
            self.policy_loaded = False
            self.policy_id = "classical"
            self.policy_label = "仅经典底座 (α=0)"
            self.policy_status_msg = "手动选择经典控制底座"
            self._user_selected_classical = True
            self._last_est_priv = None
            self.alpha_rl = 0.0
            self.env.alpha_rl = 0.0
            if hasattr(self, "rc"):
                self._set_rc_alpha_pwm(0.0)
            self.env.base_mode = "residual"
            self.env.prev_res_action.zero_()
            self._reset_base_ctrl()
            if self.control_mode == "residual_rl":
                self.control_mode = "classical"
            return True

        if bundle.get("incompatible"):
            self.policy_status_msg = str(bundle.get("error", "权重不兼容"))
            return False

        pol = bundle.get("policy")
        if pol is None:
            self.policy = None
            self._fast_actor = None
            self.policy_loaded = False
            self.policy_id = "classical"
            self.policy_label = "仅经典底座 (α=0)"
            self.policy_status_msg = str(bundle.get("error", "加载失败"))
            self._last_est_priv = None
            return False

        new_base_mode = str(entry.get("base_mode", "residual"))
        self.env.base_mode = "pure_rl" if new_base_mode == "pure_rl" else "residual"
        self.env.prev_res_action.zero_()
        self._reset_base_ctrl()
        if pol.history_len != self.env.history_len:
            # Rebuild history tensor shape seamlessly when hot-swapping H=1 / H=8 / H=20 policies
            self.env.history_len = pol.history_len
            self.env.actor_obs_dim = self.env.frame_dim * pol.history_len
            self.env.obs_history = torch.zeros((1, pol.history_len, self.env.frame_dim), device=self.device)
            self._sync_obs_history_snapshot(self._custom_goal)
        self.policy = pol
        self._fast_actor = bundle.get("fast_actor")
        self.policy_loaded = True
        self.policy_id = pid
        self.policy_label = str(entry["label"])
        self.policy_status_msg = ""
        was_classical = self._user_selected_classical
        self._user_selected_classical = False
        self._last_est_priv = None
        if was_classical or self.alpha_rl <= 1e-6:
            self.alpha_rl = 1.0
            self.env.alpha_rl = 1.0
            if hasattr(self, "rc"):
                self._set_rc_alpha_pwm(1.0)
        if self.control_mode == "classical" and self.alpha_rl > 1e-6:
            self.control_mode = "residual_rl"
        return True

    def _refresh_policy_catalog(self, auto_select: bool = False, force_refresh: bool = False) -> None:
        if auto_select:
            bundle = self.prepare_policy_load("__auto__", force_refresh=force_refresh)
            self.apply_prepared_policy(bundle)
        else:
            catalog = self.prepare_policy_catalog(force_refresh=force_refresh)
            self.apply_policy_catalog(catalog)

    def _select_policy_by_id(self, pid: str) -> bool:
        bundle = self.prepare_policy_load(pid)
        return self.apply_prepared_policy(bundle)

    @property
    def primary_mode(self) -> str:
        if self.control_mode == "manual":
            return "wind_tunnel"
        if self.control_mode in ("rc", "waypoint"):
            return self.control_mode
        return "auto"

    # ------------------------------------------------------------------ Wind & Battery helpers
    def _capture_env_wind(self) -> None:
        self.wind_base_vec = [round(float(x), 3) for x in self.env.sim.wind_base[0].tolist()]
        self.turb_sigma = round(float(self.env.sim.turb_sigma[0].item()), 3)

    def _restore_user_wind(self) -> None:
        self.env.sim.set_wind(
            wind_base=torch.tensor([self.wind_base_vec], dtype=torch.float32),
            turb_sigma=torch.tensor([self.turb_sigma], dtype=torch.float32),
        )

    def _save_battery_state(self) -> Dict[str, float]:
        sim = self.env.sim
        return {
            "soc": float(sim.batt_soc[0].item()),
            "mah": float(sim.batt_mah_used[0].item()),
            "volt": float(sim.batt_voltage_v[0].item()),
            "curr": float(sim.batt_current_a[0].item()),
            "elec": float(sim.elec_power_w[0].item()),
            "temp": float(sim.motor_temp_c[0].item()),
            "end": float(sim.endurance_min[0].item()),
        }

    def _restore_battery_state(self, st: Dict[str, float]) -> None:
        sim = self.env.sim
        sim.batt_soc[0] = st["soc"]
        sim.batt_mah_used[0] = st["mah"]
        sim.batt_voltage_v[0] = st["volt"]
        sim.batt_current_a[0] = st["curr"]
        sim.elec_power_w[0] = st["elec"]
        sim.motor_temp_c[0] = st["temp"]
        sim.endurance_min[0] = st["end"]
        self._batt_volt_filt = float(st["volt"])
        self._low_volt_s = 0.0
        self._patch_fast_sim()

    def _reset_battery(self) -> None:
        sim = self.env.sim
        was_low_batt_landing = self._low_batt_landing
        sim.batt_soc[:] = 1.0
        sim.batt_mah_used[:] = 0.0
        sim.batt_voltage_v[:] = 8.35
        sim.batt_current_a[:] = 0.0
        sim.elec_power_w[:] = 1.4
        sim.motor_temp_c[:] = 26.0
        sim.endurance_min[:] = 12.0
        self._low_batt_landing = False
        self._batt_volt_filt = 8.35
        self._low_volt_s = 0.0
        self._patch_fast_sim()
        # Recover cleanly to FLYING when user swaps battery / enables infinite battery during low-batt auto-landing
        if was_low_batt_landing and self.flight_phase == "LANDING" and not self.emergency_killed:
            self.flight_phase = "FLYING"
            self._ctrl_sub_idx = 0
            self._state_dirty = True
            if self.control_mode == "rc":
                self._latch_rc_hold()
            elif self.control_mode == "waypoint":
                self._replan_waypoint_trajectory()

    def _reset_benchmark_accumulators(self) -> None:
        self.benchmark_result = None
        self._bench_err_sum = 0.0
        self._bench_err_max = 0.0
        self._bench_pwr_sum = 0.0
        self._bench_stall_sum = 0.0
        self._bench_steps = 0

    def _latch_rc_hold(self) -> None:
        sim = self.env.sim
        self.rc_hold_pos = [float(x) for x in sim.pos[0].tolist()]
        if bool(sim.last_on_ground[0].item()) or self.rc_hold_pos[1] < 0.25:
            self.rc_hold_pos[1] = max(0.125, self.rc_hold_pos[1])
        else:
            self.rc_hold_pos[1] = max(0.8, self.rc_hold_pos[1])
        _, _, y_now = quat_to_euler_yxz(sim.quat)
        self.rc_hold_yaw = float(y_now[0].item())
        self._rc_vel_filt = [0.0, 0.0, 0.0]

    def _replan_waypoint_trajectory(self) -> None:
        """Build a C2-smooth trajectory from current aircraft state for single-waypoint or patrol mode."""
        sim = self.env.sim
        pos_now = [float(x) for x in sim.pos[0].tolist()]
        vel_now = [float(x) for x in sim.vel[0].tolist()]
        _, _, yaw_t = quat_to_euler_yxz(sim.quat)
        yaw_now = float(yaw_t[0].item())
        planned_patrol = False
        if self.waypoint_patrol and len(self.waypoints) >= 2:
            # Ensure at least 2 distinct waypoints (>0.12 m apart) before building a closed spline
            distinct: List[List[float]] = []
            for wp in self.waypoints:
                if not distinct or math.dist(wp, distinct[-1]) > 0.12:
                    distinct.append(wp)
            if len(distinct) >= 2 and math.dist(distinct[0], distinct[-1]) <= 0.12:
                distinct.pop()
            if len(distinct) >= 2:
                try:
                    self._wp_planner.plan_patrol(
                        pos_now, vel_now, yaw_now, distinct, start_idx=self.waypoint_idx % len(distinct)
                    )
                    planned_patrol = True
                except ValueError:
                    planned_patrol = False
            if not planned_patrol:
                self.waypoint_patrol = False
        if not planned_patrol:
            self._wp_planner.plan_goto(pos_now, vel_now, yaw_now, self.active_waypoint)
        self._ref_path_dirty = True

    def _replan_rth_trajectory(self) -> None:
        """Build a C2-smooth minimum-jerk return-to-home trajectory from current aircraft state."""
        sim = self.env.sim
        pos_now = [float(x) for x in sim.pos[0].tolist()]
        vel_now = [float(x) for x in sim.vel[0].tolist()]
        _, _, yaw_t = quat_to_euler_yxz(sim.quat)
        yaw_now = float(yaw_t[0].item())
        self._rth_planner.plan_goto(pos_now, vel_now, yaw_now, self.rc_home_pos)

    def _push_obs_history(self, new_frame: torch.Tensor) -> None:
        """Shift observation history using a ping-pong buffer (zero allocation & zero overlapping copy)."""
        hist = self.env.obs_history
        if hist.shape[1] > 1:
            buf = getattr(self, "_obs_hist_buf", None)
            if buf is None or buf.shape != hist.shape or buf.device != hist.device:
                buf = torch.empty_like(hist)
            buf[:, :-1, :].copy_(hist[:, 1:, :])
            buf[:, -1, :].copy_(new_frame)
            self._obs_hist_buf = hist
            self.env.obs_history = buf
            self.obs_a = buf.reshape(1, self.env.actor_obs_dim)
        else:
            hist[:, -1, :].copy_(new_frame)
            self.obs_a = hist.reshape(1, self.env.actor_obs_dim)

    def _sync_obs_history_snapshot(self, goal: Optional[FlightGoal] = None, resample: bool = True) -> None:
        g = goal if goal is not None else self._compute_auto_goal(float(self.env.ep_time[0].item()))
        if resample:
            self.env.sense()
            self._sensed_fresh = True
        frame = self._build_obs_frame(g)
        self.env.obs_history[:] = frame.unsqueeze(1).expand(-1, self.env.history_len, -1)
        self.obs_a = self.env.obs_history.reshape(1, self.env.actor_obs_dim)

    def reset(
        self,
        task_id: Optional[int] = None,
        ground_start: bool = False,
        reset_battery: bool = False,
    ) -> None:
        explicit_task = task_id is not None
        if explicit_task:
            self.task_id = int(max(0, min(4, task_id)))
        batt_saved = None if reset_battery else self._save_battery_state()

        # RC / Waypoint resets spawn in clean hover (T0) unless an autonomous task reset was explicitly requested.
        if not explicit_task and self.control_mode in ("rc", "waypoint"):
            env_tid = 0
        else:
            # env.reset expects task_id in 0..3; T4 FreeEnvelope initializes cleanly from T0 hover (NOT T3 Stall+Fault!)
            env_tid = 0 if self.task_id == 4 else self.task_id
        self.obs_a, _ = self.env.reset(forced_task=env_tid, eval_mode=True)
        self._sensed_fresh = True
        if batt_saved is not None and not self.infinite_battery:
            self._restore_battery_state(batt_saved)
        if self.infinite_battery:
            self._reset_battery()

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
            self.flight_phase = "IDLE"
            self._sync_obs_history_snapshot()
        else:
            self.flight_phase = "FLYING"
            if self.control_mode in ("residual_rl", "classical"):
                if self.task_id == 1 and self.run_mode == "continuous":
                    # Spawn cleanly on the stadium racetrack start point (zero 5.3 m initial jump)
                    p0, _, _, _, _, _ = self._stadium_envelope_point(0.0)
                    self.env.sim.pos[0] = torch.tensor(p0, dtype=torch.float32)
                    self._sync_obs_history_snapshot()
                elif self.task_id == 4:
                    self.env.sim.pos[0] = torch.tensor([0.0, float(self.free_env["target_alt"]), 0.0], dtype=torch.float32)
                    self._sync_obs_history_snapshot()

        self.crash_reason = ""
        self.emergency_killed = False
        self._payload_needs_sanitize = False
        self._low_batt_landing = False
        self._batt_volt_filt = float(self.env.sim.batt_voltage_v[0].item())
        self._low_volt_s = 0.0
        self._t3_auto_fault_fired = False
        self._t3_auto_fault_wing = -1
        self._reset_benchmark_accumulators()

        self.rc_hold_pos = [float(x) for x in self.env.sim.pos[0].tolist()]
        if ground_start:
            self.rc_hold_pos[1] = 0.125
        _, _, yaw0 = quat_to_euler_yxz(self.env.sim.quat)
        self.rc_hold_yaw = float(yaw0[0].item())
        self._waypoint_hold_yaw = self.rc_hold_yaw
        self._free_env_anchor = [0.0, float(self.free_env["target_alt"]), 0.0]
        self._free_env_angle = 0.0
        self.rc.failsafe_forced = False
        self.rc.heartbeat()
        self._rc_prev_submode = self.rc.flight_submode
        self._rc_prev_arm = self.rc.arm_state
        self._rc_prev_failsafe = False
        self._rc_vel_filt = [0.0, 0.0, 0.0]
        self._wp_planner.clear()
        self._rth_planner.clear()
        self.gust_remaining_s = 0.0
        self._sched_gust.zero_()
        self._ctrl_sub_idx = 0
        self._substep_accum = 0.0
        self._power_acc = 0.0
        self._stall_acc = 0.0
        self._custom_goal = None
        self._last_est_priv = None
        self.last_cmd.zero_()
        self.last_base_cmd.zero_()
        self.last_res_action.zero_()
        self.last_goal_pos = [round(float(x), 4) for x in self.env.sim.pos[0].tolist()]
        self.last_goal_speed = 0.0
        self.last_glide_flag = ground_start
        if self.wind_user_override:
            self._restore_user_wind()
        else:
            self._capture_env_wind()
        self.env.sim.mass_scale[0] = self.mass_scale_user
        self.env.sim.aero_scale[0] = self.aero_scale_user
        if 0 <= self.fault_wing <= 3:
            self._apply_fault_state()
        self._reset_base_ctrl()
        self._sync_fast_sim()
        self._ref_path_dirty = True
        self._state_dirty = True

    def _apply_fault_state(self) -> None:
        if 0 <= self.fault_wing <= 3:
            self.env.sim.servo_health[0, self.fault_wing] = float(max(0.0, min(1.0, self.fault_health)))
            self.env.sim.servo_stuck_val[0, self.fault_wing] = float(self.fault_stuck_deg * DEG2RAD)

    # ------------------------------------------------------------------ Continuous Auto Goals & Paths
    @staticmethod
    def _hermite_1d(p0: float, v0: float, p1: float, v1: float, T: float, t: float) -> Tuple[float, float]:
        """Exact C1 cubic Hermite segment returning (p(t), dp/dt(t)) on t in [0, T]."""
        u = max(0.0, min(1.0, t / max(T, 1e-6)))
        u2 = u * u
        u3 = u2 * u
        h00 = 2.0 * u3 - 3.0 * u2 + 1.0
        h10 = u3 - 2.0 * u2 + u
        h01 = -2.0 * u3 + 3.0 * u2
        h11 = u3 - u2
        p = h00 * p0 + h10 * (T * v0) + h01 * p1 + h11 * (T * v1)
        dh00 = 6.0 * u2 - 6.0 * u
        dh10 = 3.0 * u2 - 4.0 * u + 1.0
        dh01 = -6.0 * u2 + 6.0 * u
        dh11 = 3.0 * u2 - 2.0 * u
        v = (dh00 * p0 + dh10 * (T * v0) + dh01 * p1 + dh11 * (T * v1)) / max(T, 1e-6)
        return p, v

    @classmethod
    def _stadium_envelope_point(cls, t_sec: float) -> Tuple[List[float], List[float], float, float, float, float]:
        """C1-continuous 16.08 s Stadium Envelope Racetrack inside visible 3D arena (X in [-4,4], Z in [-8.5,8.5]).

        Exact analytic velocity v(t) == dp/dt(t) across all 6 phases (zero boundary jumps):
          0.00..2.00 s : Hover at [-4.0, 2.2, -2.5]
          2.00..5.50 s : West straight C1 acceleration (-2.5 -> +4.5, v: 0 -> 3.6 m/s, y: 2.2 -> 2.8)
          5.50..8.99 s : North semicircle turn (R = 4.0 m, v = 3.6 m/s, a_lat = 3.24 m/s^2)
          8.99..10.89 s: East straight cruise + unpowered glide (+4.5 -> -4.5, peak 5.4 m/s, y: 2.8 -> 2.1)
          10.89..14.82 s: South semicircle turn (R = 4.0 m, v = 3.2 m/s, a_lat = 2.56 m/s^2)
          14.82..16.07 s: West straight C1 deceleration (-4.5 -> -2.5, v: 3.2 -> 0 m/s)
        Returns: (pos, vel, yaw, speed, glide_flag, use_pos_ctrl).
        """
        R = 4.0
        z_s, z_n, z_hov = -4.5, 4.5, -2.5
        v_n, v_s = 3.6, 3.2
        t0 = 2.0
        t1 = t0 + 3.5
        t2 = t1 + math.pi * R / v_n
        t3 = t2 + 1.9
        t4 = t3 + math.pi * R / v_s
        T = t4 + 1.25
        tau = t_sec % T

        if tau < t0:
            return [-R, 2.2, z_hov], [0.0, 0.0, 0.0], 0.0, 0.0, 0.0, 1.0
        if tau < t1:
            dt_seg = t1 - t0
            t_loc = tau - t0
            z, vz = cls._hermite_1d(z_hov, 0.0, z_n, v_n, dt_seg, t_loc)
            y, vy = cls._hermite_1d(2.2, 0.0, 2.8, 0.0, dt_seg, t_loc)
            return [-R, y, z], [0.0, vy, vz], 0.0, abs(vz), 0.0, 1.0
        if tau < t2:
            dt_seg = t2 - t1
            u = (tau - t1) / dt_seg
            ang = math.pi * (1.0 - u)
            omega = -math.pi / dt_seg
            x = R * math.cos(ang)
            z = z_n + R * math.sin(ang)
            vx = -R * math.sin(ang) * omega
            vz = R * math.cos(ang) * omega
            return [x, 2.8, z], [vx, 0.0, vz], math.atan2(vx, vz), v_n, 0.0, 1.0
        if tau < t3:
            dt_seg = t3 - t2
            t_loc = tau - t2
            z, vz = cls._hermite_1d(z_n, -v_n, z_s, -v_s, dt_seg, t_loc)
            y, vy = cls._hermite_1d(2.8, 0.0, 2.1, 0.0, dt_seg, t_loc)
            u = t_loc / dt_seg
            gf = 1.0 if (0.18 <= u <= 0.84) else 0.0
            return [R, y, z], [0.0, vy, vz], math.pi, abs(vz), gf, 1.0
        if tau < t4:
            dt_seg = t4 - t3
            t_loc = tau - t3
            u = t_loc / dt_seg
            ang = -math.pi * u
            omega = -math.pi / dt_seg
            x = R * math.cos(ang)
            z = z_s + R * math.sin(ang)
            y, vy = cls._hermite_1d(2.1, 0.0, 2.2, 0.0, dt_seg, t_loc)
            vx = -R * math.sin(ang) * omega
            vz = R * math.cos(ang) * omega
            return [x, y, z], [vx, vy, vz], math.atan2(vx, vz), v_s, 0.0, 1.0
        dt_seg = T - t4
        t_loc = tau - t4
        z, vz = cls._hermite_1d(z_s, v_s, z_hov, 0.0, dt_seg, t_loc)
        return [-R, 2.2, z], [0.0, 0.0, vz], 0.0, abs(vz), 0.0, 1.0

    def _compute_auto_goal(self, t_sec: float) -> FlightGoal:
        """Compute FlightGoal for autonomous tasks T0..T4 (continuous loop or exact timed benchmark)."""
        dev = self.device
        # Exact paper benchmark for T0..T3 in Timed Benchmark mode
        if self.run_mode == "timed" and self.task_id <= 3:
            return self.env._compute_goal()

        if self.task_id == 0 or self.task_id == 3:
            # Continuous hover at [0, 2.0, 0]
            return FlightGoal(
                target_pos=torch.tensor([[0.0, 2.0, 0.0]], dtype=torch.float32, device=dev),
                target_vel=torch.zeros((1, 3), dtype=torch.float32, device=dev),
                target_yaw=torch.zeros((1,), dtype=torch.float32, device=dev),
                target_speed=torch.zeros((1,), dtype=torch.float32, device=dev),
                glide_flag=torch.zeros((1,), dtype=torch.float32, device=dev),
                use_pos_ctrl=torch.ones((1,), dtype=torch.float32, device=dev),
                lookahead_pos=torch.tensor([[0.0, 2.0, 0.0]], dtype=torch.float32, device=dev),
            )

        if self.task_id == 1:
            # Continuous closed-loop Stadium Envelope Racetrack (exact 0.35 s lookahead)
            p, v, yaw, spd, gf, up = self._stadium_envelope_point(t_sec)
            p_la, _, _, _, _, _ = self._stadium_envelope_point(t_sec + LOOKAHEAD_DT_DEFAULT)
            return FlightGoal(
                target_pos=torch.tensor([p], dtype=torch.float32, device=dev),
                target_vel=torch.tensor([v], dtype=torch.float32, device=dev),
                target_yaw=torch.tensor([yaw], dtype=torch.float32, device=dev),
                target_speed=torch.tensor([spd], dtype=torch.float32, device=dev),
                glide_flag=torch.tensor([gf], dtype=torch.float32, device=dev),
                use_pos_ctrl=torch.tensor([up], dtype=torch.float32, device=dev),
                lookahead_pos=torch.tensor([p_la], dtype=torch.float32, device=dev),
            )

        if self.task_id == 2:
            # Infinite smooth 3D Lissajous Figure-8 (identical to env T2, unbounded time!)
            return self.env._compute_goal()

        # T4: Free Envelope interactive speed / altitude / glide command
        spd = float(self.free_env["target_speed"])
        alt = float(self.free_env["target_alt"])
        glide = bool(self.free_env["glide"])
        if spd < 0.30 and not glide:
            yaw = float(self.free_env["target_yaw_deg"]) * DEG2RAD
            pos_t = [self._free_env_anchor[0], alt, self._free_env_anchor[2]]
            return FlightGoal(
                target_pos=torch.tensor([pos_t], dtype=torch.float32, device=dev),
                target_vel=torch.zeros((1, 3), dtype=torch.float32, device=dev),
                target_yaw=torch.tensor([yaw], dtype=torch.float32, device=dev),
                target_speed=torch.zeros((1,), dtype=torch.float32, device=dev),
                glide_flag=torch.zeros((1,), dtype=torch.float32, device=dev),
                use_pos_ctrl=torch.ones((1,), dtype=torch.float32, device=dev),
                lookahead_pos=torch.tensor([pos_t], dtype=torch.float32, device=dev),
            )
        # Bounded circular flight of radius R=6.0 m tangent to origin [0, alt, 0] (incremental angle: zero speed-slider teleport)
        eff_spd = max(spd, 5.2 if glide else 0.5)
        R = 6.0
        omega = eff_spd / R
        ang = self._free_env_angle
        ang_la = ang + omega * LOOKAHEAD_DT_DEFAULT
        x, z = R * (math.cos(ang) - 1.0), R * math.sin(ang)
        vx, vz = -R * omega * math.sin(ang), R * omega * math.cos(ang)
        yaw = math.atan2(vx, vz)
        return FlightGoal(
            target_pos=torch.tensor([[x, alt, z]], dtype=torch.float32, device=dev),
            target_vel=torch.tensor([[vx, 0.0, vz]], dtype=torch.float32, device=dev),
            target_yaw=torch.tensor([yaw], dtype=torch.float32, device=dev),
            target_speed=torch.tensor([eff_spd], dtype=torch.float32, device=dev),
            glide_flag=torch.tensor([1.0 if glide else 0.0], dtype=torch.float32, device=dev),
            use_pos_ctrl=torch.ones((1,), dtype=torch.float32, device=dev),
            lookahead_pos=torch.tensor([[R * (math.cos(ang_la) - 1.0), alt, R * math.sin(ang_la)]], dtype=torch.float32, device=dev),
        )

    def _build_reference_path(self) -> List[List[float]]:
        """Build 3D reference path points for rendering in Three.js."""
        pts: List[List[float]] = []
        if self.control_mode == "waypoint":
            if not self._wp_planner.is_active:
                self._replan_waypoint_trajectory()
            pts = self._wp_planner.sample_reference_path()
            if not pts:
                p0 = [round(float(x), 3) for x in self.env.sim.pos[0].tolist()]
                pts = [p0, list(self.active_waypoint)]
        elif self.control_mode in ("residual_rl", "classical"):
            if self.task_id == 2:
                for k in range(96):
                    ang = 2.0 * math.pi * k / 95.0
                    pts.append([
                        round(2.4 * math.sin(2.0 * ang), 3),
                        round(2.0 + 0.40 * math.sin(ang), 3),
                        round(3.6 * math.sin(ang), 3),
                    ])
            elif self.task_id == 1:
                if self.run_mode == "continuous":
                    t_loop = 2.0 + 3.5 + math.pi * 4.0 / 3.6 + 1.9 + math.pi * 4.0 / 3.2 + 1.25
                    for k in range(97):
                        p, _, _, _, _, _ = self._stadium_envelope_point(t_loop * k / 96.0)
                        pts.append([round(p[0], 3), round(p[1], 3), round(p[2], 3)])
                else:
                    for k in range(40):
                        z = k * 1.0
                        y = 2.5 if z < 20.0 else max(1.5, 2.5 - 0.06 * (z - 20.0))
                        pts.append([0.0, round(y, 3), round(z, 3)])
            elif self.task_id == 4:
                spd = float(self.free_env["target_speed"])
                alt = float(self.free_env["target_alt"])
                if spd >= 0.30 or bool(self.free_env["glide"]):
                    for k in range(65):
                        ang = 2.0 * math.pi * k / 64.0
                        pts.append([round(6.0 * (math.cos(ang) - 1.0), 3), round(alt, 3), round(6.0 * math.sin(ang), 3)])
                else:
                    ax, az = self._free_env_anchor[0], self._free_env_anchor[2]
                    for k in range(41):
                        ang = 2.0 * math.pi * k / 40.0
                        pts.append([round(ax + 0.6 * math.cos(ang), 3), round(alt, 3), round(az + 0.6 * math.sin(ang), 3)])
            elif self.task_id in (0, 3):
                for k in range(41):
                    ang = 2.0 * math.pi * k / 40.0
                    pts.append([round(0.6 * math.cos(ang), 3), 2.0, round(0.6 * math.sin(ang), 3)])
        return pts

    # ------------------------------------------------------------------ Flight lifecycle transitions
    def _set_rc_alpha_pwm(self, alpha: float) -> None:
        self.rc.pwm[5] = 1000 if alpha < 0.25 else (1500 if alpha < 0.75 else 2000)

    def _set_rc_arm_pwm(self, state: str) -> None:
        self.rc.pwm[7] = 1000 if state == "kill" else (2000 if state == "rth" else 1500)

    def _ensure_battery_ready_for_flight(self) -> None:
        """Auto-swap depleted 2S LiPo on explicit takeoff/recovery so craft never bounces TAKEOFF->LANDING->IDLE."""
        if self.infinite_battery:
            return
        sim = self.env.sim
        soc = float(sim.batt_soc[0].item())
        volt = float(sim.batt_voltage_v[0].item())
        if soc <= 0.05 or (soc <= 0.12 and volt <= 6.60):
            self._reset_battery()
        else:
            # Re-seed BMS voltage filter from current OCV/bus voltage so takeoff starts with clean debounce state
            self._batt_volt_filt = max(volt, 6.60 + 1.75 * soc - 0.15)
            self._low_volt_s = 0.0

    def _arm_rc_for_flight(self, *, ensure_hover_authority: bool = False) -> None:
        """Clear RC CH8 kill/rth locks and forced failsafe on explicit takeoff/reset/abort commands."""
        if self.rc.arm_state != "armed":
            self._set_rc_arm_pwm("armed")
            self._rc_prev_arm = "armed"
        if ensure_hover_authority:
            if self.rc.flight_submode == "glide":
                self.rc.pwm[4] = 1000  # pos_hold: avoid 0 Hz motor cut at 0 m/s right after takeoff
                self._rc_prev_submode = "pos_hold"
            elif self.rc.flight_submode == "stabilize" and self.rc.throttle_unit < 0.70:
                self.rc.pwm[2] = 1720  # ~72% hover throttle (~11.9 Hz) so stabilize handoff doesn't drop
        self.rc.failsafe_forced = False
        self.rc.heartbeat()
        self._rc_prev_failsafe = False

    def _handle_flight_action(self, action: str) -> None:
        sim = self.env.sim
        self._state_dirty = True
        if action == "takeoff":
            was_manual = (self.control_mode == "manual")
            on_ground = bool(sim.last_on_ground[0].item()) or float(sim.pos[0, 1].item()) <= 0.28
            # Guard against yanking an already airborne FLYING craft down to 2.0 m,
            # while still allowing takeoff when resting on the ground (e.g. RC stabilize throttle=0) or tethered.
            if (
                not was_manual
                and self.free_flight
                and not self.emergency_killed
                and self.flight_phase == "FLYING"
                and not on_ground
            ):
                return
            self.free_flight = True
            if was_manual:
                self.control_mode = "residual_rl" if (self.policy_loaded and self.alpha_rl > 1e-6) else "classical"
                self.env.task_id[0] = 0 if self.task_id == 4 else self.task_id
                if self.task_id != 3:
                    self._clear_t3_auto_fault_if_needed()
                self._reset_base_ctrl()
                self._restore_user_wind()
                self._sync_obs_history_snapshot()
            if self.flight_phase == "CRASHED":
                self.reset(task_id=self.task_id if self.control_mode not in ("rc", "waypoint") else None, ground_start=True, reset_battery=False)
            self._ensure_battery_ready_for_flight()
            if self.control_mode == "rc":
                self._arm_rc_for_flight(ensure_hover_authority=True)
            self._rth_planner.clear()
            self.emergency_killed = False
            self._low_batt_landing = False
            if self.flight_phase == "IDLE" or on_ground:
                self._reset_base_ctrl()
                self.env.prev_res_action.zero_()
                self._sync_obs_history_snapshot()
            self._takeoff_target_y = max(1.8, float(self.free_env["target_alt"]) if self.task_id == 4 else 2.0)
            self._land_anchor = [float(sim.pos[0, 0]), self._takeoff_target_y, float(sim.pos[0, 2])]
            _, _, y_now = quat_to_euler_yxz(sim.quat)
            self._land_yaw = float(y_now[0].item())
            self.flight_phase = "TAKEOFF"
            self.crash_reason = ""
            self.running = True
            self._ctrl_sub_idx = 0
            self._substep_accum = 0.0
        elif action == "land":
            if self.free_flight and self.flight_phase not in ("IDLE", "CRASHED") and not self.emergency_killed:
                self._land_anchor = [float(sim.pos[0, 0]), float(sim.pos[0, 1]), float(sim.pos[0, 2])]
                _, _, y_now = quat_to_euler_yxz(sim.quat)
                self._land_yaw = float(y_now[0].item())
                self.flight_phase = "LANDING"
                self.running = True
                self._ctrl_sub_idx = 0
        elif action == "rth":
            if self.free_flight and self.flight_phase not in ("IDLE", "CRASHED") and not self.emergency_killed:
                self.flight_phase = "RTH"
                self._replan_rth_trajectory()
                self.running = True
                self._ctrl_sub_idx = 0
        elif action == "reset_air" or action == "recover_crash":
            self._ensure_battery_ready_for_flight()
            if self.control_mode != "manual":
                self.free_flight = True
            self.reset(
                task_id=self.task_id if self.control_mode not in ("rc", "waypoint") else None,
                ground_start=False,
                reset_battery=False,
            )
            if self.control_mode == "rc":
                self._arm_rc_for_flight(ensure_hover_authority=True)
            self.running = True
        elif action == "reset_ground":
            self.reset(
                task_id=self.task_id if self.control_mode not in ("rc", "waypoint") else None,
                ground_start=True,
                reset_battery=False,
            )
            self.running = True
        elif action == "emergency_kill":
            self.emergency_killed = True
            # Always mirror KILL onto CH8 & _rc_prev_arm so subsequent RC re-arm latches current pose cleanly
            self._set_rc_arm_pwm("kill")
            self._rc_prev_arm = "kill"
            self._rth_planner.clear()
            sim.f_act[0] = 0.0
            self._patch_fast_sim()
            on_gnd = bool(sim.last_on_ground[0].item()) or float(sim.pos[0, 1].item()) <= 0.18
            if on_gnd:
                self.flight_phase = "IDLE"
            elif self.flight_phase != "CRASHED":
                # Stay in FLYING so gravity free-fall & impact crash detection remain active
                self.flight_phase = "FLYING"
            self._ctrl_sub_idx = 0
        elif action == "abort_hold":
            if self.flight_phase in ("TAKEOFF", "LANDING", "RTH"):
                self._rth_planner.clear()
                self.flight_phase = "FLYING"
                self._low_batt_landing = False
                if self.control_mode == "rc":
                    if self.rc.arm_state == "rth":
                        self._set_rc_arm_pwm("armed")
                        self._rc_prev_arm = "armed"
                    self._latch_rc_hold()
                self.running = True
                self._ctrl_sub_idx = 0

    # ------------------------------------------------------------------ Message handler
    def handle_message(self, msg: Dict[str, Any], *, defer_policy_io: bool = False) -> Optional[str]:
        mtype = msg.get("type", "")
        sim = self.env.sim
        self._state_dirty = True
        deferred_pid: Optional[str] = None

        if mtype == "set_params":
            if "running" in msg:
                self.running = bool(msg["running"])
            if "include_strips" in msg:
                self.include_strips = bool(msg["include_strips"])
            if "delta_session" in msg:
                self.delta_session = bool(msg["delta_session"])
                self._last_sent_session_sig = None
            if "stream_hz" in msg:
                raw_hz = int(_safe_float(msg["stream_hz"], float(self.stream_hz), 50.0, 100.0))
                new_hz = 100 if raw_hz >= 75 else 50
                if new_hz != self.stream_hz:
                    self.stream_hz = new_hz
                    self._substep_accum = 0.0
            if "slow_mo" in msg:
                new_ts = 0.25 if bool(msg["slow_mo"]) else 1.0
                if abs(new_ts - self.time_scale) > 1e-9:
                    self.time_scale = new_ts
                    self._substep_accum = 0.0
            if "time_scale" in msg:
                new_ts = _safe_float(msg["time_scale"], self.time_scale, 0.05, 2.0)
                if abs(new_ts - self.time_scale) > 1e-9:
                    self.time_scale = new_ts
                    self._substep_accum = 0.0
            if "infinite_battery" in msg:
                self.infinite_battery = bool(msg["infinite_battery"])
                if self.infinite_battery:
                    self._reset_battery()
            if "run_mode" in msg and msg["run_mode"] in ("continuous", "timed"):
                new_rm = str(msg["run_mode"])
                if new_rm != self.run_mode:
                    self.run_mode = new_rm
                    self._ref_path_dirty = True
                    self._reset_benchmark_accumulators()
                    if new_rm == "timed":
                        if self.control_mode in ("manual", "rc", "waypoint"):
                            was_man = (self.control_mode == "manual")
                            self.control_mode = "residual_rl" if (self.policy_loaded and self.alpha_rl > 1e-6) else "classical"
                            if was_man:
                                self._restore_user_wind()
                        self.free_flight = True
                        self.reset(task_id=min(3, self.task_id), ground_start=False, reset_battery=True)
                        self.running = True
            if "benchmark_duration_s" in msg:
                self.benchmark_duration_s = _safe_float(msg["benchmark_duration_s"], self.benchmark_duration_s, 5.0, 120.0)
            if "free_env" in msg and isinstance(msg["free_env"], dict):
                fe = msg["free_env"]
                prev_moving = float(self.free_env["target_speed"]) >= 0.30 or bool(self.free_env["glide"])
                if "target_speed" in fe:
                    self.free_env["target_speed"] = _safe_float(fe["target_speed"], self.free_env["target_speed"], 0.0, 6.5)
                if "target_alt" in fe:
                    self.free_env["target_alt"] = _safe_float(fe["target_alt"], self.free_env["target_alt"], 0.8, 6.0)
                if "target_yaw_deg" in fe:
                    self.free_env["target_yaw_deg"] = _safe_float(fe["target_yaw_deg"], self.free_env["target_yaw_deg"], -180.0, 180.0)
                if "glide" in fe:
                    self.free_env["glide"] = bool(fe["glide"])
                now_moving = float(self.free_env["target_speed"]) >= 0.30 or bool(self.free_env["glide"])
                if prev_moving and not now_moving:
                    # Anchor cleanly at current horizontal craft position when decelerating to hover
                    self._free_env_anchor = [
                        float(sim.pos[0, 0].item()),
                        float(self.free_env["target_alt"]),
                        float(sim.pos[0, 2].item()),
                    ]
                elif not prev_moving and now_moving:
                    # Sync orbit angle smoothly to nearest point on the circle
                    cx = float(sim.pos[0, 0].item()) + 6.0
                    cz = float(sim.pos[0, 2].item())
                    self._free_env_angle = math.atan2(cz, cx)
                self._ref_path_dirty = True

            # Accept both new clean primary modes ("auto"/"wind_tunnel") and legacy modes
            raw_mode = msg.get("primary_mode") or msg.get("control_mode")
            explicit_classical_req = (raw_mode == "classical")
            if raw_mode in ("auto", "wind_tunnel", "manual", "classical", "residual_rl", "rc", "waypoint"):
                if raw_mode == "auto":
                    new_mode = "residual_rl" if (self.policy_loaded and self.alpha_rl > 1e-6) else "classical"
                elif raw_mode == "wind_tunnel":
                    new_mode = "manual"
                else:
                    new_mode = str(raw_mode)

                if new_mode != self.control_mode:
                    prev_mode = self.control_mode
                    self.control_mode = new_mode
                    self.free_flight = (new_mode != "manual")
                    self._ref_path_dirty = True
                    self._ctrl_sub_idx = 0
                    self._custom_goal = None
                    if prev_mode == "manual" and new_mode != "manual":
                        self._reset_base_ctrl()
                        self._restore_user_wind()
                        self._sync_obs_history_snapshot()
                        if self.flight_phase == "IDLE":
                            self.flight_phase = "FLYING"
                    if new_mode in ("residual_rl", "classical"):
                        # Re-sync env.task_id so T2 Lissajous / T0..T3 goals work cleanly after RC/Waypoint resets
                        self.env.task_id[0] = 0 if self.task_id == 4 else self.task_id
                        if self.task_id != 3:
                            self._clear_t3_auto_fault_if_needed()
                    else:
                        self._clear_t3_auto_fault_if_needed()
                    if new_mode == "rc":
                        self._latch_rc_hold()
                        self.rc.heartbeat()
                        if self.emergency_killed:
                            self._set_rc_arm_pwm("kill")
                        self._rc_prev_submode = self.rc.flight_submode
                        self._rc_prev_arm = self.rc.arm_state
                        self._rc_prev_failsafe = self.rc.is_failsafe
                        # Initialize CH6 baseline to current alpha_rl so an explicit first switch takes effect immediately
                        self._set_rc_alpha_pwm(self.alpha_rl)
                        self._rc_last_virt_alpha = self.alpha_rl
                    elif new_mode == "waypoint":
                        self._replan_waypoint_trajectory()
                    if (
                        new_mode in ("residual_rl", "rc", "waypoint")
                        and not self.policy_loaded
                        and not self._user_selected_classical
                    ):
                        if defer_policy_io:
                            deferred_pid = "__auto__"
                        else:
                            self._refresh_policy_catalog(auto_select=True)

            if "free_flight" in msg:
                new_ff = bool(msg["free_flight"])
                if self.control_mode == "manual" and new_ff and not self.free_flight:
                    # Untethering wind tunnel: restore user atmosphere instead of leaking laminar tunnel wind
                    self._restore_user_wind()
                self.free_flight = new_ff
            if "alpha_rl" in msg:
                self.alpha_rl = _safe_float(msg["alpha_rl"], self.alpha_rl, 0.0, 1.0)
                self.env.alpha_rl = self.alpha_rl
                self._set_rc_alpha_pwm(self.alpha_rl)
                # Do NOT overwrite _rc_last_virt_alpha: keep tracking virtual RC CH6 switch independently
                # so steady 30Hz virtual ticks sending unchanged alpha_switch never clobber slider edits.
                if not explicit_classical_req:
                    if self.control_mode == "classical" and self.alpha_rl > 1e-6 and self.policy_loaded:
                        self.control_mode = "residual_rl"
                    elif self.control_mode == "residual_rl" and self.alpha_rl <= 1e-6:
                        self.control_mode = "classical"
            if "mass_scale" in msg:
                self.mass_scale_user = _safe_float(msg["mass_scale"], self.mass_scale_user, 0.70, 1.40)
                sim.mass_scale[0] = self.mass_scale_user
            if "aero_scale" in msg:
                self.aero_scale_user = _safe_float(msg["aero_scale"], self.aero_scale_user, 0.70, 1.40)
                sim.aero_scale[0] = self.aero_scale_user
            if "turb_sigma" in msg:
                self.turb_sigma = _safe_float(msg["turb_sigma"], self.turb_sigma, 0.0, 3.0)
                self.wind_user_override = True
                if self.control_mode != "manual":
                    sim.set_wind(turb_sigma=torch.tensor([self.turb_sigma]))
            if "wind_base" in msg and isinstance(msg["wind_base"], list) and len(msg["wind_base"]) == 3:
                self.wind_base_vec = [
                    _safe_float(msg["wind_base"][i], self.wind_base_vec[i], -5.0, 5.0)
                    for i in range(3)
                ]
                self.wind_user_override = True
                if self.control_mode != "manual":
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

        elif mtype == "select_policy":
            pid = str(msg.get("policy_id", "classical"))
            self._select_policy_by_id(pid)

        elif mtype == "refresh_policies":
            self._refresh_policy_catalog(auto_select=False, force_refresh=True)

        elif mtype == "reset_all_disturbances":
            self.gust_remaining_s = 0.0
            self.gust_vector = [0.0, 0.0, 0.0]
            self._sched_gust.zero_()
            sim.wind_gust[:] = 0.0
            self.mass_scale_user = 1.0
            self.aero_scale_user = 1.0
            sim.mass_scale[0] = 1.0
            sim.aero_scale[0] = 1.0
            self.fault_wing = -1
            self.fault_health = 1.0
            self.fault_stuck_deg = 0.0
            sim.servo_health[:] = 1.0
            sim.servo_stuck_val[:] = 0.0
            self.wind_user_override = False
            self._t3_auto_fault_wing = -1
            self._t3_auto_fault_fired = False
            self.wind_base_vec, self.turb_sigma = _default_wind_for_task(self.task_id)
            if self.control_mode != "manual":
                self._restore_user_wind()

        elif mtype == "flight_action":
            self._handle_flight_action(str(msg.get("action", "")))

        elif mtype == "start_benchmark":
            dur = _safe_float(msg.get("duration_s", self.benchmark_duration_s), 10.0, 5.0, 120.0)
            tid = int(round(_safe_float(msg.get("task_id", min(3, self.task_id)), float(min(3, self.task_id)), 0.0, 3.0)))
            self.run_mode = "timed"
            self.benchmark_duration_s = dur
            if self.control_mode in ("manual", "rc", "waypoint"):
                was_man = (self.control_mode == "manual")
                self.control_mode = "residual_rl" if (self.policy_loaded and self.alpha_rl > 1e-6) else "classical"
                if was_man:
                    self._restore_user_wind()
            self.free_flight = True
            self.reset(task_id=tid, ground_start=False, reset_battery=True)
            self.running = True

        elif mtype == "reset_wind":
            self.wind_user_override = False
            self.wind_base_vec, self.turb_sigma = _default_wind_for_task(self.task_id)
            if self.control_mode != "manual":
                self._restore_user_wind()

        elif mtype == "set_manual_preset":
            preset_name = str(msg.get("preset", "cruise"))
            if preset_name in MANUAL_PRESETS:
                self.manual_cmd.update(MANUAL_PRESETS[preset_name])
                if self.control_mode != "manual":
                    self.control_mode = "manual"
                    self.free_flight = False
                    self._clear_t3_auto_fault_if_needed()
                    self._ref_path_dirty = True
                    self._ctrl_sub_idx = 0
                    self._custom_goal = None
                if self.flight_phase == "CRASHED":
                    self.flight_phase = "FLYING"
                    self.crash_reason = ""
                self.running = True

        elif mtype == "rc_input":
            prev_arm = self.rc.arm_state
            prev_sub = self.rc.flight_submode
            in_rc = (self.control_mode == "rc")
            if "sbus_hex" in msg:
                raw = bytes.fromhex(str(msg["sbus_hex"]))
                pwms, _, fs = decode_sbus_frame(raw)
                self.rc.update_from_pwm(pwms, source="sbus", failsafe_flag=fs)
                if in_rc:
                    self.alpha_rl = self.rc.alpha_rl_switch
                    self._rc_last_virt_alpha = self.alpha_rl
            elif "crsf_hex" in msg:
                raw = bytes.fromhex(str(msg["crsf_hex"]))
                pwms = decode_crsf_rc_frame(raw)
                self.rc.update_from_pwm(pwms, source="crsf", failsafe_flag=False)
                if in_rc:
                    self.alpha_rl = self.rc.alpha_rl_switch
                    self._rc_last_virt_alpha = self.alpha_rl
            elif "pwm" in msg and isinstance(msg["pwm"], list):
                self.rc.update_from_pwm([int(x) for x in msg["pwm"]], source=str(msg.get("source", "hil")))
                if in_rc:
                    self.alpha_rl = self.rc.alpha_rl_switch
                    self._rc_last_virt_alpha = self.alpha_rl
            else:
                src = str(msg.get("source", "virtual"))
                # Protect active hardware SBUS/CRSF/HIL link from 30 Hz virtual cockpit background ticks
                hw_link_alive = (
                    self.rc.source in ("sbus", "crsf", "hil")
                    and (time.monotonic() - self.rc.last_rx_time) < self.rc.failsafe_timeout_s
                )
                if hw_link_alive and src in ("virtual", "keyboard", "gamepad") and not bool(msg.get("force_virtual", False)):
                    return deferred_pid

                alpha_explicit = bool(msg.get("alpha_switch_explicit", False))
                if "alpha_switch" in msg:
                    incoming_a = _safe_float(msg["alpha_switch"], self.alpha_rl, 0.0, 1.0)
                    if alpha_explicit:
                        self._rc_last_virt_alpha = incoming_a
                        if in_rc:
                            self.alpha_rl = incoming_a
                            self.env.alpha_rl = incoming_a
                    else:
                        if self._rc_last_virt_alpha is None:
                            self._rc_last_virt_alpha = self.alpha_rl
                        if abs(incoming_a - self._rc_last_virt_alpha) > 1e-4:
                            self._rc_last_virt_alpha = incoming_a
                            if in_rc:
                                self.alpha_rl = incoming_a
                                self.env.alpha_rl = incoming_a
                self.rc.update_from_normalized(
                    roll=_safe_float(msg.get("roll", 0.0), 0.0, -1.0, 1.0),
                    pitch=_safe_float(msg.get("pitch", 0.0), 0.0, -1.0, 1.0),
                    throttle=_safe_float(msg.get("throttle", 0.5), 0.5, 0.0, 1.0),
                    yaw=_safe_float(msg.get("yaw", 0.0), 0.0, -1.0, 1.0),
                    flight_mode=msg.get("flight_mode", self.rc.flight_submode),
                    alpha_switch=self.alpha_rl,
                    dphi_deg=_safe_float(msg.get("dphi_deg", self.rc.dphi_knob_deg), self.rc.dphi_knob_deg, 0.0, 180.0),
                    arm_state=msg.get("arm_state", self.rc.arm_state),
                    source=src,
                )
            if in_rc and (self.rc.arm_state != prev_arm or self.rc.flight_submode != prev_sub):
                # Trigger immediate control recompute on next tick (0-latency CH8 KILL / submode switch)
                self._ctrl_sub_idx = 0
            if in_rc and prev_arm == "rth" and self.rc.arm_state == "armed":
                if self.flight_phase in ("RTH", "LANDING") and not self._low_batt_landing:
                    self._rth_planner.clear()
                    self.flight_phase = "FLYING"
                    self._latch_rc_hold()
            if in_rc and prev_arm == "kill" and self.rc.arm_state in ("armed", "rth"):
                self.emergency_killed = False
                if self.rc.arm_state == "armed":
                    if self.flight_phase == "IDLE":
                        if self.rc.flight_submode == "pos_hold":
                            self._handle_flight_action("takeoff")
                        else:
                            self._ensure_battery_ready_for_flight()
                            self._reset_base_ctrl()
                            self.env.prev_res_action.zero_()
                            self.flight_phase = "FLYING"
                            self.running = True
                            self._ctrl_sub_idx = 0
                    else:
                        # Airborne re-arm: latch current pose so aircraft does not lunge to pre-kill hold point
                        self._latch_rc_hold()
                        self.flight_phase = "FLYING"
                        self._ctrl_sub_idx = 0
                elif self.rc.arm_state == "rth" and self.flight_phase != "IDLE":
                    self._replan_rth_trajectory()
                    self.flight_phase = "FLYING"
                    self._ctrl_sub_idx = 0
            # Direct RC throttle liftoff from ground IDLE (stick / W key / gamepad) when armed & link healthy
            if (
                in_rc
                and self.flight_phase == "IDLE"
                and not self.emergency_killed
                and self.rc.arm_state == "armed"
                and not self.rc.is_failsafe
            ):
                if self.rc.flight_submode == "pos_hold" and self.rc.throttle_unit > 0.62:
                    self._handle_flight_action("takeoff")
                elif self.rc.flight_submode == "stabilize" and self.rc.throttle_unit > 0.56:
                    self._ensure_battery_ready_for_flight()
                    self._reset_base_ctrl()
                    self.env.prev_res_action.zero_()
                    self.flight_phase = "FLYING"
                    self.running = True
                    self._ctrl_sub_idx = 0

        elif mtype == "rc_heartbeat":
            self.rc.heartbeat()

        elif mtype == "trigger_failsafe":
            active = bool(msg.get("active", True))
            self.rc.failsafe_forced = active
            self._ctrl_sub_idx = 0
            if not active:
                self.rc.heartbeat()

        elif mtype == "set_waypoint":
            pos = msg.get("pos")
            if isinstance(pos, list) and len(pos) == 3:
                try:
                    raw_coords = [float(pos[0]), float(pos[1]), float(pos[2])]
                except (TypeError, ValueError):
                    raw_coords = []
                if len(raw_coords) != 3 or not all(math.isfinite(c) for c in raw_coords):
                    return
                wp = [
                    max(-20.0, min(20.0, raw_coords[0])),
                    max(0.5, min(9.0, raw_coords[1])),
                    max(-20.0, min(20.0, raw_coords[2])),
                ]
                self.active_waypoint = wp
                if bool(msg.get("append", False)):
                    # Skip near-duplicate consecutive waypoints (<0.15 m) so patrol spline stays valid
                    if not self.waypoints or math.dist(self.waypoints[-1], wp) > 0.15:
                        self.waypoints.append(wp)
                    self.waypoint_patrol = len(self.waypoints) >= 2
                else:
                    self.waypoint_patrol = False
                if self.control_mode == "manual":
                    self._reset_base_ctrl()
                    self._restore_user_wind()
                    self._sync_obs_history_snapshot()
                if self.control_mode != "waypoint":
                    self.control_mode = "waypoint"
                    self.free_flight = True
                    self._clear_t3_auto_fault_if_needed()
                if self.flight_phase == "CRASHED":
                    self.reset(task_id=None, ground_start=False, reset_battery=False)
                elif self.flight_phase == "IDLE":
                    self._handle_flight_action("takeoff")
                elif self.flight_phase in ("LANDING", "RTH") and not self._low_batt_landing:
                    self.flight_phase = "FLYING"
                self.running = True
                self._replan_waypoint_trajectory()
                self._ctrl_sub_idx = 0
                self._custom_goal = None
                self._ref_path_dirty = True

        elif mtype == "set_patrol":
            self.waypoint_patrol = bool(msg.get("enabled", True))
            if self.waypoint_patrol and len(self.waypoints) > 0:
                if self.control_mode == "manual":
                    self._reset_base_ctrl()
                    self._restore_user_wind()
                    self._sync_obs_history_snapshot()
                self.control_mode = "waypoint"
                self.free_flight = True
                self._clear_t3_auto_fault_if_needed()
                self.waypoint_idx = 0
                self.active_waypoint = list(self.waypoints[0])
                if self.flight_phase == "CRASHED":
                    self.reset(task_id=None, ground_start=False, reset_battery=False)
                elif self.flight_phase == "IDLE":
                    self._handle_flight_action("takeoff")
                elif self.flight_phase in ("LANDING", "RTH") and not self._low_batt_landing:
                    self.flight_phase = "FLYING"
                self.running = True
                self._replan_waypoint_trajectory()
                self._ctrl_sub_idx = 0
                self._custom_goal = None
            elif self.control_mode == "waypoint":
                self._replan_waypoint_trajectory()
            self._ref_path_dirty = True

        elif mtype == "clear_waypoints":
            self.waypoints = []
            self.waypoint_idx = 0
            self.waypoint_patrol = False
            # Hold current position instead of resuming flight to deleted active_waypoint
            cur_p = sim.pos[0].tolist()
            self.active_waypoint = [
                _safe_float(cur_p[0], 0.0, -20.0, 20.0),
                _safe_float(cur_p[1], 2.0, 0.5, 9.0),
                _safe_float(cur_p[2], 0.0, -20.0, 20.0),
            ]
            self._wp_planner.clear()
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
            if self.control_mode == "waypoint":
                self._replan_waypoint_trajectory()
            self._ref_path_dirty = True

        elif mtype == "delete_waypoint":
            idx = int(msg.get("index", -1))
            if 0 <= idx < len(self.waypoints):
                self.waypoints.pop(idx)
                if len(self.waypoints) == 0:
                    self.waypoint_idx = 0
                    self.waypoint_patrol = False
                    cur_p = sim.pos[0].tolist()
                    self.active_waypoint = [
                        _safe_float(cur_p[0], 0.0, -20.0, 20.0),
                        _safe_float(cur_p[1], 2.0, 0.5, 9.0),
                        _safe_float(cur_p[2], 0.0, -20.0, 20.0),
                    ]
                    self._wp_planner.clear()
                else:
                    if idx < self.waypoint_idx:
                        self.waypoint_idx -= 1
                    self.waypoint_idx = self.waypoint_idx % len(self.waypoints)
                    if self.waypoint_patrol:
                        self.active_waypoint = list(self.waypoints[self.waypoint_idx])
                if self.control_mode == "waypoint":
                    self._replan_waypoint_trajectory()
                self._ref_path_dirty = True

        elif mtype == "goto_waypoint":
            idx = int(msg.get("index", -1))
            if 0 <= idx < len(self.waypoints):
                self.waypoint_patrol = False
                self.waypoint_idx = idx
                self.active_waypoint = list(self.waypoints[idx])
                if self.control_mode == "manual":
                    self._reset_base_ctrl()
                    self._restore_user_wind()
                    self._sync_obs_history_snapshot()
                self.control_mode = "waypoint"
                self.free_flight = True
                self._clear_t3_auto_fault_if_needed()
                if self.flight_phase == "CRASHED":
                    self.reset(task_id=None, ground_start=False, reset_battery=False)
                elif self.flight_phase == "IDLE":
                    self._handle_flight_action("takeoff")
                elif self.flight_phase in ("LANDING", "RTH") and not self._low_batt_landing:
                    self.flight_phase = "FLYING"
                self.running = True
                self._replan_waypoint_trajectory()
                self._ctrl_sub_idx = 0
                self._custom_goal = None
                self._ref_path_dirty = True

        elif mtype == "step_once":
            self.running = False
            self.step_once_requested = True

        elif mtype == "reset":
            raw_tid = msg.get("task_id", None)
            self.reset(
                task_id=int(raw_tid) if raw_tid is not None else None,
                ground_start=bool(msg.get("ground_start", False)),
                reset_battery=bool(msg.get("reset_battery", False)),
            )

        elif mtype == "reset_battery":
            self._reset_battery()

        elif mtype == "trigger_gust":
            mag = _safe_float(msg.get("magnitude", 3.2), 3.2, 0.0, 8.0)
            angle_deg = _safe_float(msg.get("angle_deg", 75.0), 75.0, -360.0, 360.0)
            rad = angle_deg * DEG2RAD
            self.gust_vector = [mag * math.sin(rad), _safe_float(msg.get("vertical", 0.4), 0.4, -3.0, 3.0), mag * math.cos(rad)]
            self.gust_total_s = _safe_float(msg.get("duration_s", 1.5), 1.5, 0.2, 6.0)
            self.gust_remaining_s = self.gust_total_s

        elif mtype == "trigger_stall":
            if self.control_mode == "manual":
                self.manual_cmd.update(MANUAL_PRESETS["stall"])
            elif self.flight_phase not in ("IDLE", "CRASHED"):
                _, _, yaw_t = quat_to_euler_yxz(sim.quat)
                yaw_cur = float(yaw_t[0].item())
                sim.quat[:] = euler_to_quat_yxz(torch.tensor([0.65]), torch.tensor([0.38]), torch.tensor([yaw_cur]))
                sim.vel[0, 0] = 3.5 * math.sin(yaw_cur)
                sim.vel[0, 1] = 0.0
                sim.vel[0, 2] = 3.5 * math.cos(yaw_cur)
                sim.u_fwd_filt[0] = 3.5 * math.cos(0.65)
                self._sensed_fresh = False
                self._patch_fast_sim()

        elif mtype == "recover_stall":
            if self.control_mode == "manual":
                self.manual_cmd.update(MANUAL_PRESETS["cruise"])
            else:
                # Recover cleanly to level hover at current heading & safe altitude without re-injecting T3 upset
                _, _, yaw_t = quat_to_euler_yxz(sim.quat)
                yaw_cur = float(yaw_t[0].item())
                sim.quat[:] = euler_to_quat_yxz(torch.tensor([0.22]), torch.tensor([0.0]), torch.tensor([yaw_cur]))
                sim.vel[:] = 0.0
                sim.omega[:] = 0.0
                sim.u_fwd_filt[0] = 0.0
                if float(sim.pos[0, 1].item()) < 1.2:
                    sim.pos[0, 1] = 2.0
                self._reset_base_ctrl()
                self.env.prev_res_action.zero_()
                self._sensed_fresh = False
                self._patch_fast_sim()
                self.emergency_killed = False
                self.flight_phase = "FLYING"
                self.crash_reason = ""
                self.running = True
                self._ctrl_sub_idx = 0
                if self.control_mode == "rc":
                    self._latch_rc_hold()
                elif self.control_mode == "waypoint":
                    self._replan_waypoint_trajectory()
                self._sync_obs_history_snapshot(self._custom_goal)

        elif mtype == "set_fault":
            raw_w = int(msg.get("wing_idx", -1))
            self.fault_wing = raw_w if 0 <= raw_w <= 3 else -1
            self.fault_health = _safe_float(msg.get("health", 0.30), 0.30, 0.0, 1.0)
            self.fault_stuck_deg = _safe_float(msg.get("stuck_deg", 8.0), 8.0, -25.0, 25.0)
            self.env.sim.servo_health[:] = 1.0
            self.env.sim.servo_stuck_val[:] = 0.0
            self._apply_fault_state()

        return deferred_pid

    # ------------------------------------------------------------------ Goal & Alpha resolution
    def _effective_alpha_and_reason(self) -> Tuple[float, str]:
        if self.control_mode == "manual":
            return 0.0, "WIND_TUNNEL"
        if self.emergency_killed:
            return 0.0, "EMERGENCY_KILL"
        if self.flight_phase == "IDLE":
            return 0.0, "GROUND_IDLE"
        if self.flight_phase == "CRASHED":
            return 0.0, "CRASHED"
        if self._low_batt_landing:
            return 0.0, "LOW_BATTERY_LANDING"
        if self.control_mode == "rc":
            if self.rc.arm_state == "kill":
                return 0.0, "RC_KILL"
            if self.rc.is_failsafe:
                return 0.0, "RC_FAILSAFE"
            if self.rc.arm_state != "rth" and self.rc.flight_submode == "stabilize":
                return 0.0, "RC_STABILIZE"
            if self.rc.arm_state != "rth" and self.rc.flight_submode == "glide":
                return 0.0, "RC_GLIDE"
            if self.policy is None:
                return 0.0, ("CLASSICAL_SELECTED" if self._user_selected_classical else "NO_COMPATIBLE_POLICY")
            a_rc = self.rc.alpha_rl_switch if self.rc.source in ("sbus", "crsf", "hil") else self.alpha_rl
            if a_rc <= 1e-6:
                return 0.0, "CLASSICAL_SELECTED"
            if self.env.base_mode == "pure_rl":
                if self.flight_phase in ("TAKEOFF", "LANDING", "RTH"):
                    return 0.0, "LIFECYCLE_CLASSICAL_GUARD"
                return 1.0, "PURE_RL_ACTIVE"
            return a_rc, ""
        if self.control_mode == "classical" or self.alpha_rl <= 1e-6:
            return 0.0, "CLASSICAL_SELECTED"
        if self.policy is None:
            return 0.0, ("CLASSICAL_SELECTED" if self._user_selected_classical else "NO_COMPATIBLE_POLICY")
        if self.env.base_mode == "pure_rl":
            if self.flight_phase in ("TAKEOFF", "LANDING", "RTH"):
                return 0.0, "LIFECYCLE_CLASSICAL_GUARD"
            return 1.0, "PURE_RL_ACTIVE"
        return self.alpha_rl, ""

    def _build_lifecycle_override_goal(self, dt_step: float) -> Optional[Tuple[FlightGoal, float, bool]]:
        """Handle IDLE / TAKEOFF / LANDING / RTH lifecycle phases uniformly across all free-flight modes."""
        if not self.free_flight or self.control_mode == "manual" or self.emergency_killed:
            return None
        # RC CH8 KILL safety switch always overrides TAKEOFF / LANDING / RTH immediately
        if self.control_mode == "rc" and self.rc.arm_state == "kill":
            return None
        sim = self.env.sim
        dev = self.device
        pos_now = sim.pos[0]
        _, _, yaw_now_t = quat_to_euler_yxz(sim.quat)

        if self.flight_phase == "IDLE":
            goal = FlightGoal(
                target_pos=sim.pos.clone(),
                target_vel=torch.zeros((1, 3), device=dev),
                target_yaw=yaw_now_t.clone(),
                target_speed=torch.zeros((1,), device=dev),
                glide_flag=torch.ones((1,), device=dev),
                use_pos_ctrl=torch.ones((1,), device=dev),
            )
            return goal, 0.0, True  # disarmed zero-freq idle on landing gear

        if self.flight_phase == "TAKEOFF":
            y_now = float(pos_now[1].item())
            vy_now = float(sim.vel[0, 1].item())
            if y_now >= self._takeoff_target_y - 0.20 and abs(vy_now) < 0.70:
                self.flight_phase = "FLYING"
                self._ctrl_sub_idx = 0
                if self.control_mode == "rc":
                    self._latch_rc_hold()
                elif self.control_mode == "waypoint":
                    self._replan_waypoint_trajectory()
                return None
            y_ref = min(self._takeoff_target_y, max(y_now + 0.45, 0.60))
            v_climb = min(0.90, max(0.0, (self._takeoff_target_y - y_now) * 1.1))
            tgt = [self._land_anchor[0], y_ref, self._land_anchor[2]]
            la = [self._land_anchor[0], min(self._takeoff_target_y, y_ref + v_climb * LOOKAHEAD_DT_DEFAULT), self._land_anchor[2]]
            goal = FlightGoal(
                target_pos=torch.tensor([tgt], dtype=torch.float32, device=dev),
                target_vel=torch.tensor([[0.0, v_climb, 0.0]], dtype=torch.float32, device=dev),
                target_yaw=torch.tensor([self._land_yaw], dtype=torch.float32, device=dev),
                target_speed=torch.tensor([0.0], dtype=torch.float32, device=dev),
                glide_flag=torch.tensor([0.0], dtype=torch.float32, device=dev),
                use_pos_ctrl=torch.tensor([1.0], dtype=torch.float32, device=dev),
                lookahead_pos=torch.tensor([la], dtype=torch.float32, device=dev),
            )
            eff_a, _ = self._effective_alpha_and_reason()
            return goal, eff_a, False

        if self.flight_phase == "RTH":
            dx = self.rc_home_pos[0] - float(pos_now[0])
            dz = self.rc_home_pos[2] - float(pos_now[2])
            horiz = math.hypot(dx, dz)
            if horiz < 0.55 and float(torch.linalg.norm(sim.vel[0, [0, 2]]).item()) < 0.85:
                self._land_anchor = [self.rc_home_pos[0], float(pos_now[1]), self.rc_home_pos[2]]
                self._land_yaw = 0.0
                self._rth_planner.clear()
                self.flight_phase = "LANDING"
                # Fall straight into LANDING branch on the same tick (zero extra RTH step)
            else:
                if not self._rth_planner.is_active:
                    self._replan_rth_trajectory()
                sample = self._rth_planner.step(dt_step, pos_now.tolist())
                goal = FlightGoal(
                    target_pos=torch.tensor([sample.pos], dtype=torch.float32, device=dev),
                    target_vel=torch.tensor([sample.vel], dtype=torch.float32, device=dev),
                    target_yaw=torch.tensor([sample.yaw], dtype=torch.float32, device=dev),
                    target_speed=torch.tensor([sample.speed], dtype=torch.float32, device=dev),
                    glide_flag=torch.tensor([0.0], dtype=torch.float32, device=dev),
                    use_pos_ctrl=torch.tensor([1.0], dtype=torch.float32, device=dev),
                    lookahead_pos=torch.tensor([sample.lookahead_pos], dtype=torch.float32, device=dev),
                )
                eff_a, _ = self._effective_alpha_and_reason()
                return goal, eff_a, False

        if self.flight_phase == "LANDING":
            y_now = float(pos_now[1].item())
            vy_now = float(sim.vel[0, 1].item())
            if y_now <= 0.17 and abs(vy_now) < 0.45:
                self.flight_phase = "IDLE"
                sim.f_act[0] = 0.0
                self._patch_fast_sim()
                goal = FlightGoal(
                    target_pos=sim.pos.clone(),
                    target_vel=torch.zeros((1, 3), device=dev),
                    target_yaw=yaw_now_t.clone(),
                    target_speed=torch.zeros((1,), device=dev),
                    glide_flag=torch.ones((1,), device=dev),
                    use_pos_ctrl=torch.ones((1,), device=dev),
                )
                return goal, 0.0, True
            # Monotonic descent ceiling: thermal updrafts can never push landing target upward
            self._land_anchor[1] = max(0.125, min(y_now + 0.35, self._land_anchor[1] - 0.35 * dt_step))
            la_land = [
                self._land_anchor[0],
                max(0.125, self._land_anchor[1] - 0.35 * LOOKAHEAD_DT_DEFAULT),
                self._land_anchor[2],
            ]
            goal = FlightGoal(
                target_pos=torch.tensor([self._land_anchor], dtype=torch.float32, device=dev),
                target_vel=torch.tensor([[0.0, -0.35, 0.0]], dtype=torch.float32, device=dev),
                target_yaw=torch.tensor([self._land_yaw], dtype=torch.float32, device=dev),
                target_speed=torch.tensor([0.0], dtype=torch.float32, device=dev),
                glide_flag=torch.tensor([0.0], dtype=torch.float32, device=dev),
                use_pos_ctrl=torch.tensor([1.0], dtype=torch.float32, device=dev),
                lookahead_pos=torch.tensor([la_land], dtype=torch.float32, device=dev),
            )
            eff_a, _ = self._effective_alpha_and_reason()
            return goal, eff_a, False

        return None

    def _build_rc_or_waypoint_goal(self, dt_step: float, advance: bool = True) -> Tuple[FlightGoal, float, bool]:
        """Compute FlightGoal, effective alpha_RL, and whether direct STABILIZE/KILL overrides goal."""
        sim = self.env.sim
        dev = self.device
        pos_now = sim.pos[0]
        _, _, yaw_now_t = quat_to_euler_yxz(sim.quat)

        if self.control_mode == "waypoint":
            if not self._wp_planner.is_active:
                self._replan_waypoint_trajectory()
            sample = self._wp_planner.step(dt_step if advance else 0.0, pos_now.tolist())
            if self.waypoint_patrol and len(self.waypoints) >= 2:
                self.waypoint_idx = sample.waypoint_idx % len(self.waypoints)
                self.active_waypoint = list(self.waypoints[self.waypoint_idx])
            self._waypoint_hold_yaw = sample.yaw

            goal = FlightGoal(
                target_pos=torch.tensor([sample.pos], dtype=torch.float32, device=dev),
                target_vel=torch.tensor([sample.vel], dtype=torch.float32, device=dev),
                target_yaw=torch.tensor([sample.yaw], dtype=torch.float32, device=dev),
                target_speed=torch.tensor([sample.speed], dtype=torch.float32, device=dev),
                glide_flag=torch.tensor([0.0], dtype=torch.float32, device=dev),
                use_pos_ctrl=torch.tensor([1.0], dtype=torch.float32, device=dev),
                lookahead_pos=torch.tensor([sample.lookahead_pos], dtype=torch.float32, device=dev),
            )
            eff_alpha = self.alpha_rl if self.policy is not None else 0.0
            return goal, eff_alpha, False

        # --- RC Teleoperation Mode ---
        failsafe = self.rc.is_failsafe
        arm_state = self.rc.arm_state
        submode = self.rc.flight_submode
        rc_eff_alpha = (
            (self.rc.alpha_rl_switch if self.rc.source in ("sbus", "crsf", "hil") else self.alpha_rl)
            if self.policy is not None
            else 0.0
        )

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
            if not self._rc_prev_failsafe:
                self._latch_rc_hold()
            self._rc_prev_submode = submode
            self._rc_prev_arm = arm_state
            self._rc_prev_failsafe = True
            y_now = float(pos_now[1].item())
            vy_now = float(sim.vel[0, 1].item())
            if y_now <= 0.17 and abs(vy_now) < 0.45:
                self.flight_phase = "IDLE"
                self._ctrl_sub_idx = 0
                sim.f_act[0] = 0.0
                self._patch_fast_sim()
                goal = FlightGoal(
                    target_pos=sim.pos.clone(),
                    target_vel=torch.zeros((1, 3), device=dev),
                    target_yaw=yaw_now_t.clone(),
                    target_speed=torch.zeros((1,), device=dev),
                    glide_flag=torch.ones((1,), device=dev),
                    use_pos_ctrl=torch.ones((1,), device=dev),
                )
                return goal, 0.0, True
            if advance:
                self.rc_hold_pos[1] = max(0.125, min(y_now + 0.35, self.rc_hold_pos[1] - 0.30 * dt_step))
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
            dx_h = self.rc_home_pos[0] - float(pos_now[0])
            dz_h = self.rc_home_pos[2] - float(pos_now[2])
            horiz_h = math.hypot(dx_h, dz_h)
            vh_h = float(torch.linalg.norm(sim.vel[0, [0, 2]]).item())
            if horiz_h < 0.55 and vh_h < 0.85:
                # Consistent with UI RTH: once home is reached, transition cleanly to LANDING -> IDLE
                self._land_anchor = [self.rc_home_pos[0], float(pos_now[1]), self.rc_home_pos[2]]
                self._land_yaw = 0.0
                self._rth_planner.clear()
                self.flight_phase = "LANDING"
                self._ctrl_sub_idx = 0
                self._rc_prev_submode = submode
                self._rc_prev_arm = arm_state
                self._rc_prev_failsafe = False
                lc = self._build_lifecycle_override_goal(dt_step if advance else 0.0)
                if lc is not None:
                    return lc
            if self._rc_prev_arm != "rth" or not self._rth_planner.is_active:
                self._replan_rth_trajectory()
            self._rc_prev_submode = submode
            self._rc_prev_arm = arm_state
            self._rc_prev_failsafe = False
            sample = self._rth_planner.step(dt_step if advance else 0.0, pos_now.tolist())
            goal = FlightGoal(
                target_pos=torch.tensor([sample.pos], dtype=torch.float32, device=dev),
                target_vel=torch.tensor([sample.vel], dtype=torch.float32, device=dev),
                target_yaw=torch.tensor([sample.yaw], dtype=torch.float32, device=dev),
                target_speed=torch.tensor([sample.speed], dtype=torch.float32, device=dev),
                glide_flag=torch.tensor([0.0], dtype=torch.float32, device=dev),
                use_pos_ctrl=torch.tensor([1.0], dtype=torch.float32, device=dev),
                lookahead_pos=torch.tensor([sample.lookahead_pos], dtype=torch.float32, device=dev),
            )
            return goal, (0.0 if self.env.base_mode == "pure_rl" else rc_eff_alpha), False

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

        if (
            self._rc_prev_submode != "pos_hold"
            or self._rc_prev_arm in ("kill", "rth")
            or self._rc_prev_failsafe
        ):
            self._latch_rc_hold()
        self._rc_prev_submode = submode
        self._rc_prev_arm = arm_state
        self._rc_prev_failsafe = False

        # Smooth RC carrot integration (zero speed double-counting & bounded lag)
        v_fwd_cmd = self.rc.pitch * 4.8
        v_left_cmd = -self.rc.roll * 2.8
        v_up_cmd = self.rc.throttle_bipolar * 1.8
        yaw_rate_cmd = self.rc.yaw * 1.9

        dt_rc = dt_step if advance else 0.0
        if dt_rc > 0.0:
            self.rc_hold_yaw = math.atan2(
                math.sin(self.rc_hold_yaw + yaw_rate_cmd * dt_rc),
                math.cos(self.rc_hold_yaw + yaw_rate_cmd * dt_rc),
            )
            cy, sy = math.cos(self.rc_hold_yaw), math.sin(self.rc_hold_yaw)
            vx_des = v_fwd_cmd * sy + v_left_cmd * cy
            vz_des = v_fwd_cmd * cy - v_left_cmd * sy
            v_des_w = [vx_des, v_up_cmd, vz_des]
            alpha_f = min(1.0, dt_rc / 0.18)
            for i in range(3):
                self._rc_vel_filt[i] += (v_des_w[i] - self._rc_vel_filt[i]) * alpha_f
                self.rc_hold_pos[i] += self._rc_vel_filt[i] * dt_rc
            # Bound horizontal carrot lag within 1.2 m of actual aircraft position
            ex = self.rc_hold_pos[0] - float(pos_now[0])
            ez = self.rc_hold_pos[2] - float(pos_now[2])
            eh = math.hypot(ex, ez)
            if eh > 1.2:
                self.rc_hold_pos[0] = float(pos_now[0]) + ex * (1.2 / eh)
                self.rc_hold_pos[2] = float(pos_now[2]) + ez * (1.2 / eh)
            self.rc_hold_pos[1] = max(0.35, min(9.5, self.rc_hold_pos[1]))

        vx_w, vy_w, vz_w = self._rc_vel_filt
        des_spd = math.hypot(vx_w, vz_w)
        la_rc = [
            self.rc_hold_pos[0] + vx_w * LOOKAHEAD_DT_DEFAULT,
            max(0.35, min(9.5, self.rc_hold_pos[1] + vy_w * LOOKAHEAD_DT_DEFAULT)),
            self.rc_hold_pos[2] + vz_w * LOOKAHEAD_DT_DEFAULT,
        ]
        goal = FlightGoal(
            target_pos=torch.tensor([self.rc_hold_pos], dtype=torch.float32, device=dev),
            target_vel=torch.tensor([[vx_w, vy_w, vz_w]], dtype=torch.float32, device=dev),
            target_yaw=torch.tensor([self.rc_hold_yaw], dtype=torch.float32, device=dev),
            target_speed=torch.tensor([des_spd], dtype=torch.float32, device=dev),
            glide_flag=torch.tensor([0.0], dtype=torch.float32, device=dev),
            use_pos_ctrl=torch.tensor([1.0], dtype=torch.float32, device=dev),
            lookahead_pos=torch.tensor([la_rc], dtype=torch.float32, device=dev),
        )
        return goal, rc_eff_alpha, False

    def _begin_custom_goal_control(self, goal: FlightGoal, eff_alpha: float) -> None:
        """Compute 50 Hz classical base + pure 8-DoF residual (or pure_rl) command for any FlightGoal."""
        env = self.env
        is_pure_rl = (env.base_mode == "pure_rl") and (self.policy is not None) and (eff_alpha > 1e-6)
        env.alpha_rl = 1.0 if is_pure_rl else eff_alpha
        if not self._sensed_fresh:
            env.sense()
        self._sensed_fresh = False
        env.obs_history[:, -1, :] = self._build_obs_frame(goal)
        obs_a = env.obs_history.reshape(1, env.actor_obs_dim)
        self.obs_a = obs_a

        if is_pure_rl:
            u_base = torch.zeros((1, 8), dtype=torch.float32, device=self.device)
            raw_act, est_list = self._act_policy_with_est(obs_a)
            self._last_est_priv = est_list
            u_total, res_8 = env.decode_pure_rl(raw_act)
        else:
            sensed = env.sensed
            if self._fast_ctrl is not None:
                u_base = self._fast_ctrl.compute_action(
                    sensed.pos, sensed.vel, sensed.quat, sensed.omega, goal,
                    integ_scale=1.0 - env.alpha_rl_env, flap_freq=sensed.f_act,
                )
            else:
                u_base = env.base_ctrl.compute_action(
                    sensed.pos, sensed.vel, sensed.quat, sensed.omega, goal,
                    integ_scale=1.0 - env.alpha_rl_env, flap_freq=sensed.f_act,
                )
            if eff_alpha > 1e-6 and self.policy is not None:
                raw_act, est_list = self._act_policy_with_est(obs_a)
                self._last_est_priv = est_list
            else:
                raw_act = torch.zeros((1, env.action_dim), device=self.device)
                self._last_est_priv = None
            u_total, res_8 = env.combine_base_and_residual(u_base, raw_act)

        env.last_base_cmd = u_base
        env.prev_res_action = res_8
        self.last_cmd = u_total
        self.last_base_cmd = u_base
        self.last_res_action = res_8
        self.last_goal_pos = [round(float(x), 4) for x in goal.target_pos[0].tolist()]
        self.last_goal_speed = round(float(goal.target_speed[0].item()), 2)
        self.last_glide_flag = bool(goal.glide_flag[0].item() > 0.5)

    def _check_crash_and_battery(self, dt_eff: float = 0.01) -> None:
        """Evaluate NaN/Inf divergence, crash conditions, and realistic 2S LiPo low-voltage auto-landing."""
        sim = self.env.sim

        # 0) Comprehensive numerical finiteness guard (ALL modes including tethered wind tunnel & RL output)
        est_ok = self._last_est_priv is None or all(math.isfinite(float(x)) for x in self._last_est_priv)
        is_finite = (
            est_ok
            and bool(torch.isfinite(sim.pos[0]).all().item())
            and bool(torch.isfinite(sim.vel[0]).all().item())
            and bool(torch.isfinite(sim.quat[0]).all().item())
            and bool(torch.isfinite(sim.omega[0]).all().item())
            and bool(torch.isfinite(sim.last_body_accel[0]).all().item())
            and bool(torch.isfinite(sim.last_force_body[0]).all().item())
            and bool(torch.isfinite(sim.last_torque_body[0]).all().item())
            and bool(torch.isfinite(sim.last_power[0]).all().item())
            and bool(torch.isfinite(sim.last_lift_total[0]).all().item())
            and bool(torch.isfinite(self.last_cmd[0]).all().item())
            and bool(torch.isfinite(self.last_res_action[0]).all().item())
        )
        if not is_finite:
            pre_crash_alpha, _ = self._effective_alpha_and_reason()
            self._sanitize_all_nan_state()
            self._payload_needs_sanitize = True
            self.flight_phase = "CRASHED"
            self.crash_reason = "数值发散保护 (NaN/Inf)"
            self.running = False
            self._state_dirty = True
            if self.run_mode == "timed" and self.benchmark_result is None:
                self._finalize_benchmark(survived=False, eff_alpha_override=pre_crash_alpha)
            return

        if not self.free_flight or self.control_mode == "manual":
            return
        if self.flight_phase in ("IDLE", "CRASHED"):
            return

        # 1) Realistic 2S LiPo cutoff -> automatic safe landing (filtered voltage + 1.5 s persistence prevents false sag aborts)
        if self.infinite_battery:
            sim.batt_soc[0] = 1.0
            sim.batt_mah_used[0] = 0.0
            sim.batt_voltage_v[0] = 8.35
            self._batt_volt_filt = 8.35
            self._low_volt_s = 0.0
        elif not self._low_batt_landing and not self.emergency_killed and self.flight_phase in ("FLYING", "TAKEOFF", "RTH"):
            soc = float(sim.batt_soc[0].item())
            volt_raw = float(sim.batt_voltage_v[0].item())
            dt_b = max(0.0, float(dt_eff))
            if dt_b > 0.0:
                k_v = 1.0 - math.exp(-dt_b / 0.40)
                self._batt_volt_filt += (volt_raw - self._batt_volt_filt) * k_v
            else:
                self._batt_volt_filt = volt_raw
            if self._batt_volt_filt <= 6.55 and (soc <= 0.15 or self._batt_volt_filt <= 6.20):
                self._low_volt_s += dt_b
            else:
                self._low_volt_s = max(0.0, self._low_volt_s - 2.0 * dt_b)
            if soc <= 0.015 or self._low_volt_s >= 1.50:
                self._low_batt_landing = True
                self._land_anchor = [float(sim.pos[0, 0]), float(sim.pos[0, 1]), float(sim.pos[0, 2])]
                _, _, y_now = quat_to_euler_yxz(sim.quat)
                self._land_yaw = float(y_now[0].item())
                self.flight_phase = "LANDING"
                self._ctrl_sub_idx = 0

        # 2) Crash detection (attitude upset / hard impact using pre-clamp impact speed / severe flyaway)
        pitch_up, roll_right, _ = quat_to_euler_yxz(sim.quat)
        p_deg = abs(float(pitch_up[0].item()) * RAD2DEG)
        r_deg = abs(float(roll_right[0].item()) * RAD2DEG)
        y_now = float(sim.pos[0, 1].item())
        vy_now = float(sim.vel[0, 1].item())
        impact_vy = min(vy_now, float(sim.last_impact_vy[0].item()))
        dist_origin = math.hypot(float(sim.pos[0, 0].item()), float(sim.pos[0, 2].item()))

        reason = ""
        if p_deg > 78.0 or r_deg > 78.0:
            reason = f"姿态失控倾覆 (Pitch {p_deg:.0f}° / Roll {r_deg:.0f}°)"
        elif y_now <= 0.15 and impact_vy < -2.4:
            reason = f"触地重着陆 (Vy = {impact_vy:.2f} m/s)"
        elif y_now > 25.0 or (self.run_mode != "timed" and dist_origin > 80.0):
            reason = f"超出安全空域 (高度 {y_now:.1f} m / 水平 {dist_origin:.1f} m)"

        if reason:
            # Capture effective alpha BEFORE marking flight_phase="CRASHED" so scorecards record true alpha_rl
            pre_crash_alpha, _ = self._effective_alpha_and_reason()
            self.flight_phase = "CRASHED"
            self.crash_reason = reason
            self.running = False
            self._state_dirty = True
            if self.run_mode == "timed" and self.benchmark_result is None:
                self._finalize_benchmark(survived=False, eff_alpha_override=pre_crash_alpha)

    def _finalize_benchmark(self, survived: bool, eff_alpha_override: Optional[float] = None) -> None:
        steps = max(1, self._bench_steps)
        eff_a = eff_alpha_override if eff_alpha_override is not None else self._effective_alpha_and_reason()[0]
        self.benchmark_result = {
            "completed": True,
            "survived": survived,
            "duration_s": round(self.benchmark_duration_s, 1),
            "elapsed_s": round(float(self.env.ep_time[0].item()), 2),
            "task_id": self.task_id,
            "task_name": CONSOLE_TASK_NAMES.get(self.task_id, "Hover+Gust"),
            "policy_label": self.policy_label,
            "alpha_rl": round(eff_a, 2),
            "mean_pos_err_m": round(self._bench_err_sum / steps, 4),
            "max_pos_err_m": round(self._bench_err_max, 4),
            "mean_power_W": round(self._bench_pwr_sum / steps, 2),
            "stall_pct": round((self._bench_stall_sum / steps) * 100.0, 2),
            "crash_reason": self.crash_reason,
        }
        self.running = False
        self._state_dirty = True

    # ------------------------------------------------------------------ Main simulation tick
    @torch.no_grad()
    def step_and_pack(self) -> Dict[str, Any]:
        sim = self.env.sim
        is_step_once = self.step_once_requested
        do_step = (self.running or is_step_once) and (self.flight_phase != "CRASHED")
        if self.step_once_requested:
            self.step_once_requested = False

        # Multi-rate decoupling with exact fractional substep accumulator:
        # 500 Hz physics substeps, 50 Hz RL/base control (every 10 substeps), 100 Hz telemetry push.
        # Fractional accumulation ensures exact average speed at every time_scale (0.1x, 0.25x, 0.5x, 1.5x, 2.0x),
        # while single-step ('.') always completes an exact 50 Hz control tick.
        if not do_step:
            n_sub = 0
        elif is_step_once:
            n_sub = max(1, self.env.substeps - self._ctrl_sub_idx)
            self._substep_accum = 0.0
        else:
            exact_sub = (1.0 / (self.stream_hz * sim.dt)) * self.time_scale
            self._substep_accum += exact_sub
            n_sub = int(math.floor(self._substep_accum + 1e-9))
            self._substep_accum = max(0.0, self._substep_accum - n_sub)

        do_phys_step = do_step and (n_sub > 0)
        dt_eff = n_sub * sim.dt

        # Interactive gust envelope
        gust_add: Optional[torch.Tensor] = None
        if self.gust_remaining_s > 0.0 and do_phys_step:
            self.gust_remaining_s = max(0.0, self.gust_remaining_s - dt_eff)
            env_fac = math.sin(math.pi * min(1.0, self.gust_remaining_s / max(self.gust_total_s, 0.2)))
            gust_add = torch.tensor([[g * env_fac for g in self.gust_vector]], dtype=torch.float32, device=self.device)
        elif self.gust_remaining_s <= 0.0 and self.control_mode in ("manual", "rc", "waypoint"):
            sim.wind_gust[:] = 0.0

        if 0 <= self.fault_wing <= 3:
            self._apply_fault_state()

        if do_phys_step:
            # RC CH8 KILL immediately aborts any autonomous TAKEOFF / LANDING / RTH phase
            if (
                self.control_mode == "rc"
                and self.rc.arm_state == "kill"
                and self.flight_phase in ("TAKEOFF", "LANDING", "RTH")
            ):
                self._rth_planner.clear()
                self.flight_phase = "FLYING"
                self._state_dirty = True

            # Check uniform lifecycle override first (IDLE / TAKEOFF / LANDING / RTH; bypassed on KILL)
            is_lc_active = (
                self.free_flight
                and self.control_mode != "manual"
                and not self.emergency_killed
                and self.flight_phase in ("IDLE", "TAKEOFF", "LANDING", "RTH")
                and not (self.control_mode == "rc" and self.rc.arm_state == "kill")
            )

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
                    q_teth = euler_to_quat_yxz(
                        torch.tensor([mc["body_pitch_deg"] * DEG2RAD]),
                        torch.tensor([mc["body_roll_deg"] * DEG2RAD]),
                        torch.tensor([0.0]),
                    )
                    if self._fast_sim is not None:
                        q_list = q_teth[0].tolist()
                        self._fast_sim.set_tethered_state(
                            [0.0, 1.8, 0.0],
                            [float(q_list[0]), float(q_list[1]), float(q_list[2]), float(q_list[3])],
                            float(mc["airspeed"]),
                            float(mc["body_pitch_deg"] * DEG2RAD),
                        )
                    else:
                        sim.quat[:] = q_teth
                        sim.vel[:] = 0.0
                        sim.omega[:] = 0.0
                        sim.pos[0] = torch.tensor([0.0, 1.8, 0.0])
                        sim.wind_turb[:] = 0.0
                        sim.turb_sigma[:] = 0.0
                        sim.wind_base[0] = torch.tensor([0.0, 0.0, -mc["airspeed"]])
                        sim.u_fwd_filt[0] = mc["airspeed"] * math.cos(mc["body_pitch_deg"] * DEG2RAD)
                self._step_sim_chunk(cmd, n_sub, free_flight=self.free_flight, compute_telemetry_last=True)
                self._sensed_fresh = False
                self.last_cmd = cmd
                self.last_base_cmd = cmd
                self.last_res_action = torch.zeros((1, 8))
                self.last_goal_pos = [0.0, 1.8, 0.0]
                self.last_goal_speed = mc["airspeed"]
                self.last_glide_flag = mc["freq"] < 0.1

            elif self.emergency_killed and self.free_flight:
                # Emergency motor kill: zero-frequency unpowered fall while preserving gravity & impact crash detection
                if gust_add is not None:
                    sim.wind_gust[:] = gust_add
                else:
                    sim.wind_gust[:] = 0.0
                cmd = torch.zeros((1, 8), dtype=torch.float32)
                cmd[0, 1] = 180.0
                self._step_sim_chunk(cmd, n_sub, free_flight=True, compute_telemetry_last=True)
                self._sensed_fresh = False
                self.last_cmd = cmd
                self.last_base_cmd = cmd
                self.last_res_action = torch.zeros((1, 8))
                self.last_goal_pos = [round(float(x), 4) for x in sim.pos[0].tolist()]
                self.last_goal_speed = 0.0
                self.last_glide_flag = True
                impact_vy = min(float(sim.vel[0, 1].item()), float(sim.last_impact_vy[0].item()))
                if float(sim.pos[0, 1].item()) <= 0.17:
                    # Only transition to safe ground IDLE if touchdown impact was gentle; hard drops fall through to CRASHED
                    if impact_vy >= -2.4 and abs(float(sim.vel[0, 1].item())) < 0.45:
                        self.flight_phase = "IDLE"

            else:
                lc_fell_through_rem = 0
                if is_lc_active:
                    if gust_add is not None:
                        sim.wind_gust[:] = gust_add
                    else:
                        sim.wind_gust[:] = 0.0
                    if self.flight_phase == "IDLE":
                        cmd = torch.zeros((1, 8), dtype=torch.float32)
                        cmd[0, 1] = 180.0
                        self._step_sim_chunk(cmd, n_sub, free_flight=True, compute_telemetry_last=True)
                        self._sensed_fresh = False
                        self.last_cmd = cmd
                        self.last_base_cmd = cmd
                        self.last_res_action = torch.zeros((1, 8))
                        self.last_goal_pos = [round(float(x), 4) for x in sim.pos[0].tolist()]
                        self.last_goal_speed = 0.0
                        self.last_glide_flag = True
                    else:
                        rem = n_sub
                        while rem > 0:
                            if self._ctrl_sub_idx == 0:
                                lc = self._build_lifecycle_override_goal(self.env.control_dt)
                                if lc is None:
                                    # Transitioned to FLYING mid-tick; continue seamlessly with remaining substeps
                                    lc_fell_through_rem = rem
                                    break
                                g_lc, a_lc, is_idle_kill = lc
                                if is_idle_kill:
                                    cmd = torch.zeros((1, 8), dtype=torch.float32)
                                    cmd[0, 1] = 180.0
                                    self.last_cmd = cmd
                                    self.last_base_cmd = cmd
                                    self.last_res_action.zero_()
                                    self.last_glide_flag = True
                                    self._custom_goal = g_lc
                                else:
                                    self._custom_goal = g_lc
                                    self._begin_custom_goal_control(g_lc, a_lc)
                            chunk = min(rem, self.env.substeps - self._ctrl_sub_idx)
                            self._step_sim_chunk(
                                self.last_cmd,
                                chunk,
                                free_flight=True,
                                compute_telemetry_last=(rem == chunk),
                            )
                            rem -= chunk
                            self._ctrl_sub_idx += chunk
                            if self._ctrl_sub_idx >= self.env.substeps:
                                self._ctrl_sub_idx = 0
                                # Do not advance task/benchmark clock during TAKEOFF or timed-mode overrides
                                if self.run_mode != "timed" and self.flight_phase != "TAKEOFF":
                                    self.env.ep_time += self.env.control_dt
                                self.env.sense()
                                self._sensed_fresh = True
                                if self._custom_goal is not None:
                                    new_frame = self._build_obs_frame(self._custom_goal)
                                    self._push_obs_history(new_frame)

                rem_fly = lc_fell_through_rem if is_lc_active else n_sub
                if rem_fly > 0:
                    if self.control_mode in ("rc", "waypoint"):
                        if gust_add is not None:
                            sim.wind_gust[:] = gust_add
                        started_on_boundary = (self._ctrl_sub_idx == 0)
                        goal_preview, eff_alpha_preview, use_direct_stab = self._build_rc_or_waypoint_goal(
                            self.env.control_dt, advance=started_on_boundary
                        )
                        if use_direct_stab:
                            # Run direct attitude/glide/kill RC controller at fixed 50 Hz cadence
                            rem = rem_fly
                            while rem > 0:
                                if self._ctrl_sub_idx == 0:
                                    self.env.sense()
                                    self._sensed_fresh = True
                                    sensed = self.env.sensed
                                    stab_ctrl = self._fast_ctrl if self._fast_ctrl is not None else self.env.base_ctrl
                                    cmd = stab_ctrl.compute_stabilize_rc_action(
                                        sensed.quat, sensed.omega,
                                        throttle_unit=self.rc.throttle_unit,
                                        pitch_stick=self.rc.pitch,
                                        roll_stick=self.rc.roll,
                                        yaw_stick=self.rc.yaw,
                                        dphi_deg=self.rc.dphi_knob_deg,
                                        glide=(self.rc.flight_submode == "glide"),
                                        disarmed=(self.rc.arm_state == "kill" or self.flight_phase == "IDLE"),
                                        vel=sensed.vel,
                                        flap_freq=sensed.f_act,
                                    )
                                    self.last_cmd = cmd
                                    self.last_base_cmd = cmd
                                    self.last_res_action.zero_()
                                chunk = min(rem, self.env.substeps - self._ctrl_sub_idx)
                                self._step_sim_chunk(
                                    self.last_cmd,
                                    chunk,
                                    free_flight=True,
                                    compute_telemetry_last=(rem == chunk),
                                )
                                rem -= chunk
                                self._ctrl_sub_idx += chunk
                                if self._ctrl_sub_idx >= self.env.substeps:
                                    self._ctrl_sub_idx = 0
                                    self.env.sense()
                                    self._sensed_fresh = True
                                    new_frame = self._build_obs_frame(goal_preview)
                                    self._push_obs_history(new_frame)
                            self._custom_goal = None
                            self.last_goal_pos = [round(float(x), 4) for x in sim.pos[0].tolist()]
                            self.last_goal_speed = round(float(torch.linalg.norm(sim.vel[0]).item()), 2)
                            self.last_glide_flag = (self.rc.flight_submode == "glide") or (self.rc.arm_state == "kill") or (self.flight_phase == "IDLE")
                        else:
                            rem = rem_fly
                            used_preview = False
                            while rem > 0:
                                if self._ctrl_sub_idx == 0:
                                    if started_on_boundary and not used_preview:
                                        g_now, a_now, mid_direct_stab = goal_preview, eff_alpha_preview, False
                                        used_preview = True
                                    else:
                                        g_now, a_now, mid_direct_stab = self._build_rc_or_waypoint_goal(self.env.control_dt, advance=True)
                                    self._custom_goal = g_now
                                    self._custom_eff_alpha = a_now
                                    if mid_direct_stab:
                                        # Mid-frame transition to failsafe touchdown IDLE or direct stab
                                        cmd = torch.zeros((1, 8), dtype=torch.float32)
                                        cmd[0, 1] = 180.0
                                        self.last_cmd = cmd
                                        self.last_base_cmd = cmd
                                        self.last_res_action.zero_()
                                        self.last_glide_flag = True
                                    else:
                                        self._begin_custom_goal_control(g_now, a_now)
                                chunk = min(rem, self.env.substeps - self._ctrl_sub_idx)
                                self._step_sim_chunk(
                                    self.last_cmd,
                                    chunk,
                                    free_flight=True,
                                    compute_telemetry_last=(rem == chunk),
                                )
                                rem -= chunk
                                self._ctrl_sub_idx += chunk
                                if self._ctrl_sub_idx >= self.env.substeps:
                                    self._ctrl_sub_idx = 0
                                    self.env.ep_time += self.env.control_dt
                                    g_ref = self._custom_goal if self._custom_goal is not None else goal_preview
                                    self.env.sense()
                                    self._sensed_fresh = True
                                    new_frame = self._build_obs_frame(g_ref)
                                    self._push_obs_history(new_frame)

                    else:
                        # Autonomous mode (T0..T4): continuous infinite flight OR explicit timed benchmark
                        eff_alpha, _ = self._effective_alpha_and_reason()
                        self.env.alpha_rl = eff_alpha

                        rem = rem_fly
                        while rem > 0:
                            if self._ctrl_sub_idx == 0:
                                t_now = float(self.env.ep_time[0].item())
                                # Scheduled gusts (T0) & single-wing fault (T3) when user has not overridden fault
                                if self.task_id == 0 and (self.run_mode == "timed" or not self.wind_user_override):
                                    t_g = t_now if self.run_mode == "timed" else (t_now % 12.0)
                                    if 2.0 <= t_g < 3.6:
                                        gp = (t_g - 2.0) / 1.6
                                        ge = 0.5 * (1.0 - math.cos(2.0 * math.pi * gp))
                                        self._sched_gust.copy_(self.env.gust_vec * ge)
                                    else:
                                        self._sched_gust.zero_()
                                else:
                                    self._sched_gust.zero_()

                                if self.task_id == 3 and self.fault_wing < 0 and (not self._t3_auto_fault_fired) and t_now >= 1.5:
                                    w_i = int(self.env.fault_wing_idx[0].item())
                                    sim.servo_health[0, w_i] = float(self.env.fault_health_val[0].item())
                                    sim.servo_stuck_val[0, w_i] = float(self.env.fault_stuck_rad[0].item())
                                    self._t3_auto_fault_fired = True
                                    self._t3_auto_fault_wing = w_i

                                g_auto = self._compute_auto_goal(t_now)
                                self._custom_goal = g_auto
                                self._begin_custom_goal_control(g_auto, eff_alpha)
                                self._power_acc = 0.0
                                self._stall_acc = 0.0

                            if gust_add is not None:
                                sim.wind_gust.copy_(self._sched_gust + gust_add)
                            else:
                                sim.wind_gust.copy_(self._sched_gust)

                            chunk = min(rem, self.env.substeps - self._ctrl_sub_idx)
                            pwr_sum, stall_sum = self._step_sim_chunk(
                                self.last_cmd,
                                chunk,
                                free_flight=True,
                                compute_telemetry_last=(rem == chunk),
                            )
                            self._power_acc += pwr_sum
                            self._stall_acc += stall_sum
                            rem -= chunk
                            self._ctrl_sub_idx += chunk

                            if self._ctrl_sub_idx >= self.env.substeps:
                                self._ctrl_sub_idx = 0
                                self.env.step_count += 1
                                self.env.ep_time += self.env.control_dt
                                if self.task_id == 4:
                                    spd4 = float(self.free_env["target_speed"])
                                    glide4 = bool(self.free_env["glide"])
                                    if spd4 >= 0.30 or glide4:
                                        eff_spd4 = max(spd4, 5.2 if glide4 else 0.5)
                                        self._free_env_angle = (self._free_env_angle + (eff_spd4 / 6.0) * self.env.control_dt) % (2.0 * math.pi)
                                g_ref = self._custom_goal if self._custom_goal is not None else self._compute_auto_goal(float(self.env.ep_time[0].item()))
                                self.env.sense()
                                self._sensed_fresh = True
                                new_frame = self._build_obs_frame(g_ref)
                                self._push_obs_history(new_frame)

                                if self.run_mode == "timed":
                                    if float(g_ref.use_pos_ctrl[0].item()) < 0.5:
                                        # Corridor metric for Task 1 straight benchmark (altitude + cross-track)
                                        pe = math.hypot(
                                            float(g_ref.target_pos[0, 0] - sim.pos[0, 0]),
                                            float(g_ref.target_pos[0, 1] - sim.pos[0, 1]),
                                        )
                                    else:
                                        pe = float(torch.linalg.norm(g_ref.target_pos[0] - sim.pos[0]).item())
                                    self._bench_err_sum += pe
                                    self._bench_err_max = max(self._bench_err_max, pe)
                                    self._bench_pwr_sum += self._power_acc / self.env.substeps
                                    self._bench_stall_sum += self._stall_acc / self.env.substeps
                                    self._bench_steps += 1
                                    if float(self.env.ep_time[0].item()) >= self.benchmark_duration_s - 1e-6:
                                        self._finalize_benchmark(survived=True)
                                        break

            self._check_crash_and_battery(dt_eff)

        self._state_dirty = False
        eff_alpha_report, alpha_reason = self._effective_alpha_and_reason()

        pitch_up, roll_right, yaw_left = quat_to_euler_yxz(sim.quat)
        if do_phys_step:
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

        if self.include_strips:
            if not do_phys_step and self._fast_sim is not None:
                self._fast_sim.sync_to_py(include_strips=True)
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
        else:
            strips_out = []

        omega_list = sim.omega[0].tolist()
        accel_list = sim.last_body_accel[0].tolist()
        omega_filt_list = sim.imu_omega_filt[0].tolist()
        accel_filt_list = sim.imu_accel_filt[0].tolist()
        gyro_true = [round(float(x), 3) for x in omega_list]
        gyro_filt = [round(float(x), 3) for x in omega_filt_list]
        accel_true = [round(float(x), 2) for x in accel_list]
        accel_filt = [round(float(x), 2) for x in accel_filt_list]
        # Report actual onboard sensed IMU readings (matches controller input & freezes cleanly when paused)
        if self.env.sensor_noise and hasattr(self.env, "_sens_omega") and hasattr(self.env, "_sens_accel"):
            gyro_meas = [round(float(x), 3) for x in self.env._sens_omega[0].tolist()]
            accel_meas = [round(float(x), 2) for x in self.env._sens_accel[0].tolist()]
        else:
            gyro_meas = gyro_filt
            accel_meas = accel_filt

        true_priv = self.env.get_privileged_targets()[0].tolist()
        rma_payload: Dict[str, Any] = {
            "available": bool(self.policy_loaded and self.policy is not None),
            "encoder": self.policy.encoder_type if self.policy is not None else "classical",
            "history_len": self.env.history_len,
            "wind_true_mps": [round(float(true_priv[i] * 4.0), 2) for i in range(3)],
            "wind_est_mps": [0.0, 0.0, 0.0],
            "tw_true": round(float(1.0 + true_priv[3] / 3.0), 3),
            "tw_est": 1.0,
            "health_true": [round(float(true_priv[4 + i]), 2) for i in range(4)],
            "health_est": [1.0, 1.0, 1.0, 1.0],
        }
        if self.policy_loaded and self.policy is not None and eff_alpha_report > 1e-6:
            if (
                self._last_est_priv is None
                and do_phys_step
                and self.control_mode != "manual"
                and self.flight_phase not in ("IDLE", "CRASHED")
            ):
                _, est_list = self._act_policy_with_est(self.obs_a)
                self._last_est_priv = est_list
            if self._last_est_priv is not None:
                est_priv = self._last_est_priv
                rma_payload["wind_est_mps"] = [round(float(est_priv[i] * 4.0), 2) for i in range(3)]
                rma_payload["tw_est"] = round(float(1.0 + est_priv[3] / 3.0), 3)
                rma_payload["health_est"] = [round(float(max(0.0, min(1.0, est_priv[4 + i]))), 2) for i in range(4)]

        glide_latch_tensor = self.env.base_ctrl._glide_latched
        glide_latched = bool(glide_latch_tensor is not None and glide_latch_tensor.numel() > 0 and glide_latch_tensor[0].item())

        pos_err_val = math.sqrt(
            (self.last_goal_pos[0] - float(sim.pos[0, 0])) ** 2
            + (self.last_goal_pos[1] - float(sim.pos[0, 1])) ** 2
            + (self.last_goal_pos[2] - float(sim.pos[0, 2])) ** 2
        )

        alpha_rl_r = round(self.alpha_rl, 2)
        wind_base_r = tuple(round(float(x), 2) for x in self.wind_base_vec)
        turb_sigma_r = round(float(self.turb_sigma), 2)
        mass_scale_r = round(float(sim.mass_scale[0].item()), 2)
        aero_scale_r = round(float(sim.aero_scale[0].item()), 2)
        fault_health_r = round(float(self.fault_health), 2)
        fault_stuck_r = round(float(self.fault_stuck_deg), 1)
        active_wp_r = tuple(round(float(x), 2) for x in self.active_waypoint)
        wps_r = tuple(tuple(round(float(c), 2) for c in w) for w in self.waypoints)
        fe = self.free_env
        free_env_sig = (
            float(fe.get("target_speed", 0.0)),
            float(fe.get("target_alt", 2.0)),
            float(fe.get("target_yaw_deg", 0.0)),
            bool(fe.get("glide", False)),
        )
        manual_sig = tuple((k, round(float(v), 2)) for k, v in self.manual_cmd.items())
        session_sig: Tuple[Any, ...] = (
            alpha_rl_r,
            glide_latched,
            self.infinite_battery,
            self._low_batt_landing,
            free_env_sig,
            wind_base_r,
            turb_sigma_r,
            self.wind_user_override,
            mass_scale_r,
            aero_scale_r,
            self.fault_wing,
            fault_health_r,
            fault_stuck_r,
            self.waypoint_patrol,
            self.waypoint_idx,
            active_wp_r,
            wps_r,
            manual_sig,
        )
        emit_session = (not self.delta_session) or (session_sig != self._last_sent_session_sig)

        payload: Dict[str, Any] = {
            "t": round(float(sim.sim_time[0].item()), 3),
            "ep_t": round(float(self.env.ep_time[0].item()), 3),
            "running": self.running,
            "time_scale": self.time_scale,
            "stream_hz": self.stream_hz,
            "rust_accel": self._fast_sim is not None,
            "control_mode": self.control_mode,
            "primary_mode": self.primary_mode,
            "flight_phase": self.flight_phase,
            "crash_reason": self.crash_reason,
            "run_mode": self.run_mode,
            "benchmark_duration_s": round(self.benchmark_duration_s, 1),
            "benchmark_result": self.benchmark_result,
            "policy_loaded": self.policy_loaded,
            "policy_id": self.policy_id,
            "policy_label": self.policy_label,
            "policy_status_msg": self.policy_status_msg,
            "free_flight": self.free_flight,
            "task_id": self.task_id,
            "task_name": (
                f"RC · {self.rc.flight_submode.upper()}" if self.control_mode == "rc"
                else ("WAYPOINT" if self.control_mode == "waypoint"
                      else ("WIND TUNNEL" if self.control_mode == "manual"
                            else CONSOLE_TASK_NAMES.get(self.task_id, "Hover+Gust")))
            ),
            "alpha_rl": round(eff_alpha_report, 2),
            "alpha_override_reason": alpha_reason,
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
                "wing_stalled": [bool(x) for x in sim.last_wing_stalled[0].tolist()],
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

        if emit_session:
            payload["session"] = {
                "alpha_rl_setting": alpha_rl_r,
                "glide_latched": glide_latched,
                "infinite_battery": self.infinite_battery,
                "low_batt_landing": self._low_batt_landing,
                "free_env": dict(self.free_env),
                "wind_base": list(wind_base_r),
                "turb_sigma": turb_sigma_r,
                "wind_user_override": self.wind_user_override,
                "mass_scale": mass_scale_r,
                "aero_scale": aero_scale_r,
                "fault_wing": self.fault_wing,
                "fault_health": fault_health_r,
                "fault_stuck_deg": fault_stuck_r,
                "waypoint_patrol": self.waypoint_patrol,
                "waypoint_idx": self.waypoint_idx,
                "active_waypoint": list(active_wp_r),
                "waypoints": [list(w) for w in wps_r],
                "manual": dict(manual_sig),
            }
            self._last_sent_session_sig = session_sig

        if self._ref_path_dirty:
            payload["ref_path"] = self._build_reference_path()
            self._ref_path_dirty = False

        if self._payload_needs_sanitize or self.flight_phase == "CRASHED":
            payload = _sanitize_payload_numbers(payload)
            if self.flight_phase != "CRASHED":
                self._payload_needs_sanitize = False

        return payload


@app.get("/api/health")
def api_health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "rust_accel": HAS_RUST_CORE,
        "orjson": _orjson is not None,
        "checkpoint_ready": CKPT_PATH.exists(),
        "uvlm_calibrated": (RESULTS_DIR / "uvlm_calibration.json").exists(),
        "rl_results_ready": (RESULTS_DIR / "rl_ablation_summary.json").exists(),
    }


@app.get("/api/config")
def api_config() -> Dict[str, Any]:
    global _CONFIG_CACHE
    with _CACHE_LOCK:
        if _CONFIG_CACHE is not None:
            return _CONFIG_CACHE
    cfg = _load_calibrated_cfg()
    out = {
        "summary": cfg.to_summary_dict(),
        "aero": dict(cfg.aero.__dict__),
        "tasks": TASK_NAMES,
        "console_tasks": CONSOLE_TASK_NAMES,
        "manual_presets": MANUAL_PRESETS,
        "bounds": {
            "manual": {k: [lo, hi] for k, (lo, hi) in MANUAL_BOUNDS.items()},
            "wind_base": [-5.0, 5.0],
            "turb_sigma": [0.0, 3.0],
            "mass_scale": [0.70, 1.40],
            "aero_scale": [0.70, 1.40],
            "time_scale": [0.05, 2.0],
            "alpha_rl": [0.0, 1.0],
            "fault_health": [0.0, 1.0],
            "fault_stuck_deg": [-25.0, 25.0],
            "waypoint_xz": [-20.0, 20.0],
            "waypoint_y": [0.5, 9.0],
            "free_env": {
                "target_speed": [0.0, 6.5],
                "target_alt": [0.8, 6.0],
                "target_yaw_deg": [-180.0, 180.0],
            },
        },
    }
    with _CACHE_LOCK:
        _CONFIG_CACHE = out
    return out


@app.get("/api/policies")
def api_policies(refresh: bool = False) -> Dict[str, Any]:
    return {"policies": discover_policies(force_refresh=refresh)}


@app.get("/api/experiments/summary")
def api_experiments_summary() -> Dict[str, Any]:
    global _EXP_SUMMARY_CACHE
    with _CACHE_LOCK:
        if _EXP_SUMMARY_CACHE is not None:
            return _EXP_SUMMARY_CACHE
    out: Dict[str, Any] = {}
    for key, candidates in [
        ("uvlm", ["uvlm_calibration.json"]),
        ("sysid", ["bench_sysid.json"]),
        ("rl_ablation", ["rl_ablation_summary.json"]),
        ("ablation_matrix", ["ablation_matrix_s42.json", "ablation/ablation_matrix_s42.json"]),
        ("ood_summary", ["ood_summary.json", "ood/ood_summary.json"]),
        ("flagship_selection", ["flagship_selection.json"]),
    ]:
        data = None
        for fname in candidates:
            p = RESULTS_DIR / fname
            if p.exists():
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                except Exception as exc:
                    logger.warning("Failed to parse %s: %s", p, exc)
                break
        out[key] = data
    with _CACHE_LOCK:
        _EXP_SUMMARY_CACHE = out
    return out


@app.websocket("/ws/sim")
async def ws_sim(websocket: WebSocket) -> None:
    global _ACTIVE_WS_COUNT
    origin = websocket.headers.get("origin", "")
    if origin and not _is_origin_allowed(origin):
        await websocket.close(code=1008, reason="Origin not allowed")
        return

    rejected = False
    with _WS_LOCK:
        if _ACTIVE_WS_COUNT >= MAX_WS_SESSIONS:
            rejected = True
        else:
            _ACTIVE_WS_COUNT += 1
    if rejected:
        # Release _WS_LOCK BEFORE any await so concurrent handshakes/disconnects can never deadlock
        try:
            await websocket.accept()
            await websocket.close(code=1013, reason="Too many active simulation sessions")
        except Exception:
            pass
        return

    try:
        await websocket.accept()
        _configure_realtime_torch_threads()
        session = await asyncio.to_thread(LiveDigitalTwinSession)
        lock = threading.Lock()
        send_lock = asyncio.Lock()
        wake_ev = asyncio.Event()

        def _tick_session() -> Tuple[str, bool, int]:
            with lock:
                frame = session.step_and_pack()
                active = session.running and session.flight_phase != "CRASHED"
                hz = session.stream_hz
            if _orjson is not None:
                text = _orjson.dumps(frame).decode("utf-8")
            else:
                text = json.dumps(frame, separators=(",", ":"))
            return text, active, hz

        async def _send_ws_text(text: str) -> None:
            async with send_lock:
                await asyncio.wait_for(websocket.send_text(text), timeout=5.0)

        async def _send_error(message: str) -> None:
            err_payload = {"type": "error", "message": message}
            err_txt = _orjson.dumps(err_payload).decode("utf-8") if _orjson is not None else json.dumps(err_payload)
            try:
                await _send_ws_text(err_txt)
            except Exception:
                pass

        policy_req_gen = 0
        catalog_req_gen = 0
        bg_tasks: set[asyncio.Task[Any]] = set()

        def _spawn_bg(coro: Any) -> None:
            task = asyncio.create_task(coro)
            bg_tasks.add(task)
            task.add_done_callback(bg_tasks.discard)

        async def _load_and_swap_policy(pid: str, req_gen: int, base_catalog_gen: int, force_refresh: bool = False) -> None:
            try:
                # Heavy disk I/O + torch.load + Rust GRU conversion run OFF-LOCK in worker thread
                bundle = await asyncio.to_thread(session.prepare_policy_load, pid, force_refresh)
                with lock:
                    if req_gen != policy_req_gen:
                        return
                    session.apply_prepared_policy(bundle, update_catalog=(base_catalog_gen == catalog_req_gen))
                wake_ev.set()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Background policy load failed for %s: %s", pid, exc)

        async def _refresh_catalog_bg(req_gen: int) -> None:
            try:
                catalog = await asyncio.to_thread(session.prepare_policy_catalog, True)
                with lock:
                    if req_gen != catalog_req_gen:
                        return
                    session.apply_policy_catalog(catalog)
                wake_ev.set()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Background policy catalog refresh failed: %s", exc)

        async def _receiver() -> None:
            nonlocal policy_req_gen, catalog_req_gen
            try:
                while True:
                    raw = await websocket.receive_text()
                    try:
                        msg = _orjson.loads(raw) if _orjson is not None else json.loads(raw)
                        if not isinstance(msg, dict):
                            await _send_error("Expected JSON object message")
                            continue
                        mtype = msg.get("type", "")
                        if mtype == "select_policy":
                            pid = str(msg.get("policy_id", "classical"))
                            is_classical = (pid == "classical")
                            with lock:
                                policy_req_gen += 1
                                gen = policy_req_gen
                                cgen_snap = catalog_req_gen
                                if is_classical:
                                    # Fast-path switch to classical takes microseconds and needs no disk I/O
                                    session.apply_prepared_policy({
                                        "pid": "classical",
                                        "auto": False,
                                        "catalog": session.available_policies,
                                        "entry": None,
                                        "policy": None,
                                        "fast_actor": None,
                                        "error": "",
                                    }, update_catalog=False)
                            if is_classical:
                                wake_ev.set()
                                continue
                            _spawn_bg(_load_and_swap_policy(pid, gen, cgen_snap, force_refresh=False))
                        elif mtype == "refresh_policies":
                            with lock:
                                catalog_req_gen += 1
                                cgen = catalog_req_gen
                            _spawn_bg(_refresh_catalog_bg(cgen))
                        else:
                            gen = 0
                            cgen_snap = 0
                            with lock:
                                deferred_pid = session.handle_message(msg, defer_policy_io=True)
                                cancel_pending_policy = False
                                if mtype == "set_params":
                                    raw_m = msg.get("primary_mode") or msg.get("control_mode")
                                    if raw_m in ("classical", "manual", "wind_tunnel"):
                                        cancel_pending_policy = True
                                    elif "alpha_rl" in msg and _safe_float(msg["alpha_rl"], 1.0, 0.0, 1.0) <= 1e-6:
                                        cancel_pending_policy = True
                                elif mtype == "set_manual_preset":
                                    cancel_pending_policy = True
                                if cancel_pending_policy:
                                    policy_req_gen += 1
                                if deferred_pid is not None:
                                    policy_req_gen += 1
                                    gen = policy_req_gen
                                    cgen_snap = catalog_req_gen
                            wake_ev.set()
                            if deferred_pid is not None:
                                _spawn_bg(_load_and_swap_policy(deferred_pid, gen, cgen_snap, force_refresh=False))
                    except (json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
                        logger.debug("Ignored malformed WS message: %s", exc)
                        await _send_error(f"Malformed message: {exc}")
            except (WebSocketDisconnect, RuntimeError, ConnectionResetError):
                pass
            except Exception as exc:
                logger.warning("WS receiver stopped unexpectedly: %s", exc)
            finally:
                wake_ev.set()

        recv_task = asyncio.create_task(_receiver())
        next_deadline = time.perf_counter()
        timer_guard = _WinHighResTimer()
        try:
            while not recv_task.done():
                wake_ev.clear()
                # Direct ~1.1 ms Rust step avoids 100 Hz thread-pool jitter; fallback/TCN/MLP offload to worker thread
                if session.is_fast_tick_eligible():
                    frame_text, is_active, stream_hz = _tick_session()
                else:
                    frame_text, is_active, stream_hz = await asyncio.to_thread(_tick_session)
                await _send_ws_text(frame_text)
                if is_active:
                    timer_guard.acquire()
                    target_period = 1.0 / max(20, min(120, stream_hz))
                    now = time.perf_counter()
                    next_deadline += target_period
                    if now - next_deadline > 0.05:
                        next_deadline = now
                    sleep_s = next_deadline - now
                    if sleep_s > 0.0005:
                        await asyncio.sleep(sleep_s)
                else:
                    # Release 1 ms Windows timer while paused/crashed at 4 Hz idle heartbeat
                    timer_guard.release()
                    try:
                        await asyncio.wait_for(wake_ev.wait(), timeout=0.25)
                    except asyncio.TimeoutError:
                        pass
                    next_deadline = time.perf_counter()
        except (WebSocketDisconnect, ConnectionResetError, asyncio.TimeoutError):
            pass
        except Exception as exc:
            logger.warning("WS simulation stream terminated: %s", exc)
            try:
                await websocket.close(code=1011)
            except Exception:
                pass
        finally:
            timer_guard.release()
            recv_task.cancel()
            pending_bg = list(bg_tasks)
            for t in pending_bg:
                t.cancel()
            await asyncio.gather(recv_task, *pending_bg, return_exceptions=True)
    finally:
        with _WS_LOCK:
            _ACTIVE_WS_COUNT = max(0, _ACTIVE_WS_COUNT - 1)


if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
