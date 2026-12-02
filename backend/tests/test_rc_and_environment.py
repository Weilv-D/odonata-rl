"""Tests for 8-Channel RC (SBUS/CRSF), Coupled Physics Mechanics, and 5-Mode WebSocket API."""
from __future__ import annotations

import math
import pytest
import torch
from fastapi.testclient import TestClient

from backend.aero.config import OdonataConfig
from backend.aero.ubet_sim import VectorizedDragonflySim
from backend.api.server import LiveDigitalTwinSession, app
from backend.control.rc_protocol import (
    decode_crsf_rc_frame,
    decode_sbus_frame,
    encode_crsf_rc_frame,
    encode_sbus_frame,
)


def test_sbus_and_crsf_roundtrip_and_crc() -> None:
    pwms_in = [1100, 1500, 1750, 1250, 1000, 2000, 1620, 1500]
    sbus = encode_sbus_frame(pwms_in, frame_lost=True, failsafe=True)
    assert len(sbus) == 25
    pwms_out, fl, fs = decode_sbus_frame(sbus)
    assert fl is True and fs is True
    for a, b in zip(pwms_in, pwms_out[:8]):
        assert abs(a - b) <= 2

    crsf = encode_crsf_rc_frame(pwms_in)
    assert len(crsf) == 26
    pwms_c = decode_crsf_rc_frame(crsf)
    for a, b in zip(pwms_in, pwms_c[:8]):
        assert abs(a - b) <= 2

    # Corrupt 1 byte and verify CRC8 rejects frame
    bad = bytearray(crsf)
    bad[5] ^= 0xFF
    with pytest.raises(ValueError):
        decode_crsf_rc_frame(bytes(bad))

    # Corrupt sync byte and verify CRSF sync-byte guard rejects frame
    bad_sync = bytearray(crsf)
    bad_sync[0] = 0x00
    with pytest.raises(ValueError):
        decode_crsf_rc_frame(bytes(bad_sync))


def test_recoil_ground_effect_thermal_and_lipo() -> None:
    cfg = OdonataConfig()
    sim = VectorizedDragonflySim(cfg, num_envs=2, dt=0.002, device="cpu")
    sim.enable_inertial_recoil = True
    sim.enable_ground_effect = True
    sim.enable_thermal = True

    # Env 0: in-phase dPhi=0 deg near ground (y=0.25m); Env 1: counter-stroking dPhi=180 deg inside thermal
    sim.reset(init_pitch_rad=0.45, init_freq=13.0, init_dphi_deg=0.0)
    sim.pos[0] = torch.tensor([0.0, 0.25, 0.0])
    sim.pos[1] = torch.tensor([3.5, 3.0, 4.5])
    sim.psi_h[1] = 3.14159265

    cmd = torch.zeros((2, 8))
    cmd[:, 0] = 13.0
    cmd[0, 1] = 0.0
    cmd[1, 1] = 180.0

    rec0, rec1 = [], []
    for _ in range(80):
        sim.step(cmd, free_flight=True)
        sim.pos[0, 1] = 0.25
        sim.pos[1] = torch.tensor([3.5, 3.0, 4.5])
        rec0.append(abs(float(sim.last_recoil_y[0].item())))
        rec1.append(abs(float(sim.last_recoil_y[1].item())))

    # Counter-stroking (180 deg) cancels vertical wing inertial recoil vs in-phase (0 deg)
    assert sum(rec1) < sum(rec0) * 0.25
    # Ground effect strong at y=0.25m, negligible at y=3.0m
    assert float(sim.last_ground_effect_pct[0].item()) > 8.0
    assert float(sim.last_ground_effect_pct[1].item()) < 1.0
    # Thermal updraft active inside column (3.5, 4.5)
    assert float(sim.last_thermal_updraft[1].item()) > 1.5
    # 2S LiPo discharge & structural load envelope
    assert float(sim.batt_mah_used[0].item()) > 0.0
    assert float(sim.last_root_load_pct[0].item()) > 0.0


def _recv_until(ws, predicate, max_frames: int = 30):
    last = {}
    for _ in range(max_frames):
        last = ws.receive_json()
        if predicate(last):
            return last
    raise AssertionError(f"WS predicate not met within {max_frames} frames")


def test_websocket_rc_waypoint_windtunnel_and_singlestep() -> None:
    client = TestClient(app)
    with client.websocket_connect("/ws/sim") as ws:
        f0 = ws.receive_json()
        assert "physics" in f0 and "structural" in f0 and "powertrain" in f0 and "rc" in f0

        ws.send_json({"type": "set_params", "control_mode": "rc"})
        sbus_hex = encode_sbus_frame([1600, 1700, 1550, 1500, 1000, 2000, 1500, 1500]).hex()
        ws.send_json({"type": "rc_input", "sbus_hex": sbus_hex})
        ws.send_json({"type": "set_params", "physics": {"thermal": True, "sensor_noise": True}})
        f1 = _recv_until(
            ws,
            lambda f: f.get("control_mode") == "rc"
            and f["rc"].get("source") == "sbus"
            and f["physics"].get("thermal_on") is True
            and f["sensors"].get("noise_on") is True,
        )
        assert f1["rc"]["source"] == "sbus"
        assert abs(f1["rc"]["pwm"][0] - 1600) <= 3
        assert abs(f1["rc"]["pwm"][1] - 1700) <= 3
        assert "sensors" in f1

        ws.send_json({"type": "set_waypoint", "pos": [2.5, 2.2, 3.0]})
        ws.send_json({"type": "set_params", "running": False})
        f_wp_paused = _recv_until(ws, lambda f: f.get("control_mode") == "waypoint" and f.get("running") is False)
        ep_before = f_wp_paused["ep_t"]
        ws.send_json({"type": "step_once"})
        f2 = _recv_until(ws, lambda f: f["ep_t"] > ep_before + 0.015)
        assert abs((f2["ep_t"] - ep_before) - 0.020) < 1e-3

        ws.send_json({
            "type": "set_params",
            "running": True,
            "control_mode": "manual",
            "free_flight": False,
            "manual": {"freq": 10.0, "dphi_deg": 90.0},
        })
        f3 = _recv_until(ws, lambda f: f.get("control_mode") == "manual" and f.get("free_flight") is False)
        assert len(f3["physics"]["balance_force_N"]) == 3
        assert abs(f3["cmd_total"][0] - 10.0) < 0.2


def test_session_fault_persistence_wind_restore_and_timescale() -> None:
    from backend.api.server import LiveDigitalTwinSession

    sess = LiveDigitalTwinSession()

    # 1) Task 3 (Stall+Fault) mid-flight FR fault must stay active across subsequent frames
    sess.handle_message({"type": "reset", "task_id": 3})
    n_frames_180 = int(round(1.80 * sess.stream_hz))  # 1.80s > 1.5s fault trigger at any stream_hz
    for _ in range(n_frames_180):
        f = sess.step_and_pack()
    assert f["servo_health"][1] < 0.5
    f_next = sess.step_and_pack()
    assert f_next["servo_health"][1] < 0.5

    # 2) Switching out of manual wind tunnel must restore user wind_base (no leaked headwind)
    sess.handle_message({"type": "set_params", "control_mode": "manual", "free_flight": False, "manual": {"airspeed": 8.5}})
    sess.step_and_pack()
    assert float(sess.env.sim.wind_base[0, 2].item()) < -5.0
    sess.handle_message({"type": "set_params", "control_mode": "residual_rl", "free_flight": True})
    assert abs(float(sess.env.sim.wind_base[0, 2].item())) < 1e-6

    # 3) Exact fractional accumulator at time_scale=0.25 (1.25 substeps/frame at 100 Hz -> exact 8 frames = 0.020s)
    sess.handle_message({"type": "reset", "task_id": 0})
    sess.handle_message({"type": "set_params", "time_scale": 0.25})
    sess.handle_message({"type": "trigger_gust", "magnitude": 3.0, "angle_deg": 0.0, "duration_s": 1.0})
    for _ in range(7):
        f_mid = sess.step_and_pack()
    assert f_mid["t"] < 0.020
    assert abs(f_mid["ep_t"] - 0.0) < 1e-4
    f_slow = sess.step_and_pack()
    assert abs(f_slow["t"] - 0.020) < 1e-4
    assert abs(f_slow["ep_t"] - 0.020) < 1e-4
    assert float(torch.linalg.norm(sess.env.sim.wind_gust[0]).item()) > 0.05

    # 4) Long-horizon exactness across arbitrary non-integer time scales (< 1 substep = 0.002s drift over 80 frames)
    for ts in (0.10, 0.25, 0.50, 1.50):
        sess.handle_message({"type": "reset", "task_id": 0})
        sess.handle_message({"type": "set_params", "time_scale": ts})
        for _ in range(80):
            f_ts = sess.step_and_pack()
        expected_t = 80.0 * ts / sess.stream_hz
        assert abs(f_ts["t"] - expected_t) <= sess.env.sim.dt + 1e-4

    # 5) step_once from a mid-control-boundary paused frame completes an exact 50 Hz step (+0.020s ep_t)
    sess.handle_message({"type": "reset", "task_id": 0})
    sess.handle_message({"type": "set_params", "time_scale": 1.0})
    f_half = sess.step_and_pack()  # 5 substeps (mid-boundary: ep_t == 0.0, t == 0.010)
    assert abs(f_half["t"] - 0.010) < 1e-4
    sess.handle_message({"type": "set_params", "running": False})
    sess.handle_message({"type": "step_once"})
    f_step = sess.step_and_pack()
    assert abs(f_step["ep_t"] - 0.020) < 1e-4
    assert abs(f_step["t"] - 0.020) < 1e-4


def test_rc_safety_invariants_and_malformed_ws_resilience() -> None:
    from backend.api.server import LiveDigitalTwinSession

    # KILL must override failsafe (never spin up when disarmed), and STABILIZE->POS-HOLD must latch pose
    sess = LiveDigitalTwinSession()
    sess.handle_message({"type": "set_params", "control_mode": "rc"})
    sess.handle_message({"type": "rc_input", "roll": 0.0, "pitch": 0.0, "throttle": 0.5, "yaw": 0.0, "flight_mode": "pos_hold", "arm_state": "kill"})
    sess.handle_message({"type": "trigger_failsafe", "active": True})
    f_kill = sess.step_and_pack()
    assert f_kill["cmd_total"][0] == 0.0

    # Clear failsafe, fly away in stabilize, then return to pos_hold -> hold target latches near craft
    sess.handle_message({"type": "trigger_failsafe", "active": False})
    sess.handle_message({"type": "rc_input", "flight_mode": "stabilize", "arm_state": "armed", "throttle": 0.7})
    sess.env.sim.pos[0] = torch.tensor([4.5, 2.8, -3.0])
    sess.step_and_pack()
    sess.handle_message({"type": "rc_input", "flight_mode": "pos_hold", "arm_state": "armed", "throttle": 0.5})
    f_hold = sess.step_and_pack()
    assert abs(f_hold["target_pos"][0] - 4.5) < 0.6
    assert abs(f_hold["target_pos"][2] + 3.0) < 0.6

    # T-C05 FIX: Malformed WS messages emit error receipt AND _receiver() stays genuinely alive for valid commands!
    client = TestClient(app)
    with client.websocket_connect("/ws/sim") as ws:
        ws.receive_json()
        ws.send_text("{bad json")
        ws.send_json({"type": "rc_input", "crsf_hex": "deadbeef"})
        ws.send_json({"type": "rc_input", "pwm": [1500, 1500]})
        # Verify server emits structured error receipts (B-P2-06) without closing socket
        saw_error = False
        for _ in range(15):
            msg = ws.receive_json()
            if msg.get("type") == "error":
                saw_error = True
                break
        assert saw_error

        # Send a real valid command AFTER malformed messages and verify server applies it
        ws.send_json({"type": "set_params", "alpha_rl": 0.37})
        applied = False
        for _ in range(40):
            f_ok = ws.receive_json()
            if "telemetry" in f_ok and abs(f_ok.get("session", {}).get("alpha_rl_setting", -1.0) - 0.37) < 1e-2:
                applied = True
                break
        assert applied, "WS _receiver() failed to process valid command after malformed messages"


def test_abdomen_yaw_damping_and_ground_accel() -> None:
    cfg = OdonataConfig()
    sim = VectorizedDragonflySim(cfg, num_envs=1, dt=0.002, device="cpu")
    sim.reset(init_pos=torch.tensor([[0.0, 0.11, 0.0]]), init_pitch_rad=0.08, init_freq=0.0)
    cmd = torch.zeros((1, 8))
    out = sim.step(cmd, free_flight=True)
    # Sitting on landing gear should produce ~+1g upward specific force on accelerometer
    assert float(sim.last_body_accel[0, 1].item()) > 8.0

    # Forward flight with +wy (left yaw rate) must yield negative yaw damping torque from abdomen tail
    sim.reset(init_pos=torch.tensor([[0.0, 2.0, 0.0]]), init_pitch_rad=0.0, init_freq=0.0)
    sim.vel[0, 2] = 6.0
    sim.omega[0, 1] = 2.0
    out_yaw = sim.step(cmd, free_flight=False)
    assert float(out_yaw["torque_body"][0, 1].item()) < -1e-4


def test_rc_timescale_rth_alpha_and_boundary_shear_telemetry() -> None:
    # 1) RC 2.0x and non-integer 1.5x / 0.75x time_scale integrate yaw target by exact dt_eff (T-H05)
    for ts_rc in (2.0, 1.5, 0.75):
        sess = LiveDigitalTwinSession()
        sess.handle_message({"type": "set_params", "control_mode": "rc", "time_scale": ts_rc})
        sess.handle_message({"type": "rc_input", "yaw": 1.0, "flight_mode": "pos_hold", "arm_state": "armed"})
        yaw_before = sess.rc_hold_yaw
        n_frames = 20
        for _ in range(n_frames):
            sess.step_and_pack()
        dyaw = math.atan2(math.sin(sess.rc_hold_yaw - yaw_before), math.cos(sess.rc_hold_yaw - yaw_before))
        expected_dyaw = 1.9 * (n_frames * ts_rc / sess.stream_hz)
        assert abs(dyaw - expected_dyaw) < 0.045, f"RC yaw drift at time_scale={ts_rc}: got {dyaw}, exp {expected_dyaw}"

    # 2) RTH + STABILIZE reports consistent alpha_rl when paused vs running
    sess_rth = LiveDigitalTwinSession()
    sess_rth.handle_message({"type": "set_params", "control_mode": "rc", "running": False})
    sess_rth.handle_message({"type": "rc_input", "flight_mode": "stabilize", "alpha_switch": 1.0, "arm_state": "rth"})
    f_paused = sess_rth.step_and_pack()
    sess_rth.handle_message({"type": "set_params", "running": True})
    f_running = sess_rth.step_and_pack()
    assert f_paused["alpha_rl"] == f_running["alpha_rl"]

    # 3) Boundary-layer wind shear is accurately reflected in telemetry wind_world
    sess_sh = LiveDigitalTwinSession()
    sess_sh.handle_message({
        "type": "set_params",
        "wind_base": [2.0, 0.0, 0.0],
        "turb_sigma": 0.0,
        "physics": {"boundary_shear": True},
    })
    sess_sh.env.sim.pos[0, 1] = 8.0
    f_sh = sess_sh.step_and_pack()
    expected_wx = 2.0 * ((8.0 / 2.0) ** 0.15)
    assert abs(f_sh["wind_world"][0] - expected_wx) < 0.05


def test_session_authoritative_state_rma_and_nan_sanitization() -> None:
    sess = LiveDigitalTwinSession()

    # 1) Task 0 reset preserves calibrated 0.8 m/s crosswind and 0.85 turbulence unless user overrides
    sess.handle_message({"type": "reset", "task_id": 0})
    f0 = sess.step_and_pack()
    assert f0["session"]["wind_user_override"] is False
    assert abs(f0["session"]["wind_base"][0] - 0.8) < 1e-3
    assert abs(f0["session"]["turb_sigma"] - 0.85) < 1e-3

    # User wind override sticks across reset, and reset_wind restores task defaults
    sess.handle_message({"type": "set_params", "wind_base": [-1.5, 0.0, 0.5], "turb_sigma": 0.1})
    sess.handle_message({"type": "reset", "task_id": 0})
    f_ov = sess.step_and_pack()
    assert f_ov["session"]["wind_user_override"] is True
    assert abs(f_ov["session"]["wind_base"][0] + 1.5) < 1e-3
    sess.handle_message({"type": "reset_wind"})
    f_rst = sess.step_and_pack()
    assert f_rst["session"]["wind_user_override"] is False
    assert abs(f_rst["session"]["wind_base"][0] - 0.8) < 1e-3

    # 2) Manual presets echo exact manual_cmd back in session.manual
    sess.handle_message({"type": "set_manual_preset", "preset": "stall"})
    f_st = sess.step_and_pack()
    assert f_st["control_mode"] == "manual"
    assert abs(f_st["session"]["manual"]["body_pitch_deg"] - 22.0) < 1e-3
    assert abs(f_st["session"]["manual"]["theta_FL_deg"] - 18.0) < 1e-3

    # 3) NaN / Inf inputs are rejected cleanly without corrupting state
    sess.handle_message({
        "type": "set_params",
        "alpha_rl": float("nan"),
        "time_scale": float("inf"),
        "manual": {"freq": float("nan"), "airspeed": 999.0},
    })
    assert 0.0 <= sess.alpha_rl <= 1.0
    assert 0.05 <= sess.time_scale <= 2.0
    assert 0.0 <= sess.manual_cmd["freq"] <= 16.5
    assert sess.manual_cmd["airspeed"] == 12.0

    # 4) RMA & anti-aliased IMU telemetry present and well-formed
    sess.handle_message({"type": "set_params", "control_mode": "residual_rl"})
    sess.handle_message({"type": "reset", "task_id": 0})
    f_rl = sess.step_and_pack()
    assert len(f_rl["rma"]["wind_est_mps"]) == 3
    assert len(f_rl["rma"]["health_est"]) == 4
    assert "base_gate" not in f_rl["session"]
    assert len(f_rl["sensors"]["gyro_filt"]) == 3
    assert len(f_rl["sensors"]["accel_filt"]) == 3

    # 5) Plant mass/aero scale reflects directly in RMA tw_true, and waypoint delete/goto work cleanly
    sess.handle_message({"type": "set_params", "mass_scale": 1.2, "aero_scale": 0.9})
    f_sc = sess.step_and_pack()
    assert abs(f_sc["session"]["mass_scale"] - 1.2) < 1e-3
    assert abs(f_sc["session"]["aero_scale"] - 0.9) < 1e-3
    assert abs(f_sc["rma"]["tw_true"] - (0.9 / 1.2)) < 0.01
    sess.handle_message({"type": "reset_plant_scale"})
    f_sc2 = sess.step_and_pack()
    assert abs(f_sc2["session"]["mass_scale"] - 1.0) < 1e-3

    n_wp0 = len(f_sc2["session"]["waypoints"])
    sess.handle_message({"type": "goto_waypoint", "index": 1})
    f_wp = sess.step_and_pack()
    assert f_wp["control_mode"] == "waypoint"
    assert f_wp["session"]["waypoint_idx"] == 1
    sess.handle_message({"type": "delete_waypoint", "index": 0})
    f_wp2 = sess.step_and_pack()
    assert len(f_wp2["session"]["waypoints"]) == n_wp0 - 1

    sess.handle_message({"type": "set_manual_preset", "preset": "hover"})
    f_hv = sess.step_and_pack()
    assert abs(f_hv["session"]["manual"]["dphi_deg"] - 180.0) < 1e-3


def test_console_v2_continuous_lifecycle_benchmark_battery_and_policies() -> None:
    from backend.api.server import LiveDigitalTwinSession, app
    from backend.aero.ubet_sim import euler_to_quat_yxz

    # 1) /api/policies endpoint discovers classical + classifies checkpoints cleanly
    client = TestClient(app)
    r_pol = client.get("/api/policies")
    assert r_pol.status_code == 200
    pols = r_pol.json()["policies"]
    assert any(p["id"] == "classical" and p["compatible"] for p in pols)

    # 2) Continuous mode flies smoothly BEYOND 10.0s without forced reset!
    sess = LiveDigitalTwinSession()
    sess.handle_message({"type": "set_params", "run_mode": "continuous"})
    sess.handle_message({"type": "reset", "task_id": 0})
    sess.env.ep_time[0] = 9.96
    for _ in range(int(round(0.10 * sess.stream_hz))):
        f_cont = sess.step_and_pack()
    assert f_cont["ep_t"] > 10.04
    assert f_cont["flight_phase"] == "FLYING"
    assert f_cont["benchmark_result"] is None

    # 3) Explicit Timed Benchmark mode pauses on completion with a structured scorecard
    sess.handle_message({"type": "start_benchmark", "task_id": 0, "duration_s": 5.0})
    sess.env.ep_time[0] = 4.96
    for _ in range(int(round(0.08 * sess.stream_hz))):
        f_bm = sess.step_and_pack()
    assert f_bm["running"] is False
    assert f_bm["benchmark_result"] is not None
    assert f_bm["benchmark_result"]["completed"] is True
    assert f_bm["benchmark_result"]["survived"] is True

    # 4) Lifecycle state machine: IDLE -> TAKEOFF -> FLYING, plus CRASHED pause (no silent teleport)
    sess.handle_message({"type": "set_params", "run_mode": "continuous"})
    sess.handle_message({"type": "flight_action", "action": "reset_ground"})
    f_idle = sess.step_and_pack()
    assert f_idle["flight_phase"] == "IDLE"
    assert f_idle["cmd_total"][0] == 0.0

    sess.handle_message({"type": "flight_action", "action": "takeoff"})
    f_to = sess.step_and_pack()
    assert f_to["flight_phase"] == "TAKEOFF"
    assert f_to["cmd_total"][0] > 5.0

    # Inject extreme upset -> transitions to CRASHED and pauses cleanly
    sess.flight_phase = "FLYING"
    sess.env.sim.quat[0] = euler_to_quat_yxz(torch.tensor([0.0]), torch.tensor([1.50]), torch.tensor([0.0]))[0]
    f_cr = sess.step_and_pack()
    assert f_cr["flight_phase"] == "CRASHED"
    assert f_cr["running"] is False
    assert len(f_cr["crash_reason"]) > 0

    # 5) Realistic battery persists across reset_air; low SoC triggers auto-landing; infinite_battery locks 100%
    sess.handle_message({"type": "flight_action", "action": "reset_air"})
    cap = float(sess.env.sim.batt_cap_mah)
    sess.env.sim.batt_mah_used[0] = 0.35 * cap
    sess.env.sim.batt_soc[0] = 0.65
    sess.handle_message({"type": "flight_action", "action": "reset_air"})
    f_b1 = sess.step_and_pack()
    assert f_b1["powertrain"]["soc_pct"] < 70.0

    sess.env.sim.batt_mah_used[0] = 0.99 * cap
    sess.env.sim.batt_soc[0] = 0.01
    f_lb = sess.step_and_pack()
    assert f_lb["flight_phase"] == "LANDING"
    assert f_lb["session"]["low_batt_landing"] is True

    sess.handle_message({"type": "set_params", "infinite_battery": True})
    f_inf = sess.step_and_pack()
    assert f_inf["powertrain"]["soc_pct"] == 100.0
    assert f_inf["session"]["infinite_battery"] is True

    # 6) T1 continuous Stadium loop & T4 Free Envelope produce valid goals & reference paths
    sess.handle_message({"type": "set_params", "run_mode": "continuous"})
    sess.handle_message({"type": "reset", "task_id": 1})
    f_t1 = sess.step_and_pack()
    assert "ref_path" in f_t1 and len(f_t1["ref_path"]) > 50

    sess.handle_message({"type": "reset", "task_id": 4})
    sess.handle_message({"type": "set_params", "free_env": {"target_speed": 4.5, "target_alt": 3.0, "glide": False}})
    f_t4 = sess.step_and_pack()
    assert abs(f_t4["target_speed"] - 4.5) < 0.1
    assert abs(f_t4["target_pos"][1] - 3.0) < 0.1


def test_console_v3_abort_hold_waypoint_takeoff_and_disturbance_reset() -> None:
    """Verify console safety invariants: RC alpha non-clobber, abort_hold, IDLE->waypoint takeoff, delete_waypoint, LANDING descent, Failsafe IDLE."""
    from backend.api.server import LiveDigitalTwinSession

    sess = LiveDigitalTwinSession()

    # 1) Unchanged 30 Hz virtual ticks must NOT clobber slider, while active switch flip DOES take effect (T-H05)
    sess.handle_message({"type": "set_params", "primary_mode": "rc"})
    sess.handle_message({"type": "rc_input", "roll": 0.0, "pitch": 0.0, "throttle": 0.5, "yaw": 0.0, "alpha_switch": 1.0, "source": "virtual"})
    sess.handle_message({"type": "set_params", "alpha_rl": 0.35})
    sess.handle_message({"type": "rc_input", "roll": 0.1, "pitch": 0.0, "throttle": 0.5, "yaw": 0.0, "alpha_switch": 1.0, "source": "virtual"})
    f_rc = sess.step_and_pack()
    assert abs(f_rc["session"]["alpha_rl_setting"] - 0.35) < 1e-2
    # Flipping CH6 to 0.5 MUST take effect immediately!
    sess.handle_message({"type": "rc_input", "roll": 0.0, "pitch": 0.0, "throttle": 0.5, "yaw": 0.0, "alpha_switch": 0.5, "source": "virtual"})
    f_rc2 = sess.step_and_pack()
    assert abs(f_rc2["session"]["alpha_rl_setting"] - 0.5) < 1e-2

    # rc_input while in auto mode must NOT clobber alpha_rl either
    sess.handle_message({"type": "set_params", "primary_mode": "auto", "alpha_rl": 0.42})
    sess.handle_message({"type": "rc_input", "alpha_switch": 0.0, "source": "virtual"})
    assert abs(sess.alpha_rl - 0.42) < 1e-2

    # Selecting classical policy forces alpha_rl=0.0 cleanly
    sess.handle_message({"type": "select_policy", "policy_id": "classical"})
    assert sess.alpha_rl == 0.0

    # Invalid flight_mode / arm_state enums are ignored cleanly
    sess.handle_message({"type": "set_params", "primary_mode": "rc"})
    sess.handle_message({"type": "rc_input", "flight_mode": "pos_hold", "arm_state": "armed"})
    sess.handle_message({"type": "rc_input", "flight_mode": "bogus_mode", "arm_state": "bogus_arm"})
    assert sess.rc.flight_submode == "pos_hold"
    assert sess.rc.arm_state == "armed"

    # 2) abort_hold cancels active LANDING/RTH back to FLYING cleanly
    sess.handle_message({"type": "flight_action", "action": "land"})
    f_l = sess.step_and_pack()
    assert f_l["flight_phase"] == "LANDING"
    sess.handle_message({"type": "flight_action", "action": "abort_hold"})
    f_h = sess.step_and_pack()
    assert f_h["flight_phase"] == "FLYING"

    # 3) goto_waypoint & set_patrol from IDLE auto-trigger TAKEOFF; TAKEOFF keeps ep_t frozen (B-P2-03)
    sess.handle_message({"type": "flight_action", "action": "reset_ground"})
    f_idle = sess.step_and_pack()
    assert f_idle["flight_phase"] == "IDLE"
    sess.handle_message({"type": "goto_waypoint", "index": 1})
    f_wp1 = sess.step_and_pack()
    f_wp2 = sess.step_and_pack()
    assert f_wp1["control_mode"] == "waypoint"
    assert f_wp1["flight_phase"] == "TAKEOFF"
    assert f_wp1["running"] is True
    assert abs(f_wp2["ep_t"] - f_wp1["ep_t"]) < 1e-6  # ep_time frozen during TAKEOFF

    # 4) delete_waypoint index shift and empty-list hold safety
    sess.handle_message({"type": "reset", "task_id": 0})
    sess.handle_message({"type": "goto_waypoint", "index": 1})
    assert sess.waypoint_idx == 1
    sess.handle_message({"type": "delete_waypoint", "index": 0})
    assert sess.waypoint_idx == 0  # shifted down to stay on the same waypoint!
    while sess.waypoints:
        sess.handle_message({"type": "delete_waypoint", "index": 0})
    f_empty = sess.step_and_pack()
    assert f_empty["session"]["waypoints"] == []
    assert f_empty["session"]["waypoint_patrol"] is False

    # 5) LANDING monotonic descent even when thermal updraft lifts craft upward (T-H05)
    sess.handle_message({"type": "reset", "task_id": 0})
    sess.handle_message({"type": "set_params", "physics": {"thermal": True}})
    sess.env.sim.pos[0] = torch.tensor([3.5, 2.2, 4.5])  # inside thermal column
    sess._patch_fast_sim()
    sess.handle_message({"type": "flight_action", "action": "land"})
    f_land0 = sess.step_and_pack()
    prev_tgt_y = f_land0["target_pos"][1]
    for step_i in range(30):
        if step_i == 10:
            # Simulate strong updraft pushing craft 0.6 m higher: landing target ceiling must NEVER rise!
            sess.env.sim.pos[0, 1] += 0.6
            sess._patch_fast_sim()
        f_land1 = sess.step_and_pack()
        assert f_land1["target_pos"][1] <= prev_tgt_y + 1e-4
        prev_tgt_y = f_land1["target_pos"][1]
    assert f_land1["target_pos"][1] < f_land0["target_pos"][1] - 0.05

    # 6) T-C02 & B-P1-02 FIX: Failsafe touchdown on BOTH boundary (_ctrl_sub_idx=0) AND mid-boundary (_ctrl_sub_idx=5)
    #    MUST assert cmd_total[0] == 0.0 on the EXACT touchdown frame (prevents 10 ms 8.25 Hz bounce!)
    for start_sub_idx in (0, 5):
        sess.handle_message({"type": "reset", "task_id": 0})
        sess.handle_message({"type": "set_params", "primary_mode": "rc"})
        sess.handle_message({"type": "trigger_failsafe", "active": True})
        # Prime non-zero flapping command before touchdown
        sess.step_and_pack()
        assert float(sess.last_cmd[0, 0].item()) > 1.0
        sess.env.sim.pos[0] = torch.tensor([0.0, 0.14, 0.0])
        sess.env.sim.vel[0] = torch.tensor([0.0, -0.05, 0.0])
        sess._patch_fast_sim()
        sess._ctrl_sub_idx = start_sub_idx
        f_fs = sess.step_and_pack()
        assert f_fs["flight_phase"] == "IDLE", f"start_sub_idx={start_sub_idx} did not reach IDLE"
        assert f_fs["cmd_total"][0] == 0.0, f"Non-zero actuation on exact touchdown frame (start_sub_idx={start_sub_idx}): {f_fs['cmd_total'][0]}"
        f_fs_after = sess.step_and_pack()
        assert f_fs_after["flight_phase"] == "IDLE"
        assert f_fs_after["cmd_total"][0] == 0.0

    # 7) reset_all_disturbances atomically restores nominal wind, faults, and plant scaling
    sess.handle_message({"type": "set_params", "wind_base": [2.2, 0.0, -1.2], "mass_scale": 1.25, "aero_scale": 0.85})
    sess.handle_message({"type": "set_fault", "wing_idx": 2, "health": 0.35, "stuck_deg": 9.0})
    sess.handle_message({"type": "reset_all_disturbances"})
    f_rst = sess.step_and_pack()
    assert f_rst["session"]["wind_user_override"] is False
    assert f_rst["session"]["fault_wing"] == -1
    assert abs(f_rst["session"]["mass_scale"] - 1.0) < 1e-3
    assert abs(f_rst["session"]["aero_scale"] - 1.0) < 1e-3
    assert min(f_rst["servo_health"]) > 0.99

    # 8) refresh_policies live scan succeeds cleanly
    sess.handle_message({"type": "refresh_policies"})
    assert len(sess.available_policies) >= 1
