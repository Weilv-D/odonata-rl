"""FastAPI REST & WebSocket Integration Tests for ODONATA-M200 Digital Twin."""
from __future__ import annotations

import math

from fastapi.testclient import TestClient

from backend.api.server import LiveDigitalTwinSession, app


def test_health_and_config_endpoints() -> None:
    client = TestClient(app)
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"

    r_cfg = client.get("/api/config")
    assert r_cfg.status_code == 200
    cfg = r_cfg.json()
    assert cfg["summary"]["mass_kg"] == 0.2
    assert len(cfg["tasks"]) == 4

    r_pol = client.get("/api/policies")
    assert r_pol.status_code == 200
    assert len(r_pol.json()["policies"]) >= 1

    r_exp = client.get("/api/experiments/summary")
    assert r_exp.status_code == 200
    assert isinstance(r_exp.json(), dict)


def test_websocket_sim_stream_and_commands() -> None:
    client = TestClient(app)
    with client.websocket_connect("/ws/sim") as ws:
        frame1 = ws.receive_json()
        assert "pos" in frame1 and "quat" in frame1 and "strips" in frame1
        assert len(frame1["strips"]) == 32

        ws.send_json({"type": "set_params", "control_mode": "classical", "alpha_rl": 0.5})
        ws.send_json({"type": "trigger_gust", "magnitude": 2.5, "angle_deg": 45})
        ws.send_json({"type": "set_fault", "wing_idx": 1, "health": 0.35, "stuck_deg": 6.0})
        frame2 = ws.receive_json()
        assert "telemetry" in frame2
        assert frame2["telemetry"]["weight_N"] > 1.5


def test_session_safety_and_edge_cases() -> None:
    sess = LiveDigitalTwinSession()

    # 1) NaN/Inf sanitization on RC & waypoint inputs
    sess.handle_message({"type": "set_params", "primary_mode": "rc"})
    sess.handle_message({
        "type": "rc_input",
        "roll": float("nan"),
        "pitch": 0.4,
        "throttle": float("inf"),
        "yaw": -2.0,
    })
    f_rc = sess.step_and_pack()
    assert all(math.isfinite(x) for x in f_rc["rc"]["pwm"])
    assert all(math.isfinite(x) for x in f_rc["pos"] + f_rc["vel"])
    sess.handle_message({"type": "set_waypoint", "action": "goto", "pos": [float("nan"), 2.0, 1.5]})

    # 2) Duplicate / near-identical patrol waypoints must not raise ValueError
    sess.handle_message({"type": "set_params", "primary_mode": "waypoint"})
    sess.handle_message({
        "type": "set_waypoint",
        "action": "replace_all",
        "waypoints": [[0.0, 2.0, 0.0], [0.01, 2.0, 0.01], [2.0, 2.5, 0.0], [2.0, 2.5, 0.0]],
    })
    f_wp = sess.step_and_pack()
    assert f_wp["primary_mode"] == "waypoint"
    assert all(math.isfinite(x) for x in f_wp["target_pos"])

    # 3) RC CH8 KILL must abort active TAKEOFF immediately
    sess.handle_message({"type": "set_params", "primary_mode": "rc"})
    sess.handle_message({"type": "flight_action", "action": "takeoff"})
    assert sess.flight_phase == "TAKEOFF"
    sess.handle_message({"type": "rc_input", "arm_state": "kill"})
    f_kill = sess.step_and_pack()
    assert f_kill["flight_phase"] == "FLYING"
    assert sess.rc.arm_state == "kill"

    # 4) T4 speed adjustment must advance continuously without target teleport
    sess.handle_message({"type": "set_params", "primary_mode": "auto", "task_id": 4})
    sess.handle_message({"type": "set_params", "free_env": {"target_speed": 1.5, "target_alt": 2.0}})
    f1 = sess.step_and_pack()
    sess.handle_message({"type": "set_params", "free_env": {"target_speed": 4.0}})
    f2 = sess.step_and_pack()
    assert math.dist(f1["target_pos"], f2["target_pos"]) < 0.25

    # 5) Optional strip omission reduces telemetry payload cleanly
    sess.handle_message({"type": "set_params", "include_strips": False})
    f_lean = sess.step_and_pack()
    assert f_lean["strips"] == []
