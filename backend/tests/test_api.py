"""FastAPI REST & WebSocket Integration Tests for ODONATA-M200 Digital Twin."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

import orjson
import pytest
import torch
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend.api.server import LiveDigitalTwinSession, app, discover_policies


def _recv_until(ws: Any, predicate: Callable[[dict], bool], max_frames: int = 30) -> dict:
    """Drain frames until `predicate(frame)` holds; fails loudly instead of passing on stale frames."""
    last: dict = {}
    for _ in range(max_frames):
        last = ws.receive_json()
        if predicate(last):
            return last
    raise AssertionError(f"Predicate not satisfied within {max_frames} WS frames; last keys={list(last.keys())}")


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


def test_websocket_sim_stream_commands_and_origin_guard() -> None:
    client = TestClient(app)

    # Foreign Origin must be rejected (code 1008)
    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect("/ws/sim", headers={"Origin": "https://evil.example"}):
            pass
    assert exc_info.value.code == 1008

    # Localhost Origin succeeds and actually applies commands on server
    with client.websocket_connect("/ws/sim", headers={"Origin": "http://localhost:5173"}) as ws:
        frame1 = ws.receive_json()
        assert "pos" in frame1 and "quat" in frame1 and "strips" in frame1
        assert len(frame1["strips"]) == 32
        assert len(frame1["telemetry"]["wing_stalled"]) == 4

        ws.send_json({"type": "set_params", "control_mode": "classical", "alpha_rl": 0.5})
        ws.send_json({"type": "trigger_gust", "magnitude": 2.5, "angle_deg": 45})
        ws.send_json({"type": "set_fault", "wing_idx": 1, "health": 0.35, "stuck_deg": 6.0})
        frame2 = _recv_until(
            ws,
            lambda f: f.get("control_mode") == "classical" and f["servo_health"][1] < 0.5,
        )
        assert frame2["control_mode"] == "classical"
        assert frame2["servo_health"][1] < 0.5
        assert frame2["telemetry"]["weight_N"] > 1.5
        assert len(frame2["telemetry"]["wing_stalled"]) == 4


def test_session_safety_and_edge_cases() -> None:
    sess = LiveDigitalTwinSession()

    # 1) NaN/Inf sanitization on RC & waypoint inputs (using real server protocol)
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
    n_wps_before = len(sess.waypoints)
    sess.handle_message({"type": "set_waypoint", "pos": [float("nan"), 2.0, 1.5], "append": True})
    assert len(sess.waypoints) == n_wps_before  # NaN waypoint rejected cleanly

    # 2) Duplicate / near-identical patrol waypoints must not raise ValueError (using real protocol)
    sess.handle_message({"type": "clear_waypoints"})
    for pt in ([0.0, 2.0, 0.0], [0.01, 2.0, 0.01], [2.0, 2.5, 0.0], [2.0, 2.5, 0.0]):
        sess.handle_message({"type": "set_waypoint", "pos": pt, "append": True})
    sess.handle_message({"type": "set_patrol", "enabled": True})
    f_wp = sess.step_and_pack()
    assert f_wp["primary_mode"] == "waypoint"
    assert len(f_wp["session"]["waypoints"]) >= 2
    assert all(math.isfinite(x) for x in f_wp["target_pos"])

    # 3) RC CH8 KILL must abort active TAKEOFF immediately and keep motors disarmed
    sess.handle_message({"type": "set_params", "primary_mode": "rc"})
    sess.handle_message({"type": "flight_action", "action": "takeoff"})
    assert sess.flight_phase == "TAKEOFF"
    sess.handle_message({"type": "rc_input", "arm_state": "kill"})
    f_kill = sess.step_and_pack()
    assert f_kill["flight_phase"] == "FLYING"
    assert sess.rc.arm_state == "kill"
    assert f_kill["cmd_total"][0] == 0.0

    # 4) P0-02: T4 reset spawns clean level hover (NOT T3 upset/fault) and speed change has no teleport
    from backend.aero.ubet_sim import quat_to_euler_yxz

    sess.handle_message({"type": "reset", "task_id": 4})
    assert int(sess.env.task_id[0].item()) == 0
    pitch0, roll0, _ = quat_to_euler_yxz(sess.env.sim.quat)
    assert abs(float(roll0[0].item())) < 0.08
    assert float(sess.env.sim.omega[0].norm().item()) < 0.10
    assert min(sess.env.sim.servo_health[0].tolist()) > 0.99
    sess.handle_message({"type": "set_params", "free_env": {"target_speed": 1.5, "target_alt": 2.0}})
    f1 = sess.step_and_pack()
    sess.handle_message({"type": "set_params", "free_env": {"target_speed": 4.0}})
    f2 = sess.step_and_pack()
    assert math.dist(f1["target_pos"], f2["target_pos"]) < 0.25

    # 5) Optional strip omission reduces telemetry payload while preserving authoritative 4-wing stall booleans
    sess.handle_message({"type": "set_params", "include_strips": False})
    f_lean = sess.step_and_pack()
    assert f_lean["strips"] == []
    assert isinstance(f_lean["telemetry"]["wing_stalled"], list)
    assert len(f_lean["telemetry"]["wing_stalled"]) == 4

    # 6) B-P1-02: T2 -> RC -> reset_air (env.task_id=0) -> auto re-syncs T2 Lissajous; leaving T3 clears auto-fault
    sess.handle_message({"type": "reset", "task_id": 2})
    sess.handle_message({"type": "set_params", "primary_mode": "rc"})
    sess.handle_message({"type": "flight_action", "action": "reset_air"})
    assert int(sess.env.task_id[0].item()) == 0
    sess.handle_message({"type": "set_params", "primary_mode": "auto"})
    assert int(sess.env.task_id[0].item()) == 2

    sess.handle_message({"type": "reset", "task_id": 3})
    for _ in range(int(round(1.80 * sess.stream_hz))):
        f_t3 = sess.step_and_pack()
    assert f_t3["servo_health"][1] < 0.5
    sess.handle_message({"type": "set_params", "primary_mode": "rc"})
    f_clr = sess.step_and_pack()
    assert min(f_clr["servo_health"]) > 0.99

    # 7) B-P1-04: Airborne emergency_kill lets craft fall under gravity with 0 Hz actuation (no mid-air freeze)
    sess.handle_message({"type": "reset", "task_id": 0})
    sess.env.sim.pos[0] = torch.tensor([0.0, 2.5, 0.0])
    sess.env.sim.vel[0] = torch.tensor([0.0, 0.0, 0.0])
    sess._patch_fast_sim()
    sess.handle_message({"type": "flight_action", "action": "emergency_kill"})
    f_ek0 = sess.step_and_pack()
    assert f_ek0["cmd_total"][0] == 0.0
    assert f_ek0["alpha_override_reason"] == "EMERGENCY_KILL"
    y_start = f_ek0["pos"][1]
    for _ in range(25):
        f_ek = sess.step_and_pack()
    assert f_ek["pos"][1] < y_start - 0.15

    # 8) P0-03: NaN physics divergence latches CRASHED cleanly and serializes 100% finite JSON via orjson
    sess.handle_message({"type": "reset", "task_id": 0})
    sess.env.sim.pos[0, 1] = float("nan")
    sess._patch_fast_sim()
    f_nan = sess.step_and_pack()
    assert f_nan["flight_phase"] == "CRASHED"
    assert "NaN" in f_nan["crash_reason"]
    assert f_nan["running"] is False
    raw = orjson.dumps(f_nan)
    assert b"NaN" not in raw.replace(b"NaN/Inf", b"")
    assert all(math.isfinite(x) for x in f_nan["pos"] + f_nan["vel"] + f_nan["quat"])


def test_discover_policies_rejects_nonpositive_obs_dim(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import backend.api.server as srv

    bad_run = tmp_path / "corrupt_zero_obs"
    bad_run.mkdir(parents=True, exist_ok=True)
    bad_ckpt = bad_run / "best_policy.pt"
    torch.save({"actor_obs_dim": 0, "critic_obs_dim": 0, "encoder_type": "gru", "model": {}}, bad_ckpt)
    monkeypatch.setattr(srv, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(srv, "_POLICY_CATALOG_CACHE", None)
    try:
        pols = discover_policies(force_refresh=True)
        entry = next((p for p in pols if p["id"] == "run:corrupt_zero_obs"), None)
        assert entry is not None
        assert entry["compatible"] is False
    finally:
        monkeypatch.setattr(srv, "_POLICY_CATALOG_CACHE", None)


def test_delta_session_omission_and_change_reemission() -> None:
    sess = LiveDigitalTwinSession()
    sess.handle_message({"type": "set_params", "include_strips": False, "delta_session": True})

    # Frame 1 after opting in MUST include full session
    f1 = sess.step_and_pack()
    assert "session" in f1
    size_full = len(orjson.dumps(f1))

    # Frame 2 with unchanged cold config omits session and shrinks payload significantly
    f2 = sess.step_and_pack()
    assert "session" not in f2
    size_delta = len(orjson.dumps(f2))
    assert size_delta < size_full * 0.85

    # Mutating any session field immediately re-emits full session on next frame
    sess.handle_message({"type": "set_params", "alpha_rl": 0.45})
    f3 = sess.step_and_pack()
    assert "session" in f3
    assert abs(f3["session"]["alpha_rl_setting"] - 0.45) < 1e-2

    # Next unchanged frame omits session again
    f4 = sess.step_and_pack()
    assert "session" not in f4

    # Re-sending delta_session=True (e.g. client reconnect) forces immediate full session refresh
    sess.handle_message({"type": "set_params", "delta_session": True})
    f5 = sess.step_and_pack()
    assert "session" in f5
