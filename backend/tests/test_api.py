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


def _assert_no_unexpected_nulls(obj: Any, path: str = "root") -> None:
    """Recursively verify serialized telemetry contains zero NaN->null corruptions."""
    allowed_null_keys = {"benchmark_result", "path"}
    if isinstance(obj, dict):
        for k, v in obj.items():
            if v is None and k not in allowed_null_keys:
                raise AssertionError(f"Unexpected null at {path}.{k}")
            if v is not None:
                _assert_no_unexpected_nulls(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            if v is None:
                raise AssertionError(f"Unexpected null at {path}[{i}]")
            _assert_no_unexpected_nulls(v, f"{path}[{i}]")


def test_health_and_config_endpoints() -> None:
    client = TestClient(app)
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert "rust_accel" in body and "orjson" in body

    r_cfg = client.get("/api/config")
    assert r_cfg.status_code == 200
    cfg = r_cfg.json()
    assert cfg["summary"]["mass_kg"] == 0.2
    assert len(cfg["tasks"]) == 4
    assert "bounds" in cfg
    assert cfg["bounds"]["mass_scale"] == [0.7, 1.4]
    assert cfg["bounds"]["manual"]["freq"] == [0.0, 16.5]

    r_pol = client.get("/api/policies")
    assert r_pol.status_code == 200
    pols = r_pol.json()["policies"]
    assert any(p["id"] == "classical" and p["compatible"] for p in pols)

    r_pol_ref = client.get("/api/policies?refresh=1")
    assert r_pol_ref.status_code == 200
    assert any(p["id"] == "classical" for p in r_pol_ref.json()["policies"])

    r_exp = client.get("/api/experiments/summary")
    assert r_exp.status_code == 200
    assert isinstance(r_exp.json(), dict)


def test_websocket_sim_stream_commands_and_origin_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    client = TestClient(app)

    # Foreign Origin must be rejected (code 1008)
    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect("/ws/sim", headers={"Origin": "https://evil.example"}):
            pass
    assert exc_info.value.code == 1008

    # Optional LAN Origin allowed via ODONATA_ALLOWED_ORIGINS env var (B-P2-06)
    monkeypatch.setenv("ODONATA_ALLOWED_ORIGINS", "http://192.168.1.50:8090")
    with client.websocket_connect("/ws/sim", headers={"Origin": "http://192.168.1.50:8090"}) as ws_lan:
        f_lan = ws_lan.receive_json()
        assert "pos" in f_lan
    monkeypatch.delenv("ODONATA_ALLOWED_ORIGINS", raising=False)

    # Localhost Origin succeeds and applies classical mode, gust, and servo fault on server
    with client.websocket_connect("/ws/sim", headers={"Origin": "http://localhost:5173"}) as ws:
        frame1 = ws.receive_json()
        assert "pos" in frame1 and "quat" in frame1 and "strips" in frame1
        assert len(frame1["strips"]) == 32
        assert len(frame1["telemetry"]["wing_stalled"]) == 4

        ws.send_json({"type": "set_params", "control_mode": "classical", "alpha_rl": 0.5, "turb_sigma": 0.0, "wind_base": [0.0, 0.0, 0.0]})
        ws.send_json({"type": "trigger_gust", "magnitude": 3.5, "angle_deg": 90, "duration_s": 2.0})
        ws.send_json({"type": "set_fault", "wing_idx": 1, "health": 0.35, "stuck_deg": 6.0})
        frame2 = _recv_until(
            ws,
            lambda f: (
                f.get("control_mode") == "classical"
                and f["servo_health"][1] < 0.5
                and abs(f["wind_world"][0]) > 0.15
            ),
            max_frames=40,
        )
        assert frame2["control_mode"] == "classical"
        assert frame2["servo_health"][1] < 0.5
        assert abs(frame2["wind_world"][0]) > 0.15
        assert frame2["telemetry"]["weight_N"] > 1.5
        assert len(frame2["telemetry"]["wing_stalled"]) == 4


def test_session_safety_and_edge_cases() -> None:
    sess = LiveDigitalTwinSession()

    # 1) NaN/Inf sanitization on RC & waypoint inputs (assert real PWM clamp bounds, not just int isfinite)
    sess.handle_message({"type": "set_params", "primary_mode": "rc"})
    sess.handle_message({
        "type": "rc_input",
        "roll": float("nan"),
        "pitch": 0.4,
        "throttle": float("inf"),
        "yaw": -2.0,
    })
    f_rc = sess.step_and_pack()
    pwms = f_rc["rc"]["pwm"]
    assert all(1000 <= p <= 2000 for p in pwms)
    assert pwms[0] == 1500  # NaN roll fell back to neutral 0.0 -> 1500 us
    assert pwms[2] == 1500  # Inf throttle fell back to default 0.5 -> 1500 us
    assert pwms[3] == 1000  # -2.0 yaw clamped to -1.0 -> 1000 us
    assert all(math.isfinite(x) for x in f_rc["pos"] + f_rc["vel"])
    n_wps_before = len(sess.waypoints)
    sess.handle_message({"type": "set_waypoint", "pos": [float("nan"), 2.0, 1.5], "append": True})
    assert len(sess.waypoints) == n_wps_before  # NaN waypoint rejected cleanly

    # 2) Duplicate / near-identical patrol waypoints deduplicated cleanly and patrol remains enabled
    sess.handle_message({"type": "clear_waypoints"})
    for pt in ([0.0, 2.0, 0.0], [0.01, 2.0, 0.01], [2.0, 2.5, 0.0], [2.0, 2.5, 0.0]):
        sess.handle_message({"type": "set_waypoint", "pos": pt, "append": True})
    sess.handle_message({"type": "set_patrol", "enabled": True})
    f_wp = sess.step_and_pack()
    assert f_wp["primary_mode"] == "waypoint"
    assert len(f_wp["session"]["waypoints"]) == 2
    assert f_wp["session"]["waypoint_patrol"] is True
    assert all(math.isfinite(x) for x in f_wp["target_pos"])

    # 3) Airborne FLYING ignores takeoff (B-P2-05); from ground IDLE, takeoff -> TAKEOFF and RC CH8 KILL aborts immediately
    sess.handle_message({"type": "set_params", "primary_mode": "rc"})
    assert sess.flight_phase == "FLYING"
    sess.handle_message({"type": "flight_action", "action": "takeoff"})
    assert sess.flight_phase == "FLYING"  # Must NOT yank airborne craft back into TAKEOFF!
    sess.handle_message({"type": "flight_action", "action": "reset_ground"})
    assert sess.flight_phase == "IDLE"
    sess.handle_message({"type": "flight_action", "action": "takeoff"})
    assert sess.flight_phase == "TAKEOFF"
    sess.handle_message({"type": "rc_input", "arm_state": "kill"})
    f_kill = sess.step_and_pack()
    assert f_kill["flight_phase"] == "FLYING"
    assert sess.rc.arm_state == "kill"
    assert f_kill["cmd_total"][0] == 0.0

    # 4) T-C01 FIX: T4 FreeEnvelope runs genuinely in auto mode (NOT rc+kill!), crosses 50 Hz control boundary with zero teleport
    from backend.aero.ubet_sim import quat_to_euler_yxz

    sess_t4 = LiveDigitalTwinSession()
    sess_t4.handle_message({"type": "set_params", "primary_mode": "auto"})
    sess_t4.handle_message({"type": "reset", "task_id": 4})
    assert sess_t4.control_mode in ("residual_rl", "classical")
    assert int(sess_t4.env.task_id[0].item()) == 0
    pitch0, roll0, _ = quat_to_euler_yxz(sess_t4.env.sim.quat)
    assert abs(float(roll0[0].item())) < 0.08
    assert float(sess_t4.env.sim.omega[0].norm().item()) < 0.10
    assert min(sess_t4.env.sim.servo_health[0].tolist()) > 0.99
    sess_t4.handle_message({"type": "set_params", "free_env": {"target_speed": 1.5, "target_alt": 2.0}})
    for _ in range(4):  # Cross >= 2 50 Hz control ticks
        f1 = sess_t4.step_and_pack()
    assert abs(f1["target_speed"] - 1.5) < 0.05
    sess_t4.handle_message({"type": "set_params", "free_env": {"target_speed": 4.0}})
    for _ in range(2):  # Cross 50 Hz control tick so new target_speed takes effect
        f2 = sess_t4.step_and_pack()
    assert abs(f2["target_speed"] - 4.0) < 0.05
    assert math.dist(f1["target_pos"], f2["target_pos"]) < 0.25

    # 5) Optional strip omission preserves authoritative per-wing stall booleans even during active stall!
    sess_st = LiveDigitalTwinSession()
    sess_st.handle_message({"type": "set_manual_preset", "preset": "stall"})
    sess_st.handle_message({"type": "set_params", "include_strips": False})
    stalled_seen = False
    for _ in range(15):
        f_lean = sess_st.step_and_pack()
        assert f_lean["strips"] == []
        assert len(f_lean["telemetry"]["wing_stalled"]) == 4
        if any(f_lean["telemetry"]["wing_stalled"]):
            stalled_seen = True
    assert stalled_seen

    # 6) T2 -> RC -> reset_air -> auto re-syncs T2 Lissajous; leaving T3 via ANY mode/waypoint/preset clears auto-fault
    sess.handle_message({"type": "set_params", "primary_mode": "auto"})
    sess.handle_message({"type": "reset", "task_id": 2})
    sess.handle_message({"type": "set_params", "primary_mode": "rc"})
    sess.handle_message({"type": "flight_action", "action": "reset_air"})
    assert int(sess.env.task_id[0].item()) == 0
    sess.handle_message({"type": "set_params", "primary_mode": "auto"})
    assert int(sess.env.task_id[0].item()) == 2

    for exit_msg in (
        {"type": "set_params", "primary_mode": "rc"},
        {"type": "set_manual_preset", "preset": "hover"},
        {"type": "set_waypoint", "pos": [1.0, 2.0, 1.0]},
    ):
        sess.handle_message({"type": "set_params", "primary_mode": "auto"})
        sess.handle_message({"type": "reset", "task_id": 3})
        for _ in range(int(round(1.80 * sess.stream_hz))):
            f_t3 = sess.step_and_pack()
        assert f_t3["servo_health"][1] < 0.5
        sess.handle_message(exit_msg)
        f_clr = sess.step_and_pack()
        assert min(f_clr["servo_health"]) > 0.99

    # 7) B-P1-01: High-altitude emergency_kill falls at 0 Hz and triggers CRASHED on hard impact (not IDLE!),
    #    while gentle low-height kill enters IDLE and RC re-arm cleanly exits IDLE!
    sess_ek = LiveDigitalTwinSession()
    sess_ek.handle_message({"type": "reset", "task_id": 0})
    sess_ek.env.sim.pos[0] = torch.tensor([0.0, 2.5, 0.0])
    sess_ek.env.sim.vel[0] = torch.tensor([0.0, 0.0, 0.0])
    sess_ek._patch_fast_sim()
    sess_ek.handle_message({"type": "flight_action", "action": "emergency_kill"})
    f_ek0 = sess_ek.step_and_pack()
    assert f_ek0["cmd_total"][0] == 0.0
    assert f_ek0["f_act_hz"] < 0.1
    assert f_ek0["alpha_override_reason"] == "EMERGENCY_KILL"
    crashed_impact = False
    for _ in range(120):
        f_ek = sess_ek.step_and_pack()
        if f_ek["flight_phase"] == "CRASHED":
            crashed_impact = True
            break
    assert crashed_impact, f"High-altitude emergency_kill fall failed to trigger CRASHED; phase={f_ek['flight_phase']}"

    # Airborne kill -> RC armed latches CURRENT position (does not snap back to pre-kill hold pos!)
    sess_ek.handle_message({"type": "set_params", "primary_mode": "rc"})
    sess_ek.handle_message({"type": "reset", "task_id": 0})
    sess_ek.rc_hold_pos = [0.0, 2.0, 0.0]
    sess_ek.env.sim.pos[0] = torch.tensor([5.0, 3.0, -4.0])
    sess_ek._patch_fast_sim()
    sess_ek.handle_message({"type": "flight_action", "action": "emergency_kill"})
    sess_ek.handle_message({"type": "rc_input", "arm_state": "armed", "flight_mode": "pos_hold"})
    assert sess_ek.emergency_killed is False
    assert math.hypot(sess_ek.rc_hold_pos[0] - 5.0, sess_ek.rc_hold_pos[2] + 4.0) < 0.25

    # Ground IDLE after kill -> RC armed cleanly exits IDLE into TAKEOFF (not trapped in GROUND_IDLE)
    sess_ek.handle_message({"type": "flight_action", "action": "reset_ground"})
    sess_ek.handle_message({"type": "flight_action", "action": "emergency_kill"})
    assert sess_ek.flight_phase == "IDLE"
    sess_ek.handle_message({"type": "rc_input", "arm_state": "armed", "flight_mode": "pos_hold"})
    assert sess_ek.emergency_killed is False
    assert sess_ek.flight_phase == "TAKEOFF"

    # 8) T-C03 FIX: NaN divergence purges BOTH Rust & Python across Frame 1 AND Frame 2 (heartbeat with strips=True)
    #    with ZERO JSON null corruptions anywhere in the entire decoded payload!
    sess_nan = LiveDigitalTwinSession()
    sess_nan.handle_message({"type": "set_params", "include_strips": True})
    sess_nan.env.sim.pos[0, 1] = float("nan")
    sess_nan.env.sim.last_force_body[0, 0] = float("nan")
    sess_nan._patch_fast_sim()
    f_nan1 = sess_nan.step_and_pack()
    assert f_nan1["flight_phase"] == "CRASHED"
    assert "NaN" in f_nan1["crash_reason"]
    assert f_nan1["running"] is False
    decoded1 = orjson.loads(orjson.dumps(f_nan1))
    _assert_no_unexpected_nulls(decoded1, "frame1")

    # Frame 2 (paused CRASHED heartbeat 250 ms later) must ALSO have zero JSON nulls (B-P0-03)!
    f_nan2 = sess_nan.step_and_pack()
    assert f_nan2["flight_phase"] == "CRASHED"
    decoded2 = orjson.loads(orjson.dumps(f_nan2))
    _assert_no_unexpected_nulls(decoded2, "frame2")

    # T-H01 FIX: Tethered wind-tunnel NaN overflow caught end-to-end via step_and_pack() (no private helper call!)
    sess_wt_nan = LiveDigitalTwinSession()
    sess_wt_nan.handle_message({"type": "set_manual_preset", "preset": "hover"})
    sess_wt_nan.step_and_pack()
    sess_wt_nan.env.sim.aero_scale[0] = float("nan")
    f_wt_nan = sess_wt_nan.step_and_pack()
    assert f_wt_nan["flight_phase"] == "CRASHED"
    assert "NaN" in f_wt_nan["crash_reason"]
    _assert_no_unexpected_nulls(orjson.loads(orjson.dumps(f_wt_nan)), "wt_nan")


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

    # Default delta_session is False (always emits full session for backward compatibility)
    assert sess.delta_session is False
    assert "session" in sess.step_and_pack()
    assert "session" in sess.step_and_pack()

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

    # Mutating ANY cold session field immediately re-emits full session on next frame
    mutations = [
        {"type": "set_params", "alpha_rl": 0.45},
        {"type": "set_params", "infinite_battery": True},
        {"type": "set_params", "mass_scale": 1.15},
        {"type": "set_params", "aero_scale": 0.90},
        {"type": "set_params", "wind_base": [1.5, 0.0, -0.5]},
        {"type": "set_params", "turb_sigma": 1.2},
        {"type": "set_fault", "wing_idx": 0, "health": 0.4, "stuck_deg": 5.0},
        {"type": "set_params", "free_env": {"target_speed": 2.5}},
        {"type": "set_waypoint", "pos": [2.0, 2.5, 1.0]},
        {"type": "set_patrol", "enabled": True},
        {"type": "set_manual_preset", "preset": "hover"},
    ]
    for msg in mutations:
        sess.handle_message(msg)
        fm = sess.step_and_pack()
        assert "session" in fm, f"Cold session mutation did not re-emit session: {msg}"
        assert "session" not in sess.step_and_pack(), f"Second unchanged frame after {msg} should omit session"

    # Re-sending delta_session=True (e.g. client reconnect) forces immediate full session refresh
    sess.handle_message({"type": "set_params", "delta_session": True})
    f5 = sess.step_and_pack()
    assert "session" in f5


def test_ws_max_sessions_rejection_without_deadlock(monkeypatch: pytest.MonkeyPatch) -> None:
    """B-P0-01 regression: exceeding MAX_WS_SESSIONS closes with code 1013 cleanly without deadlocking _WS_LOCK."""
    import backend.api.server as srv

    monkeypatch.setattr(srv, "MAX_WS_SESSIONS", 2)
    client = TestClient(app)
    with client.websocket_connect("/ws/sim") as ws1:
        assert "pos" in ws1.receive_json()
        with client.websocket_connect("/ws/sim") as ws2:
            assert "pos" in ws2.receive_json()
            # 3rd concurrent connection MUST be accepted then closed with 1013 (and NOT deadlock!)
            with client.websocket_connect("/ws/sim") as ws3:
                with pytest.raises(WebSocketDisconnect) as exc_info:
                    ws3.receive_text()
                assert exc_info.value.code == 1013
        # Once ws2 disconnects, a new connection succeeds cleanly
        with client.websocket_connect("/ws/sim") as ws4:
            assert "pos" in ws4.receive_json()


def test_policy_hotswap_history_len_pure_rl_tcn_mlp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Hot-swapping GRU/TCN/MLP/Pure-RL checkpoints updates history_len, fast-tick eligibility, and PURE_RL_ACTIVE reporting."""
    import backend.api.server as srv
    from backend.aero.config import OdonataConfig
    from backend.rl.ppo import PPOConfig, ResidualPPOTrainer

    cfg = OdonataConfig()
    specs = [
        ("gru_h20", "gru", 20, "residual"),
        ("tcn_h8", "tcn", 8, "residual"),
        ("mlp_h1", "mlp", 1, "residual"),
        ("pure_h20", "gru", 20, "pure_rl"),
    ]
    for name, enc, hlen, bmode in specs:
        run_dir = tmp_path / name
        run_dir.mkdir(parents=True, exist_ok=True)
        trainer = ResidualPPOTrainer(
            cfg,
            PPOConfig(
                seed=3, num_envs=2, rollout_steps=2, total_updates=1,
                num_epochs=1, minibatch_size=4, encoder_type=enc,
                history_len=hlen, base_mode=bmode, device="cpu",
            ),
        )
        trainer.train(save_dir=run_dir, verbose=False)
        # Copy final_policy.pt -> best_policy.pt so discover_policies finds it
        (run_dir / "best_policy.pt").write_bytes((run_dir / "final_policy.pt").read_bytes())

    monkeypatch.setattr(srv, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(srv, "_POLICY_CATALOG_CACHE", None)
    try:
        sess = LiveDigitalTwinSession()
        # Hot-swap to TCN H=8
        assert sess._select_policy_by_id("run:tcn_h8") is True
        assert sess.env.history_len == 8
        assert sess.env.obs_history.shape == (1, 8, 41)
        assert sess._fast_actor is None
        assert sess.is_fast_tick_eligible() is False  # Non-GRU offloads to worker thread (B-P0-02)
        f_tcn = sess.step_and_pack()
        assert f_tcn["policy_id"] == "run:tcn_h8"

        # Hot-swap to MLP H=1
        assert sess._select_policy_by_id("run:mlp_h1") is True
        assert sess.env.history_len == 1
        assert sess.env.obs_history.shape == (1, 1, 41)
        assert sess.is_fast_tick_eligible() is False
        sess.step_and_pack()

        # Hot-swap to Pure-RL GRU H=20: alpha slider 0.45 must report effective alpha_rl=1.0 & PURE_RL_ACTIVE (B-P1-03)
        assert sess._select_policy_by_id("run:pure_h20") is True
        assert sess.env.history_len == 20
        assert sess.env.base_mode == "pure_rl"
        assert sess.is_fast_tick_eligible() is True
        sess.handle_message({"type": "set_params", "alpha_rl": 0.45})
        f_pure = sess.step_and_pack()
        assert f_pure["alpha_rl"] == 1.0
        assert f_pure["alpha_override_reason"] == "PURE_RL_ACTIVE"

        # Back to classical
        assert sess._select_policy_by_id("classical") is True
        f_cl = sess.step_and_pack()
        assert f_cl["alpha_rl"] == 0.0
        assert f_cl["alpha_override_reason"] == "CLASSICAL_SELECTED"
    finally:
        monkeypatch.setattr(srv, "_POLICY_CATALOG_CACHE", None)


def test_alpha_override_reasons_lifecycle_stall_and_rc_hardware_guard() -> None:
    """Comprehensive coverage of alpha_override_reason, RTH/recover_crash/stall yaw, time_scale non-starvation & RC HW guard."""
    import time

    from backend.aero.ubet_sim import euler_to_quat_yxz, quat_to_euler_yxz
    from backend.control.rc_protocol import encode_sbus_frame

    sess = LiveDigitalTwinSession()

    # 1) Same-value time_scale must NOT reset _substep_accum and starve 0.05x slow-mo (B-P2-01)
    sess.handle_message({"type": "set_params", "time_scale": 0.05})
    t0 = sess.step_and_pack()["t"]
    for _ in range(12):
        sess.handle_message({"type": "set_params", "time_scale": 0.05})
        t_now = sess.step_and_pack()["t"]
    assert t_now > t0  # Must advance instead of starving at 0.0!
    sess.handle_message({"type": "set_params", "time_scale": 1.0})

    # 2) trigger_stall preserves current yaw & marks sensed stale; recover_stall recovers cleanly (B-P2-03)
    sess.handle_message({"type": "reset", "task_id": 0})
    sess.env.sim.quat[0] = euler_to_quat_yxz(torch.tensor([0.15]), torch.tensor([0.0]), torch.tensor([1.1]))[0]
    sess._patch_fast_sim()
    sess.handle_message({"type": "trigger_stall"})
    _, _, yaw_after = quat_to_euler_yxz(sess.env.sim.quat)
    assert abs(float(yaw_after[0].item()) - 1.1) < 0.05
    assert sess._sensed_fresh is False
    sess.handle_message({"type": "recover_stall"})
    assert sess.flight_phase == "FLYING"
    assert float(sess.env.sim.omega[0].norm().item()) < 1e-4

    # 3) RTH full completion (RTH -> LANDING -> IDLE) + RC CH8 rth home touchdown (B-P2-05)
    sess.handle_message({"type": "reset", "task_id": 0})
    sess.env.sim.pos[0] = torch.tensor([0.2, 0.30, 0.1])
    sess.env.sim.vel[0] = torch.tensor([0.0, 0.0, 0.0])
    sess._patch_fast_sim()
    sess.handle_message({"type": "flight_action", "action": "rth"})
    phases_seen = set()
    for _ in range(250):
        fr = sess.step_and_pack()
        phases_seen.add(fr["flight_phase"])
        if fr["flight_phase"] == "IDLE":
            break
    assert "LANDING" in phases_seen and "IDLE" in phases_seen

    # T-H05 FIX: RC CH8 rth near home transitions cleanly into LANDING -> IDLE with active heartbeat (NOT Failsafe!)
    sess.handle_message({"type": "set_params", "primary_mode": "rc"})
    sess.handle_message({"type": "reset", "task_id": 0})
    sess.env.sim.pos[0] = torch.tensor([0.1, 0.25, 0.1])
    sess.env.sim.vel[0] = torch.tensor([0.0, 0.0, 0.0])
    sess._patch_fast_sim()
    sess.handle_message({"type": "rc_input", "arm_state": "rth", "flight_mode": "pos_hold"})
    for step_i in range(250):
        if step_i % 10 == 0:
            sess.handle_message({"type": "rc_heartbeat"})
        fr_rc = sess.step_and_pack()
        assert fr_rc["rc"]["failsafe"] is False
        if fr_rc["flight_phase"] == "IDLE":
            break
    assert fr_rc["flight_phase"] == "IDLE"

    # 4) Verify override reasons: WIND_TUNNEL, GROUND_IDLE, CRASHED + recover_crash, RC_KILL, RC_STABILIZE, RC_GLIDE, RC_FAILSAFE
    sess.handle_message({"type": "set_manual_preset", "preset": "hover"})
    assert sess.step_and_pack()["alpha_override_reason"] == "WIND_TUNNEL"

    sess.handle_message({"type": "set_params", "primary_mode": "auto"})
    sess.handle_message({"type": "flight_action", "action": "reset_ground"})
    assert sess.step_and_pack()["alpha_override_reason"] == "GROUND_IDLE"

    sess.flight_phase = "CRASHED"
    sess.running = False
    assert sess.step_and_pack()["alpha_override_reason"] == "CRASHED"
    sess.handle_message({"type": "flight_action", "action": "recover_crash"})
    assert sess.flight_phase == "FLYING" and sess.running is True

    sess.handle_message({"type": "set_params", "primary_mode": "rc"})
    sess.handle_message({"type": "rc_input", "arm_state": "armed", "flight_mode": "stabilize"})
    assert sess.step_and_pack()["alpha_override_reason"] == "RC_STABILIZE"
    sess.handle_message({"type": "rc_input", "arm_state": "armed", "flight_mode": "glide"})
    assert sess.step_and_pack()["alpha_override_reason"] == "RC_GLIDE"
    sess.handle_message({"type": "rc_input", "arm_state": "kill", "flight_mode": "pos_hold"})
    assert sess.step_and_pack()["alpha_override_reason"] == "RC_KILL"

    # RC watchdog timeout & rc_heartbeat renewal + active hardware SBUS link protection (B-P1-03)
    sess.handle_message({"type": "rc_input", "arm_state": "armed", "flight_mode": "pos_hold"})
    sess.rc.last_rx_time = time.monotonic() - 1.0
    assert sess.rc.is_failsafe is True
    assert sess.step_and_pack()["alpha_override_reason"] == "RC_FAILSAFE"
    sess.handle_message({"type": "rc_heartbeat"})
    assert sess.rc.is_failsafe is False

    # Active SBUS hardware packet must NOT be overwritten by background virtual rc_input ticks
    sbus_raw = encode_sbus_frame([1800, 1500, 1600, 1500, 1000, 2000, 1500, 1500])
    sess.handle_message({"type": "rc_input", "sbus_hex": sbus_raw.hex()})
    assert sess.rc.source == "sbus"
    assert sess.rc.pwm[0] > 1750
    sess.handle_message({"type": "rc_input", "roll": 0.0, "pitch": 0.0, "throttle": 0.5, "source": "virtual"})
    assert sess.rc.source == "sbus"
    assert sess.rc.pwm[0] > 1750  # Hardware PWM untouched!

    # Explicit CH6 button click (alpha_switch_explicit=True) overrides even when matching previous virtual slot
    sess.rc.last_rx_time = time.monotonic() - 1.0  # expire hardware link
    sess.handle_message({"type": "rc_input", "alpha_switch": 1.0, "source": "virtual"})
    sess.handle_message({"type": "set_params", "alpha_rl": 0.3})
    assert abs(sess.alpha_rl - 0.3) < 1e-4
    sess.handle_message({"type": "rc_input", "alpha_switch": 1.0, "alpha_switch_explicit": True, "source": "virtual"})
    assert abs(sess.alpha_rl - 1.0) < 1e-4

    # B-P2-05: NaN alpha_switch in RCState.update_from_normalized must safely clamp to 1000 us (never 2000!)
    from backend.control.rc_protocol import RCState

    rc_nan = RCState()
    rc_nan.update_from_normalized(alpha_switch=float("nan"))
    assert rc_nan.pwm[5] == 1000

    # B-P2-01: Swapping battery or enabling infinite_battery during low-batt auto-LANDING restores FLYING,
    # whereas manual LANDING (not triggered by low battery) stays LANDING!
    sess_lb = LiveDigitalTwinSession()
    sess_lb.handle_message({"type": "reset", "task_id": 0})
    cap_lb = float(sess_lb.env.sim.batt_cap_mah)
    sess_lb.env.sim.batt_mah_used[0] = 0.99 * cap_lb
    sess_lb.env.sim.batt_soc[0] = 0.01
    sess_lb._patch_fast_sim()
    f_lb = sess_lb.step_and_pack()
    assert f_lb["flight_phase"] == "LANDING"
    assert f_lb["session"]["low_batt_landing"] is True
    sess_lb.handle_message({"type": "reset_battery"})
    f_recov = sess_lb.step_and_pack()
    assert f_recov["flight_phase"] == "FLYING"
    assert f_recov["session"]["low_batt_landing"] is False

    # Manual landing + reset_battery must NOT cancel user's manual landing
    sess_lb.handle_message({"type": "flight_action", "action": "land"})
    sess_lb.step_and_pack()
    assert sess_lb.flight_phase == "LANDING"
    sess_lb.handle_message({"type": "reset_battery"})
    assert sess_lb.flight_phase == "LANDING"

    # B-P2-02: set_params(run_mode="timed") from manual wind-tunnel / rc must cleanly enter autonomous free flight
    sess_tm = LiveDigitalTwinSession()
    sess_tm.handle_message({"type": "set_manual_preset", "preset": "cruise"})
    assert sess_tm.control_mode == "manual" and sess_tm.free_flight is False
    sess_tm.handle_message({"type": "set_params", "run_mode": "timed"})
    assert sess_tm.run_mode == "timed"
    assert sess_tm.free_flight is True
    assert sess_tm.control_mode in ("residual_rl", "classical")

    # start_benchmark must also force free_flight=True from tethered classical mode and tolerate NaN task_id
    sess_tm.handle_message({"type": "set_params", "control_mode": "classical", "free_flight": False})
    assert sess_tm.free_flight is False
    sess_tm.handle_message({"type": "start_benchmark", "task_id": float("nan"), "duration_s": 8.0})
    assert sess_tm.free_flight is True
    assert sess_tm.run_mode == "timed"
    assert 0 <= sess_tm.task_id <= 3


def test_cors_origin_regex_inline_flags_and_fullmatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """_build_cors_origin_regex must never crash on inline (?i) flags and _is_origin_allowed must use fullmatch."""
    import re

    import backend.api.server as srv

    monkeypatch.setenv("ODONATA_ALLOWED_ORIGIN_REGEX", r"(?i)^https://foo\.example\.com$")
    combined = srv._build_cors_origin_regex()
    pat = re.compile(combined)
    assert pat.fullmatch("http://127.0.0.1:8080") is not None
    assert pat.fullmatch("https://FOO.example.com") is not None
    assert pat.fullmatch("https://foo.example.com.evil.com") is None

    # Unanchored regex must still reject suffix-spoofed origins in both HTTP (fullmatch) and WS (_is_origin_allowed)
    monkeypatch.setenv("ODONATA_ALLOWED_ORIGIN_REGEX", r"https://app\.example\.com")
    assert srv._is_origin_allowed("https://app.example.com") is True
    assert srv._is_origin_allowed("https://app.example.com.evil.com") is False

    # Invalid regex must fall back gracefully to local-only regex without raising
    monkeypatch.setenv("ODONATA_ALLOWED_ORIGIN_REGEX", r"(?m)^https://bad[unclosed")
    assert srv._build_cors_origin_regex() == srv._LOCAL_ORIGIN_REGEX


def test_ws_async_policy_hotswap_nonblocking_and_generation_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    """B-P1-02 & T-G02: Slow off-lock policy load MUST NOT block emergency_kill in _receiver(),
    and a stale slow policy load with a REAL non-None policy object finishing after select_policy('classical')
    or set_params(alpha_rl=0.0) MUST NOT overwrite the newer user selection."""
    import threading
    import time

    import backend.api.server as srv
    from backend.rl.ppo import AsymmetricResidualActorCritic

    # Build a real, non-None policy object so removing the generation guard WILL genuinely fail this test!
    dummy_pol = AsymmetricResidualActorCritic(
        actor_obs_dim=41 * 20,
        critic_obs_dim=41 + 14,
        action_dim=8,
        frame_dim=41,
        history_len=20,
        encoder_type="gru",
    )

    load_started = threading.Event()
    release_load = threading.Event()
    orig_prepare = LiveDigitalTwinSession.prepare_policy_load

    def _slow_prepare(self: LiveDigitalTwinSession, pid: str, force_refresh: bool = False):
        if pid in ("run:slow_mock", "run:slow_mock_2"):
            load_started.set()
            release_load.wait(timeout=5.0)
            return {
                "pid": pid,
                "auto": False,
                "catalog": [{"id": "classical", "label": "Stale Snapshot", "compatible": True}],
                "entry": {"id": pid, "label": "Slow Mock", "base_mode": "residual"},
                "policy": dummy_pol,
                "fast_actor": None,
                "error": "",
            }
        return orig_prepare(self, pid, force_refresh=force_refresh)

    monkeypatch.setattr(LiveDigitalTwinSession, "prepare_policy_load", _slow_prepare)
    client = TestClient(srv.app)
    with client.websocket_connect("/ws/sim") as ws:
        ws.receive_json()
        # 1) Start a blocked slow policy load in background worker thread
        ws.send_json({"type": "select_policy", "policy_id": "run:slow_mock"})
        assert load_started.wait(timeout=3.0), "Background policy load did not start"

        # 2) While policy load is blocked, send emergency_kill -> MUST be processed IMMEDIATELY (non-blocking _receiver!)
        ws.send_json({"type": "flight_action", "action": "emergency_kill"})
        saw_kill = False
        for _ in range(30):
            f = ws.receive_json()
            if f.get("alpha_override_reason") == "EMERGENCY_KILL":
                saw_kill = True
                break
        assert saw_kill, "emergency_kill was blocked while background policy load was in flight!"

        # 3) Switch to classical while run:slow_mock is STILL blocked, then release slow load -> classical MUST win!
        ws.send_json({"type": "select_policy", "policy_id": "classical"})
        saw_classical = False
        for _ in range(30):
            f = ws.receive_json()
            if f.get("policy_id") == "classical":
                saw_classical = True
                break
        assert saw_classical
        release_load.set()
        time.sleep(0.08)
        ws.send_json({"type": "set_params", "alpha_rl": 0.0})
        latest = ws.receive_json()
        for _ in range(5):
            latest = ws.receive_json()
        assert latest["policy_id"] == "classical", f"Stale slow policy overwrote classical: {latest['policy_id']}"

        # 4) Start a second slow load, then cancel via set_params(alpha_rl=0.0) -> stale policy MUST NOT re-enable RL!
        load_started.clear()
        release_load.clear()
        ws.send_json({"type": "select_policy", "policy_id": "run:slow_mock_2"})
        assert load_started.wait(timeout=3.0)
        ws.send_json({"type": "set_params", "alpha_rl": 0.0})
        time.sleep(0.03)
        release_load.set()
        time.sleep(0.08)
        for _ in range(5):
            latest = ws.receive_json()
        assert latest["policy_id"] == "classical", f"Stale slow policy overwrote alpha_rl=0.0: {latest['policy_id']}"
        assert float(latest["alpha_rl"]) <= 1e-6


def test_takeoff_and_recovery_state_machine_invariants() -> None:
    """Comprehensive falsifiable coverage of every takeoff & recovery deadlock:
    1) RC ground IDLE throttle stick liftoff (pos_hold & stabilize; neutral stays IDLE)
    2) RC CH8 kill->armed without emergency_kill button exits IDLE into TAKEOFF
    3) Depleted-battery IDLE -> takeoff auto-swaps battery instead of bouncing TAKEOFF->LANDING->IDLE
    4) RC CH8 rth / failsafe / glide / stabilize(thr=0 on-ground) -> takeoff launches & holds cleanly
    5) RC CH8 kill + reset_air and CH8 rth + abort_hold clear CH8 locks cleanly
    6) Pure-RL policy uses LIFECYCLE_CLASSICAL_GUARD during TAKEOFF/LANDING/RTH and hands off cleanly to FLYING."""

    def _step_until(sess: LiveDigitalTwinSession, n: int, hb: bool = False) -> dict:
        last = {}
        for i in range(n):
            if hb and i % 10 == 0:
                sess.handle_message({"type": "rc_heartbeat"})
            last = sess.step_and_pack()
            assert not last["crash_reason"], f"Unexpected crash at step {i}: {last['crash_reason']}"
        return last

    # 1) RC ground IDLE: neutral throttle stays IDLE; pushing throttle initiates liftoff in both pos_hold & stabilize
    s_rc = LiveDigitalTwinSession()
    s_rc.handle_message({"type": "set_params", "primary_mode": "rc"})
    s_rc.handle_message({"type": "flight_action", "action": "reset_ground"})
    s_rc.step_and_pack()
    s_rc.handle_message({"type": "rc_input", "throttle": 0.50, "arm_state": "armed", "flight_mode": "pos_hold"})
    assert s_rc.step_and_pack()["flight_phase"] == "IDLE"
    s_rc.handle_message({"type": "rc_input", "throttle": 0.90, "arm_state": "armed", "flight_mode": "pos_hold"})
    assert s_rc.flight_phase == "TAKEOFF"
    f_ph = _step_until(s_rc, 260, hb=True)
    assert f_ph["flight_phase"] == "FLYING" and f_ph["pos"][1] > 1.7

    s_stab = LiveDigitalTwinSession()
    s_stab.handle_message({"type": "set_params", "primary_mode": "rc"})
    s_stab.handle_message({"type": "flight_action", "action": "reset_ground"})
    s_stab.step_and_pack()
    s_stab.handle_message({"type": "rc_input", "throttle": 0.90, "arm_state": "armed", "flight_mode": "stabilize"})
    assert s_stab.flight_phase == "FLYING"
    f_st = _step_until(s_stab, 140, hb=True)
    assert f_st["pos"][1] > 0.45

    # 2) RC CH8 kill -> armed directly on RC cockpit (emergency_killed=False) exits IDLE into TAKEOFF
    s_ch8 = LiveDigitalTwinSession()
    s_ch8.handle_message({"type": "set_params", "primary_mode": "rc"})
    s_ch8.handle_message({"type": "flight_action", "action": "reset_ground"})
    s_ch8.handle_message({"type": "rc_input", "arm_state": "kill", "flight_mode": "pos_hold"})
    s_ch8.step_and_pack()
    assert s_ch8.emergency_killed is False and s_ch8.flight_phase == "IDLE"
    s_ch8.handle_message({"type": "rc_input", "arm_state": "armed", "flight_mode": "pos_hold"})
    assert s_ch8.flight_phase == "TAKEOFF"
    f_ch8 = _step_until(s_ch8, 260, hb=True)
    assert f_ch8["flight_phase"] == "FLYING" and f_ch8["pos"][1] > 1.7

    # 3) Depleted battery IDLE -> takeoff auto-swaps battery and reaches FLYING;
    #    healthy mid/low SoC (43% & 10%) MUST take off cleanly without false voltage-sag auto-landing!
    s_bat = LiveDigitalTwinSession()
    s_bat.handle_message({"type": "flight_action", "action": "reset_ground"})
    cap = float(s_bat.env.sim.batt_cap_mah)
    s_bat.env.sim.batt_mah_used[0] = 0.99 * cap
    s_bat.env.sim.batt_soc[0] = 0.01
    s_bat.env.sim.batt_voltage_v[0] = 6.40
    s_bat._patch_fast_sim()
    s_bat.step_and_pack()
    s_bat.handle_message({"type": "flight_action", "action": "takeoff"})
    f_bat = _step_until(s_bat, 260)
    assert f_bat["flight_phase"] == "FLYING" and f_bat["pos"][1] > 1.7
    assert f_bat["powertrain"]["soc_pct"] > 90.0

    for mid_soc in (0.43, 0.10):
        s_mid = LiveDigitalTwinSession()
        s_mid.handle_message({"type": "flight_action", "action": "reset_ground"})
        cap_m = float(s_mid.env.sim.batt_cap_mah)
        s_mid.env.sim.batt_soc[0] = mid_soc
        s_mid.env.sim.batt_mah_used[0] = (1.0 - mid_soc) * cap_m
        s_mid.env.sim.batt_voltage_v[0] = 6.60 + 1.75 * mid_soc
        s_mid._patch_fast_sim()
        s_mid.step_and_pack()
        s_mid.handle_message({"type": "flight_action", "action": "takeoff"})
        f_mid = _step_until(s_mid, 280)
        assert f_mid["flight_phase"] == "FLYING" and f_mid["pos"][1] > 1.7, (
            f"Mid-SoC {mid_soc:.0%} takeoff aborted! phase={f_mid['flight_phase']} y={f_mid['pos'][1]:.2f}"
        )
        assert f_mid["session"]["low_batt_landing"] is False
        assert f_mid["powertrain"]["soc_pct"] < mid_soc * 100.0 + 1.0  # preserved realistic battery (no fake swap)

    # 4a) RC CH8=RTH + failsafe_forced in IDLE -> takeoff clears both and stays FLYING
    s_rth = LiveDigitalTwinSession()
    s_rth.handle_message({"type": "set_params", "primary_mode": "rc"})
    s_rth.handle_message({"type": "flight_action", "action": "reset_ground"})
    s_rth.handle_message({"type": "rc_input", "arm_state": "rth", "flight_mode": "pos_hold"})
    s_rth.handle_message({"type": "trigger_failsafe", "active": True})
    s_rth.step_and_pack()
    s_rth.handle_message({"type": "flight_action", "action": "takeoff"})
    assert s_rth.rc.arm_state == "armed" and s_rth.rc.is_failsafe is False
    f_rth = _step_until(s_rth, 320, hb=True)
    assert f_rth["flight_phase"] == "FLYING" and f_rth["pos"][1] > 1.7

    # 4b) RC stabilize resting on ground (phase=FLYING, throttle=0) -> takeoff launches & holds without slamming down
    s_gs = LiveDigitalTwinSession()
    s_gs.handle_message({"type": "set_params", "primary_mode": "rc"})
    s_gs.env.sim.pos[0] = torch.tensor([0.0, 0.125, 0.0])
    s_gs.env.sim.vel[0] = torch.zeros(3)
    s_gs.env.sim.last_on_ground[0] = True
    s_gs._patch_fast_sim()
    s_gs.handle_message({"type": "rc_input", "throttle": 0.0, "arm_state": "armed", "flight_mode": "stabilize"})
    s_gs.step_and_pack()
    s_gs.handle_message({"type": "flight_action", "action": "takeoff"})
    assert s_gs.flight_phase == "TAKEOFF" and s_gs.rc.throttle_unit >= 0.70
    f_gs = _step_until(s_gs, 260, hb=True)
    assert f_gs["flight_phase"] == "FLYING" and f_gs["pos"][1] > 1.5

    # 4c) RC glide IDLE -> takeoff switches CH5 to pos_hold and hovers cleanly
    s_gl = LiveDigitalTwinSession()
    s_gl.handle_message({"type": "set_params", "primary_mode": "rc"})
    s_gl.handle_message({"type": "flight_action", "action": "reset_ground"})
    s_gl.handle_message({"type": "rc_input", "arm_state": "armed", "flight_mode": "glide"})
    s_gl.step_and_pack()
    s_gl.handle_message({"type": "flight_action", "action": "takeoff"})
    assert s_gl.rc.flight_submode == "pos_hold"
    f_gl = _step_until(s_gl, 260, hb=True)
    assert f_gl["flight_phase"] == "FLYING" and f_gl["pos"][1] > 1.7

    # 5) RC CH8=KILL + reset_air stays airborne; CH8=RTH + abort_hold clears RTH and holds FLYING
    s_ra = LiveDigitalTwinSession()
    s_ra.handle_message({"type": "set_params", "primary_mode": "rc"})
    s_ra.handle_message({"type": "rc_input", "arm_state": "kill", "flight_mode": "pos_hold"})
    s_ra.step_and_pack()
    s_ra.handle_message({"type": "flight_action", "action": "reset_air"})
    assert s_ra.rc.arm_state == "armed"
    f_ra = _step_until(s_ra, 120, hb=True)
    assert f_ra["flight_phase"] == "FLYING" and f_ra["pos"][1] > 1.7

    s_ra.handle_message({"type": "rc_input", "arm_state": "rth", "flight_mode": "pos_hold"})
    s_ra.handle_message({"type": "flight_action", "action": "rth"})
    s_ra.step_and_pack()
    s_ra.handle_message({"type": "flight_action", "action": "abort_hold"})
    assert s_ra.rc.arm_state == "armed" and s_ra.flight_phase == "FLYING"

    # 6) Non-manual free_flight=False -> takeoff restores free_flight=True; pure_rl uses classical guard during TAKEOFF
    s_ff = LiveDigitalTwinSession()
    s_ff.handle_message({"type": "set_params", "control_mode": "classical", "free_flight": False})
    s_ff.handle_message({"type": "flight_action", "action": "takeoff"})
    assert s_ff.free_flight is True and s_ff.flight_phase == "TAKEOFF"

    from backend.rl.ppo import AsymmetricResidualActorCritic

    s_prl = LiveDigitalTwinSession()
    s_prl.policy = AsymmetricResidualActorCritic(
        actor_obs_dim=41 * 20,
        critic_obs_dim=41 + 14,
        action_dim=8,
        frame_dim=41,
        history_len=20,
        encoder_type="gru",
        base_mode="pure_rl",
    )
    s_prl._fast_actor = None
    s_prl.policy_loaded = True
    s_prl.env.base_mode = "pure_rl"
    s_prl.control_mode = "residual_rl"
    s_prl.handle_message({"type": "reset", "task_id": 0, "ground_start": True})
    s_prl.step_and_pack()
    s_prl.handle_message({"type": "flight_action", "action": "takeoff"})
    f_prl_to = s_prl.step_and_pack()
    assert f_prl_to["flight_phase"] == "TAKEOFF"
    assert f_prl_to["alpha_override_reason"] == "LIFECYCLE_CLASSICAL_GUARD"
    assert f_prl_to["alpha_rl"] == 0.0
    for _ in range(260):
        f_prl = s_prl.step_and_pack()
        if f_prl["flight_phase"] == "FLYING":
            break
    assert f_prl["flight_phase"] == "FLYING"
    assert f_prl["alpha_override_reason"] == "PURE_RL_ACTIVE"
    assert f_prl["alpha_rl"] == 1.0
