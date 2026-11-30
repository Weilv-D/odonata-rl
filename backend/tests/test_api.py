"""FastAPI REST & WebSocket Integration Tests for ODONATA-M200 Digital Twin."""
from __future__ import annotations

from fastapi.testclient import TestClient

from backend.api.server import app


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
