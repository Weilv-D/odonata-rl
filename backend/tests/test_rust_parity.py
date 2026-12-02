"""Numerical parity and multi-rate 100 Hz tests for the native Rust `odonata_fast` kernels."""
from __future__ import annotations

import math
from pathlib import Path
import pytest
import torch

from backend.aero.config import OdonataConfig
from backend.aero.ubet_sim import VectorizedDragonflySim
from backend.api.server import LiveDigitalTwinSession, discover_policies
from backend.control.classical_controller import ClassicalDragonflyController, FlightGoal
from backend.fast_bridge import (
    HAS_RUST_CORE,
    FastControllerBridge,
    FastSimBridge,
    build_rust_gru_actor,
    fast_build_sensor_frame,
)
from backend.rl.env import OdonataResidualEnv
from backend.rl.ppo import load_policy_checkpoint


pytestmark = pytest.mark.skipif(not HAS_RUST_CORE, reason="odonata_fast Rust extension not built")


def test_rust_ubet_physics_parity() -> None:
    cfg = OdonataConfig()
    sim_py = VectorizedDragonflySim(cfg, num_envs=1, dt=0.002, device="cpu")
    sim_rs = VectorizedDragonflySim(cfg, num_envs=1, dt=0.002, device="cpu")
    for s in (sim_py, sim_rs):
        s.enable_boundary_shear = True
        s.enable_thermal = True
        s.enable_ground_effect = True
        s.enable_inertial_recoil = True
        s.set_wind(
            wind_base=torch.tensor([[0.8, 0.1, -0.5]]),
            turb_sigma=torch.tensor([0.6]),
            wind_gust=torch.tensor([[0.4, 0.0, 0.2]]),
        )
        s.inject_servo_fault(1, health=0.45, stuck_deg=5.0)

    bridge = FastSimBridge(sim_rs)
    cmd = torch.tensor([[13.2, 85.0, 0.12, -0.05, 0.08, -0.04, 0.07, -0.06]], dtype=torch.float32)

    torch.manual_seed(123)
    noise_seq = torch.randn(200, 3)
    idx_box = [0]
    orig_randn_like = torch.randn_like

    def _det_randn_like(t, *args, **kwargs):
        out = noise_seq[idx_box[0]].unsqueeze(0).clone()
        idx_box[0] += 1
        return out

    torch.randn_like = _det_randn_like
    try:
        for i in range(200):
            sim_py.step(cmd, free_flight=True, compute_telemetry=(i == 199), update_battery=True)
    finally:
        torch.randn_like = orig_randn_like

    bridge.step_n(
        cmd[0].tolist(),
        200,
        free_flight=True,
        compute_telemetry_last=True,
        update_battery=True,
        include_strips=True,
        noise_override=noise_seq.tolist(),
    )

    assert (sim_py.pos - sim_rs.pos).abs().max().item() < 1e-5
    assert (sim_py.vel - sim_rs.vel).abs().max().item() < 1e-5
    assert (sim_py.quat - sim_rs.quat).abs().max().item() < 1e-5
    assert (sim_py.omega - sim_rs.omega).abs().max().item() < 1e-5
    assert (sim_py.imu_accel_filt - sim_rs.imu_accel_filt).abs().max().item() < 5e-5
    assert abs(sim_py.batt_soc.item() - sim_rs.batt_soc.item()) < 1e-6
    assert (sim_py.last_strip_forces - sim_rs.last_strip_forces).abs().max().item() < 1e-5


def test_rust_classical_controller_parity() -> None:
    cfg = OdonataConfig()
    ctrl_py = ClassicalDragonflyController(cfg, device="cpu", num_envs=1)
    ctrl_rs = ClassicalDragonflyController(cfg, device="cpu", num_envs=1)
    bridge = FastControllerBridge(ctrl_rs)

    torch.manual_seed(7)
    max_err = 0.0
    for step in range(50):
        pos = torch.randn(1, 3) * 1.5 + torch.tensor([[0.0, 2.2, 0.0]])
        vel = torch.randn(1, 3) * 2.5 + torch.tensor([[0.0, 0.0, 3.0 if step > 15 else 0.2]])
        q = torch.randn(1, 4)
        q = q / q.norm()
        w = torch.randn(1, 3) * 0.5
        goal = FlightGoal(
            target_pos=pos + torch.randn(1, 3) * 0.8,
            target_vel=torch.tensor([[0.2, 0.1, 4.0 if step > 15 else 0.0]]),
            target_yaw=torch.tensor([0.3 * math.sin(step * 0.2)]),
            target_speed=torch.tensor([5.5 if step > 30 else (3.0 if step > 15 else 0.0)]),
            glide_flag=torch.tensor([1.0 if step > 35 else 0.0]),
            use_pos_ctrl=torch.tensor([1.0]),
            lookahead_pos=pos + torch.randn(1, 3) * 1.0,
        )
        ff = torch.tensor([12.5])
        sc = torch.tensor([0.5])
        u_py = ctrl_py.compute_action(pos, vel, q, w, goal, integ_scale=sc, flap_freq=ff)
        u_rs = bridge.compute_action(pos, vel, q, w, goal, integ_scale=sc, flap_freq=ff)
        max_err = max(max_err, (u_py - u_rs).abs().max().item())

    assert max_err < 1e-4

    u_rc_py = ctrl_py.compute_stabilize_rc_action(q, w, 0.65, 0.2, -0.15, 0.3, 95.0, glide=False, disarmed=False, vel=vel)
    u_rc_rs = bridge.compute_stabilize_rc_action(q, w, 0.65, 0.2, -0.15, 0.3, 95.0, glide=False, disarmed=False, vel=vel)
    assert (u_rc_py - u_rc_rs).abs().max().item() < 1e-4


def test_rust_gru_actor_and_sensor_frame_parity() -> None:
    cfg = OdonataConfig()
    env = OdonataResidualEnv(cfg, num_envs=1, device="cpu", sensor_noise=False)
    env.reset(forced_task=0, eval_mode=True)
    env.sense()
    goal = FlightGoal(
        target_pos=torch.tensor([[1.2, 2.4, -0.8]]),
        target_vel=torch.tensor([[0.4, -0.1, 2.2]]),
        target_yaw=torch.tensor([0.35]),
        target_speed=torch.tensor([2.5]),
        glide_flag=torch.tensor([0.0]),
        use_pos_ctrl=torch.tensor([1.0]),
        lookahead_pos=torch.tensor([[1.5, 2.3, 0.1]]),
    )
    f_py = env._build_sensor_frame(goal)
    f_rs = fast_build_sensor_frame(env, goal)
    assert (f_py - f_rs).abs().max().item() < 1e-5

    pols = discover_policies()
    gru_entry = next((p for p in pols if p["compatible"] and p["encoder"] == "gru" and p["path"]), None)
    if gru_entry is not None:
        policy = load_policy_checkpoint(Path(gru_entry["path"]), device=torch.device("cpu"))
        r_actor = build_rust_gru_actor(policy)
        assert r_actor is not None
        torch.manual_seed(99)
        for _ in range(15):
            obs = torch.randn(1, policy.actor_obs_dim)
            a_py, e_py = policy.act_deterministic_with_est(obs)
            a_rs, e_rs = r_actor.act_deterministic_with_est(obs[0].tolist())
            assert (a_py[0] - torch.tensor(a_rs)).abs().max().item() < 1e-5
            assert (e_py[0] - torch.tensor(e_rs)).abs().max().item() < 1e-5


def test_default_100hz_multirate_cadence() -> None:
    """Verify default 100 Hz streaming advances physics 10 ms/frame while holding 50 Hz RL control cadence."""
    sess = LiveDigitalTwinSession()
    assert sess.stream_hz == 100
    f1 = sess.step_and_pack()
    f2 = sess.step_and_pack()
    assert f1["stream_hz"] == 100 and f1["rust_accel"] is True
    # 5 substeps * 0.002s = 0.010s per frame
    assert abs((f2["t"] - f1["t"]) - 0.010) < 1e-3
    # 50 Hz control step_count advances once every 2 frames
    assert sess.env.step_count == 1
    assert abs(f2["ep_t"] - 0.020) < 1e-3
