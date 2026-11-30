"""Unit & Physical Consistency Tests for ODONATA-M200 (UVLM, 6-DoF UBET, Classical Ctrl, SysID, RL)."""
from __future__ import annotations

import math
import numpy as np
import torch

from backend.aero.config import OdonataConfig, DEG2RAD
from backend.aero.uvlm import TandemUVLMSolver, biot_savart_ring_batch
from backend.aero.ubet_sim import VectorizedDragonflySim, quat_to_euler_yxz, euler_to_quat_yxz
from backend.control.classical_controller import ClassicalDragonflyController, FlightGoal
from backend.rl.env import OdonataResidualEnv
from backend.rl.ppo import AsymmetricResidualActorCritic
from backend.sysid.bench_sysid import simulate_fopdt, identify_servo_fopdt


def test_config_physical_consistency() -> None:
    cfg = OdonataConfig()
    summary = cfg.to_summary_dict()
    assert 0.60 <= summary["wingspan_m"] <= 0.72
    assert abs(summary["mass_kg"] - 0.200) < 1e-6
    assert 15.0 <= summary["wing_loading_N_m2"] <= 28.0
    assert summary["tandem_gap_m"] > 0.08


def test_quaternion_euler_roundtrip() -> None:
    p = torch.tensor([0.25, -0.15, 0.0])
    r = torch.tensor([0.30, -0.22, 0.0])
    y = torch.tensor([0.80, -1.10, 0.0])
    q = euler_to_quat_yxz(p, r, y)
    p2, r2, y2 = quat_to_euler_yxz(q)
    assert torch.allclose(p, p2, atol=1e-5)
    assert torch.allclose(r, r2, atol=1e-5)
    assert torch.allclose(y, y2, atol=1e-5)


def test_uvlm_biot_savart_and_positive_lift() -> None:
    cfg = OdonataConfig()
    # Single vortex ring should induce downwash (-Y) at its center for positive Gamma
    ring = np.array([[[0.2, 0.0, 0.1], [-0.2, 0.0, 0.1], [-0.2, 0.0, -0.1], [0.2, 0.0, -0.1]]])
    center = np.array([[0.0, 0.0, 0.0]])
    v = biot_savart_ring_batch(center, ring, core_radius=0.01)
    assert v[0, 0, 1] < -0.5  # Downwash at center!

    solver = TandemUVLMSolver(cfg, ns=4, nc=2, core_radius=0.018, max_wake_rows=10)
    res = solver.run_case(
        airspeed=5.5, freq=10.5, dphi_deg=90.0, body_pitch_deg=5.0,
        pitch_bias_deg=4.0, amp_deg=34.0, feather_deg=24.0,
        n_cycles=2, steps_per_cycle=16,
    )
    assert res.mean_lift_total > 0.5
    assert res.mean_power_total > 0.1
    assert np.isfinite(res.mean_thrust_total)


def test_ubet_6dof_hover_lift_and_moment_signs() -> None:
    cfg = OdonataConfig()
    sim = VectorizedDragonflySim(cfg, num_envs=3, dt=0.002, device="cpu")
    sim.reset(init_pitch_rad=0.24, init_freq=13.5, init_dphi_deg=180.0)

    # Env 0: trim hover; Env 1: +pitch_up (fore > hind); Env 2: +roll_right (left > right)
    cmd = torch.zeros((3, 8))
    cmd[:, 0] = 13.5
    cmd[:, 1] = 180.0
    cmd[0, 2:6] = 0.06
    # Env 1: fore wings +10 deg, hind wings -10 deg -> NOSE UP -> tau_x < 0
    cmd[1, 2:4] = 10.0 * DEG2RAD
    cmd[1, 4:6] = -10.0 * DEG2RAD
    # Env 2: left wings (0, 2) +10 deg, right wings (1, 3) -10 deg -> ROLL RIGHT -> tau_z > 0
    cmd[2, [2, 4]] = 10.0 * DEG2RAD
    cmd[2, [3, 5]] = -10.0 * DEG2RAD

    lift_sum = torch.zeros(3)
    tau_sum = torch.zeros((3, 3))
    for _ in range(120):
        out = sim.step(cmd, free_flight=False)
        lift_sum += out["force_world"][:, 1]
        tau_sum += out["torque_body"]

    mean_lift = lift_sum / 120.0
    mean_tau = tau_sum / 120.0
    assert mean_lift[0] > 1.3  # Generates substantial hover lift around 1.96 N weight
    assert mean_tau[1, 0] < mean_tau[0, 0] - 0.01  # Fore > Hind produces nose-up (-tau_x)
    assert mean_tau[2, 2] > mean_tau[0, 2] + 0.01  # Left > Right produces right-roll (+tau_z)


def test_classical_controller_hover_stability() -> None:
    torch.manual_seed(42)
    cfg = OdonataConfig()
    env = OdonataResidualEnv(cfg, num_envs=4, device="cpu", alpha_rl=0.0, sensor_noise=False)
    env.set_curriculum(0.2)
    env.reset(forced_task=0, eval_mode=True)
    # Run 2.5 seconds (125 RL steps) under classical controller alone with 3.0 m/s gust at t=2.0s
    crashed_any = False
    for _ in range(125):
        _, _, _, done, info = env.step(torch.zeros((4, 8)), auto_reset=False)
        if torch.any(info["crashed"]):
            crashed_any = True
    assert not crashed_any
    assert float(info["pos_err"].mean().item()) < 3.5


def test_asymmetric_actor_param_budget_and_zero_init() -> None:
    for enc, h_len in [("tcn", 20), ("gru", 20), ("tcn", 8)]:
        obs_dim = 42 * h_len
        net = AsymmetricResidualActorCritic(
            actor_obs_dim=obs_dim, critic_obs_dim=obs_dim + 31, action_dim=9,
            frame_dim=42, history_len=h_len, est_dim=8, encoder_type=enc,
        )
        assert net.count_actor_parameters() < 50_000
        x = torch.randn(16, obs_dim)
        a = net.act_deterministic(x)
        est = net.estimate_privileged(x)
        assert a.shape == (16, 9)
        assert est.shape == (16, 8)
        assert float(a[:, :8].abs().max().item()) < 0.15  # Near-zero residual initialization!


def test_servo_fopdt_sysid_recovery() -> None:
    rng = np.random.default_rng(7)
    t = np.arange(0.0, 1.5, 0.002)
    u = np.where(t >= 0.2, 18.0, 0.0)
    y = simulate_fopdt(t, u, gain=1.0, tau_s=0.024, delay_s=0.010) + rng.normal(0.0, 0.15, size=t.shape)
    res = identify_servo_fopdt(t, u, y)
    assert abs(res.tau_s - 0.024) < 0.003
    assert abs(res.delay_s - 0.010) <= 0.002
    assert res.r2_score > 0.99


def test_glide_schmitt_hysteresis_prevents_boundary_chatter() -> None:
    cfg = OdonataConfig()
    ctrl = ClassicalDragonflyController(cfg, device="cpu")
    q = euler_to_quat_yxz(torch.tensor([0.10]), torch.tensor([0.0]), torch.tensor([0.0]))
    om = torch.zeros((1, 3))
    goal = FlightGoal(
        target_pos=torch.tensor([[0.0, 1.8, 0.0]]),
        target_vel=torch.tensor([[0.0, -0.3, 6.0]]),
        target_yaw=torch.tensor([0.0]),
        target_speed=torch.tensor([6.0]),
        glide_flag=torch.tensor([1.0]),
        use_pos_ctrl=torch.tensor([0.0]),
    )
    # 1) High altitude & fast airspeed -> enters 0 Hz glide
    cmd_in = ctrl.compute_action(torch.tensor([[0.0, 2.0, 0.0]]), torch.tensor([[0.0, -0.2, 5.8]]), q, om, goal)
    assert float(cmd_in[0, 0].item()) == 0.0

    # 2) Inside hysteresis band (y_pred = 1.35 m, u = 5.0 m/s) -> stays smoothly in glide
    cmd_mid = ctrl.compute_action(torch.tensor([[0.0, 1.45, 0.0]]), torch.tensor([[0.0, -0.2, 5.0]]), q, om, goal)
    assert float(cmd_mid[0, 0].item()) == 0.0

    # 3) Fast sink lookahead drops y_pred < 1.15 m -> exits glide & resumes flapping
    cmd_out = ctrl.compute_action(torch.tensor([[0.0, 1.35, 0.0]]), torch.tensor([[0.0, -1.2, 5.0]]), q, om, goal)
    assert float(cmd_out[0, 0].item()) > 2.0

    # 4) Returning to y_pred = 1.35 m (below y_enter = 1.55 m) must NOT re-enter glide (no chatter!)
    cmd_no_chatter = ctrl.compute_action(torch.tensor([[0.0, 1.45, 0.0]]), torch.tensor([[0.0, -0.2, 5.0]]), q, om, goal)
    assert float(cmd_no_chatter[0, 0].item()) > 2.0
