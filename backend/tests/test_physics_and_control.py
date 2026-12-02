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
    # T-H02: Run full 4.5 seconds (225 steps) spanning ENTIRE 2.0..3.6 s gust + recovery; enforce tight 0.85 m error gate
    crashed_any = False
    err_sum = 0.0
    for _ in range(225):
        _, _, _, done, info = env.step(torch.zeros((4, 8)), auto_reset=False)
        err_sum += float(info["pos_err"].mean().item())
        if torch.any(info["crashed"]):
            crashed_any = True
    assert not crashed_any
    assert (err_sum / 225.0) < 0.85
    assert float(info["pos_err"].mean().item()) < 0.60


def test_asymmetric_actor_param_budget_and_zero_init() -> None:
    for enc, h_len in [("tcn", 20), ("gru", 20), ("tcn", 8), ("mlp", 1)]:
        obs_dim = 41 * h_len
        net = AsymmetricResidualActorCritic(
            actor_obs_dim=obs_dim, critic_obs_dim=obs_dim + 31, action_dim=8,
            frame_dim=41, history_len=h_len, est_dim=8, encoder_type=enc,
        )
        assert 35_500 <= net.count_actor_parameters() <= 37_500
        x = torch.randn(16, obs_dim)
        a = net.act_deterministic(x)
        est = net.estimate_privileged(x)
        assert a.shape == (16, 8)
        assert est.shape == (16, 8)
        assert float(a.abs().max().item()) < 0.15  # Near-zero residual initialization!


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


def test_ubet_c1_smoothness_across_zero_airspeed() -> None:
    """F_fwd(U) must be C^1-continuous across U = 0 with stable positive damping (no ReLU cusp)."""
    cfg = OdonataConfig()
    us = torch.tensor([-0.04, -0.02, 0.0, 0.02, 0.04], dtype=torch.float32)
    n = us.shape[0]
    pitch = 0.695
    th4 = torch.tensor([[-0.041 + 0.115, -0.041 + 0.115, -0.041 - 0.115, -0.041 - 0.115]] * n, dtype=torch.float32)
    sim = VectorizedDragonflySim(cfg, num_envs=n, dt=0.002, device="cpu")
    sim.reset(init_pitch_rad=pitch, init_freq=12.0, init_dphi_deg=180.0)
    sim.theta_act[:] = th4
    sim.cmd_delay_buf[:, :, 0:4] = th4.unsqueeze(1)
    wind = torch.zeros((n, 3))
    wind[:, 2] = -us
    sim.set_wind(wind_base=wind)
    sim.u_fwd_filt[:] = us * math.cos(pitch)
    cmd = torch.cat([torch.full((n, 1), 12.0), torch.full((n, 1), 180.0), th4, torch.zeros((n, 2))], dim=1)
    acc = torch.zeros((n, 3))
    prev = sim.psi_f.clone()
    csum = torch.zeros((n, 3))
    csteps = torch.zeros(n)
    steps_cyc = torch.zeros(n)
    seen = torch.zeros(n, dtype=torch.bool)
    for k in range(1400):
        out = sim.step(cmd, free_flight=False)
        psi = sim.psi_f
        if k >= 700:
            wrapped = psi < prev
            if torch.any(wrapped):
                full = wrapped & seen
                acc[full] += csum[full]
                steps_cyc[full] += csteps[full]
                seen |= wrapped
                csum[wrapped] = 0.0
                csteps[wrapped] = 0.0
            csum += out["force_world"]
            csteps += 1.0
        prev = psi.clone()
    f_fwd = (acc[:, 2] / steps_cyc.clamp(min=1.0)).numpy()
    slope_left = (f_fwd[2] - f_fwd[1]) / 0.02
    slope_right = (f_fwd[3] - f_fwd[2]) / 0.02
    assert slope_left < -0.15 and slope_right < -0.15       # strictly stable positive damping on both sides
    assert abs(slope_right - slope_left) < 0.05             # C^1 derivative continuity across U = 0


def test_ubet_free_hover_matches_tethered_trim() -> None:
    """Free-flight frozen hover trim must match tethered cycle-averaged forces within 0.03 N."""
    cfg = OdonataConfig()
    pitch = 25.1 * DEG2RAD
    coll, dp = 1.6 * DEG2RAD, 5.0 * DEG2RAD
    th4 = torch.tensor([[coll + dp, coll + dp, coll - dp, coll - dp]], dtype=torch.float32)
    cmd = torch.cat([torch.tensor([[12.0, 180.0]]), th4, torch.zeros((1, 2))], dim=1)

    def _run(free_flight: bool) -> np.ndarray:
        sim = VectorizedDragonflySim(cfg, num_envs=1, dt=0.002, device="cpu")
        sim.reset(init_pitch_rad=pitch, init_freq=12.0, init_dphi_deg=180.0)
        sim.theta_act[:] = th4
        sim.cmd_delay_buf[:, :, 0:4] = th4.unsqueeze(1)
        acc = torch.zeros(3)
        csum = torch.zeros(3)
        csteps, steps_cyc, seen = 0.0, 0.0, False
        prev = float(sim.psi_f[0])
        for k in range(1400):
            out = sim.step(cmd, free_flight=free_flight)
            if free_flight:
                sim.quat[:] = euler_to_quat_yxz(torch.tensor([pitch]), torch.zeros(1), torch.zeros(1))
                sim.omega[:] = 0.0
                sim.pos[:, 1] = 2.0
            psi = float(sim.psi_f[0])
            if k >= 700:
                if psi < prev:
                    if seen:
                        acc += csum
                        steps_cyc += csteps
                    seen = True
                    csum.zero_()
                    csteps = 0.0
                csum += out["force_world"][0]
                csteps += 1.0
            prev = psi
        return (acc / max(steps_cyc, 1.0)).numpy()

    fw_t = _run(False)
    fw_f = _run(True)
    assert abs(float(fw_f[2] - fw_t[2])) <= 0.03
    assert abs(float(fw_f[1] - fw_t[1])) <= 0.03


def test_ubet_telemetry_flag_equivalence_and_singularity_free_gear() -> None:
    """compute_telemetry=False & update_battery=False must produce exact trajectories (<1e-6)
    and landing-gear righting torque must remain finite and well-behaved at +-90 deg / inverted."""
    cfg = OdonataConfig()
    torch.manual_seed(7)
    s1 = VectorizedDragonflySim(cfg, num_envs=8, dt=0.002, device="cpu")
    s1.reset(randomize_domain=True)
    torch.manual_seed(7)
    s2 = VectorizedDragonflySim(cfg, num_envs=8, dt=0.002, device="cpu")
    s2.reset(randomize_domain=True)
    # Include exact gimbal-lock pitches (+-90 deg) and inverted (180 deg roll) while touching ground
    p0 = torch.tensor([0.08, 1.57, -1.57, 0.0, 0.3, -0.4, 0.9, -0.9])
    r0 = torch.tensor([0.0, 0.0, 0.0, math.pi, 0.5, -0.7, 1.2, -1.4])
    q0 = euler_to_quat_yxz(p0, r0, torch.zeros(8))
    wind = torch.randn(8, 3)
    for s in (s1, s2):
        s.quat[:] = q0
        s.pos[:, 1] = 0.11
        s.set_wind(wind_base=wind.clone(), turb_sigma=torch.zeros(8), snap_feath_filter=True)
    cmd = torch.tensor([[12.0, 150.0, 0.1, -0.1, 0.05, -0.05, 0.1, -0.1]] * 8)
    for k in range(50):
        s1.step(cmd, free_flight=True, compute_telemetry=True, update_battery=True)
        s2.step(cmd, free_flight=True, compute_telemetry=(k == 49), update_battery=False)
    assert float((s1.pos - s2.pos).abs().max()) < 1e-6
    assert float((s1.vel - s2.vel).abs().max()) < 1e-6
    assert float((s1.quat - s2.quat).abs().max()) < 1e-6
    assert float((s1.omega - s2.omega).abs().max()) < 1e-6
    assert float((s1.imu_omega_filt - s2.imu_omega_filt).abs().max()) < 1e-6
    assert float((s1.last_stall_ratio - s2.last_stall_ratio).abs().max()) < 1e-6
    assert bool(torch.isfinite(s1.pos).all() and torch.isfinite(s1.quat).all() and torch.isfinite(s1.omega).all())
    # T-H02: Landing gear must prevent floor penetration and angular velocity divergence even when inverted/gimbal-locked
    assert float(s1.pos[:, 1].min().item()) >= 0.09
    assert float(s1.omega.abs().max().item()) < 30.0


def test_ubet_static_glide_frame_s_equals_body_frame() -> None:
    """T-C03 FIX: Independent physical invariance test — at f=0, beta=0, static glide forces must be strictly invariant
    to stroke-plane cant angle (0 rad vs 32 deg) AND lift must increase monotonically with angle of attack."""
    cfg_canted = OdonataConfig()
    cfg_flat = OdonataConfig(stroke_plane_cant=0.0)
    assert abs(cfg_canted.stroke_plane_cant - 32.0 * DEG2RAD) < 1e-6
    assert abs(cfg_flat.stroke_plane_cant) < 1e-9

    def _eval_static_glide(cfg: OdonataConfig, pitch_rad: float) -> tuple[np.ndarray, np.ndarray]:
        sim = VectorizedDragonflySim(cfg, num_envs=1, dt=0.002, device="cpu")
        sim.reset(init_pitch_rad=pitch_rad, init_freq=0.0, init_dphi_deg=90.0)
        sim.f_act[:] = 0.0
        sim.t_base_dih.zero_()
        th4 = torch.tensor([[0.05, 0.05, -0.02, -0.02]])
        sim.theta_act[:] = th4
        sim.cmd_delay_buf[:, :, 0:4] = th4.unsqueeze(1)
        sim.set_wind(wind_base=torch.tensor([[0.0, 0.0, -6.8]]))
        sim.u_fwd_filt[:] = 6.8 * math.cos(pitch_rad)
        cmd = torch.cat([torch.tensor([[0.0, 90.0]]), th4, torch.zeros((1, 2))], dim=1)
        out = sim.step(cmd, free_flight=False)
        return sim.last_strip_forces[0].sum(dim=(0, 1)).numpy(), out["force_world"][0].numpy()

    # 1) Cant-angle invariance at f=0, beta=0: rotating stroke plane by 32 deg must leave static body-frame force invariant!
    f_cant, _ = _eval_static_glide(cfg_canted, 0.12)
    f_flat, _ = _eval_static_glide(cfg_flat, 0.12)
    assert np.allclose(f_cant, f_flat, atol=1e-4)

    # 2) Independent thin-airfoil lift-slope & world-frame drag polar check (no copied BEM formula!)
    _, fw_lo = _eval_static_glide(cfg_canted, 0.06)
    _, fw_hi = _eval_static_glide(cfg_canted, 0.14)
    # Increasing pitch by +0.08 rad at U=6.8 m/s (world airflow along -Z) must increase world +Y lift and world -Z drag
    dL = float(fw_hi[1] - fw_lo[1])
    assert 0.35 < dL < 3.5  # Thin-airfoil order-of-magnitude bound (~0.5 * rho * U^2 * S * 2*pi * 0.08)
    assert float(fw_lo[2]) < 0.0 and float(fw_hi[2]) < float(fw_lo[2])  # Higher induced drag (-Z world) at higher AoA
