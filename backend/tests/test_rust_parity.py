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
    for i in range(200):
        sim_py.step(
            cmd,
            free_flight=True,
            compute_telemetry=(i == 199),
            update_battery=True,
            noise_override=noise_seq[i : i + 1],
        )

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
    assert abs(sim_py.last_lift_total.item() - sim_rs.last_lift_total.item()) < 1e-5
    assert abs(sim_py.last_lift_fore.item() - sim_rs.last_lift_fore.item()) < 1e-5
    assert abs(sim_py.last_lift_hind.item() - sim_rs.last_lift_hind.item()) < 1e-5
    assert (sim_py.last_strip_forces - sim_rs.last_strip_forces).abs().max().item() < 1e-5
    assert sim_py.last_wing_stalled[0].tolist() == sim_rs.last_wing_stalled[0].tolist()

    # T-H03: Tethered wind-tunnel (free_flight=False) numerical parity
    sim_py_t = VectorizedDragonflySim(cfg, num_envs=1, dt=0.002, device="cpu")
    sim_rs_t = VectorizedDragonflySim(cfg, num_envs=1, dt=0.002, device="cpu")
    bridge_t = FastSimBridge(sim_rs_t)
    from backend.aero.ubet_sim import euler_to_quat_yxz

    q_teth = euler_to_quat_yxz(torch.tensor([0.34]), torch.tensor([0.08]), torch.tensor([0.0]))
    sim_py_t.pos[0] = torch.tensor([0.0, 1.8, 0.0])
    sim_py_t.quat[:] = q_teth
    sim_py_t.vel.zero_()
    sim_py_t.omega.zero_()
    sim_py_t.set_wind(wind_base=torch.tensor([[0.0, 0.0, -6.0]]), turb_sigma=torch.tensor([0.0]))
    sim_py_t.u_fwd_filt[0] = 6.0 * math.cos(0.34)
    bridge_t.set_tethered_state([0.0, 1.8, 0.0], q_teth[0].tolist(), airspeed=6.0, body_pitch_rad=0.34)
    cmd_t = torch.tensor([[11.0, 90.0, 0.16, 0.16, -0.04, -0.04, 0.02, -0.02]], dtype=torch.float32)
    for i in range(40):
        sim_py_t.step(cmd_t, free_flight=False, compute_telemetry=(i == 39), update_battery=False)
    bridge_t.step_n(cmd_t[0].tolist(), 40, free_flight=False, compute_telemetry_last=True, update_battery=False, include_strips=True)
    assert (sim_py_t.last_force_body - sim_rs_t.last_force_body).abs().max().item() < 1e-4
    assert (sim_py_t.last_torque_body - sim_rs_t.last_torque_body).abs().max().item() < 1e-4
    assert abs(sim_py_t.last_lift_total.item() - sim_rs_t.last_lift_total.item()) < 1e-4
    assert (sim_py_t.last_strip_forces - sim_rs_t.last_strip_forces).abs().max().item() < 1e-4

    # T-H03 & B-P1-03: Rust vs Python sanitize_nan_state() exact parity across pos, IMU, DR, faults & stalls
    for s in (sim_py_t, sim_rs_t):
        s.pos[0] = torch.tensor([float("nan"), float("nan"), float("inf")])
        s.imu_accel_filt[0] = torch.tensor([float("nan"), float("nan"), float("nan")])
        s.mass_scale[0] = float("nan")
        s.aero_scale[0] = float("inf")
        s.servo_health[0, 2] = float("nan")
        s.last_wing_stalled[0] = True
        s.last_strip_stalled[0] = True
    bridge_t.sync_from_py()
    sim_py_t.sanitize_nan_state()
    bridge_t.rsim.sanitize_nan_state()
    bridge_t.sync_to_py(include_strips=True)
    assert (sim_py_t.pos - sim_rs_t.pos).abs().max().item() < 1e-6
    assert abs(float(sim_rs_t.pos[0, 1].item()) - 1.5) < 1e-6
    assert (sim_py_t.imu_accel_filt - sim_rs_t.imu_accel_filt).abs().max().item() < 1e-5
    assert abs(float(sim_rs_t.imu_accel_filt[0, 1].item()) - cfg.gravity) < 1e-4
    assert abs(float(sim_py_t.mass_scale[0].item()) - 1.0) < 1e-6
    assert abs(float(sim_py_t.aero_scale[0].item()) - 1.0) < 1e-6
    assert not any(sim_py_t.last_wing_stalled[0].tolist())
    assert not any(sim_rs_t.last_wing_stalled[0].tolist())
    assert not bool(sim_rs_t.last_strip_stalled[0].any().item())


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

    # Comprehensive Stabilize RC parity: normal, glide (f_cmd<0.25), yaw_abd_only at high bank, barrier pitch/roll, disarmed
    from backend.aero.ubet_sim import euler_to_quat_yxz, quat_to_euler_yxz

    rc_cases = [
        (0.0, 0.25, 0.15, 0.65, 0.2, -0.15, 0.3, 95.0, False, False, False),
        (0.2, 0.10, 0.05, 0.50, 0.15, -0.10, 0.4, 72.0, True, False, False),   # glide fallback
        (-0.3, 0.20, 0.65, 0.70, 0.10, 0.20, -0.6, 120.0, False, False, True), # yaw_abd_only + high bank
        (0.1, 0.78, -0.82, 0.80, -0.5, 0.6, 0.5, 160.0, False, False, False),  # envelope pitch/roll barriers
        (0.0, 0.10, 0.00, 0.50, 0.2, 0.2, 0.2, 180.0, False, True, False),     # disarmed
    ]
    barrier_u_py = None
    for yaw_r, pitch_r, roll_r, thr, rc_p, rc_r, rc_y, dphi, glide, disarm, yaw_abd in rc_cases:
        ctrl_py.reset()
        ctrl_rs.reset()
        ctrl_py.yaw_abd_only = yaw_abd
        ctrl_rs.yaw_abd_only = yaw_abd
        case_bridge = FastControllerBridge(ctrl_rs)
        # T-C02 FIX: euler_to_quat_yxz signature is (pitch_up, roll_right, yaw_left) — verify roundtrip!
        q_c = euler_to_quat_yxz(torch.tensor([pitch_r]), torch.tensor([roll_r]), torch.tensor([yaw_r]))
        p_chk, r_chk, y_chk = quat_to_euler_yxz(q_c)
        assert abs(float(p_chk[0].item()) - pitch_r) < 1e-5
        assert abs(float(r_chk[0].item()) - roll_r) < 1e-5
        assert abs(float(y_chk[0].item()) - yaw_r) < 1e-5
        v_c = torch.tensor([[0.5, -0.2, 4.5 if glide else 1.8]])
        ff_c = torch.tensor([0.0 if (glide or disarm) else 12.5])
        # Step 6 sequential ticks with oscillating gyro rates to verify notch-filter parity too (B-P1-05)
        for k in range(6):
            osc = math.sin(2.0 * math.pi * 12.5 * k * ctrl_py.control_dt)
            w_c = torch.tensor([[0.4 + 0.6 * osc, -0.5, 0.3 - 0.5 * osc]])
            u_rc_py = ctrl_py.compute_stabilize_rc_action(
                q_c, w_c, thr, rc_p, rc_r, rc_y, dphi, glide=glide, disarmed=disarm, vel=v_c, flap_freq=ff_c
            )
            u_rc_rs = case_bridge.compute_stabilize_rc_action(
                q_c, w_c, thr, rc_p, rc_r, rc_y, dphi, glide=glide, disarmed=disarm, vel=v_c, flap_freq=ff_c
            )
            assert (u_rc_py - u_rc_rs).abs().max().item() < 1e-4
            if abs(pitch_r - 0.78) < 1e-3 and k == 0:
                barrier_u_py = u_rc_py.clone()

    # Confirm Case 4 pitch barrier (0.78 rad > pitch_barrier_hi=0.72) genuinely adds nose-down authority vs 0.60 rad
    assert barrier_u_py is not None
    ctrl_py.reset()
    q_lo = euler_to_quat_yxz(torch.tensor([0.60]), torch.tensor([-0.82]), torch.tensor([0.1]))
    w_b0 = torch.tensor([[0.4, -0.5, 0.3]])
    u_no_bar = ctrl_py.compute_stabilize_rc_action(
        q_lo, w_b0, 0.80, -0.5, 0.6, 0.5, 160.0,
        glide=False, disarmed=False, vel=torch.tensor([[0.5, -0.2, 1.8]]), flap_freq=torch.tensor([12.5]),
    )
    fore_minus_hind_bar = float((barrier_u_py[0, 2] + barrier_u_py[0, 3]) - (barrier_u_py[0, 4] + barrier_u_py[0, 5]))
    fore_minus_hind_lo = float((u_no_bar[0, 2] + u_no_bar[0, 3]) - (u_no_bar[0, 4] + u_no_bar[0, 5]))
    assert fore_minus_hind_bar < fore_minus_hind_lo - 0.05


def test_rust_gru_actor_and_sensor_frame_parity() -> None:
    from backend.rl.ppo import AsymmetricResidualActorCritic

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

    # Always test RustGruActor parity on a deterministic randomly-initialized network (never skipped!)
    torch.manual_seed(2026)
    synth_policy = AsymmetricResidualActorCritic(
        actor_obs_dim=env.actor_obs_dim,
        critic_obs_dim=env.critic_obs_dim,
        frame_dim=env.frame_dim,
        history_len=env.history_len,
        encoder_type="gru",
    ).eval()
    synth_policy.actor_rms.mean.copy_(torch.randn(env.actor_obs_dim) * 0.3)
    synth_policy.actor_rms.var.copy_(torch.rand(env.actor_obs_dim) * 1.5 + 0.25)
    r_synth = build_rust_gru_actor(synth_policy)
    assert r_synth is not None
    for _ in range(10):
        obs = torch.randn(1, synth_policy.actor_obs_dim)
        a_py, e_py = synth_policy.act_deterministic_with_est(obs)
        a_rs, e_rs = r_synth.act_deterministic_with_est(obs[0].tolist())
        assert (a_py[0] - torch.tensor(a_rs)).abs().max().item() < 1e-5
        assert (e_py[0] - torch.tensor(e_rs)).abs().max().item() < 1e-5


def _find_compatible_gru_checkpoint() -> dict | None:
    pols = discover_policies()
    return next((p for p in pols if p["compatible"] and p["encoder"] == "gru" and p["path"]), None)


@pytest.mark.skipif(
    _find_compatible_gru_checkpoint() is None,
    reason="No compatible trained GRU checkpoint found on disk",
)
def test_rust_gru_actor_real_checkpoint_parity() -> None:
    """T-H02 FIX: Explicit skipif when checkpoints are absent (never silently absorbed as PASS)."""
    gru_entry = _find_compatible_gru_checkpoint()
    assert gru_entry is not None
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


def test_rust_fast_bridge_midflight_mutations_and_rebind() -> None:
    """T-C04 FIX: Prove surgical mid-flight patch preserves Rust internal IMU/delay/wake rings (vs full sync_from_py)."""
    cfg = OdonataConfig()
    sim = VectorizedDragonflySim(cfg, num_envs=1, dt=0.002, device="cpu")
    sim_twin = VectorizedDragonflySim(cfg, num_envs=1, dt=0.002, device="cpu")
    bridge = FastSimBridge(sim)
    bridge_reset = FastSimBridge(sim_twin)
    cmd = [12.5, 90.0, 0.14, -0.10, 0.08, -0.06, 0.05, -0.04]

    # Prime internal delay_ring, wake_ring, and IMU filters for 20 substeps on both twins
    bridge.step_n(cmd, 20, free_flight=True, compute_telemetry_last=True, update_battery=True, include_strips=False)
    bridge_reset.step_n(cmd, 20, free_flight=True, compute_telemetry_last=True, update_battery=True, include_strips=False)
    imu_before = sim.imu_omega_filt[0].clone()
    assert float(imu_before.norm().item()) > 1e-3  # Non-trivial filter history exists in Rust

    # 1) Atomic set_tethered_state must NOT roll back on next step_n
    bridge.set_tethered_state([0.0, 2.0, 0.0], [1.0, 0.0, 0.0, 0.0], airspeed=6.5, body_pitch_rad=0.12)
    bridge.step_n(cmd, 5, free_flight=False, compute_telemetry_last=True, update_battery=False, include_strips=False)
    assert abs(float(sim.pos[0, 1].item()) - 2.0) < 1e-5
    assert float(sim.wind_base[0, 2].item()) < -6.0

    # 2) Surgical mid-flight Python tensor mutations (pos, f_act, theta_act, abd_act, wind_turb, battery, last_body_accel, last_on_ground)
    #    must propagate to Rust WITHOUT wiping Rust's internal delay/wake/IMU history!
    sim.pos[0] = torch.tensor([3.2, 4.1, -1.7])
    sim.f_act[0] = 14.2
    sim.theta_act[0] = torch.tensor([0.11, -0.09, 0.07, -0.05])
    sim.abd_act[0] = torch.tensor([0.06, -0.04])
    sim.wind_turb[0] = torch.tensor([0.35, -0.10, 0.25])
    sim.batt_soc[0] = 0.42
    sim.batt_mah_used[0] = 0.58 * float(sim.batt_cap_mah)
    sim.batt_current_a[0] = 2.4
    sim.elec_power_w[0] = 18.5
    sim.endurance_min[0] = 6.5
    sim.last_body_accel[0] = torch.tensor([0.1, 9.81, -0.2])
    sim.last_on_ground[0] = False

    # Compare against twin that clears Python delay/wake rings and does full sync_from_py()
    sim_twin.pos[0] = sim.pos[0].clone()
    sim_twin.f_act[0] = sim.f_act[0].clone()
    sim_twin.theta_act[0] = sim.theta_act[0].clone()
    sim_twin.abd_act[0] = sim.abd_act[0].clone()
    sim_twin.wind_turb[0] = sim.wind_turb[0].clone()
    sim_twin.batt_soc[0] = sim.batt_soc[0].clone()
    sim_twin.batt_mah_used[0] = sim.batt_mah_used[0].clone()
    sim_twin.cmd_delay_buf.zero_()
    sim_twin.wake_ring.zero_()
    sim_twin.imu_omega_filt.zero_()
    bridge_reset.sync_from_py()

    bridge.step_n(cmd, 2, free_flight=True, compute_telemetry_last=True, update_battery=True, include_strips=False)
    bridge_reset.step_n(cmd, 2, free_flight=True, compute_telemetry_last=True, update_battery=True, include_strips=False)

    assert abs(float(sim.pos[0, 0].item()) - 3.2) < 0.1
    assert abs(float(sim.f_act[0].item()) - 14.2) < 0.8
    assert abs(float(sim.batt_soc[0].item()) - 0.42) < 0.02
    # Proves bridge kept non-zero Rust IMU/delay/wake state instead of silently wiping via sync_from_py()!
    assert float((sim.imu_omega_filt[0] - sim_twin.imu_omega_filt[0]).abs().max().item()) > 1e-4

    # 3) Replacing tensor storage (both input pos AND output last_lift_total) triggers automatic view rebind (B-P1-06)
    sim.pos = torch.tensor([[1.1, 2.9, -0.4]], dtype=torch.float32)
    sim.last_lift_total = torch.zeros((1,), dtype=torch.float32)
    bridge.step_n(cmd, 2, free_flight=True, compute_telemetry_last=True, update_battery=False, include_strips=False)
    assert abs(float(sim.pos[0, 0].item()) - 1.1) < 0.1
    assert abs(float(sim.pos[0, 1].item()) - 2.9) < 0.1
    assert abs(float(sim.last_lift_total[0].item())) > 0.01  # Output tensor rebound & written cleanly!


def test_rust_input_validation_raises_value_error() -> None:
    """T-H05 & B-P3-01: Rust constructors & mutators reject short slices, non-ascending grids, and non-positive params."""
    import odonata_fast

    cfg = OdonataConfig()
    sim = VectorizedDragonflySim(cfg, num_envs=1, dt=0.002, device="cpu")
    bridge = FastSimBridge(sim)

    # Short cmd slice must raise ValueError, NOT panic/abort
    with pytest.raises(ValueError):
        bridge.rsim.step_n([12.0, 90.0], 1, True, True, False, None)

    # Bad dynamic patch slice lengths must raise ValueError
    with pytest.raises(ValueError):
        bridge.rsim.patch_dynamic_state([0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.0, 0.0, 0.0, 0.0, [0.0]*4, [0.0]*2, 0.0, [0.0]*3, [0.0]*7)

    # Short buffer in sync_state_from_py must raise ValueError instead of silently ignoring (B-P3-01)
    with pytest.raises(ValueError):
        bridge.rsim.sync_state_from_py(
            [0.0, 2.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
            0.0, 0.0, 0.0, 0.0, [0.0] * 4, [0.0] * 2, 0.0,
            [0.0] * 2, 0,  # too short cmd_delay_flat!
            [0.0] * (sim.wake_ring.shape[1] * sim.wake_ring.shape[2] * sim.wake_ring.shape[3]), 0,
            [0.0] * 3, [0.0] * 3, [0.0] * 3, 0.0,
            1.0, 1.0, 1.0, 0.0, 1.0,
            [1.0] * 4, [0.0] * 4,
            [0.0] * 30, [0.0] * 7, [True] * 4, [0.0] * 4,
        )

    # Bad dt <= 0 AND short Vec slice in RustUbetSim constructor must raise ValueError
    with pytest.raises(ValueError):
        odonata_fast.RustUbetSim(
            8, 0.0, 1, 2,
            [0.0]*32, [0.0]*32, [0.0]*32, [0.0]*32, [0.0]*32, [0.0]*32,
            [0.0]*32, [0.0]*32, [0.0]*32, [0.0]*16,
            [0.0]*4, [0.0]*4, [0.0]*4, [0.0]*4, [0.0]*4, [0.0]*4, [0.0]*4, [0.0]*4,
            [0.0]*47, [1.0]*3, [0.0]*3, [0.0]*3, [0.0]*5, 42,
        )
    with pytest.raises(ValueError):
        odonata_fast.RustUbetSim(
            8, 0.002, 1, 2,
            [0.0]*10, [0.0]*32, [0.0]*32, [0.0]*32, [0.0]*32, [0.0]*32,  # short t_r!
            [0.0]*32, [0.0]*32, [0.0]*32, [0.0]*16,
            [0.0]*4, [0.0]*4, [0.0]*4, [0.0]*4, [0.0]*4, [0.0]*4, [0.0]*4, [0.0]*4,
            [0.0]*47, [1.0]*3, [0.0]*3, [0.0]*3, [0.0]*5, 42,
        )

    # RustClassicalController constructor validation: non-ascending u_grid & non-positive control_dt (T-H05 & B-P3-01)
    ctrl_py = ClassicalDragonflyController(cfg, device="cpu")
    mdl = ctrl_py.model
    sg = mdl.slope_grid
    gs = mdl._glide_slopes
    glide_scalars = [
        float(mdl.glide_coll), float(mdl.glide_dp), float(mdl.glide_pitch),
        float(gs["dLift_dpitch"]), float(gs["dFwd_dpitch"]), float(gs["dPitchMoment_dpitch"]),
        float(mdl.dphi_hover_deg), float(mdl.dphi_cruise_deg),
        float(mdl.dphi_blend_start), float(mdl.dphi_blend_end),
    ]
    ctrl_params_valid = [
        float(ctrl_py.control_dt), float(ctrl_py.cfg.mass), float(ctrl_py.cfg.freq_max),
        float(ctrl_py.k_pos[0]), float(ctrl_py.k_pos[1]), float(ctrl_py.k_pos[2]),
        float(ctrl_py.k_vel[0]), float(ctrl_py.k_vel[1]), float(ctrl_py.k_vel[2]),
        float(ctrl_py.k_ff_acc), float(ctrl_py.lookahead_dt), float(ctrl_py.a_ff_max),
        float(ctrl_py.a_lo[0]), float(ctrl_py.a_lo[1]), float(ctrl_py.a_lo[2]),
        float(ctrl_py.a_hi[0]), float(ctrl_py.a_hi[1]), float(ctrl_py.a_hi[2]),
        float(ctrl_py.t_vel_lpf), float(ctrl_py.t_sched), float(ctrl_py.t_int), float(ctrl_py.t_track),
        float(ctrl_py.i_v_max[0]), float(ctrl_py.i_v_max[1]), float(ctrl_py.i_v_max[2]), float(ctrl_py.t_relax),
        float(ctrl_py.kp_pitch), float(ctrl_py.kd_pitch),
        float(ctrl_py.kp_roll), float(ctrl_py.kd_roll),
        float(ctrl_py.kp_yaw), float(ctrl_py.kd_yaw),
        float(ctrl_py.pitch_rate_max), float(ctrl_py.roll_rate_max),
        float(ctrl_py.alpha_max[0]), float(ctrl_py.alpha_max[1]), float(ctrl_py.alpha_max[2]),
        float(ctrl_py.t_int_pitch), float(ctrl_py.t_track_pitch), float(ctrl_py.i_pitch_max),
        float(ctrl_py.k_ff_pitch_aero), float(ctrl_py.yaw_wing_budget_rad), float(ctrl_py.coll_lift_assist_rad),
        float(ctrl_py.notch_q), float(ctrl_py.notch_min_hz), float(ctrl_py.notch_max_hz), float(ctrl_py.notch_bypass_hz),
        float(ctrl_py.k_roll), float(ctrl_py.roll_max), float(ctrl_py.pitch_min), float(ctrl_py.pitch_max),
        float(ctrl_py.roll_barrier_rad), float(ctrl_py.pitch_barrier_hi), float(ctrl_py.pitch_barrier_lo),
        float(ctrl_py.glide_blend_tau),
    ]
    # B-P1-03 & T-H03: RustUbetSim rejects zero mass_nom, zero inertia, zero batt_cap_mah, zero wake denom
    valid_scalars = [1.0] * 47
    for bad_idx in (11, 13, 23, 46):
        sc_bad = list(valid_scalars)
        sc_bad[bad_idx] = 0.0
        with pytest.raises(ValueError):
            odonata_fast.RustUbetSim(
                8, 0.002, 1, 16,
                [0.1]*32, [0.05]*32, [0.01]*32, [0.01]*32, [0.0]*32, [0.0]*32,
                [0.0]*32, [0.0]*32, [0.0]*32, [0.5]*16,
                [1.0]*4, [0.0]*4, [0.0]*4, [0.0]*4, [0.0]*4, [0.5]*4, [0.01]*4, [0.1]*4,
                sc_bad, [1e-3, 2e-3, 1e-3], [0.01]*3, [0.01]*3, [1.0, 0.0, 0.0, 0.0, 0.0], 42,
            )
    with pytest.raises(ValueError):
        odonata_fast.RustUbetSim(
            8, 0.002, 1, 16,
            [0.1]*32, [0.05]*32, [0.01]*32, [0.01]*32, [0.0]*32, [0.0]*32,
            [0.0]*32, [0.0]*32, [0.0]*32, [0.5]*16,
            [1.0]*4, [0.0]*4, [0.0]*4, [0.0]*4, [0.0]*4, [0.5]*4, [0.01]*4, [0.1]*4,
            valid_scalars, [1e-3, 0.0, 1e-3], [0.01]*3, [0.01]*3, [1.0, 0.0, 0.0, 0.0, 0.0], 42,
        )

    # RustClassicalController constructor validation (B-P1-01 & T-H03):
    # - coll_lift_assist_rad == 0.0 (index 42) is VALID and MUST succeed!
    # - kd_yaw == 0 (index 31), notch_q == 0 (index 43), t_int == 0 (index 20), bad dp_opt len, equal dphi blend MUST raise ValueError!
    def _make_rctrl(u_g=None, dp_o=None, gs_v=None, cp_v=None, lim6_v=None, row_s_v=None):
        return odonata_fast.RustClassicalController(
            int(mdl.n_u), int(mdl.n_f),
            u_g if u_g is not None else mdl.u_grid.detach().cpu().reshape(-1).tolist(),
            mdl.f_grid.detach().cpu().reshape(-1).tolist(),
            mdl.f_lo.detach().cpu().reshape(-1).tolist(),
            mdl.f_hi.detach().cpu().reshape(-1).tolist(),
            mdl.f_opt.detach().cpu().reshape(-1).tolist(),
            mdl.coll_opt.detach().cpu().reshape(-1).tolist(),
            dp_o if dp_o is not None else mdl.dp_opt.detach().cpu().reshape(-1).tolist(),
            mdl.pitch_opt.detach().cpu().reshape(-1).tolist(),
            mdl.coll_grid.detach().cpu().reshape(-1).tolist(),
            mdl.dp_grid.detach().cpu().reshape(-1).tolist(),
            mdl.pitch_grid.detach().cpu().reshape(-1).tolist(),
            mdl.B_grid.detach().cpu().reshape(-1).tolist(),
            mdl.y0_grid.detach().cpu().reshape(-1).tolist(),
            sg["dLift_df"].detach().cpu().reshape(-1).tolist(),
            sg["dThrust_df"].detach().cpu().reshape(-1).tolist(),
            sg["dPitchMoment_df"].detach().cpu().reshape(-1).tolist(),
            sg["dLift_dpitch"].detach().cpu().reshape(-1).tolist(),
            sg["dFwd_dpitch"].detach().cpu().reshape(-1).tolist(),
            sg["dPitchMoment_dpitch"].detach().cpu().reshape(-1).tolist(),
            mdl.B_glide.detach().cpu().reshape(-1).tolist(),
            [float(x) for x in mdl.y0_glide.detach().cpu().tolist()],
            gs_v if gs_v is not None else glide_scalars,
            cp_v if cp_v is not None else ctrl_params_valid,
            [True, True, True],
            [float(x) for x in ctrl_py._inertia.detach().cpu().tolist()],
            lim6_v if lim6_v is not None else [float(x) for x in ctrl_py._lim6.detach().cpu().tolist()],
            row_s_v if row_s_v is not None else [float(x) for x in ctrl_py._row_scale.detach().cpu().tolist()],
        )

    # Valid zero coll_lift_assist_rad (index 42) must succeed (fails if B-P1-01 off-by-two bug returns!)
    ok_zero_assist = list(ctrl_params_valid)
    ok_zero_assist[42] = 0.0
    assert _make_rctrl(cp_v=ok_zero_assist) is not None

    bad_u_grid = mdl.u_grid.detach().cpu().reshape(-1).tolist()
    bad_u_grid[1] = bad_u_grid[0]  # non-ascending!
    with pytest.raises(ValueError):
        _make_rctrl(u_g=bad_u_grid)
    with pytest.raises(ValueError):
        _make_rctrl(dp_o=[0.0])  # short dp_opt
    bad_gs = list(glide_scalars)
    bad_gs[9] = bad_gs[8]  # dphi_blend_end == dphi_blend_start -> div-by-zero
    with pytest.raises(ValueError):
        _make_rctrl(gs_v=bad_gs)
    for bad_cp_idx in (0, 1, 7, 19, 20, 21, 25, 27, 29, 31, 37, 38, 41, 43, 47, 54):
        bad_cp = list(ctrl_params_valid)
        bad_cp[bad_cp_idx] = 0.0
        with pytest.raises(ValueError):
            _make_rctrl(cp_v=bad_cp)
    bad_lim6 = [float(x) for x in ctrl_py._lim6.detach().cpu().tolist()]
    bad_lim6[5] = 0.0
    with pytest.raises(ValueError):
        _make_rctrl(lim6_v=bad_lim6)
    bad_row_scale = [float(x) for x in ctrl_py._row_scale.detach().cpu().tolist()]
    bad_row_scale[2] = 0.0
    with pytest.raises(ValueError):
        _make_rctrl(row_s_v=bad_row_scale)

    # Bad RustGruActor weight dimension & negative rms_var must raise ValueError
    with pytest.raises(ValueError):
        odonata_fast.RustGruActor(
            41, 20, 64, 32, 8, 8, False,
            [0.0]*10, [1.0]*10,  # wrong rms_mean/var length
            [0.0], [0.0], [0.0], [0.0],
            [0.0], [0.0], [0.0], [0.0],
            [0.0], [0.0], [0.0], [0.0],
            [0.0], [0.0],
        )
    with pytest.raises(ValueError):
        odonata_fast.RustGruActor(
            2, 1, 2, 2, 2, 2, False,
            [0.0, 0.0], [-0.5, 1.0],  # negative rms_var!
            [0.0]*12, [0.0]*12, [0.0]*6, [0.0]*6,
            [0.0]*4, [0.0]*2, [0.0]*4, [0.0]*2,
            [0.0]*8, [0.0]*2, [0.0]*4, [0.0]*2,
            [0.0]*4, [0.0]*2,
        )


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
