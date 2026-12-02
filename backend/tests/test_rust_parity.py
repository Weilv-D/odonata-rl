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
    assert sim_py.last_wing_stalled[0].tolist() == sim_rs.last_wing_stalled[0].tolist()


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
    from backend.aero.ubet_sim import euler_to_quat_yxz

    rc_cases = [
        (0.0, 0.25, 0.15, 0.65, 0.2, -0.15, 0.3, 95.0, False, False, False),
        (0.2, 0.10, 0.05, 0.50, 0.15, -0.10, 0.4, 72.0, True, False, False),   # glide fallback
        (-0.3, 0.20, 0.65, 0.70, 0.10, 0.20, -0.6, 120.0, False, False, True), # yaw_abd_only + high bank
        (0.1, 0.78, -0.82, 0.80, -0.5, 0.6, 0.5, 160.0, False, False, False),  # envelope pitch/roll barriers
        (0.0, 0.10, 0.00, 0.50, 0.2, 0.2, 0.2, 180.0, False, True, False),     # disarmed
    ]
    for yaw_r, pitch_r, roll_r, thr, rc_p, rc_r, rc_y, dphi, glide, disarm, yaw_abd in rc_cases:
        ctrl_py.yaw_abd_only = yaw_abd
        ctrl_rs.yaw_abd_only = yaw_abd
        case_bridge = FastControllerBridge(ctrl_rs)
        q_c = euler_to_quat_yxz(torch.tensor([yaw_r]), torch.tensor([pitch_r]), torch.tensor([roll_r]))
        w_c = torch.tensor([[0.4, -0.5, 0.3]])
        v_c = torch.tensor([[0.5, -0.2, 4.5 if glide else 1.8]])
        u_rc_py = ctrl_py.compute_stabilize_rc_action(
            q_c, w_c, thr, rc_p, rc_r, rc_y, dphi, glide=glide, disarmed=disarm, vel=v_c
        )
        u_rc_rs = case_bridge.compute_stabilize_rc_action(
            q_c, w_c, thr, rc_p, rc_r, rc_y, dphi, glide=glide, disarmed=disarm, vel=v_c
        )
        assert (u_rc_py - u_rc_rs).abs().max().item() < 1e-4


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


def test_rust_fast_bridge_midflight_mutations_and_rebind() -> None:
    cfg = OdonataConfig()
    sim = VectorizedDragonflySim(cfg, num_envs=1, dt=0.002, device="cpu")
    bridge = FastSimBridge(sim)
    cmd = [12.0, 90.0, 0.05, 0.05, 0.0, 0.0, 0.0, 0.0]

    # 1) Atomic set_tethered_state must NOT roll back on next step_n
    bridge.set_tethered_state([0.0, 2.0, 0.0], [1.0, 0.0, 0.0, 0.0], airspeed=6.5, body_pitch_rad=0.12)
    bridge.step_n(cmd, 5, free_flight=False, compute_telemetry_last=True, update_battery=False, include_strips=False)
    assert abs(float(sim.pos[0, 1].item()) - 2.0) < 1e-5
    assert float(sim.wind_base[0, 2].item()) < -6.0

    # 2) Mid-flight Python tensor mutation auto-detected & surgically patched (without rollback!)
    sim.pos[0] = torch.tensor([3.2, 4.1, -1.7])
    sim.batt_soc[0] = 0.42
    sim.batt_mah_used[0] = 0.58 * float(sim.batt_cap_mah)
    bridge.step_n(cmd, 2, free_flight=True, compute_telemetry_last=True, update_battery=True, include_strips=False)
    assert abs(float(sim.pos[0, 0].item()) - 3.2) < 0.1
    assert abs(float(sim.batt_soc[0].item()) - 0.42) < 0.02

    # 3) Replacing tensor storage (new data_ptr) triggers automatic view rebind
    sim.pos = torch.tensor([[1.1, 2.9, -0.4]], dtype=torch.float32)
    bridge.step_n(cmd, 2, free_flight=True, compute_telemetry_last=True, update_battery=False, include_strips=False)
    assert abs(float(sim.pos[0, 0].item()) - 1.1) < 0.1
    assert abs(float(sim.pos[0, 1].item()) - 2.9) < 0.1


def test_rust_input_validation_raises_value_error() -> None:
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

    # Bad dt <= 0 in RustUbetSim constructor must raise ValueError
    with pytest.raises(ValueError):
        odonata_fast.RustUbetSim(
            8, 0.0, 1, 2,
            [0.0]*32, [0.0]*32, [0.0]*32, [0.0]*32, [0.0]*32, [0.0]*32,
            [0.0]*32, [0.0]*32, [0.0]*32, [0.0]*16,
            [0.0]*4, [0.0]*4, [0.0]*4, [0.0]*4, [0.0]*4, [0.0]*4, [0.0]*4, [0.0]*4,
            [0.0]*47, [1.0]*3, [0.0]*3, [0.0]*3, [0.0]*5, 42,
        )

    # Bad RustGruActor weight dimension must raise ValueError
    with pytest.raises(ValueError):
        odonata_fast.RustGruActor(
            41, 20, 64, 32, 8, 8, False,
            [0.0]*10, [1.0]*10,  # wrong rms_mean/var length
            [0.0], [0.0], [0.0], [0.0],
            [0.0], [0.0], [0.0], [0.0],
            [0.0], [0.0], [0.0], [0.0],
            [0.0], [0.0],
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
