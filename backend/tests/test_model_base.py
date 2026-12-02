"""Tests of the model-based classical base: identified tables, allocation decoupling, integrators,
unified sensing, pure 8-DoF residual blending, unpowered glide mask, and checkpoint compatibility."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from backend.aero.config import OdonataConfig, DEG2RAD
from backend.aero.ubet_sim import VectorizedDragonflySim, euler_to_quat_yxz
from backend.control.base_model import IdentifiedPlant
from backend.control.classical_controller import (
    ClassicalDragonflyController,
    FlightGoal,
    _solve_spd2,
    _solve_spd3,
    _solve_spd4,
)
from backend.rl.env import OdonataResidualEnv
from backend.rl.ppo import load_policy_checkpoint

I_XX, I_YY, I_ZZ = OdonataConfig().inertia


def _calibrated_cfg() -> OdonataConfig:
    cfg = OdonataConfig()
    cal_path = Path(__file__).resolve().parents[2] / "experiments" / "results" / "calibrated_aero.json"
    if cal_path.exists():
        for k, v in json.loads(cal_path.read_text(encoding="utf-8")).items():
            if hasattr(cfg.aero, k):
                setattr(cfg.aero, k, float(v))
    return cfg


def _hover_goal(b: int, target_y: float = 2.0) -> FlightGoal:
    return FlightGoal(
        target_pos=torch.tensor([[0.0, target_y, 0.0]] * b),
        target_vel=torch.zeros((b, 3)),
        target_yaw=torch.zeros(b),
        target_speed=torch.zeros(b),
        glide_flag=torch.zeros(b),
        use_pos_ctrl=torch.ones(b),
    )


def _state(b: int, pitch: float = 0.64, vel_z: float = 0.0) -> tuple:
    pos = torch.tensor([[0.0, 2.0, 0.0]] * b)
    vel = torch.tensor([[0.0, 0.0, vel_z]] * b)
    quat = euler_to_quat_yxz(torch.full((b,), pitch), torch.zeros(b), torch.zeros(b))
    return pos, vel, quat, torch.zeros((b, 3))


def _tether(cfg: OdonataConfig, us, pitch, f, theta4, n_steps: int) -> tuple:
    """Cycle- / time-averaged world force and body torque of the tethered plant (2nd half of n_steps)."""
    n = len(us)
    sim = VectorizedDragonflySim(cfg, num_envs=n, dt=0.002, device="cpu")
    sim.reset()
    sim.quat[:] = euler_to_quat_yxz(torch.tensor(pitch), torch.zeros(n), torch.zeros(n))
    sim.f_act[:] = torch.tensor(f, dtype=torch.float32)
    dphi_deg = np.where(np.asarray(us) > 1.8, 90.0, 180.0)
    sim.psi_h[:] = torch.tensor(dphi_deg * DEG2RAD, dtype=torch.float32)
    theta4 = torch.tensor(theta4, dtype=torch.float32)
    sim.theta_act[:] = theta4
    sim.cmd_delay_buf[:, :, 0:4] = theta4.unsqueeze(1)
    wind = torch.zeros((n, 3))
    wind[:, 2] = -torch.tensor(us, dtype=torch.float32)
    sim.set_wind(wind_base=wind)
    cmd = torch.cat([
        torch.tensor(f, dtype=torch.float32).unsqueeze(1),
        torch.tensor(dphi_deg, dtype=torch.float32).unsqueeze(1),
        theta4,
        torch.zeros((n, 2)),
    ], dim=1)
    acc = torch.zeros((n, 6))
    half = n_steps // 2
    prev = sim.psi_f.clone()
    csum = torch.zeros((n, 6))
    csteps = torch.zeros((n,))
    steps_cyc = torch.zeros((n,))
    seen_wrap = torch.zeros((n,), dtype=torch.bool)
    for k in range(n_steps):
        out = sim.step(cmd, free_flight=False)
        psi = sim.psi_f
        if k >= half:
            vals = torch.cat([out["force_world"], out["torque_body"]], dim=1)
            wrapped = (psi < prev) & (torch.tensor(f, dtype=torch.float32) > 0.0)
            if torch.any(wrapped):
                full = wrapped & seen_wrap
                acc[full] += csum[full]
                steps_cyc[full] += csteps[full]
                seen_wrap |= wrapped
                csum[wrapped] = 0.0
                csteps[wrapped] = 0.0
            csum += vals
            csteps += 1.0
        prev = psi.clone()
    flapping = torch.tensor(f, dtype=torch.float32) > 0.0
    mean = torch.where(flapping.unsqueeze(-1), acc / steps_cyc.clamp(min=1.0).unsqueeze(-1), csum / csteps.clamp(min=1.0).unsqueeze(-1))
    return mean[:, 0:3].numpy(), mean[:, 3:6].numpy()


# ----------------------------------------------------------------------------- identified tables
def test_identified_tables_match_the_plant_at_the_selected_operating_points() -> None:
    cfg = _calibrated_cfg()
    model = IdentifiedPlant(cfg)
    assert model.n_u >= 6 and model.n_f >= 5
    assert bool((model.f_lo < model.f_hi).all())
    # Selected points are wing-balanced level trims
    fore = model.coll_opt + model.dp_opt
    hind = model.coll_opt - model.dp_opt
    assert bool((fore <= 25.0 * DEG2RAD + 1e-4).all()) and bool((hind >= -10.0 * DEG2RAD - 1e-4).all())
    # Bilinear lookup reproduces the grid at grid nodes
    u0 = model.u_grid[0].reshape(1)
    c0, _, p0 = model.lookup_trim(u0, model.f_grid[3].reshape(1))
    assert float(c0[0]) == pytest.approx(float(model.coll_grid[0, 3]), abs=1e-5)
    assert float(p0[0]) == pytest.approx(float(model.pitch_grid[0, 3]), abs=1e-5)
    # Tethered plant at the selected hover and cruise points: lift = weight, no forward force, no pitch moment
    idx = [0, model.n_u - 1]
    us = [float(model.u_grid[i]) for i in idx]
    coll = [float(model.coll_opt[i]) for i in idx]
    dp = [float(model.dp_opt[i]) for i in idx]
    fw, tau = _tether(cfg, us, [float(model.pitch_opt[i]) for i in idx], [float(model.f_opt[i]) for i in idx],
                      [[coll[i] + dp[i], coll[i] + dp[i], coll[i] - dp[i], coll[i] - dp[i]] for i in range(2)], 1400)
    assert np.all(np.abs(fw[:, 1] - cfg.weight) < 0.04)
    assert np.all(np.abs(fw[:, 2]) < 0.06)
    assert np.all(np.abs(tau[:, 0]) < 0.004)


# ----------------------------------------------------------------------------- allocation
def _x_mix_yaw_moment(B_full: torch.Tensor, delta: float) -> tuple:
    """Old base yaw X-mixer: equal deflections [FL-, FR+, HL+, HR-]; returns (yaw, roll) moment."""
    du = torch.tensor([[-delta, delta, delta, -delta, 0.0, 0.0]])
    out = torch.bmm(B_full, du.unsqueeze(-1)).squeeze(-1)[0]
    return float(out[3]), float(out[4])


def test_allocation_decouples_yaw_roll_and_pitch_from_lift() -> None:
    ctrl = ClassicalDragonflyController(OdonataConfig(), device="cpu")
    mdl = ctrl.model
    lo, hi = torch.full((1, 6), -0.6), torch.full((1, 6), 0.6)
    for i_u, glide in [(0, 0.0), (mdl.n_u - 1, 0.0), (mdl.n_u - 1, 1.0)]:
        u, f = mdl.u_grid[i_u].reshape(1), mdl.f_opt[i_u].reshape(1)
        plant = mdl.sample(u, f, torch.tensor([glide]))
        B = plant.B
        du = ctrl._allocate(B, torch.tensor([[0.0, 0.0, 0.005, 0.0]]), lo, hi)
        out = torch.bmm(B, du.unsqueeze(-1)).squeeze(-1)[0]
        assert float(out[2]) == pytest.approx(0.005, rel=6e-2)
        assert float(out[3].abs()) < 2e-4            # roll leakage < 4 % of the yaw demand
        assert float(out[0].abs()) < 2e-4            # lift leakage
        du_abd = ctrl._allocate(B, torch.tensor([[0.0, 0.0, 0.005, 0.0]]), lo, hi, yaw_abd_only=True)
        out_abd = torch.bmm(B, du_abd.unsqueeze(-1)).squeeze(-1)[0]
        assert float(out_abd[2]) == pytest.approx(0.005, rel=1e-3)
        assert float(out_abd[3].abs()) < 1e-5 and float(out_abd[0].abs()) < 1e-5
        if glide == 0.0:
            # The old equal X-mixer drags a roll moment of the order of the yaw moment it asks for
            yaw_unit, _ = _x_mix_yaw_moment(plant.Bfull, 0.01)
            yaw_old, roll_old = _x_mix_yaw_moment(plant.Bfull, 0.005 / abs(yaw_unit) * 0.01)
            assert abs(yaw_old) == pytest.approx(0.005, rel=1e-3)
            assert abs(roll_old) > 0.25 * abs(yaw_old)

    # Pure pitch moment in glide: lift-neutral; hind wings have ~2.5x higher lift slope than fore wings,
    # so lift-neutral pitch allocation moves fore wings more than hind wings
    plant = mdl.sample(mdl.u_grid[-1].reshape(1), mdl.f_opt[-1].reshape(1), torch.tensor([1.0]))
    du = ctrl._allocate(plant.B, torch.tensor([[0.0, -0.02, 0.0, 0.0]]), lo, hi)
    out = torch.bmm(plant.B, du.unsqueeze(-1)).squeeze(-1)[0]
    assert float(out[1]) == pytest.approx(-0.02, rel=1e-3)
    assert float(out[0].abs()) < 1e-4
    assert float(du[0, 0:2].abs().sum()) > 1.5 * float(du[0, 2:4].abs().sum())


def test_glide_pitch_allocation_is_lift_neutral_in_the_plant() -> None:
    cfg = OdonataConfig()
    ctrl = ClassicalDragonflyController(cfg, device="cpu")
    mdl = ctrl.model
    u = mdl.u_grid[-1].reshape(1)
    plant = mdl.sample(u, mdl.f_opt[-1].reshape(1), torch.tensor([1.0]))
    du = ctrl._allocate(plant.B, torch.tensor([[0.0, -0.02, 0.0, 0.0]]), torch.full((1, 6), -0.6), torch.full((1, 6), 0.6))
    Bg = mdl.B_glide
    fore_unit = float(Bg[2, 0] - Bg[2, 2])
    e = -0.02 / (2.0 * fore_unit)
    equal = torch.tensor([e, e, -e, -e])
    trim4 = [mdl.glide_coll + mdl.glide_dp, mdl.glide_coll + mdl.glide_dp, mdl.glide_coll - mdl.glide_dp, mdl.glide_coll - mdl.glide_dp]
    base4 = np.array(trim4)
    theta = np.stack([base4, base4 + du[0, 0:4].numpy(), base4 + equal.numpy()])
    fw, tau = _tether(cfg, [6.8] * 3, [mdl.glide_pitch] * 3, [0.0] * 3, theta, 800)
    assert tau[1, 0] - tau[0, 0] == pytest.approx(-0.02, abs=0.004)
    assert abs(fw[1, 1] - fw[0, 1]) < 0.03          # allocation keeps the glide lift
    assert fw[2, 1] - fw[0, 1] < -0.04              # equal fore/hind differential of the same moment loses lift


def test_allocation_residual_pass_redistributes_around_a_clipped_servo() -> None:
    ctrl = ClassicalDragonflyController(OdonataConfig(), device="cpu")
    mdl = ctrl.model
    plant = mdl.sample(mdl.u_grid[0].reshape(1), mdl.f_opt[0].reshape(1), torch.tensor([0.0]))
    y = torch.tensor([[0.0, 0.0, 0.0, 0.03]])
    lo = torch.full((1, 6), -0.6)
    free = torch.bmm(plant.B, ctrl._allocate(plant.B, y, lo, torch.full((1, 6), 0.6)).unsqueeze(-1)).squeeze(-1)
    hi_clip = torch.full((1, 6), 0.6)
    hi_clip[0, 0] = 0.0                            # FL cannot deflect upward
    du = ctrl._allocate(plant.B, y, lo, hi_clip)
    out = torch.bmm(plant.B, du.unsqueeze(-1)).squeeze(-1)
    assert float(free[0, 3]) == pytest.approx(0.03, rel=1e-3)
    assert float(du[0, 0]) <= 1e-6
    assert abs(float(out[0, 3]) - 0.03) < 0.1 * 0.03

    # Production default (yaw_abd_only=True): pass-2 redistributes around clipped FL servo AND preserves roll/pitch under lift saturation
    du_clip_prod = ctrl._allocate(plant.B, y, lo, hi_clip, yaw_abd_only=True)
    out_clip_prod = torch.bmm(plant.B, du_clip_prod.unsqueeze(-1)).squeeze(-1)
    assert float(du_clip_prod[0, 0]) <= 1e-6
    assert abs(float(out_clip_prod[0, 3]) - 0.03) < 0.1 * 0.03

    y_sat = torch.tensor([[6.0, -0.02, 0.01, -0.05]])
    du_p = ctrl._allocate(plant.B, y_sat, -ctrl._lim6.unsqueeze(0), ctrl._lim6.unsqueeze(0), yaw_abd_only=True)
    out_p = torch.bmm(plant.B, du_p.unsqueeze(-1)).squeeze(-1)[0]
    assert float(out_p[1]) == pytest.approx(-0.02, rel=2e-2)
    assert float(out_p[3]) == pytest.approx(-0.05, rel=2e-2)
    assert float(out_p[0]) > 0.0                    # still delivers all remaining lift headroom


# ----------------------------------------------------------------------------- integrators
def test_integrators_reset_per_env_and_follow_alpha() -> None:
    torch.manual_seed(0)
    ctrl = ClassicalDragonflyController(OdonataConfig(), device="cpu")
    pos, vel, quat, om = _state(3)
    goal = _hover_goal(3, target_y=2.4)             # persistent 0.4 m altitude error
    scale = torch.tensor([1.0, 1.0, 0.0])
    for _ in range(60):
        ctrl.compute_action(pos, vel, quat, om, goal, integ_scale=scale)
    i_v = ctrl._integ_v
    assert float(i_v[0, 1]) > 0.05 and float(i_v[1, 1]) > 0.05
    assert float(i_v[2].abs().max()) == 0.0        # alpha = 1: integrator rate is zero
    assert float(ctrl._integ_pitch[2]) == 0.0

    # T-H01: Switching a non-zero integrator from alpha=0 -> alpha=1 (integ_scale=0) must decay exponentially by t_relax!
    iv0_before = float(i_v[0, 1].item())
    ctrl.compute_action(pos, vel, quat, om, goal, integ_scale=torch.zeros(3))
    iv0_after = float(ctrl._integ_v[0, 1].item())
    expected_decay = math.exp(-ctrl.control_dt / ctrl.t_relax)
    assert iv0_after == pytest.approx(iv0_before * expected_decay, rel=1e-2)

    ctrl.reset(torch.tensor([1]))
    assert float(i_v[1].abs().max()) == 0.0 and float(ctrl._integ_pitch[1]) == 0.0
    assert float(i_v[0, 1]) > 0.05                 # other environments untouched
    ctrl.reset()
    assert float(ctrl._integ_v.abs().max()) == 0.0


def test_integrator_does_not_wind_up_under_saturation_and_recovers() -> None:
    torch.manual_seed(0)
    pos, vel, quat, om = _state(1)
    # Moderate climb demand: a_pd stays below a_hi while collective saturates at 0.04 rad
    far, near = _hover_goal(1, target_y=3.2), _hover_goal(1, target_y=2.0)

    def run(anti_windup: bool) -> "ClassicalDragonflyController":
        ctrl = ClassicalDragonflyController(OdonataConfig(), device="cpu")
        ctrl.enable_anti_windup = anti_windup
        ctrl._lim6[:4] = 0.04                       # collective cannot deliver the climb demand
        for _ in range(300):
            ctrl.compute_action(pos, vel, quat, om, far)
        return ctrl

    wound = run(False)
    held = run(True)
    lim_y = float(wound.i_v_max[1])
    assert float(wound._integ_v[0, 1]) == pytest.approx(lim_y, abs=1e-2)        # plain integration pins at the clamp
    assert float(held._integ_v[0, 1]) < 0.60 * lim_y                            # back-calculation keeps it bounded
    for _ in range(250):                                                        # error cleared: integral recovers
        held.compute_action(pos, vel, quat, om, near)
    assert abs(float(held._integ_v[0, 1])) < 0.25 * lim_y


# ----------------------------------------------------------------------------- sensing and blending
def test_base_reads_the_same_onboard_sample_as_the_network() -> None:
    torch.manual_seed(3)
    env = OdonataResidualEnv(OdonataConfig(), num_envs=2, device="cpu", alpha_rl=0.0, sensor_noise=True)
    env.set_curriculum(0.2)
    env.reset(forced_task=0, eval_mode=True)
    seen = {}
    real = env.base_ctrl.compute_action

    def spy(pos, vel, quat, omega, goal, **kw):
        seen["omega"], seen["vel"] = omega.clone(), vel.clone()
        return real(pos, vel, quat, omega, goal, **kw)

    env.base_ctrl.compute_action = spy
    for _ in range(6):
        pre_omega, pre_vel = env._sens_omega.clone(), env._sens_vel.clone()
        pre_raw_omega, pre_filt_omega = env.sim.omega.clone(), env.sim.imu_omega_filt.clone()
        env.step(torch.zeros((2, env.action_dim)), auto_reset=False)
    assert "omega" in seen
    # Base controller read the exact same onboard sample that the actor observed on that step
    assert torch.equal(seen["omega"], pre_omega)
    assert torch.equal(seen["vel"], pre_vel)
    assert not torch.equal(seen["omega"], pre_raw_omega)                        # not the raw truth
    assert not torch.allclose(seen["omega"], pre_filt_omega, atol=1e-4)         # readout noise included
    # The second-to-last history frame holds the sample from the step that just executed
    assert torch.allclose(env.obs_history[:, -2, 3:6] * 10.0, pre_omega.clamp(-25.0, 25.0))
    frame_a = env._build_sensor_frame(env._compute_goal())
    frame_b = env._build_sensor_frame(env._compute_goal())
    assert torch.equal(frame_a, frame_b)                                        # no second draw
    assert torch.allclose(frame_a[:, 3:6] * 10.0, env._sens_omega.clamp(-25.0, 25.0))


def test_notch_filter_attenuates_flapping_frequency_and_bypasses_in_glide() -> None:
    ctrl = ClassicalDragonflyController(OdonataConfig(), device="cpu", num_envs=2)
    rows = torch.tensor([0, 1])
    f_act = torch.tensor([12.0, 0.0])               # env 0 flapping at 12 Hz, env 1 gliding
    dt = ctrl.control_dt
    outs_flap, outs_glide = [], []
    for k in range(250):
        t = k * dt
        sig = math.sin(2.0 * math.pi * 12.0 * t)
        raw = torch.full((2, 3), sig)
        y = ctrl._filter_rates(raw, rows, True, f_act)
        if k >= 150:
            outs_flap.append(float(y[0, 0]))
            outs_glide.append(float(y[1, 0]))
    rms_flap = float(np.sqrt(np.mean(np.square(outs_flap))))
    rms_glide = float(np.sqrt(np.mean(np.square(outs_glide))))
    assert rms_flap < 0.05                          # strong attenuation at the 12 Hz flapping frequency
    assert rms_glide > 0.65                         # bypassed in glide (raw sinusoid rms = 0.707)


def test_inline_cholesky_matches_linalg_solve_and_yaw_cap_guards_singularity() -> None:
    torch.manual_seed(0)
    # Test all 3 production Cholesky solvers: _solve_spd2, _solve_spd3 (yaw_abd_only=True), and _solve_spd4
    for n_dim, fn in [(2, _solve_spd2), (3, _solve_spd3), (4, _solve_spd4)]:
        A = torch.randn(16, n_dim, 6)
        G = torch.bmm(A, A.transpose(1, 2)) + 0.05 * torch.eye(n_dim).unsqueeze(0)
        rhs = torch.randn(16, n_dim)
        x_chol = fn(G, rhs)
        x_ref = torch.linalg.solve(G, rhs.unsqueeze(-1)).squeeze(-1)
        assert torch.allclose(x_chol, x_ref, atol=1e-5, rtol=1e-4)

    ctrl = ClassicalDragonflyController(_calibrated_cfg(), device="cpu")
    # Near U = 0.8 m/s roll-yaw collinearity singularity, large yaw demand is capped within wing budget
    plant = ctrl.model.sample(torch.tensor([0.8]), torch.tensor([12.0]), torch.tensor([0.0]))
    tau_capped = ctrl._cap_yaw_demand(plant.B, torch.tensor([0.08]))
    assert float(tau_capped.abs()[0]) < 0.04
    du = ctrl._allocate(plant.B, torch.tensor([[0.0, 0.0, float(tau_capped[0]), 0.0]]), -ctrl._lim6.unsqueeze(0), ctrl._lim6.unsqueeze(0))
    assert float(du[0, 0:4].abs().max()) <= ctrl.yaw_wing_budget_rad + 0.02

    # B-P2-04: _sync_gain_tensors() must increment _gain_version so compiled CUDA graphs never hold stale gains
    v0 = ctrl._gain_version
    ctrl.kp_pos = (4.0, 6.0, 4.0)
    ctrl._sync_gain_tensors()
    assert ctrl._gain_version == v0 + 1


def test_pure_residual_alpha_zero_and_glide_freq_mask() -> None:
    torch.manual_seed(1)
    env = OdonataResidualEnv(OdonataConfig(), num_envs=3, device="cpu", alpha_rl=1.0, sensor_noise=False)
    assert env.action_dim == 8 and env.frame_dim == 41
    env.set_curriculum(0.2)
    env.reset(forced_task=0, eval_mode=True)
    sensed = env.sensed
    u_base = env.base_ctrl.compute_action(
        sensed.pos, sensed.vel, sensed.quat, sensed.omega, env._compute_goal(), update_latch=False
    )
    act = torch.full((3, 8), 0.5)
    u_res, res8 = env.combine_base_and_residual(u_base, act)
    expected = env.clamp_command(u_base + res8 * env.res_scale.unsqueeze(0))
    assert torch.allclose(u_res, expected, atol=1e-6)

    # Exact fallback at alpha = 0
    env.alpha_rl = 0.0
    u_0, _ = env.combine_base_and_residual(u_base, act)
    assert torch.equal(u_0, env.clamp_command(u_base))

    # Unpowered glide integrity: when u_base[:, 0] == 0 Hz, frequency residual is strictly masked to 0
    # while wing/abdomen servo residuals (dims 2..7) still apply
    env.alpha_rl = 1.0
    u_glide = u_base.clone()
    u_glide[0, 0] = 0.0
    act_hi = torch.ones((3, 8))
    u_out, _ = env.combine_base_and_residual(u_glide, act_hi)
    assert float(u_out[0, 0].item()) == 0.0
    assert float(u_out[1, 0].item()) > float(u_glide[1, 0].item())
    assert not torch.allclose(u_out[0, 2:8], u_glide[0, 2:8])


# ----------------------------------------------------------------------------- checkpoint compatibility
def test_checkpoint_from_another_base_is_rejected(tmp_path: Path) -> None:
    ckpt = {
        "encoder_type": "gru", "policy_state_dict": {}, "actor_obs_dim": 820, "critic_obs_dim": 851,
        "action_dim": 8, "frame_dim": 41, "history_len": 20, "est_dim": 8,
        "base_controller": "hand_tuned_mixer", "sensing": "filtered_unified_sensing",
    }
    p = tmp_path / "other_base.pt"
    torch.save(ckpt, p)
    with pytest.raises(ValueError, match="Refusing to load"):
        load_policy_checkpoint(p, device="cpu")
    torch.save({k: v for k, v in ckpt.items() if k != "base_controller"}, p)  # legacy checkpoint without tags
    with pytest.raises(ValueError, match="Refusing to load"):
        load_policy_checkpoint(p, device="cpu")


def test_partial_state_ids_preserves_last_trim_shape() -> None:
    """Partial env.reset(env_ids=slice) must update last_trim in-place without shrinking (B, 8)."""
    B = 32
    env = OdonataResidualEnv(OdonataConfig(), num_envs=B, device="cpu", alpha_rl=0.0, sensor_noise=False)
    env.reset(forced_task=0, eval_mode=True)
    act = torch.zeros((B, 8), device="cpu")
    env.step(act, auto_reset=False)
    assert env.base_ctrl.last_trim.shape == (B, 8)
    subset = torch.arange(0, 8, device="cpu")
    env.reset(env_ids=subset, forced_task=1, eval_mode=True)
    assert env.base_ctrl.last_trim.shape == (B, 8)
    env.step(act, auto_reset=False)
    assert env.base_ctrl.last_trim.shape == (B, 8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDA Graph compilation test")
def test_partial_state_ids_preserves_cuda_graphs() -> None:
    """T-H01: Explicit CUDA-only test (never silently skipped-as-PASS on CPU) verifying CUDA Graph persistence."""
    B = 96
    env = OdonataResidualEnv(OdonataConfig(), num_envs=B, device="cuda", alpha_rl=0.0, sensor_noise=False)
    env.sim._use_compile = True
    env.base_ctrl._use_compile = True
    env.reset(forced_task=0, eval_mode=True)
    act = torch.zeros((B, 8), device="cuda")
    env.step(act, auto_reset=False)
    subset = torch.arange(0, 12, device="cuda")
    env.reset(env_ids=subset, forced_task=1, eval_mode=True)
    env.step(act, auto_reset=False)
    assert env.base_ctrl.last_trim.shape == (B, 8)
    assert env.sim._use_compile is True
    assert env.base_ctrl._use_compile is True
    assert env.sim._compile_mode_active == "cudagraphs"
    assert env.base_ctrl._compile_mode_active == "cudagraphs"

    # B-P1-04: Compiled CUDA Graph _step_compiled_fast() must track last_impact_vy & last_wing_stalled identically to eager step()
    sim_e = env.sim
    sim_e.reset(init_pos=torch.tensor([[0.0, 0.13, 0.0]] * B, device="cuda"), init_freq=0.0)
    sim_e.vel[:, 1] = -4.0
    sim_e.step(torch.zeros((B, 8), device="cuda"), free_flight=True, compute_telemetry=False, update_battery=False)
    assert float(sim_e.last_impact_vy.min().item()) < -3.0
    assert sim_e.last_wing_stalled.shape == (B, 4)
