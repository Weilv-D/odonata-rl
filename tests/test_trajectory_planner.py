"""Scientific & closed-loop regression tests for the C2 anisotropic trajectory planner."""
from __future__ import annotations

import math
import numpy as np
import pytest

from backend.api.server import DEFAULT_WAYPOINTS, LiveDigitalTwinSession
from backend.control.trajectory_planner import (
    AnisotropicLimits,
    FlightTrajectoryManager,
    LOOKAHEAD_DT_DEFAULT,
    MinimumJerkTrajectory,
    SmoothSplineTrajectory,
)


def test_minimum_jerk_anisotropic_limits_climb_vs_descent():
    lim = AnisotropicLimits(
        v_max_powered=3.2,
        v_climb_max=1.10,
        v_descent_max=0.60,
        a_horiz_max=2.5,
        a_acc_max=2.1,
        a_dec_max=1.4,
    )
    # Steep descent leg: must strictly obey conservative descent cap (<= 0.60 m/s)
    traj_dn = MinimumJerkTrajectory([0.0, 5.0, 0.0], [0.0, 0.0, 0.0], [4.0, 1.5, 0.0], limits=lim)
    ts = np.linspace(0.0, traj_dn.duration, 100)
    vels = np.array([traj_dn.evaluate(float(t))[1] for t in ts])
    accs = np.array([traj_dn.evaluate(float(t))[2] for t in ts])
    assert float(np.max(-vels[:, 1])) <= lim.v_descent_max * 1.06
    assert float(np.max(np.hypot(vels[:, 0], vels[:, 2]))) <= lim.v_max_powered * 1.06
    assert float(np.max(np.hypot(accs[:, 0], accs[:, 2]))) <= lim.a_horiz_max * 1.08

    # Steep climb leg: can climb faster than descent, strictly <= v_climb_max
    traj_up = MinimumJerkTrajectory([0.0, 1.5, 0.0], [0.0, 0.0, 0.0], [4.0, 5.0, 0.0], limits=lim)
    ts_u = np.linspace(0.0, traj_up.duration, 100)
    vels_u = np.array([traj_up.evaluate(float(t))[1] for t in ts_u])
    assert float(np.max(vels_u[:, 1])) <= lim.v_climb_max * 1.06
    assert traj_up.duration < traj_dn.duration  # climb is faster than conservative descent

    # Powered cap never exceeds 5.5 m/s even if caller passes excessive v_max_powered
    lim_hi = AnisotropicLimits(v_max_powered=9.0, v_max_glide=8.5)
    assert lim_hi.effective_v_max(glide_req=False) == pytest.approx(5.5)
    assert lim_hi.effective_v_max(glide_req=True) == pytest.approx(6.8)


def test_closed_patrol_spline_passes_waypoints_and_obeys_friction_circle():
    lim = AnisotropicLimits(
        v_max_powered=3.2,
        v_climb_max=1.15,
        v_descent_max=0.65,
        a_horiz_max=2.6,
        a_acc_max=2.2,
        a_dec_max=1.5,
    )
    traj = SmoothSplineTrajectory(DEFAULT_WAYPOINTS, closed=True, limits=lim)

    # Periodic C1/C2 closure
    p0, v0, _, _ = traj.evaluate(0.0)
    pT, vT, _, _ = traj.evaluate(traj.period - 1e-6)
    assert np.linalg.norm(p0 - pT) < 0.02
    assert np.linalg.norm(v0 - vT) < 0.05

    # Exact waypoint interpolation (within uniform arc discretization tolerance < 0.08 m)
    pts = np.array([traj.evaluate(float(t))[0] for t in np.linspace(0.0, traj.period, 400)])
    for wp in DEFAULT_WAYPOINTS:
        min_d = float(np.min(np.linalg.norm(pts - np.asarray(wp), axis=1)))
        assert min_d < 0.08

    # T-H04 FIX: Evaluate actual 3D accelerations from evaluate(t) across full period (not just internal grid arrays!)
    ts = np.linspace(0.0, traj.period, 400, endpoint=False)
    evals = [traj.evaluate(float(t)) for t in ts]
    vels = np.array([e[1] for e in evals])
    accs = np.array([e[2] for e in evals])
    assert float(np.max(np.linalg.norm(vels, axis=1))) <= lim.v_max_powered * 1.05
    assert float(np.max(np.hypot(accs[:, 0], accs[:, 2]))) <= lim.a_horiz_max * 1.15
    assert float(np.max(accs[:, 1])) <= lim.a_climb_max * 1.15
    assert float(np.max(-accs[:, 1])) <= lim.a_descent_max * 1.15


def test_open_clamped_spline_starts_and_stops_cleanly_at_hover():
    lim = AnisotropicLimits(
        v_max_powered=3.2,
        v_climb_max=1.1,
        v_descent_max=0.6,
        a_horiz_max=2.5,
        a_climb_max=1.5,
        a_descent_max=1.0,
    )
    wps = [[0.0, 2.0, 0.0], [3.0, 3.8, 3.0], [6.0, 1.8, 1.0], [5.0, 2.6, -3.0]]
    traj = SmoothSplineTrajectory(wps, closed=False, limits=lim, v_start=0.0, v_end=0.0)

    p0, v0, _, _ = traj.evaluate(0.0)
    pf, vf, af, _ = traj.evaluate(traj.duration + 0.5)
    assert np.linalg.norm(p0 - np.asarray(wps[0])) < 1e-3
    assert np.linalg.norm(v0) < 1e-3
    assert np.linalg.norm(pf - np.asarray(wps[-1])) < 1e-3
    assert np.linalg.norm(vf) < 1e-3
    assert np.linalg.norm(af) < 1e-3

    # Must pass near every intermediate waypoint AND strictly respect vertical/horizontal acceleration limits (B-P1-04 & T-H06)
    ts = np.linspace(0.0, traj.duration, 300)
    evals = [traj.evaluate(float(t)) for t in ts]
    pts = np.array([e[0] for e in evals])
    accs = np.array([e[2] for e in evals])
    for wp in wps:
        assert float(np.min(np.linalg.norm(pts - np.asarray(wp), axis=1))) < 0.08
    assert float(np.max(accs[:, 1])) <= lim.a_climb_max * 1.15
    assert float(np.max(-accs[:, 1])) <= lim.a_descent_max * 1.15
    assert float(np.max(np.hypot(accs[:, 0], accs[:, 2]))) <= lim.a_horiz_max * 1.15


def test_virtual_time_lag_guard_chain_rule_and_yaw_singularity_protection():
    mgr = FlightTrajectoryManager(lookahead_dt=LOOKAHEAD_DT_DEFAULT, lag_e0_m=0.85, tau_dot_rate_max=2.5)
    mgr.plan_patrol([0.0, 2.0, 0.0], [0.0, 0.0, 0.0], 0.35, DEFAULT_WAYPOINTS)

    # Step normally until cruising near v_h > 1.5 m/s
    pos_act = [0.0, 2.0, 0.0]
    for _ in range(80):
        s = mgr.step(0.02, pos_act)
        pos_act = list(s.pos)
    assert s.tau_dot > 0.95
    assert s.speed > 1.0

    # Simulate sudden 2.5 m gust lag: tau_dot must decay smoothly (rate-limited, no step jump)
    # and velocity + 0.35 s lookahead must remain dynamically consistent (zero contradiction!)
    lagged_pos = [pos_act[0] - 2.5, pos_act[1], pos_act[2]]
    prev_td = s.tau_dot
    for _ in range(35):
        s_lag = mgr.step(0.02, lagged_pos)
        assert abs(s_lag.tau_dot - prev_td) <= 2.5 * 0.02 + 1e-6
        prev_td = s_lag.tau_dot
        # Check quadratic lookahead feedforward stays well-bounded (never explodes under lag!)
        p_arr = np.array(s_lag.pos)
        v_arr = np.array(s_lag.vel)
        la_arr = np.array(s_lag.lookahead_pos)
        a_ff = (2.0 / (LOOKAHEAD_DT_DEFAULT ** 2)) * (la_arr - p_arr - v_arr * LOOKAHEAD_DT_DEFAULT)
        assert float(np.linalg.norm(a_ff)) < 5.0
    assert s_lag.tau_dot < 0.35  # genuinely dilated under heavy lag

    # Low-speed heading singularity protection: near zero speed yaw MUST stay frozen (no 180 deg flip)
    mgr_hov = FlightTrajectoryManager()
    mgr_hov.plan_goto([0.0, 2.0, 0.0], [0.0, 0.0, 0.0], yaw_now=0.75, target_pos=[0.05, 2.0, -0.05])
    for _ in range(40):
        sh = mgr_hov.step(0.02, [0.0, 2.0, 0.0])
        assert abs(sh.yaw - 0.75) < 1e-6


def test_stadium_envelope_exact_velocity_consistency():
    dt = 1e-3
    for t_val in np.linspace(0.1, 15.9, 80):
        p_m, _, _, _, _, _ = LiveDigitalTwinSession._stadium_envelope_point(float(t_val - dt))
        p_0, v_0, _, _, _, _ = LiveDigitalTwinSession._stadium_envelope_point(float(t_val))
        p_p, _, _, _, _, _ = LiveDigitalTwinSession._stadium_envelope_point(float(t_val + dt))
        v_num = (np.array(p_p) - np.array(p_m)) / (2.0 * dt)
        assert np.linalg.norm(v_num - np.array(v_0)) < 0.08


def test_closed_loop_ground_takeoff_to_waypoint_patrol_no_crash():
    """T-H06 FIX: Full 8.0 s (800 frames at 100 Hz) seeded closed-loop takeoff -> waypoint patrol regression."""
    import torch

    torch.manual_seed(42)
    sess = LiveDigitalTwinSession()
    sess.handle_message({"type": "set_params", "alpha_rl": 1.0, "infinite_battery": True})
    sess.handle_message({"type": "reset", "ground_start": True})
    sess.handle_message({"type": "set_patrol", "enabled": True})

    errs, rolls, hspds, pwrs = [], [], [], []
    reached_flying = False
    dist_traveled = 0.0
    prev_pos = None
    for _ in range(800):  # Exact 8.0 s at 100 Hz covers takeoff + smooth transition + patrol cruise legs
        p = sess.step_and_pack()
        assert p["flight_phase"] != "CRASHED", f"Crashed at t={p['t']}: {p['crash_reason']}"
        if p["flight_phase"] == "FLYING":
            reached_flying = True
        if prev_pos is not None:
            dist_traveled += math.dist(prev_pos, p["pos"])
        prev_pos = list(p["pos"])
        errs.append(p["telemetry"]["pos_err_m"])
        rolls.append(abs(p["euler_deg"][1]))
        hspds.append(math.hypot(p["vel"][0], p["vel"][2]))
        pwrs.append(p["telemetry"]["power_W"])

    assert reached_flying
    assert dist_traveled > 5.0  # Actually flew patrol cruise legs (not stuck in takeoff)
    assert float(np.mean(errs)) < 0.45
    assert float(np.max(rolls)) < 45.0
    assert float(np.max(hspds)) < 4.8
    assert float(np.mean(pwrs)) < 14.5


def test_high_speed_entry_rth_bounded_duration():
    """P0-01 & T-H06 regression guard: high initial speed v0 > v_max has bounded duration, overshoot & entry accel."""
    lim = AnisotropicLimits(v_max_powered=3.0, v_climb_max=1.1, v_descent_max=0.6, a_horiz_max=2.5)
    traj = MinimumJerkTrajectory([0.0, 2.0, 0.0], [4.5, 0.0, 0.0], [0.0, 2.0, 0.0], limits=lim)
    assert 1.5 < traj.duration < 25.0
    ts = np.linspace(0.0, traj.duration, 150)
    evals = [traj.evaluate(float(t)) for t in ts]
    pts = np.array([e[0] for e in evals])
    accs = np.array([e[2] for e in evals])
    assert float(np.max(np.linalg.norm(pts[:, [0, 2]], axis=1))) < 20.0
    assert float(np.max(np.hypot(accs[:, 0], accs[:, 2]))) <= lim.a_horiz_max * 1.15
    pf, vf, af = traj.evaluate(traj.duration)
    assert np.linalg.norm(pf - np.array([0.0, 2.0, 0.0])) < 1e-3
    assert np.linalg.norm(vf) < 1e-3
    assert np.linalg.norm(af) < 1e-3


def test_sharp_corner_patrol_and_two_waypoint_loop():
    """B-P1-09 regression guard: sharp hairpin obeys friction circle + 2-waypoint loop has distinct waypoint times."""
    lim = AnisotropicLimits(v_max_powered=3.2, v_climb_max=1.1, v_descent_max=0.6, a_horiz_max=2.4)
    hairpin = [[0.0, 2.0, 0.0], [4.0, 3.2, 0.0], [4.2, 2.0, 0.4], [0.0, 2.0, 0.4]]
    traj_hp = SmoothSplineTrajectory(hairpin, closed=True, limits=lim)
    # T-H04 FIX: Verify evaluated 3D horizontal & vertical accelerations across the full hairpin period
    hp_accs = np.array([traj_hp.evaluate(float(t))[2] for t in np.linspace(0.0, traj_hp.period, 400, endpoint=False)])
    assert float(np.max(np.hypot(hp_accs[:, 0], hp_accs[:, 2]))) <= lim.a_horiz_max * 1.15
    assert float(np.max(hp_accs[:, 1])) <= lim.a_climb_max * 1.15
    assert float(np.max(-hp_accs[:, 1])) <= lim.a_descent_max * 1.15

    # 2-waypoint closed loop must map wp 0 and wp 1 to distinct times in [0, period)
    two_wp = [[0.0, 2.0, 0.0], [4.0, 2.2, 0.0]]
    traj_2 = SmoothSplineTrajectory(two_wp, closed=True, limits=lim)
    t0 = traj_2.time_for_waypoint(0)
    t1 = traj_2.time_for_waypoint(1)
    assert 0.0 <= t0 < traj_2.period
    assert 0.0 < t1 < traj_2.period
    assert abs(t1 - t0) > 0.25 * traj_2.period
    p1, _, _, _ = traj_2.evaluate(t1)
    assert float(np.linalg.norm(p1 - np.array(two_wp[1]))) < 0.12
