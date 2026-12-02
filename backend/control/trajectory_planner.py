"""Scientifically Grounded C2-Continuous 3D Trajectory & Path Planner for ODONATA-M200.

Implements an anisotropic, friction-circle-constrained, C2-continuous flight trajectory
generator aligned strictly with ODONATA-M200's physical aerodynamics, servo bandwidth
(6.35 Hz), classical controller lookahead contract (lookahead_dt = 0.35 s), and trained
RL policy envelope (powered cruise <= 5.5 m/s, explicit glide <= 6.8 m/s):

  1. AnisotropicLimits:
     Separates powered vs. glide horizontal speed, upward climb vs. stall-safe descent
     rates, and forward tangential acceleration vs. conservative pitch-up braking
     deceleration, coupled through a horizontal friction-circle acceleration budget:
         a_tan_max(s) = sqrt(max(0, a_horiz_max^2 - (v^2 * kappa_xz)^2)).

  2. MinimumJerkTrajectory:
     Closed-form 5th-order (quintic) minimum-jerk point-to-point trajectory matching
     arbitrary (p0, v0, a0) -> (pf, vf, af) with iterative anisotropic feasibility
     scaling (v_h, v_climb, v_descent, a_acc, a_dec, a_climb, a_descent).

  3. SmoothSplineTrajectory (Closed Periodic & Open Clamped Modes):
     - Closed (closed=True): Centripetal chord-length C2 periodic cubic spline through
       N >= 3 waypoints (or smooth bounded-curvature racetrack oval for N == 2).
     - Open (closed=False): Centripetal chord-length C2 clamped/natural cubic spline
       from start hover -> via waypoints -> terminal hover (v_end = 0).
     Both solve forward-backward coupled friction-circle TOPP (asymmetric a_acc vs a_dec),
     followed by symmetric zero-phase 5-tap smoothing with conservative lower-bound
     clamping to round off acceleration switching corners without violating envelope bounds.

  4. Smooth Virtual-Time Lag Guard (Exact Chain Rule):
     Uses a C-infinity rational time-dilation gain:
         tau_dot_raw(e_p) = max(tau_dot_min, 1 / (1 + (e_p / e_0)^2))
     with bounded slew rate |d(tau_dot)/dt| <= tau_dot_rate_max, strictly scaling:
         v_ref   = tau_dot * dp/dtau
         a_ref   = tau_dot^2 * d2p/dtau2 + tau_ddot * dp/dtau
         p_look  = p(tau + 0.35 * tau_dot)
     guaranteeing zero position-velocity-lookahead contradiction under gusts/faults.

  5. Low-Speed Heading Singularity Protection:
     Aligns yaw to horizontal velocity tangent atan2(v_x, v_z) only above yaw_speed_thresh
     with smooth rate scaling and freezes yaw cleanly near hover/zero speed.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

LOOKAHEAD_DT_DEFAULT = 0.35


@dataclass(frozen=True)
class AnisotropicLimits:
    """Anisotropic flapping-wing dynamic limits aligned with ODONATA-M200's trained envelope."""

    v_max_powered: float = 3.2      # arena cruise cap (hard envelope <= 5.5 m/s)
    v_max_glide: float = 6.8        # only permitted when explicit glide_req=True
    v_climb_max: float = 1.15       # upward climb cap (16.5 Hz thrust headroom)
    v_descent_max: float = 0.65     # conservative descent cap (prevents steep-dive stall)
    a_horiz_max: float = 2.6        # horizontal friction-circle total accel radius [m/s^2]
    a_acc_max: float = 2.2          # forward tangential acceleration [m/s^2]
    a_dec_max: float = 1.5          # conservative braking deceleration (pitch-up margin) [m/s^2]
    a_climb_max: float = 1.5        # upward vertical acceleration [m/s^2]
    a_descent_max: float = 1.0      # downward vertical acceleration [m/s^2]
    yaw_rate_max: float = 1.8       # heading slew cap (matched to abdomen-yaw authority) [rad/s]
    yaw_speed_thresh: float = 0.45  # freeze heading below this horizontal speed [m/s]

    def effective_v_max(self, glide_req: bool = False) -> float:
        if glide_req:
            return min(6.8, max(0.5, float(self.v_max_glide)))
        return min(5.5, max(0.5, float(self.v_max_powered)))


@dataclass(frozen=True)
class TrajectorySample:
    """Exact dynamically consistent trajectory sample at virtual time tau."""

    pos: Tuple[float, float, float]
    vel: Tuple[float, float, float]
    acc: Tuple[float, float, float]
    lookahead_pos: Tuple[float, float, float]
    yaw: float
    speed: float
    tau_dot: float
    waypoint_idx: int
    finished: bool


def _solve_quintic_1d(
    p0: float, v0: float, a0: float,
    pf: float, vf: float, af: float,
    T: float,
) -> Tuple[float, float, float, float, float, float]:
    """Closed-form 5th-order minimum-jerk polynomial coefficients c0..c5 on t in [0, T]."""
    T = max(float(T), 1e-3)
    T2 = T * T
    T3 = T2 * T
    T4 = T3 * T
    T5 = T4 * T

    c0 = p0
    c1 = v0
    c2 = 0.5 * a0

    dp = pf - (p0 + v0 * T + 0.5 * a0 * T2)
    dv = vf - (v0 + a0 * T)
    da = af - a0

    c3 = (20.0 * dp - 8.0 * dv * T + da * T2) / (2.0 * T3)
    c4 = (-30.0 * dp + 14.0 * dv * T - 2.0 * da * T2) / (2.0 * T4)
    c5 = (12.0 * dp - 6.0 * dv * T + da * T2) / (2.0 * T5)
    return (c0, c1, c2, c3, c4, c5)


def _eval_quintic_1d(c: Tuple[float, float, float, float, float, float], t: float) -> Tuple[float, float, float]:
    c0, c1, c2, c3, c4, c5 = c
    t2 = t * t
    t3 = t2 * t
    t4 = t3 * t
    t5 = t4 * t
    p = c0 + c1 * t + c2 * t2 + c3 * t3 + c4 * t4 + c5 * t5
    v = c1 + 2.0 * c2 * t + 3.0 * c3 * t2 + 4.0 * c4 * t3 + 5.0 * c5 * t4
    a = 2.0 * c2 + 6.0 * c3 * t + 12.0 * c4 * t2 + 20.0 * c5 * t3
    return p, v, a


def _wrap_angle(ang: float) -> float:
    return math.atan2(math.sin(ang), math.cos(ang))


def _slew_yaw(prev_yaw: float, target_yaw: float, max_rate: float, dt: float) -> float:
    err = _wrap_angle(target_yaw - prev_yaw)
    step = max(-max_rate * dt, min(max_rate * dt, err))
    return _wrap_angle(prev_yaw + step)


class MinimumJerkTrajectory:
    """3D C2 minimum-jerk trajectory with anisotropic velocity & acceleration feasibility scaling."""

    def __init__(
        self,
        p0: Sequence[float],
        v0: Sequence[float],
        pf: Sequence[float],
        vf: Sequence[float] = (0.0, 0.0, 0.0),
        a0: Sequence[float] = (0.0, 0.0, 0.0),
        af: Sequence[float] = (0.0, 0.0, 0.0),
        limits: Optional[AnisotropicLimits] = None,
        glide_req: bool = False,
        min_duration: float = 0.6,
    ) -> None:
        lim = limits if limits is not None else AnisotropicLimits()
        self.limits = lim
        self.p0 = np.asarray(p0, dtype=np.float64)
        self.v0 = np.asarray(v0, dtype=np.float64)
        self.a0 = np.asarray(a0, dtype=np.float64)
        self.pf = np.asarray(pf, dtype=np.float64)
        self.vf = np.asarray(vf, dtype=np.float64)
        self.af = np.asarray(af, dtype=np.float64)

        v_max_h = lim.effective_v_max(glide_req=glide_req)
        a_dec_h = max(0.3, float(lim.a_dec_max))
        a_acc_h = max(0.3, float(lim.a_acc_max))
        a_horiz = max(0.3, float(lim.a_horiz_max))
        v_up_lim = max(0.2, float(lim.v_climb_max))
        v_dn_lim = max(0.2, float(lim.v_descent_max))
        a_up_lim = max(0.2, float(lim.a_climb_max))
        a_dn_lim = max(0.2, float(lim.a_descent_max))

        dp = self.pf - self.p0
        d_h = float(math.hypot(dp[0], dp[2]))
        dy = float(dp[1])
        v_y_eff = v_up_lim if dy >= 0.0 else v_dn_lim
        a_y_eff = a_up_lim if dy >= 0.0 else a_dn_lim

        v0_h = float(math.hypot(self.v0[0], self.v0[2]))
        vf_h = float(math.hypot(self.vf[0], self.vf[2]))
        dv_h = float(math.hypot(self.vf[0] - self.v0[0], self.vf[2] - self.v0[2]))
        a0_h = float(math.hypot(self.a0[0], self.a0[2]))
        af_h = float(math.hypot(self.af[0], self.af[2]))

        # Analytical lower bound from rest-to-rest minimum-jerk peak factors (1.875, 5.7735)
        t_vh = 1.875 * d_h / v_max_h
        t_ah = math.sqrt(5.7735 * d_h / min(a_dec_h, a_horiz))
        t_vy = 1.875 * abs(dy) / v_y_eff
        t_ay = math.sqrt(5.7735 * abs(dy) / a_y_eff)
        t_brake = max(v0_h, vf_h, dv_h) / max(0.75 * a_dec_h, 0.3)
        t_init = max(float(min_duration), t_vh, t_ah, t_vy, t_ay, t_brake)
        T = t_init
        T_max_safe = max(14.0, 6.0 * t_init)

        u_grid = np.linspace(0.0, 1.0, 37)
        # Boundary-consistent dynamic ceilings: at u=0/1, v(0)=v0 and a(0)=a0 are fixed boundary
        # conditions that cannot be reduced by stretching T. Enveloping boundary excess prevents
        # T from diverging exponentially when entering waypoint/RTH from high cruise speed.
        v_lim_h_u = np.maximum(v_max_h, v0_h * (1.0 - u_grid) + vf_h * u_grid)
        v_up_lim_u = np.maximum(v_up_lim, max(0.0, float(self.v0[1])) * (1.0 - u_grid) + max(0.0, float(self.vf[1])) * u_grid)
        v_dn_lim_u = np.maximum(v_dn_lim, max(0.0, -float(self.v0[1])) * (1.0 - u_grid) + max(0.0, -float(self.vf[1])) * u_grid)
        a_horiz_u = np.maximum(a_horiz, a0_h * (1.0 - u_grid) + af_h * u_grid)
        a_acc_u = np.maximum(a_acc_h, a0_h * (1.0 - u_grid) + af_h * u_grid)
        a_dec_u = np.maximum(a_dec_h, a0_h * (1.0 - u_grid) + af_h * u_grid)
        a_up_u = np.maximum(a_up_lim, max(0.0, float(self.a0[1])) * (1.0 - u_grid) + max(0.0, float(self.af[1])) * u_grid)
        a_dn_u = np.maximum(a_dn_lim, max(0.0, -float(self.a0[1])) * (1.0 - u_grid) + max(0.0, -float(self.af[1])) * u_grid)

        coeffs = [
            _solve_quintic_1d(self.p0[i], self.v0[i], self.a0[i], self.pf[i], self.vf[i], self.af[i], T)
            for i in range(3)
        ]
        for _ in range(12):
            ts = u_grid * T
            t2 = ts * ts
            t3 = t2 * ts
            t4 = t3 * ts
            # Vectorized quintic velocity & acceleration evaluation across all 37 grid points
            c0x, c1x, c2x, c3x, c4x, c5x = coeffs[0]
            c0y, c1y, c2y, c3y, c4y, c5y = coeffs[1]
            c0z, c1z, c2z, c3z, c4z, c5z = coeffs[2]
            vx = c1x + 2.0 * c2x * ts + 3.0 * c3x * t2 + 4.0 * c4x * t3 + 5.0 * c5x * t4
            vy = c1y + 2.0 * c2y * ts + 3.0 * c3y * t2 + 4.0 * c4y * t3 + 5.0 * c5y * t4
            vz = c1z + 2.0 * c2z * ts + 3.0 * c3z * t2 + 4.0 * c4z * t3 + 5.0 * c5z * t4
            ax = 2.0 * c2x + 6.0 * c3x * ts + 12.0 * c4x * t2 + 20.0 * c5x * t3
            ay = 2.0 * c2y + 6.0 * c3y * ts + 12.0 * c4y * t2 + 20.0 * c5y * t3
            az = 2.0 * c2z + 6.0 * c3z * ts + 12.0 * c4z * t2 + 20.0 * c5z * t3

            vh = np.hypot(vx, vz)
            ah = np.hypot(ax, az)
            a_tan = np.where(vh > 0.15, (vx * ax + vz * az) / np.maximum(vh, 0.15), 0.0)

            r_vh = float(np.max(vh / v_lim_h_u))
            r_vu = float(np.max(np.maximum(vy, 0.0) / v_up_lim_u))
            r_vd = float(np.max(np.maximum(-vy, 0.0) / v_dn_lim_u))
            r_ah = math.sqrt(float(np.max(ah / a_horiz_u)))
            r_ac = math.sqrt(float(np.max(np.maximum(a_tan, 0.0) / a_acc_u)))
            r_dc = math.sqrt(float(np.max(np.maximum(-a_tan, 0.0) / a_dec_u)))
            r_au = math.sqrt(float(np.max(np.maximum(ay, 0.0) / a_up_u)))
            r_ad = math.sqrt(float(np.max(np.maximum(-ay, 0.0) / a_dn_u)))

            ratio = max(r_vh, r_vu, r_vd, r_ah, r_ac, r_dc, r_au, r_ad)
            if ratio <= 1.03 or T >= T_max_safe:
                break
            T = min(T_max_safe, T * min(1.8, max(1.08, ratio)))
            coeffs = [
                _solve_quintic_1d(self.p0[i], self.v0[i], self.a0[i], self.pf[i], self.vf[i], self.af[i], T)
                for i in range(3)
            ]

        self.duration = float(T)
        self.coeffs = coeffs

    def evaluate(self, t: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if t <= 0.0:
            return self.p0.copy(), self.v0.copy(), self.a0.copy()
        if t >= self.duration:
            return self.pf.copy(), self.vf.copy(), self.af.copy()
        p = np.empty(3, dtype=np.float64)
        v = np.empty(3, dtype=np.float64)
        a = np.empty(3, dtype=np.float64)
        for i in range(3):
            p[i], v[i], a[i] = _eval_quintic_1d(self.coeffs[i], float(t))
        return p, v, a

    def sample_path_points(self, n_pts: int = 48) -> List[List[float]]:
        ts = np.linspace(0.0, self.duration, max(2, n_pts))
        pts: List[List[float]] = []
        for tt in ts:
            p, _, _ = self.evaluate(float(tt))
            pts.append([round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)])
        return pts


def _solve_periodic_cubic_spline(waypoints: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact C2 periodic cubic spline with centripetal chord-length knot spacing."""
    n = waypoints.shape[0]
    if n < 3:
        raise ValueError("Periodic cubic spline requires at least 3 waypoints")

    diffs = np.roll(waypoints, -1, axis=0) - waypoints
    seg_lens = np.linalg.norm(diffs, axis=1)
    h = np.maximum(np.sqrt(np.maximum(seg_lens, 1e-4)), 0.15)

    A = np.zeros((n, n), dtype=np.float64)
    rhs = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        im = (i - 1) % n
        ip = (i + 1) % n
        A[i, im] = h[im]
        A[i, i] = 2.0 * (h[im] + h[i])
        A[i, ip] = h[i]
        rhs[i] = 6.0 * ((waypoints[ip] - waypoints[i]) / h[i] - (waypoints[i] - waypoints[im]) / h[im])

    M = np.linalg.solve(A, rhs)
    a_coef = waypoints.copy()
    c_coef = 0.5 * M
    M_next = np.roll(M, -1, axis=0)
    d_coef = (M_next - M) / (6.0 * h[:, None])
    b_coef = diffs / h[:, None] - h[:, None] * (2.0 * M + M_next) / 6.0
    return h, a_coef, b_coef, c_coef, d_coef


def _solve_open_cubic_spline(
    waypoints: np.ndarray,
    start_tangent: Optional[np.ndarray] = None,
    end_tangent: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact C2 open cubic spline (clamped when tangents supplied, natural otherwise) with centripetal knots."""
    n = waypoints.shape[0]
    if n < 2:
        raise ValueError("Open cubic spline requires at least 2 waypoints")

    diffs = waypoints[1:] - waypoints[:-1]
    seg_lens = np.linalg.norm(diffs, axis=1)
    h = np.maximum(np.sqrt(np.maximum(seg_lens, 1e-4)), 0.15)
    m = n - 1  # number of segments

    if m == 1:
        # Single segment: straight line (or clamped cubic if tangents provided)
        M = np.zeros((2, 3), dtype=np.float64)
        if start_tangent is not None or end_tangent is not None:
            t0 = start_tangent if start_tangent is not None else diffs[0] / h[0]
            t1 = end_tangent if end_tangent is not None else diffs[0] / h[0]
            A = np.array([[2.0 * h[0], h[0]], [h[0], 2.0 * h[0]]], dtype=np.float64)
            rhs = np.stack([
                6.0 * ((waypoints[1] - waypoints[0]) / h[0] - t0),
                6.0 * (t1 - (waypoints[1] - waypoints[0]) / h[0]),
            ], axis=0)
            M = np.linalg.solve(A, rhs)
    else:
        A = np.zeros((n, n), dtype=np.float64)
        rhs = np.zeros((n, 3), dtype=np.float64)
        # Start boundary: clamped if start_tangent given, else natural M[0] = 0
        if start_tangent is not None:
            A[0, 0] = 2.0 * h[0]
            A[0, 1] = h[0]
            rhs[0] = 6.0 * ((waypoints[1] - waypoints[0]) / h[0] - start_tangent)
        else:
            A[0, 0] = 1.0
        # Interior C2 continuity equations
        for i in range(1, n - 1):
            A[i, i - 1] = h[i - 1]
            A[i, i] = 2.0 * (h[i - 1] + h[i])
            A[i, i + 1] = h[i]
            rhs[i] = 6.0 * ((waypoints[i + 1] - waypoints[i]) / h[i] - (waypoints[i] - waypoints[i - 1]) / h[i - 1])
        # End boundary: clamped if end_tangent given, else natural M[-1] = 0
        if end_tangent is not None:
            A[n - 1, n - 2] = h[m - 1]
            A[n - 1, n - 1] = 2.0 * h[m - 1]
            rhs[n - 1] = 6.0 * (end_tangent - (waypoints[n - 1] - waypoints[n - 2]) / h[m - 1])
        else:
            A[n - 1, n - 1] = 1.0
        M = np.linalg.solve(A, rhs)

    a_coef = waypoints[:-1].copy()
    c_coef = 0.5 * M[:-1]
    d_coef = (M[1:] - M[:-1]) / (6.0 * h[:, None])
    b_coef = diffs / h[:, None] - h[:, None] * (2.0 * M[:-1] + M[1:]) / 6.0
    return h, a_coef, b_coef, c_coef, d_coef


class SmoothSplineTrajectory:
    """C2 cubic spline (closed periodic or open clamped) with friction-circle anisotropic TOPP."""

    def __init__(
        self,
        waypoints: Sequence[Sequence[float]],
        closed: bool = True,
        limits: Optional[AnisotropicLimits] = None,
        glide_req: bool = False,
        v_start: float = 0.0,
        v_end: float = 0.0,
        start_tangent: Optional[Sequence[float]] = None,
        n_arc_samples: int = 256,
    ) -> None:
        lim = limits if limits is not None else AnisotropicLimits()
        self.limits = lim
        self.closed = bool(closed)
        self.v_max = lim.effective_v_max(glide_req=glide_req)

        raw_wps = [np.asarray(w, dtype=np.float64) for w in waypoints]
        dedup: List[np.ndarray] = []
        for w in raw_wps:
            if not dedup or float(np.linalg.norm(w - dedup[-1])) > 0.10:
                dedup.append(w)
        if self.closed and len(dedup) >= 2 and float(np.linalg.norm(dedup[0] - dedup[-1])) < 0.10:
            dedup.pop()
        if len(dedup) < 2:
            raise ValueError("SmoothSplineTrajectory requires at least 2 distinct waypoints")

        self.waypoints = np.stack(dedup, axis=0)
        self.n_wps = self.waypoints.shape[0]

        if self.closed:
            if self.n_wps == 2:
                w0, w1 = self.waypoints[0], self.waypoints[1]
                d = w1 - w0
                dh = float(math.hypot(d[0], d[2]))
                nx, nz = (-d[2] / dh, d[0] / dh) if dh > 1e-3 else (1.0, 0.0)
                lat = max(0.9, min(2.0, 0.30 * dh))
                mid = 0.5 * (w0 + w1)
                m_a = mid + np.array([nx * lat, 0.0, nz * lat], dtype=np.float64)
                m_b = mid - np.array([nx * lat, 0.0, nz * lat], dtype=np.float64)
                spline_wps = np.stack([w0, m_a, w1, m_b], axis=0)
                self._wp_map = [0, 1, 1, 0]
                self._wp_knot_indices = [0, 2]
            else:
                spline_wps = self.waypoints
                self._wp_map = list(range(self.n_wps))
                self._wp_knot_indices = list(range(self.n_wps))
            self._h, self._a, self._b, self._c, self._d = _solve_periodic_cubic_spline(spline_wps)
        else:
            spline_wps = self.waypoints
            self._wp_map = list(range(self.n_wps))
            self._wp_knot_indices = list(range(self.n_wps))
            st_vec: Optional[np.ndarray] = None
            if start_tangent is not None:
                tv = np.asarray(start_tangent, dtype=np.float64)
                tn = float(np.linalg.norm(tv))
                if tn > 0.15:
                    # Scale tangent to centripetal parameter speed ||w1-w0||^0.5
                    seg0 = float(np.linalg.norm(spline_wps[1] - spline_wps[0]))
                    st_vec = (tv / tn) * math.sqrt(max(seg0, 0.15))
            self._h, self._a, self._b, self._c, self._d = _solve_open_cubic_spline(
                spline_wps, start_tangent=st_vec, end_tangent=None
            )

        self._u_knots = np.concatenate([[0.0], np.cumsum(self._h)])
        self._u_total = float(self._u_knots[-1])

        # Dense arc-length parameterization
        n_dense = max(512, n_arc_samples * 4)
        u_dense = np.linspace(0.0, self._u_total, n_dense, endpoint=(not self.closed))
        p_dense, dp_dense, _ = self._eval_spline_batch(u_dense)
        if self.closed:
            seg_ds = np.linalg.norm(np.roll(p_dense, -1, axis=0) - p_dense, axis=1)
            s_dense = np.concatenate([[0.0], np.cumsum(seg_ds)])
            u_for_interp = np.append(u_dense, self._u_total)
        else:
            seg_ds = np.linalg.norm(p_dense[1:] - p_dense[:-1], axis=1)
            s_dense = np.concatenate([[0.0], np.cumsum(seg_ds)])
            u_for_interp = u_dense
        self.total_length = float(max(s_dense[-1], 1e-3))

        wp_u = self._u_knots[:-1] if self.closed else self._u_knots
        self._wp_s = np.interp(wp_u, u_for_interp, s_dense)

        # Uniform arc-length grid: M nodes (closed: [0, L), open: [0, L] inclusive -> M+1 nodes)
        M = int(n_arc_samples)
        self._M = M
        self._ds = self.total_length / M
        self._s_grid = np.linspace(0.0, self.total_length, M if self.closed else M + 1, endpoint=(not self.closed))
        u_grid = np.interp(self._s_grid, s_dense, u_for_interp)
        if self.closed:
            u_grid = np.mod(u_grid, self._u_total)
        self._p_grid, dp_g, ddp_g = self._eval_spline_batch(u_grid)

        # Unit 3D tangent, anisotropic vertical slope, and decoupled horizontal vs vertical curvature
        dp_norm = np.maximum(np.linalg.norm(dp_g, axis=1, keepdims=True), 1e-6)
        self._tan_grid = dp_g / dp_norm

        cross_3d = np.cross(dp_g, ddp_g)
        kappa_3d = np.linalg.norm(cross_3d, axis=1) / np.maximum(dp_norm[:, 0] ** 3, 1e-6)
        dp_h_norm = np.maximum(np.hypot(dp_g[:, 0], dp_g[:, 2]), 1e-6)
        cross_h = np.abs(dp_g[:, 0] * ddp_g[:, 2] - dp_g[:, 2] * ddp_g[:, 0])
        kappa_xz = cross_h / np.maximum(dp_h_norm ** 3, 1e-6)
        # Exact arc-length tangent derivative dt_hat/ds for decoupled horizontal/vertical centripetal acceleration
        if self.closed:
            dt_hat_ds_init = (np.roll(self._tan_grid, -1, axis=0) - np.roll(self._tan_grid, 1, axis=0)) / (2.0 * self._ds)
        else:
            dt_hat_ds_init = np.zeros_like(self._tan_grid)
            dt_hat_ds_init[1:-1] = (self._tan_grid[2:] - self._tan_grid[:-2]) / (2.0 * self._ds)
            dt_hat_ds_init[0] = (self._tan_grid[1] - self._tan_grid[0]) / self._ds
            dt_hat_ds_init[-1] = (self._tan_grid[-1] - self._tan_grid[-2]) / self._ds
        kappa_h = np.maximum(kappa_xz, np.hypot(dt_hat_ds_init[:, 0], dt_hat_ds_init[:, 2]))
        kappa_y_signed = dt_hat_ds_init[:, 1]
        kappa = np.maximum(kappa_3d, kappa_h)
        self._kappa_xz = kappa_xz
        self._kappa_grid = kappa

        # Anisotropic vertical speed cap (separate climb vs descent!)
        t_y = self._tan_grid[:, 1]
        v_vert = np.where(
            t_y > 1e-4,
            lim.v_climb_max / np.maximum(t_y, 1e-4),
            np.where(t_y < -1e-4, lim.v_descent_max / np.maximum(-t_y, 1e-4), self.v_max),
        )
        a_climb_lim = max(0.3, float(lim.a_climb_max))
        a_desc_lim = max(0.3, float(lim.a_descent_max))
        # Decoupled horizontal friction-circle curvature cap + anisotropic vertical centripetal cap
        v_curv_h = np.sqrt(lim.a_horiz_max / np.maximum(kappa_h, 1e-4))
        v_curv_y = np.where(
            kappa_y_signed > 1e-4,
            np.sqrt(a_climb_lim / np.maximum(kappa_y_signed, 1e-4)),
            np.where(kappa_y_signed < -1e-4, np.sqrt(a_desc_lim / np.maximum(-kappa_y_signed, 1e-4)), self.v_max),
        )
        v_curv = np.minimum(v_curv_h, v_curv_y)
        v_cap = np.minimum(self.v_max, np.minimum(v_curv, v_vert))
        if self.closed:
            # Keep only a safe numerical floor (0.20 m/s) so sharp corners strictly obey the lateral friction circle
            v_cap = np.maximum(v_cap, 0.20)
        else:
            v_cap = np.maximum(v_cap, 0.0)

        v_prof = v_cap.copy()
        n_nodes = len(v_prof)
        a_horiz_sq = lim.a_horiz_max * lim.a_horiz_max

        if self.closed:
            # 2 periodic forward passes (coupled horizontal friction-circle + vertical centripetal/tangential budget)
            for _ in range(2):
                for k in range(n_nodes):
                    kn = (k + 1) % n_nodes
                    v2 = v_prof[k] * v_prof[k]
                    a_lat = v2 * float(kappa_h[k])
                    a_tan_avail = math.sqrt(max(0.0, a_horiz_sq - a_lat * a_lat))
                    a_y_cent = v2 * float(kappa_y_signed[k])
                    ty_k = float(t_y[k])
                    if ty_k > 1e-3:
                        a_vert_cap = max(0.0, a_climb_lim - a_y_cent) / ty_k
                    elif ty_k < -1e-3:
                        a_vert_cap = max(0.0, a_desc_lim + a_y_cent) / (-ty_k)
                    else:
                        a_vert_cap = lim.a_acc_max
                    a_acc_eff = min(lim.a_acc_max, a_tan_avail, a_vert_cap)
                    v_next_max = math.sqrt(v2 + 2.0 * a_acc_eff * self._ds)
                    if v_next_max < v_prof[kn]:
                        v_prof[kn] = v_next_max
            # 2 periodic backward passes (coupled horizontal friction-circle + vertical braking budget)
            for _ in range(2):
                for k in range(n_nodes - 1, -1, -1):
                    kp = (k - 1) % n_nodes
                    v2 = v_prof[k] * v_prof[k]
                    a_lat = v2 * float(kappa_h[k])
                    a_tan_avail = math.sqrt(max(0.0, a_horiz_sq - a_lat * a_lat))
                    a_y_cent = v2 * float(kappa_y_signed[k])
                    ty_k = float(t_y[k])
                    if ty_k > 1e-3:
                        a_vert_cap = max(0.0, a_desc_lim + a_y_cent) / ty_k
                    elif ty_k < -1e-3:
                        a_vert_cap = max(0.0, a_climb_lim - a_y_cent) / (-ty_k)
                    else:
                        a_vert_cap = lim.a_dec_max
                    a_dec_eff = min(lim.a_dec_max, a_tan_avail, a_vert_cap)
                    v_prev_max = math.sqrt(v2 + 2.0 * a_dec_eff * self._ds)
                    if v_prev_max < v_prof[kp]:
                        v_prof[kp] = v_prev_max

            # Zero-phase 5-tap Gaussian smoothing + conservative lower-bound clamp (eliminates jerk spikes)
            v_sm = (
                0.10 * np.roll(v_prof, 2)
                + 0.20 * np.roll(v_prof, 1)
                + 0.40 * v_prof
                + 0.20 * np.roll(v_prof, -1)
                + 0.10 * np.roll(v_prof, -2)
            )
            self._v_grid = np.maximum(0.20, np.minimum(v_prof, v_sm))

            v_next = np.roll(self._v_grid, -1)
            dt_seg = 2.0 * self._ds / np.maximum(self._v_grid + v_next, 0.20)
            self._t_grid = np.concatenate([[0.0], np.cumsum(dt_seg)])
            self.duration = float(self._t_grid[-1])
            self.period = self.duration

            dt_prev = np.roll(dt_seg, 1)
            a_tan = (v_next - np.roll(self._v_grid, 1)) / np.maximum(dt_seg + dt_prev, 1e-4)
            dt_hat_ds = (np.roll(self._tan_grid, -1, axis=0) - np.roll(self._tan_grid, 1, axis=0)) / (2.0 * self._ds)
            self._acc_grid = a_tan[:, None] * self._tan_grid + (self._v_grid[:, None] ** 2) * dt_hat_ds
        else:
            # Open clamped spline: enforce boundary speeds v_prof[0] <= v_start, v_prof[-1] <= v_end
            v_prof[0] = min(v_prof[0], max(0.0, float(v_start)))
            v_prof[-1] = min(v_prof[-1], max(0.0, float(v_end)))

            # Forward pass (coupled horizontal friction-circle + vertical centripetal/tangential budget)
            for k in range(n_nodes - 1):
                v2 = v_prof[k] * v_prof[k]
                a_lat = v2 * float(kappa_h[k])
                a_tan_avail = math.sqrt(max(0.0, a_horiz_sq - a_lat * a_lat))
                a_y_cent = v2 * float(kappa_y_signed[k])
                ty_k = float(t_y[k])
                if ty_k > 1e-3:
                    a_vert_cap = max(0.0, a_climb_lim - a_y_cent) / ty_k
                elif ty_k < -1e-3:
                    a_vert_cap = max(0.0, a_desc_lim + a_y_cent) / (-ty_k)
                else:
                    a_vert_cap = lim.a_acc_max
                a_acc_eff = min(lim.a_acc_max, a_tan_avail, a_vert_cap)
                v_next_max = math.sqrt(v2 + 2.0 * a_acc_eff * self._ds)
                if v_next_max < v_prof[k + 1]:
                    v_prof[k + 1] = v_next_max
            # Backward pass (coupled horizontal friction-circle + vertical braking budget)
            for k in range(n_nodes - 1, 0, -1):
                v2 = v_prof[k] * v_prof[k]
                a_lat = v2 * float(kappa_h[k])
                a_tan_avail = math.sqrt(max(0.0, a_horiz_sq - a_lat * a_lat))
                a_y_cent = v2 * float(kappa_y_signed[k])
                ty_k = float(t_y[k])
                if ty_k > 1e-3:
                    a_vert_cap = max(0.0, a_desc_lim + a_y_cent) / ty_k
                elif ty_k < -1e-3:
                    a_vert_cap = max(0.0, a_climb_lim - a_y_cent) / (-ty_k)
                else:
                    a_vert_cap = lim.a_dec_max
                a_dec_eff = min(lim.a_dec_max, a_tan_avail, a_vert_cap)
                v_prev_max = math.sqrt(v2 + 2.0 * a_dec_eff * self._ds)
                if v_prev_max < v_prof[k - 1]:
                    v_prof[k - 1] = v_prev_max

            # Zero-phase 5-tap smoothing on interior with endpoints pinned strictly
            v_pad = np.pad(v_prof, 2, mode="edge")
            v_sm = (
                0.10 * v_pad[:-4]
                + 0.20 * v_pad[1:-3]
                + 0.40 * v_pad[2:-2]
                + 0.20 * v_pad[3:-1]
                + 0.10 * v_pad[4:]
            )
            v_grid = np.minimum(v_prof, v_sm)
            v_grid[0] = v_prof[0]
            v_grid[-1] = v_prof[-1]
            self._v_grid = np.maximum(0.0, v_grid)

            # Segment traversal times (floor average speed slightly at exact zero endpoints to stay finite)
            v_avg = 0.5 * (self._v_grid[:-1] + self._v_grid[1:])
            dt_seg = self._ds / np.maximum(v_avg, 0.12)
            self._t_grid = np.concatenate([[0.0], np.cumsum(dt_seg)])
            self.duration = float(self._t_grid[-1])
            self.period = self.duration

            # Finite-difference physical acceleration on open grid
            a_tan = np.zeros(n_nodes, dtype=np.float64)
            a_tan[1:-1] = (self._v_grid[2:] - self._v_grid[:-2]) / np.maximum(dt_seg[1:] + dt_seg[:-1], 1e-4)
            a_tan[0] = (self._v_grid[1] - self._v_grid[0]) / max(dt_seg[0], 1e-4)
            a_tan[-1] = (self._v_grid[-1] - self._v_grid[-2]) / max(dt_seg[-1], 1e-4)
            dt_hat_ds = np.zeros_like(self._tan_grid)
            dt_hat_ds[1:-1] = (self._tan_grid[2:] - self._tan_grid[:-2]) / (2.0 * self._ds)
            dt_hat_ds[0] = (self._tan_grid[1] - self._tan_grid[0]) / self._ds
            dt_hat_ds[-1] = (self._tan_grid[-1] - self._tan_grid[-2]) / self._ds
            self._acc_grid = a_tan[:, None] * self._tan_grid + (self._v_grid[:, None] ** 2) * dt_hat_ds

    def _eval_spline_batch(self, u_vals: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(self._h)
        if self.closed:
            u_use = np.mod(u_vals, self._u_total)
        else:
            u_use = np.clip(u_vals, 0.0, self._u_total)
        idx = np.clip(np.searchsorted(self._u_knots, u_use, side="right") - 1, 0, n - 1)
        tau = (u_use - self._u_knots[idx])[:, None]
        p = self._a[idx] + tau * (self._b[idx] + tau * (self._c[idx] + tau * self._d[idx]))
        dp = self._b[idx] + tau * (2.0 * self._c[idx] + 3.0 * tau * self._d[idx])
        ddp = 2.0 * self._c[idx] + 6.0 * tau * self._d[idx]
        return p, dp, ddp

    def evaluate(self, t: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """Evaluate (pos, vel, acc, upcoming_waypoint_idx) at spline time t."""
        if self.closed:
            tau = float(t) % self.period
            k = int(np.clip(np.searchsorted(self._t_grid, tau, side="right") - 1, 0, self._M - 1))
            kn = (k + 1) % self._M
            dt_k = max(self._t_grid[k + 1] - self._t_grid[k], 1e-6)
            alpha = (tau - self._t_grid[k]) / dt_k
        else:
            if t <= 0.0:
                v0 = float(self._v_grid[0]) * self._tan_grid[0]
                return self._p_grid[0].copy(), v0, self._acc_grid[0].copy(), 0
            if t >= self.duration:
                vf = float(self._v_grid[-1]) * self._tan_grid[-1]
                return self._p_grid[-1].copy(), vf, np.zeros(3, dtype=np.float64), self.n_wps - 1
            tau = float(t)
            k = int(np.clip(np.searchsorted(self._t_grid, tau, side="right") - 1, 0, self._M - 1))
            kn = k + 1
            dt_k = max(self._t_grid[k + 1] - self._t_grid[k], 1e-6)
            alpha = (tau - self._t_grid[k]) / dt_k

        p = (1.0 - alpha) * self._p_grid[k] + alpha * self._p_grid[kn]
        t_hat = (1.0 - alpha) * self._tan_grid[k] + alpha * self._tan_grid[kn]
        t_hat = t_hat / max(float(np.linalg.norm(t_hat)), 1e-6)
        v_mag = (1.0 - alpha) * self._v_grid[k] + alpha * self._v_grid[kn]
        v = v_mag * t_hat
        acc = (1.0 - alpha) * self._acc_grid[k] + alpha * self._acc_grid[kn]

        s_now = (k + alpha) * self._ds
        if self.closed:
            seg_idx = int(np.searchsorted(self._wp_s, s_now, side="right")) % len(self._wp_s)
            wp_idx = self._wp_map[seg_idx]
        else:
            seg_idx = int(np.clip(np.searchsorted(self._wp_s, s_now, side="right"), 0, len(self._wp_s) - 1))
            wp_idx = self._wp_map[seg_idx]
        return p, v, acc, wp_idx

    def time_for_waypoint(self, wp_index: int) -> float:
        target_wp = int(wp_index) % max(1, self.n_wps)
        knot_idx = self._wp_knot_indices[target_wp]
        s_target = float(self._wp_s[knot_idx])
        k = int(np.clip(s_target / self._ds, 0, self._M - 1))
        return float(self._t_grid[k])

    def sample_path_points(self, n_pts: int = 96) -> List[List[float]]:
        ts = np.linspace(0.0, self.duration, max(8, n_pts), endpoint=True)
        pts: List[List[float]] = []
        for tt in ts:
            p, _, _, _ = self.evaluate(float(tt))
            pts.append([round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)])
        return pts


# Backward-compatible alias
SmoothPatrolTrajectory = SmoothSplineTrajectory


class FlightTrajectoryManager:
    """Stateful real-time trajectory executive for Single-WP, Open-Chain, Closed-Patrol & RTH.

    Enforces:
      - Smooth C-infinity rational virtual-time dilation tau_dot(e_p) with bounded rate |tau_ddot|
      - Exact chain-rule scaling of velocity (tau_dot * dp/dtau) and 0.35 s lookahead p(tau + 0.35 * tau_dot)
      - Anisotropic friction-circle dynamic bounds inside ODONATA-M200's trained envelope
      - Low-speed heading singularity protection (freeze yaw cleanly below yaw_speed_thresh)
    """

    def __init__(
        self,
        lookahead_dt: float = LOOKAHEAD_DT_DEFAULT,
        limits: Optional[AnisotropicLimits] = None,
        lag_e0_m: float = 0.85,
        tau_dot_min: float = 0.12,
        tau_dot_rate_max: float = 2.5,
    ) -> None:
        self.lookahead_dt = float(lookahead_dt)
        self.limits = limits if limits is not None else AnisotropicLimits()
        self.lag_e0_m = max(0.20, float(lag_e0_m))
        self.tau_dot_min = max(0.05, min(0.8, float(tau_dot_min)))
        self.tau_dot_rate_max = max(0.5, float(tau_dot_rate_max))

        self._mode: str = "idle"  # "idle" | "point" | "patrol" | "open_chain"
        self._point_traj: Optional[MinimumJerkTrajectory] = None
        self._spline_traj: Optional[SmoothSplineTrajectory] = None
        self._entry_traj: Optional[MinimumJerkTrajectory] = None
        self._patrol_t0: float = 0.0
        self._vtime: float = 0.0
        self._tau_dot: float = 1.0
        self._yaw_hold: float = 0.0
        self._last_pos: np.ndarray = np.zeros(3, dtype=np.float64)
        self._last_vel: np.ndarray = np.zeros(3, dtype=np.float64)
        self._last_acc: np.ndarray = np.zeros(3, dtype=np.float64)
        self._active_wp_idx: int = 0

    def clear(self) -> None:
        self._mode = "idle"
        self._point_traj = None
        self._spline_traj = None
        self._entry_traj = None
        self._vtime = 0.0
        self._tau_dot = 1.0

    @property
    def is_active(self) -> bool:
        return self._mode != "idle"

    def _clamp_initial_vel(self, vel_now: Sequence[float]) -> np.ndarray:
        v0 = np.asarray(vel_now, dtype=np.float64).copy()
        v0_h = float(math.hypot(v0[0], v0[2]))
        if v0_h > 4.5:
            s = 4.5 / v0_h
            v0[0] *= s
            v0[2] *= s
        v0[1] = float(np.clip(v0[1], -self.limits.v_descent_max, self.limits.v_climb_max))
        return v0

    def plan_goto(
        self,
        pos_now: Sequence[float],
        vel_now: Sequence[float],
        yaw_now: float,
        target_pos: Sequence[float],
        limits: Optional[AnisotropicLimits] = None,
    ) -> None:
        """Plan C2 anisotropic minimum-jerk trajectory from current state to stationary target_pos."""
        p0 = np.asarray(pos_now, dtype=np.float64)
        v0 = self._clamp_initial_vel(vel_now)
        pf = np.asarray(target_pos, dtype=np.float64)
        self._point_traj = MinimumJerkTrajectory(
            p0=p0, v0=v0, pf=pf, vf=(0.0, 0.0, 0.0),
            limits=limits if limits is not None else self.limits,
        )
        self._spline_traj = None
        self._entry_traj = None
        self._mode = "point"
        self._vtime = 0.0
        self._tau_dot = 1.0
        self._yaw_hold = float(yaw_now)
        self._last_pos = p0.copy()
        self._last_vel = v0.copy()
        self._last_acc = np.zeros(3, dtype=np.float64)

    def plan_open_mission(
        self,
        pos_now: Sequence[float],
        vel_now: Sequence[float],
        yaw_now: float,
        waypoints: Sequence[Sequence[float]],
    ) -> None:
        """Plan open-chain C2 spline from current state -> via waypoints -> terminal hover (v_end=0)."""
        p0 = np.asarray(pos_now, dtype=np.float64)
        v0 = self._clamp_initial_vel(vel_now)
        wps = [p0] + [np.asarray(w, dtype=np.float64) for w in waypoints]
        if len(wps) <= 2:
            self.plan_goto(pos_now, vel_now, yaw_now, waypoints[-1])
            return
        v0_mag = float(np.linalg.norm(v0))
        spline = SmoothSplineTrajectory(
            waypoints=wps,
            closed=False,
            limits=self.limits,
            v_start=v0_mag,
            v_end=0.0,
            start_tangent=v0 if v0_mag > 0.25 else None,
        )
        self._spline_traj = spline
        self._entry_traj = None
        self._point_traj = None
        self._mode = "open_chain"
        self._vtime = 0.0
        self._tau_dot = 1.0
        self._yaw_hold = float(yaw_now)
        self._active_wp_idx = 0
        self._last_pos = p0.copy()
        self._last_vel = v0.copy()
        self._last_acc = np.zeros(3, dtype=np.float64)

    def plan_patrol(
        self,
        pos_now: Sequence[float],
        vel_now: Sequence[float],
        yaw_now: float,
        waypoints: Sequence[Sequence[float]],
        start_idx: int = 0,
    ) -> None:
        """Plan closed periodic C2 patrol spline with a seamless C2 entry bridge from current state."""
        if len(waypoints) < 2:
            if len(waypoints) == 1:
                self.plan_goto(pos_now, vel_now, yaw_now, waypoints[0])
            return

        patrol = SmoothSplineTrajectory(
            waypoints=waypoints,
            closed=True,
            limits=self.limits,
        )
        t0 = patrol.time_for_waypoint(start_idx)
        p_ent, v_ent, a_ent, wp_idx = patrol.evaluate(t0)

        p0 = np.asarray(pos_now, dtype=np.float64)
        v0 = self._clamp_initial_vel(vel_now)

        entry = MinimumJerkTrajectory(
            p0=p0, v0=v0, pf=p_ent, vf=v_ent, af=a_ent,
            limits=self.limits,
            min_duration=0.8,
        )
        self._spline_traj = patrol
        self._entry_traj = entry
        self._point_traj = None
        self._patrol_t0 = t0
        self._mode = "patrol"
        self._vtime = 0.0
        self._tau_dot = 1.0
        self._yaw_hold = float(yaw_now)
        self._active_wp_idx = wp_idx
        self._last_pos = p0.copy()
        self._last_vel = v0.copy()
        self._last_acc = np.zeros(3, dtype=np.float64)

    def _eval_at(self, tau: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, bool]:
        if self._mode == "point" and self._point_traj is not None:
            p, v, a = self._point_traj.evaluate(tau)
            return p, v, a, self._active_wp_idx, (tau >= self._point_traj.duration - 1e-4)

        if self._mode == "open_chain" and self._spline_traj is not None:
            p, v, a, wp_idx = self._spline_traj.evaluate(tau)
            return p, v, a, max(0, wp_idx - 1), (tau >= self._spline_traj.duration - 1e-4)

        if self._mode == "patrol" and self._spline_traj is not None and self._entry_traj is not None:
            t_ent = self._entry_traj.duration
            if tau < t_ent:
                p, v, a = self._entry_traj.evaluate(tau)
                return p, v, a, self._active_wp_idx, False
            p, v, a, wp_idx = self._spline_traj.evaluate(self._patrol_t0 + (tau - t_ent))
            return p, v, a, wp_idx, False

        return self._last_pos.copy(), np.zeros(3), np.zeros(3), self._active_wp_idx, True

    def step(self, dt: float, pos_actual: Sequence[float]) -> TrajectorySample:
        """Advance virtual time with smooth C-infinity lag guard and exact chain-rule outputs."""
        dt_f = max(0.0, float(dt))
        p_act = np.asarray(pos_actual, dtype=np.float64)

        # Smooth rational virtual-time dilation tau_dot(e_p) = 1 / (1 + (e_p / e0)^2) + rate limit
        lag = float(np.linalg.norm(self._last_pos - p_act))
        tau_dot_target = max(self.tau_dot_min, 1.0 / (1.0 + (lag / self.lag_e0_m) ** 2))
        prev_tau_dot = self._tau_dot
        if dt_f > 0.0:
            max_delta = self.tau_dot_rate_max * dt_f
            self._tau_dot = prev_tau_dot + max(-max_delta, min(max_delta, tau_dot_target - prev_tau_dot))
            tau_ddot = (self._tau_dot - prev_tau_dot) / dt_f
        else:
            tau_ddot = 0.0

        self._vtime += dt_f * self._tau_dot

        # Exact chain-rule velocity, acceleration, and synchronously scaled 0.35 s lookahead
        p, dp_dtau, d2p_dtau2, wp_idx, finished = self._eval_at(self._vtime)
        p_la, _, _, _, _ = self._eval_at(self._vtime + self.lookahead_dt * self._tau_dot)
        v = dp_dtau * self._tau_dot
        a = d2p_dtau2 * (self._tau_dot * self._tau_dot) + dp_dtau * tau_ddot

        # Low-speed heading singularity protection: align yaw only above yaw_speed_thresh
        v_h = float(math.hypot(v[0], v[2]))
        if (not finished) and v_h >= self.limits.yaw_speed_thresh and dt_f > 0.0:
            des_yaw = math.atan2(float(v[0]), float(v[2]))
            # Smoothly taper yaw rate right above threshold to eliminate boundary twitch
            blend = min(1.0, (v_h - self.limits.yaw_speed_thresh) / 0.35 + 0.25)
            self._yaw_hold = _slew_yaw(self._yaw_hold, des_yaw, self.limits.yaw_rate_max * blend, dt_f)

        self._last_pos = p
        self._last_vel = v
        self._last_acc = a
        self._active_wp_idx = wp_idx

        return TrajectorySample(
            pos=(float(p[0]), float(p[1]), float(p[2])),
            vel=(float(v[0]), float(v[1]), float(v[2])),
            acc=(float(a[0]), float(a[1]), float(a[2])),
            lookahead_pos=(float(p_la[0]), float(p_la[1]), float(p_la[2])),
            yaw=float(self._yaw_hold),
            speed=v_h,
            tau_dot=float(self._tau_dot),
            waypoint_idx=wp_idx,
            finished=finished,
        )

    def sample_reference_path(self) -> List[List[float]]:
        """Return smooth 3D polyline for Three.js visualization matching the exact planned trajectory."""
        if self._mode in ("patrol", "open_chain") and self._spline_traj is not None:
            return self._spline_traj.sample_path_points(96)
        if self._mode == "point" and self._point_traj is not None:
            return self._point_traj.sample_path_points(48)
        return []
