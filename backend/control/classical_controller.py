"""Model-based classical base controller for ODONATA-M200.

Cascaded, batch-vectorized controller built on the identified plant model
(backend/control/base_model.py, tables written by experiments/run_base_identification.py):

  outer loop    position -> velocity -> acceleration in the heading frame with quadratic reference
                acceleration feedforward from lookahead_pos (when supplied by the goal), lightly
                filtered velocity feedback, and a heading-rotated per-axis integrator with
                conditional integration and back-calculation anti-windup
  trim          bilinear lookup of the identified level-flight trim over (airspeed,
                flap frequency), blending into the minimum-drag glide trim once the Schmitt-trigger
                glide latch is set
  forces        hover: lift by flap frequency, forward force by body pitch;
                cruise / glide: lift by wing collective, forward force by flap frequency
  attitude      exact 3D YXZ Euler kinematics for rate extraction and moment mapping, phase-safe
                Euler-angle P-D with flapping-frequency notch, aerodynamic pitch-moment feedforward,
                singularity-safe yaw-moment authority budgeting, and a slow pitch integrator
  allocation    range-weighted minimum-norm pseudo-inverse over the six servos solved via inline
                batched 4x4 Cholesky (zero cuSOLVER overhead), clipped, with one priority-weighted
                residual pass over the unsaturated servos

All per-environment state (glide latch, glide blend, filters, integrators) lives in (B, ...) tensors
and is cleared per environment by reset(env_ids). compute_action is pure tensor algebra over the
batch: no per-environment loops.

Also serves as the base policy u_base(s) of the 8-DoF residual control law
  u(t) = clip(u_base(s_t) + alpha_RL * (s_res * a_res(o_{t-H:t})))
with alpha_RL = 0 giving strictly u_base. While alpha_RL > 0 the integrators run at rate
(1 - alpha_RL) and relax to zero, so an inactive base does not wind up before mid-flight fallback.

Coordinate system: Right-handed, Y-up (+X Left, +Y Up, +Z Forward).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple
import torch

from backend.aero.config import OdonataConfig
from backend.aero.ubet_sim import compile_cuda_kernel, quat_to_euler_yxz
from backend.control.base_model import IdentifiedPlant

# Checkpoint compatibility: a policy trained on another base controller or sensor front-end
# must not be loaded on this one (see backend/rl/ppo.py).
CONTROLLER_TAG = "identified_model_base_c1"
SENSING_TAG = "filtered_unified_sensing"


def _solve_spd3(G: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Inline batched 3x3 SPD linear solve G x = rhs via Cholesky (pure elementwise ops)."""
    l00 = torch.sqrt(G[:, 0, 0].clamp(min=1e-12))
    l10 = G[:, 1, 0] / l00
    l20 = G[:, 2, 0] / l00

    l11 = torch.sqrt((G[:, 1, 1] - l10 * l10).clamp(min=1e-12))
    l21 = (G[:, 2, 1] - l20 * l10) / l11

    l22 = torch.sqrt((G[:, 2, 2] - l20 * l20 - l21 * l21).clamp(min=1e-12))

    z0 = rhs[:, 0] / l00
    z1 = (rhs[:, 1] - l10 * z0) / l11
    z2 = (rhs[:, 2] - l20 * z0 - l21 * z1) / l22

    x2 = z2 / l22
    x1 = (z1 - l21 * x2) / l11
    x0 = (z0 - l10 * x1 - l20 * x2) / l00
    return torch.stack([x0, x1, x2], dim=-1)


def _solve_spd2(G: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Inline batched 2x2 SPD linear solve G x = rhs (closed-form Cramer)."""
    a = G[:, 0, 0].clamp(min=1e-12)
    b = G[:, 0, 1]
    d = G[:, 1, 1].clamp(min=1e-12)
    det = (a * d - b * b).clamp(min=1e-12)
    x0 = (d * rhs[:, 0] - b * rhs[:, 1]) / det
    x1 = (-b * rhs[:, 0] + a * rhs[:, 1]) / det
    return torch.stack([x0, x1], dim=-1)


def _solve_spd4(G: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Inline batched 4x4 SPD linear solve G x = rhs via Cholesky (pure elementwise ops, zero cuSOLVER sync)."""
    g00 = G[:, 0, 0].clamp(min=1e-12)
    l00 = torch.sqrt(g00)
    l10 = G[:, 1, 0] / l00
    l20 = G[:, 2, 0] / l00
    l30 = G[:, 3, 0] / l00

    l11 = torch.sqrt((G[:, 1, 1] - l10 * l10).clamp(min=1e-12))
    l21 = (G[:, 2, 1] - l20 * l10) / l11
    l31 = (G[:, 3, 1] - l30 * l10) / l11

    l22 = torch.sqrt((G[:, 2, 2] - l20 * l20 - l21 * l21).clamp(min=1e-12))
    l32 = (G[:, 3, 2] - l30 * l20 - l31 * l21) / l22

    l33 = torch.sqrt((G[:, 3, 3] - l30 * l30 - l31 * l31 - l32 * l32).clamp(min=1e-12))

    # Forward substitution L z = rhs
    z0 = rhs[:, 0] / l00
    z1 = (rhs[:, 1] - l10 * z0) / l11
    z2 = (rhs[:, 2] - l20 * z0 - l21 * z1) / l22
    z3 = (rhs[:, 3] - l30 * z0 - l31 * z1 - l32 * z2) / l33

    # Back substitution L^T x = z
    x3 = z3 / l33
    x2 = (z2 - l32 * x3) / l22
    x1 = (z1 - l21 * x2 - l31 * x3) / l11
    x0 = (z0 - l10 * x1 - l20 * x2 - l30 * x3) / l00
    return torch.stack([x0, x1, x2, x3], dim=-1)


@dataclass
class FlightGoal:
    """Batch-vectorized target command for the dragonfly controller."""
    target_pos: torch.Tensor       # (B, 3) target world position [x, y, z]
    target_vel: torch.Tensor       # (B, 3) feedforward world velocity [vx, vy, vz]
    target_yaw: torch.Tensor       # (B,)   target yaw_left [rad]
    target_speed: torch.Tensor     # (B,)   desired forward airspeed (0 = hover, 4-7 = cruise, >7.5 = glide)
    glide_flag: torch.Tensor       # (B,)   1.0 if glide requested, else 0.0
    use_pos_ctrl: torch.Tensor     # (B,)   1.0 = track target_pos, 0.0 = track target_vel directly
    lookahead_pos: Optional[torch.Tensor] = None  # (B, 3) optional future trajectory preview point (dt = 0.35 s)


class ClassicalDragonflyController:
    """Vectorized model-based base controller: identified trim tables + decoupled 6-servo allocation."""

    def __init__(
        self,
        cfg: OdonataConfig,
        device: str | torch.device = "cpu",
        results_dir: Optional[Path] = None,
        control_dt: float = 0.02,
        num_envs: Optional[int] = None,
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.control_dt = float(control_dt)
        self.model = IdentifiedPlant(cfg, results_dir).to(self.device)

        # Outer loop: position -> velocity -> acceleration, per heading axis [left, up, forward]
        self.k_pos = (1.40, 2.00, 2.00)              # [1/s]
        self.k_vel = (2.30, 3.60, 3.20)              # [1/s]
        self.k_ff_acc = 1.0                          # quadratic lookahead acceleration feedforward gain
        self.lookahead_dt = 0.35                     # preview horizon of FlightGoal.lookahead_pos [s]
        self.a_ff_max = 6.0                          # [m/s^2] clamp on reference acceleration feedforward
        self.a_lo = (-7.5, -8.5, -7.5)               # [m/s^2] left, up, forward
        self.a_hi = (7.5, 10.5, 7.5)                 # [m/s^2]
        self.t_vel_lpf = 0.025                       # light velocity LPF [s] (attenuates white velocity noise)
        self.t_sched = 0.06                          # airspeed scheduling filter [s]

        # Velocity & pitch integrators with conditional integration + sign-safe back-calculation
        self.t_int = 1.6                             # velocity integrator time constant [s]
        self.t_track = 0.25                          # back-calculation tracking constant [s]
        self.i_v_max = (2.4, 3.2, 2.2)               # [m/s^2] left, up, forward
        self.t_relax = 0.8                           # relaxation of stored integrals when alpha_RL > 0 [s]
        self.enable_anti_windup = True               # conditional integration + sign-safe back-calculation

        # Inner loop: decoupled pitch & roll with clean 3:1 inner/outer time-scale separation
        self.kp_pitch, self.kd_pitch = 110.0, 13.0
        self.kp_roll, self.kd_roll = 95.0, 14.5
        self.kp_yaw, self.kd_yaw = 32.0, 7.5
        self.pitch_rate_max = 3.2                    # [rad/s] cascaded rate cap prevents step overshoot into pitch limit
        self.roll_rate_max = 4.5                     # [rad/s]
        self.alpha_max = (140.0, 180.0, 35.0)        # pitch, roll, yaw angular-acceleration clamp [rad/s^2]
        self.t_int_pitch = 2.0                       # pitch integrator time constant [s]
        self.t_track_pitch = 0.25                    # pitch back-calculation tracking constant [s]
        self.i_pitch_max = 5.5                       # [rad/s^2] covers CG DR without risking pitch-limit overshoot
        self.k_ff_pitch_aero = 0.0                   # static aero pitch moment left to crisp PD + pitch integral
        # Wing-differential yaw reverses sign across U ~ 0.8 m/s (unobservable under unknown wind
        # gusts), whereas abd_yaw has strictly positive effectiveness across the entire flight
        # envelope with zero roll/lift coupling. Route flight yaw through abd_yaw while the 5
        # remaining servos allocate attitude-prioritized [pitch, roll] -> [lift].
        self.yaw_abd_only = True
        self.yaw_wing_budget_rad = 0.24
        self.coll_lift_assist_rad = 0.25             # spill excess lift into flap freq before eating attitude margin

        # Flapping-frequency digital notch on Euler rates (Direct Form I, bypassed below notch_bypass_hz)
        self.notch_q = 2.5
        self.notch_min_hz = 6.0
        self.notch_max_hz = 18.0
        self.notch_bypass_hz = 5.0
        self.enable_notch = True

        # Attitude authority limits (preserve >= 17 deg pitch margin and >= 46 deg roll margin below crash limits)
        self.k_roll = 0.10                           # bank angle per lateral acceleration [rad per m/s^2]
        self.roll_max = 0.58                         # [rad] (~33.2 deg)
        self.pitch_min, self.pitch_max = -0.28, 1.02 # [rad] (-16 deg to +58.4 deg)
        self.roll_barrier_rad = 0.67                 # [rad] (~38.4 deg) envelope-protection onset
        self.pitch_barrier_hi = 1.035                # [rad] (~59.3 deg) envelope-protection onset
        self.pitch_barrier_lo = -0.32                # [rad] (~-18.3 deg)
        self.glide_blend_tau = 0.15                  # trim / effectiveness blend into glide [s]

        dev = self.device
        psm, apm, aym = cfg.pitch_servo_max, cfg.abdomen_pitch_max, cfg.abdomen_yaw_max
        self._lim6 = torch.tensor([psm] * 4 + [apm, aym], dtype=torch.float32, device=dev)
        self._w_range = self._lim6 * self._lim6
        self._inertia = torch.tensor(cfg.inertia, dtype=torch.float32, device=dev)
        self._gain_version: int = 0
        self._sync_gain_tensors()
        self._eye2 = torch.eye(2, dtype=torch.float32, device=dev)
        self._eye3 = torch.eye(3, dtype=torch.float32, device=dev)
        self._eye4 = torch.eye(4, dtype=torch.float32, device=dev)
        rows = torch.cat(
            [self.model.B_grid[:, :, [0, 2, 3, 4], :].reshape(-1, 4, 6), self.model.B_glide.unsqueeze(0)[:, [0, 2, 3, 4], :]]
        )
        self._row_scale = rows.abs().amax(dim=(0, 2)).clamp(min=1e-3)
        self._pass2_weights = torch.tensor([1.0, 1.0, 0.35, 1.0], dtype=torch.float32, device=dev)
        self._w_range5 = self._w_range[:5].clone()
        self._alloc_eps = 1e-4
        self._alloc_tol = 1e-4

        # Per-environment state tensors
        self._glide_latched: Optional[torch.Tensor] = None
        self._glide_w: Optional[torch.Tensor] = None
        self._integ_v: Optional[torch.Tensor] = None
        self._integ_pitch: Optional[torch.Tensor] = None
        self._rate_x1: Optional[torch.Tensor] = None
        self._rate_x2: Optional[torch.Tensor] = None
        self._rate_y1: Optional[torch.Tensor] = None
        self._rate_y2: Optional[torch.Tensor] = None
        self._f_notch: Optional[torch.Tensor] = None
        self._sched_u: Optional[torch.Tensor] = None
        self._vel_filt: Optional[torch.Tensor] = None
        self._state_fresh: Optional[torch.Tensor] = None
        self._yaw_prev: Optional[torch.Tensor] = None
        self.last_trim: Optional[torch.Tensor] = None
        self.last: Dict[str, torch.Tensor] = {}
        self._use_compile: bool = self.device.type == "cuda" and (num_envs is None or int(num_envs) >= 256)
        self._compile_force_mode: Optional[str] = None
        self._compile_mode_active: str = "eager"
        self._compiled_action_kernels: Dict[tuple, Callable] = {}
        if num_envs is not None:
            self._ensure_state(int(num_envs), self.device)

    def _sync_gain_tensors(self) -> None:
        dev = self.device
        self._k_vel = torch.tensor([self.k_vel], dtype=torch.float32, device=dev)
        self._a_lo = torch.tensor([self.a_lo], dtype=torch.float32, device=dev)
        self._a_hi = torch.tensor([self.a_hi], dtype=torch.float32, device=dev)
        self._i_v_max = torch.tensor([self.i_v_max], dtype=torch.float32, device=dev)
        self._gain_version += 1

    # ------------------------------------------------------------------ state
    def _ensure_state(self, b: int, dev: torch.device) -> None:
        cur = self._glide_latched
        if cur is None or cur.shape[0] < b or cur.device != dev:
            z = torch.zeros((b,), dtype=torch.float32, device=dev)
            self._glide_latched = torch.zeros((b,), dtype=torch.bool, device=dev)
            self._glide_w = z.clone()
            self._integ_v = z.unsqueeze(-1).expand(b, 3).clone()
            self._integ_pitch = z.clone()
            self._rate_x1 = z.unsqueeze(-1).expand(b, 3).clone()
            self._rate_x2 = z.unsqueeze(-1).expand(b, 3).clone()
            self._rate_y1 = z.unsqueeze(-1).expand(b, 3).clone()
            self._rate_y2 = z.unsqueeze(-1).expand(b, 3).clone()
            self._f_notch = z.clone()
            self._sched_u = z.clone()
            self._vel_filt = z.unsqueeze(-1).expand(b, 3).clone()
            self._state_fresh = torch.ones((b,), dtype=torch.bool, device=dev)
            self._yaw_prev = z.clone()
            self.last_trim = z.unsqueeze(-1).expand(b, 8).clone()
            self._reset_rows(torch.arange(b, device=dev))

    def _reset_rows(self, ids: torch.Tensor) -> None:
        self._glide_latched[ids] = False
        self._glide_w[ids] = 0.0
        self._integ_v[ids] = 0.0
        self._integ_pitch[ids] = 0.0
        self._rate_x1[ids] = 0.0
        self._rate_x2[ids] = 0.0
        self._rate_y1[ids] = 0.0
        self._rate_y2[ids] = 0.0
        self._f_notch[ids] = 0.0
        self._sched_u[ids] = 0.0
        self._vel_filt[ids] = 0.0
        self._state_fresh[ids] = True
        self._yaw_prev[ids] = 0.0

    def reset(self, env_ids: Optional[torch.Tensor] = None) -> None:
        """Clear every per-environment state term (latch, blend, filters, integrators)."""
        if self._glide_latched is None:
            return
        if env_ids is None:
            ids = torch.arange(self._glide_latched.shape[0], device=self.device)
        else:
            ids = env_ids.to(self.device).reshape(-1).long()
            ids = ids[(ids >= 0) & (ids < self._glide_latched.shape[0])]
        if ids.numel() > 0:
            self._reset_rows(ids)

    def _filter_rates(self, raw: torch.Tensor, rows: torch.Tensor, update: bool, f_act: torch.Tensor) -> torch.Tensor:
        """Second-order Direct Form I digital notch at the flapping frequency on the Euler rates."""
        if (not update) or (not self.enable_notch):
            return raw
        fs = 1.0 / self.control_dt
        w = 2.0 * math.pi * f_act.clamp(min=self.notch_min_hz, max=self.notch_max_hz) / fs
        cw = torch.cos(w).unsqueeze(-1)
        a0 = 1.0 + torch.sin(w).unsqueeze(-1) / (2.0 * self.notch_q)
        b0 = 1.0 / a0
        b1 = -2.0 * cw / a0
        a2 = (2.0 - a0) / a0
        x1, x2 = self._rate_x1[rows], self._rate_x2[rows]
        y1, y2 = self._rate_y1[rows], self._rate_y2[rows]
        y = b0 * (raw + x2) + b1 * x1 - b1 * y1 - a2 * y2
        self._rate_x1[rows] = raw
        self._rate_x2[rows] = x1
        self._rate_y1[rows] = y
        self._rate_y2[rows] = y1
        blend = ((f_act - self.notch_bypass_hz) / (self.notch_min_hz - self.notch_bypass_hz)).clamp(0.0, 1.0)
        return blend.unsqueeze(-1) * y + (1.0 - blend.unsqueeze(-1)) * raw

    # ------------------------------------------------------------------ allocation
    def _allocate(
        self,
        B: torch.Tensor,
        y: torch.Tensor,
        lo: torch.Tensor,
        hi: torch.Tensor,
        yaw_abd_only: bool = False,
    ) -> torch.Tensor:
        """Range-weighted minimum-norm servo increments with B du = y, clipped to [lo, hi].

        Pass 1 solves the normalized 4x4 SPD system via inline Cholesky. Pass 2 redistributes any
        saturation residual over the free servos. When `yaw_abd_only=True`, yaw is routed directly
        to the sign-invariant abdomen yaw servo while the remaining 5 servos solve decoupled
        [lift, pitch, roll] without wing-yaw sign reversal across U ~ 0.8 m/s.
        """
        Bs = B / self._row_scale.view(1, 4, 1)
        ys = y / self._row_scale

        if yaw_abd_only:
            # Priority 0: route yaw strictly to sign-invariant abd_yaw (zero roll/lift coupling)
            du_ay = torch.clamp(y[:, 2] / B[:, 2, 5].clamp(min=0.005), lo[:, 5], hi[:, 5])
            w5 = self._w_range5.view(1, 1, 5)
            lo5, hi5 = lo[:, :5], hi[:, :5]

            # Priority 1: allocate [pitch, roll] on servos 0..4 with pass-2 saturation redistribution
            B_pr = Bs[:, [1, 3], :5]
            y_pr = ys[:, [1, 3]]
            M_pr = B_pr * w5
            G_pr = torch.bmm(M_pr, B_pr.transpose(1, 2)) + self._alloc_eps * self._eye2
            lam_pr = _solve_spd2(G_pr, y_pr)
            du_pr = torch.maximum(torch.minimum(torch.bmm(M_pr.transpose(1, 2), lam_pr.unsqueeze(-1)).squeeze(-1), hi5), lo5)

            free5 = (du_pr > lo5 + self._alloc_tol) & (du_pr < hi5 - self._alloc_tol)
            res_pr = y_pr - torch.bmm(B_pr, du_pr.unsqueeze(-1)).squeeze(-1)
            B_pr2 = B_pr * free5.unsqueeze(1)
            M_pr2 = B_pr2 * w5
            G_pr2 = torch.bmm(M_pr2, B_pr2.transpose(1, 2)) + self._alloc_eps * self._eye2
            lam_pr2 = _solve_spd2(G_pr2, res_pr)
            du_pr2 = torch.bmm(M_pr2.transpose(1, 2), lam_pr2.unsqueeze(-1)).squeeze(-1)
            du_pr = du_pr + torch.maximum(torch.minimum(du_pr2, hi5 - du_pr), lo5 - du_pr)

            # Priority 2: allocate remaining lift in the exact nullspace of [pitch, roll], scaled
            # uniformly to remaining servo headroom so lift saturation NEVER starves pitch or roll
            B_lpr = Bs[:, [0, 1, 3], :5]
            y_L_rem = ys[:, 0] - (Bs[:, 0, :5] * du_pr).sum(dim=-1)
            rhs_L = torch.stack([y_L_rem, torch.zeros_like(y_L_rem), torch.zeros_like(y_L_rem)], dim=-1)
            M_lpr = B_lpr * w5
            G_lpr = torch.bmm(M_lpr, B_lpr.transpose(1, 2)) + self._alloc_eps * self._eye3
            lam_L = _solve_spd3(G_lpr, rhs_L)
            du_L = torch.bmm(M_lpr.transpose(1, 2), lam_L.unsqueeze(-1)).squeeze(-1)

            hi_rem = (hi5 - du_pr).clamp(min=0.0)
            lo_rem = (lo5 - du_pr).clamp(max=0.0)
            pos_s = torch.where(du_L > 1e-7, hi_rem / du_L.clamp(min=1e-7), torch.ones_like(du_L))
            neg_s = torch.where(du_L < -1e-7, lo_rem / du_L.clamp(max=-1e-7), torch.ones_like(du_L))
            s_lift = torch.minimum(pos_s, neg_s).amin(dim=-1).clamp(0.0, 1.0)
            du5 = torch.maximum(torch.minimum(du_pr + s_lift.unsqueeze(-1) * du_L, hi5), lo5)
            return torch.cat([du5, du_ay.unsqueeze(-1)], dim=-1)

        def solve(Bm: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
            M = Bm * self._w_range.view(1, 1, 6)
            G = torch.bmm(M, Bm.transpose(1, 2)) + self._alloc_eps * self._eye4
            lam = _solve_spd4(G, rhs)
            return torch.bmm(M.transpose(1, 2), lam.unsqueeze(-1)).squeeze(-1)

        du = torch.maximum(torch.minimum(solve(Bs, ys), hi), lo)
        free = (du > lo + self._alloc_tol) & (du < hi - self._alloc_tol)
        residual = ys - torch.bmm(Bs, du.unsqueeze(-1)).squeeze(-1)
        pw = self._pass2_weights.view(1, 4, 1)
        du2 = solve(Bs * free.unsqueeze(1) * pw, residual * self._pass2_weights.view(1, 4))
        return du + torch.maximum(torch.minimum(du2, hi - du), lo - du)

    def _cap_yaw_demand(self, B: torch.Tensor, tau_y: torch.Tensor) -> torch.Tensor:
        """Limit yaw moment demand near the U ~ 0.8 m/s roll-yaw collinearity singularity.

        Computes the wing-servo deflection required to deliver `tau_y` with zero lift/pitch/roll
        leakage and scales `tau_y` down whenever that pure-yaw deflection would exceed
        `yaw_wing_budget_rad`. Preserves exact yaw authority where B is well-conditioned.
        """
        Bs = B / self._row_scale.view(1, 4, 1)
        M = Bs * self._w_range.view(1, 1, 6)
        G = torch.bmm(M, Bs.transpose(1, 2)) + self._alloc_eps * self._eye4
        rhs_y = torch.zeros((B.shape[0], 4), dtype=B.dtype, device=B.device)
        rhs_y[:, 2] = tau_y / self._row_scale[2]
        lam = _solve_spd4(G, rhs_y)
        du_y = torch.bmm(M.transpose(1, 2), lam.unsqueeze(-1)).squeeze(-1)
        peak_norm = torch.maximum(
            du_y[:, 0:4].abs().amax(dim=-1) / self.yaw_wing_budget_rad,
            du_y[:, 5].abs() / self._lim6[5],
        )
        scale = torch.clamp(1.0 / peak_norm.clamp(min=1e-6), max=1.0)
        return tau_y * scale

    @staticmethod
    def _euler_rates_from_omega(
        omega: torch.Tensor, pitch_up: torch.Tensor, roll_right: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact Euler-angle rates [pitch_rate, yaw_rate, roll_rate] for Rot_Y(yaw)*Rot_X(-pitch)*Rot_Z(roll)."""
        cp_c = torch.cos(pitch_up).clamp(min=0.3)
        sp = torch.sin(pitch_up)
        cr, sr = torch.cos(roll_right), torch.sin(roll_right)
        pitch_rate = -cr * omega[:, 0] + sr * omega[:, 1]
        yaw_rate = (sr * omega[:, 0] + cr * omega[:, 1]) / cp_c
        roll_rate = omega[:, 2] - sp * yaw_rate
        return pitch_rate, yaw_rate, roll_rate

    def _get_compiled_action_kernel(
        self,
        b: int,
        has_lookahead: bool,
        enable_notch: bool,
        enable_anti_windup: bool,
        yaw_abd_only: bool,
        use_vel_lpf: bool,
    ) -> Optional[Callable]:
        """Lazily build and compile a pure-functional CUDA Graph kernel for the 50 Hz base controller."""
        key = (
            b,
            has_lookahead,
            enable_notch,
            enable_anti_windup,
            yaw_abd_only,
            use_vel_lpf,
            round(float(self.control_dt), 6),
            self._gain_version,
        )
        cached = self._compiled_action_kernels.get(key)
        if cached is not None:
            return cached

        def _action_kernel(
            pos: torch.Tensor,
            vel: torch.Tensor,
            quat: torch.Tensor,
            omega: torch.Tensor,
            target_pos: torch.Tensor,
            target_vel: torch.Tensor,
            target_yaw: torch.Tensor,
            glide_flag: torch.Tensor,
            use_pos_ctrl: torch.Tensor,
            lookahead_pos: torch.Tensor,
            sc: torch.Tensor,
            f_for_notch: torch.Tensor,
            rate_x1: torch.Tensor,
            rate_x2: torch.Tensor,
            rate_y1: torch.Tensor,
            rate_y2: torch.Tensor,
            vel_filt_prev: torch.Tensor,
            glide_latched_prev: torch.Tensor,
            glide_w_prev: torch.Tensor,
            sched_u_prev: torch.Tensor,
            yaw_prev: torch.Tensor,
            fresh: torch.Tensor,
            integ_v_prev: torch.Tensor,
            integ_pitch_prev: torch.Tensor,
        ):
            dt, m = self.control_dt, self.cfg.mass
            mdl = self.model
            zero = torch.zeros_like(target_yaw)

            pitch_up, roll_right, yaw_left = quat_to_euler_yxz(quat)
            cp, sp = torch.cos(pitch_up), torch.sin(pitch_up)
            cr, sr = torch.cos(roll_right), torch.sin(roll_right)
            pr_raw, yr_raw, rr_raw = self._euler_rates_from_omega(omega, pitch_up, roll_right)
            raw_rates = torch.stack([pr_raw, yr_raw, rr_raw], dim=-1)

            if enable_notch:
                fs = 1.0 / dt
                w = 2.0 * math.pi * f_for_notch.clamp(min=self.notch_min_hz, max=self.notch_max_hz) / fs
                cw = torch.cos(w).unsqueeze(-1)
                a0 = 1.0 + torch.sin(w).unsqueeze(-1) / (2.0 * self.notch_q)
                b0 = 1.0 / a0
                b1 = -2.0 * cw / a0
                a2 = (2.0 - a0) / a0
                y_r = b0 * (raw_rates + rate_x2) + b1 * rate_x1 - b1 * rate_y1 - a2 * rate_y2
                new_rx1, new_rx2 = raw_rates, rate_x1
                new_ry1, new_ry2 = y_r, rate_y1
                blend = ((f_for_notch - self.notch_bypass_hz) / (self.notch_min_hz - self.notch_bypass_hz)).clamp(0.0, 1.0)
                filt_rates = blend.unsqueeze(-1) * y_r + (1.0 - blend.unsqueeze(-1)) * raw_rates
            else:
                new_rx1, new_rx2 = rate_x1, rate_x2
                new_ry1, new_ry2 = rate_y1, rate_y2
                filt_rates = raw_rates
            pitch_rate, yaw_rate, roll_rate = filt_rates.unbind(-1)

            cy, sy = torch.cos(yaw_left), torch.sin(yaw_left)

            def to_heading(v_w: torch.Tensor) -> torch.Tensor:
                return torch.stack([v_w[:, 0] * cy - v_w[:, 2] * sy, v_w[:, 1], v_w[:, 0] * sy + v_w[:, 2] * cy], dim=-1)

            if use_vel_lpf:
                kv = min(1.0, dt / self.t_vel_lpf)
                v_filt = torch.where(fresh.unsqueeze(-1), vel, vel_filt_prev + (vel - vel_filt_prev) * kv)
            else:
                v_filt = vel

            pos_err = target_pos - pos
            pe_xz = torch.clamp(pos_err[:, [0, 2]], -4.5, 4.5)
            pe_y = torch.clamp(pos_err[:, 1], -3.0, 3.0)
            v_from_pos = target_vel + torch.cat(
                [self.k_pos[0] * pe_xz[:, [0]], self.k_pos[1] * pe_y[:, None], self.k_pos[2] * pe_xz[:, [1]]], dim=1
            )
            use_pos = use_pos_ctrl.unsqueeze(-1)
            v_des = use_pos * v_from_pos + (1.0 - use_pos) * target_vel
            vel_err = to_heading(v_des - v_filt)

            if has_lookahead and self.k_ff_acc > 0.0:
                dt_l = self.lookahead_dt
                a_ff_w = (2.0 / (dt_l * dt_l)) * (lookahead_pos - target_pos - target_vel * dt_l)
                a_ff_h = torch.clamp(to_heading(a_ff_w), -self.a_ff_max, self.a_ff_max) * use_pos * self.k_ff_acc
                vx_r, vz_r = target_vel[:, 0], target_vel[:, 2]
                ax_r, az_r = a_ff_w[:, 0], a_ff_w[:, 2]
                yaw_rate_ff = torch.clamp((vz_r * ax_r - vx_r * az_r) / (vx_r * vx_r + vz_r * vz_r + 0.5), -2.5, 2.5) * use_pos_ctrl
            else:
                a_ff_h = torch.zeros_like(vel)
                yaw_rate_ff = zero

            a_pd = torch.clamp(self._k_vel * vel_err + a_ff_h, self._a_lo, self._a_hi)

            u_h = torch.clamp(v_filt[:, 0] * sy + v_filt[:, 2] * cy, min=0.0)
            qw, qx, qy, qz = quat.unbind(-1)
            vb_fwd = (
                2.0 * (qx * qz - qw * qy) * v_filt[:, 0]
                + 2.0 * (qy * qz + qw * qx) * v_filt[:, 1]
                + (1.0 - 2.0 * (qx * qx + qy * qy)) * v_filt[:, 2]
            )
            u_fwd = torch.clamp(vb_fwd, min=0.0)

            y_pred = pos[:, 1] + 0.5 * torch.clamp(v_filt[:, 1], max=0.0)
            glide_req = glide_flag > 0.5
            enter_glide = glide_req & (y_pred > 1.50) & (u_h > 4.9)
            exit_glide = (~glide_req) | (y_pred < 1.15) | (u_h < 4.2) | (vel_err[:, 1] > 2.4 / self.k_vel[1])
            k_blend = min(1.0, dt / self.glide_blend_tau)
            is_glide = torch.where(glide_latched_prev, ~exit_glide, enter_glide)
            w_g = glide_w_prev + (is_glide.float() - glide_w_prev) * k_blend

            u_s = torch.where(fresh, u_h, sched_u_prev + (u_h - sched_u_prev) * min(1.0, dt / self.t_sched))
            c = mdl.cruise_blend(u_s)
            h = 1.0 - c
            u_seg = mdl.segment_u(u_s)
            f_bounds = mdl.freq_bounds(u_s, u_seg=u_seg)
            f_lo, f_hi = f_bounds
            f_opt = mdl.interp_u_seg(mdl.f_opt, u_seg[0], u_seg[1])
            coll_opt = mdl.interp_u_seg(mdl.coll_opt, u_seg[0], u_seg[1])
            pitch_opt = mdl.interp_u_seg(mdl.pitch_opt, u_seg[0], u_seg[1])
            sched = mdl.sample(u_s, f_opt, w_g, u_seg=u_seg, f_bounds=f_bounds)
            dLdf = sched.dLdf.clamp(min=0.02)
            dTdf = sched.dTdf.clamp(min=0.02)

            dyaw = torch.where(
                fresh,
                zero,
                torch.atan2(torch.sin(yaw_left - yaw_prev), torch.cos(yaw_left - yaw_prev)),
            )
            cd, sd = torch.cos(dyaw), torch.sin(dyaw)
            i_v = torch.stack(
                [integ_v_prev[:, 0] * cd - integ_v_prev[:, 2] * sd, integ_v_prev[:, 1], integ_v_prev[:, 0] * sd + integ_v_prev[:, 2] * cd],
                dim=-1,
            )
            a_cmd = torch.clamp(a_pd + i_v, self._a_lo, self._a_hi)
            a_left, a_up, a_fwd = a_cmd.unbind(-1)

            f_y, f_z = m * a_up, m * a_fwd
            df_dem = h * f_y / dLdf + c * f_z / dTdf
            f_max_lim = torch.clamp(f_hi, max=float(self.cfg.freq_max))
            f_flap_0 = torch.clamp(f_opt + df_dem, f_lo, f_max_lim)
            y_L_est = f_y - (1.0 - w_g) * h * (f_flap_0 - f_opt) * dLdf
            y_L_cap = self.coll_lift_assist_rad * sched.dLdc.clamp(min=0.5)
            df_assist = (1.0 - w_g) * torch.clamp(y_L_est - y_L_cap, min=0.0) / dLdf
            df_dem_tot = df_dem + df_assist
            f_floor = torch.where((pos[:, 1] < 1.25) & (a_up > 0.5) & (w_g < 0.5), torch.maximum(f_lo, f_opt - 0.5), f_lo)
            f_flap = torch.clamp(f_opt + df_dem_tot, f_floor, f_max_lim)
            f_cmd = torch.where(is_glide, zero, f_flap)
            df = f_flap - f_opt
            clipped = df_dem_tot.abs() > 1e-6
            served = torch.where(clipped, df / torch.where(clipped, df_dem_tot, torch.ones_like(df_dem_tot)), torch.ones_like(df_dem_tot))

            plant = mdl.sample(u_s, f_flap, w_g, u_seg=u_seg, f_bounds=f_bounds)
            dFdp = plant.dFdp.clamp(max=-0.3)
            coll_g, dp_t, pitch_g = mdl.lookup_trim(u_s, f_flap, u_seg=u_seg, f_bounds=f_bounds)
            pitch_fix = -plant.dTdc * (coll_opt - coll_g) / dFdp
            coll_f = h * coll_opt + c * coll_g
            pitch_f = h * (pitch_g + pitch_fix) + c * pitch_opt
            coll_t = (1.0 - w_g) * coll_f + w_g * mdl.glide_coll
            dp_trim = (1.0 - w_g) * dp_t + w_g * mdl.glide_dp
            pitch_t = (1.0 - w_g) * pitch_f + w_g * mdl.glide_pitch
            dphi_cmd = mdl.dphi_deg(u_s)

            pitch_des_f = torch.clamp(pitch_f + h * f_z / dFdp, self.pitch_min, self.pitch_max)
            h_margin = torch.clamp((pos[:, 1] - 1.40) / 0.80, 0.0, 1.0)
            v_deficit = torch.clamp(5.4 - u_fwd, min=0.0)
            glide_corr = torch.clamp(0.065 * a_up - 0.10 * v_deficit * h_margin, -0.10, 0.22)
            pitch_des_g = torch.clamp(mdl.glide_pitch + glide_corr, self.pitch_min, self.pitch_max)
            pitch_des = (1.0 - w_g) * pitch_des_f + w_g * pitch_des_g
            pitch_off = pitch_des - pitch_t
            y_L = f_y - (1.0 - w_g) * h * df * dLdf - pitch_off * plant.dLdp

            roll_des = torch.clamp(-self.k_roll * a_left, -self.roll_max, self.roll_max)
            yaw_err = torch.atan2(torch.sin(target_yaw - yaw_left), torch.cos(target_yaw - yaw_left))

            e_p = pitch_des - pitch_up
            pr_des = torch.clamp((self.kp_pitch / self.kd_pitch) * e_p, -self.pitch_rate_max, self.pitch_rate_max)
            a_p_pd = self.kd_pitch * (pr_des - pitch_rate)
            i_p = integ_pitch_prev
            i_p_eff = torch.where((pitch_up > self.pitch_max) & (i_p > 0.0), zero, i_p)
            i_p_eff = torch.where((pitch_up < self.pitch_min) & (i_p_eff < 0.0), zero, i_p_eff)
            p_hi_ex = (pitch_up - self.pitch_barrier_hi).clamp(min=0.0)
            p_lo_ex = (self.pitch_barrier_lo - pitch_up).clamp(min=0.0)
            a_p_bar = (
                -(170.0 * p_hi_ex + 320.0 * p_hi_ex * p_hi_ex + 18.0 * p_hi_ex * pitch_rate.clamp(min=0.0))
                + (140.0 * p_lo_ex + 240.0 * p_lo_ex * p_lo_ex)
            )
            a_p = torch.clamp(a_p_pd + i_p_eff + a_p_bar, -self.alpha_max[0], self.alpha_max[0])

            e_r = roll_des - roll_right
            rr_des = torch.clamp((self.kp_roll / self.kd_roll) * e_r, -self.roll_rate_max, self.roll_rate_max)
            a_r_pd = self.kd_roll * (rr_des - roll_rate)
            r_ex = (roll_right.abs() - self.roll_barrier_rad).clamp(min=0.0)
            a_r_bar = -torch.sign(roll_right) * (120.0 * r_ex + 220.0 * r_ex * r_ex)
            a_r = torch.clamp(a_r_pd + a_r_bar, -self.alpha_max[1], self.alpha_max[1])
            a_y = torch.clamp(self.kp_yaw * yaw_err + self.kd_yaw * (yaw_rate_ff - yaw_rate), -self.alpha_max[2], self.alpha_max[2])

            ixx, iyy, izz = self._inertia.unbind()
            B = plant.B
            if yaw_abd_only:
                tau_y_max = B[:, 2, 5].clamp(min=0.005) * self._lim6[5]
                a_y_cap = tau_y_max / (iyy * cp.clamp(min=0.35))
                kin_w = torch.clamp(1.0 - (roll_right.abs() - 0.20) / 0.25, 0.0, 1.0)
                a_y_kin = torch.clamp(a_y, -a_y_cap, a_y_cap) * kin_w
                tau_y_cmd = iyy * (sr * a_p + cr * cp * a_y) - plant.yaw0
            else:
                a_y_kin = a_y
                tau_y_cmd = self._cap_yaw_demand(B, iyy * (sr * a_p + cr * cp * a_y) - plant.yaw0)
            alpha_x = -cr * a_p + sr * cp * a_y_kin
            alpha_z = a_r + sp * a_y_kin
            tau_p_ff = self.k_ff_pitch_aero * (plant.dMdp * pitch_off + (1.0 - w_g) * plant.dMdf * df)
            y = torch.stack([y_L, ixx * alpha_x - tau_p_ff, tau_y_cmd, izz * alpha_z - plant.roll0], dim=-1)

            trim6 = torch.stack(
                [coll_t + dp_trim, coll_t + dp_trim, coll_t - dp_trim, coll_t - dp_trim, zero, zero], dim=-1
            )
            du = self._allocate(B, y, -self._lim6 - trim6, self._lim6 - trim6, yaw_abd_only=yaw_abd_only)
            realized = torch.bmm(B, du.unsqueeze(-1)).squeeze(-1)

            cmd = torch.cat([f_cmd.unsqueeze(-1), dphi_cmd.unsqueeze(-1), trim6 + du], dim=-1)
            last_trim = torch.cat([f_cmd.unsqueeze(-1), dphi_cmd.unsqueeze(-1), trim6], dim=-1)

            a_up_real = ((1.0 - w_g) * h * df * dLdf + realized[:, 0] + pitch_off * plant.dLdp) / m
            a_fwd_real = (1.0 - w_g) * (served * c * a_fwd + (pitch_des_f - pitch_f) * dFdp / m)
            a_left_real = -roll_des / self.k_roll
            a_real = torch.stack([a_left_real, a_up_real, a_fwd_real], dim=-1)
            a_p_real = -cr * (realized[:, 1] + tau_p_ff) / ixx

            idle = (1.0 - sc).unsqueeze(-1) * dt / self.t_relax
            if enable_anti_windup:
                sat_v = (a_pd + i_v) - a_real
                pushing_sat = ((sat_v > 0.05) & (vel_err > 0.0)) | ((sat_v < -0.05) & (vel_err < 0.0))
                beyond = ((a_pd >= self._a_hi) & (vel_err > 0.0)) | ((a_pd <= self._a_lo) & (vel_err < 0.0)) | pushing_sat
                unwind_v = torch.where(sat_v * i_v > 0.0, sat_v / self.t_track * dt, torch.zeros_like(i_v))
                unwind_v = torch.where(i_v >= 0.0, torch.minimum(unwind_v, i_v), torch.maximum(unwind_v, i_v))
                d_iv = sc.unsqueeze(-1) * (self._k_vel / self.t_int * vel_err * (~beyond).float() * dt - unwind_v)
            else:
                d_iv = sc.unsqueeze(-1) * (self._k_vel / self.t_int * vel_err * dt)
            d_iv = d_iv - idle * i_v
            d_iv = d_iv - torch.stack([zero, zero, i_v[:, 2] * w_g * dt / self.t_relax], dim=-1)
            new_integ_v = torch.clamp(i_v + d_iv, -self._i_v_max, self._i_v_max)

            if enable_anti_windup:
                sat_p = (a_p_pd + i_p) - a_p_real
                pushing_p = ((sat_p > 0.5) & (e_p > 0.0)) | ((sat_p < -0.5) & (e_p < 0.0))
                beyond_p = ((a_p_pd >= self.alpha_max[0]) & (e_p > 0.0)) | ((a_p_pd <= -self.alpha_max[0]) & (e_p < 0.0)) | pushing_p
                unwind_p = torch.where(sat_p * i_p > 0.0, sat_p / self.t_track_pitch * dt, torch.zeros_like(i_p))
                unwind_p = torch.where(i_p >= 0.0, torch.minimum(unwind_p, i_p), torch.maximum(unwind_p, i_p))
                d_ip = sc * (self.kp_pitch / self.t_int_pitch * e_p * (~beyond_p).float() * dt - unwind_p)
            else:
                d_ip = sc * (self.kp_pitch / self.t_int_pitch * e_p * dt)
            d_ip = d_ip - (1.0 - sc) * dt / self.t_relax * i_p
            new_integ_p = torch.clamp(i_p + d_ip, -self.i_pitch_max, self.i_pitch_max)
            new_f_notch = torch.where(is_glide, zero, f_flap)

            return (
                cmd, last_trim, new_rx1, new_rx2, new_ry1, new_ry2,
                v_filt, is_glide, w_g, u_s, yaw_left, new_integ_v, new_integ_p, new_f_notch,
            )

        compiled, active_mode = compile_cuda_kernel(_action_kernel, force_mode=self._compile_force_mode)
        if compiled is None:
            self._use_compile = False
            self._compile_mode_active = "eager"
            return None
        self._compile_mode_active = active_mode
        self._compiled_action_kernels[key] = compiled
        return compiled

    def _compute_action_compiled_fast(
        self,
        pos: torch.Tensor,
        vel: torch.Tensor,
        quat: torch.Tensor,
        omega: torch.Tensor,
        goal: FlightGoal,
        integ_scale: Optional[torch.Tensor],
        flap_freq: Optional[torch.Tensor],
    ) -> torch.Tensor:
        b = pos.shape[0]
        dev = pos.device
        sc = torch.ones((b,), dtype=torch.float32, device=dev) if integ_scale is None else integ_scale.to(dev).reshape(-1)
        f_for_notch = self._f_notch if flap_freq is None else flap_freq.to(dev).reshape(-1)
        has_la = goal.lookahead_pos is not None
        la_pos = goal.lookahead_pos if has_la else goal.target_pos
        kernel = self._get_compiled_action_kernel(
            b, has_la, self.enable_notch, self.enable_anti_windup, self.yaw_abd_only, self.t_vel_lpf > 1e-6,
        )
        if kernel is None:
            raise RuntimeError("Compiled action kernel unavailable")
        torch.compiler.cudagraph_mark_step_begin()
        out = kernel(
            pos, vel, quat, omega,
            goal.target_pos, goal.target_vel, goal.target_yaw, goal.glide_flag, goal.use_pos_ctrl, la_pos,
            sc, f_for_notch,
            self._rate_x1, self._rate_x2, self._rate_y1, self._rate_y2,
            self._vel_filt, self._glide_latched, self._glide_w, self._sched_u,
            self._yaw_prev, self._state_fresh, self._integ_v, self._integ_pitch,
        )
        (
            cmd, last_trim, new_rx1, new_rx2, new_ry1, new_ry2,
            v_filt, is_glide, w_g, u_s, yaw_left, new_integ_v, new_integ_p, new_f_notch,
        ) = out
        if self.enable_notch:
            self._rate_x2.copy_(self._rate_x1)
            self._rate_x1.copy_(new_rx1)
            self._rate_y2.copy_(self._rate_y1)
            self._rate_y1.copy_(new_ry1)
        self._vel_filt.copy_(v_filt)
        self._glide_latched.copy_(is_glide)
        self._glide_w.copy_(w_g)
        self._sched_u.copy_(u_s)
        self._yaw_prev.copy_(yaw_left)
        self._state_fresh.fill_(False)
        self._integ_v.copy_(new_integ_v)
        self._integ_pitch.copy_(new_integ_p)
        self._f_notch.copy_(new_f_notch)
        self.last_trim.copy_(last_trim)
        return cmd.clone()

    # ------------------------------------------------------------------ main control law
    def compute_action(
        self,
        pos: torch.Tensor,
        vel: torch.Tensor,
        quat: torch.Tensor,
        omega: torch.Tensor,
        goal: FlightGoal,
        update_latch: bool = True,
        integ_scale: Optional[torch.Tensor] = None,
        state_ids: Optional[torch.Tensor] = None,
        flap_freq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute the 8-DoF physical base command (B, 8)."""
        b = pos.shape[0]
        dev = pos.device
        if state_ids is None:
            n_rows = b
        else:
            state_ids = state_ids.to(dev).reshape(-1).long()
            n_rows = max(b, int(state_ids.max().item()) + 1) if state_ids.numel() else b
        self._ensure_state(n_rows, dev)
        if (
            self._use_compile
            and state_ids is None
            and update_latch
            and dev.type == "cuda"
            and self._glide_latched.shape[0] == b
        ):
            try:
                return self._compute_action_compiled_fast(pos, vel, quat, omega, goal, integ_scale, flap_freq)
            except Exception:
                if self._compile_mode_active == "reduce-overhead":
                    self._compile_force_mode = "cudagraphs"
                    self._compiled_action_kernels.clear()
                    try:
                        return self._compute_action_compiled_fast(pos, vel, quat, omega, goal, integ_scale, flap_freq)
                    except Exception:
                        pass
                self._use_compile = False
                self._compile_mode_active = "eager"
                self._compiled_action_kernels.clear()
        rows = torch.arange(b, device=dev) if state_ids is None else state_ids
        dt, m = self.control_dt, self.cfg.mass
        mdl = self.model
        sc = torch.ones((b,), dtype=torch.float32, device=dev) if integ_scale is None else integ_scale.to(dev).reshape(-1)
        zero = torch.zeros((b,), dtype=torch.float32, device=dev)

        pitch_up, roll_right, yaw_left = quat_to_euler_yxz(quat)
        cp, sp = torch.cos(pitch_up), torch.sin(pitch_up)
        cr, sr = torch.cos(roll_right), torch.sin(roll_right)
        pr_raw, yr_raw, rr_raw = self._euler_rates_from_omega(omega, pitch_up, roll_right)
        raw_rates = torch.stack([pr_raw, yr_raw, rr_raw], dim=-1)
        f_for_notch = self._f_notch[rows] if flap_freq is None else flap_freq.to(dev).reshape(-1)
        pitch_rate, yaw_rate, roll_rate = self._filter_rates(raw_rates, rows, update_latch, f_for_notch).unbind(-1)

        # Heading frame: h_fwd = [sin yaw, 0, cos yaw], h_left = [cos yaw, 0, -sin yaw]
        cy, sy = torch.cos(yaw_left), torch.sin(yaw_left)

        def to_heading(v_w: torch.Tensor) -> torch.Tensor:
            return torch.stack([v_w[:, 0] * cy - v_w[:, 2] * sy, v_w[:, 1], v_w[:, 0] * sy + v_w[:, 2] * cy], dim=-1)

        # Light first-order filter on sensed velocity to attenuate white readout noise
        fresh = self._state_fresh[rows]
        if update_latch and self.t_vel_lpf > 1e-6:
            kv = min(1.0, dt / self.t_vel_lpf)
            v_prev = self._vel_filt[rows]
            v_filt = torch.where(fresh.unsqueeze(-1), vel, v_prev + (vel - v_prev) * kv)
            self._vel_filt[rows] = v_filt
        else:
            v_filt = vel

        # 1) Outer loop: position -> velocity -> acceleration in heading frame
        pos_err = goal.target_pos - pos
        pe_xz = torch.clamp(pos_err[:, [0, 2]], -4.5, 4.5)
        pe_y = torch.clamp(pos_err[:, 1], -3.0, 3.0)
        v_from_pos = goal.target_vel + torch.cat(
            [self.k_pos[0] * pe_xz[:, [0]], self.k_pos[1] * pe_y[:, None], self.k_pos[2] * pe_xz[:, [1]]], dim=1
        )
        use_pos = goal.use_pos_ctrl.unsqueeze(-1)
        v_des = use_pos * v_from_pos + (1.0 - use_pos) * goal.target_vel
        vel_err = to_heading(v_des - v_filt)

        # Quadratic trajectory acceleration & yaw-rate feedforward from legal preview lookahead_pos
        if goal.lookahead_pos is not None and self.k_ff_acc > 0.0:
            dt_l = self.lookahead_dt
            a_ff_w = (2.0 / (dt_l * dt_l)) * (goal.lookahead_pos - goal.target_pos - goal.target_vel * dt_l)
            a_ff_h = torch.clamp(to_heading(a_ff_w), -self.a_ff_max, self.a_ff_max) * use_pos * self.k_ff_acc
            vx_r, vz_r = goal.target_vel[:, 0], goal.target_vel[:, 2]
            ax_r, az_r = a_ff_w[:, 0], a_ff_w[:, 2]
            # Exact yaw rate d/dt atan2(vx, vz) = (vz*ax - vx*az) / (vx^2 + vz^2)
            yaw_rate_ff = torch.clamp((vz_r * ax_r - vx_r * az_r) / (vx_r * vx_r + vz_r * vz_r + 0.5), -2.5, 2.5) * goal.use_pos_ctrl
        else:
            a_ff_h = torch.zeros((b, 3), dtype=torch.float32, device=dev)
            yaw_rate_ff = zero

        a_pd = torch.clamp(self._k_vel * vel_err + a_ff_h, self._a_lo, self._a_hi)

        # Forward speed along heading & body-forward speed (for glide guard)
        u_h = torch.clamp(v_filt[:, 0] * sy + v_filt[:, 2] * cy, min=0.0)
        qw, qx, qy, qz = quat.unbind(-1)
        vb_fwd = (
            2.0 * (qx * qz - qw * qy) * v_filt[:, 0]
            + 2.0 * (qy * qz + qw * qx) * v_filt[:, 1]
            + (1.0 - 2.0 * (qx * qx + qy * qy)) * v_filt[:, 2]
        )
        u_fwd = torch.clamp(vb_fwd, min=0.0)

        # 2) Glide envelope guard: Schmitt trigger with 0.5 s sink lookahead
        y_pred = pos[:, 1] + 0.5 * torch.clamp(v_filt[:, 1], max=0.0)
        glide_req = goal.glide_flag > 0.5
        enter_glide = glide_req & (y_pred > 1.50) & (u_h > 4.9)
        exit_glide = (~glide_req) | (y_pred < 1.15) | (u_h < 4.2) | (vel_err[:, 1] > 2.4 / self.k_vel[1])
        k_blend = min(1.0, dt / self.glide_blend_tau)
        w_prev = self._glide_w[rows]
        is_glide = torch.where(self._glide_latched[rows], ~exit_glide, enter_glide)
        if update_latch:
            self._glide_latched[rows] = is_glide
            self._glide_w[rows] = w_prev + (is_glide.float() - w_prev) * k_blend
        w_g = w_prev + (is_glide.float() - w_prev) * k_blend

        # 3) Filtered actual forward airspeed schedules both trim and effectiveness consistently
        u_s_prev = self._sched_u[rows]
        if update_latch:
            u_s = torch.where(fresh, u_h, u_s_prev + (u_h - u_s_prev) * min(1.0, dt / self.t_sched))
            self._sched_u[rows] = u_s
        else:
            u_s = u_h
        c = mdl.cruise_blend(u_s)
        h = 1.0 - c
        u_seg = mdl.segment_u(u_s)
        f_bounds = mdl.freq_bounds(u_s, u_seg=u_seg)
        f_lo, f_hi = f_bounds
        f_opt = mdl.interp_u_seg(mdl.f_opt, u_seg[0], u_seg[1])
        coll_opt = mdl.interp_u_seg(mdl.coll_opt, u_seg[0], u_seg[1])
        pitch_opt = mdl.interp_u_seg(mdl.pitch_opt, u_seg[0], u_seg[1])
        sched = mdl.sample(u_s, f_opt, w_g, u_seg=u_seg, f_bounds=f_bounds)
        dLdf = sched.dLdf.clamp(min=0.02)
        dTdf = sched.dTdf.clamp(min=0.02)

        # 4) Heading-frame velocity integrator, rotated smoothly with heading changes
        i_v_stored = self._integ_v[rows]
        if update_latch:
            dyaw = torch.where(
                fresh,
                zero,
                torch.atan2(torch.sin(yaw_left - self._yaw_prev[rows]), torch.cos(yaw_left - self._yaw_prev[rows])),
            )
            self._yaw_prev[rows] = yaw_left
            self._state_fresh[rows] = False
            cd, sd = torch.cos(dyaw), torch.sin(dyaw)
            i_v = torch.stack(
                [i_v_stored[:, 0] * cd - i_v_stored[:, 2] * sd, i_v_stored[:, 1], i_v_stored[:, 0] * sd + i_v_stored[:, 2] * cd],
                dim=-1,
            )
        else:
            i_v = i_v_stored
        a_cmd = torch.clamp(a_pd + i_v, self._a_lo, self._a_hi)
        a_left, a_up, a_fwd = a_cmd.unbind(-1)

        # 5) Flap frequency: lift in hover, forward force in cruise, with collective-margin lift assist
        f_y, f_z = m * a_up, m * a_fwd
        df_dem = h * f_y / dLdf + c * f_z / dTdf
        f_max_lim = torch.minimum(f_hi, f_hi.new_tensor(self.cfg.freq_max))
        f_flap_0 = torch.clamp(f_opt + df_dem, f_lo, f_max_lim)
        # Spill excess positive lift into flap frequency before wing collective consumes attitude margin
        y_L_est = f_y - (1.0 - w_g) * h * (f_flap_0 - f_opt) * dLdf
        y_L_cap = self.coll_lift_assist_rad * sched.dLdc.clamp(min=0.5)
        df_assist = (1.0 - w_g) * torch.clamp(y_L_est - y_L_cap, min=0.0) / dLdf
        df_dem_tot = df_dem + df_assist
        # Guard against low-altitude sink when cruise braking drops flapping frequency
        f_floor = torch.where((pos[:, 1] < 1.25) & (a_up > 0.5) & (w_g < 0.5), torch.maximum(f_lo, f_opt - 0.5), f_lo)
        f_flap = torch.clamp(f_opt + df_dem_tot, f_floor, f_max_lim)
        f_cmd = torch.where(is_glide, zero, f_flap)
        df = f_flap - f_opt
        clipped = df_dem_tot.abs() > 1e-6
        served = torch.where(clipped, df / torch.where(clipped, df_dem_tot, torch.ones_like(df_dem_tot)), torch.ones_like(df_dem_tot))

        # 6) Identified trim & effectiveness at current operating point
        plant = mdl.sample(u_s, f_flap, w_g, u_seg=u_seg, f_bounds=f_bounds)
        dFdp = plant.dFdp.clamp(max=-0.3)
        coll_g, dp_t, pitch_g = mdl.lookup_trim(u_s, f_flap, u_seg=u_seg, f_bounds=f_bounds)
        pitch_fix = -plant.dTdc * (coll_opt - coll_g) / dFdp
        coll_f = h * coll_opt + c * coll_g
        pitch_f = h * (pitch_g + pitch_fix) + c * pitch_opt
        coll_t = (1.0 - w_g) * coll_f + w_g * mdl.glide_coll
        dp_trim = (1.0 - w_g) * dp_t + w_g * mdl.glide_dp
        pitch_t = (1.0 - w_g) * pitch_f + w_g * mdl.glide_pitch
        dphi_cmd = mdl.dphi_deg(u_s)

        # 7) Attitude commands & consistent lift feedforward
        pitch_des_f = torch.clamp(pitch_f + h * f_z / dFdp, self.pitch_min, self.pitch_max)
        h_margin = torch.clamp((pos[:, 1] - 1.40) / 0.80, 0.0, 1.0)
        v_deficit = torch.clamp(5.4 - u_fwd, min=0.0)
        # Altitude-airspeed scheduled glide pitch law
        glide_corr = torch.clamp(0.065 * a_up - 0.10 * v_deficit * h_margin, -0.10, 0.22)
        pitch_des_g = torch.clamp(mdl.glide_pitch + glide_corr, self.pitch_min, self.pitch_max)
        pitch_des = (1.0 - w_g) * pitch_des_f + w_g * pitch_des_g
        pitch_off = pitch_des - pitch_t
        y_L = f_y - (1.0 - w_g) * h * df * dLdf - pitch_off * plant.dLdp

        roll_des = torch.clamp(-self.k_roll * a_left, -self.roll_max, self.roll_max)
        yaw_err = torch.atan2(torch.sin(goal.target_yaw - yaw_left), torch.cos(goal.target_yaw - yaw_left))

        # 8) Inner attitude loop: cascaded rate-capped PD + bounded pitch/roll integrals + envelope barrier
        e_p = pitch_des - pitch_up
        pr_des = torch.clamp((self.kp_pitch / self.kd_pitch) * e_p, -self.pitch_rate_max, self.pitch_rate_max)
        a_p_pd = self.kd_pitch * (pr_des - pitch_rate)
        i_p = self._integ_pitch[rows]
        i_p_eff = torch.where((pitch_up > self.pitch_max) & (i_p > 0.0), zero, i_p)
        i_p_eff = torch.where((pitch_up < self.pitch_min) & (i_p_eff < 0.0), zero, i_p_eff)
        p_hi_ex = (pitch_up - self.pitch_barrier_hi).clamp(min=0.0)
        p_lo_ex = (self.pitch_barrier_lo - pitch_up).clamp(min=0.0)
        a_p_bar = (
            -(170.0 * p_hi_ex + 320.0 * p_hi_ex * p_hi_ex + 18.0 * p_hi_ex * pitch_rate.clamp(min=0.0))
            + (140.0 * p_lo_ex + 240.0 * p_lo_ex * p_lo_ex)
        )
        a_p = torch.clamp(a_p_pd + i_p_eff + a_p_bar, -self.alpha_max[0], self.alpha_max[0])

        e_r = roll_des - roll_right
        rr_des = torch.clamp((self.kp_roll / self.kd_roll) * e_r, -self.roll_rate_max, self.roll_rate_max)
        a_r_pd = self.kd_roll * (rr_des - roll_rate)
        r_ex = (roll_right.abs() - self.roll_barrier_rad).clamp(min=0.0)
        a_r_bar = -torch.sign(roll_right) * (120.0 * r_ex + 220.0 * r_ex * r_ex)
        a_r = torch.clamp(a_r_pd + a_r_bar, -self.alpha_max[1], self.alpha_max[1])
        a_y = torch.clamp(self.kp_yaw * yaw_err + self.kd_yaw * (yaw_rate_ff - yaw_rate), -self.alpha_max[2], self.alpha_max[2])

        ixx, iyy, izz = self._inertia.unbind()
        B = plant.B
        if self.yaw_abd_only:
            # Cap kinematic yaw cross-coupling in roll/pitch to realizable abd_yaw authority, and
            # taper it smoothly to zero under large bank angles so yaw never fights roll recovery
            tau_y_max = B[:, 2, 5].clamp(min=0.005) * self._lim6[5]
            a_y_cap = tau_y_max / (iyy * cp.clamp(min=0.35))
            kin_w = torch.clamp(1.0 - (roll_right.abs() - 0.20) / 0.25, 0.0, 1.0)
            a_y_kin = torch.clamp(a_y, -a_y_cap, a_y_cap) * kin_w
            tau_y_cmd = iyy * (sr * a_p + cr * cp * a_y) - plant.yaw0
        else:
            a_y_kin = a_y
            tau_y_cmd = self._cap_yaw_demand(B, iyy * (sr * a_p + cr * cp * a_y) - plant.yaw0)
        alpha_x = -cr * a_p + sr * cp * a_y_kin
        alpha_z = a_r + sp * a_y_kin
        tau_p_ff = self.k_ff_pitch_aero * (plant.dMdp * pitch_off + (1.0 - w_g) * plant.dMdf * df)
        y = torch.stack([y_L, ixx * alpha_x - tau_p_ff, tau_y_cmd, izz * alpha_z - plant.roll0], dim=-1)

        # 9) Allocation over the six servos around the identified trim
        trim6 = torch.stack(
            [coll_t + dp_trim, coll_t + dp_trim, coll_t - dp_trim, coll_t - dp_trim, zero, zero], dim=-1
        )
        du = self._allocate(B, y, -self._lim6 - trim6, self._lim6 - trim6, yaw_abd_only=self.yaw_abd_only)
        realized = torch.bmm(B, du.unsqueeze(-1)).squeeze(-1)

        cmd = torch.cat([f_cmd.unsqueeze(-1), dphi_cmd.unsqueeze(-1), trim6 + du], dim=-1)
        trim_out = torch.cat([f_cmd.unsqueeze(-1), dphi_cmd.unsqueeze(-1), trim6], dim=-1)
        self.last_trim[rows] = trim_out

        # 10) Realized axis accelerations for back-calculation anti-windup
        a_up_real = ((1.0 - w_g) * h * df * dLdf + realized[:, 0] + pitch_off * plant.dLdp) / m
        a_fwd_real = (1.0 - w_g) * (served * c * a_fwd + (pitch_des_f - pitch_f) * dFdp / m)
        a_left_real = -roll_des / self.k_roll
        a_real = torch.stack([a_left_real, a_up_real, a_fwd_real], dim=-1)
        a_p_real = -cr * (realized[:, 1] + tau_p_ff) / ixx

        self.last = dict(
            a_cmd=a_cmd, a_pd=a_pd, a_real=a_real, pitch_des_f=pitch_des_f, pitch_des=pitch_des, pitch_f=pitch_f,
            y_L=y_L, e_pitch=e_p, a_pitch=a_p, a_roll=a_r, a_yaw=a_y, airspeed=u_s, cruise=c, glide_w=w_g,
            realized=realized, demand=y,
        )
        if not update_latch:
            return cmd

        # 11) Anti-windup integrators scaled by (1 - alpha_RL) with relaxation when inactive.
        #     Conditional integration freezes when actuator saturation opposes further growth,
        #     and sign-safe back-calculation unwinds stored integral toward zero without ever
        #     driving the integral into the opposite sign when the P-term alone saturates.
        idle = (1.0 - sc).unsqueeze(-1) * dt / self.t_relax
        if self.enable_anti_windup:
            sat_v = (a_pd + i_v) - a_real
            pushing_sat = ((sat_v > 0.05) & (vel_err > 0.0)) | ((sat_v < -0.05) & (vel_err < 0.0))
            beyond = ((a_pd >= self._a_hi) & (vel_err > 0.0)) | ((a_pd <= self._a_lo) & (vel_err < 0.0)) | pushing_sat
            unwind_v = torch.where(sat_v * i_v > 0.0, sat_v / self.t_track * dt, torch.zeros_like(i_v))
            unwind_v = torch.where(i_v >= 0.0, torch.minimum(unwind_v, i_v), torch.maximum(unwind_v, i_v))
            d_iv = sc.unsqueeze(-1) * (self._k_vel / self.t_int * vel_err * (~beyond).float() * dt - unwind_v)
        else:
            d_iv = sc.unsqueeze(-1) * (self._k_vel / self.t_int * vel_err * dt)
        d_iv = d_iv - idle * i_v
        d_iv = d_iv - torch.stack([zero, zero, i_v[:, 2] * w_g * dt / self.t_relax], dim=-1)
        self._integ_v[rows] = torch.clamp(i_v + d_iv, -self._i_v_max, self._i_v_max)

        if self.enable_anti_windup:
            sat_p = (a_p_pd + i_p) - a_p_real
            pushing_p = ((sat_p > 0.5) & (e_p > 0.0)) | ((sat_p < -0.5) & (e_p < 0.0))
            beyond_p = ((a_p_pd >= self.alpha_max[0]) & (e_p > 0.0)) | ((a_p_pd <= -self.alpha_max[0]) & (e_p < 0.0)) | pushing_p
            unwind_p = torch.where(sat_p * i_p > 0.0, sat_p / self.t_track_pitch * dt, torch.zeros_like(i_p))
            unwind_p = torch.where(i_p >= 0.0, torch.minimum(unwind_p, i_p), torch.maximum(unwind_p, i_p))
            d_ip = sc * (self.kp_pitch / self.t_int_pitch * e_p * (~beyond_p).float() * dt - unwind_p)
        else:
            d_ip = sc * (self.kp_pitch / self.t_int_pitch * e_p * dt)
        d_ip = d_ip - (1.0 - sc) * dt / self.t_relax * i_p
        self._integ_pitch[rows] = torch.clamp(i_p + d_ip, -self.i_pitch_max, self.i_pitch_max)
        self._f_notch[rows] = torch.where(is_glide, zero, f_flap)
        return cmd

    def compute_stabilize_rc_action(
        self,
        quat: torch.Tensor,
        omega: torch.Tensor,
        throttle_unit: float,
        pitch_stick: float,
        roll_stick: float,
        yaw_stick: float,
        dphi_deg: float,
        glide: bool = False,
        disarmed: bool = False,
        vel: Optional[torch.Tensor] = None,
        update_latch: bool = True,
        flap_freq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Direct RC STABILIZE / GLIDE attitude controller sharing the unified sensing, notch & model tables."""
        dev = quat.device
        b = quat.shape[0]
        mdl = self.model
        self._ensure_state(b, dev)
        if disarmed:
            out = torch.zeros((b, 8), dtype=torch.float32, device=dev)
            out[:, 1] = max(0.0, min(180.0, dphi_deg))
            return out

        rows = torch.arange(b, device=dev)
        pitch_up, roll_right, yaw_left = quat_to_euler_yxz(quat)
        cp, sp = torch.cos(pitch_up), torch.sin(pitch_up)
        cr, sr = torch.cos(roll_right), torch.sin(roll_right)
        pr_raw, yr_raw, rr_raw = self._euler_rates_from_omega(omega, pitch_up, roll_right)
        raw_rates = torch.stack([pr_raw, yr_raw, rr_raw], dim=-1)

        f_cmd = torch.zeros((b,), dtype=torch.float32, device=dev) if glide else torch.full(
            (b,), max(0.0, min(self.cfg.freq_max, throttle_unit * self.cfg.freq_max)), dtype=torch.float32, device=dev
        )
        is_glide_mask = (f_cmd < 0.25) if (not glide) else torch.ones((b,), dtype=torch.bool, device=dev)
        f_for_notch = (
            torch.where(is_glide_mask, torch.zeros_like(f_cmd), f_cmd)
            if flap_freq is None
            else flap_freq.to(dev).reshape(b)
        )
        filt_rates = self._filter_rates(raw_rates, rows, update_latch, f_for_notch)
        pitch_rate, yaw_rate, roll_rate = filt_rates.unbind(-1)
        if update_latch:
            self._f_notch[rows] = torch.where(is_glide_mask, torch.zeros_like(f_cmd), f_cmd)
        if vel is None:
            u_h = torch.zeros((b,), dtype=torch.float32, device=dev)
        else:
            cy, sy = torch.cos(yaw_left), torch.sin(yaw_left)
            u_h = torch.clamp(vel[:, 0] * sy + vel[:, 2] * cy, min=0.0)
        u_seg = mdl.segment_u(u_h)
        f_bounds = mdl.freq_bounds(u_h, u_seg=u_seg)
        f_lo, f_hi = f_bounds
        coll_t, dp_trim, pitch_t = mdl.lookup_trim(
            u_h, torch.minimum(torch.maximum(f_cmd, f_lo), f_hi), u_seg=u_seg, f_bounds=f_bounds
        )
        coll_t = torch.where(is_glide_mask, torch.full_like(coll_t, mdl.glide_coll), coll_t)
        dp_trim = torch.where(is_glide_mask, torch.full_like(dp_trim, mdl.glide_dp), dp_trim)
        pitch_t = torch.where(is_glide_mask, torch.full_like(pitch_t, mdl.glide_pitch), pitch_t)
        dphi_cmd = mdl.dphi_deg(u_h) if glide else torch.full_like(f_cmd, max(0.0, min(180.0, dphi_deg)))

        pitch_des = torch.clamp(pitch_t - 0.45 * pitch_stick, self.pitch_min, self.pitch_max)
        roll_des = torch.clamp(torch.full_like(roll_right, 0.62 * roll_stick), -self.roll_max, self.roll_max)
        yaw_rate_des = 2.2 * yaw_stick

        # Cascaded rate-capped PD + envelope protection barriers (consistent with compute_action)
        e_p = pitch_des - pitch_up
        pr_des = torch.clamp((self.kp_pitch / self.kd_pitch) * e_p, -self.pitch_rate_max, self.pitch_rate_max)
        p_hi_ex = (pitch_up - self.pitch_barrier_hi).clamp(min=0.0)
        p_lo_ex = (self.pitch_barrier_lo - pitch_up).clamp(min=0.0)
        a_p_bar = (
            -(170.0 * p_hi_ex + 320.0 * p_hi_ex * p_hi_ex + 18.0 * p_hi_ex * pitch_rate.clamp(min=0.0))
            + (140.0 * p_lo_ex + 240.0 * p_lo_ex * p_lo_ex)
        )
        a_p = torch.clamp(self.kd_pitch * (pr_des - pitch_rate) + a_p_bar, -self.alpha_max[0], self.alpha_max[0])

        e_r = roll_des - roll_right
        rr_des = torch.clamp((self.kp_roll / self.kd_roll) * e_r, -self.roll_rate_max, self.roll_rate_max)
        r_ex = (roll_right.abs() - self.roll_barrier_rad).clamp(min=0.0)
        a_r_bar = -torch.sign(roll_right) * (120.0 * r_ex + 220.0 * r_ex * r_ex)
        a_r = torch.clamp(self.kd_roll * (rr_des - roll_rate) + a_r_bar, -self.alpha_max[1], self.alpha_max[1])

        # Yaw rate channel uses rate gain kd_yaw (not angle gain kp_yaw)
        a_y = torch.clamp(self.kd_yaw * (yaw_rate_des - yaw_rate), -self.alpha_max[2], self.alpha_max[2])
        ixx, iyy, izz = self._inertia.unbind()
        w_g = is_glide_mask.float()
        plant = mdl.sample(u_h, f_cmd, w_g)
        B = plant.B
        tau_p_ff = self.k_ff_pitch_aero * plant.dMdp * (pitch_des - pitch_t)
        if self.yaw_abd_only:
            tau_y_max = B[:, 2, 5].clamp(min=0.005) * self._lim6[5]
            a_y_cap = tau_y_max / (iyy * cp.clamp(min=0.35))
            kin_w = torch.clamp(1.0 - (roll_right.abs() - 0.20) / 0.25, 0.0, 1.0)
            a_y_kin = torch.clamp(a_y, -a_y_cap, a_y_cap) * kin_w
            tau_y_cmd = iyy * (sr * a_p + cr * cp * a_y) - plant.yaw0
        else:
            a_y_kin = a_y
            tau_y_cmd = self._cap_yaw_demand(B, iyy * (sr * a_p + cr * cp * a_y) - plant.yaw0)
        y = torch.stack(
            [
                torch.zeros_like(a_p),
                ixx * (-cr * a_p + sr * cp * a_y_kin) - tau_p_ff,
                tau_y_cmd,
                izz * (a_r + sp * a_y_kin) - plant.roll0,
            ],
            dim=-1,
        )
        zero = coll_t.new_zeros(b)
        trim6 = torch.stack([coll_t + dp_trim, coll_t + dp_trim, coll_t - dp_trim, coll_t - dp_trim, zero, zero], dim=-1)
        du = self._allocate(B, y, -self._lim6 - trim6, self._lim6 - trim6, yaw_abd_only=self.yaw_abd_only)
        cmd = torch.cat([f_cmd.unsqueeze(-1), dphi_cmd.unsqueeze(-1), trim6 + du], dim=-1)
        trim_out = torch.cat([f_cmd.unsqueeze(-1), dphi_cmd.unsqueeze(-1), trim6], dim=-1)
        self.last_trim[:b] = trim_out
        return cmd
