"""Classical Cascaded Geometric / PID Safety Backbone Controller for ODONATA-M200.

Provides a certifiable, interpretable baseline controller for all 4 flight regimes:
  1. Hover & Position Hold (including 3D wind gusts)
  2. Full-Envelope Speed Transition (Hover <-> Cruise <-> Glide)
  3. 3D Agile Trajectory Tracking & Coordinated Banked Turns
  4. Stall Prevention / Recovery & Basic Redundancy

Also serves as the frozen/safe base policy u_base(s) inside the Residual RL control law:
  u(t) = clip(u_base(s_t) + alpha_RL * delta_u_RL(o_{t-H:t}))

Coordinate system: Right-handed, Y-up (+X Left, +Y Up, +Z Forward).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from backend.aero.config import OdonataConfig, DEG2RAD, RAD2DEG
from backend.aero.ubet_sim import quat_to_euler_yxz, quat_to_rotmat


@dataclass
class FlightGoal:
    """Batch-vectorized target command for the dragonfly controller."""
    target_pos: torch.Tensor       # (B, 3) target world position [x, y, z]
    target_vel: torch.Tensor       # (B, 3) feedforward world velocity [vx, vy, vz]
    target_yaw: torch.Tensor       # (B,)   target yaw_left [rad]
    target_speed: torch.Tensor     # (B,)   desired forward airspeed (0 = hover, 4-7 = cruise, >7.5 = glide)
    glide_flag: torch.Tensor       # (B,)   1.0 if glide requested, else 0.0
    use_pos_ctrl: torch.Tensor     # (B,)   1.0 = track target_pos, 0.0 = track target_vel directly


class ClassicalDragonflyController:
    """Vectorized Cascaded PID + Geometric Attitude Controller + 8-DoF Tandem Mixer."""

    def __init__(self, cfg: OdonataConfig, device: str | torch.device = "cpu") -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        # Nominal hover frequency & pitch trim (matches exact Wang-2004 zero-thrust hover equilibrium)
        self.f_hover_nom = 12.6
        self.pitch_hover_nom = 0.60   # ~34.4 deg nose-up -> zero horizontal thrust in hover!
        self.pitch_cruise_nom = 0.08  # ~4.5 deg nose-up in cruise

    def compute_action(
        self,
        pos: torch.Tensor,
        vel: torch.Tensor,
        quat: torch.Tensor,
        omega: torch.Tensor,
        goal: FlightGoal,
    ) -> torch.Tensor:
        """Compute 8-DoF physical base command tensor (B, 8).

        Returns:
            cmd: (B, 8) = [f_cmd (Hz), dphi_cmd (deg), theta_FL, theta_FR, theta_HL, theta_HR (rad),
                           abd_pitch (rad), abd_yaw (rad)]
        """
        b = pos.shape[0]
        dev = pos.device

        pitch_up, roll_right, yaw_left = quat_to_euler_yxz(quat)
        R = quat_to_rotmat(quat)
        Rt = R.transpose(-1, -2)

        # 1) Outer Position -> Desired World Velocity -> Desired World Acceleration
        pos_err = goal.target_pos - pos
        # Clamp position error for safe bounded approach velocity
        pos_err_xz = torch.clamp(pos_err[:, [0, 2]], -4.0, 4.0)
        pos_err_y = torch.clamp(pos_err[:, 1], -3.0, 3.0)

        v_des_from_pos = torch.stack(
            [
                goal.target_vel[:, 0] + 1.15 * pos_err_xz[:, 0],
                goal.target_vel[:, 1] + 1.35 * pos_err_y,
                goal.target_vel[:, 2] + 1.15 * pos_err_xz[:, 1],
            ],
            dim=-1,
        )
        # Blend between position-tracking mode and velocity/cruise-tracking mode
        m_pos = goal.use_pos_ctrl.unsqueeze(-1)
        v_des = m_pos * v_des_from_pos + (1.0 - m_pos) * goal.target_vel

        vel_err_w = v_des - vel
        # Desired world acceleration (PD)
        a_des_w = torch.stack(
            [
                torch.clamp(1.85 * vel_err_w[:, 0], -6.5, 6.5),
                torch.clamp(3.20 * vel_err_w[:, 1], -8.0, 10.0),
                torch.clamp(1.85 * vel_err_w[:, 2], -6.5, 6.5),
            ],
            dim=-1,
        )

        # Express desired horizontal acceleration in yaw-aligned heading frame
        # Heading forward unit vector in XZ plane: h_fwd = [sin(yaw), 0, cos(yaw)]
        # Heading left unit vector in XZ plane:    h_left = [cos(yaw), 0, -sin(yaw)]
        cy, sy = torch.cos(yaw_left), torch.sin(yaw_left)
        a_fwd_des = a_des_w[:, 0] * sy + a_des_w[:, 2] * cy
        a_left_des = a_des_w[:, 0] * cy - a_des_w[:, 2] * sy
        a_up_des = a_des_w[:, 1]

        # Current forward body speed
        v_body = torch.bmm(Rt, vel.unsqueeze(-1)).squeeze(-1)
        u_fwd = torch.clamp(v_body[:, 2], min=0.0)
        des_spd = torch.clamp(goal.target_speed, min=0.0)

        # 2) Regime Scheduling: Hover (u ~ 0) -> Cruise (u ~ 4-7 m/s) -> Glide (f = 0)
        cruise_blend = torch.clamp((des_spd - 1.2) / 3.5, 0.0, 1.0)
        is_glide = (goal.glide_flag > 0.5) & (u_fwd > 4.2)

        # Desired pitch angle:
        #   - In hover: pitching nose-DOWN (-pitch) tilts thrust forward (+a_fwd); nose-UP (+pitch) brakes
        #   - In cruise: higher speed needs slightly less body pitch; climbing needs more nose-up pitch
        pitch_nom = (1.0 - cruise_blend) * self.pitch_hover_nom + cruise_blend * self.pitch_cruise_nom
        pitch_from_acc = (1.0 - cruise_blend) * (-0.11 * a_fwd_des) + cruise_blend * (0.045 * a_up_des)
        pitch_des = torch.clamp(pitch_nom + pitch_from_acc, -0.25, 0.92)

        # Desired roll angle:
        #   In Y-up frame: roll_right > 0 tilts left wing UP, tilting lift vector toward RIGHT (-X)!
        #   So to accelerate LEFT (+a_left_des), we bank LEFT (roll_right < 0)!
        roll_des = torch.clamp(-0.14 * a_left_des, -0.58, 0.58)

        # Desired yaw error (wrapped to [-pi, pi])
        yaw_err = torch.atan2(torch.sin(goal.target_yaw - yaw_left), torch.cos(goal.target_yaw - yaw_left))

        # 3) Inner Attitude & Rate PD Controller
        pitch_rate = -omega[:, 0]
        roll_rate = omega[:, 2]
        yaw_rate = omega[:, 1]

        u_pitch = torch.clamp(1.75 * (pitch_des - pitch_up) - 0.36 * pitch_rate, -1.0, 1.0)
        u_roll = torch.clamp(1.80 * (roll_des - roll_right) - 0.32 * roll_rate, -1.0, 1.0)
        u_yaw = torch.clamp(1.25 * yaw_err - 0.28 * yaw_rate, -1.0, 1.0)

        # 4) Collective Flapping Frequency & Forward Thrust Allocation
        # Hover needs ~12.6 Hz; forward airspeed supplies fixed-wing lift so freq drops cleanly
        f_ff_cruise = torch.clamp(self.f_hover_nom - 0.85 * u_fwd, min=3.5, max=13.0)
        f_base = (1.0 - cruise_blend) * self.f_hover_nom + cruise_blend * f_ff_cruise
        f_lift_corr = 0.72 * a_up_des + 0.55 * cruise_blend * a_fwd_des
        tilt_comp = 1.0 / torch.clamp(torch.cos(roll_right), min=0.68)
        f_cmd = torch.clamp(f_base * tilt_comp + f_lift_corr, 2.0, self.cfg.freq_max)
        # Zero frequency in glide mode!
        f_cmd = torch.where(is_glide, torch.zeros_like(f_cmd), f_cmd)

        # 5) Classical Baseline Phase Shift Schedule
        climb_boost = torch.clamp((a_up_des - 2.5) / 4.0, 0.0, 1.0)
        dphi_nom = (1.0 - cruise_blend) * 180.0 + cruise_blend * 90.0
        dphi_cmd = torch.clamp(dphi_nom * (1.0 - 0.75 * climb_boost), self.cfg.dphi_min, self.cfg.dphi_max)

        # 6) 8-DoF Tandem Wing Pitch & Abdomen Mixer (decoupled roll vs yaw!)
        coll_pitch = torch.clamp(
            0.045 + 0.035 * a_up_des * (1.0 - 0.35 * cruise_blend) + 0.035 * is_glide.float() * a_up_des,
            -0.20,
            0.28,
        )
        dp_mix = 0.28 * u_pitch
        dr_mix = 0.30 * u_roll

        theta_FL = torch.clamp(coll_pitch + dp_mix + dr_mix, -self.cfg.pitch_servo_max, self.cfg.pitch_servo_max)
        theta_FR = torch.clamp(coll_pitch + dp_mix - dr_mix, -self.cfg.pitch_servo_max, self.cfg.pitch_servo_max)
        theta_HL = torch.clamp(coll_pitch - dp_mix + dr_mix, -self.cfg.pitch_servo_max, self.cfg.pitch_servo_max)
        theta_HR = torch.clamp(coll_pitch - dp_mix - dr_mix, -self.cfg.pitch_servo_max, self.cfg.pitch_servo_max)

        # Abdomen pitch & yaw provide clean aerodynamic yaw rudder and coordinated turn assistance
        abd_pitch = torch.clamp(0.32 * u_pitch, -self.cfg.abdomen_pitch_max, self.cfg.abdomen_pitch_max)
        abd_yaw = torch.clamp(0.55 * u_yaw - 0.22 * roll_des, -self.cfg.abdomen_yaw_max, self.cfg.abdomen_yaw_max)

        return torch.stack(
            [f_cmd, dphi_cmd, theta_FL, theta_FR, theta_HL, theta_HR, abd_pitch, abd_yaw],
            dim=-1,
        )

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
    ) -> torch.Tensor:
        """Direct RC STABILIZE / GLIDE attitude controller (hobby-grade stick feel).

        Args:
            throttle_unit: [0, 1] -> collective flapping frequency 0..16.5 Hz (0 when glide/disarmed)
            pitch_stick  : [-1, +1] (+1 push forward -> nose down to accelerate; -1 pull back -> nose up)
            roll_stick   : [-1, +1] (+1 right bank, -1 left bank)
            yaw_stick    : [-1, +1] (+1 yaw left, -1 yaw right)
            dphi_deg     : [0, 180] manual fore-hind phase shift knob
        """
        dev = quat.device
        if disarmed:
            out = torch.zeros((quat.shape[0], 8), dtype=torch.float32, device=dev)
            out[:, 1] = max(0.0, min(180.0, dphi_deg))
            return out

        pitch_up, roll_right, _ = quat_to_euler_yxz(quat)
        pitch_rate = -omega[:, 0]
        roll_rate = omega[:, 2]
        yaw_rate = omega[:, 1]

        # Push forward (+pitch_stick) lowers nose from hover trim toward level/dive; pull back raises nose
        pitch_base = 0.08 if glide else 0.42
        pitch_des = torch.full_like(pitch_up, max(-0.42, min(0.85, pitch_base - 0.48 * pitch_stick)))
        roll_des = torch.full_like(roll_right, max(-0.68, min(0.68, 0.65 * roll_stick)))
        yaw_rate_des = torch.full_like(yaw_rate, 2.2 * yaw_stick)

        u_pitch = torch.clamp(1.85 * (pitch_des - pitch_up) - 0.36 * pitch_rate, -1.0, 1.0)
        u_roll = torch.clamp(1.90 * (roll_des - roll_right) - 0.32 * roll_rate, -1.0, 1.0)
        u_yaw = torch.clamp(0.65 * (yaw_rate_des - yaw_rate), -1.0, 1.0)

        f_cmd = torch.zeros_like(pitch_up) if glide else torch.full_like(
            pitch_up, max(0.0, min(self.cfg.freq_max, throttle_unit * self.cfg.freq_max))
        )
        dphi_cmd = torch.full_like(pitch_up, max(0.0, min(180.0, dphi_deg)))

        coll_pitch = torch.full_like(pitch_up, 0.08 if glide else 0.04)
        dp_mix = 0.30 * u_pitch
        dr_mix = 0.32 * u_roll

        theta_FL = torch.clamp(coll_pitch + dp_mix + dr_mix, -self.cfg.pitch_servo_max, self.cfg.pitch_servo_max)
        theta_FR = torch.clamp(coll_pitch + dp_mix - dr_mix, -self.cfg.pitch_servo_max, self.cfg.pitch_servo_max)
        theta_HL = torch.clamp(coll_pitch - dp_mix + dr_mix, -self.cfg.pitch_servo_max, self.cfg.pitch_servo_max)
        theta_HR = torch.clamp(coll_pitch - dp_mix - dr_mix, -self.cfg.pitch_servo_max, self.cfg.pitch_servo_max)

        abd_pitch = torch.clamp(0.36 * u_pitch, -self.cfg.abdomen_pitch_max, self.cfg.abdomen_pitch_max)
        abd_yaw = torch.clamp(0.58 * u_yaw - 0.18 * roll_des, -self.cfg.abdomen_yaw_max, self.cfg.abdomen_yaw_max)

        return torch.stack(
            [f_cmd, dphi_cmd, theta_FL, theta_FR, theta_HL, theta_HR, abd_pitch, abd_yaw],
            dim=-1,
        )
