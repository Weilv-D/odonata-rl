"""PyTorch GPU-Vectorized 6-DoF Unsteady Blade-Element Theory (UBET) Dragonfly Simulator.

Supports batch dimension B >= 1 (B=1 real-time API streaming, B=1024..2048 GPU RL training).
Implements:
  - Full 6-DoF rigid-body dynamics with exact quaternion integration (Y-up right-handed)
  - 4-wing unsteady blade-element aerodynamics (Berman & Wang 2007; Sane & Dickinson 2002):
      * Attached linear lift + nonlinear Leading-Edge Vortex (LEV) high-AoA polar
      * Rotational circulation lift (C_R)
      * Potential-flow added mass (m_22 = pi/4 * rho * c^2)
      * UVLM-calibrated forewing -> hindwing delayed downwash & swirl-recovery coupling
  - 8-DoF physical actuator model:
      * Brushless fore/hind crank drive with 1st-order motor lag & electronic PLL phase lock
      * 4 independent wing-root pitch servos with 1st-order lag, pure delay & fault injection
      * 2-DoF articulated 7-segment abdomen (aerodynamic tail force + CG shift)
  - 3D Dryden continuous atmospheric turbulence + discrete 1-cos gust impulses
  - Per-environment Domain Randomization (mass, aero, wake, CG, servo health/degradation)
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple
import torch

from .config import OdonataConfig, DEG2RAD, RAD2DEG


def quat_normalize(q: torch.Tensor) -> torch.Tensor:
    return q / torch.clamp(torch.linalg.norm(q, dim=-1, keepdim=True), min=1e-8)


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """Convert unit quaternion [w, x, y, z] (..., 4) to rotation matrix (..., 3, 3) (Body -> World)."""
    w, x, y, z = q.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)

    return torch.stack(
        [
            torch.stack([r00, r01, r02], dim=-1),
            torch.stack([r10, r11, r12], dim=-1),
            torch.stack([r20, r21, r22], dim=-1),
        ],
        dim=-2,
    )


def quat_to_euler_yxz(q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract (pitch_up, roll_right, yaw_left) in radians from Body->World quaternion.

    Consistent with Y-up right-handed frame (+X Left, +Y Up, +Z Forward):
      - pitch_up > 0 : nose (+Z) tilted upward (+Y)
      - roll_right > 0 : left wing (+X) tilted upward (+Y)
      - yaw_left > 0 : nose (+Z) turned toward left (+X)
    """
    R = quat_to_rotmat(q)
    # Forward axis in world: R[:, :, 2] = [r02, r12, r22]
    # pitch_up = asin(clamp(r12, -1, 1))
    pitch_up = torch.asin(torch.clamp(R[:, 1, 2], -0.99999, 0.99999))
    yaw_left = torch.atan2(R[:, 0, 2], R[:, 2, 2])
    # Left wing axis in world: R[:, :, 0]; up axis: R[:, :, 1]
    roll_right = torch.atan2(R[:, 1, 0], R[:, 1, 1])
    return pitch_up, roll_right, yaw_left


def euler_to_quat_yxz(pitch_up: torch.Tensor, roll_right: torch.Tensor, yaw_left: torch.Tensor) -> torch.Tensor:
    """Build Body->World quaternion from (pitch_up, roll_right, yaw_left) radians."""
    # Rot_Y(yaw) * Rot_X(-pitch_up) * Rot_Z(roll_right)
    hy = 0.5 * yaw_left
    hp = -0.5 * pitch_up
    hr = 0.5 * roll_right
    cy, sy = torch.cos(hy), torch.sin(hy)
    cp, sp = torch.cos(hp), torch.sin(hp)
    cr, sr = torch.cos(hr), torch.sin(hr)

    # q = q_y * q_x * q_z
    qw = cy * cp * cr + sy * sp * sr
    qx = cy * sp * cr + sy * cp * sr
    qy = sy * cp * cr - cy * sp * sr
    qz = cy * cp * sr - sy * sp * cr
    return quat_normalize(torch.stack([qw, qx, qy, qz], dim=-1))


class VectorizedDragonflySim:
    """Batch-vectorized 6-DoF Unsteady Blade-Element Dragonfly Simulator on CPU or CUDA."""

    # Action vector layout (8-DoF):
    # [0] f_cmd      : [0.0, 16.5] Hz  (0 = glide)
    # [1] dphi_cmd   : [0.0, 180.0] deg (hindwing lead angle)
    # [2] theta_FL   : [-35, +35] deg  (Front-Left wing root pitch trim)
    # [3] theta_FR   : [-35, +35] deg  (Front-Right wing root pitch trim)
    # [4] theta_HL   : [-35, +35] deg  (Hind-Left wing root pitch trim)
    # [5] theta_HR   : [-35, +35] deg  (Hind-Right wing root pitch trim)
    # [6] abd_pitch  : [-25, +25] deg  (7-segment abdomen pitch)
    # [7] abd_yaw    : [-25, +25] deg  (7-segment abdomen yaw)

    def __init__(
        self,
        cfg: OdonataConfig,
        num_envs: int = 1,
        dt: float = 0.002,
        device: str | torch.device = "cpu",
    ) -> None:
        self.cfg = cfg
        self.num_envs = num_envs
        self.dt = dt
        self.device = torch.device(device)

        # Precompute blade-element geometry tensors for all 4 wings x n_strips
        # Wing ordering: 0=FL(fore,+1), 1=FR(fore,-1), 2=HL(hind,+1), 3=HR(hind,-1)
        self.n_strips = cfg.n_strips
        _, self.mac, self.aspect_ratio = cfg.wing_area_and_mac()
        self.finite_slope = self.aspect_ratio / (self.aspect_ratio + 2.0)

        self._precompute_wing_tables()

        # Delay buffer depth for pure servo transport delay
        self.delay_steps = max(1, int(round(cfg.aero.servo_delay / dt)))
        # Fore-to-hind wake ring buffer depth (~120 ms covers hover to cruise)
        self.wake_ring_len = max(16, int(round(0.12 / dt)))

        # Allocate state tensors
        self._allocate_state()
        self.reset()

    def _precompute_wing_tables(self) -> None:
        """Precompute static blade-element tables on device (shape: [4, n_strips])."""
        ns = self.n_strips
        s_vals = [(j + 0.5) / ns for j in range(ns)]

        wing_meta = [
            (False, +1.0, self.cfg.fore),
            (False, -1.0, self.cfg.fore),
            (True, +1.0, self.cfg.hind),
            (True, -1.0, self.cfg.hind),
        ]

        r_tbl, dr_tbl, c_tbl, zqc_tbl, s_tbl = [], [], [], [], []
        side_tbl, is_hind_tbl, zm_tbl, ym_tbl, dih_tbl, amp_tbl, tip_loss_tbl = [], [], [], [], [], [], []

        for is_h, side, spec in wing_meta:
            dr = spec.half_span / ns
            r_row, dr_row, c_row, zqc_row, s_row, tl_row = [], [], [], [], [], []
            for s in s_vals:
                c = self.cfg.chord_at(s, is_h)
                z_le = self.cfg.le_offset_at(s, is_h)
                z_qc = z_le - spec.pitch_axis_frac * c
                r_row.append(s * spec.half_span)
                dr_row.append(dr)
                c_row.append(c)
                zqc_row.append(z_qc)
                s_row.append(s)
                tl_row.append(max(0.08, 1.0 - (s ** 6.0)) ** 0.45)
            r_tbl.append(r_row)
            dr_tbl.append(dr_row)
            c_tbl.append(c_row)
            zqc_tbl.append(zqc_row)
            s_tbl.append(s_row)
            tip_loss_tbl.append(tl_row)
            side_tbl.append(side)
            is_hind_tbl.append(1.0 if is_h else 0.0)
            zm_tbl.append(spec.z_mount)
            ym_tbl.append(spec.y_mount)
            dih_tbl.append(spec.base_dihedral)
            amp_tbl.append(spec.stroke_amp_nom)

        dev = self.device
        self.t_r = torch.tensor(r_tbl, dtype=torch.float32, device=dev)          # (4, ns)
        self.t_dr = torch.tensor(dr_tbl, dtype=torch.float32, device=dev)        # (4, ns)
        self.t_chord = torch.tensor(c_tbl, dtype=torch.float32, device=dev)      # (4, ns)
        self.t_darea = self.t_chord * self.t_dr                                  # (4, ns)
        self.t_zqc = torch.tensor(zqc_tbl, dtype=torch.float32, device=dev)      # (4, ns)
        self.t_s = torch.tensor(s_tbl, dtype=torch.float32, device=dev)          # (4, ns)
        self.t_tiploss = torch.tensor(tip_loss_tbl, dtype=torch.float32, device=dev)
        self.t_twist_shape = 0.20 + 0.80 * (self.t_s ** 1.05)                    # (4, ns)
        self.t_builtin_tw = (2.0 * DEG2RAD) * (1.0 - 0.5 * self.t_s)             # (4, ns)

        self.t_side = torch.tensor(side_tbl, dtype=torch.float32, device=dev).view(1, 4, 1)
        self.t_is_hind = torch.tensor(is_hind_tbl, dtype=torch.float32, device=dev).view(1, 4, 1)
        self.t_zmount = torch.tensor(zm_tbl, dtype=torch.float32, device=dev).view(1, 4, 1)
        self.t_ymount = torch.tensor(ym_tbl, dtype=torch.float32, device=dev).view(1, 4, 1)
        self.t_base_dih = torch.tensor(dih_tbl, dtype=torch.float32, device=dev).view(1, 4, 1)
        self.t_amp_nom = torch.tensor(amp_tbl, dtype=torch.float32, device=dev).view(1, 4, 1)

        self.inertia_vec = torch.tensor(self.cfg.inertia, dtype=torch.float32, device=dev)
        self.inv_inertia_vec = 1.0 / self.inertia_vec

        # Wing mass & CG radius for exact flapping inertial recoil
        self.t_wing_mass = torch.tensor(
            [self.cfg.fore.mass_per_wing, self.cfg.fore.mass_per_wing,
             self.cfg.hind.mass_per_wing, self.cfg.hind.mass_per_wing],
            dtype=torch.float32, device=dev,
        ).view(1, 4)
        self.t_wing_rcg = torch.tensor(
            [0.42 * self.cfg.fore.half_span, 0.42 * self.cfg.fore.half_span,
             0.42 * self.cfg.hind.half_span, 0.42 * self.cfg.hind.half_span],
            dtype=torch.float32, device=dev,
        ).view(1, 4)

        # Pre-allocated constant vectors to avoid per-step H2D allocations in 500 Hz physics loop
        self._axis_scale = torch.tensor([1.0, 0.65, 1.0], dtype=torch.float32, device=dev)
        self._drag_area = torch.tensor(
            [self.cfg.body_side_area, self.cfg.body_side_area * 0.9, self.cfg.body_cda],
            dtype=torch.float32, device=dev,
        )
        self._rot_damp_coeff = torch.tensor([0.0028, 0.0032, 0.0022], dtype=torch.float32, device=dev)
        self._gravity_w = torch.tensor([0.0, -self.cfg.gravity, 0.0], dtype=torch.float32, device=dev)
        self._b_idx = torch.arange(self.num_envs, dtype=torch.long, device=dev)
        self._zero_b3 = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=dev)

        # Onboard 500 Hz -> 50 Hz IMU anti-aliasing 2nd-order Butterworth LPF (fc = 12.0 Hz)
        # Attenuates 14-16.5 Hz flapping fundamental and 28-33 Hz 2nd harmonic well below 25 Hz Nyquist
        fs_imu = 1.0 / max(self.dt, 1e-5)
        fc_imu = min(12.0, 0.42 * fs_imu)
        k_bt = math.tan(math.pi * fc_imu / fs_imu)
        norm_bt = 1.0 / (1.0 + math.sqrt(2.0) * k_bt + k_bt * k_bt)
        self._lpf_b0 = k_bt * k_bt * norm_bt
        self._lpf_b1 = 2.0 * self._lpf_b0
        self._lpf_b2 = self._lpf_b0
        self._lpf_a1 = 2.0 * (k_bt * k_bt - 1.0) * norm_bt
        self._lpf_a2 = (1.0 - math.sqrt(2.0) * k_bt + k_bt * k_bt) * norm_bt

        # Coupled aerodynamics & environmental physics toggles
        self.enable_inertial_recoil: bool = True
        self.enable_ground_effect: bool = True
        self.enable_boundary_shear: bool = False
        self.enable_thermal: bool = False
        self.thermal_center = (3.5, 4.5)  # (x, z) [m]
        self.thermal_radius: float = 2.2
        self.thermal_strength: float = 2.4  # peak core updraft [m/s]

    def _allocate_state(self) -> None:
        b = self.num_envs
        dev = self.device
        self.pos = torch.zeros((b, 3), dtype=torch.float32, device=dev)
        self.vel = torch.zeros((b, 3), dtype=torch.float32, device=dev)
        self.quat = torch.zeros((b, 4), dtype=torch.float32, device=dev)
        self.omega = torch.zeros((b, 3), dtype=torch.float32, device=dev)

        self.psi_f = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.psi_h = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.sim_time = torch.zeros((b,), dtype=torch.float32, device=dev)

        # Actuator filtered states
        self.f_act = torch.full((b,), 12.0, dtype=torch.float32, device=dev)
        self.theta_act = torch.zeros((b, 4), dtype=torch.float32, device=dev)  # rad
        self.abd_act = torch.zeros((b, 2), dtype=torch.float32, device=dev)    # rad
        self.cmd_delay_buf = torch.zeros((b, self.delay_steps, 6), dtype=torch.float32, device=dev)
        self.delay_ptr = 0

        # Wake ring buffer: stores forewing left & right downwash (B, ring, 2, ns)
        self.wake_ring = torch.zeros((b, self.wake_ring_len, 2, self.n_strips), dtype=torch.float32, device=dev)
        self.wake_ptr = 0
        self._w_wake_buf = torch.zeros((b, 4, self.n_strips), dtype=torch.float32, device=dev)

        # Atmospheric wind (world frame)
        self.wind_base = torch.zeros((b, 3), dtype=torch.float32, device=dev)
        self.wind_turb = torch.zeros((b, 3), dtype=torch.float32, device=dev)
        self.wind_gust = torch.zeros((b, 3), dtype=torch.float32, device=dev)
        self.turb_sigma = torch.zeros((b,), dtype=torch.float32, device=dev)

        # Domain randomization & actuator fault parameters (privileged)
        self.mass_scale = torch.ones((b,), dtype=torch.float32, device=dev)
        self.aero_scale = torch.ones((b,), dtype=torch.float32, device=dev)
        self.wake_scale = torch.ones((b,), dtype=torch.float32, device=dev)
        self.cg_offset_z = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.servo_tau_scale = torch.ones((b,), dtype=torch.float32, device=dev)
        self.servo_health = torch.ones((b, 4), dtype=torch.float32, device=dev)
        self.servo_stuck_val = torch.zeros((b, 4), dtype=torch.float32, device=dev)

        # Latest diagnostic telemetry tensors
        self.last_lift_total = torch.full((b,), self.cfg.weight, dtype=torch.float32, device=dev)
        self.last_lift_fore = torch.full((b,), self.cfg.weight * 0.48, dtype=torch.float32, device=dev)
        self.last_lift_hind = torch.full((b,), self.cfg.weight * 0.52, dtype=torch.float32, device=dev)
        self.last_thrust = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.last_power = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.last_max_aoa_deg = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.last_stall_ratio = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.last_wake_dw = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.last_body_accel = torch.zeros((b, 3), dtype=torch.float32, device=dev)
        # 500 Hz anti-aliasing biquad LPF state for IMU gyro & accelerometer
        self.imu_omega_filt = torch.zeros((b, 3), dtype=torch.float32, device=dev)
        self.imu_accel_filt = torch.zeros((b, 3), dtype=torch.float32, device=dev)
        self._imu_w_x1 = torch.zeros((b, 3), dtype=torch.float32, device=dev)
        self._imu_w_x2 = torch.zeros((b, 3), dtype=torch.float32, device=dev)
        self._imu_w_y1 = torch.zeros((b, 3), dtype=torch.float32, device=dev)
        self._imu_w_y2 = torch.zeros((b, 3), dtype=torch.float32, device=dev)
        self._imu_a_x1 = torch.zeros((b, 3), dtype=torch.float32, device=dev)
        self._imu_a_x2 = torch.zeros((b, 3), dtype=torch.float32, device=dev)
        self._imu_a_y1 = torch.zeros((b, 3), dtype=torch.float32, device=dev)
        self._imu_a_y2 = torch.zeros((b, 3), dtype=torch.float32, device=dev)
        self.last_strip_forces = torch.zeros((b, 4, self.n_strips, 3), dtype=torch.float32, device=dev)
        self.last_strip_aoa_deg = torch.zeros((b, 4, self.n_strips), dtype=torch.float32, device=dev)
        self.last_strip_stalled = torch.zeros((b, 4, self.n_strips), dtype=torch.bool, device=dev)

        # Inertial recoil, structural load, ground-effect & 2S LiPo electrical states
        self.last_force_body = torch.zeros((b, 3), dtype=torch.float32, device=dev)
        self.last_torque_body = torch.zeros((b, 3), dtype=torch.float32, device=dev)
        self.last_recoil_y = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.last_ground_effect_pct = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.last_on_ground = torch.zeros((b,), dtype=torch.bool, device=dev)
        self.last_root_bending_nm = torch.zeros((b, 4), dtype=torch.float32, device=dev)
        self.last_root_twist_nm = torch.zeros((b, 4), dtype=torch.float32, device=dev)
        self.last_wing_bend_deg = torch.zeros((b, 4), dtype=torch.float32, device=dev)
        self.last_root_load_pct = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.last_thermal_updraft = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.last_wind_world = torch.zeros((b, 3), dtype=torch.float32, device=dev)

        # 2S 7.4V 450mAh LiPo battery + brushless ESC + motor thermal model
        self.batt_cap_mah: float = 450.0
        self.batt_soc = torch.ones((b,), dtype=torch.float32, device=dev)
        self.batt_mah_used = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.batt_voltage_v = torch.full((b,), 8.35, dtype=torch.float32, device=dev)
        self.batt_current_a = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.elec_power_w = torch.full((b,), 1.4, dtype=torch.float32, device=dev)
        self.motor_temp_c = torch.full((b,), 26.0, dtype=torch.float32, device=dev)
        self.endurance_min = torch.full((b,), 12.0, dtype=torch.float32, device=dev)

    def reset(
        self,
        env_ids: Optional[torch.Tensor] = None,
        init_pos: Optional[torch.Tensor] = None,
        init_vel: Optional[torch.Tensor] = None,
        init_pitch_rad: float = 0.08,
        init_freq: float = 12.0,
        init_dphi_deg: float = 90.0,
        randomize_domain: bool = False,
        dr_strength: float = 1.0,
    ) -> None:
        """Reset all or selected environments cleanly."""
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        n = env_ids.shape[0]
        if n == 0:
            return
        dev = self.device

        if init_pos is not None:
            self.pos[env_ids] = init_pos.to(dev)
        else:
            self.pos[env_ids] = torch.tensor([0.0, 1.5, 0.0], device=dev).expand(n, 3)

        if init_vel is not None:
            self.vel[env_ids] = init_vel.to(dev)
        else:
            self.vel[env_ids] = 0.0

        pitch_t = torch.full((n,), init_pitch_rad, device=dev)
        roll_t = torch.zeros((n,), device=dev)
        yaw_t = torch.zeros((n,), device=dev)
        self.quat[env_ids] = euler_to_quat_yxz(pitch_t, roll_t, yaw_t)
        self.omega[env_ids] = 0.0

        self.psi_f[env_ids] = 0.0
        self.psi_h[env_ids] = init_dphi_deg * DEG2RAD
        self.sim_time[env_ids] = 0.0

        self.f_act[env_ids] = init_freq
        self.theta_act[env_ids] = 0.0
        self.abd_act[env_ids] = 0.0
        self.cmd_delay_buf[env_ids] = 0.0
        self.wake_ring[env_ids] = 0.0

        self.wind_base[env_ids] = 0.0
        self.wind_turb[env_ids] = 0.0
        self.wind_gust[env_ids] = 0.0
        self.turb_sigma[env_ids] = 0.0

        if randomize_domain and dr_strength > 0.0:
            s = dr_strength
            self.mass_scale[env_ids] = 1.0 + (torch.rand(n, device=dev) * 2.0 - 1.0) * 0.10 * s
            self.aero_scale[env_ids] = 1.0 + (torch.rand(n, device=dev) * 2.0 - 1.0) * 0.15 * s
            self.wake_scale[env_ids] = 1.0 + (torch.rand(n, device=dev) * 2.0 - 1.0) * 0.22 * s
            self.cg_offset_z[env_ids] = (torch.rand(n, device=dev) * 2.0 - 1.0) * 0.007 * s
            self.servo_tau_scale[env_ids] = 1.0 + (torch.rand(n, device=dev) * 2.0 - 1.0) * 0.25 * s
        else:
            self.mass_scale[env_ids] = 1.0
            self.aero_scale[env_ids] = 1.0
            self.wake_scale[env_ids] = 1.0
            self.cg_offset_z[env_ids] = 0.0
            self.servo_tau_scale[env_ids] = 1.0

        self.servo_health[env_ids] = 1.0
        self.servo_stuck_val[env_ids] = 0.0
        self.last_lift_total[env_ids] = self.cfg.weight
        self.last_lift_fore[env_ids] = self.cfg.weight * 0.48
        self.last_lift_hind[env_ids] = self.cfg.weight * 0.52
        self.last_thrust[env_ids] = 0.0
        self.last_power[env_ids] = 0.0
        self.last_max_aoa_deg[env_ids] = 0.0
        self.last_stall_ratio[env_ids] = 0.0
        self.last_wake_dw[env_ids] = 0.0
        self.last_body_accel[env_ids] = 0.0
        self.imu_omega_filt[env_ids] = 0.0
        self._imu_w_x1[env_ids] = 0.0
        self._imu_w_x2[env_ids] = 0.0
        self._imu_w_y1[env_ids] = 0.0
        self._imu_w_y2[env_ids] = 0.0
        # Initialize accelerometer filter to steady gravity specific force in initial body frame
        R0 = quat_to_rotmat(self.quat[env_ids])
        g0_body = R0[:, 1, :] * self.cfg.gravity
        self.imu_accel_filt[env_ids] = g0_body
        self._imu_a_x1[env_ids] = g0_body
        self._imu_a_x2[env_ids] = g0_body
        self._imu_a_y1[env_ids] = g0_body
        self._imu_a_y2[env_ids] = g0_body
        self.last_strip_forces[env_ids] = 0.0
        self.last_strip_aoa_deg[env_ids] = 0.0
        self.last_strip_stalled[env_ids] = False
        self.last_force_body[env_ids] = 0.0
        self.last_torque_body[env_ids] = 0.0
        self.last_recoil_y[env_ids] = 0.0
        self.last_ground_effect_pct[env_ids] = 0.0
        self.last_on_ground[env_ids] = False
        self.last_root_bending_nm[env_ids] = 0.0
        self.last_root_twist_nm[env_ids] = 0.0
        self.last_wing_bend_deg[env_ids] = 0.0
        self.last_root_load_pct[env_ids] = 0.0
        self.last_thermal_updraft[env_ids] = 0.0
        self.last_wind_world[env_ids] = 0.0
        self.batt_soc[env_ids] = 1.0
        self.batt_mah_used[env_ids] = 0.0
        self.batt_voltage_v[env_ids] = 8.35
        self.batt_current_a[env_ids] = 0.0
        self.elec_power_w[env_ids] = 1.4
        self.motor_temp_c[env_ids] = 26.0
        self.endurance_min[env_ids] = 12.0

    def set_wind(
        self,
        wind_base: Optional[torch.Tensor] = None,
        turb_sigma: Optional[torch.Tensor] = None,
        wind_gust: Optional[torch.Tensor] = None,
        env_ids: Optional[torch.Tensor] = None,
    ) -> None:
        idx = slice(None) if env_ids is None else env_ids
        if wind_base is not None:
            self.wind_base[idx] = wind_base.to(self.device)
        if turb_sigma is not None:
            self.turb_sigma[idx] = turb_sigma.to(self.device)
        if wind_gust is not None:
            self.wind_gust[idx] = wind_gust.to(self.device)

    def inject_servo_fault(
        self,
        wing_idx: int,
        health: float = 0.35,
        stuck_deg: float = 0.0,
        env_ids: Optional[torch.Tensor] = None,
    ) -> None:
        """Inject partial loss of effectiveness or stuck servo fault on wing_idx in {0..3}."""
        idx = slice(None) if env_ids is None else env_ids
        self.servo_health[idx, wing_idx] = health
        self.servo_stuck_val[idx, wing_idx] = stuck_deg * DEG2RAD

    def _update_wind_dryden(self) -> torch.Tensor:
        """Update 1st-order Dryden atmospheric turbulence filter and return total world wind."""
        # Dryden correlation length L_u ~ 4.0 m -> tau_turb = L_u / max(2.0, |v|)
        v_speed = torch.clamp(torch.linalg.norm(self.vel, dim=-1, keepdim=True), min=2.0)
        tau_t = 4.0 / v_speed
        alpha = torch.exp(-self.dt / tau_t)
        noise = torch.randn_like(self.wind_turb)
        sigma = self.turb_sigma.unsqueeze(-1)
        # Vertical turbulence typically 0.65x horizontal
        self.wind_turb = alpha * self.wind_turb + torch.sqrt(torch.clamp(1.0 - alpha * alpha, min=0.0)) * sigma * self._axis_scale * noise
        return self.wind_base + self.wind_turb + self.wind_gust

    @torch.no_grad()
    def step(self, cmd: torch.Tensor, free_flight: bool = True) -> Dict[str, torch.Tensor]:
        """Advance physics by one substep dt.

        Args:
            cmd: (B, 8) physical command tensor:
                 [f_cmd (Hz), dphi_cmd (deg), theta_FL..HR (rad), abd_pitch (rad), abd_yaw (rad)]
            free_flight: if False, keeps fuselage tethered in virtual wind-tunnel mode
                         (used for bench calibration / wind-tunnel inspection).
        """
        dt = self.dt
        cfg = self.cfg
        ac = cfg.aero
        b = self.num_envs

        # 1) Clamp physical actuator commands
        f_cmd = torch.clamp(cmd[:, 0], cfg.freq_min, cfg.freq_max)
        dphi_cmd_rad = torch.clamp(cmd[:, 1], cfg.dphi_min, cfg.dphi_max) * DEG2RAD
        theta_cmd = torch.clamp(cmd[:, 2:6], -cfg.pitch_servo_max, cfg.pitch_servo_max)
        abd_cmd = torch.stack(
            [
                torch.clamp(cmd[:, 6], -cfg.abdomen_pitch_max, cfg.abdomen_pitch_max),
                torch.clamp(cmd[:, 7], -cfg.abdomen_yaw_max, cfg.abdomen_yaw_max),
            ],
            dim=-1,
        )

        # 2) Pure transport delay + 1st-order actuator lag + fault mask
        delayed_6 = self.cmd_delay_buf[:, self.delay_ptr, :].clone()
        self.cmd_delay_buf[:, self.delay_ptr, 0:4] = theta_cmd
        self.cmd_delay_buf[:, self.delay_ptr, 4:6] = abd_cmd
        self.delay_ptr = (self.delay_ptr + 1) % self.delay_steps

        # Apply servo health/degradation: effective target = health * cmd + (1 - health) * stuck_val
        eff_theta_cmd = self.servo_health * delayed_6[:, 0:4] + (1.0 - self.servo_health) * self.servo_stuck_val
        eff_abd_cmd = delayed_6[:, 4:6]

        k_motor = 1.0 - math.exp(-dt / max(ac.motor_tau, 1e-4))
        self.f_act = self.f_act + (f_cmd - self.f_act) * k_motor

        tau_servo = torch.clamp(ac.servo_tau * self.servo_tau_scale, min=0.005).unsqueeze(-1)
        k_servo = 1.0 - torch.exp(-dt / tau_servo)
        self.theta_act = self.theta_act + (eff_theta_cmd - self.theta_act) * k_servo
        self.abd_act = self.abd_act + (eff_abd_cmd - self.abd_act) * k_servo

        # 3) Brushless crank phases + Electronic PLL phase tracking
        omega_base = 2.0 * math.pi * self.f_act
        phase_err = torch.atan2(
            torch.sin(dphi_cmd_rad - (self.psi_h - self.psi_f)),
            torch.cos(dphi_cmd_rad - (self.psi_h - self.psi_f)),
        )
        # PLL adjusts hindwing crank speed smoothly when flapping is active
        active_mask = (self.f_act > 0.25).float()
        omega_f = omega_base
        omega_h = torch.clamp(omega_base + active_mask * ac.pll_gain * phase_err, min=0.0, max=2.0 * math.pi * (cfg.freq_max + 2.5))

        self.psi_f = torch.remainder(self.psi_f + omega_f * dt, 2.0 * math.pi)
        self.psi_h = torch.remainder(self.psi_h + omega_h * dt, 2.0 * math.pi)
        self.sim_time = self.sim_time + dt

        # Instantaneous realized phase difference in [0, 180] deg
        dphi_actual_rad = torch.remainder(self.psi_h - self.psi_f, 2.0 * math.pi)
        dphi_sym_deg = torch.where(
            dphi_actual_rad > math.pi,
            (2.0 * math.pi - dphi_actual_rad) * RAD2DEG,
            dphi_actual_rad * RAD2DEG,
        )

        # 4) Spatial 3D Wind (Dryden Turbulence + Boundary-Layer Shear + Optional Thermal Column)
        wind_w = self._update_wind_dryden()
        if self.enable_boundary_shear:
            h_ref = torch.clamp(self.pos[:, 1], 0.25, 12.0)
            shear_fac = (h_ref / 2.0).pow(0.15).unsqueeze(-1)
            wind_w = self.wind_base * shear_fac + self.wind_turb + self.wind_gust

        thermal_w = torch.zeros(b, dtype=torch.float32, device=self.device)
        if self.enable_thermal:
            dx = self.pos[:, 0] - self.thermal_center[0]
            dz = self.pos[:, 2] - self.thermal_center[1]
            r2 = dx * dx + dz * dz
            alt_env = torch.clamp(self.pos[:, 1] / 1.0, 0.0, 1.0) * torch.clamp((10.5 - self.pos[:, 1]) / 1.5, 0.0, 1.0)
            thermal_w = self.thermal_strength * torch.exp(-r2 / (self.thermal_radius ** 2)) * alt_env
            wind_w = wind_w.clone()
            wind_w[:, 1] = wind_w[:, 1] + thermal_w
        self.last_thermal_updraft = thermal_w
        self.last_wind_world = wind_w

        R = quat_to_rotmat(self.quat)               # (B, 3, 3) Body -> World
        Rt = R.transpose(-1, -2)                    # World -> Body
        v_air_world = wind_w - self.vel             # Air velocity relative to CG in world
        v_air_body = torch.bmm(Rt, v_air_world.unsqueeze(-1)).squeeze(-1)  # (B, 3)

        # 5) 4-Wing Unsteady Blade-Element Aerodynamics (32 strips vectorized!)
        # Wing phases & angular rates: shape (B, 4, 1)
        psi_w = torch.stack([self.psi_f, self.psi_f, self.psi_h, self.psi_h], dim=-1).unsqueeze(-1)
        wdot_w = torch.stack([omega_f, omega_f, omega_h, omega_h], dim=-1).unsqueeze(-1)

        # Smooth amplitude ramp when transitioning to/from 0 Hz glide
        # Coupled wing-root servo amplitude + pitch linkage (BionicOpter mechanism):
        # hover relies primarily on stroke-amplitude modulation (clean world-vertical force
        # without post-60 deg drag inversion); cruise transitions to full chordwise pitch trim.
        u_fwd_for_feath = torch.clamp(-v_air_body[:, 2], min=0.0)
        cruise_w = 1.0 - torch.exp(-u_fwd_for_feath / 2.2)
        amp_scale = torch.clamp(self.f_act / 2.2, 0.0, 1.0).view(b, 1, 1)
        amp_gain = (1.10 - 0.45 * cruise_w).view(b, 1)
        amp_mod = torch.clamp(1.0 + amp_gain * self.theta_act, 0.48, 1.55).unsqueeze(-1)
        amp_eff = self.t_amp_nom * amp_scale * amp_mod  # (B, 4, 1)

        cos_psi = torch.cos(psi_w)
        sin_psi = torch.sin(psi_w)

        beta = self.t_base_dih + amp_eff * cos_psi
        beta_dot = -amp_eff * wdot_w * sin_psi
        beta_ddot = -amp_eff * (wdot_w * wdot_w) * cos_psi

        cos_b = torch.cos(beta)
        sin_b = torch.sin(beta)
        cos_g = math.cos(cfg.stroke_plane_cant)
        sin_g = math.sin(cfg.stroke_plane_cant)

        # Strip coordinates in body frame: (B, 4, ns)
        r = self.t_r.unsqueeze(0)
        px = self.t_side * (cfg.root_x + r * cos_b)
        py = self.t_ymount + r * sin_b * cos_g
        pz = self.t_zmount - r * sin_b * sin_g + self.t_zqc.unsqueeze(0)

        # Strip flapping linear velocity & acceleration in body frame
        vx_fl = -self.t_side * r * sin_b * beta_dot
        vy_fl = r * cos_b * cos_g * beta_dot
        vz_fl = -r * cos_b * sin_g * beta_dot

        ay_fl = r * cos_g * (cos_b * beta_ddot - sin_b * beta_dot * beta_dot)
        az_fl = -r * sin_g * (cos_b * beta_ddot - sin_b * beta_dot * beta_dot)

        # Local wing pitch angle (rigid wing-root pitch servo + Wang 2004 hover-to-cruise feathering):
        #   - Cruise (U_fwd >= 4 m/s): symmetric pronation (-26 deg) on downstroke, supination (+26 deg) on upstroke
        #   - Hover (U_fwd -> 0): downstroke stays nearly horizontal (high AoA ~65 deg so upward-aft drag
        #     balances forward LEV lift, Wang 2004 JEB), while upstroke rotates the root spar ~112 deg
        #     so the wing slices edgewise (alpha ~ -8 deg) along the inclined stroke plane (phi_up ~ -122 deg).
        freq_ratio = torch.clamp(self.f_act / cfg.feather_freq_ref, 0.0, 1.15)
        hover_act = torch.clamp(self.f_act / 8.0, 0.0, 1.0)
        pron_amp = (cfg.feather_amp_nom * freq_ratio * cruise_w).view(b, 1, 1)
        sup_amp = (
            (cfg.feather_amp_nom * freq_ratio + (86.0 * DEG2RAD) * (1.0 - cruise_w) * hover_act)
        ).view(b, 1, 1)

        down_mask = torch.clamp(sin_psi, min=0.0)   # >0 during downstroke (beta_dot < 0)
        up_mask = torch.clamp(-sin_psi, min=0.0)    # >0 during upstroke   (beta_dot > 0)
        down_deriv = torch.where(sin_psi >= 0.0, cos_psi, torch.zeros_like(cos_psi))
        up_deriv = torch.where(sin_psi < 0.0, -cos_psi, torch.zeros_like(cos_psi))

        # Rigid root-servo rotation (0.88) + mild passive aeroelastic spanwise twist (0.12*s)
        # In hover, attenuate direct chord bias so stroke-amplitude modulation avoids post-60 deg drag inversion
        theta_pitch_eff = self.theta_act * (0.22 + 0.78 * cruise_w).view(b, 1)
        rigid_tw = 0.88 + 0.12 * self.t_s.unsqueeze(0)
        theta_loc = (
            theta_pitch_eff.unsqueeze(-1)
            + self.t_builtin_tw.unsqueeze(0)
            + (-pron_amp * down_mask + sup_amp * up_mask) * rigid_tw
        )
        theta_dot = torch.clamp((-pron_amp * down_deriv + sup_amp * up_deriv) * rigid_tw * wdot_w, -45.0, 45.0)
        theta_ddot = torch.clamp((0.35 * (pron_amp + sup_amp) * sin_psi) * rigid_tw * (wdot_w * wdot_w), -400.0, 400.0)

        # Body rotation velocity at strip: omega_b x r_strip
        wx = self.omega[:, 0].view(b, 1, 1)
        wy = self.omega[:, 1].view(b, 1, 1)
        wz = self.omega[:, 2].view(b, 1, 1)
        cg_z = (self.cg_offset_z - cfg.abdomen_cg_shift * torch.sin(self.abd_act[:, 0])).view(b, 1, 1)
        rx, ry, rz = px, py, pz - cg_z

        vx_rot = wy * rz - wz * ry
        vy_rot = wz * rx - wx * rz
        vz_rot = wx * ry - wy * rx

        # Sample delayed forewing downwash for hindwings (tau_conv = tandem_gap / U_conv)
        u_fwd = torch.clamp(-v_air_body[:, 2], min=0.0)
        v_hover_ind = math.sqrt(cfg.weight / (2.0 * cfg.rho * 0.22))
        u_conv = torch.clamp(u_fwd + 0.65 * v_hover_ind, min=1.2, max=16.0)
        delay_idx = torch.clamp(torch.round((cfg.tandem_gap / u_conv) / dt).long(), 1, self.wake_ring_len - 1)
        read_slot = (self.wake_ptr - delay_idx) % self.wake_ring_len  # (B,)
        delayed_fore_dw = self.wake_ring[self._b_idx, read_slot]  # (B, 2, ns) -> [HL_src(FL), HR_src(FR)]

        w_wake = self._w_wake_buf
        dw_gain = (ac.wake_downwash_gain * self.wake_scale).view(b, 1, 1)
        w_wake[:, 2:4, :] = torch.clamp(delayed_fore_dw * dw_gain, -3.5, 3.5)

        # Total relative air velocity at each strip in body frame
        vrel_x = v_air_body[:, 0].view(b, 1, 1) - vx_rot - vx_fl
        vrel_y = v_air_body[:, 1].view(b, 1, 1) - vy_rot - vy_fl - w_wake
        vrel_z = v_air_body[:, 2].view(b, 1, 1) - vz_rot - vz_fl

        # Resolve into chordwise cross-section plane perpendicular to wing span
        u_in = -vrel_z
        w_up = vrel_y * cos_b - self.t_side * vrel_x * sin_b
        v_rel_sq = u_in * u_in + w_up * w_up + 1e-6
        v_rel = torch.sqrt(v_rel_sq)
        phi_in = torch.atan2(w_up, u_in)

        alpha_raw = theta_loc + phi_in
        alpha_eff = torch.atan2(torch.sin(alpha_raw), torch.cos(alpha_raw))

        # Berman & Wang / Sane & Dickinson translational + LEV nonlinear polar
        a_zero = alpha_eff - ac.alpha_zero_lift
        cl_att = 2.0 * math.pi * self.finite_slope * ac.cl_slope_factor * torch.sin(a_zero)
        cd_att = ac.cd0 + (cl_att * cl_att) / (math.pi * self.aspect_ratio * 0.84)

        cl_lev = ac.ct_lev * torch.sin(2.0 * alpha_eff)
        cd_lev = ac.cd0 + ac.cd_max * (torch.sin(alpha_eff) ** 2)

        w_stall = torch.sigmoid((torch.abs(alpha_eff) - ac.stall_angle) / ac.stall_smoothness)
        cl = (1.0 - w_stall) * cl_att + w_stall * cl_lev
        cd = (1.0 - w_stall) * cd_att + w_stall * cd_lev

        # UVLM-calibrated tandem phase effects (Usherwood & Lehmann swirl recovery + in-phase boost)
        swirl_env = torch.exp(-0.5 * ((dphi_sym_deg - ac.optimal_phase_deg) / max(ac.phase_bandwidth_deg, 10.0)) ** 2)
        inphase_env = torch.exp(-0.5 * (dphi_sym_deg / 32.0) ** 2)
        swirl_drag_mult = 1.0 - (ac.swirl_recovery_gain * swirl_env * active_mask).view(b, 1, 1) * self.t_is_hind
        inphase_lift_mult = 1.0 + (ac.inphase_lift_boost * inphase_env * active_mask).view(b, 1, 1)

        aero_mult = self.aero_scale.view(b, 1, 1)
        q_loc = 0.5 * cfg.rho * v_rel_sq
        d_area = self.t_darea.unsqueeze(0)
        chord = self.t_chord.unsqueeze(0)
        dr = self.t_dr.unsqueeze(0)
        tip_loss = self.t_tiploss.unsqueeze(0)

        dL_trans = q_loc * d_area * cl * tip_loss * inphase_lift_mult * aero_mult
        dD_trans = q_loc * d_area * cd * swirl_drag_mult * aero_mult

        # Cheeseman-Bennett mirror-vortex Ground Effect cushion when h < 1.5 * wingspan
        if self.enable_ground_effect and free_flight:
            h_agl = torch.clamp(self.pos[:, 1] - 0.12, min=0.04)
            ge_ratio = 4.0 * h_agl / cfg.total_wingspan
            k_ge = 1.0 + 0.24 / (1.0 + ge_ratio * ge_ratio)
            dL_trans = dL_trans * k_ge.view(b, 1, 1)
            self.last_ground_effect_pct = (k_ge - 1.0) * 100.0
        else:
            self.last_ground_effect_pct.zero_()

        # Rotational circulation lift (Sane & Dickinson 2002)
        u_sign = torch.tanh(u_in / 0.6)
        dF_rot = cfg.rho * ac.c_rot * (chord * chord) * v_rel * theta_dot * dr * u_sign * tip_loss * aero_mult

        # Potential-flow added mass normal to chord (Berman & Wang 2007: m_22 = pi/4 * rho * c^2)
        a_strip_n = (ay_fl * cos_b) * torch.cos(theta_loc) - az_fl * torch.sin(theta_loc) + 0.25 * chord * theta_ddot
        dF_am = -ac.added_mass_scale * (0.25 * math.pi * cfg.rho) * (chord * chord) * a_strip_n * dr
        # Clamp extreme numerical spikes during step transients
        dF_am = torch.clamp(dF_am, -1.5, 1.5)
        dF_rot = torch.clamp(dF_rot, -1.5, 1.5)

        # Project translational + unsteady forces to wing-normal and forward (+Z)
        cos_phi, sin_phi = torch.cos(phi_in), torch.sin(phi_in)
        cos_th, sin_th = torch.cos(theta_loc), torch.sin(theta_loc)

        dF_n = dL_trans * cos_phi + dD_trans * sin_phi + (dF_rot + dF_am) * cos_th
        dF_z = dL_trans * sin_phi - dD_trans * cos_phi - (dF_rot + dF_am) * sin_th

        # Convert to Body-Frame 3D force vector per strip
        dF_x = -self.t_side * dF_n * sin_b
        dF_y = dF_n * cos_b

        # Structural wing-root bending & torsional hinge moments + aeroelastic tip bend angle
        root_bend = (r * dF_n).sum(dim=-1)                       # (B, 4) [N*m]
        root_twist = (0.12 * chord * dF_n).sum(dim=-1)           # (B, 4) [N*m]
        self.last_root_bending_nm = root_bend
        self.last_root_twist_nm = root_twist
        # Carbon spar flexural stiffness ~0.032 N*m/deg -> smooth clamped elastic flex
        self.last_wing_bend_deg = torch.clamp(root_bend / 0.032, -16.0, 16.0)
        self.last_root_load_pct = torch.clamp(torch.abs(root_bend).amax(dim=-1) / 0.45 * 100.0, 0.0, 180.0)

        # 4-Wing Flapping Inertial Recoil on Thorax (Newton 3rd law: F_recoil = -sum(m_w * a_cg))
        # At dPhi=180 deg, fore & hind vertical inertial recoil cancel naturally!
        if self.enable_inertial_recoil:
            b_w = beta.squeeze(-1)        # (B, 4)
            bd_w = beta_dot.squeeze(-1)
            bdd_w = beta_ddot.squeeze(-1)
            cb_w, sb_w = torch.cos(b_w), torch.sin(b_w)
            side_w = self.t_side.squeeze(-1)
            rcg = self.t_wing_rcg
            mw = self.t_wing_mass
            ax_cg = -side_w * rcg * (sb_w * bdd_w + cb_w * bd_w * bd_w)
            ay_cg = rcg * cos_g * (cb_w * bdd_w - sb_w * bd_w * bd_w)
            az_cg = -rcg * sin_g * (cb_w * bdd_w - sb_w * bd_w * bd_w)
            # Clamp extreme transient spikes during abrupt step changes
            fx_rec = torch.clamp(-(mw * ax_cg).sum(dim=-1), -1.8, 1.8)
            fy_rec = torch.clamp(-(mw * ay_cg).sum(dim=-1), -2.5, 2.5)
            fz_rec = torch.clamp(-(mw * az_cg).sum(dim=-1), -1.8, 1.8)
            F_recoil_b = torch.stack([fx_rec, fy_rec, fz_rec], dim=-1)
            # Pitching inertial recoil torque about thorax CG: tau_x = -sum(z_m * (-m_w * ay_cg))
            zm_w = self.t_zmount.squeeze(-1)
            tau_rec_x = torch.clamp((zm_w * mw * ay_cg).sum(dim=-1), -0.18, 0.18)
            tau_recoil_b = torch.stack([tau_rec_x, torch.zeros_like(tau_rec_x), torch.zeros_like(tau_rec_x)], dim=-1)
            self.last_recoil_y = fy_rec
        else:
            F_recoil_b = self._zero_b3
            tau_recoil_b = self._zero_b3
            self.last_recoil_y.zero_()

        # Record forewing induced downwash into wake ring buffer for hindwings
        fore_dFy = dF_y[:, 0:2, :]
        fore_vrel = torch.clamp(v_rel[:, 0:2, :], min=1.5)
        fore_darea = d_area[:, 0:2, :]
        w_ind_fore = torch.clamp(fore_dFy / (2.0 * cfg.rho * fore_darea * fore_vrel), -4.0, 4.0)
        self.wake_ring[:, self.wake_ptr, :, :] = w_ind_fore
        self.wake_ptr = (self.wake_ptr + 1) % self.wake_ring_len

        # Aerodynamic torque about CG: r_rel x dF
        tau_x = ry * dF_z - rz * dF_y
        tau_y = rz * dF_x - rx * dF_z
        tau_z = rx * dF_y - ry * dF_x

        # Instantaneous aerodynamic mechanical power driven by wing flapping
        dP_strip = torch.clamp(-(dF_x * vx_fl + dF_y * vy_fl + dF_z * vz_fl), min=0.0)
        # Add minor rotational viscous power term
        dP_strip = dP_strip + torch.abs(dF_rot * 0.25 * chord * theta_dot)

        F_wings_b = torch.stack([dF_x.sum(dim=(1, 2)), dF_y.sum(dim=(1, 2)), dF_z.sum(dim=(1, 2))], dim=-1)
        tau_wings_b = torch.stack([tau_x.sum(dim=(1, 2)), tau_y.sum(dim=(1, 2)), tau_z.sum(dim=(1, 2))], dim=-1)

        # 6) Fuselage parasitic drag + Articulated 7-segment abdomen tail aerodynamics
        v_air_mag = torch.sqrt(torch.sum(v_air_body * v_air_body, dim=-1, keepdim=True) + 1e-6)
        # Anisotropic fuselage drag (streamlined in Z, bluffer in X/Y)
        F_body_drag = 0.5 * cfg.rho * v_air_mag * v_air_body * self._drag_area

        # Abdomen effective airflow includes fuselage airspeed, flapping downwash slipstream, and -omega x r_tail
        mean_dw = torch.clamp(w_ind_fore.mean(dim=(1, 2)), -2.0, 4.0)
        v_slip = 1.35 * v_hover_ind * hover_act
        v_tail_z = -v_air_body[:, 2] + v_slip  # forward airspeed + wing-wake slipstream across abdomen
        v_tail_y = v_air_body[:, 1] - 0.35 * mean_dw - self.omega[:, 0] * cfg.abdomen_arm
        v_tail_x = v_air_body[:, 0] + self.omega[:, 1] * cfg.abdomen_arm
        v_tail_eff = torch.sqrt(v_tail_z * v_tail_z + v_tail_y * v_tail_y + v_tail_x * v_tail_x + 0.6)

        q_tail = 0.5 * cfg.rho * v_tail_eff * v_tail_eff * cfg.abdomen_area
        # Abdomen pitch > 0 deflects tail UP -> downward tail force -> NOSE UP pitch moment (-tau_x)
        alpha_tail_p = torch.clamp(torch.atan2(v_tail_y, torch.clamp(v_tail_z, min=0.5)) - self.abd_act[:, 0], -0.7, 0.7)
        alpha_tail_y = torch.clamp(torch.atan2(v_tail_x, torch.clamp(v_tail_z, min=0.5)) - self.abd_act[:, 1], -0.7, 0.7)
        F_tail_y = q_tail * 2.4 * alpha_tail_p
        F_tail_x = q_tail * 2.8 * alpha_tail_y
        F_tail_b = torch.stack([F_tail_x, F_tail_y, torch.zeros_like(F_tail_y)], dim=-1)

        # Tail moment at z = -abdomen_arm: tau_x = -(-arm)*F_y = +arm*F_y; tau_y = (-arm)*F_x
        # Check sign: abd_pitch > 0 -> alpha_tail_p < 0 -> F_tail_y < 0 -> tau_x < 0 (NOSE UP!) Exact!
        tau_tail_b = torch.stack(
            [
                cfg.abdomen_arm * F_tail_y,
                -cfg.abdomen_arm * F_tail_x,
                torch.zeros_like(F_tail_y),
            ],
            dim=-1,
        )

        # Mild natural aerodynamic rotational damping from fuselage/legs/wings
        rot_damp = -self._rot_damp_coeff * self.omega

        F_total_b = F_wings_b + F_body_drag + F_tail_b + F_recoil_b
        tau_total_b = tau_wings_b + tau_tail_b + rot_damp + tau_recoil_b
        self.last_force_body = F_total_b
        self.last_torque_body = tau_total_b

        # 7) 6-DoF Rigid-Body Integration + Spring-Damper Landing Gear Contact
        mass_eff = (cfg.mass * self.mass_scale).unsqueeze(-1)
        F_total_w = torch.bmm(R, F_total_b.unsqueeze(-1)).squeeze(-1)

        # Spring-damper landing legs contact & lateral skid friction at y <= 0.125 m
        on_ground = (self.pos[:, 1] <= 0.125) & free_flight
        self.last_on_ground = on_ground
        if free_flight and torch.any(on_ground):
            F_gear_w = torch.zeros((b, 3), dtype=torch.float32, device=self.device)
            tau_gear_b = torch.zeros((b, 3), dtype=torch.float32, device=self.device)
            pen = torch.clamp(0.125 - self.pos[:, 1], min=0.0)
            fn_gear = torch.clamp(110.0 * pen - 11.0 * self.vel[:, 1], min=0.0) * on_ground.float()
            F_gear_w[:, 1] = fn_gear
            # Viscous-Coulomb skid friction while resting on floor
            F_gear_w[:, 0] = -torch.clamp(3.2 * self.vel[:, 0], -1.8, 1.8) * on_ground.float()
            F_gear_w[:, 2] = -torch.clamp(3.2 * self.vel[:, 2], -1.8, 1.8) * on_ground.float()
            # Gentle uprighting legs leveling torque on ground
            p_u, r_r, _ = quat_to_euler_yxz(self.quat)
            tau_gear_b[:, 0] = (0.14 * (p_u - 0.08) - 0.015 * self.omega[:, 0]) * on_ground.float()
            tau_gear_b[:, 2] = (-0.14 * r_r - 0.015 * self.omega[:, 2]) * on_ground.float()
            F_gear_b = torch.bmm(Rt, F_gear_w.unsqueeze(-1)).squeeze(-1)
            accel_w = (F_total_w + F_gear_w) / mass_eff + self._gravity_w
            self.last_body_accel = (F_total_b + F_gear_b) / mass_eff
        else:
            tau_gear_b = self._zero_b3
            accel_w = F_total_w / mass_eff + self._gravity_w
            # Accelerometer reading in body frame (specific force = R^T (a_w - g_w))
            self.last_body_accel = F_total_b / mass_eff

        if free_flight:
            self.vel = self.vel + accel_w * dt
            self.pos = self.pos + self.vel * dt

            # Hard floor safety clamp below full landing gear compression (y = 0.10 m)
            below_floor = self.pos[:, 1] < 0.10
            if torch.any(below_floor):
                self.pos[:, 1] = torch.where(below_floor, torch.full_like(self.pos[:, 1], 0.10), self.pos[:, 1])
                self.vel[:, 1] = torch.where(below_floor & (self.vel[:, 1] < 0.0), torch.zeros_like(self.vel[:, 1]), self.vel[:, 1])

            # Euler rotational equations: I * w_dot = tau - w x (I * w)
            inertia_eff = self.inertia_vec.unsqueeze(0) * self.mass_scale.unsqueeze(-1)
            Iw = inertia_eff * self.omega
            gyro = torch.cross(self.omega, Iw, dim=-1)
            omega_dot = (tau_total_b + tau_gear_b - gyro) / inertia_eff
            self.omega = torch.clamp(self.omega + omega_dot * dt, -22.0, 22.0)

            # Exact quaternion exponential update: q_{t+dt} = q_t * [cos(|w|dt/2), w_hat*sin(|w|dt/2)]
            w_norm = torch.linalg.norm(self.omega, dim=-1, keepdim=True)
            half_angle = 0.5 * w_norm * dt
            dq_w = torch.cos(half_angle)
            # sinc-safe factor: sin(half_angle) / w_norm -> 0.5*dt as w_norm -> 0
            sinc_fac = torch.where(w_norm > 1e-6, torch.sin(half_angle) / torch.clamp(w_norm, min=1e-6), 0.5 * dt)
            dq_xyz = self.omega * sinc_fac
            dq = torch.cat([dq_w, dq_xyz], dim=-1)
            self.quat = quat_normalize(quat_mul(self.quat, dq))

        # 8) Store telemetry & update 500 Hz onboard IMU anti-aliasing LPF
        w_y0 = (
            self._lpf_b0 * self.omega
            + self._lpf_b1 * self._imu_w_x1
            + self._lpf_b2 * self._imu_w_x2
            - self._lpf_a1 * self._imu_w_y1
            - self._lpf_a2 * self._imu_w_y2
        )
        self._imu_w_x2, self._imu_w_x1 = self._imu_w_x1, self.omega
        self._imu_w_y2, self._imu_w_y1 = self._imu_w_y1, w_y0
        self.imu_omega_filt = w_y0

        a_y0 = (
            self._lpf_b0 * self.last_body_accel
            + self._lpf_b1 * self._imu_a_x1
            + self._lpf_b2 * self._imu_a_x2
            - self._lpf_a1 * self._imu_a_y1
            - self._lpf_a2 * self._imu_a_y2
        )
        self._imu_a_x2, self._imu_a_x1 = self._imu_a_x1, self.last_body_accel
        self._imu_a_y2, self._imu_a_y1 = self._imu_a_y1, a_y0
        self.imu_accel_filt = a_y0

        aoa_deg = alpha_eff * RAD2DEG
        # Regime-aware stall criterion: static airfoil stall (~18 deg) in glide/low-freq,
        # transitioning to high-AoA LEV detachment (~42 deg) during active flapping.
        stall_aoa_thresh = (18.0 + 24.0 * hover_act).view(b, 1, 1)
        stalled = (torch.abs(aoa_deg) > stall_aoa_thresh) & (u_fwd.view(b, 1, 1) > 2.4)

        # World-frame lift (vertical +Y force) & body-frame forward thrust
        lift_fore_b = dF_y[:, 0:2, :].sum(dim=(1, 2))
        lift_hind_b = dF_y[:, 2:4, :].sum(dim=(1, 2))
        self.last_lift_total = F_total_w[:, 1]
        self.last_lift_fore = lift_fore_b
        self.last_lift_hind = lift_hind_b
        self.last_thrust = F_wings_b[:, 2] + F_body_drag[:, 2]
        self.last_power = dP_strip.sum(dim=(1, 2))
        self.last_max_aoa_deg = torch.abs(aoa_deg).amax(dim=(1, 2))
        self.last_stall_ratio = stalled.float().mean(dim=(1, 2))
        self.last_wake_dw = w_wake[:, 2:4, :].mean(dim=(1, 2))
        self.last_strip_forces = torch.stack([dF_x, dF_y, dF_z], dim=-1)
        self.last_strip_aoa_deg = aoa_deg
        self.last_strip_stalled = stalled

        # 9) 2S 7.4V 450mAh LiPo + Brushless ESC + Servo Electrical & Thermal Model
        p_aero_now = self.last_power
        p_servo = 0.65 + 2.4 * torch.abs(self.theta_act).mean(dim=-1)
        p_elec = p_aero_now / 0.72 + p_servo + 1.40  # motor/ESC eta=72%, avionics=1.4W
        v_oc = 6.60 + 1.75 * self.batt_soc
        # Solve quadratic R_int * I^2 - V_oc * I + P = 0 cleanly (R_int = 0.085 ohm)
        r_int = 0.085
        disc = torch.clamp(v_oc * v_oc - 4.0 * r_int * p_elec, min=0.0)
        curr_a = torch.clamp((v_oc - torch.sqrt(disc)) / (2.0 * r_int), 0.1, 14.0)
        v_load = torch.clamp(v_oc - curr_a * r_int, 6.0, 8.40)
        dmah = curr_a * 1000.0 * (dt / 3600.0)
        self.batt_mah_used = torch.clamp(self.batt_mah_used + dmah, 0.0, self.batt_cap_mah)
        self.batt_soc = torch.clamp(1.0 - self.batt_mah_used / self.batt_cap_mah, 0.0, 1.0)
        self.batt_voltage_v = v_load
        self.batt_current_a = curr_a
        self.elec_power_w = p_elec
        # 1st-order brushless motor thermal model (ambient 26 C, tau=35s)
        p_loss = p_elec * 0.28
        t_eq = 26.0 + 3.2 * p_loss
        self.motor_temp_c = self.motor_temp_c + (t_eq - self.motor_temp_c) * (dt / 35.0)
        rem_mah = torch.clamp(self.batt_cap_mah - self.batt_mah_used, min=0.0)
        self.endurance_min = torch.clamp((rem_mah / 1000.0) / torch.clamp(curr_a, min=0.15) * 60.0, 0.0, 45.0)

        return {
            "force_body": F_total_b,
            "torque_body": tau_total_b,
            "force_world": F_total_w,
            "wind_world": wind_w,
            "dphi_actual_deg": dphi_sym_deg,
        }
