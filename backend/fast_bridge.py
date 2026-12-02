"""Zero-overhead Python bridge to the native Rust `odonata_fast` B=1 kernels.

Gracefully degrades to pure PyTorch when `odonata_fast` is not built/installed.
All numerical parity is verified against the reference PyTorch implementations
(VectorizedDragonflySim, ClassicalDragonflyController, AsymmetricResidualActorCritic).
"""
from __future__ import annotations

from typing import Optional, Tuple
import numpy as np
import torch

from backend.aero.ubet_sim import VectorizedDragonflySim
from backend.control.classical_controller import ClassicalDragonflyController, FlightGoal
from backend.rl.ppo import AsymmetricResidualActorCritic

try:
    import odonata_fast as _rust

    HAS_RUST_CORE: bool = True
except Exception:
    _rust = None  # type: ignore[assignment]
    HAS_RUST_CORE = False


class FastSimBridge:
    """B=1 CPU bridge keeping a RustUbetSim synchronized with VectorizedDragonflySim via zero-copy NumPy views."""

    def __init__(self, sim: VectorizedDragonflySim, seed: int = 42) -> None:
        if not HAS_RUST_CORE:
            raise RuntimeError("odonata_fast extension is not available")
        if sim.num_envs != 1 or sim.device.type != "cpu":
            raise ValueError("FastSimBridge requires B=1 CPU VectorizedDragonflySim")

        self.sim = sim
        cfg = sim.cfg
        ac = cfg.aero

        scalars = [
            float(cfg.freq_min),
            float(cfg.freq_max),
            float(cfg.dphi_min),
            float(cfg.dphi_max),
            float(cfg.pitch_servo_max),
            float(cfg.abdomen_pitch_max),
            float(cfg.abdomen_yaw_max),
            float(cfg.root_x),
            float(cfg.tandem_gap),
            float(cfg.abdomen_arm),
            float(cfg.abdomen_cg_shift),
            float(cfg.mass),
            float(cfg.gravity),
            float(cfg.feather_freq_ref),
            float(cfg.feather_amp_nom),
            float(ac.servo_tau),
            float(ac.pll_gain),
            float(ac.wake_downwash_gain),
            float(ac.alpha_zero_lift),
            float(ac.cd0),
            float(ac.ct_lev),
            float(ac.cd_max),
            float(ac.stall_angle),
            float(ac.stall_smoothness),
            float(ac.optimal_phase_deg),
            float(ac.swirl_recovery_gain),
            float(ac.inphase_lift_boost),
            float(sim._cos_g),
            float(sim._sin_g),
            float(sim._stroke_cant),
            float(sim._v_hover_ind),
            float(sim._k_motor),
            float(sim._omega_h_max),
            float(sim._cl_att_slope),
            float(sim._inv_pi_ar_e),
            float(sim._inv_phase_bw),
            float(sim._inv_32),
            float(sim._half_rho),
            float(sim._tail_q_coeff),
            float(sim._ge_span_inv),
            float(sim._hover_sup_extra),
            float(sim._gear_cos_pref),
            float(sim._gear_sin_pref),
            float(sim._feath_lpf_alpha),
            float(sim._dmah_scale),
            float(sim._motor_therm_alpha),
            float(sim.batt_cap_mah),
        ]

        self.rsim = _rust.RustUbetSim(
            int(sim.n_strips),
            float(sim.dt),
            int(sim.delay_steps),
            int(sim.wake_ring_len),
            sim.t_r.reshape(-1).tolist(),
            sim.t_chord.reshape(-1).tolist(),
            sim.t_darea.reshape(-1).tolist(),
            sim._darea_tl_b.reshape(-1).tolist(),
            sim.t_zqc.reshape(-1).tolist(),
            sim.t_builtin_tw.reshape(-1).tolist(),
            sim._rigid_tw_b.reshape(-1).tolist(),
            sim._rot_coeff_b.reshape(-1).tolist(),
            sim._am_coeff_b.reshape(-1).tolist(),
            sim._fore_wake_denom_b.reshape(-1).tolist(),
            [float(x) for x in sim.t_side.reshape(-1).tolist()],
            [float(x) for x in sim.t_is_hind.reshape(-1).tolist()],
            [float(x) for x in sim.t_zmount.reshape(-1).tolist()],
            [float(x) for x in sim.t_ymount.reshape(-1).tolist()],
            [float(x) for x in sim.t_base_dih.reshape(-1).tolist()],
            [float(x) for x in sim.t_amp_nom.reshape(-1).tolist()],
            [float(x) for x in sim.t_wing_mass.reshape(-1).tolist()],
            [float(x) for x in sim.t_wing_rcg.reshape(-1).tolist()],
            scalars,
            [float(x) for x in sim.inertia_vec.tolist()],
            [float(x) for x in sim._drag_area.tolist()],
            [float(x) for x in sim._rot_damp_coeff.tolist()],
            [
                float(sim._lpf_b0),
                float(sim._lpf_b1),
                float(sim._lpf_b2),
                float(sim._lpf_a1),
                float(sim._lpf_a2),
            ],
            int(seed),
        )
        self._bind_views()
        self._last_py_snap: Optional[tuple] = None
        self.sync_from_py()

    def _bind_views(self) -> None:
        """Bind zero-copy NumPy views directly to VectorizedDragonflySim's CPU tensor storage."""
        s = self.sim
        self._pos = s.pos.numpy()
        self._vel = s.vel.numpy()
        self._quat = s.quat.numpy()
        self._omega = s.omega.numpy()
        self._psi_f = s.psi_f.numpy()
        self._psi_h = s.psi_h.numpy()
        self._sim_time = s.sim_time.numpy()
        self._f_act = s.f_act.numpy()
        self._theta_act = s.theta_act.numpy()
        self._abd_act = s.abd_act.numpy()
        self._u_fwd_filt = s.u_fwd_filt.numpy()
        self._wind_base = s.wind_base.numpy()
        self._wind_turb = s.wind_turb.numpy()
        self._wind_gust = s.wind_gust.numpy()
        self._turb_sigma = s.turb_sigma.numpy()
        self._mass_scale = s.mass_scale.numpy()
        self._aero_scale = s.aero_scale.numpy()
        self._wake_scale = s.wake_scale.numpy()
        self._cg_offset_z = s.cg_offset_z.numpy()
        self._servo_tau_scale = s.servo_tau_scale.numpy()
        self._servo_health = s.servo_health.numpy()
        self._servo_stuck_val = s.servo_stuck_val.numpy()

        self._imu_omega_filt = s.imu_omega_filt.numpy()
        self._imu_accel_filt = s.imu_accel_filt.numpy()

        self._last_wind_world = s.last_wind_world.numpy()
        self._last_body_accel = s.last_body_accel.numpy()
        self._last_force_body = s.last_force_body.numpy()
        self._last_torque_body = s.last_torque_body.numpy()
        self._last_lift_total = s.last_lift_total.numpy()
        self._last_lift_fore = s.last_lift_fore.numpy()
        self._last_lift_hind = s.last_lift_hind.numpy()
        self._last_thrust = s.last_thrust.numpy()
        self._last_power = s.last_power.numpy()
        self._last_max_aoa_deg = s.last_max_aoa_deg.numpy()
        self._last_stall_ratio = s.last_stall_ratio.numpy()
        self._last_wake_dw = s.last_wake_dw.numpy()
        self._last_recoil_y = s.last_recoil_y.numpy()
        self._last_ground_effect_pct = s.last_ground_effect_pct.numpy()
        self._last_thermal_updraft = s.last_thermal_updraft.numpy()
        self._last_on_ground = s.last_on_ground.numpy()
        self._last_impact_vy = s.last_impact_vy.numpy()
        self._last_root_bending_nm = s.last_root_bending_nm.numpy()
        self._last_root_twist_nm = s.last_root_twist_nm.numpy()
        self._last_wing_bend_deg = s.last_wing_bend_deg.numpy()
        self._last_root_load_pct = s.last_root_load_pct.numpy()

        self._batt_soc = s.batt_soc.numpy()
        self._batt_mah_used = s.batt_mah_used.numpy()
        self._batt_voltage_v = s.batt_voltage_v.numpy()
        self._batt_current_a = s.batt_current_a.numpy()
        self._elec_power_w = s.elec_power_w.numpy()
        self._motor_temp_c = s.motor_temp_c.numpy()
        self._endurance_min = s.endurance_min.numpy()

        self._strip_forces = s.last_strip_forces.numpy()
        self._strip_aoa = s.last_strip_aoa_deg.numpy()
        self._strip_stalled = s.last_strip_stalled.numpy()
        self._wing_stalled = s.last_wing_stalled.numpy()
        self._tensor_ptrs = self._capture_tensor_ptrs()

    def _capture_tensor_ptrs(self) -> tuple:
        s = self.sim
        return (
            s.pos.data_ptr(),
            s.vel.data_ptr(),
            s.quat.data_ptr(),
            s.omega.data_ptr(),
            s.f_act.data_ptr(),
            s.theta_act.data_ptr(),
            s.abd_act.data_ptr(),
            s.psi_f.data_ptr(),
            s.psi_h.data_ptr(),
            s.sim_time.data_ptr(),
            s.u_fwd_filt.data_ptr(),
            s.wind_base.data_ptr(),
            s.wind_turb.data_ptr(),
            s.wind_gust.data_ptr(),
            s.turb_sigma.data_ptr(),
            s.mass_scale.data_ptr(),
            s.aero_scale.data_ptr(),
            s.wake_scale.data_ptr(),
            s.cg_offset_z.data_ptr(),
            s.servo_tau_scale.data_ptr(),
            s.servo_health.data_ptr(),
            s.servo_stuck_val.data_ptr(),
            s.imu_omega_filt.data_ptr(),
            s.imu_accel_filt.data_ptr(),
            s.last_wind_world.data_ptr(),
            s.last_body_accel.data_ptr(),
            s.last_force_body.data_ptr(),
            s.last_torque_body.data_ptr(),
            s.last_lift_total.data_ptr(),
            s.last_lift_fore.data_ptr(),
            s.last_lift_hind.data_ptr(),
            s.last_thrust.data_ptr(),
            s.last_power.data_ptr(),
            s.last_max_aoa_deg.data_ptr(),
            s.last_stall_ratio.data_ptr(),
            s.last_wake_dw.data_ptr(),
            s.last_recoil_y.data_ptr(),
            s.last_ground_effect_pct.data_ptr(),
            s.last_thermal_updraft.data_ptr(),
            s.last_on_ground.data_ptr(),
            s.last_impact_vy.data_ptr(),
            s.last_root_bending_nm.data_ptr(),
            s.last_root_twist_nm.data_ptr(),
            s.last_wing_bend_deg.data_ptr(),
            s.last_root_load_pct.data_ptr(),
            s.batt_soc.data_ptr(),
            s.batt_mah_used.data_ptr(),
            s.batt_voltage_v.data_ptr(),
            s.batt_current_a.data_ptr(),
            s.elec_power_w.data_ptr(),
            s.motor_temp_c.data_ptr(),
            s.endurance_min.data_ptr(),
            s.last_strip_forces.data_ptr(),
            s.last_strip_aoa_deg.data_ptr(),
            s.last_strip_stalled.data_ptr(),
            s.last_wing_stalled.data_ptr(),
        )

    def _capture_py_snap(self) -> tuple:
        p, v, q, w = self._pos, self._vel, self._quat, self._omega
        ta, aa, wt, ba = self._theta_act, self._abd_act, self._wind_turb, self._last_body_accel
        return (
            float(p[0, 0]), float(p[0, 1]), float(p[0, 2]),
            float(v[0, 0]), float(v[0, 1]), float(v[0, 2]),
            float(q[0, 0]), float(q[0, 1]), float(q[0, 2]), float(q[0, 3]),
            float(w[0, 0]), float(w[0, 1]), float(w[0, 2]),
            float(self._psi_f[0]), float(self._psi_h[0]), float(self._sim_time[0]),
            float(self._f_act[0]),
            float(ta[0, 0]), float(ta[0, 1]), float(ta[0, 2]), float(ta[0, 3]),
            float(aa[0, 0]), float(aa[0, 1]),
            float(self._u_fwd_filt[0]),
            float(wt[0, 0]), float(wt[0, 1]), float(wt[0, 2]),
            float(self._batt_soc[0]), float(self._batt_mah_used[0]),
            float(self._batt_voltage_v[0]), float(self._batt_current_a[0]),
            float(self._elec_power_w[0]), float(self._motor_temp_c[0]),
            float(self._endurance_min[0]),
            float(ba[0, 0]), float(ba[0, 1]), float(ba[0, 2]),
            bool(self._last_on_ground[0]), float(self._last_impact_vy[0]),
        )

    def patch_dynamic_state_from_py(self) -> None:
        """Surgical mid-flight push of public pose/actuator/battery/accel fields WITHOUT resetting delay/wake/IMU buffers."""
        if self._capture_tensor_ptrs() != self._tensor_ptrs:
            self._bind_views()
        p, v, q, w = self._pos, self._vel, self._quat, self._omega
        ta, aa, wt, ba = self._theta_act, self._abd_act, self._wind_turb, self._last_body_accel
        batt_state = [
            float(self._batt_soc[0]),
            float(self._batt_mah_used[0]),
            float(self._batt_voltage_v[0]),
            float(self._batt_current_a[0]),
            float(self._elec_power_w[0]),
            float(self._motor_temp_c[0]),
            float(self._endurance_min[0]),
        ]
        self.rsim.patch_dynamic_state(
            [float(p[0, 0]), float(p[0, 1]), float(p[0, 2])],
            [float(v[0, 0]), float(v[0, 1]), float(v[0, 2])],
            [float(q[0, 0]), float(q[0, 1]), float(q[0, 2]), float(q[0, 3])],
            [float(w[0, 0]), float(w[0, 1]), float(w[0, 2])],
            float(self._psi_f[0]),
            float(self._psi_h[0]),
            float(self._sim_time[0]),
            float(self._f_act[0]),
            [float(ta[0, 0]), float(ta[0, 1]), float(ta[0, 2]), float(ta[0, 3])],
            [float(aa[0, 0]), float(aa[0, 1])],
            float(self._u_fwd_filt[0]),
            [float(wt[0, 0]), float(wt[0, 1]), float(wt[0, 2])],
            batt_state,
            [float(ba[0, 0]), float(ba[0, 1]), float(ba[0, 2])],
            bool(self._last_on_ground[0]),
            float(self._last_impact_vy[0]),
        )
        self._last_py_snap = self._capture_py_snap()

    def sanitize_nan_state(self) -> None:
        """Atomically purge any NaN/Inf in BOTH Rust and Python mirrors (including strips, IMU & rings)."""
        self.rsim.sanitize_nan_state()
        self.sim.sanitize_nan_state()
        self.sync_to_py(include_strips=True)

    def set_tethered_state(
        self,
        pos: list[float],
        quat: list[float],
        airspeed: float,
        body_pitch_rad: float,
    ) -> None:
        """Atomically set tethered wind-tunnel pose & laminar flow in both Rust and Python without clobbering rings."""
        if self._capture_tensor_ptrs() != self._tensor_ptrs:
            self._bind_views()
        self.rsim.set_tethered_state(pos, quat, float(airspeed), float(body_pitch_rad))
        self._pos[0, 0] = pos[0]; self._pos[0, 1] = pos[1]; self._pos[0, 2] = pos[2]
        self._vel[0, :] = 0.0
        self._quat[0, 0] = quat[0]; self._quat[0, 1] = quat[1]; self._quat[0, 2] = quat[2]; self._quat[0, 3] = quat[3]
        self._omega[0, :] = 0.0
        self._wind_turb[0, :] = 0.0
        self._turb_sigma[0] = 0.0
        self._wind_base[0, 0] = 0.0; self._wind_base[0, 1] = 0.0; self._wind_base[0, 2] = -float(airspeed)
        self._u_fwd_filt[0] = float(airspeed) * float(np.cos(body_pitch_rad))
        self._last_py_snap = self._capture_py_snap()

    def sync_from_py(self) -> None:
        """Full state push Python -> Rust (called on reset / battery restore / manual pose override)."""
        s = self.sim
        # Re-bind views in case Python reassigned tensor attributes (e.g., via out-of-place ops)
        self._bind_views()
        imu_state = (
            s.imu_omega_filt[0].tolist()
            + s.imu_accel_filt[0].tolist()
            + s._imu_w_x1[0].tolist()
            + s._imu_w_x2[0].tolist()
            + s._imu_w_y1[0].tolist()
            + s._imu_w_y2[0].tolist()
            + s._imu_a_x1[0].tolist()
            + s._imu_a_x2[0].tolist()
            + s._imu_a_y1[0].tolist()
            + s._imu_a_y2[0].tolist()
        )
        batt_state = [
            float(self._batt_soc[0]),
            float(self._batt_mah_used[0]),
            float(self._batt_voltage_v[0]),
            float(self._batt_current_a[0]),
            float(self._elec_power_w[0]),
            float(self._motor_temp_c[0]),
            float(self._endurance_min[0]),
        ]
        self.rsim.sync_state_from_py(
            [float(self._pos[0, 0]), float(self._pos[0, 1]), float(self._pos[0, 2])],
            [float(self._vel[0, 0]), float(self._vel[0, 1]), float(self._vel[0, 2])],
            [float(self._quat[0, 0]), float(self._quat[0, 1]), float(self._quat[0, 2]), float(self._quat[0, 3])],
            [float(self._omega[0, 0]), float(self._omega[0, 1]), float(self._omega[0, 2])],
            float(self._psi_f[0]),
            float(self._psi_h[0]),
            float(self._sim_time[0]),
            float(self._f_act[0]),
            [float(self._theta_act[0, i]) for i in range(4)],
            [float(self._abd_act[0, 0]), float(self._abd_act[0, 1])],
            float(self._u_fwd_filt[0]),
            s.cmd_delay_buf[0].reshape(-1).tolist(),
            int(s.delay_ptr),
            s.wake_ring[0].reshape(-1).tolist(),
            int(s.wake_ptr),
            [float(self._wind_base[0, 0]), float(self._wind_base[0, 1]), float(self._wind_base[0, 2])],
            [float(self._wind_turb[0, 0]), float(self._wind_turb[0, 1]), float(self._wind_turb[0, 2])],
            [float(self._wind_gust[0, 0]), float(self._wind_gust[0, 1]), float(self._wind_gust[0, 2])],
            float(self._turb_sigma[0]),
            float(self._mass_scale[0]),
            float(self._aero_scale[0]),
            float(self._wake_scale[0]),
            float(self._cg_offset_z[0]),
            float(self._servo_tau_scale[0]),
            [float(self._servo_health[0, i]) for i in range(4)],
            [float(self._servo_stuck_val[0, i]) for i in range(4)],
            imu_state,
            batt_state,
            [
                bool(s.enable_inertial_recoil),
                bool(s.enable_ground_effect),
                bool(s.enable_boundary_shear),
                bool(s.enable_thermal),
            ],
            [
                float(s.thermal_center[0]),
                float(s.thermal_center[1]),
                float(s.thermal_radius),
                float(s.thermal_strength),
            ],
        )
        self._last_py_snap = self._capture_py_snap()

    def sync_runtime_params(self) -> None:
        """Fast push of mutable wind/DR/fault/toggles; surgically patches Rust if Python mutated pose/actuators/battery."""
        s = self.sim
        if self._capture_tensor_ptrs() != self._tensor_ptrs:
            self._bind_views()
        if self._last_py_snap is None:
            self.sync_from_py()
            return
        if self._capture_py_snap() != self._last_py_snap:
            self.patch_dynamic_state_from_py()
        wb = s.wind_base.numpy()
        wg = s.wind_gust.numpy()
        sh = s.servo_health.numpy()
        ss = s.servo_stuck_val.numpy()
        self.rsim.set_runtime_params(
            [float(wb[0, 0]), float(wb[0, 1]), float(wb[0, 2])],
            [float(wg[0, 0]), float(wg[0, 1]), float(wg[0, 2])],
            float(s.turb_sigma.numpy()[0]),
            float(s.mass_scale.numpy()[0]),
            float(s.aero_scale.numpy()[0]),
            float(s.wake_scale.numpy()[0]),
            float(s.cg_offset_z.numpy()[0]),
            float(s.servo_tau_scale.numpy()[0]),
            [float(sh[0, 0]), float(sh[0, 1]), float(sh[0, 2]), float(sh[0, 3])],
            [float(ss[0, 0]), float(ss[0, 1]), float(ss[0, 2]), float(ss[0, 3])],
            [
                bool(s.enable_inertial_recoil),
                bool(s.enable_ground_effect),
                bool(s.enable_boundary_shear),
                bool(s.enable_thermal),
            ],
            [
                float(s.thermal_center[0]),
                float(s.thermal_center[1]),
                float(s.thermal_radius),
                float(s.thermal_strength),
            ],
        )

    def step_n(
        self,
        cmd_8: list[float] | tuple[float, ...],
        n_sub: int,
        free_flight: bool = True,
        compute_telemetry_last: bool = True,
        update_battery: bool = True,
        include_strips: bool = False,
        noise_override: Optional[list[list[float]]] = None,
    ) -> Tuple[float, float]:
        """Step Rust UBET physics `n_sub` substeps in one FFI call and mirror outputs into `sim` tensors.

        Returns `(power_sum, stall_ratio_sum)` accumulated across the `n_sub` substeps.
        """
        self.sync_runtime_params()
        pwr_sum, stall_sum = self.rsim.step_n(
            [
                float(cmd_8[0]), float(cmd_8[1]), float(cmd_8[2]), float(cmd_8[3]),
                float(cmd_8[4]), float(cmd_8[5]), float(cmd_8[6]), float(cmd_8[7]),
            ],
            int(n_sub),
            bool(free_flight),
            bool(compute_telemetry_last),
            bool(update_battery),
            noise_override,
        )
        self.sync_to_py(include_strips=include_strips and compute_telemetry_last)
        return float(pwr_sum), float(stall_sum)

    def sync_to_py(self, include_strips: bool = False) -> list[float]:
        """Mirror Rust compact state into `sim`'s CPU tensor memory via zero-copy NumPy views."""
        if self._capture_tensor_ptrs() != self._tensor_ptrs:
            self._bind_views()
        out, on_g, wing_st = self.rsim.read_compact_state()
        self._pos[0, 0] = out[0]; self._pos[0, 1] = out[1]; self._pos[0, 2] = out[2]
        self._vel[0, 0] = out[3]; self._vel[0, 1] = out[4]; self._vel[0, 2] = out[5]
        self._quat[0, 0] = out[6]; self._quat[0, 1] = out[7]; self._quat[0, 2] = out[8]; self._quat[0, 3] = out[9]
        self._omega[0, 0] = out[10]; self._omega[0, 1] = out[11]; self._omega[0, 2] = out[12]
        self._psi_f[0] = out[13]
        self._psi_h[0] = out[14]
        self._sim_time[0] = out[15]
        self._f_act[0] = out[16]
        self._theta_act[0, 0] = out[17]; self._theta_act[0, 1] = out[18]
        self._theta_act[0, 2] = out[19]; self._theta_act[0, 3] = out[20]
        self._abd_act[0, 0] = out[21]; self._abd_act[0, 1] = out[22]
        self._u_fwd_filt[0] = out[23]
        self._wind_turb[0, 0] = out[24]; self._wind_turb[0, 1] = out[25]; self._wind_turb[0, 2] = out[26]
        self._last_wind_world[0, 0] = out[27]; self._last_wind_world[0, 1] = out[28]; self._last_wind_world[0, 2] = out[29]
        self._imu_omega_filt[0, 0] = out[30]; self._imu_omega_filt[0, 1] = out[31]; self._imu_omega_filt[0, 2] = out[32]
        self._imu_accel_filt[0, 0] = out[33]; self._imu_accel_filt[0, 1] = out[34]; self._imu_accel_filt[0, 2] = out[35]
        self._last_body_accel[0, 0] = out[36]; self._last_body_accel[0, 1] = out[37]; self._last_body_accel[0, 2] = out[38]
        self._last_force_body[0, 0] = out[39]; self._last_force_body[0, 1] = out[40]; self._last_force_body[0, 2] = out[41]
        self._last_torque_body[0, 0] = out[42]; self._last_torque_body[0, 1] = out[43]; self._last_torque_body[0, 2] = out[44]
        self._last_lift_total[0] = out[45]
        self._last_lift_fore[0] = out[46]
        self._last_lift_hind[0] = out[47]
        self._last_thrust[0] = out[48]
        self._last_power[0] = out[49]
        self._last_max_aoa_deg[0] = out[50]
        self._last_stall_ratio[0] = out[51]
        self._last_wake_dw[0] = out[52]
        self._last_recoil_y[0] = out[53]
        self._last_ground_effect_pct[0] = out[54]
        self._last_thermal_updraft[0] = out[55]
        self._last_on_ground[0] = on_g
        self._wing_stalled[0, 0] = wing_st[0]; self._wing_stalled[0, 1] = wing_st[1]
        self._wing_stalled[0, 2] = wing_st[2]; self._wing_stalled[0, 3] = wing_st[3]
        self._last_root_bending_nm[0, 0] = out[56]; self._last_root_bending_nm[0, 1] = out[57]
        self._last_root_bending_nm[0, 2] = out[58]; self._last_root_bending_nm[0, 3] = out[59]
        self._last_root_twist_nm[0, 0] = out[60]; self._last_root_twist_nm[0, 1] = out[61]
        self._last_root_twist_nm[0, 2] = out[62]; self._last_root_twist_nm[0, 3] = out[63]
        self._last_wing_bend_deg[0, 0] = out[64]; self._last_wing_bend_deg[0, 1] = out[65]
        self._last_wing_bend_deg[0, 2] = out[66]; self._last_wing_bend_deg[0, 3] = out[67]
        self._last_root_load_pct[0] = out[68]
        self._batt_soc[0] = out[69]
        self._batt_mah_used[0] = out[70]
        self._batt_voltage_v[0] = out[71]
        self._batt_current_a[0] = out[72]
        self._elec_power_w[0] = out[73]
        self._motor_temp_c[0] = out[74]
        self._endurance_min[0] = out[75]
        self._last_impact_vy[0] = out[76]
        self._last_py_snap = self._capture_py_snap()

        if include_strips:
            forces, aoas, stalled = self.rsim.read_strips()
            ns = self.sim.n_strips
            self._strip_forces[0] = np.asarray(forces, dtype=np.float32).reshape(4, ns, 3)
            self._strip_aoa[0] = np.asarray(aoas, dtype=np.float32).reshape(4, ns)
            self._strip_stalled[0] = np.asarray(stalled, dtype=np.bool_).reshape(4, ns)

        return out


class FastControllerBridge:
    """B=1 CPU bridge wrapping RustClassicalController with exact parity to ClassicalDragonflyController."""

    def __init__(self, ctrl: ClassicalDragonflyController) -> None:
        if not HAS_RUST_CORE:
            raise RuntimeError("odonata_fast extension is not available")
        self.ctrl = ctrl
        mdl = ctrl.model
        sg = mdl.slope_grid
        gs = mdl._glide_slopes

        glide_scalars = [
            float(mdl.glide_coll),
            float(mdl.glide_dp),
            float(mdl.glide_pitch),
            float(gs["dLift_dpitch"]),
            float(gs["dFwd_dpitch"]),
            float(gs["dPitchMoment_dpitch"]),
            float(mdl.dphi_hover_deg),
            float(mdl.dphi_cruise_deg),
            float(mdl.dphi_blend_start),
            float(mdl.dphi_blend_end),
        ]
        ctrl_params = [
            float(ctrl.control_dt),
            float(ctrl.cfg.mass),
            float(ctrl.cfg.freq_max),
            float(ctrl.k_pos[0]), float(ctrl.k_pos[1]), float(ctrl.k_pos[2]),
            float(ctrl.k_vel[0]), float(ctrl.k_vel[1]), float(ctrl.k_vel[2]),
            float(ctrl.k_ff_acc),
            float(ctrl.lookahead_dt),
            float(ctrl.a_ff_max),
            float(ctrl.a_lo[0]), float(ctrl.a_lo[1]), float(ctrl.a_lo[2]),
            float(ctrl.a_hi[0]), float(ctrl.a_hi[1]), float(ctrl.a_hi[2]),
            float(ctrl.t_vel_lpf),
            float(ctrl.t_sched),
            float(ctrl.t_int),
            float(ctrl.t_track),
            float(ctrl.i_v_max[0]), float(ctrl.i_v_max[1]), float(ctrl.i_v_max[2]),
            float(ctrl.t_relax),
            float(ctrl.kp_pitch), float(ctrl.kd_pitch),
            float(ctrl.kp_roll), float(ctrl.kd_roll),
            float(ctrl.kp_yaw), float(ctrl.kd_yaw),
            float(ctrl.pitch_rate_max), float(ctrl.roll_rate_max),
            float(ctrl.alpha_max[0]), float(ctrl.alpha_max[1]), float(ctrl.alpha_max[2]),
            float(ctrl.t_int_pitch), float(ctrl.t_track_pitch), float(ctrl.i_pitch_max),
            float(ctrl.k_ff_pitch_aero),
            float(ctrl.yaw_wing_budget_rad),
            float(ctrl.coll_lift_assist_rad),
            float(ctrl.notch_q), float(ctrl.notch_min_hz), float(ctrl.notch_max_hz), float(ctrl.notch_bypass_hz),
            float(ctrl.k_roll), float(ctrl.roll_max),
            float(ctrl.pitch_min), float(ctrl.pitch_max),
            float(ctrl.roll_barrier_rad), float(ctrl.pitch_barrier_hi), float(ctrl.pitch_barrier_lo),
            float(ctrl.glide_blend_tau),
        ]
        self.rctrl = _rust.RustClassicalController(
            int(mdl.n_u),
            int(mdl.n_f),
            mdl.u_grid.detach().cpu().reshape(-1).tolist(),
            mdl.f_grid.detach().cpu().reshape(-1).tolist(),
            mdl.f_lo.detach().cpu().reshape(-1).tolist(),
            mdl.f_hi.detach().cpu().reshape(-1).tolist(),
            mdl.f_opt.detach().cpu().reshape(-1).tolist(),
            mdl.coll_opt.detach().cpu().reshape(-1).tolist(),
            mdl.dp_opt.detach().cpu().reshape(-1).tolist(),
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
            glide_scalars,
            ctrl_params,
            [bool(ctrl.enable_anti_windup), bool(ctrl.yaw_abd_only), bool(ctrl.enable_notch)],
            [float(x) for x in ctrl._inertia.detach().cpu().tolist()],
            [float(x) for x in ctrl._lim6.detach().cpu().tolist()],
            [float(x) for x in ctrl._row_scale.detach().cpu().tolist()],
        )
        self._cmd_buf = torch.zeros((1, 8), dtype=torch.float32)
        self._cmd_np = self._cmd_buf.numpy()

    def reset(self) -> None:
        self.rctrl.reset()

    def compute_action(
        self,
        pos: torch.Tensor,
        vel: torch.Tensor,
        quat: torch.Tensor,
        omega: torch.Tensor,
        goal: FlightGoal,
        update_latch: bool = True,
        integ_scale: Optional[torch.Tensor] = None,
        flap_freq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        p = pos.numpy(); v = vel.numpy(); q = quat.numpy(); w = omega.numpy()
        tp = goal.target_pos.numpy(); tv = goal.target_vel.numpy()
        la = None
        if goal.lookahead_pos is not None:
            la_np = goal.lookahead_pos.numpy()
            la = [float(la_np[0, 0]), float(la_np[0, 1]), float(la_np[0, 2])]
        sc = 1.0 if integ_scale is None else float(integ_scale.reshape(-1).numpy()[0])
        ff = None if flap_freq is None else float(flap_freq.reshape(-1).numpy()[0])
        cmd, trim = self.rctrl.compute_action(
            [float(p[0, 0]), float(p[0, 1]), float(p[0, 2])],
            [float(v[0, 0]), float(v[0, 1]), float(v[0, 2])],
            [float(q[0, 0]), float(q[0, 1]), float(q[0, 2]), float(q[0, 3])],
            [float(w[0, 0]), float(w[0, 1]), float(w[0, 2])],
            [float(tp[0, 0]), float(tp[0, 1]), float(tp[0, 2])],
            [float(tv[0, 0]), float(tv[0, 1]), float(tv[0, 2])],
            float(goal.target_yaw.numpy()[0]),
            float(goal.glide_flag.numpy()[0]),
            float(goal.use_pos_ctrl.numpy()[0]),
            la,
            bool(update_latch),
            sc,
            ff,
        )
        self._cmd_np[0, :] = cmd
        if self.ctrl.last_trim is not None and self.ctrl.last_trim.shape[0] >= 1:
            self.ctrl.last_trim.numpy()[0, :] = trim
        if self.ctrl._glide_latched is not None and self.ctrl._glide_latched.shape[0] >= 1:
            self.ctrl._glide_latched.numpy()[0] = self.rctrl.is_glide_latched()
        return self._cmd_buf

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
        q = quat.numpy(); w = omega.numpy()
        v_arg = None
        if vel is not None:
            vn = vel.numpy()
            v_arg = [float(vn[0, 0]), float(vn[0, 1]), float(vn[0, 2])]
        ff = None if flap_freq is None else float(flap_freq.reshape(-1).numpy()[0])
        cmd, trim = self.rctrl.compute_stabilize_rc_action(
            [float(q[0, 0]), float(q[0, 1]), float(q[0, 2]), float(q[0, 3])],
            [float(w[0, 0]), float(w[0, 1]), float(w[0, 2])],
            float(throttle_unit),
            float(pitch_stick),
            float(roll_stick),
            float(yaw_stick),
            float(dphi_deg),
            bool(glide),
            bool(disarmed),
            v_arg,
            bool(update_latch),
            ff,
        )
        self._cmd_np[0, :] = cmd
        if self.ctrl.last_trim is not None and self.ctrl.last_trim.shape[0] >= 1:
            self.ctrl.last_trim.numpy()[0, :] = trim
        if self.ctrl._glide_latched is not None and self.ctrl._glide_latched.shape[0] >= 1:
            self.ctrl._glide_latched.numpy()[0] = self.rctrl.is_glide_latched()
        return self._cmd_buf


def build_rust_gru_actor(policy: AsymmetricResidualActorCritic) -> Optional[object]:
    """Build a native RustGruActor from a loaded GRU AsymmetricResidualActorCritic, else None."""
    if not HAS_RUST_CORE or policy.gru is None:
        return None
    gru = policy.gru
    lp_lin = policy.latent_proj[0]
    est_lin = policy.estimator_head
    ah0, ah1, ah2 = policy.actor_head[0], policy.actor_head[2], policy.actor_head[4]
    return _rust.RustGruActor(
        int(policy.frame_dim),
        int(policy.history_len),
        int(gru.hidden_size),
        int(policy.latent_dim),
        int(policy.est_dim),
        int(policy.action_dim),
        bool(policy.no_history_actor),
        policy.actor_rms.mean.detach().cpu().reshape(-1).tolist(),
        policy.actor_rms.var.detach().cpu().reshape(-1).tolist(),
        gru.weight_ih_l0.detach().cpu().reshape(-1).tolist(),
        gru.weight_hh_l0.detach().cpu().reshape(-1).tolist(),
        gru.bias_ih_l0.detach().cpu().reshape(-1).tolist(),
        gru.bias_hh_l0.detach().cpu().reshape(-1).tolist(),
        lp_lin.weight.detach().cpu().reshape(-1).tolist(),
        lp_lin.bias.detach().cpu().reshape(-1).tolist(),
        est_lin.weight.detach().cpu().reshape(-1).tolist(),
        est_lin.bias.detach().cpu().reshape(-1).tolist(),
        ah0.weight.detach().cpu().reshape(-1).tolist(),
        ah0.bias.detach().cpu().reshape(-1).tolist(),
        ah1.weight.detach().cpu().reshape(-1).tolist(),
        ah1.bias.detach().cpu().reshape(-1).tolist(),
        ah2.weight.detach().cpu().reshape(-1).tolist(),
        ah2.bias.detach().cpu().reshape(-1).tolist(),
    )


def fast_build_sensor_frame(env, goal: FlightGoal) -> torch.Tensor:
    """Fast B=1 41-dim sensor frame via Rust (exact parity with env._build_sensor_frame)."""
    if not HAS_RUST_CORE:
        return env._build_sensor_frame(goal)
    s = env.sim
    p = s.pos.numpy()
    q = s.quat.numpy()
    sv = env._sens_vel.numpy()
    sw = env._sens_omega.numpy()
    sa = env._sens_accel.numpy()
    pr = env.prev_res_action.numpy()
    tp = goal.target_pos.numpy()
    tv = goal.target_vel.numpy()
    la_t = goal.lookahead_pos if goal.lookahead_pos is not None else goal.target_pos
    la = la_t.numpy()
    vec = _rust.build_sensor_frame_41(
        [float(p[0, 0]), float(p[0, 1]), float(p[0, 2])],
        [float(q[0, 0]), float(q[0, 1]), float(q[0, 2]), float(q[0, 3])],
        [float(sv[0, 0]), float(sv[0, 1]), float(sv[0, 2])],
        [float(sw[0, 0]), float(sw[0, 1]), float(sw[0, 2])],
        [float(sa[0, 0]), float(sa[0, 1]), float(sa[0, 2])],
        float(s.psi_f.numpy()[0]),
        float(s.psi_h.numpy()[0]),
        float(s.f_act.numpy()[0]),
        float(env.cfg.freq_max),
        float(env.alpha_rl_env.numpy()[0]),
        [float(pr[0, i]) for i in range(8)],
        [float(tp[0, 0]), float(tp[0, 1]), float(tp[0, 2])],
        [float(tv[0, 0]), float(tv[0, 1]), float(tv[0, 2])],
        float(goal.target_yaw.numpy()[0]),
        float(goal.target_speed.numpy()[0]),
        float(goal.glide_flag.numpy()[0]),
        float(goal.use_pos_ctrl.numpy()[0]),
        [float(la[0, 0]), float(la[0, 1]), float(la[0, 2])],
    )
    buf = getattr(env, "_fast_frame_buf", None)
    if buf is None:
        buf = torch.zeros((1, 41), dtype=torch.float32)
        env._fast_frame_buf = buf
    buf.numpy()[0, :] = vec
    return buf
