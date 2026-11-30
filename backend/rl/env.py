"""GPU-Vectorized Multi-Task Residual RL Environment for ODONATA-M200.

Covers all 4 benchmark flight tasks in one unified goal-conditioned POMDP:
  0 (HOVER_GUST)    : Position hold hover under 3D Dryden turbulence & 1-cos gusts
  1 (ENVELOPE_TRANS): Full-envelope Hover <-> Cruise <-> Glide speed transition & optimal dPhi
  2 (AGILE_TRAJ)    : 3D Figure-8 agile trajectory tracking & coordinated banked turns
  3 (STALL_FAULT)   : High-AoA stall upset recovery & mid-flight single-servo degradation

Observation space (Asymmetric Actor-Critic):
  - Actor obs  : H=6 stacked frames of realistic noisy onboard sensors ONLY (6 * 26 = 156 dims)
                 (zero wind/wake/fault leakage -> strictly real-hardware deployable!)
  - Critic obs : Current actor frame + privileged simulator ground truth (wind, wake downwash,
                 servo health/stuck state, DR physics params, task one-hot, base action)

Action space (Residual Policy Learning):
  - Normalized residual a_res in [-1, 1]^8
  - u_total = clip(u_base(s) + alpha_RL * (scale_res * a_res))
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple
import torch

from backend.aero.config import OdonataConfig, DEG2RAD, RAD2DEG
from backend.aero.ubet_sim import (
    VectorizedDragonflySim,
    euler_to_quat_yxz,
    quat_to_euler_yxz,
    quat_to_rotmat,
)
from backend.control.classical_controller import ClassicalDragonflyController, FlightGoal


TASK_HOVER_GUST = 0
TASK_ENVELOPE_TRANS = 1
TASK_AGILE_TRAJ = 2
TASK_STALL_FAULT = 3
TASK_NAMES = {
    TASK_HOVER_GUST: "Hover+Gust",
    TASK_ENVELOPE_TRANS: "Envelope+dPhi",
    TASK_AGILE_TRAJ: "AgileTraj",
    TASK_STALL_FAULT: "Stall+Fault",
}


class OdonataResidualEnv:
    """Batch-vectorized multi-task Residual RL environment on CPU or CUDA."""

    def __init__(
        self,
        cfg: OdonataConfig,
        num_envs: int = 512,
        device: str | torch.device = "cpu",
        control_dt: float = 0.02,      # 50 Hz RL control loop
        physics_dt: float = 0.002,     # 500 Hz unsteady physics (10 substeps / RL step)
        history_len: int = 6,
        episode_length_s: float = 10.0,
        alpha_rl: float = 1.0,
        sensor_noise: bool = True,
    ) -> None:
        self.cfg = cfg
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.control_dt = control_dt
        self.physics_dt = physics_dt
        self.substeps = max(1, int(round(control_dt / physics_dt)))
        self.history_len = history_len
        self.max_steps = int(round(episode_length_s / control_dt))
        self.alpha_rl = alpha_rl
        self.sensor_noise = sensor_noise

        self.sim = VectorizedDragonflySim(cfg, num_envs=num_envs, dt=physics_dt, device=self.device)
        self.base_ctrl = ClassicalDragonflyController(cfg, device=self.device)

        # Residual physical action bounds (8-DoF)
        self.res_scale = torch.tensor(
            [
                3.5,               # df_cmd [Hz]
                90.0,              # ddphi_cmd [deg]
                16.0 * DEG2RAD,    # dtheta_FL [rad]
                16.0 * DEG2RAD,    # dtheta_FR [rad]
                16.0 * DEG2RAD,    # dtheta_HL [rad]
                16.0 * DEG2RAD,    # dtheta_HR [rad]
                15.0 * DEG2RAD,    # dabd_pitch [rad]
                15.0 * DEG2RAD,    # dabd_yaw [rad]
            ],
            dtype=torch.float32,
            device=self.device,
        )

        # Observation dimensions
        self.frame_dim = 26
        self.actor_obs_dim = self.frame_dim * self.history_len  # 156
        self.priv_dim = 31
        self.critic_obs_dim = self.actor_obs_dim + self.priv_dim  # 187
        self.action_dim = 8

        # Per-env task & episode buffers
        self.curriculum_level = 1.0
        self.task_id = torch.zeros((num_envs,), dtype=torch.long, device=self.device)
        self.step_count = torch.zeros((num_envs,), dtype=torch.long, device=self.device)
        self.ep_time = torch.zeros((num_envs,), dtype=torch.float32, device=self.device)
        self.prev_res_action = torch.zeros((num_envs, 8), dtype=torch.float32, device=self.device)
        self.last_base_cmd = torch.zeros((num_envs, 8), dtype=torch.float32, device=self.device)
        self.obs_history = torch.zeros((num_envs, history_len, self.frame_dim), dtype=torch.float32, device=self.device)

        # Gust scheduling per env
        self.gust_start_t = torch.full((num_envs,), 999.0, dtype=torch.float32, device=self.device)
        self.gust_dur_t = torch.full((num_envs,), 1.2, dtype=torch.float32, device=self.device)
        self.gust_vec = torch.zeros((num_envs, 3), dtype=torch.float32, device=self.device)

        # Fault scheduling per env (for TASK_STALL_FAULT)
        self.fault_trigger_t = torch.full((num_envs,), 999.0, dtype=torch.float32, device=self.device)
        self.fault_wing_idx = torch.zeros((num_envs,), dtype=torch.long, device=self.device)
        self.fault_health_val = torch.ones((num_envs,), dtype=torch.float32, device=self.device)
        self.fault_stuck_rad = torch.zeros((num_envs,), dtype=torch.float32, device=self.device)
        self.fault_applied = torch.zeros((num_envs,), dtype=torch.bool, device=self.device)

        # Trajectory anchor / speed phase per env
        self.anchor_pos = torch.zeros((num_envs, 3), dtype=torch.float32, device=self.device)
        self.traj_phase = torch.zeros((num_envs,), dtype=torch.float32, device=self.device)

    def set_curriculum(self, level: float) -> None:
        self.curriculum_level = float(max(0.0, min(1.0, level)))

    def _compute_goal(self) -> FlightGoal:
        """Compute time-varying target_pos, target_vel, target_yaw, target_speed, glide_flag."""
        b = self.num_envs
        dev = self.device
        t = self.ep_time

        t_pos = self.anchor_pos.clone()
        t_vel = torch.zeros((b, 3), dtype=torch.float32, device=dev)
        t_yaw = torch.zeros((b,), dtype=torch.float32, device=dev)
        t_spd = torch.zeros((b,), dtype=torch.float32, device=dev)
        g_flg = torch.zeros((b,), dtype=torch.float32, device=dev)
        u_pos = torch.ones((b,), dtype=torch.float32, device=dev)

        # Task 0: Hover + Gust -> stay at anchor_pos [0, 2.0, 0], zero vel
        # (already default!)

        # Task 1: Full-Envelope Transition (Hover 0 -> Cruise 5.5 -> Glide 7.2 -> Cruise 5.0 -> Hover 0)
        m1 = self.task_id == TASK_ENVELOPE_TRANS
        if torch.any(m1):
            t1 = t[m1]
            # Smooth piecewise speed profile over 10s episode:
            # 0-2s: ramp 0 -> 5.5 m/s | 2-5s: cruise 5.5 m/s | 5-7.2s: fast glide 6.8 m/s | 7.2-10s: decel to hover
            spd1 = torch.where(
                t1 < 2.0,
                5.5 * (t1 / 2.0),
                torch.where(
                    t1 < 5.0,
                    torch.full_like(t1, 5.5),
                    torch.where(
                        t1 < 7.2,
                        torch.full_like(t1, 6.8),
                        torch.clamp(5.5 * (1.0 - (t1 - 7.2) / 2.2), min=0.0),
                    ),
                ),
            )
            glide1 = ((t1 >= 5.0) & (t1 < 7.2)).float()
            # Keep altitude gently gliding down -0.35 m/s in glide, level otherwise
            vy1 = torch.where(glide1 > 0.5, torch.full_like(t1, -0.30), torch.zeros_like(t1))
            t_spd[m1] = spd1
            g_flg[m1] = glide1
            u_pos[m1] = 0.0  # direct velocity & altitude tracking
            # Track altitude via target_vel y = 0.8*(y_ref - y) + vy1
            y_ref = torch.clamp(2.5 - 0.30 * torch.clamp(t1 - 5.0, 0.0, 2.2), min=1.4)
            t_vel[m1, 0] = -0.6 * self.sim.pos[m1, 0]  # keep centerline X=0
            t_vel[m1, 1] = torch.clamp(1.2 * (y_ref - self.sim.pos[m1, 1]) + vy1, -2.0, 2.0)
            t_vel[m1, 2] = spd1
            t_pos[m1, 0] = 0.0
            t_pos[m1, 1] = y_ref
            t_pos[m1, 2] = self.sim.pos[m1, 2] + spd1 * 0.5

        # Task 2: 3D Agile Figure-8 Trajectory & Banked Turns
        m2 = self.task_id == TASK_AGILE_TRAJ
        if torch.any(m2):
            c = max(0.35, self.curriculum_level)
            w = 0.45 * c
            ang = w * t[m2] + self.traj_phase[m2]
            rx = 2.4 * c
            rz = 3.6 * c
            ry = 0.40 * c

            px = rx * torch.sin(2.0 * ang)
            py = 2.0 + ry * torch.sin(ang)
            pz = rz * torch.sin(ang)

            vx = 2.0 * rx * w * torch.cos(2.0 * ang)
            vy = ry * w * torch.cos(ang)
            vz = rz * w * torch.cos(ang)

            t_pos[m2] = torch.stack([px, py, pz], dim=-1)
            t_vel[m2] = torch.stack([vx, vy, vz], dim=-1)
            t_yaw[m2] = torch.atan2(vx, vz)
            t_spd[m2] = torch.sqrt(vx * vx + vz * vz + 1e-6)
            u_pos[m2] = 1.0

        # Task 3: Stall Recovery & Single-Servo Fault Tolerance
        # Hold steady cruise/hover trajectory while surviving stall upset or servo degradation
        m3 = self.task_id == TASK_STALL_FAULT
        if torch.any(m3):
            t_pos[m3] = self.anchor_pos[m3]
            t_vel[m3] = 0.0
            t_spd[m3] = 0.0
            u_pos[m3] = 1.0

        return FlightGoal(
            target_pos=t_pos,
            target_vel=t_vel,
            target_yaw=t_yaw,
            target_speed=t_spd,
            glide_flag=g_flg,
            use_pos_ctrl=u_pos,
        )

    def reset(
        self,
        env_ids: Optional[torch.Tensor] = None,
        forced_task: Optional[int] = None,
        eval_mode: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Reset environments and return (actor_obs, critic_obs)."""
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        n = env_ids.shape[0]
        if n == 0:
            return self._get_obs(self._compute_goal())

        dev = self.device
        c = self.curriculum_level

        # Assign tasks based on curriculum stage (or forced_task for evaluation!)
        if forced_task is not None:
            self.task_id[env_ids] = forced_task
        else:
            if c < 0.25:
                # Stage 1: 60% Hover+Gust(light), 40% Envelope
                r = torch.rand(n, device=dev)
                self.task_id[env_ids] = torch.where(r < 0.6, TASK_HOVER_GUST, TASK_ENVELOPE_TRANS)
            elif c < 0.55:
                # Stage 2: Hover, Envelope, Agile Traj
                self.task_id[env_ids] = torch.randint(0, 3, (n,), device=dev)
            else:
                # Stage 3 & 4: Balanced all 4 tasks
                self.task_id[env_ids] = torch.randint(0, 4, (n,), device=dev)

        # Domain randomization scales with curriculum (disabled only if eval_mode=True and nominal requested)
        dr_str = 0.0 if eval_mode else min(1.0, 0.25 + 0.85 * c)
        init_pos = torch.tensor([0.0, 2.0, 0.0], device=dev).expand(n, 3).clone()
        init_pos[:, 1] += (torch.rand(n, device=dev) - 0.5) * (0.0 if eval_mode else 0.4)

        self.sim.reset(
            env_ids=env_ids,
            init_pos=init_pos,
            init_pitch_rad=0.58,
            init_freq=12.6,
            init_dphi_deg=180.0,
            randomize_domain=(not eval_mode),
            dr_strength=dr_str,
        )

        self.anchor_pos[env_ids] = init_pos
        self.traj_phase[env_ids] = 0.0 if eval_mode else (torch.rand(n, device=dev) * 2.0 * math.pi)
        self.step_count[env_ids] = 0
        self.ep_time[env_ids] = 0.0
        self.prev_res_action[env_ids] = 0.0
        self.fault_applied[env_ids] = False

        # Configure per-task initial conditions, gusts, turbulence & faults
        tids = self.task_id[env_ids]

        # Turbulence intensity
        turb = torch.zeros(n, device=dev)
        wind_b = torch.zeros((n, 3), device=dev)
        g_start = torch.full((n,), 999.0, device=dev)
        g_dur = torch.full((n,), 1.4, device=dev)
        g_vec = torch.zeros((n, 3), device=dev)

        # Task 0: Hover + 3D Dryden Turbulence + Strong 1-cos Wind Gusts
        m0 = tids == TASK_HOVER_GUST
        if torch.any(m0):
            cnt = int(m0.sum().item())
            strength = 1.0 if eval_mode else max(0.25, c)
            turb[m0] = (0.85 if eval_mode else (0.3 + 0.9 * torch.rand(cnt, device=dev))) * strength
            # Steady light crosswind + sudden gust impulse up to 3.2 m/s
            wind_b[m0, 0] = (0.8 if eval_mode else (torch.rand(cnt, device=dev) * 2.0 - 1.0) * 1.4) * strength
            g_start[m0] = 2.0 if eval_mode else (1.5 + torch.rand(cnt, device=dev) * 4.5)
            g_dur[m0] = 1.6 if eval_mode else (1.0 + torch.rand(cnt, device=dev) * 1.4)
            ang_g = torch.zeros(cnt, device=dev) if eval_mode else (torch.rand(cnt, device=dev) * 2.0 * math.pi)
            mag_g = (3.0 if eval_mode else (1.4 + 2.0 * torch.rand(cnt, device=dev))) * strength
            g_vec[m0, 0] = mag_g * torch.cos(ang_g)
            g_vec[m0, 1] = (0.5 if eval_mode else (torch.rand(cnt, device=dev) * 2.0 - 1.0) * 0.9) * strength
            g_vec[m0, 2] = mag_g * torch.sin(ang_g)

        # Task 1: Envelope transition (mild wind)
        m1 = tids == TASK_ENVELOPE_TRANS
        if torch.any(m1):
            cnt = int(m1.sum().item())
            turb[m1] = 0.25 * (1.0 if eval_mode else c)
            self.anchor_pos[env_ids[m1], 1] = 2.5
            self.sim.pos[env_ids[m1], 1] = 2.5

        # Task 2: Agile 3D Figure-8 trajectory
        m2 = tids == TASK_AGILE_TRAJ
        if torch.any(m2):
            cnt = int(m2.sum().item())
            turb[m2] = 0.35 * (1.0 if eval_mode else c)
            # Place directly on trajectory starting point to avoid initial step jump
            c_eff = max(0.35, c)
            ph = self.traj_phase[env_ids[m2]]
            w = 0.45 * c_eff
            px = 2.4 * c_eff * torch.sin(2.0 * ph)
            py = 2.0 + 0.40 * c_eff * torch.sin(ph)
            pz = 3.6 * c_eff * torch.sin(ph)
            vx = 2.0 * 2.4 * c_eff * w * torch.cos(2.0 * ph)
            vy = 0.40 * c_eff * w * torch.cos(ph)
            vz = 3.6 * c_eff * w * torch.cos(ph)
            self.sim.pos[env_ids[m2]] = torch.stack([px, py, pz], dim=-1)
            self.sim.vel[env_ids[m2]] = torch.stack([vx, vy, vz], dim=-1)
            yaw0 = torch.atan2(vx, vz)
            self.sim.quat[env_ids[m2]] = euler_to_quat_yxz(
                torch.full((cnt,), 0.14, device=dev), torch.zeros(cnt, device=dev), yaw0
            )

        # Task 3: Stall Upset & Mid-Flight Single-Servo Fault Tolerance
        m3 = tids == TASK_STALL_FAULT
        if torch.any(m3):
            cnt = int(m3.sum().item())
            e3 = env_ids[m3]
            turb[m3] = 0.45 * (1.0 if eval_mode else c)
            # Half start with steep high-AoA stall upset; all experience mid-flight servo fault
            upset_pitch = torch.full((cnt,), 0.62, device=dev) if eval_mode else (0.25 + 0.48 * torch.rand(cnt, device=dev))
            upset_roll = torch.full((cnt,), 0.35, device=dev) if eval_mode else ((torch.rand(cnt, device=dev) * 2.0 - 1.0) * 0.45)
            self.sim.quat[e3] = euler_to_quat_yxz(upset_pitch, upset_roll, torch.zeros(cnt, device=dev))
            self.sim.vel[e3, 2] = 3.2 if eval_mode else (1.5 + 2.5 * torch.rand(cnt, device=dev))
            self.fault_trigger_t[e3] = 1.5 if eval_mode else (0.8 + torch.rand(cnt, device=dev) * 2.5)
            self.fault_wing_idx[e3] = 1 if eval_mode else torch.randint(0, 4, (cnt,), device=dev)  # wing 1 = FR
            self.fault_health_val[e3] = 0.30 if eval_mode else (0.25 + 0.35 * torch.rand(cnt, device=dev))
            self.fault_stuck_rad[e3] = (8.0 * DEG2RAD) if eval_mode else ((torch.rand(cnt, device=dev) * 2.0 - 1.0) * 10.0 * DEG2RAD)

        self.sim.set_wind(wind_base=wind_b, turb_sigma=turb, env_ids=env_ids)
        self.gust_start_t[env_ids] = g_start
        self.gust_dur_t[env_ids] = g_dur
        self.gust_vec[env_ids] = g_vec

        # Initialize observation history buffer with initial frame repeated
        goal = self._compute_goal()
        self.last_base_cmd[env_ids] = self.base_ctrl.compute_action(
            self.sim.pos[env_ids], self.sim.vel[env_ids], self.sim.quat[env_ids], self.sim.omega[env_ids],
            FlightGoal(
                goal.target_pos[env_ids], goal.target_vel[env_ids], goal.target_yaw[env_ids],
                goal.target_speed[env_ids], goal.glide_flag[env_ids], goal.use_pos_ctrl[env_ids],
            ),
        )
        frame = self._build_sensor_frame(goal)
        self.obs_history[env_ids] = frame[env_ids].unsqueeze(1).expand(-1, self.history_len, -1).clone()
        return self._get_obs(goal)

    def _build_sensor_frame(self, goal: FlightGoal) -> torch.Tensor:
        """Build 26-dim realistic onboard sensor frame (strictly NO privileged info!)."""
        b = self.num_envs
        dev = self.device
        R = quat_to_rotmat(self.sim.quat)
        Rt = R.transpose(-1, -2)

        # Gravity direction in body frame: R^T [0, -1, 0]
        g_body = -R[:, 1, :]  # exact 2nd row of R transposed = -R[:, 1, :]
        omega_obs = self.sim.omega / 10.0
        accel_obs = torch.clamp(self.sim.last_body_accel / 20.0, -2.0, 2.0)
        vel_body = torch.bmm(Rt, self.sim.vel.unsqueeze(-1)).squeeze(-1) / 10.0

        if self.sensor_noise:
            omega_obs = omega_obs + torch.randn_like(omega_obs) * 0.008
            accel_obs = accel_obs + torch.randn_like(accel_obs) * 0.015
            vel_body = vel_body + torch.randn_like(vel_body) * 0.012

        # Goal position & velocity error expressed in yaw-aligned heading frame
        _, _, yaw = quat_to_euler_yxz(self.sim.quat)
        cy, sy = torch.cos(yaw), torch.sin(yaw)

        pe = goal.target_pos - self.sim.pos
        pe_h = torch.stack(
            [
                pe[:, 0] * cy - pe[:, 2] * sy,   # left error
                pe[:, 1],                         # altitude error
                pe[:, 0] * sy + pe[:, 2] * cy,   # forward error
            ],
            dim=-1,
        )
        pe_obs = torch.clamp(pe_h / 3.0, -1.5, 1.5) * goal.use_pos_ctrl.unsqueeze(-1)

        ve = goal.target_vel - self.sim.vel
        ve_h = torch.stack(
            [
                ve[:, 0] * cy - ve[:, 2] * sy,
                ve[:, 1],
                ve[:, 0] * sy + ve[:, 2] * cy,
            ],
            dim=-1,
        )
        ve_obs = torch.clamp(ve_h / 5.0, -1.5, 1.5)

        yaw_err = torch.atan2(torch.sin(goal.target_yaw - yaw), torch.cos(goal.target_yaw - yaw))
        dphi_rad = self.sim.psi_h - self.sim.psi_f

        # Compact 26-dim frame
        frame = torch.cat(
            [
                g_body,                                            # 3
                torch.clamp(omega_obs, -2.5, 2.5),                 # 3
                accel_obs,                                         # 3
                torch.clamp(vel_body, -2.0, 2.0),                  # 3
                pe_obs,                                            # 3
                ve_obs,                                            # 3
                torch.sin(yaw_err).unsqueeze(-1),                  # 1
                torch.cos(yaw_err).unsqueeze(-1),                  # 1
                (goal.target_speed / 8.0).unsqueeze(-1),           # 1
                goal.glide_flag.unsqueeze(-1),                     # 1
                torch.sin(self.sim.psi_f).unsqueeze(-1),           # 1
                torch.cos(self.sim.psi_f).unsqueeze(-1),           # 1
                torch.sin(dphi_rad).unsqueeze(-1),                 # 1
                torch.cos(dphi_rad).unsqueeze(-1),                 # 1
            ],
            dim=-1,
        )
        return frame

    def _get_obs(self, goal: FlightGoal) -> Tuple[torch.Tensor, torch.Tensor]:
        b = self.num_envs
        dev = self.device
        actor_obs = self.obs_history.reshape(b, self.actor_obs_dim)

        # Privileged state for Asymmetric Critic (31 dims)
        wind_total = self.sim.wind_base + self.sim.wind_turb + self.sim.wind_gust
        task_oh = torch.nn.functional.one_hot(self.task_id, num_classes=4).float()
        base_norm = torch.stack(
            [
                self.last_base_cmd[:, 0] / 16.5,
                self.last_base_cmd[:, 1] / 180.0,
                self.last_base_cmd[:, 2] / self.cfg.pitch_servo_max,
                self.last_base_cmd[:, 3] / self.cfg.pitch_servo_max,
                self.last_base_cmd[:, 4] / self.cfg.pitch_servo_max,
                self.last_base_cmd[:, 5] / self.cfg.pitch_servo_max,
                self.last_base_cmd[:, 6] / self.cfg.abdomen_pitch_max,
                self.last_base_cmd[:, 7] / self.cfg.abdomen_yaw_max,
            ],
            dim=-1,
        )

        priv = torch.cat(
            [
                wind_total / 4.0,                                  # 3
                self.sim.last_wake_dw.unsqueeze(-1) / 3.0,         # 1
                self.sim.servo_health,                             # 4
                self.sim.servo_stuck_val / self.cfg.pitch_servo_max,  # 4
                (self.sim.mass_scale - 1.0).unsqueeze(-1) * 5.0,   # 1
                (self.sim.aero_scale - 1.0).unsqueeze(-1) * 5.0,   # 1
                (self.sim.wake_scale - 1.0).unsqueeze(-1) * 4.0,   # 1
                (self.sim.cg_offset_z / 0.01).unsqueeze(-1),       # 1
                (self.sim.servo_tau_scale - 1.0).unsqueeze(-1) * 4.0,  # 1
                self.sim.last_stall_ratio.unsqueeze(-1),           # 1
                (self.sim.last_power / 30.0).unsqueeze(-1),        # 1
                task_oh,                                           # 4
                base_norm,                                         # 8
            ],
            dim=-1,
        )
        critic_obs = torch.cat([actor_obs, priv], dim=-1)
        return actor_obs, critic_obs

    def clamp_command(self, u: torch.Tensor) -> torch.Tensor:
        """Clamp an (B, 8) physical command tensor to ODONATA-M200 actuator limits."""
        return torch.stack(
            [
                torch.clamp(u[:, 0], self.cfg.freq_min, self.cfg.freq_max),
                torch.clamp(u[:, 1], self.cfg.dphi_min, self.cfg.dphi_max),
                torch.clamp(u[:, 2], -self.cfg.pitch_servo_max, self.cfg.pitch_servo_max),
                torch.clamp(u[:, 3], -self.cfg.pitch_servo_max, self.cfg.pitch_servo_max),
                torch.clamp(u[:, 4], -self.cfg.pitch_servo_max, self.cfg.pitch_servo_max),
                torch.clamp(u[:, 5], -self.cfg.pitch_servo_max, self.cfg.pitch_servo_max),
                torch.clamp(u[:, 6], -self.cfg.abdomen_pitch_max, self.cfg.abdomen_pitch_max),
                torch.clamp(u[:, 7], -self.cfg.abdomen_yaw_max, self.cfg.abdomen_yaw_max),
            ],
            dim=-1,
        )

    @torch.no_grad()
    def begin_control_step(
        self,
        res_action: torch.Tensor,
    ) -> Tuple[FlightGoal, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prepare one 50 Hz RL step: goal, scheduled gust/fault, base action, and clamped command."""
        res_clipped = torch.clamp(res_action, -1.0, 1.0)
        goal = self._compute_goal()

        # 1) Update scheduled 1-cos discrete gust pulse
        t = self.ep_time
        in_gust = (t >= self.gust_start_t) & (t < self.gust_start_t + self.gust_dur_t)
        gust_phase = torch.clamp((t - self.gust_start_t) / torch.clamp(self.gust_dur_t, min=0.1), 0.0, 1.0)
        gust_env = 0.5 * (1.0 - torch.cos(2.0 * math.pi * gust_phase)) * in_gust.float()
        self.sim.wind_gust = self.gust_vec * gust_env.unsqueeze(-1)

        # 2) Trigger scheduled mid-flight single-servo degradation fault
        trigger_now = (self.task_id == TASK_STALL_FAULT) & (~self.fault_applied) & (t >= self.fault_trigger_t)
        if torch.any(trigger_now):
            idx_f = torch.nonzero(trigger_now, as_tuple=False).squeeze(-1)
            w_idx = self.fault_wing_idx[idx_f]
            self.sim.servo_health[idx_f, w_idx] = self.fault_health_val[idx_f]
            self.sim.servo_stuck_val[idx_f, w_idx] = self.fault_stuck_rad[idx_f]
            self.fault_applied[idx_f] = True

        # 3) Compute classical baseline action & combine with Residual RL action
        u_base = self.base_ctrl.compute_action(self.sim.pos, self.sim.vel, self.sim.quat, self.sim.omega, goal)
        self.last_base_cmd = u_base
        u_total = self.clamp_command(u_base + self.alpha_rl * (res_clipped * self.res_scale.unsqueeze(0)))
        return goal, u_total, u_base, res_clipped

    @torch.no_grad()
    def finish_control_step(
        self,
        goal: FlightGoal,
        u_total: torch.Tensor,
        u_base: torch.Tensor,
        res_clipped: torch.Tensor,
        mean_power: torch.Tensor,
        mean_stall: torch.Tensor,
        auto_reset: bool = True,
        forced_task_on_reset: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Finalize one 50 Hz RL step: reward, termination, history shift, and auto-reset."""
        self.step_count += 1
        self.ep_time += self.control_dt

        # 5) Compute Multi-Task Reward (Tracking + Stability + Aerodynamic Efficiency + Smoothness)
        pitch_up, roll_right, yaw_left = quat_to_euler_yxz(self.sim.quat)
        pos_err = torch.linalg.norm(goal.target_pos - self.sim.pos, dim=-1)
        vel_err = torch.linalg.norm(goal.target_vel - self.sim.vel, dim=-1)
        alt_err = torch.abs(goal.target_pos[:, 1] - self.sim.pos[:, 1])
        yaw_err = torch.abs(torch.atan2(torch.sin(goal.target_yaw - yaw_left), torch.cos(goal.target_yaw - yaw_left)))
        rate_sq = torch.sum(self.sim.omega * self.sim.omega, dim=-1)

        # Position & velocity tracking rewards
        r_pos = torch.exp(-1.1 * pos_err) * goal.use_pos_ctrl + torch.exp(-1.8 * alt_err) * (1.0 - goal.use_pos_ctrl)
        r_vel = torch.exp(-0.85 * vel_err)
        r_yaw = torch.exp(-1.5 * yaw_err)

        # Attitude uprightness & low oscillation
        tilt_err = torch.abs(roll_right) + torch.clamp(torch.abs(pitch_up) - 0.35, min=0.0)
        r_att = torch.exp(-1.6 * tilt_err)

        # Aerodynamic power economy (strongly encourages optimal dPhi & efficient glide!)
        r_power = -0.018 * mean_power
        # Stall avoidance & residual action smoothness
        r_stall = -1.2 * mean_stall
        r_rate = -0.025 * torch.clamp(rate_sq, max=40.0)
        act_diff = torch.sum((res_clipped - self.prev_res_action) ** 2, dim=-1)
        r_smooth = -0.04 * act_diff - 0.01 * torch.sum(res_clipped ** 2, dim=-1)

        reward = 1.6 * r_pos + 1.2 * r_vel + 0.4 * r_yaw + 0.6 * r_att + r_power + r_stall + r_rate + r_smooth + 0.25

        # 6) Termination conditions (crash / flip / out-of-bounds / timeout)
        crashed = (
            (self.sim.pos[:, 1] < 0.20)
            | (self.sim.pos[:, 1] > 12.0)
            | (torch.abs(roll_right) > 1.38)
            | (torch.abs(pitch_up) > 1.32)
            | (pos_err > 12.0) * (goal.use_pos_ctrl > 0.5)
            | (~torch.isfinite(self.sim.pos).all(dim=-1))
        )
        timeout = self.step_count >= self.max_steps
        done = crashed | timeout

        reward = torch.where(crashed, reward - 8.0, reward)
        self.prev_res_action = res_clipped.clone()

        # Shift history and append new sensor frame
        next_goal = self._compute_goal()
        new_frame = self._build_sensor_frame(next_goal)
        self.obs_history = torch.cat([self.obs_history[:, 1:, :], new_frame.unsqueeze(1)], dim=1)

        info = {
            "pos_err": pos_err,
            "vel_err": vel_err,
            "power_W": mean_power,
            "stall_ratio": mean_stall,
            "crashed": crashed,
            "timeout": timeout,
            "task_id": self.task_id.clone(),
            "u_total": u_total,
            "u_base": u_base,
        }

        if auto_reset and torch.any(done):
            done_ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
            self.reset(env_ids=done_ids, forced_task=forced_task_on_reset)

        actor_obs, critic_obs = self._get_obs(self._compute_goal())
        return actor_obs, critic_obs, reward, done, info

    @torch.no_grad()
    def step(
        self,
        res_action: torch.Tensor,
        auto_reset: bool = True,
        forced_task_on_reset: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Execute one 50 Hz RL step (= 10 x 500 Hz unsteady physics substeps)."""
        goal, u_total, u_base, res_clipped = self.begin_control_step(res_action)

        # Step 500 Hz physics substeps & accumulate cycle power/stall metrics
        power_acc = torch.zeros(self.num_envs, device=self.device)
        stall_acc = torch.zeros(self.num_envs, device=self.device)
        for _ in range(self.substeps):
            self.sim.step(u_total, free_flight=True)
            power_acc += self.sim.last_power
            stall_acc += self.sim.last_stall_ratio

        mean_power = power_acc / self.substeps
        mean_stall = stall_acc / self.substeps
        return self.finish_control_step(
            goal, u_total, u_base, res_clipped, mean_power, mean_stall,
            auto_reset=auto_reset, forced_task_on_reset=forced_task_on_reset,
        )
