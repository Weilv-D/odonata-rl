"""GPU-Vectorized Multi-Task Residual RL Environment for ODONATA-M200.

Covers all 4 benchmark flight tasks in one unified goal-conditioned POMDP:
  0 (HOVER_GUST)    : Position hold hover under 3D Dryden turbulence & 1-cos gusts
  1 (ENVELOPE_TRANS): Full-envelope Hover <-> Cruise <-> Glide speed transition & optimal dPhi
  2 (AGILE_TRAJ)    : 3D Figure-8 agile trajectory tracking & coordinated banked turns
  3 (STALL_FAULT)   : High-AoA stall upset recovery & mid-flight single-servo degradation

Observation space (Asymmetric Actor-Critic + Identifiable RMA Estimator):
  - Actor obs  : H stacked frames (default H=20 -> 0.40 s @ 50 Hz) of 500 Hz anti-aliased
                 onboard IMU/VIO sensors + slow CPG envelope state + alpha_RL + causal prev action
                 (H * 42 dims; strictly hardware deployable, zero high-freq psi_f aliasing)
  - Critic obs : Actor history + 31-dim privileged simulator ground truth (wind, wake downwash,
                 servo health/stuck state, DR physics params, task one-hot, base action)
  - Est target : 8-dim physically identifiable latent target (3D wind, effective lift-to-weight
                 ratio aero_scale/mass_scale, 4-wing servo health)

Action space (Dynamic-Gated Residual Policy Learning, 9-DoF):
  - a[0:8] in [-1, 1]^8 : 8-DoF cycle-envelope residual commands (smoothly realized by 500 Hz CPG)
  - a[8]   in [-1, 1]   : dynamic base-mixer attenuation gate g_base in [0.15, 1.0]
  - eff_gate = 1 - alpha_RL * (1 - g_base) (strictly 1.0 when alpha_RL = 0.0!)
  - u_total  = clip(u_base_gated + alpha_RL * (scale_res * a[0:8]))
  - the gate scales only the feedback part (servo increments) of the classical base; the trim part of
    the servo commands is never scaled

Sensing: the onboard sample (anti-aliased 12 Hz gyro / accel, noisy velocity, position and attitude
truth) is drawn once per control step by sense() and read by both the network frame and the classical
base controller.
"""
from __future__ import annotations

from dataclasses import dataclass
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

# Onboard readout noise (standard deviation) added to the filtered signals
GYRO_NOISE_STD = 0.08    # rad/s
ACCEL_NOISE_STD = 0.30   # m/s^2
VEL_NOISE_STD = 0.096    # m/s


@dataclass
class SensedState:
    """One onboard sensor sample, shared by the network front-end and the classical base."""
    pos: torch.Tensor     # (B, 3) truth
    vel: torch.Tensor     # (B, 3) truth + white noise, world frame
    quat: torch.Tensor    # (B, 4) truth
    omega: torch.Tensor   # (B, 3) anti-aliased gyro + white noise, body frame
    accel: torch.Tensor   # (B, 3) anti-aliased specific force + white noise, body frame
    f_act: torch.Tensor   # (B,) flap-rate envelope of the CPG drive [Hz]


class OdonataResidualEnv:
    """Batch-vectorized multi-task Residual RL environment on CPU or CUDA."""

    def __init__(
        self,
        cfg: OdonataConfig,
        num_envs: int = 512,
        device: str | torch.device = "cpu",
        control_dt: float = 0.02,      # 50 Hz cycle-envelope RL control loop
        physics_dt: float = 0.002,     # 500 Hz continuous CPG & unsteady physics (10 substeps / RL step)
        history_len: int = 20,         # 0.40 s @ 50 Hz (~5-6 flapping cycles)
        episode_length_s: float = 10.0,
        alpha_rl: float = 1.0,
        sensor_noise: bool = True,
        randomize_alpha: bool = False,
        base_mode: str = "residual",   # "residual" | "pure_rl"
        use_gate: bool = True,         # False -> 8-DoF pure residual (g_eff == 1.0)
    ) -> None:
        if base_mode not in ("residual", "pure_rl"):
            raise ValueError(f"Unsupported base_mode '{base_mode}', expected 'residual' or 'pure_rl'")
        self.cfg = cfg
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.control_dt = control_dt
        self.physics_dt = physics_dt
        self.substeps = max(1, int(round(control_dt / physics_dt)))
        self.history_len = history_len
        self.max_steps = int(round(episode_length_s / control_dt))
        self.base_mode = base_mode
        self.use_gate = bool(use_gate) and (base_mode == "residual")
        eff_alpha_init = 1.0 if base_mode == "pure_rl" else float(alpha_rl)
        self._alpha_rl = eff_alpha_init
        self.alpha_rl_env = torch.full((num_envs,), eff_alpha_init, dtype=torch.float32, device=self.device)
        self.randomize_alpha = bool(randomize_alpha) and (base_mode == "residual")
        self.sensor_noise = sensor_noise

        self.sim = VectorizedDragonflySim(cfg, num_envs=num_envs, dt=physics_dt, device=self.device)
        self.base_ctrl = ClassicalDragonflyController(cfg, device=self.device, num_envs=num_envs)

        # Residual physical action bounds (8-DoF cycle-envelope modulation)
        self.res_scale = torch.tensor(
            [
                4.8,               # df_cmd [Hz]
                90.0,              # ddphi_cmd [deg]
                22.0 * DEG2RAD,    # dtheta_FL [rad]
                22.0 * DEG2RAD,    # dtheta_FR [rad]
                22.0 * DEG2RAD,    # dtheta_HL [rad]
                22.0 * DEG2RAD,    # dtheta_HR [rad]
                18.0 * DEG2RAD,    # dabd_pitch [rad]
                18.0 * DEG2RAD,    # dabd_yaw [rad]
            ],
            dtype=torch.float32,
            device=self.device,
        )
        # Full-range deadzone-free linear mapping for pure_rl: a in [-1, 1]^8 -> physical envelope limits
        self.pure_center = torch.tensor(
            [
                0.5 * (cfg.freq_min + cfg.freq_max),
                0.5 * (cfg.dphi_min + cfg.dphi_max),
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            dtype=torch.float32,
            device=self.device,
        )
        self.pure_half = torch.tensor(
            [
                0.5 * (cfg.freq_max - cfg.freq_min),
                0.5 * (cfg.dphi_max - cfg.dphi_min),
                cfg.pitch_servo_max,
                cfg.pitch_servo_max,
                cfg.pitch_servo_max,
                cfg.pitch_servo_max,
                cfg.abdomen_pitch_max,
                cfg.abdomen_yaw_max,
            ],
            dtype=torch.float32,
            device=self.device,
        )

        # Observation & action dimensions
        self.frame_dim = 42
        self.actor_obs_dim = self.frame_dim * self.history_len
        self.priv_dim = 31
        self.est_dim = 8  # [wind_x, wind_y, wind_z, lift_to_weight_ratio, h_FL, h_FR, h_HL, h_HR]
        self.critic_obs_dim = self.actor_obs_dim + self.priv_dim
        self.action_dim = 9 if self.use_gate else 8

        # Per-env task & episode buffers
        self.curriculum_level = 1.0
        self.task_id = torch.zeros((num_envs,), dtype=torch.long, device=self.device)
        self.step_count = torch.zeros((num_envs,), dtype=torch.long, device=self.device)
        self.ep_time = torch.zeros((num_envs,), dtype=torch.float32, device=self.device)
        self.prev_res_action = torch.zeros((num_envs, 8), dtype=torch.float32, device=self.device)
        self.prev_base_gate = torch.ones((num_envs,), dtype=torch.float32, device=self.device)
        self.last_base_cmd = torch.zeros((num_envs, 8), dtype=torch.float32, device=self.device)
        self.last_base_trim = torch.zeros((num_envs, 8), dtype=torch.float32, device=self.device)
        self.obs_history = torch.zeros((num_envs, history_len, self.frame_dim), dtype=torch.float32, device=self.device)

        # Onboard sensor sample of the current control step (written by sense())
        self._all_ids = torch.arange(num_envs, device=self.device)
        self._sens_omega = torch.zeros((num_envs, 3), dtype=torch.float32, device=self.device)
        self._sens_accel = torch.zeros((num_envs, 3), dtype=torch.float32, device=self.device)
        self._sens_vel = torch.zeros((num_envs, 3), dtype=torch.float32, device=self.device)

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

    @property
    def alpha_rl(self) -> float:
        return self._alpha_rl

    @alpha_rl.setter
    def alpha_rl(self, value: float) -> None:
        self._alpha_rl = float(max(0.0, min(1.0, value)))
        self.alpha_rl_env.fill_(self._alpha_rl)

    def set_curriculum(self, level: float) -> None:
        self.curriculum_level = float(max(0.0, min(1.0, level)))

    def _compute_goal(self) -> FlightGoal:
        """Compute time-varying target_pos, target_vel, target_yaw, target_speed, glide_flag."""
        b = self.num_envs
        dev = self.device
        t = self.ep_time

        t_pos = self.anchor_pos.clone()
        t_look = self.anchor_pos.clone()
        t_vel = torch.zeros((b, 3), dtype=torch.float32, device=dev)
        t_yaw = torch.zeros((b,), dtype=torch.float32, device=dev)
        t_spd = torch.zeros((b,), dtype=torch.float32, device=dev)
        g_flg = torch.zeros((b,), dtype=torch.float32, device=dev)
        u_pos = torch.ones((b,), dtype=torch.float32, device=dev)

        # Task 0: Hover + Gust -> stay at anchor_pos [0, 2.0, 0], zero vel
        # (already default!)

        # Task 1: Full-Envelope Transition (Hover 0 -> Cruise 5.5 -> Glide 6.8 -> Cruise 5.0 -> Hover 0)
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
            # Keep altitude gently gliding down -0.30 m/s in glide, level otherwise
            vy1 = torch.where(glide1 > 0.5, torch.full_like(t1, -0.30), torch.zeros_like(t1))
            t_spd[m1] = spd1
            g_flg[m1] = glide1
            u_pos[m1] = 0.0  # direct velocity & altitude tracking
            y_ref = torch.clamp(2.5 - 0.30 * torch.clamp(t1 - 5.0, 0.0, 2.2), min=1.4)
            t_vel[m1, 0] = -0.8 * self.sim.pos[m1, 0]  # keep centerline X=0
            t_vel[m1, 1] = torch.clamp(1.3 * (y_ref - self.sim.pos[m1, 1]) + vy1, -2.0, 2.0)
            t_vel[m1, 2] = spd1
            # True cross-track + altitude target (zero artificial longitudinal offset)
            t_pos[m1, 0] = 0.0
            t_pos[m1, 1] = y_ref
            t_pos[m1, 2] = self.sim.pos[m1, 2]
            t_look[m1, 0] = 0.0
            t_look[m1, 1] = torch.clamp(y_ref + vy1 * 0.35, min=1.4)
            t_look[m1, 2] = self.sim.pos[m1, 2] + spd1 * 0.35

        # Task 2: 3D Agile Figure-8 Trajectory & Banked Turns (with 0.35s turn lookahead)
        m2 = self.task_id == TASK_AGILE_TRAJ
        if torch.any(m2):
            c = max(0.35, self.curriculum_level)
            w = 0.45 * c
            ang = w * t[m2] + self.traj_phase[m2]
            ang_f = ang + w * 0.35
            rx = 2.4 * c
            rz = 3.6 * c
            ry = 0.40 * c

            px = rx * torch.sin(2.0 * ang)
            py = 2.0 + ry * torch.sin(ang)
            pz = rz * torch.sin(ang)

            lx = rx * torch.sin(2.0 * ang_f)
            ly = 2.0 + ry * torch.sin(ang_f)
            lz = rz * torch.sin(ang_f)

            vx = 2.0 * rx * w * torch.cos(2.0 * ang)
            vy = ry * w * torch.cos(ang)
            vz = rz * w * torch.cos(ang)

            t_pos[m2] = torch.stack([px, py, pz], dim=-1)
            t_look[m2] = torch.stack([lx, ly, lz], dim=-1)
            t_vel[m2] = torch.stack([vx, vy, vz], dim=-1)
            t_yaw[m2] = torch.atan2(vx, vz)
            t_spd[m2] = torch.sqrt(vx * vx + vz * vz + 1e-6)
            u_pos[m2] = 1.0

        # Task 3: Stall Recovery & Single-Servo Fault Tolerance
        m3 = self.task_id == TASK_STALL_FAULT
        if torch.any(m3):
            t_pos[m3] = self.anchor_pos[m3]
            t_look[m3] = self.anchor_pos[m3]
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
            lookahead_pos=t_look,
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
        self.prev_base_gate[env_ids] = 1.0
        self.fault_applied[env_ids] = False
        self.base_ctrl.reset(env_ids)

        # Optional alpha_RL safety-fade domain randomization during training
        if self.randomize_alpha and (not eval_mode):
            u_a = torch.rand(n, device=dev)
            rand_alpha = 0.25 + 0.75 * torch.rand(n, device=dev)
            self.alpha_rl_env[env_ids] = torch.where(u_a < 0.60, torch.ones(n, device=dev), rand_alpha)
        else:
            self.alpha_rl_env[env_ids] = self._alpha_rl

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
        self.sense(env_ids)
        if self.base_mode == "pure_rl":
            self.last_base_cmd[env_ids] = 0.0
            self.last_base_trim[env_ids] = 0.0
        else:
            sensed = self.sensed
            self.last_base_cmd[env_ids] = self.base_ctrl.compute_action(
                sensed.pos[env_ids], sensed.vel[env_ids], sensed.quat[env_ids], sensed.omega[env_ids],
                FlightGoal(
                    goal.target_pos[env_ids], goal.target_vel[env_ids], goal.target_yaw[env_ids],
                    goal.target_speed[env_ids], goal.glide_flag[env_ids], goal.use_pos_ctrl[env_ids],
                    lookahead_pos=goal.lookahead_pos[env_ids] if goal.lookahead_pos is not None else None,
                ),
                update_latch=False,
                state_ids=env_ids,
                flap_freq=sensed.f_act[env_ids],
            )
            self.last_base_trim[env_ids] = self.base_ctrl.last_trim
        frame = self._build_sensor_frame(goal)
        self.obs_history[env_ids] = frame[env_ids].unsqueeze(1).expand(-1, self.history_len, -1).clone()
        return self._get_obs(goal)

    @property
    def sensed(self) -> SensedState:
        """Latest onboard sensor sample: position / attitude truth, noisy filtered velocity and gyro."""
        return SensedState(
            pos=self.sim.pos, vel=self._sens_vel, quat=self.sim.quat, omega=self._sens_omega, accel=self._sens_accel,
            f_act=self.sim.f_act,
        )

    def sense(self, env_ids: Optional[torch.Tensor] = None) -> SensedState:
        """Sample the onboard sensors at the current simulator state.

        Called once per control step; the network frame and the classical base read the same
        gyro and accelerometer carry white readout noise when sensor_noise is on. The flap-rate
        envelope is the same CPG state the network frame reads.
        """
        idx = self._all_ids if env_ids is None else env_ids
        omega = self.sim.imu_omega_filt[idx]
        vel = self.sim.vel[idx]
        accel = self.sim.imu_accel_filt[idx]
        if self.sensor_noise:
            omega = omega + torch.randn_like(omega) * GYRO_NOISE_STD
            vel = vel + torch.randn_like(vel) * VEL_NOISE_STD
            accel = accel + torch.randn_like(accel) * ACCEL_NOISE_STD
        self._sens_omega[idx] = omega
        self._sens_vel[idx] = vel
        self._sens_accel[idx] = accel
        return self.sensed

    def _build_sensor_frame(self, goal: FlightGoal) -> torch.Tensor:
        """Build 42-dim anti-aliased onboard sensor + envelope + causal action frame from the last sample."""
        R = quat_to_rotmat(self.sim.quat)
        Rt = R.transpose(-1, -2)

        # Gravity direction in body frame + 500 Hz anti-aliased IMU gyro/accel (fc=12 Hz Butterworth)
        g_body = -R[:, 1, :]
        omega_obs = self._sens_omega / 10.0
        accel_obs = torch.clamp(self._sens_accel / 20.0, -2.0, 2.0)
        vel_body = torch.bmm(Rt, self._sens_vel.unsqueeze(-1)).squeeze(-1) / 8.0

        # Goal position, lookahead & velocity error expressed in yaw-aligned heading frame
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
        # Keep altitude & cross-track error visible even when use_pos_ctrl=0 (mask only longitudinal z)
        pos_mask = torch.stack(
            [
                torch.ones_like(goal.use_pos_ctrl),
                torch.ones_like(goal.use_pos_ctrl),
                goal.use_pos_ctrl,
            ],
            dim=-1,
        )
        pe_fine = torch.tanh(pe_h / 0.8) * pos_mask
        pe_coarse = torch.tanh(pe_h / 4.5) * pos_mask

        look_pos = goal.lookahead_pos if goal.lookahead_pos is not None else goal.target_pos
        le = look_pos - self.sim.pos
        le_h = torch.stack(
            [
                le[:, 0] * cy - le[:, 2] * sy,
                le[:, 1],
                le[:, 0] * sy + le[:, 2] * cy,
            ],
            dim=-1,
        )
        look_obs = torch.tanh(le_h / 4.0)

        ve = goal.target_vel - self._sens_vel
        ve_h = torch.stack(
            [
                ve[:, 0] * cy - ve[:, 2] * sy,
                ve[:, 1],
                ve[:, 0] * sy + ve[:, 2] * cy,
            ],
            dim=-1,
        )
        ve_obs = torch.tanh(ve_h / 4.0)

        yaw_err = torch.atan2(torch.sin(goal.target_yaw - yaw), torch.cos(goal.target_yaw - yaw))
        dphi_rad = self.sim.psi_h - self.sim.psi_f
        f_obs = (self.sim.f_act / self.cfg.freq_max).unsqueeze(-1)

        # Compact 42-dim closed-loop envelope frame (omits high-freq psi_f to avoid intra-stroke aliasing)
        frame = torch.cat(
            [
                g_body,                                            # 3
                torch.clamp(omega_obs, -2.5, 2.5),                 # 3 (anti-aliased gyro)
                accel_obs,                                         # 3 (anti-aliased accel)
                torch.clamp(vel_body, -2.0, 2.0),                  # 3
                pe_fine,                                           # 3
                pe_coarse,                                         # 3
                ve_obs,                                            # 3
                look_obs,                                          # 3
                torch.sin(yaw_err).unsqueeze(-1),                  # 1
                torch.cos(yaw_err).unsqueeze(-1),                  # 1
                (goal.target_speed / 8.0).unsqueeze(-1),           # 1
                goal.glide_flag.unsqueeze(-1),                     # 1
                goal.use_pos_ctrl.unsqueeze(-1),                   # 1
                torch.sin(dphi_rad).unsqueeze(-1),                 # 1 (slow envelope dPhi)
                torch.cos(dphi_rad).unsqueeze(-1),                 # 1
                f_obs,                                             # 1 (slow envelope freq)
                self.alpha_rl_env.unsqueeze(-1),                   # 1 (known CH6 safety gain)
                self.prev_res_action,                              # 8 (causal prev 8-DoF residual)
                self.prev_base_gate.unsqueeze(-1),                 # 1 (causal prev base gate)
            ],
            dim=-1,
        )
        return frame

    def get_privileged_targets(self) -> torch.Tensor:
        """Return 8-dim physically identifiable RMA targets (resolves mass vs aero nullspace)."""
        wind_total = self.sim.wind_base + self.sim.wind_turb + self.sim.wind_gust
        tw_ratio = (self.sim.aero_scale / torch.clamp(self.sim.mass_scale, min=0.5) - 1.0) * 3.0
        return torch.cat(
            [
                torch.clamp(wind_total / 4.0, -2.0, 2.0),          # 3: external wind [wx, wy, wz]
                torch.clamp(tw_ratio, -2.0, 2.0).unsqueeze(-1),    # 1: identifiable lift-to-weight ratio
                self.sim.servo_health,                             # 4: per-wing servo health [FL, FR, HL, HR]
            ],
            dim=-1,
        )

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

    @staticmethod
    def decode_base_gate(action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Split 9-DoF policy action into (res_8 in [-1, 1]^8, g_base in [0.15, 1.0]).

        Accepts legacy 8-DoF tensors cleanly (defaults g_base = 1.0).
        """
        res_8 = torch.clamp(action[:, :8], -1.0, 1.0)
        if action.shape[-1] >= 9:
            a_gate = torch.clamp(action[:, 8], -1.0, 1.0)
            g_base = 1.0 - 0.85 * torch.sigmoid(2.5 * a_gate - 0.6)
        else:
            g_base = torch.ones((action.shape[0],), dtype=action.dtype, device=action.device)
        return res_8, g_base

    def decode_pure_rl(self, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Map full-range normalized 8-DoF action in [-1, 1]^8 directly to physical actuator limits."""
        a8 = torch.clamp(action[:, :8], -1.0, 1.0)
        u_total = self.clamp_command(self.pure_center.unsqueeze(0) + a8 * self.pure_half.unsqueeze(0))
        g_one = torch.ones((action.shape[0],), dtype=action.dtype, device=action.device)
        return u_total, a8, g_one

    def combine_base_and_residual(
        self,
        u_base: torch.Tensor,
        action: torch.Tensor,
        alpha_env: Optional[torch.Tensor] = None,
        u_trim: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Blend classical base with optional dynamic base-mixer gate and 8-DoF residual.

        Guarantees exact u_total == u_base whenever alpha_env == 0.0. When `use_gate=False`,
        `eff_gate == 1.0` strictly and only the 8-DoF residual is added.
        """
        if self.use_gate:
            res_8, g_base = self.decode_base_gate(action)
        else:
            res_8 = torch.clamp(action[:, :8], -1.0, 1.0)
            g_base = torch.ones((action.shape[0],), dtype=action.dtype, device=action.device)
        a_vec = self.alpha_rl_env if alpha_env is None else alpha_env
        eff_gate = 1.0 - a_vec * (1.0 - g_base)
        trim = self.last_base_trim if u_trim is None else u_trim
        u_base_gated = u_base.clone()
        u_base_gated[:, 2:8] = trim[:, 2:8] + eff_gate.unsqueeze(-1) * (u_base[:, 2:8] - trim[:, 2:8])
        u_total = self.clamp_command(u_base_gated + a_vec.unsqueeze(-1) * (res_8 * self.res_scale.unsqueeze(0)))
        return u_total, res_8, eff_gate

    @torch.no_grad()
    def begin_control_step(
        self,
        res_action: torch.Tensor,
    ) -> Tuple[FlightGoal, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prepare one 50 Hz RL step: goal, scheduled gust/fault, base action, and gated command.

        Reads the onboard sample of sense(); call sense() once per control step beforehand.
        """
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

        # 3) Control law: pure RL direct envelope vs classical base + residual
        if self.base_mode == "pure_rl":
            u_base = torch.zeros((self.num_envs, 8), dtype=torch.float32, device=self.device)
            self.last_base_cmd = u_base
            self.last_base_trim = u_base
            u_total, res_8, g_base = self.decode_pure_rl(res_action)
            return goal, u_total, u_base, res_8, g_base

        sensed = self.sensed
        u_base = self.base_ctrl.compute_action(
            sensed.pos, sensed.vel, sensed.quat, sensed.omega, goal,
            integ_scale=1.0 - self.alpha_rl_env, flap_freq=sensed.f_act,
        )
        self.last_base_cmd = u_base
        self.last_base_trim = self.base_ctrl.last_trim
        u_total, res_8, g_base = self.combine_base_and_residual(u_base, res_action)
        return goal, u_total, u_base, res_8, g_base

    @torch.no_grad()
    def finish_control_step(
        self,
        goal: FlightGoal,
        u_total: torch.Tensor,
        u_base: torch.Tensor,
        res_clipped: torch.Tensor,
        mean_power: torch.Tensor,
        mean_stall: torch.Tensor,
        base_gate: Optional[torch.Tensor] = None,
        auto_reset: bool = True,
        forced_task_on_reset: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Finalize one 50 Hz RL step: reward, termination, history shift, and auto-reset."""
        self.step_count += 1
        self.ep_time += self.control_dt
        g_base = base_gate if base_gate is not None else torch.ones(self.num_envs, device=self.device)

        # 5) Compute Multi-Scale Dense Tracking + Regime-Aware Efficiency Reward
        pitch_up, roll_right, yaw_left = quat_to_euler_yxz(self.sim.quat)
        pos_err = torch.linalg.norm(goal.target_pos - self.sim.pos, dim=-1)
        vel_err = torch.linalg.norm(goal.target_vel - self.sim.vel, dim=-1)
        alt_err = torch.abs(goal.target_pos[:, 1] - self.sim.pos[:, 1])
        x_err = torch.abs(goal.target_pos[:, 0] - self.sim.pos[:, 0])
        yaw_err = torch.abs(torch.atan2(torch.sin(goal.target_yaw - yaw_left), torch.cos(goal.target_yaw - yaw_left)))
        rate_sq = torch.sum(self.sim.omega * self.sim.omega, dim=-1)

        # Multi-scale position tracking (dense linear pull + coarse + fine lock -> zero flat-tail hacking!)
        r_pos_3d = (
            1.6 * torch.exp(-2.6 * pos_err)
            + 1.1 * torch.exp(-0.45 * pos_err)
            - 0.35 * torch.clamp(pos_err, max=10.0)
        )
        r_pos_corridor = (
            1.6 * torch.exp(-2.5 * alt_err)
            + 0.8 * torch.exp(-1.5 * x_err)
            - 0.35 * torch.clamp(alt_err + 0.5 * x_err, max=6.0)
        )
        r_pos = r_pos_3d * goal.use_pos_ctrl + r_pos_corridor * (1.0 - goal.use_pos_ctrl)
        r_vel = 1.4 * torch.exp(-1.1 * vel_err) - 0.14 * torch.clamp(vel_err, max=8.0)
        r_yaw = 0.65 * torch.exp(-2.0 * yaw_err)

        # Attitude uprightness & angular rate damping
        tilt_err = torch.abs(roll_right) + torch.clamp(torch.abs(pitch_up) - 0.50, min=0.0)
        r_att = 0.35 * torch.exp(-1.6 * tilt_err)

        # Regime-aware aerodynamic power economy (heavier in cruise so RL discovers UVLM swirl-recovery dPhi)
        is_cruise = ((goal.target_speed > 3.2) & (goal.glide_flag < 0.5)).float()
        power_coef = 0.010 + 0.022 * is_cruise
        r_power = -power_coef * mean_power

        # Stall avoidance, smooth envelope residuals & gentle gate parsimony
        r_stall = -1.1 * mean_stall
        r_rate = -0.016 * torch.clamp(rate_sq, max=40.0)
        act_diff = torch.sum((res_clipped - self.prev_res_action) ** 2, dim=-1)
        gate_diff = (g_base - self.prev_base_gate) ** 2
        if self.base_mode == "pure_rl":
            # Do not penalize non-zero nominal flapping frequency / phase offset in direct full-range control
            r_smooth = -0.032 * act_diff - 0.008 * torch.sum(res_clipped[:, 2:8] ** 2, dim=-1)
        else:
            r_smooth = -0.032 * act_diff - 0.008 * torch.sum(res_clipped ** 2, dim=-1) - 0.002 * (1.0 - g_base) ** 2 - 0.01 * gate_diff

        reward = r_pos + r_vel + r_yaw + r_att + r_power + r_stall + r_rate + r_smooth + 0.10

        # 6) Termination conditions (separate true crash termination vs finite-horizon timeout truncation!)
        crashed = (
            (self.sim.pos[:, 1] < 0.20)
            | (self.sim.pos[:, 1] > 12.0)
            | (torch.abs(roll_right) > 1.38)
            | (torch.abs(pitch_up) > 1.32)
            | ((pos_err > 12.0) & (goal.use_pos_ctrl > 0.5))
            | (~torch.isfinite(self.sim.pos).all(dim=-1))
        )
        timeout = self.step_count >= self.max_steps
        truncated = timeout & (~crashed)
        done = crashed | timeout

        reward = torch.where(crashed, reward - 15.0, reward)
        self.prev_res_action = res_clipped.clone()
        self.prev_base_gate = g_base.clone()

        # Shift history and append new sensor frame of the post-physics onboard sample
        next_goal = self._compute_goal()
        self.sense()
        new_frame = self._build_sensor_frame(next_goal)
        self.obs_history = torch.cat([self.obs_history[:, 1:, :], new_frame.unsqueeze(1)], dim=1)

        # Capture pre-reset terminal observations for exact infinite-horizon timeout value bootstrapping
        final_actor_obs, final_critic_obs = self._get_obs(next_goal)

        info = {
            "pos_err": pos_err,
            "vel_err": vel_err,
            "power_W": mean_power,
            "stall_ratio": mean_stall,
            "crashed": crashed,
            "terminated": crashed,
            "timeout": timeout,
            "truncated": truncated,
            "task_id": self.task_id.clone(),
            "u_total": u_total,
            "u_base": u_base,
            "base_gate": g_base,
            "final_actor_obs": final_actor_obs,
            "final_critic_obs": final_critic_obs,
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
        """Execute one 50 Hz RL step (= 10 x 500 Hz continuous CPG unsteady physics substeps)."""
        goal, u_total, u_base, res_clipped, g_base = self.begin_control_step(res_action)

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
            base_gate=g_base, auto_reset=auto_reset, forced_task_on_reset=forced_task_on_reset,
        )
