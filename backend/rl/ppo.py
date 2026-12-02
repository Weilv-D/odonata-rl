"""Asymmetric Recurrent/TCN Residual PPO Trainer & Compact Deployable Network.

Architecture & Algorithmic Design:
  - Supports multi-scale dilated 1D-TCN, lightweight 1-layer GRU, and single-frame MLP encoders
    (~36-37K deployable Actor parameters) operating strictly on 500 Hz anti-aliased onboard
    IMU/VIO + slow CPG envelope + alpha_RL + causal previous-action history
  - Joint Auxiliary Physical Estimator Head supervised on 8 physically identifiable targets:
    3D wind, effective lift-to-weight ratio (aero_scale/mass_scale), and fault-weighted
    4-wing servo health
  - Pure 8-DoF residual action output: u_total = clip(u_base + alpha_RL * (s_res * a_res))
  - Asymmetric Privileged Critic with LayerNorm and unclipped value regression
  - Infinite-horizon timeout value bootstrapping + alpha_RL safety-fade domain randomization
  - Adaptive KL learning-rate scheduling + deterministic 4-task checkpoint selection
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Literal, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from backend.aero.config import OdonataConfig
from backend.control.classical_controller import CONTROLLER_TAG, SENSING_TAG
from .env import OdonataResidualEnv, TASK_NAMES


EncoderType = Literal["tcn", "gru", "mlp"]
BaseMode = Literal["residual", "pure_rl"]
CriticMode = Literal["asymmetric", "symmetric"]


class RunningMeanStd(nn.Module):
    """Online Welford observation normalizer persisted inside checkpoints."""

    def __init__(self, shape: int, eps: float = 1e-4) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(shape, dtype=torch.float32))
        self.register_buffer("var", torch.ones(shape, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(eps, dtype=torch.float32))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0, unbiased=False)
        batch_count = float(x.shape[0])

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta ** 2) * (self.count * batch_count / tot_count)
        self.mean.copy_(new_mean)
        self.var.copy_(torch.clamp(m2 / tot_count, min=1e-3))
        self.count.copy_(tot_count)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-6), -8.0, 8.0)


def _ortho_init(layer: nn.Module, gain: float = math.sqrt(2.0)) -> nn.Module:
    if isinstance(layer, (nn.Linear, nn.Conv1d)):
        nn.init.orthogonal_(layer.weight, gain=gain)
        if layer.bias is not None:
            nn.init.constant_(layer.bias, 0.0)
    return layer


class AsymmetricResidualActorCritic(nn.Module):
    """Compact GRU/TCN/MLP Deployable Actor (~36-37K params) + RMA Estimator + Critic."""

    def __init__(
        self,
        actor_obs_dim: int,
        critic_obs_dim: int,
        action_dim: int = 8,
        actor_hidden: int = 96,
        critic_hidden: int = 256,
        symmetric_critic: bool = False,
        no_history_actor: bool = False,
        frame_dim: int = 41,
        history_len: int = 20,
        est_dim: int = 8,
        encoder_type: EncoderType = "gru",
        base_mode: BaseMode = "residual",
    ) -> None:
        super().__init__()
        self.actor_obs_dim = actor_obs_dim
        self.critic_obs_dim = actor_obs_dim if symmetric_critic else critic_obs_dim
        self.action_dim = action_dim
        self.symmetric_critic = symmetric_critic
        self.no_history_actor = no_history_actor
        self.frame_dim = frame_dim
        self.history_len = history_len if (history_len * frame_dim == actor_obs_dim) else max(1, actor_obs_dim // frame_dim)
        self.est_dim = est_dim
        self.encoder_type: EncoderType = encoder_type
        self.base_mode: BaseMode = base_mode
        self.latent_dim = 32

        self.actor_rms = RunningMeanStd(actor_obs_dim)
        self.critic_rms = RunningMeanStd(self.critic_obs_dim)

        # Temporal / Single-Frame Encoder (parameter-matched ~36.2K-37.1K deployable Actor params)
        self.gru: Optional[nn.GRU] = None
        self.tcn: Optional[nn.Sequential] = None
        self.mlp_enc: Optional[nn.Sequential] = None
        if encoder_type == "gru":
            self.gru = nn.GRU(input_size=frame_dim, hidden_size=64, num_layers=1, batch_first=True)
            for name, param in self.gru.named_parameters():
                if "weight_ih" in name:
                    nn.init.orthogonal_(param)
                elif "weight_hh" in name:
                    nn.init.orthogonal_(param)
                elif "bias" in name:
                    nn.init.constant_(param, 0.0)
            self.latent_proj = nn.Sequential(
                _ortho_init(nn.Linear(64, self.latent_dim)),
                nn.ELU(),
            )
        elif encoder_type == "tcn":
            ch = 48 if self.history_len >= 16 else 60
            layers: List[nn.Module] = [
                _ortho_init(nn.Conv1d(frame_dim, ch, kernel_size=3, padding=1)),
                nn.ELU(),
                _ortho_init(nn.Conv1d(ch, ch, kernel_size=3, dilation=2, padding=2)),
                nn.ELU(),
            ]
            if self.history_len >= 16:
                layers.extend([
                    _ortho_init(nn.Conv1d(ch, ch, kernel_size=3, dilation=4, padding=4)),
                    nn.ELU(),
                ])
            self.tcn = nn.Sequential(*layers)
            self.latent_proj = nn.Sequential(
                _ortho_init(nn.Linear(2 * ch, self.latent_dim)),
                nn.ELU(),
            )
        elif encoder_type == "mlp":
            self.mlp_enc = nn.Sequential(
                _ortho_init(nn.Linear(frame_dim, 116)),
                nn.ELU(),
                _ortho_init(nn.Linear(116, 116)),
                nn.ELU(),
            )
            self.latent_proj = nn.Sequential(
                _ortho_init(nn.Linear(116, self.latent_dim)),
                nn.ELU(),
            )
        else:
            raise ValueError(f"Unsupported encoder_type '{encoder_type}'")

        # Auxiliary RMA Privileged Estimator Head (supervised on 8 identifiable physical targets)
        self.estimator_head = _ortho_init(nn.Linear(self.latent_dim, est_dim), gain=0.5)

        # Compact Deployable Actor Head: [current_frame (41), z_hist (32)] -> 96 -> 64 -> action_dim
        self.actor_head = nn.Sequential(
            _ortho_init(nn.Linear(frame_dim + self.latent_dim, actor_hidden)),
            nn.ELU(),
            _ortho_init(nn.Linear(actor_hidden, 64)),
            nn.ELU(),
            _ortho_init(nn.Linear(64, action_dim), gain=0.01),
        )
        with torch.no_grad():
            last_lin = self.actor_head[-1]
            assert isinstance(last_lin, nn.Linear)
            if self.base_mode == "pure_rl":
                # Center initial pure-RL output near hover flight trim (~11.7 Hz, ~135 deg) so early
                # exploration is not handicapped by a zero-centered frequency mapping
                last_lin.bias[0] = 0.42
                last_lin.bias[1] = 0.50

        # Moderate initial exploration std (~0.32 in normalized action space)
        self.log_std = nn.Parameter(torch.full((action_dim,), -1.14, dtype=torch.float32))

        # Critic with LayerNorm (discarded at deployment)
        self.critic_net = nn.Sequential(
            _ortho_init(nn.Linear(self.critic_obs_dim, critic_hidden)),
            nn.LayerNorm(critic_hidden),
            nn.ELU(),
            _ortho_init(nn.Linear(critic_hidden, critic_hidden)),
            nn.LayerNorm(critic_hidden),
            nn.ELU(),
            _ortho_init(nn.Linear(critic_hidden, 1), gain=1.0),
        )

    def count_actor_parameters(self) -> int:
        """Count strictly deployable Actor parameters (encoder + latent proj + policy head)."""
        enc = self.gru if self.gru is not None else (self.tcn if self.tcn is not None else self.mlp_enc)
        assert enc is not None
        modules = (enc, self.latent_proj, self.actor_head)
        return sum(p.numel() for m in modules for p in m.parameters())

    def _mask_actor_obs(self, actor_obs: torch.Tensor) -> torch.Tensor:
        if not self.no_history_actor:
            return actor_obs
        masked = torch.zeros_like(actor_obs)
        masked[:, -self.frame_dim:] = actor_obs[:, -self.frame_dim:]
        return masked

    def _encode_actor(self, actor_obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode onboard sensor history into (policy_mean, z_hist, est_pred)."""
        a_in = self._mask_actor_obs(actor_obs)
        a_norm = self.actor_rms.normalize(a_in)
        seq = a_norm.view(a_norm.shape[0], self.history_len, self.frame_dim)
        cur_frame = seq[:, -1, :]

        if self.gru is not None:
            _, h_n = self.gru(seq)                # (1, B, 64)
            z_hist = self.latent_proj(h_n[-1])    # (B, 32)
        elif self.tcn is not None:
            feat = self.tcn(seq.transpose(1, 2))  # (B, ch, H)
            pooled = torch.cat([feat[:, :, -1], feat.mean(dim=-1)], dim=-1)
            z_hist = self.latent_proj(pooled)     # (B, 32)
        else:
            assert self.mlp_enc is not None
            z_hist = self.latent_proj(self.mlp_enc(cur_frame))

        est_pred = self.estimator_head(z_hist)
        mean = self.actor_head(torch.cat([cur_frame, z_hist], dim=-1))
        return mean, z_hist, est_pred

    @torch.no_grad()
    def encode_latent(self, actor_obs: torch.Tensor) -> torch.Tensor:
        """Return frozen 32-dim latent representation z_hist for linear-probe representation analysis."""
        _, z_hist, _ = self._encode_actor(actor_obs)
        return z_hist

    def get_value(self, actor_obs: torch.Tensor, critic_obs: torch.Tensor) -> torch.Tensor:
        c_in = self._mask_actor_obs(actor_obs) if self.symmetric_critic else critic_obs
        c_norm = self.critic_rms.normalize(c_in)
        return self.critic_net(c_norm).squeeze(-1)

    def get_action_and_value(
        self,
        actor_obs: torch.Tensor,
        critic_obs: torch.Tensor,
        action: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, _, est_pred = self._encode_actor(actor_obs)
        std = torch.exp(torch.clamp(self.log_std, -3.2, 0.15)).expand_as(mean)
        dist = Normal(mean, std)

        if action is None:
            action = mean if deterministic else dist.sample()

        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.get_value(actor_obs, critic_obs)
        return action, log_prob, entropy, value, est_pred, mean

    @torch.no_grad()
    def act_deterministic(self, actor_obs: torch.Tensor) -> torch.Tensor:
        mean, _, _ = self._encode_actor(actor_obs)
        return torch.clamp(mean, -1.0, 1.0)

    @torch.no_grad()
    def act_deterministic_with_est(self, actor_obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single-pass deterministic actor inference + privileged RMA estimation."""
        mean, _, est_pred = self._encode_actor(actor_obs)
        return torch.clamp(mean, -1.0, 1.0), est_pred

    @torch.no_grad()
    def estimate_privileged(self, actor_obs: torch.Tensor) -> torch.Tensor:
        _, _, est_pred = self._encode_actor(actor_obs)
        return est_pred


@dataclass
class PPOConfig:
    seed: int = 42
    num_envs: int = 2048
    rollout_steps: int = 64
    total_updates: int = 120
    num_epochs: int = 5
    minibatch_size: int = 8192
    history_len: int = 20
    encoder_type: EncoderType = "gru"
    base_mode: BaseMode = "residual"
    randomize_alpha: bool = True
    lr: float = 5.0e-4
    lr_min: float = 2.0e-5
    lr_max: float = 1.5e-3
    desired_kl: float = 0.012
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.20
    ent_coef: float = 0.0025
    vf_coef: float = 0.50
    est_coef: float = 0.35
    mean_reg_coef: float = 0.002
    max_grad_norm: float = 0.75
    eval_interval: int = 15
    curriculum_ramp_steps: int = 8_500_000
    rms_freeze_steps: int = 60_000_000
    checkpoint_updates: Tuple[int, ...] = (90, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600)
    symmetric_critic: bool = False
    critic_mode: Optional[CriticMode] = None
    no_history_actor: bool = False
    device: str = "cuda"

    def __post_init__(self) -> None:
        if self.critic_mode is not None:
            self.symmetric_critic = self.critic_mode == "symmetric"
        else:
            self.critic_mode = "symmetric" if self.symmetric_critic else "asymmetric"
        if self.base_mode == "pure_rl":
            self.randomize_alpha = False


class ResidualPPOTrainer:
    """Curriculum-scheduled GPU-vectorized Asymmetric GRU/TCN/MLP PPO trainer."""

    def __init__(self, aero_cfg: OdonataConfig, ppo_cfg: PPOConfig) -> None:
        self.aero_cfg = aero_cfg
        self.cfg = ppo_cfg
        self.device = torch.device(
            ppo_cfg.device if (ppo_cfg.device == "cuda" and torch.cuda.is_available()) else "cpu"
        )
        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")
            torch.backends.cudnn.benchmark = True

        torch.manual_seed(ppo_cfg.seed)
        np.random.seed(ppo_cfg.seed)

        self.env = OdonataResidualEnv(
            aero_cfg,
            num_envs=ppo_cfg.num_envs,
            device=self.device,
            history_len=ppo_cfg.history_len,
            alpha_rl=1.0,
            sensor_noise=True,
            randomize_alpha=ppo_cfg.randomize_alpha,
            base_mode=ppo_cfg.base_mode,
        )
        self.policy = AsymmetricResidualActorCritic(
            actor_obs_dim=self.env.actor_obs_dim,
            critic_obs_dim=self.env.critic_obs_dim,
            action_dim=self.env.action_dim,
            symmetric_critic=ppo_cfg.symmetric_critic,
            no_history_actor=ppo_cfg.no_history_actor,
            frame_dim=self.env.frame_dim,
            history_len=self.env.history_len,
            est_dim=self.env.est_dim,
            encoder_type=ppo_cfg.encoder_type,
            base_mode=ppo_cfg.base_mode,
        ).to(self.device)

        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=ppo_cfg.lr, eps=1e-5)
        self._eval_env: Optional[OdonataResidualEnv] = None

    def train(
        self,
        save_dir: Optional[Path] = None,
        verbose: bool = True,
        resume_from: Optional[Path] = None,
    ) -> Dict[str, object]:
        cfg = self.cfg
        dev = self.device
        t_steps = cfg.rollout_steps
        n_envs = cfg.num_envs

        obs_a_buf = torch.zeros((t_steps, n_envs, self.env.actor_obs_dim), device=dev)
        obs_c_buf = torch.zeros((t_steps, n_envs, self.env.critic_obs_dim), device=dev)
        est_t_buf = torch.zeros((t_steps, n_envs, self.env.est_dim), device=dev)
        act_buf = torch.zeros((t_steps, n_envs, self.env.action_dim), device=dev)
        logp_buf = torch.zeros((t_steps, n_envs), device=dev)
        rew_buf = torch.zeros((t_steps, n_envs), device=dev)
        done_buf = torch.zeros((t_steps, n_envs), device=dev)
        val_buf = torch.zeros((t_steps, n_envs), device=dev)

        start_update = 1
        lr_now = cfg.lr
        history: List[Dict[str, object]] = []
        best_eval_score = -1e9
        best_train_rew = -1e9
        prev_elapsed = 0.0

        if resume_from is not None:
            rdir = Path(resume_from)
            ckpt = torch.load(rdir / "final_policy.pt", map_location=dev, weights_only=True)
            self.policy.load_state_dict(ckpt["policy_state_dict"])
            state_path = rdir / "trainer_state.pt"
            if state_path.exists():
                st = torch.load(state_path, map_location=dev, weights_only=False)
                self.optimizer.load_state_dict(st["optimizer_state_dict"])
                start_update = int(st["update"]) + 1
                lr_now = float(st["lr_now"])
                best_eval_score = float(st.get("best_eval_score", -1e9))
                best_train_rew = float(st.get("best_train_rew", -1e9))
                prev_elapsed = float(st.get("elapsed_s", 0.0))
                for pg in self.optimizer.param_groups:
                    pg["lr"] = lr_now
            hist_path = rdir / "train_history.json"
            if hist_path.exists():
                history = json.loads(hist_path.read_text(encoding="utf-8"))

        init_steps = (start_update - 1) * t_steps * n_envs
        init_curr = min(1.0, 0.20 + 0.80 * (init_steps / max(1, cfg.curriculum_ramp_steps)))
        self.env.set_curriculum(init_curr)
        next_obs_a, next_obs_c = self.env.reset()
        next_done = torch.zeros(n_envs, device=dev)

        t0 = time.perf_counter()
        eval_time_acc = 0.0
        ckpt_set = set(cfg.checkpoint_updates)

        for update in range(start_update, cfg.total_updates + 1):
            env_steps_prev = (update - 1) * t_steps * n_envs
            # Lock curriculum ramp to absolute environment steps (~8.5M steps / ~33 updates at 4096x64)
            # independent of total_updates so extending training never stretches the curriculum.
            curr = min(1.0, 0.20 + 0.80 * (env_steps_prev / max(1, cfg.curriculum_ramp_steps)))
            self.env.set_curriculum(curr)
            frac = (update - 1) / max(1, cfg.total_updates - 1)
            freeze_rms = (env_steps_prev >= cfg.rms_freeze_steps) if cfg.total_updates >= 50 else (frac >= 0.78)

            pos_err_acc = torch.zeros((), device=dev)
            power_acc_u = torch.zeros((), device=dev)
            stall_acc_u = torch.zeros((), device=dev)
            crash_acc_u = torch.zeros((), device=dev)

            for step in range(t_steps):
                obs_a_buf[step] = next_obs_a
                obs_c_buf[step] = next_obs_c
                est_t_buf[step] = self.env.get_privileged_targets()
                done_buf[step] = next_done

                with torch.no_grad():
                    if not freeze_rms:
                        self.policy.actor_rms.update(self.policy._mask_actor_obs(next_obs_a))
                        c_upd = self.policy._mask_actor_obs(next_obs_a) if cfg.symmetric_critic else next_obs_c
                        self.policy.critic_rms.update(c_upd)
                    action, logp, _, value, _, _ = self.policy.get_action_and_value(next_obs_a, next_obs_c)

                act_buf[step] = action
                logp_buf[step] = logp
                val_buf[step] = value

                next_obs_a, next_obs_c, reward, done, info = self.env.step(action, auto_reset=True)

                # Exact infinite-horizon value bootstrapping on finite-horizon timeout truncations
                truncated = info["truncated"]
                if torch.any(truncated):
                    with torch.no_grad():
                        term_v = self.policy.get_value(
                            info["final_actor_obs"][truncated],
                            info["final_critic_obs"][truncated],
                        )
                        reward = reward.clone()
                        reward[truncated] += cfg.gamma * term_v

                rew_buf[step] = reward
                next_done = done.float()

                pos_err_acc += info["pos_err"].mean()
                power_acc_u += info["power_W"].mean()
                stall_acc_u += info["stall_ratio"].mean()
                crash_acc_u += info["crashed"].float().mean()

            # Compute GAE advantages & returns
            with torch.no_grad():
                next_value = self.policy.get_value(next_obs_a, next_obs_c)
                advantages = torch.zeros_like(rew_buf)
                last_gae = torch.zeros(n_envs, device=dev)
                for step in reversed(range(t_steps)):
                    if step == t_steps - 1:
                        next_nonterminal = 1.0 - next_done
                        next_vals = next_value
                    else:
                        next_nonterminal = 1.0 - done_buf[step + 1]
                        next_vals = val_buf[step + 1]
                    delta = rew_buf[step] + cfg.gamma * next_vals * next_nonterminal - val_buf[step]
                    last_gae = delta + cfg.gamma * cfg.gae_lambda * next_nonterminal * last_gae
                    advantages[step] = last_gae
                returns = advantages + val_buf

            # Flatten rollout batch
            b_obs_a = obs_a_buf.reshape(-1, self.env.actor_obs_dim)
            b_obs_c = obs_c_buf.reshape(-1, self.env.critic_obs_dim)
            b_est_t = est_t_buf.reshape(-1, self.env.est_dim)
            b_act = act_buf.reshape(-1, self.env.action_dim)
            b_logp = logp_buf.reshape(-1)
            b_adv = advantages.reshape(-1)
            b_ret = returns.reshape(-1)

            batch_size = b_obs_a.shape[0]
            inds = torch.arange(batch_size, device=dev)
            pg_loss_acc = torch.zeros((), device=dev)
            vf_loss_acc = torch.zeros((), device=dev)
            est_loss_acc = torch.zeros((), device=dev)
            ent_acc = torch.zeros((), device=dev)
            kl_acc = torch.zeros((), device=dev)
            n_mbs = 0
            use_est = cfg.est_coef > 0.0

            for _ in range(cfg.num_epochs):
                perm = inds[torch.randperm(batch_size, device=dev)]
                for start in range(0, batch_size, cfg.minibatch_size):
                    mb = perm[start : start + cfg.minibatch_size]
                    _, new_logp, entropy, new_val, est_pred, raw_mean = self.policy.get_action_and_value(
                        b_obs_a[mb], b_obs_c[mb], action=b_act[mb]
                    )
                    log_ratio = torch.clamp(new_logp - b_logp[mb], -8.0, 8.0)
                    ratio = torch.exp(log_ratio)
                    with torch.no_grad():
                        kl_acc += ((ratio - 1.0) - log_ratio).mean()

                    mb_adv = b_adv[mb]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    pg1 = -mb_adv * ratio
                    pg2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                    pg_loss = torch.max(pg1, pg2).mean()

                    # Unclipped MSE value regression (avoids return-scale clipping lockup)
                    vf_loss = 0.5 * (new_val - b_ret[mb]).pow(2).mean()
                    ent_loss = entropy.mean()

                    if use_est:
                        tgt = b_est_t[mb]
                        sq_err = (est_pred - tgt).pow(2)
                        # Observability-aligned RMA weighting: emphasize strongly observable lift-to-weight
                        # ratio (idx 3) and horizontal wind (idx 0, 2); down-weight closed-loop-masked fault IDs
                        w_est = torch.ones_like(sq_err)
                        if tgt.shape[-1] >= 8:
                            w_est[:, 0] = 1.2
                            w_est[:, 1] = 0.6
                            w_est[:, 2] = 1.2
                            w_est[:, 3] = 2.0
                            w_est[:, 4:8] = 0.35 + 0.85 * (tgt[:, 4:8] < 0.95).float()
                        est_loss = (sq_err * w_est).mean()
                    else:
                        est_loss = torch.zeros((), device=dev)

                    mean_reg = torch.clamp(torch.abs(raw_mean) - 0.95, min=0.0).pow(2).mean()

                    loss = (
                        pg_loss
                        + cfg.vf_coef * vf_loss
                        + cfg.est_coef * est_loss
                        + cfg.mean_reg_coef * mean_reg
                        - cfg.ent_coef * ent_loss
                    )
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.max_grad_norm)
                    self.optimizer.step()

                    with torch.no_grad():
                        pg_loss_acc += pg_loss
                        vf_loss_acc += vf_loss
                        est_loss_acc += est_loss
                        ent_acc += ent_loss
                    n_mbs += 1

            # Adaptive KL learning-rate schedule (RSL-RL / IsaacGym standard)
            inv_mb = 1.0 / max(1, n_mbs)
            inv_ts = 1.0 / max(1, t_steps)
            mean_kl = float((kl_acc * inv_mb).item())
            if cfg.desired_kl > 0.0:
                if mean_kl > cfg.desired_kl * 2.0:
                    lr_now = max(cfg.lr_min, lr_now / 1.45)
                elif 0.0 < mean_kl < cfg.desired_kl * 0.5:
                    lr_now = min(cfg.lr_max, lr_now * 1.45)
                for pg in self.optimizer.param_groups:
                    pg["lr"] = lr_now

            mean_rew = float(rew_buf.mean().item())
            total_env_steps = update * t_steps * n_envs
            elapsed = prev_elapsed + max(1e-3, (time.perf_counter() - t0) - eval_time_acc)
            with torch.no_grad():
                act_std = torch.exp(torch.clamp(self.policy.log_std, -3.2, 0.15))
                std_mean = float(act_std.mean().item())
                std_min = float(act_std.min().item())
                std_max = float(act_std.max().item())
            rec: Dict[str, object] = {
                "update": update,
                "env_steps": total_env_steps,
                "curriculum": round(curr, 3),
                "mean_step_reward": round(mean_rew, 4),
                "mean_pos_err_m": round(float((pos_err_acc * inv_ts).item()), 4),
                "mean_power_W": round(float((power_acc_u * inv_ts).item()), 3),
                "mean_stall_ratio": round(float((stall_acc_u * inv_ts).item()), 4),
                "crash_rate": round(float((crash_acc_u * inv_ts).item()), 5),
                "pg_loss": round(float((pg_loss_acc * inv_mb).item()), 5),
                "vf_loss": round(float((vf_loss_acc * inv_mb).item()), 4),
                "est_loss": round(float((est_loss_acc * inv_mb).item()), 5),
                "kl": round(mean_kl, 5),
                "lr": round(lr_now, 6),
                "entropy": round(float((ent_acc * inv_mb).item()), 4),
                "action_std_mean": round(std_mean, 4),
                "action_std_min": round(std_min, 4),
                "action_std_max": round(std_max, 4),
                "fps": round(total_env_steps / elapsed, 1),
            }
            history.append(rec)

            # Periodic deterministic 4-task evaluation (from update 15 onward for early sample-efficiency curves)
            do_eval = (
                save_dir is not None
                and cfg.eval_interval > 0
                and cfg.total_updates >= 10
                and (update % cfg.eval_interval == 0 or update == cfg.total_updates)
            )
            if do_eval:
                t_ev = time.perf_counter()
                # Lazily allocate and reuse a single persistent 96-env compiled eval env on the
                # training device (compiles once, ~12s replay thereafter, zero CUDA Graph pool leaks).
                if self._eval_env is None:
                    self._eval_env = OdonataResidualEnv(
                        self.aero_cfg,
                        num_envs=96,
                        device=dev,
                        history_len=cfg.history_len,
                        alpha_rl=1.0,
                        sensor_noise=True,
                        randomize_alpha=False,
                        base_mode=cfg.base_mode,
                    )
                    if dev.type == "cuda":
                        self._eval_env.sim._use_compile = True
                        self._eval_env.base_ctrl._use_compile = True
                ev = evaluate_policy_across_tasks(
                    self.aero_cfg, self.policy, alpha_rl=1.0,
                    num_episodes_per_task=24, device=dev, seed=cfg.seed + 99,
                    eval_env=self._eval_env,
                )
                eval_time_acc += time.perf_counter() - t_ev
                eval_ret = float(np.mean([ev[tn]["return_mean"] for tn in TASK_NAMES.values()]))
                eval_err = float(np.mean([ev[tn]["pos_err_m"] for tn in TASK_NAMES.values()]))
                eval_surv = float(np.mean([ev[tn]["survival_rate"] for tn in TASK_NAMES.values()]))
                eval_pwr = float(np.mean([ev[tn]["power_W"] for tn in TASK_NAMES.values()]))
                eval_stall = float(np.mean([ev[tn]["stall_pct"] for tn in TASK_NAMES.values()]))
                rec["eval_return_mean"] = round(eval_ret, 2)
                rec["eval_pos_err_m"] = round(eval_err, 4)
                rec["eval_survival_pct"] = round(eval_surv, 2)
                rec["eval_power_W"] = round(eval_pwr, 3)
                rec["eval_stall_pct"] = round(eval_stall, 2)
                rec["eval_tasks"] = {
                    tn: {
                        "return_mean": ev[tn]["return_mean"],
                        "pos_err_m": ev[tn]["pos_err_m"],
                        "survival_rate": ev[tn]["survival_rate"],
                        "power_W": ev[tn]["power_W"],
                        "stall_pct": ev[tn]["stall_pct"],
                    }
                    for tn in TASK_NAMES.values()
                }
                if curr >= 0.99 and eval_ret > best_eval_score:
                    best_eval_score = eval_ret
                    self.save_checkpoint(save_dir / "best_policy.pt")
                if verbose:
                    print(
                        f"   >> [EVAL Upd {update:3d}] ret={eval_ret:+7.1f} | posErr={eval_err:.3f}m | "
                        f"surv={eval_surv:5.1f}% | P={eval_pwr:5.2f}W | st={eval_stall:4.1f}% | std={std_mean:.3f} | "
                        + " ".join(f"T{i}:{ev[tn]['pos_err_m']:.2f}m/{ev[tn]['survival_rate']:.0f}%" for i, tn in TASK_NAMES.items()),
                        flush=True,
                    )
            elif save_dir is not None and best_eval_score <= -1e8 and mean_rew > best_train_rew and curr >= 0.85:
                best_train_rew = mean_rew
                self.save_checkpoint(save_dir / "best_policy.pt")

            if save_dir is not None and update in ckpt_set:
                self.save_checkpoint(save_dir / f"ckpt_upd{update:03d}.pt")
                (save_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

            if verbose and (update == 1 or update % 10 == 0 or update == cfg.total_updates):
                print(
                    f"[Upd {update:3d}/{cfg.total_updates}] steps={total_env_steps/1e6:5.2f}M "
                    f"curr={curr:.2f} rew={mean_rew:+.3f} posErr={rec['mean_pos_err_m']:.3f}m "
                    f"st={rec['mean_stall_ratio']:.3f} "
                    f"crash={rec['crash_rate']:.4f} est={rec['est_loss']:.4f} std={std_mean:.3f} kl={mean_kl:.4f} lr={lr_now:.1e} fps={rec['fps']:.0f}",
                    flush=True,
                )

        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            self.save_checkpoint(save_dir / "final_policy.pt")
            torch.save(
                {
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "update": cfg.total_updates,
                    "lr_now": lr_now,
                    "best_eval_score": best_eval_score,
                    "best_train_rew": best_train_rew,
                    "elapsed_s": prev_elapsed + max(1e-3, (time.perf_counter() - t0) - eval_time_acc),
                },
                save_dir / "trainer_state.pt",
            )
            if not (save_dir / "best_policy.pt").exists():
                self.save_checkpoint(save_dir / "best_policy.pt")
            (save_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        return {
            "device": str(dev),
            "actor_params": self.policy.count_actor_parameters(),
            "ppo_config": asdict(cfg),
            "history": history,
            "final_metrics": history[-1] if history else {},
        }

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "arch": f"{self.cfg.encoder_type}_{self.cfg.base_mode}",
                "encoder_type": self.cfg.encoder_type,
                "base_mode": self.cfg.base_mode,
                "est_coef": float(self.cfg.est_coef),
                "critic_mode": self.cfg.critic_mode,
                "policy_state_dict": self.policy.state_dict(),
                "actor_obs_dim": self.env.actor_obs_dim,
                "critic_obs_dim": self.env.critic_obs_dim,
                "action_dim": self.env.action_dim,
                "symmetric_critic": self.cfg.symmetric_critic,
                "no_history_actor": self.cfg.no_history_actor,
                "frame_dim": self.env.frame_dim,
                "history_len": self.env.history_len,
                "est_dim": self.env.est_dim,
                "actor_params": self.policy.count_actor_parameters(),
                # Residual policies are only valid on the base controller and sensor front-end they were
                # trained with; load_policy_checkpoint refuses a mismatch.
                "base_controller": CONTROLLER_TAG if self.cfg.base_mode == "residual" else "none",
                "sensing": SENSING_TAG,
            },
            path,
        )


def load_policy_checkpoint(path: Path, device: str | torch.device = "cpu") -> AsymmetricResidualActorCritic:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    base_mode: BaseMode = ckpt.get("base_mode", "residual")  # type: ignore[assignment]
    got_ctrl, got_sens = ckpt.get("base_controller"), ckpt.get("sensing")
    expected_ctrl = CONTROLLER_TAG if base_mode == "residual" else "none"
    if got_ctrl != expected_ctrl or got_sens != SENSING_TAG:
        raise ValueError(
            f"Checkpoint {path} was trained on base controller '{got_ctrl}' / sensing '{got_sens}', "
            f"but this code runs '{expected_ctrl}' / '{SENSING_TAG}'. Refusing to load: retrain the "
            f"policy on the current setup."
        )
    frame_dim = int(ckpt.get("frame_dim", 41))
    actor_obs_dim = int(ckpt["actor_obs_dim"])
    history_len = int(ckpt.get("history_len", max(1, actor_obs_dim // frame_dim)))
    encoder_type: EncoderType = ckpt.get("encoder_type", "gru")  # type: ignore[assignment]
    action_dim = int(ckpt["action_dim"])
    policy = AsymmetricResidualActorCritic(
        actor_obs_dim=actor_obs_dim,
        critic_obs_dim=int(ckpt["critic_obs_dim"]),
        action_dim=action_dim,
        symmetric_critic=bool(ckpt.get("symmetric_critic", False)),
        no_history_actor=bool(ckpt.get("no_history_actor", False)),
        frame_dim=frame_dim,
        history_len=history_len,
        est_dim=int(ckpt.get("est_dim", 8)),
        encoder_type=encoder_type,
        base_mode=base_mode,
    ).to(device)
    policy.load_state_dict(ckpt["policy_state_dict"])
    policy.eval()
    return policy


@torch.no_grad()
def evaluate_policy_across_tasks(
    aero_cfg: OdonataConfig,
    policy: Optional[AsymmetricResidualActorCritic],
    alpha_rl: float = 1.0,
    num_episodes_per_task: int = 32,
    device: str | torch.device = "cpu",
    seed: int = 123,
    eval_env: Optional[OdonataResidualEnv] = None,
) -> Dict[str, Dict[str, float]]:
    """Evaluate a controller across all 4 tasks simultaneously in a single vectorized batch (4x faster)."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)

    n_per = num_episodes_per_task
    n_tot = 4 * n_per
    hist_len = policy.history_len if policy is not None else 20
    base_mode = policy.base_mode if policy is not None else "residual"
    if eval_env is not None and eval_env.num_envs == n_tot and eval_env.history_len == hist_len and eval_env.base_mode == base_mode:
        env = eval_env
        env.alpha_rl = alpha_rl
    else:
        env = OdonataResidualEnv(
            aero_cfg,
            num_envs=n_tot,
            device=dev,
            history_len=hist_len,
            alpha_rl=alpha_rl,
            sensor_noise=True,
            randomize_alpha=False,
            base_mode=base_mode,
        )
    env.set_curriculum(1.0)

    # Reset each 1/4 slice with its forced benchmark task ID in parallel
    for tid in range(4):
        sl = torch.arange(tid * n_per, (tid + 1) * n_per, device=dev)
        env.reset(env_ids=sl, forced_task=tid, eval_mode=False)
    env.gust_start_t[:n_per] = 2.0
    env.gust_dur_t[:n_per] = 1.6
    obs_a, _ = env._get_obs(env._compute_goal())

    alive = torch.ones(n_tot, dtype=torch.bool, device=dev)
    ep_ret = torch.zeros(n_tot, device=dev)
    pos_err_sum = torch.zeros(n_tot, device=dev)
    vel_err_sum = torch.zeros(n_tot, device=dev)
    power_sum = torch.zeros(n_tot, device=dev)
    stall_sum = torch.zeros(n_tot, device=dev)
    dphi_sum = torch.zeros(n_tot, device=dev)
    steps_alive = torch.zeros(n_tot, device=dev)
    crashed_ever = torch.zeros(n_tot, dtype=torch.bool, device=dev)

    for _ in range(env.max_steps):
        if policy is None or alpha_rl <= 1e-6:
            act = torch.zeros((n_tot, env.action_dim), device=dev)
        else:
            act = policy.act_deterministic(obs_a)
        obs_a, _, rew, done, info = env.step(act, auto_reset=False)
        m = alive.float()
        ep_ret += rew * m
        pos_err_sum += info["pos_err"] * m
        vel_err_sum += info["vel_err"] * m
        power_sum += info["power_W"] * m
        stall_sum += info["stall_ratio"] * m
        dphi_sum += info["u_total"][:, 1] * m
        steps_alive += m
        crashed_ever |= (info["crashed"] & alive)
        alive &= (~done)
        if not torch.any(alive):
            break

    denom = torch.clamp(steps_alive, min=1.0)
    results: Dict[str, Dict[str, float]] = {}
    for tid, tname in TASK_NAMES.items():
        s0, s1 = tid * n_per, (tid + 1) * n_per
        results[tname] = {
            "return_mean": round(float(ep_ret[s0:s1].mean().item()), 3),
            "return_std": round(float(ep_ret[s0:s1].std().item()), 3),
            "pos_err_m": round(float((pos_err_sum[s0:s1] / denom[s0:s1]).mean().item()), 4),
            "vel_err_mps": round(float((vel_err_sum[s0:s1] / denom[s0:s1]).mean().item()), 4),
            "power_W": round(float((power_sum[s0:s1] / denom[s0:s1]).mean().item()), 3),
            "stall_pct": round(float((stall_sum[s0:s1] / denom[s0:s1]).mean().item() * 100.0), 2),
            "mean_dphi_deg": round(float((dphi_sum[s0:s1] / denom[s0:s1]).mean().item()), 2),
            "survival_rate": round(float((~crashed_ever[s0:s1]).float().mean().item() * 100.0), 2),
        }
    return results
