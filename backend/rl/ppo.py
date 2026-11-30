"""Asymmetric Residual PPO Trainer & Compact Deployable Actor-Critic Network.

Features:
  - Compact Actor (<40K parameters) taking ONLY realistic onboard sensor history (6 frames)
  - Near-zero initialized final Actor layer (gain=0.01) for safe Residual Policy Learning
  - Asymmetric Privileged Critic seeing ground-truth wind, wake, servo health & DR params
  - Running observation normalizers persisted inside checkpoints
  - Built-in ablation toggles (symmetric critic, no-history mask) for rigorous IEEE evaluation
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from backend.aero.config import OdonataConfig
from .env import OdonataResidualEnv, TASK_NAMES


class RunningMeanStd(nn.Module):
    """Online Welford observation normalizer persisted as module buffers."""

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
        self.var.copy_(torch.clamp(m2 / tot_count, min=1e-4))
        self.count.copy_(tot_count)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-6), -8.0, 8.0)


def _ortho_init(layer: nn.Linear, gain: float = math.sqrt(2.0)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class AsymmetricResidualActorCritic(nn.Module):
    """Compact Actor (<40K params) + Privileged Asymmetric Critic."""

    def __init__(
        self,
        actor_obs_dim: int,
        critic_obs_dim: int,
        action_dim: int = 8,
        actor_hidden: int = 128,
        critic_hidden: int = 256,
        symmetric_critic: bool = False,
        no_history_actor: bool = False,
        frame_dim: int = 26,
    ) -> None:
        super().__init__()
        self.actor_obs_dim = actor_obs_dim
        self.critic_obs_dim = actor_obs_dim if symmetric_critic else critic_obs_dim
        self.action_dim = action_dim
        self.symmetric_critic = symmetric_critic
        self.no_history_actor = no_history_actor
        self.frame_dim = frame_dim

        self.actor_rms = RunningMeanStd(actor_obs_dim)
        self.critic_rms = RunningMeanStd(self.critic_obs_dim)

        # Compact deployable Actor: 156 -> 128 -> 128 -> 8 (~37.6K params!)
        self.actor_net = nn.Sequential(
            _ortho_init(nn.Linear(actor_obs_dim, actor_hidden)),
            nn.ELU(),
            _ortho_init(nn.Linear(actor_hidden, actor_hidden)),
            nn.ELU(),
            _ortho_init(nn.Linear(actor_hidden, action_dim), gain=0.01),  # Near-zero residual init!
        )
        # Start with moderate exploration std (~0.35 in normalized residual space)
        self.log_std = nn.Parameter(torch.full((action_dim,), -1.05, dtype=torch.float32))

        # Privileged Asymmetric Critic (discarded at deployment)
        self.critic_net = nn.Sequential(
            _ortho_init(nn.Linear(self.critic_obs_dim, critic_hidden)),
            nn.ELU(),
            _ortho_init(nn.Linear(critic_hidden, critic_hidden)),
            nn.ELU(),
            _ortho_init(nn.Linear(critic_hidden, 1), gain=1.0),
        )

    def count_actor_parameters(self) -> int:
        return sum(p.numel() for p in self.actor_net.parameters())

    def _mask_actor_obs(self, actor_obs: torch.Tensor) -> torch.Tensor:
        if not self.no_history_actor:
            return actor_obs
        # Keep ONLY the newest frame (last frame_dim elements) repeated/zero-masked
        masked = torch.zeros_like(actor_obs)
        masked[:, -self.frame_dim:] = actor_obs[:, -self.frame_dim:]
        return masked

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
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        a_in = self._mask_actor_obs(actor_obs)
        a_norm = self.actor_rms.normalize(a_in)
        mean = torch.tanh(self.actor_net(a_norm))
        std = torch.exp(torch.clamp(self.log_std, -3.0, 0.2)).expand_as(mean)
        dist = Normal(mean, std)

        if action is None:
            action = mean if deterministic else dist.sample()

        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.get_value(actor_obs, critic_obs)
        return action, log_prob, entropy, value

    @torch.no_grad()
    def act_deterministic(self, actor_obs: torch.Tensor) -> torch.Tensor:
        a_in = self._mask_actor_obs(actor_obs)
        a_norm = self.actor_rms.normalize(a_in)
        return torch.tanh(self.actor_net(a_norm))


@dataclass
class PPOConfig:
    seed: int = 42
    num_envs: int = 512
    rollout_steps: int = 48
    total_updates: int = 120
    num_epochs: int = 5
    minibatch_size: int = 2048
    lr: float = 3.5e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.20
    ent_coef: float = 0.004
    vf_coef: float = 0.50
    max_grad_norm: float = 0.50
    symmetric_critic: bool = False
    no_history_actor: bool = False
    device: str = "cuda"


class ResidualPPOTrainer:
    """Curriculum-scheduled GPU-vectorized Asymmetric Residual PPO trainer."""

    def __init__(self, aero_cfg: OdonataConfig, ppo_cfg: PPOConfig) -> None:
        self.aero_cfg = aero_cfg
        self.cfg = ppo_cfg
        self.device = torch.device(
            ppo_cfg.device if (ppo_cfg.device == "cuda" and torch.cuda.is_available()) else "cpu"
        )

        torch.manual_seed(ppo_cfg.seed)
        np.random.seed(ppo_cfg.seed)

        self.env = OdonataResidualEnv(
            aero_cfg,
            num_envs=ppo_cfg.num_envs,
            device=self.device,
            alpha_rl=1.0,
            sensor_noise=True,
        )
        self.policy = AsymmetricResidualActorCritic(
            actor_obs_dim=self.env.actor_obs_dim,
            critic_obs_dim=self.env.critic_obs_dim,
            action_dim=self.env.action_dim,
            symmetric_critic=ppo_cfg.symmetric_critic,
            no_history_actor=ppo_cfg.no_history_actor,
            frame_dim=self.env.frame_dim,
        ).to(self.device)

        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=ppo_cfg.lr, eps=1e-5)

    def train(self, save_dir: Optional[Path] = None, verbose: bool = True) -> Dict[str, object]:
        cfg = self.cfg
        dev = self.device
        t_steps = cfg.rollout_steps
        n_envs = cfg.num_envs

        obs_a_buf = torch.zeros((t_steps, n_envs, self.env.actor_obs_dim), device=dev)
        obs_c_buf = torch.zeros((t_steps, n_envs, self.env.critic_obs_dim), device=dev)
        act_buf = torch.zeros((t_steps, n_envs, self.env.action_dim), device=dev)
        logp_buf = torch.zeros((t_steps, n_envs), device=dev)
        rew_buf = torch.zeros((t_steps, n_envs), device=dev)
        done_buf = torch.zeros((t_steps, n_envs), device=dev)
        val_buf = torch.zeros((t_steps, n_envs), device=dev)

        self.env.set_curriculum(0.15)
        next_obs_a, next_obs_c = self.env.reset()
        next_done = torch.zeros(n_envs, device=dev)

        history: List[Dict[str, float]] = []
        t0 = time.perf_counter()
        best_reward = -1e9

        for update in range(1, cfg.total_updates + 1):
            frac = (update - 1) / max(1, cfg.total_updates - 1)
            # 4-stage smooth curriculum progression from 0.15 -> 1.0
            curr = min(1.0, 0.15 + 1.05 * frac)
            self.env.set_curriculum(curr)

            # Cosine LR decay
            lr_now = cfg.lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr_now

            pos_errs, powers, stalls, crashes = [], [], [], []

            for step in range(t_steps):
                obs_a_buf[step] = next_obs_a
                obs_c_buf[step] = next_obs_c
                done_buf[step] = next_done

                with torch.no_grad():
                    self.policy.actor_rms.update(self.policy._mask_actor_obs(next_obs_a))
                    c_upd = self.policy._mask_actor_obs(next_obs_a) if cfg.symmetric_critic else next_obs_c
                    self.policy.critic_rms.update(c_upd)
                    action, logp, _, value = self.policy.get_action_and_value(next_obs_a, next_obs_c)

                act_buf[step] = action
                logp_buf[step] = logp
                val_buf[step] = value

                next_obs_a, next_obs_c, reward, done, info = self.env.step(action, auto_reset=True)
                rew_buf[step] = reward
                next_done = done.float()

                pos_errs.append(float(info["pos_err"].mean().item()))
                powers.append(float(info["power_W"].mean().item()))
                stalls.append(float(info["stall_ratio"].mean().item()))
                crashes.append(float(info["crashed"].float().mean().item()))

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
            b_act = act_buf.reshape(-1, self.env.action_dim)
            b_logp = logp_buf.reshape(-1)
            b_adv = advantages.reshape(-1)
            b_ret = returns.reshape(-1)
            b_val = val_buf.reshape(-1)

            batch_size = b_obs_a.shape[0]
            inds = torch.arange(batch_size, device=dev)
            pg_losses, vf_losses, ent_vals = [], [], []

            for _ in range(cfg.num_epochs):
                perm = inds[torch.randperm(batch_size, device=dev)]
                for start in range(0, batch_size, cfg.minibatch_size):
                    mb = perm[start : start + cfg.minibatch_size]
                    _, new_logp, entropy, new_val = self.policy.get_action_and_value(
                        b_obs_a[mb], b_obs_c[mb], action=b_act[mb]
                    )
                    log_ratio = new_logp - b_logp[mb]
                    ratio = torch.exp(torch.clamp(log_ratio, -8.0, 8.0))

                    mb_adv = b_adv[mb]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    pg1 = -mb_adv * ratio
                    pg2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                    pg_loss = torch.max(pg1, pg2).mean()

                    # Clipped value loss
                    v_clipped = b_val[mb] + torch.clamp(new_val - b_val[mb], -cfg.clip_coef, cfg.clip_coef)
                    vf_loss = 0.5 * torch.max((new_val - b_ret[mb]) ** 2, (v_clipped - b_ret[mb]) ** 2).mean()
                    ent_loss = entropy.mean()

                    loss = pg_loss + cfg.vf_coef * vf_loss - cfg.ent_coef * ent_loss
                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.max_grad_norm)
                    self.optimizer.step()

                    pg_losses.append(float(pg_loss.item()))
                    vf_losses.append(float(vf_loss.item()))
                    ent_vals.append(float(ent_loss.item()))

            mean_rew = float(rew_buf.mean().item())
            total_env_steps = update * t_steps * n_envs
            elapsed = time.perf_counter() - t0
            rec = {
                "update": update,
                "env_steps": total_env_steps,
                "curriculum": round(curr, 3),
                "mean_step_reward": round(mean_rew, 4),
                "mean_pos_err_m": round(float(np.mean(pos_errs)), 4),
                "mean_power_W": round(float(np.mean(powers)), 3),
                "mean_stall_ratio": round(float(np.mean(stalls)), 4),
                "crash_rate": round(float(np.mean(crashes)), 5),
                "pg_loss": round(float(np.mean(pg_losses)), 5),
                "vf_loss": round(float(np.mean(vf_losses)), 5),
                "entropy": round(float(np.mean(ent_vals)), 4),
                "fps": round(total_env_steps / max(elapsed, 1e-3), 1),
            }
            history.append(rec)

            if save_dir is not None and mean_rew > best_reward and curr >= 0.85:
                best_reward = mean_rew
                self.save_checkpoint(save_dir / "best_policy.pt")

            if verbose and (update == 1 or update % 8 == 0 or update == cfg.total_updates):
                print(
                    f"[Upd {update:3d}/{cfg.total_updates}] steps={total_env_steps/1e6:.2f}M "
                    f"curr={curr:.2f} rew={mean_rew:+.3f} posErr={rec['mean_pos_err_m']:.3f}m "
                    f"P={rec['mean_power_W']:.1f}W crash={rec['crash_rate']:.4f} fps={rec['fps']:.0f}"
                )

        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            self.save_checkpoint(save_dir / "final_policy.pt")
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
                "policy_state_dict": self.policy.state_dict(),
                "actor_obs_dim": self.env.actor_obs_dim,
                "critic_obs_dim": self.env.critic_obs_dim,
                "action_dim": self.env.action_dim,
                "symmetric_critic": self.cfg.symmetric_critic,
                "no_history_actor": self.cfg.no_history_actor,
                "frame_dim": self.env.frame_dim,
                "actor_params": self.policy.count_actor_parameters(),
            },
            path,
        )


def load_policy_checkpoint(path: Path, device: str | torch.device = "cpu") -> AsymmetricResidualActorCritic:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    policy = AsymmetricResidualActorCritic(
        actor_obs_dim=int(ckpt["actor_obs_dim"]),
        critic_obs_dim=int(ckpt["critic_obs_dim"]),
        action_dim=int(ckpt["action_dim"]),
        symmetric_critic=bool(ckpt.get("symmetric_critic", False)),
        no_history_actor=bool(ckpt.get("no_history_actor", False)),
        frame_dim=int(ckpt.get("frame_dim", 26)),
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
) -> Dict[str, Dict[str, float]]:
    """Evaluate a controller (classical if policy=None or alpha_rl=0, else Residual RL) on all 4 tasks."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)

    env = OdonataResidualEnv(
        aero_cfg,
        num_envs=num_episodes_per_task,
        device=dev,
        alpha_rl=alpha_rl,
        sensor_noise=True,
    )
    env.set_curriculum(1.0)

    results: Dict[str, Dict[str, float]] = {}

    for tid, tname in TASK_NAMES.items():
        obs_a, _ = env.reset(forced_task=tid, eval_mode=False)
        # Ensure strong standardized test difficulty for fair comparison
        if tid == 0:
            env.gust_start_t[:] = 2.0
            env.gust_dur_t[:] = 1.6
            env.sim.turb_sigma[:] = 0.90
        elif tid == 3:
            env.fault_trigger_t[:] = 1.5
            env.fault_health_val[:] = 0.30

        ep_rew = torch.zeros(num_episodes_per_task, device=dev)
        ep_pos_err = torch.zeros(num_episodes_per_task, device=dev)
        ep_vel_err = torch.zeros(num_episodes_per_task, device=dev)
        ep_power = torch.zeros(num_episodes_per_task, device=dev)
        ep_stall = torch.zeros(num_episodes_per_task, device=dev)
        ep_dphi = torch.zeros(num_episodes_per_task, device=dev)
        ep_steps = torch.zeros(num_episodes_per_task, device=dev)
        alive = torch.ones(num_episodes_per_task, dtype=torch.bool, device=dev)
        survived = torch.ones(num_episodes_per_task, dtype=torch.bool, device=dev)

        for _ in range(env.max_steps):
            if policy is None or alpha_rl <= 1e-6:
                act = torch.zeros((num_episodes_per_task, 8), device=dev)
            else:
                act = policy.act_deterministic(obs_a)

            obs_a, _, rew, done, info = env.step(act, auto_reset=False)
            m = alive.float()
            ep_rew += rew * m
            ep_pos_err += info["pos_err"] * m
            ep_vel_err += info["vel_err"] * m
            ep_power += info["power_W"] * m
            ep_stall += info["stall_ratio"] * m
            ep_dphi += info["u_total"][:, 1] * m
            ep_steps += m

            survived &= ~info["crashed"]
            alive &= ~done
            if not torch.any(alive):
                break

        denom = torch.clamp(ep_steps, min=1.0)
        results[tname] = {
            "return_mean": round(float(ep_rew.mean().item()), 3),
            "return_std": round(float(ep_rew.std().item()), 3),
            "pos_err_m": round(float((ep_pos_err / denom).mean().item()), 4),
            "vel_err_mps": round(float((ep_vel_err / denom).mean().item()), 4),
            "power_W": round(float((ep_power / denom).mean().item()), 3),
            "stall_pct": round(float((ep_stall / denom).mean().item() * 100.0), 2),
            "mean_dphi_deg": round(float((ep_dphi / denom).mean().item()), 1),
            "survival_rate": round(float(survived.float().mean().item() * 100.0), 1),
        }

    return results
