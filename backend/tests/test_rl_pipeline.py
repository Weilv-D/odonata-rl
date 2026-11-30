"""Tests for Residual PPO training loop, checkpoint serialization, and ablation toggles."""
from __future__ import annotations

from pathlib import Path
import torch

from backend.aero.config import OdonataConfig
from backend.rl.ppo import PPOConfig, ResidualPPOTrainer, load_policy_checkpoint


def test_asymmetric_ppo_update_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    cfg = OdonataConfig()
    ppo_cfg = PPOConfig(
        seed=7,
        num_envs=8,
        rollout_steps=8,
        total_updates=2,
        num_epochs=2,
        minibatch_size=32,
        device="cpu",
    )
    trainer = ResidualPPOTrainer(cfg, ppo_cfg)
    res = trainer.train(save_dir=tmp_path, verbose=False)
    assert len(res["history"]) == 2
    assert (tmp_path / "best_policy.pt").exists()
    assert (tmp_path / "final_policy.pt").exists()
    assert res["actor_params"] < 50_000

    loaded = load_policy_checkpoint(tmp_path / "best_policy.pt", device="cpu")
    x = torch.randn(4, trainer.env.actor_obs_dim)
    y1 = trainer.policy.act_deterministic(x)
    y2 = loaded.act_deterministic(x)
    assert torch.allclose(y1, y2, atol=1e-5)


def test_ablation_modes_construct_cleanly() -> None:
    cfg = OdonataConfig()
    for sym, no_h in [(True, False), (False, True)]:
        ppo_cfg = PPOConfig(
            seed=11,
            num_envs=4,
            rollout_steps=4,
            total_updates=1,
            num_epochs=1,
            minibatch_size=16,
            symmetric_critic=sym,
            no_history_actor=no_h,
            device="cpu",
        )
        trainer = ResidualPPOTrainer(cfg, ppo_cfg)
        res = trainer.train(save_dir=None, verbose=False)
        assert len(res["history"]) == 1
