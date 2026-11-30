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


def test_orthogonal_ablation_switches_and_param_alignment(tmp_path: Path) -> None:
    cfg = OdonataConfig()
    # Parameter alignment across all 4 encoders (~36-37k deployable actor params)
    encoder_specs = [
        ("gru", 20, "residual", True, 0.35, "asymmetric"),
        ("gru", 20, "residual", False, 0.35, "asymmetric"),
        ("gru", 20, "pure_rl", False, 0.35, "asymmetric"),
        ("gru", 20, "residual", False, 0.0, "asymmetric"),
        ("gru", 20, "residual", False, 0.35, "symmetric"),
        ("tcn", 20, "residual", False, 0.35, "asymmetric"),
        ("tcn", 8, "residual", False, 0.35, "asymmetric"),
        ("mlp", 1, "residual", False, 0.35, "asymmetric"),
    ]
    for enc, hlen, bmode, gate, est_c, cmode in encoder_specs:
        ppo_cfg = PPOConfig(
            seed=13,
            num_envs=4,
            rollout_steps=4,
            total_updates=1,
            num_epochs=1,
            minibatch_size=16,
            history_len=hlen,
            encoder_type=enc,
            base_mode=bmode,
            use_gate=gate,
            est_coef=est_c,
            critic_mode=cmode,
            device="cpu",
        )
        trainer = ResidualPPOTrainer(cfg, ppo_cfg)
        n_params = trainer.policy.count_actor_parameters()
        assert 35_500 <= n_params <= 37_500, f"{enc}-H{hlen} params={n_params}"
        assert trainer.env.action_dim == (9 if (gate and bmode == "residual") else 8)
        sub = tmp_path / f"{enc}_H{hlen}_{bmode}_g{int(gate)}_e{int(est_c > 0)}_{cmode}"
        res = trainer.train(save_dir=sub, verbose=False)
        assert len(res["history"]) == 1
        rec = res["history"][0]
        assert "action_std_mean" in rec
        if est_c == 0.0:
            assert rec["est_loss"] == 0.0
        if not gate:
            assert rec["mean_base_gate"] == 1.0
        # Checkpoint roundtrip preserves base_mode, use_gate, encoder_type, history_len
        loaded = load_policy_checkpoint(sub / "final_policy.pt", device="cpu")
        assert loaded.base_mode == bmode
        assert loaded.use_gate == (gate and bmode == "residual")
        assert loaded.encoder_type == enc
        assert loaded.history_len == hlen
        x = torch.randn(3, trainer.env.actor_obs_dim)
        assert loaded.encode_latent(x).shape == (3, 32)
        assert torch.allclose(trainer.policy.act_deterministic(x), loaded.act_deterministic(x), atol=1e-5)

    # Pure-RL full-range mapping reaches exact actuator limits with zero deadzone
    pure_trainer = ResidualPPOTrainer(
        cfg,
        PPOConfig(seed=1, num_envs=2, rollout_steps=2, total_updates=1, base_mode="pure_rl", device="cpu"),
    )
    u_lo, _, g_lo = pure_trainer.env.decode_pure_rl(torch.full((2, 8), -1.0))
    u_hi, _, g_hi = pure_trainer.env.decode_pure_rl(torch.full((2, 8), +1.0))
    assert float(u_lo[0, 0]) == 0.0 and float(u_hi[0, 0]) == cfg.freq_max
    assert float(u_lo[0, 1]) == 0.0 and float(u_hi[0, 1]) == 180.0
    assert float(g_lo[0]) == 1.0 and float(g_hi[0]) == 1.0
