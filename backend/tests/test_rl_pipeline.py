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
    params_before = [p.detach().clone() for p in trainer.policy.parameters()]
    res = trainer.train(save_dir=tmp_path, verbose=False)
    assert len(res["history"]) == 2
    assert (tmp_path / "best_policy.pt").exists()
    assert (tmp_path / "final_policy.pt").exists()
    assert res["actor_params"] < 50_000

    # T-H03: Verify all metrics are finite AND gradient updates genuinely moved policy weights
    for rec in res["history"]:
        for key in ("pg_loss", "vf_loss", "est_loss", "mean_step_reward", "kl"):
            assert key in rec, f"Missing expected metric {key}"
            assert torch.isfinite(torch.tensor(float(rec[key]))), f"Non-finite {key}: {rec[key]}"
    total_delta = sum(float((p.detach() - p0).abs().sum().item()) for p, p0 in zip(trainer.policy.parameters(), params_before))
    assert total_delta > 1e-4, "PPO update did not modify policy parameters!"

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
        # T-H03: Verify real architectural semantics of symmetric_critic & no_history_actor
        if sym:
            assert trainer.policy.critic_obs_dim == trainer.env.actor_obs_dim
        else:
            assert trainer.policy.critic_obs_dim > trainer.env.actor_obs_dim
        if no_h:
            assert trainer.policy.no_history_actor is True
            # Perturbing past frames [0..H-2] must produce IDENTICAL actor output when no_history_actor=True!
            obs_a = torch.randn(2, trainer.env.actor_obs_dim)
            obs_b = obs_a.clone()
            obs_b[:, :-trainer.policy.frame_dim] += 5.0
            assert torch.allclose(trainer.policy.act_deterministic(obs_a), trainer.policy.act_deterministic(obs_b), atol=1e-7)
        res = trainer.train(save_dir=None, verbose=False)
        assert len(res["history"]) == 1
        assert torch.isfinite(torch.tensor(float(res["history"][0]["vf_loss"])))
        assert torch.isfinite(torch.tensor(float(res["history"][0]["pg_loss"])))


def test_orthogonal_ablation_switches_and_param_alignment(tmp_path: Path) -> None:
    cfg = OdonataConfig()
    # Parameter alignment across all 7 controlled variants (36,004 - 36,808 deployable actor params)
    encoder_specs = [
        ("gru", 20, "residual", 0.35, "asymmetric", 36_456),
        ("gru", 20, "pure_rl", 0.35, "asymmetric", 36_456),
        ("gru", 20, "residual", 0.0, "asymmetric", 36_456),
        ("gru", 20, "residual", 0.35, "symmetric", 36_456),
        ("mlp", 1, "residual", 0.35, "asymmetric", 36_020),
        ("tcn", 20, "residual", 0.35, "asymmetric", 36_808),
        ("tcn", 8, "residual", 0.35, "asymmetric", 36_004),
    ]
    for enc, hlen, bmode, est_c, cmode, expected_params in encoder_specs:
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
            est_coef=est_c,
            critic_mode=cmode,
            device="cpu",
        )
        trainer = ResidualPPOTrainer(cfg, ppo_cfg)
        n_params = trainer.policy.count_actor_parameters()
        assert n_params == expected_params, f"{enc}-H{hlen} params={n_params}, expected={expected_params}"
        assert trainer.env.action_dim == 8
        assert trainer.env.frame_dim == 41
        sub = tmp_path / f"{enc}_H{hlen}_{bmode}_e{int(est_c > 0)}_{cmode}"
        res = trainer.train(save_dir=sub, verbose=False)
        assert len(res["history"]) == 1
        rec = res["history"][0]
        assert "action_std_mean" in rec
        if est_c == 0.0:
            assert rec["est_loss"] == 0.0
        # Checkpoint roundtrip preserves base_mode, encoder_type, history_len
        loaded = load_policy_checkpoint(sub / "final_policy.pt", device="cpu")
        assert loaded.base_mode == bmode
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
    u_lo, _ = pure_trainer.env.decode_pure_rl(torch.full((2, 8), -1.0))
    u_hi, _ = pure_trainer.env.decode_pure_rl(torch.full((2, 8), +1.0))
    assert float(u_lo[0, 0]) == 0.0 and float(u_hi[0, 0]) == cfg.freq_max
    assert float(u_lo[0, 1]) == 0.0 and float(u_hi[0, 1]) == 180.0
