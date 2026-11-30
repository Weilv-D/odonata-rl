"""Unified GPU-vectorized PPO training entrypoint for ODONATA-M200 main & ablation policies.

Supports orthogonal single-variable configurations:
  --base-mode   {residual, pure_rl}
  --use-gate    / --no-gate
  --est-coef    float (0.0 disables auxiliary privileged estimation supervision)
  --critic-mode {asymmetric, symmetric}
  --encoder     {gru, tcn, mlp}
  --history-len int (20 for GRU-H20/TCN-H20, 8 for TCN-H8, 1 for MLP-H1)

Curriculum ramp is locked to absolute environment steps (8.5M steps / ~33 updates at 4096x64)
regardless of total update count, and milestone checkpoints + trainer state are written cleanly
for deterministic resumption.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.rl.ppo import PPOConfig, ResidualPPOTrainer
from experiments.flight_eval import load_calibrated_config


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train an ODONATA-M200 PPO policy.")
    p.add_argument("--name", type=str, required=True, help="Run name (used for logging and metadata).")
    p.add_argument("--save-dir", type=Path, required=True, help="Directory for checkpoints and train_history.json.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument("--rollout-steps", type=int, default=64)
    p.add_argument("--updates", type=int, default=300)
    p.add_argument("--encoder", type=str, choices=("gru", "tcn", "mlp"), default="gru")
    p.add_argument("--history-len", type=int, default=20)
    p.add_argument("--base-mode", type=str, choices=("residual", "pure_rl"), default="residual")
    p.add_argument("--use-gate", dest="use_gate", action="store_true", default=True)
    p.add_argument("--no-gate", dest="use_gate", action="store_false")
    p.add_argument("--est-coef", type=float, default=0.35)
    p.add_argument("--critic-mode", type=str, choices=("asymmetric", "symmetric"), default="asymmetric")
    p.add_argument("--eval-interval", type=int, default=15)
    p.add_argument("--resume", action="store_true", help="Resume from save-dir/final_policy.pt + trainer_state.pt.")
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu"
    aero_cfg = load_calibrated_config()
    ppo_cfg = PPOConfig(
        seed=args.seed,
        num_envs=args.num_envs,
        rollout_steps=args.rollout_steps,
        total_updates=args.updates,
        num_epochs=5,
        minibatch_size=8192,
        history_len=args.history_len,
        encoder_type=args.encoder,
        base_mode=args.base_mode,
        use_gate=args.use_gate,
        randomize_alpha=(args.base_mode == "residual"),
        est_coef=args.est_coef,
        critic_mode=args.critic_mode,
        eval_interval=args.eval_interval,
        device=device,
    )
    print(
        f"=== Training {args.name} | device={device} | seed={args.seed} | updates={args.updates} | "
        f"enc={args.encoder}-H{args.history_len} | base={args.base_mode} | gate={ppo_cfg.use_gate} | "
        f"est={args.est_coef} | critic={ppo_cfg.critic_mode} ===",
        flush=True,
    )
    trainer = ResidualPPOTrainer(aero_cfg, ppo_cfg)
    print(f"Deployable Actor params: {trainer.policy.count_actor_parameters():,}", flush=True)
    t0 = time.perf_counter()
    res = trainer.train(
        save_dir=args.save_dir,
        verbose=True,
        resume_from=args.save_dir if args.resume else None,
    )
    wall_s = time.perf_counter() - t0
    meta = {
        "name": args.name,
        "wall_s": round(wall_s, 1),
        "actor_params": res["actor_params"],
        "device": res["device"],
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
        "ppo_config": res["ppo_config"],
        "final_metrics": res["final_metrics"],
    }
    (args.save_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"=== Finished {args.name} in {wall_s/60.0:.2f} min -> {args.save_dir} ===", flush=True)


if __name__ == "__main__":
    main()
