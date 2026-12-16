#!/usr/bin/env python
"""Train the labor game with independent PPO, one policy per agent.

    # the acid test: the platform alone, against fixed heuristic workers
    .venv/bin/python scripts/train_marl.py --learn platform \
        --run-dir runs/platform --updates 300 --episodes-per-update 64

    # everybody learns at once
    .venv/bin/python scripts/train_marl.py --learn all --run-dir runs/marl

    # pick up where a killed run left off
    .venv/bin/python scripts/train_marl.py --run-dir runs/platform --resume

Metrics land in ``<run-dir>/metrics.jsonl``, one JSON object per update, and
checkpoints in ``<run-dir>/ckpt_latest.pt``.  ``--resume`` reads the config
back out of the checkpoint, so nothing but ``--run-dir`` has to be repeated.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from marl.config import DEFAULT_ROSTER, TrainConfig
from marl.ppo import PPOTrainer


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", default="runs/marl")
    p.add_argument("--resume", action="store_true",
                   help="continue from <run-dir>/ckpt_latest.pt")
    p.add_argument("--learn", default="all",
                   help="'platform', 'workers', 'collective', 'all', 'none', "
                        "or a comma-separated list of agent names")
    p.add_argument("--roster", default=",".join(DEFAULT_ROSTER),
                   help="calibrated workers to staff the game with")
    p.add_argument("--mixing", choices=("measured", "linear"), default="measured")
    p.add_argument("--collective-mode", default="NONE",
                   help="NONE, DATA_STRIKE, COORDINATED_ENTRY, ROYALTY_POOL "
                        "or WAGE_STRIKE")
    p.add_argument("--fixed-platform", default="greedy")
    p.add_argument("--fixed-worker", default="myopic")
    p.add_argument("--share-worker-params", action="store_true",
                   help="one network for every worker (off by default: the "
                        "workers are heterogeneous)")
    # horizon
    p.add_argument("--horizon-mode", choices=("hazard", "episodic"),
                   default="hazard")
    p.add_argument("--horizon", type=int, default=128,
                   help="cap on turns per training episode")
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    # ppo
    # default None so --resume can tell "not given" from "asked for 300".
    # Passing the parser default as an override silently TRUNCATED a
    # resumed 600-update run to 300.
    p.add_argument("--updates", type=int, default=None)
    p.add_argument("--episodes-per-update", type=int, default=64)
    p.add_argument("--hidden", default="64,64")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--entropy-coef-final", type=float, default=None)
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=0.03)
    p.add_argument("--no-anneal-lr", action="store_true")
    # plumbing
    p.add_argument("--procs", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--checkpoint-every", type=int, default=20)
    p.add_argument("--eval-every", type=int, default=0,
                   help="also keep a numbered checkpoint every N updates")
    p.add_argument("--torch-threads", type=int, default=4)
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--game", default=None,
                   help="JSON dict of GameConfig overrides")
    # Two audit findings, exposed as flags so the royalty study is a flag
    # flip rather than an edit.
    p.add_argument("--no-royalty-contracts", action="store_true",
                   help="drop royalty-bearing contracts from the platform's "
                        "options; with one available the unique equilibrium "
                        "of every collective mode is 'nobody joins'")
    p.add_argument("--hide-membership", action="store_true",
                   help="set platform_sees_membership=False")
    return p


def game_overrides(args) -> dict:
    """GameConfig overrides from the flags, applied in a stated order."""
    out = json.loads(args.game) if args.game else {}
    if args.no_royalty_contracts:
        out.setdefault("royalty_options", [0.0])
    if args.hide_membership:
        out.setdefault("platform_sees_membership", False)
    return out


def config_from_args(args) -> TrainConfig:
    return TrainConfig(
        run_dir=args.run_dir,
        roster=tuple(s.strip() for s in args.roster.split(",") if s.strip()),
        mixing=args.mixing,
        collective_mode=args.collective_mode,
        game_overrides=game_overrides(args),
        learn=args.learn,
        fixed_platform=args.fixed_platform,
        fixed_worker=args.fixed_worker,
        share_worker_params=args.share_worker_params,
        horizon_mode=args.horizon_mode,
        horizon=args.horizon,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        updates=300 if args.updates is None else args.updates,
        episodes_per_update=args.episodes_per_update,
        hidden=tuple(int(h) for h in args.hidden.split(",")),
        lr=args.lr,
        clip=args.clip,
        epochs=args.epochs,
        minibatches=args.minibatches,
        entropy_coef=args.entropy_coef,
        entropy_coef_final=args.entropy_coef_final,
        value_coef=args.value_coef,
        target_kl=args.target_kl,
        anneal_lr=not args.no_anneal_lr,
        n_workers_proc=args.procs,
        seed=args.seed,
        checkpoint_every=args.checkpoint_every,
        eval_every=args.eval_every,
        torch_threads=args.torch_threads,
    )


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    run_dir = Path(args.run_dir)

    if args.resume:
        ckpt = run_dir / "ckpt_latest.pt"
        if not ckpt.exists():
            print(f"nothing to resume: {ckpt} does not exist", file=sys.stderr)
            return 2
        # Only the things it makes sense to change mid-run are overridden.
        # Override ONLY what was explicitly asked for.  Passing a parser
        # default here silently changes a resumed run's plan -- that is how a
        # 600-update run came back as 300.
        overrides = {"run_dir": str(run_dir), "n_workers_proc": args.procs,
                     "checkpoint_every": args.checkpoint_every,
                     "torch_threads": args.torch_threads}
        if args.updates is not None:
            overrides["updates"] = args.updates
        trainer = PPOTrainer.resume(run_dir, overrides=overrides)
        print(f"resumed {ckpt} at update {trainer.update} "
              f"({trainer.episodes} episodes played)", flush=True)
    else:
        tcfg = config_from_args(args)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(json.dumps(tcfg.to_dict(), indent=2,
                                                        default=str))
        trainer = PPOTrainer(tcfg)
        print(f"learning: {trainer.learned}", flush=True)
        print(f"agents:   {trainer.ctx.agents}", flush=True)
        for a, s in trainer.ctx.specs.items():
            phases = ", ".join(f"{p.name}{s.specs[int(p)].sizes}" for p in s.phases)
            print(f"  {a:<12} obs {s.obs_dim:>3} -> in {s.input_dim:>3}  {phases}",
                  flush=True)

    trainer.run(log_every=args.log_every)
    print(f"done: {trainer.update} updates, {trainer.episodes} episodes, "
          f"checkpoint {trainer.checkpoint_path('final')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
