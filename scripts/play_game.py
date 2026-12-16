#!/usr/bin/env python
"""Play the labor game under fixed heuristic policies and report what happened.

    .venv/bin/python scripts/play_game.py --episodes 20
    .venv/bin/python scripts/play_game.py --task lunar --episodes 1 --trace
    .venv/bin/python scripts/play_game.py --worker withholding --lump 0

The default task is the measured surrogate, which is fast; ``--task lunar``
runs the real thing at about a second a turn.  Any number worth reporting
should be checked against the second.

Nothing here is learned.  This exists to show the machinery running and to
give a learned policy a baseline to be measured against.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from labor import CollectiveMode, GameConfig, LaborGame, check_environment
from labor.driver import aggregate, play_episode, play_many
from labor.policies import (
    AlwaysApproveCollective, AlwaysHirePlatform, ContractChasingWorker,
    GreedyPlatform, MyopicWorker, NeverApproveCollective, NeverTrainPlatform,
    RotatingEntryCollective, StrikeWhenAIStrongCollective, WithholdingWorker,
    default_policies,
)

PLATFORMS = {"greedy": GreedyPlatform, "always-hire": AlwaysHirePlatform,
             "never-train": NeverTrainPlatform}
WORKERS = {"myopic": MyopicWorker, "withholding": WithholdingWorker,
           "contract-chasing": ContractChasingWorker}
COLLECTIVES = {"approve": AlwaysApproveCollective,
               "never-approve": NeverApproveCollective,
               "strike-when-ai-strong": StrikeWhenAIStrongCollective,
               "rotating-entry": RotatingEntryCollective}
#: How a worker decides whether to join, for each ``--join`` choice.
JOIN_RULES = {
    "never": False,
    "always": True,
    "ai-strong": lambda obs: obs.previous_ai_profit > 0.0,
}


def build(args):
    if args.task == "calibrated":
        from labor.envs import CalibratedWorkEnvironment
        env = CalibratedWorkEnvironment(mixing=args.mixing)
    else:
        from labor.envs import LunarWorkEnvironment
        from lander.bc import TrainConfig
        env = LunarWorkEnvironment(workers_path=args.workers_path,
                                   train_config=TrainConfig(epochs=args.epochs))
    cfg = GameConfig(
        n_workers=env.n_workers,
        jobs_per_turn=args.jobs,
        min_wage=args.wage,
        gross_revenue=args.revenue,
        contract_duration=args.duration,
        recording_options=(args.required,),
        lump_sum_options=(args.lump,),
        royalty_options=(args.royalty,),
        termination_prob=args.termination,
        train_cost_per_sample=args.train_cost,
        initial_worker_eval_count=args.preliminary,
        collective_mode=args.collective,
    )
    return env, cfg


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=("calibrated", "lunar"), default="calibrated")
    p.add_argument("--platform", choices=sorted(PLATFORMS), default="greedy")
    p.add_argument("--worker", choices=sorted(WORKERS), default="myopic")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--max-turns", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--trace", action="store_true",
                   help="print a turn-by-turn account of the first episode")
    p.add_argument("--json", type=Path, default=None)
    # Game
    p.add_argument("--mixing", choices=("measured", "linear"), default="measured",
                   help="calibrated only: how multi-worker datasets are scored")
    p.add_argument("--workers-path", default="data/workers.json", help="lunar only")
    p.add_argument("--epochs", type=int, default=20, help="lunar only")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--wage", type=float, default=0.0)
    p.add_argument("--revenue", type=float, default=100.0)
    p.add_argument("--duration", type=int, default=10)
    p.add_argument("--required", type=int, default=3)
    p.add_argument("--lump", type=float, default=0.0)
    p.add_argument("--royalty", type=float, default=0.0)
    p.add_argument("--termination", type=float, default=0.02)
    p.add_argument("--train-cost", type=float, default=0.05)
    p.add_argument("--preliminary", type=int, default=3)
    # Collective action: one mechanism per run, never two.
    p.add_argument("--collective", choices=[m.value for m in CollectiveMode],
                   default=CollectiveMode.NONE.value,
                   help="which single collective mechanism to run")
    p.add_argument("--join", choices=sorted(JOIN_RULES), default="always",
                   help="when a worker joins the collective, if there is one")
    p.add_argument("--collective-policy", choices=sorted(COLLECTIVES),
                   default=None,
                   help="the collective's heuristic; the default suits the mode")
    args = p.parse_args(argv)

    env, cfg = build(args)
    print(f"task     {args.task}: {env}")
    print(f"policies platform={args.platform}  workers={args.worker}")
    if cfg.collective_enabled:
        print(f"collective {args.collective}: policy="
              f"{args.collective_policy or 'default'}  join={args.join}")
    print(f"rules    N={cfg.n_workers} K={cfg.jobs_per_turn} b_g={cfg.gross_revenue} "
          f"b_min={cfg.min_wage} contract=({args.required}, {args.lump}, "
          f"{args.royalty}) p={cfg.termination_prob} "
          f"(expected {cfg.expected_turns:.0f} turns)")
    check_environment(env, cfg)

    game = LaborGame(env, cfg, max_turns=args.max_turns)
    collective = (COLLECTIVES[args.collective_policy](cfg)
                  if args.collective_policy else None)
    policies = default_policies(
        cfg, platform=PLATFORMS[args.platform](cfg),
        worker=WORKERS[args.worker](cfg, join=JOIN_RULES[args.join]),
        collective=collective)

    t0 = time.time()
    if args.trace:
        log = play_episode(game, policies, seed=args.seed, keep_steps=True)
        print_trace(log, cfg)
        logs = [log]
    else:
        logs = play_many(game, policies, args.episodes, seed=args.seed)
    seconds = time.time() - t0

    report = aggregate(logs)
    print_report(report, cfg, seconds)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(
            {"config": cfg.to_dict(), "aggregate": report,
             "episodes": [l.to_dict() for l in logs]}, indent=2, default=str))
        print(f"\nwritten to {args.json}")
    if hasattr(env, "close"):
        env.close()
    return 0


def print_trace(log, cfg) -> None:
    """Turn by turn.  Execution and settlement can land in different steps,
    so the last seen value of each is carried forward."""
    print("\n   t | jobs     | wage | bought | AI mean | platform | workers")
    print("  " + "-" * 64)
    execute, market = {}, {}
    for s in log.steps:
        execute = s.get("execute", execute)
        market = s.get("market", market)
        if "settle" not in s:
            continue
        st = s["settle"]
        human = len(execute.get("human_valuations", {}))
        ai = execute.get("ai_jobs", 0)
        mean = st["ai_mean_valuation"] if st["ai_count"] else float("nan")
        print(f"  {s['t']:>2} | {human}h {ai:>2}ai | "
              f"{market.get('base_wage', float('nan')):>4.0f} | "
              f"{st['dataset_size']:>6} | {mean:>7.2f} | "
              f"{st['platform_reward']:>8.1f} | {sum(st['worker_rewards']):>7.1f}")
    print(f"\n  ended after {log.turns} turns")


def print_report(r, cfg, seconds: float) -> None:
    def line(label, s):
        print(f"  {label:<26} {s['mean']:>12.1f}  +/- {s['sem']:>8.1f}")

    print(f"\n{r['n_episodes']} episodes in {seconds:.1f}s")
    line("turns", r["turns"])
    line("platform return", r["platform_return"])
    line("worker return (total)", r["total_worker_return"])
    for i, s in enumerate(r["worker_return"]):
        line(f"  worker {i}", s)
    line("recordings bought", r["dataset_size"])
    line("AI mean valuation", r["ai_mean_valuation"])
    line("royalty vested (total)", r["royalty_total"])
    if cfg.collective_enabled:
        line("collective return", r["collective_return"])
    split = r["surplus_split"]["mean"]
    print(f"  {'workers share of surplus':<26} {split:>12.1%}")


if __name__ == "__main__":
    sys.exit(main())
