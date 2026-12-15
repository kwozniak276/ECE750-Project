#!/usr/bin/env python3
"""The validation experiment: does the AI improve as it gets more
demonstrations, and does whose demonstrations they are matter?

For each worker, for each dataset size, for each training seed: train a fresh
MLP on the first n demonstrations and evaluate it on a held-out set of jobs
that appear in no demonstration set.  Datasets are nested in n, and the same
evaluation jobs are used everywhere, so differences across the grid are
differences in the training data alone.

    .venv/bin/python scripts/run_curve.py --sizes 5 10 25 50 100 200 --train-seeds 3
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from lander import seeds as S
from lander.bc import TrainConfig, train_from_demos
from lander.io import load_demos
from lander.policy import RandomPolicy
from lander.rollout import evaluate
from lander.workers import load_workers


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", default="data/workers.json")
    ap.add_argument("--demo-dir", default="data/demos")
    ap.add_argument("--sizes", type=int, nargs="+", default=[5, 10, 25, 50, 100, 200])
    ap.add_argument("--train-seeds", type=int, default=3,
                    help="independent model fits per cell, to show training variance")
    ap.add_argument("--eval-seeds", type=int, default=100,
                    help="held-out jobs every model is scored on")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--only", nargs="*", default=None,
                    help="restrict to these worker names")
    ap.add_argument("--save-models", default=None,
                    help="directory to write every trained model to")
    ap.add_argument("--out", default="reports/curve.json")
    args = ap.parse_args()

    torch.set_num_threads(max(1, args.jobs // 2))
    eval_seeds = S.take(S.EVAL, args.eval_seeds)
    workers = load_workers(args.workers)
    if args.only:
        workers = [w for w in workers if w.name in set(args.only)]

    t_start = time.time()
    rows: list[dict] = []

    # The floor: no training data at all.
    rnd = evaluate(RandomPolicy(), eval_seeds, n_jobs=args.jobs)
    rows.append({"kind": "baseline", "policy": "random", "n_demos": 0,
                 "train_seed": None, **rnd})
    print(f"baseline random        mean {rnd['mean_reward']:8.1f}  "
          f"landed {rnd['landing_rate']:5.0%}")

    # The ceiling for each worker: the worker's own score on the same jobs.
    for w in workers:
        st = evaluate(w, eval_seeds, n_jobs=args.jobs)
        rows.append({"kind": "worker", "policy": w.name, "n_demos": None,
                     "train_seed": None, "aptitude": w.aptitude, **st})
        print(f"baseline {w.name:14s} mean {st['mean_reward']:8.1f}  "
              f"landed {st['landing_rate']:5.0%}")

    for w in workers:
        demos, meta = load_demos(Path(args.demo_dir) / f"{w.name}.npz")
        for n in args.sizes:
            if n > len(demos):
                print(f"  skipping n={n}: only {len(demos)} demonstrations recorded")
                continue
            subset = demos[:n]  # nested by construction
            pairs = sum(len(d.actions) for d in subset)
            for ts in range(args.train_seeds):
                cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size,
                                  lr=args.lr, hidden=args.hidden, seed=ts)
                policy, stats = train_from_demos(subset, cfg,
                                                 name=f"{w.name}_n{n}_s{ts}")
                ev = evaluate(policy, eval_seeds, n_jobs=args.jobs)
                rows.append({
                    "kind": "ai", "policy": policy.name, "worker": w.name,
                    "aptitude": w.aptitude, "n_demos": n, "train_seed": ts,
                    "n_pairs": pairs, "val_acc": stats["final_val_acc"],
                    "train_seconds": stats["train_seconds"], **ev,
                })
                if args.save_models:
                    policy.save(Path(args.save_models) / f"{policy.name}.pt")
                print(f"{w.name:12s} n={n:4d} s={ts}  pairs {pairs:7d}  "
                      f"acc {stats['final_val_acc']:.3f}  "
                      f"mean {ev['mean_reward']:8.1f}  "
                      f"landed {ev['landing_rate']:5.0%}  "
                      f"solved {ev['success_rate']:5.0%}  "
                      f"({stats['train_seconds']:.0f}s train)")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump({
            "config": vars(args),
            "eval_seeds": [eval_seeds[0], eval_seeds[-1]],
            "demo_seed_block": [S.DEMO.start, S.DEMO.start + max(args.sizes)],
            "total_seconds": time.time() - t_start,
            "rows": rows,
        }, fh, indent=2)
    print(f"\n{len(rows)} rows -> {args.out}  ({time.time() - t_start:.0f}s total)")


if __name__ == "__main__":
    main()
