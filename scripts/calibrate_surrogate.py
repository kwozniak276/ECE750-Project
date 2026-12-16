#!/usr/bin/env python
"""Measure what the fast surrogate needs, so none of it has to be invented.

The economic game needs to answer one question thousands of times: given a
pile of bought recordings, how good is the AI trained on them?  LunarLander
answers it honestly and slowly.  This script measures the answer once, so the
surrogate in ``labor/envs/synthetic.py`` can replay it instead of guessing.

Three things are measured, and the third is the one the learning curve could
not already supply:

1. **The floor.**  What an untrained, never-fitted network scores.  That is
   where every learning curve starts.
2. **Per-worker reward distributions.**  Not just the mean: the game samples
    outcomes job by job, and the spread differs enormously across the ladder.
3. **The mixing rule.**  ``reports/curve.csv`` covers datasets from a single
   worker.  The game produces datasets from several at once, and nothing
   measured so far says what the AI does with a mixture.

    .venv/bin/python scripts/calibrate_surrogate.py --out reports/surrogate.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

from lander import seeds as S
from lander.bc import TrainConfig, train_bc
from lander.io import load_demos
from lander.policy import MLP, BCPolicy
from lander.rollout import evaluate, run_seeds_parallel, summarize
from lander.workers import load_workers


def measure_floor(eval_seeds, n_jobs: int, reps: int = 5) -> dict:
    """An untrained network, deployed.  Argmax on noise is not random play."""
    scores = []
    for k in range(reps):
        import torch

        torch.manual_seed(1000 + k)
        policy = BCPolicy(MLP(hidden=64), name=f"untrained_{k}")
        scores.append(evaluate(policy, eval_seeds, n_jobs=n_jobs)["mean_reward"])
    return {"mean_reward": float(np.mean(scores)),
            "std_over_inits": float(np.std(scores, ddof=1)),
            "reps": reps}


def measure_workers(workers, eval_seeds, n_jobs: int) -> dict:
    """Each worker's own reward distribution on the shared evaluation jobs."""
    out = {}
    for w in workers:
        eps = run_seeds_parallel(w, eval_seeds, keep_trace=False, n_jobs=n_jobs)
        r = np.array([e.reward for e in eps])
        st = summarize(eps)
        out[w.name] = {
            "mean_reward": st["mean_reward"],
            "std_reward": st["std_reward"],
            "landing_rate": st["landing_rate"],
            "success_rate": st["success_rate"],
            # The quantiles are what the surrogate samples from, because the
            # reward distribution here is strongly bimodal (land, or crash)
            # and a Gaussian around the mean would be a lie.
            "quantiles": [float(q) for q in np.percentile(r, np.arange(0, 101, 5))],
        }
    return out


def fit_one(demos, cfg: TrainConfig, eval_seeds, n_jobs: int) -> dict:
    t0 = time.time()
    X = np.concatenate([d.states for d in demos], axis=0).astype(np.float32)
    y = np.concatenate([d.actions for d in demos], axis=0).astype(np.int64)
    policy, _ = train_bc(X, y, cfg, name="surrogate")
    st = evaluate(policy, eval_seeds, n_jobs=n_jobs)
    return {"mean_reward": st["mean_reward"], "std_reward": st["std_reward"],
            "landing_rate": st["landing_rate"], "n_pairs": int(len(X)),
            "seconds": time.time() - t0}


def measure_mixtures(demo_sets, pairs, sizes, fractions, train_seeds,
                     eval_seeds, n_jobs: int, epochs: int) -> list[dict]:
    """Train on datasets drawn from two workers at a time.

    The two workers contribute *different* jobs, as they would in the game:
    the better worker's share is taken from the front of the shared job list
    and the worse worker's from behind it, so no job appears twice.
    """
    rows = []
    for a, b in pairs:
        for n in sizes:
            for f in fractions:
                n_a = int(round(f * n))
                n_b = n - n_a
                demos = demo_sets[a][:n_a] + demo_sets[b][n_a:n_a + n_b]
                if not demos:
                    continue
                for s in train_seeds:
                    cfg = TrainConfig(epochs=epochs, seed=s)
                    r = fit_one(demos, cfg, eval_seeds, n_jobs)
                    rows.append({"worker_a": a, "worker_b": b, "n": n,
                                 "frac_a": f, "n_a": n_a, "n_b": n_b,
                                 "train_seed": s, **r})
                    print(f"  {a:>10}/{b:<10} n={n:<4} f={f:<5} s={s} "
                          f"-> {r['mean_reward']:7.1f}  ({r['seconds']:.1f}s)")
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo-dir", default="data/demos")
    ap.add_argument("--workers", default="data/workers.json")
    ap.add_argument("--out", type=Path, default=Path("reports/surrogate.json"))
    ap.add_argument("--n-eval", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--train-seeds", type=int, default=2)
    ap.add_argument("--all-pairs", action="store_true",
                    help="every pair of workers, not just three")
    ap.add_argument("--sizes", type=int, nargs="+", default=[25, 50])
    ap.add_argument("--fractions", type=float, nargs="+",
                    default=[0.0, 0.25, 0.5, 0.75, 1.0])
    args = ap.parse_args(argv)

    workers = load_workers(args.workers)
    names = [w.name for w in workers]
    eval_seeds = S.take(S.EVAL, args.n_eval)
    demo_sets = {}
    for name in names:
        demos, _ = load_demos(Path(args.demo_dir) / f"{name}.npz")
        demo_sets[name] = demos
    print(f"{len(names)} workers, {len(demo_sets[names[0]])} demos each, "
          f"{len(eval_seeds)} evaluation jobs")

    t0 = time.time()
    print("\nfloor: untrained networks")
    floor = measure_floor(eval_seeds, args.n_jobs)
    print(f"  {floor['mean_reward']:.1f} +/- {floor['std_over_inits']:.1f} "
          f"over {floor['reps']} initializations")

    print("\nworkers: own reward distributions")
    worker_stats = measure_workers(workers, eval_seeds, args.n_jobs)
    for n, d in worker_stats.items():
        print(f"  {n:<12} {d['mean_reward']:7.1f} +/- {d['std_reward']:6.1f}  "
              f"landed {d['landing_rate']:4.0%}")

    if args.all_pairs:
        # Every pair, so the mixing rule can be read against who the two
        # workers are rather than fitted to three arbitrary combinations.
        # Pure datasets are skipped: reports/curve.csv already measures them,
        # with three training seeds instead of these two.
        pairs = list(itertools.combinations(names, 2))
    else:
        pairs = [("worker_t5", "worker_t1"), ("worker_t4", "worker_t2"),
                 ("worker_t5", "worker_t3")]
    sizes = list(args.sizes)
    fractions = [f for f in args.fractions
                 if not (args.all_pairs and f in (0.0, 1.0))]
    print(f"\nmixtures: {len(pairs)} pairs x {len(sizes)} sizes x "
          f"{len(fractions)} ratios x {args.train_seeds} seeds")
    rows = measure_mixtures(demo_sets, pairs, sizes, fractions,
                            range(args.train_seeds), eval_seeds,
                            args.n_jobs, args.epochs)

    out = {
        "floor": floor,
        "workers": worker_stats,
        "mixtures": rows,
        "eval_seeds": [eval_seeds[0], eval_seeds[-1]],
        "epochs": args.epochs,
        "seconds": time.time() - t0,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"\n{len(rows)} mixture fits in {out['seconds']:.0f}s -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
