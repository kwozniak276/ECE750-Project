#!/usr/bin/env python3
"""Build a pool of workers and measure how good each one actually is.

Candidates are drawn by perturbing the reference controller's coefficients.
Nothing about the draw targets a skill level; each candidate is then run over a
shared set of calibration seeds and its mean episode reward *is* its aptitude.
A ladder of workers spanning the measured range is written to disk.

    .venv/bin/python scripts/calibrate_workers.py --candidates 60 --tiers 5
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from lander import seeds as S
from lander.rollout import evaluate
from lander.workers import Worker, BASE_PARAMS, sample_worker_pool, save_workers


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", type=int, default=60,
                    help="how many workers to draw before picking the ladder")
    ap.add_argument("--tiers", type=int, default=5,
                    help="how many workers to keep, spread over the measured range")
    ap.add_argument("--calib-seeds", type=int, default=60,
                    help="shared jobs every candidate is measured on")
    ap.add_argument("--spread", type=float, default=0.6,
                    help="log-scale perturbation of each control coefficient")
    ap.add_argument("--max-noise", type=float, default=0.15,
                    help="upper end of per-worker sloppiness")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", default="data/workers.json")
    ap.add_argument("--report", default="reports/calibration.json")
    args = ap.parse_args()

    calib = S.take(S.CALIBRATION, args.calib_seeds)
    t0 = time.time()

    reference = Worker("reference", BASE_PARAMS)
    ref_stats = evaluate(reference, calib, n_jobs=args.jobs)
    reference.aptitude = ref_stats["mean_reward"]
    print(f"reference controller: mean reward {ref_stats['mean_reward']:8.1f}  "
          f"landed {ref_stats['landing_rate']:.0%}  solved {ref_stats['success_rate']:.0%}")

    pool = sample_worker_pool(args.candidates, seed=args.seed,
                              spread=args.spread, max_noise=args.max_noise)
    measured = []
    for i, w in enumerate(pool):
        st = evaluate(w, calib, n_jobs=args.jobs)
        w.aptitude = st["mean_reward"]
        measured.append({"name": w.name, **st, "params": w.params.to_dict()})
        print(f"  [{i + 1:3d}/{len(pool)}] {w.name}  mean {st['mean_reward']:8.1f}  "
              f"landed {st['landing_rate']:5.0%}  noise {w.params.noise:.3f}")

    # Pick a ladder spanning the measured range: aim at evenly spaced reward
    # targets and keep the closest unused candidate to each.  Spacing the
    # ladder by measured reward, not by rank, keeps the tiers from bunching up
    # wherever the candidate draw happened to be dense.
    rewards = np.array([w.aptitude for w in pool])
    targets = np.linspace(rewards.min(), rewards.max(), args.tiers)
    taken: set[int] = set()
    chosen = []
    for t in targets:
        order = np.argsort(np.abs(rewards - t))
        pick = next(int(i) for i in order if int(i) not in taken)
        taken.add(pick)
        chosen.append(pool[pick])
    chosen.sort(key=lambda w: w.aptitude)
    ladder = [Worker(f"worker_t{rank + 1}", w.params, w.aptitude)
              for rank, w in enumerate(chosen)]
    ladder.append(reference)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    save_workers(ladder, args.out)

    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    with open(args.report, "w") as fh:
        json.dump({
            "calib_seeds": [calib[0], calib[-1]],
            "n_calib": len(calib),
            "reference": ref_stats,
            "candidates": measured,
            "ladder": [w.to_dict() for w in ladder],
            "seconds": time.time() - t0,
        }, fh, indent=2)

    print(f"\nladder ({len(ladder)} workers) -> {args.out}")
    for w in ladder:
        print(f"  {w.name:12s} mean reward {w.aptitude:8.1f}")
    print(f"calibration took {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
