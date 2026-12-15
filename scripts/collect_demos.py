#!/usr/bin/env python3
"""Record a demonstration set from each worker in the ladder.

Every worker is given the *same* jobs, in the same order, so a dataset of n
demonstrations is the first n of that shared list -- which makes the datasets
along the learning curve nested, and makes two workers' datasets comparable
job for job.  Failed attempts are kept: a demonstration set is
whatever the worker produced, crashes included.

    .venv/bin/python scripts/collect_demos.py --n 200
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from lander import seeds as S
from lander.io import save_demos
from lander.rollout import run_seeds, summarize
from lander.workers import load_workers


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", default="data/workers.json")
    ap.add_argument("--n", type=int, default=200, help="demonstrations per worker")
    ap.add_argument("--out-dir", default="data/demos")
    ap.add_argument("--rng-seed", type=int, default=0,
                    help="drives worker sloppiness, not the tasks themselves")
    args = ap.parse_args()

    workers = load_workers(args.workers)
    demo_seeds = S.take(S.DEMO, args.n)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    for w in workers:
        t0 = time.time()
        demos = run_seeds(w, demo_seeds, keep_trace=True, rng_seed=args.rng_seed)
        st = summarize(demos)
        pairs = sum(len(d.actions) for d in demos)
        save_demos(demos, out / f"{w.name}.npz",
                   meta={"worker": w.to_dict(), "n": args.n,
                         "seed_block": [demo_seeds[0], demo_seeds[-1]],
                         "summary": st, "pairs": pairs})
        print(f"{w.name:12s} {args.n:4d} traces  {pairs:7d} pairs  "
              f"mean {st['mean_reward']:8.1f}  landed {st['landing_rate']:5.0%}  "
              f"{time.time() - t0:5.1f}s")

    print(f"\ntraces -> {out}/")


if __name__ == "__main__":
    main()
