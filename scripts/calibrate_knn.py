#!/usr/bin/env python
"""Measure what the surrogate needs, for the AI the project actually trains.

``reports/curve.csv`` and ``reports/surrogate.json`` were measured with an
8-64-64-4 MLP trained for 40 epochs.  The platform now clones with
1-nearest-neighbour over a scipy cKDTree, which fits ~500x faster and behaves
*differently* on mixed data, so the old lookup table describes a learner that
is no longer used.  This script re-measures the same four things for KNN-1:

1. **The floor.**  What the platform deploys before it owns any recordings.
   For the KNN backend that is a constant action, not an unfitted network.
2. **Per-worker reward distributions**, for the workers themselves.
3. **The learning curve**, worker by worker and size by size.  KNN-1 is
   deterministic given a dataset, so the spread within a cell comes from
   *which* recordings were drawn, not from a training seed: each cell is
   measured over several independent subsets of the recording pool.
4. **Mixtures** -- datasets contributed by several workers at once, which is
   what the game actually produces.  Pairs, random multi-worker draws, and a
   dense sweep over one nominated roster.

Every AI cell also keeps the full reward *quantiles* of the trained model, so
the surrogate can sample the AI's outcomes from the AI's own measured
distribution rather than from a worker's.

Only the worker's own recorded action is ever a label.  No optimal controller
is consulted anywhere in this file.

    .venv/bin/python scripts/calibrate_knn.py --out reports/knn_measurements.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
# The KNN learner itself is the one from the sandbox study that chose it;
# re-implementing it here would risk measuring a different model.
sys.path.insert(0, str(REPO / "sandbox"))
from knn_variants import KNN  # noqa: E402

from lander import seeds as S  # noqa: E402
from lander.rollout import run_seeds, summarize  # noqa: E402
from lander.workers import load_workers  # noqa: E402

QUANTILE_GRID = np.arange(0, 101, 5)

#: The roster the economics runs on most often.  Its mixtures get a dense
#: sweep of their own so the mixing rule can be fitted to, and checked on,
#: the datasets this roster can actually produce.
DEFAULT_ROSTER = ["worker_t3", "worker_t4", "worker_t5", "reference"]

# Filled in by main() before the worker pool is forked.
POOL: dict[str, tuple] = {}
EVAL_SEEDS: list[int] = []


# --------------------------------------------------------------------- #
# The recording pool
# --------------------------------------------------------------------- #

def load_pool(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """States, actions and episode bounds, decompressed once.

    ``lander.io.load_demos`` re-reads the whole archive for every episode,
    which is minutes on a thousand-recording pool; this reads it once.
    """
    with np.load(path, allow_pickle=True) as z:
        lengths = z["lengths"]
        states = z["states"].astype(np.float32)
        actions = z["actions"].astype(np.int64)
    bounds = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    return states, actions, bounds


def build_dataset(counts: dict[str, int], draw: int) -> tuple:
    """``counts[w]`` recordings from each worker, no job used twice.

    Contributors are given *disjoint* jobs, as they would be in the game: the
    platform's dataset is a pile of different flights, not the same flight
    flown by several people.  ``draw < 0`` takes the nested prefix of the
    pool -- the exact dataset the MLP curve was measured on.
    """
    names = sorted(counts)
    total = sum(counts.values())
    n_pool = len(POOL[names[0]][2]) - 1
    if draw < 0:
        picked = {w: np.arange(counts[w]) for w in names}
    else:
        tag = repr(sorted(counts.items())).encode() + b"|" + str(draw).encode()
        rng = np.random.default_rng(zlib.crc32(tag))
        idx = rng.choice(n_pool, size=total, replace=False)
        picked, cursor = {}, 0
        for w in names:
            picked[w] = idx[cursor:cursor + counts[w]]
            cursor += counts[w]
    xs, ys = [], []
    for w in names:
        states, actions, bounds = POOL[w]
        for i in picked[w]:
            xs.append(states[bounds[i]:bounds[i + 1]])
            ys.append(actions[bounds[i]:bounds[i + 1]])
    return (np.concatenate(xs).astype(np.float32),
            np.concatenate(ys).astype(np.int64))


# --------------------------------------------------------------------- #
# One measurement
# --------------------------------------------------------------------- #

def score(policy) -> dict:
    eps = run_seeds(policy, EVAL_SEEDS)
    r = np.array([e.reward for e in eps], dtype=np.float64)
    st = summarize(eps)
    return {"mean_reward": st["mean_reward"], "std_reward": st["std_reward"],
            "sem_reward": st["sem_reward"], "landing_rate": st["landing_rate"],
            "success_rate": st["success_rate"],
            "quantiles": [float(q) for q in np.percentile(r, QUANTILE_GRID)]}


def _cell(spec: dict) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    t0 = time.time()
    X, y = build_dataset(spec["counts"], spec["draw"])
    model = KNN(X, y, k=1, name="knn_1")
    out = dict(spec)
    out.update(score(model))
    out["n_pairs"] = int(len(X))
    out["seconds"] = time.time() - t0
    return out


def run_cells(specs: list[dict], n_jobs: int, label: str) -> list[dict]:
    import multiprocessing as mp

    t0 = time.time()
    print(f"{label}: {len(specs)} cells on {n_jobs} processes", flush=True)
    if n_jobs <= 1:
        rows = [_cell(s) for s in specs]
    else:
        ctx = mp.get_context("fork")
        with ctx.Pool(n_jobs) as pool:
            rows = []
            for i, r in enumerate(pool.imap_unordered(_cell, specs, chunksize=1)):
                rows.append(r)
                if (i + 1) % 50 == 0 or i + 1 == len(specs):
                    print(f"  {i + 1}/{len(specs)}  ({time.time() - t0:.0f}s)",
                          flush=True)
    return rows


# --------------------------------------------------------------------- #
# The grids
# --------------------------------------------------------------------- #

def curve_specs(names, sizes, draws) -> list[dict]:
    specs = []
    for w in names:
        for n in sizes:
            specs.append({"kind": "curve", "worker": w, "n": n, "draw": -1,
                          "counts": {w: n}})
            for d in range(draws):
                specs.append({"kind": "curve", "worker": w, "n": n, "draw": d,
                              "counts": {w: n}})
    return specs


def pair_specs(names, sizes, fracs, draws) -> list[dict]:
    specs = []
    for a, b in itertools.combinations(names, 2):
        for n in sizes:
            for f in fracs:
                na = int(round(f * n))
                nb = n - na
                if na == 0 or nb == 0:
                    continue
                for d in range(draws):
                    specs.append({"kind": "pair", "n": n, "draw": d,
                                  "counts": {a: na, b: nb}})
    return specs


def random_specs(names, sizes, count, seed=7) -> list[dict]:
    """Random compositions, so the rule is not fitted only to tidy ratios."""
    rng = np.random.default_rng(seed)
    specs = []
    for j in range(count):
        k = int(rng.integers(2, len(names) + 1))
        members = [str(m) for m in rng.choice(names, size=k, replace=False)]
        w = rng.dirichlet(np.full(k, 0.8))
        n = int(rng.choice(sizes))
        c = np.floor(w * n).astype(int)
        while c.sum() < n:                     # hand the remainder out
            c[int(rng.integers(0, k))] += 1
        counts = {m: int(v) for m, v in zip(members, c) if v > 0}
        if len(counts) < 2:
            continue
        for d in range(2):
            specs.append({"kind": "random", "n": sum(counts.values()),
                          "draw": d, "counts": counts})
    return specs


def roster_specs(roster, sizes, denom, draws) -> list[dict]:
    """Every share vector on a grid of ``1/denom`` over one roster."""
    specs = []
    k = len(roster)
    for parts in itertools.product(range(denom + 1), repeat=k):
        if sum(parts) != denom or sum(p > 0 for p in parts) < 2:
            continue
        for n in sizes:
            counts = {}
            left = n
            for i, (name, p) in enumerate(zip(roster, parts)):
                c = int(round(p / denom * n)) if i < k - 1 else left
                c = max(0, min(c, left))
                if c:
                    counts[name] = c
                left -= c
            if len(counts) < 2 or sum(counts.values()) != n:
                continue
            for d in range(draws):
                specs.append({"kind": "roster", "n": n, "draw": d,
                              "counts": counts})
    return specs


# --------------------------------------------------------------------- #

def write_curve_csv(rows, worker_means, path: Path) -> None:
    import csv as _csv

    by = {}
    for r in rows:
        if r["kind"] != "curve" or r["draw"] < 0:
            continue
        by.setdefault((r["worker"], r["n"]), []).append(r)
    with open(path, "w", newline="") as fh:
        w = _csv.writer(fh)
        w.writerow(["worker", "worker_mean_reward", "n_demos", "n_pairs",
                    "ai_mean_reward", "sem_over_fits", "spread_over_fits",
                    "within_run_std", "landing_rate", "success_rate", "n_fits"])
        for (name, n), cells in sorted(by.items(), key=lambda kv: (kv[0][0], kv[0][1])):
            m = np.array([c["mean_reward"] for c in cells])
            w.writerow([
                name, f"{worker_means[name]:.2f}", n,
                int(np.mean([c["n_pairs"] for c in cells])),
                f"{m.mean():.2f}",
                f"{m.std(ddof=1) / np.sqrt(len(m)):.2f}",
                f"{m.max() - m.min():.2f}",
                f"{np.mean([c['std_reward'] for c in cells]):.2f}",
                f"{np.mean([c['landing_rate'] for c in cells]):.3f}",
                f"{np.mean([c['success_rate'] for c in cells]):.3f}",
                len(m)])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool-dir", default="data/demos_pool")
    ap.add_argument("--workers", default="data/workers.json")
    ap.add_argument("--out", type=Path, default=Path("reports/knn_measurements.json"))
    ap.add_argument("--curve-out", type=Path, default=Path("reports/curve_knn.csv"))
    ap.add_argument("--n-eval", type=int, default=200)
    ap.add_argument("--n-jobs", type=int, default=20)
    ap.add_argument("--sizes", type=int, nargs="+",
                    default=[5, 10, 25, 50, 100, 200])
    ap.add_argument("--curve-draws", type=int, default=12)
    ap.add_argument("--mix-sizes", type=int, nargs="+", default=[25, 50, 100, 200])
    ap.add_argument("--pair-draws", type=int, default=2)
    ap.add_argument("--roster", nargs="+", default=DEFAULT_ROSTER)
    ap.add_argument("--roster-denom", type=int, default=4)
    ap.add_argument("--roster-draws", type=int, default=2)
    ap.add_argument("--n-random", type=int, default=120)
    args = ap.parse_args(argv)

    global POOL, EVAL_SEEDS
    workers = load_workers(args.workers)
    names = [w.name for w in workers]
    EVAL_SEEDS = S.take(S.EVAL, args.n_eval)
    pool_dir = Path(args.pool_dir)
    for n in names:
        POOL[n] = load_pool(pool_dir / f"{n}.npz")
    pool_n = len(POOL[names[0]][2]) - 1
    demo_seeds = S.take(S.DEMO, pool_n)
    assert not (set(demo_seeds) & set(EVAL_SEEDS)), "train/eval seeds overlap"
    print(f"{len(names)} workers, pool of {pool_n} recordings each "
          f"(seeds {demo_seeds[0]}..{demo_seeds[-1]}), "
          f"{len(EVAL_SEEDS)} held-out jobs "
          f"(seeds {EVAL_SEEDS[0]}..{EVAL_SEEDS[-1]})")

    t_start = time.time()

    # -- the floor: what the KNN backend deploys with no recordings --------
    print("\nfloor: constant-action policies (the KNN backend has no "
          "untrained network)")

    class Constant:
        def __init__(self, a):
            self.a, self.name = a, f"always_{a}"

        def act(self, s, rng=None):
            return self.a

    floors = {}
    for a in range(4):
        st = score(Constant(a))
        floors[f"always_{a}"] = st
        print(f"  always_{a}  {st['mean_reward']:8.1f}  "
              f"landed {st['landing_rate']:4.0%}")
    floor = dict(floors["always_0"])
    floor["policy"] = "always_0"

    # -- the workers themselves -------------------------------------------
    print("\nworkers: own reward distributions on the held-out jobs")
    worker_stats = {}
    for w in workers:
        st = score(w)
        worker_stats[w.name] = st
        print(f"  {w.name:<12} {st['mean_reward']:7.1f} +/- "
              f"{st['std_reward']:6.1f}  landed {st['landing_rate']:4.0%}")
    worker_means = {k: v["mean_reward"] for k, v in worker_stats.items()}

    # -- the grids ---------------------------------------------------------
    specs = curve_specs(names, args.sizes, args.curve_draws)
    curve_rows = run_cells(specs, args.n_jobs, "\nlearning curve")

    mix = (pair_specs(names, args.mix_sizes, [0.25, 0.5, 0.75], args.pair_draws)
           + random_specs(names, args.mix_sizes, args.n_random)
           + roster_specs(args.roster, args.mix_sizes, args.roster_denom,
                          args.roster_draws))
    mix_rows = run_cells(mix, args.n_jobs, "\nmixtures")

    rows = curve_rows + mix_rows
    out = {
        "learner": "knn_1 (cKDTree, standardized features, k=1)",
        "floor": floor,
        "floors": floors,
        "workers": worker_stats,
        "rows": rows,
        "roster": list(args.roster),
        "eval_seeds": [EVAL_SEEDS[0], EVAL_SEEDS[-1], len(EVAL_SEEDS)],
        "demo_seeds": [demo_seeds[0], demo_seeds[-1], pool_n],
        "sizes": list(args.sizes),
        "seconds": time.time() - t_start,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    write_curve_csv(curve_rows, worker_means, args.curve_out)
    print(f"\n{len(rows)} cells in {out['seconds']:.0f}s -> {args.out}")
    print(f"learning curve -> {args.curve_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
