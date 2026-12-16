#!/usr/bin/env python
"""Fit the mixing rule to the measured mixtures, and say how well it fits.

``reports/curve.csv`` measures what the AI is worth when every recording came
from one worker.  The game buys from several at once, and this is the only
part of the surrogate that has to be a model rather than a lookup.  So it is
fitted here, against measurements, and its error is reported next to the
irreducible seed-to-seed noise -- because a mixing rule that fits no better
than the noise is not a rule anyone should trust.

Writes the chosen parameters back into the calibration file under "mixing".

    .venv/bin/python scripts/fit_mixing.py
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path

import numpy as np


def load(cal_path: Path, curve_path: Path):
    cal = json.loads(cal_path.read_text())
    rows = list(csv.DictReader(open(curve_path)))
    curve: dict[str, dict[int, float]] = {}
    for r in rows:
        curve.setdefault(r["worker"], {})[int(r["n_demos"])] = \
            float(r["ai_mean_reward"])
    sizes = sorted({int(r["n_demos"]) for r in rows})
    return cal, curve, sizes


def make_g(curve, sizes, floor):
    xs = np.log([1.0] + [float(s) for s in sizes])

    def g(worker: str, n: int) -> float:
        if n <= 0:
            return floor
        ys = np.array([floor] + [curve[worker][s] for s in sizes])
        return float(np.interp(np.log(max(float(n), 1.0)), xs, ys))

    return g


def cells(cal) -> dict:
    out = collections.defaultdict(list)
    for r in cal["mixtures"]:
        out[(r["worker_a"], r["worker_b"], r["n"], r["frac_a"])].append(
            r["mean_reward"])
    return dict(out)


def predict(g, a, b, n, f, lam):
    """Share-weighted blend, docked for disagreement among the teachers."""
    ga, gb = g(a, n), g(b, n)
    blend = f * ga + (1.0 - f) * gb
    disagreement = 1.0 - (f ** 2 + (1.0 - f) ** 2)
    return blend - lam * disagreement * abs(ga - gb)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calibration", type=Path,
                    default=Path("reports/surrogate.json"))
    ap.add_argument("--curve", type=Path, default=Path("reports/curve.csv"))
    ap.add_argument("--write", action="store_true", default=True)
    args = ap.parse_args(argv)

    cal, curve, sizes = load(args.calibration, args.curve)
    floor = float(cal["floor"]["mean_reward"])
    g = make_g(curve, sizes, floor)
    data = cells(cal)

    reps = [len(v) for v in data.values()]
    noise = float(np.sqrt(np.mean(
        [np.var(v, ddof=1) for v in data.values() if len(v) > 1])))
    print(f"{len(data)} mixture cells, {min(reps)}-{max(reps)} training seeds each")
    print(f"seed-to-seed sd within a cell: {noise:.1f} reward points "
          f"(the error no rule can beat)")

    def rmse(lam: float) -> float:
        e = [np.mean(v) - predict(g, a, b, n, f, lam)
             for (a, b, n, f), v in data.items()]
        return float(np.sqrt(np.mean(np.square(e))))

    lams = np.linspace(0.0, 0.6, 121)
    scores = [rmse(l) for l in lams]
    best = float(lams[int(np.argmin(scores))])
    print(f"\n{'dispersion penalty':<24}{'RMSE':>8}")
    for l in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        print(f"  lambda = {l:<13}{rmse(l):>8.1f}" + ("   <- linear" if l == 0 else ""))
    print(f"  best lambda = {best:<8.3f}{min(scores):>8.1f}   <- chosen")

    # Where it still fails, by pair: the residual that matters is systematic.
    print("\nworst remaining cells (measured - predicted):")
    resid = sorted(
        ((np.mean(v) - predict(g, a, b, n, f, best), a, b, n, f)
         for (a, b, n, f), v in data.items()), key=lambda r: -abs(r[0]))
    for e, a, b, n, f in resid[:8]:
        print(f"  {a:>10}/{b:<10} n={n:<4} f={f:<5} {e:>+8.1f}")

    by_pair = collections.defaultdict(list)
    for (a, b, n, f), v in data.items():
        by_pair[(a, b)].append(np.mean(v) - predict(g, a, b, n, f, best))
    print("\nmean signed residual by pair (a systematic sign is a missing effect):")
    for (a, b), es in sorted(by_pair.items(),
                             key=lambda kv: -abs(np.mean(kv[1]))):
        print(f"  {a:>10}/{b:<10} {np.mean(es):>+8.1f}  (n={len(es)})")

    cal["mixing"] = {
        "rule": "share-weighted blend minus dispersion penalty",
        "dispersion_penalty": best,
        "rmse": min(scores),
        "rmse_linear": rmse(0.0),
        "seed_noise": noise,
        "n_cells": len(data),
    }
    if args.write:
        args.calibration.write_text(json.dumps(cal, indent=2))
        print(f"\nwritten to {args.calibration}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
