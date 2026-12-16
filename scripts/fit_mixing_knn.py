#!/usr/bin/env python
"""Choose the mixing rule for the KNN surrogate, on held-out error.

``reports/curve_knn.csv`` says what the AI is worth when every recording came
from one worker.  The game buys from several at once, and this is the only
part of the surrogate that has to be a model rather than a lookup -- so it is
fitted here, against measurements, and judged on *mixtures it was not fitted
to*, next to the irreducible draw-to-draw noise.

A 1-nearest-neighbour model mixes differently from a network.  A network
averages gradients, so one careless contributor drags the whole function
down.  1-NN answers each query with whichever single recording is closest, so
a contributor only matters where its points are nearest -- which is a local
effect, scaling with its *share* of the points, and it suggests two families
the MLP rule never needed:

* **landing-rate space.**  Reward is nearly affine in landing rate, and
  landing is the thing a mixture destroys.  Blending there and mapping back
  is not the same as blending reward.
* **hazard mixing.**  If each step is answered by contributor ``i`` with
  probability ``s_i``, and each contributor has a per-step failure hazard,
  the episode's landing probability is the *geometric* mean of the
  contributors' landing rates weighted by share.  That is a parameter-free
  prediction, and it is the "nearest-neighbour contamination" story written
  out properly.

Each family is also tried with contributors scored at their *own* count
rather than at the total dataset size: with 1-NN a contributor covers state
space as densely as a pure dataset of its own size would, so that is the
density it answers with.

    .venv/bin/python scripts/fit_mixing_knn.py
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path

import numpy as np

from labor.envs.mixing import RULES, Curve, make_rule

QUANTILE_GRID = np.arange(0, 101, 5)


# --------------------------------------------------------------------- #
# The map the landing-space rules come back through
# --------------------------------------------------------------------- #

def fit_landing_map(rows) -> dict:
    """Reward as a function of landing rate, from single-worker AI cells.

    Fitted only on the pure-dataset cells, so the mixtures the rules are
    judged on play no part in it.
    """
    L = np.array([r["landing_rate"] for r in rows if r["kind"] == "curve"])
    R = np.array([r["mean_reward"] for r in rows if r["kind"] == "curve"])
    A = np.vstack([np.ones_like(L), L]).T
    coef, *_ = np.linalg.lstsq(A, R, rcond=None)
    pred = A @ coef
    ss = 1.0 - np.sum((R - pred) ** 2) / np.sum((R - R.mean()) ** 2)
    return {"intercept": float(coef[0]), "slope": float(coef[1]),
            "r2": float(ss), "n": int(len(L)),
            "rmse": float(np.sqrt(np.mean((R - pred) ** 2)))}


# --------------------------------------------------------------------- #
# Fitting and scoring
# --------------------------------------------------------------------- #

def noise_floor(data) -> tuple[float, float]:
    """``(draw-to-draw sd, standard error of the cell means)``.

    The second is the one a rule should be judged against: the target is the
    *mean* over several independent recording draws, so its own error is the
    within-cell variance divided by the number of draws, not the variance
    itself.  (The MLP fit compared its RMSE against the raw sd, which sets
    the bar lower than it should be.)
    """
    var = [np.var(v, ddof=1) for v in data.values() if len(v) > 1]
    sem = [np.var(v, ddof=1) / len(v) for v in data.values() if len(v) > 1]
    return float(np.sqrt(np.mean(var))), float(np.sqrt(np.mean(sem)))


def groups(rows) -> dict:
    """Mixture cells collapsed to one target per composition."""
    out = collections.defaultdict(list)
    for r in rows:
        if r["kind"] == "curve" or len(r["counts"]) < 2:
            continue
        key = (tuple(sorted(r["counts"].items())), r["n"])
        out[key].append(r["mean_reward"])
    return dict(out)


def fit(rule, curve, lmap, keys, target, n_params, bounds):
    f = rule
    if n_params == 0:
        return []

    def loss(th):
        e = [target[k] - f(curve, lmap, dict(k[0]), k[1], th) for k in keys]
        return float(np.sqrt(np.mean(np.square(e))))

    # Coarse sweep then a local refinement: the surfaces are smooth in the
    # parameters, and an exhaustive fine grid costs far more than it buys.
    if n_params == 1:
        lo, hi = bounds[0]
        grid = np.linspace(lo, hi, 41)
        best = float(grid[int(np.argmin([loss([t]) for t in grid]))])
        step = (hi - lo) / 40
        fine = np.linspace(best - step, best + step, 21)
        best = float(fine[int(np.argmin([loss([t]) for t in fine]))])
        return [best]

    def sweep(g0, g1):
        best, bl = [float(g0[0]), float(g1[0])], np.inf
        for a in g0:
            for b in g1:
                v = loss([a, b])
                if v < bl:
                    bl, best = v, [float(a), float(b)]
        return best

    (l0, h0), (l1, h1) = bounds
    best = sweep(np.linspace(l0, h0, 21), np.linspace(l1, h1, 21))
    s0, s1 = (h0 - l0) / 20, (h1 - l1) / 20
    return sweep(np.linspace(best[0] - s0, best[0] + s0, 11),
                 np.linspace(best[1] - s1, best[1] + s1, 11))


def rmse(rule, curve, lmap, keys, target, th):
    e = [target[k] - rule(curve, lmap, dict(k[0]), k[1], th) for k in keys]
    return float(np.sqrt(np.mean(np.square(e))))


def held_out(name, curve, lmap, keys, target, n_splits=16, seed=0):
    """Average RMSE on compositions the rule was not fitted to."""
    f, npar, bounds = make_rule(name)
    rng = np.random.default_rng(seed)
    keys = list(keys)
    scores, thetas = [], []
    for _ in range(n_splits):
        perm = rng.permutation(len(keys))
        cut = len(keys) // 2
        tr = [keys[i] for i in perm[:cut]]
        te = [keys[i] for i in perm[cut:]]
        th = fit(f, curve, lmap, tr, target, npar, bounds)
        scores.append(rmse(f, curve, lmap, te, target, th))
        thetas.append(th)
    th_all = fit(f, curve, lmap, keys, target, npar, bounds)
    return {"rule": name, "held_out_rmse": float(np.mean(scores)),
            "held_out_sd": float(np.std(scores)),
            "in_sample_rmse": rmse(f, curve, lmap, keys, target, th_all),
            "params": th_all}


def transfer(name, curve, lmap, fit_keys, test_keys, target):
    """Fit on one set of compositions, score on a disjoint other set."""
    f, npar, bounds = make_rule(name)
    th = fit(f, curve, lmap, fit_keys, target, npar, bounds)
    return rmse(f, curve, lmap, test_keys, target, th), th


# --------------------------------------------------------------------- #

def ai_ladder(rows, n_bins=24) -> list[dict]:
    """The AI's own reward distribution as a function of its mean reward.

    Every trained model measured anywhere in this study contributes one
    (mean, quantiles) pair; they are binned by mean so the surrogate can
    interpolate a distribution for an AI of any skill.  This replaces
    interpolating between the *workers'* distributions, which was never the
    right ladder: an AI that scores 150 fails differently from a worker who
    scores 150.
    """
    pts = sorted(((r["mean_reward"], r["quantiles"]) for r in rows),
                 key=lambda t: t[0])
    if not pts:
        return []
    means = np.array([p[0] for p in pts])
    edges = np.quantile(means, np.linspace(0, 1, n_bins + 1))
    edges = np.unique(edges)
    idx = np.clip(np.searchsorted(edges, means, side="right") - 1,
                  0, len(edges) - 2)
    out = []
    for b in range(len(edges) - 1):
        sel = np.where(idx == b)[0]
        if len(sel) == 0:
            continue
        q = np.mean([pts[i][1] for i in sel], axis=0)
        out.append({"mean_reward": float(np.mean(means[sel])),
                    "quantiles": [float(v) for v in q],
                    "n_models": int(len(sel))})
    out.sort(key=lambda d: d["mean_reward"])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--measurements", type=Path,
                    default=Path("reports/knn_measurements.json"))
    ap.add_argument("--curve", type=Path, default=Path("reports/curve_knn.csv"))
    ap.add_argument("--out", type=Path, default=Path("reports/surrogate_knn.json"))
    ap.add_argument("--rosters", nargs="*", default=None,
                    help="extra rosters to fit a tailored rule for, "
                         "each as a comma-separated list of worker names")
    args = ap.parse_args(argv)

    meas = json.loads(args.measurements.read_text())
    rows = meas["rows"]
    floor = meas["floor"]
    curve = Curve(args.curve, floor["mean_reward"], floor["landing_rate"])
    lmap = fit_landing_map(rows)
    print(f"reward = {lmap['intercept']:.1f} + {lmap['slope']:.1f} * landing_rate"
          f"   (R^2 {lmap['r2']:.3f}, rmse {lmap['rmse']:.1f}, "
          f"{lmap['n']} pure-dataset models)")

    data = groups(rows)
    target = {k: float(np.mean(v)) for k, v in data.items()}
    reps = [len(v) for v in data.values()]
    draw_sd, noise = noise_floor(data)
    print(f"\n{len(data)} mixture compositions, {min(reps)}-{max(reps)} "
          f"independent recording draws each")
    print(f"draw-to-draw sd within a composition: {draw_sd:.1f} reward points")
    print(f"standard error of the targets themselves: {noise:.1f} "
          f"(the error no rule can beat -- a rule predicts the *mean* over "
          f"draws, not one draw)")

    keys = sorted(data)
    print(f"\n{'rule':<24}{'held-out':>10}{'(sd)':>7}{'in-sample':>11}  params")
    results = []
    for name in RULES:
        r = held_out(name, curve, lmap, keys, target)
        results.append(r)
        p = ", ".join(f"{v:.3f}" for v in r["params"]) or "-"
        print(f"  {name:<22}{r['held_out_rmse']:>10.1f}"
              f"{r['held_out_sd']:>7.1f}{r['in_sample_rmse']:>11.1f}  {p}")
    results.sort(key=lambda r: r["held_out_rmse"])
    best = results[0]
    linear = next(r for r in results if r["rule"] == "linear")
    print(f"\nchosen: {best['rule']}  held-out RMSE {best['held_out_rmse']:.1f}"
          f"  (linear baseline {linear['held_out_rmse']:.1f}, "
          f"noise floor {noise:.1f})")

    # -- tailored to a roster --------------------------------------------- #
    rosters = [meas.get("roster") or []]
    for r in (args.rosters or []):
        rosters.append([s.strip() for s in r.split(",")])
    by_roster = {}
    for roster in rosters:
        if not roster:
            continue
        rs = set(roster)
        inside = [k for k in keys if set(dict(k[0])) <= rs]
        outside = [k for k in keys if not set(dict(k[0])) <= rs]
        if len(inside) < 8:
            continue
        key = "+".join(sorted(roster))
        print(f"\nroster {key}: {len(inside)} of its own compositions "
              f"measured, {len(outside)} others")
        print(f"  {'rule':<22}{'global-fit':>12}{'roster-CV':>11}  params")
        entries = []
        for name in RULES:
            # (a) fitted on compositions from outside the roster entirely,
            #     then scored on the roster's -- a pure transfer test.
            e_out, th_out = transfer(name, curve, lmap, outside, inside, target)
            # (b) fitted and scored inside the roster, split in half.
            e_cv = held_out(name, curve, lmap, inside, target, n_splits=16,
                            seed=3)
            entries.append({"rule": name, "transfer_rmse": e_out,
                            "held_out_rmse": e_cv["held_out_rmse"],
                            "params": e_cv["params"],
                            "in_sample_rmse": e_cv["in_sample_rmse"]})
            print(f"    {name:<20}{e_out:>12.1f}{e_cv['held_out_rmse']:>11.1f}"
                  f"  {', '.join(f'{v:.3f}' for v in e_cv['params']) or '-'}")
        entries.sort(key=lambda e: e["held_out_rmse"])
        b = entries[0]
        r_sd, rn = noise_floor({k: data[k] for k in inside})
        lin = next(e for e in entries if e["rule"] == "linear")
        print(f"  chosen for this roster: {b['rule']}  "
              f"held-out {b['held_out_rmse']:.1f}  "
              f"(linear {lin['held_out_rmse']:.1f}, noise {rn:.1f})")
        by_roster[key] = {
            "workers": sorted(roster), "rule": b["rule"],
            "params": b["params"], "rmse": b["held_out_rmse"],
            "rmse_linear": lin["held_out_rmse"],
            "transfer_rmse": b["transfer_rmse"],
            "seed_noise": rn, "draw_sd": r_sd, "n_cells": len(inside),
            "candidates": entries,
        }

    # -- worst remaining cells -------------------------------------------- #
    f, _, _ = make_rule(best["rule"])
    resid = sorted(((target[k] - f(curve, lmap, dict(k[0]), k[1],
                                   best["params"]), k) for k in keys),
                   key=lambda t: -abs(t[0]))
    print("\nworst remaining compositions (measured - predicted):")
    for e, k in resid[:10]:
        comp = " ".join(f"{w}:{c}" for w, c in k[0])
        print(f"  n={k[1]:<5}{comp:<58}{e:>+8.1f}")

    out = {
        "learner": meas["learner"],
        "curve": str(args.curve),
        "floor": floor,
        "floors": meas["floors"],
        "workers": {n: {k: v for k, v in d.items()}
                    for n, d in meas["workers"].items()},
        "ai_ladder": ai_ladder(rows),
        "landing_to_reward": lmap,
        "mixing": {
            "rule": best["rule"],
            "params": best["params"],
            "rmse": best["held_out_rmse"],
            "rmse_linear": linear["held_out_rmse"],
            "seed_noise": noise,
            "draw_sd": draw_sd,
            "n_cells": len(data),
            "candidates": results,
            # Kept so the old dispersion-form consumers still work.
            "dispersion_penalty": next(
                r["params"][0] for r in results if r["rule"] == "dispersion"),
        },
        "mixing_by_roster": by_roster,
        "eval_seeds": meas["eval_seeds"],
        "demo_seeds": meas["demo_seeds"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(f"\n-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
