"""What the AI is worth when several workers contributed the data.

The learning curve is a lookup: it says what a dataset from *one* worker is
worth.  The game buys from several at once, and this is the one part of the
surrogate that has to be a model rather than a measurement.  So the candidate
models live here, in one place, and both the script that fits them
(``scripts/fit_mixing_knn.py``) and the surrogate that uses the winner
(``labor.envs.calibrated``) import them -- there is no second copy to drift.

A 1-nearest-neighbour learner mixes differently from a network.  A network
averages gradients, so one careless contributor drags the whole fitted
function down.  1-NN answers each query with whichever single recording lies
closest, so a contributor only matters where its points are nearest: a local
effect that scales with its *share* of the points.  Three families follow
from that, and which of them is right is settled by measurement, not here:

``linear``, ``dispersion``, ``deficit``, ``contamination``
    Reward space.  ``dispersion`` is the rule fitted for the MLP.
``land_*``
    Landing-rate space.  Reward is nearly affine in landing rate and landing
    is what a mixture destroys, so blending there and mapping back is not the
    same as blending reward.  ``land_hazard`` is the nearest-neighbour story
    written out: if each step is answered by contributor ``i`` with
    probability ``s_i`` and each contributor carries a per-step failure
    hazard, hazards add and landing rates multiply, which makes the
    mixture's landing rate the share-weighted *geometric* mean.  It has no
    free parameter at all.
``*_own``
    Any of the above with each contributor scored at its own recording count
    instead of at the total dataset size -- with 1-NN a contributor covers
    state space as densely as a pure dataset of its own size would, so that
    is the density its answers come from.
"""

from __future__ import annotations

import collections
import csv
import functools
from pathlib import Path

import numpy as np

__all__ = ["Curve", "make_rule", "RULES", "predict_with"]


class Curve:
    """The measured single-worker curve, log-interpolated in dataset size.

    Log, because that is the axis the curve was measured on and it is steep
    at the left end.  Below the smallest measured size it runs down to the
    untrained floor, which is where every learning curve starts.
    """

    def __init__(self, path: str | Path, floor_reward: float,
                 floor_landing: float = 0.0):
        rows = list(csv.DictReader(open(path)))
        self.reward: dict[str, dict[int, float]] = collections.defaultdict(dict)
        self.landing: dict[str, dict[int, float]] = collections.defaultdict(dict)
        for r in rows:
            n = int(r["n_demos"])
            self.reward[r["worker"]][n] = float(r["ai_mean_reward"])
            self.landing[r["worker"]][n] = float(r["landing_rate"])
        self.reward = dict(self.reward)
        self.landing = dict(self.landing)
        self.sizes = sorted({int(r["n_demos"]) for r in rows})
        self._xs = np.log([1.0] + [float(s) for s in self.sizes])
        self.floor_reward = float(floor_reward)
        self.floor_landing = float(floor_landing)

    def _interp(self, table, floor, worker, n):
        if n <= 0:
            return floor
        ys = np.array([floor] + [table[worker][s] for s in self.sizes])
        return float(np.interp(np.log(max(float(n), 1.0)), self._xs, ys))

    # Cached: there are six workers and a handful of dataset sizes, and the
    # mixing fit asks for the same values hundreds of thousands of times.
    @functools.lru_cache(maxsize=4096)
    def g(self, worker: str, n: int) -> float:
        """AI reward from ``n`` recordings by ``worker`` alone."""
        return self._interp(self.reward, self.floor_reward, worker, n)

    @functools.lru_cache(maxsize=4096)
    def land(self, worker: str, n: int) -> float:
        """AI landing rate from ``n`` recordings by ``worker`` alone."""
        return float(np.clip(
            self._interp(self.landing, self.floor_landing, worker, n),
            1e-4, 1.0))


@functools.lru_cache(maxsize=8192)
def _parts_cached(curve: Curve, items: tuple, total: int, own: bool):
    s = np.array([c / total for _, c in items], dtype=np.float64)
    g = np.array([curve.g(w, c if own else total) for w, c in items],
                 dtype=np.float64)
    L = np.array([curve.land(w, c if own else total) for w, c in items],
                 dtype=np.float64)
    return s, g, L, np.log(L)


def _parts(curve: Curve, counts: dict, total: int, own: bool):
    """Per-contributor curve values, at own count or at the total size.

    Cached on the composition: the mixing fit evaluates the same few hundred
    compositions at thousands of parameter values, and the lookups do not
    depend on the parameters.
    """
    s, g, L, _ = _parts_cached(curve, tuple(sorted(counts.items())),
                               int(total), bool(own))
    return s, g, L


def _reward_of(lmap, L):
    return float(lmap["intercept"] + lmap["slope"] * L)


def _power_mean(s, L, p):
    if abs(p) < 1e-3:
        return float(np.exp(s @ np.log(L)))
    return float((s @ (L ** p)) ** (1.0 / p))


def make_rule(name: str):
    """``(predict(curve, lmap, counts, total, theta), n_params, bounds)``."""
    own = name.endswith("_own")
    base = name[:-4] if own else name

    if base == "linear":
        def f(curve, lmap, counts, total, th):
            s, g, _ = _parts(curve, counts, total, own)
            return float(s @ g)
        return f, 0, []

    if base == "dispersion":
        # 1 - sum(share^2) is the chance two recordings come from different
        # workers: zero for a pure dataset, largest at an even mix.
        def f(curve, lmap, counts, total, th):
            s, g, _ = _parts(curve, counts, total, own)
            return float(s @ g - th[0] * (1.0 - s @ s) * (g.max() - g.min()))
        return f, 1, [(0.0, 1.0)]

    if base == "deficit":
        def f(curve, lmap, counts, total, th):
            s, g, _ = _parts(curve, counts, total, own)
            blend = float(s @ g)
            return blend - th[0] * (g.max() - blend)
        return f, 1, [(0.0, 2.0)]

    if base == "contamination":
        # Damage scales with the share held by anyone but the best
        # contributor: the fraction of queries a worse recording answers.
        def f(curve, lmap, counts, total, th):
            s, g, _ = _parts(curve, counts, total, own)
            bad = 1.0 - float(s[int(np.argmax(g))])
            return float(s @ g - th[0] * bad * (g.max() - g.min()))
        return f, 1, [(0.0, 2.0)]

    if base == "land_mean":
        def f(curve, lmap, counts, total, th):
            s, _, L = _parts(curve, counts, total, own)
            return _reward_of(lmap, float(s @ L))
        return f, 0, []

    if base == "land_hazard":
        def f(curve, lmap, counts, total, th):
            s, _, L = _parts(curve, counts, total, own)
            return _reward_of(lmap, float(np.exp(s @ np.log(L))))
        return f, 0, []

    if base == "land_hazard_a":
        def f(curve, lmap, counts, total, th):
            s, _, L = _parts(curve, counts, total, own)
            return _reward_of(lmap, float(np.exp(th[0] * (s @ np.log(L)))))
        return f, 1, [(0.2, 3.0)]

    if base == "land_power":
        # p -> 0 is hazard mixing, p = 1 is the share-weighted blend, so the
        # fitted exponent says which story the measurements prefer.
        def f(curve, lmap, counts, total, th):
            s, _, L = _parts(curve, counts, total, own)
            return _reward_of(lmap, _power_mean(s, L, th[0]))
        return f, 1, [(-2.0, 2.0)]

    if base == "land_contamination":
        def f(curve, lmap, counts, total, th):
            s, g, L = _parts(curve, counts, total, own)
            bad = 1.0 - float(s[int(np.argmax(g))])
            m = float(s @ L) - th[0] * bad * (L.max() - L.min())
            return _reward_of(lmap, float(np.clip(m, 0.0, 1.0)))
        return f, 1, [(0.0, 2.0)]

    if base == "land_power_c":
        def f(curve, lmap, counts, total, th):
            s, g, L = _parts(curve, counts, total, own)
            m = _power_mean(s, L, th[0])
            bad = 1.0 - float(s[int(np.argmax(g))])
            m = m - th[1] * bad * (L.max() - L.min())
            return _reward_of(lmap, float(np.clip(m, 0.0, 1.0)))
        return f, 2, [(-2.0, 2.0), (0.0, 1.0)]

    raise ValueError(f"unknown mixing rule {name!r}")


#: Every candidate, in the order they are reported.
RULES = [
    "linear", "dispersion", "deficit", "contamination",
    "land_mean", "land_hazard", "land_hazard_a", "land_power",
    "land_contamination", "land_power_c",
    "linear_own", "dispersion_own", "deficit_own", "contamination_own",
    "land_mean_own", "land_hazard_own", "land_hazard_a_own",
    "land_power_own", "land_contamination_own", "land_power_c_own",
]


def predict_with(name, curve, lmap, counts, params) -> float:
    """One-shot evaluation, for callers that do not cache the rule."""
    f, _, _ = make_rule(name)
    total = sum(counts.values())
    return f(curve, lmap, counts, total, list(params))
