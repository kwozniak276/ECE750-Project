"""Pooling recorded traces into a training set.

SAI keeps the smallest label seen for each state. It is sound because every
label is witnessed by a path some worker actually walked, so the minimum is
still an upper bound on the true cost-to-goal. It also strips out the
frequency bias from states near the goal, which otherwise appear in every
single trace.

It makes the value of data non-additive across workers: one worker's trace can
lower the labels on another's. That is a result for the economic layer, not an
accident of implementation.
"""
from __future__ import annotations

import random
from collections import Counter

from ..env.state import NO_BOX, State


def pool(traces, contract: str = "recording") -> list[tuple[State, int]]:
    """Flatten traces into ``(state, label)`` pairs under one contract type.

    ``recording`` yields every step of every trace. ``ordinary`` yields only
    the starting state and the final cost, which is one sample per job but
    drawn from the true task distribution.
    """
    out: list[tuple[State, int]] = []
    for t in traces:
        if contract == "recording":
            out.extend(t.samples())
        elif contract == "ordinary":
            out.append(t.outcome_sample())
        else:
            raise ValueError(f"unknown contract {contract!r}")
    return out


def sai(samples) -> dict[State, int]:
    """Sample improvement: keep the minimum label per state."""
    best: dict[State, int] = {}
    for state, label in samples:
        prev = best.get(state)
        if prev is None or label < prev:
            best[state] = label
    return best


def add_random_samples(
    labelled: dict[State, int],
    layout,
    fraction: float,
    rng: random.Random,
) -> dict[State, int]:
    """Pad the set with random states labelled above every observed value.

    The one coverage repair that survives a platform with no transition model:
    it needs only the ability to invent a configuration. Bettker et al.'s
    ablation found the only thing that mattered was that the label is large,
    not that the state is reachable. A state already in the set keeps its own
    label rather than being overwritten.
    """
    if fraction <= 0 or not labelled:
        return dict(labelled)
    out = dict(labelled)
    high = max(labelled.values()) + 1
    target = int(len(labelled) * fraction / (1 - fraction)) if fraction < 1 else len(labelled)
    for _ in range(target * 10):
        if len(out) - len(labelled) >= target:
            break
        cells = rng.sample(layout.free, layout.n_boxes + 1)
        s = State(cells[0], tuple(cells[1:]), NO_BOX)
        if s not in out:
            out[s] = high
    return out


def label_error(labelled: dict[State, int], h_star: dict[State, int]) -> dict:
    """How far the recorded labels sit above the truth. Small tier only."""
    diffs = [labelled[s] - h_star[s] for s in labelled if s in h_star]
    missing = len(labelled) - len(diffs)
    if not diffs:
        return {"n": 0, "mean_excess": float("nan"), "exact": 0.0, "missing": missing}
    return {
        "n": len(diffs),
        "mean_excess": sum(diffs) / len(diffs),
        "max_excess": max(diffs),
        "exact": sum(d == 0 for d in diffs) / len(diffs),
        "missing": missing,
    }


def coverage_stats(labelled: dict[State, int], h_star: dict[State, int]) -> dict:
    """What fraction of the state space the samples touch, and how it is spread.

    The paper's central finding is that this matters more than label accuracy:
    narrow sampling produced their worst heuristic even with near-perfect
    labels. ``by_depth`` shows whether the samples hug the goal.
    """
    by_depth = Counter(h_star[s] for s in labelled if s in h_star)
    whole = Counter(h_star.values())
    return {
        "sampled": len(labelled),
        "state_space": len(h_star),
        "fraction": len(labelled) / len(h_star) if h_star else 0.0,
        "by_depth": {d: by_depth.get(d, 0) / whole[d] for d in sorted(whole)},
    }
