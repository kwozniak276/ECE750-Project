"""Measurement.

Two groups. On held-out starts under a common budget: coverage, solution cost,
expansions, heuristic evaluations. On the small tier, against the exact h*
table: how wrong the heuristic is, and how well it ranks states.

The second group is the whole reason the small tier exists. Expansion counts
alone cannot distinguish a heuristic that is wrong from one that is merely
slow.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


def geometric_mean(values) -> float:
    """Geometric mean, as the paper uses for expansion counts. Zeros shift to one."""
    vals = [max(float(v), 1.0) for v in values]
    if not vals:
        return float("nan")
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


@dataclass
class SearchReport:
    agent: str
    attempted: int
    solved: int
    coverage: float
    mean_cost: float
    geo_expansions: float
    geo_h_evals: float
    optimal_proved: int

    def row(self) -> dict:
        return self.__dict__.copy()


def evaluate_agent(agent, layout, starts) -> SearchReport:
    """Run one agent over a set of starts and summarise."""
    costs, expansions, h_evals, proved = [], [], [], 0
    for start in starts:
        result = agent.solve(layout, start)
        expansions.append(result.expansions)
        h_evals.append(result.h_evals)
        if result.solved:
            costs.append(result.cost)
            proved += int(result.exhausted)
    n = len(starts)
    return SearchReport(
        agent=agent.name,
        attempted=n,
        solved=len(costs),
        coverage=len(costs) / n if n else 0.0,
        mean_cost=sum(costs) / len(costs) if costs else float("nan"),
        geo_expansions=geometric_mean(expansions),
        geo_h_evals=geometric_mean(h_evals),
        optimal_proved=proved,
    )


def heuristic_report(heuristic, h_star: dict) -> dict:
    """Compare a heuristic against the exact table over the whole state space.

    ``admissible`` is the property test in disguise: a hand-written heuristic
    that overestimates anywhere has a bug, and a learned one is expected to.
    """
    diffs, over = [], 0
    for state, truth in h_star.items():
        value = heuristic.value(state)
        diffs.append(value - truth)
        if value > truth + 1e-9:
            over += 1
    n = len(diffs)
    return {
        "n_states": n,
        "mean_abs_error": sum(abs(d) for d in diffs) / n if n else float("nan"),
        "mean_signed_error": sum(diffs) / n if n else float("nan"),
        "n_overestimating": over,
        "admissible": over == 0,
        "rank_correlation": _spearman(heuristic, h_star),
    }


def _spearman(heuristic, h_star: dict) -> float:
    """Spearman correlation between h and h*, with midranks for ties.

    Bettker et al. report this alongside expansions because a heuristic that
    ranks states correctly guides well even when its absolute values are off.
    """
    items = list(h_star.items())
    if len(items) < 2:
        return float("nan")
    xs = [heuristic.value(s) for s, _ in items]
    ys = [float(v) for _, v in items]
    rx, ry = _ranks(xs), _ranks(ys)
    n = len(rx)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return num / (dx * dy) if dx and dy else float("nan")


def _ranks(values) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        mid = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = mid
        i = j + 1
    return ranks
