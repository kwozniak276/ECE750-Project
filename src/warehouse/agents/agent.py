"""Workers and the AI: one class, two configurations.

A worker is ``Agent(ManhattanHeuristic(layout), weight, budget)`` where the
budget stands for aptitude. The AI is the same thing with a learned heuristic
and the platform's own budget.

Aptitude has two dials and they do different jobs.

``budget`` is how long the worker looks. With noise off the search is
deterministic, so on a given instance the only traces any budget can produce
are the successive incumbents AWA* finds there, and on this environment that
is usually one. Budget alone therefore separates workers by *whether* they
finish, not by how well. :func:`incumbent_spectrum` measures that ceiling.

``noise`` is how erratic the worker is: the probability of expanding a node
the heuristic did not nominate. It breaks the determinism, so workers of the
same aptitude stop being interchangeable. Recorded paths stay valid and their
labels stay upper bounds on the true cost-to-goal.

What it does *not* do, measured on the 6x6 two-box tier: degrade solution
quality. Cost over optimum sits at 1.00 for every combination of budget and
noise tried, because the anytime loop keeps repairing the incumbent and
Manhattan is strong enough here that the repair converges. Noise buys variety
and pays for it in jobs finished, not in jobs botched. Across six workers at
budget 400 it takes distinct traces per instance from 0.97 to 2.93 and
state-space reach from 3.8% to 5.0%, while coverage falls from 98% to 96%.

Nothing available here makes a worker finish *badly* rather than not finish:
not budget, not noise, and not the weight. The one lever that does is
instance difficulty, since the Manhattan heuristic ignores travel between
drop-offs and loosens as boxes multiply.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from ..data.trace import Trace
from ..env.state import State
from ..search.awastar import SearchResult, search


@dataclass
class Agent:
    """A searcher with a fixed heuristic, weight and expansion budget."""

    heuristic: object
    weight: float = 2.0
    budget: int = 10_000
    name: str = "agent"
    noise: float = 0.0
    """Probability of an off-heuristic expansion. 0 is deterministic."""
    seed: int = 0
    """Distinguishes two workers that are otherwise identical."""

    def solve(self, layout, start: State, instance_id: int = 0) -> SearchResult:
        """Solve one instance.

        The generator is reseeded from ``(seed, instance_id)`` so a run is
        reproducible and does not depend on the order instances arrive in.
        """
        self.heuristic.reset_counter()
        return search(
            layout,
            start,
            self.heuristic,
            self.weight,
            self.budget,
            noise=self.noise,
            rng=random.Random((self.seed, instance_id).__hash__()),
        )

    def work(self, layout, start: State, instance_id: int = -1) -> Trace | None:
        """Solve and record. Returns ``None`` when the budget ran out first.

        Only the final incumbent path is recorded, never the search tree: a
        worker hands over the job they did, not the deliberation behind it. A
        worker who never reached the goal yields no valid labels at all.
        """
        result = self.solve(layout, start, instance_id)
        if not result.solved:
            return None
        plan = result.best
        return Trace(
            instance_id=instance_id,
            agent_name=self.name,
            budget=self.budget,
            weight=self.weight,
            states=list(plan.states),
            actions=list(plan.actions),
            cost=plan.cost,
            expansions=result.expansions,
            h_evals=result.h_evals,
            n_incumbents=len(result.incumbents),
            exhausted=result.exhausted,
            noise=self.noise,
            seed=self.seed,
        )


def make_workers(
    layout,
    budgets,
    weight: float = 2.0,
    noises=0.0,
    seed: int = 0,
    heuristic_factory=None,
):
    """One worker per aptitude level, each with its own heuristic instance.

    ``noises`` is either one value for every worker or a list parallel to
    ``budgets``, which is how you sweep the two dials independently.
    """
    if heuristic_factory is None:
        from ..heuristics.manhattan import ManhattanHeuristic

        heuristic_factory = lambda: ManhattanHeuristic(layout)  # noqa: E731
    if isinstance(noises, (int, float)):
        noises = [float(noises)] * len(budgets)
    if len(noises) != len(budgets):
        raise ValueError("noises must be a scalar or match budgets in length")
    return [
        Agent(
            heuristic_factory(),
            weight=weight,
            budget=b,
            name=f"worker_b{b}" + (f"_p{p:g}" if p else ""),
            noise=p,
            seed=seed + i,
        )
        for i, (b, p) in enumerate(zip(budgets, noises))
    ]


def trace_diversity(layout, starts, budget, weight=2.0, noise=0.1, n_workers=8, seed=0):
    """Distinct traces that ``n_workers`` identical-aptitude workers produce.

    This is the dial's whole purpose. With noise at 0 the answer is 1 on every
    instance; the question is what it buys at a given probability, and what it
    costs in coverage and in solution quality.
    """
    from ..heuristics.manhattan import ManhattanHeuristic

    workers = [
        Agent(ManhattanHeuristic(layout), weight, budget, f"w{i}", noise, seed + i)
        for i in range(n_workers)
    ]
    distinct, solved, costs = [], 0, []
    for j, start in enumerate(starts):
        paths = set()
        for w in workers:
            r = w.solve(layout, start, j)
            if r.solved:
                solved += 1
                costs.append(r.cost)
                paths.add(tuple(r.best.states))
        distinct.append(len(paths))
    n = len(starts) * n_workers
    return {
        "mean_distinct_traces": sum(distinct) / len(distinct),
        "coverage": solved / n,
        "mean_cost": sum(costs) / len(costs) if costs else float("nan"),
    }


def incumbent_spectrum(layout, starts, weight: float = 2.0, budget: int = 10**7):
    """How many distinct solutions an unbounded search finds per instance.

    This is the ceiling on how far aptitude levels can possibly separate: no
    budget can produce a trace that is not one of these. If the counts come
    back at one or two, budget alone is not buying you varied training data.
    """
    from ..heuristics.manhattan import ManhattanHeuristic

    h = ManhattanHeuristic(layout)
    counts = []
    for start in starts:
        h.reset_counter()
        counts.append(len(search(layout, start, h, weight, budget).incumbents))
    return counts
