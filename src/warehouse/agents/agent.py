"""A worker: a search with a heuristic, a weight and an expansion budget.

The budget is the worker's aptitude -- how long it looks before giving up.
``noise`` is how erratic it is: the probability of expanding a node the
heuristic did not nominate. With noise at 0 the search is deterministic, so
two workers of the same budget produce the same path; noise is what makes
workers of equal aptitude differ.

The AI is the same class with a learned heuristic and its own budget.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from ..data.run import Run, Worker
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

    def solve(self, layout, start: State, job: int = 0) -> SearchResult:
        """Solve one instance.

        The generator is reseeded from ``(seed, job)`` so a run is
        reproducible and does not depend on the order the jobs arrive in.
        """
        self.heuristic.reset_counter()
        return search(
            layout,
            start,
            self.heuristic,
            self.weight,
            self.budget,
            noise=self.noise,
            rng=random.Random((self.seed, job).__hash__()),
        )

    def spec(self) -> Worker:
        """Who this worker is, for the record."""
        return Worker(self.name, self.budget, self.noise, self.weight, self.seed)

    def work(self, scenario, job: int = 0) -> Run:
        """Attempt one scenario and record the outcome, finished or not.

        Only the final path is recorded, never the search tree: a worker hands
        over the job they did, not the deliberation behind it. A worker who
        ran out of budget records no path and no labels, but the expansions
        they spent are still theirs and are still recorded.

        ``job`` seeds the noise, so a run is reproducible and does not depend
        on the order the jobs arrived in.
        """
        result = self.solve(scenario.layout, scenario.start, job)
        return Run.record(scenario, self.spec(), result)
