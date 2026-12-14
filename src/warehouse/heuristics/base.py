"""Heuristic interface and the trivial baselines.

Every heuristic counts its own calls. Evaluations are tallied separately from
expansions because a network forward pass costs orders of magnitude more than
a Manhattan computation, and the economic layer will eventually have to price
that difference rather than assume it away.
"""
from __future__ import annotations

from ..env.state import State


class Heuristic:
    """Base class. Subclasses implement :meth:`value`."""

    name = "base"

    def __init__(self) -> None:
        self.calls = 0

    def value(self, state: State) -> float:
        raise NotImplementedError

    def __call__(self, state: State) -> float:
        self.calls += 1
        return self.value(state)

    def reset_counter(self) -> None:
        self.calls = 0


class ZeroHeuristic(Heuristic):
    """h = 0. Turns the search into Dijkstra; the uninformed baseline."""

    name = "zero"

    def value(self, state: State) -> float:
        return 0.0
