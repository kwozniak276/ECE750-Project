"""The hand-written admissible heuristic. This is what the workers use.

For each box still out of place the agent must pick it up, walk it at least
its Manhattan distance, and put it down::

    h = sum over unplaced, grounded boxes b of   MD(box_b, target_b) + 2
      + (if carrying c)                          MD(agent, target_c) + 1
      + (if hands empty)        min over unplaced b of MD(agent, box_b)

Admissible under single-carry unit costs. The carrying moves for different
boxes cannot overlap in time, each out-of-place box needs its own pickup and
its own drop, and the walk to the first box happens while carrying nothing, so
no action is counted twice.

It ignores every walk between a drop-off and the next pickup, so it is loose.
That is deliberate: heuristic quality has to matter for the experiment to say
anything, and the learned heuristic needs room to beat this.
"""
from __future__ import annotations

from ..env.state import NO_BOX, State
from .base import Heuristic


class ManhattanHeuristic(Heuristic):
    name = "manhattan"

    def __init__(self, layout, obstacle_aware: bool = False) -> None:
        super().__init__()
        self.layout = layout
        self.obstacle_aware = obstacle_aware
        self._dist: dict[int, dict[int, int]] = {}
        if obstacle_aware:
            self._dist = {c: layout.true_distance(c) for c in layout.free}

    def distance(self, a: int, b: int) -> int:
        """Manhattan by default; shelf-aware shortest path if asked for.

        The shelf-aware variant is also admissible and strictly stronger,
        since it is never below the Manhattan distance.
        """
        if self.obstacle_aware:
            return self._dist[a][b]
        return self.layout.manhattan(a, b)

    def value(self, state: State) -> float:
        layout = self.layout
        targets = layout.targets
        total = 0
        nearest = None

        for b, pos in enumerate(state.boxes):
            if pos == targets[b]:
                continue  # already placed and not in hand
            if b == state.carried:
                total += self.distance(state.agent, targets[b]) + 1  # walk + drop
            else:
                total += self.distance(pos, targets[b]) + 2  # pickup + walk + drop
                reach = self.distance(state.agent, pos)
                nearest = reach if nearest is None else min(nearest, reach)

        if state.carried == NO_BOX and nearest is not None:
            total += nearest  # the walk to whichever box is handled first

        return float(total)
