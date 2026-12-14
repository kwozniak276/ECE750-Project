"""Random initial configurations over a fixed layout and a fixed goal.

The layout, the shelves and the targets stay put; only the starting positions
of the agent and the boxes vary. That is the regime the Bettker et al. results
were established in, and it is what keeps a single network applicable to every
task in the game.
"""
from __future__ import annotations

import random

from .state import NO_BOX, State
from .layout import Layout


def random_instance(layout: Layout, rng: random.Random) -> State:
    """One random start: agent and boxes on distinct free cells, hands empty."""
    cells = rng.sample(layout.free, layout.n_boxes + 1)
    return State(cells[0], tuple(cells[1:]), NO_BOX)


def generate(
    layout: Layout,
    n_instances: int,
    rng: random.Random,
    exclude_solved: bool = True,
) -> list[State]:
    """``n_instances`` distinct starts, optionally skipping any already at the goal."""
    seen: set[State] = set()
    out: list[State] = []
    guard = 0
    while len(out) < n_instances:
        guard += 1
        if guard > 100 * n_instances + 1000:
            raise RuntimeError(
                f"only found {len(out)} distinct starts; the layout is too small"
            )
        s = random_instance(layout, rng)
        if s in seen:
            continue
        if exclude_solved and s.boxes == layout.targets:
            continue
        seen.add(s)
        out.append(s)
    return out
