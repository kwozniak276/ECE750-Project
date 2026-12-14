"""Random warehouse scenarios, and random starts over a layout you already have.

:func:`generate_scenarios` is what the pipeline uses: every scenario gets its
own shelves, its own targets and its own starting positions, so a set of them
is a set of unrelated jobs rather than one layout seen from many angles.

Shelves are rejected and resampled until the free cells form one connected
region, so solvability is never in doubt: under carry semantics any placement
on a connected region is solvable.
"""
from __future__ import annotations

import random

from ..data.scenario import Scenario
from .state import NO_BOX, State
from .layout import Layout, place_shelves


def random_scenario(
    width: int,
    height: int,
    n_shelves: int,
    n_boxes: int,
    rng: random.Random,
) -> Scenario:
    """One random scenario: shelves, targets, box starts and the worker's start.

    Boxes, targets and the worker are drawn from the free cells. Boxes sit on
    distinct cells and targets on distinct cells, but a box may start on a
    target and the worker may stand anywhere free.
    """
    n_free_needed = n_boxes + 1
    shelves, free = place_shelves(width, height, n_shelves, n_free_needed, rng)

    boxes = rng.sample(free, n_boxes)
    targets = rng.sample(free, n_boxes)
    worker = rng.choice(free)

    def rc(cell: int) -> tuple[int, int]:
        return divmod(cell, width)

    return Scenario(
        width=width,
        height=height,
        worker=rc(worker),
        boxes=tuple(rc(b) for b in boxes),
        targets=tuple(rc(t) for t in targets),
        shelves=tuple(rc(s) for s in sorted(shelves)),
    )


def generate_scenarios(
    n: int,
    width: int,
    height: int,
    n_shelves: int,
    n_boxes: int,
    rng: random.Random,
    exclude_solved: bool = True,
) -> list[Scenario]:
    """``n`` distinct scenarios, by default none of them already solved."""
    if n_shelves < 0 or n_shelves >= width * height:
        raise ValueError("num_shelves must leave at least one free cell")
    if n_boxes < 1:
        raise ValueError("num_boxes must be at least 1")
    if n_boxes + 1 > width * height - n_shelves:
        raise ValueError(
            f"{n_boxes} boxes and a worker do not fit in "
            f"{width * height - n_shelves} free cells"
        )

    seen: set[tuple] = set()
    out: list[Scenario] = []
    guard = 0
    while len(out) < n:
        guard += 1
        if guard > 100 * n + 1000:
            raise RuntimeError(
                f"only found {len(out)} distinct scenarios; the grid is too small"
            )
        s = random_scenario(width, height, n_shelves, n_boxes, rng)
        if exclude_solved and s.boxes == s.targets:
            continue
        key = (s.worker, s.boxes, s.targets, s.shelves)
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    return out


# ---- fixed-layout starts, for tests and for probing one layout ------------
def random_instance(layout: Layout, rng: random.Random) -> State:
    """One random start over an existing layout: agent and boxes, hands empty."""
    cells = rng.sample(layout.free, layout.n_boxes + 1)
    return State(cells[0], tuple(cells[1:]), NO_BOX)


def generate(
    layout: Layout,
    n_instances: int,
    rng: random.Random,
    exclude_solved: bool = True,
) -> list[State]:
    """``n_instances`` distinct starts over one layout."""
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
