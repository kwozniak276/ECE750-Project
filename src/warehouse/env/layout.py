"""Static warehouse description, shared by every instance and never stored in a State.

Keeping the grid, the shelves and the targets out here is what lets a State be
a short tuple of ints, and it is what gives the network a fixed input width.
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Iterable

from .state import State


@dataclass(frozen=True)
class Layout:
    """Grid, blocked cells and per-box destinations."""

    width: int
    height: int
    shelves: frozenset[int]
    targets: tuple[int, ...]

    # ---- derived, built in __post_init__ -------------------------------
    free: tuple[int, ...] = ()
    free_index: dict = None          # cell -> position in `free`
    neighbors: tuple = ()            # cell -> tuple of adjacent free cells
    moves: tuple = ()                # cell -> tuple of (Action, neighbour cell)

    def __post_init__(self) -> None:
        from .actions import Action  # local import: actions imports Layout types

        n = self.width * self.height
        free = tuple(c for c in range(n) if c not in self.shelves)
        object.__setattr__(self, "free", free)
        object.__setattr__(self, "free_index", {c: i for i, c in enumerate(free)})

        deltas = (
            (Action.UP, -1, 0),
            (Action.DOWN, 1, 0),
            (Action.LEFT, 0, -1),
            (Action.RIGHT, 0, 1),
        )
        neighbors: list[tuple[int, ...]] = []
        moves: list[tuple[tuple, ...]] = []
        for cell in range(n):
            if cell in self.shelves:
                neighbors.append(())
                moves.append(())
                continue
            r, c = divmod(cell, self.width)
            adj, mv = [], []
            for action, dr, dc in deltas:
                rr, cc = r + dr, c + dc
                if 0 <= rr < self.height and 0 <= cc < self.width:
                    nxt = rr * self.width + cc
                    if nxt not in self.shelves:
                        adj.append(nxt)
                        mv.append((action, nxt))
            neighbors.append(tuple(adj))
            moves.append(tuple(mv))
        object.__setattr__(self, "neighbors", tuple(neighbors))
        object.__setattr__(self, "moves", tuple(moves))

    # ---- geometry -------------------------------------------------------
    @property
    def n_cells(self) -> int:
        return self.width * self.height

    @property
    def n_boxes(self) -> int:
        return len(self.targets)

    def rc(self, cell: int) -> tuple[int, int]:
        return divmod(cell, self.width)

    def idx(self, row: int, col: int) -> int:
        return row * self.width + col

    def manhattan(self, a: int, b: int) -> int:
        ar, ac = divmod(a, self.width)
        br, bc = divmod(b, self.width)
        return abs(ar - br) + abs(ac - bc)

    def true_distance(self, source: int) -> dict[int, int]:
        """Shelf-aware shortest-path distances from ``source`` over free cells.

        Not used by the Manhattan heuristic, but it is the strictly stronger
        admissible alternative and it is cheap to precompute at this scale.
        """
        dist = {source: 0}
        queue = deque([source])
        while queue:
            cell = queue.popleft()
            for nxt in self.neighbors[cell]:
                if nxt not in dist:
                    dist[nxt] = dist[cell] + 1
                    queue.append(nxt)
        return dist

    def is_connected(self) -> bool:
        """True when every free cell is reachable from every other."""
        if not self.free:
            return False
        return len(self.true_distance(self.free[0])) == len(self.free)

    # ---- goal -----------------------------------------------------------
    def goal_states(self) -> Iterable[State]:
        """Every state satisfying the goal: boxes placed, hands empty, agent anywhere."""
        from .state import NO_BOX

        for cell in self.free:
            yield State(cell, self.targets, NO_BOX)

    # ---- serialisation --------------------------------------------------
    def to_json(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "shelves": sorted(self.shelves),
            "targets": list(self.targets),
        }

    @staticmethod
    def from_json(d: dict) -> "Layout":
        return Layout(
            width=int(d["width"]),
            height=int(d["height"]),
            shelves=frozenset(int(s) for s in d["shelves"]),
            targets=tuple(int(t) for t in d["targets"]),
        )


def place_shelves(
    width: int,
    height: int,
    n_shelves: int,
    n_needed: int,
    rng: random.Random,
) -> tuple[frozenset[int], tuple[int, ...]]:
    """Blocked cells leaving one connected free region, and that region.

    Shelves are scattered at random, then rejected and resampled until the
    free cells form one component, so solvability is never in doubt: under
    carry semantics any placement on a connected region is solvable.
    """
    n = width * height
    for _ in range(1000):
        shelves = frozenset(rng.sample(range(n), n_shelves))
        probe = Layout(width, height, shelves, ())
        if len(probe.free) < n_needed or not probe.is_connected():
            continue
        return shelves, probe.free
    raise RuntimeError(
        f"could not place {n_shelves} shelves on {width}x{height} leaving a "
        f"connected region with room for {n_needed} occupied cells"
    )


def make_layout(
    width: int,
    height: int,
    n_boxes: int,
    shelf_density: float = 0.15,
    rng: random.Random | None = None,
) -> Layout:
    """A random layout with random targets, for probing one fixed warehouse."""
    rng = rng or random.Random(0)
    n_shelves = int(round(shelf_density * width * height))
    shelves, free = place_shelves(width, height, n_shelves, n_boxes + 1, rng)
    return Layout(width, height, shelves, tuple(rng.sample(free, n_boxes)))
