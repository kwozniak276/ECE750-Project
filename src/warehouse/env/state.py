"""The varying part of a task: immutable, hashable, cheap to copy.

The closed list, the SAI de-duplication pass and the exact-h* table are all
keyed by State, so hashing is on the hot path. A NamedTuple of ints is the
right shape; a mutable grid is not.
"""
from __future__ import annotations

from typing import NamedTuple

#: Sentinel stored in ``boxes[i]`` while box ``i`` is in the agent's hands.
CARRIED = -1
#: Sentinel stored in ``State.carried`` while the agent's hands are empty.
NO_BOX = -1


class State(NamedTuple):
    """A complete configuration of the warehouse."""

    agent: int
    """Flat cell index of the worker."""

    boxes: tuple[int, ...]
    """``boxes[i]`` is box ``i``'s flat cell index, or :data:`CARRIED`."""

    carried: int
    """Box id currently held, or :data:`NO_BOX`."""

    @property
    def n_boxes(self) -> int:
        return len(self.boxes)

    def box_cell(self, box: int, agent: int | None = None) -> int:
        """Where box ``box`` physically is; a carried box is at the agent."""
        pos = self.boxes[box]
        return (self.agent if agent is None else agent) if pos == CARRIED else pos

    def to_json(self) -> dict:
        return {"agent": self.agent, "boxes": list(self.boxes), "carried": self.carried}

    @staticmethod
    def from_json(d: dict) -> "State":
        return State(int(d["agent"]), tuple(int(b) for b in d["boxes"]), int(d["carried"]))


def is_goal(layout, state: State) -> bool:
    """True when every box sits on its target and the agent's hands are empty."""
    return state.carried == NO_BOX and state.boxes == layout.targets
