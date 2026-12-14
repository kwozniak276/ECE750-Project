"""Action set, transition function, and its inverse.

Carry semantics, not push semantics. The agent picks a box up, walks with it
and puts it down. There are no deadlocks, so every placement on a connected
free region is solvable and the instance generator needs no solvability
filter.

Mechanics settled here, all at unit cost:
  * the agent carries at most one box at a time;
  * the agent may walk over a box lying on the floor, only shelves block it;
  * two boxes may not occupy the same cell, so a drop needs a clear cell.
"""
from __future__ import annotations

from enum import IntEnum

from .state import CARRIED, NO_BOX, State


class Action(IntEnum):
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3
    PICKUP = 4
    DROP = 5

    @property
    def label(self) -> str:
        return ("up", "down", "left", "right", "pickup", "drop")[int(self)]


COST = 1


def successors(layout, s: State) -> list[tuple[Action, State, int]]:
    """Every ``(action, next_state, cost)`` legal in ``s``."""
    out: list[tuple[Action, State, int]] = []

    for action, cell in layout.moves[s.agent]:
        out.append((action, State(cell, s.boxes, s.carried), COST))

    if s.carried == NO_BOX:
        for b, pos in enumerate(s.boxes):
            if pos == s.agent:
                boxes = list(s.boxes)
                boxes[b] = CARRIED
                out.append((Action.PICKUP, State(s.agent, tuple(boxes), b), COST))
                break  # no stacking, so at most one box is ever here
    elif all(pos != s.agent for pos in s.boxes):
        boxes = list(s.boxes)
        boxes[s.carried] = s.agent
        out.append((Action.DROP, State(s.agent, tuple(boxes), NO_BOX), COST))

    return out


def apply(layout, s: State, action: Action) -> State:
    """Apply ``action``, raising if it is not legal in ``s``."""
    for candidate, nxt, _ in successors(layout, s):
        if candidate == action:
            return nxt
    raise ValueError(f"{action.label} is not applicable in {s}")


def predecessors(layout, s: State) -> list[State]:
    """Every state with ``s`` as a successor.

    Used for the backward sweep that produces exact h*. Each clause is the
    inverse of one clause of :func:`successors`; the two are checked against
    each other in the test suite.
    """
    out: list[State] = []

    # Reverse of a move. A carried box travels with the agent, so only the
    # agent's cell changes either way.
    for prev in layout.neighbors[s.agent]:
        out.append(State(prev, s.boxes, s.carried))

    if s.carried != NO_BOX:
        # Reverse of a pickup: the box was on the floor under the agent.
        b = s.carried
        if all(pos != s.agent for j, pos in enumerate(s.boxes) if j != b):
            boxes = list(s.boxes)
            boxes[b] = s.agent
            out.append(State(s.agent, tuple(boxes), NO_BOX))
    else:
        # Reverse of a drop: a box under the agent was in hand a moment ago.
        for b, pos in enumerate(s.boxes):
            if pos == s.agent:
                boxes = list(s.boxes)
                boxes[b] = CARRIED
                out.append(State(s.agent, tuple(boxes), b))

    return out
