"""Exact h* for the small tier, by sweeping backward from the goal.

This is the reason the small tier exists. Expansion counts alone cannot tell
you whether a heuristic is wrong or merely slow; comparing h against h* over
the whole reachable state space can.

Tractable only while the state space is small. Bettker et al. worked with
spaces of 30K to 1M states for exactly this purpose.
"""
from __future__ import annotations

from collections import deque

from ..env.actions import predecessors, successors
from ..env.state import State


def perfect_h(layout) -> dict[State, int]:
    """Exact cost-to-goal for every state that can reach the goal.

    Multi-source breadth-first search backward from every goal state, which
    under unit costs gives the true optimum. States absent from the result
    cannot reach the goal at all.
    """
    dist: dict[State, int] = {}
    queue: deque[State] = deque()
    for goal in layout.goal_states():
        if goal not in dist:
            dist[goal] = 0
            queue.append(goal)

    while queue:
        state = queue.popleft()
        d = dist[state] + 1
        for prev in predecessors(layout, state):
            if prev not in dist:
                dist[prev] = d
                queue.append(prev)
    return dist


def reachable_from(layout, start: State) -> dict[State, int]:
    """Forward breadth-first distances from ``start``. Used to check connectivity."""
    dist = {start: 0}
    queue = deque([start])
    while queue:
        state = queue.popleft()
        for _, nxt, _ in successors(layout, state):
            if nxt not in dist:
                dist[nxt] = dist[state] + 1
                queue.append(nxt)
    return dist


def state_space_size(layout) -> int:
    """How many states the backward sweep will touch, without running it."""
    return len(perfect_h(layout))
