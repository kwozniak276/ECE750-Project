"""Anytime weighted A*: the one search used by both workers and the AI.

A worker and the AI differ only in the heuristic handed in and the expansion
budget. Keeping a single implementation is what makes the comparison between
them honest.

Ordering uses  ``f' = g + weight * h``  so a first solution turns up quickly.
Pruning uses   ``f  = g + h``           because that is the honest lower bound.

A node is discarded when ``g + h >= cost(incumbent)``: it cannot lead to
anything better than what is already in hand. With an admissible heuristic the
first solution costs at most ``weight`` times the optimum, and each later
incumbent is strictly cheaper. With the learned heuristic there is no such
bound and pruning may discard the optimum, so the AI's solution quality
carries no guarantee.

Setting ``weight = 1`` with an admissible heuristic makes the anytime layer
vacuous: the first solution found is already optimal.

``noise`` makes the search erratic: on each iteration, with that probability,
it expands a node drawn uniformly from the open list instead of the one the
heuristic nominates. This is epsilon-greedy node selection. Two things it
costs and one it buys:

  * the ``weight * optimum`` bound on the *first* solution is gone, because
    that bound assumes the lowest-priority node is always the one expanded;
  * expansions are wasted on nodes the heuristic had correctly dismissed, so
    coverage within a fixed budget drops.

In exchange the search stops being deterministic, so two workers with the same
budget and different seeds hand over genuinely different traces. It does not
make the solutions worse: the anytime loop repairs the wasted expansions, so
the cost is paid in jobs unfinished rather than jobs botched. Everything else
survives: plans are still valid paths, labels are still upper bounds on
the true cost-to-goal, incumbents still improve monotonically, and an emptied
open list still proves the result optimal, since that holds whatever order the
nodes came out in.
"""
from __future__ import annotations

import heapq
import itertools
import random
from dataclasses import dataclass, field

from ..env.actions import Action, successors
from ..env.state import State
from ..env.state import is_goal as _is_goal


@dataclass
class Plan:
    """One solution: the executed path and what it cost."""

    states: list[State]
    actions: list[Action]
    cost: int
    expansions_when_found: int

    def __len__(self) -> int:
        return len(self.actions)


@dataclass
class SearchResult:
    """Everything one run of the search produced."""

    incumbents: list[Plan] = field(default_factory=list)
    """Each solution found, in order, strictly improving."""

    expansions: int = 0
    h_evals: int = 0
    generated: int = 0
    exhausted: bool = False
    """True when the open list emptied, which proves ``best`` is optimal."""

    off_heuristic: int = 0
    """Expansions that ignored the heuristic because of ``noise``."""

    @property
    def best(self) -> Plan | None:
        return self.incumbents[-1] if self.incumbents else None

    @property
    def solved(self) -> bool:
        return bool(self.incumbents)

    @property
    def cost(self) -> int | None:
        return self.incumbents[-1].cost if self.incumbents else None


def _pop_random(heap: list, rng: random.Random):
    """Remove and return a uniformly chosen entry, keeping the heap valid.

    ``heapq`` has no public removal by index. The standard idiom is to move
    the last entry into the hole and sift it both ways; only one of the two
    calls actually moves anything.
    """
    i = rng.randrange(len(heap))
    last = heap.pop()
    if i == len(heap):
        return last
    item, heap[i] = heap[i], last
    heapq._siftup(heap, i)
    heapq._siftdown(heap, 0, i)
    return item


def _reconstruct(parent: dict, goal: State, start: State, expansions: int) -> Plan:
    """Walk parent pointers back to the start.

    Safe to call at any moment: a pointer is only written when a state's best
    known g strictly improves, so g decreases along the chain and it cannot
    cycle.
    """
    states: list[State] = [goal]
    actions: list[Action] = []
    node = goal
    while node != start:
        prev, action = parent[node]
        states.append(prev)
        actions.append(action)
        node = prev
    states.reverse()
    actions.reverse()
    return Plan(states, actions, len(actions), expansions)


def search(
    layout,
    start: State,
    heuristic,
    weight: float = 2.0,
    budget: int = 10_000,
    noise: float = 0.0,
    rng: random.Random | None = None,
) -> SearchResult:
    """Run AWA* from ``start`` until the goal is proven optimal or ``budget`` runs out.

    ``budget`` counts expansions, not generated nodes: popping a goal or a
    stale entry is free.

    ``noise`` is the per-iteration probability of ignoring the heuristic and
    expanding a random open node instead. At 0 the search is deterministic and
    identical runs give identical traces.
    """
    result = SearchResult()
    rng = rng or random.Random(0)
    h_start = heuristic(start)

    if _is_goal(layout, start):
        result.incumbents.append(Plan([start], [], 0, 0))
        result.exhausted = True
        result.h_evals = heuristic.calls
        return result

    counter = itertools.count()
    best_g: dict[State, int] = {start: 0}
    parent: dict[State, tuple[State, Action]] = {}
    open_heap: list[tuple[float, int, State, int, float]] = [
        (weight * h_start, next(counter), start, 0, h_start)
    ]
    incumbent_cost = float("inf")

    while open_heap:
        if result.expansions >= budget:
            break
        if noise and len(open_heap) > 1 and rng.random() < noise:
            entry = _pop_random(open_heap, rng)
            result.off_heuristic += 1
        else:
            entry = heapq.heappop(open_heap)
        _, _, state, g, h = entry

        if g > best_g.get(state, float("inf")):
            continue  # a cheaper route to this state was found after it was queued
        if g + h >= incumbent_cost:
            continue  # cannot beat what we already hold

        if _is_goal(layout, state):
            plan = _reconstruct(parent, state, start, result.expansions)
            if plan.cost < incumbent_cost:
                incumbent_cost = plan.cost
                result.incumbents.append(plan)
            continue

        result.expansions += 1
        for action, nxt, cost in successors(layout, state):
            result.generated += 1
            g_next = g + cost
            if g_next >= best_g.get(nxt, float("inf")):
                continue
            h_next = heuristic(nxt)
            if g_next + h_next >= incumbent_cost:
                continue
            best_g[nxt] = g_next
            parent[nxt] = (state, action)
            heapq.heappush(
                open_heap,
                (g_next + weight * h_next, next(counter), nxt, g_next, h_next),
            )
    else:
        # The loop ended because the open list emptied, not on the budget.
        result.exhausted = True

    result.h_evals = heuristic.calls
    return result
