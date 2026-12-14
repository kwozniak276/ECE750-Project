"""AWA*: correctness of the plans, the anytime property, and budget behaviour."""
import random

import pytest

from warehouse.env.actions import apply
from warehouse.env.generator import generate
from warehouse.env.layout import make_layout
from warehouse.env.state import is_goal
from warehouse.heuristics.base import ZeroHeuristic
from warehouse.heuristics.manhattan import ManhattanHeuristic
from warehouse.search.awastar import search
from warehouse.search.exhaustive import perfect_h


@pytest.fixture(scope="module")
def layout():
    return make_layout(5, 5, 2, 0.1, random.Random(21))


@pytest.fixture(scope="module")
def starts(layout):
    return generate(layout, 25, random.Random(22))


@pytest.fixture(scope="module")
def h_star(layout):
    return perfect_h(layout)


def test_plans_are_executable_and_reach_the_goal(layout, starts):
    h = ManhattanHeuristic(layout)
    for start in starts:
        result = search(layout, start, h, weight=2.0, budget=50_000)
        assert result.solved
        for plan in result.incumbents:
            state = plan.states[0]
            assert state == start
            for i, action in enumerate(plan.actions):
                state = apply(layout, state, action)
                assert state == plan.states[i + 1]
            assert is_goal(layout, state)
            assert plan.cost == len(plan.actions)


def test_incumbents_strictly_improve(layout, starts):
    h = ManhattanHeuristic(layout)
    for start in starts:
        costs = [p.cost for p in search(layout, start, h, 3.0, 50_000).incumbents]
        assert costs == sorted(costs, reverse=True)
        assert len(set(costs)) == len(costs)


def test_exhausted_search_returns_the_optimum(layout, starts, h_star):
    """When the open list empties with an admissible h, the result is optimal."""
    h = ManhattanHeuristic(layout)
    for start in starts:
        result = search(layout, start, h, weight=2.0, budget=10**7)
        assert result.exhausted
        assert result.cost == h_star[start]


def test_weight_one_is_optimal_on_the_first_solution(layout, starts, h_star):
    """With w = 1 and an admissible h the anytime layer has nothing to do."""
    h = ManhattanHeuristic(layout)
    for start in starts:
        result = search(layout, start, h, weight=1.0, budget=10**7)
        assert len(result.incumbents) == 1
        assert result.cost == h_star[start]


def test_first_solution_respects_the_weight_bound(layout, starts, h_star):
    """An admissible h bounds the first solution at w times the optimum."""
    weight = 3.0
    h = ManhattanHeuristic(layout)
    for start in starts:
        result = search(layout, start, h, weight=weight, budget=10**7)
        assert result.incumbents[0].cost <= weight * h_star[start]


def test_budget_caps_expansions(layout, starts):
    h = ManhattanHeuristic(layout)
    for start in starts:
        result = search(layout, start, h, weight=2.0, budget=7)
        assert result.expansions <= 7


def test_smaller_budget_never_beats_a_larger_one(layout, starts):
    """Budget is aptitude: more of it may help, and can never hurt."""
    h = ManhattanHeuristic(layout)
    for start in starts:
        small = search(layout, start, h, 2.0, 60)
        large = search(layout, start, h, 2.0, 50_000)
        assert large.solved or not small.solved
        if small.solved:
            assert large.cost <= small.cost


def test_dijkstra_matches_the_exact_table(layout, starts, h_star):
    """h = 0 with w = 1 is Dijkstra, an independent check on perfect_h."""
    h = ZeroHeuristic()
    for start in starts[:8]:
        result = search(layout, start, h, weight=1.0, budget=10**7)
        assert result.cost == h_star[start]


def test_a_start_already_at_the_goal_costs_nothing(layout):
    from warehouse.env.state import NO_BOX, State

    start = State(layout.free[0], layout.targets, NO_BOX)
    result = search(layout, start, ManhattanHeuristic(layout), 2.0, 100)
    assert result.cost == 0
    assert result.best.actions == []
