"""The Manhattan heuristic must never exceed the true cost-to-goal.

Checked against the exact table over the entire reachable state space, not a
sample. A subtly wrong multi-box formula is otherwise invisible until the
search results stop making sense.
"""
import random

import pytest

from warehouse.env.layout import Layout, make_layout
from warehouse.env.state import is_goal
from warehouse.heuristics.base import ZeroHeuristic
from warehouse.heuristics.manhattan import ManhattanHeuristic
from warehouse.search.exhaustive import perfect_h


@pytest.fixture(scope="module")
def tiny():
    layout = make_layout(4, 4, 2, 0.1, random.Random(11))
    return layout, perfect_h(layout)


def test_admissible_everywhere(tiny):
    layout, h_star = tiny
    h = ManhattanHeuristic(layout)
    for state, truth in h_star.items():
        assert h.value(state) <= truth, f"{state} h={h.value(state)} > h*={truth}"


def test_obstacle_aware_variant_is_admissible_and_stronger(tiny):
    layout, h_star = tiny
    plain = ManhattanHeuristic(layout)
    aware = ManhattanHeuristic(layout, obstacle_aware=True)
    for state, truth in h_star.items():
        assert aware.value(state) <= truth
        assert aware.value(state) >= plain.value(state)


def test_zero_at_the_goal(tiny):
    layout, h_star = tiny
    h = ManhattanHeuristic(layout)
    for state, truth in h_star.items():
        if truth == 0:
            assert is_goal(layout, state)
            assert h.value(state) == 0


def test_nonzero_away_from_the_goal(tiny):
    layout, h_star = tiny
    h = ManhattanHeuristic(layout)
    for state, truth in h_star.items():
        if truth > 0:
            assert h.value(state) > 0, f"{state} is not the goal but h=0"


def test_no_shelves_still_admissible():
    layout = Layout(4, 4, frozenset(), (0, 15))
    h_star = perfect_h(layout)
    h = ManhattanHeuristic(layout)
    for state, truth in h_star.items():
        assert h.value(state) <= truth


def test_zero_heuristic_is_admissible(tiny):
    layout, h_star = tiny
    h = ZeroHeuristic()
    assert all(h.value(s) <= t for s, t in h_star.items())
