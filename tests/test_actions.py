"""Transition function: legality, reversibility, and no box stacking."""
import random

import pytest

from warehouse.env.actions import Action, apply, predecessors, successors
from warehouse.env.generator import generate
from warehouse.env.layout import make_layout
from warehouse.env.state import CARRIED, NO_BOX
from warehouse.search.exhaustive import reachable_from


@pytest.fixture(scope="module")
def layout():
    return make_layout(5, 5, 2, 0.12, random.Random(1))


def test_shelves_are_never_entered(layout):
    rng = random.Random(2)
    for start in generate(layout, 20, rng):
        for _, nxt, _ in successors(layout, start):
            assert nxt.agent not in layout.shelves
            for pos in nxt.boxes:
                assert pos == CARRIED or pos not in layout.shelves


def test_at_most_one_box_is_carried(layout):
    rng = random.Random(3)
    for start in generate(layout, 10, rng):
        for state in reachable_from(layout, start):
            held = [b for b, p in enumerate(state.boxes) if p == CARRIED]
            assert len(held) <= 1
            assert (state.carried == NO_BOX) == (not held)
            if held:
                assert state.carried == held[0]


def test_boxes_never_share_a_cell(layout):
    rng = random.Random(4)
    for start in generate(layout, 5, rng):
        for state in reachable_from(layout, start):
            grounded = [p for p in state.boxes if p != CARRIED]
            assert len(grounded) == len(set(grounded))


def test_apply_agrees_with_successors(layout):
    rng = random.Random(5)
    for start in generate(layout, 20, rng):
        for action, nxt, _ in successors(layout, start):
            assert apply(layout, start, action) == nxt


def test_apply_rejects_illegal_actions(layout):
    rng = random.Random(6)
    start = generate(layout, 1, rng)[0]
    legal = {a for a, _, _ in successors(layout, start)}
    for action in Action:
        if action not in legal:
            with pytest.raises(ValueError):
                apply(layout, start, action)


def test_predecessors_invert_successors(layout):
    """Every edge the forward relation produces must appear in the inverse.

    The exact-h* sweep runs backward, so a mismatch here would silently
    corrupt every ground-truth number in the project.
    """
    rng = random.Random(7)
    seen = set()
    for start in generate(layout, 8, rng):
        seen |= set(reachable_from(layout, start))

    for state in seen:
        for _, nxt, _ in successors(layout, state):
            assert state in predecessors(layout, nxt)
        for prev in predecessors(layout, state):
            assert state in {n for _, n, _ in successors(layout, prev)}
