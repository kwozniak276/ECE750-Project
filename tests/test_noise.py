"""The noise dial: it must vary the traces without corrupting the labels."""
import random

import pytest

from warehouse.agents.agent import Agent, make_workers, trace_diversity
from warehouse.env.actions import apply
from warehouse.env.generator import generate
from warehouse.env.layout import make_layout
from warehouse.env.state import is_goal
from warehouse.heuristics.manhattan import ManhattanHeuristic
from warehouse.search.awastar import search
from warehouse.search.exhaustive import perfect_h


@pytest.fixture(scope="module")
def layout():
    return make_layout(5, 5, 2, 0.1, random.Random(41))


@pytest.fixture(scope="module")
def starts(layout):
    return generate(layout, 20, random.Random(42))


@pytest.fixture(scope="module")
def h_star(layout):
    return perfect_h(layout)


def test_zero_noise_is_deterministic(layout, starts):
    """The dial must be inert at 0, or every earlier result is invalidated."""
    h = ManhattanHeuristic(layout)
    for start in starts:
        a = search(layout, start, h, 2.0, 5_000, noise=0.0, rng=random.Random(1))
        b = search(layout, start, h, 2.0, 5_000, noise=0.0, rng=random.Random(999))
        assert a.cost == b.cost
        assert a.expansions == b.expansions
        assert a.best.states == b.best.states
        assert a.off_heuristic == 0


def test_noise_actually_varies_the_traces(layout, starts):
    h = ManhattanHeuristic(layout)
    varied = 0
    for start in starts:
        paths = set()
        for seed in range(6):
            r = search(layout, start, h, 2.0, 5_000, noise=0.3, rng=random.Random(seed))
            if r.solved:
                paths.add(tuple(r.best.states))
        varied += len(paths) > 1
    assert varied > 0, "noise produced identical traces on every instance"


def test_noisy_plans_are_still_valid(layout, starts):
    h = ManhattanHeuristic(layout)
    for seed, start in enumerate(starts):
        r = search(layout, start, h, 2.0, 5_000, noise=0.4, rng=random.Random(seed))
        if not r.solved:
            continue
        state = r.best.states[0]
        for action in r.best.actions:
            state = apply(layout, state, action)
        assert is_goal(layout, state)
        assert r.best.cost == len(r.best.actions)


def test_noisy_labels_are_still_upper_bounds(layout, starts, h_star):
    """Property 3.1 must survive the dial, or the training data is garbage."""
    worker = Agent(ManhattanHeuristic(layout), 2.0, 5_000, "w", noise=0.4, seed=3)
    for i, start in enumerate(starts):
        trace = worker.work(layout, start, i)
        if trace is None:
            continue
        for state, label in trace.samples():
            assert label >= h_star[state]


def test_incumbents_still_improve_under_noise(layout, starts):
    h = ManhattanHeuristic(layout)
    for seed, start in enumerate(starts):
        costs = [p.cost for p in
                 search(layout, start, h, 2.0, 5_000, noise=0.3,
                        rng=random.Random(seed)).incumbents]
        assert costs == sorted(costs, reverse=True)
        assert len(set(costs)) == len(costs)


def test_exhausted_noisy_search_is_still_optimal(layout, starts, h_star):
    """Emptying the open list proves optimality whatever order nodes came out in."""
    h = ManhattanHeuristic(layout)
    for seed, start in enumerate(starts):
        r = search(layout, start, h, 2.0, 10**7, noise=0.5, rng=random.Random(seed))
        assert r.exhausted
        assert r.cost == h_star[start]


def test_off_heuristic_expansions_are_counted(layout, starts):
    h = ManhattanHeuristic(layout)
    total = sum(
        search(layout, start, h, 2.0, 5_000, noise=0.5, rng=random.Random(i)).off_heuristic
        for i, start in enumerate(starts)
    )
    assert total > 0


def test_identical_workers_differ_only_by_seed(layout, starts):
    a = Agent(ManhattanHeuristic(layout), 2.0, 2_000, "a", noise=0.3, seed=1)
    b = Agent(ManhattanHeuristic(layout), 2.0, 2_000, "b", noise=0.3, seed=2)
    assert any(
        a.solve(layout, s, i).best.states != b.solve(layout, s, i).best.states
        for i, s in enumerate(starts)
        if a.solve(layout, s, i).solved and b.solve(layout, s, i).solved
    )


def test_make_workers_accepts_scalar_or_list(layout):
    assert all(w.noise == 0.2 for w in make_workers(layout, [10, 20], 2.0, 0.2))
    assert [w.noise for w in make_workers(layout, [10, 20], 2.0, [0.1, 0.3])] == [0.1, 0.3]
    with pytest.raises(ValueError):
        make_workers(layout, [10, 20], 2.0, [0.1])


def test_diversity_is_one_without_noise(layout, starts):
    d = trace_diversity(layout, starts[:8], 5_000, 2.0, noise=0.0, n_workers=4)
    assert d["mean_distinct_traces"] == 1.0
