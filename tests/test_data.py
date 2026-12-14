"""Traces, labels, pooling and SAI."""
import random

import pytest

from warehouse.agents.agent import Agent, make_workers
from warehouse.data.dataset import add_random_samples, label_error, pool, sai
from warehouse.data.scenario import Scenario
from warehouse.data.trace import RunFile, Trace
from warehouse.env.generator import generate
from warehouse.env.layout import make_layout
from warehouse.heuristics.manhattan import ManhattanHeuristic
from warehouse.search.exhaustive import perfect_h


@pytest.fixture(scope="module")
def setup():
    layout = make_layout(5, 5, 2, 0.1, random.Random(31))
    starts = generate(layout, 15, random.Random(32))
    return layout, starts


def test_labels_never_undercut_the_truth(setup):
    """Property 3.1: a recorded label is witnessed by a real path, so h <= label."""
    layout, starts = setup
    h_star = perfect_h(layout)
    worker = Agent(ManhattanHeuristic(layout), 2.0, 5_000, "w")
    for i, start in enumerate(starts):
        trace = worker.work(layout, start, i)
        for state, label in trace.samples():
            assert label >= h_star[state]


def test_labels_count_down_to_zero(setup):
    layout, starts = setup
    worker = Agent(ManhattanHeuristic(layout), 2.0, 5_000, "w")
    trace = worker.work(layout, starts[0], 0)
    labels = [label for _, label in trace.samples()]
    assert labels == list(range(trace.cost, -1, -1))


def test_ordinary_contract_yields_one_sample(setup):
    layout, starts = setup
    worker = Agent(ManhattanHeuristic(layout), 2.0, 5_000, "w")
    traces = [worker.work(layout, s, i) for i, s in enumerate(starts)]
    assert len(pool(traces, "ordinary")) == len(traces)
    assert len(pool(traces, "recording")) > len(traces)


def test_sai_keeps_the_minimum(setup):
    layout, starts = setup
    from warehouse.env.state import NO_BOX, State

    s = State(layout.free[0], tuple(layout.free[1:3]), NO_BOX)
    assert sai([(s, 9), (s, 4), (s, 7)]) == {s: 4}


def test_sai_never_breaks_the_bound(setup):
    layout, starts = setup
    h_star = perfect_h(layout)
    workers = make_workers(layout, [100, 5_000])
    traces = [w.work(layout, s, i) for w in workers for i, s in enumerate(starts)]
    traces = [t for t in traces if t]
    labelled = sai(pool(traces))
    assert all(label >= h_star[s] for s, label in labelled.items())
    assert label_error(labelled, h_star)["mean_excess"] >= 0


def test_random_samples_get_the_highest_label(setup):
    layout, starts = setup
    worker = Agent(ManhattanHeuristic(layout), 2.0, 5_000, "w")
    traces = [worker.work(layout, s, i) for i, s in enumerate(starts)]
    base = sai(pool(traces))
    padded = add_random_samples(base, layout, 0.2, random.Random(33))
    assert len(padded) > len(base)
    high = max(base.values()) + 1
    for state, label in padded.items():
        if state not in base:
            assert label == high


def test_a_failed_worker_records_nothing(setup):
    layout, starts = setup
    hopeless = Agent(ManhattanHeuristic(layout), 2.0, 1, "w")
    assert any(hopeless.work(layout, s, i) is None for i, s in enumerate(starts))


def test_scenario_and_run_round_trip(setup, tmp_path):
    layout, starts = setup
    scenario = Scenario("t", layout, starts, seed=1)
    reloaded = Scenario.load(scenario.save(tmp_path / "s.json"))
    assert reloaded.instances == scenario.instances
    assert reloaded.layout == scenario.layout

    worker = Agent(ManhattanHeuristic(layout), 2.0, 5_000, "w")
    traces = [worker.work(layout, s, i) for i, s in enumerate(starts)]
    run = RunFile("t", layout.to_json(), "w", 5_000, 2.0, traces, len(starts))
    back = RunFile.load(run.save(tmp_path / "r.json"))
    assert [t.states for t in back.traces] == [t.states for t in traces]
    assert [t.actions for t in back.traces] == [t.actions for t in traces]


def test_encoder_is_one_hot(setup):
    from warehouse.data.encoding import Encoder

    layout, starts = setup
    enc = Encoder(layout)
    v = enc(starts[0])
    assert v.shape == (enc.width,)
    assert v.sum() == pytest.approx(1 + layout.n_boxes + 1)
