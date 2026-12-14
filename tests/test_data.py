"""Scenario files and job records: what is written, and what comes back."""
import json
import random

import pytest

from warehouse.agents.agent import Agent
from warehouse.data.run import Run, Worker, load_runs
from warehouse.data.scenario import Scenario, load_scenarios, save_all
from warehouse.env.generator import generate_scenarios
from warehouse.heuristics.manhattan import ManhattanHeuristic
from warehouse.search.exhaustive import perfect_h


def worker(scenario, budget=5_000, name="w"):
    return Agent(ManhattanHeuristic(scenario.layout), 2.0, budget, name)


@pytest.fixture(scope="module")
def scenarios():
    return generate_scenarios(12, 5, 5, 2, 2, random.Random(31))


@pytest.fixture(scope="module")
def runs(scenarios):
    return [worker(s).work(s, i) for i, s in enumerate(scenarios)]


# ---- scenarios -----------------------------------------------------------
def test_scenario_round_trip(scenarios, tmp_path):
    """A scenario file holds exactly what distinguishes one start from another."""
    paths = save_all(scenarios, tmp_path)
    assert [Scenario.load(p) for p in paths] == scenarios
    assert load_scenarios(tmp_path) == scenarios
    assert load_scenarios(paths[0]) == [scenarios[0]]

    written = json.loads(paths[0].read_text())
    assert set(written) == {"width", "height", "worker", "boxes", "targets", "shelves"}


def test_scenario_rebuilds_the_engine_view(scenarios):
    for scenario in scenarios:
        layout, start = scenario.layout, scenario.start
        assert layout.targets == tuple(scenario.flat(t) for t in scenario.targets)
        assert start.agent == scenario.flat(scenario.worker)
        assert start.agent not in layout.shelves
        assert all(b not in layout.shelves for b in start.boxes)
        assert layout.is_connected()


# ---- job records ---------------------------------------------------------
def test_replay_rebuilds_the_path(scenarios, runs):
    """The states are not stored; replaying the actions has to reproduce them."""
    for scenario, run in zip(scenarios, runs):
        states = run.states()
        assert states[0] == scenario.start
        assert len(states) == len(run.actions) + 1
        if run.solved:
            assert states[-1].boxes == scenario.layout.targets
            assert run.cost == len(run.actions)


def test_a_corrupt_record_raises_rather_than_lying(scenarios):
    """An edited action sequence must fail loudly, not pass off a fake path."""
    run = worker(scenarios[0]).work(scenarios[0], 0)
    assert run.solved
    truncated = {**run.to_json(), "actions": run.to_json()["actions"][:-1]}
    with pytest.raises(ValueError):
        Run.from_json(truncated).states()


def test_a_failed_job_is_still_a_record(scenarios):
    """Out of budget: no path, but the effort is still observed."""
    run = worker(scenarios[0], budget=1, name="hopeless").work(scenarios[0], 0)
    assert not run.solved
    assert run.cost is None and run.actions == []
    assert run.expansions > 0
    assert run.states() == [scenarios[0].start]


def test_a_recorded_path_is_never_shorter_than_the_truth(scenarios, runs):
    """A worker's path is real, so it cannot beat the optimum."""
    for scenario, run in zip(scenarios, runs):
        if run.solved:
            assert run.cost >= perfect_h(scenario.layout)[scenario.start]


def test_run_round_trip(scenarios, runs, tmp_path):
    for run in runs:
        run.save(tmp_path / run.filename)
    back = sorted(load_runs(tmp_path), key=lambda r: r.scenario.name)

    assert len(back) == len(runs)
    for before, after in zip(sorted(runs, key=lambda r: r.scenario.name), back):
        assert after.actions == before.actions
        assert after.states() == before.states()
        assert after.worker == before.worker
        assert after.solved == before.solved and after.cost == before.cost
        assert after.expansions == before.expansions


def test_one_file_per_job(scenarios, tmp_path):
    """One record per scenario, and it names the worker who took it."""
    for i, scenario in enumerate(scenarios):
        run = worker(scenario, 400, "worker_b400").work(scenario, i)
        run.save(tmp_path / run.filename)
    assert len(list(tmp_path.glob("run_scenario_*.json"))) == len(scenarios)

    back = load_runs(tmp_path)
    assert {r.worker for r in back} == {Worker("worker_b400", 400, 0.0, 2.0, 0)}
