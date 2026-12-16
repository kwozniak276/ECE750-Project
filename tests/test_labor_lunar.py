"""The LunarLander production backend, wired into the economic game.

Slow: every turn flies real episodes and every retraining fits a network.
Run with ``-m slow``; the rules themselves are tested on the synthetic task.
"""

from __future__ import annotations

import numpy as np
import pytest

from labor import GameConfig, LaborGame, check_environment
from labor.driver import play_episode
from labor.policies import GreedyPlatform, default_policies

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def lunar_env():
    from labor.envs import LunarWorkEnvironment
    from lander.bc import TrainConfig

    env = LunarWorkEnvironment(train_config=TrainConfig(epochs=10))
    yield env
    env.close()


def small_config(env, **kw) -> GameConfig:
    base = dict(n_workers=env.n_workers, jobs_per_turn=3, contract_duration=10,
                recording_options=(2,), lump_sum_options=(0.0,),
                royalty_options=(0.0,), initial_worker_eval_count=2,
                max_ai_tests=2, termination_prob=0.001,
                wage_options=None, payment_mode='FIXED', min_wage=5.0,
                worker_cost=3.0, ai_cost=1.0, train_cost_per_sample=0.05)
    return GameConfig(**{**base, **kw})


def test_the_lunar_task_satisfies_the_production_contract(lunar_env):
    cfg = small_config(lunar_env)
    report = check_environment(lunar_env, cfg)
    assert 0.0 <= report["worker_valuation"] <= 1.0
    assert 0.0 <= report["untrained_ai_valuation"] <= 1.0


def test_a_job_is_a_seed_and_the_same_seed_is_the_same_job(lunar_env):
    """Two workers given the same job face the same initial conditions."""
    from labor.envs.lunar import LunarJob

    job = LunarJob(seed=1_234_567)
    a, _ = lunar_env.worker_work(5, job, np.random.default_rng(0))   # reference
    b, _ = lunar_env.worker_work(5, job, np.random.default_rng(0))
    assert a == b


def test_valuation_orders_the_workers_the_way_calibration_did(lunar_env):
    """The measured aptitude ladder must survive the map onto [0, 1]."""
    rng = np.random.default_rng(0)
    jobs = [lunar_env.sample_job(rng) for _ in range(25)]
    means = []
    for i in range(lunar_env.n_workers):
        vals = [lunar_env.valuation(x, lunar_env.worker_work(i, x, rng)[0])
                for x in jobs]
        means.append(float(np.mean(vals)))
    # worker_t1 .. worker_t5 is a calibrated ladder; `reference` is separate.
    ladder = means[:5]
    assert ladder == sorted(ladder), f"ladder out of order: {ladder}"
    assert all(0.0 <= m <= 1.0 for m in means)
    assert means[0] < 0.4 < means[4]


def test_a_recording_is_what_the_worker_did_and_a_product_is_not(lunar_env):
    """Only the recording can be trained on, which is why it is worth buying."""
    rng = np.random.default_rng(1)
    job = lunar_env.sample_job(rng)
    product, (states, actions) = lunar_env.worker_work(0, job, rng)
    assert set(product) == {"seed", "reward", "outcome", "steps"}
    assert states.shape[0] == actions.shape[0] == product["steps"]
    assert states.shape[1] == 8
    assert set(np.unique(actions)) <= {0, 1, 2, 3}


def test_training_produces_a_deployable_policy_from_bought_recordings(lunar_env):
    rng = np.random.default_rng(2)
    jobs = [lunar_env.sample_job(rng) for _ in range(6)]
    dataset = []
    for x in jobs:
        y, trace = lunar_env.worker_work(4, x, rng)      # the best worker
        dataset.append((x, y, trace))
    model = lunar_env.train(dataset, rng)
    out = lunar_env.ai_work(model, jobs[0], rng)
    assert 0.0 <= lunar_env.valuation(jobs[0], out) <= 1.0


def test_the_untrained_ai_is_deployable_and_bad(lunar_env):
    rng = np.random.default_rng(3)
    model = lunar_env.initial_model()
    vals = [lunar_env.valuation(x, lunar_env.ai_work(model, x, rng))
            for x in (lunar_env.sample_job(rng) for _ in range(8))]
    assert all(0.0 <= v <= 1.0 for v in vals)
    assert float(np.mean(vals)) < 0.4


def test_a_whole_game_runs_on_lunar_lander_and_the_ai_learns(lunar_env):
    cfg = small_config(lunar_env)
    game = LaborGame(lunar_env, cfg, max_turns=24)
    log = play_episode(game, default_policies(cfg, platform=GreedyPlatform(cfg)),
                       seed=0, keep_steps=True)
    assert log.summary["dataset_size"] > 0
    assert log.summary["last_training_size"] > 0
    assert log.summary["ai_stats"]["count"] > 0
    # Worker means land where calibration says they should.
    means = [w["mean_valuation"] for w in log.summary["worker_stats"]]
    assert means[0] < means[4]
    # And the platform's books balance, exactly as on the synthetic task.
    assert log.platform_return == pytest.approx(log.summary["balance_platform"])


def test_the_filter_rejects_the_worst_flights_and_keeps_the_rest(lunar_env):
    """The quality bar is public, fixed, and applied to everyone alike."""
    from labor.envs import LunarWorkEnvironment
    from labor.envs.lunar import LunarJob
    from lander.bc import TrainConfig

    rng = np.random.default_rng(4)
    strict = LunarWorkEnvironment(workers=lunar_env.workers,
                                  filter_min_valuation=1.01,
                                  train_config=TrainConfig(epochs=1))
    loose = LunarWorkEnvironment(workers=lunar_env.workers,
                                 filter_min_valuation=0.0,
                                 train_config=TrainConfig(epochs=1))
    try:
        job = LunarJob(seed=2_222_222)
        y, trace = lunar_env.worker_work(4, job, rng)
        assert strict.filter(job, y, trace) is False
        assert loose.filter(job, y, trace) is True
    finally:
        strict.close()
        loose.close()
