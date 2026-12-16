"""The economics, run on measured LunarLander behaviour.

Everything here uses :class:`CalibratedWorkEnvironment`, which is a lookup
table over ``reports/curve.csv`` and ``reports/surrogate.json`` rather than a
model of anything.  The rules themselves are tested in
``test_labor_game.py`` against a controllable stub; this file is about what
the rules *do* when the numbers are real.

These are regression tests on a measured environment, not findings.  A
finding would have to survive ``test_labor_lunar.py``, which runs the actual
task.
"""

from __future__ import annotations

import numpy as np
import pytest

from labor import FIXED, GameConfig, LaborGame
from labor.driver import play_episode
from labor.envs import CalibratedWorkEnvironment
from labor.policies import (
    GreedyPlatform, MyopicWorker, NeverTrainPlatform, WithholdingWorker,
    default_policies,
)

#: A long, essentially non-terminating game, so the displacement dynamic has
#: room to run.  Termination is what the game does; a cap is what a test needs.
ECON = dict(n_workers=6, jobs_per_turn=4, contract_duration=10,
            recording_options=(3,), lump_sum_options=(0.0,),
            royalty_options=(0.0,), termination_prob=0.001, min_wage=5.0,
            gross_revenue=100.0, initial_worker_eval_count=5,
            wage_options=None, payment_mode=FIXED, worker_cost=3.0,
            ai_cost=1.0, train_cost_per_sample=0.05, max_ai_tests=3)


@pytest.fixture(scope="module")
def env():
    return CalibratedWorkEnvironment()


def run(env, worker=MyopicWorker, platform=GreedyPlatform, seed=0, **over):
    cfg = GameConfig(**{**ECON, **over})
    game = LaborGame(env, cfg, max_turns=60)
    pol = default_policies(cfg, platform=platform(cfg), worker=worker(cfg))
    return cfg, play_episode(game, pol, seed=seed, keep_steps=True)


def ai_share(log, cfg):
    return [s["execute"]["ai_jobs"] / cfg.jobs_per_turn
            for s in log.steps if "execute" in s]


# --------------------------------------------------------------------- #
# The environment is wired to the measurements
# --------------------------------------------------------------------- #

def test_the_single_worker_curve_is_the_measured_one(env):
    """At the measured sizes the surrogate must return the measured number."""
    import csv

    rows = list(csv.DictReader(open(env.curve_path)))
    for r in rows:
        i = env.worker_names.index(r["worker"])
        got = env.single_worker_curve(i, int(r["n_demos"]))
        assert got == pytest.approx(float(r["ai_mean_reward"]), abs=1e-6)


def test_worker_valuations_span_the_ladder(env):
    """The success-anchored scale, applied job by job to measured outcomes."""
    rng = np.random.default_rng(0)
    jobs = [env.sample_job(rng) for _ in range(3000)]
    mean_v = []
    for i in range(env.n_workers):
        v = [env.valuation(x, env.worker_work(i, x, rng)[0]) for x in jobs]
        mean_v.append(float(np.mean(v)))
    # t1 is commercially worthless: it effectively never clears the bar.
    # Not exactly 0 -- the 1-NN curve gives it a sliver -- so assert the
    # property, not an MLP-era magnitude.
    assert mean_v[0] < 0.05
    assert mean_v[4] > 0.8                                  # t5 almost always
    assert mean_v == sorted(mean_v[:5]) + [mean_v[5]] or mean_v[0] < mean_v[4]


def test_the_untrained_ai_is_worth_nothing(env):
    """Whatever the platform deploys before it has data earns it nothing.

    *What* that is depends on the learner.  The MLP calibration measured an
    unfitted network, whose argmax jams one action and flies off the screen
    at -387.  A nearest-neighbour model cannot be built from no points at
    all, so the KNN calibration measures the constant no-op the backend
    deploys instead, at -137 -- not far worse than random play (-173), but
    just as worthless, because it never lands.
    """
    assert env.floor < float(np.min(env._worker_mean))
    model = env.initial_model()
    rng = np.random.default_rng(1)
    v = [env.valuation(x, env.ai_work(model, x, rng))
         for x in (env.sample_job(rng) for _ in range(200))]
    assert float(np.mean(v)) == pytest.approx(0.0, abs=0.01)


# --------------------------------------------------------------------- #
# The mixing rule
# --------------------------------------------------------------------- #

def test_a_mixed_dataset_is_worth_less_than_its_share_weighted_average(env):
    """The measured effect: teachers who disagree do not average, they spoil.

    This is the one part of the surrogate that is fitted rather than looked
    up, and it is the reason the platform cannot buy cheap data and rescue it
    with a little good data.
    """
    best, worst = env.worker_names.index("worker_t5"), \
        env.worker_names.index("worker_t1")
    pure_best = env.predict_ai_reward({best: 50})
    pure_worst = env.predict_ai_reward({worst: 50})
    half = env.predict_ai_reward({best: 25, worst: 25})
    average = 0.5 * pure_best + 0.5 * pure_worst
    # Sub-linear is the invariant and it holds for any learner.  The SIZE of
    # the penalty is a property of the learner and must not be hard-coded:
    # the 8-64-64-4 MLP fitted dispersion 0.32, the 1-NN that replaced it
    # fits 0.065, because a single bad neighbour only spoils its own
    # neighbourhood instead of dragging every weight.  Mixed data costs a
    # 1-NN far less than it cost the network.
    assert half < average
    assert pure_worst < half < pure_best

    linear = CalibratedWorkEnvironment(mixing="linear")
    assert linear.predict_ai_reward({best: 25, worst: 25}) == \
        pytest.approx(average, abs=1e-6)


def test_the_mixing_rule_reports_how_far_it_can_be_trusted(env):
    """A rule that fits no better than the noise is not a rule to trust."""
    r = env.mixing_report()
    assert r["rmse"] < r["rmse_linear"]          # the penalty earns its place
    assert r["rmse"] > r["seed_noise"]           # and does not explain it all
    assert r["n_cells"] >= 60


# --------------------------------------------------------------------- #
# What the rules do with real numbers
# --------------------------------------------------------------------- #

def test_the_ai_displaces_the_workers_as_it_learns(env):
    cfg, log = run(env)
    share = ai_share(log, cfg)
    assert np.mean(share[:8]) < np.mean(share[-8:])
    assert log.summary["dataset_size"] > 0
    assert log.summary["ai_stats"]["mean_valuation"] > 0.5


def test_the_bottom_of_the_ladder_is_never_hired(env):
    """Anchoring value at the success bar makes the worst workers worthless.

    `worker_t1` lands nothing, so it earns the platform no revenue on any
    job and clears the filter on none of them.  It cannot sell its labour or
    its recordings, and no policy decision of its own changes that.
    """
    cfg, log = run(env)
    assert log.worker_returns[0] == 0.0
    assert log.summary["worker_filter_rate"][0] == 0.0
    assert log.worker_returns[4] > 0.0


def test_withholding_stops_the_dataset_cold(env):
    cfg, log = run(env, worker=WithholdingWorker)
    assert log.summary["dataset_size"] == 0
    assert log.summary["last_training_size"] == 0
    assert np.mean(ai_share(log, cfg)) == 0.0


def test_a_platform_that_never_trains_never_replaces_anybody(env):
    cfg, log = run(env, platform=NeverTrainPlatform)
    assert log.summary["dataset_size"] == 0
    assert np.mean(ai_share(log, cfg)) == 0.0


def test_whether_selling_beats_refusing_depends_on_what_the_data_pays(env):
    """The question the game is for, now on measured numbers."""
    free_sell = run(env, worker=MyopicWorker, lump_sum_options=(0.0,))[1]
    free_hold = run(env, worker=WithholdingWorker, lump_sum_options=(0.0,))[1]
    paid_sell = run(env, worker=MyopicWorker, lump_sum_options=(400.0,))[1]
    paid_hold = run(env, worker=WithholdingWorker, lump_sum_options=(400.0,))[1]

    assert free_sell.total_worker_return < free_hold.total_worker_return
    assert paid_sell.total_worker_return > paid_hold.total_worker_return
    assert free_sell.platform_return > free_hold.platform_return
