"""The claims the experiment rests on, as tests."""

import numpy as np
import pytest

from lander import seeds as S
from lander.bc import TrainConfig, demos_to_dataset, train_from_demos
from lander.policy import BCPolicy, RandomPolicy
from lander.rollout import evaluate, make_env, rollout, run_seeds
from lander.workers import BASE_PARAMS, Worker, heuristic_action, sample_worker_pool


def test_base_params_reproduce_the_gymnasium_controller():
    """Our parameterized controller must be the reference one at defaults."""
    from gymnasium.envs.box2d.lunar_lander import heuristic as reference

    env = make_env()
    try:
        rng = np.random.default_rng(0)
        for seed in range(5):
            s, _ = env.reset(seed=seed)
            for _ in range(200):
                assert heuristic_action(s, BASE_PARAMS) == reference(env, s)
                s, _, term, trunc, _ = env.step(reference(env, s))
                if term or trunc:
                    break
    finally:
        env.close()


def test_a_task_seed_is_the_same_task_for_everyone():
    env = make_env()
    try:
        a, _ = env.reset(seed=1234)
        b, _ = env.reset(seed=1234)
        assert np.allclose(a, b)
    finally:
        env.close()


def test_reference_worker_lands():
    st = evaluate(Worker("reference", BASE_PARAMS), S.take(S.CALIBRATION, 20))
    assert st["mean_reward"] > 150
    assert st["landing_rate"] > 0.8


def test_sampled_workers_differ_in_measured_skill():
    pool = sample_worker_pool(8, seed=3)
    scores = [evaluate(w, S.take(S.CALIBRATION, 10))["mean_reward"] for w in pool]
    assert max(scores) - min(scores) > 100, "workers must be heterogeneous"


def test_random_policy_is_the_floor():
    st = evaluate(RandomPolicy(), S.take(S.CALIBRATION, 20))
    assert st["mean_reward"] < 0
    assert st["success_rate"] == 0.0


def test_trace_is_state_action_pairs_and_product_hides_them():
    ep = rollout(Worker("reference", BASE_PARAMS), S.DEMO.start, keep_trace=True)
    assert ep.states.shape == (ep.steps, 8)
    assert ep.actions.shape == (ep.steps,)
    assert set(ep.product) == {"seed", "reward", "outcome", "steps"}


def test_seed_blocks_are_disjoint_and_datasets_nested():
    blocks = [set(S.take(b, 50)) for b in (S.CALIBRATION, S.DEMO, S.EVAL)]
    for i in range(len(blocks)):
        for j in range(i + 1, len(blocks)):
            assert not blocks[i] & blocks[j]
    assert S.take(S.DEMO, 5) == S.take(S.DEMO, 10)[:5]


def test_bc_learns_something_from_a_good_worker():
    demos = run_seeds(Worker("reference", BASE_PARAMS), S.take(S.DEMO, 25),
                      keep_trace=True)
    X, y = demos_to_dataset(demos)
    assert len(X) == sum(d.steps for d in demos)
    policy, stats = train_from_demos(demos, TrainConfig(epochs=20))
    assert stats["final_val_acc"] > 0.7
    st = evaluate(policy, S.take(S.EVAL, 25))
    assert st["mean_reward"] > 0, "BC on a good worker must beat random"


def test_deployed_policy_is_deterministic(tmp_path):
    demos = run_seeds(Worker("reference", BASE_PARAMS), S.take(S.DEMO, 5),
                      keep_trace=True)
    policy, _ = train_from_demos(demos, TrainConfig(epochs=3))
    s = demos[0].states[0]
    assert policy.act(s) == policy.act(s)
    path = tmp_path / "m.pt"
    policy.save(path)
    assert BCPolicy.load(path).act(s) == policy.act(s)


def test_demo_roundtrip(tmp_path):
    from lander.io import load_demos, save_demos

    demos = run_seeds(Worker("reference", BASE_PARAMS), S.take(S.DEMO, 3),
                      keep_trace=True)
    save_demos(demos, tmp_path / "d.npz", meta={"hello": 1})
    back, meta = load_demos(tmp_path / "d.npz")
    assert meta["hello"] == 1
    assert len(back) == len(demos)
    for a, b in zip(demos, back):
        assert a.seed == b.seed and a.outcome == b.outcome
        assert np.allclose(a.states, b.states) and np.array_equal(a.actions, b.actions)
