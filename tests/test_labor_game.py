"""The rules of the game, asserted one at a time.

Each test names the sentence of the specification it is defending.
"""

from __future__ import annotations

import numpy as np
import pytest

from labor import (
    COMMISSION, FIXED, GameConfig, InvalidActionError, LaborGame, PLATFORM, Phase,
    PlatformMarketAction, PlatformPrepareAction, WorkerAcceptAction,
    WorkerSubmitAction, check_environment, worker_name,
)
from labor.driver import aggregate, play_episode, play_many, random_policies
from labor.observations import WorkerObservation
from labor.state import RunningStats
from stub_env import StubEnvironment
from labor.policies import (
    AlwaysHirePlatform, ContractChasingWorker, GreedyPlatform, MyopicWorker,
    NeverTrainPlatform, WithholdingWorker, default_policies,
)
from labor.spaces import (
    WORKER_OBSERVATION_SIZE, observation_space,
    platform_observation_labels, platform_observation_size,
)


def make(cfg=None, **env_kw):
    cfg = cfg or GameConfig(n_workers=3, jobs_per_turn=3)
    env = StubEnvironment(n_workers=cfg.n_workers, seed=7, **env_kw)
    return LaborGame(env, cfg, max_turns=40), cfg


# --------------------------------------------------------------------- #
# Interface
# --------------------------------------------------------------------- #

def test_environment_satisfies_the_production_contract():
    cfg = GameConfig(n_workers=3, jobs_per_turn=2)
    env = StubEnvironment(n_workers=3, seed=0)
    report = check_environment(env, cfg)
    assert report["n_workers"] == 3
    assert 0.0 <= report["worker_valuation"] <= 1.0


def test_worker_count_mismatch_is_refused():
    cfg = GameConfig(n_workers=5)
    with pytest.raises(ValueError, match="staffs"):
        LaborGame(StubEnvironment(n_workers=3), cfg)


def test_reset_seeds_worker_statistics_from_preliminary_samples():
    cfg = GameConfig(n_workers=3, jobs_per_turn=3, initial_worker_eval_count=4)
    game, _ = make(cfg)
    game.reset(seed=0)
    for s in game.state.worker_stats:
        assert s.count == 4 and s.known
    # The AI's mean starts unknown, count zero, and is never seeded.
    assert game.state.ai_stats.count == 0
    assert game.state.ai_stats.mean_valuation == 0.0
    # Preliminary work is outside game accounting: it buys and costs nothing.
    assert game.state.dataset_size == 0
    assert game.state.balance_platform == 0.0


def test_only_entitled_agents_are_asked_and_they_must_all_answer():
    game, cfg = make()
    obs, _ = game.reset(seed=1)
    assert set(obs) == {PLATFORM} and game.phase is Phase.PREPARE

    with pytest.raises(InvalidActionError, match="may not act"):
        game.step({PLATFORM: PlatformPrepareAction(), worker_name(0): True})
    with pytest.raises(InvalidActionError, match="missing actions"):
        game.step({})


def test_a_phase_with_nobody_to_ask_is_resolved_without_a_policy_call():
    """No offers means no acceptance phase, and no contract means no submission."""
    game, cfg = make()
    game.reset(seed=2)
    game.step({PLATFORM: PlatformPrepareAction()})
    obs, rewards, _, _, info = game.step({
        PLATFORM: PlatformMarketAction(base_wage=cfg.min_wage, new_contract=None,
                                       offer_job=(False,) * cfg.n_workers)})
    # Straight through acceptance, submission and settlement to the next turn.
    assert game.phase is Phase.PREPARE
    assert info["execute"]["ai_jobs"] == cfg.jobs_per_turn
    assert "settle" in info


# --------------------------------------------------------------------- #
# Allocation and execution
# --------------------------------------------------------------------- #

def test_every_customer_job_is_done_by_exactly_one_producer():
    game, cfg = make()
    obs, _ = game.reset(seed=3)
    policies = default_policies(cfg, platform=AlwaysHirePlatform(cfg))
    for _ in range(60):
        if game.done:
            break
        acts = {n: policies[n](o) for n, o in obs.items()}
        obs, _, _, _, info = game.step(acts)
        if "execute" in info:
            e = info["execute"]
            assert len(e["human_valuations"]) + e["ai_jobs"] == cfg.jobs_per_turn
            assert e["ai_jobs"] >= 0


def test_a_refused_job_goes_to_the_ai_and_earns_the_worker_nothing():
    game, cfg = make()
    game.reset(seed=4)
    game.step({PLATFORM: PlatformPrepareAction()})
    game.step({PLATFORM: PlatformMarketAction(
        base_wage=50.0, new_contract=None,
        offer_job=tuple([True] + [False] * (cfg.n_workers - 1)))})
    assert game.agents_to_act == [worker_name(0)]
    _, rewards, _, _, info = game.step({worker_name(0): WorkerAcceptAction(False)})
    assert rewards[worker_name(0)] == 0.0
    assert info["execute"]["ai_jobs"] == cfg.jobs_per_turn


def test_offers_beyond_the_jobs_available_are_repaired_or_refused():
    cfg = GameConfig(n_workers=4, jobs_per_turn=2, wage_options=None)
    game = LaborGame(StubEnvironment(n_workers=4), cfg, max_turns=5)
    game.reset(seed=5)
    game.step({PLATFORM: PlatformPrepareAction()})
    game.step({PLATFORM: PlatformMarketAction(base_wage=10.0,
                                              offer_job=(True,) * 4)})
    assert sum(game.state.offers) == 2
    assert game.summary()["invalid_actions"]["more_offers_than_jobs"] == 1

    strict = GameConfig(n_workers=4, jobs_per_turn=2, on_invalid_action="raise",
                        wage_options=None)
    g2 = LaborGame(StubEnvironment(n_workers=4), strict, max_turns=5)
    g2.reset(seed=5)
    g2.step({PLATFORM: PlatformPrepareAction()})
    with pytest.raises(InvalidActionError, match="more_offers_than_jobs"):
        g2.step({PLATFORM: PlatformMarketAction(base_wage=10.0,
                                                offer_job=(True,) * 4)})


# --------------------------------------------------------------------- #
# The dataset
# --------------------------------------------------------------------- #

def test_only_submitted_recordings_that_pass_the_filter_are_bought():
    cfg = GameConfig(n_workers=2, jobs_per_turn=2, contract_duration=20)
    env = StubEnvironment(skills=(0.9, 0.9), sloppiness=(0.0, 0.0),
                                   filter_min_valuation=0.0)
    game = LaborGame(env, cfg, max_turns=10)
    game.reset(seed=6)
    game.step({PLATFORM: PlatformPrepareAction()})
    game.step({PLATFORM: PlatformMarketAction(
        base_wage=50.0, new_contract=cfg.contract_options[0],
        offer_job=(True, True))})
    game.step({worker_name(0): WorkerAcceptAction(True),
               worker_name(1): WorkerAcceptAction(True)})
    assert game.phase is Phase.SUBMIT
    _, _, _, _, info = game.step({worker_name(0): WorkerSubmitAction(True),
                                  worker_name(1): WorkerSubmitAction(False)})
    assert info["submit"]["valid"] == [0]
    assert game.state.dataset_size == 1


def test_nothing_is_bought_while_no_contract_is_open():
    """Submissions outside an active contract are not possible at all."""
    game, cfg = make()
    game.reset(seed=7)
    game.step({PLATFORM: PlatformPrepareAction()})
    game.step({PLATFORM: PlatformMarketAction(
        base_wage=50.0, new_contract=None, offer_job=(True,) * cfg.n_workers)})
    accepts = {n: WorkerAcceptAction(True) for n in game.agents_to_act}
    game.step(accepts)
    assert game.state.dataset_size == 0
    assert game.phase is Phase.PREPARE      # the submission phase never opened


def test_a_filtered_out_recording_still_counts_against_the_filter_rate():
    """Filter rate is valid over *all* recordings produced, withheld included."""
    cfg = GameConfig(n_workers=1, jobs_per_turn=1, initial_worker_eval_count=0)
    env = StubEnvironment(skills=(0.5,), sloppiness=(0.0,),
                                   filter_min_valuation=1.01)  # nothing passes
    game = LaborGame(env, cfg, max_turns=5)
    game.reset(seed=8)
    game.step({PLATFORM: PlatformPrepareAction()})
    game.step({PLATFORM: PlatformMarketAction(base_wage=50.0, offer_job=(True,))})
    game.step({worker_name(0): WorkerAcceptAction(True)})
    assert game.state.worker_recording_count[0] == 1
    assert game.state.filter_rate(0) == 0.0


# --------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------- #

def test_training_on_an_empty_dataset_is_forbidden():
    game, cfg = make()
    game.reset(seed=9)
    game.step({PLATFORM: PlatformPrepareAction(retrain=True, num_ai_tests=0)})
    assert game.summary()["invalid_actions"]["retrain_on_empty_dataset"] == 1
    assert game.state.last_training_size == 0
    assert game.state.model is not None               # the untrained AI still flies


def test_the_retrain_mask_closes_while_the_dataset_is_empty():
    game, cfg = make()
    game.reset(seed=10)
    assert game.phase is Phase.PREPARE
    assert list(game.action_mask(PLATFORM)["retrain"]) == [1, 0]


def test_retraining_costs_the_dataset_as_it_stood_and_resets_the_ai_record():
    cfg = GameConfig(n_workers=1, jobs_per_turn=1, train_cost_per_sample=2.0,
                     contract_duration=20, max_ai_tests=2)
    env = StubEnvironment(skills=(0.9,), sloppiness=(0.0,),
                                   filter_min_valuation=0.0)
    game = LaborGame(env, cfg, max_turns=10)
    game.reset(seed=11)
    # One turn of buying.
    game.step({PLATFORM: PlatformPrepareAction()})
    game.step({PLATFORM: PlatformMarketAction(
        base_wage=50.0, new_contract=(10, 0.0, 0.0), offer_job=(True,))})
    game.step({worker_name(0): WorkerAcceptAction(True)})
    game.step({worker_name(0): WorkerSubmitAction(True)})
    assert game.state.dataset_size == 1

    _, _, _, _, info = game.step(
        {PLATFORM: PlatformPrepareAction(retrain=True, num_ai_tests=2)})
    assert info["prepare"]["retrained"] and info["prepare"]["trained_on"] == 1
    assert game.state.last_training_size == 1
    # Stats were reset by the replacement, then the two tests landed on them.
    assert game.state.ai_stats.count == 2
    # The charge appears in the settlement of this same turn.
    obs = game.observe(PLATFORM)
    assert obs.last_training_size == 1


def test_tests_cost_money_earn_nothing_and_still_inform_the_ai_record():
    cfg = GameConfig(n_workers=1, jobs_per_turn=1, max_ai_tests=3, ai_cost=4.0,
                     initial_worker_eval_count=0)
    game = LaborGame(StubEnvironment(skills=(0.5,)), cfg, max_turns=3)
    game.reset(seed=12)
    game.step({PLATFORM: PlatformPrepareAction(retrain=False, num_ai_tests=3)})
    assert game.state.ai_stats.count == 3
    _, rewards, _, _, info = game.step({PLATFORM: PlatformMarketAction(
        base_wage=5.0, offer_job=(False,))})
    assert info["settle"]["test_charge"] == pytest.approx(12.0)


# --------------------------------------------------------------------- #
# Contracts
# --------------------------------------------------------------------- #

def test_only_one_competition_may_be_open_at_a_time():
    game, cfg = make()
    game.reset(seed=13)
    game.step({PLATFORM: PlatformPrepareAction()})
    game.step({PLATFORM: PlatformMarketAction(
        base_wage=5.0, new_contract=cfg.contract_options[0],
        offer_job=(False,) * cfg.n_workers)})
    assert game.state.contract is not None
    assert game.phase is Phase.PREPARE
    game.step({PLATFORM: PlatformPrepareAction()})
    assert list(game.action_mask(PLATFORM)["contract"])[1:] == \
        [0] * len(cfg.contract_options)
    terms = game.state.contract.terms
    game.step({PLATFORM: PlatformMarketAction(
        base_wage=5.0, new_contract=cfg.contract_options[1],
        offer_job=(False,) * cfg.n_workers)})
    assert game.state.contract.terms == terms      # unchanged, and counted
    assert game.summary()["invalid_actions"]["contract_while_one_is_open"] == 1


def test_the_first_worker_to_reach_the_requirement_wins_and_closes_it():
    cfg = GameConfig(n_workers=2, jobs_per_turn=2, contract_duration=20,
                     recording_options=(1,), lump_sum_options=(100.0,),
                     royalty_options=(0.0,))
    env = StubEnvironment(skills=(0.9, 0.9), sloppiness=(0.0, 0.0),
                                   filter_min_valuation=0.0)
    game = LaborGame(env, cfg, max_turns=10)
    game.reset(seed=14)
    game.step({PLATFORM: PlatformPrepareAction()})
    game.step({PLATFORM: PlatformMarketAction(
        base_wage=50.0, new_contract=(1, 100.0, 0.0), offer_job=(True, True))})
    game.step({worker_name(0): WorkerAcceptAction(True),
               worker_name(1): WorkerAcceptAction(True)})
    _, rewards, _, _, info = game.step({worker_name(0): WorkerSubmitAction(True),
                                        worker_name(1): WorkerSubmitAction(True)})
    closed = info["settle"]["contract_closed"]
    assert closed["reason"] == "won"
    assert sorted(closed["contested_by"]) == [0, 1]       # a genuine tie
    winner = closed["winner"]
    assert info["settle"]["lump_sums"][winner] == 100.0
    assert sum(info["settle"]["lump_sums"]) == 100.0      # only one worker wins
    assert game.state.contract is None
    # The platform keeps every valid recording, the loser's included.
    assert game.state.dataset_size == 2


def test_a_competition_nobody_wins_expires_without_paying():
    cfg = GameConfig(n_workers=1, jobs_per_turn=1, contract_duration=2,
                     recording_options=(2,), lump_sum_options=(500.0,),
                     royalty_options=(0.0,), initial_worker_eval_count=0)
    game = LaborGame(StubEnvironment(skills=(0.9,)), cfg, max_turns=10)
    game.reset(seed=15)
    for turn in range(2):
        game.step({PLATFORM: PlatformPrepareAction()})
        game.step({PLATFORM: PlatformMarketAction(
            base_wage=50.0,
            new_contract=(2, 500.0, 0.0) if turn == 0 else None,
            offer_job=(False,))})
    assert game.state.contract is None
    assert game.state.balance_worker[0] == 0.0


def test_a_royalty_that_breaks_the_budget_is_refused():
    cfg = GameConfig(n_workers=1, jobs_per_turn=1, contract_duration=5,
                     recording_options=(1,), lump_sum_options=(0.0,),
                     royalty_options=(0.8,), initial_worker_eval_count=0)
    env = StubEnvironment(skills=(0.9,), sloppiness=(0.0,),
                                   filter_min_valuation=0.0)
    game = LaborGame(env, cfg, max_turns=20)
    game.reset(seed=16)

    def win_one():
        game.step({PLATFORM: PlatformPrepareAction()})
        game.step({PLATFORM: PlatformMarketAction(
            base_wage=50.0, new_contract=(1, 0.0, 0.8), offer_job=(True,))})
        if game.phase is Phase.ACCEPT:
            game.step({worker_name(0): WorkerAcceptAction(True)})
        if game.phase is Phase.SUBMIT:
            game.step({worker_name(0): WorkerSubmitAction(True)})

    win_one()
    assert game.state.royalty_rates[0] == pytest.approx(0.8)
    win_one()               # 0.8 + 0.8 > 1: the second offer must be refused
    assert game.state.royalty_rates[0] == pytest.approx(0.8)
    assert game.summary()["invalid_actions"]["royalty_budget_exceeded"] >= 1
    assert sum(game.state.royalty_rates) <= 1.0 + 1e-9


def test_a_vested_royalty_is_paid_only_from_the_turn_after_it_is_won():
    cfg = GameConfig(n_workers=1, jobs_per_turn=2, contract_duration=5,
                     recording_options=(1,), lump_sum_options=(0.0,),
                     royalty_options=(0.5,), gross_revenue=100.0, ai_cost=0.0,
                     initial_worker_eval_count=0, max_ai_tests=0)
    env = StubEnvironment(skills=(0.9,), sloppiness=(0.0,),
                                   filter_min_valuation=0.0)
    game = LaborGame(env, cfg, max_turns=20)
    game.reset(seed=17)
    game.step({PLATFORM: PlatformPrepareAction()})
    game.step({PLATFORM: PlatformMarketAction(
        base_wage=50.0, new_contract=(1, 0.0, 0.5), offer_job=(True,))})
    game.step({worker_name(0): WorkerAcceptAction(True)})
    _, _, _, _, info = game.step({worker_name(0): WorkerSubmitAction(True)})
    # Won this turn: the rate is vested, but this turn's royalty is still zero.
    assert info["settle"]["royalties"][0] == 0.0
    assert game.state.royalty_rates[0] == pytest.approx(0.5)

    game.step({PLATFORM: PlatformPrepareAction()})
    _, _, _, _, info2 = game.step({PLATFORM: PlatformMarketAction(
        base_wage=5.0, offer_job=(False,))})
    ai_profit = info2["settle"]["ai_profit"]
    assert ai_profit > 0
    assert info2["settle"]["royalties"][0] == pytest.approx(0.5 * ai_profit)


def test_no_worker_shares_an_ai_loss():
    cfg = GameConfig(n_workers=1, jobs_per_turn=2, contract_duration=5,
                     recording_options=(1,), lump_sum_options=(0.0,),
                     royalty_options=(0.5,), gross_revenue=1.0, ai_cost=100.0,
                     initial_worker_eval_count=0, max_ai_tests=0)
    env = StubEnvironment(skills=(0.9,), sloppiness=(0.0,),
                                   filter_min_valuation=0.0)
    game = LaborGame(env, cfg, max_turns=20)
    game.reset(seed=18)
    game.step({PLATFORM: PlatformPrepareAction()})
    game.step({PLATFORM: PlatformMarketAction(
        base_wage=50.0, new_contract=(1, 0.0, 0.5), offer_job=(True,))})
    game.step({worker_name(0): WorkerAcceptAction(True)})
    game.step({worker_name(0): WorkerSubmitAction(True)})
    game.step({PLATFORM: PlatformPrepareAction()})
    _, _, _, _, info = game.step({PLATFORM: PlatformMarketAction(
        base_wage=5.0, offer_job=(False,))})
    assert info["settle"]["ai_profit"] < 0
    assert info["settle"]["royalties"][0] == 0.0


# --------------------------------------------------------------------- #
# Money
# --------------------------------------------------------------------- #

def test_fixed_pay_is_the_base_wage_and_commission_scales_with_valuation():
    for mode in (FIXED, COMMISSION):
        cfg = GameConfig(n_workers=1, jobs_per_turn=1, payment_mode=mode,
                         wage_options=None,
                         worker_cost=0.0, initial_worker_eval_count=0,
                         max_ai_tests=0)
        env = StubEnvironment(skills=(0.6,), sloppiness=(0.0,))
        game = LaborGame(env, cfg, max_turns=5)
        game.reset(seed=19)
        game.step({PLATFORM: PlatformPrepareAction()})
        game.step({PLATFORM: PlatformMarketAction(base_wage=80.0,
                                                  offer_job=(True,))})
        _, rewards, _, _, info = game.step(
            {worker_name(0): WorkerAcceptAction(True)})
        v = info["execute"]["human_valuations"][0]
        paid = info["settle"]["wages"][0]
        if mode == FIXED:
            assert paid == pytest.approx(80.0)
        else:
            assert paid == pytest.approx(80.0 * v)


def test_the_minimum_wage_binds_the_base_wage_not_the_payment():
    cfg = GameConfig(n_workers=1, jobs_per_turn=1, min_wage=20.0,
                     wage_options=None,
                     payment_mode=COMMISSION, initial_worker_eval_count=0)
    env = StubEnvironment(skills=(0.1,), sloppiness=(0.0,))
    game = LaborGame(env, cfg, max_turns=5)
    game.reset(seed=20)
    game.step({PLATFORM: PlatformPrepareAction()})
    game.step({PLATFORM: PlatformMarketAction(base_wage=1.0, offer_job=(True,))})
    assert game.state.base_wage == 20.0                  # raised to the floor
    _, _, _, _, info = game.step({worker_name(0): WorkerAcceptAction(True)})
    # Commission can still pay less than the floor, because the floor is on b_w.
    assert info["settle"]["wages"][0] < 20.0


def test_balances_are_exactly_the_accumulated_rewards():
    game, cfg = make()
    obs, _ = game.reset(seed=21)
    policies = default_policies(cfg, platform=AlwaysHirePlatform(cfg))
    totals = {a: 0.0 for a in game.agents}
    while not game.done:
        acts = {n: policies[n](o) for n, o in obs.items()}
        obs, rewards, _, _, _ = game.step(acts)
        for a, r in rewards.items():
            totals[a] += r
    assert totals[PLATFORM] == pytest.approx(game.state.balance_platform)
    for i in range(cfg.n_workers):
        assert totals[worker_name(i)] == pytest.approx(game.state.balance_worker[i])


def test_the_surplus_identity_holds_every_turn():
    """Wages, lump sums and royalties are transfers; only real costs destroy value."""
    cfg = GameConfig(n_workers=3, jobs_per_turn=3, contract_duration=15,
                     train_cost_per_sample=0.5, worker_cost=2.0, ai_cost=1.0,
                     max_ai_tests=3)
    env = StubEnvironment(n_workers=3, seed=2, filter_min_valuation=0.0)
    game = LaborGame(env, cfg, max_turns=40)
    obs, _ = game.reset(seed=22)
    policies = default_policies(cfg, platform=AlwaysHirePlatform(cfg, n_tests=2))
    last_execute = None
    while not game.done:
        acts = {n: policies[n](o) for n, o in obs.items()}
        obs, rewards, _, _, info = game.step(acts)
        last_execute = info.get("execute", last_execute)
        if "settle" not in info:
            continue
        s, e = info["settle"], last_execute
        produced = cfg.gross_revenue * (sum(e["human_valuations"].values())
                                        + sum(e["ai_valuations"]))
        consumed = (cfg.worker_cost * len(e["human_valuations"])
                    + cfg.ai_cost * e["ai_jobs"]
                    + s["test_charge"] + s["train_charge"])
        total = s["platform_reward"] + sum(s["worker_rewards"])
        assert total == pytest.approx(produced - consumed, abs=1e-6)


# --------------------------------------------------------------------- #
# Information
# --------------------------------------------------------------------- #

def test_a_worker_sees_its_own_business_and_nobody_else_s():
    cfg = GameConfig(n_workers=3, jobs_per_turn=3, contract_duration=20)
    env = StubEnvironment(n_workers=3, seed=3, filter_min_valuation=0.0)
    game = LaborGame(env, cfg, max_turns=10)
    game.reset(seed=23)
    game.step({PLATFORM: PlatformPrepareAction(num_ai_tests=3)})
    game.step({PLATFORM: PlatformMarketAction(
        base_wage=50.0, new_contract=cfg.contract_options[0],
        offer_job=(True, True, True))})
    obs = game.observe(worker_name(1))
    fields = set(vars(obs))
    for forbidden in ("ai_stats", "dataset_size", "model", "worker_stats",
                      "royalty_rates", "balance"):
        assert forbidden not in fields
    assert obs.contract == cfg.contract_options[0]       # terms are public
    assert obs.own_progress == 0
    # It does learn the aggregate AI operating profit, which it is owed a cut of.
    assert hasattr(obs, "previous_ai_profit")


def test_the_platform_sees_progress_but_not_how_the_work_was_done():
    cfg = GameConfig(n_workers=2, jobs_per_turn=2, contract_duration=20,
                     recording_options=(1, 3))
    env = StubEnvironment(n_workers=2, seed=4, filter_min_valuation=0.0)
    game = LaborGame(env, cfg, max_turns=10)
    game.reset(seed=24)
    game.step({PLATFORM: PlatformPrepareAction()})
    game.step({PLATFORM: PlatformMarketAction(
        base_wage=50.0, new_contract=(1, 0.0, 0.0), offer_job=(True, True))})
    game.step({worker_name(0): WorkerAcceptAction(True),
               worker_name(1): WorkerAcceptAction(True)})
    obs = game.observe(PLATFORM)
    assert obs.contract is not None and "progress" in obs.contract
    # Filter rates are not in the specification's platform observation.
    assert obs.worker_filter_rate is None

    cfg2 = GameConfig(n_workers=2, jobs_per_turn=2,
                      platform_sees_filter_rates=True)
    g2 = LaborGame(StubEnvironment(n_workers=2), cfg2, max_turns=3)
    g2.reset(seed=24)
    assert g2.observe(PLATFORM).worker_filter_rate is not None


def test_a_worker_knows_its_own_result_only_once_it_has_worked():
    cfg = GameConfig(n_workers=1, jobs_per_turn=1, contract_duration=20,
                     recording_options=(1, 3))
    env = StubEnvironment(skills=(0.8,), filter_min_valuation=0.0)
    game = LaborGame(env, cfg, max_turns=5)
    game.reset(seed=25)
    game.step({PLATFORM: PlatformPrepareAction()})
    game.step({PLATFORM: PlatformMarketAction(
        base_wage=50.0, new_contract=(1, 0.0, 0.0), offer_job=(True,))})
    assert game.observe(worker_name(0)).outcome_known is False
    game.step({worker_name(0): WorkerAcceptAction(True)})
    obs = game.observe(worker_name(0))
    assert obs.outcome_known and 0.0 <= obs.current_valuation <= 1.0


# --------------------------------------------------------------------- #
# Encodings
# --------------------------------------------------------------------- #

def test_observations_encode_to_the_advertised_space():
    cfg = GameConfig(n_workers=3, jobs_per_turn=2)
    game = LaborGame(StubEnvironment(n_workers=3), cfg, max_turns=5)
    game.reset(seed=26)
    v = game.observe(PLATFORM).to_array()
    assert v.shape == (platform_observation_size(cfg),)
    assert len(platform_observation_labels(cfg)) == len(v)
    assert observation_space(cfg, PLATFORM).contains(v)
    w = game.observe(worker_name(0)).to_array()
    assert w.shape == (WORKER_OBSERVATION_SIZE,)
    assert observation_space(cfg, worker_name(0)).contains(w)


def test_actions_round_trip_through_their_flat_encoding():
    cfg = GameConfig(n_workers=3, jobs_per_turn=3,
                     wage_options=(5.0, 25.0, 100.0))
    a = PlatformPrepareAction(retrain=True, num_ai_tests=2)
    assert PlatformPrepareAction.from_array(a.to_array()) == a
    m = PlatformMarketAction(base_wage=25.0, new_contract=cfg.contract_options[4],
                             offer_job=(True, False, True))
    assert PlatformMarketAction.from_array(m.to_array(cfg), cfg) == m
    assert WorkerAcceptAction.from_array(WorkerAcceptAction(True).to_array()).accept
    assert WorkerSubmitAction.from_array(WorkerSubmitAction(False).to_array()) \
        == WorkerSubmitAction(False)


def test_a_random_policy_can_play_the_whole_game():
    """Sampling the advertised spaces must never break the engine."""
    for wage_options in (None, (5.0, 20.0, 60.0)):
        cfg = GameConfig(n_workers=3, jobs_per_turn=2, contract_duration=6,
                         recording_options=(1, 3, 6), wage_options=wage_options)
        game = LaborGame(StubEnvironment(n_workers=3), cfg,
                         max_turns=50)
        obs, _ = game.reset(seed=27)
        policies = random_policies(game, seed=1)
        while not game.done:
            obs, _, _, _, _ = game.step(
                {n: policies[n](o) for n, o in obs.items()})
        assert game.summary()["turns"] >= 1


# --------------------------------------------------------------------- #
# Episodes
# --------------------------------------------------------------------- #

def test_many_episodes_aggregate_with_a_spread():
    """A single game says very little: the episode length is itself random."""
    cfg = GameConfig(n_workers=3, jobs_per_turn=3)
    game = LaborGame(StubEnvironment(n_workers=3, seed=8), cfg,
                     max_turns=80)
    logs = play_many(game, default_policies(cfg), 12, seed=0)
    r = aggregate(logs)
    assert r["n_episodes"] == 12
    assert len(r["worker_return"]) == 3
    assert r["turns"]["std"] > 0           # lengths genuinely vary
    assert r["platform_return"]["sem"] > 0
    assert aggregate([]) == {}


def test_the_same_seed_gives_the_same_game():
    cfg = GameConfig(n_workers=3, jobs_per_turn=3)
    logs = []
    for _ in range(2):
        game = LaborGame(StubEnvironment(n_workers=3, seed=5), cfg,
                         max_turns=50)
        logs.append(play_episode(game, default_policies(cfg), seed=99))
    assert logs[0].to_dict() == logs[1].to_dict()


def test_episodes_end_by_themselves_and_the_cap_only_truncates():
    cfg = GameConfig(n_workers=2, jobs_per_turn=2, termination_prob=0.5)
    game = LaborGame(StubEnvironment(n_workers=2), cfg, max_turns=500)
    lengths = [play_episode(game, default_policies(cfg), seed=s).turns
               for s in range(30)]
    assert 1 <= min(lengths) and max(lengths) < 500
    assert np.mean(lengths) == pytest.approx(1 / 0.5, abs=1.0)

    capped = LaborGame(StubEnvironment(n_workers=2),
                       GameConfig(n_workers=2, jobs_per_turn=2,
                                  termination_prob=0.001), max_turns=10)
    log = play_episode(capped, default_policies(GameConfig(n_workers=2,
                                                           jobs_per_turn=2)),
                       seed=0)
    assert log.summary["truncated"] and not log.summary["terminated"]


def test_a_contract_chasing_worker_submits_only_while_it_can_still_win():
    """Judged on own progress and turns left: competitors' progress is private."""
    cfg = GameConfig(n_workers=2, jobs_per_turn=2, contract_duration=10)
    worker = ContractChasingWorker(cfg)

    def obs(progress, remaining, lump=100.0, passes=True):
        return WorkerObservation(
            t=0, phase=Phase.SUBMIT, index=0,
            own_stats=RunningStats(5, 0.5), own_filter_rate=1.0,
            own_recording_count=5, own_royalty_rate=0.0, previous_ai_profit=0.0,
            base_wage=10.0, job_offered=True, contract=(5, lump, 0.0),
            remaining_turns=remaining, own_progress=progress,
            current_valuation=0.6, filter_pass=passes, outcome_known=True,
        )

    assert worker.submit(obs(progress=2, remaining=5)).submit        # reachable
    assert not worker.submit(obs(progress=0, remaining=2)).submit    # cannot win
    assert not worker.submit(obs(progress=2, remaining=5,
                                 lump=0.0)).submit                   # pays nothing
    assert not worker.submit(obs(progress=2, remaining=5,
                                 passes=False)).submit               # would not count
