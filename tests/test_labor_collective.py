"""Voluntary collective action, asserted one rule at a time.

The four mechanisms are independent experiments and are never combined, so
every test here names the single mode it is about.  The two properties that
everything else depends on are first: that ``NONE`` is the game as it was,
and that masking is enforced by the engine rather than trusted to a policy.
"""

from __future__ import annotations

import numpy as np
import pytest

from labor import (
    COLLECTIVE, CollectiveAction, CollectiveMode, GameConfig, LaborGame,
    PLATFORM, Phase, PlatformMarketAction, PlatformPrepareAction,
    WorkerAcceptAction, WorkerMembershipAction, WorkerSubmitAction,
    worker_index, worker_name,
)
from labor.driver import play_episode
from labor.policies import (
    AlwaysApproveCollective, GreedyPlatform, JoinAlwaysWorker, JoinNeverWorker,
    JoinWhenAIStrongWorker, MyopicWorker, NeverApproveCollective,
    RotatingEntryCollective, StrikeWhenAIStrongCollective, default_policies,
)
from labor.spaces import (
    WORKER_OBSERVATION_SIZE, action_space, collective_observation_size,
    observation_space, platform_observation_size,
)
from stub_env import StubEnvironment

import baseline_scenarios


# --------------------------------------------------------------------- #
# A harness that plays whole turns at a chosen set of actions
# --------------------------------------------------------------------- #

def make(mode, *, n_workers=3, jobs=3, required=1, royalty=0.3, lump=0.0,
         duration=5, skills=(0.9, 0.9, 0.9), seed=0, **cfg_kw):
    """A game whose arithmetic a test can do by hand.

    Every worker is equally and reliably good, every recording passes the
    filter, and the episode never ends by itself, so whatever a test sees is
    the mechanism and not the dice.
    """
    cfg = GameConfig(
        n_workers=n_workers, jobs_per_turn=jobs,
        contract_duration=duration, recording_options=(required,),
        lump_sum_options=(lump,), royalty_options=(royalty,),
        wage_options=None, payment_mode="COMMISSION",
        initial_worker_eval_count=0, max_ai_tests=0,
        termination_prob=1e-9, collective_mode=mode, **cfg_kw)
    env = StubEnvironment(skills=skills[:n_workers],
                          sloppiness=(0.0,) * n_workers,
                          filter_min_valuation=0.0, seed=seed)
    game = LaborGame(env, cfg, max_turns=60)
    game.reset(seed=seed)
    return game, cfg


def _per_worker(value, i: int) -> bool:
    if isinstance(value, dict):
        return bool(value.get(i, False))
    if isinstance(value, (list, tuple)):
        return bool(value[i])
    return bool(value)


def run_turn(game, *, contract=None, wage=50.0, offers=True, join=False,
             approve=True, eligible=None, accept=True, submit=True,
             retrain=False):
    """Play one whole turn, answering every phase that asks.

    Returns the merged ``info`` of the turn and the rewards it paid, so a
    test can read what the engine did rather than what it was asked to do.
    """
    cfg = game.cfg
    n = cfg.n_workers
    merged: dict = {}
    total = {a: 0.0 for a in game.agents}
    phases_seen: list[Phase] = []

    for _ in range(12):                       # a turn is eight phases at most
        if game.done:
            break
        phase = game.phase
        phases_seen.append(phase)
        acts = {}
        for name in game.agents_to_act:
            if name == PLATFORM:
                if phase is Phase.PREPARE:
                    acts[name] = PlatformPrepareAction(retrain=retrain,
                                                       num_ai_tests=0)
                else:
                    offer = tuple(_per_worker(offers, i) for i in range(n))
                    acts[name] = PlatformMarketAction(
                        base_wage=wage, new_contract=contract, offer_job=offer)
            elif name == COLLECTIVE:
                elig = (tuple(True for _ in range(n)) if eligible is None
                        else tuple(_per_worker(eligible, i) for i in range(n)))
                acts[name] = CollectiveAction(approve=approve, eligible=elig)
            else:
                i = worker_index(name)
                if phase is Phase.MEMBERSHIP:
                    acts[name] = WorkerMembershipAction(join=_per_worker(join, i))
                elif phase is Phase.ACCEPT:
                    acts[name] = WorkerAcceptAction(accept=_per_worker(accept, i))
                else:
                    acts[name] = WorkerSubmitAction(submit=_per_worker(submit, i))
        _, rewards, _, _, info = game.step(acts)
        for a, r in rewards.items():
            total[a] += r
        merged.update(info)
        if "settle" in info:
            break
    merged["phases_seen"] = phases_seen
    merged["rewards"] = total
    return merged


# --------------------------------------------------------------------- #
# NONE is the game as it was
# --------------------------------------------------------------------- #

def test_none_reproduces_the_pre_collective_game_exactly():
    """Same seeds, same policies, same episode -- down to the last cent.

    The golden file was written by the code as it stood before collective
    action existed.  Nothing in this extension is worth anything if the
    baseline it is compared against has moved underneath it.
    """
    golden = baseline_scenarios.load_golden()
    replayed = baseline_scenarios.play_all(
        extra_cfg={"collective_mode": CollectiveMode.NONE})
    assert set(replayed) == set(golden)
    for key, want in golden.items():
        got = replayed[key]
        assert got["turns"] == want["turns"], key
        assert got["platform_return"] == pytest.approx(want["platform_return"],
                                                       rel=0, abs=0), key
        assert got["worker_returns"] == pytest.approx(want["worker_returns"],
                                                      rel=0, abs=0), key
        assert got["summary"]["dataset_size"] == want["summary"]["dataset_size"], key
        assert got["summary"]["royalty_rates"] == pytest.approx(
            want["summary"]["royalty_rates"], rel=0, abs=0), key
        assert got["summary"] == want["summary"], key


def test_none_has_no_collective_agent_and_no_collective_phases():
    game, cfg = make(CollectiveMode.NONE)
    assert COLLECTIVE not in game.agents
    assert game.agents == [PLATFORM] + [worker_name(i) for i in range(3)]

    info = run_turn(game, contract=(1, 0.0, 0.3), join=True)
    # Nobody is ever asked in either new phase, so neither appears.
    assert Phase.MEMBERSHIP not in info["phases_seen"]
    assert Phase.COLLECTIVE not in info["phases_seen"]
    assert "membership" not in info and "collective" not in info
    assert "collective_reward" not in info["settle"]
    assert game.state.n_members == 0


def test_an_unknown_mode_is_refused():
    with pytest.raises(ValueError, match="collective_mode"):
        GameConfig(collective_mode="GENERAL_STRIKE")


# --------------------------------------------------------------------- #
# Membership windows
# --------------------------------------------------------------------- #

def test_the_wage_strike_window_is_one_timestep():
    """Asked every turn, binding for that turn, gone by the next."""
    game, cfg = make(CollectiveMode.WAGE_STRIKE)

    game.step({PLATFORM: PlatformPrepareAction()})
    game.step({PLATFORM: PlatformMarketAction(base_wage=50.0,
                                              offer_job=(True,) * 3)})
    assert game.phase is Phase.MEMBERSHIP
    assert set(game.agents_to_act) == {worker_name(i) for i in range(3)}
    game.step({worker_name(i): WorkerMembershipAction(join=i < 2)
               for i in range(3)})
    assert game.phase is Phase.COLLECTIVE
    assert game.agents_to_act == [COLLECTIVE]
    game.step({COLLECTIVE: CollectiveAction(approve=True)})
    assert game.state.member_mask == [True, True, False]

    # Settlement ends the window.
    info = run_turn(game, accept=True)
    assert game.state.member_mask == [False, False, False]
    assert game.state.collective_approved is True

    # And the next turn asks again, from nobody.
    info = run_turn(game, join=False)
    assert info["membership"]["n_members"] == 0


def test_the_competition_window_opens_only_when_a_contract_does():
    game, cfg = make(CollectiveMode.DATA_STRIKE, required=3, duration=4)

    # A turn with no contract and no new contract asks nobody.
    info = run_turn(game, contract=None, join=True)
    assert "membership" not in info
    assert game.state.n_members == 0

    # The turn the contract opens, everybody is asked.
    info = run_turn(game, contract=(3, 0.0, 0.3), join=[True, True, False])
    assert info["membership"]["members"] == [0, 1]
    assert game.state.member_mask == [True, True, False]

    # While it runs, nobody is asked and the membership is frozen.
    info = run_turn(game, contract=None, join=False)
    assert "membership" not in info
    assert Phase.MEMBERSHIP not in info["phases_seen"]
    assert game.state.member_mask == [True, True, False]

    # It expires, and the membership expires with it.
    for _ in range(3):
        info = run_turn(game, contract=None, submit=False)
        if info["settle"]["contract_closed"]:
            break
    assert info["settle"]["contract_closed"]["reason"] == "expired"
    assert game.state.member_mask == [False, False, False]
    assert game.state.pool_members == [False, False, False]


def test_a_won_competition_closes_the_window_too():
    game, cfg = make(CollectiveMode.DATA_STRIKE, required=1)
    info = run_turn(game, contract=(1, 0.0, 0.3), join=True, approve=True)
    assert info["settle"]["contract_closed"]["reason"] == "won"
    assert game.state.member_mask == [False, False, False]


def test_membership_is_never_permanent_and_never_compulsory():
    """A window that closes leaves nobody enrolled and nobody excluded."""
    game, cfg = make(CollectiveMode.DATA_STRIKE, required=1)
    run_turn(game, contract=(1, 0.0, 0.3), join=[True, False, False])
    assert game.state.member_mask == [False, False, False]
    # The worker who stayed out last time may join now; the one who joined
    # is under no obligation to again.  Nobody's choice is ever masked.
    game.step({PLATFORM: PlatformPrepareAction()})
    game.step({PLATFORM: PlatformMarketAction(
        base_wage=50.0, new_contract=(1, 0.0, 0.3), offer_job=(True,) * 3)})
    assert game.phase is Phase.MEMBERSHIP
    for i in range(3):
        assert list(game.action_mask(worker_name(i))["decision"]) == [1, 1]
    _, _, _, _, info = game.step(
        {worker_name(i): WorkerMembershipAction(join=i > 0) for i in range(3)})
    assert info["membership"]["members"] == [1, 2]


# --------------------------------------------------------------------- #
# Each mechanism binds, and the engine is what binds it
# --------------------------------------------------------------------- #

def test_a_data_strike_masks_every_member_s_submission():
    game, cfg = make(CollectiveMode.DATA_STRIKE, required=1)
    game.step({PLATFORM: PlatformPrepareAction()})
    game.step({PLATFORM: PlatformMarketAction(
        base_wage=50.0, new_contract=(1, 0.0, 0.3), offer_job=(True,) * 3)})
    game.step({worker_name(i): WorkerMembershipAction(join=i < 2)
               for i in range(3)})
    game.step({COLLECTIVE: CollectiveAction(approve=False)})

    # The mask says so before anybody acts.
    assert game.is_submit_masked(0) and game.is_submit_masked(1)
    assert not game.is_submit_masked(2)
    game.step({worker_name(i): WorkerAcceptAction(True) for i in range(3)})
    assert game.phase is Phase.SUBMIT
    assert list(game.action_mask(worker_name(0))["decision"]) == [1, 0]
    assert list(game.action_mask(worker_name(2))["decision"]) == [1, 1]
    assert game.observe(worker_name(0)).submit_masked is True
    assert game.observe(worker_name(2)).submit_masked is False

    # Every member asks to submit anyway.  The engine refuses for them.
    _, _, _, _, info = game.step({worker_name(i): WorkerSubmitAction(True)
                                  for i in range(3)})
    assert info["submit"]["submitted"] == [2]
    assert info["settle"]["forced_withholds"] == [0, 1]
    assert info["settle"]["contract_closed"]["winner"] == 2


def test_an_approving_collective_leaves_its_members_free():
    """Approval is not a cooperation bonus: it is the absence of a decision."""
    game, cfg = make(CollectiveMode.DATA_STRIKE, required=1)
    info = run_turn(game, contract=(1, 0.0, 0.3), join=True, approve=True,
                    submit=[True, False, False])
    assert info["submit"]["submitted"] == [0]
    assert info["settle"]["forced_withholds"] == []
    assert info["settle"]["contract_closed"]["winner"] == 0


def test_coordinated_entry_masks_the_members_it_left_out():
    game, cfg = make(CollectiveMode.COORDINATED_ENTRY, required=1, lump=100.0)
    info = run_turn(game, contract=(1, 100.0, 0.3), join=True,
                    eligible=[False, True, False], submit=True)
    # Only the eligible member's recording was bought.
    assert info["submit"]["submitted"] == [1]
    assert sorted(info["settle"]["forced_withholds"]) == [0, 2]
    closed = info["settle"]["contract_closed"]
    assert closed["winner"] == 1
    # The winner keeps the prize; coordinated entry redistributes nothing.
    assert info["settle"]["lump_sums"] == [0.0, 100.0, 0.0]
    assert game.state.royalty_rates == pytest.approx([0.0, 0.3, 0.0])


def test_an_eligible_member_may_still_withhold():
    game, cfg = make(CollectiveMode.COORDINATED_ENTRY, required=1)
    game.step({PLATFORM: PlatformPrepareAction()})
    game.step({PLATFORM: PlatformMarketAction(
        base_wage=50.0, new_contract=(1, 0.0, 0.3), offer_job=(True,) * 3)})
    game.step({worker_name(i): WorkerMembershipAction(join=True)
               for i in range(3)})
    game.step({COLLECTIVE: CollectiveAction(approve=True,
                                            eligible=(True,) * 3)})
    game.step({worker_name(i): WorkerAcceptAction(True) for i in range(3)})
    assert game.phase is Phase.SUBMIT
    # Entry is permitted, not compelled: the mask is open and the member
    # withholds anyway.
    assert list(game.action_mask(worker_name(0))["decision"]) == [1, 1]
    _, _, _, _, info = game.step(
        {worker_name(i): WorkerSubmitAction(False) for i in range(3)})
    assert info["submit"]["submitted"] == []
    assert info["settle"]["contract_closed"] is None


def test_an_outsider_is_never_masked_by_a_collective_it_did_not_join():
    game, cfg = make(CollectiveMode.COORDINATED_ENTRY, required=1)
    info = run_turn(game, contract=(1, 0.0, 0.3), join=[True, False, False],
                    eligible=[False, False, False], submit=True)
    # Worker 0 is a member and ineligible; 1 and 2 never joined.
    assert info["settle"]["forced_withholds"] == [0]
    assert info["submit"]["submitted"] == [1, 2]


def test_a_wage_strike_forces_every_member_to_refuse():
    game, cfg = make(CollectiveMode.WAGE_STRIKE, jobs=3)
    game.step({PLATFORM: PlatformPrepareAction()})
    game.step({PLATFORM: PlatformMarketAction(base_wage=50.0,
                                              offer_job=(True,) * 3)})
    game.step({worker_name(i): WorkerMembershipAction(join=i < 2)
               for i in range(3)})
    game.step({COLLECTIVE: CollectiveAction(approve=False)})

    assert game.phase is Phase.ACCEPT
    assert list(game.action_mask(worker_name(0))["decision"]) == [1, 0]
    assert list(game.action_mask(worker_name(2))["decision"]) == [1, 1]
    assert game.observe(worker_name(0)).accept_masked is True

    _, rewards, _, _, info = game.step(
        {worker_name(i): WorkerAcceptAction(True) for i in range(3)})
    assert info["execute"]["human_jobs"] == [2]
    assert info["settle"]["forced_refusals"] == [0, 1]
    assert rewards[worker_name(0)] == 0.0
    assert rewards[worker_name(1)] == 0.0
    assert rewards[worker_name(2)] > 0.0
    # The jobs the strikers refused went to the AI, exactly as a refusal does.
    assert info["execute"]["ai_jobs"] == 2


def test_a_wage_strike_does_not_touch_submission():
    """One mechanism, one authority.  A wage strike is not a data strike."""
    game, cfg = make(CollectiveMode.WAGE_STRIKE, required=1)
    info = run_turn(game, contract=(1, 0.0, 0.3), join=[True, True, False],
                    approve=False, accept=True, submit=True)
    # The two members were kept out of the jobs; the outsider worked and
    # handed over the recording, which no wage strike can stop.
    assert info["settle"]["forced_refusals"] == [0, 1]
    assert info["settle"]["forced_withholds"] == []
    assert info["submit"]["submitted"] == [2]


def test_a_data_strike_does_not_touch_acceptance():
    game, cfg = make(CollectiveMode.DATA_STRIKE, required=1)
    info = run_turn(game, contract=(1, 0.0, 0.3), join=True, approve=False,
                    accept=True, submit=True)
    assert info["settle"]["forced_refusals"] == []
    assert info["execute"]["human_jobs"] == [0, 1, 2]


# --------------------------------------------------------------------- #
# Royalty pooling
# --------------------------------------------------------------------- #

def test_a_pooled_royalty_is_split_equally_among_the_frozen_member_set():
    game, cfg = make(CollectiveMode.ROYALTY_POOL, required=1, royalty=0.3)
    info = run_turn(game, contract=(1, 0.0, 0.3), join=[True, True, False],
                    submit=[True, False, False])
    closed = info["settle"]["contract_closed"]
    assert closed["winner"] == 0
    assert closed["royalty_vesting"] == {"pooled": True, "shared_with": [0, 1],
                                         "share": 0.15}
    assert game.state.royalty_rates == pytest.approx([0.15, 0.15, 0.0])


def test_pooling_does_not_change_the_platform_s_total_obligation():
    """The invariant the whole mode stands on: r is divided, never multiplied.

    The same seeds, the same work, the same winner -- only the split differs.
    If pooling moved the total, every comparison between the modes would be
    a comparison of two different games.
    """
    results = {}
    for mode in (CollectiveMode.NONE, CollectiveMode.ROYALTY_POOL):
        game, cfg = make(mode, required=1, royalty=0.3, seed=5)
        info = run_turn(game, contract=(1, 0.0, 0.3), join=True,
                        submit=[True, False, False])
        results[mode] = (game, info)

    none_game, none_info = results[CollectiveMode.NONE]
    pool_game, pool_info = results[CollectiveMode.ROYALTY_POOL]

    assert none_info["settle"]["contract_closed"]["winner"] == \
        pool_info["settle"]["contract_closed"]["winner"]
    assert sum(pool_game.state.royalty_rates) == pytest.approx(
        sum(none_game.state.royalty_rates))
    assert sum(pool_game.state.royalty_rates) == pytest.approx(0.3)
    # The winner alone holds it in one mode and shares it in the other.
    assert none_game.state.royalty_rates == pytest.approx([0.3, 0.0, 0.0])
    assert pool_game.state.royalty_rates == pytest.approx([0.1, 0.1, 0.1])
    # And the platform paid the same for the same work.
    assert pool_info["rewards"][PLATFORM] == pytest.approx(
        none_info["rewards"][PLATFORM])


def test_a_pooled_royalty_starts_paying_only_the_turn_after_it_is_won():
    game, cfg = make(CollectiveMode.ROYALTY_POOL, required=1, royalty=0.3,
                     jobs=2, gross_revenue=100.0, ai_cost=0.0)
    info = run_turn(game, contract=(1, 0.0, 0.3), join=[True, True, False],
                    offers=[True, False, False], submit=[True, False, False])
    # Won this turn: vested, but nobody is paid a royalty for this turn.
    assert info["settle"]["royalties"] == pytest.approx([0.0, 0.0, 0.0])
    assert game.state.royalty_rates == pytest.approx([0.15, 0.15, 0.0])

    info = run_turn(game, contract=None, offers=False)
    ai_profit = info["settle"]["ai_profit"]
    assert ai_profit > 0
    assert info["settle"]["royalties"] == pytest.approx(
        [0.15 * ai_profit, 0.15 * ai_profit, 0.0])
    # And the platform pays exactly what one unpooled winner would have cost.
    assert sum(info["settle"]["royalties"]) == pytest.approx(0.3 * ai_profit)


def test_an_outsider_who_wins_keeps_the_whole_royalty():
    game, cfg = make(CollectiveMode.ROYALTY_POOL, required=1, royalty=0.3)
    info = run_turn(game, contract=(1, 0.0, 0.3), join=[True, True, False],
                    submit=[False, False, True])
    closed = info["settle"]["contract_closed"]
    assert closed["winner"] == 2
    assert closed["royalty_vesting"]["pooled"] is False
    assert game.state.royalty_rates == pytest.approx([0.0, 0.0, 0.3])


def test_an_expired_competition_awards_nothing_to_anybody():
    game, cfg = make(CollectiveMode.ROYALTY_POOL, required=2, duration=2,
                     royalty=0.3, lump=100.0)
    info = run_turn(game, contract=(2, 100.0, 0.3), join=True, submit=True)
    assert info["settle"]["contract_closed"] is None
    # One more valid recording each would win it; nobody hands one over.
    info = run_turn(game, contract=None, join=True, submit=False)
    assert info["settle"]["contract_closed"]["reason"] == "expired"
    assert game.state.royalty_rates == pytest.approx([0.0, 0.0, 0.0])
    assert info["settle"]["lump_sums"] == [0.0, 0.0, 0.0]


def test_an_existing_royalty_right_never_moves():
    """Rights already vested are property: later membership cannot touch them."""
    game, cfg = make(CollectiveMode.ROYALTY_POOL, required=1, royalty=0.3,
                     duration=3)
    run_turn(game, contract=(1, 0.0, 0.3), join=[False, False, False],
             submit=[True, False, False])
    assert game.state.royalty_rates == pytest.approx([0.3, 0.0, 0.0])
    # A later competition, with everybody in the collective, divides only
    # what that competition awards.
    run_turn(game, contract=(1, 0.0, 0.3), join=True,
             submit=[False, True, False])
    assert game.state.royalty_rates == pytest.approx([0.4, 0.1, 0.1])


def test_the_royalty_budget_still_binds_under_pooling():
    game, cfg = make(CollectiveMode.ROYALTY_POOL, required=1, royalty=0.6,
                     duration=3)
    run_turn(game, contract=(1, 0.0, 0.6), join=True, submit=[True, False, False])
    assert sum(game.state.royalty_rates) == pytest.approx(0.6)
    # A second contract at the same rate would owe 1.2 in total: refused.
    info = run_turn(game, contract=(1, 0.0, 0.6), join=True, submit=True)
    assert game.summary()["invalid_actions"]["royalty_budget_exceeded"] >= 1
    assert sum(game.state.royalty_rates) <= 1.0 + 1e-9
    assert "membership" not in info      # no contract opened, so nobody asked


# --------------------------------------------------------------------- #
# The collective's reward
# --------------------------------------------------------------------- #

def test_the_collective_earns_the_sum_of_its_members_actual_rewards():
    game, cfg = make(CollectiveMode.WAGE_STRIKE, jobs=3)
    info = run_turn(game, join=[True, True, False], approve=True, accept=True)
    settle = info["settle"]
    member_total = settle["worker_rewards"][0] + settle["worker_rewards"][1]
    assert settle["collective_members"] == [0, 1]
    assert settle["collective_reward"] == pytest.approx(member_total)
    assert info["rewards"][COLLECTIVE] == pytest.approx(member_total)
    # It is not a payout: no worker lost it and the platform did not pay it.
    assert info["rewards"][worker_name(0)] == pytest.approx(
        settle["worker_rewards"][0])
    assert settle["platform_reward"] == pytest.approx(
        settle["human_revenue"] - settle["wage_bill"] + settle["ai_profit"]
        - sum(settle["royalties"]) - sum(settle["lump_sums"])
        - settle["train_charge"] - settle["test_charge"])


def test_membership_is_snapshotted_before_the_competition_closes():
    """The members who played the turn are paid for it, not the empty set.

    Winning closes the contract, which expires the membership in the same
    settlement.  The collective is still owed that turn.
    """
    game, cfg = make(CollectiveMode.DATA_STRIKE, required=1, lump=100.0)
    info = run_turn(game, contract=(1, 100.0, 0.3), join=True, approve=True,
                    submit=[True, False, False])
    settle = info["settle"]
    assert settle["contract_closed"]["reason"] == "won"
    assert game.state.member_mask == [False, False, False]      # cleared
    assert settle["collective_members"] == [0, 1, 2]            # but paid
    assert settle["collective_reward"] == pytest.approx(
        sum(settle["worker_rewards"]))
    assert settle["collective_reward"] >= 100.0                 # the lump sum


def test_an_empty_collective_acts_not_at_all_and_earns_nothing():
    game, cfg = make(CollectiveMode.DATA_STRIKE, required=1)
    game.step({PLATFORM: PlatformPrepareAction()})
    game.step({PLATFORM: PlatformMarketAction(
        base_wage=50.0, new_contract=(1, 0.0, 0.3), offer_job=(True,) * 3)})
    assert game.phase is Phase.MEMBERSHIP
    game.step({worker_name(i): WorkerMembershipAction(join=False)
               for i in range(3)})
    # Nobody joined, so the collective is not consulted at all.
    assert game.phase is Phase.ACCEPT
    game.step({worker_name(i): WorkerAcceptAction(True) for i in range(3)})
    _, rewards, _, _, info = game.step(
        {worker_name(i): WorkerSubmitAction(True) for i in range(3)})
    assert rewards[COLLECTIVE] == 0.0
    assert info["settle"]["collective_reward"] == 0.0
    assert info["settle"]["collective_members"] == []
    assert info["settle"]["forced_withholds"] == []
    assert info["submit"]["submitted"] == [0, 1, 2]


def test_the_collective_discounts_as_a_worker_does():
    cfg = GameConfig(n_workers=2, jobs_per_turn=2, gamma_worker=0.5,
                     gamma_platform=0.9, collective_mode=CollectiveMode.WAGE_STRIKE,
                     initial_worker_eval_count=0, max_ai_tests=0)
    game = LaborGame(StubEnvironment(n_workers=2, seed=1), cfg, max_turns=12)
    log = play_episode(game, default_policies(
        cfg, platform=GreedyPlatform(cfg), worker=JoinAlwaysWorker(cfg),
        collective=AlwaysApproveCollective(cfg)), seed=3)
    assert log.discounted_collective_return == pytest.approx(
        sum(log.discounted_worker_returns))


# --------------------------------------------------------------------- #
# What each agent may see
# --------------------------------------------------------------------- #

def test_the_collective_sees_its_members_and_not_the_outsiders():
    game, cfg = make(CollectiveMode.DATA_STRIKE, required=1)
    game.step({PLATFORM: PlatformPrepareAction()})
    game.step({PLATFORM: PlatformMarketAction(
        base_wage=50.0, new_contract=(1, 0.0, 0.3), offer_job=(True,) * 3)})
    game.step({worker_name(i): WorkerMembershipAction(join=i < 2)
               for i in range(3)})

    obs = game.observe(COLLECTIVE)
    assert obs.member_mask == [True, True, False]
    assert obs.members == [0, 1] and obs.n_members == 2
    assert obs.member_obs[0] is not None and obs.member_obs[1] is not None
    assert obs.member_obs[2] is None          # an outsider's business is its own
    assert obs.contract == (1, 0.0, 0.3)
    assert obs.base_wage == 50.0
    v = obs.to_array()
    assert v.shape == (collective_observation_size(cfg),)
    assert observation_space(cfg, COLLECTIVE).contains(v)
    # The outsider's slot is zeros, not their numbers.
    width = WORKER_OBSERVATION_SIZE
    head = 9 + cfg.n_workers
    assert np.all(v[head + 2 * width:head + 3 * width] == 0.0)


def test_a_worker_knows_its_own_membership_and_what_binds_it():
    game, cfg = make(CollectiveMode.COORDINATED_ENTRY, required=1)
    game.step({PLATFORM: PlatformPrepareAction()})
    game.step({PLATFORM: PlatformMarketAction(
        base_wage=50.0, new_contract=(1, 0.0, 0.3), offer_job=(True,) * 3)})
    game.step({worker_name(i): WorkerMembershipAction(join=i < 2)
               for i in range(3)})
    game.step({COLLECTIVE: CollectiveAction(
        approve=True, eligible=(True, False, False))})

    inside, bound, outside = (game.observe(worker_name(i)) for i in range(3))
    assert inside.is_member and inside.is_eligible and not inside.submit_masked
    assert bound.is_member and not bound.is_eligible and bound.submit_masked
    assert not outside.is_member and not outside.submit_masked
    assert inside.collective_mode == "COORDINATED_ENTRY"
    v = inside.to_array()
    assert v.shape == (WORKER_OBSERVATION_SIZE,)
    assert observation_space(cfg, worker_name(0)).contains(v)


def test_the_platform_sees_membership_only_once_it_has_happened():
    game, cfg = make(CollectiveMode.WAGE_STRIKE)
    assert game.observe(PLATFORM).member_mask is None       # it acts first
    assert game.observe(PLATFORM).membership_visible is True
    game.step({PLATFORM: PlatformPrepareAction()})
    game.step({PLATFORM: PlatformMarketAction(base_wage=50.0,
                                              offer_job=(True,) * 3)})
    game.step({worker_name(i): WorkerMembershipAction(join=i == 1)
               for i in range(3)})
    obs = game.observe(PLATFORM)
    assert obs.member_mask == [False, True, False]
    v = obs.to_array()
    assert v.shape == (platform_observation_size(cfg),)
    assert list(v[-4:]) == [1.0, 0.0, 1.0, 0.0]     # known, then the mask


def test_the_platform_can_be_kept_blind_to_membership():
    game, cfg = make(CollectiveMode.WAGE_STRIKE, platform_sees_membership=False)
    run_turn(game, join=True)
    obs = game.observe(PLATFORM)
    assert obs.member_mask is None and obs.membership_visible is False
    assert obs.to_array().shape == (platform_observation_size(cfg),)


# --------------------------------------------------------------------- #
# Spaces, encodings and a game that plays itself
# --------------------------------------------------------------------- #

def test_the_new_phases_have_spaces_and_the_actions_round_trip():
    cfg = GameConfig(n_workers=3, collective_mode=CollectiveMode.COORDINATED_ENTRY)
    join_space = action_space(cfg, worker_name(0), Phase.MEMBERSHIP)
    coll_space = action_space(cfg, COLLECTIVE, Phase.COLLECTIVE)
    assert join_space.n == 2
    assert list(coll_space.nvec) == [2, 2, 2, 2]

    a = WorkerMembershipAction(join=True)
    assert WorkerMembershipAction.from_array(a.to_array()) == a
    c = CollectiveAction(approve=False, eligible=(True, False, True))
    assert CollectiveAction.from_array(c.to_array(cfg), cfg) == c
    assert coll_space.contains(c.to_array(cfg).astype(np.int64))

    with pytest.raises(ValueError):
        action_space(cfg, COLLECTIVE, Phase.MARKET)

    # A phase nobody can act in advertises no space, so a learner is never
    # given a head it can never use: no membership under NONE, and no
    # collective action under ROYALTY_POOL, which has none to train.
    none_cfg = GameConfig(n_workers=3, collective_mode=CollectiveMode.NONE)
    with pytest.raises(ValueError):
        action_space(none_cfg, worker_name(0), Phase.MEMBERSHIP)
    pool_cfg = GameConfig(n_workers=3,
                          collective_mode=CollectiveMode.ROYALTY_POOL)
    with pytest.raises(ValueError):
        action_space(pool_cfg, COLLECTIVE, Phase.COLLECTIVE)
    assert action_space(pool_cfg, worker_name(0), Phase.MEMBERSHIP).n == 2


@pytest.mark.parametrize("mode", list(CollectiveMode))
def test_every_mode_plays_a_whole_game_under_heuristic_policies(mode):
    cfg = GameConfig(n_workers=3, jobs_per_turn=3, collective_mode=mode,
                     max_ai_tests=1)
    game = LaborGame(StubEnvironment(n_workers=3, seed=7), cfg, max_turns=30)
    collective = (StrikeWhenAIStrongCollective(cfg)
                  if mode is not CollectiveMode.COORDINATED_ENTRY
                  else RotatingEntryCollective(cfg))
    log = play_episode(game, default_policies(
        cfg, platform=GreedyPlatform(cfg, contract_choice=2),
        worker=JoinWhenAIStrongWorker(cfg), collective=collective), seed=2)
    assert log.turns >= 1
    assert sum(log.summary["royalty_rates"]) <= 1.0 + 1e-9
    assert np.isfinite(log.platform_return)
    if mode is CollectiveMode.NONE:
        assert log.collective_return == 0.0


@pytest.mark.parametrize("mode", list(CollectiveMode))
def test_a_random_policy_cannot_break_a_mode(mode):
    """Random play is the cheapest way to find a rule nothing enforces."""
    from labor.driver import random_policies

    cfg = GameConfig(n_workers=4, jobs_per_turn=3, collective_mode=mode,
                     max_ai_tests=1)
    game = LaborGame(StubEnvironment(n_workers=4, seed=4), cfg, max_turns=40)
    log = play_episode(game, random_policies(game, seed=9), seed=6)
    assert sum(log.summary["royalty_rates"]) <= 1.0 + 1e-9
    for r in log.summary["royalty_rates"]:
        assert r >= 0.0


def test_a_whole_workforce_that_never_joins_plays_the_baseline_game():
    """Membership is voluntary, so a collective nobody joins does nothing.

    This is the control for every mechanism: the phases happen, the agent
    exists, and the outcome is the outcome without it.
    """
    runs = {}
    for mode in (CollectiveMode.NONE, CollectiveMode.DATA_STRIKE,
                 CollectiveMode.COORDINATED_ENTRY, CollectiveMode.ROYALTY_POOL,
                 CollectiveMode.WAGE_STRIKE):
        cfg = GameConfig(n_workers=3, jobs_per_turn=3, collective_mode=mode)
        game = LaborGame(StubEnvironment(n_workers=3, seed=7), cfg, max_turns=40)
        runs[mode] = play_episode(game, default_policies(
            cfg, platform=GreedyPlatform(cfg, contract_choice=2),
            worker=JoinNeverWorker(cfg),
            collective=NeverApproveCollective(cfg)), seed=0)

    base = runs[CollectiveMode.NONE]
    for mode, log in runs.items():
        assert log.turns == base.turns, mode
        assert log.platform_return == pytest.approx(base.platform_return), mode
        assert log.worker_returns == pytest.approx(base.worker_returns), mode
        assert log.summary["dataset_size"] == base.summary["dataset_size"], mode
        assert log.collective_return == 0.0, mode


def test_the_engine_refuses_actions_from_agents_that_may_not_act():
    from labor import InvalidActionError

    game, cfg = make(CollectiveMode.ROYALTY_POOL, required=1)
    game.step({PLATFORM: PlatformPrepareAction()})
    game.step({PLATFORM: PlatformMarketAction(
        base_wage=50.0, new_contract=(1, 0.0, 0.3), offer_job=(True,) * 3)})
    # ROYALTY_POOL has no collective decision, so the collective never acts.
    game.step({worker_name(i): WorkerMembershipAction(join=True)
               for i in range(3)})
    assert game.phase is Phase.ACCEPT
    with pytest.raises(InvalidActionError, match="may not act"):
        game.step({worker_name(i): WorkerAcceptAction(True) for i in range(3)}
                  | {COLLECTIVE: CollectiveAction()})


def test_a_submission_mask_survives_a_policy_that_ignores_the_mask():
    """The point of engine-side enforcement, stated as a test.

    A policy that submits regardless -- a learner early in training, or one
    that has found the mask is only advice -- changes nothing.
    """
    game, cfg = make(CollectiveMode.DATA_STRIKE, required=1, duration=6)
    policies = default_policies(
        cfg, platform=GreedyPlatform(cfg, wage=50.0, contract_choice=0),
        worker=MyopicWorker(cfg, submit=True, join=True),
        collective=NeverApproveCollective(cfg))
    log = play_episode(game, policies, seed=11)
    # Every worker joined and every worker tried to submit every turn.
    assert log.summary["dataset_size"] == 0
    assert sum(log.summary["royalty_rates"]) == 0.0
