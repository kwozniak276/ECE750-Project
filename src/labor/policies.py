"""Fixed heuristic policies, for validating the machinery.

None of these is meant to be good.  They exist so that the game can be run
end to end, so that a learned policy has something to be measured against,
and so that each mechanism in the rules is exercised by something other than
a test.  A policy is any callable from an observation to an action.

The estimates at the top are the ones the specification names.  They are
estimates: a running mean is not a guarantee, and nobody is given an oracle
for what training data is worth or for how good the AI will become.
"""

from __future__ import annotations

import numpy as np

from labor.actions import (
    CollectiveAction, Phase, PlatformMarketAction, PlatformPrepareAction,
    WorkerAcceptAction, WorkerMembershipAction, WorkerSubmitAction,
)
from labor.config import FIXED, CollectiveMode, GameConfig


# --------------------------------------------------------------------- #
# Immediate profitability estimates
# --------------------------------------------------------------------- #

def worker_margin(cfg: GameConfig, base_wage: float, mean_valuation: float) -> float:
    """What a worker expects to clear on one job, before any contract."""
    if cfg.payment_mode == FIXED:
        return base_wage - cfg.worker_cost
    return base_wage * mean_valuation - cfg.worker_cost


def platform_margin_human(cfg: GameConfig, base_wage: float,
                          mean_valuation: float) -> float:
    """What the platform expects to clear on one job done by a worker."""
    if cfg.payment_mode == FIXED:
        return cfg.gross_revenue * mean_valuation - base_wage
    return (cfg.gross_revenue - base_wage) * mean_valuation


def platform_margin_ai(cfg: GameConfig, ai_mean_valuation: float) -> float:
    """What the platform expects to clear on one job done by the AI."""
    return cfg.gross_revenue * ai_mean_valuation - cfg.ai_cost


# --------------------------------------------------------------------- #
# Platform
# --------------------------------------------------------------------- #

class GreedyPlatform:
    """Myopic: buy data while it is cheap, then switch to the AI.

    Retrains once enough new recordings have arrived to be worth the charge,
    keeps a competition open whenever it is allowed one, and gives a job to
    every worker whose expected margin beats what the AI would earn on the
    same job.  It does not reason about the future at all, which is the point:
    everything interesting in this game is about the future.
    """

    def __init__(self, cfg: GameConfig, wage: float | None = None,
                 retrain_every: int = 5, n_tests: int = 1,
                 contract_choice: int = 0, trust_ai_after: int = 5) -> None:
        self.cfg = cfg
        if wage is None:
            # Adaptive: re-chosen every turn from the running means.  Pinning
            # it to ``min_wage`` is wrong under COMMISSION, where a wage of 0
            # pays nothing and the whole workforce refuses.
            self.wage = None
        else:
            self.wage = float(wage)
            if cfg.wage_options is not None:
                self.wage = float(min(cfg.wage_options,
                                      key=lambda w: abs(w - self.wage)))
        if cfg.wage_options is not None:
            self._grid = tuple(float(w) for w in cfg.wage_options)
        else:
            top = max(cfg.min_wage + 1.0, min(cfg.max_wage, cfg.gross_revenue))
            self._grid = tuple(np.linspace(cfg.min_wage, top, 25))
        self.retrain_every = int(retrain_every)
        self.n_tests = min(int(n_tests), cfg.max_ai_tests)
        self.contract_choice = int(contract_choice)
        self.trust_ai_after = int(trust_ai_after)

    def __call__(self, obs):
        if obs.phase is Phase.PREPARE:
            return self.prepare(obs)
        if obs.phase is Phase.MARKET:
            return self.market(obs)
        raise ValueError(f"the platform does not act in {obs.phase.name}")

    def prepare(self, obs) -> PlatformPrepareAction:
        grew_by = obs.dataset_size - obs.last_training_size
        retrain = obs.dataset_size > 0 and grew_by >= self.retrain_every
        # Testing is only worth its cost while the AI's record is thin -- and
        # retraining wipes that record, so a turn that retrains must also test.
        # Otherwise the platform spends the next turn unable to tell whether
        # the model it just paid for is any good, and hires humans by default.
        thin = retrain or obs.ai_stats.count < self.trust_ai_after
        return PlatformPrepareAction(retrain=retrain,
                                     num_ai_tests=self.n_tests if thin else 0)

    def choose_wage(self, obs) -> float:
        """The grid wage with the best myopic expected profit this turn.

        A worker is assumed to take a job exactly when its own margin is
        positive, which under COMMISSION makes the threshold worker-specific;
        jobs nobody takes fall to the AI.
        """
        if self.wage is not None:
            return self.wage
        cfg = self.cfg
        ai = (platform_margin_ai(cfg, obs.ai_stats.mean_valuation)
              if obs.ai_stats.known else 0.0)
        best_total, best_wage = -np.inf, self._grid[0]
        for w in self._grid:
            margins = sorted(
                (platform_margin_human(cfg, w, s.mean_valuation)
                 for s in obs.worker_stats
                 if worker_margin(cfg, w, s.mean_valuation) > 0.0),
                reverse=True,
            )
            hired = [m for m in margins[:cfg.jobs_per_turn] if m > ai]
            total = sum(hired) + max(0.0, ai) * (cfg.jobs_per_turn - len(hired))
            if total > best_total:
                best_total, best_wage = total, w
        return float(best_wage)

    def market(self, obs) -> PlatformMarketAction:
        cfg = self.cfg
        wage = self.choose_wage(obs)
        contract = None
        if obs.contract is None:
            budget = 1.0 - sum(obs.royalty_rates)
            affordable = [c for c in cfg.contract_options if c[2] <= budget + 1e-9]
            if affordable:
                contract = affordable[min(self.contract_choice,
                                          len(affordable) - 1)]

        ai = platform_margin_ai(cfg, obs.ai_stats.mean_valuation)
        if not obs.ai_stats.known:
            ai = -np.inf          # an untested AI is not yet an alternative

        scored = []
        for i, s in enumerate(obs.worker_stats):
            margin = platform_margin_human(cfg, wage, s.mean_valuation)
            scored.append((margin, i))
        scored.sort(reverse=True)

        offers = [False] * obs.n_workers
        for margin, i in scored[:cfg.jobs_per_turn]:
            if margin > ai:
                offers[i] = True
        return PlatformMarketAction(base_wage=wage, new_contract=contract,
                                    offer_job=tuple(offers))


class AlwaysHirePlatform(GreedyPlatform):
    """Hires everyone it can, every turn.  An upper bound on data bought."""

    def market(self, obs) -> PlatformMarketAction:
        act = super().market(obs)
        offers = [False] * obs.n_workers
        for i in range(min(obs.n_workers, self.cfg.jobs_per_turn)):
            offers[i] = True
        return PlatformMarketAction(base_wage=act.base_wage,
                                    new_contract=act.new_contract,
                                    offer_job=tuple(offers))


class NeverTrainPlatform(GreedyPlatform):
    """Never retrains and never opens a competition: the no-AI baseline.

    Whatever this one earns is what the platform is worth without replacing
    anybody, and it is the number every other platform policy has to beat.
    """

    def prepare(self, obs) -> PlatformPrepareAction:
        return PlatformPrepareAction(retrain=False, num_ai_tests=0)

    def market(self, obs) -> PlatformMarketAction:
        act = super().market(obs)
        return PlatformMarketAction(base_wage=act.base_wage, new_contract=None,
                                    offer_job=act.offer_job)


# --------------------------------------------------------------------- #
# Workers
# --------------------------------------------------------------------- #

class MyopicWorker:
    """Takes any job that pays, and hands over every recording it can.

    This is the worker who does not think about being replaced.  It is the
    baseline the interesting worker policies are defined against, because
    whatever the platform extracts from this one is what it extracts from a
    workforce that does not resist.
    """

    def __init__(self, cfg: GameConfig, submit: bool = True,
                 reserve: float = 0.0, join: bool = False) -> None:
        self.cfg = cfg
        self.always_submit = bool(submit)
        self.reserve = float(reserve)
        self.join_rule = join

    def __call__(self, obs):
        if obs.phase is Phase.MEMBERSHIP:
            return self.membership(obs)
        if obs.phase is Phase.ACCEPT:
            return self.accept(obs)
        if obs.phase is Phase.SUBMIT:
            return self.submit(obs)
        raise ValueError(f"a worker does not act in {obs.phase.name}")

    def membership(self, obs) -> WorkerMembershipAction:
        """Join the collective for the coming window, or do not.

        The default is not to: a worker who has never been asked to think
        about collective action does not spontaneously organize, and the
        interesting comparison is against a workforce that does not.
        """
        if callable(self.join_rule):
            return WorkerMembershipAction(join=bool(self.join_rule(obs)))
        return WorkerMembershipAction(join=bool(self.join_rule))

    def accept(self, obs) -> WorkerAcceptAction:
        margin = worker_margin(self.cfg, obs.base_wage,
                               obs.own_stats.mean_valuation)
        return WorkerAcceptAction(accept=margin > self.reserve)

    def submit(self, obs) -> WorkerSubmitAction:
        if obs.contract is None or not obs.outcome_known:
            return WorkerSubmitAction(submit=False)
        return WorkerSubmitAction(submit=self.always_submit)


class WithholdingWorker(MyopicWorker):
    """Works, but never hands over a recording.

    Collective action is not in the game yet, so this is what refusing looks
    like one worker at a time: it costs the worker every competition it could
    have won, and costs the platform nothing as long as somebody else submits.
    """

    def submit(self, obs) -> WorkerSubmitAction:
        return WorkerSubmitAction(submit=False)


class ContractChasingWorker(MyopicWorker):
    """Submits only while the competition still looks winnable.

    Judges that by its own progress against the requirement and the turns
    left, which is all a worker can see: competitors' progress is private.
    """

    def submit(self, obs) -> WorkerSubmitAction:
        if obs.contract is None or not obs.outcome_known:
            return WorkerSubmitAction(submit=False)
        if not obs.filter_pass:
            return WorkerSubmitAction(submit=False)   # it would not count
        required, lump, royalty = obs.contract
        needed = required - obs.own_progress
        reachable = needed <= obs.remaining_turns
        worth_it = lump > 0.0 or royalty > 0.0
        return WorkerSubmitAction(submit=bool(reachable and worth_it))


class JoinAlwaysWorker(MyopicWorker):
    """Joins the collective at every opportunity, and otherwise myopic.

    The upper bound on membership: whatever a mechanism can do, it can do
    with this workforce.  It is not a prediction that anybody would.
    """

    def __init__(self, cfg: GameConfig, submit: bool = True,
                 reserve: float = 0.0) -> None:
        super().__init__(cfg, submit=submit, reserve=reserve, join=True)


class JoinNeverWorker(MyopicWorker):
    """Never joins.  With a whole workforce like this the collective is empty,
    takes no action, earns nothing, and the game is the baseline game."""

    def __init__(self, cfg: GameConfig, submit: bool = True,
                 reserve: float = 0.0) -> None:
        super().__init__(cfg, submit=submit, reserve=reserve, join=False)


class JoinWhenAIStrongWorker(MyopicWorker):
    """Joins once the AI is visibly earning the platform money.

    The only public signal a worker has of its own replacement is the AI's
    operating profit last turn, which it sees because it may be owed a cut
    of it.  Organizing when that number turns up is the cheapest plausible
    story about why anybody would bother.
    """

    def __init__(self, cfg: GameConfig, threshold: float = 0.0,
                 submit: bool = True, reserve: float = 0.0) -> None:
        super().__init__(cfg, submit=submit, reserve=reserve,
                         join=lambda obs: obs.previous_ai_profit > threshold)
        self.threshold = float(threshold)


# --------------------------------------------------------------------- #
# The collective
# --------------------------------------------------------------------- #

class AlwaysApproveCollective:
    """Never exercises the authority its members delegated.

    The control condition for every mechanism: membership exists, the
    collective is consulted, and it permits exactly what the members would
    have done alone.  Anything a mechanism is measured as doing has to be
    measured against this, not against ``NONE``, if the claim is about the
    decision rather than about the existence of a collective.
    """

    def __init__(self, cfg: GameConfig) -> None:
        self.cfg = cfg

    def __call__(self, obs) -> CollectiveAction:
        return CollectiveAction(approve=True,
                                eligible=tuple(obs.member_mask))


class NeverApproveCollective:
    """Always strikes, and under coordinated entry lets nobody compete.

    The other bound.  Under DATA_STRIKE no member submits; under
    WAGE_STRIKE no member works; under COORDINATED_ENTRY nobody enters,
    which is a data strike by another route and is why the two mechanisms
    have to be run separately before either is believed.
    """

    def __init__(self, cfg: GameConfig) -> None:
        self.cfg = cfg

    def __call__(self, obs) -> CollectiveAction:
        return CollectiveAction(approve=False,
                                eligible=tuple(False for _ in obs.member_mask))


class StrikeWhenAIStrongCollective:
    """Withholds only once the AI is earning the platform real money.

    Striking early costs the members their wages and the platform almost
    nothing, because the AI is not yet an alternative.  This one waits for
    the public signal that it is -- last turn's AI operating profit -- and
    only then refuses.
    """

    def __init__(self, cfg: GameConfig, threshold: float = 0.0) -> None:
        self.cfg = cfg
        self.threshold = float(threshold)

    def __call__(self, obs) -> CollectiveAction:
        strong = obs.previous_ai_profit > self.threshold
        return CollectiveAction(approve=not strong,
                                eligible=tuple(not strong and m
                                               for m in obs.member_mask))


class RotatingEntryCollective:
    """Sends ``k`` members into each competition, in rotation.

    For COORDINATED_ENTRY.  The point of the mechanism is that members do
    not bid the prize down against each other, so this sends as few as the
    contract can be won by and takes turns about who it is.  The winner
    keeps the prize: nothing here redistributes it.
    """

    def __init__(self, cfg: GameConfig, k: int = 1) -> None:
        self.cfg = cfg
        self.k = max(1, int(k))
        self._round = 0

    def __call__(self, obs) -> CollectiveAction:
        members = obs.members
        eligible = [False] * obs.n_workers
        if members:
            for j in range(min(self.k, len(members))):
                eligible[members[(self._round + j) % len(members)]] = True
            self._round += 1
        return CollectiveAction(approve=True, eligible=tuple(eligible))


def default_collective(cfg: GameConfig):
    """A reasonable stand-in for whichever mode the config asks for."""
    mode = cfg.mode
    if mode is CollectiveMode.COORDINATED_ENTRY:
        return RotatingEntryCollective(cfg)
    return AlwaysApproveCollective(cfg)


def default_policies(cfg: GameConfig, platform=None, worker=None,
                     collective=None) -> dict:
    """A full, playable set: a platform, N workers, and a collective if any.

    The collective is added only when the run has one, so that a NONE run's
    policy dictionary is exactly what it was before collective action
    existed, and no caller has to know about a mode it is not using.
    """
    from labor.actions import COLLECTIVE, PLATFORM, worker_name

    platform = platform or GreedyPlatform(cfg)
    policies = {PLATFORM: platform}
    for i in range(cfg.n_workers):
        policies[worker_name(i)] = worker or MyopicWorker(cfg)
    if cfg.collective_enabled:
        policies[COLLECTIVE] = collective or default_collective(cfg)
    return policies
