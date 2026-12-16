"""The game machinery: one platform, N workers, one collective, eight
phases a turn.

Gym-style, but multi-agent and phase-structured, so the loop is::

    game = LaborGame(env, cfg)
    obs, info = game.reset(seed=0)
    while not game.done:
        actions = {name: policies[name](obs[name]) for name in obs}
        obs, rewards, terminated, truncated, info = game.step(actions)

``obs`` always names exactly the agents that must act now, and never anyone
else, so a policy is never asked for an action it is not entitled to take.
A phase nobody has to act in -- a submission phase with no open contract, an
acceptance phase with no offers -- is resolved by the simulator and never
reaches a policy.

Rewards are returned for every agent on every step and are zero except on the
step that settles a turn, which is the step whose actions completed the
submission phase.  Agents maximize their own discounted sum of these.

The collective is one extra agent, present only when ``cfg.collective_mode``
is not ``NONE``.  It never acts in a worker's place: workers choose for
themselves whether to join it, and it exercises only the single authority
its mode names, for one window, after which membership expires on its own.
Whatever it decides, the engine -- not the policy -- enforces.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from labor.actions import (
    COLLECTIVE, PLATFORM, Phase, coerce_action, worker_index, worker_name,
)
from labor.config import FIXED, CollectiveMode, GameConfig
from labor.environment import WorkEnvironment
from labor.observations import (
    collective_observation, platform_observation, worker_observation,
)
from labor.state import (
    ContractState, GameState, RunningStats, accept_masked, submit_masked,
)

#: Phase order within a turn; TERMINATE wraps round to the next turn.
NEXT_PHASE = {
    Phase.PREPARE: Phase.MARKET,
    Phase.MARKET: Phase.MEMBERSHIP,
    Phase.MEMBERSHIP: Phase.COLLECTIVE,
    Phase.COLLECTIVE: Phase.ACCEPT,
    Phase.ACCEPT: Phase.SUBMIT,
    Phase.SUBMIT: Phase.SETTLE,
    Phase.SETTLE: Phase.TERMINATE,
    Phase.TERMINATE: Phase.PREPARE,
}


class InvalidActionError(ValueError):
    """A policy asked for something the rules forbid."""


class LaborGame:
    """A partially observable stochastic game between a platform and N workers.

    Parameters
    ----------
    env
        The production task.  See :mod:`labor.environment`.
    cfg
        The public rules.  ``cfg.n_workers`` must match ``env.n_workers``.
    max_turns
        An optional cap, which truncates rather than terminates.  The game
        itself ends only by the stochastic rule; this is a practical bound
        for learning runs and is reported as ``truncated``.
    """

    metadata = {"name": "labor_replacing_ai", "phases": [p.name for p in Phase]}

    def __init__(self, env: WorkEnvironment, cfg: GameConfig | None = None,
                 max_turns: int | None = None) -> None:
        self.cfg = cfg or GameConfig()
        self.env = env
        self.max_turns = max_turns
        if env.n_workers != self.cfg.n_workers:
            raise ValueError(
                f"environment staffs {env.n_workers} workers but the config "
                f"asks for {self.cfg.n_workers}"
            )
        self.agents: list[str] = [PLATFORM] + [worker_name(i)
                                               for i in range(self.cfg.n_workers)]
        self.worker_agents: list[str] = self.agents[1:]
        #: The collective exists only in a run that has one.  Under
        #: ``CollectiveMode.NONE`` the agent set is exactly what it was
        #: before collective action was added to the game.
        if self.cfg.collective_enabled:
            self.agents.append(COLLECTIVE)
        self.state = GameState()
        self._phase = Phase.PREPARE
        self._done = False
        self._truncated = False
        self._rng = np.random.default_rng()
        self._turn: dict[str, Any] = {}
        self._invalid: dict[str, int] = {}

    # ------------------------------------------------------------------ #
    # Properties
    # ------------------------------------------------------------------ #

    @property
    def phase(self) -> Phase:
        return self._phase

    @property
    def t(self) -> int:
        return self.state.t

    @property
    def done(self) -> bool:
        return self._done or self._truncated

    @property
    def agents_to_act(self) -> list[str]:
        """Exactly the agents whose policy must be consulted right now."""
        if self.done:
            return []
        s = self.state
        if self._phase in (Phase.PREPARE, Phase.MARKET):
            return [PLATFORM]
        if self._phase is Phase.MEMBERSHIP:
            if not self._membership_due():
                return []
            return [worker_name(i) for i in range(self.cfg.n_workers)]
        if self._phase is Phase.COLLECTIVE:
            return [COLLECTIVE] if self._collective_due() else []
        if self._phase is Phase.ACCEPT:
            return [worker_name(i) for i in range(self.cfg.n_workers) if s.offers[i]]
        if self._phase is Phase.SUBMIT:
            if s.contract is None:
                return []
            return [worker_name(i) for i in range(self.cfg.n_workers) if s.worked[i]]
        return []

    # ------------------------------------------------------------------ #
    # When the collective is consulted
    # ------------------------------------------------------------------ #

    def _membership_due(self) -> bool:
        """Whether workers are asked to join or not join this turn.

        Once per timestep under WAGE_STRIKE; once per competition, on the
        turn it opens, under the other three; never under NONE.  A turn with
        no open contract and no new one asks nobody.
        """
        window = self.cfg.membership_window
        if window is None:
            return False
        if window == "turn":
            return True
        return bool(self.state.contract_opened_this_turn)

    def _collective_due(self) -> bool:
        """Whether the collective has a decision to make right now.

        Only in the same turn its members were collected, only in a mode
        that gives it something to decide, and only if anybody joined:
        an empty collective takes no action at all.
        """
        if not self.cfg.collective_decides:
            return False
        if self.state.collective_decided:
            return False
        return self._membership_due() and self.state.n_members > 0

    def is_accept_masked(self, i: int) -> bool:
        """Whether the engine will force worker ``i`` to refuse this turn."""
        return accept_masked(self.state, self.cfg, i)

    def is_submit_masked(self, i: int) -> bool:
        """Whether the engine will force worker ``i`` to withhold."""
        return submit_masked(self.state, self.cfg, i)

    # ------------------------------------------------------------------ #
    # Reset
    # ------------------------------------------------------------------ #

    def reset(self, seed: int | None = None,
              options: dict | None = None) -> tuple[dict, dict]:
        """Start a fresh episode and return the first observation.

        Worker statistics are seeded with ``initial_worker_eval_count``
        preliminary jobs each.  Those jobs are outside game accounting: they
        cost nobody anything, earn nobody anything, and never enter the
        training dataset.  They exist so that no agent starts the game
        completely blind to who the workers are.
        """
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        cfg, n = self.cfg, self.cfg.n_workers

        self.state = GameState(
            t=0,
            worker_stats=[RunningStats() for _ in range(n)],
            worker_recording_count=[0] * n,
            worker_valid_count=[0.0] * n,
            worker_produced_count=[0.0] * n,
            ai_stats=RunningStats(),
            dataset=[],
            model=self.env.initial_model(),
            last_training_size=0,
            contract=None,
            royalty_rates=[0.0] * n,
            previous_ai_profit=0.0,
            balance_platform=0.0,
            balance_worker=[0.0] * n,
            base_wage=cfg.min_wage,
            offers=[False] * n,
            accepted=[False] * n,
            worked=[False] * n,
            last_valuation=[0.0] * n,
            last_filter_pass=[False] * n,
            balance_collective=0.0,
            member_mask=[False] * n,
            observed_member_mask=None,
            collective_approved=True,
            eligible_mask=[True] * n,
            collective_decided=False,
            pool_members=[False] * n,
            contract_opened_this_turn=False,
        )
        self._preliminary_samples()

        self._phase = Phase.PREPARE
        self._done = False
        self._truncated = False
        self._invalid = {}
        self._begin_turn()
        info = {"phase": self._phase.name, "t": 0,
                "preliminary_evals": cfg.initial_worker_eval_count}
        return self._observations(), info

    def _preliminary_samples(self) -> None:
        """Seed worker means and filter rates, outside game accounting."""
        s, cfg = self.state, self.cfg
        for i in range(cfg.n_workers):
            for _ in range(cfg.initial_worker_eval_count):
                x = self.env.sample_job(self._rng)
                y, trace = self.env.worker_work(i, x, self._rng)
                s.worker_stats[i].update(self.env.valuation(x, y))
                passed = bool(self.env.filter(x, y, trace))
                s.record_production(i, passed)
                s.worker_recording_count[i] += 1

    # ------------------------------------------------------------------ #
    # Step
    # ------------------------------------------------------------------ #

    def step(self, actions: dict[str, Any] | None = None):
        """Apply one phase's actions and run on to the next decision point.

        Returns ``(obs, rewards, terminated, truncated, info)``.  ``rewards``
        covers every agent; ``obs`` covers only those that must act next.
        """
        if self.done:
            raise RuntimeError("the episode is over; call reset()")
        actions = dict(actions or {})
        self._check_actions(actions)

        rewards = {a: 0.0 for a in self.agents}
        info: dict[str, Any] = {}

        self._apply_phase(self._phase, actions, rewards, info)
        self._phase = NEXT_PHASE[self._phase]

        # Resolve every phase nobody has to act in, including settlement.
        while not self.done and not self.agents_to_act:
            self._apply_phase(self._phase, {}, rewards, info)
            self._phase = NEXT_PHASE[self._phase]

        info.setdefault("phase", self._phase.name)
        info["t"] = self.state.t
        if self._invalid:
            info["invalid_actions"] = dict(self._invalid)

        terminated = {a: self._done for a in self.agents}
        truncated = {a: self._truncated for a in self.agents}
        obs = {} if self.done else self._observations()
        return obs, rewards, terminated, truncated, info

    def _check_actions(self, actions: dict[str, Any]) -> None:
        expected = set(self.agents_to_act)
        got = set(actions)
        if got - expected:
            raise InvalidActionError(
                f"{sorted(got - expected)} may not act in phase "
                f"{self._phase.name}; expected {sorted(expected)}"
            )
        if expected - got:
            raise InvalidActionError(
                f"missing actions for {sorted(expected - got)} in phase "
                f"{self._phase.name}"
            )

    def _apply_phase(self, phase: Phase, actions: dict, rewards: dict,
                     info: dict) -> None:
        if phase is Phase.PREPARE:
            self._phase_prepare(actions, info)
        elif phase is Phase.MARKET:
            self._phase_market(actions, info)
        elif phase is Phase.MEMBERSHIP:
            self._phase_membership(actions, info)
        elif phase is Phase.COLLECTIVE:
            self._phase_collective(actions, info)
        elif phase is Phase.ACCEPT:
            self._phase_accept_and_execute(actions, info)
        elif phase is Phase.SUBMIT:
            self._phase_submit(actions, info)
        elif phase is Phase.SETTLE:
            self._phase_settle(rewards, info)
        elif phase is Phase.TERMINATE:
            self._phase_terminate(info)

    # ------------------------------------------------------------------ #
    # Phases
    # ------------------------------------------------------------------ #

    def _begin_turn(self) -> None:
        """Clear the per-turn accumulators.  Nothing here is agent state."""
        n = self.cfg.n_workers
        s = self.state
        s.offers = [False] * n
        s.accepted = [False] * n
        s.worked = [False] * n
        s.last_valuation = [0.0] * n
        s.last_filter_pass = [False] * n
        s.base_wage = self.cfg.min_wage
        s.contract_opened_this_turn = False
        self._turn = {
            "train_charge": 0.0,
            "retrained": False,
            "n_tests": 0,
            "test_charge": 0.0,
            "human_valuations": {},     # worker index -> realized valuation
            "wages": {},                # worker index -> actual wage paid
            "ai_valuations": [],        # deployed jobs only
            "ai_profit": 0.0,
            "lump_sums": [0.0] * n,
            "record": {},               # worker index -> (job, output, trace)
            "submitted": [False] * n,
            "valid": [False] * n,
            "winner": None,
            "contract_closed": None,
            "forced_refusals": [],      # worker indices the engine overrode
            "forced_withholds": [],
        }

    def _phase_prepare(self, actions: dict, info: dict) -> None:
        """Optionally retrain on everything bought so far, then test the AI."""
        cfg, s = self.cfg, self.state
        act = coerce_action(Phase.PREPARE, actions[PLATFORM], cfg)

        n_tests = int(act.num_ai_tests)
        if not 0 <= n_tests <= cfg.max_ai_tests:
            n_tests = self._repair("num_ai_tests",
                                   int(np.clip(n_tests, 0, cfg.max_ai_tests)))

        # The training charge is on the dataset as it stands at preparation.
        d_pre = s.dataset_size
        retrain = bool(act.retrain)
        if retrain and d_pre == 0:
            retrain = self._repair("retrain_on_empty_dataset", False)
        if retrain:
            s.model = self.env.train(list(s.dataset), self._rng)
            s.last_training_size = d_pre
            s.ai_stats.reset()          # a new model has no track record
            self._turn["retrained"] = True
            self._turn["train_charge"] = cfg.train_cost_per_sample * d_pre

        for _ in range(n_tests):
            x = self.env.sample_job(self._rng)
            y = self.env.ai_work(s.model, x, self._rng)
            s.ai_stats.update(self.env.valuation(x, y))
        self._turn["n_tests"] = n_tests
        self._turn["test_charge"] = cfg.ai_cost * n_tests

        info["prepare"] = {"retrained": self._turn["retrained"],
                           "trained_on": d_pre if self._turn["retrained"] else 0,
                           "n_tests": n_tests,
                           "ai_mean_after_tests": s.ai_stats.mean_valuation,
                           "ai_count": s.ai_stats.count}

    def _phase_market(self, actions: dict, info: dict) -> None:
        """Set the wage, maybe open a competition, and offer jobs."""
        cfg, s = self.cfg, self.state
        act = coerce_action(Phase.MARKET, actions[PLATFORM], cfg)

        wage = float(act.base_wage)
        if cfg.wage_options is not None:
            if wage not in cfg.wage_options:
                wage = self._repair(
                    "wage_off_grid",
                    float(min(cfg.wage_options, key=lambda w: abs(w - wage))))
        elif wage < cfg.min_wage or wage > cfg.max_wage:
            wage = self._repair("wage_out_of_range",
                                float(np.clip(wage, cfg.min_wage, cfg.max_wage)))
        s.base_wage = wage

        opened = None
        if act.new_contract is not None:
            q, L, r = act.new_contract
            if s.contract is not None:
                self._repair("contract_while_one_is_open", None)
            elif tuple(act.new_contract) not in cfg.contract_options:
                self._repair("contract_terms_not_offered", None)
            elif s.vested_total + r > 1.0 + 1e-9:
                self._repair("royalty_budget_exceeded", None)
            else:
                s.contract = ContractState(
                    required=int(q), lump_sum=float(L), royalty=float(r),
                    remaining_turns=cfg.contract_duration,
                    progress=[0] * cfg.n_workers,
                )
                opened = (int(q), float(L), float(r))
                s.contract_opened_this_turn = True

        offers = list(act.offer_job) + [False] * (cfg.n_workers - len(act.offer_job))
        offers = [bool(o) for o in offers[:cfg.n_workers]]
        if sum(offers) > cfg.jobs_per_turn:
            kept, trimmed = 0, []
            for o in offers:
                if o and kept < cfg.jobs_per_turn:
                    kept += 1
                    trimmed.append(True)
                else:
                    trimmed.append(False)
            offers = self._repair("more_offers_than_jobs", trimmed)
        s.offers = offers

        info["market"] = {"base_wage": wage, "contract_opened": opened,
                          "offers": list(offers)}

    def _phase_membership(self, actions: dict, info: dict) -> None:
        """Each worker decides, alone and simultaneously, whether to join.

        Nothing is carried over: a window that opens starts from nobody in
        the collective and nothing decided.  A window that is already open
        is left exactly as it is, because nobody was asked.
        """
        cfg, s = self.cfg, self.state
        if not self._membership_due():
            return
        n = cfg.n_workers

        mask = [False] * n
        for name, raw in actions.items():
            i = worker_index(name)
            mask[i] = bool(coerce_action(Phase.MEMBERSHIP, raw, cfg).join)
        s.member_mask = mask
        s.observed_member_mask = list(mask)
        s.collective_approved = True        # nothing decided yet this window
        s.eligible_mask = [True] * n
        s.collective_decided = False
        if cfg.membership_window == "contract":
            # The set a pooled royalty is divided among, frozen here and
            # never revised, whoever joins or leaves afterwards.
            s.pool_members = list(mask)

        info["membership"] = {
            "mode": cfg.mode.value,
            "window": cfg.membership_window,
            "member_mask": list(mask),
            "members": s.members,
            "n_members": s.n_members,
        }

    def _phase_collective(self, actions: dict, info: dict) -> None:
        """The collective exercises -- or does not exercise -- its authority.

        An empty collective is not consulted and takes no action, which
        leaves every default in place: nobody is masked by a collective
        nobody joined.
        """
        cfg, s = self.cfg, self.state
        if not self._collective_due():
            return
        act = coerce_action(Phase.COLLECTIVE, actions[COLLECTIVE], cfg)

        mode = cfg.mode
        if mode in (CollectiveMode.DATA_STRIKE, CollectiveMode.WAGE_STRIKE):
            s.collective_approved = bool(act.approve)
        elif mode is CollectiveMode.COORDINATED_ENTRY:
            eligible = list(act.eligible) + [False] * cfg.n_workers
            s.eligible_mask = [bool(e) for e in eligible[:cfg.n_workers]]
        s.collective_decided = True

        info["collective"] = {
            "mode": mode.value,
            "approve": bool(s.collective_approved),
            "eligible_mask": list(s.eligible_mask),
            "members": s.members,
            "accept_masked": [i for i in range(cfg.n_workers)
                              if self.is_accept_masked(i)],
            "submit_masked": [i for i in range(cfg.n_workers)
                              if self.is_submit_masked(i)],
        }

    def _phase_accept_and_execute(self, actions: dict, info: dict) -> None:
        """Workers accept or refuse, then every customer job is performed."""
        cfg, s = self.cfg, self.state
        for name, raw in actions.items():
            i = worker_index(name)
            accept = bool(coerce_action(Phase.ACCEPT, raw, cfg).accept)
            # Enforcement is the engine's, never the policy's: a member of a
            # collective on a wage strike refuses, whatever it asked for.
            if accept and self.is_accept_masked(i):
                accept = False
                self._turn["forced_refusals"].append(i)
            s.accepted[i] = accept

        human = [i for i in range(cfg.n_workers) if s.offers[i] and s.accepted[i]]
        n_ai = cfg.jobs_per_turn - len(human)

        # Jobs are drawn only once allocation and acceptance are settled, so
        # nobody chooses on the strength of the job they were going to get.
        jobs = [self.env.sample_job(self._rng)
                for _ in range(cfg.jobs_per_turn)]

        for slot, i in enumerate(human):
            x = jobs[slot]
            y, trace = self.env.worker_work(i, x, self._rng)
            v = float(self.env.valuation(x, y))
            passed = bool(self.env.filter(x, y, trace))
            s.worker_stats[i].update(v)
            s.worker_recording_count[i] += 1
            s.record_production(i, passed)
            s.worked[i] = True
            s.last_valuation[i] = v
            s.last_filter_pass[i] = passed
            self._turn["human_valuations"][i] = v
            self._turn["record"][i] = (x, y, trace)

        ai_vals = []
        for slot in range(len(human), len(human) + n_ai):
            x = jobs[slot]
            y = self.env.ai_work(s.model, x, self._rng)
            v = float(self.env.valuation(x, y))
            s.ai_stats.update(v)
            ai_vals.append(v)
        self._turn["ai_valuations"] = ai_vals

        info["execute"] = {"human_jobs": list(human), "ai_jobs": n_ai,
                           "human_valuations": dict(self._turn["human_valuations"]),
                           "ai_valuations": list(ai_vals)}

    def _phase_submit(self, actions: dict, info: dict) -> None:
        """Submitted recordings that pass the public filter enter the dataset."""
        cfg, s = self.cfg, self.state
        for name, raw in actions.items():
            i = worker_index(name)
            submit = bool(coerce_action(Phase.SUBMIT, raw, cfg).submit)
            # Enforcement is the engine's: a member struck out by a data
            # strike, or left out of a coordinated entry, withholds.
            if submit and self.is_submit_masked(i):
                submit = False
                self._turn["forced_withholds"].append(i)
            self._turn["submitted"][i] = submit

        if s.contract is None:
            return
        records = self._turn["record"]
        added = []
        for i in range(cfg.n_workers):
            if not (self._turn["submitted"][i] and s.worked[i]):
                continue
            if not s.last_filter_pass[i]:
                continue
            self._turn["valid"][i] = True
            s.contract.progress[i] += 1
            added.append(i)
        # Every valid submission is added once, together.
        for i in added:
            s.dataset.append(records[i])

        info["submit"] = {"submitted": [i for i in range(cfg.n_workers)
                                        if self._turn["submitted"][i]],
                          "valid": added, "dataset_size": s.dataset_size}

    def _phase_settle(self, rewards: dict, info: dict) -> None:
        """Resolve the competition, then pay everyone and move the balances."""
        cfg, s, turn = self.cfg, self.state, self._turn
        n = cfg.n_workers

        # Royalties are owed at the rate vested when the turn began.
        vested_at_turn_start = list(s.royalty_rates)
        # Membership is snapshotted before the competition closes, so that
        # the collective is paid for the turn its members actually played.
        members_at_settlement = [i for i in range(n)
                                 if s.member_mask and s.member_mask[i]]

        closed = None
        if s.contract is not None:
            q = s.contract.required
            crossers = [i for i in range(n)
                        if turn["valid"][i] and s.contract.progress[i] >= q]
            if crossers:
                winner = int(self._rng.choice(crossers))
                turn["winner"] = winner
                turn["lump_sums"][winner] = s.contract.lump_sum
                # Newly earned royalties begin next turn, so this vests after
                # the royalty owed for this turn has been computed.
                vesting = self._vest_royalty(winner, s.contract.royalty)
                closed = {"reason": "won", "winner": winner,
                          "terms": s.contract.terms,
                          "contested_by": crossers}
                if cfg.collective_enabled:
                    closed["royalty_vesting"] = vesting
                s.contract = None
            else:
                s.contract.remaining_turns -= 1
                if s.contract.remaining_turns <= 0:
                    closed = {"reason": "expired", "winner": None,
                              "terms": s.contract.terms}
                    s.contract = None
        turn["contract_closed"] = closed

        # --- operating profit on AI deployment, before royalties -----------
        ai_profit = float(sum(cfg.gross_revenue * v - cfg.ai_cost
                              for v in turn["ai_valuations"]))
        turn["ai_profit"] = ai_profit
        royalty_base = max(0.0, ai_profit)      # no worker shares an AI loss
        royalties = [vested_at_turn_start[i] * royalty_base for i in range(n)]

        # --- wages ---------------------------------------------------------
        human_revenue = 0.0
        wage_bill = 0.0
        worker_rewards = [0.0] * n
        for i, v in turn["human_valuations"].items():
            w = s.base_wage if cfg.payment_mode == FIXED else s.base_wage * v
            turn["wages"][i] = w
            human_revenue += cfg.gross_revenue * v
            wage_bill += w
            worker_rewards[i] += w - cfg.worker_cost

        for i in range(n):
            worker_rewards[i] += turn["lump_sums"][i] + royalties[i]

        platform_reward = (
            human_revenue - wage_bill
            + ai_profit
            - sum(royalties)
            - sum(turn["lump_sums"])
            - turn["test_charge"]
            - turn["train_charge"]
        )

        # --- the collective ------------------------------------------------
        # Not a payout: nobody pays this and no worker loses a cent of it.
        # It is the objective the collective maximizes, and it is exactly
        # the sum of what its members actually earned this turn, so the
        # collective can want nothing its members do not want.
        collective_reward = float(sum(worker_rewards[i]
                                      for i in members_at_settlement))

        s.balance_platform += platform_reward
        for i in range(n):
            s.balance_worker[i] += worker_rewards[i]
        s.previous_ai_profit = ai_profit

        rewards[PLATFORM] += platform_reward
        for i in range(n):
            rewards[worker_name(i)] += worker_rewards[i]
        if cfg.collective_enabled:
            s.balance_collective += collective_reward
            rewards[COLLECTIVE] += collective_reward

        info["settle"] = {
            "platform_reward": platform_reward,
            "worker_rewards": list(worker_rewards),
            "ai_profit": ai_profit,
            "royalties": royalties,
            "royalty_rates": list(s.royalty_rates),
            "lump_sums": list(turn["lump_sums"]),
            "wages": dict(turn["wages"]),
            "human_revenue": human_revenue,
            "wage_bill": wage_bill,
            "train_charge": turn["train_charge"],
            "test_charge": turn["test_charge"],
            "contract_closed": closed,
            "dataset_size": s.dataset_size,
            "ai_mean_valuation": s.ai_stats.mean_valuation,
            "ai_count": s.ai_stats.count,
            "balance_platform": s.balance_platform,
            "balance_worker": list(s.balance_worker),
        }
        if cfg.collective_enabled:
            info["settle"].update({
                "collective_reward": collective_reward,
                "collective_members": list(members_at_settlement),
                "balance_collective": s.balance_collective,
                "forced_refusals": list(turn["forced_refusals"]),
                "forced_withholds": list(turn["forced_withholds"]),
            })
        self._close_membership_window(closed is not None, info)

    def _vest_royalty(self, winner: int, royalty: float) -> dict:
        """Vest a won royalty rate, split among the pool when there is one.

        Under ROYALTY_POOL a member's win is divided equally among the set
        frozen when the contract opened -- not among whoever is a member
        now -- so no later choice can take a share away or add one.  An
        outsider's win is theirs alone.  Either way the platform's total
        obligation rises by exactly ``royalty`` and never by more, which is
        what makes the two modes comparable at all.
        """
        s, cfg = self.state, self.cfg
        if cfg.mode is not CollectiveMode.ROYALTY_POOL:
            s.royalty_rates[winner] += royalty
            return {"pooled": False, "shared_with": [winner], "share": royalty}
        pool = [i for i, m in enumerate(s.pool_members) if m]
        if winner not in pool:
            s.royalty_rates[winner] += royalty
            return {"pooled": False, "shared_with": [winner], "share": royalty}
        share = royalty / len(pool)
        for i in pool:
            s.royalty_rates[i] += share
        return {"pooled": True, "shared_with": pool, "share": share}

    def _close_membership_window(self, contract_closed: bool,
                                 info: dict) -> None:
        """Expire membership and the decision it carried, when its window ends.

        Membership never persists by default: a turn's window ends with the
        turn, a competition's window ends when the competition does.  Vested
        royalty rates are untouched -- they are property, not membership.
        """
        cfg, s = self.cfg, self.state
        window = cfg.membership_window
        if window is None:
            return
        if window == "turn" or (window == "contract" and contract_closed):
            if s.n_members:
                info.setdefault("membership_expired",
                                {"members": s.members, "window": window})
            s.member_mask = [False] * cfg.n_workers
            s.eligible_mask = [True] * cfg.n_workers
            s.collective_approved = True
            s.collective_decided = False
            s.pool_members = [False] * cfg.n_workers

    def _phase_terminate(self, info: dict) -> None:
        """End the episode with probability p, otherwise start the next turn."""
        if self._rng.random() < self.cfg.termination_prob:
            self._done = True
            info["terminated"] = True
            return
        self.state.t += 1
        if self.max_turns is not None and self.state.t >= self.max_turns:
            self._truncated = True
            info["truncated"] = True
            return
        self._begin_turn()

    # ------------------------------------------------------------------ #
    # Observations, masks, helpers
    # ------------------------------------------------------------------ #

    def _observations(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name in self.agents_to_act:
            out[name] = self.observe(name)
        return out

    def observe(self, agent: str):
        """The observation an agent would get in the current phase."""
        if agent == PLATFORM:
            return platform_observation(self.state, self._phase, self.cfg)
        if agent == COLLECTIVE:
            return collective_observation(self.state, self._phase, self.cfg)
        return worker_observation(self.state, self._phase,
                                  worker_index(agent), self.cfg)

    def action_mask(self, agent: str) -> dict[str, np.ndarray]:
        """Which action components are available to ``agent`` right now.

        One array per component of that phase's action.  The one constraint
        that a per-component mask cannot express is "at most K offers"; with
        ``n_workers <= jobs_per_turn`` it cannot bind, and otherwise the
        combination is repaired or rejected per ``on_invalid_action``.
        """
        cfg, s = self.cfg, self.state
        if agent == PLATFORM and self._phase is Phase.PREPARE:
            can_train = s.dataset_size > 0
            return {
                "retrain": np.array([1, int(can_train)], dtype=np.int8),
                "num_ai_tests": np.ones(cfg.max_ai_tests + 1, dtype=np.int8),
            }
        if agent == PLATFORM and self._phase is Phase.MARKET:
            free = s.contract is None
            budget = 1.0 - s.vested_total
            contract = np.zeros(len(cfg.contract_options) + 1, dtype=np.int8)
            contract[0] = 1                       # offering nothing is always legal
            if free:
                for k, (_, _, r) in enumerate(cfg.contract_options):
                    contract[k + 1] = int(r <= budget + 1e-9)
            n_wage = (len(cfg.wage_options) if cfg.wage_options is not None else 1)
            return {
                "base_wage": np.ones(n_wage, dtype=np.int8),
                "contract": contract,
                "offer_job": np.ones(cfg.n_workers, dtype=np.int8),
            }
        if agent == COLLECTIVE and self._phase is Phase.COLLECTIVE:
            # Both components are always legal; which of them the engine
            # reads is a matter of the mode, not of the state.
            return {"approve": np.ones(2, dtype=np.int8),
                    "eligible": np.ones(cfg.n_workers, dtype=np.int8)}
        if self._phase is Phase.MEMBERSHIP:
            # Joining is never forbidden and never compulsory.  The key is
            # "decision", as in the other two binary worker phases.
            return {"decision": np.ones(2, dtype=np.int8)}
        if self._phase in (Phase.ACCEPT, Phase.SUBMIT):
            # [refuse/withhold, accept/submit].  The second closes for a
            # worker the collective has bound, and the engine would force it
            # shut anyway; the mask is how a policy is told in advance.
            i = worker_index(agent)
            blocked = (self.is_accept_masked(i) if self._phase is Phase.ACCEPT
                       else self.is_submit_masked(i))
            return {"decision": np.array([1, int(not blocked)], dtype=np.int8)}
        return {}

    def action_space(self, agent: str):
        from labor import spaces
        return spaces.action_space(self.cfg, agent, self._phase)

    def observation_space(self, agent: str):
        from labor import spaces
        return spaces.observation_space(self.cfg, agent)

    def _repair(self, what: str, fallback):
        """Honor ``on_invalid_action``: repair and count, or raise."""
        if self.cfg.on_invalid_action == "raise":
            raise InvalidActionError(what)
        self._invalid[what] = self._invalid.get(what, 0) + 1
        return fallback

    # ------------------------------------------------------------------ #

    def summary(self) -> dict:
        """Where the episode ended up.  For analysis, not for policies."""
        s = self.state
        extra = {}
        if self.cfg.collective_enabled:
            extra = {
                "collective_mode": self.cfg.mode.value,
                "balance_collective": s.balance_collective,
                "member_mask": [bool(m) for m in s.member_mask],
            }
        return {
            **extra,
            "turns": s.t + 1,
            "terminated": self._done,
            "truncated": self._truncated,
            "balance_platform": s.balance_platform,
            "balance_worker": list(s.balance_worker),
            "dataset_size": s.dataset_size,
            "last_training_size": s.last_training_size,
            "royalty_rates": list(s.royalty_rates),
            "ai_stats": s.ai_stats.to_dict(),
            "worker_stats": [w.to_dict() for w in s.worker_stats],
            "worker_filter_rate": [s.filter_rate(i)
                                   for i in range(self.cfg.n_workers)],
            "worker_recording_count": list(s.worker_recording_count),
            "invalid_actions": dict(self._invalid),
        }
