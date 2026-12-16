"""What each agent is allowed to see.

The platform sees aggregate statistics, the dataset's size, the contract in
full including every worker's progress, and nothing about how the valuations
were produced.  A worker sees the public terms and its own history, and never
a competitor's progress, another worker's royalty, the AI's statistics, the
model, or the dataset.

Neither side is given an oracle for the value of training data or for how
good the AI will become.  Balances are bookkeeping and are deliberately kept
out of both observations.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from labor.actions import Phase
from labor.config import COLLECTIVE_MODES, CollectiveMode
from labor.state import GameState, RunningStats, accept_masked, submit_masked


def _contract_vector(contract) -> list[float]:
    """``[active, q, L, r, remaining_turns]``; zeros when none is open."""
    if contract is None:
        return [0.0, 0.0, 0.0, 0.0, 0.0]
    return [1.0, float(contract.required), float(contract.lump_sum),
            float(contract.royalty), float(contract.remaining_turns)]


def _mode_one_hot(mode) -> list[float]:
    """The collective mode, in the fixed order of ``COLLECTIVE_MODES``."""
    value = CollectiveMode(mode).value
    return [1.0 if value == m else 0.0 for m in COLLECTIVE_MODES]


#: Names of the worker observation vector's entries, in order.  The encoding
#: lives here, so the labels do too; ``labor.spaces`` re-exports them.
WORKER_OBSERVATION_LABELS = [
    "t", "previous_ai_profit", "base_wage", "job_offered",
    "own_count", "own_mean_valuation", "own_filter_rate",
    "own_recording_count", "own_royalty_rate",
    "contract_active", "contract_required", "contract_lump_sum",
    "contract_royalty", "contract_remaining_turns", "own_progress",
    "outcome_known", "current_valuation", "filter_pass",
    "is_member", "collective_approved", "is_eligible",
    "accept_masked", "submit_masked",
] + [f"mode_{m}" for m in COLLECTIVE_MODES]
WORKER_OBSERVATION_WIDTH = len(WORKER_OBSERVATION_LABELS)


def collective_observation_labels(cfg) -> list[str]:
    """Names of the collective observation vector's entries, in order."""
    out = ["t", "previous_ai_profit", "base_wage", "n_members",
           "contract_active", "contract_required", "contract_lump_sum",
           "contract_royalty", "contract_remaining_turns"]
    out += [f"member_{i}" for i in range(cfg.n_workers)]
    for i in range(cfg.n_workers):
        out += [f"w{i}_{label}" for label in WORKER_OBSERVATION_LABELS]
    out += [f"mode_{m}" for m in COLLECTIVE_MODES]
    return out


@dataclass
class PlatformObservation:
    """The platform's view before it acts."""

    t: int
    phase: Phase
    worker_stats: list[RunningStats]
    ai_stats: RunningStats
    dataset_size: int
    last_training_size: int
    royalty_rates: list[float]
    previous_ai_profit: float
    contract: dict | None               # full contract state, progress included
    #: Only populated when ``platform_sees_filter_rates`` is on.
    worker_filter_rate: list[float] | None = None
    worker_recording_count: list[int] | None = None
    #: Who joined the collective, as last seen.  ``None`` under
    #: ``CollectiveMode.NONE``, when ``platform_sees_membership`` is off, and
    #: before the turn's first membership phase has resolved.  Membership is
    #: a public act, so this is not private information; the platform simply
    #: cannot see it before it happens, which is why it acts first.
    member_mask: list[bool] | None = None
    #: Whether this run shows the platform membership at all.  It fixes the
    #: width of the encoded vector, which must not depend on what happened.
    membership_visible: bool = False

    @property
    def n_workers(self) -> int:
        return len(self.worker_stats)

    def to_array(self) -> np.ndarray:
        """Flat encoding; see ``labor.spaces.platform_observation_space``."""
        progress = (self.contract or {}).get("progress") or [0] * self.n_workers
        v: list[float] = [
            float(self.t),
            float(self.dataset_size),
            float(self.last_training_size),
            float(self.previous_ai_profit),
            float(self.ai_stats.count),
            float(self.ai_stats.mean_valuation),
        ]
        for i, s in enumerate(self.worker_stats):
            v += [float(s.count), float(s.mean_valuation),
                  float(self.royalty_rates[i]), float(progress[i])]
        if self.contract is None:
            v += [0.0, 0.0, 0.0, 0.0, 0.0]
        else:
            v += [1.0, float(self.contract["required"]),
                  float(self.contract["lump_sum"]), float(self.contract["royalty"]),
                  float(self.contract["remaining_turns"])]
        if self.worker_filter_rate is not None:
            for i in range(self.n_workers):
                v += [float(self.worker_filter_rate[i]),
                      float(self.worker_recording_count[i])]
        if self.membership_visible:
            known = self.member_mask is not None
            v += [float(known)]
            for i in range(self.n_workers):
                v += [float(bool(self.member_mask[i])) if known else 0.0]
        return np.asarray(v, dtype=np.float32)


@dataclass
class WorkerObservation:
    """One worker's view before it acts.

    ``current_valuation`` and ``filter_pass`` are meaningful only in the
    submission phase, where the worker already knows what it produced and
    whether the public filter accepts it.  ``outcome_known`` says so.
    """

    t: int
    phase: Phase
    index: int
    own_stats: RunningStats
    own_filter_rate: float
    own_recording_count: int
    own_royalty_rate: float
    previous_ai_profit: float
    base_wage: float
    job_offered: bool
    contract: tuple[int, float, float] | None   # public terms (q, L, r)
    remaining_turns: int
    own_progress: int
    current_valuation: float = 0.0
    filter_pass: bool = False
    outcome_known: bool = False

    # --- collective action --------------------------------------------------
    #: Which mechanism is in play this run; constant for the episode, and
    #: one-hot encoded so a network need not be told it is categorical.
    collective_mode: str = CollectiveMode.NONE.value
    #: Whether this worker is in the collective for the window now open.
    is_member: bool = False
    #: The collective's standing decision, as it bears on this worker.
    #: ``collective_approved`` is False only when a strike is on;
    #: ``is_eligible`` is False only when COORDINATED_ENTRY has left this
    #: member out.  Both read permissively for a non-member, who is never
    #: bound by either.
    collective_approved: bool = True
    is_eligible: bool = True
    #: What the engine will actually allow this worker to do, whatever it
    #: asks for.  The same thing ``LaborGame.action_mask`` reports.
    accept_masked: bool = False
    submit_masked: bool = False

    def to_array(self) -> np.ndarray:
        """Flat encoding; see ``labor.spaces.worker_observation_space``."""
        if self.contract is None:
            c = [0.0, 0.0, 0.0, 0.0]
        else:
            q, L, r = self.contract
            c = [1.0, float(q), float(L), float(r)]
        return np.asarray(
            [
                float(self.t),
                float(self.previous_ai_profit),
                float(self.base_wage),
                float(self.job_offered),
                float(self.own_stats.count),
                float(self.own_stats.mean_valuation),
                float(self.own_filter_rate),
                float(self.own_recording_count),
                float(self.own_royalty_rate),
            ]
            + c
            + [
                float(self.remaining_turns),
                float(self.own_progress),
                float(self.outcome_known),
                float(self.current_valuation),
                float(self.filter_pass),
                float(self.is_member),
                float(self.collective_approved),
                float(self.is_eligible),
                float(self.accept_masked),
                float(self.submit_masked),
            ]
            + _mode_one_hot(self.collective_mode),
            dtype=np.float32,
        )


def platform_observation(state: GameState, phase: Phase, cfg) -> PlatformObservation:
    n = cfg.n_workers
    return PlatformObservation(
        t=state.t,
        phase=phase,
        worker_stats=[RunningStats(s.count, s.mean_valuation)
                      for s in state.worker_stats],
        ai_stats=RunningStats(state.ai_stats.count, state.ai_stats.mean_valuation),
        dataset_size=state.dataset_size,
        last_training_size=state.last_training_size,
        royalty_rates=list(state.royalty_rates),
        previous_ai_profit=state.previous_ai_profit,
        contract=None if state.contract is None else state.contract.to_dict(),
        worker_filter_rate=([state.filter_rate(i) for i in range(n)]
                            if cfg.platform_sees_filter_rates else None),
        worker_recording_count=(list(state.worker_recording_count)
                                if cfg.platform_sees_filter_rates else None),
        membership_visible=bool(cfg.collective_enabled
                                and cfg.platform_sees_membership),
        member_mask=(list(state.observed_member_mask)
                     if (cfg.collective_enabled and cfg.platform_sees_membership
                         and state.observed_member_mask is not None)
                     else None),
    )


def worker_observation(state: GameState, phase: Phase, i: int,
                       cfg) -> WorkerObservation:
    contract = state.contract
    known = phase is Phase.SUBMIT and state.worked[i]
    return WorkerObservation(
        t=state.t,
        phase=phase,
        index=i,
        own_stats=RunningStats(state.worker_stats[i].count,
                               state.worker_stats[i].mean_valuation),
        own_filter_rate=state.filter_rate(i),
        own_recording_count=state.worker_recording_count[i],
        own_royalty_rate=state.royalty_rates[i],
        previous_ai_profit=state.previous_ai_profit,
        base_wage=state.base_wage,
        job_offered=bool(state.offers[i]) if state.offers else False,
        contract=None if contract is None else contract.terms,
        remaining_turns=0 if contract is None else contract.remaining_turns,
        own_progress=0 if contract is None else contract.progress[i],
        current_valuation=state.last_valuation[i] if known else 0.0,
        filter_pass=bool(state.last_filter_pass[i]) if known else False,
        outcome_known=known,
        collective_mode=CollectiveMode(cfg.collective_mode).value,
        is_member=bool(state.member_mask[i]) if state.member_mask else False,
        collective_approved=bool(state.collective_approved),
        is_eligible=(bool(state.eligible_mask[i])
                     if state.eligible_mask else True),
        accept_masked=accept_masked(state, cfg, i),
        submit_masked=submit_masked(state, cfg, i),
    )


@dataclass
class CollectiveObservation:
    """The collective's view: its members' business, and nothing else.

    It sees who joined, the public market terms every worker can see, and
    the economic observation of each of its own members.  It does not see a
    non-member's progress, statistics or royalty rate: delegation gives it
    authority over its members, not sight of everybody.
    """

    t: int
    phase: Phase
    collective_mode: str
    member_mask: list[bool]
    base_wage: float
    previous_ai_profit: float
    contract: tuple[int, float, float] | None     # public terms (q, L, r)
    remaining_turns: int
    #: One entry per worker, ``None`` where that worker is not a member.
    member_obs: list[WorkerObservation | None]

    @property
    def n_workers(self) -> int:
        return len(self.member_mask)

    @property
    def n_members(self) -> int:
        return int(sum(1 for m in self.member_mask if m))

    @property
    def members(self) -> list[int]:
        return [i for i, m in enumerate(self.member_mask) if m]

    def to_array(self) -> np.ndarray:
        """Flat encoding; see ``labor.spaces.collective_observation_size``.

        A non-member's slot is zeros.  The width never changes with how many
        workers joined, which is what a learner needs.
        """
        if self.contract is None:
            c = [0.0, 0.0, 0.0, 0.0]
        else:
            q, L, r = self.contract
            c = [1.0, float(q), float(L), float(r)]
        v: list[float] = [
            float(self.t),
            float(self.previous_ai_profit),
            float(self.base_wage),
            float(self.n_members),
        ] + c + [float(self.remaining_turns)]
        v += [float(bool(m)) for m in self.member_mask]
        for o in self.member_obs:
            if o is None:
                v += [0.0] * WORKER_OBSERVATION_WIDTH
            else:
                v += [float(x) for x in o.to_array()]
        v += _mode_one_hot(self.collective_mode)
        return np.asarray(v, dtype=np.float32)


def collective_observation(state: GameState, phase: Phase,
                           cfg) -> CollectiveObservation:
    contract = state.contract
    member = [bool(m) for m in state.member_mask] or [False] * cfg.n_workers
    return CollectiveObservation(
        t=state.t,
        phase=phase,
        collective_mode=CollectiveMode(cfg.collective_mode).value,
        member_mask=member,
        base_wage=state.base_wage,
        previous_ai_profit=state.previous_ai_profit,
        contract=None if contract is None else contract.terms,
        remaining_turns=0 if contract is None else contract.remaining_turns,
        member_obs=[worker_observation(state, phase, i, cfg) if member[i] else None
                    for i in range(cfg.n_workers)],
    )
