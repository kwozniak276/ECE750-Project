"""Environment-owned state of one game.

Nothing here is an agent's view.  Observations are derived from this in
``labor.observations``; what each agent is and is not allowed to see is
decided there, not here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from labor.config import CollectiveMode


@dataclass
class RunningStats:
    """Mean valuation over every job a producer has been evaluated on.

    ``count == 0`` marks an unknown mean, and the mean reads as zero, as the
    specification's defaults require.  Updated incrementally: no work history
    is retained.
    """

    count: int = 0
    mean_valuation: float = 0.0

    def update(self, valuation: float) -> None:
        self.count += 1
        self.mean_valuation += (float(valuation) - self.mean_valuation) / self.count

    def reset(self) -> None:
        """Forget everything.  Used when the AI model is replaced."""
        self.count = 0
        self.mean_valuation = 0.0

    @property
    def known(self) -> bool:
        return self.count > 0

    def to_dict(self) -> dict:
        return {"count": self.count, "mean_valuation": self.mean_valuation}


@dataclass
class ContractState:
    """One open competitive recording contract.

    Terms are immutable once opened.  ``progress`` is private to the platform.
    """

    required: int                 # q valid recordings to win
    lump_sum: float               # L paid to the winner
    royalty: float                # r vested permanently in the winner
    remaining_turns: int
    progress: list[int] = field(default_factory=list)

    @property
    def terms(self) -> tuple[int, float, float]:
        return (self.required, self.lump_sum, self.royalty)

    def to_dict(self) -> dict:
        return {
            "required": self.required,
            "lump_sum": self.lump_sum,
            "royalty": self.royalty,
            "remaining_turns": self.remaining_turns,
            "progress": list(self.progress),
        }


@dataclass
class GameState:
    """Everything the simulator knows.

    ``dataset`` holds ``(job, output, trace)`` triples: only submitted
    recordings that passed the public filter ever enter it.
    """

    t: int = 0
    worker_stats: list[RunningStats] = field(default_factory=list)
    worker_recording_count: list[int] = field(default_factory=list)
    #: valid recordings produced / all recordings produced, withheld included
    worker_valid_count: list[float] = field(default_factory=list)
    worker_produced_count: list[float] = field(default_factory=list)
    ai_stats: RunningStats = field(default_factory=RunningStats)
    dataset: list[tuple[Any, Any, Any]] = field(default_factory=list)
    model: Any = None
    last_training_size: int = 0
    contract: ContractState | None = None
    royalty_rates: list[float] = field(default_factory=list)
    previous_ai_profit: float = 0.0
    balance_platform: float = 0.0
    balance_worker: list[float] = field(default_factory=list)
    balance_collective: float = 0.0

    # --- collective action --------------------------------------------------
    #: Who is in the collective for the window that is currently open.  All
    #: False under ``CollectiveMode.NONE``, and all False between windows.
    member_mask: list[bool] = field(default_factory=list)
    #: The last membership the platform was shown, retained between windows
    #: so that it can inform a later market decision.  ``None`` until the
    #: first membership phase has resolved.
    observed_member_mask: list[bool] | None = None
    #: The collective's approval decision for the open window.  True means
    #: the delegated authority is not being exercised: members decide for
    #: themselves, exactly as they would without a collective.
    collective_approved: bool = True
    #: Which members may compete, under COORDINATED_ENTRY.  All True means
    #: no restriction.
    eligible_mask: list[bool] = field(default_factory=list)
    #: Whether the collective has already decided for the open window.
    collective_decided: bool = False
    #: The member set frozen at contract opening, which is what a pooled
    #: royalty is divided among.  Never revised afterwards.
    pool_members: list[bool] = field(default_factory=list)

    # Set during a turn by the market phase.  Not agent state.
    contract_opened_this_turn: bool = False

    # Set during a turn, cleared at settlement.  Not agent state.
    base_wage: float = 0.0
    offers: list[bool] = field(default_factory=list)
    accepted: list[bool] = field(default_factory=list)
    worked: list[bool] = field(default_factory=list)
    last_valuation: list[float] = field(default_factory=list)
    last_filter_pass: list[bool] = field(default_factory=list)

    @property
    def dataset_size(self) -> int:
        return len(self.dataset)

    @property
    def vested_total(self) -> float:
        return float(sum(self.royalty_rates))

    @property
    def members(self) -> list[int]:
        """Indices of the workers currently in the collective."""
        return [i for i, m in enumerate(self.member_mask) if m]

    @property
    def n_members(self) -> int:
        return int(sum(1 for m in self.member_mask if m))

    def filter_rate(self, i: int) -> float:
        """Share of this worker's recordings that pass the filter.

        Zero produced recordings reads as zero, matching the unknown-mean
        convention for running statistics.
        """
        produced = self.worker_produced_count[i]
        if produced <= 0:
            return 0.0
        return float(self.worker_valid_count[i] / produced)

    def record_production(self, i: int, passed: bool) -> None:
        self.worker_produced_count[i] += 1
        if passed:
            self.worker_valid_count[i] += 1

    def snapshot(self) -> dict:
        """A JSON-safe copy, for logging and analysis."""
        return {
            "t": self.t,
            "worker_stats": [s.to_dict() for s in self.worker_stats],
            "worker_recording_count": list(self.worker_recording_count),
            "worker_filter_rate": [self.filter_rate(i)
                                   for i in range(len(self.worker_stats))],
            "ai_stats": self.ai_stats.to_dict(),
            "dataset_size": self.dataset_size,
            "last_training_size": self.last_training_size,
            "contract": None if self.contract is None else self.contract.to_dict(),
            "royalty_rates": list(self.royalty_rates),
            "previous_ai_profit": self.previous_ai_profit,
            "balance_platform": self.balance_platform,
            "balance_worker": list(self.balance_worker),
            "balance_collective": self.balance_collective,
            "member_mask": [bool(m) for m in self.member_mask],
            "collective_approved": bool(self.collective_approved),
            "eligible_mask": [bool(e) for e in self.eligible_mask],
            "pool_members": [bool(m) for m in self.pool_members],
        }


# ---------------------------------------------------------------------- #
# What the collective's standing decision forbids
# ---------------------------------------------------------------------- #
#
# These two predicates are the whole of the enforcement.  The engine calls
# them before it believes any worker action, and ``action_mask`` reports
# them, so a policy can see the constraint but can never evade it.  A worker
# who is not a member is never masked by anything the collective decided.

def accept_masked(state: GameState, cfg, i: int) -> bool:
    """True when worker ``i`` will be forced to refuse the job on offer."""
    if cfg.mode is not CollectiveMode.WAGE_STRIKE:
        return False
    if not (state.member_mask and state.member_mask[i]):
        return False
    return not state.collective_approved


def submit_masked(state: GameState, cfg, i: int) -> bool:
    """True when worker ``i`` will be forced to withhold the recording."""
    mode = cfg.mode
    if not (state.member_mask and state.member_mask[i]):
        return False
    if mode is CollectiveMode.DATA_STRIKE:
        return not state.collective_approved
    if mode is CollectiveMode.COORDINATED_ENTRY:
        if not state.eligible_mask:
            return False
        return not state.eligible_mask[i]
    return False
