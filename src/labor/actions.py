"""Phases, agent names and the six actions agents can take.

Each phase is a separate policy call with a fresh observation, never one
simultaneous joint action.  Within a phase the agents that act do so
simultaneously and without seeing each other's choice.

Every action is a small dataclass, so a hand-written heuristic policy can say
what it means.  ``from_array`` on each class decodes the flat encoding that
``labor.spaces`` advertises, so a learned policy can emit vectors instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Sequence

import numpy as np

PLATFORM = "platform"
#: The single collective agent.  Present only when a collective mode is on.
COLLECTIVE = "collective"


def worker_name(i: int) -> str:
    return f"worker_{i}"


def worker_index(name: str) -> int:
    if not name.startswith("worker_"):
        raise ValueError(f"not a worker agent name: {name!r}")
    return int(name.split("_", 1)[1])


class Phase(IntEnum):
    """The eight phases of a turn.

    Agents are only ever asked to act in the first six, and only some of
    those ask anyone: a phase with nobody to ask is resolved by the simulator
    without a policy call.  Under ``CollectiveMode.NONE`` the two collective
    phases never have anyone to ask, so the turn is the six-phase turn the
    game had before collective action existed.
    """

    PREPARE = 0        # platform: retrain, test the AI
    MARKET = 1         # platform: wage, contract, offers
    MEMBERSHIP = 2     # workers: join the collective for this window, or not
    COLLECTIVE = 3     # the collective: the one decision its mode gives it
    ACCEPT = 4         # offered workers: accept or refuse; then work happens
    SUBMIT = 5         # workers who worked: submit the recording or withhold
    SETTLE = 6         # simulator: contracts, payments, balances
    TERMINATE = 7      # simulator: end the episode with probability p


#: Phases in which a policy may be consulted.
DECISION_PHASES = (Phase.PREPARE, Phase.MARKET, Phase.MEMBERSHIP,
                   Phase.COLLECTIVE, Phase.ACCEPT, Phase.SUBMIT)


@dataclass(frozen=True)
class PlatformPrepareAction:
    """Retrain the AI on everything bought so far, and test it."""

    retrain: bool = False
    num_ai_tests: int = 0

    @classmethod
    def from_array(cls, a: Sequence[int]) -> "PlatformPrepareAction":
        a = np.asarray(a).ravel()
        return cls(retrain=bool(a[0]), num_ai_tests=int(a[1]))

    def to_array(self) -> np.ndarray:
        return np.array([int(self.retrain), int(self.num_ai_tests)], dtype=np.int64)


@dataclass(frozen=True)
class PlatformMarketAction:
    """Set the wage, optionally open a competition, and offer jobs.

    ``new_contract`` is ``None`` or a ``(q, L, r)`` drawn from the configured
    discrete options.  ``offer_job`` has one flag per worker and at most
    ``jobs_per_turn`` of them may be set.
    """

    base_wage: float
    new_contract: tuple[int, float, float] | None = None
    offer_job: tuple[bool, ...] = ()

    @classmethod
    def from_array(cls, a: Sequence, cfg) -> "PlatformMarketAction":
        """Decode ``[wage_or_index, contract_index, offer_0 ... offer_{N-1}]``.

        With ``cfg.wage_options`` set the first entry is an index into that
        grid; otherwise it is the wage itself.
        """
        a = np.asarray(a).ravel()
        if cfg.wage_options is not None:
            wage = float(cfg.wage_options[int(a[0])])
        else:
            wage = float(a[0])
        k = int(a[1])
        contract = None if k == 0 else cfg.contract_options[k - 1]
        offers = tuple(bool(x) for x in a[2:2 + cfg.n_workers])
        return cls(base_wage=wage, new_contract=contract, offer_job=offers)

    def to_array(self, cfg) -> np.ndarray:
        if cfg.wage_options is not None:
            first = float(np.argmin([abs(w - self.base_wage)
                                     for w in cfg.wage_options]))
        else:
            first = float(self.base_wage)
        if self.new_contract is None:
            k = 0.0
        else:
            k = float(cfg.contract_options.index(tuple(self.new_contract)) + 1)
        offers = list(self.offer_job) + [False] * (cfg.n_workers - len(self.offer_job))
        return np.array([first, k] + [float(b) for b in offers[:cfg.n_workers]],
                        dtype=np.float64)


@dataclass(frozen=True)
class WorkerAcceptAction:
    """Take the offered job, or refuse it and earn nothing this turn."""

    accept: bool = False

    @classmethod
    def from_array(cls, a) -> "WorkerAcceptAction":
        return cls(accept=bool(np.asarray(a).ravel()[0]))

    def to_array(self) -> np.ndarray:
        return np.array([int(self.accept)], dtype=np.int64)


@dataclass(frozen=True)
class WorkerSubmitAction:
    """Hand the recording of the job just done to the platform, or keep it."""

    submit: bool = False

    @classmethod
    def from_array(cls, a) -> "WorkerSubmitAction":
        return cls(submit=bool(np.asarray(a).ravel()[0]))

    def to_array(self) -> np.ndarray:
        return np.array([int(self.submit)], dtype=np.int64)


@dataclass(frozen=True)
class WorkerMembershipAction:
    """Join the collective for the coming window, or stay out of it.

    The choice is the worker's alone and binds only for that window: there
    are no fees, no exclusion, and no way for anyone else to enrol them.
    """

    join: bool = False

    @classmethod
    def from_array(cls, a) -> "WorkerMembershipAction":
        return cls(join=bool(np.asarray(a).ravel()[0]))

    def to_array(self) -> np.ndarray:
        return np.array([int(self.join)], dtype=np.int64)


@dataclass(frozen=True)
class CollectiveAction:
    """The collective's single decision, whichever its mode asks for.

    ``approve`` is read under DATA_STRIKE and WAGE_STRIKE, where ``False``
    withholds the delegated authority -- no submissions, no job acceptances
    -- from every member for the window.  ``eligible`` is read under
    COORDINATED_ENTRY and names the members allowed to compete.  The fields
    the mode does not read are ignored, so the encoding is one fixed-size
    vector for every mode.  ROYALTY_POOL reads neither: it has no decision.
    """

    approve: bool = True
    eligible: tuple[bool, ...] = ()

    @classmethod
    def from_array(cls, a, cfg=None) -> "CollectiveAction":
        """Decode ``[approve, eligible_0 ... eligible_{N-1}]``."""
        a = np.asarray(a).ravel()
        approve = bool(a[0]) if a.size else True
        eligible = tuple(bool(x) for x in a[1:])
        if cfg is not None:
            eligible = (eligible + (False,) * cfg.n_workers)[:cfg.n_workers]
        return cls(approve=approve, eligible=eligible)

    def to_array(self, cfg=None) -> np.ndarray:
        eligible = list(self.eligible)
        if cfg is not None:
            eligible = (eligible + [False] * cfg.n_workers)[:cfg.n_workers]
        return np.array([int(self.approve)] + [int(b) for b in eligible],
                        dtype=np.int64)


#: Which action class belongs to which phase.
ACTION_CLASS = {
    Phase.PREPARE: PlatformPrepareAction,
    Phase.MARKET: PlatformMarketAction,
    Phase.MEMBERSHIP: WorkerMembershipAction,
    Phase.COLLECTIVE: CollectiveAction,
    Phase.ACCEPT: WorkerAcceptAction,
    Phase.SUBMIT: WorkerSubmitAction,
}


def coerce_action(phase: Phase, raw, cfg):
    """Accept either a dataclass action or the flat array encoding."""
    klass = ACTION_CLASS[phase]
    if isinstance(raw, klass):
        return raw
    if isinstance(raw, dict):
        if phase is Phase.MARKET and "contract" in raw:
            # The gymnasium Dict action space, as advertised by labor.spaces.
            k = int(np.asarray(raw["contract"]).ravel()[0])
            return klass(
                base_wage=float(np.asarray(raw["base_wage"]).ravel()[0]),
                new_contract=None if k == 0 else cfg.contract_options[k - 1],
                offer_job=tuple(bool(x) for x in np.asarray(raw["offer_job"]).ravel()),
            )
        return klass(**raw)
    if phase is Phase.MARKET:
        return klass.from_array(raw, cfg)
    if phase is Phase.COLLECTIVE:
        return klass.from_array(raw, cfg)
    simple = (Phase.ACCEPT, Phase.SUBMIT, Phase.MEMBERSHIP)
    if phase in simple and isinstance(raw, (bool, np.bool_)):
        return klass(bool(raw))
    if phase in simple and isinstance(raw, (int, np.integer)):
        return klass(bool(raw))
    return klass.from_array(raw)
