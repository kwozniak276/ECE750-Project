"""Static configuration of the labor-replacing game.

Every agent knows this; it is public, fixed for an episode, and nothing here
is a policy input that changes over time.  The defaults are a playable,
self-consistent setting rather than a claim about any real labor market --
the document prescribes no numerical values.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum

#: Payment modes.  FIXED pays the base wage; COMMISSION pays base wage times
#: the realized valuation of the work.
FIXED = "FIXED"
COMMISSION = "COMMISSION"
PAYMENT_MODES = (FIXED, COMMISSION)


class CollectiveMode(str, Enum):
    """The one collective mechanism a run may use.  Never two at once.

    The four mechanisms are independent experiments, not components of a
    design: combining them would make it impossible to say which one did
    anything.  ``NONE`` is the baseline and reproduces the game exactly as
    it is without a collective.
    """

    NONE = "NONE"
    #: One competition.  The collective can forbid its members to submit.
    DATA_STRIKE = "DATA_STRIKE"
    #: One competition.  The collective picks which members may compete.
    COORDINATED_ENTRY = "COORDINATED_ENTRY"
    #: One competition.  No decision: a royalty won by a member is split.
    ROYALTY_POOL = "ROYALTY_POOL"
    #: One timestep.  The collective can forbid its members to take a job.
    WAGE_STRIKE = "WAGE_STRIKE"

    def __str__(self) -> str:       # so f-strings and logs read as the name
        return self.value


#: Modes whose membership window is one competition rather than one turn.
CONTRACT_WINDOW_MODES = (
    CollectiveMode.DATA_STRIKE,
    CollectiveMode.COORDINATED_ENTRY,
    CollectiveMode.ROYALTY_POOL,
)
#: Modes in which the collective agent has an action to choose.
DISCRETIONARY_MODES = (
    CollectiveMode.DATA_STRIKE,
    CollectiveMode.COORDINATED_ENTRY,
    CollectiveMode.WAGE_STRIKE,
)
#: Fixed order of the mode one-hot in every observation encoding.
COLLECTIVE_MODES = tuple(m.value for m in CollectiveMode)


@dataclass(frozen=True)
class GameConfig:
    """Rules of the game, known to every agent.

    Attributes mirror ``GameConfig`` in the specification.  Three additions
    are implementation conveniences and are flagged as such below.
    """

    # --- population and demand -------------------------------------------
    n_workers: int = 4                      # N
    jobs_per_turn: int = 4                  # K customer jobs each turn

    # --- prices and costs -------------------------------------------------
    gross_revenue: float = 100.0            # b_g > 0, revenue per unit valuation
    min_wage: float = 0.0                   # b_min >= 0, floor on the BASE wage
    worker_cost: float = 20.0               # c_w >= 0, worker's cost per job
    ai_cost: float = 6.0                    # c_AI >= 0, platform's cost per AI job
    train_cost_per_sample: float = 2.0      # c_train >= 0, charged per recording
    payment_mode: str = COMMISSION

    # --- competitive recording contracts ----------------------------------
    contract_duration: int = 10
    max_ai_tests: int = 0
    recording_options: tuple[int, ...] = (3, 5, 10)        # q, in [1, duration]
    lump_sum_options: tuple[float, ...] = (0.0, 25.0, 50.0, 100.0, 200.0)  # L
    royalty_options: tuple[float, ...] = (0.0, 0.02, 0.05)     # r

    # --- horizon and discounting ------------------------------------------
    termination_prob: float = 0.02          # p in (0, 1]
    gamma_platform: float = 1.0             # in [0, 1]
    gamma_worker: float = 1.0               # in [0, 1]

    # --- bookkeeping -------------------------------------------------------
    initial_worker_eval_count: int = 3      # preliminary samples per worker

    # --- action-space shaping (implementation, not game rules) -------------
    #: Discrete wage grid.  ``None`` gives a continuous wage in
    #: ``[min_wage, max_wage]``.  The document leaves this to the RL
    #: implementation; a grid makes the whole platform action MultiDiscrete.
    wage_options: tuple[float, ...] | None = (
        0.0, 22.0, 25.0, 27.0, 30.0, 33.0, 36.0, 42.0, 50.0,
    )
    #: Upper bound of the continuous wage action.  Ignored when a grid is set.
    max_wage: float = 200.0
    #: What to do when a policy emits an action the rules forbid (more than K
    #: offers, a contract while one is open, a royalty that breaks the budget).
    #: ``"clip"`` repairs it and counts it in ``info``; ``"raise"`` errors.
    on_invalid_action: str = "clip"
    #: The specification's PlatformObservation does not list worker filter
    #: rates or recording counts.  Off by default to match it; the values are
    #: always available in ``info`` for analysis.
    platform_sees_filter_rates: bool = False

    # --- voluntary collective action ---------------------------------------
    #: Which single collective mechanism this run uses.  See
    #: :class:`CollectiveMode`.  Exactly one, never a combination.
    collective_mode: str = CollectiveMode.NONE.value
    #: Whether the platform observes the membership mask once the membership
    #: phase of the turn has resolved.  Membership is a public act, so this
    #: is on by default; turning it off makes the collective invisible.
    platform_sees_membership: bool = True

    def __post_init__(self) -> None:
        # Accept the enum as well as the string, and store the string, so
        # that ``to_dict`` round-trips through JSON without a custom encoder.
        if isinstance(self.collective_mode, CollectiveMode):
            object.__setattr__(self, "collective_mode", self.collective_mode.value)
        self.validate()

    # ------------------------------------------------------------------ #

    def validate(self) -> None:
        if self.n_workers < 1:
            raise ValueError("n_workers must be >= 1")
        if self.jobs_per_turn < 1:
            raise ValueError("jobs_per_turn must be >= 1")
        if self.gross_revenue <= 0:
            raise ValueError("gross_revenue must be > 0")
        for name in ("min_wage", "worker_cost", "ai_cost", "train_cost_per_sample"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        if self.payment_mode not in PAYMENT_MODES:
            raise ValueError(f"payment_mode must be one of {PAYMENT_MODES}")
        if not 0.0 < self.termination_prob <= 1.0:
            raise ValueError("termination_prob must lie in (0, 1]")
        for name in ("gamma_platform", "gamma_worker"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1]")
        if self.contract_duration < 1:
            raise ValueError("contract_duration must be >= 1")
        if self.max_ai_tests < 0:
            raise ValueError("max_ai_tests must be >= 0")
        if not self.recording_options:
            raise ValueError("recording_options must not be empty")
        for q in self.recording_options:
            if not 1 <= q <= self.contract_duration:
                raise ValueError(
                    f"recording requirement {q} outside [1, {self.contract_duration}]"
                )
        if not self.lump_sum_options:
            raise ValueError("lump_sum_options must not be empty")
        if not self.royalty_options:
            raise ValueError("royalty_options must not be empty")
        for r in self.royalty_options:
            if not 0.0 <= r <= 1.0:
                raise ValueError(f"royalty rate {r} outside [0, 1]")
        if self.wage_options is not None:
            if not self.wage_options:
                raise ValueError("wage_options must not be empty when given")
            if min(self.wage_options) < self.min_wage:
                raise ValueError("every wage option must be >= min_wage")
        elif self.max_wage < self.min_wage:
            raise ValueError("max_wage must be >= min_wage")
        if self.on_invalid_action not in ("clip", "raise"):
            raise ValueError("on_invalid_action must be 'clip' or 'raise'")
        if self.initial_worker_eval_count < 0:
            raise ValueError("initial_worker_eval_count must be >= 0")
        try:
            CollectiveMode(self.collective_mode)
        except ValueError:
            raise ValueError(
                f"collective_mode must be one of {COLLECTIVE_MODES}"
            ) from None

    # ------------------------------------------------------------------ #

    @property
    def mode(self) -> CollectiveMode:
        """``collective_mode`` as the enum, whichever way it was given."""
        return CollectiveMode(self.collective_mode)

    @property
    def collective_enabled(self) -> bool:
        return self.mode is not CollectiveMode.NONE

    @property
    def collective_decides(self) -> bool:
        """Whether the collective agent has an action to choose at all.

        False under ``NONE`` and under ``ROYALTY_POOL``, where membership
        alone does the work and there is nothing to be trained.
        """
        return self.mode in DISCRETIONARY_MODES

    @property
    def membership_window(self) -> str | None:
        """``"turn"``, ``"contract"``, or ``None`` when nobody is ever asked."""
        if self.mode is CollectiveMode.WAGE_STRIKE:
            return "turn"
        if self.mode in CONTRACT_WINDOW_MODES:
            return "contract"
        return None

    @property
    def contract_options(self) -> tuple[tuple[int, float, float], ...]:
        """Every (q, L, r) the platform may offer, in a fixed order.

        Action index 0 in the market phase means "no new contract"; index
        ``k + 1`` means ``contract_options[k]``.
        """
        return tuple(
            (q, L, r)
            for q in self.recording_options
            for L in self.lump_sum_options
            for r in self.royalty_options
        )

    @property
    def effective_discount_platform(self) -> float:
        """gamma * (1 - p): discounting and the hazard of termination."""
        return self.gamma_platform * (1.0 - self.termination_prob)

    @property
    def effective_discount_worker(self) -> float:
        return self.gamma_worker * (1.0 - self.termination_prob)

    @property
    def expected_turns(self) -> float:
        return 1.0 / self.termination_prob

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "GameConfig":
        fields = cls.__dataclass_fields__
        kw = {k: v for k, v in d.items() if k in fields}
        for k in ("recording_options", "lump_sum_options", "royalty_options",
                  "wage_options"):
            if kw.get(k) is not None:
                kw[k] = tuple(kw[k])
        return cls(**kw)
