"""Everything a run is: the game it plays, who learns, and how PPO is set.

One dataclass, serialized into every checkpoint and every metrics file, so a
run can be resumed and a number can be traced back to the settings that
produced it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from labor.config import GameConfig

#: The roster the project's baselines are quoted on.
DEFAULT_ROSTER = ("worker_t3", "worker_t4", "worker_t5", "reference")


@dataclass
class TrainConfig:
    """A training run, end to end."""

    run_dir: str = "runs/marl"

    # --- the game ---------------------------------------------------------
    roster: tuple[str, ...] = DEFAULT_ROSTER
    mixing: str = "measured"
    #: ``None`` means "whatever ``CalibratedWorkEnvironment`` defaults to".
    #: The calibration has been rebuilt once already and the answer is not
    #: this package's to hard-code; set these only to pin an old one.
    calibration: str | None = None
    curve: str | None = None
    #: One of ``labor.config.CollectiveMode``.  ``NONE`` is the baseline game.
    collective_mode: str = "NONE"
    #: Overrides applied to ``GameConfig``; everything else is the default.
    game_overrides: dict = field(default_factory=dict)

    # --- who learns -------------------------------------------------------
    #: ``"platform"``, ``"workers"``, ``"all"``, or a comma list of agent names.
    learn: str = "all"
    #: Heuristic to stand in for each agent that is not learning.
    fixed_platform: str = "greedy"
    fixed_worker: str = "myopic"
    share_worker_params: bool = False

    # --- horizon ----------------------------------------------------------
    #: ``"hazard"``: train on the non-terminating game and let
    #: ``gamma = 1 - termination_prob`` do what the hazard does, bootstrapping
    #: at the turn cap.  ``"episodic"``: train on the real stochastic horizon
    #: with ``gamma = 1``.  See the module docstring of :mod:`marl.ppo`.
    horizon_mode: str = "hazard"
    horizon: int = 128
    gamma: float | None = None          # None: derived from horizon_mode
    gae_lambda: float = 0.95

    # --- PPO --------------------------------------------------------------
    updates: int = 400
    episodes_per_update: int = 64
    hidden: tuple[int, ...] = (64, 64)
    lr: float = 3e-4
    clip: float = 0.2
    epochs: int = 4
    minibatches: int = 4
    entropy_coef: float = 0.01
    entropy_coef_final: float | None = None     # linear anneal when set
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float | None = 0.03
    anneal_lr: bool = True

    # --- plumbing ---------------------------------------------------------
    n_workers_proc: int = 10
    seed: int = 0
    checkpoint_every: int = 20
    eval_every: int = 0                 # 0 disables mid-run evaluation
    eval_episodes: int = 200
    torch_threads: int = 4

    # ------------------------------------------------------------------ #

    def game_config(self) -> GameConfig:
        """The ``GameConfig`` the agents are evaluated under (the real game)."""
        kw = dict(self.game_overrides)
        kw.setdefault("n_workers", len(self.roster))
        if "collective_mode" in GameConfig.__dataclass_fields__:
            kw.setdefault("collective_mode", self.collective_mode)
        elif self.collective_mode != "NONE":
            raise ValueError(
                "this labor package has no collective_mode; "
                f"cannot run {self.collective_mode}")
        return GameConfig(**kw)

    def train_game_config(self) -> GameConfig:
        """The ``GameConfig`` rollouts are collected under.

        Identical to :meth:`game_config` except in ``hazard`` mode, where the
        stochastic end of the episode is moved into the discount factor and
        the game itself is run without it.
        """
        cfg = self.game_config()
        if self.horizon_mode != "hazard":
            return cfg
        kw = cfg.to_dict()
        kw["termination_prob"] = 1e-9
        return GameConfig.from_dict(kw)

    def agent_gamma(self, agent: str) -> float:
        """The discount an agent is trained under.

        In ``hazard`` mode the constant termination hazard is folded into the
        discount -- ``GameConfig`` already names the product
        ``effective_discount_platform`` / ``effective_discount_worker`` -- and
        the game is played without sampling termination.  The two are
        identical objectives in expectation, so this is a variance choice and
        not a change of goal.  The platform and the workers get their own
        discounts because the config gives them their own ``gamma``.
        """
        if self.gamma is not None:
            return float(self.gamma)
        from marl.spec import agent_kind
        cfg = self.game_config()
        if agent_kind(agent) == "platform":
            return float(cfg.effective_discount_platform
                         if self.horizon_mode == "hazard" else cfg.gamma_platform)
        return float(cfg.effective_discount_worker
                     if self.horizon_mode == "hazard" else cfg.gamma_worker)

    @property
    def effective_gamma(self) -> float:
        """The platform's discount; kept for logging and for one-agent runs."""
        from labor.actions import PLATFORM
        return self.agent_gamma(PLATFORM)

    @property
    def max_turns(self) -> int | None:
        return int(self.horizon) if self.horizon > 0 else None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["roster"] = list(self.roster)
        d["hidden"] = list(self.hidden)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        fields = cls.__dataclass_fields__
        kw = {k: v for k, v in d.items() if k in fields}
        if "roster" in kw:
            kw["roster"] = tuple(kw["roster"])
        if "hidden" in kw:
            kw["hidden"] = tuple(kw["hidden"])
        return cls(**kw)


def make_env(tcfg: TrainConfig):
    """The surrogate, with its own defaults unless the run pinned others."""
    from labor.envs import CalibratedWorkEnvironment
    kw = {"workers": list(tcfg.roster), "mixing": tcfg.mixing}
    if tcfg.calibration is not None:
        kw["calibration"] = tcfg.calibration
    if tcfg.curve is not None:
        kw["curve"] = tcfg.curve
    return CalibratedWorkEnvironment(**kw)


def resolve_learners(tcfg: TrainConfig, agents: list[str]) -> list[str]:
    """Which agent names are trained, given ``learn``."""
    from labor.actions import PLATFORM
    from marl.spec import agent_kind
    want = tcfg.learn.strip()
    if want in ("", "none"):
        return []
    if want == "all":
        return list(agents)
    if want == "platform":
        return [PLATFORM]
    if want == "workers":
        return [a for a in agents if agent_kind(a) == "worker"]
    if want == "collective":
        return [a for a in agents if agent_kind(a) == "collective"]
    names = [s.strip() for s in want.split(",") if s.strip()]
    missing = [n for n in names if n not in agents]
    if missing:
        raise ValueError(f"the game has no agent named {missing}; it has {agents}")
    return names
