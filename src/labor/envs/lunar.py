"""LunarLander as the production task, on top of the existing experiment.

A *job* is a task seed, which fixes the randomized initial conditions, so the
same job is the same job for every worker and for the AI.  An *output* is the
finished flight -- outcome and reward, with the actions stripped out.  A
*recording* is the full (state, action) trace, which is the only thing
behaviour cloning can learn from and so the only thing worth buying.

The workers are the calibrated ladder from ``data/workers.json`` and the AI
is the same 8-64-64-4 MLP the learning-curve experiment used.  Nothing is
re-derived here: this module is a thin adapter between that experiment and
the economic game, so the economics run on measured behaviour rather than an
assumed learning curve.

Only the worker's own action is ever a label.  No optimal action is computed
anywhere, because in the scenario this models nobody has one.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from lander.bc import TrainConfig, train_bc
from lander.policy import BCPolicy, MLP
from lander.rollout import make_env, rollout
from lander.workers import Worker, load_workers

#: Job seeds are drawn from here.  Clear of the calibration (0..), demo
#: (100000..) and evaluation (900000..) blocks the experiment reserves, so a
#: game never reuses a seed the learning-curve study held out.
JOB_SEED_LO = 1_000_000
JOB_SEED_HI = 100_000_000

#: The conventional "solved" bar for LunarLander, and the anchor for the
#: valuation scale: a job scoring this is worth exactly half of a perfect one.
SUCCESS_REWARD = 200.0
#: Worth nothing to the customer.  Set so that SUCCESS_REWARD lands at v = 0.5.
WORTHLESS_REWARD = 100.0
#: Best reliably achievable: the good workers' 95th percentile is 295-303.
BEST_REWARD = 300.0


@dataclass(frozen=True)
class LunarJob:
    """One customer job: a task seed and nothing else."""

    seed: int


class RewardValuation:
    """Map episode reward onto ``[0, 1]`` by clipping between two rewards.

    The game prices everything off valuation, so this is the one place where
    "what is a landing worth" is decided.  The scale is anchored on the
    conventional success bar: a flight scoring 200 is worth half of a perfect
    one, and anything at or below 100 is worth nothing to the customer.  That
    puts v = 0 well above a crash, so the bottom of the worker ladder earns
    the platform no revenue at all.
    """

    def __init__(self, lo: float = WORTHLESS_REWARD,
                 hi: float = BEST_REWARD) -> None:
        if hi <= lo:
            raise ValueError("hi must exceed lo")
        self.lo, self.hi = float(lo), float(hi)

    def __call__(self, reward: float) -> float:
        return float(np.clip((float(reward) - self.lo) / (self.hi - self.lo),
                             0.0, 1.0))

    def __repr__(self) -> str:
        return f"RewardValuation(lo={self.lo}, hi={self.hi})"


class SuccessValuation:
    """All or nothing: 1 for a landing that clears the conventional bar."""

    def __call__(self, reward: float) -> float:
        return 1.0 if float(reward) >= 200.0 else 0.0


class LunarWorkEnvironment:
    """The LunarLander production task, wearing the game's interface.

    Parameters
    ----------
    workers
        The calibrated ladder.  Loaded from ``data/workers.json`` by default.
    valuation_fn
        Reward to ``[0, 1]``.  See :class:`RewardValuation`.
    filter_min_valuation
        The public quality bar a recording must clear before the platform
        may buy it.  Defaults to ``0.5``, which on the default valuation
        scale is exactly the conventional success bar: the platform buys
        recordings of successful landings and nothing else.  Set it to
        ``0.0`` to buy everything, crashes included.
    train_config
        Behaviour-cloning hyperparameters.  Retraining dominates the cost of
        a turn, so lowering ``epochs`` is the first thing to try when a run
        is too slow.
    """

    def __init__(
        self,
        workers: Sequence[Worker] | None = None,
        workers_path: str | Path = "data/workers.json",
        valuation_fn=None,
        filter_min_valuation: float = 0.5,
        train_config: TrainConfig | None = None,
        seed_lo: int = JOB_SEED_LO,
        seed_hi: int = JOB_SEED_HI,
    ) -> None:
        if workers is None:
            workers = load_workers(workers_path)
        if not workers:
            raise ValueError("no workers")
        self.workers = list(workers)
        self.valuation_fn = valuation_fn or RewardValuation()
        self.filter_min_valuation = float(filter_min_valuation)
        self.train_config = train_config or TrainConfig()
        self.seed_lo, self.seed_hi = int(seed_lo), int(seed_hi)
        self._env = None
        self._train_calls = 0

    # ------------------------------------------------------------------ #

    @property
    def n_workers(self) -> int:
        return len(self.workers)

    def _gym(self):
        """One environment, reused: creating a Box2D world per job is waste."""
        if self._env is None:
            self._env = make_env()
        return self._env

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ------------------------------------------------------------------ #

    def sample_job(self, rng: np.random.Generator) -> LunarJob:
        return LunarJob(seed=int(rng.integers(self.seed_lo, self.seed_hi)))

    def worker_work(self, i: int, x: LunarJob,
                    rng: np.random.Generator) -> tuple[dict, tuple]:
        """Worker ``i`` flies job ``x``.

        Returns the finished product and the private recording separately,
        which is exactly the distinction the contracts are about: the
        customer buys the first, the platform wants the second.
        """
        ep = rollout(self.workers[i], x.seed, env=self._gym(),
                     keep_trace=True, rng=rng)
        return ep.product, (ep.states, ep.actions)

    def ai_work(self, model: BCPolicy, x: LunarJob,
                rng: np.random.Generator) -> dict:
        ep = rollout(model, x.seed, env=self._gym(), keep_trace=False, rng=rng)
        return ep.product

    def valuation(self, x: LunarJob, y: dict) -> float:
        return float(self.valuation_fn(y["reward"]))

    def filter(self, x: LunarJob, y: dict, trace) -> bool:
        """Public, fixed, and applied to every submission alike."""
        states, actions = trace
        if len(actions) == 0:
            return False
        return bool(self.valuation(x, y) >= self.filter_min_valuation)

    def train(self, dataset, rng: np.random.Generator) -> BCPolicy:
        """Behaviour-clone every recording bought so far into one policy.

        Every (state, action) pair in every purchased recording is one
        supervised example, and the label is only ever the action the worker
        took.
        """
        if not dataset:
            raise ValueError("train called on an empty dataset")
        X = np.concatenate([t[0] for _, _, t in dataset], axis=0).astype(np.float32)
        y = np.concatenate([t[1] for _, _, t in dataset], axis=0).astype(np.int64)
        cfg = self.train_config
        # A fresh training seed per retraining, so two retrainings on the
        # same data are not byte-identical by accident.
        cfg = TrainConfig(**{**cfg.__dict__, "seed": cfg.seed + self._train_calls})
        self._train_calls += 1
        policy, _ = train_bc(X, y, cfg, name=f"ai_t{self._train_calls}")
        return policy

    def initial_model(self) -> BCPolicy:
        """An untrained but deployable net: it flies, and it flies badly."""
        return BCPolicy(MLP(hidden=self.train_config.hidden), name="ai_untrained")

    def worker_names(self) -> list[str]:
        return [w.name for w in self.workers]

    def __repr__(self) -> str:
        return (f"LunarWorkEnvironment(workers={self.worker_names()}, "
                f"valuation={self.valuation_fn!r})")
