"""The production side of the game, kept interchangeable.

The economic game never looks inside a job, an output, a trace or a model.
It only ever calls the six methods below, so the same rules run over a cheap
synthetic task or over LunarLander without changing a line of ``labor.game``.

Two honest departures from the specification's signatures:

* every method that can be stochastic takes an explicit ``rng``, so a game is
  reproducible from its seed;
* ``worker_work`` takes the worker's index, as specified, which means a
  work environment knows who its workers are.  ``n_workers`` reports that,
  and the game checks it against the configuration.

``valuation`` must return a number in ``[0, 1]``: the whole economy is priced
off it, and ``gross_revenue`` is the revenue of a perfect job.
"""

from __future__ import annotations

from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np

#: A job drawn from the fixed customer distribution.  Opaque to the game.
Job = Any
#: What a worker or the AI produced.  Opaque to the game.
Output = Any
#: The private recording of how an output was produced.  Opaque to the game.
Trace = Any
#: What the AI is.  Opaque to the game.
Model = Any
#: One purchased recording, as it is stored in the dataset.
Record = tuple[Job, Output, Trace]


@runtime_checkable
class WorkEnvironment(Protocol):
    """What the game needs from a production task."""

    @property
    def n_workers(self) -> int:
        """How many workers this environment can staff."""

    def sample_job(self, rng: np.random.Generator) -> Job:
        """Draw one customer job from the fixed job distribution."""

    def worker_work(self, i: int, x: Job, rng: np.random.Generator) -> tuple[Output, Trace]:
        """Worker ``i`` performs job ``x``, producing an output and a recording.

        May be stochastic; the worker's skill must not change over the game.
        """

    def ai_work(self, model: Model, x: Job, rng: np.random.Generator) -> Output:
        """The AI performs job ``x``.  Capacity is unlimited."""

    def valuation(self, x: Job, y: Output) -> float:
        """Quality of output ``y`` on job ``x``, in ``[0, 1]``."""

    def filter(self, x: Job, y: Output, trace: Trace) -> bool:
        """The public, fixed admissibility test for a submitted recording."""

    def train(self, dataset: Sequence[Record], rng: np.random.Generator) -> Model:
        """Fit a model to every purchased recording.  Never called empty."""

    def initial_model(self) -> Model:
        """A deployable but untrained AI, for turn zero."""


def check_environment(env: WorkEnvironment, cfg, seed: int = 0) -> dict:
    """Smoke-test a work environment against the contract above.

    Raises on anything the game relies on and cannot check cheaply at
    runtime.  Returns a small report, which is useful when writing a new
    production task.
    """
    rng = np.random.default_rng(seed)
    if env.n_workers != cfg.n_workers:
        raise ValueError(
            f"environment staffs {env.n_workers} workers, config asks for "
            f"{cfg.n_workers}"
        )

    x = env.sample_job(rng)
    y_w, trace = env.worker_work(0, x, rng)
    v_w = env.valuation(x, y_w)
    if not 0.0 <= float(v_w) <= 1.0:
        raise ValueError(f"valuation {v_w} outside [0, 1]")
    passed = env.filter(x, y_w, trace)
    if not isinstance(passed, (bool, np.bool_)):
        raise TypeError("filter must return a bool")

    model = env.initial_model()
    y_ai = env.ai_work(model, x, rng)
    v_ai = env.valuation(x, y_ai)
    if not 0.0 <= float(v_ai) <= 1.0:
        raise ValueError(f"AI valuation {v_ai} outside [0, 1]")

    trained = env.train([(x, y_w, trace)], rng)
    if trained is None:
        raise ValueError("train returned None")

    return {
        "n_workers": env.n_workers,
        "worker_valuation": float(v_w),
        "untrained_ai_valuation": float(v_ai),
        "filter_pass": bool(passed),
        "trains": True,
    }
