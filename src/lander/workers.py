"""Scripted workers for discrete LunarLander.

A worker is the Gymnasium reference controller
(``gymnasium/envs/box2d/lunar_lander.py::heuristic``) with its hard-coded
control coefficients lifted into :class:`ControllerParams`.  ``BASE_PARAMS``
reproduces the reference controller exactly.  Perturbing the coefficients
produces workers of differing aptitude; every worker keeps the same fixed
parameters across every task it is given.

No worker is trained.  Aptitude is a property of the coefficients, measured
empirically (see ``scripts/calibrate_workers.py``), never assigned by hand.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict, replace
from typing import Sequence

import numpy as np

# Discrete action ids, as the environment defines them.
NOOP, LEFT, MAIN, RIGHT = 0, 1, 2, 3
N_ACTIONS = 4


@dataclass(frozen=True)
class ControllerParams:
    """Control coefficients of the scripted lander controller.

    The defaults are the literals in the Gymnasium reference ``heuristic``.
    """

    # Target attitude: how hard to lean toward the pad, and the lean cap.
    angle_from_x: float = 0.5
    angle_from_vx: float = 1.0
    angle_limit: float = 0.4
    # Target altitude as a multiple of horizontal offset from the pad.
    hover_from_x: float = 0.55
    # PD gains on attitude and altitude.
    angle_p: float = 0.5
    angle_d: float = 1.0
    hover_p: float = 0.5
    hover_d: float = 0.5
    # After touchdown: damp the descent only.
    touchdown_d: float = 0.5
    # Dead zones before a thruster fires.
    main_threshold: float = 0.05
    side_threshold: float = 0.05
    # Probability of a uniformly random action (sloppiness, not exploration).
    noise: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ControllerParams":
        fields = cls.__dataclass_fields__
        return cls(**{k: float(v) for k, v in d.items() if k in fields})


BASE_PARAMS = ControllerParams()

#: Coefficients a worker's aptitude may vary in.  ``angle_limit`` and the
#: thresholds are included because sloppy attitude limits and wide dead zones
#: are a realistic way to be a worse pilot.
TUNABLE: tuple[str, ...] = (
    "angle_from_x",
    "angle_from_vx",
    "angle_limit",
    "hover_from_x",
    "angle_p",
    "angle_d",
    "hover_p",
    "hover_d",
    "touchdown_d",
    "main_threshold",
    "side_threshold",
)


def heuristic_action(s: np.ndarray, p: ControllerParams = BASE_PARAMS) -> int:
    """One discrete action from state ``s`` under coefficients ``p``.

    With ``p = BASE_PARAMS`` this is identical to the Gymnasium reference
    controller for the discrete environment.
    """
    angle_targ = s[0] * p.angle_from_x + s[2] * p.angle_from_vx
    angle_targ = float(np.clip(angle_targ, -p.angle_limit, p.angle_limit))
    hover_targ = p.hover_from_x * abs(s[0])

    angle_todo = (angle_targ - s[4]) * p.angle_p - s[5] * p.angle_d
    hover_todo = (hover_targ - s[1]) * p.hover_p - s[3] * p.hover_d

    if s[6] or s[7]:  # a leg is down: kill the descent, forget the attitude
        angle_todo = 0.0
        hover_todo = -s[3] * p.touchdown_d

    if hover_todo > abs(angle_todo) and hover_todo > p.main_threshold:
        return MAIN
    if angle_todo < -p.side_threshold:
        return RIGHT
    if angle_todo > p.side_threshold:
        return LEFT
    return NOOP


class Worker:
    """A scripted pilot with fixed coefficients and a fixed sloppiness level.

    ``name`` and ``params`` are all the identity a worker has.  ``aptitude`` is
    filled in by calibration; it is a measurement, not an input.
    """

    def __init__(
        self,
        name: str,
        params: ControllerParams = BASE_PARAMS,
        aptitude: float | None = None,
    ) -> None:
        self.name = name
        self.params = params
        self.aptitude = aptitude

    def act(self, s: np.ndarray, rng: np.random.Generator | None = None) -> int:
        if self.params.noise > 0.0:
            if rng is None:
                raise ValueError("a noisy worker needs an rng")
            if rng.random() < self.params.noise:
                return int(rng.integers(N_ACTIONS))
        return heuristic_action(s, self.params)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "aptitude": self.aptitude,
            "params": self.params.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Worker":
        return cls(
            name=d["name"],
            params=ControllerParams.from_dict(d["params"]),
            aptitude=d.get("aptitude"),
        )

    def __repr__(self) -> str:
        apt = "?" if self.aptitude is None else f"{self.aptitude:.1f}"
        return f"Worker({self.name}, aptitude={apt})"


class RandomWorker(Worker):
    """Uniform random actions: the floor any learner must clear."""

    def __init__(self, name: str = "random") -> None:
        super().__init__(name, replace(BASE_PARAMS, noise=1.0))

    def act(self, s: np.ndarray, rng: np.random.Generator | None = None) -> int:
        if rng is None:
            raise ValueError("the random worker needs an rng")
        return int(rng.integers(N_ACTIONS))


def sample_worker(name: str, rng: np.random.Generator, spread: float = 0.6,
                  max_noise: float = 0.15) -> Worker:
    """Draw one candidate worker by perturbing the reference coefficients.

    Each tunable gain is multiplied by ``exp(U(-spread, spread))`` -- a
    symmetric multiplicative perturbation, so a gain is as likely to be halved
    as doubled -- and the worker is given a sloppiness level drawn uniformly
    from ``[0, max_noise]``.  Nothing here targets an aptitude level; the
    resulting skill is whatever it is, and calibration measures it.
    """
    gains = {
        k: float(getattr(BASE_PARAMS, k) * np.exp(rng.uniform(-spread, spread)))
        for k in TUNABLE
    }
    noise = float(rng.uniform(0.0, max_noise))
    return Worker(name, replace(BASE_PARAMS, noise=noise, **gains))


def sample_worker_pool(n: int, seed: int = 0, **kwargs) -> list[Worker]:
    rng = np.random.default_rng(seed)
    return [sample_worker(f"cand_{i:03d}", rng, **kwargs) for i in range(n)]


def save_workers(workers: Sequence[Worker], path) -> None:
    import json

    with open(path, "w") as fh:
        json.dump([w.to_dict() for w in workers], fh, indent=2)


def load_workers(path) -> list[Worker]:
    import json

    with open(path) as fh:
        return [Worker.from_dict(d) for d in json.load(fh)]
