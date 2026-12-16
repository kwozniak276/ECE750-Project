"""A fully controllable production task, for testing the rules.

This is NOT a model of anything and no economic number should ever be read
off it.  Its only job is to let a test say "this worker always produces
valuation 0.9 and never fumbles", so that contract resolution, royalty
vesting, filtering and the books can be checked against arithmetic done by
hand.  The measured surrogate lives in ``labor.envs.calibrated`` and the real
task in ``labor.envs.lunar``; both are for answering questions, and this is
for proving the rules are implemented as written.
"""


from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class StubJob:
    """One customer job: a difficulty, and nothing else."""

    difficulty: float


@dataclass
class StubModel:
    """The AI: one competence number and the size of the data behind it."""

    skill: float = 0.0
    n_records: int = 0


class StubEnvironment:
    """Workers with a fixed competence and a fixed carelessness.

    Every number here is chosen by the test that constructs it.
    """

    def __init__(
        self,
        skills: tuple[float, ...] | None = None,
        sloppiness: tuple[float, ...] | None = None,
        n_workers: int = 4,
        seed: int = 0,
        difficulty_weight: float = 0.4,
        outcome_noise: float = 0.05,
        trace_length: int = 16,
        learning_tau: float = 8.0,
        quality_weighting: float = 2.0,
        distribution_shift: float = 0.05,
        filter_min_valuation: float = 0.0,
    ) -> None:
        rng = np.random.default_rng(seed)
        if skills is None:
            skills = tuple(np.linspace(0.15, 0.95, n_workers))
        if sloppiness is None:
            sloppiness = tuple(rng.uniform(0.0, 0.2, size=len(skills)))
        if len(skills) != len(sloppiness):
            raise ValueError("skills and sloppiness must be the same length")
        self.skills = tuple(float(s) for s in skills)
        self.sloppiness = tuple(float(s) for s in sloppiness)
        self.difficulty_weight = float(difficulty_weight)
        self.outcome_noise = float(outcome_noise)
        self.trace_length = int(trace_length)
        self.learning_tau = float(learning_tau)
        self.quality_weighting = float(quality_weighting)
        self.distribution_shift = float(distribution_shift)
        self.filter_min_valuation = float(filter_min_valuation)

    # ------------------------------------------------------------------ #

    @property
    def n_workers(self) -> int:
        return len(self.skills)

    def sample_job(self, rng: np.random.Generator) -> StubJob:
        return StubJob(difficulty=float(rng.uniform(0.0, 1.0)))

    def _quality(self, skill: float, job: StubJob,
                 rng: np.random.Generator) -> float:
        """How well a producer of this competence does on this job."""
        v = (skill
             - self.difficulty_weight * (job.difficulty - 0.5)
             + rng.normal(0.0, self.outcome_noise))
        return float(np.clip(v, 0.0, 1.0))

    def worker_work(self, i: int, x: StubJob,
                    rng: np.random.Generator) -> tuple[float, np.ndarray]:
        """Worker ``i`` does the job and leaves a recording of how.

        With probability ``sloppiness[i]`` the job is fumbled and the output
        is worse than their competence implies.  The recording is a sequence
        of what they did; the fumbled moments are in it, and are what a
        learner has to see past.
        """
        skill = self.skills[i]
        p = self.sloppiness[i]
        fumbled = rng.random() < p
        y = self._quality(skill * (0.3 if fumbled else 1.0), x, rng)

        moments = np.full(self.trace_length, skill, dtype=np.float64)
        fumbles = rng.random(self.trace_length) < p
        moments[fumbles] = rng.uniform(0.0, 1.0, size=int(fumbles.sum()))
        moments += rng.normal(0.0, 0.02, size=self.trace_length)
        return float(y), np.clip(moments, 0.0, 1.0)

    def ai_work(self, model: StubModel, x: StubJob,
                rng: np.random.Generator) -> float:
        """The AI does the job.  It never fumbles, and it never improvises.

        ``distribution_shift`` is the penalty for meeting a job unlike the
        ones it was shown -- the force that pushes a deployed model below the
        worker it learned from, opposite the gain from dropping the fumbles.
        """
        penalty = self.distribution_shift * abs(x.difficulty - 0.5) * 2.0
        return self._quality(max(0.0, model.skill - penalty), x, rng)

    def valuation(self, x: StubJob, y: float) -> float:
        return float(np.clip(y, 0.0, 1.0))

    def filter(self, x: StubJob, y: float, trace: np.ndarray) -> bool:
        """The public quality bar a recording must clear to be bought."""
        return bool(self.valuation(x, y) >= self.filter_min_valuation)

    def train(self, dataset, rng: np.random.Generator) -> StubModel:
        """Recover a competence from the recordings bought so far.

        Per recording, the median moment: that is what discards the fumbles
        and leaves the competence underneath.  Across recordings, a blend
        weighted toward the better ones, then shrunk by a learning curve that
        is steep at the start and flat soon after.
        """
        if not dataset:
            raise ValueError("train called on an empty dataset")
        per_record = np.array([float(np.median(trace)) for _, _, trace in dataset])
        weights = np.power(per_record + 1e-6, self.quality_weighting)
        blended = float(np.sum(weights * per_record) / np.sum(weights))
        n = len(dataset)
        progress = 1.0 - np.exp(-n / max(self.learning_tau, 1e-9))
        return StubModel(skill=float(progress * blended), n_records=n)

    def initial_model(self) -> StubModel:
        """Deployable, and no good at all: competence zero, no data behind it."""
        return StubModel(skill=0.0, n_records=0)

    def __repr__(self) -> str:
        return (f"StubEnvironment(n_workers={self.n_workers}, "
                f"skills={tuple(round(s, 2) for s in self.skills)})")
