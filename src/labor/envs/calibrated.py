"""A fast surrogate that replays measured LunarLander behaviour.

The economic game asks one question thousands of times: given a pile of
bought recordings, how good is the AI trained on them?  LunarLander answers
it honestly, in about a second per retraining.  This answers it in
microseconds by looking the answer up, from measurements made once by
``scripts/calibrate_knn.py`` and ``scripts/fit_mixing_knn.py``.

Nothing here is a guess about what behaviour cloning does.  Four things are
measured, and the module is a lookup table over them:

* ``reports/curve_knn.csv`` -- AI reward and landing rate for a dataset from
  one worker, at six dataset sizes, twelve independent recording draws each.
* ``reports/surrogate_knn.json`` -- the floor the platform deploys before it
  owns any data, every worker's own reward *distribution* on shared jobs, the
  *AI's* own reward distribution as a function of its skill, and AI reward
  for datasets mixed from several workers.
* Reward distributions are sampled from measured quantiles, never from a
  fitted Gaussian: at mid-range skill the outcome is close to a coin flip
  between landing and crashing, and a bell curve around the mean would put
  most of its mass where no episode ever lands.

Two calibrations ship.  The default describes **1-nearest-neighbour cloning
over a cKDTree**, which is what the platform trains now.  The older one, for
the 8-64-64-4 MLP, stays loadable so results measured against it can be
reproduced::

    CalibratedWorkEnvironment()                               # KNN-1
    CalibratedWorkEnvironment(calibration=MLP_CALIBRATION)    # the old MLP

What it cannot do is as important as what it can.  It knows these six workers
and nothing else: there is no aptitude dial, and a hypothetical worker between
two measured ones is an interpolation, not a measurement.  Any headline number
should be re-run on :mod:`labor.envs.lunar`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from labor.envs.lunar import RewardValuation
from labor.envs.mixing import RULES, Curve, make_rule

#: Quantile grid stored by the calibration script, in percent.
QUANTILE_GRID = np.arange(0, 101, 5)

#: The calibration of the learner the platform trains now.
KNN_CALIBRATION = Path("reports/surrogate_knn.json")
KNN_CURVE = Path("reports/curve_knn.csv")
#: The calibration of the 8-64-64-4 MLP the project used first.  Kept so
#: anything measured against it can still be reproduced exactly.
MLP_CALIBRATION = Path("reports/surrogate.json")
MLP_CURVE = Path("reports/curve.csv")


@dataclass(frozen=True)
class SurrogateJob:
    """One customer job.

    ``u`` is the job's percentile of difficulty, shared by everyone who might
    do it: the same job is the same job for every worker and for the AI, so
    ``u`` indexes into whichever producer's measured reward distribution.
    That is what makes two producers comparable job for job, exactly as a
    shared task seed does in the real environment.
    """

    u: float


@dataclass(frozen=True)
class SurrogateModel:
    """The AI: the mean reward predicted for the data it was trained on."""

    mean_reward: float
    n_records: int
    contributors: tuple[tuple[int, int], ...] = ()


class CalibratedWorkEnvironment:
    """LunarLander behaviour, replayed from measurement.

    Parameters
    ----------
    calibration
        ``reports/surrogate_knn.json`` from ``scripts/fit_mixing_knn.py``, or
        ``reports/surrogate.json`` for the older MLP measurement.  Defaults to
        the KNN file when it exists and the MLP file otherwise.
    curve
        The matching learning curve.  Defaults to whichever curve the
        calibration file names, so the two never fall out of step.
    workers
        The roster this run uses.  If the calibration holds a mixing rule
        fitted to exactly this roster, that rule is used instead of the
        global one -- the roster's own mixtures are the only ones the game
        can produce, and a rule fitted to them is more accurate on them.
    mixing
        ``"measured"`` uses the fitted rule; ``"linear"`` weights each
        contributor by its share and applies no penalty.  The difference
        between them is the least certain thing in this module -- see
        ``mixing_report``.  Any rule name from ``labor.envs.mixing.RULES``
        may also be passed directly, to overrule the fitted choice.
    """

    def __init__(
        self,
        calibration: str | Path | None = None,
        curve: str | Path | None = None,
        workers: Sequence[str] | None = None,
        valuation_fn=None,
        filter_min_valuation: float = 0.5,
        mixing: str = "measured",
        dispersion_penalty: float | None = None,
        roster_mixing: bool = True,
    ) -> None:
        if calibration is None:
            calibration = (KNN_CALIBRATION if Path(KNN_CALIBRATION).exists()
                           else MLP_CALIBRATION)
        cal = json.loads(Path(calibration).read_text())
        self.calibration_path = str(calibration)
        self.floor = float(cal["floor"]["mean_reward"])
        self._cal = cal

        if curve is None:
            curve = cal.get("curve", MLP_CURVE)
        self.curve_path = str(curve)

        names = list(workers) if workers else list(cal["workers"])
        self.worker_names = names
        self._quantiles = np.array(
            [cal["workers"][n]["quantiles"] for n in names], dtype=np.float64)
        self._worker_mean = np.array(
            [cal["workers"][n]["mean_reward"] for n in names], dtype=np.float64)

        self._curve = Curve(self.curve_path, self.floor,
                            float(cal["floor"].get("landing_rate", 0.0)))
        missing = [n for n in names if n not in self._curve.reward]
        if missing:
            raise ValueError(f"no measured learning curve for {missing}")
        self._sizes = self._curve.sizes
        self._lmap = cal.get("landing_to_reward")

        self.valuation_fn = valuation_fn or RewardValuation()
        self.filter_min_valuation = float(filter_min_valuation)
        self.mixing = mixing
        self._mixing_entry = self._choose_mixing(
            cal, names, mixing, dispersion_penalty, roster_mixing)
        self.mixing_rule = self._mixing_entry["rule"]
        self.mixing_params = list(self._mixing_entry["params"])
        self._rule = make_rule(self.mixing_rule)[0]
        # Kept for callers written against the MLP calibration.
        self.dispersion_penalty = (self.mixing_params[0]
                                   if self.mixing_rule == "dispersion" else 0.0)

        # Producers ordered by mean reward, for interpolating the AI's
        # distribution between the models that bracket its skill.  The ladder
        # is the AI's own measured distributions where they exist: an AI that
        # scores 150 fails differently from a worker who scores 150.
        ladder = cal.get("ai_ladder") or []
        if len(ladder) >= 2:
            self.ladder_source = "ai"
            self._ladder_mean = np.array([d["mean_reward"] for d in ladder])
            self._ladder_q = np.array([d["quantiles"] for d in ladder])
        else:
            self.ladder_source = "workers"
            order = np.argsort(self._worker_mean)
            self._ladder_mean = self._worker_mean[order]
            self._ladder_q = self._quantiles[order]

    # ------------------------------------------------------------------ #

    def _choose_mixing(self, cal, names, mixing, dispersion_penalty,
                       roster_mixing) -> dict:
        """Which rule scores a mixed dataset, and with what parameters."""
        if dispersion_penalty is not None:
            return {"rule": "dispersion", "params": [float(dispersion_penalty)],
                    "source": "argument"}
        if mixing == "linear":
            return {"rule": "linear", "params": [], "source": "argument"}
        if mixing in RULES:
            fitted = cal.get("mixing", {})
            params = (fitted.get("params", [])
                      if fitted.get("rule") == mixing else [])
            if not params and make_rule(mixing)[1]:
                for c in fitted.get("candidates", []):
                    if c["rule"] == mixing:
                        params = c["params"]
                        break
            return {"rule": mixing, "params": list(params),
                    "source": "argument"}
        if mixing != "measured":
            raise ValueError(
                "mixing must be 'measured', 'linear' or a rule name from "
                f"labor.envs.mixing.RULES, not {mixing!r}")

        key = "+".join(sorted(names))
        tailored = (cal.get("mixing_by_roster") or {}).get(key)
        if roster_mixing and tailored:
            return {**tailored, "source": f"roster {key}"}
        entry = dict(cal.get("mixing", {}))
        if entry.get("rule") not in RULES:
            # The MLP calibration names its rule in prose and stores only the
            # dispersion penalty.
            entry = {"rule": "dispersion",
                     "params": [float(entry.get("dispersion_penalty", 0.0))],
                     **{k: v for k, v in entry.items()
                        if k not in ("rule", "params")}}
        entry.setdefault("params", [])
        entry["source"] = "global"
        return entry

    @property
    def n_workers(self) -> int:
        return len(self.worker_names)

    # ------------------------------------------------------------------ #
    # Producing work
    # ------------------------------------------------------------------ #

    def sample_job(self, rng: np.random.Generator) -> SurrogateJob:
        return SurrogateJob(u=float(rng.uniform(0.0, 1.0)))

    def _reward_from_quantiles(self, q: np.ndarray, u: float) -> float:
        """Draw the reward a producer with distribution ``q`` gets on job ``u``."""
        return float(np.interp(100.0 * u, QUANTILE_GRID, q))

    def worker_work(self, i: int, x: SurrogateJob,
                    rng: np.random.Generator) -> tuple[float, int]:
        """Worker ``i`` does the job.

        The recording is the worker's index, and that is the whole of it: a
        surrogate recording carries exactly the information the surrogate's
        ``train`` can use, and pretending otherwise would be decoration.
        """
        return self._reward_from_quantiles(self._quantiles[i], x.u), i

    def ai_work(self, model: SurrogateModel, x: SurrogateJob,
                rng: np.random.Generator) -> float:
        return self._reward_from_quantiles(self._quantiles_for(model.mean_reward),
                                           x.u)

    def _quantiles_for(self, mean_reward: float) -> np.ndarray:
        """The reward distribution of a producer with this mean.

        Interpolated between the two measured models that bracket it, so the
        land-or-crash bimodality comes along rather than being replaced by a
        bell curve.  Outside the measured range the nearest distribution is
        used, shifted: the floor is off the bottom of the ladder and nothing
        was measured there.
        """
        m, q = self._ladder_mean, self._ladder_q
        if mean_reward <= m[0]:
            return q[0] + (mean_reward - m[0])
        if mean_reward >= m[-1]:
            return q[-1] + (mean_reward - m[-1])
        k = int(np.searchsorted(m, mean_reward)) - 1
        k = max(0, min(k, len(m) - 2))
        w = (mean_reward - m[k]) / (m[k + 1] - m[k])
        return (1.0 - w) * q[k] + w * q[k + 1]

    # ------------------------------------------------------------------ #
    # Pricing and buying
    # ------------------------------------------------------------------ #

    def valuation(self, x: SurrogateJob, y: float) -> float:
        return float(self.valuation_fn(y))

    def filter(self, x: SurrogateJob, y: float, trace: int) -> bool:
        return bool(self.valuation(x, y) >= self.filter_min_valuation)

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #

    def single_worker_curve(self, i: int, n: int) -> float:
        """Measured AI reward from ``n`` recordings by worker ``i`` alone.

        Log-interpolated between the measured dataset sizes, because that is
        the axis the curve was measured on and it is steep at the left end.
        Below the smallest measured size it runs down to the floor.
        """
        if n <= 0:
            return self.floor
        return self._curve.g(self.worker_names[i], n)

    def predict_ai_reward(self, counts: dict[int, int]) -> float:
        """What the AI is worth, trained on these recordings.

        A pure dataset is a lookup.  A mixture goes through the fitted rule,
        which was chosen on mixtures it had not been fitted to -- see
        ``mixing_report`` for how far that can be trusted.
        """
        counts = {i: c for i, c in counts.items() if c > 0}
        if not counts:
            return self.floor
        total = sum(counts.values())
        if len(counts) == 1:
            return self.single_worker_curve(next(iter(counts)), total)
        by_name = {self.worker_names[i]: c for i, c in counts.items()}
        return float(self._rule(self._curve, self._lmap, by_name, total,
                                self.mixing_params))

    def train(self, dataset, rng: np.random.Generator) -> SurrogateModel:
        if not dataset:
            raise ValueError("train called on an empty dataset")
        counts: dict[int, int] = {}
        for _, _, worker in dataset:
            counts[int(worker)] = counts.get(int(worker), 0) + 1
        return SurrogateModel(
            mean_reward=self.predict_ai_reward(counts),
            n_records=len(dataset),
            contributors=tuple(sorted(counts.items())),
        )

    def initial_model(self) -> SurrogateModel:
        """What the platform deploys before it owns a single recording."""
        return SurrogateModel(mean_reward=self.floor, n_records=0)

    # ------------------------------------------------------------------ #

    def mixing_report(self) -> dict:
        """How well the mixing rule reproduces what was measured."""
        return dict(self._mixing_entry)

    def __repr__(self) -> str:
        return (f"CalibratedWorkEnvironment(workers={self.worker_names}, "
                f"mixing={self.mixing_rule!r}, floor={self.floor:.0f})")
