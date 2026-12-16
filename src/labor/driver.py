"""Running whole games, and reducing them to numbers worth plotting.

The game itself is a step function; this is the loop around it.  Keep the
two apart: a learning algorithm will want the step function and none of this.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from labor.actions import COLLECTIVE, PLATFORM, worker_name
from labor.game import LaborGame


@dataclass
class EpisodeLog:
    """One played game, kept in enough detail to answer questions of it."""

    seed: int
    turns: int
    platform_return: float
    worker_returns: list[float]
    discounted_platform_return: float
    discounted_worker_returns: list[float]
    summary: dict
    steps: list[dict] = field(default_factory=list)
    #: The collective's own return, which is the sum of its members' actual
    #: rewards each turn.  It overlaps the workers' returns on purpose and
    #: must never be added to them: zero under ``CollectiveMode.NONE``.
    collective_return: float = 0.0
    discounted_collective_return: float = 0.0

    @property
    def total_worker_return(self) -> float:
        return float(sum(self.worker_returns))

    @property
    def surplus_split(self) -> float:
        """Workers' share of the surplus, or nan if there is none to split."""
        total = self.platform_return + self.total_worker_return
        if abs(total) < 1e-12:
            return float("nan")
        return float(self.total_worker_return / total)

    def to_dict(self) -> dict:
        return {
            "seed": self.seed,
            "turns": self.turns,
            "platform_return": self.platform_return,
            "worker_returns": list(self.worker_returns),
            "total_worker_return": self.total_worker_return,
            "surplus_split": self.surplus_split,
            "discounted_platform_return": self.discounted_platform_return,
            "discounted_worker_returns": list(self.discounted_worker_returns),
            "collective_return": self.collective_return,
            "discounted_collective_return": self.discounted_collective_return,
            "summary": self.summary,
        }


def play_episode(game: LaborGame, policies: dict[str, Callable],
                 seed: int | None = None, keep_steps: bool = False) -> EpisodeLog:
    """Play one game to termination under the given policies.

    ``policies`` maps agent name to a callable taking that agent's
    observation.  Every agent the game asks for must have one.
    """
    obs, _ = game.reset(seed=seed)
    cfg = game.cfg
    n = cfg.n_workers

    undisc = {a: 0.0 for a in game.agents}
    disc = {a: 0.0 for a in game.agents}
    steps: list[dict] = []

    while not game.done:
        actions = {}
        for name, o in obs.items():
            if name not in policies:
                raise KeyError(f"no policy for {name}")
            actions[name] = policies[name](o)
        turn = game.t
        obs, rewards, _terminated, _truncated, info = game.step(actions)
        gp = cfg.gamma_platform ** turn
        gw = cfg.gamma_worker ** turn
        for a, r in rewards.items():
            undisc[a] += r
            disc[a] += r * (gp if a == PLATFORM else gw)
        if keep_steps:
            steps.append({"t": turn, **info})

    return EpisodeLog(
        seed=-1 if seed is None else int(seed),
        turns=game.state.t + 1,
        platform_return=undisc[PLATFORM],
        worker_returns=[undisc[worker_name(i)] for i in range(n)],
        discounted_platform_return=disc[PLATFORM],
        discounted_worker_returns=[disc[worker_name(i)] for i in range(n)],
        collective_return=undisc.get(COLLECTIVE, 0.0),
        discounted_collective_return=disc.get(COLLECTIVE, 0.0),
        summary=game.summary(),
        steps=steps,
    )


def play_many(game: LaborGame, policies: dict[str, Callable], n_episodes: int,
              seed: int = 0) -> list[EpisodeLog]:
    """The same policies over ``n_episodes`` independent games.

    Returns vary a lot here: the episode length is itself random, so a single
    game says very little.  Always report a spread alongside a mean.
    """
    return [play_episode(game, policies, seed=seed + k)
            for k in range(n_episodes)]


def aggregate(logs: Sequence[EpisodeLog]) -> dict:
    """Mean, spread and standard error over a set of played games."""
    if not logs:
        return {}
    n_workers = len(logs[0].worker_returns)

    def stat(values) -> dict:
        v = np.asarray(values, dtype=np.float64)
        return {
            "mean": float(v.mean()),
            "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "sem": float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0,
        }

    return {
        "n_episodes": len(logs),
        "turns": stat([l.turns for l in logs]),
        "platform_return": stat([l.platform_return for l in logs]),
        "total_worker_return": stat([l.total_worker_return for l in logs]),
        "worker_return": [stat([l.worker_returns[i] for l in logs])
                          for i in range(n_workers)],
        "discounted_platform_return": stat(
            [l.discounted_platform_return for l in logs]),
        "collective_return": stat([l.collective_return for l in logs]),
        "surplus_split": stat([l.surplus_split for l in logs
                               if np.isfinite(l.surplus_split)] or [0.0]),
        "dataset_size": stat([l.summary["dataset_size"] for l in logs]),
        "ai_mean_valuation": stat(
            [l.summary["ai_stats"]["mean_valuation"] for l in logs]),
        "royalty_total": stat([sum(l.summary["royalty_rates"]) for l in logs]),
    }


def random_policies(game: LaborGame, seed: int = 0) -> dict[str, Callable]:
    """Uniformly random legal actions, for shaking the machinery out.

    Samples the advertised action space and leans on the game's own repair of
    whatever combination comes out, which is the point: a random policy is
    the cheapest way to find a rule the engine does not actually enforce.
    """
    rng = np.random.default_rng(seed)

    def act(agent):
        def inner(obs):
            space = game.action_space(agent)
            space.seed(int(rng.integers(0, 2**31 - 1)))
            return space.sample()
        return inner

    return {a: act(a) for a in game.agents}
