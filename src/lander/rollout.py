"""Running episodes, and the two views an episode can be reduced to.

A *work trace* is the full sequence of (state, action) pairs -- the thing
behaviour cloning trains on.  A *finished product* is the terminal outcome and
the quality score alone, with the actions stripped out.  Both come out of the
same episode.

The second view is unused by the experiment as it stands.  It is the hook for
the economic model, where the two correspond to different contracts.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable, Iterable, Protocol, Sequence

import numpy as np

ENV_ID = "LunarLander-v3"
#: Gymnasium's own time limit for this environment.
MAX_STEPS = 1000
#: The conventional "solved" bar for LunarLander.
SOLVED_REWARD = 200.0


class Policy(Protocol):
    """Anything that can pick an action.  Workers and trained models both do."""

    def act(self, s: np.ndarray, rng: np.random.Generator | None = ...) -> int: ...


@dataclass
class EpisodeResult:
    """One episode.  ``states``/``actions`` are empty unless a trace was kept."""

    seed: int
    reward: float
    steps: int
    outcome: str  # landed | crashed | timeout
    states: np.ndarray = field(default_factory=lambda: np.empty((0, 8), np.float32))
    actions: np.ndarray = field(default_factory=lambda: np.empty((0,), np.int64))

    @property
    def success(self) -> bool:
        """Landed on the pad *and* cleared the conventional quality bar."""
        return self.outcome == "landed" and self.reward >= SOLVED_REWARD

    @property
    def product(self) -> dict:
        """Outcome and quality with the actions stripped out.

        Unused by the current experiment; see the module docstring.
        """
        return {"seed": self.seed, "reward": self.reward,
                "outcome": self.outcome, "steps": self.steps}


def make_env(render_mode: str | None = None):
    """The discrete LunarLander.  Rendering stays off unless asked for."""
    import gymnasium as gym

    return gym.make(ENV_ID, render_mode=render_mode)


def rollout(policy: Policy, seed: int, env=None, keep_trace: bool = False,
            rng: np.random.Generator | None = None,
            render_mode: str | None = None) -> EpisodeResult:
    """Run one episode of the task under ``policy``.

    ``seed`` fixes the randomized initial conditions, so the same seed is the
    same job for every worker and every model.  ``rng`` drives a worker's own
    sloppiness and is kept separate from the task seed on purpose.
    """
    own_env = env is None
    if own_env:
        env = make_env(render_mode)
    if rng is None:
        rng = np.random.default_rng(seed)

    states: list[np.ndarray] = []
    actions: list[int] = []
    try:
        s, _ = env.reset(seed=int(seed))
        total, steps = 0.0, 0
        terminated = truncated = False
        last_reward = 0.0
        while not (terminated or truncated):
            a = int(policy.act(s, rng))
            if keep_trace:
                states.append(np.asarray(s, dtype=np.float32))
                actions.append(a)
            s, r, terminated, truncated, _ = env.step(a)
            total += float(r)
            last_reward = float(r)
            steps += 1
    finally:
        if own_env:
            env.close()

    if truncated:
        outcome = "timeout"
    elif last_reward > 0:  # the environment pays +100 for coming to rest
        outcome = "landed"
    else:
        outcome = "crashed"

    return EpisodeResult(
        seed=int(seed),
        reward=total,
        steps=steps,
        outcome=outcome,
        states=np.asarray(states, dtype=np.float32).reshape(-1, 8),
        actions=np.asarray(actions, dtype=np.int64),
    )


def run_seeds(policy: Policy, seeds: Sequence[int], keep_trace: bool = False,
              rng_seed: int = 0) -> list[EpisodeResult]:
    """Run one policy over a list of task seeds, reusing a single env."""
    env = make_env()
    rng = np.random.default_rng(rng_seed)
    try:
        return [rollout(policy, s, env=env, keep_trace=keep_trace, rng=rng)
                for s in seeds]
    finally:
        env.close()


def _chunk_worker(args):
    policy, seeds, keep_trace, rng_seed = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass
    return run_seeds(policy, seeds, keep_trace=keep_trace, rng_seed=rng_seed)


def run_seeds_parallel(policy: Policy, seeds: Sequence[int],
                       keep_trace: bool = False, rng_seed: int = 0,
                       n_jobs: int = 1) -> list[EpisodeResult]:
    """``run_seeds`` spread over processes.  Falls back to serial at n_jobs=1."""
    seeds = list(seeds)
    if n_jobs <= 1 or len(seeds) < 2 * n_jobs:
        return run_seeds(policy, seeds, keep_trace=keep_trace, rng_seed=rng_seed)

    import multiprocessing as mp

    chunks = [list(c) for c in np.array_split(np.asarray(seeds), n_jobs) if len(c)]
    args = [(policy, c, keep_trace, rng_seed + 1000 * i)
            for i, c in enumerate(chunks)]
    ctx = mp.get_context("fork")
    with ctx.Pool(len(args)) as pool:
        return [ep for part in pool.map(_chunk_worker, args) for ep in part]


def summarize(episodes: Iterable[EpisodeResult]) -> dict:
    """Mean reward, spread, landing and success rates over a set of episodes."""
    eps = list(episodes)
    r = np.array([e.reward for e in eps], dtype=np.float64)
    return {
        "n": len(eps),
        "mean_reward": float(r.mean()) if len(r) else float("nan"),
        "std_reward": float(r.std(ddof=1)) if len(r) > 1 else 0.0,
        "sem_reward": float(r.std(ddof=1) / np.sqrt(len(r))) if len(r) > 1 else 0.0,
        "median_reward": float(np.median(r)) if len(r) else float("nan"),
        "landing_rate": float(np.mean([e.outcome == "landed" for e in eps])),
        "success_rate": float(np.mean([e.success for e in eps])),
        "crash_rate": float(np.mean([e.outcome == "crashed" for e in eps])),
        "timeout_rate": float(np.mean([e.outcome == "timeout" for e in eps])),
        "mean_steps": float(np.mean([e.steps for e in eps])) if eps else 0.0,
    }


def evaluate(policy: Policy, seeds: Sequence[int], n_jobs: int = 1,
             rng_seed: int = 0) -> dict:
    """Mean episode reward and friends for one policy on one set of jobs."""
    return summarize(run_seeds_parallel(policy, seeds, keep_trace=False,
                                        rng_seed=rng_seed, n_jobs=n_jobs))
