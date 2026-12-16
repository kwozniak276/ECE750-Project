"""Hand-coded policies, by name, for the agents that are not learning.

A learned agent is only interesting against something, and in this project
that something is :mod:`labor.policies`.  The same table is used to fill in
non-learning agents during training and to run head-to-head comparisons
during evaluation.
"""

from __future__ import annotations

from labor import policies as P
from labor.actions import PLATFORM
from marl.spec import agent_kind

PLATFORMS = {
    "greedy": P.GreedyPlatform,
    "always-hire": P.AlwaysHirePlatform,
    "never-train": P.NeverTrainPlatform,
}

WORKERS = {
    "myopic": P.MyopicWorker,
    "withholding": P.WithholdingWorker,
    "contract-chasing": P.ContractChasingWorker,
}


class Tolerant:
    """A heuristic policy that survives a phase it has never heard of.

    The collective-action extension adds phases the policies in
    :mod:`labor.policies` were written before.  Rather than crash a run, fall
    back to that phase's default action, which the interface contract defines
    as the inactive one (do not join, approve).
    """

    def __init__(self, inner) -> None:
        self.inner = inner

    def __call__(self, obs):
        try:
            return self.inner(obs)
        except ValueError:
            return default_action(obs.phase)

    def __repr__(self) -> str:
        return f"Tolerant({self.inner!r})"


def default_action(phase):
    from labor.actions import ACTION_CLASS
    klass = ACTION_CLASS.get(phase)
    if klass is None:
        raise ValueError(f"no action class registered for phase {phase}")
    return klass()


def _collective_stub(obs):
    """Approve everything.  A placeholder until the collective agent exists."""
    return default_action(obs.phase)


def fixed_policies(cfg, agents, platform: str = "greedy", worker: str = "myopic",
                   exclude=()) -> dict:
    """A heuristic for every agent in ``agents`` that is not in ``exclude``."""
    exclude = set(exclude)
    out = {}
    for a in agents:
        if a in exclude:
            continue
        kind = agent_kind(a)
        if kind == "platform":
            out[a] = Tolerant(PLATFORMS[platform](cfg))
        elif kind == "worker":
            out[a] = Tolerant(WORKERS[worker](cfg))
        else:
            out[a] = _collective_stub
    return out


def heuristic_names() -> dict:
    return {"platform": sorted(PLATFORMS), "worker": sorted(WORKERS)}


__all__ = ["PLATFORMS", "WORKERS", "fixed_policies", "heuristic_names",
           "PLATFORM"]
