"""Gymnasium spaces for the flat encodings in :mod:`labor.actions`.

The game speaks dataclasses; a learned policy would rather speak arrays.
These spaces describe the arrays, and every action class has a matching
``from_array``/``to_array`` pair.

Action spaces are per (agent, phase), because the phases ask different
questions.  Observation spaces are per agent and do not vary by phase: a
worker's acceptance-phase and submission-phase observations are the same
vector, with the submission fields zeroed and ``outcome_known`` off in the
former.
"""

from __future__ import annotations

import numpy as np
from gymnasium import spaces as gs

from labor.actions import COLLECTIVE, PLATFORM, Phase
from labor.config import GameConfig
from labor.observations import (
    WORKER_OBSERVATION_LABELS, WORKER_OBSERVATION_WIDTH,
    collective_observation_labels,
)

__all__ = [
    "action_space", "observation_space",
    "platform_observation_size", "platform_observation_labels",
    "collective_observation_size", "collective_observation_labels",
    "WORKER_OBSERVATION_LABELS", "WORKER_OBSERVATION_SIZE",
]

_BIG = 1e9


def action_space(cfg: GameConfig, agent: str, phase: Phase) -> gs.Space:
    """The space of the flat encoding for ``agent`` in ``phase``."""
    if agent == COLLECTIVE:
        if phase is Phase.COLLECTIVE and cfg.collective_decides:
            # [approve, eligible_0 ... eligible_{N-1}].  One shape for every
            # mode: the engine reads the components its mode defines and
            # ignores the rest, so a learner never has to resize.
            return gs.MultiDiscrete([2] * (1 + cfg.n_workers))
        # Under NONE and ROYALTY_POOL there is nothing for the collective to
        # choose, so it advertises no action at all: membership does the
        # work, and a learner is not handed a head it can never use.
        raise ValueError(
            f"the collective does not act in phase {phase.name} under "
            f"collective_mode={cfg.collective_mode}")
    if agent == PLATFORM:
        if phase is Phase.PREPARE:
            # [retrain, num_ai_tests]
            return gs.MultiDiscrete([2, cfg.max_ai_tests + 1])
        if phase is Phase.MARKET:
            n_contract = len(cfg.contract_options) + 1
            if cfg.wage_options is not None:
                # [wage index, contract index, offer_0 ... offer_{N-1}]
                return gs.MultiDiscrete(
                    [len(cfg.wage_options), n_contract] + [2] * cfg.n_workers
                )
            # A continuous wage forces a Dict: one Box, the rest discrete.
            return gs.Dict({
                "base_wage": gs.Box(low=cfg.min_wage, high=cfg.max_wage,
                                    shape=(1,), dtype=np.float32),
                "contract": gs.Discrete(n_contract),
                "offer_job": gs.MultiBinary(cfg.n_workers),
            })
        raise ValueError(f"the platform does not act in phase {phase.name}")
    if phase in (Phase.ACCEPT, Phase.SUBMIT):
        return gs.Discrete(2)
    if phase is Phase.MEMBERSHIP and cfg.collective_enabled:
        return gs.Discrete(2)       # join, or do not
    raise ValueError(
        f"workers do not act in phase {phase.name} under "
        f"collective_mode={cfg.collective_mode}")


def platform_observation_size(cfg: GameConfig) -> int:
    """6 globals + 4 per worker + 5 contract (+ 2 per worker if filter rates).

    Plus, when the platform is shown membership, a seen-it-yet flag and one
    entry per worker.
    """
    size = 6 + 4 * cfg.n_workers + 5
    if cfg.platform_sees_filter_rates:
        size += 2 * cfg.n_workers
    if cfg.collective_enabled and cfg.platform_sees_membership:
        size += 1 + cfg.n_workers
    return size


def collective_observation_size(cfg: GameConfig) -> int:
    """9 globals + the member mask + one worker vector per worker + the mode."""
    return len(collective_observation_labels(cfg))


#: Names of the platform observation vector's entries, in order.
def platform_observation_labels(cfg: GameConfig) -> list[str]:
    out = ["t", "dataset_size", "last_training_size", "previous_ai_profit",
           "ai_count", "ai_mean_valuation"]
    for i in range(cfg.n_workers):
        out += [f"w{i}_count", f"w{i}_mean_valuation", f"w{i}_royalty_rate",
                f"w{i}_progress"]
    out += ["contract_active", "contract_required", "contract_lump_sum",
            "contract_royalty", "contract_remaining_turns"]
    if cfg.platform_sees_filter_rates:
        for i in range(cfg.n_workers):
            out += [f"w{i}_filter_rate", f"w{i}_recording_count"]
    if cfg.collective_enabled and cfg.platform_sees_membership:
        out += ["membership_known"]
        out += [f"w{i}_is_member" for i in range(cfg.n_workers)]
    return out


#: Size of the worker observation vector; the labels live with the encoding,
#: in :mod:`labor.observations`, and are re-exported here.
WORKER_OBSERVATION_SIZE = WORKER_OBSERVATION_WIDTH


def observation_space(cfg: GameConfig, agent: str) -> gs.Box:
    """A flat Box.  Bounds are generous; nothing here is normalized."""
    if agent == PLATFORM:
        size = platform_observation_size(cfg)
    elif agent == COLLECTIVE:
        size = collective_observation_size(cfg)
    else:
        size = WORKER_OBSERVATION_SIZE
    return gs.Box(low=-_BIG, high=_BIG, shape=(size,), dtype=np.float32)
