"""Saving and loading worker demonstrations.

One ``.npz`` holds every trace one worker produced, with an index so the
variable-length episodes can be sliced back out.  The finished-product fields
(reward, outcome) ride along, because they are available whether or not the
actions are.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

from lander.rollout import EpisodeResult


def save_demos(demos: Sequence[EpisodeResult], path: str | Path,
               meta: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lengths = np.array([len(d.actions) for d in demos], dtype=np.int64)
    states = (np.concatenate([d.states for d in demos], axis=0)
              if demos else np.empty((0, 8), np.float32))
    actions = (np.concatenate([d.actions for d in demos], axis=0)
               if demos else np.empty((0,), np.int64))
    np.savez_compressed(
        path,
        states=states.astype(np.float32),
        actions=actions.astype(np.int64),
        lengths=lengths,
        seeds=np.array([d.seed for d in demos], dtype=np.int64),
        rewards=np.array([d.reward for d in demos], dtype=np.float64),
        steps=np.array([d.steps for d in demos], dtype=np.int64),
        outcomes=np.array([d.outcome for d in demos], dtype=object),
        meta=np.array(json.dumps(meta or {})),
    )


def load_demos(path: str | Path) -> tuple[list[EpisodeResult], dict]:
    with np.load(path, allow_pickle=True) as z:
        lengths = z["lengths"]
        bounds = np.concatenate([[0], np.cumsum(lengths)])
        demos = [
            EpisodeResult(
                seed=int(z["seeds"][i]),
                reward=float(z["rewards"][i]),
                steps=int(z["steps"][i]),
                outcome=str(z["outcomes"][i]),
                states=z["states"][bounds[i]:bounds[i + 1]],
                actions=z["actions"][bounds[i]:bounds[i + 1]],
            )
            for i in range(len(lengths))
        ]
        meta = json.loads(str(z["meta"]))
    return demos, meta
