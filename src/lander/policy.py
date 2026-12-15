"""The AI: a small MLP trained to copy what workers did.

8 -> 64 -> 64 -> 4, ReLU, trained with cross-entropy.  At deployment the
policy takes the argmax logit, so a deployed model is deterministic.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

OBS_DIM = 8
N_ACTIONS = 4


class MLP(nn.Module):
    """8 -> hidden -> hidden -> 4."""

    def __init__(self, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(OBS_DIM, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, N_ACTIONS),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BCPolicy:
    """A trained model wearing the same ``act`` interface as a worker.

    Inputs are standardized with statistics taken from the training set only;
    the statistics travel with the model so deployment matches training.
    """

    def __init__(self, model: MLP, mean: np.ndarray | None = None,
                 std: np.ndarray | None = None, name: str = "ai",
                 meta: dict | None = None) -> None:
        self.model = model.eval()
        self.mean = np.zeros(OBS_DIM, np.float32) if mean is None else np.asarray(mean, np.float32)
        self.std = np.ones(OBS_DIM, np.float32) if std is None else np.asarray(std, np.float32)
        self.name = name
        self.meta = meta or {}

    @torch.no_grad()
    def act(self, s: np.ndarray, rng: np.random.Generator | None = None) -> int:
        x = (np.asarray(s, np.float32) - self.mean) / self.std
        logits = self.model(torch.from_numpy(x).unsqueeze(0))
        return int(torch.argmax(logits, dim=1).item())

    @torch.no_grad()
    def act_batch(self, states: np.ndarray) -> np.ndarray:
        x = (np.asarray(states, np.float32) - self.mean) / self.std
        return self.model(torch.from_numpy(x)).argmax(dim=1).numpy()

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "hidden": self.model.net[0].out_features,
                "mean": self.mean,
                "std": self.std,
                "name": self.name,
                "meta": self.meta,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "BCPolicy":
        blob = torch.load(path, map_location="cpu", weights_only=False)
        model = MLP(hidden=blob.get("hidden", 64))
        model.load_state_dict(blob["state_dict"])
        return cls(model, blob["mean"], blob["std"],
                   blob.get("name", "ai"), blob.get("meta"))


class RandomPolicy:
    """Uniform random actions, for the floor of the learning curve."""

    name = "random"

    def act(self, s: np.ndarray, rng: np.random.Generator | None = None) -> int:
        if rng is None:
            rng = np.random.default_rng()
        return int(rng.integers(N_ACTIONS))
