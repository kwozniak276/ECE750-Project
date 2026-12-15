"""Behaviour cloning: turn purchased work traces into a deployable policy.

Every (state, action) pair in a purchased trace is one supervised example.
Nothing but the worker's own action is ever used as a label -- the platform
never sees an optimal action, only what the worker did.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from lander.policy import MLP, BCPolicy, OBS_DIM
from lander.rollout import EpisodeResult


@dataclass
class TrainConfig:
    epochs: int = 40
    batch_size: int = 64
    lr: float = 1e-3
    hidden: int = 64
    val_frac: float = 0.1
    standardize: bool = True
    seed: int = 0


def demos_to_dataset(demos: Sequence[EpisodeResult]) -> tuple[np.ndarray, np.ndarray]:
    """Flatten a list of traces into (states, actions)."""
    if not demos:
        return np.empty((0, OBS_DIM), np.float32), np.empty((0,), np.int64)
    X = np.concatenate([d.states for d in demos], axis=0).astype(np.float32)
    y = np.concatenate([d.actions for d in demos], axis=0).astype(np.int64)
    return X, y


def train_bc(X: np.ndarray, y: np.ndarray, cfg: TrainConfig = TrainConfig(),
             name: str = "ai") -> tuple[BCPolicy, dict]:
    """Fit the MLP to (state, action) pairs.

    A small validation split is held out from the pairs and the weights with
    the best validation loss are the ones returned, which keeps the tiny
    datasets at the left end of the learning curve from being overfitted into
    noise.
    """
    t0 = time.time()
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    n = len(X)
    if n == 0:
        raise ValueError("no training pairs")

    order = rng.permutation(n)
    n_val = int(round(cfg.val_frac * n))
    n_val = min(max(n_val, 1), max(n - 1, 1)) if n > 1 else 0
    val_idx, train_idx = order[:n_val], order[n_val:]
    Xtr, ytr = X[train_idx], y[train_idx]
    Xva, yva = X[val_idx], y[val_idx]

    if cfg.standardize:
        mean = Xtr.mean(axis=0)
        std = Xtr.std(axis=0)
        std[std < 1e-6] = 1.0
    else:
        mean = np.zeros(OBS_DIM, np.float32)
        std = np.ones(OBS_DIM, np.float32)

    Xtr_t = torch.from_numpy(((Xtr - mean) / std).astype(np.float32))
    ytr_t = torch.from_numpy(ytr)
    Xva_t = torch.from_numpy(((Xva - mean) / std).astype(np.float32)) if n_val else None
    yva_t = torch.from_numpy(yva) if n_val else None

    model = MLP(hidden=cfg.hidden)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.CrossEntropyLoss()

    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    best_val = float("inf")
    history = []

    n_tr = len(Xtr_t)
    for epoch in range(cfg.epochs):
        model.train()
        perm = torch.randperm(n_tr)
        running = 0.0
        for i in range(0, n_tr, cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            opt.zero_grad()
            loss = loss_fn(model(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
            running += float(loss.detach()) * len(idx)
        train_loss = running / max(n_tr, 1)

        if Xva_t is not None:
            model.eval()
            with torch.no_grad():
                logits = model(Xva_t)
                val_loss = float(loss_fn(logits, yva_t))
                val_acc = float((logits.argmax(1) == yva_t).float().mean())
            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            val_loss, val_acc = float("nan"), float("nan")
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_loss": val_loss, "val_acc": val_acc})

    model.load_state_dict(best_state)
    policy = BCPolicy(model, mean, std, name=name)
    stats = {
        "n_pairs": int(n),
        "n_train": int(n_tr),
        "n_val": int(n_val),
        "best_val_loss": best_val,
        "final_val_acc": history[-1]["val_acc"] if history else float("nan"),
        "train_seconds": time.time() - t0,
        "action_counts": np.bincount(y, minlength=4).tolist(),
        "history": history,
    }
    policy.meta = {k: v for k, v in stats.items() if k != "history"}
    return policy, stats


def train_from_demos(demos: Sequence[EpisodeResult], cfg: TrainConfig = TrainConfig(),
                     name: str = "ai") -> tuple[BCPolicy, dict]:
    X, y = demos_to_dataset(demos)
    policy, stats = train_bc(X, y, cfg, name=name)
    stats["n_demos"] = len(demos)
    policy.meta["n_demos"] = len(demos)
    return policy, stats
