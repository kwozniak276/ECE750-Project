"""Experiment configuration, loaded from configs/*.yaml."""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .env.layout import Layout, make_layout


@dataclass
class Config:
    name: str
    width: int
    height: int
    n_boxes: int
    shelf_density: float
    weight: float
    worker_budgets: list[int]
    ai_budget: int
    n_instances: int
    n_train: int
    worker_noise: float | list[float] = 0.0
    """Off-heuristic expansion probability: one value, or one per budget."""
    worker_seed: int = 0
    layout_seed: int = 0
    instance_seed: int = 1

    @staticmethod
    def load(path: str | Path) -> "Config":
        return Config(**yaml.safe_load(Path(path).read_text()))

    def build_layout(self) -> Layout:
        """The one layout every instance and every worker shares."""
        return make_layout(
            self.width,
            self.height,
            self.n_boxes,
            self.shelf_density,
            random.Random(self.layout_seed),
        )
