"""Scenario files: a fixed layout, a fixed goal, and a list of starts.

One file is one job set. Workers of every aptitude are run against the same
file so that aptitude is the only thing varying, and the file is written to
disk so the same jobs can be replayed across training runs.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from ..env.layout import Layout
from ..env.state import State


@dataclass
class Scenario:
    name: str
    layout: Layout
    instances: list[State] = field(default_factory=list)
    seed: int = 0

    def __len__(self) -> int:
        return len(self.instances)

    def split(self, n_train: int) -> tuple["Scenario", "Scenario"]:
        """Cut into a training set and a held-out evaluation set."""
        return (
            Scenario(f"{self.name}:train", self.layout, self.instances[:n_train], self.seed),
            Scenario(f"{self.name}:test", self.layout, self.instances[n_train:], self.seed),
        )

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "name": self.name,
                    "seed": self.seed,
                    "layout": self.layout.to_json(),
                    "instances": [s.to_json() for s in self.instances],
                },
                indent=1,
            )
        )
        return path

    @staticmethod
    def load(path: str | Path) -> "Scenario":
        d = json.loads(Path(path).read_text())
        return Scenario(
            name=d["name"],
            layout=Layout.from_json(d["layout"]),
            instances=[State.from_json(s) for s in d["instances"]],
            seed=int(d.get("seed", 0)),
        )
