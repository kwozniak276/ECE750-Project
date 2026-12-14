"""Recorded work, and the training pairs it yields.

``T - t`` is the remaining cost along *this* worker's solution. It is an upper
bound on the true cost-to-goal and never below it, which mirrors Property 3.1
of Bettker et al. Do not replace it with a computed optimum: the gap between
the two is precisely the signal about worker aptitude that the project is
meant to study.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from ..env.actions import Action
from ..env.state import State


@dataclass
class Trace:
    """One completed job, as handed to the platform under a recording contract."""

    instance_id: int
    agent_name: str
    budget: int
    weight: float
    states: list[State]
    actions: list[Action]
    cost: int
    expansions: int = 0
    h_evals: int = 0
    n_incumbents: int = 0
    exhausted: bool = False
    noise: float = 0.0
    seed: int = 0

    def samples(self) -> list[tuple[State, int]]:
        """``(s_t, T - t)`` for every step, the recording contract's yield."""
        T = self.cost
        return [(s, T - t) for t, s in enumerate(self.states)]

    def outcome_sample(self) -> tuple[State, int]:
        """``(s_0, T)``, all an ordinary contract reveals."""
        return (self.states[0], self.cost)

    def to_json(self) -> dict:
        return {
            "instance_id": self.instance_id,
            "agent_name": self.agent_name,
            "budget": self.budget,
            "weight": self.weight,
            "cost": self.cost,
            "expansions": self.expansions,
            "h_evals": self.h_evals,
            "n_incumbents": self.n_incumbents,
            "exhausted": self.exhausted,
            "noise": self.noise,
            "seed": self.seed,
            "states": [s.to_json() for s in self.states],
            "actions": [int(a) for a in self.actions],
        }

    @staticmethod
    def from_json(d: dict) -> "Trace":
        return Trace(
            instance_id=int(d["instance_id"]),
            agent_name=d["agent_name"],
            budget=int(d["budget"]),
            weight=float(d["weight"]),
            states=[State.from_json(x) for x in d["states"]],
            actions=[Action(a) for a in d["actions"]],
            cost=int(d["cost"]),
            expansions=int(d.get("expansions", 0)),
            h_evals=int(d.get("h_evals", 0)),
            n_incumbents=int(d.get("n_incumbents", 0)),
            exhausted=bool(d.get("exhausted", False)),
            noise=float(d.get("noise", 0.0)),
            seed=int(d.get("seed", 0)),
        )


@dataclass
class RunFile:
    """Everything one worker produced over one scenario file."""

    scenario: str
    layout: dict
    agent_name: str
    budget: int
    weight: float
    traces: list[Trace] = field(default_factory=list)
    attempted: int = 0

    @property
    def coverage(self) -> float:
        return len(self.traces) / self.attempted if self.attempted else 0.0

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "scenario": self.scenario,
                    "layout": self.layout,
                    "agent_name": self.agent_name,
                    "budget": self.budget,
                    "weight": self.weight,
                    "attempted": self.attempted,
                    "traces": [t.to_json() for t in self.traces],
                },
                indent=1,
            )
        )
        return path

    @staticmethod
    def load(path: str | Path) -> "RunFile":
        d = json.loads(Path(path).read_text())
        return RunFile(
            scenario=d["scenario"],
            layout=d["layout"],
            agent_name=d["agent_name"],
            budget=int(d["budget"]),
            weight=float(d["weight"]),
            attempted=int(d.get("attempted", len(d["traces"]))),
            traces=[Trace.from_json(t) for t in d["traces"]],
        )
