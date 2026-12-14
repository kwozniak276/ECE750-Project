"""One job, as it was handed out and as it came back.

A run is one worker's attempt at one scenario: who took it, whether they
finished, what it cost them and the actions they walked. One file, one job,
failures included -- a worker who takes a job and runs out of budget is an
observable event, and the expansions they burned are the only thing they
produced.

The states along the path are not stored. Replaying the actions through the
transition function rebuilds them in about a tenth of a millisecond, and a
replay that does not land on the goal in ``cost`` steps raises, which is the
point: the file cannot quietly encode a path the environment would never have
allowed, and a change to the mechanics breaks every old record loudly instead
of corrupting the training data in silence.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from ..env.actions import Action, apply
from ..env.state import State, is_goal
from .scenario import Scenario


@dataclass(frozen=True)
class Worker:
    """Who did the job. The aptitude dials are the experiment's variables."""

    name: str
    budget: int
    """Expansions the worker was allowed: its aptitude."""
    noise: float = 0.0
    """Probability of an off-heuristic expansion."""
    weight: float = 2.0
    seed: int = 0

    def to_json(self) -> dict:
        return {
            "name": self.name,
            "budget": self.budget,
            "noise": self.noise,
            "weight": self.weight,
            "seed": self.seed,
        }

    @staticmethod
    def from_json(d: dict) -> "Worker":
        return Worker(
            name=d["name"],
            budget=int(d["budget"]),
            noise=float(d.get("noise", 0.0)),
            weight=float(d.get("weight", 2.0)),
            seed=int(d.get("seed", 0)),
        )


@dataclass
class Run:
    """One worker's attempt at one scenario."""

    scenario: Scenario
    worker: Worker
    solved: bool
    cost: int | None
    actions: list[Action] = field(default_factory=list)
    expansions: int = 0
    """Search effort. Not recoverable from the path, and the only output of
    a job that was never finished."""
    h_evals: int = 0
    n_incumbents: int = 0
    exhausted: bool = False
    """True when the search proved its solution optimal."""

    _states: list[State] | None = field(default=None, repr=False, compare=False)

    # ---- building -------------------------------------------------------
    @staticmethod
    def record(scenario: Scenario, worker: Worker, result) -> "Run":
        """From a :class:`~warehouse.search.awastar.SearchResult`."""
        plan = result.best
        return Run(
            scenario=scenario,
            worker=worker,
            solved=result.solved,
            cost=plan.cost if plan else None,
            actions=list(plan.actions) if plan else [],
            expansions=result.expansions,
            h_evals=result.h_evals,
            n_incumbents=len(result.incumbents),
            exhausted=result.exhausted,
        )

    # ---- the path -------------------------------------------------------
    def states(self) -> list[State]:
        """Replay the actions to rebuild the path, checking it as it goes.

        Raises if an action is illegal, or if a solved run fails to end on
        the goal in ``cost`` steps.
        """
        if self._states is None:
            layout = self.scenario.layout
            state = self.scenario.start
            out = [state]
            for action in self.actions:
                state = apply(layout, state, action)
                out.append(state)
            if self.solved:
                if not is_goal(layout, state):
                    raise ValueError(
                        f"{self.scenario.name}: the actions do not reach the goal"
                    )
                if self.cost != len(self.actions):
                    raise ValueError(
                        f"{self.scenario.name}: cost {self.cost} but "
                        f"{len(self.actions)} actions"
                    )
            self._states = out
        return self._states

    # ---- serialisation ---------------------------------------------------
    def to_json(self) -> dict:
        return {
            "scenario": self.scenario.name,
            "setup": self.scenario.to_json(),
            "worker": self.worker.to_json(),
            "solved": self.solved,
            "cost": self.cost,
            "actions": [int(a) for a in self.actions],
            "expansions": self.expansions,
            "h_evals": self.h_evals,
            "n_incumbents": self.n_incumbents,
            "exhausted": self.exhausted,
        }

    @staticmethod
    def from_json(d: dict) -> "Run":
        scenario = Scenario.from_json(d["setup"])
        scenario.name = d.get("scenario", "")
        return Run(
            scenario=scenario,
            worker=Worker.from_json(d["worker"]),
            solved=bool(d["solved"]),
            cost=None if d.get("cost") is None else int(d["cost"]),
            actions=[Action(a) for a in d.get("actions", ())],
            expansions=int(d.get("expansions", 0)),
            h_evals=int(d.get("h_evals", 0)),
            n_incumbents=int(d.get("n_incumbents", 0)),
            exhausted=bool(d.get("exhausted", False)),
        )

    def dumps(self) -> str:
        """One field per line, nothing exploded across lines. Valid JSON."""
        setup = self.scenario.dumps().rstrip().splitlines()
        setup = setup[0] + "\n" + "\n".join("  " + line for line in setup[1:])
        return (
            "{\n"
            f'  "scenario": {json.dumps(self.scenario.name)},\n'
            f'  "setup": {setup},\n'
            f'  "worker": {json.dumps(self.worker.to_json())},\n'
            f'  "solved": {json.dumps(self.solved)},\n'
            f'  "cost": {json.dumps(self.cost)},\n'
            f'  "actions": {json.dumps([int(a) for a in self.actions])},\n'
            f'  "expansions": {self.expansions},\n'
            f'  "h_evals": {self.h_evals},\n'
            f'  "n_incumbents": {self.n_incumbents},\n'
            f'  "exhausted": {json.dumps(self.exhausted)}\n'
            "}\n"
        )

    @property
    def filename(self) -> str:
        """What this record is called on disk: ``run_<scenario>.json``."""
        return f"run_{self.scenario.name}.json"

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.dumps())
        return path

    @staticmethod
    def load(path: str | Path) -> "Run":
        return Run.from_json(json.loads(Path(path).read_text()))


def load_runs(path: str | Path) -> list[Run]:
    """Runs from one file, or from every file under a directory."""
    path = Path(path)
    if path.is_file():
        return [Run.load(path)]
    if not path.is_dir():
        raise FileNotFoundError(f"no such run file or directory: {path}")
    paths = sorted(path.rglob("run_*.json")) or sorted(path.rglob("*.json"))
    if not paths:
        raise FileNotFoundError(f"no run files in {path}/")
    return [Run.load(p) for p in paths]
