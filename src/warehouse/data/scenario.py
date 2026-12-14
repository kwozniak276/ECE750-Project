"""A scenario: one starting state of the warehouse, and nothing else.

A scenario is the complete description of one job as it is handed out: the
grid, where the shelves stand, where the boxes start, where each box has to
end up, and where the worker starts. Box ``i`` belongs on target ``i``.

One file holds one scenario. Positions are ``[row, col]`` pairs, which is what
the file is for: a human can read it. Everything derived from those positions
-- free cells, adjacency, flat indices -- is rebuilt on load and never stored.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from ..env.layout import Layout
from ..env.state import NO_BOX, State

Cell = tuple[int, int]


@dataclass(eq=True)
class Scenario:
    """One starting state of the warehouse, in ``(row, col)`` coordinates."""

    width: int
    height: int
    worker: Cell
    boxes: tuple[Cell, ...]
    targets: tuple[Cell, ...]
    shelves: tuple[Cell, ...] = ()

    name: str = field(default="", compare=False)
    """The file it came from, stem only. Not part of the file's contents."""

    def __post_init__(self) -> None:
        self.worker = tuple(self.worker)
        self.boxes = tuple(tuple(b) for b in self.boxes)
        self.targets = tuple(tuple(t) for t in self.targets)
        self.shelves = tuple(sorted(tuple(s) for s in self.shelves))

    # ---- coordinates ----------------------------------------------------
    @property
    def n_boxes(self) -> int:
        return len(self.boxes)

    def flat(self, cell: Cell) -> int:
        """``(row, col)`` to the flat index the engine works in."""
        return cell[0] * self.width + cell[1]

    # ---- the engine's view ----------------------------------------------
    @cached_property
    def layout(self) -> Layout:
        """The static part: grid, blocked cells, per-box destinations."""
        return Layout(
            width=self.width,
            height=self.height,
            shelves=frozenset(self.flat(s) for s in self.shelves),
            targets=tuple(self.flat(t) for t in self.targets),
        )

    @cached_property
    def start(self) -> State:
        """The varying part: worker and boxes placed, hands empty."""
        return State(self.flat(self.worker), tuple(self.flat(b) for b in self.boxes), NO_BOX)

    @staticmethod
    def over(layout, start: State, name: str = "") -> "Scenario":
        """A scenario describing ``start`` on ``layout``. Mostly for tests."""
        def rc(cell: int) -> Cell:
            return divmod(cell, layout.width)

        return Scenario(
            width=layout.width,
            height=layout.height,
            worker=rc(start.agent),
            boxes=tuple(rc(start.box_cell(b)) for b in range(len(start.boxes))),
            targets=tuple(rc(t) for t in layout.targets),
            shelves=tuple(rc(s) for s in sorted(layout.shelves)),
            name=name,
        )

    # ---- serialisation ---------------------------------------------------
    def to_json(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "worker": list(self.worker),
            "boxes": [list(b) for b in self.boxes],
            "targets": [list(t) for t in self.targets],
            "shelves": [list(s) for s in self.shelves],
        }

    @staticmethod
    def from_json(d: dict) -> "Scenario":
        return Scenario(
            width=int(d["width"]),
            height=int(d["height"]),
            worker=tuple(d["worker"]),
            boxes=tuple(tuple(b) for b in d["boxes"]),
            targets=tuple(tuple(t) for t in d["targets"]),
            shelves=tuple(tuple(s) for s in d.get("shelves", ())),
        )

    def dumps(self) -> str:
        """One field per line, coordinate pairs kept inline. Valid JSON."""
        def pair(c) -> str:
            return f"[{c[0]}, {c[1]}]"

        def pairs(cs) -> str:
            return "[" + ", ".join(pair(c) for c in cs) + "]"

        return (
            "{\n"
            f'  "width": {self.width},\n'
            f'  "height": {self.height},\n'
            f'  "worker": {pair(self.worker)},\n'
            f'  "boxes": {pairs(self.boxes)},\n'
            f'  "targets": {pairs(self.targets)},\n'
            f'  "shelves": {pairs(self.shelves)}\n'
            "}\n"
        )

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.dumps())
        return path

    @staticmethod
    def load(path: str | Path) -> "Scenario":
        path = Path(path)
        scenario = Scenario.from_json(json.loads(path.read_text()))
        scenario.name = path.stem
        return scenario


def save_all(scenarios, out_dir: str | Path, stem: str = "scenario") -> list[Path]:
    """Write one file per scenario, numbered, into ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pad = max(3, len(str(len(scenarios) - 1)))
    paths = []
    for i, scenario in enumerate(scenarios):
        scenario.name = f"{stem}_{i:0{pad}d}"
        paths.append(scenario.save(out_dir / f"{scenario.name}.json"))
    return paths


def load_scenarios(path: str | Path, stem: str = "scenario") -> list["Scenario"]:
    """Scenarios from one file, or from every file in a directory.

    A directory is read in file-name order, which is generation order.
    """
    path = Path(path)
    if path.is_file():
        return [Scenario.load(path)]
    if not path.is_dir():
        raise FileNotFoundError(f"no such scenario file or directory: {path}")
    paths = sorted(path.glob(f"{stem}_*.json")) or sorted(path.glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"no scenario files in {path}/")
    return [Scenario.load(p) for p in paths]
