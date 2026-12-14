"""Neural heuristic. The AI's h. Left unimplemented until the training stage.

Expect systematic overestimation once it exists: every training label is the
remaining cost along some worker's actual path, which is an upper bound on h*
and never below it. The learned heuristic is therefore inadmissible, the
search is effectively greedier than its nominal weight, and incumbent pruning
can discard the optimum.

If the forward pass becomes the bottleneck, batch evaluations across newly
generated successors rather than reaching for another language.
"""
from __future__ import annotations

from ..env.state import State
from .base import Heuristic


class LearnedHeuristic(Heuristic):
    name = "learned"

    def __init__(self, model, layout, device: str = "cpu") -> None:
        super().__init__()
        self.model = model
        self.layout = layout
        self.device = device

    def value(self, state: State) -> float:
        raise NotImplementedError("implemented with the training stage")
