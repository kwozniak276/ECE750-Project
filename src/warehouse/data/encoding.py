"""State to fixed-size feature vector, following the paper's boolean facts.

    agent position        one-hot over free cells
    each box's position   one-hot over free cells, per box id
    carried flag          one-hot over box ids, plus one slot for empty hands

A carried box is encoded at the agent's cell, with the carried flag saying so.
Because the layout and the goal are fixed, the width is fixed too, so there is
no padding or masking to get wrong.

Ferber et al. found architecture secondary to sampling, and the same goes for
the encoding. Do not spend time here.
"""
from __future__ import annotations

import numpy as np

from ..env.state import State


class Encoder:
    def __init__(self, layout) -> None:
        self.layout = layout
        self.n_free = len(layout.free)
        self.n_boxes = layout.n_boxes
        self.free_index = layout.free_index
        self.width = self.n_free * (1 + self.n_boxes) + self.n_boxes + 1

    def __call__(self, state: State) -> np.ndarray:
        v = np.zeros(self.width, dtype=np.float32)
        v[self.free_index[state.agent]] = 1.0
        base = self.n_free
        for b in range(self.n_boxes):
            cell = state.box_cell(b)
            v[base + b * self.n_free + self.free_index[cell]] = 1.0
        flag = self.n_free * (1 + self.n_boxes)
        v[flag + (self.n_boxes if state.carried < 0 else state.carried)] = 1.0
        return v

    def batch(self, states) -> np.ndarray:
        out = np.zeros((len(states), self.width), dtype=np.float32)
        for i, s in enumerate(states):
            out[i] = self(s)
        return out
