"""What each agent is asked, in each phase, as a list of masked categoricals.

The game asks a different question in every phase, with a different action
space, and only some agents are asked at all.  A learner needs one uniform
description of all of that, discovered from the game rather than hard-coded,
so that the collective-action extension (two new phases, one new agent) costs
this package nothing but a registry entry.

Everything an action space can be here is a product of categorical choices:
``Discrete(n)`` is one, ``MultiDiscrete(nvec)`` is several.  So one
:class:`PhaseSpec` -- a list of component sizes plus a plan for turning
``game.action_mask(agent)`` into one boolean vector per component -- describes
any phase any agent can be asked about.  A continuous wage (``wage_options
= None``) is the one thing that does not fit, and it is refused loudly.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from gymnasium import spaces as gs

from labor import spaces as labor_spaces
from labor.actions import PLATFORM, Phase

#: Agent name of the collective, once it exists.  Imported defensively so
#: this package runs against the current ``labor`` as well as the extended one.
try:                                            # pragma: no cover - trivial
    from labor.actions import COLLECTIVE
except ImportError:                             # pragma: no cover - current code
    COLLECTIVE = "collective"


def agent_kind(agent: str) -> str:
    if agent == PLATFORM:
        return "platform"
    if agent == COLLECTIVE:
        return "collective"
    return "worker"


# --------------------------------------------------------------------- #
# Component naming
# --------------------------------------------------------------------- #

#: Component names per (agent kind, phase name), in the order the flat action
#: encoding expects them.  A name repeated k times means k binary components
#: gated by one mask array of length k (``offer_job``, ``eligible``).  Phases
#: that do not appear here fall back to inference from the first mask seen.
COMPONENT_NAMES: dict[tuple[str, str], list[str] | str] = {
    ("platform", "PREPARE"): ["retrain", "num_ai_tests"],
    ("platform", "MARKET"): "base_wage contract offer_job*N",
    ("worker", "ACCEPT"): ["decision"],
    ("worker", "SUBMIT"): ["decision"],
    # --- the collective-action extension; see sandbox/plan/INTERFACE.md ----
    ("worker", "MEMBERSHIP"): ["decision"],
    ("collective", "COLLECTIVE"): "approve eligible*N",
}


def _expand(names, n_workers: int, n_components: int) -> list[str]:
    if isinstance(names, str):
        out: list[str] = []
        for tok in names.split():
            if tok.endswith("*N"):
                out += [tok[:-2]] * n_workers
            else:
                out.append(tok)
        names = out
    names = list(names)
    if len(names) != n_components:
        raise ValueError(
            f"component name list {names} does not match {n_components} "
            f"action components"
        )
    return names


# --------------------------------------------------------------------- #
# PhaseSpec
# --------------------------------------------------------------------- #

@dataclass
class PhaseSpec:
    """One (agent, phase) question: sizes of its categorical components."""

    agent: str
    phase: Phase
    sizes: list[int]
    names: list[str]
    #: ``(mask_key, kind, slot)`` per component.  ``kind`` is ``"direct"``
    #: (the mask array *is* this component's mask) or ``"gate"`` (a binary
    #: component whose option 1 is allowed iff ``mask[slot]``).  A ``None``
    #: key means "no mask known": every option is legal.
    plan: list[tuple[str | None, str, int]] = field(default_factory=list)
    inferred: bool = False

    @property
    def n_components(self) -> int:
        return len(self.sizes)

    @property
    def total_logits(self) -> int:
        return int(sum(self.sizes))

    @property
    def offsets(self) -> list[int]:
        cached = self.__dict__.get("_offsets")
        if cached is None:
            out, acc = [], 0
            for s in self.sizes:
                out.append(acc)
                acc += s
            cached = self.__dict__["_offsets"] = out
        return cached

    # ------------------------------------------------------------------ #

    def mask_vector(self, mask_dict: dict[str, np.ndarray]) -> np.ndarray:
        """Flatten ``game.action_mask(agent)`` to one 0/1 row of logits.

        The result has :attr:`total_logits` entries, laid out component after
        component, and is what gets written onto the logits before the
        softmax.  A component the mask says nothing about is fully open.
        """
        if self.inferred or not self.plan:
            self._infer(mask_dict)
        out = np.ones(self.total_logits, dtype=np.float32)
        for k, (key, kind, slot) in enumerate(self.plan):
            if key is None or key not in mask_dict:
                continue
            m = np.asarray(mask_dict[key]).ravel()
            off, n = self.offsets[k], self.sizes[k]
            if kind == "direct":
                if len(m) != n:
                    continue
                out[off:off + n] = (m > 0).astype(np.float32)
            else:                                   # "gate"
                if slot >= len(m):
                    continue
                out[off + 1] = float(m[slot] > 0)
        # Never hand the policy a fully closed component: that would be a
        # softmax over nothing.  Loud, because it means the plan is wrong.
        for k in range(self.n_components):
            off, n = self.offsets[k], self.sizes[k]
            if not out[off:off + n].any():
                warnings.warn(
                    f"{self.agent}/{self.phase.name}: component "
                    f"{self.names[k]!r} fully masked; opening it",
                    RuntimeWarning, stacklevel=2)
                out[off:off + n] = 1.0
        return out

    # ------------------------------------------------------------------ #

    def _infer(self, mask_dict: dict[str, np.ndarray]) -> None:
        """Last-resort plan for a phase nobody registered names for.

        Walks the mask arrays in order and consumes components greedily: an
        array as long as the next component is that component's mask; an
        array as long as a run of binary components gates each of them.
        """
        plan: list[tuple[str | None, str, int]] = [(None, "direct", 0)] * self.n_components
        k = 0
        for key, raw in mask_dict.items():
            m = np.asarray(raw).ravel()
            if k < self.n_components and len(m) == self.sizes[k]:
                plan[k] = (key, "direct", 0)
                k += 1
                continue
            run = 0
            while k + run < self.n_components and self.sizes[k + run] == 2 and run < len(m):
                run += 1
            if run == len(m) and run > 0:
                for j in range(run):
                    plan[k + j] = (key, "gate", j)
                k += run
        self.plan = plan
        self.inferred = False
        if self.names and self.names[0].startswith("comp"):
            self.names = [p[0] or n for p, n in zip(plan, self.names)]


def build_phase_spec(cfg, agent: str, phase: Phase) -> PhaseSpec | None:
    """Describe ``agent``'s action in ``phase``, or ``None`` if it never acts."""
    try:
        space = labor_spaces.action_space(cfg, agent, phase)
    except (ValueError, KeyError):
        return None
    if isinstance(space, gs.Discrete):
        sizes = [int(space.n)]
    elif isinstance(space, gs.MultiDiscrete):
        sizes = [int(v) for v in np.asarray(space.nvec).ravel()]
    elif isinstance(space, gs.MultiBinary):
        sizes = [2] * int(space.n)
    else:
        raise TypeError(
            f"{agent}/{phase.name} advertises {type(space).__name__}, which is "
            f"not a product of categoricals.  For the platform this means "
            f"GameConfig.wage_options is None: set a wage grid to train."
        )

    key = (agent_kind(agent), phase.name)
    spec = PhaseSpec(agent=agent, phase=phase, sizes=sizes, names=[])
    if key in COMPONENT_NAMES:
        spec.names = _expand(COMPONENT_NAMES[key], cfg.n_workers, len(sizes))
        counts: dict[str, int] = {}
        for n in spec.names:
            counts[n] = counts.get(n, 0) + 1
        seen: dict[str, int] = {}
        plan = []
        for n in spec.names:
            if counts[n] == 1:
                plan.append((n, "direct", 0))
            else:
                j = seen.get(n, 0)
                seen[n] = j + 1
                plan.append((n, "gate", j))
        spec.plan = plan
    else:
        warnings.warn(
            f"no registered component names for {key}; inferring the action "
            f"mask layout from the first mask seen", RuntimeWarning, stacklevel=2)
        spec.names = [f"comp{i}" for i in range(len(sizes))]
        spec.inferred = True
    return spec


# --------------------------------------------------------------------- #
# AgentSpec
# --------------------------------------------------------------------- #

@dataclass
class AgentSpec:
    """Everything a learner needs to know about one agent.

    ``phases`` is discovered by asking :mod:`labor.spaces` about every
    decision phase, so an agent that gains a phase gains it here for free.
    """

    name: str
    kind: str
    obs_dim: int
    phases: list[Phase]
    specs: dict[int, PhaseSpec]
    #: Extra features appended to the raw observation: phase one-hot, and an
    #: agent one-hot when worker parameters are shared.
    extra_dim: int = 0

    @property
    def input_dim(self) -> int:
        return self.obs_dim + len(self.phases) + self.extra_dim

    @property
    def max_components(self) -> int:
        return max(s.n_components for s in self.specs.values())

    @property
    def max_logits(self) -> int:
        return max(s.total_logits for s in self.specs.values())

    def phase_index(self, phase: Phase) -> int:
        return self.phases.index(phase)


def decision_phases() -> list[Phase]:
    """Phases in which somebody may be asked to act, current enum or extended."""
    try:
        from labor.actions import DECISION_PHASES
        return list(DECISION_PHASES)
    except ImportError:                              # pragma: no cover
        return [p for p in Phase if p.name not in ("SETTLE", "TERMINATE")]


def build_agent_specs(cfg, agents: list[str], extra_dim: int = 0
                      ) -> dict[str, AgentSpec]:
    """One :class:`AgentSpec` per agent the game lists."""
    out: dict[str, AgentSpec] = {}
    for agent in agents:
        specs: dict[int, PhaseSpec] = {}
        phases: list[Phase] = []
        for phase in decision_phases():
            s = build_phase_spec(cfg, agent, phase)
            if s is not None:
                specs[int(phase)] = s
                phases.append(phase)
        if not phases:
            continue
        obs_dim = int(labor_spaces.observation_space(cfg, agent).shape[0])
        out[agent] = AgentSpec(
            name=agent, kind=agent_kind(agent), obs_dim=obs_dim,
            phases=phases, specs=specs,
            extra_dim=extra_dim if agent_kind(agent) == "worker" else 0,
        )
    return out
