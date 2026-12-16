"""One actor-critic per agent: a shared trunk, a head per phase.

An agent is asked different questions in different phases, so it cannot have
one action head.  It also should not have one network per phase: the thing a
platform learns about a workforce in the preparation phase is the same thing
it needs in the market phase.  So: one trunk over the observation (with the
phase one-hot appended, because the platform's observation vector is
otherwise identical in PREPARE and MARKET), one linear action head per phase,
and one value head.

Only the acting phase's head is touched on a given step, so only that head
gets a gradient from that step.  The trunk and the value head get gradients
from every step.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from marl.spec import AgentSpec

NEG = -1e8


def seed_torch(seed: int) -> None:
    """Seed every generator a network's construction and update will touch.

    Layer initialization goes through torch's *global* generator, not through
    any numpy ``Generator`` this package holds, so a run is reproducible from
    its config only if this is called before the first layer is built.  The
    checkpoint restores torch's RNG state on resume; this is the matching
    call at construction.
    """
    seed = int(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():                 # pragma: no cover - no GPU
        torch.cuda.manual_seed_all(seed)


def _layer(n_in: int, n_out: int, gain: float = np.sqrt(2.0)) -> nn.Linear:
    layer = nn.Linear(n_in, n_out)
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class RunningNorm:
    """Welford mean/variance over whatever is pushed through it."""

    def __init__(self, dim: int, clip: float = 10.0) -> None:
        self.mean = np.zeros(dim, dtype=np.float64)
        self.var = np.ones(dim, dtype=np.float64)
        self.count = 1e-4
        self.clip = float(clip)

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64).reshape(-1, self.mean.shape[0])
        if not len(x):
            return
        bm, bv, bc = x.mean(0), x.var(0), len(x)
        delta = bm - self.mean
        tot = self.count + bc
        self.mean += delta * bc / tot
        m_a = self.var * self.count
        m_b = bv * bc
        self.var = (m_a + m_b + delta ** 2 * self.count * bc / tot) / tot
        self.count = tot

    def __call__(self, x: np.ndarray) -> np.ndarray:
        z = (np.asarray(x, dtype=np.float64) - self.mean) / np.sqrt(self.var + 1e-8)
        return np.clip(z, -self.clip, self.clip).astype(np.float32)

    def state_dict(self) -> dict:
        return {"mean": self.mean.copy(), "var": self.var.copy(),
                "count": self.count, "clip": self.clip}

    def load_state_dict(self, d: dict) -> None:
        self.mean = np.asarray(d["mean"], dtype=np.float64).copy()
        self.var = np.asarray(d["var"], dtype=np.float64).copy()
        self.count = float(d["count"])
        self.clip = float(d.get("clip", 10.0))


class ReturnScaler:
    """Running scale for value targets, which here run into the thousands.

    Only the scale is learned, never a shift: subtracting a mean from a return
    would change what the value head means across updates.
    """

    def __init__(self) -> None:
        self.var = 1.0
        self.count = 1e-4

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64).ravel()
        if not len(x):
            return
        bv, bc = float((x ** 2).mean()), len(x)
        tot = self.count + bc
        self.var = (self.var * self.count + bv * bc) / tot
        self.count = tot

    @property
    def scale(self) -> float:
        return float(max(np.sqrt(self.var), 1e-6))

    def state_dict(self) -> dict:
        return {"var": self.var, "count": self.count}

    def load_state_dict(self, d: dict) -> None:
        self.var = float(d["var"])
        self.count = float(d["count"])


class AgentActorCritic(nn.Module):
    """Trunk + per-phase action head + value head, with hard action masking."""

    def __init__(self, spec: AgentSpec, hidden: tuple[int, ...] = (64, 64)) -> None:
        super().__init__()
        self.spec = spec
        self.phases = [int(p) for p in spec.phases]
        layers: list[nn.Module] = []
        n_in = spec.input_dim
        for h in hidden:
            layers += [_layer(n_in, h), nn.Tanh()]
            n_in = h
        self.trunk = nn.Sequential(*layers)
        self.heads = nn.ModuleDict({
            str(p): _layer(n_in, spec.specs[p].total_logits, gain=0.01)
            for p in self.phases
        })
        self.value = _layer(n_in, 1, gain=1.0)

    # ------------------------------------------------------------------ #

    def _logits(self, h: torch.Tensor, phase: int, mask: torch.Tensor
                ) -> list[torch.Tensor]:
        ps = self.spec.specs[phase]
        raw = self.heads[str(phase)](h)
        raw = torch.where(mask[:, :ps.total_logits] > 0, raw,
                          torch.full_like(raw, NEG))
        return list(torch.split(raw, ps.sizes, dim=-1))

    def forward(self, obs: torch.Tensor, phase: int, mask: torch.Tensor):
        h = self.trunk(obs)
        return self._logits(h, phase, mask), self.value(h).squeeze(-1)

    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def act(self, obs: np.ndarray, phase: int, mask: np.ndarray,
            deterministic: bool = False,
            rng: np.random.Generator | None = None):
        """One decision.  Returns ``(components, logprob, value)``.

        Sampling happens in numpy rather than through ``torch.multinomial``:
        the categoricals here have at most a few dozen options, and the torch
        call costs more than the whole forward pass at this size.
        """
        ps = self.spec.specs[phase]
        o = torch.from_numpy(np.ascontiguousarray(obs, dtype=np.float32)).view(1, -1)
        h = self.trunk(o)
        raw = self.heads[str(phase)](h).view(-1).numpy()
        value = float(self.value(h).item())
        allowed = mask[:ps.total_logits] > 0
        raw = np.where(allowed, raw, -np.inf)

        comps = np.empty(len(ps.sizes), dtype=np.int64)
        logp = 0.0
        for k, (off, n) in enumerate(zip(ps.offsets, ps.sizes)):
            lg = raw[off:off + n]
            top = lg.max()
            p = np.exp(lg - top)
            c = np.cumsum(p)
            if deterministic:
                a = int(np.argmax(lg))
            else:
                u = (rng.random() if rng is not None else np.random.random()) * c[-1]
                a = int(min(np.searchsorted(c, u), n - 1))
            comps[k] = a
            logp += float(lg[a]) - top - float(np.log(c[-1]))
        return comps, logp, value

    def evaluate(self, obs: torch.Tensor, phase: int, mask: torch.Tensor,
                 actions: torch.Tensor):
        """Log-prob, entropy and value of stored actions, for the PPO update."""
        logits, v = self.forward(obs, phase, mask)
        logp = torch.zeros(obs.shape[0], device=obs.device)
        ent = torch.zeros(obs.shape[0], device=obs.device)
        for k, lg in enumerate(logits):
            lsm = torch.log_softmax(lg, dim=-1)
            logp = logp + lsm.gather(-1, actions[:, k:k + 1]).squeeze(-1)
            p = lsm.exp()
            ent = ent - (p * torch.where(torch.isinf(lsm), torch.zeros_like(lsm),
                                         lsm)).sum(-1)
        return logp, ent, v
