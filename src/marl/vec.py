"""Rollouts on every core.

Each worker process owns a whole game -- environment, config, and a private
copy of every policy -- and plays complete episodes.  Only weights go out and
only flat arrays come back, so there is one round trip per update rather than
one per phase-step.  That matters: the surrogate environment is microseconds
a turn, so the forward passes, not the game, are the cost, and those
parallelize perfectly.

The alternative, stepping every environment in lockstep and batching the
forward passes centrally, does not fit this game: which agents act, and in
which action space, changes every phase, so a "batch" would be a ragged
handful of rows for several different networks.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import traceback

import numpy as np
import torch

from marl.config import TrainConfig, make_env, resolve_learners
from marl.heuristics import fixed_policies
from marl.nets import AgentActorCritic, RunningNorm, seed_torch
from marl.rollout import gae, play
from marl.spec import build_agent_specs

#: Fields of an agent's flattened rollout batch.
BATCH_KEYS = ("obs", "mask", "action", "logp", "value", "phase", "adv", "ret",
              "reward")


# --------------------------------------------------------------------- #
# What a process holds
# --------------------------------------------------------------------- #

class Context:
    """A complete, self-contained copy of the run, in one process."""

    def __init__(self, tcfg: TrainConfig) -> None:
        from labor.game import LaborGame
        # Seed torch BEFORE a single layer exists.  ``nn.init.orthogonal_``
        # draws from torch's global generator, so without this the network
        # initialization is the one thing in a run that its config does not
        # determine -- and a seed sweep would then vary init and episode
        # stream together, with no way to tell which moved a result.
        seed_torch(tcfg.seed)
        self.tcfg = tcfg
        self.env = make_env(tcfg)
        self.cfg = tcfg.train_game_config()
        self.eval_cfg = tcfg.game_config()
        self.game = LaborGame(self.env, self.cfg, max_turns=tcfg.max_turns)
        self.agents = list(self.game.agents)
        self.learned = resolve_learners(tcfg, self.agents)
        extra = len([a for a in self.agents if a.startswith("worker_")]) \
            if tcfg.share_worker_params else 0
        self.specs = build_agent_specs(self.cfg, self.agents, extra_dim=extra)
        self.learned = [a for a in self.learned if a in self.specs]
        self.nets = {a: AgentActorCritic(self.specs[a], tuple(tcfg.hidden))
                     for a in self.learned}
        if tcfg.share_worker_params:
            share = [a for a in self.learned if a.startswith("worker_")]
            if share:
                first = self.nets[share[0]]
                for a in share[1:]:
                    self.nets[a] = first
        self.obs_norm = {a: RunningNorm(self.specs[a].obs_dim)
                         for a in self.learned}
        #: Undoes the value head's output normalization; see marl.rollout.play.
        self.value_scale = {a: 1.0 for a in self.learned}
        #: The platform and the workers discount at their own rates.
        self.gammas = {a: tcfg.agent_gamma(a) for a in self.agents}
        self.fixed = fixed_policies(self.cfg, self.agents,
                                    platform=tcfg.fixed_platform,
                                    worker=tcfg.fixed_worker,
                                    exclude=self.learned)

    # ------------------------------------------------------------------ #

    def eval_game(self, max_turns: int | None = None):
        """A game under the *real* rules, for reporting and head-to-head."""
        from labor.game import LaborGame
        return LaborGame(make_env(self.tcfg), self.eval_cfg, max_turns=max_turns)

    def set_weights(self, sds: dict, norms: dict, scales: dict | None = None
                    ) -> None:
        for a, sd in sds.items():
            if a in self.nets:
                self.nets[a].load_state_dict(sd)
        for a, st in (norms or {}).items():
            if a in self.obs_norm:
                self.obs_norm[a].load_state_dict(st)
        for a, sc in (scales or {}).items():
            if a in self.value_scale:
                self.value_scale[a] = float(sc)

    def collect(self, n_episodes: int, seed0: int, deterministic: bool = False,
                game=None) -> tuple[dict, list]:
        tcfg = self.tcfg
        gammas, lam = self.gammas, tcfg.gae_lambda
        game = game or self.game
        parts: dict[str, list] = {a: [] for a in self.learned}
        diags = []
        for k in range(n_episodes):
            tracks, diag = play(game, self.specs, self.nets, self.fixed,
                                seed=seed0 + k, gammas=gammas, lam=lam,
                                deterministic=deterministic,
                                obs_norm=self.obs_norm,
                                value_scale=self.value_scale)
            diags.append(diag)
            for a, tr in tracks.items():
                if not len(tr):
                    continue
                adv, ret = gae(tr, tr.bootstrap, tr.end_turn,
                               gammas.get(a, 1.0), lam)
                parts[a].append({
                    "obs": np.asarray(tr.obs, dtype=np.float32),
                    "mask": np.asarray(tr.mask, dtype=np.float32),
                    "action": np.asarray(tr.action, dtype=np.int64),
                    "logp": np.asarray(tr.logp, dtype=np.float32),
                    "value": np.asarray(tr.value, dtype=np.float32),
                    "phase": np.asarray(tr.phase, dtype=np.int64),
                    "adv": adv.astype(np.float32),
                    "ret": ret.astype(np.float32),
                    "reward": np.asarray(tr.reward, dtype=np.float32),
                })
        out = {}
        for a, chunks in parts.items():
            if chunks:
                out[a] = {k: np.concatenate([c[k] for c in chunks])
                          for k in BATCH_KEYS}
        return out, diags


# --------------------------------------------------------------------- #
# Worker process
# --------------------------------------------------------------------- #

def _worker(conn, tcfg_dict) -> None:                 # pragma: no cover - proc
    try:
        torch.set_num_threads(1)
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        ctx = Context(TrainConfig.from_dict(tcfg_dict))
        conn.send(("ready", sorted(ctx.learned)))
        while True:
            msg = conn.recv()
            if msg[0] == "close":
                break
            if msg[0] == "rollout":
                _, sds, norms, scales, n_ep, seed0, det = msg
                ctx.set_weights(sds, norms, scales)
                batches, diags = ctx.collect(n_ep, seed0, deterministic=det)
                conn.send(("ok", batches, diags))
            elif msg[0] == "eval":
                _, sds, norms, scales, n_ep, seed0, det, max_turns = msg
                ctx.set_weights(sds, norms, scales)
                game = ctx.eval_game(max_turns=max_turns)
                batches, diags = ctx.collect(n_ep, seed0, deterministic=det,
                                             game=game)
                conn.send(("ok", {}, diags))
    except Exception:
        try:
            conn.send(("error", traceback.format_exc(), []))
        except Exception:
            pass
    finally:
        conn.close()


class RolloutPool:
    """Persistent worker processes, one round trip per update."""

    def __init__(self, tcfg: TrainConfig) -> None:
        self.tcfg = tcfg
        n = max(1, int(tcfg.n_workers_proc))
        ctx = mp.get_context("fork")
        self.conns, self.procs = [], []
        payload = tcfg.to_dict()
        for _ in range(n):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(child, payload), daemon=True)
            p.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(p)
        for c in self.conns:
            tag, _ = c.recv()
            if tag != "ready":
                raise RuntimeError("rollout worker failed to start")

    # ------------------------------------------------------------------ #

    @staticmethod
    def _split(total: int, n: int) -> list[int]:
        base, rem = divmod(total, n)
        return [base + (1 if i < rem else 0) for i in range(n)]

    def _gather(self, msgs) -> tuple[dict, list]:
        for conn, msg in zip(self.conns, msgs):
            conn.send(msg)
        batches: dict[str, list] = {}
        diags: list = []
        for conn in self.conns:
            tag, b, d = conn.recv()
            if tag == "error":
                raise RuntimeError(f"rollout worker crashed:\n{b}")
            for a, part in b.items():
                batches.setdefault(a, []).append(part)
            diags += d
        merged = {a: {k: np.concatenate([p[k] for p in parts])
                      for k in BATCH_KEYS}
                  for a, parts in batches.items()}
        return merged, diags

    def rollout(self, state_dicts: dict, norms: dict, scales: dict,
                n_episodes: int, seed0: int, deterministic: bool = False):
        counts = self._split(n_episodes, len(self.conns))
        msgs, seed = [], seed0
        for c in counts:
            msgs.append(("rollout", state_dicts, norms, scales, c, seed,
                         deterministic))
            seed += max(c, 1)
        return self._gather(msgs)

    def evaluate(self, state_dicts: dict, norms: dict, scales: dict,
                 n_episodes: int, seed0: int, deterministic: bool = True,
                 max_turns: int | None = None):
        counts = self._split(n_episodes, len(self.conns))
        msgs, seed = [], seed0
        for c in counts:
            msgs.append(("eval", state_dicts, norms, scales, c, seed,
                         deterministic, max_turns))
            seed += max(c, 1)
        return self._gather(msgs)[1]

    def close(self) -> None:
        for c in self.conns:
            try:
                c.send(("close",))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
        self.conns, self.procs = [], []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
