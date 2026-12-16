"""Independent PPO: one policy, one optimizer, one buffer per agent.

Each agent treats the others as part of the environment.  That is the honest
baseline for this game -- the workers are heterogeneous, the platform sees
different things from them, and nothing in the rules makes a joint critic
natural -- and it is what "independent PPO" means.

Two choices are worth stating, because both are places this game could
quietly bias a learner.

**The horizon.**  ``termination_prob`` is a constant hazard, independent of
state and action, and both discount factors in the config are 1.0.  An
undiscounted sum over a geometrically-long episode has exactly the same value
function as a ``1 - p``-discounted sum over an episode that never ends: the
Bellman equations are identical.  So in ``hazard`` mode (the default) rollouts
are collected from the game with its termination switched off and a cap on
turns instead, the discount is ``gamma * (1 - p) = 0.98``, and the cap is
bootstrapped rather than treated as terminal.  Same optimum, none of the
variance that comes from episodes whose length varies more than their
content.  ``episodic`` mode does the literal thing instead -- real hazard,
``gamma = 1``, zero value at the stochastic end -- and is there to check that
the first one is not lying.  Either way, *evaluation* always plays the real
game with the real hazard and reports undiscounted returns, so the numbers
stay comparable to the heuristics.

**The clock.**  Rewards arrive once a turn, at settlement, and a turn is up to
six phases of which an agent acts in at most two.  Discounting and the GAE
trace therefore run on turns, not on phase-steps; see :mod:`marl.rollout`.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from marl.config import TrainConfig
from marl.nets import ReturnScaler, seed_torch
from marl.vec import Context, RolloutPool


def phase_map() -> dict:
    from labor.actions import Phase
    return {p.name: int(p) for p in Phase}


class StaleCheckpointError(RuntimeError):
    """The checkpoint was written against a different version of the game."""


def check_compatible(state: dict, ctx) -> None:
    """Refuse a checkpoint whose observations or phase numbering have moved.

    The collective-action extension renumbered ``Phase`` and widened the
    worker observation.  Both are silent corruptions if loaded blind: the
    per-phase heads are keyed by the phase's integer, and a trunk whose first
    layer is the wrong width would simply fail to mean anything.
    """
    saved = state.get("phase_map")
    now = phase_map()
    if saved is not None and saved != now:
        moved = {k: (saved.get(k), now.get(k)) for k in set(saved) | set(now)
                 if saved.get(k) != now.get(k)}
        raise StaleCheckpointError(
            "this checkpoint was written under a different Phase numbering "
            f"({moved}); the per-phase heads would be misread.  Retrain.")
    for a, dim in (state.get("input_dims") or {}).items():
        if a in ctx.specs and int(dim) != ctx.specs[a].input_dim:
            raise StaleCheckpointError(
                f"{a}: checkpoint expects an input of {dim}, the game now "
                f"gives {ctx.specs[a].input_dim}.  The observation changed; "
                f"retrain.")


def explained_variance(pred: np.ndarray, target: np.ndarray) -> float:
    var = target.var()
    if var < 1e-12:
        return float("nan")
    return float(1.0 - (target - pred).var() / var)


def aggregate_diagnostics(diags: list[dict]) -> dict:
    """Mean and standard error of every game-level number, over episodes."""
    if not diags:
        return {}
    out: dict[str, float] = {"episodes": len(diags)}
    keys = [k for k in diags[0] if isinstance(diags[0][k], (int, float))]
    for k in keys:
        v = np.asarray([d[k] for d in diags], dtype=np.float64)
        v = v[np.isfinite(v)]
        if not len(v):
            out[k] = float("nan")
            continue
        out[k] = float(v.mean())
        if len(v) > 1:
            out[k + "_sem"] = float(v.std(ddof=1) / np.sqrt(len(v)))
    return out


class PPOTrainer:
    """Train every learning agent of one game with independent PPO."""

    def __init__(self, tcfg: TrainConfig, pool: RolloutPool | None = None) -> None:
        torch.set_num_threads(max(1, int(tcfg.torch_threads)))
        # Every generator the run touches, seeded from the one number in the
        # config, before anything that draws from one exists.
        seed_torch(tcfg.seed)
        random.seed(tcfg.seed)
        np.random.seed(tcfg.seed % (2 ** 32))
        self.tcfg = tcfg
        self.ctx = Context(tcfg)             # the master copy of the networks
        self.learned = list(self.ctx.learned)
        self.opts = {}
        seen: dict[int, torch.optim.Optimizer] = {}
        for a in self.learned:
            net = self.ctx.nets[a]
            if id(net) in seen:              # shared worker parameters
                self.opts[a] = seen[id(net)]
            else:
                self.opts[a] = torch.optim.Adam(net.parameters(), lr=tcfg.lr,
                                                eps=1e-5)
                seen[id(net)] = self.opts[a]
        self.ret_scale = {a: ReturnScaler() for a in self.learned}
        self.update = 0
        self.episodes = 0
        self.steps = 0
        self.run_dir = Path(tcfg.run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.pool = pool
        self._owns_pool = pool is None
        self.t0 = time.time()
        self._rng = np.random.default_rng(tcfg.seed)

    # ------------------------------------------------------------------ #

    def _ensure_pool(self) -> RolloutPool:
        if self.pool is None:
            self.pool = RolloutPool(self.tcfg)
        return self.pool

    def weights(self) -> dict:
        return {a: {k: v.detach().clone()
                    for k, v in self.ctx.nets[a].state_dict().items()}
                for a in self.learned}

    def norm_states(self) -> dict:
        return {a: self.ctx.obs_norm[a].state_dict() for a in self.learned}

    def value_scales(self) -> dict:
        return {a: self.ret_scale[a].scale for a in self.learned}

    # ------------------------------------------------------------------ #
    # One update
    # ------------------------------------------------------------------ #

    def collect(self) -> tuple[dict, list]:
        pool = self._ensure_pool()
        seed0 = int(self.tcfg.seed) * 1_000_003 + self.update * 100_003
        return pool.rollout(self.weights(), self.norm_states(),
                            self.value_scales(),
                            self.tcfg.episodes_per_update, seed0)

    def step(self) -> dict:
        """Collect, update every agent, log one line.  Returns the metrics."""
        tcfg = self.tcfg
        t_start = time.time()
        batches, diags = self.collect()
        t_collect = time.time() - t_start

        n_steps = int(sum(len(b["obs"]) for b in batches.values()))
        n_turns = int(sum(d["turns"] for d in diags))
        self.steps += n_steps
        self.episodes += len(diags)

        frac = 1.0 - self.update / max(1, tcfg.updates)
        if tcfg.anneal_lr:
            for a in self.learned:
                for g in self.opts[a].param_groups:
                    g["lr"] = tcfg.lr * max(0.1, frac)
        ent_coef = tcfg.entropy_coef
        if tcfg.entropy_coef_final is not None:
            ent_coef = (tcfg.entropy_coef_final
                        + (tcfg.entropy_coef - tcfg.entropy_coef_final) * frac)

        # Observation statistics are updated from this batch, then used by the
        # *next* rollout, so the data a policy was trained on was normalized
        # exactly the way it was when it was collected.
        per_agent = {}
        returns = episode_returns(diags, self.ctx.agents)
        for a in self.learned:
            if a not in batches:
                continue
            per_agent[a] = self._update_agent(a, batches[a], ent_coef)
            per_agent[a]["return_mean"] = returns.get(a, float("nan"))
            raw = batches[a]["obs"][:, :self.ctx.specs[a].obs_dim]
            self.ctx.obs_norm[a].update(_denorm(raw, self.ctx.obs_norm[a]))

        t_total = time.time() - t_start
        self.update += 1
        metrics = {
            "update": self.update,
            "wall": round(time.time() - self.t0, 2),
            "episodes": self.episodes,
            "phase_steps": self.steps,
            "turns_per_update": n_turns,
            "steps_per_sec": round(n_steps / max(t_collect, 1e-9), 1),
            "turns_per_sec": round(n_turns / max(t_collect, 1e-9), 1),
            "episodes_per_sec": round(len(diags) / max(t_collect, 1e-9), 2),
            "collect_sec": round(t_collect, 3),
            "update_sec": round(t_total - t_collect, 3),
            "lr": self.opts[self.learned[0]].param_groups[0]["lr"]
            if self.learned else 0.0,
            "entropy_coef": ent_coef,
            "agents": per_agent,
            "game": aggregate_diagnostics(diags),
        }
        with open(self.metrics_path, "a") as fh:
            fh.write(json.dumps(metrics, default=float) + "\n")
        return metrics

    # ------------------------------------------------------------------ #

    def _update_agent(self, agent: str, batch: dict, ent_coef: float) -> dict:
        tcfg = self.tcfg
        net = self.ctx.nets[agent]
        opt = self.opts[agent]
        spec = self.ctx.specs[agent]

        n = len(batch["obs"])
        obs = torch.as_tensor(batch["obs"])
        mask = torch.as_tensor(batch["mask"])
        act = torch.as_tensor(batch["action"])
        old_logp = torch.as_tensor(batch["logp"])
        phases = batch["phase"]
        adv_np = batch["adv"]
        ret_np = batch["ret"]

        self.ret_scale[agent].update(ret_np)
        scale = self.ret_scale[agent].scale
        ret = torch.as_tensor(ret_np / scale)
        old_v = torch.as_tensor(batch["value"] / scale)
        adv = torch.as_tensor((adv_np - adv_np.mean()) / (adv_np.std() + 1e-8))

        mb_size = max(32, n // max(1, tcfg.minibatches))
        pl = vl = en = kl = cf = 0.0
        nb = 0
        stop = False
        for _ in range(tcfg.epochs):
            order = self._rng.permutation(n)
            for start in range(0, n, mb_size):
                idx = order[start:start + mb_size]
                if len(idx) < 2:
                    continue
                loss, stats = self._loss(net, spec, obs[idx], mask[idx],
                                         act[idx], old_logp[idx], adv[idx],
                                         ret[idx], old_v[idx], phases[idx],
                                         ent_coef)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), tcfg.max_grad_norm)
                opt.step()
                pl += stats["pl"]; vl += stats["vl"]; en += stats["ent"]
                kl += stats["kl"]; cf += stats["clip"]
                nb += 1
            if tcfg.target_kl is not None and nb and kl / nb > tcfg.target_kl:
                stop = True
                break
        nb = max(nb, 1)

        with torch.no_grad():
            pred = self._values(net, obs, mask, phases).numpy() * scale
        return {
            "n": int(n),
            "value_target_mean": float(ret_np.mean()),
            "reward_per_decision": float(batch["reward"].mean()),
            "policy_loss": pl / nb,
            "value_loss": vl / nb,
            "entropy": en / nb,
            "approx_kl": kl / nb,
            "clip_frac": cf / nb,
            "explained_variance": explained_variance(pred, ret_np),
            "value_scale": scale,
            "early_stop": bool(stop),
        }

    def _loss(self, net, spec, obs, mask, act, old_logp, adv, ret, old_v,
              phases, ent_coef):
        tcfg = self.tcfg
        total = torch.zeros((), dtype=torch.float32)
        pl = vl = en = kl = cf = 0.0
        rows = len(obs)
        for p in np.unique(phases):
            sel = np.flatnonzero(phases == p)
            if not len(sel):
                continue
            w = len(sel) / rows
            i = torch.as_tensor(sel)
            ps = spec.specs[int(p)]
            logp, ent, v = net.evaluate(obs[i], int(p), mask[i],
                                        act[i][:, :ps.n_components])
            ratio = torch.exp(logp - old_logp[i])
            a = adv[i]
            pg = -torch.min(ratio * a,
                            torch.clamp(ratio, 1 - tcfg.clip, 1 + tcfg.clip) * a).mean()
            v_clip = old_v[i] + torch.clamp(v - old_v[i], -tcfg.clip, tcfg.clip)
            vloss = 0.5 * torch.max((v - ret[i]) ** 2,
                                    (v_clip - ret[i]) ** 2).mean()
            entm = ent.mean()
            total = total + w * (pg + tcfg.value_coef * vloss - ent_coef * entm)
            with torch.no_grad():
                logr = logp - old_logp[i]
                pl += w * float(pg)
                vl += w * float(vloss)
                en += w * float(entm)
                kl += w * float(((logr.exp() - 1) - logr).mean())
                cf += w * float(((ratio - 1).abs() > tcfg.clip).float().mean())
        return total, {"pl": pl, "vl": vl, "ent": en, "kl": kl, "clip": cf}

    @staticmethod
    def _values(net, obs, mask, phases) -> torch.Tensor:
        out = torch.zeros(len(obs))
        for p in np.unique(phases):
            i = torch.as_tensor(np.flatnonzero(phases == p))
            _, v = net.forward(obs[i], int(p), mask[i])
            out[i] = v
        return out

    # ------------------------------------------------------------------ #
    # Checkpoints
    # ------------------------------------------------------------------ #

    def checkpoint_path(self, tag: str = "latest") -> Path:
        return self.run_dir / f"ckpt_{tag}.pt"

    def save(self, tag: str = "latest") -> Path:
        state = {
            "format": 1,
            "config": self.tcfg.to_dict(),
            "update": self.update,
            "episodes": self.episodes,
            "steps": self.steps,
            "learned": self.learned,
            "nets": {a: self.ctx.nets[a].state_dict() for a in self.learned},
            "opts": {a: self.opts[a].state_dict() for a in self.learned},
            "obs_norm": {a: self.ctx.obs_norm[a].state_dict()
                         for a in self.learned},
            "ret_scale": {a: self.ret_scale[a].state_dict()
                          for a in self.learned},
            # The per-phase heads are keyed by the phase's integer value, and
            # that numbering moved once already when the collective phases
            # were inserted.  Record it, so a stale checkpoint is refused
            # instead of quietly loading MARKET's weights into MEMBERSHIP.
            "phase_map": phase_map(),
            "input_dims": {a: self.ctx.specs[a].input_dim for a in self.learned},
            "rng": {
                "numpy": self._rng.bit_generator.state,
                "torch": torch.get_rng_state(),
                "python": random.getstate(),
                "numpy_global": np.random.get_state(),
            },
            "wall": time.time() - self.t0,
        }
        path = self.checkpoint_path(tag)
        tmp = path.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(path)                 # atomic: a kill mid-save cannot corrupt
        return path

    def load(self, path: str | Path) -> None:
        state = torch.load(path, map_location="cpu", weights_only=False)
        check_compatible(state, self.ctx)
        for a, sd in state["nets"].items():
            if a in self.ctx.nets:
                self.ctx.nets[a].load_state_dict(sd)
        for a, sd in state["opts"].items():
            if a in self.opts:
                self.opts[a].load_state_dict(sd)
        for a, sd in state.get("obs_norm", {}).items():
            if a in self.ctx.obs_norm:
                self.ctx.obs_norm[a].load_state_dict(sd)
        for a, sd in state.get("ret_scale", {}).items():
            if a in self.ret_scale:
                self.ret_scale[a].load_state_dict(sd)
        self.update = int(state["update"])
        self.episodes = int(state.get("episodes", 0))
        self.steps = int(state.get("steps", 0))
        rng = state.get("rng") or {}
        if "numpy" in rng:
            self._rng.bit_generator.state = rng["numpy"]
        if "torch" in rng:
            torch.set_rng_state(rng["torch"].to(torch.uint8)
                                if hasattr(rng["torch"], "to") else rng["torch"])
        if "python" in rng:
            random.setstate(rng["python"])
        if "numpy_global" in rng:
            np.random.set_state(rng["numpy_global"])
        self.t0 = time.time() - float(state.get("wall", 0.0))

    @classmethod
    def resume(cls, run_dir: str | Path, tag: str = "latest",
               overrides: dict | None = None) -> "PPOTrainer":
        """Rebuild a trainer from a checkpoint, config and all."""
        path = Path(run_dir) / f"ckpt_{tag}.pt"
        state = torch.load(path, map_location="cpu", weights_only=False)
        d = dict(state["config"])
        d.update(overrides or {})
        trainer = cls(TrainConfig.from_dict(d))
        trainer.load(path)
        return trainer

    # ------------------------------------------------------------------ #

    def run(self, log_every: int = 1, on_update=None) -> None:
        tcfg = self.tcfg
        self._ensure_pool()
        try:
            while self.update < tcfg.updates:
                m = self.step()
                if log_every and self.update % log_every == 0:
                    print(format_line(m), flush=True)
                if tcfg.checkpoint_every and self.update % tcfg.checkpoint_every == 0:
                    self.save("latest")
                if tcfg.eval_every and self.update % tcfg.eval_every == 0:
                    self.save(f"u{self.update:05d}")
                if on_update is not None:
                    on_update(self, m)
            self.save("latest")
            self.save("final")
        finally:
            if self._owns_pool and self.pool is not None:
                self.pool.close()
                self.pool = None

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()
            self.pool = None


def episode_returns(diags: list[dict], agents: list[str]) -> dict[str, float]:
    """Mean undiscounted episode return per agent, straight off the game."""
    out: dict[str, float] = {}
    if not diags:
        return out
    for a in agents:
        if a == "platform":
            key = "platform_return"
        elif a.startswith("worker_"):
            key = f"worker_return_w{a.split('_', 1)[1]}"
        else:
            key = f"{a}_return"
        if key in diags[0]:
            out[a] = float(np.mean([d[key] for d in diags]))
    return out


def _denorm(x: np.ndarray, norm) -> np.ndarray:
    """Undo the normalization a rollout applied, to re-fit the statistics.

    The buffer stores normalized observations because that is what the policy
    saw; the running statistics have to be fed raw ones.  Clipped entries
    cannot be recovered exactly, which costs nothing: they are outliers and
    the statistics are a running mean over millions of rows.
    """
    return x * np.sqrt(norm.var + 1e-8) + norm.mean


def format_line(m: dict) -> str:
    g = m.get("game", {})
    bits = [f"u{m['update']:>4d}",
            f"{m['episodes_per_sec']:>6.1f} ep/s",
            f"{m['steps_per_sec']:>7.0f} st/s"]
    for a, s in m.get("agents", {}).items():
        short = "P" if a == "platform" else a.replace("worker_", "w")
        bits.append(f"{short}:R{s['return_mean']:>9.0f} "
                    f"H{s['entropy']:>5.2f} ev{s['explained_variance']:>5.2f}")
    bits.append(f"| ret {g.get('platform_return', float('nan')):>9.0f}"
                f" wage {g.get('mean_wage', float('nan')):>5.1f}"
                f" ai {g.get('ai_job_share', float('nan')):>4.2f}"
                f" D {g.get('dataset_size', float('nan')):>5.0f}"
                f" turns {g.get('turns', float('nan')):>5.1f}")
    return "  ".join(bits)
