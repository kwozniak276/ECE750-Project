"""What a checkpoint actually does, and how that compares to hand-coded play.

Evaluation always runs the *real* game: the real stochastic horizon, the real
config, undiscounted returns.  Whatever the trainer did to the horizon to
make learning well-conditioned stops at the edge of this module, so a number
here is directly comparable to ``scripts/play_game.py`` and to the heuristic
baselines in :mod:`labor.policies`.

Actions are argmax by default.  A deterministic policy is the thing you would
ship, and sampling a policy that has already converged mostly measures how
much entropy is left in it.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from marl.config import TrainConfig
from marl.heuristics import PLATFORMS, WORKERS
from marl.ppo import aggregate_diagnostics
from marl.vec import Context, RolloutPool

#: The game-level numbers worth printing side by side.
#: Episode length is itself random here, and a long episode earns more purely
#: by lasting, so the per-turn figure is the one that compares policies; the
#: raw return is kept beside it because that is what the project quotes.
HEADLINE = ("platform_return", "platform_discounted_return", "turns",
            "worker_return_total", "surplus_split",
            "mean_wage", "ai_job_share", "dataset_size", "ai_mean_valuation",
            "contract_open_rate", "mean_contract_lump", "mean_contract_royalty",
            "retrain_rate")


def load_config(path: str | Path) -> TrainConfig:
    state = torch.load(path, map_location="cpu", weights_only=False)
    return TrainConfig.from_dict(state["config"])


def evaluate_checkpoint(path: str | Path, episodes: int = 200,
                        deterministic: bool = True, seed: int = 10_000,
                        n_proc: int | None = None,
                        max_turns: int | None = 400,
                        overrides: dict | None = None) -> dict:
    """Play ``episodes`` real games with the checkpoint's policies."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    d = dict(state["config"])
    d.update(overrides or {})
    if n_proc is not None:
        d["n_workers_proc"] = int(n_proc)
    tcfg = TrainConfig.from_dict(d)
    with RolloutPool(tcfg) as pool:
        scales = {a: v["var"] ** 0.5
                  for a, v in state.get("ret_scale", {}).items()}
        diags = pool.evaluate(state["nets"], state.get("obs_norm", {}), scales,
                              episodes, seed, deterministic=deterministic,
                              max_turns=max_turns)
    out = aggregate_diagnostics(diags)
    out["label"] = f"learned({'argmax' if deterministic else 'sampled'})"
    out["update"] = int(state.get("update", 0))
    out["contract_census"] = contract_census(diags)
    out["n_workers"] = len(tcfg.roster)
    out["roster"] = list(tcfg.roster)
    return out


def evaluate_policies(tcfg: TrainConfig, platform: str = "greedy",
                      worker: str = "myopic", episodes: int = 200,
                      seed: int = 10_000, max_turns: int | None = 400,
                      n_proc: int = 1) -> dict:
    """Play the real game under hand-coded policies only."""
    sub = replace(tcfg, learn="none", fixed_platform=platform,
                  fixed_worker=worker, n_workers_proc=max(1, n_proc))
    if n_proc > 1:
        with RolloutPool(sub) as pool:
            diags = pool.evaluate({}, {}, {}, episodes, seed,
                                  deterministic=True, max_turns=max_turns)
        out = aggregate_diagnostics(diags)
        out["label"] = f"{platform}/{worker}"
        out["contract_census"] = contract_census(diags)
        out["n_workers"] = len(tcfg.roster)
        out["roster"] = list(tcfg.roster)
        return out
    ctx = Context(sub)
    game = ctx.eval_game(max_turns=max_turns)
    _, diags = ctx.collect(episodes, seed, game=game)
    out = aggregate_diagnostics(diags)
    out["label"] = f"{platform}/{worker}"
    out["contract_census"] = contract_census(diags)
    out["n_workers"] = len(tcfg.roster)
    out["roster"] = list(tcfg.roster)
    return out


def head_to_head(path: str | Path, episodes: int = 200, seed: int = 10_000,
                 n_proc: int | None = None, max_turns: int | None = 400,
                 platforms=("greedy", "always-hire", "never-train"),
                 workers=("myopic",)) -> list[dict]:
    """The checkpoint against every hand-coded combination worth the time."""
    tcfg = load_config(path)
    rows = [evaluate_checkpoint(path, episodes, True, seed, n_proc, max_turns),
            evaluate_checkpoint(path, episodes, False, seed, n_proc, max_turns)]
    for p in platforms:
        for w in workers:
            if p not in PLATFORMS or w not in WORKERS:
                continue
            rows.append(evaluate_policies(tcfg, p, w, episodes, seed, max_turns,
                                          n_proc=n_proc or 1))
    return rows


def contract_census(diags: list[dict], top: int = 8) -> list[tuple[str, int]]:
    """Which ``(q, L, r)`` the platform actually opened, most used first.

    The contract is worth more to a worker than the wage is -- a 2% royalty
    multiplies total worker return several times over -- so the terms are
    logged as terms, never as an index into ``cfg.contract_options``.
    """
    total: dict[str, int] = {}
    for d in diags:
        for k, v in (d.get("contract_terms") or {}).items():
            total[k] = total.get(k, 0) + int(v)
    return sorted(total.items(), key=lambda kv: -kv[1])[:top]


def provenance(row: dict, n_workers: int, roster=()) -> str:
    """Per-worker recording counts: who the training data was bought from."""
    out = []
    for i in range(n_workers):
        name = roster[i] if i < len(roster) else f"w{i}"
        out.append(f"{name}: {row.get(f'records_bought_w{i}', 0.0):6.2f} "
                   f"({row.get(f'data_share_w{i}', 0.0):5.1%}) "
                   f"hired {row.get(f'hire_rate_w{i}', 0.0):5.1%}")
    return "\n".join("  " + s for s in out)


def format_table(rows: list[dict], keys=HEADLINE) -> str:
    """A plain fixed-width table; the first column is what produced the row."""
    width = max(len(str(r.get("label", "?"))) for r in rows) + 2
    head = f"{'policy':<{width}}" + "".join(f"{k[:16]:>18}" for k in keys)
    out = [head, "-" * len(head)]
    for r in rows:
        line = f"{str(r.get('label', '?')):<{width}}"
        for k in keys:
            v = r.get(k, float("nan"))
            sem = r.get(k + "_sem")
            cell = f"{v:,.3g}" if abs(v) < 1e4 else f"{v:,.0f}"
            if sem is not None and np.isfinite(sem):
                cell += f"+-{sem:,.3g}" if sem < 1e4 else f"+-{sem:,.0f}"
            line += f"{cell:>18}"
        out.append(line)
    return "\n".join(out)
