#!/usr/bin/env python
"""Replay a checkpoint's evaluation episodes, keeping every turn.

``eval_marl.py`` reduces 500 episodes to one row of means.  That is the right
unit for comparing scenarios and the wrong one for asking what *happens* in a
game: when the wage falls, when the AI overtakes a worker, when the last human
is dropped.  This replays the same episodes under the same seeds and keeps the
per-turn trace, so those questions have data behind them.

    .venv/bin/python scripts/trace_episodes.py runs/NONE_s1/ckpt_final.pt \
        --tag NONE --episodes 500 --procs 6 --out results/traces

The seeds match ``RolloutPool.evaluate`` exactly: it hands proc *i* a
contiguous block and advances the seed by the block length, so the union is
always ``seed0 .. seed0 + episodes - 1`` whatever ``--procs`` was.  That is
why a trace reconciles with the eval JSON it is read beside.
"""

from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from marl.config import TrainConfig
from marl.rollout import play
from marl.vec import Context

_CTX: dict = {}


def _init(ckpt: str, max_turns: int) -> None:            # pragma: no cover - proc
    torch.set_num_threads(1)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    d = dict(state["config"])
    d["n_workers_proc"] = 1
    tcfg = TrainConfig.from_dict(d)
    ctx = Context(tcfg)
    scales = {a: v["var"] ** 0.5 for a, v in state.get("ret_scale", {}).items()}
    ctx.set_weights(state["nets"], state.get("obs_norm", {}), scales)
    _CTX["ctx"] = ctx
    _CTX["game"] = ctx.eval_game(max_turns=max_turns)
    _CTX["lam"] = tcfg.gae_lambda
    _CTX["roster"] = list(tcfg.roster)
    _CTX["update"] = int(state.get("update", 0))


def _one(seed: int) -> dict:                             # pragma: no cover - proc
    ctx, game = _CTX["ctx"], _CTX["game"]
    _, diag = play(game, ctx.specs, ctx.nets, ctx.fixed, seed=seed,
                   gammas=ctx.gammas, lam=_CTX["lam"], deterministic=True,
                   collect=False, obs_norm=ctx.obs_norm,
                   value_scale=ctx.value_scale, trace=True)
    diag["seed"] = int(seed)
    return diag


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--tag", required=True, help="scenario name used in filenames")
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--seed", type=int, default=10_000)
    p.add_argument("--procs", type=int, default=6)
    p.add_argument("--max-turns", type=int, default=400)
    p.add_argument("--out", type=Path, default=Path("results/traces"))
    args = p.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.seed, args.seed + args.episodes))

    ctxmp = mp.get_context("fork")
    with ctxmp.Pool(max(1, args.procs), initializer=_init,
                    initargs=(args.checkpoint, args.max_turns)) as pool:
        episodes = pool.map(_one, seeds, chunksize=4)

    # The roster and update count live in the worker; recover them cheaply.
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    meta = {
        "tag": args.tag,
        "checkpoint": str(args.checkpoint),
        "update": int(state.get("update", 0)),
        "episodes": len(episodes),
        "seed0": args.seed,
        "roster": list(TrainConfig.from_dict(dict(state["config"])).roster),
        # collective_mode is a TOP-LEVEL config key.  It was read from a
        # non-existent "game" sub-dict before, so every trace claimed "none".
        "collective_mode": dict(state["config"]).get("collective_mode",
                                                     "unknown"),
        "share_worker_params": bool(
            dict(state["config"]).get("share_worker_params", False)),
        "seed": dict(state["config"]).get("seed"),
    }
    path = args.out / f"trace_{args.tag}.json.gz"
    with gzip.open(path, "wt") as fh:
        json.dump({"meta": meta, "episodes": episodes}, fh, default=float)
    turns = sum(len(e.get("trace", ())) for e in episodes)
    print(f"{args.tag}: {len(episodes)} episodes, {turns} turns "
          f"@ update {meta['update']} -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
