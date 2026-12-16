#!/usr/bin/env python
"""Play a checkpoint on the real game and set it beside the hand-coded play.

    .venv/bin/python scripts/eval_marl.py runs/platform/ckpt_final.pt \
        --episodes 300

Prints one row per policy -- the learned one with argmax actions, the same one
sampling, and every heuristic combination from ``labor.policies`` -- over the
same episode seeds, so the rows are paired and the differences mean something.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from marl.evaluate import HEADLINE, format_table, head_to_head, provenance


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--seed", type=int, default=10_000)
    p.add_argument("--procs", type=int, default=10)
    p.add_argument("--max-turns", type=int, default=400)
    p.add_argument("--platforms", default="greedy,always-hire,never-train")
    p.add_argument("--workers", default="myopic,withholding,contract-chasing")
    p.add_argument("--json", type=Path, default=None)
    p.add_argument("--keys", default=",".join(HEADLINE))
    args = p.parse_args(argv)

    rows = head_to_head(
        args.checkpoint, episodes=args.episodes, seed=args.seed,
        n_proc=args.procs, max_turns=args.max_turns,
        platforms=tuple(s for s in args.platforms.split(",") if s),
        workers=tuple(s for s in args.workers.split(",") if s))
    keys = tuple(k for k in args.keys.split(",") if k)
    print(format_table(rows, keys))
    for r in rows:
        print(f"\n{r['label']}: who the recordings were bought from")
        print(provenance(r, int(r.get("n_workers", 0)), r.get("roster", ())))
        census = r.get("contract_census") or []
        if census:
            terms = ", ".join(f"(q={k.split(',')[0]}, L={k.split(',')[1]}, "
                              f"r={k.split(',')[2]}) x{v}" for k, v in census)
            print(f"  contracts opened: {terms}")
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2, default=float))
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
