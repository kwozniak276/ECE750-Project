#!/usr/bin/env python3
"""Generate random warehouse scenarios.

A scenario is one starting state of the game: where the shelves stand, where
each box starts, where each box has to end up, and where the worker starts.
Box i belongs on target i. Nothing else is stored, because nothing else
distinguishes one starting state from another.

    python3 scripts/generate_scenarios.py --n 500 --width 6 --height 6 \
        --num-shelves 4 --num-boxes 3

One JSON file per scenario, written to --out-dir (default: scenarios/).
Re-running replaces the numbered set already there.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from warehouse.data.scenario import save_all
from warehouse.env.generator import generate_scenarios


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--n", type=int, required=True, help="how many scenarios")
    ap.add_argument("--width", type=int, required=True, help="grid width, in cells")
    ap.add_argument("--height", type=int, required=True, help="grid height, in cells")
    ap.add_argument("--num-shelves", type=int, required=True, help="blocked cells")
    ap.add_argument("--num-boxes", type=int, required=True, help="boxes, and targets")
    ap.add_argument("--out-dir", default="scenarios", help="default: scenarios")
    ap.add_argument("--seed", type=int, default=0, help="for reproducibility")
    args = ap.parse_args()

    try:
        scenarios = generate_scenarios(
            args.n,
            args.width,
            args.height,
            args.num_shelves,
            args.num_boxes,
            random.Random(args.seed),
        )
    except (ValueError, RuntimeError) as exc:
        sys.exit(f"cannot generate: {exc}")

    out_dir = Path(args.out_dir)
    stale = sorted(out_dir.glob("scenario_*.json"))
    for path in stale:
        path.unlink()
    paths = save_all(scenarios, out_dir)

    if stale:
        print(f"replaced   {len(stale)} scenario file(s) already in {out_dir}/")
    print(f"grid       {args.width}x{args.height}, {args.num_shelves} shelves, "
          f"{args.width * args.height - args.num_shelves} free cells")
    print(f"boxes      {args.num_boxes}, with one target each")
    print(f"seed       {args.seed}")
    print(f"written    {len(paths)} scenarios to {out_dir}/"
          f"  ({paths[0].name} .. {paths[-1].name})")


if __name__ == "__main__":
    main()
