#!/usr/bin/env python3
"""Build a layout and a set of random starts, and write them to scenarios/.

The layout, the shelves and the targets are fixed here once and then shared by
every instance, every worker and every training run. Only the starting
positions vary.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from warehouse.config import Config
from warehouse.data.scenario import Scenario
from warehouse.env.generator import generate


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/small.yaml")
    ap.add_argument("--out", default=None, help="defaults to scenarios/<name>.json")
    args = ap.parse_args()

    cfg = Config.load(args.config)
    layout = cfg.build_layout()
    starts = generate(layout, cfg.n_instances, random.Random(cfg.instance_seed))
    scenario = Scenario(cfg.name, layout, starts, seed=cfg.instance_seed)

    out = Path(args.out or f"scenarios/{cfg.name}.json")
    scenario.save(out)

    print(f"scenario   {cfg.name}")
    print(f"grid       {cfg.width}x{cfg.height}, {len(layout.shelves)} shelves, "
          f"{len(layout.free)} free cells")
    print(f"boxes      {cfg.n_boxes}, targets at {list(layout.targets)}")
    print(f"instances  {len(starts)}  ({cfg.n_train} train / "
          f"{len(starts) - cfg.n_train} held out)")
    print(f"written    {out}")


if __name__ == "__main__":
    main()
