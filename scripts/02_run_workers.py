#!/usr/bin/env python3
"""Run one worker per aptitude level over a scenario and record the traces.

Aptitude has two dials, both set in the config. ``worker_budgets`` is how long
each worker searches, and ``worker_noise`` is how often it expands a node the
heuristic did not nominate. Budget alone separates workers by whether they
finish; noise is what makes them finish *differently*.

Only the final incumbent path is recorded, never the search tree.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from warehouse.agents.agent import make_workers
from warehouse.config import Config
from warehouse.data.scenario import Scenario
from warehouse.data.trace import RunFile


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/small.yaml")
    ap.add_argument("--scenario", default=None, help="defaults to scenarios/<name>.json")
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--limit", type=int, default=None, help="only the first N instances")
    args = ap.parse_args()

    cfg = Config.load(args.config)
    scenario = Scenario.load(args.scenario or f"scenarios/{cfg.name}.json")
    layout = scenario.layout
    starts = scenario.instances[: args.limit] if args.limit else scenario.instances

    print(f"{'worker':>18}  {'solved':>12}  {'cov':>6}  {'cost':>7}  "
          f"{'exp':>9}  {'incumb':>7}  {'secs':>6}")
    for worker in make_workers(
        layout, cfg.worker_budgets, cfg.weight, cfg.worker_noise, cfg.worker_seed
    ):
        t0 = time.time()
        traces = [worker.work(layout, s, i) for i, s in enumerate(starts)]
        traces = [t for t in traces if t is not None]
        elapsed = time.time() - t0

        run = RunFile(
            scenario=scenario.name,
            layout=layout.to_json(),
            agent_name=worker.name,
            budget=worker.budget,
            weight=worker.weight,
            traces=traces,
            attempted=len(starts),
        )
        path = Path(args.out_dir) / f"{scenario.name}__{worker.name}.json"
        run.save(path)

        n = len(traces)
        mean_cost = sum(t.cost for t in traces) / n if n else float("nan")
        mean_exp = sum(t.expansions for t in traces) / n if n else float("nan")
        mean_inc = sum(t.n_incumbents for t in traces) / n if n else float("nan")
        print(f"{worker.name:>18}  {n:>5}/{len(starts):<6}  {run.coverage:>6.1%}  "
              f"{mean_cost:>7.2f}  {mean_exp:>9.1f}  {mean_inc:>7.2f}  {elapsed:>6.1f}")

    print(f"\nwritten to {args.out_dir}/")


if __name__ == "__main__":
    main()
