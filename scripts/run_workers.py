#!/usr/bin/env python3
"""Run a worker of a given aptitude over scenarios, and record what it did.

    python3 scripts/run_workers.py scenarios --budget 400
    python3 scripts/run_workers.py scenarios/scenario_007.json --budget 400
    python3 scripts/run_workers.py scenarios --budget 30 100 400 1600 --noise 0.15
    python3 scripts/run_workers.py scenarios --budget 30 100 400 1600 --partition

The budget is the worker's aptitude: how many nodes it may expand before it
gives up on a scenario. Pass several to run one worker per level in one go.

By default every worker attempts every scenario, which is what you want when
you are comparing aptitudes on the same jobs. With --partition each scenario
is dealt to exactly one worker instead, so a job has one solver and no
counterfactual, which is what the real game looks like.

Only the final path is recorded, never the search tree: a worker hands over
the job they did, not the deliberation behind it. A worker that runs out of
budget records no path, but the expansions it spent are still recorded: a
job taken and not finished is an observable event.

One file per job, written to runs/ by default. When a job has exactly one
solver -- a single budget, or --partition -- the files sit directly in runs/,
named after the scenario. Otherwise each worker gets its own subfolder,
because the same job then has one record per worker.
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from warehouse.agents.agent import Agent
from warehouse.data.scenario import load_scenarios
from warehouse.heuristics.manhattan import ManhattanHeuristic


def worker_name(budget: int, noise: float) -> str:
    return f"worker_b{budget}" + (f"_p{noise:g}" if noise else "")


def assign(n_scenarios: int, n_workers: int, partition: bool, rng: random.Random):
    """Which scenario indices each worker attempts.

    Without ``partition``, all of them: every worker sees every job, which is
    how you compare aptitudes on identical work. With it, the jobs are
    shuffled and dealt round robin, so each scenario has exactly one solver
    and the workers get within one job of each other. Scenario order is
    generation order, so the shuffle is what keeps the deal unbiased.
    """
    if not partition:
        return [list(range(n_scenarios)) for _ in range(n_workers)]
    order = list(range(n_scenarios))
    rng.shuffle(order)
    return [sorted(order[k::n_workers]) for k in range(n_workers)]


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("scenarios", help="a scenario file, or a folder of them")
    ap.add_argument("--budget", type=int, nargs="+", required=True, metavar="N",
                    help="expansions the worker may spend; its aptitude")
    ap.add_argument("--noise", type=float, default=0.0, metavar="P",
                    help="probability of an off-heuristic expansion; 0 is "
                         "deterministic, so identical workers produce identical traces")
    ap.add_argument("--weight", type=float, default=2.0,
                    help="AWA* heuristic weight; must exceed 1 (default 2.0)")
    ap.add_argument("--seed", type=int, default=0,
                    help="distinguishes two workers, and shuffles --partition")
    ap.add_argument("--partition", action="store_true",
                    help="deal each scenario to one worker at random, rather "
                         "than running every worker on every scenario")
    ap.add_argument("--out-dir", default="runs", help="default: runs")
    ap.add_argument("--limit", type=int, default=None,
                    help="only the first N scenarios")
    args = ap.parse_args()

    if args.weight <= 1:
        sys.exit("--weight must exceed 1")
    try:
        scenarios = load_scenarios(args.scenarios)
    except FileNotFoundError as exc:
        sys.exit(str(exc))
    if args.limit:
        scenarios = scenarios[: args.limit]

    jobs = assign(len(scenarios), len(args.budget), args.partition,
                  random.Random(args.seed))

    out_dir = Path(args.out_dir)
    one_solver = args.partition or len(args.budget) == 1

    print(f"{len(scenarios)} scenario(s) from {args.scenarios}")
    if args.partition:
        print(f"partitioned across {len(args.budget)} worker(s): one solver per job")
    print()
    print(f"{'worker':>18}  {'jobs':>6}  {'solved':>7}  {'cov':>6}  {'cost':>7}  "
          f"{'exp':>9}  {'secs':>6}  where")

    for i, budget in enumerate(args.budget):
        name = worker_name(budget, args.noise)
        folder = out_dir if one_solver else out_dir / name
        t0 = time.time()
        runs = []
        for j in jobs[i]:
            scenario = scenarios[j]
            worker = Agent(
                ManhattanHeuristic(scenario.layout), args.weight, budget, name,
                args.noise, args.seed + i,
            )
            run = worker.work(scenario, j)
            run.save(folder / run.filename)
            runs.append(run)
        elapsed = time.time() - t0

        solved = [r for r in runs if r.solved]
        n = len(solved)
        mean_cost = sum(r.cost for r in solved) / n if n else float("nan")
        mean_exp = sum(r.expansions for r in solved) / n if n else float("nan")
        coverage = n / len(runs) if runs else 0.0
        print(f"{name:>18}  {len(runs):>6}  {n:>7}  {coverage:>6.1%}  "
              f"{mean_cost:>7.2f}  {mean_exp:>9.1f}  {elapsed:>6.1f}  {folder}/")

    total = sum(len(j) for j in jobs)
    print(f"\n{total} job record(s) written under {args.out_dir}/")


if __name__ == "__main__":
    main()
