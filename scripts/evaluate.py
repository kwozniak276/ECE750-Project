#!/usr/bin/env python3
"""Read the job records in runs/ and report what the workers actually did.

    python3 scripts/evaluate.py
    python3 scripts/evaluate.py runs/worker_b400 --no-optimal

Every number here comes from the records themselves, plus one thing they do
not contain: the optimal cost of each job, which is computed here by an
unbounded A* on the admissible heuristic. That is what makes solution quality
measurable rather than merely comparable -- without it, a worker that only
finishes easy jobs looks like a worker that solves jobs cheaply.

On grids too large to solve optimally, --no-optimal falls back to the
admissible lower bound, which is loose but free.
"""
from __future__ import annotations

import argparse
import math
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from warehouse.data.run import load_runs
from warehouse.heuristics.manhattan import ManhattanHeuristic
from warehouse.search.awastar import search


def geometric_mean(values) -> float:
    """As the planning literature reports expansion counts. Zeros shift to one."""
    vals = [max(float(v), 1.0) for v in values]
    return math.exp(sum(map(math.log, vals)) / len(vals)) if vals else float("nan")


def baselines(runs, optimal: bool, budget: int) -> tuple[dict, dict, int]:
    """Per job: the optimal cost if it can be had, else an admissible bound.

    Returns the costs, the expansions each optimal search took, and how many
    jobs could not be solved within ``budget``.
    """
    costs: dict[str, int] = {}
    effort: dict[str, int] = {}
    unknown = 0
    for run in runs:
        name = run.scenario.name
        if name in costs:
            continue
        layout = run.scenario.layout
        h = ManhattanHeuristic(layout, obstacle_aware=True)
        if not optimal:
            costs[name] = int(h.value(run.scenario.start))
            continue
        result = search(layout, run.scenario.start, h, 1.0, budget)
        if result.solved:
            costs[name] = result.cost
            effort[name] = result.expansions
        else:
            unknown += 1
    return costs, effort, unknown


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("runs", nargs="?", default="runs",
                    help="a job record, or a folder of them (default: runs)")
    ap.add_argument("--no-optimal", action="store_true",
                    help="skip the optimal solve; compare against the lower bound")
    ap.add_argument("--optimal-budget", type=int, default=2_000_000,
                    help="expansions the optimal solve may spend per job")
    ap.add_argument("--top", type=int, default=5, help="rows in the per-job lists")
    args = ap.parse_args()

    try:
        runs = load_runs(args.runs)
    except FileNotFoundError as exc:
        sys.exit(str(exc))

    optimal = not args.no_optimal
    label = "optimal" if optimal else "bound"
    jobs: dict[str, list] = defaultdict(list)
    for run in runs:
        jobs[run.scenario.name].append(run)
    workers: dict[str, list] = defaultdict(list)
    for run in runs:
        workers[run.worker.name].append(run)

    grids = {(r.scenario.width, r.scenario.height, len(r.scenario.boxes))
             for r in runs}
    shape = ", ".join(f"{w}x{h} with {b} boxes" for w, h, b in sorted(grids))
    print(f"{len(runs)} job records from {args.runs}: {len(jobs)} jobs, "
          f"{len(workers)} worker(s)")
    print(f"{shape}")

    t0 = time.time()
    best, effort, unknown = baselines(runs, optimal, args.optimal_budget)
    if optimal:
        print(f"solved {len(best)} job(s) optimally in {time.time() - t0:.1f}s, "
              f"{geometric_mean(effort.values()):.0f} expansions each (geo mean)"
              + (f", {unknown} too hard" if unknown else ""))
    else:
        print("comparing against the admissible lower bound, not the optimum")

    def over(run) -> float | None:
        """How far above the baseline this solution is, as a fraction."""
        b = best.get(run.scenario.name)
        return None if b is None or not b else (run.cost - b) / b

    # ---- what each worker did -------------------------------------------
    print("\nworkers")
    print(f"{'name':>16}  {'jobs':>5}  {'done':>5}  {'cov':>6}  {'cost':>6}  "
          f"{'over ' + label:>9}  {'exact':>6}  {'exp/done':>8}  {'wasted':>7}")
    order = sorted(workers, key=lambda n: workers[n][0].worker.budget)
    for name in order:
        group = workers[name]
        done = [r for r in group if r.solved]
        gaps = [g for g in (over(r) for r in done) if g is not None]
        spent = sum(r.expansions for r in group)
        burnt = sum(r.expansions for r in group if not r.solved)
        mean_cost = f"{statistics.fmean(r.cost for r in done):.1f}" if done else "-"
        excess = f"{statistics.fmean(gaps):+.1%}" if gaps else "-"
        # Matching a loose lower bound is not the same as being optimal, so
        # this column means nothing unless the baseline is the optimum.
        exact = (f"{sum(g == 0 for g in gaps) / len(gaps):.0%}"
                 if gaps and optimal else "-")
        print(
            f"{name:>16}  {len(group):>5}  {len(done):>5}  "
            f"{len(done) / len(group):>6.1%}  {mean_cost:>6}  {excess:>9}  "
            f"{exact:>6}  "
            f"{(f'{geometric_mean([r.expansions for r in done]):.0f}') if done else '-':>8}  "
            f"{(burnt / spent if spent else 0):>7.1%}"
        )
    note = ("exact: share of finished jobs solved perfectly.  " if optimal
            else "")
    print(f"\n  cov: jobs finished.  over {label}: mean excess of the delivered "
          f"solution.\n  {note}wasted: expansions spent on jobs that produced "
          f"nothing.")

    # ---- the price of a finished job ------------------------------------
    print("\nthe price of output")
    print(f"{'name':>16}  {'expansions':>11}  {'per finished job':>17}")
    for name in order:
        group = workers[name]
        spent = sum(r.expansions for r in group)
        done = sum(1 for r in group if r.solved)
        price = spent / done if done else float("inf")
        print(f"{name:>16}  {spent:>11}  {price:>17.0f}")
    total = sum(r.expansions for r in runs)
    finished = sum(1 for r in runs if r.solved)
    print(f"{'all':>16}  {total:>11}  "
          f"{(total / finished if finished else float('inf')):>17.0f}")

    # ---- returns to aptitude --------------------------------------------
    budgets = sorted({workers[n][0].worker.budget for n in workers})
    if len(budgets) > 1:
        print("\nreturns to budget")
        rows = []
        for name in order:
            group = workers[name]
            done = [r for r in group if r.solved]
            gaps = [g for g in (over(r) for r in done) if g is not None]
            rows.append((workers[name][0].worker.budget, len(done) / len(group),
                         statistics.fmean(gaps) if gaps else float("nan")))
        for (b0, c0, q0), (b1, c1, q1) in zip(rows, rows[1:]):
            quality = "" if math.isnan(q1 - q0) else f" and {q1 - q0:+.1%} on cost"
            print(f"  {b0:>6} -> {b1:<6}  {b1 / b0:>4.1f}x the budget buys "
                  f"{c1 - c0:+.1%} coverage{quality}")

    # ---- what makes a job hard ------------------------------------------
    print(f"\njob difficulty, by {label} cost")
    graded = [(best[n], rs) for n, rs in jobs.items() if n in best]
    if graded:
        lo = min(c for c, _ in graded)
        hi = max(c for c, _ in graded)
        step = max(1, (hi - lo + 1) // 6 or 1)
        buckets: dict[int, list] = defaultdict(list)
        counts: dict[int, int] = defaultdict(int)
        for cost, rs in graded:
            floor = lo + (cost - lo) // step * step
            buckets[floor].extend(rs)
            counts[floor] += 1
        for floor in sorted(buckets):
            rs = buckets[floor]
            rate = sum(r.solved for r in rs) / len(rs)
            print(f"  {label} {floor:>3}-{floor + step - 1:<3}  {counts[floor]:>4} job(s), "
                  f"{len(rs):>4} attempt(s)  {rate:>6.1%} finished  "
                  f"{'#' * int(round(rate * 30))}")

        taken = [best[n] for n, rs in jobs.items()
                 if n in best and any(r.solved for r in rs)]
        missed = [best[n] for n, rs in jobs.items()
                  if n in best and not any(r.solved for r in rs)]
        if taken and missed:
            print(f"\n  finished jobs average {label} {statistics.fmean(taken):.1f}; "
                  f"the {len(missed)} nobody finished average "
                  f"{statistics.fmean(missed):.1f}.")
            print("  Comparing raw mean cost across workers is therefore "
                  "misleading: a weak\n  worker's average is taken over the easy "
                  "jobs it managed to finish.")

    # ---- do workers agree? ----------------------------------------------
    shared = {n: rs for n, rs in jobs.items() if len(rs) > 1}
    print("\nagreement between workers")
    if not shared:
        print("  every job had one solver, so there is nothing to compare.\n"
              "  Re-run without --partition to measure this.")
    else:
        distinct, identical = [], 0
        for name, rs in shared.items():
            paths = {tuple(r.actions) for r in rs if r.solved}
            if paths:
                distinct.append(len(paths))
                identical += len(paths) == 1
        if distinct:
            print(f"  {len(distinct)} job(s) finished by more than one worker")
            print(f"  {identical / len(distinct):.1%} of them got the same path "
                  f"from everyone")
            print(f"  {statistics.fmean(distinct):.2f} distinct paths per job on "
                  f"average")
            print("\n  This is what hiring several workers buys over hiring one "
                  "repeatedly.\n  At 1.00 the workers are interchangeable and "
                  "the extra hires bought nothing.")

    # ---- the hardest jobs nobody finished -------------------------------
    unfinished = sorted(
        ((best.get(n, 0), n, rs) for n, rs in jobs.items()
         if not any(r.solved for r in rs)),
        reverse=True,
    )[: args.top]
    if unfinished:
        print("\nhardest jobs nobody finished")
        for cost, name, rs in unfinished:
            who = ", ".join(sorted({r.worker.name for r in rs}))
            print(f"  {name}  {label} {cost:>3}  "
                  f"{sum(r.expansions for r in rs):>7} expansions burnt by {who}")


if __name__ == "__main__":
    main()
