#!/usr/bin/env python3
"""Summarise what the workers produced, and grade the heuristics against h*.

On any tier: coverage, solution cost and expansions per aptitude level.
On the small tier, where the state space can be enumerated: how far the
recorded labels sit above the truth, how much of the state space the samples
touch, and how that coverage is spread by distance from the goal.

That last table is the one to watch. Bettker et al.'s central finding is that
narrowly distributed samples produce a poor heuristic even when their labels
are near perfect, and a worker's solution path is about as narrow as sampling
gets.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from warehouse.agents.agent import incumbent_spectrum, make_workers
from warehouse.config import Config
from warehouse.data.dataset import coverage_stats, label_error, pool, sai
from warehouse.data.scenario import Scenario
from warehouse.data.trace import RunFile
from warehouse.evaluation.metrics import evaluate_agent, heuristic_report
from warehouse.heuristics.base import ZeroHeuristic
from warehouse.heuristics.manhattan import ManhattanHeuristic
from warehouse.search.exhaustive import perfect_h


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/small.yaml")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--exact", action="store_true",
                    help="enumerate the state space for h*; small tier only")
    ap.add_argument("--spectrum", type=int, default=50,
                    help="instances to count distinct incumbents on; 0 to skip")
    args = ap.parse_args()

    cfg = Config.load(args.config)
    scenario = Scenario.load(f"scenarios/{cfg.name}.json")
    layout = scenario.layout
    held_out = scenario.instances[cfg.n_train:]

    runs = sorted(Path(args.runs_dir).glob(f"{scenario.name}__*.json"))
    if not runs:
        sys.exit(f"no runs found in {args.runs_dir}/ for scenario {scenario.name}")

    h_star = perfect_h(layout) if args.exact else None
    if h_star is not None:
        print(f"state space      {len(h_star)} states reachable to the goal")
        print(f"deepest state    h* = {max(h_star.values())}\n")

    # ---- what each aptitude level produced ------------------------------
    print("recorded work")
    print(f"{'worker':>14}  {'cov':>6}  {'cost':>7}  {'samples':>8}  "
          f"{'unique':>7}  {'excess':>7}  {'reach':>7}")
    pooled_all = []
    for path in runs:
        run = RunFile.load(path)
        samples = pool(run.traces)
        labelled = sai(samples)
        pooled_all.extend(samples)
        mean_cost = (sum(t.cost for t in run.traces) / len(run.traces)
                     if run.traces else float("nan"))
        excess = reach = float("nan")
        if h_star is not None:
            excess = label_error(labelled, h_star)["mean_excess"]
            reach = coverage_stats(labelled, h_star)["fraction"]
        print(f"{run.agent_name:>14}  {run.coverage:>6.1%}  {mean_cost:>7.2f}  "
              f"{len(samples):>8}  {len(labelled):>7}  {excess:>7.2f}  {reach:>6.2%}")

    if pooled_all:
        combined = sai(pooled_all)
        print(f"{'all pooled':>14}  {'':>6}  {'':>7}  {len(pooled_all):>8}  "
              f"{len(combined):>7}", end="")
        if h_star is not None:
            print(f"  {label_error(combined, h_star)['mean_excess']:>7.2f}"
                  f"  {coverage_stats(combined, h_star)['fraction']:>6.2%}")
            print("\n  pooling lowers the excess below any single worker's: SAI makes "
                  "data value\n  non-additive across workers, which is a result for the "
                  "economic layer.")
        else:
            print()

    # ---- where in the state space the samples actually are --------------
    if h_star is not None and pooled_all:
        spread = coverage_stats(sai(pooled_all), h_star)["by_depth"]
        print("\nstate-space coverage by distance from the goal")
        for depth in sorted(spread):
            bar = "#" * int(round(spread[depth] * 40))
            print(f"  h*={depth:>3}  {spread[depth]:>6.1%}  {bar}")

    # ---- heuristics on held-out starts ----------------------------------
    print("\nsearch on held-out starts")
    baselines = [
        ("zero", ZeroHeuristic()),
        ("manhattan", ManhattanHeuristic(layout)),
        ("manhattan+obstacles", ManhattanHeuristic(layout, obstacle_aware=True)),
    ]
    print(f"{'heuristic':>20}  {'cov':>6}  {'cost':>7}  {'geo exp':>9}")
    for label, h in baselines:
        from warehouse.agents.agent import Agent

        report = evaluate_agent(
            Agent(h, cfg.weight, cfg.ai_budget, label), layout, held_out
        )
        print(f"{label:>20}  {report.coverage:>6.1%}  {report.mean_cost:>7.2f}  "
              f"{report.geo_expansions:>9.1f}")

    if h_star is not None:
        print("\nheuristic quality over the whole state space")
        print(f"{'heuristic':>20}  {'mean |h-h*|':>12}  {'rank corr':>10}  {'admiss':>7}")
        for label, h in baselines:
            r = heuristic_report(h, h_star)
            print(f"{label:>20}  {r['mean_abs_error']:>12.3f}  "
                  f"{r['rank_correlation']:>10.3f}  {str(r['admissible']):>7}")

    # ---- can aptitude levels separate at all? ---------------------------
    if args.spectrum:
        counts = incumbent_spectrum(
            layout, scenario.instances[: args.spectrum], cfg.weight
        )
        hist = {c: counts.count(c) for c in sorted(set(counts))}
        print(f"\ndistinct solutions an unbounded search finds, over "
              f"{len(counts)} instances")
        for k, v in hist.items():
            print(f"  {k:>2} solution(s): {v:>4} instances  {'#' * (40 * v // len(counts))}")
        print(f"  mean {sum(counts) / len(counts):.2f}")
        print("\n  This is the ceiling on how far aptitude can separate workers: no\n"
              "  budget can yield a trace that is not one of these. A mean near 1\n"
              "  means budget alone is buying you very little variety in the data.")


if __name__ == "__main__":
    main()
