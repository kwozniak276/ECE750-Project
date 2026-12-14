# Warehouse logistics environment

Stand-in task environment for the ECE750 worker/platform game. See
`ECE750_warehouse_learning_handoff.md` for the economic framing.

Everything below is implemented except the training stage.

## Setup

    python3 -m venv .venv && .venv/bin/pip install -e .
    .venv/bin/python -m pytest tests -q

## Pipeline

    .venv/bin/python scripts/01_generate_instances.py --config configs/small.yaml
    .venv/bin/python scripts/02_run_workers.py        --config configs/small.yaml
    .venv/bin/python scripts/04_evaluate.py           --config configs/small.yaml --exact
    .venv/bin/python scripts/visualize.py --run runs/small__worker_b1600.json --open

`03_train.py` is a stub. Step 4's `--exact` enumerates the state space for
true h*, so use it on the small tier only.

## Mechanics

Carry semantics, unit costs. The agent holds at most one box, may walk over
boxes on the floor, and only shelves block movement. Two boxes may not share a
cell. There are no deadlocks, so every instance on a connected layout is
solvable. Layout, shelves and targets are fixed; only starting positions vary.

Workers and the AI run the same anytime weighted A*. A worker's aptitude is
its expansion budget; the AI differs only in using a learned heuristic.

## Layout

    src/warehouse/env          grid, state type, actions, instance generation
    src/warehouse/search       AWA*, exact-h* backward sweep
    src/warehouse/heuristics   zero, Manhattan, learned (stub)
    src/warehouse/agents       workers and the AI (one class, two configs)
    src/warehouse/data         scenarios, traces, encoding, pooling and SAI
    src/warehouse/learning     network and training loop (stubs)
    src/warehouse/evaluation   metrics
    src/warehouse/game         economic layer, later

    scenarios/   generated job sets
    runs/        recorded traces, and the visualizer's HTML output

## Aptitude has three dials, and they do different jobs

Set in `configs/*.yaml`. Measured on the 6x6 two-box tier against exact h*.

`worker_budgets` controls **whether a job gets finished**. From budget 30 to
1600, coverage runs 5% to 100%. It barely touches anything else.

`worker_noise` is the probability of expanding a node the heuristic did not
nominate, which controls **how far workers of the same aptitude differ**. With
it off the search is deterministic and six workers at the same budget hand
over one trace between them. At 0.6 they produce 2.93 distinct traces per
instance and reach 5.0% of the state space instead of 3.8%, paying for it
with coverage, 98% down to 96%.

Neither dial makes a worker finish *badly*. Cost over optimum stays at 1.00
across every budget and noise tried, because the anytime loop repairs wasted
expansions and Manhattan is strong here, mean error 4.4 with rank correlation
0.93. Raising the AWA* weight does not help either: at w=15 the first solution
is still only 6% above optimal.

The lever for solution quality is **instance difficulty**. Manhattan ignores
travel between drop-offs, so it loosens as boxes multiply: distinct solutions
per instance go from 1.32 at two boxes to 2.72 at five, and the first solution
found from 3% to 9% above the final one. The small tier now ships with three
boxes for this reason.

So the trade-off the handoff note hypothesises, skilled workers giving
accurate labels and unskilled ones giving noisy but plentiful data, does not
appear on its own. Unskilled workers give *less* data of the *same* quality.
What noise buys instead is decorrelation: hiring six different workers beats
hiring one worker six times, which is a mechanism the economic layer can use.

## Where the samples actually are

Pooled traces reach about 10% of the 33,792-state space, but that is 100% of
the states within three steps of the goal and under 4% of those beyond thirty.
Expect the learned heuristic to be uninformative in exactly the regions a
search spends its time in. `04_evaluate.py --exact` prints the histogram.
