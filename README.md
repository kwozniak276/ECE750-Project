# Warehouse logistics environment

Stand-in task environment for the ECE750 worker/platform game. See
`ECE750_warehouse_learning_handoff.md` for the economic framing.

Three scripts do the work: one makes scenarios, one runs workers on them, one
reports on what they did. Training is a stub.

## Setup

    python3 -m venv .venv && .venv/bin/pip install -e .
    .venv/bin/python -m pytest tests -q

## Pipeline

    .venv/bin/python scripts/generate_scenarios.py --n 500 --width 6 --height 6 \
        --num-shelves 4 --num-boxes 3
    .venv/bin/python scripts/run_workers.py scenarios --budget 30 100 400 1600 \
        --partition
    .venv/bin/python scripts/evaluate.py
    .venv/bin/python scripts/visualize.py --run runs --open

## Scenarios

A scenario is one starting state of the game and nothing else, one per file:

    {
      "width": 6,
      "height": 6,
      "worker": [1, 3],
      "boxes": [[5, 5], [4, 5], [3, 3]],
      "targets": [[5, 4], [4, 1], [2, 2]],
      "shelves": [[0, 2], [2, 4], [4, 0], [4, 2]]
    }

Positions are `[row, col]`; box *i* belongs on target *i*. Free cells,
adjacency and flat indices are derived on load, never stored. `--out-dir`
defaults to `scenarios/`, and re-running the generator replaces the numbered
set already there. Shelf placements that cut the floor into pieces are
rejected and resampled, so every scenario is solvable.

## Runs

A run is one worker's attempt at one job, one per file, failures included:

    {
      "scenario": "scenario_000",
      "setup": { ...the scenario, verbatim... },
      "worker": {"name": "worker_b400", "budget": 400, "noise": 0.0,
                 "weight": 2.0, "seed": 0},
      "solved": true,
      "cost": 25,
      "actions": [1, 1, 4, 0, 2, 5, ...],
      "expansions": 400,
      "h_evals": 903,
      "n_incumbents": 2,
      "exhausted": false
    }

`run_workers.py` takes a scenario folder or a single scenario file and one or
more budgets. `--budget` is the worker's aptitude, the expansions it may spend
on each job. `--noise` is the probability of expanding a node the heuristic
did not nominate, which is what makes two workers of the same aptitude differ;
at 0 the search is deterministic. By default every worker attempts every
scenario; `--partition` deals each scenario to exactly one worker instead, so
a job has one solver and no counterfactual, as in the game.

Files land in `runs/run_<scenario>.json` when a job has exactly one solver (a
single budget, or `--partition`), and in `runs/<worker>/run_<scenario>.json`
otherwise, since the same job then has one record per worker.

The states along the path are not stored: replaying the actions rebuilds them
in ~100us, and `Run.states()` raises if an action is illegal or a solved run
fails to end on the goal in `cost` steps, so a stale or hand-edited record
fails loudly. Actions are `Action` values: 0-3 move, 4 picks up, 5 drops.

A failed job keeps `solved: false`, no path, and a real `expansions` count:
the worker took the job, spent the effort and delivered nothing, which is an
observable event and not an absence of one.

## Evaluate

`evaluate.py` reads the job records and reports on them. Everything it prints
comes from the records, plus one thing they do not contain: the optimal cost
of each job, which it computes with an unbounded A\* on the admissible
heuristic (about 500 expansions per job on the 6x6 tier). That is what makes
quality measurable rather than merely comparable. `--no-optimal` falls back to
the admissible lower bound on grids too big to solve exactly.

    workers            jobs taken and finished, mean cost, how far above
                       optimal, share solved perfectly, expansions per
                       finished job, and expansions burnt on jobs that
                       produced nothing
    price of output    total expansions divided by jobs finished
    returns to budget  what each step up in aptitude bought, in coverage
                       and in solution quality
    job difficulty     finish rate by optimal cost, and the gap between the
                       difficulty of jobs that got finished and jobs that
                       did not
    agreement          on jobs several workers attempted, how often they
                       produced the same path; this is what hiring several
                       workers buys over hiring one repeatedly, and it is
                       unmeasurable under --partition
    hardest jobs       the ones nobody finished, and the effort burnt on them

The difficulty section is the one to read before comparing workers. A weak
worker's mean cost is an average over the easy jobs it managed to finish, so
it can look like the *better* worker; measuring against each job's optimum is
what removes that.

## Mechanics

Carry semantics, unit costs. The agent holds at most one box, may walk over
boxes on the floor, and only shelves block movement. Two boxes may not share a
cell. There are no deadlocks, so every scenario on a connected layout is
solvable.

Workers and the AI run the same anytime weighted A*. A worker's aptitude is
its expansion budget; the AI differs only in using a learned heuristic.

Every scenario has its own shelves and targets, so a `State` -- agent cell,
box cells, carried box -- means nothing without the scenario it belongs to.
Whatever the learned heuristic ends up encoding, it has to take the layout as
input, not just the state.

## Layout

    src/warehouse/env          grid, state type, actions, scenario generation
    src/warehouse/search       AWA*, exact-h* backward sweep
    src/warehouse/heuristics   zero, Manhattan, learned (stub)
    src/warehouse/agents       the worker
    src/warehouse/data         scenario and run files
    src/warehouse/learning     network and training loop (stubs)
    src/warehouse/game         economic layer, later

    scenarios/   generated scenarios, one per file
    runs/        one record per job, and the visualizer's HTML output

## What the dials actually do

Measured on a 6x6 tier against exact h*, before the per-scenario layouts
landed; re-measure before quoting.

Budget controls **whether a job gets finished**: from 30 to 1600, coverage
runs 5% to 100%. It barely touches anything else.

Noise controls **how far workers of the same aptitude differ**. With it off,
six workers at one budget hand over one path between them.

Neither makes a worker finish *badly*. Cost over optimum stays near 1.00
across every budget and noise tried, because the anytime loop repairs wasted
expansions and Manhattan is strong at this size. The lever for solution
quality is instance difficulty: Manhattan ignores travel between drop-offs,
so it loosens as boxes multiply.

So the trade-off the handoff note hypothesises, skilled workers giving
accurate labels and unskilled ones giving noisy but plentiful data, does not
appear on its own. Unskilled workers give *less* data of the *same* quality.
What noise buys instead is decorrelation: hiring six different workers beats
hiring one worker six times, which is a mechanism the economic layer can use.
