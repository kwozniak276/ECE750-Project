# ECE750 — labour-replacing AI, a multi-agent study

A platform hires workers to fly LunarLander. Workers may also sell recordings
of their own flights, which the platform uses to train an AI that then
competes with them for the same work. Every agent is trained with
independent PPO. Five variants differ only in what collective action the
workers may take.

This file is the repo's only documentation: how it is laid out, how to run
it, and how it works mechanically. Findings and interpretation live in
`results/ANALYSIS.md`; a self-contained description of the result set for a
reader who did not run it is in `results/HANDOFF_RESULTS.md`.

## Setup

    python3 -m venv .venv
    .venv/bin/pip install -e ".[dev]"
    .venv/bin/python -m pytest -q          # 129 tests

CPU only. Rendering is off everywhere except `scripts/play.py`.

Two sanity checks that need no checkpoint:

    .venv/bin/python scripts/play.py --worker reference --episodes 3
    .venv/bin/python scripts/play_game.py --episodes 20

The first flies a scripted worker; the second plays the economic game under
hand-coded policies, which is the baseline every learned policy is set
beside.

## Reproducing the results without retraining

Ten checkpoints are kept in the repo (4.6 MB). They are all that is needed:

    runs/<MODE>_s1/ckpt_final.pt     separate worker networks, update 1500
    runs/<MODE>_sh1/ckpt_final.pt    one shared worker network, update 600

where `<MODE>` is `NONE`, `DATA_STRIKE`, `COORDINATED_ENTRY`,
`ROYALTY_POOL` or `WAGE_STRIKE`.

Rebuild both result folders — charts, tables and per-turn traces — in about
three minutes:

    bash scripts/build_results.sh

Or one scenario at a time:

    # 500 deterministic episodes, seeds 10000-10499
    .venv/bin/python scripts/eval_marl.py runs/NONE_s1/ckpt_final.pt \
        --episodes 500 --procs 9 --json reports/sweep/eval_NONE_s1.json

    # the same episodes, keeping every turn
    .venv/bin/python scripts/trace_episodes.py runs/NONE_s1/ckpt_final.pt \
        --tag NONE --episodes 500 --out results/seed1_converged1500/traces

    # charts + tables from whatever traces are present
    .venv/bin/python scripts/make_results.py \
        --traces results/seed1_converged1500/traces \
        --out results/seed1_converged1500 --run-glob 'runs/{tag}_s1'

    # the pre-registered comparison table
    .venv/bin/python scripts/compare_scenarios.py

## Retraining from scratch

Each scenario is one process; 1500 updates takes roughly half an hour on
nine cores.

    .venv/bin/python scripts/train_marl.py --run-dir runs/NONE_s1 \
        --updates 1500 --procs 9 \
        --game '{"platform_sees_membership": false, "royalty_options": [0.0]}'

To continue an existing run, pass `--resume` **and repeat `--updates`** —
omitting it on a resume truncates the run.

A whole sweep:

    SEEDS=1 UPDATES=1500 PROCS=9 bash scripts/run_sweep.sh
    SHARED=1 bash scripts/run_sweep.sh          # shared worker network

## Rebuilding the surrogate

Only needed if the task or the worker ladder changes. The fitted artefacts
(`reports/curve_knn.csv`, `reports/surrogate_knn.json`) are in the repo and
are read at runtime by every experiment — **delete them and nothing runs.**

    .venv/bin/python scripts/calibrate_workers.py --candidates 60 --tiers 5
    .venv/bin/python scripts/collect_demos.py --n 200
    .venv/bin/python scripts/run_curve.py
    .venv/bin/python scripts/calibrate_knn.py
    .venv/bin/python scripts/fit_mixing_knn.py

## How it works

### The task layer — `src/lander/`

A worker is a scripted PID-style LunarLander controller: a fixed parameter
vector plus a noise level, in `data/workers.json`. `workers.py` builds them,
`rollout.py` flies them, `io.py` stores flights, `bc.py` clones a policy from
a set of flights. A flight's economic value is its normalised return,
`valuation`, roughly 0..1 for environment reward 100..300.

### The surrogate — `src/labor/envs/`

Flying thousands of landings inside every game turn is far too slow, so the
behaviour-cloning learning curve was measured once offline and is replayed
during experiments. `calibrated.py` holds a k-nearest-neighbour model over
(dataset size, data composition) that returns the valuation a cloned policy
would reach; `mixing.py` is the rule for combining neighbours. During a game
no lander is ever flown — AI skill is interpolated from the measured curve.

### The game — `src/labor/`

`game.py` is a phase-structured step function. One turn runs:

    market -> execute -> submit -> prepare -> [membership] -> [collective] -> settle

The platform posts a wage and may open a recordings contract; workers accept
or refuse; accepted workers fly jobs; workers choose whether to submit a
recording; the platform may retrain the AI; the collective phases run only in
the four non-`NONE` modes; settlement pays everyone. `state.py` is the
mutable state, `config.py` every economic constant, `actions.py` and
`spaces.py` the action and observation layout, `observations.py` what each
agent is shown, `policies.py` hand-coded baselines, `driver.py` the loop that
plays whole episodes.

Episodes end stochastically — `termination_prob = 0.02` per turn — giving a
geometric length, mean about 49 turns.

### The learners — `src/marl/`

`ppo.py` trains every agent with independent PPO: its own actor-critic, its
own return, no central critic and no shared reward. `nets.py` is one trunk
per agent with a separate action head per phase, and masks applied to logits
so illegal actions cannot be sampled. `spec.py` derives each agent's spaces,
`rollout.py` plays one episode and collects transitions, `vec.py` runs
episode collection across processes, `evaluate.py` replays a frozen
checkpoint.

Because episode length is geometric, returns are computed in `hazard`
horizon mode, which is equivalent to discounting at `gamma = 1 - p` on a
fixed horizon and much lower variance than treating each episode as
episodic.

### Training and evaluation are separate

Nothing in a result table is a training statistic. Training collects 64
episodes per update with exploration on. Evaluation loads the frozen
checkpoint and plays 500 fresh episodes with argmax actions, over seeds
10000-10499 — the same seeds for every scenario, so differences are paired.
Training, demonstration and evaluation seed blocks are disjoint.

## Layout

    src/lander/      LunarLander workers, flights, behaviour cloning
    src/labor/       the economic game, its state, spaces and config
    src/labor/envs/  the KNN surrogate that stands in for BC training
    src/marl/        independent PPO, rollout collection, evaluation
    scripts/         everything runnable; see the sections above
    tests/           129 tests; invariants, not magnitudes
    docs/            the frozen collective-action contract and the
                     pre-registered evaluation criteria
    data/            workers.json, the worker ladder
    reports/         the fitted surrogate and per-scenario eval JSON
    runs/            one directory per training run; ckpt_final.pt is kept
    results/         the two result sets, plus ANALYSIS and HANDOFF

Regenerable and therefore not in the repo: `runs/*/metrics.jsonl`,
`ckpt_latest.pt`, training logs, `models/`, `data/demos*/`, and
`reports/archive/`. See `.gitignore`.

## Data formats

`results/<sweep>/` holds three machine-readable files. `episode_stats.csv` is
one row per evaluated episode. `training_curve.csv` is worker and platform
return per training update. `traces/trace_<MODE>.json.gz` is every turn of
every episode:

```python
import gzip, json
d = json.load(gzip.open("results/seed1_converged1500/traces/trace_NONE.json.gz", "rt"))
d["meta"]["roster"]                     # ['worker_t3','worker_t4','worker_t5','reference']
[t["base_wage"] for t in d["episodes"][0]["trace"]]
```

Per-worker arrays in a trace are in roster order. Full schema in
`results/HANDOFF_RESULTS.md`.
