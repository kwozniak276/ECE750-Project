# LunarLander — worker traces and the AI that learns from them

Task environment for the ECE750 worker/platform game. A platform buys work
traces from scripted pilots of differing skill and trains an AI, by behaviour
cloning, to do their job.

This replaces the warehouse-planning environment (kept in `../../archive/`),
where a learned search heuristic never beat the hand-coded one.

## Setup

    python3 -m venv .venv
    .venv/bin/pip install -e ".[dev]"
    .venv/bin/python -m pytest tests -q

Rendering is off everywhere except `scripts/play.py`; everything runs on CPU.

## Watch it fly

    .venv/bin/python scripts/play.py --worker reference --episodes 3
    .venv/bin/python scripts/play.py --worker worker_t1          # a bad pilot
    .venv/bin/python scripts/play.py --model models/worker_t5_n200_s0.pt
    .venv/bin/python scripts/play.py --worker reference --video reports/ref.mp4

## The experiment

    .venv/bin/python scripts/calibrate_workers.py --candidates 60 --tiers 5
    .venv/bin/python scripts/collect_demos.py --n 200
    .venv/bin/python scripts/run_curve.py --train-seeds 3 --save-models models
    .venv/bin/python scripts/plot_curve.py

End to end this is well under an hour on one machine. Output lands in
`data/` (workers and traces), `models/` and `reports/` (`curve.png`,
`aptitude.png`, `curve.csv`, `curve.json`), all of it gitignored and
reproducible from the commands above.

## The pieces

**Environment** — Gymnasium's discrete `LunarLander-v3`. Eight state features,
four actions, episode reward as the quality score. A *task* is one episode
with randomized initial conditions, and the task seed fixes those conditions,
so the same seed is the same job for every worker and every model.

**Workers** (`src/lander/workers.py`) — the reference controller from
`gymnasium/envs/box2d/lunar_lander.py`, with its hard-coded constants lifted
into `ControllerParams`. `BASE_PARAMS` reproduces it exactly, and a test
asserts that action for action. A worker is a fixed perturbation of those
coefficients plus a fixed sloppiness level (probability of a random action);
its parameters never change across tasks, and no worker is trained.

**Aptitude** is measured, not assigned. `calibrate_workers.py` draws candidate
workers by perturbing each coefficient by `exp(U(-0.6, 0.6))` — nothing in the
draw aims at a skill level — runs every candidate over the same calibration
jobs, and keeps a ladder spanning the measured range. A representative ladder:

| worker | mean reward | landings |
|---|---|---|
| `worker_t1` | −39 | 2% |
| `worker_t2` | 43 | 7% |
| `worker_t3` | 120 | 52% |
| `worker_t4` | 198 | 84% |
| `worker_t5` | 277 | 100% |
| `reference` | 262 | 93% |

**Contracts** — a *work trace* is the full `(state, action)` sequence; a
*finished product* (`EpisodeResult.product`) is the terminal outcome and the
quality score with the actions stripped out. Both come out of one rollout.

**AI** (`src/lander/policy.py`, `src/lander/bc.py`) — an MLP, 8 → 64 → 64 → 4,
ReLU, cross-entropy, Adam. Every pair in a purchased trace is one supervised
example, and the only label is the action the worker took: no optimal action
is ever computed, because in the scenario this models nobody has one. Inputs
are standardized with training-set statistics that travel with the model. A
small validation split is held out and the best-validation weights are kept,
which stops the five-trace models from being fitted into noise. At deployment
the policy takes the argmax logit, so a deployed model is deterministic.

**Failed attempts are kept.** A platform that buys a trace buys whatever the
worker produced, crashes included — which is most of what `worker_t1` sells.

## Seed hygiene

`src/lander/seeds.py` keeps three disjoint blocks: calibration `0…`,
demonstrations `100000…`, evaluation `900000…`. Every model is scored on the
same held-out evaluation jobs, and no worker was ever paid for one of them.
Datasets along the learning curve are nested by construction — the first 5
traces are a prefix of the first 10 — and every worker is given the same jobs
in the same order, so two workers' datasets are comparable job for job.

## What the experiment varies

Workers (6) × traces purchased (5, 10, 25, 50, 100, 200) × training seeds (3),
each model evaluated on 100 held-out jobs, against two baselines: random
actions, and each worker's own score on those same jobs. `reports/curve.csv`
records mean reward, spread across training seeds, within-run reward standard
deviation, landing rate and success rate for every cell; `reports/curve.json`
adds per-fit rows and runtimes.

## Result

115 cells, 522 seconds. The relationship the handoff asked for is there.

| teacher | its own reward | AI @5 | @25 | @200 | AI landings @200 |
|---|---|---|---|---|---|
| random actions | — | — | — | −171 | 0% |
| `worker_t1` | −49 | −49 | −47 | −48 | 0% |
| `worker_t2` | 17 | −76 | −14 | 53 | 23% |
| `worker_t3` | 103 | −115 | −10 | 121 | 55% |
| `worker_t4` | 201 | −35 | 196 | 233 | 90% |
| `reference` | 231 | 25 | 230 | 233 | 90% |
| `worker_t5` | 273 | 194 | 272 | 273 | 100% |

Three things fall out of it, and all three are what the economic model needs.

**There is a learning curve, and it is steep and short.** Traces from a good
worker take the AI from nothing to its teacher's level in about 25 of them;
`worker_t5` is already at 267 after 10. Past that the curve is flat — the
hundredth trace from a worker you have already copied is worth nothing. The
left end is where the variance lives: at 5 traces the spread across training
seeds is 56 reward points for `worker_t5` and 99 for `reference`, against 0.2
and 14 at 200.

**The teacher is the ceiling.** Every curve flattens at its own dotted rule and
none crosses it. Cloning cannot invent skill the demonstrations do not contain,
which is the assumption the whole market rests on: the platform's AI is worth
what its training data was worth.

**Bad traces are nearly worthless but not quite.** `worker_t1`'s AI sits at
−48 from the first five traces to the two-hundredth: buying more of them buys
nothing at all. It is still 123 points above random, though, so even a
hopeless worker's traces carry *something* — enough to fly, not enough to
land. The interesting tier is the middle: `worker_t3` (103) is the only worker
still climbing at 200 traces, so its data is the only data whose marginal
value has not yet gone to zero.

A caveat worth keeping. Validation accuracy is a bad proxy for what the data
is worth: `worker_t1` fits its own traces to 90% accuracy and lands 0% of the
time, while `worker_t5` at 5 traces fits to 70% and lands 82%. The platform
cannot price traces by how well the model fits them.

## Not yet done

The economic model. Per the handoff, it waits until the learning relationship
is established: that the AI improves with traces purchased, and that whose
traces they are changes what they are worth.
