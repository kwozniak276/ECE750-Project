# LunarLander — worker traces and the AI that learns from them

Task environment for the ECE750 worker/platform project. Scripted pilots of
differing skill fly LunarLander, their flights are recorded as demonstrations,
and an AI is trained on those demonstrations by behaviour cloning.

No economic model is implemented yet. Nothing here is bought or sold; this
stage only establishes what demonstrations are worth in performance terms.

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

**Two views of an episode** — a *work trace* is the full `(state, action)`
sequence, and this is what behaviour cloning trains on. A *finished product*
(`EpisodeResult.product`) is the terminal outcome and the quality score with
the actions stripped out. Both come out of one rollout. The second is unused
so far; it is the hook for the ordinary-versus-recording contract distinction
when the economic model arrives.

**AI** (`src/lander/policy.py`, `src/lander/bc.py`) — an MLP, 8 → 64 → 64 → 4,
ReLU, cross-entropy, Adam. Every pair in a demonstration is one supervised
example, and the only label is the action the worker took: no optimal action
is ever computed, because in the scenario this models nobody has one. Inputs
are standardized with training-set statistics that travel with the model. A
small validation split is held out and the best-validation weights are kept,
which stops the five-trace models from being fitted into noise. At deployment
the policy takes the argmax logit, so a deployed model is deterministic.

**Failed attempts are kept.** A demonstration set is whatever the worker
produced, crashes included — which is most of what `worker_t1` produces. No
filtering to successful flights.

## Seed hygiene

`src/lander/seeds.py` keeps three disjoint blocks: calibration `0…`,
demonstrations `100000…`, evaluation `900000…`. Every model is scored on the
same held-out evaluation jobs, and none of those jobs appears in any
demonstration set.
Datasets along the learning curve are nested by construction — the first 5
traces are a prefix of the first 10 — and every worker is given the same jobs
in the same order, so two workers' datasets are comparable job for job.

## What the experiment varies

Workers (6) × demonstrations used (5, 10, 25, 50, 100, 200) × training seeds (3),
each model evaluated on 100 held-out jobs, against two baselines: random
actions, and each worker's own score on those same jobs. `reports/curve.csv`
records mean reward, spread across training seeds, within-run reward standard
deviation, landing rate and success rate for every cell; `reports/curve.json`
adds per-fit rows and runtimes.

## Result

115 cells, 522 seconds. The relationship the handoff asked for is there.

| worker | worker's own score | AI @5 | @25 | @200 | AI landings @200 |
|---|---|---|---|---|---|
| random actions | — | — | — | −180 | 0% |
| `worker_t1` | −49 | −49 | −47 | −48 | 0% |
| `worker_t2` | 17 | −76 | −14 | 53 | 23% |
| `worker_t3` | 103 | −115 | −10 | 121 | 55% |
| `worker_t4` | 201 | −35 | 196 | 233 | 90% |
| `reference` | 231 | 25 | 230 | 233 | 90% |
| `worker_t5` | 273 | 194 | 272 | 273 | 100% |

### The learning curve is steep and short

Demonstrations from a good worker take the AI from nothing to its worker's
level in about 25 of them, and `worker_t5` is already at 267 after 10. Past
that the curve is flat: the hundredth demonstration from a worker the model has
already learned to imitate adds nothing. The left end is where the variance
lives — at 5 demonstrations the spread across training seeds is 56 reward
points for `worker_t5` and 99 for `reference`, against 0.2 and 14 at 200.

### Whose demonstrations they are matters more than how many

`worker_t3` trained on 200 demonstrations reaches 121. `worker_t5` trained on
10 reaches 267. Twenty times the data from a worse worker does not close the
gap, because the information simply is not in it.

### The AI inherits its worker's skill but not their carelessness

This is the result that needed correcting, and it is the interesting one. A
worker has two separate defects: badly tuned control coefficients, and
sloppiness (a fixed probability of pressing a random button). The network
cannot learn a coin flip, so it fits the controller underneath and silently
discards the fumbles. The AI therefore converges on the worker's *noise-free*
controller, which for a careless worker is better than the worker themselves:

| worker | sloppiness | as observed | AI @200 | worker with noise removed |
|---|---|---|---|---|
| `worker_t1` | 0.083 | −49.0 | −48.0 | −44.6 |
| `worker_t2` | 0.059 | 16.7 | 52.9 | 44.9 |
| `worker_t3` | 0.028 | 103.5 | 120.9 | 151.1 |
| `worker_t4` | 0.024 | 201.5 | 232.8 | 220.9 |
| `reference` | 0.000 | 230.7 | 232.5 | 230.7 |
| `worker_t5` | 0.018 | 272.7 | 272.8 | 272.5 |

The AI tracks the right-hand column, not the left. `reference` has no
sloppiness to remove and gains nothing; `worker_t1` is sloppy *and* badly
tuned, so removing the sloppiness still leaves a bad controller.

Replacing the deployment rule confirms the mechanism. Sampling from the softmax
instead of taking the argmax reintroduces randomness and collapses the effect —
`worker_t2`'s model falls from 61 to 12 and `worker_t4`'s from 233 to 200,
both back to roughly their worker's observed score.

Two forces decide whether a given AI lands above or below its worker. Removing
sloppiness pushes it up; distribution shift pushes it down, because the model
only ever saw states its worker visited and must guess once it drifts off that
path. `worker_t3` shows the second force clearly: its noise-free controller is
worth 151, but its AI only reaches 121.

### Bad demonstrations are nearly worthless, but not worthless

`worker_t1`'s AI sits at −48 from the first five demonstrations to the two
hundredth. More of them changes nothing. It is still 130 points above random,
though, so even a hopeless worker's demonstrations carry something — enough to
fall in a controlled way, not enough to land.

### Do not judge demonstrations by how well the model fits them

`worker_t1`'s model reaches 90% agreement with its worker on held-out moments
and lands 0% of the time. `worker_t5`'s model at 5 demonstrations reaches 70%
agreement and lands 82% of the time. Fit quality and usefulness come apart
badly, which matters for any later attempt to price demonstrations.

## Known weaknesses

**The task is easy.** Fixed start position, fixed landing pad, eight state
features. That is why behaviour cloning works so readily here and why the
warehouse environment it replaced did not.

**Six workers, one draw.** The aptitude axis has six points, selected from one
seeded pool of sixty candidates. A different pool seed would give a different
ladder.

**The denoising result rests on one mechanism,** evidenced by the sampling
comparison above, on one set of models.

## The economic game

The learning relationship above is what the economic model was waiting on, and
it now exists: `src/labor/` holds the machinery of the labor-replacing game —
one platform, N workers, competitive recording contracts, and an AI trained on
whatever gets sold. It is a gym-style multi-agent environment with the
production task kept interchangeable, so the same rules run over a fast
synthetic task or over the LunarLander setup documented above.

    .venv/bin/python scripts/play_game.py --episodes 20
    .venv/bin/python scripts/play_game.py --task lunar --trace --max-turns 20

See `src/labor/README.md`. No economic policy is learned yet; the heuristics
there are baselines.
