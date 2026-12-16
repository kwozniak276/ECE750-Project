# KNN-1 surrogate calibration

The record of the measurement behind `reports/curve_knn.csv` and
`reports/surrogate_knn.json`. The MLP calibration it replaces is written up in
`README.md` ("What the experiment varies", "Result") and its files —
`reports/curve.csv`, `reports/surrogate.json` — are untouched and still
loadable.

## Why it was redone

`src/labor/envs/calibrated.py` is a lookup table over a measurement, not a
model. The measurement it was built on used an 8-64-64-4 MLP trained for 40
epochs. The platform now clones with **1-nearest-neighbour over a scipy
cKDTree**, which fits ~500x faster. A lookup table of a learner nobody runs is
simply wrong, so the whole table was re-measured.

## What was measured

Everything below is a real LunarLander-v3 rollout of a real KNN-1 model fitted
to real worker recordings. **Only the worker's own recorded action is ever a
label.** No optimal, privileged or oracle controller appears anywhere in
training; the reference controller is one of the six workers, learned from
exactly like the rest.

| | |
|---|---|
| learner | `KNN(k=1)` from `sandbox/knn_variants.py` — standardized features, cKDTree, argmax of the single nearest label |
| recording pool | 1000 per worker, `data/demos_pool/` (`scripts/collect_demos.py --n 1000`) |
| held-out jobs | 200, every model scored on the same ones |
| curve grid | 6 workers x {5, 10, 25, 50, 100, 200} x **12 independent recording draws** = 468 fits |
| mixture grid | 848 fits: all 15 pairs x 4 sizes x 3 ratios x 2 draws, 120 random multi-worker compositions x 2 draws, and a dense sweep of one 4-worker roster |
| total | 1316 fits, 636 s on 20 processes |

### Why draws and not training seeds

KNN-1 is deterministic given a dataset: refitting it twice on the same
recordings gives byte-identical answers, so a "training seed" measures
nothing. All the variance is in *which* recordings were bought. Each cell is
therefore twelve independent subsets drawn from the thousand-recording pool,
not twelve refits of one subset. The existing 200-recording demo set only
admits one subset at n=200, which is why the pool was extended; the first 200
recordings of the new pool are bit-identical to `data/demos/`, verified.

### Seed hygiene

`src/lander/seeds.py` blocks, all disjoint, all verified at the top of
`scripts/calibrate_knn.py`:

| purpose | block | used here |
|---|---|---|
| worker aptitude calibration | `0 …` | — |
| recordings (training data) | `100000 …` | `100000..100999` |
| evaluation (scoring) | `900000 …` | `900000..900199` |
| the game's own jobs | `1000000 …` | live check only: recorded on `1000000..1015999`, scored on `50000000..50000119` |

Nothing a model is scored on was ever recorded for it, in the calibration or
in the live check.

## The learning curve

Mean AI reward over 12 independent recording draws, +/- the standard
deviation **across draws** (not within a run). The worker's own score on the
same 200 jobs is the ceiling.

| worker | own score | n=5 | n=10 | n=25 | n=50 | n=100 | n=200 | landings @200 |
|---|---|---|---|---|---|---|---|---|
| `worker_t1` | −50 | −80 ±13 | −70 ±15 | −58 ±4 | −56 ±6 | −53 ±3 | −52 ±3 | 1% |
| `worker_t2` | 18 | −111 ±50 | −47 ±26 | −33 ±20 | −9 ±17 | 6 ±8 | 8 ±7 | 8% |
| `worker_t3` | 115 | −103 ±86 | −60 ±34 | 15 ±33 | 45 ±21 | 72 ±20 | 82 ±7 | 40% |
| `worker_t4` | 221 | −59 ±65 | 44 ±33 | 126 ±27 | 152 ±20 | 170 ±17 | 189 ±6 | 80% |
| `reference` | 244 | 48 ±67 | 126 ±42 | 188 ±16 | 219 ±6 | 229 ±9 | 233 ±7 | 91% |
| `worker_t5` | 274 | 107 ±76 | 177 ±30 | 247 ±9 | 258 ±6 | 266 ±2 | 270 ±2 | 100% |

The floor — what the platform deploys before it owns a recording — is **−137**,
the constant no-op that `KNNLunar.initial_model` returns. A nearest-neighbour
model cannot be built from zero points, so there is no "untrained network" to
measure; the MLP's −387 was an unfitted net jamming one thruster. −137 is not
worse than random play (−173), but it is just as worthless to the customer: it
never lands.

### The KNN curve is slower than the MLP curve

This is the biggest behavioural change and it is not an artifact. Against the
MLP, 1-NN starts far lower and climbs far longer: `worker_t5` reached 267 at
n=10 under the MLP and reaches 177 here; `worker_t4` ended at 233 under the
MLP and ends at 189 here. Two separate things cause it:

1. **A real property of 1-NN.** With few recordings the tree is sparse, so a
   query far from any stored state is answered by whatever happens to be
   nearest, and the model has no way to interpolate. A network generalizes
   between demonstrations; a lookup table does not.
2. **The MLP numbers were measured on a lucky dataset.** The old curve used
   the nested *prefix* of the demo set — the first n recordings, i.e. jobs
   `100000..100000+n`. Measured on that same prefix, KNN-1 at n=200 scores 209
   for `worker_t4` against 189 averaged over twelve random draws, and 83 vs 82
   for `worker_t3`; at n=10 the prefix gives `reference` 182 against a
   draw-average of 126. The prefix is an easy set of jobs. The draw-average is
   the honest answer to "what is n recordings from this worker worth", and it
   is the number in `curve_knn.csv`.

Point 2 also applies to the MLP curve, which was never re-measured over draws.
Some of the MLP-vs-KNN gap at small n is therefore a comparison of a lucky
dataset against an average one, not of two learners. Re-running the MLP curve
over draws would separate them; it has not been done.

The slow start was checked directly against the real task — see
"Live validation" below.

## The mixing rule

`curve_knn.csv` covers datasets from one worker. The game buys from several at
once, and that is the only part of the surrogate that is a model rather than a
lookup, so it is fitted and judged on compositions it was **not** fitted to:
353 compositions, each measured over 2–6 independent recording draws, split in
half 16 times, fitted on one half and scored on the other.

The noise floor is the standard error of the targets, **not** the
draw-to-draw spread: a rule predicts the mean over draws, so its irreducible
error is `sd/sqrt(draws)`, which is 10.4, not 15.2. (The MLP fit compared its
RMSE against the raw spread, which sets the bar lower than it should be.)

Candidates, held-out RMSE in reward points over all six workers:

| rule | held-out | in-sample | param |
|---|---|---|---|
| **dispersion** `blend − λ(1−Σs²)(g_max−g_min)` | **13.4** | 13.4 | λ = 0.065 |
| deficit `blend − λ(g_max−blend)` | 13.5 | 13.6 | 0.065 |
| contamination `blend − λ(1−s_best)(g_max−g_min)` | 13.5 | 13.6 | 0.050 |
| linear `Σ s_i g_i` (baseline) | 15.2 | 15.5 | — |
| land_power (power mean in landing space) | 18.8 | 19.0 | p = 1.11 |
| land_power_c | 18.9 | 18.9 | 1.16, 0.02 |
| land_contamination | 19.1 | 19.3 | −0.02 |
| land_mean (share-weighted landing rate) | 19.3 | 19.5 | — |
| land_power_c_own | 22.2 | 22.1 | 1.40, −0.05 |
| land_power_own | 23.3 | 23.2 | 1.59 |
| land_contamination_own | 25.7 | 25.6 | −0.05 |
| land_mean_own | 29.7 | 29.6 | — |
| contamination_own | 30.3 | 30.2 | −0.05 |
| deficit_own | 31.4 | 31.3 | −0.05 |
| dispersion_own | 32.0 | 31.9 | −0.025 |
| linear_own | 33.9 | 33.8 | — |
| land_hazard_a | 41.0 | 41.3 | α = 0.52 |
| land_hazard_a_own | 37.3 | 37.3 | 0.44 |
| land_hazard (geometric mean of landing rates) | 65.2 | 65.5 | — |
| land_hazard_own | 79.4 | 79.5 | — |

Noise floor 10.4. Chosen: **dispersion, λ = 0.065**.

Four things the comparison settles:

* **Mixing under 1-NN is nearly linear.** The best rule beats the
  share-weighted average by 1.8 RMSE points, and the fitted penalty is
  **0.065 against the MLP's 0.32** — five times smaller. A careless
  contributor's recordings only answer queries in their own neighbourhood;
  they do not drag every weight. The platform can dilute bad data with good
  data far more successfully than the MLP calibration implied, and the
  economics of buying cheap recordings change accordingly.
* **The nearest-neighbour hazard story is wrong.** `land_hazard` — each step
  answered by contributor *i* with probability *s_i*, hazards adding, landing
  rates multiplying — is the worst rule tested by a wide margin (65.2). A
  contributor who never lands does not multiply the mixture's landing
  probability down; one bad neighbour costs roughly its share and little more.
* **Landing-rate space is not the right space.** Reward is close to affine in
  landing rate (R² 0.93 over the 468 pure-dataset models), but the map's own
  residual is 33 reward points, and routing a prediction through it injects
  more error than the blend saves.
* **Contributors are scored at the total dataset size, not their own count.**
  Every `_own` variant is roughly twice as bad. A contributor's recordings get
  better as the *pile* grows, not just as its own share of it does.

### Tailoring to a roster

The roster that matters, `worker_t3` / `worker_t4` / `worker_t5` /
`reference`, had 146 of its own compositions measured, and a rule fitted to
only those:

| | held-out RMSE | linear | noise floor |
|---|---|---|---|
| rule fitted to this roster (dispersion, λ = 0.12) | **12.6** | 15.9 | 9.8 |
| global rule (λ = 0.065) transferred onto it | 13.8 | — | — |

Against the noise floor, in excess-variance terms: the global rule removes
**41%** of the explainable error over all six workers; the roster-fitted rule
removes **60%** of it on its own roster, and 32% more than the global rule
transferred. The roster's λ is nearly twice the global one, because its
contributors are all competent and the spread term `g_max − g_min` is small, so
a larger coefficient is needed to produce the same dock.

`CalibratedWorkEnvironment` picks the roster rule automatically whenever the
`workers=` argument names exactly a roster the calibration holds.

### Where it is weakest

Every one of the ten worst residuals is at **n = 25**, the smallest mixture
size measured, and most are negative — the rule is optimistic about small
mixed datasets by up to 50 reward points. That is the same region as the
curve's own large draw-to-draw spread: with 25 recordings split three ways,
*which* recordings arrived matters more than who sent them. The surrogate is
least trustworthy exactly where the game's early turns live.

## Live validation: is the slow start real?

The slow start matters more than anything else here, because n = 5–25 is where
the game spends its early turns — if the surrogate is wrong there, the whole
displacement arc is wrong. So it was checked against the real task through a
path that shares almost nothing with the calibration (`sandbox/validate_small_n.py`):

* the environment is `KNNLunar`, i.e. `LunarWorkEnvironment` — the class the
  game itself drives — with KNN cloning, not a bespoke harness;
* the recordings are made **live**, by workers flying jobs, not read from
  `data/demos_pool`;
* the jobs come from the game's own seed block (`1000000..1015999`), not the
  demonstration block;
* the models are scored on a third, disjoint slice (`50000000..50000119`).

400 live fits: 5 workers x {5, 10, 25, 50, 200} x 16 independent recording
draws, each scored on 120 held-out jobs.

| worker | n | live (real task) | surrogate | diff |
|---|---|---|---|---|
| `worker_t2` | 5 | −84.3 ±11.3 | −110.8 | +26.5 |
| `worker_t2` | 10 | −71.5 ±11.2 | −46.9 | −24.6 |
| `worker_t2` | 25 | −28.8 ±4.5 | −32.9 | +4.1 |
| `worker_t2` | 50 | −5.5 ±4.1 | −8.8 | +3.2 |
| `worker_t2` | 200 | 4.8 ±1.3 | 7.8 | −2.9 |
| `worker_t3` | 5 | −105.5 ±19.2 | −102.7 | −2.9 |
| `worker_t3` | 10 | −60.7 ±15.5 | −60.4 | −0.4 |
| `worker_t3` | 25 | 9.7 ±8.4 | 15.3 | −5.6 |
| `worker_t3` | 50 | 38.8 ±5.0 | 45.4 | −6.6 |
| `worker_t3` | 200 | 91.3 ±3.6 | 81.8 | +9.5 |
| `worker_t4` | 5 | −27.0 ±16.5 | −58.8 | +31.8 |
| `worker_t4` | 10 | 46.8 ±11.3 | 44.5 | +2.4 |
| `worker_t4` | 25 | 115.3 ±6.6 | 125.9 | −10.6 |
| `worker_t4` | 50 | 158.1 ±4.3 | 151.8 | +6.3 |
| `worker_t4` | 200 | 192.7 ±3.6 | 188.7 | +4.0 |
| `worker_t5` | 5 | 95.3 ±24.7 | 106.6 | −11.3 |
| `worker_t5` | 10 | 184.0 ±16.3 | 177.5 | +6.5 |
| `worker_t5` | 25 | 244.0 ±3.6 | 247.2 | −3.2 |
| `worker_t5` | 50 | 260.9 ±1.0 | 258.5 | +2.4 |
| `worker_t5` | 200 | 269.7 ±0.6 | 270.3 | −0.6 |
| `reference` | 5 | 58.2 ±12.7 | 48.2 | +10.0 |
| `reference` | 10 | 150.2 ±7.5 | 126.1 | +24.2 |
| `reference` | 25 | 199.2 ±4.6 | 188.5 | +10.8 |
| `reference` | 50 | 223.5 ±3.0 | 218.8 | +4.6 |
| `reference` | 200 | 235.8 ±2.3 | 232.8 | +3.0 |

**The surrogate matches the real task.** Mean signed difference +3.2 reward
points over 25 cells; rms difference 12.2. Counting the error bars on both
sides — the live SEM over 16 draws and the curve's own SEM over 12 — the rms
z-score is **1.09**, and one cell of 25 exceeds 2σ, which is what chance
alone predicts. At n ≥ 50 the rms difference is 5.0 points. The small +3 bias
is consistent with the two measurements using different job sets.

**The slow start is real, not an artifact of a sparse tree being measured
oddly.** The decisive cell is `worker_t5` at n = 10: the live task gives
**184.0 ± 16.3**, the surrogate 177.5, and the MLP curve 266.9. The live
measurement is five standard errors below the MLP number, and it was taken on
jobs the calibration never touched, with recordings the calibration never
saw. 1-NN really is much worse than a network on ten demonstrations, and the
reason is mechanical: ten recordings leave the tree sparse, a query far from
any stored state is answered by whatever happens to be nearest, and a lookup
table cannot interpolate between demonstrations the way a fitted function
does.

The consequence for the game is concrete: under the MLP calibration the AI
reached a worker's level after about 10 recordings, so displacement began
almost immediately. Under KNN it needs roughly 25–50, and on a middling worker
like `worker_t3` it never gets there at all. The early turns of a run will
look materially different, and that difference is measured, not assumed.

### The same check in valuation, the unit the game prices off

Mean reward is not what the game sees. It prices every job through
`RewardValuation`, so the economically relevant quantity is the **mean
valuation over jobs**, which the surrogate produces by sampling the AI's
measured reward *distribution* — the `ai_ladder` in `surrogate_knn.json`.
A surrogate can have the mean right and the valuation wrong if that ladder is
wrong, and this is the only thing that tests it
(`sandbox/validate_valuation.py`: 96 live fits, 150 held-out jobs each,
recorded on jobs `2000000…`, scored on `60000000…`).

| worker | n | live reward | surrogate | live valuation | surrogate | error |
|---|---|---|---|---|---|---|
| `worker_t5` | 5 | 120.7 ±13.8 | 106.6 | 0.478 ±0.021 | 0.396 | −0.082 |
| `worker_t5` | 10 | 186.5 ±6.7 | 177.5 | 0.613 ±0.015 | 0.596 | −0.017 |
| `worker_t5` | 25 | 238.2 ±2.9 | 247.2 | 0.750 ±0.006 | 0.772 | +0.022 |
| `reference` | 5 | 57.5 ±16.7 | 48.2 | 0.324 ±0.027 | 0.239 | −0.085 |
| `reference` | 10 | 130.1 ±5.8 | 126.1 | 0.469 ±0.012 | 0.456 | −0.013 |
| `reference` | 25 | 179.7 ±4.0 | 188.5 | 0.597 ±0.009 | 0.621 | +0.024 |

Mean signed error −0.025 valuation points, rms 0.051. At n = 10 and n = 25 the
surrogate is within 0.025 of the live task. At **n = 5 it is pessimistic by
0.08** — it undervalues a five-recording dataset — and splitting the residual
shows the two halves contribute about equally: roughly −0.04 from the curve
value itself and −0.04 from the quantile ladder. At n ≥ 10 the ladder
contributes essentially nothing (±0.004), so the ladder is sound wherever the
reward is.

**A caution about reading the curve.** `valuation(mean reward)` is *not* mean
valuation, and the gap between them is large at mid-skill because the reward
distribution is bimodal. For `worker_t5` at n = 10 the KNN curve's mean reward
is 177.5, whose valuation is 0.387 — but the mean valuation the game actually
produces is **0.596**, and the live task gives 0.613. The honest MLP-to-KNN
comparison at that cell is 0.836 → 0.596, not 0.835 → 0.387. Anything tuned
against the 0.387 number is tuned against a quantity the game never computes.

| worker | n | KNN mean val | MLP mean val |
|---|---|---|---|
| `worker_t5` | 5 | 0.396 | 0.617 |
| `worker_t5` | 10 | 0.596 | 0.836 |
| `worker_t5` | 25 | 0.772 | 0.860 |
| `worker_t5` | 200 | 0.849 | 0.864 |
| `reference` | 10 | 0.456 | 0.691 |
| `reference` | 200 | 0.736 | 0.759 |
| `worker_t4` | 10 | 0.229 | 0.507 |
| `worker_t4` | 200 | 0.622 | 0.759 |

## Files

| file | written by |
|---|---|
| `data/demos_pool/*.npz` | `scripts/collect_demos.py --n 1000 --out-dir data/demos_pool` |
| `reports/knn_measurements.json` | `scripts/calibrate_knn.py` (all 1316 raw cells) |
| `reports/curve_knn.csv` | `scripts/calibrate_knn.py` |
| `reports/surrogate_knn.json` | `scripts/fit_mixing_knn.py` |
| `sandbox/validate_small_n.json` | `sandbox/validate_small_n.py` (live reward check) |
| `sandbox/validate_valuation.json` | `sandbox/validate_valuation.py` (live valuation check) |
| `src/labor/envs/mixing.py` | the candidate rules, shared by the fitter and the surrogate |

```
.venv/bin/python scripts/collect_demos.py --n 1000 --out-dir data/demos_pool
.venv/bin/python scripts/calibrate_knn.py --n-eval 200 --n-jobs 20
.venv/bin/python scripts/fit_mixing_knn.py
.venv/bin/python sandbox/validate_small_n.py
.venv/bin/python sandbox/validate_valuation.py
```

To calibrate for a different roster, pass it to both scripts:

```
.venv/bin/python scripts/calibrate_knn.py --roster worker_t2 worker_t4 reference
.venv/bin/python scripts/fit_mixing_knn.py --rosters worker_t2,worker_t4,reference
```

and the environment will pick the tailored rule up on its own:

```python
CalibratedWorkEnvironment(workers=["worker_t2", "worker_t4", "reference"])
```
