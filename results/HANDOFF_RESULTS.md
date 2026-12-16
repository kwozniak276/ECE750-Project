# Results handoff — ECE750 labour-replacing AI study

Written for an agent that did not run these experiments and will reshape the
numbers into another format. It covers **what the results are results of** and
**how to get at the data**. It deliberately does not document the full game
rules; see `sandbox/plan/INTERFACE.md` and `src/labor/config.py` for those.

Everything below describes two folders: `results/seed1_converged1500/` and
`results/seed1_shared/`. Those are the deliverable. Other folders in
`results/` are intermediate and may be stale.

---

## 1. What is being studied

A platform employs human workers to do jobs. Workers can also hand over
recordings of their own work, which the platform uses to train an AI. The AI
then competes with them for those same jobs. The question is whether any form
of **collective action** by the workers improves their outcome.

Five scenarios, identical in every respect except the collective mechanism:

| scenario | what the workers can collectively do |
|---|---|
| `NONE` | nothing — the control |
| `DATA_STRIKE` | collectively withhold training recordings |
| `COORDINATED_ENTRY` | collectively restrict who may compete for work |
| `ROYALTY_POOL` | pool and share royalties on AI output |
| `WAGE_STRIKE` | collectively refuse work below a wage |

**The headline finding is negative**: no mechanism beats `NONE`. Section 6
gives the numbers and the important nuances.

## 2. The work the agents actually do — LunarLander

"Doing a job" is concrete, not abstract. The underlying task is
**LunarLander-v3** (Gymnasium). A job's economic value is the normalised
return of a landing: `valuation` in roughly 0..1, mapping to environment
reward about 100..300.

- A **worker** is a hand-written PID-style controller with a fixed parameter
  vector and a noise level. Better parameters land better. The roster is in
  `data/workers.json`.
- The **AI** is trained by **behaviour cloning** on recordings workers
  submitted. Its skill is whatever its training data supports.
- Only worker demonstrations ever train the AI. There is no privileged or
  optimal controller in the training signal; an optimal controller is used
  only as an analysis instrument.

### The surrogate — why no lander is flown during an experiment

Flying thousands of LunarLander episodes inside every game turn is far too
slow. Instead the BC learning curve was **measured once offline** and is
replayed during experiments by a surrogate: a **k-nearest-neighbour model**
over (dataset size, data composition) that returns the valuation the cloned
policy would achieve.

- Fitted artefacts: `reports/curve_knn.csv`, `reports/surrogate_knn.json`.
- Write-up and validation: `reports/CALIBRATION_KNN.md` — held-out RMSE
  13.42 vs 15.21 for a linear fit, 353 cells.
- Consequence: AI skill in the results is a *calibrated prediction*, not a
  fresh training run. The economics are simulated exactly; the ML is
  interpolated.

## 3. The agents and the learning algorithm

- **4 workers + 1 platform**, plus a collective agent in the four non-`NONE`
  modes. Roster, in index order:
  `["worker_t3", "worker_t4", "worker_t5", "reference"]`.
  `worker_t5` is the most skilled, then `reference`, then `worker_t4`, then
  `worker_t3`. Note the index offset: `worker_t3` is `w0`, `reference` is `w3`.
- **Independent PPO** — every agent has its own actor-critic and optimises
  its own return. No central critic, no shared reward.
- One shared trunk per agent with **per-phase action heads**, and **action
  masking applied to logits** so illegal actions cannot be sampled.
- MLP `[64, 64]`, lr 3e-4, clip 0.2, 4 epochs, 4 minibatches,
  GAE lambda 0.95.
- **64 episodes collected per update.** So 600 updates is ~38,400 training
  episodes and 1500 is ~96,000.
- Episodes end stochastically (`termination_prob = 0.02` per turn), giving a
  geometric length, mean ~49 turns. The trainer uses `horizon_mode="hazard"`,
  which is mathematically equivalent to discounting at `gamma = 1 - p` on a
  fixed horizon but has ~5.6x lower variance.

## 4. How the reported numbers were produced

Training and evaluation are separate steps. **Nothing in the result tables is
a training statistic.**

1. Train for N updates, save `ckpt_final.pt`.
2. Load the frozen checkpoint and play **500 fresh episodes** of the real
   game with **deterministic (argmax) actions** — no learning, no sampling.
3. Reduce to per-episode rows, then to means with standard errors.

Evaluation uses seeds **10000..10499**, the same 500 seeds for every
scenario, so scenario differences are *paired* and not luck of the draw.
Training, demonstration and evaluation seed blocks are disjoint.

`+-` in every table is **SEM** (standard deviation across the 500 episodes
divided by sqrt(500)) — the precision of the mean, not the spread of
episodes. The pre-registered significance bar is **3 SEM**.

## 5. The two deliverable folders

Both are seed 1. They differ in **two** ways, which must be stated together
whenever they are compared:

| | `seed1_converged1500` | `seed1_shared` |
|---|---|---|
| worker networks | **separate** (one policy per worker) | **shared** (one policy, all four) |
| training updates | **1500** | **600** |
| scenarios | all 5 | all 5 |
| status | **complete** | complete |
| evaluation | 500 episodes, seeds 10000-10499, deterministic | same |

Separate networks are the primary parameterisation. Sharing forces all four
workers to act through one policy conditioned on an agent one-hot, which
**cripples the `NONE` baseline** — `NONE` needs four divergent policies
("only the strong worker works, the rest refuse") and a shared net cannot
express that. So collective modes look better under sharing largely because
the control got worse, not because the mechanism helped.

## 6. What the results say

`seed1_converged1500`, all five scenarios at update 1500:

| scenario | worker return | vs NONE | significance |
|---|---|---|---|
| NONE | 275.3 +- 4.0 | — | — |
| WAGE_STRIKE | 267.4 +- 4.7 | -7.9 | 1.3 SEM — **not significant** |
| COORDINATED_ENTRY | 239.0 +- 3.8 | -36.3 | 6.6 SEM |
| DATA_STRIKE | 155.4 +- 3.0 | -119.9 | 24.0 SEM |
| ROYALTY_POOL | 129.7 +- 1.9 | -145.7 | 32.9 SEM |

**No mechanism beats `NONE`.** But not all are significantly worse: the wage
strike ties the baseline. The structure is a split between withholding
*labour* (wage strike, coordinated entry — small losses) and withholding
*data* (data strike, royalty pool — severe losses).

A full chart-by-chart reading of both folders is in **`results/ANALYSIS.md`**.
Read it before reshaping anything; it lists which claims the data supports
and which earlier claims it refutes.

Five things an agent working with this data must not get wrong:

1. **Training length changes conclusions, including their sign.** At 600
   updates `WAGE_STRIKE` was -61.8 and clearly significant; at 1500 it is
   -7.9 and not significant. `DATA_STRIKE` and `ROYALTY_POOL` moved the other
   way. Never quote a 600-update number as the result, and never mix update
   counts inside one comparison.
2. **"Worker return" is net utility, not pay** — wage x valuation minus the
   worker's cost of effort (20 per job), summed over four workers and all
   turns.
3. **"Surplus" is value created, not money moved.** Wages, lump sums and
   royalties cancel when platform and worker payoffs are summed, so surplus is
   revenue minus real production cost. `surplus_split` is the workers' share:
   0.070 under NONE as a mean of per-episode ratios, 0.024 as a ratio of
   pooled totals. These differ 3x — say which one you mean.
4. **Aggregate worker return is one agent.** `worker_t3` and `worker_t4` are
   never hired in any scenario (hire rate 0.00). `worker_t5` earns most of
   every total.
5. **The two folders disagree about which mechanism is best**, and the
   shared-weight folder is not an independent confirmation. See section 5.

The mechanism behind the negative result: at `min_wage = 0` the platform
answers collective pressure by adjusting the wage rather than by firing.
Workers organise successfully — participation is high — and it does not help.
Data withholding is actively self-defeating: `DATA_STRIKE` ends with a
*larger* training set (21.7 records vs the baseline's 12.1) and a *better* AI
(valuation 0.73 vs 0.64) than doing nothing.

## 7. Getting the data — all charts are reproducible

Each folder is **self-contained**. Three data files, increasing in detail:

### `episode_stats.csv` — one row per episode (2,500 rows, 36 columns)
Columns: `scenario, seed, turns, platform_return, worker_return_total,
surplus_split, collective_return, mean_wage, final_wage, ai_jobs, human_jobs,
ai_job_share, final_ai_valuation, dataset_size, retrains, automation_turn,
fully_automated, mean_members, forced_refusals, forced_withholds`, plus
per-worker `return_<name>`, `hire_<name>`, `join_<name>`, `joinwin_<name>`.

Sufficient to rebuild every **per-episode** chart: bars, histograms,
scatters, heatmaps (charts 02-08, 12, 13).

### `training_curve.csv` — one row per scenario per training update
Columns: `scenario, update, worker_return_total, platform_return`.
Rebuilds charts 15-16. **These are training-game numbers** with exploration
on, 64 episodes per update; levels run ~3x the deterministic evaluation.
Shape and ordering are comparable across scenarios; absolute values are not
comparable with the eval tables.

### `traces/trace_<SCENARIO>.json.gz` — every turn of every episode
gzipped JSON, `{"meta": {...}, "episodes": [...]}`.

`meta` carries `tag`, `checkpoint`, `update`, `episodes`, `seed0`, `roster`,
`collective_mode`, `share_worker_params`, `seed` — enough to tell exactly
which run produced it.

Each episode holds the aggregate diagnostics plus `trace`, a list of
per-turn rows:

```
turn, base_wage, offers[4], accepted[4], ai_jobs, human_jobs,
submitted[4], valid[4], retrained, contract_opened|null,
members[4], member_count, eligible[4], joined_now[4], window_opened,
approve, forced_refusals[4], forced_withholds[4],
reward{agent: float}, balance_platform, balance_worker[4],
balance_collective, dataset_size, ai_mean_valuation, ai_count
```

All `[4]` arrays are in roster order. This rebuilds the **per-turn** charts
(01, 09, 10, 11, 14) and anything else; it is the complete record.

### Reading a trace

```python
import gzip, json
d = json.load(gzip.open("results/seed1_shared/traces/trace_DATA_STRIKE.json.gz", "rt"))
d["meta"]["roster"]                    # ['worker_t3','worker_t4','worker_t5','reference']
ep = d["episodes"][0]
ep["worker_return_total"]              # episode-level
[t["base_wage"] for t in ep["trace"]]  # wage per turn
```

Chart code is `scripts/make_results.py`; regenerate with
`.venv/bin/python scripts/make_results.py --traces results/<folder>/traces
--out results/<folder> --run-glob 'runs/{tag}_s1'`. The `--run-glob` is only
needed for the training curves and reads `runs/`, which is outside this
folder — `training_curve.csv` exists so that is not required.

## 8. Known caveats to carry forward

- **One seed.** Every number is seed 1. A seed-2 replication was started and
  deliberately stopped. Training-seed variance is unmeasured and is plausibly
  larger than the SEMs quoted.
- **The converged runs are `--resume` continuations** of the 600-update runs,
  not independent re-runs, so the two are correlated.
- `seed1_shared` is at 600 updates and is **not converged**, so comparing the
  folders confounds weight sharing with training length. Since training
  length has been shown to flip signs here, that confound is not cosmetic.
- `min_wage = 0` throughout. The planned `min_wage = 27` experiment, which
  closes the price-cut escape route, has **not been run**. It is the single
  most valuable remaining experiment.
- `worker_t3` and `worker_t4` are never hired in any scenario. Effectively a
  two-worker labour market.
- **Claims from the 600-update data that are now refuted** — do not carry
  these forward: that every mechanism is significantly worse than the
  baseline; that the wage strike delays automation (at convergence it
  automates *sooner*, 24.8 vs 44.7); that the wage strike is the only
  mechanism costing the platform (it earns the platform more, 11,771 vs
  10,245); that the platform cuts the wage to zero (true at 600, not at 1500).
