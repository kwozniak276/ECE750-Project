# Analysis — what each chart shows

Covers `seed1_converged1500/` (separate worker networks, update 1500) and
`seed1_shared/` (shared worker network, update 600). Chart numbers match the
filenames in each folder's `charts/`.

All figures: 500 deterministic episodes per scenario, seeds 10000-10499,
paired across scenarios. `+-` is one SEM; the pre-registered bar is 3 SEM.

---

## The one-paragraph version

In the converged run, **no mechanism beats doing nothing**, but only three of
the four are significantly worse — the wage strike lands within noise of the
baseline. The mechanisms that withhold *labour* (wage strike, coordinated
entry) do far better than those that withhold *data* (data strike, royalty
pool), which actively harm workers. The shared-weight run **reverses this
ordering entirely**, and the reason is that weight sharing cripples the
baseline rather than that the mechanisms work. Read the two folders as a
robustness check that failed, not as two independent confirmations.

---

# Part 1 — `seed1_converged1500` (the primary result)

### Chart 02 — Worker return by scenario

| scenario | worker return | vs NONE | significance |
|---|---|---|---|
| NONE | 275.3 +- 4.0 | — | — |
| WAGE_STRIKE | 267.4 +- 4.7 | -7.9 | 1.3 SEM — **not significant** |
| COORDINATED_ENTRY | 239.0 +- 3.8 | -36.3 | 6.6 SEM |
| DATA_STRIKE | 155.4 +- 3.0 | -119.9 | 24.0 SEM |
| ROYALTY_POOL | 129.7 +- 1.9 | -145.7 | 32.9 SEM |

The headline chart. Nothing beats NONE, but the claim "every mechanism is
significantly worse" is false at convergence — the wage strike ties.

The **labour/data split** is the structure worth reporting: withholding
labour costs workers little (-7.9, -36.3); withholding data costs them
enormously (-119.9, -145.7). This is the mechanism from Chart 01: a platform
can always answer a data strike with a price cut, so the strikers forgo
income and change nothing.

### Chart 01 — The price-cut escape route (3 panels: wage, AI skill, human job share)

Measured at turns 0 / 20 / 60:

| scenario | wage | AI valuation | human share of jobs |
|---|---|---|---|
| NONE | 36.0 -> 16.0 -> 25.5 | 0.00 -> 0.65 -> 0.64 | 0.50 -> 0.08 -> 0.04 |
| DATA_STRIKE | 27.0 -> 26.7 -> 29.1 | 0.00 -> 0.73 -> 0.73 | 0.50 -> 0.11 -> 0.00 |
| COORDINATED_ENTRY | 30.0 -> 30.0 -> 26.0 | 0.00 -> 0.67 -> 0.68 | 0.50 -> 0.08 -> 0.00 |
| ROYALTY_POOL | 30.0 -> 29.1 -> 29.1 | 0.00 -> 0.62 -> 0.64 | 0.50 -> 0.00 -> 0.04 |
| WAGE_STRIKE | 25.0 -> 22.4 -> 28.6 | 0.00 -> 0.69 -> 0.72 | 0.50 -> 0.03 -> 0.00 |

Three things to read off it:

1. **The AI saturates fast.** Valuation goes 0 -> ~0.65 within 20 turns and
   then flattens for the remaining ~30. Nothing after turn 20 is about the AI
   getting better; it is about how the surplus is divided.
2. **Humans are displaced early and almost completely.** Human share falls
   from 0.50 to under 0.11 by turn 20 in every scenario.
3. **The wage does not collapse at convergence.** This is a change from the
   600-update run, where the baseline wage fell to ~0. Here NONE dips to 16
   around turn 20 and *recovers* to ~25. A converged platform has learned to
   keep paying enough to retain its best worker rather than bid the wage to
   the floor.

### Chart 03 — Workers' share of surplus

NONE 0.070, WAGE_STRIKE 0.043, COORDINATED_ENTRY 0.044, ROYALTY_POOL 0.029,
DATA_STRIKE 0.024.

Surplus is value created, not money moved: wages, lump sums and royalties
cancel when the two sides' payoffs are summed, leaving revenue minus real
production cost. So this is the workers' slice of what their labour and data
produced — **7% at best, and every mechanism cuts it, roughly in half for the
data-withholding modes.**

Quote with care: this chart plots the mean of per-episode ratios. Pooling
totals instead gives ~0.024 for NONE. The two differ ~3x because short
episodes have a higher worker share and the mean-of-ratios weights them
equally. State which you are using.

### Chart 04 — Distribution of worker return per episode

| scenario | p10 | median | mean | p90 |
|---|---|---|---|---|
| NONE | 147.7 | 300.2 | 275.3 | 357.0 |
| WAGE_STRIKE | 99.2 | 314.3 | 267.4 | 347.1 |
| COORDINATED_ENTRY | 103.2 | 276.3 | 239.0 | 303.3 |
| DATA_STRIKE | 44.8 | 176.1 | 155.4 | 224.8 |
| ROYALTY_POOL | 73.8 | 139.7 | 129.7 | 173.0 |

**Every median exceeds its mean** — the distributions are left-skewed, so a
minority of bad episodes drags the average down. The typical episode is
better for workers than the headline number suggests.

Most striking: **the wage strike has the best median of any scenario
(314.3 vs the baseline's 300.2)** while having a worse mean. It wins the
typical game and loses the tail. If the writeup wants a defensible positive
claim about the wage strike, the median is it — but say plainly that the mean
does not support it.

### Chart 05 — Episode length

Mean 48.5-50.2 turns across scenarios, geometric by construction
(`termination_prob = 0.02`). Nothing differs meaningfully. This chart exists
to justify the per-turn charts' cutoff, not to make a claim.

### Chart 06 — When the last human stops working

NONE **44.7**, ROYALTY_POOL 32.5, WAGE_STRIKE 24.8, COORDINATED_ENTRY 23.2,
DATA_STRIKE **16.7**. Fully automated in 64-80% of episodes.

**This reverses the 600-update finding and the reversal matters.** At 600
updates the baseline automated earliest (14.9) and the wage strike latest
(39.6), which supported "the strike delays displacement." At convergence the
baseline is *latest* and every mechanism automates *sooner*. The honest
statement is now: **collective action accelerates automation rather than
delaying it.** Any claim that a mechanism protects jobs must not be carried
over from the 600-update numbers.

### Chart 07 — Per-worker return, and Chart 08 — Hire rate

`worker_t3` and `worker_t4` earn **0.0 and are hired 0.00 of the time in all
five scenarios**. The labour market is effectively two workers: `worker_t5`
(the most skilled, hired 0.43-0.61) and `reference` (hired 0.26-0.41).

`worker_t5` takes 93.8-248.2 of the total; `reference` takes 10.1-35.9. Every
aggregate "worker return" is dominated by one agent, so "workers did better"
almost always means "`worker_t5` did better". Royalty Pool is the exception
worth noting: it is the only mode that substantially cuts `worker_t5` (243.0
-> 93.8), which is most of why it is the worst scenario.

### Charts 09, 13 — Collective membership and participation

Mean standing membership (of 4): ROYALTY_POOL 2.72, DATA_STRIKE 1.95,
WAGE_STRIKE 1.87, COORDINATED_ENTRY 1.09.

**Workers do organise.** `worker_t3` is in the data-strike collective 100% of
the time; `reference` is in the royalty pool 97% of the time. Participation
is not the bottleneck, which forecloses the obvious objection that the
mechanisms failed because nobody joined.

Two measures are reported and they answer different questions:
*member-turns* (share of the episode spent inside the collective) and
*joined-when-asked* (share of open windows joined). They differ because
contract-window modes only ask when a contract opens. Chart 09 plots standing
membership per turn; Chart 13 is the per-worker heatmap.

Note the free-riding signature: in ROYALTY_POOL the weak workers (t3 0.49,
t4 0.50) and `reference` (0.97) join readily, while the strong `worker_t5`
joins less (0.76) — the agent with the most to lose participates least.

### Chart 11 — Dataset size, and the data-strike paradox

Final dataset size: NONE **12.1**, COORDINATED_ENTRY 18.2, ROYALTY_POOL 17.4,
DATA_STRIKE **21.7**, WAGE_STRIKE 22.4.

**The data strike ends with the largest training set of any scenario except
the wage strike, and nearly double the baseline's.** The mechanism intended
to starve the AI feeds it. The reason is that withholding suppresses the
wage, which makes workers compete harder for the recordings contract, so more
data is sold in the end. Correspondingly the data strike produces the *most
capable* AI (valuation 0.73 vs the baseline's 0.64).

This is the single most counter-intuitive result in the study and deserves
its own paragraph in the writeup.

### Chart 10 — Balances, Chart 14 — Jobs composition, Chart 12 — Wage vs return

- **10**: the platform's cumulative balance grows roughly linearly and ends
  ~10,245-12,062; the four workers' combined balance ends 129.7-275.3. Two
  orders of magnitude apart, on one chart, with no shared axis asserted.
- **14**: the human/AI split per turn, faceted. Human work is *displaced*,
  not shared — it goes to zero rather than settling at a mixed equilibrium.
- **12**: per-episode mean wage against worker return. Useful mainly to show
  the relationship is weak within a scenario; the wage level is not what
  determines a worker's episode.

### Charts 15, 16 — Training curves

Worker and platform return per *training* episode against update, 15-update
moving average, update 600 marked. **These are the training game with
exploration on, so levels run ~3x the deterministic evaluation** — compare
shape and ordering, never absolute values, with the eval tables.

Chart 16 carries the clearest methodological warning in the set: WAGE_STRIKE
sits below every other scenario on platform return until ~update 930, then
jumps twice and finishes highest. **A platform can appear to be losing to a
mechanism for 900 updates and then solve it.** Anything read off these curves
before convergence can have the wrong sign.

---

# Part 2 — `seed1_shared` (the robustness check that failed)

Identical except: one worker network shared by all four agents (conditioned
on an agent one-hot), and 600 updates rather than 1500.

| scenario | worker return | vs NONE | converged-run rank |
|---|---|---|---|
| ROYALTY_POOL | 219.3 +- 3.6 | **+46.4** | worst (129.7) |
| COORDINATED_ENTRY | 215.1 +- 4.0 | **+42.2** | 2nd (239.0) |
| DATA_STRIKE | 182.2 +- 3.0 | +9.4 | 3rd (155.4) |
| NONE | 172.9 +- 3.0 | — | best (275.3) |
| WAGE_STRIKE | 162.6 +- 2.3 | -10.2 | best mechanism (267.4) |

**The ordering is almost exactly inverted.** The scenario that is worst under
separate weights (royalty pool) is best under shared weights; the one that
ties the baseline under separate weights is worst under shared.

The explanation is the baseline, not the mechanisms. **NONE collapses from
275.3 to 172.9 under sharing** because the no-collective equilibrium requires
four *divergent* policies — "only `worker_t5` works, the rest refuse" — and a
single shared policy cannot express that. Confirmation is in the per-worker
table: under shared NONE, `reference` earns 0.0 and is hired 0.00, whereas
under separate NONE it earns 32.4 at a 0.26 hire rate.

So the three "wins" are measured against a handicapped control. **Every
shared-weight number remains below the 275.3 separate-net baseline**, which
is the correct comparison and leaves the headline intact.

Other differences worth noting:
- AI job share is higher under sharing (81.6-85.6% vs 75.8-79.0%).
- Membership runs higher (COORDINATED_ENTRY 3.71 of 4 vs 1.09).
- The data-strike paradox is weaker: dataset 18.2 vs the baseline's 12.5.

### A confound that cannot be removed

`seed1_shared` is at **600 updates** and `seed1_converged1500` at **1500**.
Any comparison between the folders confounds weight sharing with training
length — and training length has been shown to change signs here. Treat the
shared folder as *a demonstration that the result is parameterisation-
sensitive*, not as a measurement of what sharing does.

---

# What to claim, and what not to

**Supported:**
- No collective mechanism beats the no-collective baseline (275.3) anywhere
  in the study.
- Labour-withholding mechanisms cost workers far less than data-withholding
  ones; the wage strike is statistically indistinguishable from the baseline.
- Workers participate readily; failure is not a coordination failure.
- Data withholding is self-defeating — it ends with a *larger* dataset and a
  *better* AI than the baseline.
- Results are highly sensitive to training length and to weight sharing.
- Two of four workers are never employed in any condition.

**Not supported (and previously claimed on 600-update data):**
- "Every mechanism is significantly worse than the baseline" — the wage
  strike is not.
- "The wage strike delays automation" — at convergence it automates *sooner*
  than the baseline (24.8 vs 44.7).
- "The wage strike is the only mechanism that costs the platform" — at
  convergence it *earns* the platform more (11,771 vs 10,245).
- "The platform answers a strike by cutting the wage to zero" — true at 600
  updates, not at 1500, where the baseline wage recovers to ~25.

**Unmeasured:** everything rests on **one training seed**. Seed variance is
unknown and is plausibly larger than the SEMs quoted. The `min_wage = 27`
experiment, which would close the price-cut escape route, has not been run.
