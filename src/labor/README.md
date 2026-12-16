# The labor-replacing AI game

One platform, N workers, and a task in between. Workers earn wages doing jobs.
The platform pays them, and may also buy the *recording* of how a job was done
in order to train an AI that does the job instead. Whether a worker hands that
recording over, what the platform has to promise to get it, and who ends up
with the surplus is the whole question.

This is the machinery only. No policy here is meant to be good: the heuristics
in `policies.py` exist so the game can be run end to end and so a learned
policy has a baseline to beat.

    from labor import GameConfig, LaborGame
    from labor.envs import SyntheticWorkEnvironment
    from labor.policies import default_policies
    from labor.driver import play_episode

    cfg  = GameConfig(n_workers=4, jobs_per_turn=4)
    game = LaborGame(SyntheticWorkEnvironment(n_workers=4), cfg)
    log  = play_episode(game, default_policies(cfg), seed=0)

    .venv/bin/python scripts/play_game.py --episodes 20
    .venv/bin/python scripts/play_game.py --trace --termination 0.001
    .venv/bin/python scripts/play_game.py --task lunar --trace --max-turns 20

## The loop

Gym-style, but multi-agent and phase-structured. `obs` names exactly the agents
that must act now and nobody else, so a policy is never asked for an action it
is not entitled to take.

    obs, info = game.reset(seed=0)
    while not game.done:
        actions = {name: policies[name](o) for name, o in obs.items()}
        obs, rewards, terminated, truncated, info = game.step(actions)

A turn is eight phases. Only the first six ever reach a policy, and a phase with
nobody to ask — a submission phase with no open contract, an acceptance phase
with no offers, either collective phase in a run without a collective — is
resolved by the simulator and never surfaces. So one `step` may cover several
phases, and `rewards` is zero except on the step that settles a turn.

| phase | who acts | what happens |
|---|---|---|
| 1 Prepare | platform | retrain on everything bought; run test jobs |
| 2 Market | platform | set the base wage, maybe open a competition, offer jobs |
| 3 Membership | every worker | join the collective for this window, or do not |
| 4 Collective | the collective | the one decision its mode gives it |
| 5 Accept | offered workers | accept or refuse, then every customer job is performed |
| 6 Submit | workers who worked | hand over the recording, or keep it |
| 7 Settle | — | resolve the competition, pay everyone, move balances |
| 8 Terminate | — | end the episode with probability `p` |

Under the default `collective_mode="NONE"` phases 3 and 4 have nobody to ask,
there is no collective agent, and the game is exactly the six-phase game it was
before collective action existed. See [Collective action](#collective-action).

## Writing a policy

A policy is any callable from an observation to an action. Actions are small
dataclasses, and each has `from_array`/`to_array` matching the gymnasium spaces
in `spaces.py`, so a learned policy can emit vectors instead:

    game.action_space(agent)        # per (agent, current phase)
    game.observation_space(agent)   # a flat Box; labels in spaces.py
    game.action_mask(agent)         # per action component

`step` accepts either form. Observations carry `.phase`, so one callable can
serve a platform in both of its phases.

**Masking.** The one constraint a per-component mask cannot express is "at most
K offers". With `n_workers <= jobs_per_turn` it cannot bind. Otherwise
`on_invalid_action` decides: `"clip"` (default) repairs the action, keeps the
first K offers and counts the repair in `info["invalid_actions"]`; `"raise"`
refuses it. Train on `"clip"`, debug on `"raise"`.

## What each side can see

The platform sees running mean valuations, the dataset's size, the contract in
full including every worker's progress, and nothing about how any valuation was
produced. A worker sees the public terms and its own history, and never a
competitor's progress, another worker's royalty, the AI's statistics, the model
or the dataset. Both see the previous turn's AI operating profit, because
royalties are owed out of it.

Neither is given an oracle for what training data is worth or for how good the
AI will become. Balances are bookkeeping and are in neither observation.

In the submission phase, and only there, a worker already knows its own
valuation and whether the filter accepts its recording (`outcome_known`). That
is deliberate: deciding whether to sell is a decision made with the work in
hand.

## The production task is interchangeable

The game never looks inside a job, an output, a trace or a model. It calls six
methods (`labor/environment.py`), so the same rules run over either backend:

| | `SyntheticWorkEnvironment` | `LunarWorkEnvironment` |
|---|---|---|
| a job | a difficulty in [0,1] | a task seed |
| an output | a quality in [0,1] | the finished flight |
| a recording | the moments of the work | the full (state, action) trace |
| the AI | one competence number | the 8-64-64-4 MLP, behaviour-cloned |
| a turn | microseconds | ~0.3 s, dominated by retraining |

`check_environment(env, cfg)` smoke-tests a new backend against the contract.

**The synthetic task is a caricature, not a simulation.** Its job is to be fast
enough to train an economic policy against the full game. It is shaped to
reproduce the three features of the measured LunarLander result that the
economics turn on — the learning curve is steep and short (`learning_tau`),
whose recordings they are matters more than how many (`quality_weighting`), and
the AI inherits competence but not carelessness (the per-recording median in
`train`). Each is a knob, and each default is a guess at the right shape rather
than a measurement. Use the Lunar backend for any number that gets reported.

**The Lunar backend re-derives nothing.** It is a thin adapter onto the existing
experiment: the calibrated ladder from `data/workers.json`, the same network,
the same behaviour cloning. Only the worker's own action is ever a label.

## Accounting

Per attempted customer job, with `v` the realized valuation:

    payment w     = b_w              (FIXED)
                  = b_w * v          (COMMISSION)
    ai_profit     = sum over AI jobs of  b_g * v - c_AI
    royalty[i]    = rate vested at turn start [i] * max(0, ai_profit)
    worker[i]     = (w[i] - c_w if it worked else 0) + lump[i] + royalty[i]
    platform      = sum over human jobs of (b_g * v - w)
                    + ai_profit - sum(royalty) - sum(lump)
                    - tests * c_AI - retrained * c_train * |dataset at prepare|

The minimum wage binds the *base* wage, not the commission payment. Royalties
are paid out of AI deployment profit only — test and training costs are
excluded, and no worker shares an AI loss. A newly won royalty begins the
following turn. Balances may go negative; there is no budget constraint.

Wages, lump sums and royalties are transfers, so total surplus is
`b_g * (every valuation) - c_w * human jobs - c_AI * AI jobs - tests - training`.
`test_the_surplus_identity_holds_every_turn` asserts it each turn, which is the
strongest single check on the books.

## Collective action

One extra agent, four mechanisms, and never two at once. `GameConfig(
collective_mode=...)` takes one of `NONE` (default), `DATA_STRIKE`,
`COORDINATED_ENTRY`, `ROYALTY_POOL`, `WAGE_STRIKE`; a run uses exactly one, so
that whatever it does can be attributed to it. The platform and all N workers
stay as they are, and a worker delegates only the single authority the mode
names — everything else it still decides alone.

| mode | window | the collective's action | what it binds |
|---|---|---|---|
| `DATA_STRIKE` | one competition | `approve: bool` | `False` masks SUBMIT for every member until the contract closes |
| `COORDINATED_ENTRY` | one competition | `eligible: bool[N]` | members not marked eligible have SUBMIT masked; the winner keeps the prize |
| `ROYALTY_POOL` | one competition | *none* | a royalty won by a member is split equally among the member set frozen at opening |
| `WAGE_STRIKE` | one timestep | `approve: bool` | `False` forces every member to refuse in ACCEPT this turn |

Membership is collected every turn under `WAGE_STRIKE`, and only on the turn a
new contract opens under the other three. It is binding for that window, it
expires automatically when the window closes, and nothing carries over: no
fees, no exclusion, no cooperation bonus. An empty collective is not consulted
at all, masks nothing, and earns zero.

**Masking is enforced by the engine, never trusted to a policy.** A masked
worker's SUBMIT is forced to withhold and a masked worker's ACCEPT is forced to
refuse, whatever the policy emitted; `game.action_mask(agent)` and the worker's
own `accept_masked` / `submit_masked` report it in advance, and
`info["settle"]["forced_withholds"]` records every override.

Royalty settlement: the member set `C` is frozen when the contract opens. If a
member wins royalty `r`, every member of `C` gains `r/|C|` permanently, from the
next turn, and that right never transfers, expires or depends on later
membership. If an outsider wins, they keep `r`. Lump sums always stay with the
winner. **The platform's total royalty obligation is identical to what it would
be under `NONE`** — pooling divides `r`, it does not multiply it — which is
what makes the modes comparable at all, and is asserted in
`test_pooling_does_not_change_the_platform_s_total_obligation`.

Rewards are untouched: workers and the platform keep exactly their existing
economic rewards, with royalty entitlements adjusted only under pooling. The
collective's own reward is the **sum of its current members' actual worker
rewards** that turn — not a payout, not double counted, and zero with no
members. It discounts with `gamma_worker`.

Observations: a worker gains `is_member`, `collective_approved`, `is_eligible`,
the two mask flags and a mode one-hot. The collective sees the member mask, the
public market terms, and its own members' economic observations — never an
outsider's progress. The platform sees the membership mask only after the
membership phase, so it can use it in a later market decision but never in the
one that opened the window (`platform_sees_membership`, default on).

## Decisions taken where the specification was silent

Each is a one-line change if you want it otherwise.

1. **Reward to valuation.** The spec requires `v` in [0,1] and LunarLander pays
   roughly [-500, 320]. This is not a cosmetic choice: `lo` fixes the *ratio*
   between workers, and that ratio is what every hiring and deployment
   decision in the game compares. On the measured ladder it runs from 3.3×
   to infinity depending on where `lo` goes.

   | mapping | t1 | t2 | t3 | t4 | t5 | ref | best/worst |
   |---|---|---|---|---|---|---|---|
   | clip[-133,300] *(default)* | 0.18 | 0.35 | 0.57 | 0.80 | 0.93 | 0.83 | 5.3× |
   | clip[-200,320] | 0.27 | 0.42 | 0.60 | 0.79 | 0.91 | 0.82 | 3.3× |
   | success indicator | 0.00 | 0.10 | 0.52 | 0.90 | 1.00 | 0.90 | ∞ |

   The default anchors `lo` at the customer's counterfactual — **doing nothing
   scores -133**, measured over 60 held-out jobs — so `b_g × v` is the value
   *added* by performing the job. Anchoring at the full observed range instead
   would pay a worker for being less catastrophic than random, which nobody
   buys. `SuccessValuation` is the robustness check worth running: it does not
   change who is replaced first, but it changes by how much.
2. **The filter accepts everything by default** (`filter_min_valuation=0.0`),
   crashes included, which is what the learning-curve experiment did and what
   its findings argue for — bad demonstrations are worth little but not zero,
   and fit quality is not usefulness. Raise it to make the filter, and the
   filter-rate statistics, bite.
3. **The platform does not see worker filter rates, and could not.** The rate's
   denominator is *all recordings produced, including withheld ones*, and the
   platform never sees a withheld recording — it cannot know one exists. So
   this is not a visibility choice; the quantity is uncomputable from the
   platform's side, which is probably why the specification omits it. What the
   platform *could* compute is the pass rate among submissions it received —
   a different number, and one a worker games by submitting selectively.
   `platform_sees_filter_rates=True` exposes the true rate anyway, for
   analysis; it is an oracle, not an observation.
4. **`worker_recording_count` is initialized from the preliminary samples,**
   alongside the filter rate, so the rate and its denominator agree. The
   alternative reading leaves it at zero.
5. **Preliminary samples are free**: outside game accounting, never in the
   dataset, and they exist only so nobody starts completely blind.
6. **Every stochastic method takes an `rng`**, which the spec's signatures do
   not. Without it a game is not reproducible from its seed.
7. **`max_turns` truncates**, and is not a game rule. The game itself ends only
   by the stochastic rule; the cap is a practical bound for learning runs and
   is reported as `truncated`, never `terminated`.
8. **The wage is a continuous Box by default**; `wage_options` makes the whole
   platform action `MultiDiscrete`, which is probably what you want for RL.
9. **Simultaneous threshold crossings** are resolved uniformly among the
   workers who crossed *this turn*, and the contract closes at once.
10. **Test jobs and deployed jobs update the same AI statistics**, and both are
    wiped when the model is replaced.
11. **A masked worker is still asked.** The engine overrides what it says
    rather than dropping it from `agents_to_act`, so the set of agents acting
    in a phase does not depend on what the collective decided — which a
    learner needs — and the mask is visible to the policy before it chooses.
12. **The platform keeps seeing the last membership it was shown**, after the
    window has closed, until a new one is collected. Membership is a public
    act that already happened; what it never sees is the membership of the
    window it is currently opening, because it acts first.
13. **A phase with no action to train advertises no space.** `spaces
    .action_space` raises for the membership phase under `NONE` and for the
    collective phase under `ROYALTY_POOL`, so a learner builds no head it can
    never use. The collective agent still exists under `ROYALTY_POOL` and
    still accrues its members' rewards; it simply never acts.
14. **The collective agent is absent from `game.agents` under `NONE`**, so a
    baseline run's agent set, reward dictionary and episode log are exactly
    what they were before this extension.

## Not implemented

Bargaining between the collective and the platform, terminal royalty valuation,
bankruptcy and capital constraints, recurrent policies, and contract forms other
than (q, L, r) — all deferred by the specification, none of them stubbed here.

## One thing the baselines already show

With a free contract (`L = 0`, `r = 0`) and workers who always submit, the
platform gets its training data for nothing, trains, and replaces the workforce
one worker at a time, cheapest first. Workers end with ~1.6% of the surplus.
Raise the lump sum to 200 and that flips: the prize outweighs the wages lost,
and selling beats refusing *for the workers too*. Both regimes are asserted in
`test_whether_selling_beats_refusing_depends_on_what_the_data_pays`. Somewhere
between the two is a price, and finding it is what a learned worker policy
would be for.
