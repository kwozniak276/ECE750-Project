# Pre-registered evaluation plan

Written BEFORE any MARL results exist, so that the criteria cannot be bent to
fit whatever comes out. Dated 2025-12-15, overnight run.

## The two claims we are testing

### Claim A — "collective action works"
Under at least one mode, workers do better than under NONE, with both sides
learning. All four must hold:

- **A1. Aggregate gain.** Total worker return at convergence is strictly
  greater than under NONE, by at least 3 SEM, over >= 300 deterministic
  evaluation episodes on shared seeds.
- **A2. Voluntary stability.** Workers actually choose to join at convergence.
  A mode only "works" if membership is sustained by self-interest. Report the
  equilibrium join rate per worker. If the mechanism only helps when
  membership is forced, say that instead — it is a different claim.
- **A3. No free-rider collapse.** The worker who wins competitions (expected
  to be worker_t5) does not strictly prefer to defect. If it does, the result
  is "collective action is individually irrational here", which is a finding,
  not a success.
- **A4. Against a learning platform.** The platform must be learning too. A
  gain measured against a fixed heuristic platform does not count: Part 2
  established that a fixed naive opponent hides every second-order effect.

### Claim B — "interesting emergent behaviour"
Any of these, demonstrated with numbers, counts. None was hand-coded:

- **B1. Data purity over volume.** The platform learns to buy a small dataset
  from the best worker only, rather than a large mixed one. Evidence: AI
  valuation high while dataset small, with recordings concentrated on one
  contributor. (Already suggestively seen: AI share 0.97 on 13 recordings.)
- **B2. Payment in royalties.** The platform learns to offer royalty-bearing
  contracts rather than pure wages. It is never hand-coded to; the heuristic
  always picks (q=3, L=0, r=0).
- **B3. Conditional striking.** The collective learns to strike as a function
  of state (e.g. when the AI is close to displacing members) rather than
  always or never. Evidence: strike rate correlates with AI valuation.
- **B4. The workforce splits.** Strong and weak workers choose opposite
  membership strategies at equilibrium. (Part 1 and 2 already saw the
  withhold decision split this way; the collective makes it explicit.)
- **B5. Wage pressure rather than firing.** The learned platform keeps
  offering work to its best worker while cutting the price, so displacement
  happens by refusal rather than dismissal. Measured in the heuristic game;
  does it survive a learned platform?

## What does NOT count

- A gain that disappears when the platform also learns.
- A gain that requires forced membership.
- Any result from a run with critic explained variance < 0.3 — that run did
  not learn, whatever its return curve looks like.
- Any single seed. Everything headline gets >= 3 training seeds.
- Convergence claimed from a training curve alone. Deterministic evaluation
  on held-out seeds, or it did not happen.

## Reporting rules

- Every headline number carries a SEM and an episode count.
- Negative results are reported with the same prominence as positive ones.
  "Four mechanisms, none of which survives free-riding" is a publishable
  finding and will be stated plainly if that is what we get.
- Any finding sensitive to the surrogate calibration is tagged as such,
  because the KNN rebuild changes the learning curve underneath everything.
