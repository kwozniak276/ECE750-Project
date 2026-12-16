# seed1_separate_weights

Archived 2026-12-15.

First full MARL sweep, one network per worker. WAGE_STRIKE killed at update 262/600 and archived INCOMPLETE - its DONE marker was added by hand to archive it, it did not finish. All others ran the full 600 updates.

## Code and data state

- git HEAD: `d1f5968`
- uncommitted files: 33
- surrogate calibration: `None`
- surrogate curve: `None`
- mixing rule: `measured`
- roster: ['worker_t3', 'worker_t4', 'worker_t5', 'reference']
- shared worker params: **False**
- updates x episodes: 600 x 64
- horizon: hazard 128, gae lambda 0.95, lr 0.0003
- game overrides: `{'platform_sees_membership': False, 'royalty_options': [0.0]}`

## GameConfig constants in force

```
n_workers = 4
jobs_per_turn = 4
gross_revenue = 100.0
min_wage = 0.0
worker_cost = 20.0
ai_cost = 6.0
train_cost_per_sample = 2.0
payment_mode = COMMISSION
contract_duration = 10
max_ai_tests = 0
termination_prob = 0.02
wage_options = (0.0, 22.0, 25.0, 27.0, 30.0, 33.0, 36.0, 42.0, 50.0)
lump_sum_options = (0.0, 25.0, 50.0, 100.0, 200.0)
royalty_options = (0.0, 0.02, 0.05)
recording_options = (3, 5, 10)
```

## Runs

| run | updates | platform | workers | split | AI share | dataset | purity |
|---|---|---|---|---|---|---|---|
| COORDINATED_ENTRY_s1 | 600 | 31524 | 324.6 | 0.010 | 95.4% | 20.6 | 0.993 |
| DATA_STRIKE_s1 | 600 | 28547 | 223.2 | 0.008 | 95.7% | 19.5 | 0.594 |
| NONE_s1 | 600 | 28554 | 345.0 | 0.012 | 96.5% | 14.8 | 0.994 |
| ROYALTY_POOL_s1 | 600 | 27949 | 195.7 | 0.007 | 96.1% | 18.4 | 0.541 |
| WAGE_STRIKE_s1 | 262 | 24562 | 602.6 | 0.024 | 91.2% | 25.1 | 0.985 |

## Reading these numbers

The table above is the LAST TRAINING UPDATE, which is not evidence.
Use the `eval_*.json` beside each run: deterministic argmax play on
shared episode seeds, with every hand-coded policy pair on the same
seeds for comparison. `scripts/compare_scenarios.py` reduces them to
the pre-registered criteria in `sandbox/plan/EVALUATION.md`.

