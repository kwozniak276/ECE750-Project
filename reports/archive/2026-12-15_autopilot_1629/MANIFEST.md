# autopilot_1629

Archived 2026-12-15.

Autopilot batch: every run carried to 600 updates and evaluated.

## Code and data state

- git HEAD: `d1f5968`
- uncommitted files: 35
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
| COORDINATED_ENTRY_sh1 | 600 | 32320 | 294.1 | 0.009 | 92.5% | 27.9 | 0.960 |
| DATA_STRIKE_s1 | 600 | 28547 | 223.2 | 0.008 | 95.7% | 19.5 | 0.594 |
| DATA_STRIKE_sh1 | 600 | 31942 | 253.5 | 0.008 | 94.7% | 24.1 | 0.929 |
| NONE_s1 | 600 | 28554 | 345.0 | 0.012 | 96.5% | 14.8 | 0.994 |
| NONE_sh1 | 600 | 29086 | 283.3 | 0.010 | 95.0% | 15.5 | 0.989 |
| ROYALTY_POOL_s1 | 600 | 27949 | 195.7 | 0.007 | 96.1% | 18.4 | 0.541 |
| ROYALTY_POOL_sh1 | 600 | 28438 | 325.5 | 0.011 | 94.5% | 14.6 | 1.000 |
| WAGE_STRIKE_s1 | 600 | 25003 | 352.6 | 0.014 | 93.4% | 27.7 | 0.997 |
| WAGE_STRIKE_sh1 | 600 | 30692 | 230.0 | 0.007 | 95.4% | 21.3 | 0.764 |

## Reading these numbers

The table above is the LAST TRAINING UPDATE, which is not evidence.
Use the `eval_*.json` beside each run: deterministic argmax play on
shared episode seeds, with every hand-coded policy pair on the same
seeds for comparison. `scripts/compare_scenarios.py` reduces them to
the pre-registered criteria in `sandbox/plan/EVALUATION.md`.

