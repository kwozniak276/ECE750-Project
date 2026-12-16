# Per-episode results — seed 1, separate worker networks

500 deterministic episodes per scenario, seeds 10000-10499, paired on the same seeds. Every scenario at update 1500.
Each number is a mean over episodes; +- is one SEM.

| scenario | worker return | platform return | workers' share | mean wage | AI job share | turns | fully automated | automation turn |
|---|---|---|---|---|---|---|---|---|
| None | 275.3 +-4.0 | 10,245 | 0.070 | 29.1 | 78.5% | 48.5 | 64.2% | 44.7 |
| Royalty Pool | 129.7 +-1.9 | 10,772 | 0.029 | 30.0 | 79.0% | 50.2 | 79.8% | 32.5 |
| Wage Strike | 267.4 +-4.7 | 11,771 | 0.043 | 24.1 | 75.8% | 50.1 | 68.0% | 24.8 |

## Per worker

| scenario | worker_t3 return / hire / member-turns / joined-when-asked | worker_t4 return / hire / member-turns / joined-when-asked | worker_t5 return / hire / member-turns / joined-when-asked | reference return / hire / member-turns / joined-when-asked |
|---|---|---|---|---|
| None | 0.0 / 0.00 / 0.00 / n/a | 0.0 / 0.00 / 0.00 / n/a | 243.0 / 0.60 / 0.00 / n/a | 32.4 / 0.26 / 0.00 / n/a |
| Royalty Pool | 0.0 / 0.00 / 0.49 / 0.52 | 0.0 / 0.00 / 0.50 / 0.53 | 93.8 / 0.43 / 0.76 / 0.81 | 35.9 / 0.41 / 0.97 / 0.97 |
| Wage Strike | 0.0 / 0.00 / 0.42 / 0.42 | 0.0 / 0.00 / 0.72 / 0.72 | 248.2 / 0.58 / 0.63 / 0.63 | 19.2 / 0.39 / 0.10 / 0.10 |
