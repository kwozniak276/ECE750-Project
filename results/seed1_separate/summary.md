# Per-episode results — seed 1, separate worker networks

500 deterministic episodes per scenario, seeds 10000-10499, paired on the same seeds. Every scenario at update 600.
Each number is a mean over episodes; +- is one SEM.

| scenario | worker return | platform return | workers' share | mean wage | AI job share | turns | fully automated | automation turn |
|---|---|---|---|---|---|---|---|---|
| None | 240.7 +-3.7 | 9,979 | 0.078 | 32.4 | 86.3% | 48.5 | 71.8% | 14.9 |
| Data Strike | 177.8 +-2.5 | 10,607 | 0.039 | 25.7 | 78.4% | 50.5 | 77.8% | 12.7 |
| Coordinated Entry | 207.6 +-4.3 | 10,960 | 0.046 | 26.7 | 83.6% | 48.5 | 63.4% | 19.2 |
| Royalty Pool | 163.7 +-2.4 | 10,404 | 0.037 | 25.7 | 79.1% | 49.4 | 81.2% | 10.9 |
| Wage Strike | 179.0 +-4.1 | 8,398 | 0.044 | 21.2 | 83.2% | 48.5 | 56.6% | 39.6 |

## Per worker

| scenario | worker_t3 return / hire / member-turns / joined-when-asked | worker_t4 return / hire / member-turns / joined-when-asked | worker_t5 return / hire / member-turns / joined-when-asked | reference return / hire / member-turns / joined-when-asked |
|---|---|---|---|---|
| None | 0.0 / 0.00 / 0.00 / n/a | 0.0 / 0.00 / 0.00 / n/a | 240.4 / 0.55 / 0.00 / n/a | 0.3 / 0.00 / 0.00 / n/a |
| Data Strike | 0.0 / 0.00 / 1.00 / 1.00 | 0.0 / 0.00 / 0.51 / 0.47 | 139.0 / 0.47 / 0.57 / 0.51 | 38.8 / 0.39 / 0.99 / 0.99 |
| Coordinated Entry | -1.4 / 0.00 / 0.36 / 0.38 | 0.9 / 0.00 / 0.41 / 0.39 | 205.4 / 0.63 / 0.31 / 0.27 | 2.6 / 0.03 / 1.00 / 1.00 |
| Royalty Pool | -0.4 / 0.00 / 0.42 / 0.48 | 0.4 / 0.00 / 1.00 / 1.00 | 122.6 / 0.43 / 1.00 / 1.00 | 41.2 / 0.41 / 0.87 / 0.87 |
| Wage Strike | 0.0 / 0.00 / 0.92 / 0.92 | 0.0 / 0.00 / 0.10 / 0.10 | 0.0 / 0.00 / 0.67 / 0.67 | 179.0 / 0.67 / 0.06 / 0.06 |
