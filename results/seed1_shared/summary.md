# Per-episode results — seed 1, separate worker networks

500 deterministic episodes per scenario, seeds 10000-10499, paired on the same seeds. Every scenario at update 600.
Each number is a mean over episodes; +- is one SEM.

| scenario | worker return | platform return | workers' share | mean wage | AI job share | turns | fully automated | automation turn |
|---|---|---|---|---|---|---|---|---|
| None | 172.9 +-3.0 | 10,139 | 0.052 | 26.2 | 85.6% | 48.5 | 69.0% | 23.1 |
| Data Strike | 182.2 +-3.0 | 11,177 | 0.046 | 23.9 | 81.6% | 48.5 | 62.8% | 26.3 |
| Coordinated Entry | 215.1 +-4.0 | 11,254 | 0.053 | 25.4 | 81.9% | 48.5 | 50.6% | 43.3 |
| Royalty Pool | 219.3 +-3.6 | 9,978 | 0.073 | 29.9 | 85.6% | 48.5 | 70.6% | 16.4 |
| Wage Strike | 162.6 +-2.3 | 9,997 | 0.040 | 25.1 | 77.3% | 44.5 | 70.6% | 13.4 |

## Per worker

| scenario | worker_t3 return / hire / member-turns / joined-when-asked | worker_t4 return / hire / member-turns / joined-when-asked | worker_t5 return / hire / member-turns / joined-when-asked | reference return / hire / member-turns / joined-when-asked |
|---|---|---|---|---|
| None | 0.0 / 0.00 / 0.00 / n/a | 0.0 / 0.00 / 0.00 / n/a | 172.9 / 0.58 / 0.00 / n/a | 0.0 / 0.00 / 0.00 / n/a |
| Data Strike | 0.0 / 0.00 / 0.56 / 0.55 | 0.0 / 0.00 / 0.70 / 0.70 | 173.2 / 0.64 / 1.00 / 1.00 | 9.1 / 0.10 / 1.00 / 1.00 |
| Coordinated Entry | 0.0 / 0.00 / 0.98 / 0.98 | 0.0 / 0.00 / 0.91 / 0.91 | 214.8 / 0.72 / 0.92 / 0.92 | 0.2 / 0.00 / 0.90 / 0.91 |
| Royalty Pool | 0.0 / 0.00 / 0.00 / 0.00 | 0.0 / 0.00 / 0.54 / 0.56 | 216.9 / 0.56 / 0.90 / 0.90 | 2.4 / 0.02 / 0.93 / 0.93 |
| Wage Strike | 0.0 / 0.00 / 0.96 / 0.96 | 0.0 / 0.00 / 0.05 / 0.05 | 129.9 / 0.57 / 0.02 / 0.02 | 32.7 / 0.34 / 0.01 / 0.01 |
