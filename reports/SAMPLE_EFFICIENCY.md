# Phase 3 sample efficiency

The learning curves use a common set of 4,784 embargo-safe,
publication-matured 2025 validation issues. Every fitting subset ends at
the December 2024 embargo boundary. Monthly windows are nested by
delivery time. The 24-month and full development sets coincide within
the available Phase 1 history, so they give the same deterministic
scores. Final 2026 refits have a larger pool of 99,176 eligible origins
through December 2025.

| Training history | Examples | A06 MAE | A10 MAE | A06 WIS | A10 WIS | XGBoost MAE | LightGBM MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 month | 2,760 | 30.87 | 30.96 | 22.42 | 22.51 | 33.57 | 33.34 |
| 3 months | 8,372 | 31.44 | 31.84 | 22.32 | 22.63 | 30.26 | 30.87 |
| 6 months | 16,836 | 31.51 | 31.76 | 21.46 | 21.53 | 29.72 | 29.79 |
| 12 months | 33,672 | 31.53 | 31.49 | 20.97 | 20.94 | 29.44 | 30.09 |
| 24 months | 65,596 | 30.73 | 30.47 | 20.51 | 20.40 | 29.28 | 29.96 |
| Full development | 65,596 | 30.73 | 30.47 | 20.51 | 20.40 | 29.28 | 29.96 |

A06 improved over both boosted-tree benchmarks with one month of
labels in this specific split. XGBoost took the lead by three months.
The best A10 WIS was 20.40 with the full development history, compared
with 22.51 at one month. MAE followed a flatter, non-monotone curve.
A06 RMSE varied from 81.32 to 81.50 over the subsets. Cached A06 head
fit time ranged roughly from 0.06 seconds to 1.13 seconds. XGBoost
took about 1.03 to 6.15 seconds across the same measured subsets.
One chronological give-or-take month includes a particular mix of
market conditions. These results cannot establish that the month
size itself caused the difference, or that frozen models dominate at
every scarce-data budget.

All five primary external-head curves and ridge, XGBoost and LightGBM
results are in `artifacts/phase3/sample-efficiency.csv`, including
MAE, RMSE, fit time and WIS where applicable. These were point versions
of the three conventional models, so they do not have interval scores.

The official Chronos-2 LoRA has a separate constant-compute curve.
Each history span permits a 1,536-window candidate pool, from which
the Trainer draws up to 96 minibatch examples across 24 updates.
Eligible pool size and actual compute are tracked separately. This
measures sensitivity to the history used to draw examples.

| Candidate history | LoRA MAE | LoRA RMSE | LoRA WIS |
|---|---:|---:|---:|
| 1 month | 33.54 | 83.27 | 23.45 |
| 3 months | 33.52 | 83.23 | 23.35 |
| 6 months | 33.69 | 83.37 | 23.70 |
| 12 months | 33.44 | 83.22 | 23.54 |
| 24 months and full development | 33.69 | 83.37 | 23.70 |
| Matching untuned path | 33.70 | 83.37 | 23.88 |

LoRA's best MAE occurred at 12 months while best WIS occurred at
three months. The largest MAE gain versus its own frozen path was
0.26 EUR/MWh. Each LoRA fit took 25.6–29.1 seconds. Spread XGBoost
and LightGBM were already stronger by the three-month mark. The range
of results reflects the short update budget and changing composition
of the historical pools. The CSV and figure are
`artifacts/phase3/lora-sample-efficiency.csv` and
`artifacts/phase3/figures/lora-sample-efficiency.svg`.
