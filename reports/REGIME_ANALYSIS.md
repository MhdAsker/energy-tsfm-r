# Regime analysis

The four-state hybrid of economic scores and Mini principal components provided the
best marginal validation result for the regime-only gate. The gap to other state
models was small.

| State representation in a regime-only gate | Best 2025 MAE | Construction |
|---|---:|---|
| Hybrid market and Mini | 29.399 | GMM over economic scores and six context components |
| Filtered HMM | 29.438 | Market emissions and prior-only forward filtering |
| Market GMM | 29.444 | Verified market features |
| Mini clustering | 29.514 | Six frozen latent PCA coordinates |
| Economic rules | 29.539 | Transparent overlapping economic relevance |

These are validation selections on the same 3,235 products. Separate market-input
and retrieval-confidence experiments show that the cluster ranking depends on the
use of the state vector. The regime-plus-confidence gate selected the market GMM.
The best full gate used the interpretable rule vector. The fitted state numbers are
labels based on a fixed training partition. They represent groups with different
price and volatility profiles, with no causal economic interpretation assigned to
the unsupervised indices.

The raw state profiles, occupancy and median run lengths by year are in
`artifacts/phase5/regime-persistence.csv`. The filtered HMM uses only previous
filtered state and current emissions. Issues near conditional boundaries can have
several high economic scores. The descriptive “dominant” state is the highest
score and is used only for transition summaries and some historical error diagnostics.

On the 3,297-issue archive, the HMM changed dominant state on 10.1% of adjacent
issues, versus 16.8% for the market mixture. Median runs were four and three
issues, respectively. Raw Mini clustering produced a median run of 17 issues
and a 4.8% transition rate. The economic and hybrid representations changed
more frequently, at 33.9% and 29.7%. Price levels retained an interpretable
ordering in the economic descriptors. Averaged day-ahead prices were 23.86 €/MWh
when the wind surplus proxy dominated, 9.39 when solar surplus dominated, and
−71.06 when the negative-price rule dominated.

## Conditional effects on matched products

Gain is fixed Phase 4 blend MAE minus the row’s MAE. The economic groups use current
rules at or above 0.55. The large day-ahead ramp threshold is the 2025 90th
percentile. Realized extremes are post-evaluation slices. Origins may enter several
rows.

| Condition | n | G10 gain | Full G14 gain |
|---|---:|---:|---:|
| Wind surplus proxy | 16 | +0.13 | +0.29 |
| Solar surplus proxy | 20 | +2.14 | +1.14 |
| Rapid renewable ramps | 72 | −2.74 | −0.30 |
| High volatility | 55 | −1.02 | −1.31 |
| Negative-price risk | 21 | +1.75 | +1.01 |
| Persistent covariate displacement | 83 | +2.55 | +1.93 |
| Balanced | 38 | +0.81 | −0.69 |
| Large day-ahead ramp | 22 | −2.91 | +1.59 |
| Realized price at least 200 €/MWh | 35 | −5.38 | +2.15 |
| Realized negative price | 18 | +1.96 | +2.41 |
| Absolute realized spread at least 100 €/MWh | 7 | +4.78 | +8.67 |

The last row still had G14 MAE of 327.83 €/MWh. The structural-shift rule measures
observed covariate departure. It cannot certify a structural change in how prices
respond to those covariates. Small, overlapping groups are descriptive evidence.

The hybrid state-distance retriever and fixed retriever both used 50 diversified
neighbors. On matched points their full 50% blend differed by −0.13 MAE, with
[−0.59, +0.32] block interval. Probe performance moved in the opposite direction.
The hybrid model can still be useful as an uncertainty feature, given the matched
WIS comparison. The raw and blended route grid and all conditional results are
saved separately. [Forecast and regime heatmaps](figures/phase5/forecast-and-regime-summary.png).

| Route | Matched direct MAE | Probe direct MAE | Archive direct MAE |
|---|---:|---:|---:|
| Fixed adapted | 33.94 | 33.08 | 37.20 |
| Soft economic distance | 33.56 | 32.96 | 37.12 |
| Hard dominant economic state | 34.76 | 33.16 | 37.38 |
| Regime-specific feature importance | 34.62 | 32.84 | 37.18 |
| Regime-dependent neighborhood size | 34.10 | 33.20 | 37.52 |
| Hybrid latent regime distance, validation-selected blend | 33.78 | 33.48 | 37.29 |

Soft economic distance showed small direct MAE reductions across these three nested
retrospective views. It was an alternate with a slightly weaker validation blend
than the selected hybrid route. The route table is descriptive and does not reopen
the selection lock.
