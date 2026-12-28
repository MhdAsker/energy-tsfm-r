# Phase 4 retrieval ablations

The 2025 validation set contains 713 matched origins. It selects representations, aggregation,
weights and neighbor counts. The 2026 columns below apply those unchanged recipes or the
prespecified neighbor-count sensitivity grid. All MAE values are in €/MWh.

## Validation recipes

| Representation | Recipe | Validation MAE | 2026 expanding MAE |
|---|---|---:|---:|
| Raw R04 | Six-hour spread, Euclidean, 50 neighbors, τ 0.75, mean | 28.54 | 34.25 |
| Fundamentals R05 | 50, τ 0.25, median | 28.31 | 36.59 |
| Frozen Mini R06 | 50, τ 1.50, median | 28.87 | 34.46 |
| Adapted R07 | 50, τ 0.25, median | 27.67 | 33.94 |
| Hybrid R08 | Mini 20%, fundamentals 60%, calendar 20%, 50, τ 0.25, median | 28.21 | 35.98 |
| Learned R15 | Supervised diagonal scaling, 50, τ 0.75, median | 28.00 | 36.39 |
| Random R12 | 50, equal weights, median | 28.94 | 34.49 |
| Recency | 50, equal weights, median | 28.45 | 34.26 |
| Calendar | 50, τ 1.50, median | 28.59 | 34.51 |
| Shuffled outcomes | Fundamental ranks and independently assigned eligible outcomes, 50, equal mean | 31.29 | 35.89 |

The conventional fundamental branch uses verified inputs only. The learned branch estimates
20 diagonal scales via ridge regression on matured 2024 spreads. It slightly improved on the
fixed fundamental distance in primary MAE by 0.20, with a paired interval of [−1.37, +0.69].
The learned branch was the strongest point and probability estimate in the 618-product probe
at 32.70 MAE and 21.41 WIS. This difference across samples matters for prospective selection.

## Neighbor count

| Representation | 1 | 3 | 5 | 10 | 20 | 50 |
|---|---:|---:|---:|---:|---:|---:|
| Raw Euclidean | 41.11 | 37.87 | 36.30 | 35.29 | 34.55 | 34.25 |
| Raw cosine | 38.99 | 36.46 | 36.01 | 35.48 | 35.17 | 34.69 |
| Raw correlation | 39.80 | 35.17 | 35.00 | 34.33 | 34.24 | 34.37 |
| 24-bin DTW shortlist | 42.01 | 37.33 | 36.70 | 35.41 | 35.36 | 34.50 |
| Fundamentals | 58.01 | 48.04 | 39.68 | 37.85 | 36.52 | 36.59 |
| Frozen Mini | 38.79 | 36.73 | 35.53 | 34.71 | 34.13 | 34.46 |
| Adapted | 46.26 | 38.02 | 34.02 | 34.26 | 33.66 | 33.94 |
| Hybrid | 57.67 | 40.36 | 38.06 | 38.51 | 36.43 | 35.98 |
| Learned | 58.76 | 44.33 | 41.40 | 38.32 | 37.05 | 36.39 |

The raw validation grid covers price and spread, three vector distances and five lookback
lengths from six hours through 14 days. The manageable DTW comparison uses a fixed
72-hour lookback, 24 bins and an exact correlation shortlist. Its 50-neighbor MAE of 34.50
offered no point gain over the selected Euclidean spread. Equal and distance-weighted means,
weighted medians and local ridge are recorded in `validation-direct.csv`. The best
validation-selected local ridge recipe scored 34.34 with 50 neighbors in 2026. The alternate
20-neighbor R07 point result is descriptive. R07 stays locked at 50 for main comparisons.

## Controls and targeted pairs

| Primary expanding comparison | Delta MAE | 95% block interval |
|---|---:|---:|
| R07 vs random | −0.55 | [−1.68, +0.54] |
| R07 vs recency | −0.31 | [−1.55, +0.83] |
| R07 vs calendar | −0.56 | [−1.93, +0.74] |
| R07 vs shuffled outcomes | −1.95 | [−3.73, −0.17] |
| R07 vs frozen Mini | −0.52 | [−1.73, +0.69] |
| R09 blend vs R10 correction | −0.52 | [−1.34, +0.28] |
| R09 blend vs R11 learned fusion | −1.50 | [−2.50, −0.53] |

The shuffled control assigns outcomes from a deterministic random draw within the same
issue-eligible pool to fundamental ranks. Similarity clears the shuffled point baseline,
with within-family Holm p = 0.319. The main adapted representation wins close point
comparisons against random and recency on the matched sample. In the broader probe,
recency reached 32.93 and random 33.05, compared with R07’s 33.08. Stronger claims about
event-relevant retrieval need prospective confirmation.

R09 and R10 both include zero strength in validation. R11 selected zero after testing positive
correction strengths. The comparison evaluates the actual 10% head as a challenger to expose
the effect of adding forecasting parameters. R09’s direct blend, the genuine distribution
mixture and R10’s residual shift are distinct empirical treatments. The no-document condition
is used throughout the numerical study. Timestamped irrelevant and shuffled document results
report origin coverage and evidence because the development corpus was insufficient for price
forecast augmentation. [Document coverage and controls](DOCUMENT_CORPUS_AUDIT.md).

## Reproducible outputs

The validation grids are in `artifacts/phase4/validation-direct.csv` and
`validation-fusion.csv`. Held-out neighbor counts, paired control comparisons, subgroup
scores and confidence correlations are in `evaluation-counts.csv`, `paired-controls.csv`,
`subgroups.csv` and `confidence.csv`. Matched query ranks, original availability clocks,
continuations, weights and applied contributions can be reconstructed from
`episodes.parquet`, `features.npz`, `neighbors.parquet` and `diagnostics.parquet`.

The explanatory case set includes the 15 February and 4 August 2026 corrections that
helped most and the 8 April and 18 October corrections that hurt most. The four previews
show issue-released and subsequent trajectories, original and revised forecasts, and
standardized feature differences.
[Case figures](figures/phase4/) · [Calibration and confidence](figures/phase4/retrieval-summary.png).
