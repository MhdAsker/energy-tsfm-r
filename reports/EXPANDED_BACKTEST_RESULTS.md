# Expanded 2026 backtest

The census forecasts all **32,840 eligible German quarter-hour products** at a
60-minute lead. All rows compare the same deliveries. Exact zero-shot F2 is
reported on a separate, common observation set because of inference cost.

| Arm | Census MAE | Census RMSE | Census bias | WIS | 90% coverage |
|---|---:|---:|---:|---:|---:|
| B0 Day-ahead | 36.81 | 149.16 | −6.31 | 26.30 | 87.8% |
| B1 Ridge spread | 39.98 | 149.85 | −2.43 | — | — |
| B2 XGBoost spread | 40.63 | 153.73 | −18.24 | 28.05 | 87.6% |
| B3-path Cached frozen Chronos spread path | 38.44 | 149.54 | −6.60 | 29.58 | 96.0% |
| B4 Adapted A06 | 38.13 | 149.85 | −10.66 | 26.79 | 83.8% |
| B5 Phase 4 fixed blend | 36.92 | 149.54 | −10.11 | 25.68 | 86.4% |
| B6 Equal weights | 36.77 | 149.97 | −11.12 | 25.58 | 89.2% |
| B7 Validation-optimized static ensemble | 38.25 | 151.61 | −15.05 | 26.34 | 89.0% |
| B8 Delayed-error ensemble | **36.52** | 149.51 | −9.82 | **25.42** | 88.9% |
| B9 G10 regime-only | 37.80 | 150.99 | −14.18 | 26.37 | 88.8% |
| B10 Full adaptive gate | 37.11 | 149.84 | −10.38 | 25.99 | 85.7% |

Point forecasts and residual intervals for B0 and B2 use the Phase 5 chronology.
Their intervals draw from released expert errors. Positive bias would mean an
overestimate. The year contains extreme ID-AEP values, which increase RMSE much
more than MAE.

### Exact F2 intersection

All rows below use the **1,428** fixed date-by-six-hour strata, one eligible quarter
per stratum. The 1,641-product union with the old matched panel is also scored.

| Arm | Exact F2 intersection MAE | RMSE | WIS |
|---|---:|---:|---:|
| B0 Day-ahead | 32.79 | 67.86 | 22.31 |
| B1 Ridge | 35.91 | 69.05 | — |
| B2 XGBoost | 36.00 | 71.69 | 23.81 |
| B3 Native Chronos-3 Mini, F2 | 33.72 | 67.99 | 22.58 |
| B4 A06 | 34.01 | 69.11 | 22.75 |
| B5 Fixed retrieval | 32.90 | 68.43 | 21.79 |
| B6 Equal weights | 32.41 | 67.86 | 21.39 |
| B7 Static optimized | 33.72 | 69.13 | 22.08 |
| B8 Delayed-error ensemble | 32.19 | 67.60 | 21.19 |
| B9 G10 | 33.35 | 68.64 | 22.13 |
| B10 Full adaptive | 32.74 | 67.50 | 21.74 |

The exact F2 benchmark received full coverage on the locked strata and 5.0% on
the whole eligible census. B3-path is a separate, full-coverage univariate
model. It uses the frozen Phase 3 cached path at the effective horizon. The
exact F2 arm uses published day-ahead and calendar covariates and delayed
price statistics. Its sample score cannot simply replace the census result.

### Retrieval and shrinkage challengers

| Forecast | Census MAE | WIS | Interpretation |
|---|---:|---:|---|
| Fixed analogue only | 36.78 | 25.71 | Adapted nearest-neighbor median spread |
| Regime distance analogue only | 36.73 | 25.43 | Hybrid state-distance analogue |
| Fixed blend B5 | 36.92 | 25.68 | Existing 50% blend |
| Compact relevance classifier | 36.92 | 25.68 | Selects the fixed blend when predicted useful |
| Retrieved residual correction | 38.18 | 26.82 | Chronological A06 errors at a 10% scale |
| A06 half spread | 36.85 | 25.95 | Same strength at every issue |
| Regime shrinkage of fixed blend | 36.75 | 25.60 | Fitted spread multiplier by economic state |
| Risk-group shrinkage of fixed blend | 36.82 | 25.62 | Unconstrained fitted strengths |
| Monotone day-ahead fallback from fixed blend | 36.84 | 25.62 | Full strength in normal conditions, 50% under weak evidence |

The monotone guard is triggered by A06 90% width above 153.87 €/MWh,
near-neighbor distance above 0.291, or analogue disagreement above 73.21 €/MWh.
Each threshold uses development’s 85th percentile. On the census it triggered
on 12,423 products. The unconstrained validation fit chose a larger correction
in the high-risk group. The constrained alternative is the practical test of
falling back toward day-ahead when evidence weakens.

A06 improved the auction error on 44.9% of matched products and worsened it on
55.1%. Average realized spread was +6.31 €/MWh and A06’s mean spread estimate
was −4.35. Spread direction agreed on 52.9%. Forecast spread magnitude exceeded
the realized magnitude on 28.1% of products, while median magnitudes were
9.29 forecast versus 20.08 realized. The errors include wrong signs and
missed upward tails as well as overcorrections.

A06’s usual issue was 35.75 hours after the last released context delivery.
The evaluation feedback delay was 36.5 hours median. Current prices, available
capacity and generation forecasts were outside the audited feature set.
These constraints reduce direct visibility into short-lived price dislocations.
They provide a practical explanation for testing the auction anchor and shrinkage.

The complete deliverables include product-level monthly checkpoints, point and
quantile metrics, negative-price precision, recall and F1, extreme-price MAE,
individual model coverage and release-checked historical analogue identifiers.
See `artifacts/phase5a/monthly-scores.csv` and
`artifacts/phase5a/model-coverage.csv`.
[Forecast comparison and calibration](figures/phase5a/expanded-backtest.png).
