# Phase 2 results

The study tests frozen Chronos-3 Mini, Chronos-2 and Chronos-Bolt Mini on
the German quarter-hour Netztransparenz ID-AEP series. E01 through E11 and
the additional E13 through E17 rows use the frozen chronological replay.
E12 is the separate 2025 text-conditioning experiment. The primary metric
is median-forecast MAE at an operational lead of 60 minutes.

Day-ahead achieved the lowest primary MAE at **34.27 EUR/MWh**.
The best frozen foundation model was **Chronos-3 Mini with the
validation-selected F2 spread configuration at 34.97 EUR/MWh**.
It achieved the lowest observed RMSE at 84.48 EUR/MWh. Its MAE was
0.63 EUR/MWh below spread XGBoost on these 221 products. The controlled
F4 comparison found no statistically reliable advantage over either
the day-ahead or spread XGBoost benchmark.

| 60-minute experiment | MAE | RMSE | WIS |
|---|---:|---:|---:|
| E02 Day-ahead | 34.27 | 85.33 | — |
| Prior adaptive archive | 34.92 | 92.04 | — |
| Chronos-3 Mini selected F2 spread | 34.97 | 84.48 | 23.85 |
| E11 Chronos-3 Mini F4 spread | 35.30 | 84.82 | 24.08 |
| E05 XGBoost spread | 35.60 | 85.91 | — |
| E03 Ridge spread | 37.38 | 86.99 | — |
| E08 Chronos-2 F4 spread | 39.20 | 86.72 | 31.31 |
| E04 XGBoost direct | 40.71 | 108.45 | — |
| Chronos-2 selected F3 spread | 41.07 | 86.77 | 31.70 |
| E10 Chronos-3 Mini F4 direct | 42.25 | 98.55 | 27.68 |
| E07 Chronos-2 F4 direct | 43.93 | 84.77 | 29.40 |
| E06 Chronos-2 univariate | 58.64 | 121.66 | 39.63 |
| E17 Chronos-Bolt Mini univariate | 59.22 | 121.21 | — |
| E09 Chronos-3 Mini univariate | 59.78 | 121.45 | 42.18 |

E01 daily persistence scored 70.46 EUR/MWh, E13 delayed persistence
65.86, E14 weekly persistence 81.15, E15 rolling median 62.86, and E16
multi-seasonal Fourier regression 77.79. Full point metrics, quantile
coverage and interval widths are in `scores.csv`. The two Chronos
families supplied all seven requested quantiles. The seven-level WIS
requires the two tails outside Bolt's native supported range.

At the secondary leads, selected Mini F2 spread scored 96.95 at both
15 and 30 minutes and 100.25 at 120 minutes, compared with day-ahead at
101.00, 101.00 and 103.88, respectively. These improvements are
descriptive. The 15- and 30-minute cohorts contained the same 65
deliveries and yielded identical medians across the matrix. Their
distinct issue clocks admitted the same inputs for the sampled products.
The secondary cohorts differ from the 60-minute cohort, so their
larger errors cannot be attributed to operational lead alone.

## Research design

The main sample contains 221 matched 2026 products with known day-ahead
prices. The 15-, 30- and 120-minute samples contain 65, 65 and 63 products.
The benchmark preserves both issue time and the last maturity-eligible
target. At an operational lead of 60 minutes the median effective lead
was 147 quarters, or 36 hours and 45 minutes from the last observable
delivery. It ranged from 101 to 192 quarters. Every comparison uses the
same matched targets within each lead.
Supervised baselines were selected using 2025, refit on eligible labels
through 2025 with the Phase 1 embargo, and scored on exactly these origins.
The separate baseline census checks sensitivity to the sampled products.

On the census of 32,840 eligible primary deliveries, MAEs were 36.81 for
day-ahead, 39.98 for ridge spread, 43.78 for direct XGBoost and 40.63 for
spread XGBoost. The census gives the same ordering for day-ahead and the
two XGBoost runs as the matched primary sample. In both comparisons,
XGBoost benefited from the spread formulation and trailed day-ahead.

The 2025 frozen selection picked 288 context quarters for each Chronos
checkpoint from the 96- and 288-quarter CPU budget. Diagnostic longer
contexts gave promising but small-sample results. The 48-origin univariate
validation MAE fell from 41.53 at 288 quarters to 31.94 at 2,880 for
Chronos-2 and from 42.58 at 288 to 31.24 at 8,640 for Mini. These longer
contexts remain diagnostic. The spread feature sweep picked F3 for
Chronos-2 and F2 for Mini. F4 results provide the controlled comparison
between direct and spread formulations.

## What changed when the models received market inputs

On the 221 matched primary products, Mini's MAE fell from 59.78 with price
history alone to 42.25 with eligible multivariate inputs, then to 35.30
when the same F4 covariates were used to forecast the spread. Chronos-2
improved from 58.64 to 43.93 and then to 39.20 in the same sequence.
Removing the need to extrapolate the broad price level is consistent with
these gains, although the experiment does not separate every mechanism
behind the effect. XGBoost spread also improved over direct XGBoost on
the matched sample and in the census.

The paired seven-day block interval for Mini F4 spread versus Mini F4
direct was −9.84 to −4.31 EUR/MWh. The interval for Mini F4 spread versus
day-ahead was −0.65 to +2.56 and versus spread XGBoost was −3.67 to +2.87.
Mini F4 spread had lower observed MAE than both XGBoost forms. The
advantage over direct XGBoost did not survive the Holm-adjusted HAC test.

The archived predecessor adaptive forecasts matched all 221 primary
products by issue, delivery, realized value and day-ahead price. They
scored 34.92 EUR/MWh MAE. The archived M12 forecast scored 37.19.
The predecessor used its own weather and model-update recipes. These
rows are comparison references with equivalent evaluation keys and a
different training and covariate history.

The realized high-price tail was particularly difficult. For the ten
deliveries at or above the development 99th-percentile price, the Mini
F4 spread forecast had MAE 225.54 versus 235.94 for the auction anchor.
On 23 June 2026 at 20:00 UTC, the same model forecast 472.07 against
realized ID-AEP of 1,508.46 and a day-ahead price of 462.55. A successful
tail case on 5 November at 20:45 UTC was 344.30 against a realized 339.96
and an auction price of 280.83. These cases illustrate the range of
errors. The lower 1% group has only one sampled delivery.

For Mini F4 spread, the nominal 90% interval covered 93.2% with average
width 172.85 EUR/MWh. It covered 84.6% at nominal 80% and 48.9% at
nominal 50%. The 90% interval in the price-only Mini model was much
wider at 443.24 EUR/MWh. The selected F2 spread run had WIS 23.85 and
90% coverage of 94.1%. Marginal coverage was close in some configurations,
with evident differences in sharpness and tails. A sample with 18
realized negative prices and 10 upper-tail observations cannot establish
reliable regime-conditional calibration.

## Phase 3 recommendation

Carry forward frozen Chronos-3 Mini as the practical primary backbone
and keep day-ahead and spread XGBoost as reference forecasts. Mini's
public embedding path is reproducible and its numerical spread
inference used materially less compute than Chronos-2 F4. Chronos-2
remains the supported LoRA comparison. Test a future state-based head
against a separate quantile-output calibrator with the same eligible
data. The Phase 2 results motivate three targets for adaptation.

- Preserve the day-ahead anchor when the available covariates provide
  weak evidence for a correction.
- Improve positive-spike skill and interval sharpness at matched
  coverage. Condition on the staleness of the latest observable ID-AEP.
- Improve signed spread and negative-price decisions separately from
  aggregate MAE. Retain the issue-time publication boundary.

Additional model families such as TimesFM, Tiny Time Mixers and Moirai
were left outside the measured CPU budget. The main benchmark scored
four single-delivery leads. The fan chart shows separate rolling origins
and does not estimate a joint 24-hour trajectory.

## Interpretation limits

The primary evaluation is a systematic sample, so rare-event results can
depend heavily on a small number of products. 2026 is retrospective.
Chronos-3 Mini's release was in December 2026, its stated pretraining
cutoff was 15 January 2025 and exact overlap with earlier German
electricity data is unknown. The consulted Chronos-2 and Bolt sources
provide no equivalent audited cutoff for this comparison. 2027 remains
the intended prospective evaluation period.

Phase 1 reconstructs release clocks for the public ID-AEP and day-ahead
archives and retains selected IFS forecast vintages. Original forecast
vintages for load, residual load and renewable generation are absent.
Price, trailing volatility and forecast weather are the supported regime
descriptors. ID-AEP is a delayed market index whose link to achievable
trade prices would require separate evidence.

## Representation and text findings

Both named Chronos pipelines exposed useful hooks and a public embedding
API. Their 288-quarter price-only outputs were `(1, 20, 512)` for Mini and
`(1, 20, 768)` for Chronos-2. Repeating the same CPU batch produced zero
difference. In held-out 2025 probes, the frozen vectors recovered trailing
volatility slightly better than price summaries, but showed weaker auction
and wind-speed prediction. The representation and clustering diagnostics
support further controlled tests of a future head.

Native Mini text conditioning ran with a local Qwen encoder. The 24-origin
MAE was 35.71 without text, 53.08 with a deterministic contemporaneous
day-ahead description and 62.01 with a prior-week placebo. The context was
genuine market data and the text was generated by a deterministic template.
The experiment found a measurable response and a degradation from this
particular conditioning design.

## Artifacts

The local `artifacts/phase2` directory contains the pinned environment,
2025 selection forecasts, the frozen configuration, per-run Parquet
forecasts and execution metadata, paired statistical scores, representation
and layer audits, text translations, and publication figures. The
[experimental protocol](../docs/ZERO_SHOT_EXPERIMENTS.md) gives reproduction
commands. The [compute report](PHASE_2_COMPUTE_BENCHMARK.md) summarizes
measured resource use.

Verification covered **72 frozen model-by-lead cells**, 17 figures and
19 automated tests. The artifact manifest lists local paths and file
checksums. Phase 1's three Parquet checksums were reverified.
