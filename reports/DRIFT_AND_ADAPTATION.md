# Drift and adaptation

## Released feedback

The winning error-only forecast, G08, used a 0.99 observation decay and temperature
of 8. Rolling MAE and RMSE, faster decays, regime-specific error baselines and fixed
share were evaluated in 2025 before selection. The review counts only errors that
became available under the ID-AEP publication schedule. Forecast feedback therefore
arrives in delayed batches and the error policy often holds its weights between
issues. The 2026 archive’s forecast-to-feedback delay ranged from **25.0 to
48.25 hours** with a median of **36.5 hours**.

| Forecast | Matched MAE | Probe MAE | Archive MAE |
|---|---:|---:|---:|
| Auction | 34.27 | 32.90 | 37.15 |
| Fixed retrieval | 33.40 | 33.62 | 37.34 |
| Static optimized | 33.43 | 35.38 | 38.63 |
| Error-only G08 | 33.14 | 33.10 | 36.93 |
| Full G14 | 33.27 | 34.35 | 37.47 |
| G14 quarterly refit | 33.52 | 33.96 | 37.31 |
| Selected G16 | 33.27 | 34.35 | 37.47 |
| G16 forced active | 33.27 | 34.22 | 37.41 |

G08 gained **0.41 €/MWh** over fixed retrieval in the 3,297-product archive,
with 95% block interval **[−0.63, −0.20]** for the MAE difference and adjusted p
**0.007**. Its point advantage against auction on this archive was **0.22**, with
an interval of **[−0.62, +0.13]**. On the probe it beat G14 by **1.25** with
adjusted p **0.025**. The simpler delayed-error policy provides evidence of useful
adaptation versus the more elaborate fusion arms, with the auction result still
uncertain.

## Drift diagnostics

| Alarm channel | Onsets | G14 MAE in eight issues before | G14 MAE in eight issues after |
|---|---:|---:|---:|
| Market covariates | 17 | 38.14 | 34.40 |
| Mini representation | 15 | 43.21 | 36.58 |
| Expert predictions | 20 | 34.04 | 41.68 |
| Released auction errors | 25 | 44.63 | 34.67 |
| Analogue similarity and disagreement | 13 | 35.71 | 38.87 |

The selected G16 used the 2025 90th-percentile alarm thresholds and zero transfer.
The forced policy applied the largest tested transfer when error or retrieval alarms
were active. It improved archive MAE by approximately 0.06 versus G14. Alarm
windows can overlap, and observed movements include normal mean reversion. The
study establishes alerts and behavior diagnostics. It does not identify a causal
benefit from the drift response.

Quarterly gate refits use the dates 1 April, 1 July and 1 October. Each fit excludes
unreleased outcomes, while A06 and XGBoost expert parameters stay fixed. Their small
average gain on the archive coincided with worse performance on the matched sample.

## Weight stability and transition response

Across 3,297 issues, G08 made 52 dominant-branch changes and averaged a 0.0031 L1
weight change per issue. G14 made 583 dominant changes and averaged 0.2795. Its
effective expert count averaged 1.53. Retrieval received at least 10% weight on
44.6% of issues. The hard policy with hysteresis made 642 switches versus 750
for immediate hard selection. Its matched error was slightly higher.

Among 342 stable dominant-rule transitions, G14 moved at least 0.20 in weight L1
distance within 12 further issues on 325 transitions. The median for responding
transitions was the current issue. G15 responded for 285 transitions with a 5-hour
median. Hard selection without hysteresis responded for 296 with a 4.25-hour median.
G08 had no moves meeting this relatively large threshold inside those transition
windows, consistent with slow feedback-driven changes. The metric measures a policy
response speed and supplies no criterion for whether that direction was beneficial.

[Drift, transition and monthly performance figure](figures/phase5/drift-and-adaptation.png).
