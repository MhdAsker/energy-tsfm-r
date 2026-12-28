# Phase 3 results

The strongest 2026 adaptation on the 221 matched Phase 2 products was
**A06, the frozen Chronos-3 Mini energy-conditioned spread head**. Its
MAE was **33.85 EUR/MWh**, versus **34.97** for zero-shot Mini, **34.27**
for day-ahead, and **35.60** for spread XGBoost. The 3.20% observed
improvement versus zero-shot Mini and 1.22% versus day-ahead were
uncertain. On the full 32,840-product census, day-ahead achieved
**36.81 EUR/MWh**, ahead of A06 at **38.13** and the 2025-selected
A10 at **38.31**. The hypothesis of a dependable day-ahead improvement
was not supported.

## Matched 2026 comparison

MAE, RMSE and WIS are in EUR/MWh. The last column is a 95% seven-day
moving-block interval for each core external head's MAE minus
day-ahead. For LoRA it is relative to the exact untuned Chronos-2 path.
HAC tests with Holm adjustment are in `paired.csv`. The table includes
adaptation fit time and excludes feature-cache preparation.

| Model | MAE | RMSE | WIS | Adapted parameters | Final fit | 95% block CI for MAE difference |
|---|---:|---:|---:|---:|---:|---|
| A00 Day-ahead | 34.27 | 85.33 | — | 0 | — | — |
| A01 XGBoost spread | 35.60 | 85.91 | — | — | Phase 2 | — |
| LightGBM spread | 37.02 | 98.11 | — | — | Full pre-2026 | — |
| Prior adaptive archive | 34.92 | 92.04 | — | — | Archived | — |
| A02 Chronos-2 F4 zero-shot | 39.20 | 86.72 | 31.31 | 0 | — | — |
| A02_path Chronos-2 matched LoRA control | 38.32 | 87.62 | 27.20 | 0 | — | — |
| A03 Mini F2 zero-shot | 34.97 | 84.48 | 23.85 | 0 | — | — |
| A04 Linear | 35.20 | 86.29 | 25.30 | 3,605 | 0.79 s | [0.02, 1.85] |
| A05 Nonlinear latent | 34.47 | 86.13 | 23.95 | 38,731 | 1.24 s | [−0.68, 1.10] |
| A06 Energy-conditioned | 33.85 | 88.88 | 23.83 | 42,855 | 1.30 s | [−2.17, 1.36] |
| A07 Residual latent | 36.80 | 88.74 | 25.71 | 42,855 | 2.83 s | [0.44, 4.69] |
| A07_output Quantile calibration | 34.95 | 85.80 | 23.63 | 5,401 | 8.36 s | — |
| A08 Chronos-2 LoRA | 38.03 | 87.47 | 26.64 | 1,179,648 | 29.67 s | [−0.52, −0.08] |
| A10 Regime-conditioned | 34.04 | 88.91 | 23.76 | 43,111 | 1.32 s | [−2.14, 1.57] |

A06 improved matched MAE by 4.91% versus spread XGBoost, 8.55% versus
LightGBM, and 3.05% versus the archived adaptive mixture of experts.
The adjusted matched tests support no superiority claim. Its matched
RMSE was higher than day-ahead and zero-shot Mini, indicating larger
errors on some deliveries despite lower average absolute error.
On the census the A06 minus day-ahead MAE difference was +1.32 with
block interval [+0.85, +1.77]. The A06 minus XGBoost difference was
−2.51 with interval [−4.98, −0.37] and adjusted HAC p ≈ 0.050 within
the exploratory census family. In the validation-selected census family,
A10 also underperformed day-ahead and its comparison with XGBoost
had adjusted p ≈ 0.071.

## Adaptation and calibration findings

Mini was selected using Phase 2's stronger frozen results, repeatable
public 512-dimensional context representation and measured CPU cost.
Its native forecasting head remained frozen. The best external head
trained 42,855 parameters, 0.0922% of its combined model. The least
expensive linear adaptation gave no aggregate advantage over zero-shot.
Adding verified market inputs improved A06 over the latent-only A05
by 0.62 EUR/MWh on the matched replay. The controlled direct-to-spread
comparison improved far more, from 47.55 to 33.85.

The 2025-selected A10 added regime scores at the cost of 256 trainable
weights and a 0.19 EUR/MWh higher matched MAE than A06. Its WIS was
0.07 lower and census MAE 0.19 higher. We found no robust extra value
from these preliminary regime transforms. Multi-task adaptation was
infeasible without audited auxiliary forecast/realization vintages
for physically distinct energy targets. Partial/full tuning was
excluded from this CPU budget.

The LoRA rank sweep trained 294,912, 589,824 and 1,179,648 parameters
at ranks 4, 8 and 16. The 2025 MAE separation was around 0.01 EUR/MWh.
The rank-16 pilot improved its same-input frozen control by
0.29 EUR/MWh, or 0.76%, and WIS improved from 27.20 to 26.64.
The matched HAC p-value did not survive Holm adjustment. A07's
representation-based residual correction worsened the point forecast
of its fixed prior, while A07_output's simpler output calibration
improved that prior. The results are separate from Chronos-3 native
fine-tuning.

On the matched replay A06's nominal 90% interval covered 89.1% and
averaged 118.34 EUR/MWh wide, versus 94.1% and 172.28 for zero-shot
Mini. The matched 80% interval covered 77.8%. A06 census 90%
coverage fell to 83.8% with width 117.71. The WIS-favorable
tabular control achieved 93.7% matched 90% coverage and WIS 22.24.
A06's matched negative-price F1 was 0.588 versus 0.563 for zero-shot
Mini and 0.645 for day-ahead. A06 spread-sign accuracy was 57.0%,
against 52.5% for zero-shot Mini and 59.3% for spread XGBoost.

## Sample efficiency and representation evidence

One month of matured examples was enough to fit a competitive head in
the validation sample. At one month A06 MAE was 30.87 compared with
33.57 for XGBoost. At six months XGBoost led 29.72 to 31.51.
Additional windows generally improved WIS and produced mixed MAE
changes. The results do not identify a universal minimum training
history. The complete development corpus had 65,596 rows and the
final pre-2026 refit had 99,176. On matched 2026 data the pretrained
energy head was 1.48 EUR/MWh better than the same initialized-from-scratch
frozen architecture in observed MAE, but that difference did not
survive adjustment. The tabular control had the strongest WIS.

## Extreme events and Phase 4 candidate

High wind-speed and high negative-price-risk subsets had lower A06
MAE than zero-shot Mini. High trailing volatility and the realized
upper tail deteriorated. At 2026-06-23 20:00 UTC, the validation-selected
A10 forecast 416.45 against realized ID-AEP of 1,508.46. Zero-shot
Mini predicted 473.50 and the day-ahead price was 462.55. A more favorable
A10 example at 2026-12-08 11:00 UTC reduced absolute error versus
zero-shot Mini by 64.73 EUR/MWh. The tail faults motivate stronger
scarcity context and calibrated tails when eligible data exists.

Carry forward **A06 as the simpler exploratory adaptation candidate**
alongside the frozen 2025 selection A10 and strong conventional controls.
This recommendation uses the retrospective evidence. Keep it separate
from the frozen primary 2026 evaluation. The retrieval interfaces expose
the 512-dimensional pooled frozen history, the fitted market projection,
uncertainty and release-timed residuals. Use basic standardized market
summaries as a parallel representation because a robust pretraining
advantage remains unestablished. The 2027 evaluation remains prospective.

## Verification

The local Phase 3 artifacts contain 31 matched forecast configurations,
the census, fold-fitted adapter packages and 14 figures covering learning
curves, calibration, regime scores, attribution and case studies. The
pinned encoder and both packaged heads replayed saved
quantiles within 0.00007 EUR/MWh. There were 24 passing tests and one
CUDA-only skip. The two Chronos families were evaluated through their
installed official interfaces. Timing separation and package sizes are
in [parameter efficiency](PARAMETER_EFFICIENCY.md), [sample efficiency](SAMPLE_EFFICIENCY.md)
and [ablations](ABLATION_RESULTS.md).
