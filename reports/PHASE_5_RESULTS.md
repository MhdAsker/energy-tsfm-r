# Energy-TSFM-R Phase 5 results

The **25-parameter hybrid regime gate G10** won the 2025 validation at **29.40 €/MWh**,
only **0.03** ahead of the static optimized ensemble. In the 221-product 2026 replay it
scored **33.32**, compared with **34.27** for day-ahead, **33.40** for fixed retrieval and
**32.56** for equal weights. On the 618-product probe G10 scored **34.56**, behind
day-ahead at **32.90**. The full adaptive gate G14 scored **33.27** and **34.35** in the
two samples. The evidence supports continued comparison of the simpler gates, with
day-ahead as the external benchmark.

## Chronological design

The signal generation archive contains 9,449 issue rows from 2024 through 2026. Warm-up
uses the earlier archive to estimate market-state and monitoring references. Gate training
uses 1,456 matured observations from July–December 2024. The 2025 selection has 3,235
origins and the frozen pre-2026 refit has 4,698, including a few end-2024 observations
that matured after the 2025 validation boundary and before the final cutoff.

Three 2026 views use the same locked policies. The 221 matched products preserve the
earlier experiments and archived comparisons. The 618-product systematic probe overlaps
it on four products. The 3,297-issue archive replay includes both and provides a denser
same-year assessment. This is a retrospective evaluation of an already inspected year.
The 2027 year remains reserved for independent confirmation.

The scale and threshold references use issue-visible inputs. The A06 and XGBoost
forecast inputs come from dated, prior-only fits. The verification reconstructs
saved Phase 3 XGBoost and Phase 4 fixed retrieval inputs on identical deliveries.
Error-driven weights receive labels through the Berlin D+2 feedback clock. The
standalone R15 comparison retains the Phase 4 learned metric; its fit overlaps the
Phase 5 gate-development period, so it has no gate weight.

## Main forecasts

MAE is in €/MWh. The final column is the seven-quantile WIS on the 221 matched products.
The full metric table includes bias, RMSE, directional accuracy, negative-price
classification and extreme-price error.

| Arm | Forecast | Matched MAE, n=221 | Probe MAE, n=618 | Archive MAE, n=3,297 | Matched WIS |
|---|---|---:|---:|---:|---:|
| G00 | Day-ahead | 34.27 | 32.90 | 37.15 | 23.76 |
| G01 | Spread XGBoost | 35.60 | 38.09 | 41.12 | 24.96 |
| G02 | Zero-shot Mini A03 | 34.97 | — | — | 23.85 |
| G03 | Adapted A06 | 33.85 | 35.11 | 38.52 | 23.83 |
| G04 | Phase 4 fixed retrieval | 33.40 | 33.62 | 37.34 | 22.51 |
| G05 | Dual retrieval | — | — | — | — |
| G06 | Equal-weight ensemble | 32.56 | 33.55 | 37.11 | 21.78 |
| G07 | Static optimized ensemble | 33.43 | 35.38 | 38.63 | 22.35 |
| G08 | Error-only adaptive weights | 33.14 | 33.10 | 36.93 | 21.69 |
| G09 | Fundamental-only gate | 34.66 | 36.90 | 40.01 | 23.85 |
| G10 | Hybrid regime-only gate | 33.32 | 34.56 | 38.15 | 22.73 |
| G11 | Regime-aware retrieval with fixed blend | 33.27 | 33.78 | 37.34 | 21.14 |
| G12 | Retrieval-confidence gate | 33.53 | 33.64 | 37.32 | 21.93 |
| G13 | Regime and confidence gate | 33.77 | 34.26 | 38.00 | 22.08 |
| G14 | Full adaptive fusion | 33.27 | 34.35 | 37.47 | 21.52 |
| G15 | Hard adaptive selection | 33.72 | 34.95 | 37.85 | 21.49 |
| G16 | Selected drift response | 33.27 | 34.35 | 37.47 | 21.52 |
| G17 | Previous adaptive-switching archive | 34.92 | — | — | — |
| G18 | Ex-post expert oracle, diagnostic | 24.79 | 25.73 | 29.28 | — |
| Other | Frozen Phase 4 R15 | 36.39 | 32.70 | 37.23 | 21.94 |

G02 and G17 use their exact archived matched predictions. The cached spread-path
zero-shot control provides a broader comparison with a different context specification.
The G17 comparison uses the archived `Retrained_adaptive` predictions from the
predecessor Phase 7 study. Their targets, issues and deliveries are synchronized,
and provenance is retained from Phase 2. The predecessor’s complete training-time
input vintages were not independently rebuilt in this phase.
The earlier ridge and LightGBM controls had matched MAE of 37.38 and 37.02.

## Paired effects

Negative differences favor the first arm. The intervals are 95% seven-day block intervals.
HAC inference uses daily loss differences, with Holm correction by sample and comparator.

| Sample and comparison | MAE difference | 95% interval | Holm p |
|---|---:|---:|---:|
| Matched, G10 minus day-ahead | −0.95 | [−3.17, +1.40] | 1.000 |
| Matched, G10 minus XGBoost | −2.28 | [−4.02, −0.67] | 0.455 |
| Matched, G10 minus fixed retrieval | −0.08 | [−1.83, +1.66] | 1.000 |
| Matched, G10 minus static optimized | −0.11 | [−0.62, +0.35] | 1.000 |
| Matched, G10 minus prior switching | −1.60 | [−3.45, +0.05] | 1.000 |
| Matched, G14 minus day-ahead | −1.00 | [−2.84, +0.73] | 1.000 |
| Matched, G14 minus fixed retrieval | −0.13 | [−1.57, +1.14] | 1.000 |
| Matched, G14 minus static optimized | −0.16 | [−1.71, +1.37] | 1.000 |
| Probe, G10 minus day-ahead | +1.66 | [+0.14, +3.17] | 0.483 |
| Probe, G10 minus XGBoost | −3.53 | [−5.61, −1.81] | 0.018 |
| Probe, G14 minus day-ahead | +1.44 | [+0.39, +2.43] | 0.224 |

The matched G14 reduction against the auction is 2.92% before uncertainty. The probe
reverses the direction. Full adaptive fusion therefore has no dependable advantage
against day-ahead or fixed retrieval across the tested samples. The strongest evidence
against a conventional model is G10 versus spread XGBoost on the probe. G14’s point result
against the predecessor is favorable on the 221 products, with adjusted p of 1.000.

## What adaptation added

Hybrid regime probabilities had the lowest validation MAE among the regime-only gates.
The filtered HMM and market GMM were close. The G14 choice used economic rule scores,
while G13 selected the market GMM. The regime-aware retrieval route used a hybrid-state
distance. Its half blend gained 0.13 against fixed retrieval on the matched products
and lost 0.15 on the probe. The corresponding WIS was 21.14 versus 22.51 on the matched
products. Evidence for consistently better analogue selection is mixed.

G10’s average 2026 weights were **63.2% XGBoost**, **14.7% retrieval**, **12.0% auction**
and **10.0% A06**. G14 instead allocated **40.1% to A06**, **24.2% to retrieval**,
**22.0% to XGBoost** and **13.7% to auction**. Those weights describe actual usage.
Joint removal of individual
information sources gives the separate marginal comparisons. On the 3,297 issues,
raw analogue forecasts that hurt versus A06 received an average G14 retrieval weight of
24.43%, compared with 24.07% for helpful ones. The full gate therefore did not reliably
identify harmful retrieval. On the matched products, nearest distance had Spearman ρ
of 0.010 and disagreement ρ of 0.047 against analogue usefulness.

G08 used the 0.99 observed-error decay and a temperature of 8. It beat the static optimized
ensemble on all three 2026 views and was the strongest listed deployable arm on the 3,297-issue
archive at 36.93. Its 618-product MAE of 33.10 still trailed the auction’s 32.90.
Soft G14 beat hard G15 in all three views. Hysteresis cut dominant switches from 750 to
642 across the archive and increased responding hard-policy median delay from 4.25 to
5.0 hours. G14 responded within the defined horizon on 325 of 342 stable transitions.
Its median response among those transitions occurred on the transition issue.

The selected drift response transferred zero forecast weight. Forcing a transfer produced
an explicit stress comparison without establishing a performance benefit. Quarterly gate
refitting improved the broader replay from 37.47 to 37.31 and the probe from 34.35 to
33.96, while matched MAE increased from 33.27 to 33.52. The extra conditioning and
retraining complexity therefore have no consistent advantage.

The matched oracle MAE of 24.79 left an **8.48 €/MWh gap** to G14. The oracle uses the
realized target to select one available expert from the four observed forecast branches.
The gap describes the limits of the current selection system and is not a forecast gain.

## Probabilistic fusion and documents

On the matched products, G14 quantile blending scored **21.52 WIS**, with **91.9%** coverage
and **129.16 €/MWh** width for the 90% interval. The distribution mixture scored **21.81**,
with **90.5%** coverage and **131.22** width. The 2025 calibrated width challenger scored
**21.31** and **91.0%** coverage. In the probe, G14 nominal 90% coverage was **84.5%** and the
calibrator increased it to **87.2%**. These coverage improvements use the same G14 points.

The document branch is data-limited. Available publications are included in replay evidence.
Phase 4’s source corpus has no covered 2024 or 2025 origins for fitting a valid text forecast.
G05 therefore remains unavailable and the no-document ablation has the same output as G14.
[Phase 4 corpus audit](DOCUMENT_CORPUS_AUDIT.md).

## Phase 6 handoff

Retain **G10 as the validation-locked adaptive candidate**, with **day-ahead, G04, G06 and
G08** as the principal comparators. Keep G14 as the prespecified complexity comparison.
Its additional signals and weights are useful for investigating conditional failures, but
the current evidence does not justify replacing the simpler candidates. No 2026 result
should be used as independent prospective confirmation.

The two completed scoring runs produced identical score file digests. Saved G10 weights
and quantile validity were checked on the replay. The full test suite passed 34 tests
with one CUDA-dependent test skipped. Training, gate parameters, timing, masks, expert
evidence and issued forecasts are stored in `artifacts/phase5/`. See the
[final model card](../docs/FINAL_MODEL_CARD.md),
[ablation results](ADAPTIVE_FUSION_ABLATIONS.md), [regime analysis](REGIME_ANALYSIS.md),
[drift and adaptation](DRIFT_AND_ADAPTATION.md) and
[forecast and regime figures](figures/phase5/forecast-and-regime-summary.png).
