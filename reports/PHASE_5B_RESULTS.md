# Phase 5B results

Keep the Phase 5A model for forecasting and retain native text steering as a separate research experiment. The validation-selected analogue-text correction raised retrospective MAE by 0.90 €/MWh on 120 matched products, with a 95% seven-day block interval of +0.17 to +1.77 and Holm-adjusted p=0.236. All 2026 results below are exploratory retrospective evidence. The 2027 prospective period remains available for confirmatory testing.

## Data and coverage

The verified ECMWF IFS archive contained 162,240 hourly site-run rows, 338 initialized cycles, and four sites. It covered all 32,840 eligible 2026 products in the Phase 5A evaluation. The numerical weather audit found 17,520 products with overlapping, same-valid-hour weather vintages, 5,248 with rapid wind revisions and 2,480 with rapid solar revisions. The study treats archive differences as changes in forecast expectations. The 72-hour sampling cadence, single-model field, and lack of an issue-time load forecast limit interpretation of renewable ramps, uncertainty and residual load.

The retrospective corpus contains 24 genuine timestamped documents verified from the earlier project archive. Six distinct 2023 Webware notices concerned generation availability at Rostock and 18 SMARD records were editorial. Three prospective adapters captured 23 SMARD headline versions, 40 Webware versions and 40 public DWD CAP versions on 26 December 2026. The capture included zero German Webware events on the two monitored index pages. The recorded CAP parameters preserve the publisher’s units. A separate polling command can extend the version ledger. No scheduled process was required for the historical experiment. [Source audit](../docs/NEWS_SOURCE_AUDIT.md)

The native study generated 264 verified historical briefs across 24 development, 88 validation, and 152 retrospective products. There were 120 representative and 32 enriched 2026 issues. The representative draw used local-month and delivery-time strata. Enriched draws added cases with issue-time evidence of strong wind or solar revisions, wind-turn/front-like signals, or day-ahead price tails. Actual-price extremes are evaluated after release. The archive had no operational event overlapping a sampled delivery. Sections for residual-load transitions and genuine operational disruptions require verifiable inputs.

The 120 representative issues span all 12 months and 107 issue days. The sample’s median day-ahead price was €122.59/MWh versus €125.13/MWh in the eligible census. Weekends account for 27.5% versus 28.6%. Verified revisions account for 49.2% versus 53.3%, rapid wind for 14.2% versus 16.0%, and rapid solar for 4.2% versus 7.6%. Event-enriched observations are reported separately and the unweighted representative estimate describes the sampled products. [Representativeness audit](../results/phase5b/sample-representativeness.csv)

## Full 2026 numerical weather audit

| Ridge input | 2025 validation MAE | 2026 MAE | 2026 RMSE | 2026 mean bias |
|---|---:|---:|---:|---:|
| Known day-ahead and calendar | 32.00 | 36.87 | 149.27 | −6.15 |
| Plus weather levels | 34.93 | 37.98 | 149.08 | −4.66 |
| Plus same-valid-hour archived revisions | 36.38 | 38.92 | 149.73 | −5.92 |

All price units are €/MWh. The 2025 and 2026 denominators were 3,235 and 32,840 respectively. Weather levels increased 2026 MAE by 1.12 with a 95% seven-day block interval of 0.74 to 1.51. Adding revisions increased MAE by 0.93 (0.57 to 1.30). Among verified revisions the increment was 1.86 (1.21 to 2.50). It was 2.28 (1.04 to 3.39) during rapid wind revisions and 1.75 (0.69 to 2.94) during rapid solar revisions. These effects describe this compact linear specification and this vintage archive. [Census ablation estimates](../results/phase5b/weather-ablation-paired.csv)

A sensitivity fit restricted the weather inputs to the same locations, vintages and numeric rounding as the native narratives. It yielded 2026 MAE of 37.08 with three absolute measurements and 37.15 with the six matched vintage measurements. The market-only reference was 36.87. [Census scores](../results/phase5b/weather-ablation-scores.csv)

![One verified archived wind revision](figures/phase5b/archived-wind-revision.png)

## 2025 validation and retrospective lock

The 64 representative validation issues gave a day-ahead MAE of 25.06, no-text Chronos MAE of 26.19, and fixed numerical retrieval MAE of 23.62 €/MWh. Retrieval-to-text at 25.57 and factual weather at 30.28 were the strongest native text challengers by validation MAE. Calendar-only control scored 25.18. Validation selected a fixed weight of 0.25 on `T08 − T02` added to the Phase 5A forecast. Its validation MAE was 24.85. The weight and promotion choices were saved before scoring 2026. [Validation lock](../results/phase5b/frozen.json)

## Retrospective forecast findings

| Forecast on the representative sample | Products | MAE (€/MWh) |
|---|---:|---:|
| Day-ahead and Phase 5A selected point baseline | 120 | 32.98 |
| Frozen delayed-error challenger B8 | 120 | 33.67 |
| Fixed numerical retrieval with A06 | 120 | 34.16 |
| Native Chronos-3 without text | 120 | 36.07 |
| Adapted foundation model A06 | 120 | 37.02 |
| Frozen XGBoost spread | 120 | 38.27 |
| Native analogue text | 120 | 39.97 |
| Strictly factual weather levels | 120 | 44.00 |
| Detailed weather revisions | 120 | 53.66 |
| Phase 5A plus validation-selected analogue-text correction | 120 | 33.88 |

T08 analogue text raised MAE by 5.82 €/MWh versus fixed numerical retrieval (95% seven-day interval +2.17 to +10.18, Holm-adjusted p=0.062) and 3.90 versus native no text (+1.21 to +7.09). It lost to day-ahead by 7.00 (+3.57 to +11.15). Among the 32 event-enriched products it lost to day-ahead by 4.66 (−0.26 to +9.55). In the pooled issue-observable wind and solar revision subsets, T08 minus day-ahead was +5.58 (+0.18 to +11.63, n=31) and +4.81 (+0.03 to +10.49, n=15), respectively. T08 reduced errors versus XGBoost on 36 realized spikes by 27.34 (−47.20 to −9.34, adjusted p=0.069). Day-ahead had lower error on those same products. [Paired results](../results/phase5b/paired.csv)

Detailed weather revisions worsened MAE relative to strictly factual levels by 9.66 €/MWh (+5.13 to +14.82). Factual text beat the sparse native numeric levels arm on the 48 matched audit issues, with adjusted p=0.335. The fitted numerical level and vintage controls were more accurate than their text counterparts. The study found no general language advantage. [Representation and news ablations](TEXT_AND_NEWS_ABLATIONS.md)

Strict factual levels were the best weather style on 48 issues matched across the weather narrative variants. Native analogue text was the strongest of the fully evaluated genuine text arms. Directional weather text overpredicted by 12.62 €/MWh on the matched audit and the additional directional wording shifted prices by −4.88 relative to economic wording (−18.74 to +3.29). That comparison does not establish a systematic incremental directional bias. The maximum absolute change was 266.07. [Narrative bias](NARRATIVE_BIAS_ANALYSIS.md)

T08 hit the spread direction on 47.5% of representative products, versus 45.8% for no text and 53.3% for fixed numerical retrieval. Its mean pinball loss was 15.76 €/MWh, versus 13.96 for no text, 11.70 for fixed numerical retrieval, and 11.81 for the Phase 5A benchmark. The nominal 90% interval covered 95.0% for T08, versus 93.3%, 85.8%, and 87.5% respectively. On the 33 representative realized extremes, T08 MAE was 64.77 versus 56.09 for day-ahead. [Point and probabilistic scores](../results/phase5b/scores.csv)

No verified operational notice overlapped an evaluated historical target, so the external news, structured news and weather-plus-news arms yield no predictive estimate. Among measured weather and market cohorts, there was no reproducible improvement over the frozen day-ahead reference. The isolated comparisons against XGBoost or factual revision text do not support regime-specific deployment.

![Matched native text and numerical forecast effects](figures/phase5b/matched-text-effects.png)

## Verification and reproducibility

The run uses native Chronos-3 Mini with its official text encoder. Forecast offsets place each statement on the intraday spread target at the selected quarter after the last released context observation. Text and numeric trials share issue, horizon and output target. Issue-time snapshots and post-release prices are stored separately. Native JSON statements and a flattened dashboard table link to exact briefs and source evidence. [Native methodology](../docs/TEXT_STEERING_METHODOLOGY.md), [Replay and news integrity](../docs/TEMPORAL_NEWS_INTEGRITY.md), [Market narration](../docs/MARKET_INTELLIGENCE_NARRATOR.md)

The study issued 2,328 native forecast computations across all stages, including 1,208 in the 2026 stage. The recorded batch-inference wall time was 28.7 minutes across the three stages, with batch size 12 and four CPU threads. In 2026 the measured batch time per product was 0.017 seconds without text, 0.79 for factual levels, 1.08 for revised weather, 1.29 for analogue text, and 1.49 for directional text. At the observed analogue-text throughput, a single pass over all 32,840 eligible products would take about 11.8 hours on this machine. This motivated the stratified native sample and the separate numerical census.

The local pinned text encoder snapshot occupied 1.21 GB. Paid translation and inference API charges were $0. The independent audit recreated 1,639 native statements and their target timing in about 0.21 seconds, or 0.13 ms per statement. This measures deterministic statement construction and audit overhead. Native embedding and forecasting are included in the separate batch timings. One development mismatched-text control lacked a preceding donor and used the native no-text fallback. All eligible native text inputs constructed valid statements. [Timing ledger](../results/phase5b/timings.csv), [verification ledger](../results/phase5b/verification.json)
