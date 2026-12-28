# Phase 5B text and external information ablations

## Comparisons and evidence

| Question | Principal matched comparison | Input held in common |
|---|---|---|
| Language representation of weather levels | T04 vs T03L | Three rounded current weather measurements |
| Language representation of levels and revisions | T05 vs T03 | Six rounded current and preceding weather measurements |
| Incremental revision information within text | T05 vs T04 | Current values, native interface and event timing |
| Incremental economic interpretation | T06 vs T05 | The weather evidence and common native statement type |
| Incremental directional hypothesis | T07 vs T06 | The same weather evidence and economic interpretation |
| Retrieval as a native narrative | T08 vs B5 and T02 | Issue/target alignment and operationally available analogue evidence |
| Text response to unrelated input | T12 vs T02 | Current issue, calendar and delivery remain time-valid |
| Response to plausible but mismatched input | T13 vs T02 and T05 | An archived actual weather narrative at least seven days older, aligned to the current target |
| External information effect | T09, T10 and T11 | Intended comparison uses genuine historical notice availability and identical forecast targets |

The official native pathway consumes a temporal text statement. T03 and T03L send the matched values as numeric covariates at the same offset. These routes have different network inputs, encoding and missing-data behavior. T08 includes a weighted spread distribution, a local weather comparison and evidence quality, while B5 mixes numerical quantiles with A06. The comparison answers which implemented forecast performs better on the same issues. It cannot isolate text encoding independently of all modeling choices.

The numerical weather census provides a separate information test across all 32,840 eligible 2026 products. The weather levels and revisions increased MAE in that Ridge specification. This evidence is independent of the sparse native numeric input encoding.

## Weather representation and revision information

The factual levels narrative improved sample MAE relative to native numeric levels on the 48 matched monthly audit issues. The difference was −14.13 €/MWh (95% seven-day block interval −28.86 to −1.53, Holm-adjusted p=0.335). On 120 representative issues the revisions comparison was −8.48 (−18.24 to +0.60) versus native numeric covariates carrying the same six measurements. Those native numeric forecasts had high errors of their own.

The fitted numerical sensitivity model carrying the exact three weather measurements scored 33.34 €/MWh on the same 120 products where T04 scored 44.00. The MAE difference was +10.66 (+5.91 to +15.87). For the six-measurement comparison, T05 scored 53.66 versus 33.54 for the fitted numerical model, a difference of +20.12 (+12.76 to +28.66). The sensitivity models also condition on the known auction and calendar. The result offers no evidence of a general language advantage. The sparse native numerical configuration had the highest MAE in both matched representation comparisons.

Adding revision information inside a native narrative, T05 versus T04, increased MAE by 9.66 €/MWh (+5.13 to +14.82) on the 120 representative issues. T05 also raised MAE by 17.58 (+10.19 to +26.34) relative to native no text.

## Retrieval representation

On the 120 representative products, T08 scored 39.97 versus 34.16 €/MWh for B5 and 36.07 for T02. T08 minus B5 was +5.82 (+2.17 to +10.18), and T08 minus T02 was +3.90 (+1.21 to +7.09). The selected 25% correction from 2025 increased 2026 MAE relative to the frozen day-ahead forecast by 0.90 (+0.17 to +1.77).

## Text controls

The calendar-only control T12 had MAE of 35.46 and differed from T02 by −0.62 €/MWh (−1.80 to +0.58). The time-valid mismatched weather control T13 had MAE of 56.28 and differed from T02 by +20.20 (+10.82 to +30.57). T05 beat T13 by 2.62 in sample MAE with an interval of −12.65 to +7.68. These controls show that a large model response to a weather narrative does not identify a useful issue-specific signal.

## External news

T09 genuine external news, T10 structured news features, and T11 weather plus news were coverage-limited. None of the six verified 2023 operational events overlapped a sampled target. Six validation and 61 retrospective briefs had recent editorial context. The prospective collector preserves new notice versions for later matched testing. This phase cannot estimate an independent news effect or operational-disruption improvement.

## Reproducible outputs

- [Matched MAE differences and intervals](../results/phase5b/paired.csv)
- [Point and probabilistic scores by split and cohort](../results/phase5b/scores.csv)
- [Numerical weather census contrasts](../results/phase5b/weather-ablation-paired.csv)
- [Historical news coverage](../results/phase5b/news-coverage.csv) and [source audit](../docs/NEWS_SOURCE_AUDIT.md)
- [Representative and enriched sample distributions](../results/phase5b/sample-representativeness.csv)
