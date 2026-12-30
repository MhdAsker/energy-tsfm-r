# Phase 9 · ECS-12 narrative engineering

The study materialized all 1,152 DE-LU quarter-hour ID-AEP products on 12 purposively selected 2026 event days and evaluated two distinct issue clocks. The primary D1 forecast uses the prior Berlin day at 18:00. H60 uses a rolling one-hour clock with the D1 text held fixed. The 2027 independent study and its reference models were preserved.

On D1, comparative trend text had the lowest observed MAE, **45.50 €/MWh**, compared with **54.22** for native no text and **49.37** for the frozen weather-conditioned German adapter. On auction-eligible H60, the exploratory balanced brief plus retrieval had the lowest observed MAE, **29.62**. Frozen numerical retrieval scored **29.76**, and the auction scored **30.98**. The lowest observed error in a search across content and format arms is a retrospective ranking.

## Coverage and fixed references

| Input or forecast cohort | D1 | H60 |
|---|---:|---:|
| Requested products and matched realized ID-AEP | 1,152 | 1,152 |
| Issue-eligible auctions | 0 | 1,104 |
| Direct-price native forecasts | 1,152 | 48 |
| Four-site current numerical weather vintages | 1,152 | 1,152 |
| Comparable same-hour preceding IFS vintage | 680 | 840 |
| Eligible optional load, plant, renewable or transmission vintage rows | 0 | 0 |

The source registry contains 25 previous-day clock-eligible records and 53 structured facts. Source clocks are reconstructed and no original historical version is independently verified. Nine days support the reconstructed news contrast. The stronger reconstructed tier has 14 records and supports a non-weather contrast on two days. The one exact forecast-time window is on N07 and describes European eclipse-related generation change.

| ID | D1 reference | H60 reference |
|---|---|---|
| B01 | Auction unavailable by issue | Issue-eligible day-ahead point |
| B02 | Frozen native Chronos, direct ID-AEP | Frozen native Chronos on spread or direct price according to the anchor |
| B03 | Frozen German D1 numerical adapter | Frozen German A06 adapter |
| B04 | B03 already includes numerical weather | Reproduced Phase 6 four-site weather Ridge with 4,691 pre-2026 matured targets |
| B05 | Fixed historical hour-profile retrieval | Frozen Phase 5A direct numerical retrieval |
| B06 | Best applicable earlier D1 reference, B03 | Frozen Phase 5A B8 |

The D1 aliases identify one model and one set of predictions. No H60-adapted model was relabelled as a D1 forecast. The two clocks are scored separately. All primary inferences aggregate matched loss differences by event day before day-level bootstrap and sign-flip testing.

## Forecast metrics

The primary D1 denominator is 1,152. The common H60 benchmark uses 1,104 auction-eligible products. The 48 additional H60 products use direct pricing. On those 48, native no text scored 41.36 and compact text 32.14. Across all 1,152 H60 forecasts these MAEs were 32.65 and 33.74. The auction and frozen auction-dependent methods have no forecasts on the fallback cohort.

| Forecast | D1 MAE | D1 RMSE | H60 MAE | H60 RMSE |
|---|---:|---:|---:|---:|
| B01 · Day-ahead auction | — | — | 30.98 | 45.17 |
| B02 · Native no text | 54.22 | 79.66 | 32.27 | 46.00 |
| B03 · German numerical adapter | 49.37 | 67.89 | 33.27 | 46.72 |
| B04 · Numerical weather reference | 49.37 | 67.89 | 31.88 | 46.63 |
| B05 · Fixed numerical retrieval | 69.43 | 96.60 | 29.76 | 44.08 |
| B06 · Frozen reference | 49.37 | 67.89 | 30.61 | 44.14 |
| T01 · Compact facts | 46.49 | 69.25 | 33.80 | 47.35 |
| T02 · Analyst prose | 46.62 | 69.30 | 33.52 | 46.97 |
| T03 · Comparative trends | **45.50** | **64.92** | 32.05 | 45.66 |
| T04 · Temporal conditioning | 46.93 | 69.50 | 33.49 | 46.93 |
| T05 · Economic mechanism | 46.53 | 69.01 | 33.60 | 47.02 |
| T06 · Regime context | 47.36 | 70.14 | 33.51 | 46.77 |
| T07 · Balanced uncertainty | 47.60 | 70.43 | 33.42 | 46.98 |
| T08 · Structured fact rows | 48.72 | 73.02 | 34.76 | 48.13 |
| T09 · Evidence-constrained guidance | 47.43 | 69.88 | 33.83 | 47.23 |
| T10 · Counterarguments | 46.59 | 69.87 | 33.52 | 47.20 |
| T11 · Qualified retrieval narrative | 48.70 | 68.97 | 30.25 | 44.69 |
| T12 · Minimal selective facts | 51.67 | 77.88 | 35.78 | 48.90 |
| T07 + retrieval · Exploratory content cell | 48.16 | 68.71 | **29.62** | 44.31 |

T01–T10 and T12 in the main rows contain weather and news. T11 also contains retrieval. All units in the table are €/MWh. D1 T03 had a signed bias of +0.46. Against native no text, extreme-price MAE at ID-AEP of at least €200/MWh fell from 99.99 to 73.67 on 238 products and ramp MAE from 19.14 to 18.91. Negative-price recall fell from 16.8% to 7.4% on 95 negative products. H60 T07 plus retrieval had +0.15 signed bias, 63.7% directional accuracy, 63.2% negative-price recall, extreme-price MAE of 48.49 on 230 high-price products, and 19.25 ramp MAE. Compared with T07 plus retrieval, H60 fixed numerical retrieval had a lower RMSE, extreme-price MAE and mean pinball loss.

The registered run executed 66 distinct forecast arms, including the 12 strategy families, across both clocks and scored 171,312 forecast rows with zero native inference failures. News-only T01 abstained to the same native no-text forecasts on 288 products per clock. Its stronger-tier news-only version abstained on 960 per clock. The complete tables include signed bias, direction, negative and extreme cases, ramps, quantile scores, coverage, abstentions, and per-event metrics. [Forecast metrics](../results/phase9/strategy_comparison.csv) · [Day-level metrics](../results/phase9/event_level_metrics.csv) · [Registration](../results/phase9/registration.json)

## Predeclared contrasts

Negative differences favor the first arm. The intervals are nominal 95% event-day bootstrap intervals in €/MWh. Adjusted p-values come from a separate six-contrast Holm family and exact event-day sign-flip test for each forecast clock.

| Contrast | D1 Δ MAE [95% interval] | D1 adjusted p | H60 Δ MAE [95% interval] | H60 adjusted p |
|---|---:|---:|---:|---:|
| Compact facts vs native no text | −7.72 [−21.36, +0.05] | 0.789 | +1.54 [−0.46, +4.15] | 1.000 |
| Analyst prose vs compact facts | +0.12 [−1.81, +2.51] | 1.000 | −0.28 [−1.53, +0.74] | 1.000 |
| Minimal vs full compact facts | +5.17 [−1.16, +16.69] | 1.000 | +1.97 [−0.55, +5.87] | 1.000 |
| Combined facts vs weather-only text | −6.79 [−20.80, +0.53] | 1.000 | −1.27 [−5.29, +1.35] | 1.000 |
| Retrieval as text vs matched numerical quantiles | −21.97 [−40.09, −4.57] | 0.284 | −4.92 [−14.63, +1.02] | 1.000 |
| Numerical control plus news increment vs numerical control | +5.98 [−0.85, +18.32] | 1.000 | +2.78 [−0.17, +7.73] | 1.000 |

The identical-information retrieval contrast isolates the same released neighbors, weights and six-hour quantiles. Its MAEs were 47.40 with text and 69.37 with the numerical quantiles on D1, and 29.98 and 34.89 on H60. The D1 nominal interval excludes zero, but the adjusted p-value is 0.284. H60 frozen B05 uses the original numerical recipe and scored 29.76. The equal-information comparison tests a specific direct use of six-hour quantiles, so the outcome does not establish a general advantage for retrieval as text. [Paired comparisons](../results/phase9/paired_comparisons.csv)

## Research conclusions

1. **Best in sample.** Trend-driven T03 was the leading D1 representation. Its exploratory change versus B02 was −8.72 [−23.49, +0.80]. T11 was the strongest H60 method in the main strategy table and the balanced T07 plus retrieval cell ranked first when all content sets were included. The latter changed MAE by −2.65 [−5.84, +0.59] versus native no text and by −0.14 in point estimate versus frozen numerical retrieval.
2. **Repeated degradation.** Combined H60 guidance T09 deteriorated on 10 of 12 dates. Minimal T12, structured T08 and counterarguments T10 each deteriorated on nine. Their exploratory mean increases versus native were +1.56, +3.51, +2.49 and +1.25 respectively. Reordering the same facts also raised H60 MAE by +6.95 versus prose on the full cohort. [Event results](EVENT_LEVEL_ANALYSIS.md)
3. **Incremental news.** Adding news to weather text sometimes helped, particularly on D1. Adding the corresponding news increment to the numerical weather and retrieval control raised MAE by 7.97 at D1 and 3.70 at H60 across the nine covered dates. Both intervals crossed zero. [News ablations](NEWS_INFORMATION_VALUE.md)
4. **Timing.** The exact eclipse marker modestly concentrated D1 displacement, but error rose inside the window. The full D1 temporal brief shifted forecasts by 18.71 on average inside and 8.17 outside and increased in-window MAE by 5.02. H60 showed small movements and the isolated marker again raised in-window error. The one European window cannot establish correct localization, event-size interpretation, or calibrated uncertainty for German prices. [Localization](TEMPORAL_LOCALIZATION_ANALYSIS.md)
5. **Economic interpretation.** T05 was within 0.09 MAE of the same facts as prose on both clocks. Its mean prediction rose by 1.66 at D1 and 0.43 at H60. Strong upward phrasing moved averages downward while the sign matched the instruction on about half the products. These effects give little evidence that economic prose improved accuracy. [Narrative bias](NARRATIVE_BIAS_ANALYSIS.md)
6. **More detail versus minimal.** The full compact brief beat minimal conditioning by 5.17 on D1 and 1.97 on H60 in mean MAE. Both intervals included zero. D1 minimal nevertheless beat no text on 11 of 12 dates and failed badly on N03. Retaining context and avoiding an isolated large error mattered more than a simple word-count ranking.
7. **Semantic robustness.** The average within-product standard deviation across equivalent-format variants was 5.16 at D1 and 4.00 at H60. Irrelevant text also moved forecasts materially. These controls demonstrate sensitivity to presentation, with limited evidence of stable semantic interpretation. [Format controls](NARRATIVE_BIAS_ANALYSIS.md)
8. **Defensible follow-up.** The strongest leads are timestamped changes in numerical weather, an exactly matched retrieval carrier, and a timed waypoint compared with a neutral unlocated waypoint. More verified original versions and more source-defined windows are needed to separate these mechanisms from event selection and prompt effects.
9. **Statistical limits.** None of the twelve registered clock-specific hypotheses reached a Holm-adjusted threshold of 0.05. Rankings, isolated intervals and the stronger two-day source subset remain exploratory. Twenty-five reconstructed source records, one exact European event window and twelve purposively selected dates limit what this study can conclude. The independent 2027 evaluation remains unscored.

![Event and strategy MAE differences within each clock](../results/phase9/figures/event-strategy-heatmap.png)

[Methodology](../docs/PHASE_9_RESEARCH_METHODOLOGY.md) · [Model card](../docs/PHASE_9_MODEL_CARD.md) · [Strategy taxonomy](TEXT_STEERING_TAXONOMY.md) · [Figures](../results/phase9/figures/) · [Aggregate results](../results/phase9/)
