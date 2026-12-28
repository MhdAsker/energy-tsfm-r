# Phase 7 · Controlled event-based text steering

ECS-10 covers 960 German DE-LU ID-AEP products on ten purposively selected 2026 event days. Each product has a D1 forecast from 18:00 Berlin the previous day and an H60 forecast from 60 physical minutes before delivery. H60 reuses the same previous-day text. The 2027 evaluation period remains unscored.

**Compact facts improved native H60 forecasts by 3.99 €/MWh on the 920 auction-eligible products.** The 95% event-day interval was −11.63 to +0.55 €/MWh. Compact text scored 37.93, behind day-ahead at 36.63 and frozen B8 at 35.64. At D1, the pre-2026 German numerical adapter led the table at 57.36 versus 72.41 for native Chronos without text and 73.43 with compact facts. No primary text contrast survived Holm correction.

## Matched performance

| Forecast | D1 MAE, 960 products | H60 MAE, 920 auction-eligible products |
|---|---:|---:|
| Day-ahead | — | 36.63 |
| Chronos-3 Mini, no text | 72.41 | 41.92 |
| German numerical adapter | **57.36** | 38.64 (A06) |
| Frozen Chronos-2 LoRA A08 | — | 40.87 |
| XGBoost spread | — | 43.01 |
| Fixed Phase 5A blend B5 | — | 36.91 |
| Frozen Phase 5A ensemble B8 | — | **35.64** |
| Frozen Phase 5A direct retrieval | — | 36.23 |
| Same-neighbor numerical retrieval | 75.78 | 36.79 |
| Same-neighbor text retrieval | 77.54 | 39.65 |
| Compact facts | 73.43 | 37.93 |
| Factual prose | 75.92 | 38.92 |
| Detailed weather and fundamentals | 76.78 | 39.27 |
| Eligible weather revisions | 75.59 | 38.76 |
| Uncertainty-aware | 74.22 | 39.14 |
| Conditional economics | 74.87 | 38.79 |
| Explicit directional hypothesis | 80.08 | 39.34 |
| Equivalent paraphrase | 76.06 | 38.94 |
| Factual weather plus operational news | 78.02 | 41.24 |
| Numerical news control → plus news | 60.80 → 61.12 | 36.91 → 37.01 |

All MAEs are in €/MWh. Compact text improved on native Chronos on six of ten auction-eligible H60 event days. At D1 it improved on four of ten and raised pooled MAE by 1.01 (95% interval −6.32 to +8.81). The frozen B5 blend reduced A06 error by 1.73 on these H60 products (−3.01 to −0.60, nine of ten days). H60 B8 improved on day-ahead by 0.98 (−1.93 to −0.18, nominal sign-flip p = 0.049). These benchmark comparisons are exploratory. Day-ahead remains the selected prospective reference. [Matched benchmark contrasts](../results/phase7/benchmark-paired.csv)

**Retrieval.** With identical neighbors and numerical information, presenting the distribution as text instead of using it numerically raised MAE by 2.87 on the auction-eligible H60 products (95% interval −1.59 to +9.38). At D1 the increase was 1.76 (−38.81 to +32.58). On these cases, the numerical arm's H60 pinball loss was 13.38 versus 15.50 with text. The wider native text intervals covered 95.5% and the numerical analogue intervals covered 82.7% against a 90% target. [Paired contrast figure](../results/phase7/figures/paired-contrasts.svg)

**Accuracy and uncertainty.** Native D1 no-text 90% intervals covered 96.5% at an average width of 468.50 €/MWh. Compact text reduced the width to 319.38 and coverage to 88.2%, with practically unchanged pinball loss (23.40 versus 23.42). At H60, compact text narrowed the native width from 320.59 to 222.82 and improved pinball loss from 16.23 to 14.63. B8 reached 12.55 with 88.8% coverage and width 125.85. For 64 strictly negative H60 products, compact and day-ahead each detected 71.9%, same-neighbor text 87.5%, and B8 46.9%. On the 130 H60 products at or above 200 €/MWh, the respective high-price MAEs were 93.83, 93.12, 94.56, and 94.31. [Calibration and extremes](../results/phase7/metrics.csv)

**Evidence conditions.** Compact text helped strongly on the E09 storm day but increased error on E10's low-renewable day at both clocks. D1 kept a comparable prior four-site run for 312 products across six event briefings. H60 had 528 comparable prior-run products at issue, while the text recipe stayed frozen at the earlier cutoff. With an active D1 revision briefing, appending revisions moved the average D1 point forecast by 5.21 €/MWh in absolute terms and changed MAE by −0.55. The matching H60 change was −0.30 across the 576 products covered by those six briefings. The sample supports monitoring revisions and phrasing as separate interventions. [Event results](EVENT_CASE_STUDIES.md)

## Cohorts and references

| Forecast clock | Products | Native history and target | Matched reference |
|---|---:|---|---|
| D1 | 960 | 288 released quarters, direct ID-AEP, 288-step path | D1 German numerical adapter and same-neighbor analogue forecasts |
| H60, auction eligible | 920 | 288 released quarters, spread over day-ahead, 208-step path | Day-ahead, adapted A06, Chronos-2 LoRA A08, fixed B5 blend, frozen B8 ensemble, XGBoost spread and frozen numerical retrieval |
| H60, direct-price fallback | 40 | 288 released quarters, direct ID-AEP, 208-step path | Native text and no text, same-neighbor analogue forecasts |

The conservative canonical auction clock excludes every D1 anchor. The canonical panel also lacks a usable auction reference for the first four products of each event. No independently verified auction receipt was supplied. The D1 adapter uses frozen Chronos-3 Mini history embeddings, 16 PCA components, a Ridge head, calendar and latest released price features, and issue-eligible four-site weather. It fits on 34,848 matured training products and uses 34,656 pre-2026 validation products to calibrate quantiles. The validation point MAE was 39.58 €/MWh. The final head was refitted on both pre-2026 sets. A06 and A08 were reused at their original H60 clock.

## How the interventions isolate text effects

Compact, factual, longer, and paraphrase templates render the same structured evidence, including values, units, roles, and stated scope. Detailed text adds frozen four-site weather trends. Revision text adds current-minus-prior weather differences on the same valid hours where available. Uncertainty and economic arms add caveats and explicit conditional mechanisms. The directional arm adds a time-located qualitative hypothesis on E05 and E10. Other dates retain the economic text. Hypothetical bullish, bearish, weak, strong, and unlocated instructions are separate diagnostics.

Both analogue arms use 50 historical dates selected using the same issue-clock history shape, eligible release and nonoverlap checks, and distance weights. For H60 this pool is selected at the earliest issue for each eligible target basis and held fixed. Weighted quantiles of historical hourly outcomes are rounded to the same precision in both representations. The numerical arm uses the distribution directly. The text arm encodes it through native Chronos. The frozen Phase 5A retrieval benchmark is a separate per-product reference.

Factual text is delivered as an unlocated native statement without target value hints. Native Chronos-3 has no dedicated neutral factual statement type, so the factual and analogue text use an unlocated waypoint carrier. Direction diagnostics use the native level-shift type. The numerical context and native weights stay fixed within each contrast. [Reproduction and input audit](../docs/PHASE_7_ECS10_REPRODUCTION.md)

## Evaluation

Point metrics include MAE, RMSE, signed bias, direction and negative-price classification. Direction is relative to the issue-eligible auction, or the last observable price in direct-price mode. High-price MAE uses realized prices of at least €200/MWh. Probabilistic metrics include pinball loss, interval coverage and width, and calibration by quantile. The auction benchmark supplies a point forecast.

Each contrast joins the same forecast IDs. Inference uses equal-day means, 10,000 resamples of the event days for 95% intervals, and exact two-sided event-day sign flips. Holm correction covers the declared primary contrasts across both clocks. H60 eligible-only contrasts and active and category subsets are supplementary. Dates within a category often reduce to one event. Exact abstentions reuse the baseline forecast. The largest observed batched roundoff on otherwise identical inactive arms was 0.00037 €/MWh. Sampling and unverified source histories limit the scope of generalization.

## Research conclusion

The strongest follow-up candidate is compact, source-scoped text at H60, paired with a frozen no-text control and the day-ahead benchmark. It reduced native error on these cases and left an inconclusive date-resampled interval. Directional guidance and repeated facts could move distant or targeted forecasts substantially, with inconsistent benefits. The lighter numerical retrieval path retained lower mean error than the corresponding text retrieval on both clocks. News shifts layered on the numerical controls provided no measured incremental gain. A prospective protocol can test these interventions with fixed templates, exact clock snapshots, and abstention when evidence is weak. Phase 7 makes no change to the registered 2027 protocol.

[Aggregate metrics](../results/phase7/metrics.csv) · [Paired comparisons](../results/phase7/paired.csv) · [Replay](../docs/PHASE_7_ECS10_REPRODUCTION.md) · [Case studies](EVENT_CASE_STUDIES.md) · [News](NEWS_INCREMENTAL_VALUE.md) · [Narrative bias](NARRATIVE_BIAS_ANALYSIS.md) · [Design guidelines](TEXT_STEERING_DESIGN_GUIDELINES.md)
