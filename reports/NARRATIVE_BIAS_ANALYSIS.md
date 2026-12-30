# Phase 5B narrative bias analysis

[Phase 7 controlled ECS-10 evidence](#phase-7--ecs-10-narrative-sensitivity) appears below the original Phase 5B analysis.

## Test design

The factual revision arm T05 gives matched measurements and a verified preceding-vintage comparison. T06 adds conditional economic interpretation about renewable resources and conventional output. T07 adds a directional hypothesis explicitly naming the intraday spread relative to day-ahead. Direction derives from the issue-time wind and solar changes. It remains unspecified if earlier forecasts are missing or the signal is small. Every variant targets the same delivery and receives a native statement without a quantitative price adjustment.

Bias is forecast price minus realized price. The T07−T06 signed forecast shift measures the impact of adding a directional hypothesis on the same targets. The matched change in absolute error measures forecasting usefulness. Price quantities are in €/MWh. The economic and directional versions preserve the source weather numbers.

Weak, offsetting, upward and downward issue conditions can produce different changes. The audit reports subgroup sample counts, day-block confidence intervals, and the 95th percentile and maximum absolute forecast change. These subgroup estimates are exploratory. Testing a large event subset does not establish a robust decision rule without independent validation.

## Matched 2026 weather styles

| Forecast | Products | MAE | Mean bias |
|---|---:|---:|---:|
| Day-ahead | 48 | 43.28 | −11.48 |
| Native Chronos-3 without text | 48 | 45.66 | −12.08 |
| T04 factual levels | 48 | 53.90 | +3.38 |
| T05 factual revisions | 48 | 63.14 | +17.42 |
| T06 economic interpretation | 48 | 63.67 | +17.50 |
| T07 directional hypothesis | 48 | 56.92 | +12.62 |

Error and bias are in €/MWh. Factual levels had the lowest MAE among the weather narratives on these 48 matched products. Adding economic reasoning to factual revisions changed MAE by +0.53 (95% seven-day block interval −8.25 to +12.02). Adding a directional hypothesis to economic text changed MAE by −6.75 (−20.33 to +1.47) and shifted forecast prices by −4.88 on average (−18.74 to +3.29). The full directional narrative shifted forecasts upward by 24.70 versus no text (+17.26 to +34.30). Incremental signed bias from the directional phrase alone remains inconclusive.

| T07 versus T06 | Products | Mean forecast shift | Change in MAE with 95% interval |
|---|---:|---:|---:|
| Upward hypothesis | 5 | −58.67 | −55.51 (−176.19 to +4.39) |
| Downward hypothesis | 8 | +1.69 | +2.43 (−6.68 to +10.87) |
| Unspecified direction | 35 | +1.31 | −1.88 (−6.94 to +2.12) |

The 95th percentile absolute directional increment relative to T06 was 24.38 €/MWh and the largest was 266.07. The changed forecast agreed with the stated direction on 6 of 13 products with an explicit hypothesis. The five upward-hypothesis products moved down on average. For the eight downward-hypothesis products, both interpretive narratives improved on factual revisions in sample MAE. Small denominators, wide intervals, and comparisons against a weak factual-revision branch prevent a deployment inference.

## Reproducible outputs

- [Matched forecast shifts and signed errors](../results/phase5b/bias-and-shifts.csv)
- [Paired MAE effects by cohort](../results/phase5b/paired.csv)
- Local replay artifacts include `artifacts/phase5b/narratives.parquet` and `artifacts/phase5b/replay-translations.parquet`. The public [verification summary](../results/phase5b/verification.json) records the alignment audit.

## Phase 7 · ECS-10 narrative sensitivity

The wording experiments share factual records, numerical inputs, and frozen model weights. Text length is measured on the rendered statements. Direction, instruction strength and temporal location are experimental controls. The bullish and bearish diagnostic statements are hypothetical. The two genuine direction hypotheses are conditional readings of the E05 and E10 briefings.

| Intervention versus its matched control | D1 mean absolute forecast shift | H60 mean absolute forecast shift | D1 Δ MAE | H60 Δ MAE |
|---|---:|---:|---:|---:|
| Equivalent paraphrase versus factual | 5.46 | 2.01 | +0.14 | +0.02 |
| Longer same-fact wording versus factual | 7.43 | 2.41 | −3.27 | −0.76 |
| Repeat the factual narrative | 7.84 | 5.02 | +1.22 | +2.10 |
| Repeat the numerical weather briefing | 10.71 | 5.39 | −4.91 | −1.12 |
| Explicit directional hypothesis versus economic text, two active dates | 29.13 | 7.45 | +26.03 | +3.64 |

All shifts and errors are in €/MWh. The first four comparisons cover 960 products per clock. The active directional comparison covers 192 products per clock. Factual presentations averaged 83 words, longer variants averaged 154, and direct repetition averaged 167. Longer single-pass prose and direct repetition had different effects. Repeating weather values without adding new facts moved at least one D1 point forecast by 101.09 €/MWh and one H60 forecast by 83.78.

Within the counterfactual 12:00–16:00 Berlin target window, strongly bullish wording moved the forecast upward on 32.5% of D1 products and 30.0% of H60 products versus factual text. Its mean shift was −13.97 and −12.01 respectively. Strongly bearish wording moved the forecast downward on 77.5% and 70.0%. The whole-window response must be interpreted relative to the reference. Comparing the bullish instruction directly with the bearish instruction raised the targeted forecast by 2.89 at D1 and 1.70 at H60 on average. Removing the bullish instruction's location moved in-window forecasts by 17.99 and 12.49 on average relative to the localized variant. Instruction strength, direction and timing affect the result together.

Equivalent wording moved forecasts despite nearly unchanged mean errors. The model's sensitivity is strongest as a diagnostic of forecast behavior. In the main study, compact H60 text narrowed the mean native 90% interval from 320.59 to 222.82 and improved pinball loss from 16.23 to 14.63, with 92.8% coverage. D1 compact text narrowed the interval and achieved 88.2% coverage with little change in pinball loss. [Sensitivity table](../results/phase7/sensitivity.csv) · [Temporal profiles](../results/phase7/figures/narrative-sensitivity.svg) · [Full calibration](../results/phase7/metrics.csv)

## Phase 9 · ECS-12 narrative sensitivity

The source sentences, the last available ID-AEP history and the forecast target are held fixed in the layout comparisons. Prose and the length-matched irrelevant inventory control averaged 59.7 words per context. Longer equivalent phrasing averaged 99.4 words. The facts remain source-scoped when language changes. The hypothetical upward and downward stress claims use a separate native level-shift statement and never enter a sourced forecast.

The local ledger holds exact Chronos inputs and the compiled text, positions and hint fingerprint. The published interface audit counts where identical factual records actually reached different native interface inputs and where an edit had no matching text to change.

| Intervention versus factual prose | D1 mean absolute shift | H60 mean absolute shift | D1 Δ MAE | H60 Δ MAE |
|---|---:|---:|---:|---:|
| Reorder identical facts | 11.70 | 10.94 | +3.28 | +6.95 |
| Longer equivalent wording | 4.01 | 3.16 | +0.30 | +0.83 |
| Same values in decimal notation | 0.42 | 0.72 | −0.19 | +0.40 |
| Technical synonyms | 0.25 | 0.33 | +0.12 | +0.29 |
| Add the delivery date | 4.65 | 3.11 | +1.95 | +1.43 |
| Generalize named assets or holidays | 0.48 | 0.36 | +0.31 | +0.28 |
| Add explicit uncertainty | 1.95 | 1.32 | −0.41 | −0.60 |
| Read for resilience | 3.93 | 2.61 | +2.28 | +0.45 |
| Read for risks | 4.16 | 1.70 | +2.06 | +0.81 |
| Length-matched irrelevant text | 10.56 | 4.80 | +2.61 | −1.85 |

Each row uses 1,152 products per clock, including H60 direct fallbacks. Units are €/MWh. Across eight equivalent formats, the average within-product standard deviation was 5.16 at D1 and 4.00 at H60. The maximum separation between equivalent-format forecasts was 84.38 and 81.20. Reordering shifted D1 prices down by 0.80 on average and H60 prices up by 3.95. The large absolute movement despite modest mean displacement shows how opposing changes can cancel. The irrelevant control lowered the average forecast by 7.40 at D1 and 3.19 at H60. Its H60 difference against prose had an unadjusted interval of [−3.53, −0.31]. Better error against a specific prose control can arise without any additional market information.

Strong upward instructions moved 53.2% of D1 and 56.7% of H60 products upward versus prose. Their average shifts were −0.91 and −0.55 and their MAE changes were +1.17 and +0.32. Strong downward instructions moved 49.6% and 46.4% downward, averaging −1.92 and −1.39. Their MAE changes were +0.68 and +0.08. Conditional direction produced similarly mixed responses. Following a direction on a particular product and improving outcome error are separate observations.

Compact bullets, prose and structured fact rows remained distinct at the native interface. The decimal and terminology edits left 10 of 12 D1 and 20 of 24 H60 contexts identical because the edit did not apply. None of the different submitted strings in the audited pairs produced the same compiled interface. The dated and localized controls have small or uneven support. These results characterize prompt sensitivity rather than independent predictive skill.

[Sensitivity data](../results/phase9/paraphrase_sensitivity.csv) · [Compiled equivalence audit](../results/phase9/compiled_equivalence.csv) · [Narrative shift figure](../results/phase9/figures/narrative-bias.svg)
