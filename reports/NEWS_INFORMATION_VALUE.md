# ECS-12 incremental news value

The benchmark covers nine dates with non-weather operational, fuel or transport evidence. Three dates provide weather or calendar controls. Its 25 records satisfy the prior-day modeled clock. The stronger dated and distributed tier contains 14 reconstructed records, with non-weather evidence on N08 and N10 only. The original-version verified tier is empty. Optional point-in-time operational numerical vintages were unavailable.

## Comparisons

- Add news to the same compact weather briefing on matched products. Weather-only and news-only arms use the same source facts as their combined arm. Empty news-only briefs reuse native no text.
- Compare all four content sets on the same nine event days. T11 appends the qualified historical scenario, with a separate comparison between the same information as numeric quantiles and native text.
- Apply the native change from combined facts versus weather-only facts to a numerical control with weather and retrieval already represented. D1 uses an equal blend of the German weather-conditioned adapter and the numerical analogue forecast. H60 uses frozen B5 with the issue-eligible auction. The coefficient is one and was fixed before labels were opened.
- Repeat the narrow compact contrast with the stronger reconstructed tier, preserving its own base weather facts. Empty or missing support is tracked explicitly.

The source domains determine affected areas and roles. A global or regional European indication is not a quarter-hour German supply quantity. Effects are retrospective associations with wide event-day uncertainty.

## Matched outcomes on the nine covered dates

The compact information sets use 864 matched products at D1 and 828 auction-eligible products at H60. The table gives MAE in €/MWh.

| Information given to the native model | D1 MAE | H60 MAE |
|---|---:|---:|
| No text | 45.34 | 29.85 |
| Weather only | 45.44 | 31.99 |
| News only | 38.51 | 29.63 |
| Weather and news | 36.39 | 30.31 |
| Weather, news and retrieval | 37.02 | 28.14 |

| Increment | D1 Δ MAE [95% interval] | D1 better days | H60 Δ MAE [95% interval] | H60 better days |
|---|---:|---:|---:|---:|
| News added to weather text | −9.05 [−27.47, +0.70] | 4 of 9 | −1.69 [−6.81, +1.81] | 4 of 9 |
| Same increment applied to the numerical control | +7.97 [−1.15, +24.01] | 4 of 9 | +3.70 [−0.24, +9.99] | 3 of 9 |

Weather-plus-news text helps against a weather-only text reference in mean error. That contrast does not establish value beyond numerical weather, recorded price history and retrieval. The stronger numerical control scored 52.80 at D1 and 28.82 at H60. Adding the same native news increment raised those MAEs to 60.77 and 32.52. On N03 alone, the increment raised D1 control MAE from 42.89 to 112.65 and H60 from 22.13 to 49.01. No verified operational numerical vintage was available for a direct, equal-information test of the reported news quantities.

The tighter reconstructed tier has only N08 and N10 with news. Adding it to the matched stronger-tier weather text changed MAE by −2.14 on 192 D1 products and +2.85 on 184 H60 products. The two dates improved at D1 and deteriorated at H60. That small subset does not support a stable effect estimate. The verified-original tier supplies zero independent historical versions.

[Information ablations](../results/phase9/information_ablation.csv) · [Contribution figure](../results/phase9/figures/information-contribution.svg)
