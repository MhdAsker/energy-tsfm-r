# ECS-10 news incremental value

The local evidence registry has 23 source records. Twenty-two pass their reconstructed clocks and ten qualify for the stronger reconstructed archive tier. Zero original historical versions are independently verified. One source was excluded at briefing time. Both D1 and H60 use this same briefing cutoff and preserve each fact's original role and scope.

On the five days with operational or demand facts, adding news to a native weather briefing raised MAE by **1.94 €/MWh at D1** (95% event-day interval −4.34 to +7.10) and **4.40 at auction-eligible H60** (−0.90 to +13.13). Applying the isolated news shift to the numerical control raised MAE by **0.64 at D1** (−3.93 to +4.72) and **0.21 at H60** (−0.45 to +0.97). The five-day results provide no evidence of an incremental reduction after weather, numerical retrieval, and the use of day-ahead where eligible.

## Controls

The weather baseline contains eligible numerical weather expressed as four six-hour blocks and weather-specific source facts. The weather-plus-news arm appends eligible conventional-generation, interconnector, fuel, and demand facts. The stronger-tier comparison uses the same restricted evidence tier for both its weather and weather-plus-news arms.

To test news beyond numerical information, compute the native point shift from the weather-plus-news arm relative to the weather arm and add it once to the frozen numerical forecast. H60 uses B5, the fixed adapted numerical and retrieval blend with the eligible day-ahead anchor. D1 uses an equal blend of the pre-2026 D1 adapter and numerical analogue forecast. The D1 test conditions on the available weather and historical retrieval. Its auction data were unavailable at issue. The news coefficient is fixed at one and applies equally to the seven numerical quantiles.

| Category | Event coverage | What entered the briefing |
|---|---|---|
| Conventional generation | E04, E06 | French nuclear return timing and nominal capacities, prior output loss, and number of plants reported at risk |
| Interconnector | E08 | Baltic Cable repair status, with no quantified flow or restoration assumption |
| Fuel | E03 | LNG production halt and already-reported TTF market observations |
| Demand | E02 | Day-level demand and residual-load forecasts and the associated residual-load revision |

The study does not have standardized point-in-time operational series for plant availability, flows, or forecast load for the other dates. [Case studies](EVENT_CASE_STUDIES.md)

Category and tier estimates are conditional on finding relevant admissible facts. A one-day estimate cannot support a between-day confidence interval. [News contrast table](../results/phase7/news.csv) · [News figure](../results/phase7/figures/news-incremental-value.svg)

| Eligible increment | Days | D1 products | D1 Δ MAE | H60 products | H60 Δ MAE |
|---|---:|---:|---:|---:|---:|
| Weather plus any eligible news | 5 | 480 | +1.94 | 460 | +4.40 |
| Numerical control plus eligible news | 5 | 480 | +0.64 | 460 | +0.21 |
| Conventional generation | 2 | 192 | +0.44 | 184 | +9.82 |
| Interconnector | 1 | 96 | +5.12 | 92 | −0.11 |
| Fuel | 1 | 96 | +2.32 | 92 | +0.003 |
| Demand and residual load | 1 | 96 | +1.38 | 92 | +2.47 |
| Stronger-tier weather plus news | 1 | 96 | +5.71 | 92 | +0.10 |

The two-generation-event H60 interval was −2.13 to +21.78. The stronger evidence tier supports an operational news contrast only on E03, where it retains the dated LNG announcement without the media prices. The reconstructed interconnector arm improved H60 MAE by 0.11 on E08 and deteriorated at D1. These estimates leave category and source-tier effects open.
