# Phase 5B narrative bias analysis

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
