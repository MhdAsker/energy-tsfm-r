# Phase 6 text efficiency analysis

The two experiments use the same twelve 2025 issues with a preceding verified forecast. The repeated-facts design changes wording length while retaining the offshore current and prior wind pair. The added-facts design starts with this pair and admits the next whole verified clause that fits the registered ceiling. Candidate clauses add regional forecasts, auction comparison, prior-day expectation, model climatology, weighted analogues and forecast persistence. Neither design truncates a number or a unit.

Native encoder tokenizer counts exclude the model's fixed internal instruction, per-series anchors and marker rows. Latency is measured as batch wall time per issue. Statement construction and translation are timed separately from the native call. The native call includes text embedding and bundle execution. The RSS column is the sampled process footprint, including resident models. It is not a guaranteed process peak or a per-document memory estimate. The local compatible translator made no paid API requests.

The efficiency frontier compares MAE with observed incremental seconds within each design. Positive gain is the no-text MAE minus the candidate MAE and can be divided by the empirical tokenizer count or incremental elapsed time. The frontier is a descriptive finding from a small matched panel. [Efficiency table](../results/phase6/text-efficiency.csv)

## Measured effects

| Token ceiling | Same facts mean tokens | Same facts MAE | Added facts mean tokens | Added facts MAE |
|---:|---:|---:|---:|---:|
| 16 | 14.4 | 36.07 | 14.4 | 36.07 |
| 32 | 26.4 | 35.27 | 27.0 | 38.08 |
| 64 | 46.4 | 35.00 | 59.1 | 55.26 |
| 128 | 75.4 | 34.58 | 99.4 | 49.01 |
| 256 | 196.4 | 34.67 | 174.3 | 60.81 |

No text scored **34.14 €/MWh** on the same twelve issues and dominated every text length on MAE and runtime. With facts fixed, 75.4 mean tokens gave the lowest text MAE, about **0.45 €/MWh** above no text (95% seven-day block interval **−2.04 to +2.37**). Forecast time there was about **1.27 seconds per product**. At a 256-token ceiling, expanding factual content took **2.29 seconds** per product and increased MAE by **26.67** (interval **+10.54 to +44.94**, adjusted p≈0.057 within the offline efficiency family). Longer input varied both model response and cost. The two 16-token conditions presented the same information and scored identically despite differences in wall time.

Among the studied text mechanisms, the shortest economically constrained or analogue statements can use less compute by abstaining, which should be reported together with their statement-active denominator. None of the length conditions provided a demonstrated efficiency gain over the numerical forecast.

![Error and latency by actual token count](figures/phase6/text-efficiency.png)
