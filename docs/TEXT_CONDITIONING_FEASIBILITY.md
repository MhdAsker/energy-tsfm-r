# Chronos-3 text conditioning

E12 exercises the official Mini text checkpoint, `ForecastTexts`, window-relative
`Statement` records and `predict_df` on 24 matched, mature 2025 validation origins at
60 minutes. The Qwen3-Embedding-0.6B checkpoint is pinned at
`97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` and runs locally.

| Condition | Information |
|---|---|
| No text | Released ID-AEP history |
| Contemporaneous description | Deterministic sentence and waypoint hint made from the known current-product day-ahead price |
| Irrelevant placebo | Same format, supplied using the known price for the delivery one week earlier |

Source prices and clocks are preserved with the results. The only narrative is generated
mechanically from a genuine numerical value. The waypoint mapping is an explicit modeling
assumption about the relevance of the auction price to ID-AEP. No real historical documents
were available in the audited lake and no synthetic diagnostic rows entered the sample.
The experiment changes both the sentence and its structured numerical hint, so the isolated
effect of natural language remains unmeasured.

| Condition | MAE (EUR/MWh) | Mean absolute median shift from no text |
|---|---:|---:|
| No text | 35.71 | — |
| Contemporaneous description | 53.08 | 38.95 |
| Prior-week placebo | 62.01 | 42.69 |

The native conditioning path responds. The actual anchor is economically preferable to a
stale placebo, but this representation of the anchor degraded median accuracy relative to
price history alone in the 24-origin sample. The main benchmark supplies day-ahead prices
as numerical covariates. These text results are a feasibility check with limited statistical
power. They cannot establish the value of genuine operational announcements.

The contemporaneous hint moved the median closer to the supplied anchor on 8 of 24
origins. Its average absolute distance from that anchor rose from 30.75 to 43.09 EUR/MWh.
The placebo moved the median closer to its supplied prior-week anchor on 6 of 24 origins.
The response therefore gives little evidence of the intended economic anchoring behavior.

The local rule avoids using a generative translator and cannot add historical hindsight
through external factual inference. A future general-purpose LLM translator trained after the
issue date could inject knowledge of subsequent events or infer facts unsupported by the
allowed input. Preserve the source timestamps and translation artifacts if that route is
tested. The archived model's own training data remains a separate overlap question.

[Chronos-3 text guide](https://amazon-science.github.io/chronos-forecasting/latest/chronos-3/forecasting-with-text/).
