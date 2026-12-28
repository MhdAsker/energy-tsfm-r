# Native Chronos-3 study

Phase 5B used the installed `chronos-forecasting==3.0.0` and the public `Chronos3Pipeline.predict_df(..., text=ForecastTexts)` interface. A deterministic adapter builds `ItemTranslation` and `Statement` records. The native Chronos encoder uses local Qwen3-Embedding-0.6B weights pinned by revision. The experiment made zero calls to a generative translator or a paid model endpoint. A learned embedding can still react to pretrained associations. Date masking, a contemporaneous calendar control, and a time-valid mismatched donor reduce opportunities to exploit the event date. [Official native text interface](https://amazon-science.github.io/chronos-forecasting/latest/chronos-3/forecasting-with-text/), [Text API](https://amazon-science.github.io/chronos-forecasting/latest/chronos-3/api-text/)

The Chronos-3 Mini checkpoint declares a 15 January 2025 training cutoff. The 2024 development run checks mechanics. The sampled validation and evaluation issues come after the declared cutoff.

All native arms use the latest released 288-quarter ID-AEP spread context, a common 208-quarter forecast window, a common inference setting, and the same issue and target per matched pair. The model forecasts ID-AEP minus DA. Evaluation adds the already available DA price. The text statement targets the spread channel at the zero-based horizon index relative to the first prediction after the last released context quarter. Statement duration is one delivery quarter. The numeric weather measurements remain in prose and `value_hints` stays empty. The `waypoint` tag supplies a common temporal placement type across native text arms.

T03L and T04 share three absolute values. T03 and T05 share the same six rounded level and prior-run values. Their deterministic differences can be derived from the same data. The numerical arm sends scaled covariates at the matching target offset. The text arm uses native statement embeddings. These have different internal routes and missing-value handling. T06 and T07 append interpretations to the T05 evidence. T08 includes retrieved spread distributions and weather comparison and uses the frozen numerical retrieval blend B5 as its matched engineering comparator.

The direction template averages onshore and offshore wind revisions and adds the southern irradiance revision divided by 50. Magnitudes beyond one in this heuristic define a conditional sign, with stronger renewable resource mapped to possible negative spread pressure. This is a fixed hypothesis, with no price coefficients. In a separate sensitivity test, Ridge models fit those same three or six rounded measurements plus the known auction and calendar. This tests whether the sparse native numeric arm is an adequate numerical reference for the representation question.

The experiment registered 24 development issues, 64 representative and 24 enriched validation issues, and 120 representative and 32 enriched retrospective issues. Representative sampling covers the dates in each eligible split with seeded chronological strata. Enriched draws use only issue-observable wind and solar revision flags, wind-turn/front-like signals, and day-ahead tails. Realized extremes are post-release cohorts. Residual load lacks verified inputs and verified historical news overlaps no sampled delivery. The 2025 representative MAE ranks native candidates and chooses a weight from 0, 0.10, 0.25 and 0.50 for a simple correction to the frozen B0 reference. The lock is recorded before 2026 scoring. Smaller arms receive a monthly comparison subset for the ablation audit. No repeated retrospective test is confirmatory.

Reproduce the study from the repository root with the Phase 5A inputs installed.

```powershell
.venv/Scripts/python scripts/phase5b_prepare.py
.venv/Scripts/python scripts/phase5b_weather_ablation.py
.venv/Scripts/python scripts/run_phase5b.py --stage development
.venv/Scripts/python scripts/run_phase5b.py --stage validation
.venv/Scripts/python scripts/run_phase5b.py --stage evaluation
.venv/Scripts/python scripts/phase5b_evaluate.py
.venv/Scripts/python scripts/phase5b_figures.py
```

Batch forecasts and native translations are persisted per partition and arm. Input and model identities are checked on resume. The reports use matched samples, 2,000 day-block bootstrap draws at 3, 7 and 14 days, day-HAC statistics and Holm-adjusted paired p-values. Weather-only and text studies have different denominators. Prospective polling can build the corpus for a future independent evaluation.
