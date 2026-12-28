# Phase 6 steering failure analysis

An eligible text statement can change the model even when the underlying facts have no reliable causal effect on the target. Archived wind and irradiation revisions measure changes in a forecaster's observations. The project has limited geographical coverage, a 72-hour gap between archive cycles and no reliable point-in-time operational residual-load series. Directional guidance adds a price hypothesis to those incomplete measurements.

For the 5 September 2026 14:15 UTC delivery, the north onshore and North Sea wind forecasts rose from 13.8 to 14.2 and 14.1 to 15.2 m/s, while southern irradiance fell from 609 to 599 W/m². The briefing described these as small or offsetting and declined a directional hypothesis. The Phase 5B revision-plus-directional template still moved the forecast from **−25.40** to **162.39 €/MWh**. The realized value was **0.16**, so the absolute error rose by **136.66**. The positive movement came from the native response to a marked text statement despite the absence of an explicit directional instruction.

For the 7 October 2026 15:45 UTC delivery, the weather briefing stated that a comparable preceding forecast was unavailable. The same template moved the estimate from **240.70** to **272.39 €/MWh**, closer to the released value of **297.03** by **31.68**. This improvement is a selected retrospective example and does not establish predictive information in the prose.

The 5 February 2026 12:30 UTC delivery gives an explicit adverse case. The archived runs raised north onshore wind from 7.8 to 9.2 m/s, North Sea wind from 13.7 to 16.4 m/s, and southern irradiance from 186 to 232 W/m². The economically plausible statement hypothesized downward pressure on the spread. The model instead raised its forecast from **116.22** to **177.54 €/MWh**. With an outcome of **94.42**, this raised absolute error by **61.32**. This case demonstrates how steering can fail both on its intended sign and on forecast usefulness.

The synthetic stage separates implementation response from forecast validity. Programme-controlled future labels and explicit target-scale hints are available in the synthetic tests. Real electricity weather text carries no guaranteed magnitude, timing or market price response. The analogue waypoint uses a verified historical median as a scenario only.

The research terminal's initial trajectories cover a monthly selection from the matched 2026 audit and two cases selected after release for maximum harm and gain from directional text. The latter are illustrations of mechanisms and tails. Their original evidence, narratives, statement JSON, complete native spread forecasts and outcome-release clocks are retained in Phase 6 artifacts.

![Native forecast changes on two observed market cases](figures/phase6/market-steering-cases.png)
