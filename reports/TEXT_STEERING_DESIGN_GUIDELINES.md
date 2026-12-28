# Design guidelines for energy-market text steering

## Forecast at the clock the evidence supports

Build a separate briefing cutoff for each forecast schedule. ECS-10 freezes the previous-day briefing at 18:00 Europe/Berlin and reuses it at H60. Keep a value's reported valid time and its original availability time. A timestamp displayed on a current page supports a retrospective reconstruction, with a different evidentiary status from a verified original vintage. Versioned operational logs are required to test the deployment value of a news feed.

Use the latest observable historical price as the start of the forecast offset. A 60-minute issue-to-delivery lead can still require a path of more than 100 quarter-hour steps under delayed target publication. Use a day-ahead anchor when its availability is documented. Train and validate an absolute-price D1 reference if the auction is unavailable at the D1 issue.

## Make each text contrast interpretable

- Keep a frozen zero-text comparator and the same numerical history, auction eligibility, checkpoint, and forecast window in each comparison.
- Preserve values, units, qualifiers, forecast roles, geography, and valid windows when testing alternate wording. Report both the response in €/MWh and the resulting change in forecast error.
- Compare weather levels and revisions with paired, same-valid-hour vintages. Carry missing revisions forward as abstentions and report active coverage separately.
- Test external news by adding only the relevant eligible operational facts to the same weather briefing. Pair against the numerical forecast already carrying the weather and retrieval signal, and limit category conclusions to their supported dates.
- For historical analogue retrieval, hold neighbor IDs, masses, target basis, and quantiles fixed. Use the same rounded quantiles in the text and numerical presentations. Record release and context overlap checks per candidate.
- Test direction, strength, and timed versus unlocated phrasing in an explicitly counterfactual stress track. Compliance with an instruction and reduction in realized error are separate metrics.

## Keep production claims aligned with the test

Log point shifts, interval widths, calibration, extreme-price errors, and the day-level distribution of score changes. Quarter-hours from one event share evidence and error dependence. Resample whole event days for intervals and correct for the declared comparison family. Use the ten ECS-10 dates to assess failure modes, generate hypotheses, and decide what to register prospectively.

Keep the frozen numerical reference and the independent 2027 evaluation in force. Any future deployment decision needs an independent matched evaluation with timestamped original sources, precommitted wording and fallback behavior, and guardrails for large or off-window forecast shifts.

[Phase 7 results](PHASE_7_RESULTS.md) · [News ablations](NEWS_INCREMENTAL_VALUE.md) · [Phase 6 native translation audit](../docs/NATIVE_TRANSLATION_AUDIT.md)
