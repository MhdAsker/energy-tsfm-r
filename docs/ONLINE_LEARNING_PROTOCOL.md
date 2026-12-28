# Online learning and replay protocol

An issuance enters the pending queue with its forecast identifier, branch estimates, original
quantiles, issue-time regime and the scheduled value availability. The realized ID-AEP price
stays in a separate outcome stream. Only when the release clock reaches that schedule does
the replay request the target and calculate forecast errors. Events at a common D+2
publication time enter in delivery order. The replay applies eligible releases before the
current forecast. This permits adjustments based on observed market features between
publication events while the error state remains fixed.

The queue maintains two exponential MAE decays, rolling 50-observation MAE, rolling
180-observation RMSE, exponentially weighted signed bias, regime-conditional MAE,
seven-level mean pinball loss and error on released extreme prices. The probability
estimates for available point-only experts add empirical quantiles from the most recent
180 released errors. At least 20 observations are required to use that empirical
distribution. Fixed-share weighting updates expert mass on each released loss and
redistributes 1% over branches. Candidate eligibility is handled separately at each issue.
The best error signal and temperature are selected in 2025.
[Online learning under delayed feedback](https://proceedings.mlr.press/v28/joulani13.html),
[Tracking the best expert](https://doi.org/10.1023/A:1007424614876).

Gate-design training begins in July 2024, after fitting the observed-state reference.
The A06 historical packages use rolling prior-only targets. XGBoost follows the Phase 2
depth-three F4 spread recipe, with separate models fit as of January 2024, July 2024,
January 2025 and January 2026 using matured and embargoed targets. The verification
reconstructs the saved 2026 XGBoost comparator on identical delivery products.
The frozen path and initialized-from-scratch encoder controls use the Phase 3 cache
and matching random head fits. The Phase 4 learned metric R15 is a standalone archive
comparison because its labels overlap gate development.

The 2025 period selects policies and hyperparameters. The final weights learn only from
matured pre-2026 outcomes. A separately labeled quarterly refit uses targets released
before the April, July and October 2026 refit dates. Experts remain fixed during those
gate refits. The full 2026 study is an exploratory revisit of a previously inspected year.
The 2027 year remains prospective.

For historical playback, join `replay-issues.parquet`, `replay-target-releases.parquet`,
`replay-analogues.parquet` and `replay-documents.parquet`. Filter issues by the cursor,
and filter the latter three by each row’s publication clock. The replay stores only
observables on the forecast side. `HistoricalReplay.at(t)` provides stateless access,
including repeatable backward moves. Evaluation-only tables separately hold released
target losses and the non-deployable retrospective oracle. The opening-pending and
opening-release tables carry the outstanding feedback from issues just before the
2026 replay starts. The opening outcomes follow the same availability filter.
