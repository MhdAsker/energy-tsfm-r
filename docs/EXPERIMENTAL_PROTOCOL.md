# Experimental protocol

## Frozen chronology

| Period | Role | Status |
|---|---|---|
| 2023–2024 | development and initial fitting | model/feature development |
| 2025 | validation and hyperparameter/model selection | selection only |
| through eligible 2025 labels | final refit | target must mature before cutoff |
| 2026 | retrospective out-of-sample evaluation | exploratory; previously inspected |
| 2027 | prospective evaluation | intended untouched confirmation |

No random split is allowed. A 14-day embargo is configured around selection/fitting boundaries,
covering the longest context. A final refit may use 2025 labels only when their D+2 clock is
before the refit cutoff.

## Targets and baselines

Primary target: ID-AEP minus day-ahead at 60 minutes. Secondary: direct ID-AEP and 15/30/120
minute issue horizons where feature eligibility is recomputed. Baselines are day-ahead,
same-clock persistence, seasonal median, AR/LEAR, XGBoost, TTM, zero-shot Chronos-3 Mini,
zero-shot Chronos-2 and Chronos-2 LoRA.

## Ordered ablations

1. base TSFM and task-specific baselines;
2. output residual/quantile calibration;
3. numerical retrieval with fixed fusion;
4. continuous regime features;
5. validation-selected adaptive fusion;
6. text only if a real timestamped corpus exists.

Each addition must beat the immediately simpler model on 2025 before 2026 is evaluated.

## Metrics and inference

Report MAE/RMSE for point forecasts; pinball/WQL and CRPS approximation; 50/80/90/98% coverage
and width; calibration by hour, season, price tail and regime. Use paired block bootstrap and
Diebold-Mariano-style loss differentials with predeclared primary comparisons and correction
for multiplicity. Report effect sizes and confidence intervals, not only p-values.

Data coverage, missingness and common-sample results accompany every comparison. Negative and
scarcity events receive separate recall/calibration metrics but do not replace aggregate loss.

## Reproducibility

Freeze YAML configuration, git commit, package lock/environment export, random seeds, data and
raw-source SHA-256 hashes, model/retrieval versions, hardware and runtime. Persist predictions
with issuance, availability clocks and model fit cutoff. A run fails closed on a boundary
violation.

