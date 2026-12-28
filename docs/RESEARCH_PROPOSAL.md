# Research proposal

## Question and hypotheses

Can a small, frozen time-series foundation model, augmented by only historically eligible
market analogues and continuous regime scores, improve probabilistic 15-minute German price
forecasts issued 60 minutes before delivery? The null is no improvement over the day-ahead
anchor and strong task-specific baselines. Three separately testable hypotheses are:

1. domain calibration improves weighted quantile loss without degrading tail coverage;
2. causal historical retrieval helps especially in rare regimes;
3. adaptive fusion helps only if its validation-selected gains survive 2026 exploratory and
   later 2027 prospective evaluation.

## Task

The primary open-data task predicts the Netztransparenz ID-AEP/day-ahead spread. Direct
ID-AEP forecasting is a secondary ablation. Horizons of 15, 30 and 120 minutes are secondary;
60 minutes is primary. EPEX ID1/ID3, continuous trades, auctions, executable quotes and
imbalance prices remain separate future tasks and must never be merged into this label.

## Phase 2 candidate architecture

1. Frozen Chronos-3 Mini produces probabilistic forecasts using price history and eligible
   covariates.
2. A small external model consumes Chronos quantiles, day-ahead anchor, causal retrieved
   continuations, regime scores and eligible fundamentals; it predicts quantile residuals.
3. Monotonicity is enforced after calibration. Regime-conditioned fusion is added only after
   base and retrieval-only variants are frozen.
4. Chronos-2 LoRA is a distinct, officially supported parameter-efficient comparison.

This is a combination of known elements, not automatically a new algorithm. A defensible
contribution would be the point-in-time German energy protocol, a causal retrieval memory
with delayed labels, and evidence about when small-model retrieval helps under market shift.

## Evaluation

Primary metrics are MAE for the median, pinball loss/WQL across fixed quantiles, CRPS
approximation, interval coverage and width, and negative-price/event skill. Diebold-Mariano
or block-bootstrap comparisons must account for temporal dependence and multiple primary
comparisons. BESS results are downstream evidence only and require executable market data;
ID-AEP alone cannot establish tradable revenue.

## Research integrity

All transforms, thresholds, normalization, retrieval indices and model selection use only
training/validation information available on their historical clocks. The model's own
pretraining cutoff and possible German electricity overlap are documented, and 2027 is the
first intended untouched prospective test.

