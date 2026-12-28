# Research gap

## Closest prior art

RAFT/RAF/TS-RAG retrieve numerical histories for generic benchmark forecasting; SARAF adds
stationarity-aware aggregation. Chronos-3 provides multivariate, covariate-informed and
text-steered zero-shot forecasting. German intraday studies provide strong econometric and
probabilistic task-specific models. Existing point-in-time energy studies handle data
availability, and historical analogue forecasting is not new.

The proposed project is therefore **not** novel merely because it combines a TSFM, nearest
neighbors, documents, regime features and a gate. Those are known ingredients.

## Defensible gap

The narrower gap is empirical and systems-methodological: there is limited evidence on a
small frozen TSFM with causal numerical retrieval under delayed-label eligibility, authentic
forecast vintages, continuous electricity-market regime descriptors, and optional genuine
timestamped documents for German quarter-hour prices. Generic retrieval benchmarks do not
model publication delays, revised fundamental forecasts, DST products, target maturity, or
rolling-index contamination.

A credible contribution requires all of the following:

- a frozen, versioned information set at each 60-minute issue time;
- a retrieval memory whose continuations were already observable;
- training-only normalization/regime thresholds and chronological index construction;
- comparisons against day-ahead, persistence, LEAR/XGBoost and non-retrieval TSFM baselines;
- probabilistic and tail/regime-conditional evaluation;
- honest separation of ID-AEP from executable EPEX products;
- external confirmation in 2027, because 2026 has already been inspected.

The outcome may be negative: retrieval may select misleading analogues during structural
breaks, calibration may outperform deeper adaptation, and a compact task-specific model may
beat every TSFM. Those are publishable findings if the protocol is frozen in advance.

