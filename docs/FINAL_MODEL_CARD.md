# Phase 5 model card

## Forecast product

The model forecasts the German quarter-hour ID-AEP settlement price 60 minutes
before delivery on products with an issue-visible day-ahead price. It provides
a point estimate and quantiles at 5%, 10%, 25%, 50%, 75%, 90% and 95%. This is a
retrospective market-forecasting research system. Its results support comparisons
with electricity price forecasting baselines and further prospective assessment.

## Selected configuration

G10 is the configuration selected by 2025 MAE. It learns a linear map from four
hybrid regime probabilities to branch weights. Expert masks restrict the five
output weights to available forecasts. Its inputs are day-ahead, energy-adapted
Mini A06, a regime-aware historical analogue forecast, and XGBoost. The fifth
position reserves an optional document forecast. The selected gate stores 25
parameters. The A06 external head stores 42,855 parameters and uses frozen
Chronos-3 Mini features. G14 has 1,193 additional fusion parameters and remains
the full-model research challenger.

Day-ahead remains a strong, independently measured control. The default forecast
falls back to the auction when candidate weights lose mass under branch masks.
The issue must have a valid auction price for the modeled product and spread
feature set. The data audit found gaps in issue-valid load, generation and
capacity vintages, so physical scarcity and residual-load risk are outside the
supported regime definitions. Publication-timestamped text remains available as
evidence. The document forecast is disabled for this research corpus.

## Performance and limitations

The selected gate scored **33.32 €/MWh** on 221 matched 2026 deliveries and
**34.56** on the 618-product probe. Day-ahead scored **34.27** and **32.90**
respectively. The full G14 gate scored **33.27** and **34.35**. The 2026 observations
were inspected during previous project phases. Independent 2027 confirmation is
necessary before drawing deployment conclusions. Extreme errors remain material
and nominal interval calibration changes with sample and market conditions.

The build is CPU-based. The 9,449-origin signal generation pass with locally
saved experts took about 96 seconds, including the eight-route retrieval grid.
The eight-route search averaged 9.12 ms per origin using cached embeddings.
One chronological feedback stream took 6.0–6.6 seconds for those origins. The
G10 final fit took about 0.23 seconds. With its inputs prepared, its single-issue
inference took 0.069 ms median and 0.162 ms at the 95th percentile on CPU.
Upstream embedding extraction and the data feeds are separate operational costs.
Timing detail appears in `artifacts/phase5/compute.json`, `signal-lineage.json`,
`training-timings.csv` and `verification.json`.

The gate weights, dynamic availability conditions and branch clocks are auditable.
Quantile pooling and the two-group calibration challenger are evaluated separately.
Oracle picks remain non-deployable retrospective diagnostics. [Phase 5 results](../reports/PHASE_5_RESULTS.md).
