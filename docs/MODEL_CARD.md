# Model card — Energy-TSFM-R Phase 3

The prospective research candidate is A06, an external energy-conditioned
spread head evaluated with Chronos-3 Mini. A10 remains the model selected
on 2025 for the primary chronology and provides the regime-conditioned
comparison. Day-ahead and spread XGBoost remain benchmark models for the
next study and day-ahead retains the strongest census MAE.

| Item | A06 | A10 |
|---|---:|---:|
| External trainable parameters | 42,855 | 43,111 |
| Frozen backbone | 46,430,990 | 46,430,990 |
| 2025 validation MAE, EUR/MWh | 31.73 | 31.63 |
| 221-origin 2026 MAE, EUR/MWh | 33.85 | 34.04 |
| 32,840-origin census MAE, EUR/MWh | 38.13 | 38.31 |
| Package | `artifacts/phase3/models/A06/head.pt` | `artifacts/phase3/models/A10/head.pt` |

Target and use case are German quarter-hour Netztransparenz ID-AEP at
a 60-minute lead. Quantiles are conditional forecast summaries in EUR/MWh.
The model uses a fixed 288-quarter released price context and explicitly
handles publication latency. The empirical evaluation requires an anchor
price that already exists at issuance. Extreme spreads are an important
failure mode. Conditional intervals can be too narrow and severe positive
spikes can be underestimated. The evaluated series does not establish a
tradable execution price or strategy performance.

The package stores the model recipe, fitted preprocessing, regime
statistics, training metadata and external weights. Recreate the encoder
separately with `amazon/chronos-3-mini` at revision
`beab35ff4ac40b6a0c1c814cc2911c87af64cc2f`, licensed Apache-2.0.
The last refit cutoff is 2026-01-01 00:00 UTC with a 14-day embargo.
The Phase 1 data manifest digest is
`314f1cfe004246afb50d7dd1c42b442ccf59afa426df1f7d6c54d3bd64a15ae3`.
The preserved training and forecast artifacts remain local because the
underlying market-data redistribution rights are not verified.

Start with the exact conda/venv package versions recorded in the artifacts.
The CPU reload test regenerates frozen states from the original backbone
and compares the resulting quantiles to stored forecasts. Use
`scripts/verify_phase3.py` to repeat it.

[Pinned backbone card](https://huggingface.co/amazon/chronos-3-mini/tree/beab35ff4ac40b6a0c1c814cc2911c87af64cc2f).
