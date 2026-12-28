# Zero-shot benchmark protocol

The benchmark predicts Netztransparenz ID-AEP in EUR/MWh at operational leads of 15, 30,
60 and 120 minutes. Phase 1's conservative Berlin D+2 target release clock applies to every
method. Day-ahead and IFS values retain Phase 1's reconstructed availability. A feature
with a missing or later timestamp stays missing. The Phase 1 auction panel already omitted
some values at a 60-minute lead. Shorter leads can mask fewer values within the available
panel, but cannot recover prices missing from that snapshot. Weather comes from the
archived runs already selected in Phase 1. Shorter-lead experiments can conservatively
miss a newer vintage.

| Set | Content |
|---|---|
| F0 | Released univariate ID-AEP history |
| F1 | Released spread history and eligible day-ahead trajectory |
| F2 | Day-ahead, Berlin clock, weekday, nationwide holidays, past changes and trailing price volatility |
| F3 | Archived IFS wind speed, temperature, irradiance and cloud cover |
| F4 | F2 plus F3 |

Historical market forecasts for generation, load, residual load, outages and available
capacity lack audited vintage information. The benchmark excludes them. High forecast
wind speed describes weather conditions. Renewable generation and renewable surplus
require separate data. The regime evaluation also reports realized price tails,
negative day-ahead prices and high trailing ID-AEP volatility.

## Selection and evaluation

- 2023–2024 provides development data. Supervised fits apply the 14-day embargo and
  require matured training labels. Validation uses only 2025 origins whose targets have
  matured before the first 2026 issue.
- The context sweep uses 48 uniformly spaced matched validation origins across 2025.
  The CPU budget restricts the production comparison to 96 and 288 quarters. Longer
  contexts through 8,640 quarters are diagnostic for supported checkpoints. The selected
  context is shared within a family to match univariate, multivariate and spread ablations.
- Spread F1 through F4 is tested in selection. E08 and E11 retain F4 as a common-family
  comparison. A separately labeled row reports the validation-selected feature set when it
  differs from F4.
- Ridge and XGBoost are tuned on every seventh 2025 issue with an eligible day-ahead anchor,
  using matured development targets. Final fitted baselines refit through eligible 2025
  labels subject to the same embargo.
- The configuration and choices are persisted to `artifacts/phase2/frozen.json` before
  scoring 2026. Origins are sampled on the original UTC grid, every 149th quarter at 60
  minutes and every 503rd quarter at secondary leads. The anchor filter is common within
  each lead. The differing lead samples must be considered when ranking across leads.
- E01 is latest eligible Berlin same-clock daily persistence and E14 uses the prior
  calendar week. E16 is a rolling daily and weekly Fourier seasonal regression. E17 uses
  Bolt Mini. Predecessor forecasts enter as a sensitivity reference after checking issue,
  delivery, outcome and auction anchor against the new panel.

2026 is retrospective and has already been inspected in the predecessor research.
Chronos-3's checkpoint was first released in December 2026. Its stated pretraining cutoff
preceded 2026, but possible pre-cutoff German data overlap remains open. 2027 is reserved
for prospective evaluation. The complete population would require more compute and
formal confirmation requires prospective data.

## Scores

Errors use the predicted median. Mean bias is forecast minus realization. Spread-sign
accuracy compares the signs of both deviations from the same day-ahead anchor, with zero
as its own class. Weekly MASE uses the mean absolute 672-quarter naive difference in
development. Calibration is the fraction of realizations at or below each forecast quantile.
WIS weights central 50%, 80% and 90% interval scores and the median. Pinball loss averages
across the seven quantiles. The sparse grid does not support a full CRPS without assumptions
about interpolation and tails, so WIS is reported.

Paired MAE differences use matching issue, delivery and operational lead. The
Diebold–Mariano-style variance uses calendar-day aggregated, centered forecast loss
differentials, with Bartlett HAC lag seven. A circular moving-block bootstrap resamples
seven consecutive calendar days. P-values are two-sided and Holm-adjusted across the
predefined 60-minute family. Secondary leads and regime results remain descriptive.

## Reproduction

```powershell
python -m pip install -e ".[phase2,dev]"
python scripts/verify_manifest.py
python scripts/run_phase2.py smoke
python scripts/run_phase2.py select
python scripts/run_phase2.py evaluate
python scripts/run_phase2.py full_baselines
python scripts/phase2_diagnostics.py embeddings
python scripts/phase2_diagnostics.py layers
python scripts/phase2_diagnostics.py text
python scripts/evaluate_phase2.py
python scripts/verify_phase2.py
```

Provide `--prior-study` with the predecessor's local Phase 7 `predictions_2026.parquet`
to include the historical archive comparisons. The runner can resume a configuration from
completed Parquet partitions and checks the dataset and sample identities. Run outputs and
weights remain local. The optional Qwen text encoder adds about 1.2 GB of checkpoint storage.
