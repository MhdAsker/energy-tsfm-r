# Reproduce Phase 9

The source bundle is the user-supplied ECS-12 archive with the SHA-256 recorded in the [study configuration](../configs/experiments/phase_9/ecs12.yaml). The authorized local canonical market and archived IFS panels are unchanged. The archive, licensed source material, realized prices, product forecasts, exact native text, and private model files stay local.

## Forecast and evidence contracts

D1 issues once per event at 18:00 Berlin the prior day and covers 96 quarters. H60 issues one physical hour before each product and carries the same D1 source set. Clock-based source eligibility does not establish an independently verified original historical version. Every source record is tied to the prior Berlin calendar day and modeled availability is at or before the frozen cutoff. Weather comparisons require two eligible initializations at the same valid hour and site. No verified D1 auction receipt or optional point-in-time fundamentals feed was supplied.

The native model uses 288 released history quarters with a 288-step D1 path or 208-step H60 path. Forecast offset is relative to the last released target. The D1 target is absolute ID-AEP. H60 uses a spread where the auction is eligible and forecasts direct ID-AEP for the other 48 requests. Text and no-text paths use the same numerical histories and eligible auction basis. The archived H60 Phase 5A references are matched on exact issue and delivery.

The D1 German adapter is the frozen Phase 7 pre-2026 ridge head on Chronos embeddings and numerical IFS. D1 B04 and B06 alias that existing horizon-compatible model. H60 B04 reconstructs the existing Phase 6 four-site weather Ridge recipe using only its pre-2026 released labels. No benchmark or text method uses the ECS-12 labels in fitting or calibration. The horizon-compatible direct retrieval uses prior released day profiles. Its independent text-versus-numeric control applies the same rounded quantiles for one representative hour per six-hour band, with the earliest covered Berlin hour chosen mechanically. Every neighbor is released and its continuation ends before the reference history begins.

Native text uses the pinned Phase 6 Chronos-3 Mini, Qwen checkpoint and text version 1. The experimental unlocated waypoint still creates a typed Chronos marker. No translation service was called. The local ledger preserves exact statements, physical episode offsets, source IDs, numerical input identity and the compiled interface fingerprint. Forecast paths are shared only for identical histories and exact statements. Empty text uses the identical persisted B02 output.

## Analysis

The first six comparisons in the configuration form a separate Holm family in each clock. D1 uses all 1,152 products and H60 primary comparisons use the 1,104 auction-eligible products. The separate H60 coverage and all-available tables show the direct-price fallback. Equal event-day weighting applies to paired loss deltas. The intervals resample complete event days, and the two-sided exact sign-flip p-values use day-level differences. The nine news-covered dates are a supplementary matched intersection. Regimes, wording and timings are retrospective mechanism diagnostics.

Direction is relative to the issue-eligible auction or, for direct-price forecasts, the last available ID-AEP. Extreme-price errors are reported separately for below-zero and at least €200/MWh. Ramp comparisons use consecutive observations within the same day. The only exact declared event window is N07, 17:15–19:30 UTC, with European scope. A whole-day matched analysis remains available for all dates. The event table separates full coverage, auction-eligible coverage and direct-price fallback. The public heatmap uses 96 products per D1 event and 92 auction-eligible products per H60 event.

## Commands

From the repository root in the existing Phase 6 environment:

~~~powershell
.venv\Scripts\python.exe experiments/phase9/experiment_runner.py materialize --archive C:\path\to\ECS-12_D1_energy_news_benchmark.zip
.venv\Scripts\python.exe experiments/phase9/experiment_runner.py all
.venv\Scripts\python.exe experiments/phase9/statistical_evaluation.py
.venv\Scripts\python.exe experiments/phase9/figures.py
.venv\Scripts\python.exe experiments/phase9/dashboard.py --port 8769
.venv\Scripts\python.exe -m pytest -ra
~~~

The launcher verifies the archive, runs its original materializer, freezes design and numerical reference hashes, and resumes completed arms from verified artifacts. It saves the complete forecast lock before the scorer opens the separate evaluation-only label parquet. The public figures are aggregates. The local price atlas contains both forecast clocks under `artifacts/phase9/local-figures/`. In the replay, move the clock to control forecast issuance, article eligibility, auction availability and realized-price release. The briefing inspector displays the source links, exact native statements and forecast response. [Local replay](http://127.0.0.1:8769/) · [Phase 9 results](../reports/PHASE_9_RESULTS.md)
