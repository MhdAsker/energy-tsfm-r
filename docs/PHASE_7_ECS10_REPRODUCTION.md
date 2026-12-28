# Reproduce Phase 7

Phase 7 uses the ECS-10 bundle pinned in [the study configuration](../configs/experiments/phase_7/ecs10.yaml). The public main branch carries the experiments, replay code, and results aggregated by event, clock, and strategy. ECS-10 source records, study narratives, site-level forecast vintages, neighbor ledgers, model artifacts, product forecasts, and prices stay in the local workspace. The supplied [ECS-10 archive](https://raw.githubusercontent.com/MhdAsker/energy-tsfm-r/phase7-ecs10/research/phase7/ECS-10_energy_event_benchmark.zip) contains case and evidence registries and its materializer. It has no realized prices.

## Local prerequisites

- Python with the existing Phase 6 and development extras, installed with `python -m pip install -e ".[phase6,dev]"`.
- The authorized local `data/processed/market_panel.parquet` and `weather_runs.parquet` snapshots listed in the [Phase 1 manifest](../data/manifests/phase1.json).
- The frozen Phase 5A census forecasts and Phase 5B baseline verification file, native Chronos-3 Mini interface metadata, existing model snapshots and pinned Qwen embedding checkpoint, and the frozen Phase 3 final LoRA artifact. The Phase 5A references are checked using the same baseline verifier as Phase 5B. Restore the original artifacts using the [training protocol](TRAINING_PROTOCOL.md), [Phase 5A report](../reports/PHASE_5A_RESULTS.md), and [Phase 6 protocol](TEXT_STEERING_RESEARCH_PROTOCOL.md).

## Run

```bash
python scripts/run_phase7.py
python -m pytest
python scripts/phase7_dashboard.py --port 8767
```

Open [the local replay](http://127.0.0.1:8767). The default replay clock is the first forecast issuance. Move it forward or select **After outcome release** to examine retrospective errors. The model endpoint accepts edits and passes issued features and released history to native inference. The replay endpoint serves targets only after their recorded release. The released retrospective auction view is separate from the model's issue-eligible auction view.

The runner downloads the pinned archive if needed, verifies its SHA-256, checks extraction paths, and executes the original `ecs10/code/materialize.py`. Use `--local-zip` with an existing archive and `--reuse-materialized` to skip materialization. Use `--materialize-only` for the supplied data join. The archive and materialized inputs are local under `artifacts/phase7`.

The two stages of native inference cache each arm by input and recipe hashes. Requests with identical released histories and statements share a batched forecast path. Market and weather inputs for the D1 model are cut off before 2026. A separate numerical stage reproduces the matched analogues and locks its artifacts. The scorer verifies input and forecast hashes and writes the finalized forecast lock before reading the evaluation-only target file. Re-running the plotting script consumes only aggregate CSVs.

## Information clocks

| Information | Admissibility |
|---|---|
| Cases and products | Exactly the ten local delivery days listed in the bundle |
| Briefing | Previous-day 18:00 Berlin for both forecast modes |
| H60 issue | Exactly 60 physical minutes before each product |
| Historical target | Recorded conservative release at or before issue |
| Latest and preceding weather | Same valid hour and site, both available by issue under the later of recorded availability and IFS initialization plus eight hours |
| Auction | Availability at or before issue with canonical clock or verified receipt |
| Historical analogue continuation | Fully released by retrieval and ending before the query history begins |
| Realized price | Separate retrospective scoring ledger and release-filtered replay |

No separate verified day-ahead receipt was supplied. The conservative clock admits no D1 auctions and admits 920 H60 auctions. The other 40 H60 requests use a direct-price model and have a separate score cohort. The local canonical panel provides a clocked reference auction for 920 of 960 products, so after-release auction curves also have 40 gaps. Actual-price forecasts use 288 historical quarter-hours and the physical distance from the latest released target. D1 uses a 288-step native path and H60 uses 208 steps.

## Result tables

| Table | Contents |
|---|---|
| [metrics.csv](../results/phase7/metrics.csv) | Point, direction, extreme and interval metrics by mode and admissible cohort |
| [paired.csv](../results/phase7/paired.csv) | Matched changes, date bootstrap intervals, exact sign-flip p-values and primary Holm adjustment |
| [benchmark-paired.csv](../results/phase7/benchmark-paired.csv) | H60 versus eligible DA and D1 versus the pre-2026 adapter, product matched |
| [event-scores.csv](../results/phase7/event-scores.csv) | Event-level aggregate scores for each main method |
| [hourly-errors.csv](../results/phase7/hourly-errors.csv) | Aggregate hourly errors and signed biases |
| [news.csv](../results/phase7/news.csv) | Matched news increments on dates with eligible category facts |
| [sensitivity.csv](../results/phase7/sensitivity.csv) | Text-induced price shifts, directional response, and matched score differences |
| [inference.csv](../results/phase7/inference.csv) | Measured native batch times per path, embedding time and word count |

The study is a purposive retrospective exercise. The [prospective protocol](PROSPECTIVE_EVALUATION_PROTOCOL.md) governs 2027 separately.
