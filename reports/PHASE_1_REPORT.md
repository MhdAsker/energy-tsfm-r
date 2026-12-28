# Phase 1 report

Completed 25 December 2026. Phase 2 was not started.

## 1. Previous data successfully reused

The `adaptive_switching` repository was audited read-only. Its frozen Phase 6 market panel and
weather-run table were copied into this independent repository and verified by SHA-256. The
`battery_trading` repository contained earlier ENTSO-E day-ahead files and acquisition logic,
but no licensed continuous-intraday target or original historical fundamental vintages useful
beyond the newer audited assets. The public GitHub repository was reviewed for provenance; no
remote data were treated as a substitute for verified local files.

## 2–4. New acquisition, exact counts and coverage

No additional large source download was necessary: the latest local verified acquisition was
performed on 25 December 2026 in the predecessor project. Phase 1 adds independent, reproducible
acquisition clients but does not duplicate its raw cache.

| Source / table | Genuine observations | Coverage |
|---|---:|---|
| Netztransparenz ID-AEP | 139,584, no missing prices | Berlin delivery 2023-01-01 00:00 through 2026-12-24 23:45 |
| ENTSO-E day-ahead anchor in panel | 133,676 non-null | 2023–2026 panel; 5,908 unavailable/designed omissions |
| Open-Meteo IFS source table | 162,240 | 338 00Z runs × 4 sites × valid hours; 2024-03-16 through 2026-12-26 |
| IFS features joined to issue-time panel | 97,304 | 27,896 in 2024; 35,040 in 2025; 34,368 in covered 2026 |
| Historical documents | 0 | not acquired |

The delivery grid contains no duplicates or 15-minute gaps. ID-AEP ranges from -4,587.57 to
9,812.33 EUR/MWh; these extreme values were retained. There are 11,399 negative ID-AEP rows.
The common day-ahead spread sample has 133,676 values.

## 5–6. Point-in-time features and exclusions

Deterministic calendar/DST data are verified point-in-time. Lagged ID-AEP, day-ahead price and
archived IFS fields are conservatively reconstructed: D+2 for ID-AEP, start of delivery day for
the day-ahead anchor, and initialization plus eight hours for IFS. Every included feature has
an availability-clock assertion.

ENTSO-E load/renewable forecasts, actual generation, residual load, conventional capacity,
flows, renewable penetration and forecast error were excluded because retrospective API
content did not establish the original vintage. EPEX continuous data, official ID1/ID3,
auctions and order books were unavailable under a verified license. No synthetic values were
inserted.

## 7. Text corpus

No genuine revision-aware, licensed historical market-document corpus exists in the audited
assets. The schema and eligibility code are ready, but empirical text RAG is disabled. A
prospective immutable capture is the scientifically safe next step.

## 8. Defensible target

The defensible open target is Netztransparenz ID-AEP, preferably modeled as its spread to the
known day-ahead price at a 60-minute lead. ID-AEP is not an executable intraday price and does
not establish BESS trading revenue. EPEX products must become separate tasks if licensed.

## 9–10. Chronos-3 and Phase 2 architecture

Chronos-3 Mini supports 32,768-step context, native multivariate/past/future covariates,
text steering and 103 non-crossing quantiles. Its official API explicitly says fine-tuning is
not supported. It therefore does not support the intended native-head or LoRA mechanism.

Recommended Phase 2: frozen Chronos-3 Mini forecasts plus a small external monotone
quantile-residual calibrator using only eligible covariates, retrieved analogues and regime
scores. Call this output calibration, not native fine-tuning. Compare with officially supported
Chronos-2 LoRA and strong classical/XGBoost/TTM baselines. Hidden-state heads remain an
experimental, version-pinned ablation because no stable public representation API is promised.

## 11. Compute

Budget 1–2 GB GPU memory for conservative Mini inference and 2–4 GB for batched feature
extraction; CPU inference is supported. The external head should use under 1 GB. Chronos-2
LoRA should fit in 8–12 GB for modest batches, with 16 GB preferred. Expected times are minutes
for calibrator fitting, hours for full rolling Mini inference and roughly 1–6 GPU-hours for a
small LoRA sweep. These are estimates to be replaced with measured Phase 2 telemetry.

## 12. Limitations

- 2026 was already inspected and is exploratory, not untouched confirmation.
- Chronos-3 training includes data through 15 January 2025; exact German pre-2025 series
  overlap is not ruled out.
- ID-AEP and day-ahead original publication timestamps are conservatively reconstructed.
- Weather coverage begins in March 2024 and uses four equally weighted sites.
- No authentic fundamental forecast-vintage history, licensed executable target, or historical
  text corpus exists.
- Redistribution rights for public raw exports were not established; large files remain local.

## 13. Automated verification

The suite covers future-feature rejection, delayed labels, revisions, point-in-time joins,
DST transitions, 60-minute horizon alignment, split overlap, retrieval continuation maturity,
document publication and training-only regime scaling. At handoff, `pytest` reports **14
passed** and `ruff check .` reports **All checks passed**. Regenerate both results after any
code change.

