# Data-source audit

Audit date: 25 December 2026. Existing repositories were inspected read-only. No credentials
were copied into this repository.

## Reused empirical assets

| Asset | Source | Rows / files | Coverage | Integrity class |
|---|---|---:|---|---|
| ID-AEP | Netztransparenz public UTC CSV | 139,584 values | 2023-01-01 00:00 to 2026-12-24 23:45 Europe/Berlin | conservative D+2 availability; no original revision clock |
| Day-ahead panel values | ENTSO-E A44, SDAC sequence 1 | 133,676 non-null quarter-hours | within same delivery panel | conservative delivery-day availability; latest archive, not original publication vintage |
| IFS weather panel values | Open-Meteo Single Runs / ECMWF IFS 00Z | 97,304 quarter-hours | 2024-03-16 onward, complete in 2025 and covered 2026 | identifiable runs; initialization + 8 h reconstructed availability |
| Weather source table | same | 162,240 rows, 338 runs, four sites | valid hours 2024-03-16 to 2026-12-26 | archived explicit run time |
| Raw predecessor cache | Netztransparenz, ENTSO-E, Open-Meteo | 1,092 files, 40.8 MB in Phase 6 cache | source-specific | retained only in predecessor; not duplicated here |

The source Parquet SHA-256 values are
`1aff13ce8a3b5cc4ebfab94ec8b4302d5c7a892e1a84818701dfefeebdda5343`
for the market panel and
`e5ead6299a26ab8b0c38e3d6d13c83e1245ce9814d390b96489ebc61ac4ed066`
for weather runs. The copied files are re-hashed in the manifest.

Annual counts are 35,040 (2023), 35,136 (2024 leap year), 35,040 (2025), and 34,368
(2026 through 24 December). The UTC grid has no duplicates or 15-minute gaps. ID-AEP has
11,399 negative observations; day-ahead has 7,136. These are descriptive checks, not model
results.

## Source decisions

| Source | Finding | Phase 1 decision |
|---|---|---|
| Netztransparenz | Public ID-AEP export is genuine and complete, but latest CSV lacks original publication/revision timestamps. Official methodology describes D+1 release. | Use label with conservative start-of-D+2 availability; classify as conservatively reconstructed. |
| ENTSO-E | A44 prices and A65/A69/A75 fundamentals are accessible with a token. Retrospective forecast responses can be revised and do not prove original vintage. | Use day-ahead as a conservative anchor. Exclude load/wind/solar forecasts, actual generation and flows from principal features. |
| SMARD | Convenient validated German fundamentals; not an original forecast-vintage archive. Some wholesale-price licensing is under review. | Cross-check/acquisition adapter later; no Phase 1 empirical feature. |
| Open-Meteo Single Runs | Explicit archived initialization runs and useful weather variables; history begins in March 2024 for requested IFS runs. | Include with 8-hour dissemination margin and four-site equal mean. |
| DWD | Observations and some forecast products exist, but no normalized historical operational-vintage corpus was acquired. | Research-use candidate; not included. |
| EEX Transparency / REMIT | Public messages exist but retention, bulk access, revisions and text licensing require a dedicated capture. | No historical corpus; prospective capture recommended. |
| EPEX SPOT | Authoritative continuous trades, ID1/ID3, auctions and order books are commercial/license specific. | Not acquired. Do not equate ID-AEP with EPEX targets or executable prices. |
| Energy-Charts | Useful retrospective generation/price series, not an original issue-time forecast archive. | Diagnostic cross-check only; not included. |

## Variables available for the principal experiment

Eligible: delayed ID-AEP history, day-ahead price, lagged day-ahead comparator, calendar/DST
features, and archived IFS wind speed, temperature, irradiance and cloud cover where covered.
Calendar features are deterministic. Weather fields are genuine forecasts but reconstructed
as available eight hours after model initialization.

Excluded: authentic wind/solar generation forecasts, load forecasts, residual load,
conventional availability, flows, renewable penetration and forecast error. They are valuable,
but the audited APIs expose current archive content rather than proven original vintages.
Realized generation is not substituted for a forecast. Missing fields are not synthesized.

## Historical text

No genuine, licensed, revision-aware historical TSO/outage/REMIT/weather-bulletin corpus was
found locally or acquired. The document table therefore has zero empirical documents and text
RAG is disabled. A prospective immutable capture may store permitted metadata, links and
excerpts, subject to terms; retrospective summaries must never be backdated.

