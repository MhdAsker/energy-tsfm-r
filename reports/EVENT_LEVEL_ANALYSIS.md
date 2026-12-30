# ECS-12 event-level analysis

The 12 2026 dates were selected for contrasting circumstances in preceding-day source records. Each contributes 96 delivery quarters to each forecast clock. The H60 matched numerical reference intersection has 92 quarters per day. The rows below describe eligible evidence and its limits, independent of observed performance.

| Case | Berlin delivery date | Principal point-in-time comparison |
|---|---|---|
| N01 | 19 Jan | A cold, calm-weather case tests wind and heating context. It has no eligible independent operational-news increment. |
| N02 | 18 Feb | A German gas supply assurance is a prior statement about adequacy. It supplies neither a power-market outage nor an intraday price path. |
| N03 | 9 Apr | Prior-day fuel-market reactions followed a reported ceasefire announcement. The case lacks coverage in the stronger archive tier. |
| N04 | 12 May | A reduced NordLink transfer figure changes feasible exchanges. The German quarter-hour dispatch and flow direction are not established. |
| N05 | 24 May | Sunny Pentecost combines weather and a known calendar condition. It serves as a weather and calendar control. |
| N06 | 14 Jul | Heat and French nuclear cooling restrictions supply competing demand and regional availability channels. National French conditions do not establish realized German imports. |
| N07 | 12 Aug | The reconstructed European eclipse window allows a timed analysis. German PV reduction estimates and French nuclear constraints have separate reported scopes. |
| N08 | 3 Sep | Partial lignite restoration was announced under an evolving plant situation. A nominal fleet figure does not imply realized dispatch. |
| N09 | 15 Sep | A Nordic link outage and a German regional weather contrast provide distinct context. The source does not establish a German quarter-hour transmission effect. |
| N10 | 2 Oct | Norwegian winter gas readiness describes conditional supply capacity. It does not specify the German electricity-market clearing path. |
| N11 | 4 Nov | A storage comparison is a reported relative condition. The headline does not establish a same-day shortfall or a realized price response. |
| N12 | 8 Dec | Freezing precipitation and a regional temperature contrast serve as a weather-only control. |

## Matched MAE by event

| Case | D1 native | D1 trend text | H60 native | H60 balanced text + retrieval | H60 frozen numerical retrieval |
|---|---:|---:|---:|---:|---:|
| N01 | 17.63 | 17.09 | 30.81 | 25.10 | 23.08 |
| N02 | 26.06 | 27.99 | 22.97 | 16.17 | 19.17 |
| N03 | 66.64 | 61.35 | 15.43 | 15.16 | 22.27 |
| N04 | 27.94 | 27.73 | 23.31 | 25.26 | 20.63 |
| N05 | 79.02 | 73.24 | 25.52 | 16.02 | 20.37 |
| N06 | 33.72 | 41.79 | 34.12 | 34.55 | 35.14 |
| N07 | 24.66 | 25.76 | 29.76 | 28.47 | 25.93 |
| N08 | 29.25 | 32.80 | 38.74 | 33.68 | 37.12 |
| N09 | 34.69 | 36.56 | 36.49 | 31.37 | 35.69 |
| N10 | 125.15 | 44.49 | 25.51 | 32.87 | 24.93 |
| N11 | 39.96 | 33.82 | 42.30 | 29.38 | 26.95 |
| N12 | 145.90 | 123.38 | 62.28 | 67.43 | 65.85 |

D1 rows use 96 products each and H60 rows use the same 92 auction-eligible products per day. Units are €/MWh. N10 accounts for much of the D1 text advantage. Compact facts cut MAE on that date from 125.15 to 46.07. Their mean difference versus native was −7.72 across 12 dates and −1.24 with N10 omitted as a sensitivity check. N10 H60 shows the opposite pattern for the highest-ranked H60 text-plus-retrieval cell.

On N03, minimal text raised MAE from 66.64 to 133.19 at D1 and from 15.43 to 36.02 at H60. N05 shows the importance of separating content and clock. Compact context raised H60 MAE from 25.52 to 38.39, while balanced text with retrieval scored 16.02. N06 and N12 show that the lowest pooled H60 arm can still deteriorate on individual dates. For N07, evaluate the reported European window separately from the whole-day result. [Eclipse analysis](TEMPORAL_LOCALIZATION_ANALYSIS.md)

[Event-level aggregate scores](../results/phase9/event_level_metrics.csv) · [Event-strategy heatmap](../results/phase9/figures/event-strategy-heatmap.svg) · [Local event price curves](../docs/PHASE_9_RESEARCH_METHODOLOGY.md)
