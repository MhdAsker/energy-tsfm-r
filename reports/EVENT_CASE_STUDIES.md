# ECS-10 event case studies

The ten 2026 delivery dates were chosen for their contemporaneous evidence and contrasting mechanisms. Each contributes 96 quarter-hours to each clock before benchmark-specific exclusions. They support investigation of forecast behavior on distinct historical episodes. The rows below describe what would have been admissible at the frozen briefing and which interpretations remain hypotheses.

| Case | Berlin delivery day | Admissible evidence and its limits |
|---|---|---|
| E01 | 9 Jan | Winter storm guidance described strong winds, snow, and regional icing risk. The event could simultaneously affect load and wind generation availability. The source does not establish a net price direction. |
| E02 | 11 Feb | Specialist reporting supplied next-day wind and demand and a residual-load revision. Lower expected residual load is an economic mechanism. The report leaves auction pricing and incremental spread response uncertain. |
| E03 | 3 Mar | A dated company announcement documented a Qatar LNG halt. Reported TTF figures are earlier market observations. The weaker media arm contains the gas-market figures. The stronger arm still has the company announcement. |
| E04 | 14 Apr | Evidence includes weak German wind and changed French nuclear return schedules. Nominal asset capacity is separate from delivered output. The nuclear revisions concern return dates. Earlier returns can offset the wind hypothesis. |
| E05 | 1 May | Clear and dry weather and the public holiday support a conditional downward pressure hypothesis. No contemporaneous German power-demand or PV-output quantity is inferred from this combination. |
| E06 | 25 Jun | Heat guidance coincided with reports on French nuclear cooling. The reported June 24 output loss stays a previous-day observation. A possible later heatwave peak stays a later-episode forecast. |
| E07 | 30 Jul | Weather guidance described a moving storm transition after heat. Maximum gusts are forecasts for local conditions. They do not establish a national renewable generation quantity or a price direction. |
| E08 | 29 Aug | A dated operator update documented Baltic Cable repairs. There is no verified restoration clock or signed flow effect in the briefing. An outage in the reconstructed arm may alter feasible exchange. |
| E09 | 24 Oct | A dated outlook described a multi-day storm sequence. Later storm phases are distinguished from the target day. Forecast wind resource and constraints may move in different directions. |
| E10 | 10 Nov | Low wind and weak solar resources motivated an upward pressure hypothesis. Stable scarcity can be reflected in the auction. The scenario remains conditional on supply offsets and demand. |

Same-hour weather revisions are quantified from the eligible IFS run pair where the local archive supports it. A D1 briefing without a comparable run stays at the factual baseline in the revision arm. Some H60 products acquire a comparable pair later, visible in the replay as issue-time weather. The headline text comparison uses the frozen D1 briefing.

## Compact facts against the matched native forecast

The mean absolute errors below use all 96 products for each event and clock. The H60 cohort includes four direct-price forecasts per event. It is separate from the 920-product day-ahead comparison.

| Case | D1 no text → compact | H60 no text → compact |
|---|---:|---:|
| E01 | 54.63 → 38.78 | 20.96 → 20.04 |
| E02 | 18.75 → 19.96 | 15.70 → 16.60 |
| E03 | 56.13 → 46.28 | 25.64 → 25.46 |
| E04 | 53.01 → 57.91 | 32.98 → 28.64 |
| E05 | 120.67 → 113.50 | 107.55 → 109.41 |
| E06 | 38.95 → 53.56 | 34.07 → 33.61 |
| E07 | 45.47 → 47.16 | 34.03 → 33.53 |
| E08 | 89.69 → 76.59 | 31.28 → 30.69 |
| E09 | 137.39 → 145.80 | 75.86 → 40.83 |
| E10 | 109.42 → 134.72 | 39.96 → 43.05 |

E09 accounts for much of the H60 compact-text improvement. The same text increased D1 error on that date. E10 showed the opposite model-ranking problem at D1. The native model scored 109.42 and the adapter scored 178.34, although the adapter led across all ten dates. The E05 directional hypothesis raised D1 MAE from 114.32 to 126.33, and E10's raised it from 150.93 to 190.99. The small number of events within each mechanism supports case-specific comparisons.

The table of [all event scores](../results/phase7/event-scores.csv) describes point and probabilistic errors on each event. The [event-strategy heatmap](../results/phase7/figures/event-strategy-heatmap.svg) uses changes from frozen native no-text forecasts. Open the [locally hosted replay](../docs/PHASE_7_ECS10_REPRODUCTION.md) for released price curves, source URLs and clocks, the issue-eligible forecast vintages, the selected neighbors, and edits to the briefing.
