# Phase 6 narrative strategy comparison

## Representative 2025 validation

| Narrative or baseline | Strategy | MAE (€/MWh) |
|---|---|---:|
| S0 | No text | 26.52 |
| N1 | Compact weather numbers | 33.63 |
| N2 | Factual same-hour weather | 37.55 |
| N3 | Temporal weather development | 39.87 |
| N4 | Phase 5B factual revisions | 43.76 |
| N5 | Economic interpretation | 43.98 |
| N6 | Directional hypothesis | 37.21 |
| N7 | Uncertainty-aware revision narration | 45.73 |
| N8 | Original historical analogue narrative | 26.25 |
| N9 | Structured multi-source briefing | 70.67 |
| N10 | Duration-aware minimal supported weather statement | 31.35 |
| N10 | Conditional historical median waypoint | 25.08 |

There are 24 common issues in this table. N1 was the best full-coverage weather prose arm at validation. The analogue scenario waypoint and the original analogue narrative were the best textual candidates by validation MAE. The optional fixed correction to A06 chose weight 0.25 on the scenario waypoint’s shift from native no text. It scored 25.30 €/MWh versus 25.75 for A06 in the same validation panel. Selection and validation results share the same small panel. [Frozen choices](../results/phase6/validation-lock.json)

The architecture controls distinguish the A06 external head, the B5 numerical blend, and native forecasting. The analogue text variants derive from the same weighted spread distribution used by the numerical prior. Detailed prose also lists up to eight released nearest continuations as examples, with their IDs and release timestamps saved separately. The output depends on the native forecast interface, so a forecast difference cannot be attributed solely to language.

## 2026 retrospective results

The compact weather representation reached **45.33 €/MWh**, ahead of the exact Phase 5B revision text at **53.66** and the uncertainty-aware narrative at **58.51** on the 120 representative products. Native no text scored **36.07**. The more promising historical-median waypoint scored **36.01** and invoked text on only a small fraction of issues.

On the 48-product audit, the economic N5 interpretation scored **63.67 €/MWh** and the directional N6 scored **56.92**. The underlying factual revision text scored **63.14**. These point differences do not establish incremental value from economic interpretation or an explicit directional instruction. The inherited N6 template overpredicted by **12.62 €/MWh** on average. Its severe errors include upward shifts on products whose language hypothesized downward pressure. [Bias and case analysis](STEERING_FAILURE_ANALYSIS.md), [Matched scores](../results/phase6/scores.csv)

On the 120 representative issues, the direct weighted numerical retrieval distribution scored **32.45**, B5 scored **34.16**, the conditional native waypoint scored **36.01**, and the original analogue narrative scored **39.97**. The same-neighbor A06 residual correction scored **36.84**. Source verification reproduced the exact 50-neighbor weighted distribution per registered issue before applying the residual calculation. [Neighbor parity](../results/phase6/retrieval-parity.json), [Paired effects](../results/phase6/paired.csv)

![Retrieval across revisions, bias and cost](figures/phase6/revision-bias-latency.png)
