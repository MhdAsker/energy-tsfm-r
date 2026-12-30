# ECS-12 temporal localization

N07 is the only case with an exact source-reported delivery window. F029 describes rapid **European** solar generation change between **19:15 and 21:30 Berlin** on 12 August 2026. A separate qualitative outlook placed the eclipse in a broad evening window. A separate reported German quantity does not establish an exact German production or price curve. None of the other eleven cases defines an exact event window from the available sources.

The registered segments contain 77 pre-window, nine in-window, and ten post-window products. An absolute forecast shift measures displacement from matched native no-text forecasts. A change in absolute error measures forecasting usefulness. An off-window shift is potential spillover. For the dedicated comparison, the same source sentence enters the same waypoint carrier with or without the exact position marker. When the source interval is outside the short early H60 path, both dedicated treatments abstain on that path. T04 can add other factual text and changes beyond positioning.

| Clock and treatment | Mean absolute shift inside | Mean absolute shift outside | Δ MAE inside | Δ MAE outside |
|---|---:|---:|---:|---:|
| D1 · Factual prose | 2.07 | 2.54 | −1.23 | +1.34 |
| D1 · Full temporal briefing | 18.71 | 8.17 | +5.02 | +4.89 |
| D1 · Scope sentence with no position marker | 2.15 | 3.32 | +0.44 | −0.12 |
| D1 · Same scope sentence with position marker | 2.43 | 2.34 | +0.57 | +0.01 |
| H60 · Factual prose | 0.97 | 0.46 | −0.97 | −0.16 |
| H60 · Full temporal briefing | 2.16 | 0.89 | −2.16 | −0.25 |
| H60 · Scope sentence with no position marker | 0.59 | 0.31 | −0.59 | −0.08 |
| H60 · Same scope sentence with position marker | 0.38 | 0.32 | +0.11 | +0.06 |

Shifts and changes are in €/MWh. The comparison uses the full 96-product event replay for each clock and has 87 off-window products. Both dedicated H60 treatments abstained on the same four early products. The D1 marker increased the ratio of in-window to off-window displacement from 0.65 to 1.04. It still raised error inside the window. The full D1 temporal brief produced the clearest concentration, with a large downward shift and substantial spillover, and worsened MAE across all three segments. The full H60 temporal brief reduced in-window error slightly, but the isolated marker worsened it relative to the same unlocated sentence. There is one day in each comparison, so a cluster interval is unavailable.

No boundary derives from realized prices. The source version is reconstructed and the localization result represents one event. [Segment-level table](../results/phase9/temporal_localization.csv) · [Temporal figure](../results/phase9/figures/eclipse-localization.svg)
