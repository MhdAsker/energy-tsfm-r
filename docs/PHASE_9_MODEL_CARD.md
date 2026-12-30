# Phase 9 model card

## Product and methods

Energy-TSFM-R forecasts German DE-LU quarter-hour ID-AEP in €/MWh. The primary retrospective forecast clock is 18:00 Berlin on the day before delivery. H60 is a separate experiment that uses the same prior-day briefing with refreshed release-eligible numerical inputs.

The native backbone is Chronos-3 Mini at the Phase 6 lock, conditioned through text interface version 1 with the locally pinned Qwen embedding checkpoint. Native paths and predictive quantiles are shared with the no-text reference. The D1 numerical reference is the existing Germany-adapted Phase 7 head with archived weather. H60 adds the frozen Phase 5A numerical models and a reproduction of the Phase 6 weather-only increment recipe. The study also tests a separate matched historical scenario as text or numeric quantiles.

## Appropriate interpretation

The 12 dates are purposively selected retrospective cases. Their quarter-hour outcomes are not independent events. Text sensitivity can reflect phrasing, tokenization, the statement carrier, non-market data, or interaction with the history window. None establishes that the model understands energy fundamentals. The sole exact localized window refers to European eclipse-related generation change, with no verified German quarter-hour relationship inferred from it.

Only chronology-supported facts enter the ordinary arms. Operational and geopolitical coverage is reconstructed. No original historical version is certified. Prospective references, hypotheses and the independent 2027 issue period remain untouched. Forecasts are research outputs. The ID-AEP series does not establish an executable trade price.

[Results](../reports/PHASE_9_RESULTS.md) · [Study methodology](PHASE_9_RESEARCH_METHODOLOGY.md) · [Frozen native model details](../results/phase6/prospective-lock.json)
