# Energy-TSFM-R Phase 8 readiness

Phase 8 adds a separate prospective compact-facts challenger to the existing German quarter-hour forecasting protocol. The independent issue window is **1 January through 31 December 2027 UTC**. The principal compact comparison is against the same native Chronos-3 Mini forecast without text. No 2027 issues or outcomes have been used for the engineering results here.

## Engineering verification

Nine pre-2027 issues persisted all 19 branch dispositions and passed label maturity, restart deduplication and digest-chain checks. A06, B5 and B8 reproduced the frozen Phase 5A point forecasts on all nine issues within **0.001 €/MWh**. Median issue compute took **1.56 seconds** and the maximum was **6.40 seconds** with prepared daily text. Three cold text preparations took **57–93 seconds**, which motivates preparation before the issue window. An additional pre-2027 engineering run against actual locally captured receipts used **288** released historical quarters and issued the numerical references and native S0 in **5.23 seconds**. It abstained from compact text because the frozen briefing cutoff preceded the first suitable capture. The browser check verified both modes, release masking, text and neighbor inspection, and mobile width. [Engineering verification](../results/phase8/engineering.json) · [Source verification](../results/phase8/source-verification.json)

## What is ready

- The clocked worker writes durable issue dispositions, available branches, provenance, exact native text, quantiles, retrieval releases and timings. It logs missed slots after offline periods and binds each ledger to its mode and experiment identity.
- The public data path captures SMARD day-ahead prices, Netztransparenz ID-AEP, explicit IFS vintages, DWD CAP warnings, and SMARD and REMIT notice metadata. The 1,012 matched SMARD auction prices agreed exactly with the existing historical ENTSO-E panel.
- The principal compact strategy and its wording controls use a previous-day Berlin briefing. Static text embeddings are prepared outside the issue window. Numerical and no-text branches can issue when a static text embedding is unavailable.
- A06, B5, the compatible B8 recipe, and the original Phase 6 native recipes are carried forward as shadow branches. The registered auction point remains the benchmark. The published registration keeps the configurations, reference hashes and evaluation families distinct.
- The observatory displays issuance and resource health, source clocks and outages, weather-vintage changes, original evidence links, exact Chronos inputs, historical neighbours, prediction intervals and matured scores. It distinguishes retrospective ECS-10 replay, engineering issues and genuine live records.

## What remains conditional

Authenticated ENTSO-E day-ahead, load and renewable collection requires an authorized token test. SMARD supplied matched auction coverage for the acquisition probe. DWD and the REMIT index provide verified public metadata feeds. Comprehensive original-vintage collection for plant availability, cross-border restrictions, gas and LNG, industrial demand and regulation still depends on authorized operator feeds or reviewed inbox submissions. The weather feed is deterministic and does not provide qualified ensemble uncertainty.

The original duration-aware weather text branches abstain when independently published evidence cannot corroborate the legacy direction hypothesis. News stays collection-only until the separately registered T6 qualification conditions are met. Long outages remain missing-issue periods, and label recovery preserves actual acquisition time.

## Native mechanism findings

The pre-2027 controls isolate changes in numerical values, semantics, phrasing, repetition, type, direction and physical position. The unlocated waypoint still changes the model input through a typed marker and target-series embedding. Across three fixtures, a change from 6 to 16 m/s moved the target forecast by **0.73 €/MWh** in mean absolute terms. Equivalent wording moved it by **14.88**, repetition by **4.41**, and a non-market sentence by **5.73**. Strong bullish wording gave a mean signed shift of **−1.82** on these fixtures. Those controls can also move nearby forecasts. The diagnostics measure native sensitivity, with no inference about knowledge of market fundamentals. [Aggregate native diagnostics](../results/phase8/native-diagnostics.csv)

## Start the study

```powershell
.venv\Scripts\python.exe -u scripts/run_phase8.py start
```

Run this command from the repository root with the frozen private local artifacts. Start the dashboard separately with `scripts/phase8_dashboard.py --port 8768`. A managed restart policy, persistent storage, correct UTC clock and an online host are required for uninterrupted issuance.

[Operations and recovery](../docs/PHASE_8_OPERATIONS.md) · [Prospective registration](../results/phase8/registration.json) · [Text steering protocol](../docs/PROSPECTIVE_TEXT_STEERING_PROTOCOL.md) · [Evidence specification](../docs/EVIDENCE_TO_TEXT_SPECIFICATION.md) · [Source register](../docs/DATA_COLLECTION_SOURCE_REGISTER.md)
