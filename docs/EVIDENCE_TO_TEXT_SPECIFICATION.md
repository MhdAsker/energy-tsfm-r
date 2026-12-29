# Phase 8 evidence-to-text specification

The observations and issue-side inputs have separate local SQLite stores. Each input record is versioned by source and item key. The schema stores variable, evidence role, geography, value and unit, effective period, source URL, receipt hash, publication, acquisition, initialization and availability clocks, uncertainty, source status, event identity, and optional prior reference and economic mechanism. Deterministic aggregated facts record the exact supporting input versions and preserve valid-hour scope. Editorial metadata and unverified interpretations do not enter the principal brief.

## Daily compact challenger

Freeze the next delivery day's factual briefing at **18:00 Europe/Berlin** and reuse it across that day's H60 issues. The issue's numerical weather and day-ahead inputs can update under their normal as-of rules. The brief takes up to eight wind and irradiance facts from four six-hour Berlin blocks. Values are equal-weight site and hour means over complete four-site observations for the block. The archive stores all five weather variables, resolutions and actual model initializations. A block crossing a clock change uses the physical hours in that local block. An unavailable field creates no replacement fact.

The compact representation inherits the Phase 7 fact grammar. Its source selection is automated and differs from the Phase 7 curated event dossiers. Factual prose and the equivalent paraphrase preserve the values, roles, units, effective times and scope. The encoder is warmed after the briefing cutoff using the exact frozen text. For an issue with unavailable text embedding or evidence, each affected challenger copies S0 and records the abstention reason.

| Arm | Native or numerical representation |
|---|---|
| T0 / S0 | Identical native no-text control |
| T1 | Frozen compact facts with an unlocated waypoint carrier |
| T2 | Identical facts expressed in prose |
| T3 | T2 plus up to six same-valid-hour prior-run comparisons |
| T4 | T2 plus explicit deterministic forecast uncertainty and limits |
| T5 | T2 plus conditional physical mechanisms, with no price direction inferred from weather |
| T6 | T1 plus admitted structured operations after separate news qualification and prospective registration |
| T7 | Weighted historical spread quantiles expressed to two decimals using the native text path |
| T8 | The same weighted neighbors and two-decimal quantiles used as a numerical distribution with issue-visible auction |
| T1 paraphrase | A predeclared alternate rendering of T1 facts |
| B5 plus news | Exploratory fixed increment from T6 minus T1 added to B5 after qualification |

T3 computes current minus preceding eligible IFS run at the same valid hour and site. For wind direction it uses the shortest signed angular difference. It preserves current and prior initialization and availability. Where only some hours have both runs, the record marks the supported hours. A deterministic forecast and a DWD severity code do not supply a forecast distribution.

The two legacy Phase 6 weather translators retain their frozen native statement logic. To respect the Phase 8 evidence boundary they require corroborating independent, published net-load revisions before using a directional statement. When unavailable they abstain to S0. The duration-aware recipe retains its fixed Phase 5B thresholds and compares the same run pair at each successive valid hour. The conditional historical-median waypoint uses the original normalized median threshold.

## Chronos interface and experimental controls

The local model uses `Chronos3Pipeline.predict_df(..., text=ForecastTexts(...))` with native text version 1. Each `ItemTranslation` names the last observable target timestamp. Episode offsets count physical quarters from the first predicted quarter after that timestamp. The pinned Qwen checkpoint embeds native series text and marker rows. Quantile heads, model weights, context, path length and native toggles stay fixed across T0–T7.

Chronos 3.0 has no neutral “market fact” type. The nominally unlocated waypoint still creates a typed marker and known future position row in the native encoding. Its sentence also enters the target series embedding. This means a difference against S0 combines text content with using the carrier at all. The pre-2027 controls vary value, equivalent wording, repetition, a non-market sentence, marker type, position, and opposing instructions. None establishes that the model understands energy fundamentals or supplies evidence about genuine 2027 performance.

[Prospective text steering protocol](PROSPECTIVE_TEXT_STEERING_PROTOCOL.md) · [Native Phase 6 audit](NATIVE_TRANSLATION_AUDIT.md) · [Phase 7 results](../reports/PHASE_7_RESULTS.md)
