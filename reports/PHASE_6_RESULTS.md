# Energy-TSFM-R Phase 6 results

The research phase separates available evidence, linguistic representation and native temporal translation. The evaluation retains the untouched Phase 5A and 5B references. The 2026 data remain exploratory and retrospective. The independent 2027 period remains unscored.

**Decision.** Retain the frozen day-ahead reference and numerical retrieval. Supported vocabulary reduced the harm of the original weather-text adapter, and the synthetic results confirmed that Chronos can follow a known event. The locked market experiments found no reliable incremental value from text.

## Coverage and experimental lock

The mechanism stage used fourteen synthetic cases covering seven mechanisms. Eight pre-2025 issues supported development. The controlled 2025 panel contains 24 representative and eight event-enriched products. The separate offline panel has twelve 2025 weather-revision products. Retrospective scoring reused 120 representative and 32 enriched Phase 5B products and registered 72 additional stratified products for the selected expansion arms. The size of each model intersection appears in the point and paired tables.

The 2025 lock selected the sustained S2 weather translation and a conditional historical median waypoint. It chose a 25% native shift for the possible correction to A06. The two expanded candidates were the analogue waypoint and S4 weather abstention. [Validation lock](../results/phase6/validation-lock.json), [Protocol](../docs/TEXT_STEERING_RESEARCH_PROTOCOL.md)

## Frozen retrospective comparison

| Forecast on the 120 representative products | MAE (€/MWh) |
|---|---:|
| Direct numerical analogue distribution | 32.45 |
| Day-ahead | 32.98 |
| Fixed numerical retrieval B5 | 34.16 |
| Conditional historical median waypoint | 36.01 |
| Native Chronos-3 without text | 36.07 |
| Same-neighbor numerical residual correction to A06 | 36.84 |
| A06 with validation-selected analogue-text correction | 36.99 |
| A06 | 37.02 |
| Phase 5B original analogue text | 39.97 |
| S4 economically constrained translation | 40.16 |
| S2 duration-aware supported weather vocabulary | 43.07 |
| Compact weather numbers | 45.33 |
| Exact Phase 5B revision text | 53.66 |
| Uncertainty-aware weather text | 58.51 |

Supported weather vocabulary improved over exact Phase 5B text by **10.59 €/MWh** (95% seven-day block interval **−17.56 to −3.43**, adjusted **p=0.009**) and still had **7.00** higher MAE than no text (**+2.77 to +11.48**, adjusted **p=0.008**). The analogue waypoint was effectively tied with no text, **−0.06** (**−0.70 to +0.44**), and trailed B5 by **1.85** (**−0.64 to +4.60**). On the 72 expansion products, it worsened MAE relative to no text by **0.49** (**−0.59 to +1.71**) and S4 worsened it by **0.78** (**−1.96 to +3.54**). The analogue waypoint issued 12 statements across all 224 evaluated products. [Matched differences and adjusted p-values](../results/phase6/paired.csv), [Statement-active effects](../results/phase6/active-statement-effects.csv)

The same-neighbor audit reproduced **16,800** release-checked references from **336** issues, retaining all 50 neighbors and their original weights. Direct numerical retrieval beat the analogue waypoint by **3.56 €/MWh** on the 120 representative products (**1.25 to 5.94**, adjusted **p=0.019**). The direct numerical result on this sample does not replace the independently reserved auction reference. Applying a 10% weighted historical residual from the same neighbors to A06 reduced MAE by **0.18** (**−0.40 to +0.03**, adjusted **p=0.486**). [Retrieval parity](../results/phase6/retrieval-parity.json)

Among statement-active issues across the retrospective panels, weather S2 and S4 worsened MAE relative to S0 by **25.42** on 59 issues and **34.27** on 32 issues respectively. The supported weather forecasts followed the declared sign on all 35 S2 and 16 S4 active issues in the representative panel. In that panel, S2 also raised mean pinball loss from **13.96 to 15.42**, while the nominal 90% interval covered **91.7%** versus **93.3%** for S0. Steering compliance and calibrated-looking interval coverage were compatible with worse point and probabilistic scores. [Full scores](../results/phase6/scores.csv)

The locked A06 correction changed representative MAE by **−0.03 €/MWh** (**−0.15 to +0.09**), and the independent-within-year expansion estimate was **+0.19** (**−0.08 to +0.50**). The research result does not support operational text integration. Phase 5A day-ahead remains the reference, with numerical retrieval as the empirically stronger retrieval comparison.

![Matched narrative and translator results](figures/phase6/narrative-and-translator-strategies.png)

## Weather information and external notices

Source verification found a median 72-hour archive gap and a median age since availability of 35.5 hours at issuance. Each site had a preceding run for the same valid hour on 17,520 of the 32,840 eligible deliveries. The archive has four sites and no generation, load or ensemble-spread truth for this study.

| Numerical Ridge evidence on 32,840 products | MAE (€/MWh) |
|---|---:|
| Market and calendar | 36.87 |
| With north onshore levels | 37.54 |
| With four-site levels | 37.70 |
| Four-site levels plus previous archived run change | 38.42 |
| Four-site levels plus change since yesterday | 38.67 |
| Four-site levels plus auction-cutoff change | 37.83 |
| Four-site levels plus seasonal anomaly | 38.00 |
| Four-site levels plus future ramp | 38.12 |
| Four-site levels plus persistence and front-like flags | 37.88 |

These are paired issue-time feature comparisons for one Ridge specification. Weather changes may already be priced in. The results describe this archive and model and do not establish that finer or more informative weather forecasts would also fail. [Weather track scores](../results/phase6/weather-track-scores.csv), [Weather track paired effects](../results/phase6/weather-track-paired.csv)

The new prospective capture registered 85 observed versions, 22 of them new relative to the earlier ledger. The cumulative total is 125 versions from SMARD, Webware REMIT and DWD, preserving the earlier first-seen clocks. The verified historical corpus remains 24 documents and six distinct operational events with zero evaluated overlaps. Historical operational-news effects remain unmeasured. [Prospective source counts](../results/phase6/news-coverage.json)

Additional historical access routes were checked. EEX advertises historical outage and capacity information in its licensed product. ENTSO-E provides authorized bulk file extracts. Neither yielded an authorized, version-matched operational export for this phase. A current or retrospectively revised status alone cannot establish what a historical forecaster saw. [EEX historical product](https://webshop.eex-group.com/data-type/eex-transparency-data-power-rest-api-rt), [ENTSO-E File Library](https://transparencyplatform.zendesk.com/hc/en-us/articles/35960137882129-File-Library-Guide)

## A06 adaptation feasibility

A06 retains a frozen Chronos-3 Mini backbone and a 42,855-parameter external head. The public embedding endpoint has no supported text argument. A private-interface diagnostic extracted matching 512-dimensional context vectors and reproduced the cached A06 no-text vectors. Its controlled comparison uses the same long native encoding window for the text and no-text vectors, with the same frozen A06 head, tabular inputs and historical price context.

| Diagnostic | 12 validation MAE | 16 retrospective MAE |
|---|---:|---:|
| A06 exact cached feature recipe | 38.09 | 28.55 |
| Long-window context without text | 40.14 | 29.09 |
| Same long window with weather hypotheses | 37.77 | 28.99 |
| Same long window with analogue text | 40.36 | 29.09 |

The 2026 analogue condition abstained on all 16 products, so it provides no conditional latent estimate there. The weather contrast is small on the retrospective probe and the exact A06 reference remains stronger. This verifies technical feasibility and gives no reason to train another head. [A06 probe](../results/phase6/adapted-latent-audit.csv)

## Compute, reproducibility and replay

On the representative products, the native forecast took **0.022 s per issue** without text, **0.095 s** for the sparse analogue waypoint, **0.109 s** for S4, and **0.240 s** for the duration-aware S2 arm. In the 48-product audit, the local S3 translation itself averaged **1.27 s per issue** and the separate native call averaged **0.047 s**. All trials used local inference with no paid API use. See the [token and latency study](TEXT_EFFICIENCY_ANALYSIS.md) for controlled length experiments.

The audit reproduced the Phase 5B no-text forecast at 192 common issues to within **0.000018 €/MWh**, kept the saved Phase 5B text results exactly, and checked **1,201** new native statement intervals. The replay contains **4,016** empirical issue-side forecast rows, a separate outcome-release file, and **20,384** native trajectory points from **14** retrospective issues with **seven** switchable configurations. The **528** offline diagnostic forecast rows remain separate. [Public verification summary](../results/phase6/verification.json). Reproducible row-level ledgers and trajectories are generated locally under `artifacts/phase6/`.

![Source evidence and its native target statement](figures/phase6/source-evidence-and-statement.png)

## Answers to the research questions

1. **Was the original deterministic translation appropriate?** The native interface and delayed-label offset were correct. A generic one-quarter waypoint was a poor semantic fit for weather prose with no stated target value.
2. **Does supported vocabulary help?** The duration-aware weather translation improved on the original waypoint, while errors remained above the numerical no-text forecast.
3. **Does LLM translation help?** The local compatible translator mostly abstained and gave no reliable evidence of improvement. The paid official translator remains unmeasured.
4. **Which style worked best?** Compact numbers performed best among the fully evaluated genuine weather prose. The conditional median waypoint was the strongest analogue text candidate and emitted statements rarely.
5. **Does economic interpretation help?** Adding it to factual revisions gave no dependable accuracy gain in the matched 48-product audit.
6. **Does directional guidance bias the forecast?** The full directional narrative overpredicted in the audit. The incremental statement relative to economic wording did not establish a systematic signed bias.
7. **Does paraphrasing matter?** The three equivalent formulations spread same-issue forecast prices by 8.11 €/MWh on average, measured as within-issue standard deviation. The maximum within-issue range was 69.97.
8. **Does the model ignore irrelevant text?** The irrelevant control moved forecasts by 5.48 €/MWh on average in absolute terms. Some mismatched narratives matched no-text accuracy by chance.
9. **Does it detect contradictions?** The conflicting native event condition still changed forecasts and had worse sample MAE than no text. The evidence filter can abstain when the conflict is identified in the structured inputs.
10. **Does timing matter?** Moving supported position rows changed synthetic and market forecast paths. The offset perturbation sometimes improved on a weak original statement, with neither proving useful issue-specific timing.
11. **Does length matter?** Holding facts constant produced modest, nonmonotone error changes. Adding more evidence increased errors sharply for some longer packages.
12. **Which strategy is most efficient?** Numerical S0 dominated the tested length conditions. Among shadows, sparse verified scenarios were substantially cheaper overall than full weather or multi-source prose.
13. **How should retrieval be represented?** The numerical analogue distribution and fixed B5 blend remain stronger references. The analogue median waypoint is a useful prospective sensitivity test for the representation question.
14. **Can steering complement A06?** Native vectors can feed its unchanged external head through the controlled diagnostic. Neither the vector substitution nor the validation-selected output correction demonstrated reliable incremental value.
15. **Did text achieve robust predictive improvement?** The locked 2026 comparisons offer no such evidence.
16. **Which negatives matter?** Equivalent wording and unchanged evidence can induce different errors. Shorter or richer narratives, confident wording, temporal compliance and plausible economic explanations each fail as stand-alone indicators of forecast value.
17. **Is historical news coverage sufficient?** No matched operational notices were available for the evaluated historical products. The prospective evidence ledger grew and can support later collection.
18. **Which policies merit independent testing?** Locked numerical references, plus duration-aware, explicitly abstaining and historical-median shadows if capacity permits. Phase 6 ends before any prospective outcomes are accessed. [2027 protocol](../docs/PROSPECTIVE_EVALUATION_PROTOCOL.md), [Machine-readable freeze](../results/phase6/prospective-lock.json)
