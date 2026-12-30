# Energy-TSFM-R

Research code and results for **German quarter-hour electricity-price forecasting** at a 60-minute lead and from 18:00 Berlin the previous day. The project tests frozen time-series foundation models, compact energy adaptation, historical analogue retrieval, adaptive ensembles, and native Chronos-3 text steering.

**Latest results through Phase 9.** On 1,152 ECS-12 D1 products, comparative trend text scored **45.50 €/MWh** MAE versus **54.22** for native Chronos-3 without text and **49.37** for the German numerical adapter. On 1,104 auction-eligible H60 products, balanced text with retrieval scored **29.62** in the exploratory strategy sweep, versus **29.76** for frozen numerical retrieval and **30.98** for day-ahead. None of the predeclared ECS-12 contrasts passed Holm correction. Day-ahead remains the selected reference for the independent, unscored 2027 evaluation. [Phase 9 results](reports/PHASE_9_RESULTS.md)

## Results at a glance

| Phase | Evaluation | Main result | Details |
|---|---|---|---|
| 1 · Data foundations | 139,584 quarter-hours from 2023 to 24 December 2026 | 133,676 issue-eligible day-ahead anchors and 97,304 rows with archived weather features | [Report](reports/PHASE_1_REPORT.md) |
| 2 · Zero-shot foundation models | 221 matched 2026 products | Chronos-3 Mini spread MAE **34.97**, RMSE **84.48**, and WIS **23.85**. Day-ahead MAE was **34.27** and spread XGBoost **35.60**. | [Report](reports/PHASE_2_RESULTS.md) · [Tables](results/phase2/) |
| 3 · Energy adaptation | 221 matched and 32,840 census products | A06 reached **33.85** MAE on the matched sample and **38.13** on the census. Its external head used **42,855** trainable parameters and fit in **1.30 s** after feature caching. | [Report](reports/PHASE_3_RESULTS.md) · [Tables](results/phase3/) |
| 4 · Historical retrieval | 10,180 index-eligible episodes, 221 matched products, 618-product probe | The fixed blend reduced matched MAE from **33.85 to 33.40** (95% block CI for change **−1.22 to +0.31**). On the wider probe it scored **33.62** versus **35.11** for A06 and **32.90** for day-ahead. | [Report](reports/PHASE_4_RESULTS.md) · [Tables](results/phase4/) |
| 5 · Adaptive fusion | 221 matched, 618 probe, 3,297 archive products | The 25-parameter regime gate G10 scored **33.32 / 34.56 / 38.15** MAE on those three sets. Equal weights reached **32.56** on the matched set. The error-only adaptive ensemble reached **36.93** on the archive versus **37.15** for day-ahead. | [Report](reports/PHASE_5_RESULTS.md) · [Tables](results/phase5/) |
| 5A · Census backtest | 32,840 eligible 2026 products | Fixed retrieval B5 scored **36.92** versus **38.13** for A06. Paired MAE change **−1.20** (95% seven-day block CI **−1.44 to −0.98**, Holm-adjusted **p < 0.001**). | [Report](reports/PHASE_5A_RESULTS.md) · [Tables](results/phase5a/) |
| 5B · Weather and native text | 120 representative and 32 event-enriched 2026 products, plus a numerical weather census | Analogue text scored **39.97** versus **34.16** for fixed numerical retrieval and **32.98** for day-ahead on the 120 representative products. The validation-selected text correction raised MAE by **0.90**. | [Report](reports/PHASE_5B_RESULTS.md) · [Tables](results/phase5b/) |
| 6 · Contextual steering and robustness | 14 synthetic cases, 32 core validation issues, and up to 224 retrospective products | Supported weather text scored **43.07**, the original weather-text adapter **53.66**, and native no text **36.07** on the 120 representative products. A same-neighbor numerical retrieval comparison scored **32.45** versus **36.01** for the selected analogue waypoint. | [Report](reports/PHASE_6_RESULTS.md) · [Tables](results/phase6/) · [Protocol](docs/TEXT_STEERING_RESEARCH_PROTOCOL.md) |
| 7 · ECS-10 event replay | 960 products across ten event days and two issue clocks | D1 adapted MAE **57.36** versus **72.41** for native without text and **73.43** with compact facts. H60 identical-neighbor numerical retrieval scored **36.79** versus **39.65** for text on 920 auction-eligible products. The operational news increment was inconclusive on five covered days. | [Report](reports/PHASE_7_RESULTS.md) · [Tables](results/phase7/) · [Local replay and reproduction](docs/PHASE_7_ECS10_REPRODUCTION.md) |
| 8 · Prospective readiness | Pre-2027 engineering and source verification | A separate compact-text challenger, scheduled source collection, a timestamped shadow ledger, and a local research observatory are prepared for 2027. **No prospective outcomes scored.** | [Readiness](reports/PHASE_8_READINESS_REPORT.md) · [Start and monitor](docs/PHASE_8_OPERATIONS.md) · [Registration](results/phase8/registration.json) |
| 9 · ECS-12 narrative engineering | 1,152 products across 12 events, with separate D1 and H60 cohorts | D1 trend text scored **45.50**. On 1,104 auction-eligible H60 products, the best exploratory text plus retrieval scored **29.62**, next to **29.76** for frozen numerical retrieval. | [Report](reports/PHASE_9_RESULTS.md) · [Tables and figures](results/phase9/) · [Local replay and reproduction](docs/PHASE_9_RESEARCH_METHODOLOGY.md) |

Error metrics are in €/MWh. Each comparison uses matched observations within the stated evaluation set. Sampled and census scores have different denominators.

## Phase 5A · Expanded 2026 benchmark

All arms below forecast the same **32,840** eligible products. See the [expanded benchmark](reports/EXPANDED_BACKTEST_RESULTS.md) for additional arms and the separate exact Chronos-3 F2 comparison on **1,428** predefined products. See the [statistical robustness report](reports/STATISTICAL_ROBUSTNESS.md) for paired uncertainty and multiple-testing results.

| Forecast | MAE | RMSE | WIS | 90% interval coverage |
|---|---:|---:|---:|---:|
| B0 · Day-ahead | 36.81 | **149.16** | 26.30 | 87.8% |
| B1 · Ridge spread | 39.98 | 149.85 | — | — |
| B2 · XGBoost spread | 40.63 | 153.73 | 28.05 | 87.6% |
| B3-path · Cached frozen Chronos spread | 38.44 | 149.54 | 29.58 | 96.0% |
| B4 · Energy-adapted A06 | 38.13 | 149.85 | 26.79 | 83.8% |
| B5 · Fixed numerical retrieval | 36.92 | 149.54 | 25.68 | 86.4% |
| B6 · Equal-weight ensemble | 36.77 | 149.97 | 25.58 | 89.2% |
| B8 · Delayed-error ensemble | **36.52** | 149.51 | **25.42** | 88.9% |
| B9 · Regime-only gate | 37.80 | 150.99 | 26.37 | 88.8% |
| B10 · Full adaptive gate | 37.11 | 149.84 | 25.99 | 85.7% |

B8’s nominal seven-day interval for the change versus day-ahead was **−0.555 to −0.012 €/MWh** (Holm-adjusted **p = 0.623**). The 14- and 28-day intervals included zero. On the exact F2 subset, Chronos-3 Mini scored **33.72** MAE, day-ahead **32.79**, and B8 **32.19**.

![Expanded benchmark across the 2026 census](reports/figures/phase5a/expanded-backtest.png)

## Phase 5B · Native text, weather, and news

The native study used **264** historical briefs across development, validation, and evaluation. It verified **1,639** temporally aligned Chronos-3 statements. The table uses the **120 representative** 2026 products. The separate directional comparison uses **48** matched products and appears in the [narrative bias analysis](reports/NARRATIVE_BIAS_ANALYSIS.md).

| Forecast | MAE | RMSE | Mean bias | Mean pinball loss | 90% interval coverage |
|---|---:|---:|---:|---:|---:|
| T00/T01 · Day-ahead and selected Phase 5A reference | **32.98** | 61.08 | −5.68 | 11.81 | 87.5% |
| B5 · Fixed numerical retrieval | 34.16 | 61.86 | −9.01 | 11.70 | 85.8% |
| T02 · Native Chronos-3 without text | 36.07 | 63.52 | −6.71 | 13.96 | 93.3% |
| T04 · Factual weather levels | 44.00 | 70.69 | +10.55 | 15.47 | 94.2% |
| T05 · Detailed weather revisions | 53.66 | 85.83 | +23.34 | 18.04 | 92.5% |
| T08 · Historical analogues as text | 39.97 | 68.16 | −3.06 | 15.76 | 95.0% |
| Phase 5A plus validation-selected text correction | 33.88 | 61.50 | −4.76 | 11.98 | 87.5% |

- **Text and numerical retrieval.** Analogue-text MAE was **5.82 €/MWh higher** than fixed numerical retrieval (95% seven-day block CI **+2.17 to +10.18**, Holm-adjusted **p = 0.062**). The validation-selected 25% text correction raised MAE by **0.90** (CI **+0.17 to +1.77**, adjusted **p = 0.236**).
- **Weather revisions.** Revision text raised MAE by **9.66 €/MWh** versus factual levels alone (CI **+5.13 to +14.82**). Across the 32,840-product numerical weather census, Ridge MAE was **36.87** with market inputs, **37.98** with weather levels, and **38.92** with archived revisions added.
- **External news.** The historical audit verified **24 documents**, including **six distinct operational events**. Zero notices overlapped the evaluated deliveries, so an independent news effect remains unmeasured. Prospective collection captured **103 versions** across SMARD, Webware REMIT, and DWD.
- **Compute.** The 2,328 native forecast computations took **28.7 minutes** of recorded batch time on four CPU threads. In 2026, analogue text took **1.29 s per product**, compared with **0.017 s** without text. Paid translation and inference API charges were **$0**.

[Text and news ablations](reports/TEXT_AND_NEWS_ABLATIONS.md) · [Native methodology](docs/TEXT_STEERING_METHODOLOGY.md) · [News source audit](docs/NEWS_SOURCE_AUDIT.md) · [All published result tables](results/)

## Phase 6 · Contextual steering and robustness

On the 120 representative 2026 products, the duration-aware weather translation improved on the Phase 5B adapter by **10.59 €/MWh** (95% seven-day paired interval **−17.56 to −3.43**) and raised MAE by **7.00** versus native no text. Direct numerical retrieval beat the selected analogue waypoint by **3.56 €/MWh** using the same weighted neighbors (95% interval **1.25 to 5.94**, adjusted **p=0.019**). Equivalent paraphrases produced an average within-issue forecast standard deviation of **8.11 €/MWh** on the 12-product robustness panel. [Phase 6 results](reports/PHASE_6_RESULTS.md) · [Result tables and verification](results/phase6/) · [Native translation audit](docs/NATIVE_TRANSLATION_AUDIT.md)

## Phase 7 · ECS-10 controlled event study

The study issued **1,920 forecasts per full-coverage strategy** across two clocks. D1 forecast all 960 products directly because the local day-ahead clock made no anchors eligible at 18:00. H60 had **920** eligible auction anchors and **40** direct-price forecasts. On the common 920 products the frozen numerical B5 blend reduced A06 MAE by **1.73 €/MWh** (95% event-day interval **−3.01 to −0.60**). On the five event days with news, adding a fixed news increment changed the numerical control's MAE by **+0.64** at D1 and **+0.21** on auction-eligible H60 products. Both intervals crossed zero. [Phase 7 results](reports/PHASE_7_RESULTS.md) · [Figures](results/phase7/figures/) · [News](reports/NEWS_INCREMENTAL_VALUE.md) · [Replay](docs/PHASE_7_ECS10_REPRODUCTION.md)

## Phase 8 · Prospective operations

The separate T1 challenger tests a frozen previous-day compact factual briefing against identical native S0 forecasts during the original 2027 issue window. Every issue records the eligible inputs, exact statements, branch outputs and actual receipt time. The public readiness results cover engineering fixtures and source checks. The real operational ledger and its raw inputs stay local. [Readiness report](reports/PHASE_8_READINESS_REPORT.md) · [Registered text comparison](docs/PROSPECTIVE_TEXT_STEERING_PROTOCOL.md) · [Operations](docs/PHASE_8_OPERATIONS.md)

## Phase 9 · Controlled text conditioning

Across 12 retrospective events, compact facts changed D1 MAE versus native no text by **−7.72 €/MWh** (95% event-day interval **−21.36 to +0.05**) and H60 MAE by **+1.54** (**−0.46 to +4.15**). On nine news-covered dates, adding a fixed news increment to the numerical weather and retrieval control raised MAE by **7.97** at D1 and **3.70** at H60. Both intervals crossed zero. Reordering the same facts moved forecasts by an average of **11.70** at D1 and **10.94** at H60. Timing was evaluated on one reconstructed European eclipse window with nine in-window products. [Results and controls](reports/PHASE_9_RESULTS.md) · [News](reports/NEWS_INFORMATION_VALUE.md) · [Event replay](docs/PHASE_9_RESEARCH_METHODOLOGY.md)

## Data and information boundary

The target is the Netztransparenz **ID-AEP** for the German bidding zone. Forecasts use the spread `ID-AEP − day-ahead` when the auction is available at issue. The event studies also evaluate direct ID-AEP forecasts when the auction is unavailable. ID-AEP is a published index with a volume-weighting methodology and fallbacks. For this research, labels enter the forecast history at a conservative start-of-Berlin-D+2 clock.

Inputs include the ENTSO-E day-ahead anchor and four sites from **338** archived ECMWF IFS cycles through Open-Meteo (**162,240** site-run-hour rows). Market, weather, news, and historical analogue evidence must be available at issuance. Analogue continuations must also finish before the query context begins and be fully released. See the [data-source audit](docs/DATA_SOURCE_AUDIT.md), [information boundary](docs/INFORMATION_BOUNDARY.md), and [prospective protocol](docs/PROSPECTIVE_EVALUATION_PROTOCOL.md).

## Use the repository

The public snapshot contains source code, tests, configuration, reports, figures, and aggregate CSV/JSON outputs. It excludes raw source payloads, processed panels, row-level replay, and model weights. Full experimental reruns require locally acquired or authorized inputs and model checkpoints. The [data manifest](data/manifests/phase1.json) records the exact research snapshot checksums.

```bash
python -m venv .venv
# Activate .venv in your shell.
python -m pip install -e ".[analysis,phase3,dev]"
python -m pytest
```

For data and model setup, see [Phase 2 experiments](docs/ZERO_SHOT_EXPERIMENTS.md), [adaptation training](docs/TRAINING_PROTOCOL.md), [numerical retrieval](docs/RETRIEVAL_ARCHITECTURE.md), [adaptive fusion](docs/ENERGY_TSFM_R_ARCHITECTURE.md), and [Phase 5B reproduction](docs/TEXT_STEERING_METHODOLOGY.md). Once the authorized historical panels are in `data/processed/`, run `python scripts/verify_manifest.py` and `python scripts/validate_data.py`. Use `python scripts/acquire.py --help` for source acquisition, and provide ENTSO-E credentials through the process environment.

## License

The project code is provided under the [MIT License](LICENSE). Third-party data and model checkpoints retain their source terms.
