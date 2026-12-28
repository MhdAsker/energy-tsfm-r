# Literature review

Verified against primary papers, official repositories, or official model cards on
25 December 2026. Reported benchmark gains belong to their authors and do not imply German
electricity performance.

## Comparison matrix

| Work | Data / target | Architecture | Retrieval / adaptation / regime | Evaluation and reported result | Limitation and relevance |
|---|---|---|---|---|---|
| Chronos (Ansari et al., 2024) | broad public/synthetic univariate series | T5-style tokenized probabilistic TSFM | none; full fine-tuning supported | benchmark zero-shot distributions | 512 context, no native covariates; baseline predecessor ([paper](https://arxiv.org/abs/2403.07815)) |
| Chronos-Bolt (2024) | broad series | patch-based direct multi-step Chronos | none; fine-tuning | faster deterministic/quantile forecasting | no native multivariate/future-covariate path; efficiency comparator ([repository](https://github.com/amazon-science/chronos-forecasting)) |
| Chronos-2 (Ansari et al., 2025) | real/synthetic, universal tasks | 120M encoder, group attention, 8,192 context | full or LoRA; past/future covariates | strong zero-shot public benchmarks | cutoff/overlap needs audit; suitable LoRA ablation ([official guide](https://amazon-science.github.io/chronos-forecasting/latest/chronos-2/quickstart/)) |
| Chronos-3 (Amazon, 2026) | real/synthetic through 2025-01-15 | 25M–1.5B encoder family, 32,768 context, 103 quantiles | text steering; official pipeline says no fine-tuning | official cards report strongest family results | recent; no stable hidden-state/head tuning API; Mini is preferred frozen backbone ([model card](https://huggingface.co/amazon/chronos-3-mini)) |
| TimesFM (Das et al., 2024) | 100B mostly Trends/Wikipedia points | 200M decoder-only patched model | weight fine-tuning; experimental quantile head | near supervised models zero-shot in paper | v1 quantiles not calibrated; alternative backbone ([Google Research](https://research.google/blog/a-decoder-only-foundation-model-for-time-series-forecasting/)) |
| TimesFM-3 (Google, 2026) | >1T real/synthetic points | 330M multivariate patched decoder | covariate in-context learning; PEFT example exists | official GIFT-Eval leadership claim | weights/service terms differ by version; larger than Mini ([official post](https://research.google/blog/timesfm-3-a-zero-shot-foundation-model-for-multivariate-forecasting/)) |
| Moirai (Woo et al., 2024) | LOTSA, 27B points, nine domains | masked encoder, any-variate attention, mixture distributions | universal zero-shot | ICML comparison on 39 datasets | larger operational surface; useful probabilistic baseline ([ICML paper](https://proceedings.mlr.press/v235/woo24a.html)) |
| Tiny Time Mixers (Ekambaram et al., 2024) | public multivariate datasets | 1M+ TSMixer, adaptive patching | efficient few-shot fine-tuning | authors report 4–40% benchmark gains | fixed context/horizon checkpoint families; strongest small-model comparator ([NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/hash/874a4d89f2d04b4bcf9a2c19545cf040-Abstract-Conference.html)) |
| RAF (Tire et al., 2026) | diverse benchmark series | retrieval wrapper around TSFMs | retrieves related series and inserts context | authors report gains across TSFMs, larger for larger models | not energy/PIT focused; close numerical-retrieval prior ([AISTATS](https://proceedings.mlr.press/v300/tire26a.html)) |
| RAFT (Han et al., 2025) | ten public benchmarks | multi-period historical retrieval plus forecasting model | retrieves similar past and their futures | reported average win ratio 86% | continuation availability is trivial in static benchmarks; key analogue baseline ([ICML](https://proceedings.mlr.press/v267/han25d.html)) |
| TS-RAG (Ning et al., 2025) | standard long-horizon benchmarks | TSFM plus learned MoE augmentation | retrieves patterns, fuses representations without task fine-tuning | NeurIPS benchmark evaluation | no electricity-market publication clock; relevant fusion comparator ([paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/eed25c037bc08afcbefab6f7a6b700e0-Paper-Conference.pdf)) |
| SARAF (Zhou et al., 2026) | ETT, electricity, exchange, traffic, solar | RAFT-derived retrieval forecaster | time alignment, diversity and stationarity-aware aggregation | KDD multi-horizon experiments | dataset-level stationarity is not an online market regime; relevant robustness prior ([repository](https://github.com/ShiqiaoZhou/SARAF)) |
| SERAF (under review, 2026) | seven public datasets | dual numerical/semantic retrieval | LLM-generated descriptions, selective fusion | preliminary results only | not peer-reviewed; text is generated from series, not genuine market documents ([preprint](https://openreview.net/pdf/6e617ee7207a6ab6613ba1b03e41375072d45a24.pdf)) |
| Uniejewski et al. (2019) | German continuous intraday transactions | LASSO very-short-term models | task-specific feature selection | transaction-level intraday study | predates TSFMs and RAG; establishes market microstructure relevance ([IJF](https://doi.org/10.1016/j.ijforecast.2019.02.001)) |
| Kath & Ziel (2018) | German continuous intraday | econometric price/index forecasting | no retrieval | very-short-term empirical evaluation | target and horizons differ from ID-AEP; classical baseline context ([Energy Economics](https://doi.org/10.1016/j.eneco.2017.12.006)) |
| Hirsch & Ziel (2025) | German EPEX IDFull | Bayesian hierarchical probabilistic forecast | posterior uncertainty; OMP/LASSO | paper reports point and probability-score gains | licensed IDFull and different target; closest probabilistic market study ([Applied Energy](https://doi.org/10.1016/j.apenergy.2024.125311)) |
| Naive/LEAR/XGBoost families | day-ahead/intraday electricity | autoregression, sparse linear, boosted trees | rolling refits, explicit fundamentals | strong task-specific baselines across EPF literature | must be beaten under identical information sets; no novelty claim ([EPF review](https://doi.org/10.1016/j.apenergy.2018.02.069)) |

## Domain adaptation

Four mechanisms must remain distinct. Native fine-tuning updates supported model parameters or
the native head. LoRA inserts low-rank trainable adapters. An external representation head
trains on frozen hidden states but requires a stable representation API. Residual/quantile
calibration consumes forecasts and covariates; it is not TSFM fine-tuning. Energy transfer
under distribution shift should be tested with frozen, full/LoRA where supported, and external
calibration ablations rather than presuming any hierarchy.

Multitask energy learning can share information across price, load, wind and solar, but a
realized auxiliary target cannot be used before its publication. Quantile recalibration can
correct marginal coverage while still failing on regime-conditional coverage, so both must
be reported.

## Retrieval and electricity forecasting

Nearest-neighbor/analogue forecasting long predates RAG. RAFT and RAF add retrieved historical
futures; TS-RAG learns fusion; SARAF responds to nonstationarity. None by itself supplies the
market-specific eligibility rule that a retrieved continuation and all its features must have
been released by the historical forecast issuance. Text-conditioned forecasting is likewise
not evidence that retrospective documents are safe. Genuine publication and revision times
are part of the model input contract.

Electricity price spikes, negative prices and renewable ramps create heavy tails and concept
drift. Day-ahead price is therefore an economically strong anchor, while renewable/load
forecast errors and residual load are attractive only when authentic forecast vintages exist.
Probabilistic scoring and chronological retraining are necessary. Storage optimization adds
decision value but does not repair non-executable target data.

### Phase 4 methodological update

Lorenz’s analogue work established the historical nearest-state baseline. RAFT tests retrieved
future windows for long-term multivariate forecasting. Tire et al.’s RAF instead uses an
embedding-based nearest-neighbor forecaster and combines it with pretrained models at inference
time. It is the closest precedent for the numerical blend in this repository. The separately
published tabular RAF learns retrieval and prediction jointly and shares the acronym.
[Historical analogues](https://journals.ametsoc.org/abstract/journals/atsc/26/4/1520-0469_1969_26_636_aparbn_2_0_co_2.xml),
[RAFT](https://proceedings.mlr.press/v267/han25d.html),
[Time-series RAF](https://proceedings.mlr.press/v300/tire26a.html),
[Tabular RAF](https://aclanthology.org/2025.trl-1.16/).

TS-RAG retrieves external series for a pretrained forecaster and learns an adaptive retrieval
module. TimeRAF develops a learned retriever for foundation-model forecasting. SARAF’s
similarity-aligned retrieval targets changes in temporal dynamics under nonstationarity.
RAEF provides a recent, unreviewed comparison point for retrieval-enhanced probabilistic
time-series models. These architectures motivate the fixed metric, supervised diagonal metric,
small conditioned head and historical-drift diagnostics in Phase 4.
[TS-RAG paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/eed25c037bc08afcbefab6f7a6b700e0-Paper-Conference.pdf),
[TS-RAG reference implementation](https://github.com/UConn-DSIS/TS-RAG),
[TimeRAF](https://doi.org/10.1109/TKDE.2025.3579137),
[SARAF](https://arxiv.org/abs/2606.04135),
[RAEF preprint](https://arxiv.org/abs/2608.14054).

TRACE is the closest identified multimodal architecture. It combines retrieved historical
temporal examples and contextual text for forecasting. Here, the incremental research question
is whether energy-adapted numerical representations, independently released and revision-aware
market documents, delayed ID-AEP feedback and eventually regime-conditioned fusion contribute
under a matched, reproducible electricity-market replay. A claim of general architectural
novelty would require a wider comparison with these antecedents. [TRACE](https://arxiv.org/abs/2506.09114).

Chronos-3 exposes public embedding extraction and a `ForecastTexts` argument on
`predict_df`. Phase 4 uses the stable mean-pooled Mini features already extracted in Phase 3,
an external adapted embedding, and genuine publication metadata for document retrieval.
Multilingual E5 is a reference for a larger German/English corpus. The Phase 4 audit documents
the evidence and limitations for choosing a lexical pilot.
[Chronos-3 pipeline](https://amazon-science.github.io/chronos-forecasting/latest/chronos-3/api-pipeline/),
[Multilingual E5 small](https://huggingface.co/intfloat/multilingual-e5-small).

