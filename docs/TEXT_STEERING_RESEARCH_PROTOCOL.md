# Phase 6 contextual steering protocol

The study tests whether text can add causal forecast information to a frozen foundation model at a 60-minute operational lead for German quarter-hour ID-AEP. The native models forecast the spread to published day-ahead price. Add the known auction back at the scored quarter. Existing A06, B5, the day-ahead reference and all Phase 5B forecasts are retained. The 2027 year is reserved for prospective evaluation.

## What this study adds

Amazon's Chronos-3 release separates domain-language translation from a frozen text encoder and a temporal forecasting backbone. The official fev-text benchmark includes 895 items with useful structured event information or controls, across multiple mechanism families. Its catalog and benchmark metrics differ from a delayed-label electricity spread problem. Our synthetic diagnostics test simplified versions of recognized mechanisms, then check whether an economically plausible weather update carries comparable information in real forecasts. [Amazon Chronos-3 research overview](https://www.amazon.science/blog/introducing-chronos-3-steering-forecasts-with-natural-language), [Official fev-text benchmark](https://autogluon.github.io/fev/latest/benchmarks/fev-text/), [Chronos-3 model card](https://huggingface.co/amazon/chronos-3-mini).

Context is Key constructs forecasts in which textual context is necessary, including future conditions that the time series alone cannot reveal. Time-MMD studies multimodal data and exogenous text across domains. These designs motivate matching information and timestamps, while real weather revisions in this study may already be priced in. ReTime, RAF and RAFT provide relevant numerical retrieval comparisons, including models that use historical continuations or similar segments directly. [Context is Key](https://arxiv.org/abs/2410.18959), [Time-MMD](https://arxiv.org/abs/2406.08627), [ReTime](https://arxiv.org/abs/2209.13525), [RAF](https://arxiv.org/abs/2411.08249), [RAFT](https://arxiv.org/abs/2505.04163).

Equivalent-format prompt sensitivity has been measured in language models. Phase 6 uses related experimental controls for induced forecast changes, economic framing, uncertainty and paraphrase spread. A model can follow an incorrect hypothesis, which motivates analyzing forecast accuracy alongside directional response and calibration. Proper forecast scores remain essential when prediction intervals change. The contribution supported by this design is a market-specific controlled investigation with delayed label release, a strong auction benchmark and no retrospective leakage of operational news. It does not claim priority for contextual steering, retrieval, robustness or paraphrase evaluation. [Sclar et al., ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/6c0e99d736da621403018ca7b32b1a4d-Abstract-Conference.html), [Gneiting and Raftery, proper scoring rules](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf).

## Axes, cohorts and selection

1. **Evidence.** Issue-visible weather levels and vintages, the known auction, released historical analogue continuations and documentary availability. Numeric census ablations fit the same Ridge specification to comparable market and weather feature blocks. Revision changes are comparisons to a retained run, yesterday, the auction cutoff or a development-only model climatology. They cannot establish a market surprise without the market's full information set.
2. **Representation.** N0 provides no narrative. N1 gives compact measurements. N2 gives factual prose, N3 adds temporal development, N4 emphasizes revisions, N5 adds economic mechanisms, N6 gives directional hypotheses, N7 adds uncertainty, N8 describes analogues, N9 orders a structured briefing and N10 contains a minimal target statement. The verbosity and information-addition arms hold the tokenizer ceiling to 16, 32, 64, 128 or 256 tokens and operate on the same validation-revision issues.
3. **Translation.** S0 uses the numerical pipeline. S1 calls the Phase 5B one-quarter waypoint adapter or reuses its exact saved forecast. S2 uses supported timing and target vocabulary. S3 uses the offline local compatible translator. S4 adds explicit conflict, source-support and persistence checks and can abstain.

Synthetic mechanisms precede market analysis. The initial software development run uses eight pre-2025 issues. The controlled panel contains 24 representative and eight event-enriched 2025 issues. Twelve prespecified 2025 revision issues form a distinct offline panel for linguistics, timing and token efficiency. The retrospective run reuses all 120 representative and 32 enriched Phase 5B products for the main arms. A predefined 48-product monthly audit supports expensive secondary comparisons. Two eligible strategies can advance into 72 independently drawn retrospective products stratified by local month and six-hour delivery band. These products extend retrospective coverage within the same year.

The 24 representative 2025 outcomes select the better one-quarter or sustained vocabulary arm, the best analogue variant, and the fixed A06 correction weight from 0, 0.10 or 0.25. Candidates with at least one active forecast shift can advance to the expansion. No 2026 outcomes participate in selection. The primary comparisons in the YAML file are frozen before retrospective scoring. Offline controls use different output ledgers and never appear in genuine replay forecasts.

Run the staged scripts from the repository root with the archived local inputs and the named Hugging Face snapshots already cached.

```powershell
python -m pip install -e ".[phase6,dev]"
python scripts/phase6_synthetic.py
python scripts/phase6_prepare.py
python scripts/run_phase6.py --stage development
python scripts/run_phase6.py --stage validation
python scripts/run_phase6.py --stage diagnostics
python scripts/phase6_supplements.py
python scripts/run_phase6.py --stage evaluation
python scripts/phase6_latents.py
python scripts/phase6_weather.py
python scripts/phase6_retrieval.py
python scripts/phase6_evaluate.py
python scripts/phase6_replay_paths.py
python scripts/phase6_figures.py
```

Batch checkpoints permit restarts. The prospective public-source collector is independently invoked with `python scripts/phase6_news.py`. Use a fixed study cutoff and release-only outcome joins as described in the [prospective protocol](PROSPECTIVE_EVALUATION_PROTOCOL.md).
