# Foundation-model feasibility audit

Verified 25 December 2026 from the official Chronos repository, documentation and model cards.

| Capability | Chronos-3 Mini | Chronos-2 |
|---|---|---|
| Parameters / checkpoint | 46.4M / about 92.9 MB FP16 | 120M / roughly 240 MB FP16 |
| Maximum context | 32,768 steps | 8,192 steps |
| Multivariate / cross-series | yes, group attention | yes, group attention |
| Past and known-future covariates | native | native |
| Text conditioning | optional translated statements plus Qwen3-Embedding-0.6B | no native text path |
| Output | 103 non-crossing quantiles, 0.001–0.999; mean/interpolation API | direct multi-step quantiles/mean |
| Official full fine-tuning | **not supported** | supported |
| Official LoRA | **not supported** | supported |
| Stable public hidden-state API | not documented | batch embeddings exist in implementation, not a head-training contract |
| License | Apache-2.0 model/repository card | Apache-2.0 |
| Training cutoff | 2025-01-15 | official card does not provide equivalent German-series exclusion proof |

Sources: [Chronos-3 API](https://amazon-science.github.io/chronos-forecasting/latest/chronos-3/api-pipeline/),
[Mini model card](https://huggingface.co/amazon/chronos-3-mini),
[configuration](https://huggingface.co/amazon/chronos-3-mini/blob/main/config.json), and
[Chronos-2 guide](https://amazon-science.github.io/chronos-forecasting/latest/chronos-2/quickstart/).

## Adaptation decision

1. **Native head fine-tuning:** unavailable for Chronos-3 in the supported pipeline. Do not
   reach into private modules and call it supported.
2. **External representation head:** technically researchable with version-pinned hooks, but
   no stable public hidden-representation contract exists. Treat as experimental and test
   representation stability before relying on it.
3. **Forecast-output residual calibration:** recommended primary route. Freeze Chronos-3,
   consume its quantiles/mean plus eligible energy covariates, and fit a small monotone
   quantile-residual head. This is calibration, not native fine-tuning.
4. **LoRA:** use Chronos-2 as the officially supported parameter-efficient ablation. It must be
   named Chronos-2 LoRA, not Chronos-3 head tuning.

## Text path

Chronos-3 text steering is a two-stage system: an external LLM translates text to structured
statements, then a local 0.6B Qwen embedding model (about 1.2 GB download) creates tokens.
Translation may send timestamps and summary statistics to Bedrock. Phase 2 must keep documents
within their historical availability and record translator/model versions. With no valid
historical corpus in Phase 1, text steering is disabled.

## Pretraining contamination

Chronos-3 declares no data after 15 January 2025, so 2026 cannot overlap temporally. The model
card lists training sources but does not certify exclusion of all German electricity series
before the cutoff. Thus 2023–2024 zero-shot results may have content overlap and are development
evidence, not a clean pretraining holdout. 2025 partly postdates cutoff; 2026 is temporally
post-cutoff but already inspected locally; 2027 is the intended independent evaluation.

## Compute estimate

Mini inference fits comfortably on CPU or a small GPU. FP16 weights are under 0.1 GB, but
activations, long contexts, covariates and batching dominate; budget roughly 1–2 GB GPU RAM
for conservative inference and 2–4 GB for batched feature extraction. A small external head
fits in well below 1 GB. Chronos-2 LoRA should be budgeted at 8–12 GB for modest batches,
with 16 GB preferred. Expected exploratory times are minutes for the external head, hours for
rolling Chronos inference over the complete panel, and roughly 1–6 GPU-hours for a small
Chronos-2 LoRA sweep. These are engineering estimates, not measured benchmarks; Phase 2 must
record hardware and wall clock.

## Recommendation

Use Chronos-3 Mini frozen, with forecast-output calibration as the supported main design.
Benchmark zero-shot Mini, Chronos-2 zero-shot and LoRA, TTM, XGBoost/LEAR, persistence and the
day-ahead anchor before adding retrieval or a gate.

