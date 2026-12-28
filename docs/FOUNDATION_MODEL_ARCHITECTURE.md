# Foundation model architecture

`ForecastRequest` carries a batch of UTC origins and deliveries, mature target history,
past-only inputs and known future covariates, tabular model features, quantile levels,
formulation, configuration ID and data checksum. The output writer combines
`Forecast` point and quantile arrays with both clocks, model ID, effective steps, context
length, cutoff and batch-amortized latency. Training outcomes are available to the scoring
and conventional fit code as separate arrays. Frozen model adapters receive the same request
structure as conventional baselines. This leaves an extension point for a future head or
retriever.

The benchmark uses the official `chronos-forecasting` 3.0.0 implementation and Hugging Face
checkpoints pinned to immutable revisions.

| Model | Revision | Context limit | License | Documented pretraining cutoff |
|---|---|---:|---|---|
| Chronos-3 Mini | `beab35ff4ac40b6a0c1c814cc2911c87af64cc2f` | 32,768 | Apache-2.0 | 2025-01-15 |
| Chronos-2 | `915ec4364a8c2ad819c5cbfaf17fb092943969b0` | 8,192 | Apache-2.0 | Unspecified in the consulted paper and checkpoint card |
| Chronos-Bolt Mini | `45d786f01ea3f5a3aa89da750b4ffc276122e111` | 2,048 | Apache-2.0 | Unspecified in the consulted checkpoint card |

[Chronos-3 Mini model card](https://huggingface.co/amazon/chronos-3-mini) ·
[Chronos-2 model card](https://huggingface.co/amazon/chronos-2) ·
[Chronos-2 paper](https://arxiv.org/abs/2510.15821) ·
[Chronos-Bolt Mini model card](https://huggingface.co/amazon/chronos-bolt-mini).

Chronos-2 and Chronos-3 use native group attention within each target and its covariates.
Cross-learning across forecast instances is disabled to keep later replay origins outside
earlier forecasts. Chronos-3 uses the public independent single-pass configuration with
symmetric averaging, context upsampling, nonnegative clipping and snapping disabled. The
released ID-AEP series has negative prices and the benchmark keeps that support. XGBoost
uses an absolute-loss objective and therefore targets a conditional median.

The forecast origin for the neural model is the last mature target's delivery. The
operational issuance remains the information cutoff. Future covariates may fill that gap and
the delivery step only where their availability clocks permit. The runner selects the actual
delivery index from the output path. When horizons vary within a batch, covariates after each
row's requested delivery are masked. Bolt recursively extends its 64-step native forecast.
Its 0.05 and 0.95 columns remain missing because its quantile range is 0.1–0.9.

The public `embed()` APIs return encoder states for history and historical variates. See the
[representation study](REPRESENTATION_EXTRACTION.md) for what they expose. The native
Chronos-3 forecast pipeline supports text through `predict_df(text=...)` and documents
zero-shot inference. Chronos-2 documents full fine-tuning and LoRA. The Phase 2 experiment
uses frozen weights throughout.

[Chronos-3 API](https://amazon-science.github.io/chronos-forecasting/latest/chronos-3/api-pipeline/) ·
[Chronos-2 quickstart](https://amazon-science.github.io/chronos-forecasting/latest/chronos-2/quickstart/).
