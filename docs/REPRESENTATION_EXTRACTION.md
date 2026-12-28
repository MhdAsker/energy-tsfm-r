# Frozen representation extraction

The installed Chronos 3.0.0 package exposes `embed()` on both Chronos-3 Mini and
Chronos-2. This updates the Phase 1 feasibility audit. Supply a batch of histories with
one or more variates per issue. The public API returns the final encoder state for each
context patch, a registration token and a single forecast-patch token, together with the
normalization location and scale. The pipeline does not accept a future covariate
trajectory through this public embedding entry point. The forecast-patch token returned
by `embed()` therefore describes this extraction window and cannot be treated as the
entire operational forecast head input.

| Model | 288-quarter price-only token shape | Token repeat max absolute difference |
|---|---|---:|
| Chronos-3 Mini | 1 × 20 × 512 | 0 on the repeated CPU batch |
| Chronos-2 | 1 × 20 × 768 | 0 on the repeated CPU batch |

The 20 positions comprise 18 context patches and two appended tokens. Pooled diagnostics
average the 18 context-patch states for the target. Missing future prices never enter the
representation requests. The stored vectors are keyed by issue, delivery, last observable
delivery and last release. Both models produced finite representations at all 337 sampled
origins.

## What the public API exposes

| Object | Access |
|---|---|
| Final context representations and historical covariate tokens | Public `embed()`, with inputs ordered by variate |
| Native quantiles | Public `predict_quantiles()` |
| Input patch projection and intermediate block states | Version-pinned PyTorch submodule hooks in the isolated layer audit |
| Actual forecasting head inputs with future covariates | Version-pinned prompt-path hook on `output_patch_embedding` |
| Attention weights | Verified through the Chronos-2 low-level forward. The Chronos-3 forecasting pipeline offers no corresponding public flag. |

The hooks inspect a frozen forward pass. Their internal names and tensor layout are
version dependent. Public embeddings are the preferred representation-based adaptation
interface. A future head that consumes frozen states would train on these vectors and
their documented companions, while a forecast-output calibrator would train on quantile
outputs and available market features. The two methods answer different research questions.

The two-origin F2 audit passed nine variates per issue. Mini returned a public embedding
tensor of shape `(2, 9, 20, 512)`, with the forecast head receiving
`(18, 10, 512)` during live inference. Chronos-2 returned `(2, 9, 20, 768)`,
with head input `(18, 10, 768)`. Both heads produced finite native outputs.
Chronos-2's one-origin low-level attention check yielded first-block time and group
attention shapes of `(1, 12, 20, 20)` and `(20, 12, 1, 1)`.
Both installed pipelines also returned `(2, 4, 3)` per item in a joint-target
smoke check with two historical price series, four forecast steps and three
quantiles. The main benchmark predicts a single target with covariates.

## Held-out diagnostics

The diagnostic uses 113 development origins and 224 validation origins. Standardization,
PCA, UMAP for Mini, cluster centroids and ridge probes fit only on the development subset.
The numerical comparator consists of seven simple summaries of the same price context.

| Validation descriptor | Numerical features R² | Chronos-3 Mini R² | Chronos-2 R² |
|---|---:|---:|---:|
| Known day-ahead price | 0.022 | −0.332 | −0.648 |
| Released trailing price volatility | 0.216 | 0.238 | 0.252 |
| Archived forecast wind speed | 0.019 | −0.230 | −0.592 |

The history embeddings retain some volatility information. The probes did poorly at
recovering auction levels and forecast wind speed. The numerical and embedding cluster
assignments had adjusted Rand indices of 0.028 for Mini and 0.016 for Chronos-2. These
results provide little evidence that the pictured clusters correspond to interpretable
electricity market regimes. Forecast wind speed is a weather descriptor. The available
archive cannot establish renewable generation ramps or residual load.

Chronological similarity matrices, PCA, UMAP and cluster figures are in the local
`artifacts/phase2/figures` directory. Run `scripts/phase2_diagnostics.py embeddings` to
regenerate them and `scripts/phase2_diagnostics.py layers` for the layer audit.

[Chronos-3 pipeline API](https://amazon-science.github.io/chronos-forecasting/latest/chronos-3/api-pipeline/#chronos.chronos3.pipeline.Chronos3Pipeline.embed) ·
[Chronos source](https://github.com/amazon-science/chronos-forecasting).
