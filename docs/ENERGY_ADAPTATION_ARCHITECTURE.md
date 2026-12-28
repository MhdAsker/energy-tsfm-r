# Energy adaptation architecture

Chronos-3 Mini is the primary backbone. In Phase 2 its F2 spread forecast gave the
strongest zero-shot median result among the foundation models, its public embedding
path was repeatable, and its CPU cost was lower than Chronos-2 with joint covariates.
The pinned Mini checkpoint has 46,430,990 parameters. The installed Chronos package
is version 3.0.0. Native Mini fine-tuning is unsupported by the public API.

[Chronos-3 pipeline](https://amazon-science.github.io/chronos-forecasting/latest/chronos-3/api-pipeline/) ·
[Mini checkpoint](https://huggingface.co/amazon/chronos-3-mini/tree/beab35ff4ac40b6a0c1c814cc2911c87af64cc2f).

## Frozen representation and market head

The public `embed()` call encodes 288 released raw ID-AEP quarters. The centered time
context ends at the latest delivery observable by issue time. Mean pooling over its
18 context patch states gives a 512-dimensional vector. The registration and forecast
tokens are excluded. The same vector can be shared across issuances with the same last
released delivery, because the encoder sees only that immutable price history.

The energy head separately receives the effective delay, released price and spread
summaries, known day-ahead levels and local trajectory, deterministic Berlin calendar
features, and eligible historical IFS weather forecasts. Weather features include wind
speed, temperature, irradiance, cloud cover and two weather ramp proxies. The head
standardizes using its fitted training prefix, adds missingness indicators, projects the
market block, concatenates it with the context representation and predicts seven ordered
spread quantiles. The delivery's day-ahead price is added to each spread quantile.

| Study arm | Trainable component |
|---|---|
| A04 | Linear quantile projection from the frozen context with effective delay |
| A05 | Nonlinear latent head |
| A06 | Nonlinear head with projected market covariates |
| A07 | Latent plus market head that corrects the center and spacing of a frozen spread path |
| A07_output | Forecast-output-only calibration using the same fixed univariate spread prior |
| A08 | Chronos-2 query/value LoRA through the official fine-tuning pipeline |
| A10 | A06 with four continuous regime descriptors as additional inputs |
| A09 and A11 | Auxiliary-task and partial/full fine-tuning omitted |

A06 and A10 are external representation heads. A07_output learns from the native
quantiles without using encoder states. A08 changes output behavior through low-rank
updates inside the separately pinned Chronos-2 architecture. The study has no native
Mini forecasting-head training or partial backbone training. Chronos-2's native output
head also stayed frozen because this LoRA targets attention query and value projections.
Every stem package stays separate from the pretrained checkpoints.

[Chronos-2 fine-tuning API](https://amazon-science.github.io/chronos-forecasting/latest/chronos-2/api-pipeline/#fit).

## Interface for a future retrieval model

`retrieval-interface.parquet` preserves the frozen 2025 selection A10.
`retrieval-interface-A06.parquet` provides the simpler candidate for a future
retrieval experiment. Each export contains the pooled state, fitted feature encoding,
four timestamp-safe regime scores, forecast quantiles and residuals. Issue, delivery,
last target release, auction release, weather availability and continuation release
are recorded. The realized outcome and forecast residual are historical index fields
that require their target-release clock. They cannot be supplied to a live query.
The development cache provides compact release-window states to reproduce the same
inputs. Future retrieval comparisons should include standardized market summaries
alongside the frozen states. Phase 2's representation probes and Phase 3's controls
do not establish that learned similarity retrieves good electricity-market analogues.
