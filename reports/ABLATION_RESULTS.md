# Phase 3 ablations and explainability

All 2026 results below use the same 221 issue and delivery keys.
Lower MAE is better. These comparisons are exploratory.

| Condition | 2025 validation MAE | 2026 MAE | 2026 WIS |
|---|---:|---:|---:|
| A06 full energy head | 31.73 | 33.85 | 23.83 |
| A05 latent with delay only | 32.40 | 34.47 | 23.95 |
| A06 tabular only | 30.61 | 34.92 | 22.24 |
| A06 same-size random frozen Mini | 32.16 | 35.33 | 24.43 |
| A06 direct, same eligible features | 35.23 | 47.55 | 31.42 |
| A06 direct without auction-derived inputs | 39.39 | 63.22 | 43.56 |
| A06 without weather | 31.44 | 34.39 | 24.00 |
| A06 without wind speed and ramp | 31.62 | 34.30 | 24.07 |
| A06 without shortwave irradiance and ramp | 31.58 | 34.20 | 24.08 |
| A06 without calendar | 31.90 | 34.30 | 24.11 |
| A10 continuous regimes | 31.63 | 34.04 | 23.76 |

The strongest controlled difference is the anchored spread formulation.
Its 2026 matched MAE improvement over the direct head with identical
features was 13.70 EUR/MWh, with a block confidence interval for
the delta from −19.91 to −8.55 EUR/MWh. Pretraining lowered observed
MAE by 1.48 versus the same-size random architecture. The block
interval was −2.91 to −0.09, but the result did not survive the
Holm-adjusted HAC test. The tabular control led 2025 MAE and 2026 WIS.
The benchmark therefore gives suggestive, mixed evidence for pretrained
representations. A10 improved validation MAE slightly, then trailed A06
on the matched and census median scores. Its small matched WIS gain
does not establish incremental value from regime conditioning.

Removing weather worsened retrospective A06 MAE by 0.54, while the
weather-free variant had lower validation MAE. Removing the available
wind-speed or irradiance fields worsened 2026 MAE by 0.45 and 0.35.
Those are weather ablations. The archive cannot support a generation,
load or residual-load ablation with genuine issue-time inputs.

## Losses and failure modes

A06 used plain pinball. The median alternatives with pinball kept
the distributions trainable. MAE, Huber and MSE variants scored
34.17, 34.15 and 37.97 EUR/MWh on the matched 2026 replay.
The tail-weighted variant scored 34.85 and bias-regularized 34.73.
These configurations did not improve aggregate MAE over plain pinball.
The positive tail warrants more data before deciding whether a separate
tail mechanism can improve it.

The seven high realized-price cases above the development 99th
percentile had A06 MAE 320.58 compared with 296.47 for zero-shot
Mini. A06 nominal 90% coverage there was 14.3% versus 42.9% for
zero-shot Mini. The lower tail had one observation. In the 20 cases
with high issuance-safe forecast wind-speed scores, A06 MAE was
35.88 versus 41.68 zero-shot. Its MAE was 18.75 versus 21.50 on the
31 high negative-price-risk cases and 33.56 versus 28.76 on the
42 high trailing-volatility cases. All regime findings are descriptive.
The post-outcome tails are scoring groups only.

## Attribution and sensitivity

The A06 integrated-gradients diagnostic used a standardized reference
with availability masks held fixed. The largest mean absolute group
attribution was auction and released spread information at 70.47
EUR/MWh. The latent contribution was 36.13 and released history
and age 30.79. Cyclic feature-group permutation increased MAE by
2.50 for auction/spreads and 1.25 for latent features. The weather
permutation lowered MAE by 0.44, illustrating the instability of that
feature contribution across diagnostics. Correlated feature groups and
an artificial joint perturbation limit interpretation.

In the local sensitivity diagnostic, increasing wind speed by 1 m/s
changed the median forecast by −0.013 EUR/MWh across origins.
Increasing irradiance by 100 W/m² changed it by +0.020 EUR/MWh.
The corresponding hour-to-hour ramp values were adjusted too.
Signs were roughly evenly divided. This supplies little evidence of a
stable directional response to these weather proxies. Similarity
figures compare centered cosine similarities of the pretrained and
random frozen embeddings. Because the backbone is frozen, adaptation
changes the mapping from features to quantiles and preserves the
input representations.
