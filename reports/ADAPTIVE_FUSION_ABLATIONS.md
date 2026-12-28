# Adaptive fusion ablations

The ablations refit the selected full-gate recipe using the same matured partitions.
They use the same 2026 observations as G14. The no-document case is identical to
G14 because chronological coverage masks the document expert from all forecasts.

| Full gate or removed input | 221 matched MAE | 618 probe MAE | 3,297 replay MAE |
|---|---:|---:|---:|
| G14 full | 33.27 | 34.35 | 37.47 |
| Replace regime-aware retrieval with fixed adapted similarity | 32.69 | 34.90 | 38.26 |
| Foundation pretraining | 33.75 | 33.99 | 37.37 |
| Energy-specific adapted head | 34.68 | 34.80 | 38.28 |
| Numerical retrieval | 33.70 | 36.18 | 39.24 |
| Document forecasting | 33.27 | 34.35 | 37.47 |
| Regime inputs | 33.59 | 35.82 | 38.90 |
| Fundamental forecasting branch | 33.56 | 34.00 | 37.49 |
| Day-ahead expert | 32.82 | 34.00 | 37.61 |
| Retrieval confidence | 33.73 | 36.13 | 39.46 |
| Released forecast-error inputs | 33.79 | 34.45 | 37.75 |
| Drift inputs | 33.95 | 35.98 | 39.10 |
| Switching regularization | 33.96 | 34.47 | 37.60 |
| Uncertainty inputs | 34.60 | 35.29 | 38.55 |

The pretraining ablation uses the same energy head with an initialized-from-scratch
backbone. It routes retrieval to conventional fundamentals, uses economic regimes
and masks latent shift. The energy-head ablation uses the cached frozen zero-shot
spread path in place of A06 and replaces adapted retrieval coordinates with the market
route. The Phase 3 exact A03 result and the cached frozen path are separately labeled.
Removing the auction **expert** retains issue-visible day-ahead values inside the
remaining spread forecasters. The historical A06 no-anchor control is reported
separately because it changes the forecast representation and has only 221 products.
Removing switching regularization disables both the training smoothness penalty
and inference smoothing. The no-error variant also removes the released-error drift
channel from the full gate.

The 2026 ablations show that the importance of pretraining and the fundamental
expert changes across samples. Removing retrieval, retrieval confidence and regimes
increased errors on the 3,297-product replay. The full model still trailed simpler
static and error-only choices. Leaving a branch exposed for diagnostics can be
justified without promoting it into the validation champion.

The direct relevance gate scored 33.46, 33.90 and 37.42 on the three samples.
The adaptive rolling-error correction scored 33.90, 35.08 and 38.58. The latter
did not show a point-forecast advantage over direct numerical retrieval.
The residual estimates remain available as explanatory evidence.

The validation grids record 16 error weighting configurations, economic and
statistical state gates, five full-gate recipes per tested regime, three soft
smoothing settings and six hard selection policies. The full 2026 comparison,
paired tests and alternate probabilistic metrics are in the Phase 5 artifacts.
[Ablation and complexity figure](figures/phase5/ablation-and-complexity.png).
