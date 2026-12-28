# Regime detection

The rules describe overlapping relevance on a zero-to-one scale. The development reference
uses the pre-July 2024 issue snapshots. The wind and solar signals are weather-based proxies.
They multiply a high-wind or high-irradiance score by a smooth low-auction-price score. This
represents the potential for surplus under prevailing price conditions. The ramp score uses
one-hour absolute changes in the two published weather proxies and retains that
proxy interpretation. Volatility uses the last available day of spread observations. Negative-price risk
increases as the known auction approaches zero. The structural-shift signal describes sustained
covariate departure from its development reference. The balanced score is the complement of the
largest supported rule.

| Requested state | Implementation |
|---|---|
| Wind-driven surplus | Issued IFS wind speed and low day-ahead price |
| Solar-driven oversupply | Issued shortwave irradiance and low day-ahead price |
| Rapid renewable ramps | Largest standardized one-hour wind or irradiance change |
| High volatility | Volatility of available historical spreads |
| Negative-price risk | Smooth low-auction indicator |
| Structural market changes | Rolling standardized covariate deviation |
| Normal conditions | Complement of maximum supported rule relevance |
| Demand pressure, high residual load and conventional scarcity | Missing because valid historical load, generation and capacity vintages are unavailable |

Missing weather suppresses the relevant weather rule and remains identifiable through issue
quality and the original availability columns. The three unsupported physical regimes remain
null in the issue data. Normalization uses development medians and interquartile ranges.

The statistical comparisons are a four-component diagonal Gaussian mixture of market inputs,
a plug-in hidden Markov filter over the same emissions, a four-component mixture of six
frozen Mini principal components, and a mixture of economic relevance plus those principal
components. Each mixture supplies mutually exclusive state probabilities in its own coordinate
system. Cluster IDs are interpreted with empirical state descriptors. The rule scores represent
overlapping indicators.

Adjacent pre-July 2024 responsibilities estimate the HMM transition matrix with smoothing.
The filter divides market-mixture posterior responsibilities by the fitted mixture prior to
recover relative emissions. At issue \(t\) it advances the state using the transition matrix
and multiplies by the new emission. Longer gaps use an integer transition power based on
the 3.25-hour archive cadence. The recursive state at one issue has no dependency on later
emissions. Irregular additional query times affect the resulting discrete approximation.
The fit period is warm-up for this sequence. The first gate-training issue occurs after
the regime-model fit cutoff. [Electricity forecasting example using HMMs](https://onlinelibrary.wiley.com/doi/10.1155/2013/648101).

The comparison uses out-of-sample regime-only and regime-plus-confidence gates, as well as
coverage, persistence, year-level descriptors and conditional error. Dominant-state time
series use the maximum score for descriptive transition counts; the gate receives the full
vectors. Results appear in [regime analysis](../reports/REGIME_ANALYSIS.md).
