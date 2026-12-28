# Adaptive forecast fusion

The primary runtime branches are day-ahead, A06, historical numerical analogues, and
spread XGBoost. The document forecast carries an unavailable mask. Computation can use
absolute prices with day-ahead as one expert. Since eligible weights sum to one, this is
equivalent to a spread combination with zero spread for the auction expert.

An eligible component receives
\[
w_{j,t}=\frac{m_{j,t}\exp(g_j(u_t))}{\sum_k m_{k,t}\exp(g_k(u_t))},
\qquad \widehat y_t=\sum_j w_{j,t} f_{j,t}.
\]
Masks are applied before softmax, after policy smoothing and before static normalization.
When all proposed weight is lost, the policy assigns mass to the available auction expert
or to the first available expert in the explicit no-auction experiment.

Gate inputs comprise observed market variables, an economic or statistical regime vector,
Mini context, analogue distances and disagreement, released-error history, widths and
cross-branch dispersion, and distribution monitoring features. A linear layer and a
12-unit tanh challenger share the same input scaling scheme. Normalization is fit on
the model’s matured training rows. The settings compare MAE, Huber, mean pinball and a
point-plus-seven-quantile-score objective. Chronological training permits a penalty on the
total variation of adjacent weight vectors. Experts and native representations remain
fixed within a gate fit.

The static ensemble solves a validation mean-absolute-error optimization on the simplex.
Hard selection uses the largest log weight with a validation-selected penalty for switching
and an optional minimum number of issues between switches. A loss of branch availability
allows an immediate switch. Soft inference compares causal exponential weight smoothing.

For recurrence-based retrieval, distances combine adapted embeddings, fundamentals,
calendar and economic or latent state vectors. The strong controls are the fixed adapted
distance and the market-only distance. The hard state restriction requires 60 eligible
candidates before activating. The feature-importance variant increases wind and solar
dimensions according to the corresponding rule relevance. A separate route selects
20 or 50 neighbors from current ramp, volatility and distribution-shift scores.

Two branch relevance models estimate a sigmoid-style weight for either the direct
analogue forecast or an A06 forecast shifted by half the released historical error
estimate. Both train on prior-only component forecasts and released outcomes. Their
nonzero evaluation weights and actual applied scale are exported.

Quantile-function blending sums component quantiles at their reported levels.
Distribution pooling instead constructs a mass-weighted union of branch predictive support
and inverts its CDF. It uses the actual weighted analogue outcomes for the retrieval expert.
For other experts, it uses 100 midpoint-probability atoms from linearly interpolated
quantiles with clamped outer tails. Point forecasts use their original branch weights.
The calibration challenger estimates normalized signed residual quantiles from 2025
predictions in two observed-risk groups. Its width changes are empirically fitted.
