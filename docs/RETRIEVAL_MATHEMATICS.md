# Retrieval mathematics

Raw Euclidean distance uses a training scale and division by the square root of the context length. Unit-normalized history vectors make squared Euclidean distance proportional to cosine distance. Row centering before normalizing gives the same relation to correlation distance. Missing raw spreads are filled by their own available window median, or zero when no spread is observed. Other continuous blocks use pre-2024 medians and standard deviations and divide distances by the square root of dimension. Unsupported columns contribute zero.

The hybrid combines frozen Mini, fundamentals and calendar distances using one of three simplex weight vectors. The supervised diagonal metric estimates a regularized regression of released spreads on the standardized fundamental variables and scales dimensions by clipped relative absolute coefficient magnitude. Validation determines the fixed representation and aggregation. It also compares equal weights with stable exponential weights

\[
w_i = \frac{\exp(-(d_i-\min_j d_j)/\tau)}{\sum_j \exp(-(d_j-\min_l d_l)/\tau)}.
\]

Analogues forecast spreads relative to the query’s auction price. The local ridge forecast fits the analogue spreads on fundamental offsets from the query and evaluates at zero offset. It penalizes slopes and leaves the intercept free. Empirical quantiles invert the weighted discrete CDF. Between-scenario variation is measured by weighted standard deviation. The effective neighbor count is \(1/\sum_i w_i^2\).

The fixed blend adds a selected share of the difference between the analogue and A06 points. The residual variant adds a selected share of historical A06 errors \(y_i-\hat y_i\) and shifts all forecast quantiles by the same amount. The validation thresholded variant takes the historical correction only when distance, disagreement and minimum data completeness pass fixed cutoffs.

Quantile-function blending forms \((1-\lambda)Q_{A06}(p)+\lambda Q_R(p)\). A mixture instead forms \((1-\lambda)F_{A06}(x)+\lambda F_R(x)\) and inverts that CDF. The implementation uses 200 midpoint-probability atoms from an interpolated A06 quantile curve with tails clamped at the outer quantiles. This tail convention limits extrapolation of extreme probabilities. The analogue mixture combines these atoms with the actual weighted historical spread distribution.

Paired MAE and seven-quantile-score differences use daily loss totals and counts, a Bartlett HAC estimate with up to seven daily lags, and 2,000 circular seven-day block bootstrap replicates. The reported “WIS” follows the prior phase convention of twice the mean seven-level pinball loss. It is a seven-quantile approximation. Holm adjustment is applied within sample, memory policy and comparator.
