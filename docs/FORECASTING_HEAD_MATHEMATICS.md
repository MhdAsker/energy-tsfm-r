# Forecasting head mathematics

On each eligible product, the supervised target is the realized ID-AEP minus
the published day-ahead price. For direct ablations the target is ID-AEP. Both
target scales are 50 EUR/MWh in normalized units. Market inputs use fitted training
means and standard deviations and preserve missingness indicators. A 64-wide residual
MLP for the selected designs combines a projection of market features with the
512-dimensional frozen latent. Layer normalization and GELU are applied before a
SiLU residual block with dropout. A04 replaces this network with a linear layer.

The network emits a median and six gap logits. Each lower quantile subtracts a
sum of softplus-positive gaps from the median, and each upper quantile adds such a sum.
For residual adaptation, the output median equals the prior median plus the
predicted shift. Each prior adjacent gap is floored at a small positive value and
multiplied by the exponential of a correction clipped to [−4, 4]. Both constructions
produce ordered quantiles at 0.05, 0.10, 0.25, 0.50, 0.75, 0.90 and 0.95.

The primary objective is mean pinball loss across seven quantiles and all origins.
The point-objective comparisons use an equal weighted mixture of pinball with MAE,
Huber at normalized delta 0.5 or MSE on the median. This keeps supervision on the
intervals. The tail-aware loss triples weights beyond the training prefix's 1st
or 99th price percentile. Bias regularization adds 0.1 times squared batch mean
normalized median error. No direction classifier is used. WIS is twice the mean
pinball score on the symmetric seven-quantile grid.

The same nominal 60-minute lead can imply more than a day of unobserved ID-AEP
quarters. A07 forecasts a fixed 208-quarter univariate spread path from the latest
released delivery and reads the requested delivery's effective index. The official
Chronos-2 LoRA fits the same indexing rule with the masked supervision described in
the training protocol. Only the single queried delivery contributes its training label.
