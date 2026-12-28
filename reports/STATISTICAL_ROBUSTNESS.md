# Statistical robustness

The 2026 results are exploratory. Each comparison below uses paired product
losses, daily summed losses and counts, and a Bartlett HAC estimate with up to
seven daily lags. The confidence intervals use 2,000 circular block draws.
The census family uses Holm adjustment by comparator. Cohort families use a
separate adjustment across predefined conditions for each contrast. Nominal
intervals and adjusted test results answer different questions.

| Census contrast | MAE difference | 95% interval, 7 days | 14 days | 28 days | Holm p |
|---|---:|---:|---:|---:|---:|
| B8 delayed errors vs day-ahead | −0.284 | [−0.555, −0.012] | [−0.575, +0.014] | [−0.600, +0.017] | 0.623 |
| B5 fixed retrieval vs A06 | −1.203 | [−1.441, −0.982] | [−1.445, −0.948] | [−1.463, −0.924] | <0.001 |
| B5 fixed retrieval vs day-ahead | +0.116 | [−0.199, +0.431] | [−0.237, +0.467] | [−0.235, +0.455] | 1.000 |
| B8 delayed errors vs fixed retrieval | −0.400 | [−0.533, −0.266] | [−0.548, −0.255] | [−0.552, −0.260] | <0.001 |
| G10 regime-only vs static optimized | −0.445 | [−0.987, −0.040] | [−1.098, +0.023] | [−1.120, +0.028] | 0.401 |
| Full adaptive vs day-ahead | +0.301 | [−0.132, +0.764] | [−0.181, +0.785] | [−0.175, +0.787] | 1.000 |
| Compact relevance gate vs fixed retrieval | +0.001 | [−0.001, +0.002] | [−0.001, +0.002] | [−0.001, +0.002] | 1.000 |
| Regime shrinkage vs fixed retrieval | −0.174 | [−0.253, −0.098] | [−0.262, −0.093] | [−0.264, −0.094] | <0.001 |
| Fixed blend guard vs fixed retrieval | −0.086 | [−0.179, +0.004] | [−0.185, +0.016] | [−0.185, +0.017] | 0.780 |

B8’s nominal improvement over day-ahead is **0.77%**. Its 3-day interval
was [−0.556, −0.016] and its longer-block intervals include zero. The adjusted
test gives no defensible superiority claim. The B5 improvement over A06 is
**3.16%** and persists across block lengths, while B5’s auction comparison is
inconclusive. Numerical retrieval corrects some A06 errors. Its added value
depends on the benchmark from which the comparison starts.

## Conditionally useful retrieval

The economic score cohorts use a 0.55 threshold and can overlap. Realized
cohorts are labeled separately. Values are census MAE differences with
7-day confidence intervals. Negative values favor fixed retrieval.

| Cohort | Products | B5 minus A06 | B5 minus day-ahead |
|---|---:|---:|---:|
| Wind surplus proxy | 2,502 | −1.85 [−2.50, −1.23] | +1.06 [+0.27, +1.85] |
| Solar surplus proxy | 3,029 | −1.69 [−2.40, −0.96] | +0.98 [+0.29, +1.64] |
| Renewable ramps | 10,592 | −1.25 [−1.48, −1.03] | −0.30 [−0.72, +0.13] |
| High volatility | 6,812 | −1.61 [−2.08, −1.14] | +0.51 [+0.00, +1.05] |
| Negative-price risk | 2,799 | −2.10 [−2.95, −1.30] | +1.39 [+0.69, +2.15] |
| Covariate displacement | 11,982 | −0.94 [−1.35, −0.55] | +0.38 [−0.18, +0.96] |
| Balanced | 5,490 | −0.91 [−1.42, −0.47] | −0.41 [−0.94, +0.12] |
| Realized negative price | 2,642 | −2.08 [−2.97, −1.31] | +1.70 [+0.75, +2.78] |
| Realized price ≥200 €/MWh | 5,756 | −1.24 [−2.05, −0.59] | +2.97 [+2.05, +4.36] |
| Realized absolute spread ≥100 €/MWh | 1,506 | −0.01 [−0.98, +0.92] | −0.47 [−2.26, +1.62] |
| Negative day-ahead price | 1,859 | −1.94 [−2.99, −1.02] | +1.21 [+0.49, +2.00] |

Each supported economic cohort improved over A06 after its cohort correction.
None established an advantage over day-ahead. For negative-price risk and
realized spikes, adjusted tests favored day-ahead. The largest absolute
spread cohort supplies little evidence that analogue blending helps.
Forecast-risk, dominant-state and threshold sensitivity grids are available in
`regime-paired.csv` and `regime-thresholds.csv` with matched product and day counts.

The compact relevance gate achieved **0.520 validation AUC** and **0.531
census AUC**. The 0.45 validation threshold activated retrieval on **99.68%**
of products. It left the fixed policy almost unchanged. Fixed retrieval
improved A06 on 19,054 products and hurt on 13,786. An average improvement
therefore coexists with many failed issue-level corrections. Neighbor diversity
was substantial. The median effective count was 48.8 of 50 from 18 different
calendar months. The ten most frequent top neighbors covered 2.16% of queries.
[Paired cohort figure](figures/phase5a/conditional-effects.png).

## G10 stability

G10’s validation advantage over G07 was 0.030 €/MWh. It improved on G07 in seven
of twelve validation months. Monthly differences ranged from −0.444 in April
to +0.257 in September. Development-only rule-score perturbations of ±0.25
logit units moved validation MAE between 29.397 and 29.401, close to the
29.399 original. The fundamental-only gate scored 29.866 in the same validation.
In the expanded replay, G10 assigned 63.4% mean weight to XGBoost and gave
one branch more than 75% weight on 36.6% of issues. The regime gate improved
the static optimized ensemble’s point MAE, but that result did not survive
multiplicity or longer block lengths and both were behind the auction.
