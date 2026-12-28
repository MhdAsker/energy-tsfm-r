# Energy-TSFM-R Phase 4 results

The fixed blend of A06 and energy-adapted analogues reduced MAE from **33.85 to 33.40 €/MWh**
on the 221 matched 2026 products with expanding memory. The paired change was **−0.45 €/MWh**
with a 95% block interval of **[−1.22, +0.31]**. The wider 618-product probe showed a reduction
from **35.11 to 33.62** versus A06, while day-ahead alone scored **32.90**. The blend is a
candidate for prospective comparison, with the auction retained as the benchmark.

## Data and experimental lock

The market memory contains **10,180 index-eligible historical episodes**, including **9,005**
with stored chronological A06 errors. At the 2026 boundary 7,645 candidates had matured.
The corpus file contains 11,927 combined candidate and query rows, with 1,438 distinct released
price windows. Every episode contains four subsequent realized quarters. The evaluated forecast
uses the first quarter at the 60-minute lead. The phase uses one market and one available target.

The training head uses 345 2024 queries. Selection uses 713 matched 2025 origins. The refitted
conditioned head uses 1,058 matured rows, through 2025. All 2026 configurations were written
to `frozen.json` before evaluation. The primary retrospective sample reuses the 221 Phase 2 and
3 products. The broader probe takes every 53rd available delivery index, resulting in 618
matched products, four of which also appear in the primary sample. It is a same-year
sensitivity analysis. The prospective year remains 2027.

A06 is the adapted anchor and A03 is the best matched zero-shot configuration from the earlier
work. The expanding catalog adds an episode only after its full continuation is published.
The same fixed parameters score both memory policies. A prior-only A06 replay supplies errors
for residual correction, with development fits as of July 2023, January 2024 and July 2024 and
saved Phase 3 fits as of January 2025 and January 2026. A06 architecture selection and the
backbone’s later public release make this a retrospective simulation.

## Matched 2026 results

All scored rows have 221 common products. MAE and seven-quantile WIS are in €/MWh. A dash marks
a point-only baseline or unavailable empirical estimate.

| Arm | Configuration | Frozen MAE | Expanding MAE | Expanding WIS |
|---|---|---:|---:|---:|
| R00 | Day-ahead auction | 34.27 | 34.27 | — |
| R01 | XGBoost spread | 35.60 | 35.60 | — |
| R02 | Zero-shot Chronos-3 Mini | 34.97 | 34.97 | 23.85 |
| R03 | Adapted A06 | 33.85 | 33.85 | 23.83 |
| R04 | Raw price or spread analogues | 34.21 | 34.25 | 24.49 |
| R05 | Market fundamentals | 36.44 | 36.59 | 22.96 |
| R06 | Frozen Mini embeddings | 34.57 | 34.46 | 24.40 |
| R07 | Energy-adapted embeddings | 33.78 | 33.94 | 22.82 |
| R08 | Hybrid numerical distances | 35.74 | 35.98 | 21.08 |
| R09 | Fixed A06–R07 blend | 33.32 | 33.40 | 22.51 |
| R09 mixture | Distribution mixture with the same weight | 33.38 | 33.35 | 22.78 |
| R10 | Rolling-error correction | 34.01 | 33.92 | 23.82 |
| R10 guarded | Fixed confidence fallback | 34.01 | 33.93 | 23.84 |
| R11 | Conditioned ridge challenger | 35.10 | 34.90 | 24.47 |
| R12 | Random eligible episodes | 34.74 | 34.49 | 24.30 |
| R13 | Document-only forecast augmentation | — | — | — |
| R14 | Dual numerical and document augmentation | — | — | — |
| R15 | Learned diagonal metric | 36.43 | 36.39 | 21.94 |
| Control | Recency only | 34.09 | 34.26 | 23.58 |
| Control | Calendar only | 34.41 | 34.51 | 23.67 |
| Control | Shuffled eligible continuation labels | 35.31 | 35.89 | 23.60 |
| Prior baseline | Adaptive historical regression | 34.92 | 34.92 | — |
| Prior baseline | Ridge historical regression | 37.38 | 37.38 | — |

R07 was the direct representation winner in 2025 and in both 221-product replays. Frozen Mini
embeddings beat the issue-visible fundamental representation on MAE but trailed raw
spread analogues. Adapted embeddings therefore have the strongest point estimates in this
comparison. Hybrid retrieval has the lowest matched WIS and wider intervals. R15 improved
expanding fundamental MAE by 0.20 €/MWh and trailed the raw and adapted alternatives on the
221 products. R15 was the leading direct forecast in the 618-product probe with 32.70 MAE
and 21.41 WIS. Its ranking across samples is an additional prospective test.

In the matched replay, R07 and R04 scored below the auction, XGBoost, zero-shot and the prior
historical regression comparators. R07 also scored below random and recency controls in both
memory policies. The direct advantages against the auction and controls were small relative
to uncertainty. Full metrics, including RMSE, bias, weekly MASE, spread direction, negative
price classification, pinball loss and interval scores, are in `artifacts/phase4/scores.csv`.

## Paired effects

Entries are treatment minus comparator. Negative values favor the treatment. Intervals use
2,000 seven-day block draws. The significance tests use daily sums with a seven-day HAC
correction and apply Holm adjustment by comparator and sample.

| Treatment and comparator | Products | Delta MAE | 95% block interval | Holm p |
|---|---:|---:|---:|---:|
| R09 frozen vs A06 | 221 | −0.53 | [−1.33, +0.25] | 1.000 |
| R09 expanding vs A06 | 221 | −0.45 | [−1.22, +0.31] | 1.000 |
| R09 expanding vs auction | 221 | −0.87 | [−2.10, +0.41] | 1.000 |
| R10 expanding vs A06 | 221 | +0.07 | [−0.14, +0.28] | 1.000 |
| R09 expanding vs A06, broader probe | 618 | −1.48 | [−1.94, −1.03] | <0.001 |
| R07 expanding vs A06, broader probe | 618 | −2.02 | [−3.05, −1.01] | 0.002 |
| R15 expanding vs A06, broader probe | 618 | −2.40 | [−3.57, −1.30] | <0.001 |
| R09 expanding vs auction, broader probe | 618 | +0.72 | [−0.21, +1.64] | 1.000 |
| R07 expanding vs auction, broader probe | 618 | +0.18 | [−0.59, +0.97] | 1.000 |
| R15 expanding vs auction, broader probe | 618 | −0.20 | [−1.14, +0.64] | 1.000 |

R09 used 50 energy-adapted analogues, a distance temperature of 0.25, a weighted median and
a 50% blend. Its 2025 MAE was 27.31 versus 28.50 for A06. R10 used three six-hour raw-spread
analogues, equal weighting and a 10% correction. R10 improved on A06 by 0.04 in validation
and lost ground in both primary replay policies. R11 selected zero strength in validation.
Its table row shows the best nonzero challenger at 10%, with 2025 MAE 30.72. Its validation
policy defaults to A06. The simple R09 result justifies keeping the low-cost challenger.
The conditioned-head evidence did not justify adding learned neighbor attention.

## Probabilistic performance

| 221 products, expanding | Seven-quantile WIS | 90% coverage | Average 90% width |
|---|---:|---:|---:|
| A06 | 23.83 | 89.1% | 118.34 |
| R07 empirical | 22.82 | 90.5% | 132.60 |
| R08 empirical | 21.08 | 89.6% | 158.52 |
| R09 quantile blend | 22.51 | 91.9% | 125.47 |
| R09 distribution mixture | 22.78 | 90.0% | 117.69 |
| R10 residual shift | 23.82 | 89.6% | 118.34 |

The expanding quantile blend improved WIS by 1.32 versus A06 with a block interval of
[−2.64, −0.40]. Its Holm p was 0.297 in the primary score family. In the 618-product probe
the blend improved WIS by 1.18 with a block interval of [−1.51, −0.84] and adjusted p <0.001.
There the blend improved 90% coverage from 83.0% to 85.6%, with width increasing from 117.78
to 123.84. The mixture on the primary replay was closest to 90% marginal coverage and held
width near A06. It uses clamped base quantile tails and an empirical analogue distribution.

## Market conditions and confidence

In expanding memory the R09 blend reduced MAE by **3.07** across 28 large day-ahead ramps
and **2.12** across 28 high-volatility products. The subgroup cutoffs were fixed at the 2025
90th percentiles. It gained 0.74 over 35 realized spikes above or equal to 200 €/MWh.
It lost 1.51 over 25 high-wind products and 1.66 over the seven absolute spreads of at least
100 €/MWh. The 90% R09 interval covered only one of those seven large spreads. These small
subgroups provide hypotheses about shifts and tails.

The residual guard fell back on 48 of 221 expanding requests. It made primary MAE 0.008 worse
than unguarded correction. Nearest distance had Spearman ρ = −0.071 against unguarded improvement,
and disagreement had ρ = +0.014. ESS was fixed at three for this route. Distance and neighbor
disagreement did not identify a reliable correction opportunity. The distance, size, diversity,
availability, and spread/error scenario fields remain available for future analysis.

## Document retrieval and cost

The usable corpus comprises 18 SMARD headlines and six Rostock notices. BM25 returned relevant
documents at 53 of the 221 matched 2026 origins and zero 2024 training and 2025 validation
origins. The dense and hybrid rankers reached 0.95 recall@3 on eight curated timestamped queries
versus 0.45 for BM25. Forecast-level incremental document and dual effects are unestimated.
[Document corpus audit](DOCUMENT_CORPUS_AUDIT.md).

Building the historical memory took 18.5 seconds from the saved Phase 3 cache, with 44.9 MB
of Parquet and NumPy data. Building the full ablation search matrices took 1.07 seconds and
allocated 167.4 MB of vector and norm arrays. In the replay the selected blend route’s search
averaged 1.81 ms and the selected residual route averaged 0.83 ms. The full 13-method evaluation
search averaged 27.75 ms. Forecast assembly and evidence export logic averaged a further
9.93 ms per request. These are local CPU timings from cached feature vectors. They exclude
the upstream Chronos embedding pass. R11 adds 13 parameters and the supervised metric stores
20 scales. R11 took 0.18 ms median and 0.38 ms at the 95th percentile from already-ranked
neighbors. Exact vectors agreed with the simple NumPy reference on 64 real requests.
Replaying the frozen residual recipe reproduced all 1,060 saved requests. The audit checked
23,426 numerical evidence rows and 1,020 document evidence rows. The test suite passed
27 tests with one CUDA-dependent test skipped.

## Phase 5 handoff

Carry forward the fixed R09 analogue blend as a locked research challenger, the day-ahead
auction and A06 references, and the density mixture for interval comparison. Retain R07 as
an inexpensive direct comparison. The document branch remains a coverage and ranking pilot
until chronological training and validation can support it. The next phase can use the
exported confidence and evidence interface with independent 2027 confirmation. Keep R15 as
a prespecified alternate similarity comparison given its broader-sample result.

[Ablations](RETRIEVAL_ABLATIONS.md) · [Retrieval figures](figures/phase4/retrieval-summary.png) ·
[Replay instructions and schema](../docs/RETRIEVAL_ARCHITECTURE.md).
