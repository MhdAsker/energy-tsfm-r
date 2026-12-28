# Phase 3 parameter and compute efficiency

The original Chronos-3 Mini has 46,430,990 frozen parameters in the
external-head experiments. The Chronos-2 LoRA has 119,477,664 original
parameters. Percentages use trainable divided by frozen plus trainable.
All fits used CPU float32 with four intra-op threads. GPU memory
remains unmeasured. Latency is elapsed wall time per origin in a batch.

| Study arm | Trainable | Share | Package | Final fit | 2026 MAE | 2026 WIS |
|---|---:|---:|---:|---:|---:|---:|
| A04 Linear Mini head | 3,605 | 0.0078% | 27.1 kB | 0.79 s | 35.20 | 25.30 |
| A05 Nonlinear latent head | 38,731 | 0.0833% | 169.3 kB | 1.24 s | 34.47 | 23.95 |
| A06 Energy head | 42,855 | 0.0922% | 187.6 kB | 1.30 s | 33.85 | 23.83 |
| A07 Latent residual head | 42,855 | 0.0922% | 187.7 kB | 2.83 s | 36.80 | 25.71 |
| A07_output Quantile-output correction | 5,401 | 0.0116% | 27.1 kB | 8.36 s | 34.95 | 23.63 |
| A08 Chronos-2 LoRA rank 16 | 1,179,648 | 0.9777% | 4.74 MB | 29.67 s | 38.03 | 26.64 |
| A10 Regime-conditioned head | 43,111 | 0.0928% | 188.9 kB | 1.32 s | 34.04 | 23.76 |
| A06_tabular Supervised neural control | 9,063 | 100% | 43.4 kB | 4.49 s | 34.92 | 22.24 |

The 3,605-parameter linear head lagged the zero-shot Mini on both MAE
and WIS. The smallest measured external package with similar point MAE and
better WIS than Mini was A07_output. A06 gained 1.12 EUR/MWh in MAE on
the matched sample and its WIS was essentially flat. The tabular control
had the best WIS, with broader intervals and higher MAE than A06. These
trade-offs provide no evidence that maximum compression or the largest
adapter is the best choice across objectives.

Fit time excludes feature extraction and allocation. The development
encoder cache computed 1,093 release windows for 100,468 eligible
pre-2026 feature rows in 44.9 s with both the pretrained and random
embeddings and the spread prior. A06 cached batched invocation was
0.17 ms per origin and A10 was 0.18 ms, including package load and
preprocessing amortized over 221 origins. A fresh encoder verification
on 16 rows took about 14 ms per origin in a batch. A dedicated
single-origin serving benchmark remains unmeasured. Chronos-2
LoRA's batched replay averaged 71.4 ms per origin and its identical
untuned path averaged 70.8 ms. Earlier Phase 2 Mini F2 and Chronos-2 F4
forecasts took roughly 174 and 672 ms per origin with their broader
native covariate paths. Differences include model architecture and input
formulation. This is a cost comparison across implemented methods.

All 170 Chronos-2 base state tensors matched the original after LoRA
fitting. Its trainable names were LoRA parameters and zero-initialized
output factors changed. Mini's before/after hashes matched. The
standalone verification regenerated embeddings from original Mini
weights and recovered both packaged forecasts within 0.00007 EUR/MWh.
Full counts, fit seconds and latency fields are in
`artifacts/phase3/parameter-efficiency.csv`.
