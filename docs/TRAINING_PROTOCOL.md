# Phase 3 training protocol

## Chronological corpora

The Phase 1 panel checksum is verified before use. Feature windows use
`Market.visible` and the last maturity-eligible ID-AEP delivery. An example
uses a target for training only if its release precedes the fit cutoff. A
14-day delivery embargo also applies. Development fits use 65,596 eligible
2023–2024 rows and validate on 2025 rows whose labels matured before 2026.
The frozen 2026 refits use 99,176 eligible pre-2026 rows. The primary replay
uses exactly the 221 Phase 2 issues and deliveries with matching realized
prices and auction anchors. A separate 32,840-product census uses every
eligible 60-minute delivery for the selected and principal heads plus
available conventional baselines. 2026 remains a retrospective study.
2027 is reserved for prospective evaluation.

Phase 1's reconstructed publication clocks remain in force. Phase 3 has
no certified load, renewable generation, capacity or residual-load
forecast vintages. Archived IFS wind-speed and irradiance fields describe
weather, and their changes are weather ramp proxies. An auxiliary auction
prediction would reuse a value already known at the issue, so a meaningful
physical multi-task experiment was unavailable. The four regime scores
derive from training-fitted medians/IQRs of spread volatility, auction
price, wind speed and irradiance. They carry no future regime labels.

## Optimization and freeze

Smoke training precedes the model sweep. The first tuning grid runs widths
64, 128 and 256 with learning rates 0.001 and 0.003 on every fourth
eligible development origin. The winner's width and rate are shared by
the nonlinear comparisons. The full development runs optimize AdamW with
gradient clipping, dropout and cosine scheduling. Epoch and architecture
selection use 2025 median MAE with WIS as tie-breaker. Validation selects
among A04, A05, A06, A07 and A10. Ablations and alternative objectives have
their own recorded validation epoch. Final refits re-run cosine scheduling
through each selected epoch budget. The main head selected on 2025 is
A10. Its first epoch is the retained model.

Cache identities include the checkpoint revision, as-of data manifest,
source hashes, extractor version, history length and runtime versions.
Arrays are keyed by released delivery and issue-specific joined features
and timestamps are preserved separately. The process saves each cache
chunk and each head training epoch. The head resume file includes AdamW,
scheduler, model and earliest retained validation state. CUDA runs may
use bfloat16 when supported. The measured experiments used CPU float32.

LoRA uses a fixed 288 + 208 quarter window per issue. `min_past=288` and
the exact length force the official training dataset to split at the
intended boundary. The future vector holds the matured supervision only
at the effective queried position, keeping the other positions masked.
Ranks 4, 8 and 16 use the same seeded budget of 24 steps with batch size
4 from a pool of 1,536 chronological windows. Validation MAE picks rank
16. The direct matched LoRA comparison uses the identical Chronos-2
checkpoint, input and horizon through an untuned path. The earlier F4
Chronos-2 model is an additional comparison with different inputs.
The budget makes LoRA an adaptation pilot. Broad/full fine-tuning was
outside the measured hardware budget.

## Reproduce from the repository root

```powershell
python -m pip install -e ".[phase3,dev]"
python scripts/verify_manifest.py
python scripts/phase3_data.py development
python scripts/run_phase3.py select
python scripts/run_phase3.py refit
python scripts/phase3_lora.py select
python scripts/run_phase3.py efficiency
python scripts/phase3_lora.py efficiency
python scripts/phase3_data.py evaluation
python scripts/phase3_lora.py evaluate
python scripts/run_phase3.py evaluate
python scripts/analyze_phase3.py
python scripts/verify_phase3.py
python -m pytest
```

The evaluation relies on the preserved Phase 2 forecast and census
artifacts. Those can be regenerated following
[the Phase 2 protocol](ZERO_SHOT_EXPERIMENTS.md). Use a common chrono split,
anchor availability mask and realized-price target when comparing results.
