# Phase 4 retrieval architecture

The target is the German quarter-hour ID-AEP price, with one hour between issuance and delivery. A06 provides the base point and seven quantiles. It uses frozen Chronos-3 Mini features, the available auction and energy variables, and a small Phase 3 forecasting head. Its 2026 forecasts are reproduced from the saved model and matched to Phase 3 before retrieval.

```mermaid
flowchart LR
  I[UTC forecast issue] --> F[Point-in-time inputs]
  F --> M[A06 point and quantiles]
  F --> V[Episode similarity features]
  V --> E[Release-filtered exact market search]
  E --> A[Analog spreads and historical A06 errors]
  M --> O[Fixed blend, correction, and conditioned head]
  A --> O
  I --> T[Version-filtered BM25 document search]
  T --> D[Document evidence and structured event features]
  D --> H[Coverage check and document correction]
  O --> Z[Diagnostics and replay outputs]
  H --> Z
```

The release-sorted episode catalog exposes an eligible prefix. Exact Euclidean vector search scores only eligible IDs. Fundamental similarity uses visible auction trajectories, delayed prices, historical spread volatility, weather proxies, ramps and calendar. Raw representations cover five price and spread lookbacks. The DTW comparison reranks a 256-episode raw correlation shortlist on 24 aggregate bins with a four-bin band. The frozen Mini and adapted head representations have separate coordinates. Each hybrid sums three independently scaled distances. The learned comparison is a supervised diagonal projection of the fundamental representation.

The replay evaluates retrieval-only estimates, fixed blends, rolling-error correction and a 13-parameter conditioned ridge head. Forecast inference retains frozen 2026 weights while the expanding memory admits matured observations on their publication clock. A thresholded residual challenger provides a fixed outlier and missing-data fallback. The validation lock includes the best positive challenger and its selected operational strength when validation favors the base forecast.

`artifacts/phase4/diagnostics.parquet` exposes the before/after forecasts, numerical estimate, residual magnitude and applied correction, eligible count, nearest and mean distance, ESS, disagreement, diversity, data completeness, foundation interval width, calibration inputs and document signals. Join `neighbors.parquet` by query episode and snapshot for identifiers and scores, and `document-evidence.parquet` by query episode for timestamped sources. The key `(episode_id, split, snapshot)` distinguishes requests. Positive challenger scores are research outputs. Production market replay and prospective evaluation are outside this phase.

## Reproduce the replay

Run from the repository root in the Phase 3 Python environment with the cache and model artifacts
described in the [Phase 3 report](../reports/PHASE_3_RESULTS.md). The acquisition command uses
`httpx` and `beautifulsoup4`. The ranking benchmark additionally uses `onnxruntime`,
`transformers` and `huggingface_hub`. Use the saved source receipts to reproduce the original
corpus when the rolling RSS feed or public IIP pagination changes.

```powershell
python scripts/phase4_memory.py
python scripts/run_phase4.py
python scripts/acquire_phase4_documents.py
python scripts/phase4_document_replay.py
python scripts/phase4_text_benchmark.py
python scripts/phase4_diagnostics.py
python -m pytest -q
```
