# Energy-TSFM-R Phase 5 architecture

```mermaid
flowchart LR
  I[Forecast issue and verified vintages] --> B[Day-ahead, A06 and XGBoost]
  I --> R[Overlapping regimes, market context and drift]
  R --> H[Released historical analogue search]
  B --> G[Masked forecast fusion]
  H --> G
  R --> G
  H --> E[Evidence links and diagnostics]
  I --> D[Versioned document evidence]
  D --> E
  G --> O[Point forecast and predictive intervals]
  G --> P[Pending forecast queue]
  A[Published ID-AEP target] --> P
  P --> F[Released error statistics and error alarms]
  F --> G
```

Each expert has a point estimate, eligibility mask and predictive distribution. The
day-ahead expert provides the strong market reference. A06 is the frozen Chronos-3 Mini
energy-conditioned spread head established in Phase 3. Historical retrieval includes fixed,
hard regime-restricted, soft regime and adaptive-neighborhood variants. The document
branch collects source evidence at issue time. Its forecasting weight is zero because
the Phase 4 corpus supplies no matched development coverage.

The system exposes the full gate as a challenger alongside an independently locked
validation champion. Replay files preserve observed fundamentals, branch availability,
forecast weights, regime and drift fields, historical sources, published outcome events
and the reasons for weight changes. Input-group counterfactuals measure prediction-weight
changes when a group is replaced by its training reference with other groups fixed.
These are model sensitivities. The oracle appears only in evaluation outputs.

## Reproduce

Run in the existing Phase 3 and Phase 4 research environment from the repository root.
The material inputs are the verified Phase 1 panel, frozen Phase 3 cache, Phase 4 memory
and evaluation archives. The artifacts remain local.

```powershell
python scripts/phase5_signals.py
python scripts/run_phase5.py
python scripts/phase5_figures.py
python scripts/phase5_verify.py
python -m pytest -q
```

`artifacts/phase5/signal-lineage.json` pins the inputs and rolling fit cutoffs.
`frozen.json` records 2025 decisions. `gates/` contains the CPU PyTorch packages for
final inference and ablations. The reproducible historical replay is a data interface
for a later research terminal.
