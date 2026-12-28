# Selected Phase 5A forecast architecture

The **frozen Phase 5B reference is B0**, the known day-ahead price at the
60-minute issue. The phase also freezes **B8** as the numerical research
challenger and **B5 versus A06** as the direct analogue comparison. Retain
XGBoost and ridge as conventional references and the exact F2 checkpoint and
date-band protocol as the zero-shot comparator.

| Role | Configuration |
|---|---|
| Phase 5B primary reference | B0 day-ahead, with an issue-availability guard |
| Competitive compact numerical challenger | B8 error-only exponential weighting, Phase 5 locked route, 0.99 observation decay, temperature 8 €/MWh |
| Adapted foundation model | A06 frozen Chronos-3 Mini energy-conditioned head |
| Fixed retrieval comparison | B5, equal blend of A06 and 50 phase-causal adapted analogues with temperature 0.25 and 36-hour spacing |
| Stationary controls | B6 equal weights and B7 Phase 5 validation-optimized weights |
| Regime challenger | B9, the existing 25-parameter G10 model |
| Experimental | Direct relevance gating, regime-dependent shrinkage, high-risk guard, full G14, and optional text conditioning |

The validation-only minimal ensemble selection was **B7**. Its 2026 census
score of 38.25 €/MWh fell behind B0’s 36.81. B8 scored 36.52, but its
advantage over B0 did not meet the multiplicity and block-length checks.
This keeps B0 as the comparison reference while preserving B8 for a
numerically stronger exploratory control. The selection record distinguishes
2025 validation from the 2026 retrospective handoff.

The memory and state services share the same issue-clock safeguards.
Use the released ID-AEP ledger to update expert losses. The census extension
preserves the original Phase 5 state and feedback observation cadence by
inserting additional forecast requests into that stream. Extra requests
receive the released state but do not change the rate at which feedback is
counted. No new deep gate was introduced in Phase 5A.

## Context-conditioning interface

`ContextEvidence` accepts a weather narrative, forecast revision, structured
event, market notice or analogue summary. The issue-view function requires
a source identifier, revision, original publication, verified availability,
and provenance reference. It filters future versions and resolves the latest
visible revision per source. A forecast may refer to a future event if its
supporting notice was already observable. An analogue summary must respect
the release of the historical continuation. A future Phase 5B branch can use
this interface and compare against identical B0 and B8 predictions, with
text coverage and point-in-time controls reported separately.

There is no document forecast in the selected architecture. The evidence
corpus is still 24 records, with inadequate chronological development and
validation coverage. [Document audit](../reports/DOCUMENT_CORPUS_AUDIT.md).

## Reproduce the consolidation

Run in the existing research environment at the repository root.

```powershell
python scripts/phase5a_lock.py
python scripts/phase5a_coverage.py
python scripts/phase5a_zero_shot.py
python scripts/phase5a_dense.py
python scripts/phase5a_guard.py
python scripts/phase5a_evaluate.py
python scripts/phase5a_figures.py
python -m pytest -q
```

The zero-shot and dense passes use separate monthly checkpoints. The dense
manifest identifies the frozen inputs and inherited expert schedules.
`artifacts/phase5a/phase5b-baseline.json` pins the handoff to the actual
configuration and model artifacts. The next independent evaluation follows
the [prospective protocol](PROSPECTIVE_EVALUATION_PROTOCOL.md).
