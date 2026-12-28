# Energy-TSFM-R Phase 5A results

Phase 5A expanded the experiment to **all 32,840 eligible 2026 products**.
The best census forecast was **B8 delayed-error weighting** at **36.52 €/MWh
MAE**, versus **36.81** for day-ahead. The nominal 95% seven-day interval for
the difference was **[−0.555, −0.012]**, but the adjusted p-value was **0.623**
and longer blocks included zero. Day-ahead remains the frozen Phase 5B
reference.

## Findings

1. **Why 221 and 618?** The older samples were deliberate systematic grids
   with strides of 149 and 53. They overlap on four products. The first
   preserved an expensive native-model benchmark; the second expanded the
   numerical retrieval comparison. They covered seasons well and missed
   many tail events seen on the census.
2. **How many evaluated?** The source snapshot has 34,368 genuine Berlin-year
   records. The eight issue-boundary rows and 1,520 missing-anchor rows left
   32,840 eligible products, all scored. Exact F2 has 1,428 predefined strata
   and 1,641 matched products after adding the legacy archive.
3. **Which forecast led?** B8 had the lowest census MAE and WIS. Day-ahead
   retained the lowest RMSE among the mandatory census arms. Ridge
   outperformed XGBoost on census MAE, and A06 was the strongest adapted
   backbone carried from Phase 5. Exact F2 improved on A06 on its own
   predefined, matched strata.
4. **Did anything establish superiority to the auction?** The adjusted
   comparisons and block-length sensitivity did not establish it. The
   B8 point improvement was 0.77%, with 14- and 28-day intervals crossing zero.
5. **Did retrieval add value?** B5 reduced A06 MAE by **1.20 €/MWh**
   (3.16%) with a **[−1.44, −0.98]** seven-day interval and adjusted
   **p < 0.001**. It gained in all supported economic cohorts versus A06
   and trailed the auction by 0.12 overall. Standalone regime-aware
   retrieval scored 36.73, an uncertain 0.08 below the auction.
6. **Did G10 beat static averaging?** It reduced optimized-static MAE
   from 38.25 to 37.80. Its nominal seven-day interval excluded zero
   while longer blocks and the adjusted test did not support a reliable
   advantage. The gain over optimized static weights was only 0.03 in
   validation, and G10 lagged equal weights on the census.
7. **Did full adaptation justify its complexity?** G14 scored 37.11
   versus 36.92 for fixed retrieval and 36.52 for simple delayed errors.
   The compact relevance classifier’s census AUC was 0.531. It selected
   the fixed retrieval blend on 99.68% of products and added essentially
   no point gain.
8. **What should stay?** Retain day-ahead, simple delayed-error weighting,
   A06, fixed retrieval, equal weighting and the original conventional
   controls. Use G10 as a locked regime comparison. Regime shrinkage of
   the fixed blend improved on B5 by 0.17, with a [−0.25, −0.10] interval,
   but its day-ahead comparison remained uncertain.
9. **What stays experimental?** The full gate, relevance classifier,
   residual correction, high-risk fallback and text conditioning. The
   high-risk fallback cut the fixed blend’s spread in half under weak
   evidence and scored 36.84. Chronological text coverage remains
   insufficient for a forecasting model.
10. **What is frozen for Phase 5B?** B0 is the primary reference, with
    B8 and the B5–A06 contrast fixed as numerical controls. The 2025
    parsimony screen selected B7 within its validation shortlist; its
    weaker expanded result is why the handoff retains the simpler market
    reference and labels the numerical arms as challengers.

The study reuses the 2026 year as exploratory evidence. Labels enter delayed
expert error statistics only after release. The full dense run used
the original Phase 5 feedback cadence and reproduced the 3,297 prior issue
forecasts before scoring. The independent 2027 period remains available
for confirmatory evaluation.

The final audit checked 525,440 saved neighbor references against their
publication and non-overlap rules. A repeated scoring pass produced an identical
score digest. The test suite passed 37 tests with one CUDA-dependent test skipped.

[Coverage audit](EVALUATION_COVERAGE_AUDIT.md) ·
[Expanded benchmark](EXPANDED_BACKTEST_RESULTS.md) ·
[Statistical robustness](STATISTICAL_ROBUSTNESS.md) ·
[Selected architecture](../docs/SELECTED_MODEL_ARCHITECTURE.md) ·
[Prospective protocol](../docs/PROSPECTIVE_EVALUATION_PROTOCOL.md).
