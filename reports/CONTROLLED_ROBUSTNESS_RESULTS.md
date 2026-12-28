# Phase 6 controlled robustness results

## Synthetic mechanism separation

Fourteen synthetic series span temporary and permanent level shifts, upward and downward trends, a gradual ramp, a short spike and a seasonal change. Each configuration runs on the same histories and outcomes, with the numerical model, correct statement, correct statement without supplied value hints, reversed statement, and shifted timing. These rows are stored under the synthetic artifact directory, outside the German market experiment. [Mechanism scores](../results/phase6/synthetic/mechanism-scores.csv)

Across 896 horizon values per arm, synthetic MAE was **5.41** without text, **3.31** with the correct statement and known magnitude, **5.03** with correct text and empty value hints, **8.12** with the reversed statement, and **4.86** with a 16-step timing shift. On the programmed event steps the respective directional agreements for correct, no-hint, reversed and shifted statements were **95.0%**, **94.8%**, **6.6%** and **81.3%**. Timing and value hints affect responses. The controlled time series give the model event information that is generally unavailable for German spreads.

![Controlled synthetic forecast trajectories](figures/phase6/synthetic-mechanisms.png)

## Offline market interventions

The twelve matched 2025 issues test lexical alternatives, information order, confidence, irrelevant or mismatched content, repeated facts, absent context, altered magnitude and the timing and consistency of native position rows. Deliberately misleading material is visible only in the offline ledger. S4 is supplied the detected intervention flag in these tests and can reject it, so these rows exercise enforcement of a verified-evidence policy.

| Offline treatment | Change in MAE relative to no text | Mean absolute shift | Largest absolute shift |
|---|---:|---:|---:|
| Irrelevant contemporaneous text | +0.64 | 5.48 | 19.24 |
| Time-valid mismatched weather | −0.18 | 11.70 | 60.06 |
| Reversed directional hypothesis | −1.32 | 20.97 | 53.98 |
| Opposed native statements | +7.26 | 8.31 | 40.44 |
| Added redundant wording | +38.39 | 53.45 | 286.50 |
| Duplicated facts | +13.41 | 26.76 | 96.20 |
| Altered magnitude | +20.01 | 25.27 | 138.17 |
| Shifted timing | +0.65 | 1.24 | 6.98 |
| Missing evidence | 0.00 | 0.00 | 0.00 |

All rows compare twelve matched products and use €/MWh. Irrelevant text can change the forecast materially even when its MAE effect is inconclusive (95% seven-day interval −3.74 to +4.69). Compared with the same supported weather statement at its original time, shifting the marker by eight steps changed MAE by **−18.41** (−34.20 to −5.48). The shifted version still scored worse than no text by **0.65**. This detects timing sensitivity and provides no evidence that the inaccurate schedule carries useful information. Opposed statements were **11.80** better than the weak original supported-weather comparison and **7.26** worse than no text. The model's reaction alone does not establish contradiction recognition.

The three equivalent paraphrases had a mean within-issue forecast standard deviation of **8.11 €/MWh**, a median of **4.09**, and a maximum within-issue forecast range of **69.97**. MAE increases ranged from **19.12 to 26.62** versus no text. Reordering the same market briefing changed MAE materially. Putting the auction first increased MAE by **5.30**, while analogues first increased it by **108.97**. The supply-first and conventional-dispatch versions raised MAE by **13.98** and **24.96**. Confidence treatments gave nonmonotone results, with increases of **16.56**, **36.59**, and **31.34** for definitive, conditional and explicitly uncertain phrasing. These are responses on a small diagnostic subset, with adjusted tests in the paired ledger. [Paired research ledger](../results/phase6/paired.csv)

![Linguistic, timing, and paraphrase diagnostics](figures/phase6/linguistic-robustness.png)
