# Phase 6 translator comparison

The common market target was ID-AEP minus day-ahead, with one native context cut at the last released observation. Chronos-3 Mini, numeric historical context, forecast window, quantiles and forecast issue are held fixed. The native implementation and the meaning of the Phase 5B waypoint are audited separately. [Native translation audit](../docs/NATIVE_TRANSLATION_AUDIT.md)

## Pre-2026 selection

| Translator on 24 representative 2025 issues | MAE (€/MWh) |
|---|---:|
| S0 native no text | 26.52 |
| S1 exact Phase 5B revision waypoint | 43.76 |
| S2 one-quarter weather hypothesis | 34.33 |
| S2 duration-aware weather hypothesis | 31.35 |
| S3 compatible local Qwen translator | 29.45 |
| S4 economically constrained translation | 31.13 |

The 2025 lock chose duration-aware S2 for the vocabulary comparison. S3 used local Qwen2.5 reasoning only to select a direction or abstain, then checked the answer against the admitted issue-time evidence. The translator returned one accepted statement across the 32 core validation issues. The paid official Bedrock route was not evaluated. The local model cannot be used to infer how the official translator would perform.

The conditional analogue median waypoint, a separate retrieval arm, scored 25.08 €/MWh on the 24 representative validation issues. This comparison uses released historical target values, which can legitimately supply a value hint for an explicitly conditional scenario. The market weather arms supply no price value hints. [Validation lock](../results/phase6/validation-lock.json)

## Frozen 2026 behavior

On the 120 representative products, duration-aware S2 scored **43.07** versus **53.66** for the Phase 5B waypoint (paired change **−10.59**, 95% block interval **−17.56 to −3.43**). Native no text scored **36.07**. The stricter S4 policy moved fewer forecasts and scored **40.16**, which was **4.08** worse than S0 (**+1.09 to +7.51**).

The local S3 translator delivered one evidence-admitted statement in the 48-product retrospective audit. It scored **47.47 €/MWh** and differed from S2 by **−2.57** (95% block interval **−8.89 to +4.32**, adjusted **p=1.000**). On its one active issue, absolute error increased by **86.89** relative to the native numerical forecast. The prompt processing averaged **1.27 seconds** per issue. The paid official route remains unmeasured, and the largely abstaining local pipeline gives no evidence of translator superiority. [Point scores and coverage](../results/phase6/scores.csv), [Paired contrasts](../results/phase6/paired.csv)
