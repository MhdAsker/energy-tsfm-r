# 2026 evaluation coverage audit

The Phase 5A census evaluated **32,840 of 32,840 eligible products**. The verified source
panel contained **34,368** genuine quarter-hours of Berlin delivery year 2026. That gives
**95.55% coverage of the available source observations**. The last source delivery was
24 December at 23:45 Berlin time. The remaining 672 calendar quarters from 25 through
31 December were outside the source snapshot.

## What restricted the previous runs

The 10,180 Phase 4 episodes were sampled historical candidates across 2023–2026.
Their count refers to the searchable memory. The smaller evaluation counts refer
to different sets of forecast requests:

| Sample | Designs and filters | Products | Berlin days | First and last delivery, UTC |
|---|---|---:|---:|---|
| Phase 2–5 matched | Every 149th quarter on the fixed UTC delivery grid, then the known-auction requirement and shared comparator set | 221 | 221 | 2 Jan 13:15 to 22 Dec 10:15 |
| Phase 4–5 probe | Delivery index divisible by 53, eligible anchor, released context and archive continuation guard | 618 | 357 | 1 Jan 09:30 to 24 Dec 14:15 |
| Phase 5 archive request set | Phase 4 index stride of 13, plus matched and probe requests, with shared context controls | 3,297 | 357 | 1 Jan 03:45 to 24 Dec 19:00 |
| Phase 5A census | Every eligible delivery whose 60-minute issue falls within the frozen 2026 interval | 32,840 | 357 | 1 Jan 01:00 to 24 Dec 22:45 |

The 221 and 618 samples were systematic grids. They overlap on **four** deliveries.
Neither procedure selected products based on forecast error. The matched grid
was sized when full native-forecast and multi-model inference was expensive. Later
work retained its cross-phase comparability. Phase 4 expanded the sample with a
probe and a thinner memory archive. By Phase 3, the A06, ridge and XGBoost census
and frozen Mini representations were already available. Phase 5A reuses these
artifacts and limits computation to fresh analogue requests and policy evaluation.

## Eligibility ledger

| Step | Products |
|---|---:|
| Berlin delivery-year quarters in the source snapshot | 34,368 |
| Excluded because issuance precedes the 1 January 2026 UTC lock | 8 |
| Excluded because the stored issue-time day-ahead anchor is absent | 1,520 |
| Excluded for insufficient 14-day context among the remaining rows | 0 |
| Excluded for incomplete weather among the remaining rows | 0 |
| Excluded for invalid target release or missing eligible analogue | 0 |
| Successfully evaluated in the core matched census | 32,840 |

Four of the eight boundary products had an issue-visible anchor. The cutoff
keeps the replay consistent with the final Phase 3 and Phase 5 model fit dates.
The early Berlin delivery products with invisible daily auction values remain
outside the matched panel under the conservative day-start availability rule.
The 1,520 anchor exclusions consist of the first four quarters on each of
357 delivery days and a further 92 quarters on 20 November, whose entire
post-midnight eligible-day anchor was absent.

| Berlin month | Genuine | Evaluated |
|---|---:|---:|
| January | 2,976 | 2,848 |
| February | 2,688 | 2,576 |
| March | 2,972 | 2,848 |
| April | 2,880 | 2,760 |
| May | 2,976 | 2,852 |
| June | 2,880 | 2,760 |
| July | 2,976 | 2,852 |
| August | 2,976 | 2,852 |
| September | 2,880 | 2,760 |
| October | 2,980 | 2,856 |
| November | 2,880 | 2,668 |
| December | 2,304 | 2,208 |

March and October include the Berlin daylight-saving transitions. Monthly CPU
checkpoints use UTC delivery dates internally. The ledger reports Berlin delivery
months and can therefore differ by the edge quarters.

## Representativeness

| Sample | Winter / spring / summer / autumn | Median price | Negative | Price ≥200 | Absolute spread ≥100 |
|---|---:|---:|---:|---:|---:|
| Census | 7,632 / 8,460 / 8,464 / 8,284 | 125.83 | 8.05% | 17.53% | 4.59% |
| 221 matched | 50 / 58 / 56 / 57 | 126.82 | 8.14% | 15.84% | 3.17% |
| 618 probe | 144 / 158 / 160 / 156 | 127.36 | 8.90% | 18.28% | 4.69% |
| 3,297 archive | 765 / 848 / 850 / 834 | 127.62 | 8.40% | 17.50% | 4.79% |

All samples cover four seasons and the eligible products have the four audited
weather fields. The 221 sample represents fewer days and underrepresents large
absolute spreads. Both thinner samples miss the largest extremes. The census
minimum and maximum were −4,340.20 and 9,812.33 €/MWh; the 618 probe’s range
was −46.63 to 1,297.65. The eligible 2026 panel covers one settlement-price
series and one forecast lead; these figures do not represent all German
intraday contracts. [Sample and spread-tail plots](figures/phase5a/sample-representativeness.png).

## Exact zero-shot coverage and compute

The exact native Chronos-3 Mini F2 benchmark drew one eligible product uniformly
per Berlin date and six-hour local-time band, using a fixed seed. This produced
**1,428** products. The legacy 221 sample contributed another 213 distinct
products, for exact-F2 coverage of **1,641**. All compared forecasts use common
observations on the F2 panels. The dense panel uses the distinctly labeled cached
univariate Chronos spread path on all 32,840 products.

The 1,420 newly inferred exact-F2 products took **217.8 seconds** of CPU
inference. At that mean throughput an exact-F2 census would take about **84
minutes** on the installed CPU build. CUDA inference was unavailable in the
installed PyTorch build, so this run used float32. The expanded numerical replay
took **127 seconds**, including cached representation loading, exact batched
distance computation, causal feedback state and monthly checkpoint writes.
Neither benchmark required regenerating existing Mini backbone embeddings.
