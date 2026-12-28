# Phase 4 document corpus audit

The admitted German replay corpus has **24 timestamped records**. Six are REMIT outage notices
from Stadtwerke Rostock in 2023 and 18 are Bundesnetzagentur SMARD RSS headlines published in
2023–2026. All have a first-party source link and an explicit UTC or GMT publication clock.

| Source | Acquired | Admitted | Publication evidence |
|---|---:|---:|---|
| Webware electricity IIP | 434 versions, 183 underlying IDs | 6 | Provider UTC publication column and matching version detail |
| SMARD German and English RSS | 23 unique items | 18 | Official per-item `pubDate` |
| EEX historical German UMM widget | 0 | 0 | Public page describes five-year history. Two historical queries to its provider endpoint returned HTTP 403. |
| ENTSO-E File Library | 0 | 0 | Official API requires an authorized token. Historical per-revision exports were unavailable to this replay. |
| DWD weather warnings | 0 | 0 | The official public CAP feed offers the recent warning window. No verified historical archive was acquired. |

The Webware board covered 22 pages. Most rows concerned other markets. Twelve rows identified
Stadtwerke Rostock through the operator name, local asset and EIC, and six fell in the research
window. The 50Hertz-coded Schwerin notice predated 2023. The version-specific detail pages
confirmed the six matching publication clocks and explicitly reported each single-interval
unavailable capacity. Five were 36 MW and one was 108 MW. The replay uses the event interval and
archives the provider’s later inactive lifecycle flag as receipt metadata. Installed MW stays
separate. As these notices concern one site and a narrow 2023 window, they supply no coverage in
the 2024 retrieval-head training sample. [Webware board](https://platform.inside-information.de/de),
[example Rostock notice](https://platform.inside-information.de/electricity/electricity/view?id=146),
[ENTSO-E area codes](https://transparencyplatform.zendesk.com/hc/en-us/articles/15885757676308-Area-List-with-Energy-Identification-Code-EIC).

SMARD’s feed is a rolling capture of editorial items. It supports point-in-time title retrieval
using original feed publication times. The archive has no audited, complete edition history
for article bodies. It stores headlines, source references and locally hashed RSS receipts.
It does not use editorial summaries as operational forecasts or backdate them to the period
they discuss. The source press and TSO archives may add market context, but their public
availability and version histories are not established across all three partitions.
[SMARD official RSS documentation](https://www.smard.de/en/rss-feed),
[EEX German UMMs](https://www.eex-transparency.com/power/de/umms),
[ENTSO-E File Library guide](https://transparencyplatform.zendesk.com/hc/en-us/articles/35960137882129-File-Library-Guide),
[DWD public CAP feed](https://opendata.dwd.de/weather/alerts/cap/).

## Forecast coverage and controls

| Partition | Origins | BM25 relevant | Irrelevant contemporaneous | Time-safe shuffled | Distinct relevant |
|---|---:|---:|---:|---:|---:|
| 2024 training | 345 | 0 | 0 | 0 | 0 |
| 2025 validation | 713 | 0 | 29 | 29 | 0 |
| 2026 matched | 221 | 53 | 51 | 78 | 7 |
| 2026 broader probe | 618 | 149 | 147 | 222 | 7 |

The no-document numerical replay supplies the matched control. The document replay collected
actual evidence for the relevant, irrelevant and shuffled conditions, with 1,020
query/control/document rows across the four partitions. Repeated retrieval of seven distinct
documents explains the 53 covered matched issues. The minimum prespecified forecasting
coverage is 25 origins and five distinct documents in each chronological partition. The
structured features and evidence are exported, and R13 document-only and R14 dual
forecast augmentation remain **data-limited**. Native Chronos-3 text conditioning and learned
text-feature fusion have no forecasting estimates in this phase.

## Document ranking pilot

The lexical baseline, an int8 multilingual E5 encoder and reciprocal-rank fusion were run on
eight bilingual topic queries with explicit, hand-checked relevance judgments. Each query saw
an average of 2.375 contemporaneously eligible documents. This small, curated archive
diagnostic measures retrieval behavior. It has no price outcomes.

| Ranker | Recall@3 | nDCG@5 | MRR@5 |
|---|---:|---:|---:|
| BM25 | 0.45 | 0.50 | 0.50 |
| Multilingual E5 | 0.95 | 1.00 | 1.00 |
| BM25 + E5 | 0.95 | 1.00 | 1.00 |

The E5 benchmark uses CPU inference, a pinned model revision, masked mean pooling and normalized
vectors. The checkpoint is 118.35 MB and the 24-vector index is 36.9 kB. Encoding the
24 headlines took under a quarter second. The audited query encodings averaged 6–9 ms
across two runs, with 5–12 ms for search. The
structured event index separately checks each genuinely published outage against an
issue and delivery pair within its reported interval. Source links and availability
checks are exported in `structured-event-checks.csv`.
The audit cannot exclude overlap between multilingual E5’s pretraining data and older public
headlines. The text study draws only from records already published at the query clock.
[E5 model and quantized export](https://huggingface.co/intfloat/multilingual-e5-small/tree/main/onnx).

Receipts and hashes are in `artifacts/phase4/document-receipts.csv`. Replay evidence is in
`document-evidence.parquet`, structured inputs are in `document-replay.parquet`, and the
ranking judgments and retrieved source links are in `text-benchmark.csv` and
`text-benchmark-evidence.parquet`.
