# Retrieval data design

## Numerical memory

Each episode stores identifiers and boundaries, not only a vector:

| Group | Contents |
|---|---|
| Context | 6 h, 24 h, 72 h, 7 d or 14 d price history; day-ahead trajectory; eligible fundamentals/weather; calendar |
| Query state | forecast issuance, horizon, regime descriptors, data-quality mask |
| Continuation | realized target path and its maximum availability time |
| Provenance | source manifests, feature vintages, transform version, training cutoff |
| Retrieval fields | embedding version, normalization fit cutoff, candidate partition, distance |

Phase 1 implements schema generation and eligibility only. It does not choose FAISS, optimize
embeddings or train fusion. A future backend receives an eligible candidate table and returns
IDs; FAISS can be replaced without changing the boundary contract.

## Index protocol

For every chronological evaluation origin:

1. freeze the training cutoff and require matured labels;
2. fit normalization on that prefix only;
3. build episodes wholly from the eligible prefix;
4. store continuation availability and reject future/overlapping candidates at query time;
5. retrieve within optional calendar/regime filters, but compute regime features only from
   issuance-available data;
6. log IDs, distances and evidence for audit.

Ablations compare no retrieval, raw/normalized Euclidean analogues, learned representation
retrieval, regime-conditioned retrieval and diversity constraints. Neighbor count and metric
are selected in 2025 only.

## Textual memory

The same temporal contract applies to documents. Search indices must version every document
revision; a corrected outage message becomes searchable only after its own release. Source
terms decide whether the store holds full text, an excerpt, metadata, or only a link. Retrieval
must log the exact historical revision and translator version.

The Phase 1 empirical document store is empty. Text features and Chronos-3 steering remain off
until a genuine historical or prospective corpus exists. LLM-generated narratives are not
market evidence and cannot be labeled as real documents.

