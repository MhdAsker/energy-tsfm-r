"""Time-filtered lexical, dense and hybrid document ranking on a small audit set."""

from time import perf_counter

import numpy as np
import onnxruntime as ort
import pandas as pd
from huggingface_hub import snapshot_download
from phase4_memory import ROOT
from run_phase2 import json_file, save_frame
from transformers import AutoTokenizer

from energy_tsfm_r.retrieval.documents import DocumentIndex

MODEL = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
WEIGHTS = "model_qint8_avx512_vnni.onnx"
CASES = (
    (
        "2023-06-06T12:00Z",
        "Geplante Nichtverfügbarkeit Gaskraftwerk Rostock Wartung",
        ["webware-power-" + str(i).zfill(25) for i in [141, 142, 144, 145, 146]],
    ),
    (
        "2025-06-14T12:00Z",
        "Haushaltsstrompreise für private Kunden",
        ["smard-217058", "smard-217166"],
    ),
    ("2026-08-06T12:00Z", "Power demand and generation growth in Germany", ["smard-221078"]),
    (
        "2026-08-29T12:00Z",
        "Netzbetreiber und Kosten der Engpassmaßnahmen",
        ["smard-221346", "smard-221272"],
    ),
    (
        "2026-09-08T12:00Z",
        "Missing observations on German electricity data portal",
        ["smard-221446"],
    ),
    ("2026-10-10T12:00Z", "Rekordeinspeisung aus Photovoltaik", ["smard-221584"]),
    ("2026-11-12T12:00Z", "Anstieg der Stromerzeugung und der Ausfuhr", ["smard-222056"]),
    ("2026-11-12T12:00Z", "Prices paid by household customers", ["smard-222058"]),
)


def encoder():
    from pathlib import Path

    snapshot = (
        Path(
            snapshot_download(
                MODEL,
                revision=REVISION,
                allow_patterns=[
                    f"onnx/{WEIGHTS}",
                    "onnx/tokenizer.json",
                    "onnx/tokenizer_config.json",
                    "onnx/special_tokens_map.json",
                    "onnx/config.json",
                ],
            )
        )
        / "onnx"
    )
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(snapshot / WEIGHTS), sess_options=options, providers=["CPUExecutionProvider"]
    )
    names = {node.name for node in session.get_inputs()}

    def encode(texts):
        x = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="np")
        model_inputs = {name: x[name] for name in names & x.keys()}
        if "token_type_ids" in names - model_inputs.keys():
            model_inputs["token_type_ids"] = np.zeros_like(x["input_ids"])
        tokens = session.run(None, model_inputs)[0]
        mask = x["attention_mask"][:, :, None].astype(np.float32)
        pooled = (tokens * mask).sum(axis=1) / mask.sum(axis=1)
        return pooled / np.linalg.norm(pooled, axis=1, keepdims=True)

    return encode, (snapshot / WEIGHTS).stat().st_size


def main():
    docs = pd.read_parquet(ROOT / "documents.parquet")
    started = perf_counter()
    encode, size = encoder()
    setup = perf_counter() - started
    passages = ("passage: " + docs.title + " " + docs.text_or_excerpt).tolist()
    started = perf_counter()
    embeddings = encode(passages)
    encoding_s = perf_counter() - started
    index = DocumentIndex(docs, embeddings=embeddings)
    measures, hits = [], []
    for issue, query, judgments in CASES:
        started = perf_counter()
        embedding = encode(["query: " + query])[0]
        encoding_ms = (perf_counter() - started) * 1000
        eligible = index.eligible(issue, "DE-LU")
        gold = set(judgments)
        if not gold.issubset(eligible.document_id):
            raise ValueError(f"unavailable relevance judgment for {query}")
        for mode in ("lexical", "dense", "hybrid"):
            started = perf_counter()
            result = index.search(issue, "DE-LU", query, mode=mode, query_embedding=embedding)
            search_ms = (perf_counter() - started) * 1000
            found = result.document_id.isin(gold).to_numpy()
            hits.append(
                result.assign(
                    issue=issue,
                    query=query,
                    model=mode,
                    judged_relevant=found,
                    rank=np.arange(len(result)) + 1,
                )
            )
            gains = found / np.log2(np.arange(len(found)) + 2)
            ideal = (1 / np.log2(np.arange(min(len(gold), 5)) + 2)).sum()
            measures.append(
                {
                    "issue": issue,
                    "query": query,
                    "ranking": mode,
                    "eligible": len(eligible),
                    "recall_3": found[:3].sum() / len(gold),
                    "ndcg_5": gains.sum() / ideal,
                    "mrr_5": 1 / (np.flatnonzero(found)[0] + 1) if found.any() else 0,
                    "query_encoding_ms": encoding_ms if mode != "lexical" else 0,
                    "search_ms": search_ms,
                }
            )
    detail = pd.DataFrame(measures)
    performance = detail.groupby("ranking").mean(numeric_only=True)
    detail.to_csv(ROOT / "text-benchmark.csv", index=False)
    save_frame(ROOT / "text-benchmark-evidence.parquet", pd.concat(hits, ignore_index=True))
    np.save(ROOT / "document-embeddings.npy", embeddings)
    json_file(
        ROOT / "text-compute.json",
        {
            "repo": MODEL,
            "revision": REVISION,
            "checkpoint_bytes": size,
            "passages": len(embeddings),
            "setup_seconds": setup,
            "document_encoding_seconds": encoding_s,
            "matrix_bytes": embeddings.nbytes,
            "judged_queries": len(CASES),
            "ranker_mean": performance.to_dict("index"),
        },
    )
    print(performance.to_string(), flush=True)


if __name__ == "__main__":
    main()
