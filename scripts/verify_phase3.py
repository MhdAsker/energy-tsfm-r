"""Reproduce the selected forecasts from pinned weights and build the artifact manifest."""

import hashlib
import json
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from phase3_data import ROOT, Corpus, module_digest, pool
from run_phase2 import json_file
from run_phase3 import frozen_config, paired_rows, save_retrieval

from energy_tsfm_r.data.features.adaptation import training_mask
from energy_tsfm_r.evaluation.phase2 import QCOLS
from energy_tsfm_r.models.adaptation import load_head
from energy_tsfm_r.models.chronos import Chronos
from energy_tsfm_r.training.adaptation import predict


def main():
    corpus = Corpus()
    frozen = frozen_config(corpus)
    rows, arrays = corpus.load("evaluation")
    reference = pd.read_parquet("artifacts/phase2/all-forecasts.parquet")
    matched, raw = paired_rows(rows, arrays, reference)
    val, _ = corpus.load("development")
    train_mask = training_mask(val, corpus.test_cutoff, corpus.embargo)
    assert (val.loc[train_mask, "target_release"] < corpus.test_cutoff).all()
    assert (matched.issue >= corpus.test_cutoff).all()
    assert (matched.auction_release <= matched.issue).all()
    for field in [c for c in matched if c.endswith("_available_at")]:
        values = matched[field].notna()
        assert (matched.loc[values, field] <= matched.loc[values, "issue"]).all()
    save_retrieval(corpus, "A06", matched, raw, "retrieval-interface-A06.parquet")

    model = Chronos(corpus.spec, corpus.device)
    cache_status = json.loads((corpus.folder / "evaluation.json").read_text())
    assert cache_status["backbone_state_sha256"] == module_digest(model.pipeline.model)
    assert all(not p.requires_grad for p in model.pipeline.model.parameters())
    indices = np.linspace(0, len(matched) - 1, 16, dtype=int)
    probe = matched.iloc[indices].reset_index(drop=True)
    cache = {k: v[indices] for k, v in raw.items()}
    start = perf_counter()
    with torch.inference_mode():
        fresh = pool(
            model.pipeline, corpus.market.history(probe.end_index.to_numpy(), spread=False)
        )
    fresh_seconds = perf_counter() - start
    np.testing.assert_allclose(fresh, cache["latent"], atol=8e-5, rtol=2e-4)
    forecasts = pd.read_parquet(ROOT / "forecasts.parquet")
    replay_max = {}
    for name in dict.fromkeys((frozen["selected"], "A06")):
        package = ROOT / "models" / name / "head.pt"
        restored, bundle = load_head(package, corpus.device)
        assert bundle["identity"]["n"] == train_mask.sum()
        assert sum(p.numel() for p in restored.parameters()) == bundle["trainable"]
        assert bundle["max_grad_norm"] > 0
        result, _ = predict(package, probe, {**cache, "latent": fresh}, corpus.device)
        original, _ = predict(package, probe, cache, corpus.device)
        tampered, _ = predict(package, probe.assign(actual=1e6), cache, corpus.device)
        np.testing.assert_array_equal(original, tampered)
        saved = (
            probe[["issue", "delivery"]]
            .merge(
                forecasts.loc[forecasts.experiment == name, ["issue", "delivery", *QCOLS]],
                on=["issue", "delivery"],
                validate="one_to_one",
            )[QCOLS]
            .to_numpy()
        )
        np.testing.assert_allclose(result, saved, atol=4e-4, rtol=1e-5)
        replay_max[name] = float(np.max(np.abs(result - saved)))
    assert cache_status["backbone_state_sha256"] == module_digest(model.pipeline.model)
    q = forecasts.dropna(subset=QCOLS)[QCOLS].to_numpy()
    assert (np.diff(q, axis=1) >= -1e-5).all()
    verified = {
        "device": corpus.device,
        "fresh_rows": len(probe),
        "frozen_backbone_verified": True,
        "fresh_encoder_ms_per_row": fresh_seconds * 1000 / len(probe),
        "latent_max_absolute_difference": float(abs(fresh - cache["latent"]).max()),
        "forecast_max_absolute_difference": replay_max,
        "matched_origins": len(matched),
        "census_eligible_origins": len(rows),
        "mature_refit_examples": int(train_mask.sum()),
        "model_rows": forecasts.experiment.nunique(),
    }
    json_file(ROOT / "verification.json", verified)
    paths = [
        *ROOT.glob("*.json"),
        *ROOT.glob("*.parquet"),
        *ROOT.glob("*.csv"),
        *(ROOT / "figures").glob("*.svg"),
        *(ROOT / "models").rglob("head.pt"),
        *(ROOT / "lora/final/adapter").glob("*"),
    ]
    json_file(
        ROOT / "manifest.json",
        {
            **verified,
            "cache_identity": corpus.identity,
            "files": [
                {
                    "path": p.relative_to(ROOT).as_posix(),
                    "bytes": p.stat().st_size,
                    "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                }
                for p in sorted(paths)
                if p.is_file() and p.name != "manifest.json"
            ],
        },
    )
    print(verified)


if __name__ == "__main__":
    main()
