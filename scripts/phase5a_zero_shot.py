"""Reproduce the exact F2 Chronos comparator on a predeclared stratified sample."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import yaml
from phase3_data import Corpus
from run_phase2 import json_file, save_frame

from energy_tsfm_r.evaluation.phase2 import QCOLS, Q
from energy_tsfm_r.models.chronos import Chronos

ROOT = Path("artifacts/phase5a")
CONFIG = Path("configs/experiments/phase_5a/backtest.yaml")
PHASE3 = Path("artifacts/phase3")


def stratified(rows, bands, seed):
    """One deterministic uniform draw per eligible Berlin date and local-hour band."""
    local = rows.delivery.dt.tz_convert("Europe/Berlin")
    keys = [local.dt.strftime("%Y-%m-%d"), (local.dt.hour * bands // 24)]
    rng = np.random.default_rng(seed)
    sample = []
    for _, group in rows.groupby(keys, sort=True):
        sample.append(int(group.delivery_index.iloc[rng.integers(len(group))]))
    return np.asarray(sample, dtype=np.int64)


def main():
    cfg = yaml.safe_load(CONFIG.read_text())
    corp = Corpus()
    torch.set_num_threads(cfg["zero_shot_threads"])
    m = corp.market.market
    phase2_lock = json.loads(Path("artifacts/phase2/frozen.json").read_text())
    anchors = corp.rows("evaluation").sort_values("delivery")
    old = pd.read_parquet(PHASE3 / "forecasts.parquet").query("experiment == 'A03'")
    chosen = stratified(anchors, cfg["zero_shot_delivery_bands"], cfg["seed"])
    sample = anchors[
        anchors.delivery_index.isin(chosen) | anchors.delivery.isin(old.delivery)
    ].copy()
    sample["stratified"] = sample.delivery_index.isin(chosen)
    sample["legacy"] = sample.delivery.isin(old.delivery)
    part = ROOT / "zero-shot-months"
    part.mkdir(parents=True, exist_ok=True)
    context = phase2_lock["contexts"]["chronos3"]
    feature = phase2_lock["features"]["chronos3"]
    if feature != "F2":
        raise ValueError("the archived Mini benchmark recipe is F2")
    signature = hashlib.sha256(
        CONFIG.read_bytes()
        + corp.data_hash.encode()
        + json.dumps(phase2_lock, sort_keys=True).encode()
        + sample.delivery_index.to_numpy().tobytes()
    ).hexdigest()
    manifest_path = part / "run.json"
    manifest = {
        "signature": signature,
        "sample_n": len(sample),
        "new_inference_n": int((~sample.legacy).sum()),
        "legacy_n": int(sample.legacy.sum()),
        "stratum_n": int(sample.stratified.sum()),
        "context": context,
        "features": feature,
        "device": corp.device,
        "dtype": "float16" if corp.device == "cuda" else "float32",
        "sample_definition": (
            "Berlin dates x six-hour local-time bands, uniform within each stratum"
        ),
    }
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("zero-shot cache identity changed")
    json_file(manifest_path, manifest)
    model = None
    started = perf_counter()
    columns = ["issue", "delivery", "delivery_index", "stratified", "legacy", "actual", "auction"]
    for month, rows in sample.groupby(sample.delivery.dt.strftime("%Y-%m"), sort=True):
        folder = part / month
        folder.mkdir(exist_ok=True)
        path = folder / "forecasts.parquet"
        if path.exists():
            saved = pd.read_parquet(path, columns=["delivery_index"])
            np.testing.assert_array_equal(saved.delivery_index, rows.delivery_index)
            continue
        frames = []
        from_old = rows[rows.legacy][columns].merge(
            old[["delivery", *QCOLS]], on="delivery", validate="one_to_one"
        )
        frames.append(from_old.assign(inference_seconds=0.0))
        missing = rows[~rows.legacy]
        for start in range(0, len(missing), cfg["zero_shot_batch"]):
            batch = missing.iloc[start : start + cfg["zero_shot_batch"]]
            checkpoint = folder / f"part-{start:04}.parquet"
            if checkpoint.exists():
                cached = pd.read_parquet(checkpoint)
                np.testing.assert_array_equal(cached.delivery_index, batch.delivery_index)
                frames.append(cached)
                continue
            if model is None:
                model = Chronos(corp.spec, corp.device)
            request = m.request(
                batch.delivery_index.to_numpy(),
                cfg["lead_minutes"],
                context,
                "spread",
                feature,
                Q,
                "phase5a-exact-F2",
            )
            t = perf_counter()
            prediction = model.predict(request).quantiles + batch.auction.to_numpy()[:, None]
            if corp.device == "cuda":
                torch.cuda.synchronize()
            frames.append(
                batch[columns].assign(
                    inference_seconds=(perf_counter() - t) / len(batch),
                    **dict(zip(QCOLS, prediction.T, strict=True)),
                )
            )
            save_frame(checkpoint, frames[-1])
        save_frame(path, pd.concat(frames, ignore_index=True).sort_values("delivery"))
        print(
            f"F2 {month}, {len(rows)} observations, elapsed {perf_counter() - started:.1f} s",
            flush=True,
        )
    results = pd.concat(
        [pd.read_parquet(path) for path in sorted(part.glob("*/forecasts.parquet"))],
        ignore_index=True,
    )
    np.testing.assert_array_equal(results.delivery_index, sample.delivery_index)
    save_frame(ROOT / "zero-shot-f2.parquet", results)
    json_file(
        ROOT / "zero-shot-compute.json",
        {
            **manifest,
            "compute_seconds": float(results.inference_seconds.sum()),
            "p95_seconds_per_new_origin": float(
                results.loc[~results.legacy, "inference_seconds"].quantile(0.95)
            ),
            "pass_wall_seconds": perf_counter() - started,
        },
    )


if __name__ == "__main__":
    main()
