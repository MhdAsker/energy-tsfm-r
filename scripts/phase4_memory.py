"""Build a deduplicated historical memory from the verified Phase 3 feature cache."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import yaml
from phase3_data import ROOT as PHASE3
from phase3_data import Corpus
from run_phase2 import json_file, save_frame

from energy_tsfm_r.data.features.adaptation import regime_values, training_mask
from energy_tsfm_r.data.features.forecasting import DA, WEATHER
from energy_tsfm_r.evaluation.phase2 import QCOLS
from energy_tsfm_r.models.adaptation import load_head
from energy_tsfm_r.training.adaptation import fit, predict, selected_arrays

ROOT = Path("artifacts/phase4")
CONFIG = Path("configs/experiments/phase_4/retrieval.yaml")
CAL = ("hour_sin", "hour_cos", "weekday_sin", "weekday_cos", "holiday")
FUND = (
    "auction",
    "delayed",
    "effective_steps",
    "spread_volatility",
    "auction_delta_-4",
    "auction_delta_4",
    "auction_path_-8",
    "auction_path_8",
    "auction_path_16",
    *WEATHER,
    "wind_speed_ms_ramp",
    "shortwave_radiation_wm2_ramp",
)


def build():
    c = Corpus()
    cfg = yaml.safe_load(CONFIG.read_text())
    ROOT.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    pre, x_pre = c.load("development")
    post, x_post = c.load("evaluation")
    data = pd.concat([pre, post], ignore_index=True)
    arrays = {k: np.concatenate([x_pre[k], x_post[k]]) for k in x_pre}
    del x_pre, x_post
    phase2 = pd.read_parquet("artifacts/phase2/all-forecasts.parquet")
    reference = phase2.query("experiment == 'E02' and lead_minutes == 60")
    matched = set(reference.delivery)
    dates = data.delivery_index.to_numpy()
    cutoff = c.test_cutoff
    maturity = data.target_release < cutoff
    validation = (data.issue >= c.fit_cutoff) & (data.issue < cutoff) & maturity
    counts = {
        "index_candidate": dates % cfg["stride"] == 0,
        "train_query": (dates % cfg["training_stride"] == 0)
        & (data.issue >= "2024-01-01")
        & (data.issue < c.fit_cutoff)
        & (data.target_release < c.fit_cutoff),
        "validation_query": (dates % cfg["validation_stride"] == 0) & validation,
        "evaluation_query": data.delivery.isin(matched),
        "census_probe": (dates % 53 == 0) & (data.issue >= cutoff),
    }
    data = data.assign(**counts)
    market = c.market.market
    allowed = data[list(counts)].any(axis=1).to_numpy()
    allowed &= data.end_index.to_numpy() >= max(cfg["contexts"]) - 1
    allowed &= dates + cfg["continuation"] <= len(market.y)
    rows = data.loc[allowed].reset_index(drop=True)
    values = selected_arrays(arrays, allowed)
    del data, arrays
    size = 0
    for field in FUND:
        size += rows[field].notna().astype(int)
    rows["completeness"] = size / len(FUND)
    rows["episode_id"] = "de-idaep-" + rows.delivery.dt.strftime("%Y%m%dT%H%MZ")
    origin = rows.delivery_index.to_numpy()
    row_history = rows.end_index.to_numpy()
    rows["context_start"] = market.time[row_history - max(cfg["contexts"]) + 1]
    continuation_ix = origin[:, None] + np.arange(cfg["continuation"])
    rows["continuation_end"] = market.time[continuation_ix[:, -1]]
    rows["memory_release"] = market.release[continuation_ix[:, -1]]
    rows["continuation_price"] = market.y[continuation_ix].tolist()
    day_ahead = market.visible(DA, continuation_ix, pd.DatetimeIndex(rows.issue))
    rows["known_auction_path"] = day_ahead.tolist()
    rows["continuation_spread"] = (market.y[continuation_ix] - day_ahead).tolist()
    rows["spread"] = rows.actual - rows.auction
    rows["forecast_fit_cutoff"] = pd.Series(pd.NaT, index=rows.index, dtype="datetime64[ns, UTC]")
    rows["chronological_residual"] = np.nan

    phase3_choice = json.loads((PHASE3 / "frozen.json").read_text())["runs"]["A06"]
    first = pd.Timestamp(cfg["residual_first_fold"])
    first_path = None
    for start, end in zip(
        [
            first,
            pd.Timestamp("2024-01-01", tz="UTC"),
            pd.Timestamp("2024-07-01", tz="UTC"),
            c.fit_cutoff,
            cutoff,
        ],
        [
            pd.Timestamp("2024-01-01", tz="UTC"),
            pd.Timestamp("2024-07-01", tz="UTC"),
            c.fit_cutoff,
            cutoff,
            pd.Timestamp("2027-01-01", tz="UTC"),
        ],
        strict=True,
    ):
        targets = ((rows.issue >= start) & (rows.issue < end)).to_numpy()
        if start < c.fit_cutoff:
            mask = training_mask(pre, start, c.embargo)
            # Reload the compact source only for the historical fits.
            _, train_vectors = c.load("development")
            model_path = ROOT / "historical-models" / start.strftime("%Y%m%d")
            fit(
                model_path,
                pre.loc[mask],
                selected_arrays(train_vectors, mask),
                phase3_choice["recipe"],
                c.cfg,
                {"cache": c.identity, "cutoff": start.isoformat(), "method": "rolling A06"},
                device=c.device,
                lr=phase3_choice["lr"],
                epochs=phase3_choice["epoch"],
            )
            package = model_path / "head.pt"
            del train_vectors
            if first_path is None:
                first_path = package
        elif start == c.fit_cutoff:
            package = PHASE3 / "selection/A06/head.pt"
        else:
            package = PHASE3 / "models/A06/head.pt"
        _, bundle = load_head(package, c.device)
        if pd.Timestamp(bundle["identity"]["cutoff"]) != start:
            raise ValueError("historical replay cutoff differs from fitted artifact")
        forecasts, _ = predict(
            package, rows.loc[targets], selected_arrays(values, targets), c.device
        )
        rows.loc[targets, QCOLS] = forecasts
        rows.loc[targets, "forecast_fit_cutoff"] = start
        rows.loc[targets, "chronological_residual"] = rows.actual[targets] - forecasts[:, 3]
    valid = rows.chronological_residual.notna()
    if not (
        (rows.forecast_fit_cutoff[valid] <= rows.issue[valid]).all()
        and (rows.memory_release >= rows.target_release).all()
        and (rows.last_release <= rows.issue).all()
    ):
        raise ValueError("historical memory timing breach")
    if first_path is None:
        raise ValueError("no prior fit for a common adapted representation")
    _, encoding = predict(first_path, rows, values, c.device, return_encoding=True)
    _, transform = load_head(first_path, c.device)
    rows = rows.join(regime_values(rows, transform["regime_parameters"]))
    distinct, inverse = np.unique(row_history, return_inverse=True)
    raw_ix = distinct[:, None] + np.arange(1 - max(cfg["contexts"]), 1)
    price = market.y[raw_ix].astype(np.float32)
    spread = price - market.visible(DA, raw_ix, market.release[distinct]).astype(np.float32)
    rows["history_key"] = inverse
    significant = rows.evaluation_query
    required = rows.loc[significant, ["delivery", "issue", "actual", "auction"]].reset_index(
        drop=True
    )
    pd.testing.assert_frame_equal(
        required,
        reference[required.columns].sort_values("issue").reset_index(drop=True),
        check_dtype=False,
    )
    phase3_a06 = pd.read_parquet(PHASE3 / "forecasts.parquet").query("experiment == 'A06'")
    np.testing.assert_allclose(
        rows.loc[significant, QCOLS], phase3_a06.sort_values("issue")[QCOLS], atol=4e-4, rtol=1e-5
    )
    pre_value = rows.loc[(rows.memory_release < cutoff) & rows.index_candidate]
    save_frame(ROOT / "episodes.parquet", rows)
    np.savez(
        ROOT / "features.npz", price=price, spread=spread, latent=values["latent"], adapted=encoding
    )
    json_file(
        ROOT / "memory.json",
        {
            "source_cache": c.identity,
            "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
            "total_rows": len(rows),
            "release_windows": len(distinct),
            "indexed_candidates": int(rows.index_candidate.sum()),
            "frozen_eligible_pre2026": len(pre_value),
            "chronological_residuals_in_index": int((valid & rows.index_candidate).sum()),
            "query_counts": {k: int(rows[k].sum()) for k in counts if k != "index_candidate"},
            "build_seconds": perf_counter() - started,
            "context_periods": cfg["contexts"],
            "adapted_coordinates_fit": first.isoformat(),
            "array_bytes": (ROOT / "features.npz").stat().st_size,
            "episode_bytes": (ROOT / "episodes.parquet").stat().st_size,
        },
    )
    print(
        f"Memory built with {len(rows):,} records, {int(rows.index_candidate.sum()):,} candidates",
        flush=True,
    )


if __name__ == "__main__":
    build()
