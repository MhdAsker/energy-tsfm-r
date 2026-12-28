"""Numerical references and leakage-safe pre-2026 adaptation/retrieval."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from phase3_data import pool
from phase5b_prepare import verify_baseline
from phase6_native import settings
from phase7_forecast import KEY
from phase7_inputs import MODES, ROOT, WEATHER, StudyInputs, digest, save
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from energy_tsfm_r.evaluation.phase2 import QCOLS, Q
from energy_tsfm_r.models.chronos import Chronos
from energy_tsfm_r.retrieval.numerical import weighted_quantiles, weights

BERLIN = "Europe/Berlin"
MARKET = Path("data/processed/market_panel.parquet")
RUNS = Path("data/processed/weather_runs.parquet")
W_NAMES = dict(
    zip(
        WEATHER,
        ("wind_speed_100m", "temperature_2m", "shortwave_radiation", "cloud_cover"),
        strict=True,
    )
)


def historical_market(inputs):
    stop = pd.Timestamp(inputs.cfg["training_end_utc"])
    release = "target_observed_at"
    cols = [
        "delivery_start",
        release,
        "actual_price",
        "day_ahead_price_eur_mwh",
        "day_ahead_price_eur_mwh_available_at",
    ]
    m = pd.read_parquet(MARKET, columns=cols, filters=[(release, "<", stop)])
    m.columns = ["delivery", "release", "price", "auction", "auction_release"]
    m = m.sort_values("delivery").reset_index(drop=True)
    if not m.release.lt(stop).all() or not m.release.is_monotonic_increasing:
        raise ValueError("Invalid training history release order")
    if not m.delivery.diff().dropna().eq(pd.Timedelta(minutes=15)).all():
        raise ValueError("Historical prices require a contiguous quarter-hour grid")
    m["day"] = m.delivery.dt.tz_convert(BERLIN).dt.tz_localize(None).dt.normalize()
    return m


def day_clock(days, hours):
    return (
        (days + pd.Timedelta(hours=hours))
        .dt.tz_localize(BERLIN, ambiguous="raise", nonexistent="raise")
        .dt.tz_convert("UTC")
    )


def archive_days(m):
    days = (
        m.groupby("day")
        .agg(
            delivery=("delivery", "min"),
            last=("delivery", "max"),
            release=("release", "max"),
            count=("delivery", "size"),
        )
        .reset_index()
    )
    return days[days["count"].eq(96)].reset_index(drop=True)


def context_indices(m, issues, length):
    end = np.searchsorted(m.release.array.asi8, pd.DatetimeIndex(issues).asi8, side="right") - 1
    return end[:, None] + np.arange(1 - length, 1)


def as_reference(ids, q, label, points=None):
    frame = pd.DataFrame(q, columns=QCOLS)
    frame["forecast_id"] = np.asarray(ids)
    frame["point"] = q[:, 3] if points is None else np.asarray(points)
    frame["strategy"] = label
    return frame


def same_neighbor(inputs, m, days):
    length = inputs.cfg["context_quarters"]
    starts = m.delivery.searchsorted(days.delivery)
    idx = np.asarray(starts)[:, None] + np.arange(96)
    enough = days.day.ge(pd.Timestamp("2023-02-01"))
    days, idx = days.loc[enough].reset_index(drop=True), idx[enough]
    price = m.price.to_numpy()
    auction = m.auction.to_numpy()
    q_rows, ledger = [], []
    for (mode, spread), selected in inputs.features.groupby(
        ["mode", "spread_forecast_eligible"], sort=False
    ):
        hours_back = 6 if mode == MODES[0] else (0 if spread else 1)
        candidate_issues = day_clock(days.day, -hours_back)
        hx = context_indices(m, candidate_issues, length)
        historical = price[hx]
        future = price[idx]
        eligible = np.ones(len(days), dtype=bool)
        if spread:
            eligible = (
                m.auction_release.array.asi8[idx]
                <= (m.delivery.array.asi8[idx] - pd.Timedelta(hours=1).value)
            )[:, 4:].all(axis=1)
            future = future - auction[idx]
            historical = np.where(
                m.auction_release.array.asi8[hx] <= candidate_issues.array.asi8[:, None],
                historical - auction[hx],
                np.nan,
            )
        # A compact eight-by-six-hour context shape, with levels retained.
        historical_vec = np.nanmean(historical.reshape(-1, 8, 36), axis=2)
        scale = np.maximum(
            np.nanpercentile(historical_vec, 75, axis=0)
            - np.nanpercentile(historical_vec, 25, axis=0),
            1,
        )
        eligible &= np.isfinite(historical_vec).all(axis=1)
        future_hourly = future.reshape(-1, 24, 4).mean(axis=-1)
        for case, group in selected.groupby("case_id", sort=False):
            first = group.sort_values("forecast_issue_time_utc").iloc[0]
            issue = first.forecast_issue_time_utc
            start = inputs.contexts[first.context_id].delivery_start.min()
            hours = sorted(group.local_hour.unique())
            complete = np.isfinite(future_hourly[:, hours]).all(axis=1)
            candidates = np.flatnonzero(
                eligible & complete & days.release.le(issue) & days["last"].lt(start)
            )
            vec = np.nanmean(inputs.historical_values(first).reshape(8, 36), axis=1)
            distance = np.sqrt(np.square((historical_vec[candidates] - vec) / scale).mean(axis=1))
            k = inputs.cfg["retrieval_neighbors"]
            if len(candidates) < k:
                raise ValueError(f"{case} {mode} only has {len(candidates)} causal analogues")
            order = np.argsort(distance, kind="stable")[:k]
            picked, ranked_distance = candidates[order], distance[order]
            mass = weights(ranked_distance, inputs.cfg["retrieval_temperature"])
            quant = {
                hour: np.round(weighted_quantiles(future_hourly[picked, hour], mass), 2)
                for hour in hours
            }
            target_q = np.vstack(group.local_hour.map(quant))
            block = f"{case}:{mode}:{'spread' if spread else 'price'}"
            frame = pd.DataFrame(target_q, columns=QCOLS)
            frame["forecast_id"], frame["analogue_block"] = group.forecast_id.to_numpy(), block
            q_rows.append(frame)
            neighbors = days.iloc[picked].copy()
            neighbors["analogue_block"], neighbors["case_id"], neighbors["mode"] = block, case, mode
            neighbors["selection_issue"], neighbors["query_context_start"] = issue, start
            neighbors["neighbor_history_issue"] = candidate_issues.iloc[picked].to_numpy()
            neighbors["rank"], neighbors["weight"], neighbors["distance"] = (
                np.arange(1, k + 1),
                mass,
                ranked_distance,
            )
            ledger.append(neighbors)
    folder = inputs.root / "retrieval"
    information = pd.concat(q_rows, ignore_index=True)
    save(information, folder / "analogue-information.parquet")
    save(pd.concat(ledger, ignore_index=True), folder / "neighbor-ledger.parquet")
    mixed = inputs.features.merge(information, on="forecast_id", validate="one_to_one")
    return as_reference(
        mixed.forecast_id,
        mixed[QCOLS].to_numpy() + mixed.day_ahead_price_eur_mwh.fillna(0).to_numpy()[:, None],
        "analogue_numeric",
    )


def weather_history(rows, stop):
    cols = ["location", "valid_hour", "initialization_time", "available_at", *W_NAMES.values()]
    runs = pd.read_parquet(RUNS, columns=cols, filters=[("available_at", "<", stop)])
    runs["available"] = pd.concat(
        [
            runs.available_at,
            runs.initialization_time + pd.Timedelta(hours=8),
        ],
        axis=1,
    ).max(axis=1)
    valid = rows[["hour", "issue"]].drop_duplicates()
    joined = valid.merge(runs, left_on="hour", right_on="valid_hour", validate="one_to_many")
    joined = joined[joined.available.le(joined.issue)].sort_values("initialization_time")
    current = joined.drop_duplicates(["hour", "issue", "location"], keep="last")
    averages = current.groupby(["hour", "issue"])[list(W_NAMES.values())].mean()
    counts = current.groupby(["hour", "issue"]).location.nunique()
    averages.loc[counts.ne(4), :] = np.nan
    return rows.join(
        averages.rename(columns={source: f"{v}_4site_mean" for v, source in W_NAMES.items()}),
        on=["hour", "issue"],
    )


def embeddings(inputs, m, days, dq):
    cfg = inputs.cfg
    length = cfg["context_quarters"]
    old_ix = context_indices(m, days.issue, length)
    old_data = m.price.to_numpy()[old_ix].astype(np.float32)
    query = dq.drop_duplicates("case_id")
    new_data = np.vstack([inputs.historical_values(r) for r in query.itertuples()])
    if not np.isfinite(old_data).all() or not np.isfinite(new_data).all():
        raise ValueError("D1 embedding requires complete released price context")
    cache = inputs.root / "d1-embeddings.npz"
    config = json.loads(Path("artifacts/phase5b/native-interface.json").read_text())["model"]
    marker = json.dumps(
        {
            "market": digest(MARKET),
            "config": config,
            "length": length,
            "source": digest(Path(__file__)),
            "days": [str(t) for t in days.issue],
            "query": [str(t) for t in query.latest_observable_target_utc],
        },
        sort_keys=True,
    )
    if cache.exists():
        with np.load(cache) as data:
            if data["marker"].item() == marker:
                return data["old"], data["new"]
    torch.set_num_threads(settings()["torch_threads"])
    model = Chronos(config, "cpu")
    with torch.inference_mode():
        latent = np.concatenate(
            [
                pool(model.pipeline, block)
                for block in np.array_split(np.vstack([old_data, new_data]), 32)
            ]
        )
    original, event = latent[: len(days)], latent[len(days) :]
    np.savez_compressed(cache, marker=marker, old=original, new=event)
    return original, event


def regressors(clock, weather, last, latent):
    second = (clock.dt.hour * 60 + clock.dt.minute).to_numpy() / 1440
    yearly = clock.dt.dayofyear.to_numpy() / 365.25
    daily = np.stack(
        [
            np.sin(2 * np.pi * second),
            np.cos(2 * np.pi * second),
            np.sin(4 * np.pi * second),
            np.cos(4 * np.pi * second),
        ],
        axis=1,
    )
    annual = np.stack(
        [
            np.sin(2 * np.pi * yearly),
            np.cos(2 * np.pi * yearly),
            clock.dt.weekday.ge(5),
            clock.dt.month.eq(5) & clock.dt.day.eq(1),
        ],
        axis=1,
    )
    return np.column_stack(
        (daily, annual, weather, last, latent, daily * np.asarray(last)[:, None])
    )


def d1_adapter(inputs, m, archive):
    stop = pd.Timestamp(inputs.cfg["training_end_utc"])
    validation = pd.Timestamp(inputs.cfg["validation_start_utc"])
    days = archive[archive.day.ge(pd.Timestamp("2024-01-01"))].copy()
    days["issue"] = day_clock(days.day, -6)
    d1 = inputs.features[inputs.features["mode"].eq(MODES[0])].copy()
    old, new = embeddings(inputs, m, days, d1)
    train_days = days.release.lt(validation)
    pca = PCA(n_components=16, random_state=inputs.cfg["seed"]).fit(old[train_days])
    index = {day: i for i, day in enumerate(days.day)}
    events = {day: i for i, day in enumerate(d1.case_id.drop_duplicates())}
    old_ends = context_indices(m, days.issue, inputs.cfg["context_quarters"])[:, -1]
    rows = m.merge(days[["day", "issue"]], on="day", validate="many_to_one")
    rows["hour"] = rows.delivery.dt.floor("h")
    rows = weather_history(rows, stop)
    pos = rows.day.map(index).to_numpy()
    cols = [f"{v}_4site_mean" for v in WEATHER]
    x = regressors(
        rows.delivery.dt.tz_convert(BERLIN),
        rows[cols],
        m.price.to_numpy()[old_ends[pos]],
        pca.transform(old)[pos],
    )
    xx = regressors(
        d1.delivery_start_utc.dt.tz_convert(BERLIN),
        d1[cols],
        d1.last_observable_idaep_eur_mwh,
        pca.transform(new)[d1.case_id.map(events).to_numpy()],
    )
    train = rows.release.lt(validation) & rows.price.notna()
    valid = rows.issue.ge(validation) & rows.release.lt(stop) & rows.price.notna()
    if (train & valid).any() or not valid.any():
        raise ValueError("Invalid adaptation split")
    model = make_pipeline(SimpleImputer(add_indicator=True), StandardScaler(), Ridge(alpha=256))
    model.fit(x[train], rows.price[train])
    residual = rows.price[valid].to_numpy() - model.predict(x[valid])
    calibration = np.quantile(residual, Q)
    model.fit(x[train | valid], rows.price[train | valid])
    estimate = model.predict(xx)
    joblib.dump(
        {"model": model, "pca": pca, "calibration": calibration}, inputs.root / "d1-adapter.joblib"
    )
    meta = {
        "training_products": int(train.sum()),
        "validation_products": int(valid.sum()),
        "validation_mae": float(abs(residual).mean()),
        "training_cutoff": stop.isoformat(),
        "latent_components": 16,
        "ridge_alpha": 256,
        "validation_weather_complete": int(rows.loc[valid, cols].notna().all(axis=1).sum()),
    }
    (inputs.root / "d1-adapter.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return as_reference(d1.forecast_id, estimate[:, None] + calibration, "D1_adapted", estimate)


def frozen_h60(inputs):
    path = Path("artifacts/phase5a/dense-forecasts.parquet")
    mapping = {
        "B2": "XGBoost",
        "B4": "A06",
        "B5": "B5",
        "B8": "B8",
        "analogue_fixed": "R_frozen",
    }
    cols = ["issue", "delivery"] + [f"{arm}_{c}" for arm in mapping for c in ["point", *QCOLS]]
    f = inputs.features[inputs.features.spread_forecast_eligible]
    # Read only frozen prediction columns. The archive also contains quarantined targets.
    frozen = pd.read_parquet(path, columns=cols).rename(
        columns={
            "issue": "forecast_issue_time_utc",
            "delivery": "delivery_start_utc",
        }
    )
    f = f.merge(frozen, on=["forecast_issue_time_utc", "delivery_start_utc"], validate="one_to_one")
    if len(f) != inputs.features.spread_forecast_eligible.sum():
        raise ValueError("Frozen H60 references do not cover the issue-eligible audience")
    fps = [
        as_reference(
            f.forecast_id, f[[f"{name}_{c}" for c in QCOLS]].to_numpy(), label, f[f"{name}_point"]
        )
        for name, label in mapping.items()
    ]
    da = f.day_ahead_price_eur_mwh.to_numpy()
    fps.append(as_reference(f.forecast_id, np.full((len(f), len(Q)), np.nan), "DA", da))
    return fps


def frozen_lora(inputs):
    from peft import PeftModel

    f = inputs.features[inputs.features.spread_forecast_eligible]
    config = yaml.safe_load(
        Path("configs/experiments/phase_2/benchmark.yaml").read_text(encoding="utf-8")
    )
    model = Chronos(config["models"]["chronos2"], "cpu")
    path = Path("artifacts/phase3/lora/final/adapter")
    model.pipeline.model = (
        PeftModel.from_pretrained(model.pipeline.model, path).eval().requires_grad_(False)
    )
    groups = list(f.groupby(KEY, sort=False))
    histories = np.stack([inputs.historical_values(group.iloc[0]) for _, group in groups])
    with torch.inference_mode():
        q, _ = model.pipeline.predict_quantiles(
            histories[:, None, :],
            prediction_length=inputs.cfg["path_quarters"]["H60"],
            quantile_levels=list(Q),
            cross_learning=False,
            batch_size=12,
            context_length=histories.shape[-1],
        )
    out = []
    for (_, group), pred in zip(groups, q, strict=True):
        numerical = pred[0].float().cpu().numpy()[group.native_zero_based_offset]
        numerical = numerical + group.day_ahead_price_eur_mwh.to_numpy()[:, None]
        out.append(as_reference(group.forecast_id, numerical, "A08_LoRA"))
    return pd.concat(out, ignore_index=True)


def main():
    inputs = StudyInputs()
    locked_reference = verify_baseline()
    m = historical_market(inputs)
    days = archive_days(m)
    numeric = same_neighbor(inputs, m, days)
    print("Causal identical-information neighbourhoods ready", flush=True)
    d1 = d1_adapter(inputs, m, days)
    print("D1 German numerical adaptation complete", flush=True)
    all_numeric = pd.concat(
        [numeric, d1, *frozen_h60(inputs), frozen_lora(inputs)], ignore_index=True
    )
    path = ROOT / "numeric-references.parquet"
    save(all_numeric, path)
    (ROOT / "numeric-manifest.json").write_text(
        json.dumps(
            {
                "outputs": {
                    str(p.name): digest(p)
                    for p in [
                        path,
                        ROOT / "retrieval/analogue-information.parquet",
                        ROOT / "retrieval/neighbor-ledger.parquet",
                        ROOT / "d1-adapter.json",
                    ]
                },
                "rows": len(all_numeric),
                "frozen_phase5a_manifest_sha256": locked_reference,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"{len(all_numeric)} numerical predictions", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
