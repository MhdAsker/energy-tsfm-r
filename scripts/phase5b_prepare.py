"""Build the verified weather evidence and prespecified chronological forecasts sample."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import yaml
from phase3_data import ROOT as PHASE3
from phase5_signals import ROOT as PHASE5
from phase5a_zero_shot import ROOT as PHASE5A
from phase5b_news import ROOT, import_history
from run_phase2 import json_file, save_frame

from energy_tsfm_r.evaluation.phase2 import QCOLS
from intelligence.event_detection import detect, seasonal_reference
from intelligence.forecast_revision import ForecastArchive
from intelligence.market_narrator import briefing, weather_fact_vector
from news.relevance import contextual_documents, operational_documents

CONFIG = Path("configs/experiments/phase_5b/steering.yaml")
WEATHER_PATH = Path("data/processed/weather_runs.parquet")
PHASE4 = Path("artifacts/phase4")


def verify_baseline():
    path = PHASE5A / "phase5b-baseline.json"
    base = json.loads(path.read_text())
    for file, expected in base["source_hashes"].items():
        if hashlib.sha256(Path(file.replace("\\", "/")).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Phase 5A baseline input changed: {file}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def origins():
    fields = [
        "episode_id",
        "issue",
        "delivery",
        "delivery_index",
        "last_delivery",
        "last_release",
        "effective_steps",
        "target_release",
        "auction_release",
        "auction",
        "actual",
        "lead_minutes",
    ]
    old = pd.read_parquet(PHASE5 / "origins.parquet")
    cache_id = json.loads((PHASE5A / "dense-compute.json").read_text())["cache"][:16]
    new = pd.read_parquet(PHASE3 / "cache" / cache_id / "evaluation.parquet")
    new["episode_id"] = "de-idaep-" + new.delivery.dt.strftime("%Y%m%dT%H%MZ")
    masks = [old.gate_train, old.gate_validation]
    segments = [
        old.loc[mask, fields].assign(partition=split)
        for mask, split in zip(masks, ("development", "validation"), strict=True)
    ]
    segments.append(new[fields].assign(partition="evaluation"))
    return pd.concat(segments, ignore_index=True).sort_values("issue").reset_index(drop=True)


def representative(rows, count, rng):
    """Allocate by month and rotate through the four local delivery time bands."""
    calendar = rows.delivery.dt.tz_convert("Europe/Berlin")
    month = calendar.dt.strftime("%Y-%m")
    bands = calendar.dt.hour // 6
    result = []
    for i, key in enumerate(sorted(month.unique())):
        quota = count // month.nunique() + int(i < count % month.nunique())
        used = set()
        for j in range(quota):
            part = rows.index[(month.eq(key) & bands.eq((i + j) % 4)) & ~rows.index.isin(used)]
            if len(part):
                pick = int(part[rng.integers(len(part))])
                used.add(pick)
                result.append(pick)
    if len(result) != count:
        raise ValueError("the prespecified stratified sample is incomplete")
    return result


def event_sample(rows, count, rng, chosen):
    if count == 0:
        return []
    filters = {
        "wind_revision": rows.rapid_wind_revision,
        "solar_revision": rows.rapid_solar_revision,
        "wind_turn_or_front": rows.wind_turn | rows.front_like_signal,
        "known_auction_tail": rows.auction.le(0) | rows.auction.ge(200),
    }
    out = []
    for i, (category, mask) in enumerate(filters.items()):
        subset = rows.index[mask & ~rows.index.isin(chosen + [k for k, _ in out])]
        quota = count // len(filters) + int(i < count % len(filters))
        take = rng.choice(subset, size=min(len(subset), quota), replace=False)
        out.extend((int(k), category) for k in take)
    return out


def analogue_records(samples, weather):
    storage = pd.read_parquet(PHASE4 / "episodes.parquet")
    older = pd.read_parquet(PHASE5 / "origins.parquet", columns=["episode_id"])
    with np.load(PHASE5 / "signals.npz") as data:
        ids = data["ranks"][:, 0, :8]
        quant = data["analog_quantiles"][:, 0]
        stats = data["retrieval_features"][:, 0]
    dense = pd.read_parquet(
        PHASE5A / "dense-forecasts.parquet",
        columns=[
            "episode_id",
            "evidence_fixed",
            "nearest",
            "analogue_disagreement",
            "effective_neighbors",
            *[f"analogue_fixed_{q}" for q in QCOLS],
        ],
    ).set_index("episode_id")
    positions = pd.Index(older.episode_id)
    weather_index = weather.set_index(["episode_id", "location"]).sort_index()
    result = {}
    for row in samples.itertuples():
        if row.episode_id in dense.index:
            item = dense.loc[row.episode_id]
            ix, median = item.evidence_fixed, item["analogue_fixed_q0.5"]
            low, high = item["analogue_fixed_q0.05"], item["analogue_fixed_q0.95"]
            disagreement, distance = item.analogue_disagreement, item.nearest
        else:
            j = positions.get_loc(row.episode_id)
            ix = ids[j]
            low, median, high = quant[j, [0, 3, -1]]
            disagreement, distance = stats[j, [2, 0]]
        archive = storage.iloc[ix[ix >= 0]]
        if archive.empty:
            continue
        if not (
            (archive.memory_release <= row.issue) & (archive.continuation_end < row.context_start)
        ).all():
            raise ValueError(
                "retrieval-to-text would disclose an unreleased or overlapping episode"
            )
        known = archive.iloc[0]
        now = weather_index.loc[(row.episode_id, "north_onshore"), "new_wind_speed_100m"]
        ww = known.wind_speed_ms
        note = (
            f"The nearest archive also had a published wind proxy of {ww:.1f} m/s; "
            f"the current north onshore site forecast is {now:.1f} m/s. "
            if np.isfinite(ww) and np.isfinite(now)
            else ""
        )
        factual = (
            f"Fifty separated historical analogues had released same-target spreads with weighted "
            f"5th, median and 95th percentiles {low - row.auction:.1f}, "
            f"{median - row.auction:.1f}, "
            f"and {high - row.auction:.1f} EUR/MWh. Nearest adapted distance was {distance:.3f}. "
            f"Weighted analogue disagreement was {disagreement:.1f} EUR/MWh. {note}"
            "The historical outcomes provide scenarios for the current spread."
        )
        result[row.episode_id] = {
            "ids": archive.episode_id.tolist(),
            "text": factual,
            "display_dates": archive.delivery.dt.strftime("%Y-%m-%d").tolist(),
            "releases": archive.memory_release.astype(str).tolist(),
            "spreads": archive.spread.tolist(),
        }
    return result


def main():
    started = perf_counter()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(CONFIG.read_text())
    frozen_sha = verify_baseline()
    rows = origins()
    context_start = rows.last_delivery - pd.Timedelta(minutes=1343 * 15)
    rows["context_start"] = context_start
    archive = ForecastArchive(pd.read_parquet(WEATHER_PATH))
    weather = archive.evidence(rows)
    ref = seasonal_reference(weather, pd.Timestamp(cfg["development_cutoff"]))
    evidence, thresholds = detect(weather, ref)
    relevant = evidence[evidence.location.isin(["north_onshore", "north_sea", "south"])]
    fields = [
        "rapid_wind_revision",
        "rapid_solar_revision",
        "wind_turn",
        "front_like_signal",
        "persistent_low_wind_solar_hours",
    ]
    joined = relevant.groupby("episode_id")[fields].max()
    rows = rows.merge(joined, on="episode_id", validate="one_to_one")
    matrix = relevant.pivot(
        index="episode_id",
        columns="location",
        values=[
            "new_wind_speed_100m",
            "new_shortwave_radiation",
            "old_wind_speed_100m",
            "old_shortwave_radiation",
        ],
    )
    keys = [
        ("wind_speed_100m", "north_onshore"),
        ("wind_speed_100m", "north_sea"),
        ("shortwave_radiation", "south"),
    ]
    for prefix, status in (("new", "weather_supported"), ("old", "revision_supported")):
        complete = (
            matrix[[(f"{prefix}_{name}", location) for name, location in keys]].notna().all(axis=1)
        )
        rows[status] = rows.episode_id.map(complete)
    eligible = rows[
        rows.weather_supported & rows.effective_steps.le(cfg["prediction_quarters"])
    ].copy()
    rng = np.random.default_rng(cfg["seed"])
    picks = []
    for partition, part in eligible.groupby("partition", sort=True):
        chosen = representative(part, cfg[f"representative_{partition}"], rng)
        events = event_sample(part, cfg.get(f"event_{partition}", 0), rng, chosen)
        picks.extend((idx, "representative") for idx in chosen)
        picks.extend(events)
    pattern = pd.Series(dict(picks), name="sample")
    selected = eligible.loc[pattern.index].join(pattern).sort_values("issue").copy()
    docs = import_history()
    retrieval = analogue_records(selected, evidence)
    by_id = dict(
        tuple(evidence[evidence.episode_id.isin(selected.episode_id)].groupby("episode_id"))
    )
    # A time-valid mismatched donor is chosen solely by the preceding archive issue.
    weather_ids = eligible.sort_values("issue")
    previous_nanos = pd.DatetimeIndex(weather_ids.issue).asi8
    reports = []
    for row in selected.itertuples():
        current = by_id[row.episode_id]
        support = operational_documents(docs, row.issue, row.delivery)
        context = contextual_documents(docs, row.issue)
        item = briefing(row, current, retrieval.get(row.episode_id), support, context)
        j = (
            np.searchsorted(
                previous_nanos, row.issue.value - pd.Timedelta(days=7).value, side="right"
            )
            - 1
        )
        if j >= 0:
            donor = weather_ids.iloc[j]
            donor_sites = evidence[evidence.episode_id.eq(donor.episode_id)]
            donor_values = weather_fact_vector(donor_sites)
            donor_release = donor_sites.new_available_at.max()
            if donor.issue >= row.issue or donor_release > row.issue:
                raise ValueError("placebo has an unavailable weather source")
            item.update(
                donor_vector=list(donor_values),
                donor_issue=donor.issue,
                donor_release=donor_release,
            )
        detail = retrieval.get(row.episode_id, {})
        item.update(
            analogue_dates=detail.get("display_dates", []),
            analogue_releases=detail.get("releases", []),
            analogue_spreads=detail.get("spreads", []),
        )
        reports.append(item)
    save_frame(ROOT / "eligible-origins.parquet", rows)
    save_frame(ROOT / "weather-evidence.parquet", evidence)
    save_frame(ROOT / "experiment-sample.parquet", selected)
    save_frame(ROOT / "narratives.parquet", pd.DataFrame(reports))
    counts = selected.groupby(["partition", "sample"]).size().rename("n").reset_index()
    counts.to_csv(ROOT / "sample-counts.csv", index=False)
    json_file(
        ROOT / "preparation.json",
        {
            "baseline_sha256": frozen_sha,
            "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
            "weather_sha256": hashlib.sha256(WEATHER_PATH.read_bytes()).hexdigest(),
            "source_rows": len(archive.data),
            "sites": archive.sites,
            "source_cycles": archive.data.initialization_time.nunique(),
            "wind_and_solar_revision_thresholds": thresholds,
            "eligible_weather_origins": len(eligible),
            "published_market_briefings": len(reports),
            "elapsed_seconds": perf_counter() - started,
        },
    )
    print(counts.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
