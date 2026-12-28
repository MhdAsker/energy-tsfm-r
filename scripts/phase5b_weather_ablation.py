"""Measure forecast-vintage information independently of native text embeddings."""

import json

import joblib
import numpy as np
import pandas as pd
from phase5a_evaluate import paired
from phase5b_news import ROOT
from phase5b_prepare import WEATHER_PATH
from run_phase2 import save_frame
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from energy_tsfm_r.evaluation.phase2 import holm
from intelligence.forecast_revision import VARIABLES


def forecast_duration(evidence):
    """Consecutive forecast periods with same-sign revisions to both archived runs."""
    lookup = pd.read_parquet(WEATHER_PATH).set_index(
        ["location", "initialization_time", "valid_hour"]
    )
    targets = {"wind_speed_100m": "wind", "shortwave_radiation": "solar"}
    thresholds = json.loads((ROOT / "preparation.json").read_text())[
        "wind_and_solar_revision_thresholds"
    ]
    out = evidence[
        [
            "episode_id",
            "location",
            "valid_hour",
            "new_initialization_time",
            "old_initialization_time",
        ]
    ].copy()
    for variable, event in targets.items():
        original = evidence[f"change_old_{variable}"].to_numpy()
        threshold = thresholds[event + "_revision"]
        large = np.abs(original) >= threshold
        if event == "solar":
            large &= evidence[[f"new_{variable}", f"old_{variable}"]].max(axis=1).to_numpy() >= 50
        found = [large]
        for offset in range(1, 4):
            hours = out.valid_hour + pd.Timedelta(hours=offset)
            older, newer = (
                lookup[variable]
                .reindex(pd.MultiIndex.from_arrays([out.location, out[column], hours]))
                .to_numpy()
                for column in ("old_initialization_time", "new_initialization_time")
            )
            difference = newer - older
            remains = (difference * original > 0) & (np.abs(difference) >= threshold)
            if event == "solar":
                remains &= np.maximum(older, newer) >= 50
            found.append(remains)
        out[f"{event}_revision_expected_hours"] = np.cumprod(np.column_stack(found), axis=1).sum(
            axis=1
        )
    return out


def main():
    rows = pd.read_parquet(ROOT / "eligible-origins.parquet").sort_values("issue")
    evidence = pd.read_parquet(ROOT / "weather-evidence.parquet")
    forecast_duration(evidence).to_parquet(ROOT / "weather-event-duration.parquet", index=False)
    raw = evidence.copy()
    for unit in ["new_wind_direction_100m", "change_old_wind_direction_100m"]:
        values = np.deg2rad(raw[unit])
        raw[unit + "_sin"], raw[unit + "_cos"] = np.sin(values), np.cos(values)
    base = np.column_stack(
        (
            rows.auction,
            np.sin(rows.delivery.dt.hour * np.pi / 12),
            np.cos(rows.delivery.dt.hour * np.pi / 12),
            np.sin(rows.delivery.dt.day_of_week * 2 * np.pi / 7),
            np.cos(rows.delivery.dt.day_of_week * 2 * np.pi / 7),
        )
    )
    categories = [
        tuple(f"new_{v}" for v in VARIABLES if v != "wind_direction_100m")
        + ("new_wind_direction_100m_sin", "new_wind_direction_100m_cos"),
        tuple(f"change_old_{v}" for v in VARIABLES if v != "wind_direction_100m")
        + ("change_old_wind_direction_100m_sin", "change_old_wind_direction_100m_cos"),
    ]
    level, revision = (
        raw.pivot(index="episode_id", columns="location", values=list(names))
        .reindex(rows.episode_id)
        .to_numpy()
        for names in categories
    )
    measured = (
        ("north_onshore", "wind_speed_100m", 1),
        ("north_sea", "wind_speed_100m", 1),
        ("south", "shortwave_radiation", 0),
    )
    matched = {}
    for vintage in ("new", "old"):
        matched[vintage] = np.column_stack(
            [
                raw.loc[raw.location.eq(site)]
                .set_index("episode_id")[f"{vintage}_{variable}"]
                .reindex(rows.episode_id)
                .round(precision)
                for site, variable, precision in measured
            ]
        )
    train = rows.partition.eq("development").to_numpy()
    validation = rows.partition.eq("validation").to_numpy()
    test = rows.partition.eq("evaluation").to_numpy()
    y = rows.actual.to_numpy() - rows.auction.to_numpy()
    data = {
        "market_only": base,
        "absolute_weather": np.column_stack((base, level)),
        "weather_plus_revisions": np.column_stack((base, level, revision)),
        "matched_weather_levels": np.column_stack((base, matched["new"])),
        "matched_weather_vintages": np.column_stack((base, matched["new"], matched["old"])),
    }
    tables, forecasts = [], {}
    for name, x in data.items():
        model = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            Ridge(alpha=64),
        )
        model.fit(x[train], y[train])
        prediction = model.predict(x[validation]) + rows.auction.to_numpy()[validation]
        tables.append(
            {
                "partition": "validation",
                "cohort": "all",
                "arm": name,
                "n": int(validation.sum()),
                "mae": float(np.abs(prediction - rows.actual.to_numpy()[validation]).mean()),
            }
        )
        model.fit(x[train | validation], y[train | validation])
        joblib.dump(model, ROOT / f"weather-ablation-{name}.joblib")
        forecasts[name] = model.predict(x[test]) + rows.auction.to_numpy()[test]
    oos = rows.loc[
        test,
        [
            "episode_id",
            "issue",
            "delivery",
            "actual",
            "auction",
            "revision_supported",
            "rapid_wind_revision",
            "rapid_solar_revision",
        ],
    ].assign(**forecasts)
    save_frame(ROOT / "weather-ablation-forecasts.parquet", oos)
    contrasts = []
    for name, ids in {
        "all": np.ones(len(oos), dtype=bool),
        "verified_revision": oos.revision_supported,
        "rapid_wind_revision": oos.rapid_wind_revision,
        "rapid_solar_revision": oos.rapid_solar_revision,
    }.items():
        part = oos.loc[ids]
        reference = part.absolute_weather - part.actual
        for arm in forecasts:
            err = part[arm] - part.actual
            tables.append(
                {
                    "partition": "evaluation",
                    "cohort": name,
                    "arm": arm,
                    "n": len(part),
                    "mae": err.abs().mean(),
                    "rmse": np.sqrt((err**2).mean()),
                    "bias": err.mean(),
                }
            )
            if arm != "absolute_weather":
                loss = err.abs() - reference.abs()
                stat = paired(
                    part.issue.dt.floor("D").dt.tz_localize(None),
                    loss.to_numpy(),
                    seed=20261225,
                    draws=2000,
                    days=(3, 7, 14),
                )
                contrasts.append(
                    {"cohort": name, "arm": arm, "reference": "absolute_weather", **stat}
                )
    table = pd.DataFrame(contrasts)
    table["holm_p"] = table.groupby("arm").p.transform(holm)
    table.to_csv(ROOT / "weather-ablation-paired.csv", index=False)
    pd.DataFrame(tables).to_csv(ROOT / "weather-ablation-scores.csv", index=False)
    print(pd.DataFrame(tables).query("cohort == 'all'").to_string(index=False), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
