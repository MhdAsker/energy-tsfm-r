"""Numerical weather information and archive coverage audit on the full census."""

import numpy as np
import pandas as pd
from phase5a_evaluate import paired
from phase6_native import PHASE5B, ROOT, settings
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from energy_tsfm_r.evaluation.phase2 import holm

VARIABLES = ("wind_speed_100m", "shortwave_radiation", "temperature_2m", "cloud_cover")


def main():
    rows = pd.read_parquet(PHASE5B / "eligible-origins.parquet")
    weather = pd.read_parquet(PHASE5B / "weather-evidence.parquet")
    days = rows.delivery.dt.day_of_week.to_numpy()
    hours = rows.delivery.dt.hour.to_numpy()
    base = np.column_stack(
        (
            rows.auction,
            np.sin(hours * np.pi / 12),
            np.cos(hours * np.pi / 12),
            np.sin(days * 2 * np.pi / 7),
            np.cos(days * 2 * np.pi / 7),
        )
    )

    def matrix(fields, site=None):
        used = weather if site is None else weather[weather.location.eq(site)]
        return (
            used.pivot(index="episode_id", columns="location", values=fields)
            .reindex(rows.episode_id)
            .to_numpy()
        )

    fields = [f"new_{x}" for x in VARIABLES]
    all_sites = matrix(fields)
    designs = {
        "market_calendar": base,
        "north_site_levels": np.column_stack((base, matrix(fields, "north_onshore"))),
        "four_site_levels": np.column_stack((base, all_sites)),
    }
    for arm, prefix, variables in (
        ("previous_vintage", "change_old_", VARIABLES),
        ("yesterday_track", "change_yesterday_", VARIABLES),
        ("auction_track", "change_auction_", VARIABLES),
        ("seasonal_anomaly", "seasonal_anomaly_", VARIABLES[:3]),
        ("future_ramp", "ramp_", VARIABLES[:3]),
    ):
        designs[arm] = np.column_stack(
            (designs["four_site_levels"], matrix([prefix + x for x in variables]))
        )
    persistence = matrix(["persistent_low_wind_solar_hours", "front_like_signal"])
    designs["persistence_front_like"] = np.column_stack((designs["four_site_levels"], persistence))
    train = rows.partition.eq("development")
    val = rows.partition.eq("validation")
    test = rows.partition.eq("evaluation")
    y = rows.actual - rows.auction
    evaluated = rows.loc[
        test,
        [
            "episode_id",
            "issue",
            "delivery",
            "auction",
            "actual",
            "revision_supported",
            "rapid_wind_revision",
            "rapid_solar_revision",
        ],
    ].copy()
    results = []
    for key, x in designs.items():
        estimator = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            Ridge(alpha=64),
        )
        estimator.fit(x[train], y[train])
        error = estimator.predict(x[val]) - y[val]
        results.append(
            {
                "partition": "validation",
                "arm": key,
                "n": int(val.sum()),
                "mae": error.abs().mean(),
                "rmse": np.sqrt((error**2).mean()),
            }
        )
        estimator.fit(x[train | val], y[train | val])
        evaluated[key] = estimator.predict(x[test]) + rows.loc[test, "auction"]
        err = evaluated[key] - evaluated.actual
        results.append(
            {
                "partition": "evaluation",
                "arm": key,
                "n": len(err),
                "mae": err.abs().mean(),
                "rmse": np.sqrt((err**2).mean()),
            }
        )
    valid_hours = weather[weather.episode_id.isin(evaluated.episode_id)]
    coverage = valid_hours.groupby("location").agg(
        n=("episode_id", "size"),
        latest=("new_available_at", "count"),
        previous=("old_available_at", "count"),
        yesterday=("yesterday_available_at", "count"),
        auction=("auction_available_at", "count"),
        median_archive_gap=("run_gap_hours", "median"),
        median_issue_age=("forecast_age_hours", "median"),
        p90_issue_age=("forecast_age_hours", lambda x: x.quantile(0.90)),
    )
    coverage.to_csv(ROOT / "weather-track-coverage.csv")
    cfg = settings()
    estimates = []
    for cohort, mask in (
        ("all", pd.Series(True, index=evaluated.index)),
        ("verified_revision", evaluated.revision_supported),
        ("rapid_wind", evaluated.rapid_wind_revision),
        ("rapid_solar", evaluated.rapid_solar_revision),
    ):
        group = evaluated.loc[mask]
        for key in designs:
            if key == "four_site_levels":
                continue
            loss = (group[key] - group.actual).abs() - (group.four_site_levels - group.actual).abs()
            effect = paired(
                group.issue.dt.floor("D").dt.tz_localize(None),
                loss.to_numpy(),
                seed=cfg["seed"],
                draws=cfg["bootstrap_draws"],
                days=cfg["bootstrap_days"],
            )
            estimates.append(
                {"cohort": cohort, "arm": key, "reference": "four_site_levels", **effect}
            )
    estimates = pd.DataFrame(estimates)
    estimates["holm_p"] = estimates.groupby("cohort").p.transform(holm)
    estimates.to_csv(ROOT / "weather-track-paired.csv", index=False)
    pd.DataFrame(results).to_csv(ROOT / "weather-track-scores.csv", index=False)
    print(
        pd.DataFrame(results).query("partition == 'evaluation'").to_string(index=False), flush=True
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
