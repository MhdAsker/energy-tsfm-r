"""Evidence-based weather event flags, thresholds and event durations."""

import numpy as np
import pandas as pd


def seasonal_reference(evidence, training_end):
    """Fit model-climate summaries to forecasts issued in development only."""
    fit = evidence[(evidence.issue < training_end) & evidence.new_available_at.notna()].copy()
    fit["month"] = fit.valid_hour.dt.month
    fit["hour"] = fit.valid_hour.dt.hour
    group = fit.groupby(["location", "month", "hour"])
    variables = ["new_wind_speed_100m", "new_shortwave_radiation", "new_temperature_2m"]
    climatology = group[variables].median()
    fallback = fit.groupby(["location", "hour"])[variables].median()
    low = fit.groupby("location").new_wind_speed_100m.quantile(0.25).to_dict()
    wind = fit.change_old_wind_speed_100m.abs().dropna()
    solar = (
        fit.loc[
            fit[["new_shortwave_radiation", "old_shortwave_radiation"]].max(axis=1) >= 50,
            "change_old_shortwave_radiation",
        ]
        .abs()
        .dropna()
    )
    limits = {
        "wind_revision": float(wind.quantile(0.9)),
        "solar_revision": float(solar.quantile(0.9)),
    }
    return climatology, fallback, low, limits, (np.sort(wind), np.sort(solar))


def detect(evidence, reference):
    climatology, fallback, low_wind, limits, distributions = reference
    out = evidence.copy()
    month, hour = out.valid_hour.dt.month, out.valid_hour.dt.hour
    group = pd.MultiIndex.from_arrays([out.location, month, hour])
    backup = pd.MultiIndex.from_arrays([out.location, hour])
    typical = climatology.reindex(group).to_numpy()
    site_hour = fallback.reindex(backup).to_numpy()
    typical = np.where(np.isfinite(typical), typical, site_hour)
    for j, key in enumerate(("wind_speed_100m", "shortwave_radiation", "temperature_2m")):
        out[f"seasonal_{key}"] = typical[:, j]
        out[f"seasonal_anomaly_{key}"] = out[f"new_{key}"] - typical[:, j]
    wind = out.change_old_wind_speed_100m.abs()
    solar = out.change_old_shortwave_radiation.abs()
    daylight = out[["new_shortwave_radiation", "old_shortwave_radiation"]].max(axis=1) >= 50
    out["rapid_wind_revision"] = wind >= limits["wind_revision"]
    out["rapid_solar_revision"] = daylight & (solar >= limits["solar_revision"])
    out["wind_turn"] = out.change_old_wind_direction_100m.abs() >= 45
    out["cloud_revision"] = out.change_old_cloud_cover.abs() >= 20
    for name, value, sample in zip(("wind", "solar"), (wind, solar), distributions, strict=True):
        out[f"{name}_revision_percentile"] = np.where(
            value.notna(),
            np.searchsorted(sample, value, side="right") / max(len(sample), 1),
            np.nan,
        )
    for kind in ("wind_speed_100m", "shortwave_radiation", "temperature_2m"):
        out[f"ramp_{kind}"] = out[f"run_plus1_{kind}"] - out[f"new_{kind}"]
    out["front_like_signal"] = (
        out.wind_turn & out.cloud_revision & (out.change_old_temperature_2m.abs() >= 2)
    )
    low = out.location.map(low_wind)
    cutoff = np.minimum(out.seasonal_shortwave_radiation * 0.6, 75)
    dim = (out.new_shortwave_radiation <= cutoff) & (out.seasonal_shortwave_radiation >= 50)
    low_now = (out.new_wind_speed_100m <= low) & dim
    low_future = [
        (
            (out[f"run_plus{j}_wind_speed_100m"] <= low)
            & (out[f"run_plus{j}_shortwave_radiation"] <= cutoff)
        ).to_numpy()
        for j in (1, 2, 3)
    ]
    out["persistent_low_wind_solar_hours"] = np.cumprod(
        np.column_stack((low_now, *low_future)), axis=1
    ).sum(axis=1)
    out["forecast_revision_available"] = out.old_initialization_time.notna()
    out["run_gap_hours"] = (
        out.new_initialization_time - out.old_initialization_time
    ).dt.total_seconds() / 3600
    out["forecast_age_hours"] = (out.issue - out.new_available_at).dt.total_seconds() / 3600
    return out, limits
