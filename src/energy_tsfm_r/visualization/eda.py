"""Phase 1 exploratory plots for the verified market panel."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def generate_eda(panel_path: Path, output: Path) -> list[Path]:
    data = pd.read_parquet(panel_path)
    data["delivery_start"] = pd.to_datetime(data["delivery_start"], utc=True)
    data["local"] = data["delivery_start"].dt.tz_convert("Europe/Berlin")
    data["spread"] = data["actual_price"] - data["day_ahead_price_eur_mwh"]
    output.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper")
    created: list[Path] = []

    monthly = (
        data.set_index("delivery_start")[["actual_price", "day_ahead_price_eur_mwh"]]
        .resample("MS")
        .median()
    )
    fig, ax = plt.subplots(figsize=(10, 4.5))
    monthly.plot(ax=ax)
    ax.set(title="German ID-AEP and day-ahead price", ylabel="Monthly median (EUR/MWh)", xlabel="")
    ax.legend(["ID-AEP", "Day-ahead"])
    created.append(_save(fig, output / "price_evolution.png"))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.histplot(data["spread"].dropna().clip(-300, 300), bins=100, ax=ax)
    ax.set(title="ID-AEP minus day-ahead spread (clipped for display)", xlabel="EUR/MWh")
    created.append(_save(fig, output / "spread_distribution.png"))

    negatives = (
        data.assign(year=data["local"].dt.year)
        .groupby("year")
        .agg(
            idaep_negative=("actual_price", lambda x: int((x < 0).sum())),
            observations=("actual_price", "size"),
        )
    )
    negatives["share"] = negatives["idaep_negative"] / negatives["observations"]
    fig, ax = plt.subplots(figsize=(7, 4))
    negatives["share"].plot.bar(ax=ax)
    ax.set(
        title="Negative ID-AEP frequency",
        ylabel="Share of quarter-hours",
        xlabel="Berlin delivery year",
    )
    created.append(_save(fig, output / "negative_price_frequency.png"))

    hourly = data.assign(hour=data["local"].dt.hour).groupby("hour")["spread"].median()
    fig, ax = plt.subplots(figsize=(8, 4))
    hourly.plot(ax=ax, marker="o")
    ax.set(title="Median spread by delivery hour", ylabel="EUR/MWh", xlabel="Europe/Berlin hour")
    created.append(_save(fig, output / "hourly_spread_pattern.png"))

    missing = data[
        ["actual_price", "day_ahead_price_eur_mwh", "wind_speed_ms", "temperature_c"]
    ].isna()
    missing = missing.assign(year=data["local"].dt.year).groupby("year").mean()
    fig, ax = plt.subplots(figsize=(8, 3.5))
    sns.heatmap(missing.T, annot=True, fmt=".1%", cmap="mako", ax=ax)
    ax.set(title="Missingness by Berlin delivery year", xlabel="Year", ylabel="")
    created.append(_save(fig, output / "missingness_heatmap.png"))

    long_prices = (
        data[["actual_price", "day_ahead_price_eur_mwh"]]
        .rename(columns={"actual_price": "ID-AEP", "day_ahead_price_eur_mwh": "Day-ahead"})
        .melt(var_name="series", value_name="price")
        .dropna()
    )
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.violinplot(
        data=long_prices.assign(price=long_prices["price"].clip(-200, 500)),
        x="series",
        y="price",
        ax=ax,
        cut=0,
    )
    ax.set(title="Price distributions (clipped for display)", xlabel="", ylabel="EUR/MWh")
    created.append(_save(fig, output / "price_distributions.png"))

    volatility = data.set_index("delivery_start")["spread"].rolling("7D", min_periods=96).std()
    fig, ax = plt.subplots(figsize=(10, 4))
    volatility.resample("D").last().plot(ax=ax, linewidth=0.8)
    ax.set(title="Rolling seven-day intraday-spread volatility", xlabel="", ylabel="EUR/MWh")
    created.append(_save(fig, output / "spread_volatility.png"))

    extremes = data.loc[
        data["actual_price"].abs().nlargest(25).index, ["delivery_start", "actual_price"]
    ].sort_values("delivery_start")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.vlines(extremes["delivery_start"], 0, extremes["actual_price"], linewidth=1)
    ax.scatter(extremes["delivery_start"], extremes["actual_price"], s=14)
    ax.set(title="Twenty-five largest absolute ID-AEP observations", xlabel="", ylabel="EUR/MWh")
    created.append(_save(fig, output / "extreme_prices.png"))

    weather = data.dropna(subset=["wind_speed_ms", "actual_price"]).copy()
    weather["wind_bin"] = pd.qcut(weather["wind_speed_ms"], 20, duplicates="drop")
    relationship = weather.groupby("wind_bin", observed=True).agg(
        wind_speed_ms=("wind_speed_ms", "mean"), idaep=("actual_price", "median")
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(relationship["wind_speed_ms"], relationship["idaep"], marker="o")
    ax.set(
        title="Archived IFS wind forecast versus median ID-AEP",
        xlabel="100 m wind speed (m/s)",
        ylabel="EUR/MWh",
    )
    created.append(_save(fig, output / "wind_price_relationship.png"))

    shift = data.assign(period=data["local"].dt.year.astype(str))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.boxplot(
        data=shift.assign(spread=shift["spread"].clip(-200, 200)),
        x="period",
        y="spread",
        ax=ax,
        showfliers=False,
    )
    ax.set(
        title="Chronological spread distribution shift",
        xlabel="Berlin delivery year",
        ylabel="EUR/MWh (clipped)",
    )
    created.append(_save(fig, output / "distribution_shift.png"))

    delays = (
        pd.DataFrame(
            {
                "Target D+2": (
                    pd.to_datetime(data["target_observed_at"], utc=True)
                    - data["forecast_issued_at"]
                ).dt.total_seconds()
                / 3600,
                "Weather age": (
                    data["forecast_issued_at"]
                    - pd.to_datetime(data["weather_initialized_at"], utc=True)
                ).dt.total_seconds()
                / 3600,
            }
        )
        .melt(var_name="clock", value_name="hours")
        .dropna()
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(
        data=delays,
        x="hours",
        hue="clock",
        bins=60,
        element="step",
        stat="density",
        common_norm=False,
        ax=ax,
    )
    ax.set(title="Modeled information-delay distributions", xlabel="Hours", ylabel="Density")
    created.append(_save(fig, output / "availability_delays.png"))

    return created


def _save(fig: plt.Figure, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path
