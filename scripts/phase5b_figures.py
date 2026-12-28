"""Export figures from the Phase 5B evidence and matched scoring ledgers."""

from pathlib import Path

import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from phase5b_news import ROOT
from phase5b_prepare import WEATHER_PATH

matplotlib.use("Agg")

FIGURES = Path("reports/figures/phase5b")
BLUE = "#245a81"
ORANGE = "#ba5a28"


def archive_figure():
    sites = pd.read_parquet(ROOT / "weather-evidence.parquet")
    sample = pd.read_parquet(ROOT / "experiment-sample.parquet")
    eligible = sample.query("partition == 'evaluation' and sample == 'representative'")
    eligible = sites.loc[
        sites.episode_id.isin(eligible.episode_id)
        & sites.location.eq("north_sea")
        & sites.old_initialization_time.notna()
        & sites.rapid_wind_revision
    ].sort_values("issue")
    example = eligible.iloc[0]
    archive = pd.read_parquet(WEATHER_PATH)
    span = archive.loc[
        archive.location.eq("north_sea")
        & archive.valid_hour.between(
            example.valid_hour - pd.Timedelta(hours=6),
            example.valid_hour + pd.Timedelta(hours=8),
        )
    ]
    fig, axis = plt.subplots(figsize=(8, 3.8), layout="constrained")
    for when, label, colour in (
        (example.old_initialization_time, "Preceding archived run", ORANGE),
        (example.new_initialization_time, "Current archived run", BLUE),
    ):
        trace = span[span.initialization_time.eq(when)].sort_values("valid_hour")
        assert trace.available_at.le(example.issue).all()
        axis.plot(trace.valid_hour, trace.wind_speed_100m, label=label, color=colour, lw=2)
    axis.axvline(example.delivery, color="#555555", linestyle=":", label="Target delivery")
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    axis.set(
        title=f"North Sea wind forecast revision, issue {example.issue:%d %b %Y %H:%M UTC}",
        ylabel="Forecast wind at 100 m (m/s)",
        xlabel="Valid hour (UTC)",
    )
    axis.legend(frameon=False, loc="best")
    axis.grid(alpha=0.25)
    fig.savefig(FIGURES / "archived-wind-revision.png", dpi=180)
    plt.close(fig)


def effect_figure():
    estimates = pd.read_csv(ROOT / "paired.csv")
    general = estimates.query("partition == 'evaluation' and cohort == 'representative'")
    labels = {
        ("T05", "T03"): "Revision text vs matched numerical",
        ("T05", "T02"): "Revision text vs native no text",
        ("T06", "T05"): "Economic vs factual revision text",
        ("T07", "T06"): "Directional vs economic text",
        ("T08", "B5"): "Analogue text vs numerical retrieval",
        ("T12", "T02"): "Calendar control vs native no text",
        ("T13", "T02"): "Mismatched text vs native no text",
    }
    estimates = general.set_index(["arm", "reference"]).loc[list(labels)].reset_index()
    fig, axis = plt.subplots(figsize=(8.8, 4.3), layout="constrained")
    for i, row in enumerate(estimates.itertuples()):
        axis.hlines(i, row.lo_7d, row.hi_7d, color=BLUE, lw=2)
        axis.scatter(row.delta_mae, i, color=BLUE, zorder=3)
    axis.axvline(0, color="#555555", linestyle=":")
    axis.set_yticks(
        range(len(estimates)),
        [f"{labels[row.arm, row.reference]} (n={row.n})" for row in estimates.itertuples()],
    )
    axis.set(
        title="Matched retrospective forecast errors in 2026",
        xlabel="Change in MAE (€/MWh), 95% seven-day block interval",
    )
    axis.invert_yaxis()
    axis.grid(axis="x", alpha=0.25)
    fig.savefig(FIGURES / "matched-text-effects.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    archive_figure()
    effect_figure()
