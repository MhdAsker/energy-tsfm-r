"""Publication figures from aggregate tables, with a separate local price atlas."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from narrative_generation import ROOT, Study  # noqa: E402
from statistical_evaluation import PUBLIC  # noqa: E402

OUT = PUBLIC / "figures"
GREEN, BLUE, RUST, PURPLE = "#08735f", "#315e9d", "#aa3b29", "#7d4295"
CLOCK = {"D1_1800": "D1 · previous day 18:00 Berlin", "H60": "H60 · rolling 60 minutes"}
TITLES = [
    "Compact",
    "Analyst prose",
    "Trends",
    "Temporal",
    "Economics",
    "Regime context",
    "Uncertainty",
    "Structured",
    "Restrained instruction",
    "Counterarguments",
    "Retrieval-enhanced",
    "Minimal",
]
TREATMENTS = [f"T{i:02d}_both" for i in range(1, 13)]
TREATMENTS[10] = "T11_context"


def read(name):
    return pd.read_csv(PUBLIC / f"{name}.csv")


def finish(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{stem}.svg"
    fig.savefig(path, metadata={"Date": None}, bbox_inches="tight")
    path.write_text(
        "\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    fig.savefig(OUT / f"{stem}.png", dpi=210, bbox_inches="tight")
    plt.close(fig)


def heatmap():
    cases = read("event_level_metrics")
    cases = cases[
        (cases["mode"].eq("D1_1800") & cases.cohort.eq("all_available"))
        | (cases["mode"].eq("H60") & cases.cohort.eq("auction_eligible"))
    ]
    matrix = cases.pivot(index=["mode", "case"], columns="strategy", values="mae")
    matrices = [
        matrix.loc[mode][TREATMENTS].subtract(matrix.loc[mode].B02, axis=0) for mode in CLOCK
    ]
    bound = max(float(abs(m).to_numpy().max()) for m in matrices) * 1.01
    fig, axes = plt.subplots(2, 1, figsize=(13.2, 9.3), layout="constrained")
    for ax, title, values in zip(axes, CLOCK.values(), matrices, strict=True):
        tile = ax.imshow(values, cmap="RdBu_r", vmin=-bound, vmax=bound, aspect="auto")
        ax.set_xticks(np.arange(len(TITLES)), TITLES, rotation=28, ha="right")
        ax.set_yticks(np.arange(len(values.index)), values.index)
        ax.set_title(
            f"{title} · {96 if title == CLOCK['D1_1800'] else 92} products per event", loc="left"
        )
        for i, j in np.ndindex(values.shape):
            change = values.iloc[i, j]
            color = "white" if abs(change) > bound * 0.60 else "#253633"
            ax.text(j, i, f"{change:+.0f}", ha="center", va="center", color=color, fontsize=7.6)
    fig.colorbar(tile, ax=axes, shrink=0.82, label="Δ MAE versus native no text (€/MWh)")
    fig.suptitle("ECS-12 event and strategy performance", fontweight="bold")
    finish(fig, "event-strategy-heatmap")


def shifts():
    data = read("hourly_aggregates")
    fig, axes = plt.subplots(2, 2, figsize=(11.7, 6.7), layout="constrained", sharex=True)
    for (mode, title), (left, right) in zip(CLOCK.items(), axes, strict=True):
        block = data[data["mode"].eq(mode)].pivot(index="hour", columns="strategy", values="bias")
        for axis, subtitle, tracks in (
            (
                left,
                "Format perturbations",
                [
                    ("P_order", "Facts reordered", GREEN),
                    ("P_length", "Longer equivalent wording", BLUE),
                    ("T08_both", "Structured", PURPLE),
                ],
            ),
            (
                right,
                "Directional stress",
                [
                    ("D_strong_up", "Strong upward", RUST),
                    ("D_strong_down", "Strong downward", BLUE),
                    ("D_placebo", "Irrelevant comparable length", PURPLE),
                ],
            ),
        ):
            for name, legend, color in tracks:
                axis.plot(
                    block.index, block[name] - block.T02_both, lw=1.6, color=color, label=legend
                )
            axis.axhline(0, color="#60716a", lw=0.85, ls="--")
            axis.set_title(f"{title} · {subtitle}", loc="left", fontsize=10)
            axis.set_ylabel("Mean point shift (€/MWh)")
            axis.grid(axis="y", alpha=0.2)
            axis.legend(frameon=False, fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Berlin delivery hour")
        ax.set_xticks([0, 4, 8, 12, 16, 20, 23])
    fig.suptitle("Narrative effects against identical factual prose", fontweight="bold")
    finish(fig, "narrative-bias")


def temporal():
    data = read("temporal_localization")
    names = ["D_unlocated", "D_located", "T04_both", "T02_both"]
    segments = ["pre", "event", "post"]
    names_display = [
        "Unlocated window text",
        "Located window text",
        "Temporal briefing",
        "Factual prose",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), layout="constrained")
    for (mode, title), axes_row in zip(CLOCK.items(), axes, strict=True):
        sub = data[data["mode"].eq(mode)].set_index(["strategy", "segment"])
        for ax, column, label in zip(
            axes_row,
            ["mean_absolute_shift", "delta_mae_vs_native"],
            ["Mean absolute forecast change", "Δ MAE versus native"],
            strict=True,
        ):
            for j, (name, color) in enumerate(zip(names, (GREEN, BLUE, RUST, PURPLE), strict=True)):
                y = sub.loc[name].reindex(segments)[column]
                ax.bar(
                    np.arange(3) + 0.18 * (j - 1.5),
                    y,
                    width=0.17,
                    color=color,
                    label=names_display[j],
                )
            ax.set_xticks(range(3), ["Before", "19:15–21:30 Berlin", "After"])
            ax.axhline(0, color="#52675e", linewidth=0.7)
            ax.set_ylabel(label + " (€/MWh)")
            ax.set_title(title, loc="left", fontsize=10)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(
        "N07 eclipse window · one reconstructed European forecast window", fontweight="bold"
    )
    finish(fig, "eclipse-localization")


def information():
    data = read("information_ablation")
    data = data.query("strategy == 'T01' and reference == 'B02' and cohort == 'news_covered'")
    ordered = ["weather", "news", "both", "context"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), layout="constrained", sharey=True)
    for ax, (mode, title), color in zip(axes, CLOCK.items(), [GREEN, BLUE], strict=True):
        sub = data[data["mode"].eq(mode)].set_index("information").reindex(ordered)
        if sub.equal_day_delta.isna().any():
            raise ValueError(f"Missing compact information ablation for {mode}")
        ticks = np.arange(len(sub))
        ax.hlines(ticks, sub.ci_low, sub.ci_high, color=color, linewidth=1.6)
        ax.scatter(sub.equal_day_delta, ticks, color=color, zorder=4)
        ax.set_yticks(
            ticks, ["Weather only", "News only", "Weather + news", "Weather + news + retrieval"]
        )
        ax.axvline(0, ls="--", color="#64746b", lw=0.8)
        ax.set_xlabel("Δ MAE versus native (€/MWh)")
        ax.set_title(title, loc="left", fontsize=10)
    axes[0].invert_yaxis()
    fig.suptitle("Compact information contributions on nine news-covered dates", fontweight="bold")
    finish(fig, "information-contribution")


def event_atlas():
    study = Study()
    rows = pd.read_parquet(
        ROOT / "scored-local.parquet",
        columns=[
            "mode",
            "case_id",
            "strategy",
            "delivery_start_utc",
            "point",
            "actual",
        ],
    )
    products = (
        pd.read_parquet(
            ROOT / "materialized/evaluation_labels_ONLY.parquet",
            columns=[
                "delivery_start",
                "reference_day_ahead_eur_mwh",
            ],
        )
        .drop_duplicates("delivery_start")
        .set_index("delivery_start")
    )
    windows = {r.case_id: r for r in study.windows().itertuples()}
    folder = ROOT / "local-figures"
    folder.mkdir(exist_ok=True)
    for mode, title in CLOCK.items():
        fig, axes = plt.subplots(4, 3, figsize=(15, 11), layout="constrained")
        for ax, (case, event) in zip(axes.flat, study.cases.iterrows(), strict=True):
            subset = rows[rows["mode"].eq(mode) & rows.case_id.eq(case)]
            method = subset.pivot(index="delivery_start_utc", columns="strategy", values="point")
            observed = subset.drop_duplicates("delivery_start_utc").set_index("delivery_start_utc")
            time = (method.index - event.delivery_start_utc) / pd.Timedelta(hours=1)
            ax.plot(
                time, observed.actual.reindex(method.index), color="#222", label="Realized ID-AEP"
            )
            ax.plot(
                time,
                products.reindex(method.index).reference_day_ahead_eur_mwh,
                color="#878d82",
                ls=":",
                label="Auction reference",
            )
            for strategy, color, name in (
                ("B02", BLUE, "Native no text"),
                ("B03", GREEN, "German numerical"),
                ("B05", PURPLE, "Numerical retrieval"),
                ("T01_both", RUST, "Compact text"),
            ):
                ax.plot(time, method[strategy], color=color, linewidth=1.15, label=name)
            if case in windows:
                w = windows[case]
                a = (w.exact_effective_start_utc - event.delivery_start_utc) / pd.Timedelta(hours=1)
                b = (w.exact_effective_end_utc - event.delivery_start_utc) / pd.Timedelta(hours=1)
                ax.axvspan(a, b, color="#dfb641", alpha=0.2)
            ax.set_title(f"{case} · {event.title}", loc="left", fontsize=9)
            ax.set_xlim(0, 24)
            ax.grid(axis="y", alpha=0.2)
            source = study.sources[study.sources.case_id.eq(case)]
            latest = source.source_publication_time_utc.max().tz_convert("Europe/Berlin")
            ax.text(
                0.02,
                0.04,
                f"Latest prior-day source {latest:%H:%M} Berlin",
                transform=ax.transAxes,
                fontsize=6.9,
                color="#475b51",
            )
        handles, labs = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labs, loc="outside lower center", ncols=6, frameon=False)
        fig.suptitle(f"{title} · local price atlas (€/MWh) · publication clocks in replay")
        fig.savefig(folder / f"event-curves-{mode}.png", dpi=170)
        plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#273835",
            "text.color": "#273835",
            "figure.facecolor": "white",
            "svg.hashsalt": "energy-tsfm-r-ecs12",
        }
    )
    heatmap()
    shifts()
    temporal()
    information()
    event_atlas()
