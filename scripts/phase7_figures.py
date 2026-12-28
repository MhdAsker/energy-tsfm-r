"""Render publication figures exclusively from the public aggregate tables."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from phase7_score import PUBLIC

OUT = PUBLIC / "figures"
GREEN, BLUE, RUST, PURPLE = "#08735f", "#315e9d", "#aa3b29", "#7d4295"
STYLE = {
    "S0": "Native, no text",
    "compact": "Compact facts",
    "factual": "Factual prose",
    "detailed": "Detailed",
    "revision": "Forecast revisions",
    "uncertainty": "Uncertainty",
    "economic": "Economic mechanism",
    "direction": "Directional hypothesis",
    "paraphrase": "Paraphrase",
    "weather": "Weather",
    "weather_news": "Weather + news",
    "analogue_text": "Same-neighbor text",
    "analogue_numeric": "Same-neighbor numerical",
    "DA": "Day-ahead",
    "A06": "German adapted",
    "A08_LoRA": "German LoRA",
    "D1_adapted": "D1 adapted",
    "B5": "Fixed blend (B5)",
    "B8": "Delayed error (B8)",
    "R_frozen": "Frozen retrieval",
    "XGBoost": "XGBoost",
    "numeric_anchor": "Numerical news control",
    "numeric_plus_news": "Numerical + news",
    "weather_news_archive": "Stronger archive tier",
    "news_generation": "Generation outages",
    "news_interconnector": "Interconnector",
    "news_fuel": "Fuel",
    "news_demand": "Demand and residual load",
}
CLOCK = {"D1_1800": "D1 · previous day 18:00 Berlin", "H60": "H60 · rolling 60 minutes"}


def read(name):
    return pd.read_csv(PUBLIC / f"{name}.csv")


def finish(fig, filename):
    OUT.mkdir(parents=True, exist_ok=True)
    vector = OUT / f"{filename}.svg"
    fig.savefig(vector, metadata={"Date": None}, bbox_inches="tight")
    lines = vector.read_text(encoding="utf-8").splitlines()
    vector.write_text(
        "\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8", newline="\n"
    )
    fig.savefig(OUT / f"{filename}.png", dpi=210, bbox_inches="tight")
    plt.close(fig)


def heatmap():
    cases = read("event-scores").pivot(index=["mode", "strategy"], columns="case", values="mae")
    relevant = [
        "compact",
        "factual",
        "detailed",
        "revision",
        "uncertainty",
        "economic",
        "direction",
        "paraphrase",
        "weather_news",
        "analogue_text",
        "analogue_numeric",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.1, 6), layout="constrained")
    grids = [cases.loc[mode].loc[relevant].subtract(cases.loc[(mode, "S0")]) for mode in CLOCK]
    bound = max(float(abs(g).to_numpy().max()) for g in grids) * 1.01
    for ax, title, values in zip(axes, CLOCK.values(), grids, strict=True):
        image = ax.imshow(values, cmap="RdBu_r", norm=TwoSlopeNorm(0, -bound, bound), aspect="auto")
        ax.set_xticks(np.arange(len(values.columns)), values.columns)
        ax.set_yticks(np.arange(len(relevant)), [STYLE[s] for s in relevant])
        ax.set_title(title, loc="left")
        for i, j in np.ndindex(values.shape):
            value = values.iloc[i, j]
            ink = "white" if abs(value) > bound * 0.62 else "#182826"
            ax.text(j, i, f"{value:+.0f}", ha="center", va="center", color=ink, fontsize=8)
    fig.colorbar(image, ax=axes, shrink=0.81, label="Δ MAE versus native no text (€/MWh)")
    fig.suptitle("Text steering varies by event and forecast clock", fontweight="bold")
    finish(fig, "event-strategy-heatmap")


def forest():
    table = read("paired").query("cohort == 'all'")
    order = table[table["mode"].eq("D1_1800")].strategy.to_list()
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.2), layout="constrained", sharey=True)
    for ax, (mode, title), color in zip(axes, CLOCK.items(), [GREEN, BLUE], strict=True):
        local = table[table["mode"].eq(mode)].set_index("strategy").loc[order]
        x = local.equal_day_delta.to_numpy()
        y = np.arange(len(order))
        ax.hlines(y, local.ci_low, local.ci_high, color=color, alpha=0.68, linewidth=1.5)
        ax.scatter(x, y, color=color, zorder=5, s=29)
        ax.axvline(0, color="#565e57", linestyle="--", linewidth=1)
        ax.set_yticks(
            y, [f"{STYLE[a]} vs {STYLE[b]}" for a, b in zip(order, local.reference, strict=True)]
        )
        ax.set_xlabel("Equal-day Δ MAE (€/MWh)")
        ax.set_title(title, loc="left")
        ax.grid(axis="x", alpha=0.2)
    axes[0].invert_yaxis()
    fig.suptitle("Matched contrasts with 95% event-day bootstrap intervals", fontweight="bold")
    finish(fig, "paired-contrasts")


def sensitivity():
    table = read("hourly-errors")
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.7), layout="constrained", sharex=True)
    for row, (mode, title) in zip(axes, CLOCK.items(), strict=True):
        sub = table[table["mode"].eq(mode)].pivot(index="hour", columns="strategy", values="bias")
        left, right = row
        left.set_title(title + " · instruction", loc="left")
        right.set_title(title + " · phrasing", loc="left")
        for ax, series in [
            (
                left,
                [
                    ("strong_up", "Strong upward", RUST),
                    ("strong_down", "Strong downward", BLUE),
                    ("unlocated_up", "Upward, location removed", PURPLE),
                ],
            ),
            (
                right,
                [
                    ("paraphrase", "Equivalent paraphrase", BLUE),
                    ("long", "Longer equivalent facts", GREEN),
                    ("repeated", "Identical facts repeated", RUST),
                ],
            ),
        ]:
            for arm, legend, color in series:
                ax.plot(sub.index, sub[arm] - sub.factual, label=legend, color=color, lw=1.7)
            if ax is left:
                ax.axvspan(12, 16, color="#b4bfc0", alpha=0.24)
            ax.axhline(0, color="#565e57", linewidth=0.7)
            ax.grid(axis="y", alpha=0.18)
            ax.legend(frameon=False, fontsize=8)
            ax.set_ylabel("Mean forecast change (€/MWh)")
            ax.set_xticks([0, 4, 8, 12, 16, 20, 23])
    for ax in axes[-1]:
        ax.set_xlabel("Delivery hour, Europe/Berlin")
    fig.suptitle(
        "Forecast shifts from wording and hypothetical directional instructions", fontweight="bold"
    )
    finish(fig, "narrative-sensitivity")


def news():
    table = read("news").query("subset == 'events_with_news'")
    ordered = table[table["mode"].eq("D1_1800")].strategy.to_list()
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.7), layout="constrained", sharey=True)
    for ax, (mode, title), color in zip(axes, CLOCK.items(), [GREEN, BLUE], strict=True):
        sub = table[table["mode"].eq(mode)].set_index("strategy").reindex(ordered)
        y = np.arange(len(sub))
        ax.hlines(y, sub.ci_low, sub.ci_high, color=color)
        ax.scatter(sub.equal_day_delta, y, color=color, s=28)
        for yi, row in enumerate(sub.itertuples()):
            ax.annotate(
                f"{row.days}d, {row.n} qh",
                (row.equal_day_delta, yi),
                xytext=(3, 5),
                textcoords="offset points",
                fontsize=8,
                color=color,
            )
        ax.set_yticks(y, [STYLE[k] for k in ordered])
        ax.axvline(0, linestyle="--", lw=0.9, color="#565e57")
        ax.grid(axis="x", alpha=0.18)
        ax.set_xlabel("Equal-day Δ MAE (€/MWh)")
        ax.set_title(title, loc="left")
        ax.margins(x=0.22)
    axes[0].invert_yaxis()
    fig.suptitle(
        "Incremental news contrasts on days with eligible category facts", fontweight="bold"
    )
    finish(fig, "news-incremental-value")


if __name__ == "__main__":
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#273835",
            "text.color": "#273835",
            "figure.facecolor": "white",
            "svg.hashsalt": "energy-tsfm-r-ecs10",
        }
    )
    heatmap()
    forest()
    sensitivity()
    news()
