"""Publication figures from the synthetic, offline and empirical Phase 6 ledgers."""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from phase6_native import ROOT

matplotlib.use("Agg")

FIGURES = Path("reports/figures/phase6")
BLUE, ORANGE, GREY = "#245a81", "#bf5a38", "#596875"
LABELS = {
    "S0": "Native no text",
    "phase5b": "Phase 5B revision text",
    "compact": "Compact weather numbers",
    "factual": "Strictly factual",
    "temporal": "Temporal",
    "economic": "Economic",
    "directional": "Directional",
    "uncertainty": "Uncertainty aware",
    "briefing": "Structured briefing",
    "vocabulary": "Supported vocabulary",
    "constrained": "Economic abstention",
    "analogue": "Selected analogue text",
    "analogue_original": "Original analogue text",
    "llm": "Local LLM",
    "adapted_correction": "Text correction to A06",
    "vocab_duration": "Supported duration",
}


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.png", dpi=190, bbox_inches="tight")
    plt.close(fig)


def synthetic():
    data = pd.read_parquet(ROOT / "synthetic" / "forecast-trajectories.parquet")
    themes = ("temporary_shift", "downward_trend", "short_spike", "seasonal_change")
    fig, grid = plt.subplots(2, 2, figsize=(9, 6), layout="constrained", sharex=True)
    for name, ax in zip(themes, grid.flat, strict=True):
        x = data[(data.mechanism == name) & data.item_id.str.endswith("-0")]
        for mode, color, line in (
            ("no_text", GREY, ":"),
            ("correct", BLUE, "-"),
            ("incorrect", ORANGE, "--"),
            ("shifted", "#668855", "-."),
        ):
            trace = x[x["mode"].eq(mode)]
            ax.plot(
                trace.step,
                trace["q0.5"],
                label=mode.replace("_", " "),
                color=color,
                linestyle=line,
                lw=1.6,
            )
        ref = x[x["mode"].eq("no_text")]
        ax.plot(
            ref.step,
            ref.synthetic_actual,
            color="#161616",
            alpha=0.65,
            lw=1.3,
            label="synthetic realization",
        )
        ax.axvline(12, ls=":", lw=0.9, color="grey")
        ax.set_title(name.replace("_", " ").capitalize())
        ax.grid(alpha=0.16)
    grid[0, 0].legend(frameon=False, fontsize=8)
    fig.supxlabel("Forecast step")
    fig.supylabel("Synthetic target")
    save(fig, "synthetic-mechanisms")


def strategies(scores, pairs):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained")
    names = [
        "S0",
        "compact",
        "factual",
        "temporal",
        "phase5b",
        "economic",
        "directional",
        "uncertainty",
        "analogue_original",
        "briefing",
    ]
    validation = scores.query("partition == 'validation' and cohort == 'representative'")
    selection = validation.set_index("arm").reindex(names)
    axes[0].barh(
        [LABELS[k] for k in names],
        selection.mae,
        color=[GREY if n == "S0" else BLUE for n in names],
    )
    axes[0].invert_yaxis()
    axes[0].set(title="Narrative strategies, 2025 validation", xlabel="MAE (€/MWh)")
    contrasts = pairs.query(
        "partition == 'evaluation' and cohort == 'representative' "
        "and comparison_family == 'primary'"
    ).reset_index(drop=True)
    for i, row in contrasts.iterrows():
        axes[1].hlines(i, row.lo_7d, row.hi_7d, color=BLUE, lw=2)
        axes[1].scatter(row.delta_mae, i, color=BLUE)
    labels = [
        f"{LABELS.get(r.arm, r.arm)} vs {r.reference} (n={r.n})" for r in contrasts.itertuples()
    ]
    axes[1].set_yticks(range(len(labels)), labels)
    axes[1].axvline(0, color=GREY, linestyle=":")
    axes[1].invert_yaxis()
    axes[1].set(title="Locked retrospective comparisons", xlabel="Change in MAE (€/MWh)")
    for ax in axes:
        ax.grid(axis="x", alpha=0.18)
    save(fig, "narrative-and-translator-strategies")


def robustness():
    data = pd.read_parquet(ROOT / "offline-scoring.parquet")
    shift = data.pivot(index="episode_id", columns="arm", values="point")
    shift = shift.sub(shift.diagnostic_S0, axis=0)
    panels = [
        ["irrelevant", "mismatched", "wrong_magnitude", "duplicate", "definitive"],
        ["supported_reference", "reversed", "shifted", "contradictory", "multiple"],
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), layout="constrained")
    for ax, names, title in zip(
        axes[:2], panels, ("Linguistic stress", "Timing and agreement"), strict=True
    ):
        parts = [shift[k].dropna() for k in names]
        ax.boxplot(
            parts,
            tick_labels=[k.replace("_", " ") for k in names],
            patch_artist=True,
            boxprops={"facecolor": "#d3e2ed"},
        )
        ax.tick_params(axis="x", labelrotation=35)
        ax.axhline(0, color=GREY, ls=":")
        ax.set(title=title, ylabel="Forecast change (€/MWh)")
    paraphrase = pd.read_parquet(ROOT / "paraphrase-sensitivity.parquet")
    values = paraphrase.population_std.sort_values().to_numpy()
    axes[2].bar(np.arange(1, len(values) + 1), values, color=ORANGE)
    axes[2].set(
        title="Equivalent paraphrases",
        xlabel="Matched issue, ranked",
        ylabel="Forecast standard deviation (€/MWh)",
    )
    save(fig, "linguistic-robustness")


def efficiency():
    table = pd.read_csv(ROOT / "text-efficiency.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), layout="constrained")
    for design, color, label in (
        ("same_facts", BLUE, "Same facts"),
        ("add_facts", ORANGE, "Additional facts"),
    ):
        part = table[table.design.eq(design)].sort_values("budget")
        axes[0].plot(part.token_count, part.mae, marker="o", color=color, label=label)
        axes[1].plot(part.added_seconds, part.mae, marker="o", color=color, label=label)
    axes[0].set(xlabel="Mean tokenizer tokens", ylabel="Matched MAE (€/MWh)")
    axes[1].set(xlabel="Added seconds per forecast", ylabel="Matched MAE (€/MWh)")
    axes[0].legend(frameon=False)
    save(fig, "text-efficiency")


def cases():
    curves = pd.read_parquet(ROOT / "dashboard-trajectories.parquet")
    identifiers = pd.read_parquet(ROOT / "dashboard-curves" / "retrospective-case-ids.parquet")
    scored = pd.read_parquet(ROOT / "empirical-scoring.parquet")
    native = scored.query(
        "partition == 'evaluation' and arm in ['directional','vocabulary','analogue']"
    )
    fig, panels = plt.subplots(1, 3, figsize=(13.5, 4), layout="constrained")
    for ax, case in zip(panels[:2], identifiers.itertuples(), strict=False):
        row = scored[(scored.arm == "directional") & scored.episode_id.eq(case.episode_id)].iloc[0]
        view = curves[curves.episode_id.eq(case.episode_id)]
        for arm, color, label in (("S0", GREY, "No text"), ("directional", ORANGE, "Directional")):
            group = view[view.arm.eq(arm)]
            at = (group.valid_time - group.delivery).dt.total_seconds() / 3600
            ax.plot(at, group["q0.5"], color=color, label=label, lw=1.7)
        ax.scatter(
            0, row.actual - row.auction, c="#151515", s=32, label="Released spread", zorder=4
        )
        ax.axvline(0, ls=":", color=GREY)
        ax.set(
            xlim=(-5, 4),
            title=f"{case.case.replace('_', ' ').capitalize()}\n{case.delivery:%Y-%m-%d %H:%M UTC}",
            xlabel="Hours from target quarter",
            ylabel="Forecast spread (€/MWh)",
        )
    panels[0].legend(frameon=False, fontsize=8)
    for arm, color in (("directional", ORANGE), ("vocabulary", BLUE), ("analogue", GREY)):
        group = native[native.arm.eq(arm)]
        panels[2].scatter(
            group.text_delta,
            group.incremental_usefulness,
            s=12,
            alpha=0.65,
            color=color,
            label=LABELS[arm],
        )
    panels[2].axhline(0, color=GREY, ls=":")
    panels[2].set(
        xlabel="Forecast change (€/MWh)",
        ylabel="Error improvement (€/MWh)",
        title="Forecast movement and usefulness",
    )
    panels[2].legend(frameon=False, fontsize=8)
    save(fig, "market-steering-cases")


def revision_wall(pairs, scores):
    candidates = ("verified_revision", "wind_revision", "solar_revision")
    rx = pairs[pairs.cohort.isin(candidates)].query(
        "partition == 'evaluation' and arm == 'analogue' and reference == 'B5'"
    )
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for i, row in enumerate(rx.itertuples()):
        axes[0].hlines(i, row.lo_7d, row.hi_7d, color=BLUE)
        axes[0].scatter(row.delta_mae, i, color=BLUE)
    axes[0].set_yticks(
        range(len(rx)), [f"{r.cohort.replace('_', ' ')} (n={r.n})" for r in rx.itertuples()]
    )
    axes[0].set(title="Analogue text vs numerical retrieval", xlabel="Change in MAE (€/MWh)")
    axes[0].axvline(0, color=GREY, ls=":")
    frame = pd.read_parquet(ROOT / "empirical-scoring.parquet")
    g = frame.query("partition == 'evaluation' and phase6_cohort == 'representative'")
    arms = ["S0", "vocabulary", "constrained", "compact", "uncertainty", "analogue"]
    bias = [(g.loc[g.arm.eq(k), "point"] - g.loc[g.arm.eq(k), "actual"]).dropna() for k in arms]
    axes[1].boxplot(bias, tick_labels=arms)
    axes[1].tick_params(axis="x", labelrotation=40)
    axes[1].set(title="Retrospective signed errors", ylabel="Forecast minus actual (€/MWh)")
    v = scores.query("partition == 'evaluation' and cohort == 'representative'").set_index("arm")
    for arm in arms:
        row = v.loc[arm]
        axes[2].scatter(row.forecast_seconds, row.mae, label=LABELS[arm])
    axes[2].set(title="Accuracy and latency", xlabel="Seconds per issue", ylabel="MAE (€/MWh)")
    axes[2].legend(frameon=False, fontsize=7)
    save(fig, "revision-bias-latency")


def source_statement():
    statements = pd.read_parquet(ROOT / "native-translations.parquet")
    selected = statements.query(
        "partition == 'evaluation' and arm == 'vocab_duration' and not offline"
    ).sort_values("issue")
    if selected.empty:
        return
    statement = selected.iloc[0]
    evidence = pd.read_parquet(ROOT / "weather-evidence.parquet")
    evidence = evidence.loc[evidence.episode_id.eq(statement.episode_id)].set_index("location")
    fig, panels = plt.subplots(1, 3, figsize=(11, 3.2), layout="constrained")
    wind = evidence.loc[["north_onshore", "north_sea"]]
    south = evidence.loc["south"]
    for ax, tags, ticks, new, old, ylabel in (
        (
            panels[0],
            np.arange(2),
            ["Onshore north", "North Sea"],
            wind.new_wind_speed_100m,
            wind.old_wind_speed_100m,
            "Wind at 100 m (m/s)",
        ),
        (
            panels[1],
            np.arange(1),
            ["South"],
            [south.new_shortwave_radiation],
            [south.old_shortwave_radiation],
            "Irradiance (W/m²)",
        ),
    ):
        ax.bar(tags - 0.16, old, width=0.32, color=GREY, label="Preceding archive run")
        ax.bar(tags + 0.16, new, width=0.32, color=BLUE, label="Issue-visible run")
        ax.set_xticks(tags, ticks)
        ax.set_ylabel(ylabel)
    panels[0].legend(frameon=False, fontsize=8)
    panel = panels[2]
    first, last = statement.first_step, statement.last_step
    panel.axvspan(first, last + 1, color=ORANGE, alpha=0.4, label="Native marker")
    panel.axvline(statement.target_step, color=GREY, ls=":", label="Delivery quarter")
    panel.set(
        xlim=(first - 4, last + 5),
        yticks=[],
        xlabel="Step from first unreleased quarter",
        title=f"{statement.type.replace('_', ' ').capitalize()}\n{first}–{last} inclusive",
    )
    panel.legend(frameon=False, fontsize=8)
    fig.suptitle(
        f"Source evidence and target statement, issue {statement.issue:%d %b %Y %H:%M UTC}"
    )
    save(fig, "source-evidence-and-statement")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    scores = pd.read_csv(ROOT / "scores.csv")
    pairs = pd.read_csv(ROOT / "paired.csv")
    synthetic()
    strategies(scores, pairs)
    robustness()
    efficiency()
    cases()
    revision_wall(pairs, scores)
    source_statement()


if __name__ == "__main__":
    main()
