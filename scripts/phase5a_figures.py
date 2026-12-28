"""Publication figures from the consolidated census and stratified benchmark."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path("artifacts/phase5a")
FIGURES = Path("reports/figures/phase5a")
LABELS = {
    "B0": "Day-ahead",
    "B1": "Ridge",
    "B2": "Spread XGBoost",
    "B3_F2": "Chronos F2",
    "B3_path": "Chronos cached path",
    "B4": "A06",
    "B5": "Fixed retrieval",
    "B6": "Equal weights",
    "B7": "Static optimized",
    "B8": "Delayed errors",
    "B9": "G10 regime gate",
    "B10": "Full adaptive",
    "C_relevance": "Relevance gate",
    "C_fixed_guard": "Day-ahead fallback",
    "C_a06_constant": "A06 half spread",
}
COLORS = ("#24597a", "#aa5a3f", "#489382", "#6c5578")


def overview(scores, monthly, pairs):
    fig, grid = plt.subplots(2, 2, layout="constrained", figsize=(14, 9))
    arms = [*LABELS]
    for j, sample in enumerate(("full", "f2_stratified")):
        aligned = scores[scores["sample"].eq(sample)].set_index("arm").reindex(arms[::-1])
        idx = np.arange(len(arms)) + (0.17 if j else -0.17)
        grid[0, 0].barh(
            idx,
            aligned.mae,
            height=0.32,
            color=COLORS[j],
            label="Census" if j == 0 else "Matched F2 strata",
        )
    grid[0, 0].set_yticks(range(len(arms)), [LABELS[x] for x in arms[::-1]], fontsize=8)
    grid[0, 0].set(xlabel="MAE (EUR/MWh)", title="Quarter-hour forecast performance")
    grid[0, 0].set_ylim(-0.65, len(arms) + 0.45)
    grid[0, 0].legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
    month = monthly.pivot(index="month", columns="arm", values="mae")
    display = ["B5", "B8", "B9", "B10"]
    for arm, color in zip(display, COLORS, strict=True):
        grid[0, 1].plot(
            month.index.str[-2:],
            month[arm] - month["B0"],
            marker="o",
            ms=3,
            color=color,
            label=LABELS[arm],
            lw=1.4,
        )
    grid[0, 1].axhline(0, color="#50555b", lw=0.8)
    grid[0, 1].set(
        xlabel="2026 delivery month",
        ylabel="MAE minus day-ahead",
        title="Monthly paired point effects",
    )
    grid[0, 1].legend(frameon=False, fontsize=8, ncol=2)
    p = pairs.query("sample == 'full' and comparator == 'B0'").set_index("arm")
    for j, (arm, color) in enumerate(zip(("B5", "B8", "B9", "C_fixed_guard"), COLORS, strict=True)):
        base = p.loc[arm]
        for offset, block in enumerate((3, 7, 14, 28)):
            lo, hi = base[f"lo_{block}d"], base[f"hi_{block}d"]
            grid[1, 0].plot(
                [lo, hi], [j * 5 + offset] * 2, color=color, lw=2 if block == 7 else 1, alpha=0.8
            )
            grid[1, 0].scatter(base.delta_mae, j * 5 + offset, color=color, s=15)
    grid[1, 0].set_yticks(
        np.arange(4) * 5 + 1.5, [LABELS[x] for x in ("B5", "B8", "B9", "C_fixed_guard")]
    )
    grid[1, 0].axvline(0, color="#50555b", lw=0.8)
    grid[1, 0].set(
        xlabel="MAE difference vs. day-ahead (EUR/MWh)",
        title="Paired intervals, block lengths 3 to 28 days",
    )
    selected = scores.query("sample == 'full'").set_index("arm")
    levels = [0.05, 0.10, 0.25, 0.5, 0.75, 0.9, 0.95]
    for arm, color in zip(("B0", "B4", "B5", "B9"), COLORS, strict=True):
        grid[1, 1].plot(
            levels,
            [selected.loc[arm, f"cal_{x:g}"] for x in levels],
            marker="o",
            ms=3,
            lw=1.2,
            color=color,
            label=LABELS[arm],
        )
    grid[1, 1].plot([0, 1], [0, 1], color="#50555b", ls="--", lw=0.8)
    grid[1, 1].set(
        xlabel="Nominal quantile", ylabel="Observed fraction", title="Census quantile calibration"
    )
    grid[1, 1].legend(frameon=False, fontsize=8, ncol=2)
    fig.savefig(FIGURES / "expanded-backtest.png", dpi=180)
    plt.close(fig)


def cohort_figure(pairs):
    fig, axes = plt.subplots(1, 2, layout="constrained", figsize=(14, 6))
    for ax, arm, ref, color in zip(axes, ("B5", "B9"), ("B4", "B7"), COLORS[:2], strict=True):
        data = pairs[
            (pairs.arm == arm)
            & (pairs.comparator == ref)
            & ~pairs.cohort.str.startswith("dominant_")
        ]
        data = data.sort_values("delta_mae", ascending=False)
        names = [f"{s.replace('_', ' ')} ({n:,})" for s, n in zip(data.cohort, data.n, strict=True)]
        for index, x in enumerate(data.itertuples()):
            ax.plot([x.lo_7d, x.hi_7d], [index, index], lw=1.1, color=color)
            ax.scatter(x.delta_mae, index, color=color, s=22)
        ax.axvline(0, color="#50555b", lw=0.8)
        ax.set_yticks(range(len(data)), names, fontsize=8)
        ax.set(xlabel="Paired MAE difference (EUR/MWh)", title=f"{LABELS[arm]} vs. {LABELS[ref]}")
    fig.savefig(FIGURES / "conditional-effects.png", dpi=180)
    plt.close(fig)


def sample_figure():
    df = pd.read_parquet(ROOT / "eligibility.parquet")
    dif = df[df.eligible].copy()
    fig, axes = plt.subplots(1, 2, layout="constrained", figsize=(12, 5))
    for key, label, color in zip(
        ("eligible", "primary_221", "probe_618", "phase5_3297"),
        ("Census", "221 products", "618 products", "Phase 5 archive"),
        COLORS,
        strict=True,
    ):
        part = dif[dif[key]]
        spread = np.sort((part.actual - part.auction).abs().to_numpy())
        axes[0].step(
            spread,
            np.arange(len(spread), 0, -1) / len(spread),
            where="post",
            color=color,
            label=label,
            lw=1.3,
        )
        count = part.local_hour.value_counts().reindex(range(24), fill_value=0)
        axes[1].plot(
            count.index, 100 * count / count.sum(), lw=1.1, marker=".", color=color, label=label
        )
    axes[0].set(
        xscale="symlog",
        yscale="log",
        xlabel="Absolute spread (EUR/MWh)",
        ylabel="Fraction at or above threshold",
        title="Spread tails by sample",
    )
    axes[1].set(
        xlabel="Berlin delivery hour",
        ylabel="Share of observations (%)",
        title="Time-of-day representation",
    )
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].legend(frameon=False, fontsize=8)
    fig.savefig(FIGURES / "sample-representativeness.png", dpi=180)
    plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    overview(
        pd.read_csv(ROOT / "scores.csv"),
        pd.read_csv(ROOT / "monthly-scores.csv"),
        pd.read_csv(ROOT / "paired.csv"),
    )
    cohort_figure(pd.read_csv(ROOT / "regime-paired.csv"))
    sample_figure()
    print(f"Figures saved to {FIGURES}.", flush=True)


if __name__ == "__main__":
    main()
