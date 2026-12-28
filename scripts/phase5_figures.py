"""Publication-ready panels from the actual Phase 5 historical replay."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path("artifacts/phase5")
FIG = Path("reports/figures/phase5")
EXPERTS = ("da", "a06", "retrieval", "fundamental")
COLORS = ("#355070", "#6d597a", "#b56576", "#2a9d8f")
RULES = (
    "wind_surplus",
    "solar_surplus",
    "renewable_ramp",
    "volatility",
    "negative_risk",
    "structural_shift",
    "balanced",
)


def labeled_dates(axis):
    locator = mdates.AutoDateLocator(minticks=3, maxticks=8)
    axis.xaxis.set_major_locator(locator)
    axis.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def trajectories(ax, panel, title):
    ax.fill_between(
        panel.issue,
        panel["G14_q0.05"],
        panel["G14_q0.95"],
        color="#829CBD",
        alpha=0.20,
        label="Adaptive 90% interval",
    )
    for arm, color in zip(EXPERTS, COLORS, strict=True):
        ax.plot(
            panel.issue,
            panel[f"forecast_{arm}"],
            color=color,
            lw=1.0,
            alpha=0.75,
            label=arm.replace("_", " "),
        )
    ax.plot(panel.issue, panel.G14_point, color="#e17841", lw=1.6, label="Adaptive G14")
    ax.plot(panel.issue, panel.actual, c="#1d2534", lw=1.1, ls="--", label="Realized ID-AEP")
    ax.set(title=title, ylabel="EUR/MWh")
    labeled_dates(ax)


def weights(ax, panel, title):
    labels = [x.replace("_", " ") for x in EXPERTS]
    ax.stackplot(
        panel.issue, *(panel[f"G14_weight_{x}"] for x in EXPERTS), colors=COLORS, labels=labels
    )
    ax.set(title=title, ylim=(0, 1), ylabel="Expert weight")
    labeled_dates(ax)


def overview(panel, scores):
    fig, grid = plt.subplots(2, 2, layout="constrained", figsize=(14, 8))
    month = panel[panel.issue.dt.month.eq(11)]
    trajectories(grid[0, 0], month, "November 2026 forecast replay")
    grid[0, 0].legend(frameon=False, fontsize=8, ncol=3)
    sampled = (
        panel.set_index("issue")[[f"G14_weight_{x}" for x in EXPERTS]]
        .resample("1D")
        .mean()
        .reset_index()
    )
    weights(grid[1, 0], sampled, "Daily mean adaptive weights")
    grid[1, 0].legend(frameon=False, fontsize=8, ncol=4, loc="upper center")
    arms = ["G00", "G03", "G04", "G06", "G07", "G08", "G10", "G14", "G15", "G18_oracle"]
    label = dict(
        zip(
            arms,
            [
                "Auction",
                "A06",
                "Fixed retrieval",
                "Equal weights",
                "Static optimized",
                "Error-only",
                "Regime-only",
                "Full adaptive",
                "Hard selection",
                "Ex-post oracle",
            ],
            strict=True,
        )
    )
    for i, sample in enumerate(("matched", "probe")):
        current = scores.query("sample == @sample").set_index("experiment").loc[arms]
        grid[0, 1].barh(
            np.arange(len(arms)) + i * 0.35,
            current.mae,
            height=0.34,
            label=sample,
            color=COLORS[i],
            alpha=0.88,
        )
    grid[0, 1].set_yticks(np.arange(len(arms)) + 0.15, [label[x] for x in arms])
    grid[0, 1].invert_yaxis()
    grid[0, 1].set(xlabel="MAE (EUR/MWh)", title="Adaptive, static and retrospective oracle")
    grid[0, 1].legend(frameon=False)
    source = panel.set_index("issue")[[f"regime_{x}" for x in RULES]].resample("7D").mean()
    image = grid[1, 1].imshow(source.to_numpy().T, vmin=0, vmax=1, aspect="auto", cmap="cividis")
    grid[1, 1].set_yticks(np.arange(len(RULES)), [r.replace("_", " ") for r in RULES])
    ticks = np.arange(0, len(source), 8)
    grid[1, 1].set_xticks(ticks, source.index[ticks].strftime("%b"))
    grid[1, 1].set_title("Weekly mean economic regime relevance")
    fig.colorbar(image, ax=grid[1, 1], fraction=0.06, label="Relevance")
    fig.savefig(FIG / "forecast-and-regime-summary.png", dpi=170)
    plt.close(fig)


def adaptation(panel, forecasts):
    fig, grid = plt.subplots(2, 2, figsize=(14, 8), layout="constrained")
    observed = panel.set_index("issue")
    daily = observed[["G14_weight_retrieval", "G16_weight_retrieval"]].resample("D").mean()
    grid[0, 0].plot(daily.index, daily.iloc[:, 0], label="G14", color="#6d597a")
    grid[0, 0].plot(
        daily.index, daily.iloc[:, 1], label="G16 drift policy", color="#e17841", alpha=0.7
    )
    events = observed[observed.alarm_error | observed.alarm_retrieval]
    grid[0, 0].scatter(
        events.index,
        np.zeros(len(events)),
        c="#da824d",
        marker="|",
        alpha=0.7,
        label="Error or retrieval alarm",
    )
    grid[0, 0].set(
        title="Retrieval activation and drift alarms", ylabel="Daily mean weight", ylim=(-0.03, 1)
    )
    grid[0, 0].legend(frameon=False, fontsize=8)
    labeled_dates(grid[0, 0])
    part = forecasts.query("sample == 'matched' and experiment == 'G03'")
    sel = panel[panel.episode_id.isin(part.episode_id)]
    gain = (sel.forecast_a06 - sel.actual).abs() - (sel.forecast_retrieval - sel.actual).abs()
    scatter = grid[0, 1].scatter(
        sel.nearest_distance,
        gain,
        c=sel.G14_weight_retrieval,
        cmap="viridis",
        vmin=0,
        vmax=1,
        s=22,
        alpha=0.8,
    )
    grid[0, 1].axhline(0, color="#9b9ba8", lw=1)
    grid[0, 1].set(
        xlabel="Nearest analogue distance",
        ylabel="Analogue AE gain over A06",
        title="Retrieval confidence and realized usefulness",
    )
    fig.colorbar(scatter, ax=grid[0, 1], label="Adaptive retrieval weight")
    events = pd.read_csv(ROOT / "transition-delays.csv")
    arms = ["G08", "G13", "G14", "G15", "G16"]
    elements = [events[events.experiment == arm].delay_hours.dropna() for arm in arms]
    grid[1, 0].boxplot(elements, tick_labels=arms, showfliers=False)
    grid[1, 0].set(
        title="Delay after stable regime transitions", ylabel="Hours among responding transitions"
    )
    for i, arm in enumerate(arms):
        detail = events[events.experiment == arm]
        grid[1, 0].text(
            i + 1,
            0.95,
            f"{detail.delay_hours.notna().mean():.0%}",
            transform=grid[1, 0].get_xaxis_transform(),
            ha="center",
            fontsize=8,
        )
    detail = pd.read_csv(ROOT / "monthly-regimes.csv")
    detail["gain"] = detail.static_mae - detail.adaptive_mae
    table = detail[detail.regime.isin(RULES)].pivot(index="regime", columns="month", values="gain")
    if table.size:
        limit = max(1, np.nanquantile(np.abs(table.to_numpy()), 0.90))
        heat = grid[1, 1].imshow(
            table.to_numpy(), vmin=-limit, vmax=limit, cmap="RdBu", aspect="auto"
        )
        grid[1, 1].set_yticks(
            np.arange(len(table.index)), [x.replace("_", " ") for x in table.index]
        )
        grid[1, 1].set_xticks(np.arange(len(table.columns)), [x[5:] for x in table.columns])
        grid[1, 1].set(title="Monthly regime improvement over static weights", xlabel="2026 month")
        fig.colorbar(heat, ax=grid[1, 1], label="MAE gain (EUR/MWh)")
    fig.savefig(FIG / "drift-and-adaptation.png", dpi=170)
    plt.close(fig)


def accuracy(scores):
    fig, grid = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
    display = scores.query("sample == 'matched'").set_index("experiment")
    center = display.loc["G14", "mae"]
    remove = display[display.index.str.startswith("no_")].sort_values("mae")
    difference = remove.mae - center
    grid[0].barh(
        [name[3:].replace("_", " ") for name in remove.index],
        difference,
        color=np.where(difference < 0, "#2a9d8f", "#b56576"),
    )
    grid[0].axvline(0, color="#333333", lw=0.9)
    grid[0].set(title="Component ablations vs. full adaptive", xlabel="MAE change (EUR/MWh)")
    times = pd.read_csv(ROOT / "training-timings.csv").groupby("arm").parameters.last()
    points = {"G00": 0, "G04": 0, "G07": 5, **times.to_dict()}
    for arm in ["G00", "G04", "G07", "G09", "G10", "G12", "G13", "G14"]:
        count = points[arm]
        grid[1].scatter(count + 1, display.loc[arm, "mae"], color="#355070")
        grid[1].annotate(
            arm,
            (count + 1, display.loc[arm, "mae"]),
            xytext=(5, 2),
            textcoords="offset points",
            fontsize=8,
        )
    grid[1].set(
        xscale="log",
        xlabel="Additional fusion parameters + 1",
        ylabel="MAE (EUR/MWh)",
        title="Forecast error and fusion complexity",
    )
    fig.savefig(FIG / "ablation-and-complexity.png", dpi=170)
    plt.close(fig)


def cases(panel, forecasts):
    matched = forecasts.query("sample == 'matched' and experiment in ('G14', 'G04')")
    point = matched.pivot(index="episode_id", columns="experiment", values="point")
    observed = matched[matched.experiment == "G14"].set_index("episode_id").actual
    gain = ((point.G04 - observed).abs() - (point.G14 - observed).abs()).sort_values()
    selected = panel[panel.episode_id.isin([gain.index[0], gain.index[-1]])]
    for row in selected.itertuples():
        scope = panel[
            panel.issue.between(row.issue - pd.Timedelta(days=2), row.issue + pd.Timedelta(days=2))
        ]
        f, axes = plt.subplots(2, 1, figsize=(12, 6), layout="constrained", sharex=True)
        trajectories(
            axes[0],
            scope,
            f"{row.issue:%Y-%m-%d %H:%M} UTC, absolute error gain {gain[row.episode_id]:+.1f}",
        )
        weights(axes[1], scope, "Issue-time adaptive weights")
        for ax in axes:
            ax.axvline(row.issue, color="#e17841", lw=0.9, ls=":")
        axes[0].legend(frameon=False, ncol=4, fontsize=8)
        f.savefig(FIG / f"case-{row.episode_id}.png", dpi=165)
        plt.close(f)
    selected.assign(gain_vs_fixed=selected.episode_id.map(gain)).to_csv(
        ROOT / "adaptation-cases.csv", index=False
    )


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    replay = pd.read_parquet(ROOT / "replay-issues.parquet")
    released = pd.read_parquet(ROOT / "replay-target-releases.parquet")
    panel = replay.merge(released[["episode_id", "actual"]], on="episode_id", validate="one_to_one")
    forecasts = pd.read_parquet(ROOT / "forecasts.parquet")
    score = pd.read_csv(ROOT / "scores.csv")
    overview(panel, score)
    adaptation(panel, forecasts)
    accuracy(score)
    cases(panel, forecasts)
    model = json.loads((ROOT / "frozen.json").read_text())["validation_champion"]
    print(f"Figures saved to {FIG}. Validation champion {model}.")


if __name__ == "__main__":
    main()
