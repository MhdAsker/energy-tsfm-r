"""Score and plot the frozen Phase 2 outputs. Optional prior-study predictions are read-only."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from phase2_diagnostics import save_fig
from run_phase2 import ROOT, save_frame

from energy_tsfm_r.evaluation.phase2 import QCOLS, Q, holm, paired_loss, scores

PAIRS = [
    (model, baseline)
    for model in ("E06", "E07", "E08", "E09", "E10", "E11", "E17")
    for baseline in ("E02", "E04", "E05")
] + [("E07", "E06"), ("E08", "E07"), ("E10", "E09"), ("E11", "E10"), ("E05", "E04")]


def previous(path: Path, reference: pd.DataFrame) -> pd.DataFrame:
    columns = {
        "forecast_issued_at": "issue",
        "delivery_start": "delivery",
        "actual_price": "actual_prior",
        "day_ahead_price_eur_mwh": "anchor_prior",
        "M12": "prior_m12",
        "Retrained_adaptive": "prior_adaptive",
    }
    data = pd.read_parquet(path, columns=list(columns)).rename(columns=columns)
    sample = reference.merge(data, on=["issue", "delivery"], validate="one_to_one")
    if not np.allclose(sample.actual, sample.actual_prior):
        raise ValueError("predecessor forecasts have inconsistent targets")
    sample = sample[np.isclose(sample.auction, sample.anchor_prior)]
    return pd.concat(
        [
            sample.assign(
                experiment=name,
                model=field,
                configuration=field,
                point=sample[field],
                inference_seconds=np.nan,
                context=np.nan,
            )
            for name, field in [("P7-M12", "prior_m12"), ("P7-adaptive", "prior_adaptive")]
        ],
        ignore_index=True,
    )


def validation_tables(config_hash, scale):
    results = []
    for file in sorted((ROOT / "select").glob(f"*-{config_hash[:8]}/forecasts.parquet")):
        frame = pd.read_parquet(file)
        cfg = json.loads(file.with_name("config.json").read_text())
        results.append(
            {
                "experiment": cfg["experiment"],
                "features": cfg["features"],
                "context": cfg["context"],
                "parameter": cfg["parameter"],
                **scores(frame, scale),
            }
        )
    table = pd.DataFrame(results)
    table.to_csv(ROOT / "validation.csv", index=False)
    return table


def main(prior_path: Path | None) -> None:
    frozen = json.loads((ROOT / "frozen.json").read_text())
    config_hash = frozen["config_sha256"]
    panel = pd.read_parquet("data/processed/market_panel.parquet")
    scale = (
        panel.loc[panel.target_observed_at < "2025-01-01", "actual_price"].diff(672).abs().mean()
    )
    files = sorted((ROOT / "evaluation").glob(f"*-{config_hash[:8]}/forecasts.parquet"))
    if not files:
        raise RuntimeError("no finished evaluation runs")
    selection = validation_tables(config_hash, scale)
    frames, compute = [], []
    for path in files:
        frame = pd.read_parquet(path)
        frames.append(frame)
        record = json.loads(path.with_name("execution.json").read_text())
        compute.append(
            {
                "experiment": frame.experiment.iat[0],
                "lead": frame.lead_minutes.iat[0],
                "context": frame.context.iat[0],
                **record,
            }
        )
    data = pd.concat(frames, ignore_index=True)
    primary = data[data.lead_minutes == 60].copy()
    if prior_path:
        data = pd.concat([data, previous(prior_path, primary[primary.experiment == "E02"])])
        (ROOT / "predecessor-provenance.json").write_text(
            json.dumps(
                {
                    "file_name": prior_path.name,
                    "sha256": hashlib.sha256(prior_path.read_bytes()).hexdigest(),
                    "source": "adaptive_switching Phase 7 study archive",
                    "matched_rows": int(data.experiment.eq("P7-M12").sum()),
                    "forecast_columns": ["M12", "Retrained_adaptive"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    save_frame(ROOT / "all-forecasts.parquet", data)
    model_scores = pd.DataFrame(
        [
            {"lead": lead, "experiment": key, **scores(frame, scale)}
            for (lead, key), frame in data.groupby(["lead_minutes", "experiment"])
        ]
    )
    model_scores.to_csv(ROOT / "scores.csv", index=False)
    telemetry = pd.DataFrame(compute)
    telemetry.to_csv(ROOT / "compute.csv", index=False)
    group = dict(iter(primary.groupby("experiment")))
    comparisons = pd.DataFrame(
        [
            {"a": a, "b": b, **paired_loss(group[a], group[b])}
            for a, b in PAIRS
            if a in group and b in group
        ]
    )
    if not comparisons.empty:
        comparisons["p_holm"] = holm(comparisons.p)
        comparisons.to_csv(ROOT / "paired.csv", index=False)

    train = panel[panel.target_observed_at < "2025-01-01"]
    low, high = train.actual_price.quantile([0.01, 0.99])
    vol_cut = train.actual_price.rolling(96).std().quantile(0.9)
    wind_cut = train.wind_speed_ms.quantile(0.9)
    masks = {
        "negative realized": primary.actual < 0,
        "upper 1% realized": primary.actual >= high,
        "lower 1% realized": primary.actual <= low,
        "high trailing volatility": primary.volatility >= vol_cut,
        "high forecast wind speed": primary.wind_speed >= wind_cut,
        "negative day-ahead": primary.auction < 0,
    }
    regimes = pd.DataFrame(
        [
            {"regime": name, "experiment": key, **scores(frame, scale)}
            for name, mask in masks.items()
            for key, frame in primary.loc[mask].groupby("experiment")
        ]
    )
    regimes.to_csv(ROOT / "regimes.csv", index=False)
    tail = {}
    for name, subset in [
        ("largest_error", primary),
        ("low_error_during_spike", primary[primary.actual >= high]),
    ]:
        if subset.empty:
            continue
        x = subset[subset.experiment.isin(["E08", "E11"])].copy()
        if not x.empty:
            ae = (x.point - x.actual).abs()
            row = x.loc[ae.idxmax() if name == "largest_error" else ae.idxmin()]
            tail[name] = {
                k: str(row[k]) for k in ("delivery", "experiment", "point", "actual", "auction")
            }
    (ROOT / "examples.json").write_text(json.dumps(tail, indent=2), encoding="utf-8")
    plot(primary, model_scores, regimes, selection, telemetry)
    print(model_scores.query("lead == 60").sort_values("mae").to_string(index=False), flush=True)


def plot(primary, model_scores, regimes, selection, compute) -> None:
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    main = model_scores.query("lead == 60").sort_values("mae")
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
    for ax, metric in zip(axes, ("mae", "rmse"), strict=True):
        ax.barh(main.experiment, main[metric], color="#32658b")
        ax.set(xlabel=f"{metric.upper()} (EUR/MWh)")
    axes[0].invert_yaxis()
    save_fig(fig, "accuracy")

    fig, ax = plt.subplots(figsize=(7, 4))
    for key in ["E02", "E05", "E08", "E11", "chronos3-selected"]:
        part = model_scores[model_scores.experiment == key].sort_values("lead")
        ax.plot(part.lead, part.mae, marker="o", label=key)
    ax.set(
        title="Operational leads on separately sampled cohorts",
        xlabel="Issuance-to-delivery lead (minutes)",
        ylabel="MAE (EUR/MWh)",
        xticks=[15, 30, 60, 120],
    )
    ax.legend(ncol=2)
    save_fig(fig, "lead-sensitivity")

    ids = ["E02", "E04", "E05", "E06", "E07", "E08", "E09", "E10", "E11", "E17"]
    keep = primary[primary.experiment.isin(ids)].copy()
    keep["month"] = keep.issue.dt.tz_localize(None).dt.to_period("M").astype(str)
    keep["ae"] = (keep.actual - keep.point).abs()
    keep["error"] = keep.point - keep.actual
    fig, ax = plt.subplots(figsize=(10, 4))
    for key in ["E02", "E05", "E08", "E11"]:
        values = keep[keep.experiment == key].groupby("month").ae.mean()
        ax.plot(values.index, values, marker=".", label=key)
    ax.set(ylabel="Monthly MAE (EUR/MWh)")
    ax.tick_params(axis="x", labelrotation=45)
    ax.legend(ncol=4)
    save_fig(fig, "monthly")

    fig, ax = plt.subplots(figsize=(7, 4))
    for key in ["E02", "E05", "E08", "E11"]:
        errors = keep.loc[keep.experiment == key, "error"].sort_values()
        ax.plot(errors, np.linspace(0, 1, len(errors)), label=key)
    ax.set(
        xlabel="Forecast error (EUR/MWh)",
        ylabel="Empirical cumulative probability",
        xlim=(-220, 220),
    )
    ax.legend()
    save_fig(fig, "error-distributions")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([0, 1], [0, 1], linestyle="--", color="0.6")
    for row in main[main.experiment.isin(["E06", "E07", "E08", "E09", "E10", "E11"])].itertuples(
        index=False, name=None
    ):
        metrics = dict(zip(main.columns, row, strict=True))
        ax.plot(
            Q,
            [metrics.get(f"cal_{q:g}", np.nan) for q in Q],
            marker=".",
            label=metrics["experiment"],
        )
    ax.set(xlabel="Nominal quantile", ylabel="Fraction realized at or below quantile")
    ax.legend(ncol=2)
    save_fig(fig, "calibration")

    best = keep[(keep.experiment == "E11")].sort_values("delivery")
    best = best[best.delivery.dt.month == 6]
    if not best.empty and set(QCOLS).issubset(best):
        fig, ax = plt.subplots(figsize=(10, 4))
        for lo, hi, alpha in [
            ("q0.05", "q0.95", 0.15),
            ("q0.1", "q0.9", 0.2),
            ("q0.25", "q0.75", 0.25),
        ]:
            ax.fill_between(best.delivery, best[lo], best[hi], alpha=alpha, color="#32658b")
        ax.plot(best.delivery, best.point, color="#32658b", marker=".", label="E11 median")
        ax.scatter(best.delivery, best.actual, color="black", s=10, label="Realized ID-AEP")
        ax.scatter(best.delivery, best.auction, color="#c34e24", s=10, label="Day-ahead")
        ax.set(title="Separate rolling forecasts at sampled June deliveries", ylabel="EUR/MWh")
        ax.legend()
        save_fig(fig, "forecast-fan")

    fig, ax = plt.subplots(figsize=(7, 4))
    for key, part in selection[selection.experiment.isin(["E06", "E09", "E17"])].groupby(
        "experiment"
    ):
        ax.plot(
            part.sort_values("context").context, part.sort_values("context").mae, "o-", label=key
        )
    ax.set(xscale="log", xlabel="Context (quarter-hours)", ylabel="2025 validation MAE (EUR/MWh)")
    ax.legend()
    save_fig(fig, "context-sensitivity")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ct = compute.query("lead == 60").merge(main, on="experiment").dropna(subset=["parameters"])
    for ax, x, label in zip(
        axes,
        ["mean_inference_ms", "parameters"],
        ["Batch time per forecast (ms)", "Parameters"],
        strict=True,
    ):
        for row in ct.itertuples():
            ax.scatter(getattr(row, x), row.mae)
            ax.annotate(
                row.experiment,
                (getattr(row, x), row.mae),
                xytext=(3, 3),
                textcoords="offset points",
            )
        ax.set(xscale="log", xlabel=label, ylabel="MAE (EUR/MWh)")
    save_fig(fig, "accuracy-compute")

    groups = regimes[regimes.experiment.isin(["E02", "E05", "E08", "E11"])]
    if not groups.empty:
        fig, ax = plt.subplots(figsize=(10, 4))
        groups.pivot(index="regime", columns="experiment", values="mae").plot.bar(ax=ax, rot=25)
        ax.set(ylabel="MAE (EUR/MWh)", xlabel="")
        save_fig(fig, "market-conditions")
    diagrams = (
        main.set_index("experiment")
        .reindex(["E07", "E08", "E10", "E11", "E04", "E05"])
        .mae.to_numpy()
        .reshape(-1, 2)
    )
    fig, ax = plt.subplots(figsize=(6, 4))
    pd.DataFrame(
        diagrams, index=["Chronos-2", "Chronos-3 Mini", "XGBoost"], columns=["Direct", "Spread"]
    ).plot.bar(ax=ax, rot=0)
    ax.set(ylabel="MAE (EUR/MWh)", xlabel="")
    save_fig(fig, "direct-spread")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-study", type=Path)
    args = parser.parse_args()
    main(args.prior_study)
