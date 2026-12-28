"""Score the frozen adaptation study and generate local publication figures."""

import json
from time import perf_counter

import matplotlib
import numpy as np
import pandas as pd
import torch
from phase3_data import ROOT, Corpus
from run_phase2 import json_file, save_frame
from run_phase3 import frozen_config, paired_rows

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from energy_tsfm_r.data.features.adaptation import REGIMES, regime_values, training_mask
from energy_tsfm_r.evaluation.phase2 import Q, holm, paired_loss, scores
from energy_tsfm_r.models.adaptation import PRICE_SCALE, load_head, transform
from energy_tsfm_r.training.adaptation import (
    AUCTION,
    CALENDAR,
    WEATHER_FEATURES,
    design,
    predict,
)

FIG = ROOT / "figures"
CORE = ["A00", "A01", "A02", "A03", "A04", "A05", "A06", "A07", "A08", "A10"]


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def verified_groups(frame: pd.DataFrame):
    keys = ["issue", "delivery", "lead_minutes", "actual", "auction"]
    groups = {
        name: part.sort_values("issue").reset_index(drop=True)
        for name, part in frame.groupby("experiment")
    }
    anchor = groups["A00"]
    for name, part in groups.items():
        if not part.point.notna().all():
            raise ValueError(f"{name} has missing predictions")
        pd.testing.assert_frame_equal(part[keys], anchor[keys], check_dtype=False)
    return groups


def evaluate(corpus, frozen, frame, train):
    groups = verified_groups(frame)
    scale = train.actual.diff(672).abs().mean()
    performance = pd.DataFrame([{"model": name, **scores(x, scale)} for name, x in groups.items()])
    performance.to_csv(ROOT / "metrics.csv", index=False)
    broad = pd.read_parquet(ROOT / "census.parquet")
    pd.DataFrame(
        [{"model": name, **scores(x, scale)} for name, x in verified_groups(broad).items()]
    ).to_csv(ROOT / "census.csv", index=False)
    pairs = [
        (a, b)
        for a in ("A04", "A05", "A06", "A07", "A10")
        for b in ("A00", "A01", "A03", "lightgbm", "adaptive_archive")
    ]
    pairs += [("A06", b) for b in ("A05", "A06_tabular", "A06_random", "A06_direct")] + [
        ("A10", "A06"),
        ("A08", "A02_path"),
        ("A08", "A02"),
        ("A07", "A03_path"),
    ]
    stats = pd.DataFrame(
        [
            {
                "model": a,
                "baseline": b,
                "improvement_pct": 100
                * (scores(groups[b], scale)["mae"] - scores(groups[a], scale)["mae"])
                / scores(groups[b], scale)["mae"],
                **paired_loss(groups[a], groups[b]),
            }
            for a, b in pairs
            if a in groups and b in groups
        ]
    )
    stats["p_holm"] = holm(stats.p)
    stats.to_csv(ROOT / "paired.csv", index=False)
    census_groups = verified_groups(broad)
    selected = frozen["selected"]
    other = ("A00", "A01", "ridge_archive")
    robust = pd.DataFrame(
        [
            {
                "model": model,
                "baseline": b,
                "family": "validation-selected" if model == selected else "exploratory A06",
                **paired_loss(census_groups[model], census_groups[b]),
            }
            for model in dict.fromkeys((selected, "A06"))
            for b in other
        ]
    )
    robust["p_holm"] = robust.groupby("family").p.transform(holm)
    robust.to_csv(ROOT / "census-paired.csv", index=False)

    compute = []
    for model, x in groups.items():
        if model in frozen["runs"]:
            folder = ROOT / "models" / model
            doc = json.loads((folder / "metrics.json").read_text())
            n = doc["trainable"]
            frozen_parameters = (
                46_430_990
                if doc["identity"]["recipe"]["source"] in ("latent", "random", "prior")
                or doc["identity"]["recipe"]["residual"]
                else 0
            )
            seconds, peaks = doc["fit_seconds"], doc["peak_cuda_bytes"]
            size = (folder / "head.pt").stat().st_size
        elif model == "A08":
            doc = json.loads((ROOT / "lora/final/training.json").read_text())
            n, frozen_parameters = doc["trainable"], doc["frozen"]
            seconds, peaks, size = doc["fit_seconds"], doc["peak_cuda_bytes"], doc["adapter_bytes"]
        else:
            n = 0 if model in ("A00", "A02", "A02_path", "A03", "A03_path") else None
            frozen_parameters = (
                119_477_664
                if model.startswith("A02")
                else (46_430_990 if model.startswith("A03") else 0)
            )
            seconds, peaks, size = None, None, None
        compute.append(
            {
                "model": model,
                "frozen": frozen_parameters,
                "trainable": n,
                "trainable_percent": (
                    100 * n / (n + frozen_parameters)
                    if n is not None and n + frozen_parameters
                    else None
                ),
                "fit_seconds": seconds,
                "checkpoint_bytes": size,
                "peak_cuda_bytes": peaks,
                "cached_or_native_inference_ms": pd.to_numeric(x.inference_seconds).mean() * 1000,
            }
        )
    pd.DataFrame(compute).merge(performance[["model", "mae", "wis"]]).to_csv(
        ROOT / "parameter-efficiency.csv", index=False
    )
    return groups


def interpret(corpus, rows, arrays, train):
    package = ROOT / "models/A06/head.pt"
    model, bundle = load_head(package, corpus.device)
    recipe = bundle["identity"]["recipe"]
    matrix, dim = design(rows, arrays, recipe, bundle["regime_parameters"])
    tensor = torch.from_numpy(
        transform(
            matrix,
            np.asarray(bundle["feature_mean"], np.float32),
            np.asarray(bundle["feature_std"], np.float32),
            dim,
        )
    ).to(corpus.device)
    prior = torch.as_tensor(arrays["prior"] / PRICE_SCALE, device=corpus.device)
    reference = torch.zeros_like(tensor)
    reference[:, matrix.shape[1] :] = tensor[:, matrix.shape[1] :]
    accum = torch.zeros_like(tensor)
    for step in (np.arange(32) + 0.5) / 32:
        point = (reference + float(step) * (tensor - reference)).detach().requires_grad_(True)
        center = model(point, prior)[:, 3].sum()
        accum += torch.autograd.grad(center, point)[0]
    attributions = ((tensor - reference) * accum * (PRICE_SCALE / 32)).cpu().numpy()
    names = recipe["columns"]
    groups = {
        "pretrained representation": list(range(dim)),
        "calendar": [dim + i for i, c in enumerate(names) if c in CALENDAR],
        "day-ahead and historical spreads": [dim + i for i, c in enumerate(names) if c in AUCTION],
        "forecast weather": [dim + i for i, c in enumerate(names) if c in WEATHER_FEATURES],
    }
    used = {i for ix in groups.values() for i in ix}
    groups["released market history and age"] = [i for i in range(matrix.shape[1]) if i not in used]
    started = perf_counter()
    with torch.inference_mode():
        normal = model(tensor, prior)[:, 3].cpu().numpy() * PRICE_SCALE + rows.auction
        baseline = abs(normal - rows.actual).mean()
        records = []
        index = torch.roll(torch.arange(len(rows), device=corpus.device), 7)
        for label, ix in groups.items():
            to_shuffle = ix + [matrix.shape[1] + i - dim for i in ix if i >= dim]
            alt = tensor.clone()
            alt[:, to_shuffle] = tensor[index][:, to_shuffle]
            point = model(alt, prior)[:, 3].cpu().numpy() * PRICE_SCALE + rows.auction
            records.append(
                {
                    "feature": label,
                    "mean_abs_group_integrated_gradient": float(
                        np.mean(abs(attributions[:, ix].sum(axis=1)))
                    ),
                    "cyclic_permutation_mae_change": float(
                        abs(point - rows.actual).mean() - baseline
                    ),
                }
            )
    pd.DataFrame(records).to_csv(ROOT / "attribution.csv", index=False)
    sensitivity = {}
    for key, delta in [("wind_speed_ms", 1.0), ("shortwave_radiation_wm2", 100.0)]:
        shifted = rows.copy()
        shifted[key] += delta
        shifted[f"{key}_ramp"] += delta
        pred, _ = predict(package, shifted, arrays, corpus.device)
        differences = (pred[:, 3] - normal.to_numpy())[rows[key].notna()]
        sensitivity[key] = {
            "change_input": delta,
            "n": len(differences),
            "median_forecast_change": float(np.median(differences)),
            "fraction_increase": float((differences > 0).mean()),
        }
    json_file(
        ROOT / "sensitivity.json", {"seconds": perf_counter() - started, "features": sensitivity}
    )
    for label, z in [("pretrained", arrays["latent"]), ("random", arrays["random"])]:
        standardized = z - z.mean(axis=0)
        standardized /= np.linalg.norm(standardized, axis=1, keepdims=True).clip(min=1e-8)
        similarity = standardized @ standardized.T
        fig, ax = plt.subplots(figsize=(6, 5))
        image = ax.imshow(similarity, vmin=-1, vmax=1, cmap="coolwarm")
        fig.colorbar(image, ax=ax, label="Centered cosine similarity")
        ax.set(
            title=f"{label.capitalize()} frozen states",
            xlabel="Chronological origin",
            ylabel="Chronological origin",
        )
        save(fig, f"representation-{label}")
    params = regime_values(rows, bundle["regime_parameters"])
    masks = {
        "Realized lower tail": rows.actual <= train.actual.quantile(0.01),
        "Realized upper tail": rows.actual >= train.actual.quantile(0.99),
        "Realized negative": rows.actual < 0,
        **{name: params[name] >= 0.75 for name in REGIMES},
    }
    memberships = rows[["issue", "delivery"]].copy()
    for label, mask in masks.items():
        memberships[label] = mask
    save_frame(ROOT / "regime-membership.parquet", memberships)


def plots(groups, frozen):
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    selected = frozen["selected"]
    performance = pd.read_csv(ROOT / "metrics.csv")
    compute = pd.read_csv(ROOT / "parameter-efficiency.csv")
    keep = performance[performance.model.isin(CORE)].sort_values("mae")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(keep.model, keep.mae, color="#346484")
    ax.invert_yaxis()
    ax.set(xlabel="MAE (EUR/MWh)", title="Matched 2026 replay at 60 minutes")
    save(fig, "model-comparison")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    subset = compute[compute.model.isin(CORE)]
    for field, label, ax in zip(
        ["trainable", "cached_or_native_inference_ms"],
        ["Trainable parameters", "Time per origin (ms)"],
        axes,
        strict=True,
    ):
        for item in subset[subset[field] > 0].itertuples():
            x = getattr(item, field)
            ax.scatter(x, item.mae)
            ax.annotate(item.model, (x, item.mae), xytext=(3, 3), textcoords="offset points")
        ax.set(xscale="log", xlabel=label, ylabel="MAE (EUR/MWh)")
    save(fig, "cost-vs-accuracy")
    efficiency = ROOT / "sample-efficiency.csv"
    if efficiency.exists():
        trace = pd.read_csv(efficiency)
        fig, axes = plt.subplots(2, 2, figsize=(10, 7))
        for metric, ax in zip(("mae", "rmse", "wis", "fit_seconds"), axes.ravel(), strict=True):
            for name in dict.fromkeys((selected, "A06", "A07", "xgb", "lightgbm", "ridge")):
                x = trace[trace.model == name]
                ax.plot(x.training_examples, x[metric], "o-", label=name)
            ax.set(xscale="log", xlabel="Training examples", ylabel=metric)
        axes[0, 0].legend(ncol=2)
        save(fig, "sample-efficiency")

    lora_efficiency = ROOT / "lora-sample-efficiency.csv"
    if lora_efficiency.exists():
        trace = pd.read_csv(lora_efficiency).query("months > 0")
        fig, axes = plt.subplots(2, 2, figsize=(9, 6))
        for field, ax in zip(("mae", "rmse", "wis", "fit_seconds"), axes.ravel(), strict=True):
            for name, part in trace.groupby("model"):
                ax.plot(part.eligible_training_examples, part[field], "o-", label=name)
            ax.set(xscale="log", xlabel="Eligible development deliveries", ylabel=field)
        axes[0, 0].legend()
        save(fig, "lora-sample-efficiency")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for name in ("A04", "A06", "A07", "A10"):
        meta = json.loads((ROOT / "selection" / name / "metrics.json").read_text())
        curve = pd.DataFrame(meta["history"])
        axes[0].plot(curve.epoch, curve.loss, label=name)
        axes[1].plot(curve.epoch, curve.validation_mae, label=name)
    axes[0].set(xlabel="Epoch", ylabel="Scaled training loss")
    axes[1].set(xlabel="Epoch", ylabel="Validation MAE (EUR/MWh)")
    axes[1].legend()
    save(fig, "learning-curves")

    forecast = groups[selected]
    june = forecast[forecast.delivery.dt.month == 6]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.fill_between(
        june.delivery,
        june["q0.05"],
        june["q0.95"],
        color="#437ba0",
        alpha=0.16,
        label="90% interval",
    )
    ax.fill_between(june.delivery, june["q0.25"], june["q0.75"], color="#437ba0", alpha=0.3)
    ax.plot(june.delivery, june.point, color="#437ba0", marker=".", label=f"{selected} median")
    ax.scatter(june.delivery, june.actual, s=12, color="#1f252a", label="Realized ID-AEP")
    ax.scatter(june.delivery, june.auction, s=12, color="#a75b36", label="Day-ahead")
    ax.set(ylabel="EUR/MWh", title="Separate 60-minute forecasts for sampled June deliveries")
    ax.legend(ncol=2)
    save(fig, "forecast-fan")

    fig, ax = plt.subplots(figsize=(8, 4))
    for name in dict.fromkeys(("A00", "A01", "A03", selected)):
        x = groups[name]
        month = x.delivery.dt.month
        ax.plot((x.point - x.actual).abs().groupby(month).mean(), marker="o", label=name)
    ax.set(xlabel="UTC delivery month", ylabel="MAE (EUR/MWh)", xticks=range(1, 13))
    ax.legend()
    save(fig, "monthly")

    fig, ax = plt.subplots(figsize=(6, 4))
    for name in dict.fromkeys(("A03", "A06", "A07", selected)):
        score = performance.set_index("model").loc[name]
        ax.plot(Q, [score[f"cal_{q:g}"] for q in Q], marker="o", label=name)
    ax.plot([0, 1], [0, 1], color="0.5", linestyle="--")
    ax.set(xlabel="Nominal quantile", ylabel="Empirical frequency below quantile")
    ax.legend()
    save(fig, "calibration")

    attribution = pd.read_csv(ROOT / "attribution.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, col, label in zip(
        axes,
        ["mean_abs_group_integrated_gradient", "cyclic_permutation_mae_change"],
        ["Mean absolute group attribution", "Permutation MAE change"],
        strict=True,
    ):
        ax.barh(attribution.feature, attribution[col], color="#427054")
        ax.set(xlabel=f"{label} (EUR/MWh)")
    save(fig, "feature-attribution")

    fig, ax = plt.subplots(figsize=(7, 4))
    ab = performance[
        performance.model.isin(
            [
                "A06",
                "A06_direct",
                "A06_no_anchor",
                "A06_no_weather",
                "A06_no_wind",
                "A06_no_sun",
                "A06_no_calendar",
                "A06_tabular",
                "A06_random",
                "A10",
            ]
        )
    ].sort_values("mae")
    ax.barh(ab.model, ab.mae, color="#346484")
    ax.invert_yaxis()
    ax.set(xlabel="MAE (EUR/MWh)")
    save(fig, "ablation")


def regime_results(groups, membership, selected):
    stats = []
    for name in ("A00", "A01", "A03", "A06", "A07", "A10", selected):
        x = groups[name].merge(membership, on=["issue", "delivery"], validate="one_to_one")
        for label in membership.columns[2:]:
            sub = x.loc[x[label]]
            if len(sub):
                stats.append({"model": name, "regime": label, **scores(sub, 1)})
    data = pd.DataFrame(stats).drop_duplicates(["model", "regime"])
    data.to_csv(ROOT / "regimes.csv", index=False)
    df = data.pivot(index="regime", columns="model", values="mae")
    fig, ax = plt.subplots(figsize=(8, 4))
    image = ax.imshow(df, aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(len(df.columns)), df.columns)
    ax.set_yticks(range(len(df.index)), df.index)
    fig.colorbar(image, ax=ax, label="MAE (EUR/MWh)")
    save(fig, "regime-heatmap")

    forecast = groups[selected]
    unadapted = groups["A03"]
    delta = (forecast.point - forecast.actual).abs() - (unadapted.point - unadapted.actual).abs()
    cases = []
    for name, i in [
        ("largest improvement", delta.idxmin()),
        ("largest degradation", delta.idxmax()),
        ("largest absolute price", forecast.actual.abs().idxmax()),
    ]:
        r = forecast.loc[i]
        cases.append(
            {
                "case": name,
                "model": selected,
                "delivery": str(r.delivery),
                "actual": r.actual,
                "forecast": r.point,
                "zero_shot": unadapted.point.iat[i],
                "auction": r.auction,
                "ae_change": delta.iat[i],
            }
        )
    json_file(ROOT / "extreme-cases.json", {"cases": cases})
    case = pd.DataFrame(cases).set_index("case")
    fig, ax = plt.subplots(figsize=(8, 4))
    case[["actual", "forecast", "zero_shot", "auction"]].plot.bar(ax=ax, rot=14)
    ax.set(xlabel="", ylabel="EUR/MWh")
    save(fig, "extreme-cases")


if __name__ == "__main__":
    corpus = Corpus()
    frozen = frozen_config(corpus)
    rows, arrays = corpus.load("evaluation")
    base, x = paired_rows(rows, arrays, pd.read_parquet("artifacts/phase2/all-forecasts.parquet"))
    train, _ = corpus.load("development")
    train = train.loc[training_mask(train, corpus.fit_cutoff, corpus.embargo)]
    context = pd.read_parquet(ROOT / "forecasts.parquet")
    groups = evaluate(corpus, frozen, context, train)
    interpret(corpus, base, x, train)
    regime_results(groups, pd.read_parquet(ROOT / "regime-membership.parquet"), frozen["selected"])
    plots(groups, frozen)
    print(pd.read_csv(ROOT / "metrics.csv").sort_values("mae")[["model", "n", "mae", "wis"]])
