"""Fit heads on matured targets, freeze 2025 choices, and replay Phase 3."""

import argparse
import hashlib
import json
from time import perf_counter

import numpy as np
import pandas as pd
from phase3_data import CONFIG, ROOT, Corpus
from run_phase2 import json_file, save_frame

from energy_tsfm_r.data.features.adaptation import REGIMES, regime_values, training_mask
from energy_tsfm_r.evaluation.phase2 import QCOLS, scores
from energy_tsfm_r.models.adaptation import load_head
from energy_tsfm_r.models.baselines import Baseline
from energy_tsfm_r.training.adaptation import (
    ALL_FEATURES,
    AUCTION,
    CALENDAR,
    SUN,
    WEATHER_FEATURES,
    WIND,
    fit,
    matched_waiting,
    predict,
    spec,
)

ID = ["issue", "delivery", "lead_minutes", "actual", "auction"]
HEADS = ("A04", "A05", "A06", "A07", "A10")


def valid_score(bundle):
    row = bundle["history"][bundle["best_epoch"] - 1]
    return row["validation_mae"], row["validation_wis"]


def selection(corpus):
    rows, arrays = corpus.load("development")
    cfg = corpus.cfg
    before = training_mask(rows, corpus.fit_cutoff, corpus.embargo)
    validation = (rows.issue >= corpus.fit_cutoff) & (rows.target_release < corpus.test_cutoff)
    train, xx = matched_waiting(rows, arrays, before)
    val, xv = matched_waiting(rows, arrays, validation)
    paths = ROOT / "selection"
    attributes = {
        "cache": corpus.identity,
        "cutoff": corpus.fit_cutoff.isoformat(),
        "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
    }

    def run(name, recipe, lr, train_set=train, data=xx, valid=(val, xv), epochs=None):
        return fit(
            paths / name,
            train_set,
            data,
            recipe,
            cfg,
            attributes,
            device=corpus.device,
            lr=lr,
            valid=valid,
            epochs=epochs,
        )

    run(
        "smoke",
        spec(width=64),
        0.001,
        train.iloc[:512],
        {k: v[:512] for k, v in xx.items()},
        (val.iloc[:128], {k: v[:128] for k, v in xv.items()}),
        2,
    )
    smaller = train.iloc[::4].reset_index(drop=True)
    control = {k: v[::4] for k, v in xx.items()}
    shortlist = []
    for width in cfg["widths"]:
        for lr in cfg["learning_rates"]:
            key = f"tune-w{width}-lr{lr}"
            model = run(key, spec(width=width), lr, smaller, control, epochs=10)
            mae, wis = valid_score(model)
            shortlist.append({"width": width, "lr": lr, "mae": mae, "wis": wis})
    winner = min(shortlist, key=lambda x: (x["mae"], x["wis"]))
    width, lr = winner["width"], winner["lr"]

    def omit(group):
        return [col for col in ALL_FEATURES if col not in group]

    recipes = {
        "A04": spec(columns=(), width=0),
        "A05": spec(columns=(), width=width),
        "A06": spec(width=width),
        "A07": spec(width=width, residual=True),
        "A10": spec(columns=(*ALL_FEATURES, *REGIMES), width=width),
        "A07_output": spec(source="prior", columns=(), width=64, residual=True),
        "A06_tabular": spec(source="nothing", width=width),
        "A06_random": spec(source="random", width=width),
        "A06_direct": spec(width=width, form="direct"),
        "A06_no_anchor": spec(columns=omit(AUCTION), width=width, form="direct"),
        "A06_no_weather": spec(columns=omit(WEATHER_FEATURES), width=width),
        "A06_no_wind": spec(columns=omit(WIND), width=width),
        "A06_no_sun": spec(columns=omit(SUN), width=width),
        "A06_no_calendar": spec(columns=omit(CALENDAR), width=width),
    }
    recipes.update(
        {
            f"loss-{loss}": spec(width=width, objective=loss)
            for loss in cfg["losses"]
            if loss != "pinball"
        }
    )
    selection = {}
    for name, recipe in recipes.items():
        model = run(name, recipe, lr)
        mae, wis = valid_score(model)
        selection[name] = {
            "recipe": recipe,
            "lr": lr,
            "epoch": model["best_epoch"],
            "val_mae": mae,
            "val_wis": wis,
        }
    selected = min(HEADS, key=lambda name: (selection[name]["val_mae"], selection[name]["val_wis"]))
    freeze = {
        **attributes,
        "selected": selected,
        "runs": selection,
        "width_search": shortlist,
        "validation_rows": len(val),
        "development_rows": len(train),
    }
    json_file(ROOT / "frozen.json", freeze)
    print(f"2025 selected {selected} {selection[selected]}", flush=True)


def refit(corpus):
    frozen = frozen_config(corpus)
    rows, arrays = corpus.load("development")
    full, x = matched_waiting(rows, arrays, training_mask(rows, corpus.test_cutoff, corpus.embargo))
    details = {
        "cache": corpus.identity,
        "cutoff": corpus.test_cutoff.isoformat(),
        "config_sha256": frozen["config_sha256"],
        "backbone": corpus.spec,
        "data_manifest_sha256": corpus.manifest_hash,
        "versions": corpus.meta["versions"],
        "representation": corpus.meta["representation"],
        "price_scale": 50.0,
        "quantiles": list(corpus.phase2["quantiles"]),
        "operational_lead": corpus.cfg["lead"],
        "context": corpus.cfg["context"],
    }
    for name, c in frozen["runs"].items():
        bundle = fit(
            ROOT / "models" / name,
            full,
            x,
            c["recipe"],
            corpus.cfg,
            {**details, "validation_mae": c["val_mae"], "validation_wis": c["val_wis"]},
            device=corpus.device,
            lr=c["lr"],
            epochs=c["epoch"],
        )
        if bundle["max_grad_norm"] <= 0:
            raise RuntimeError("head gradients did not flow")


def frozen_config(corpus):
    frozen = json.loads((ROOT / "frozen.json").read_text())
    if (
        frozen["cache"] != corpus.identity
        or frozen["config_sha256"] != hashlib.sha256(CONFIG.read_bytes()).hexdigest()
    ):
        raise ValueError("configuration or cache differs from frozen validation")
    return frozen


def paired_rows(rows, arrays, reference):
    ref = reference.query("experiment == 'E02' and lead_minutes == 60")
    keys = pd.MultiIndex.from_frame(ref[["issue", "delivery"]])
    idx = pd.MultiIndex.from_frame(rows[["issue", "delivery"]])
    mask = idx.isin(keys)
    result, x = matched_waiting(rows, arrays, mask)
    left = result[ID].sort_values("issue").reset_index(drop=True)
    right = ref[ID].sort_values("issue").reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right, check_dtype=False)
    return result, x


def metrics_frame(rows, name, q=None, point=None, seconds=None):
    return rows[ID].assign(
        experiment=name,
        point=q[:, 3] if point is None else point,
        inference_seconds=seconds,
        **({} if q is None else dict(zip(QCOLS, q.T, strict=True))),
    )


def evaluate(corpus):
    frozen = frozen_config(corpus)
    rows, arrays = corpus.load("evaluation")
    reference = pd.read_parquet("artifacts/phase2/all-forecasts.parquet")
    base, x = paired_rows(rows, arrays, reference)
    evaluated = []
    census = []
    for key in frozen["runs"]:
        package = ROOT / "models" / key / "head.pt"
        start = perf_counter()
        q, _ = predict(package, base, x, corpus.device)
        elapsed = (perf_counter() - start) / len(q)
        if not (np.isfinite(q).all() and (np.diff(q, axis=1) >= 0).all()):
            raise ValueError("nonfinite or crossed quantiles")
        evaluated.append(metrics_frame(base, key, q, seconds=elapsed))
        if key in (frozen["selected"], "A06", "A07", "A10"):
            pieces = []
            for start in range(0, len(rows), 4096):
                ix = slice(start, start + 4096)
                chunk, _ = predict(
                    package, rows.iloc[ix], {k: v[ix] for k, v in arrays.items()}, corpus.device
                )
                pieces.append(chunk)
            census.append(metrics_frame(rows, key, np.concatenate(pieces)))
    raw_prior = x["prior"] + base.auction.to_numpy()[:, None]
    evaluated.append(metrics_frame(base, "A03_path", raw_prior))
    aliases = {
        "E02": "A00",
        "E05": "A01",
        "E08": "A02",
        "chronos3-selected": "A03",
        "P7-adaptive": "adaptive_archive",
        "E03": "ridge_archive",
        "E01": "daily_archive",
        "E16": "fourier_archive",
    }
    prior = reference[(reference.lead_minutes == 60) & reference.experiment.isin(aliases)].copy()
    prior["experiment"] = prior.experiment.map(aliases)
    evaluated.append(prior[[*ID, "point", *QCOLS, "experiment", "inference_seconds"]])
    train, _ = corpus.load("development")
    train = train.loc[training_mask(train, corpus.test_cutoff, corpus.embargo)]
    evaluated.append(gbm(train, base, "lightgbm", corpus.cfg["threads"])[0])
    lora = ROOT / "lora-forecasts.parquet"
    if lora.exists():
        evaluated.append(pd.read_parquet(lora))
    save_frame(ROOT / "forecasts.parquet", pd.concat(evaluated, ignore_index=True))
    census.append(metrics_frame(rows, "A00", point=rows.auction.to_numpy()))
    for label, alias in [("E05", "A01"), ("E03", "ridge_archive")]:
        path = f"artifacts/phase2/full-primary-{label}.parquet"
        source = pd.read_parquet(path, columns=[*ID, "point"])
        matched = rows[ID].merge(source, on=ID, validate="one_to_one")
        if len(matched) != len(rows):
            raise ValueError("primary census benchmark is not fully matched")
        census.append(matched.assign(experiment=alias))
    save_frame(ROOT / "census.parquet", pd.concat(census, ignore_index=True))
    save_retrieval(corpus, frozen["selected"], base, x, "retrieval-interface.parquet")
    save_retrieval(corpus, "A06", base, x, "retrieval-interface-A06.parquet")


def baseline_columns():
    return [*ALL_FEATURES, "effective_steps"]


def gbm(train, test, kind, threads):
    if kind == "xgb":
        model = Baseline("xgb", 3, threads).estimator
    elif kind == "ridge":
        model = Baseline("ridge", 1000, threads).estimator
    else:
        from lightgbm import LGBMRegressor

        model = LGBMRegressor(
            objective="regression_l1",
            n_estimators=350,
            num_leaves=15,
            learning_rate=0.05,
            n_jobs=threads,
            random_state=20261225,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
        )
    cols = baseline_columns()
    start = perf_counter()
    model.fit(train[cols], train.actual - train.auction)
    elapsed = perf_counter() - start
    start = perf_counter()
    point = test.auction.to_numpy() + model.predict(test[cols])
    return metrics_frame(
        test, kind, point=point, seconds=(perf_counter() - start) / len(test)
    ), elapsed


def efficiency(corpus):
    frozen = frozen_config(corpus)
    rows, arrays = corpus.load("development")
    validation = (rows.issue >= corpus.fit_cutoff) & (rows.target_release < corpus.test_cutoff)
    # Keep one fixed deterministic validation sample across models and subset sizes.
    val, xv = matched_waiting(rows, arrays, validation)
    val, xv = val.iloc[::7].reset_index(drop=True), {k: v[::7] for k, v in xv.items()}
    development = rows.loc[training_mask(rows, corpus.fit_cutoff, corpus.embargo), "actual"]
    scale = development.diff(672).abs().mean()
    cfg = corpus.cfg
    names = (*HEADS, "xgb", "lightgbm", "ridge")
    records = []
    for months in cfg["subsets_months"]:
        mask = training_mask(rows, corpus.fit_cutoff, corpus.embargo, months=months)
        train, xx = matched_waiting(rows, arrays, mask)
        for key in names:
            if key in HEADS:
                c = frozen["runs"][key]
                folder = ROOT / "sample-efficiency" / f"{key}-{months}"
                bundle = fit(
                    folder,
                    train,
                    xx,
                    c["recipe"],
                    cfg,
                    {
                        "cache": corpus.identity,
                        "cutoff": corpus.fit_cutoff.isoformat(),
                        "months": months,
                        "config_sha256": frozen["config_sha256"],
                    },
                    device=corpus.device,
                    lr=c["lr"],
                    epochs=c["epoch"],
                )
                forecast = metrics_frame(
                    val, key, predict(folder / "head.pt", val, xv, corpus.device)[0]
                )
                elapsed = bundle["fit_seconds"]
            else:
                forecast, elapsed = gbm(train, val, key, cfg["threads"])
            records.append(
                {
                    "model": key,
                    "months": months,
                    "training_examples": len(train),
                    "fit_seconds": elapsed,
                    **scores(forecast, scale),
                }
            )
        pd.DataFrame(records).to_csv(ROOT / "sample-efficiency.csv", index=False)
        print(f"sample efficiency {months or 'full'} months n={len(train)}", flush=True)


def save_retrieval(corpus, selected, rows, arrays, name):
    package = ROOT / "models" / selected / "head.pt"
    q, encoded = predict(package, rows, arrays, corpus.device, return_encoding=True)
    _, checkpoint = load_head(package, corpus.device)
    descriptor = regime_values(rows, checkpoint["regime_parameters"])
    clocks = [c for c in rows if c.endswith("_available_at")]
    data = rows[
        [
            *ID,
            "target_release",
            "auction_release",
            "weather_release",
            "last_delivery",
            "last_release",
            "effective_steps",
            *clocks,
        ]
    ].join(descriptor)
    data["latent"] = arrays["latent"].tolist()
    data["feature_encoding"] = encoded.tolist()
    data["residual"] = rows.actual - q[:, 3]
    data["cache_identity"] = corpus.identity
    data["model"] = selected
    for i, col in enumerate(QCOLS):
        data[col] = q[:, i]
    save_frame(ROOT / name, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "refit", "evaluate", "efficiency"))
    args = parser.parse_args()
    {"select": selection, "refit": refit, "evaluate": evaluate, "efficiency": efficiency}[
        args.stage
    ](Corpus())
