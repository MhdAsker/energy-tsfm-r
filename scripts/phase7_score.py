"""Verify finalized forecasts before opening the ECS-10 evaluation labels."""

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from phase7_forecast import DIAGNOSTICS, identity
from phase7_inputs import CATEGORIES, CORE, MODES, ROOT, StudyInputs, digest, save

from energy_tsfm_r.evaluation.phase2 import QCOLS, Q

PUBLIC = Path("results/phase7")
MAIN = (
    "S0",
    "compact",
    "factual",
    "detailed",
    "revision",
    "uncertainty",
    "economic",
    "direction",
    "paraphrase",
    "weather",
    "weather_news",
    "analogue_text",
    "analogue_numeric",
    "DA",
    "A06",
    "A08_LoRA",
    "D1_adapted",
    "B5",
    "B8",
    "R_frozen",
    "XGBoost",
    "numeric_anchor",
    "numeric_plus_news",
)
FALLBACKS = {
    "direction": "economic",
    "revision": "factual",
    "weather_news": "weather",
    "weather_news_archive": "weather_archive",
    **{f"news_{category}": "weather" for category in CATEGORIES},
}


def boundaries(row, inputs):
    cat = inputs.fact_set(row.case_id)
    if row.strategy == "revision":
        return bool(inputs.weather_brief(row.case_id, revision=True))
    if row.strategy == "direction":
        return row.case_id in inputs.cfg["conditional_directions"]
    if row.strategy.startswith("news_"):
        return bool(cat.category.eq(row.strategy.removeprefix("news_")).any())
    if row.strategy == "weather_news_archive":
        return bool(inputs.fact_set(row.case_id, archive=True).category.ne("weather").any())
    if row.strategy in ("weather_news", "numeric_plus_news"):
        return bool(cat.category.ne("weather").any())
    return True


def finalized(inputs):
    root = inputs.root
    arms = [*CORE, *(f"news_{category}" for category in CATEGORIES)]
    data = []
    for stage, group in (("core", arms), ("analogue", ["analogue_text"])):
        native = root / "native"
        manifest = json.loads((native / f"{stage}.json").read_text())
        extra = [root / "retrieval/analogue-information.parquet"] if stage == "analogue" else []
        recipe = identity(inputs, extra)
        for name in group:
            path = native / f"{name}.parquet"
            if manifest[name] != {
                "sha256": digest(path),
                "recipe": recipe,
                "paths": manifest[name]["paths"],
            }:
                raise ValueError(f"Native artifact failed integrity check: {name}")
            data.append(pd.read_parquet(path))
    manifest = json.loads((root / "numeric-manifest.json").read_text())["outputs"]
    for key, fingerprint in manifest.items():
        path = root / key
        if not path.exists():
            path = root / "retrieval" / key
        if digest(path) != fingerprint:
            raise ValueError(f"Invalid numerical reference artifact: {key}")
    data.append(pd.read_parquet(root / "numeric-references.parquet"))
    predictions = pd.concat(data, ignore_index=True)
    if predictions.duplicated(["forecast_id", "strategy"]).any():
        raise ValueError("Duplicate forecast and strategy")
    f = inputs.features
    if not set(predictions.forecast_id) <= set(f.forecast_id):
        raise ValueError("Forecast contains out-of-period identifiers")
    cols = ["point", *QCOLS]
    groups = predictions.set_index(["strategy", "forecast_id"])
    inactive_roundoff = 0.0
    for arm, base in FALLBACKS.items():
        inactive = [
            c
            for c in inputs.cases.index
            if not boundaries(pd.Series({"case_id": c, "strategy": arm}), inputs)
        ]
        selected = predictions.strategy.eq(arm) & predictions.forecast_id.isin(
            f.loc[f.case_id.isin(inactive), "forecast_id"]
        )
        reference = groups.loc[base, cols].reindex(predictions.loc[selected, "forecast_id"])
        observed = predictions.loc[selected, cols].to_numpy()
        if len(observed):
            np.testing.assert_allclose(observed, reference, atol=1e-3, rtol=0)
            inactive_roundoff = max(
                inactive_roundoff, float(np.max(np.abs(observed - reference.to_numpy())))
            )
        # Exact abstentions come from the reference, eliminating floating-point tie noise.
        predictions.loc[selected, cols] = reference.to_numpy()
    preds = predictions.set_index(["strategy", "forecast_id"]).sort_index()
    d1 = f[f["mode"].eq(MODES[0])].forecast_id
    h60 = f[f.spread_forecast_eligible].forecast_id
    hourly = preds.loc["B5", cols].reindex(h60)
    daily = 0.5 * (
        preds.loc["D1_adapted", cols].reindex(d1) + preds.loc["analogue_numeric", cols].reindex(d1)
    )
    neutral = pd.concat([hourly, daily])
    neutral["strategy"] = "numeric_anchor"
    # Isolate the incremental news signal and apply it once with a fixed coefficient of one.
    shift = preds.loc["weather_news", "point"] - preds.loc["weather", "point"]
    shifted = neutral[cols].add(shift.reindex(neutral.index), axis=0)
    shifted["strategy"] = "numeric_plus_news"
    predictions = pd.concat(
        [predictions, neutral.reset_index(), shifted.reset_index()], ignore_index=True
    )
    expected = f.set_index("forecast_id")
    checks = predictions.groupby("strategy").forecast_id.size()
    if (
        checks["S0"] != 1920
        or not checks[["DA", "A06", "B5", "B8", "XGBoost", "A08_LoRA"]].eq(len(h60)).all()
        or not checks[[*arms, "analogue_numeric", "analogue_text"]].eq(len(expected)).all()
        or not np.isfinite(predictions.point).all()
        or not np.isfinite(predictions.loc[predictions.strategy.ne("DA"), QCOLS]).all().all()
    ):
        raise ValueError("Incomplete or nonfinite forecast ledger")
    quantiles = predictions.loc[predictions.strategy.ne("DA"), QCOLS].to_numpy()
    if (np.diff(quantiles, axis=1) < -1e-5).any():
        raise ValueError("Crossed forecast quantiles")
    path = root / "forecasts-finalized.parquet"
    save(predictions, path)
    (root / "forecast-lock.json").write_text(
        json.dumps(
            {
                "sha256": digest(path),
                "rows": len(predictions),
                "strategies": checks.to_dict(),
                "reference_commit": inputs.cfg["reference_commit"],
                "retrospective_year": 2026,
                "prospective_rows_scored": 0,
                "max_abstention_roundoff_eur_mwh": inactive_roundoff,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return predictions


def load_labels(inputs):
    root = inputs.root / "materialized"
    file = root / "evaluation_labels_ONLY.parquet"
    metadata = json.loads((root / "materialization_manifest.json").read_text())
    if digest(file) != metadata["outputs"][file.name]:
        raise ValueError("Evaluation label hash mismatch")
    data = pd.read_parquet(file)
    if (
        len(data) != 960
        or not data.product_id.is_unique
        or not data.delivery_start.dt.year.eq(2026).all()
        or not data.target_observed_at_utc.gt(data.delivery_start).all()
        or not data.target_available_in_local_panel.all()
    ):
        raise ValueError("Unexpected evaluation label boundary")
    return data


def score(frame, high):
    error = frame.point - frame.actual
    reference = frame.direction_base
    actual_sign = np.sign(frame.actual - reference)
    predicted_sign = np.sign(frame.point - reference)
    negative = frame.actual < 0
    pred_negative = frame.point < 0
    high_mask = frame.actual >= high
    supported = frame[QCOLS].notna().all(axis=1)
    quant = frame.loc[supported, QCOLS].to_numpy()
    y = frame.loc[supported, "actual"].to_numpy()
    difference = y[:, None] - quant
    stats = {
        "products": len(frame),
        "events": frame.case_id.nunique(),
        "mae": error.abs().mean(),
        "equal_day_mae": error.abs().groupby(frame.case_id).mean().mean(),
        "rmse": np.sqrt((error**2).mean()),
        "bias": error.mean(),
        "directional_accuracy": (actual_sign == predicted_sign).mean(),
        "directional_coverage": len(actual_sign),
        "negative_n": int(negative.sum()),
        "negative_predicted_n": int(pred_negative.sum()),
        "negative_recall": pred_negative[negative].mean(),
        "negative_precision": negative[pred_negative].mean(),
        "negative_mae": error[negative].abs().mean(),
        "high_n": int(high_mask.sum()),
        "high_mae": error[high_mask].abs().mean(),
        "probabilistic_n": len(y),
    }
    if len(y):
        stats.update(
            {
                "pinball": np.maximum(difference * Q, difference * (np.asarray(Q) - 1)).mean(),
                "coverage_50": ((y >= quant[:, 2]) & (y <= quant[:, 4])).mean(),
                "coverage_80": ((y >= quant[:, 1]) & (y <= quant[:, 5])).mean(),
                "coverage_90": ((y >= quant[:, 0]) & (y <= quant[:, 6])).mean(),
                "width_90": (quant[:, 6] - quant[:, 0]).mean(),
                **{f"cdf_at_{q:g}": (difference[:, i] <= 0).mean() for i, q in enumerate(Q)},
            }
        )
    return stats


def paired_days(delta, groups, cfg):
    days = pd.Series(np.asarray(delta)).groupby(np.asarray(groups)).mean().to_numpy()
    if not len(days):
        return {}
    average = days.mean()
    out = {
        "n": len(delta),
        "days": len(days),
        "delta_mae": np.mean(delta),
        "equal_day_delta": average,
        "improved_days": int((days < 0).sum()),
        "ci_low": np.nan,
        "ci_high": np.nan,
        "sign_flip_p": np.nan,
    }
    if len(days) >= 2:
        rng = np.random.default_rng(cfg["seed"])
        bootstrap = rng.choice(days, (cfg["bootstrap_draws"], len(days)), replace=True)
        out["ci_low"], out["ci_high"] = np.quantile(bootstrap.mean(axis=1), [0.025, 0.975])
        null = np.asarray(list(itertools.product((-1, 1), repeat=len(days)))) @ days / len(days)
        out["sign_flip_p"] = float(np.mean(abs(null) >= abs(average) - 1e-12))
    return out


def holm(p_values):
    out = pd.Series(np.nan, index=p_values.index)
    sorted_p = p_values.dropna().sort_values()
    n = len(sorted_p)
    out.loc[sorted_p.index] = (
        np.minimum(1, np.maximum.accumulate(sorted_p.to_numpy() * np.arange(n, 0, -1))) if n else []
    )
    return out


def compare(frame, a, b, cfg, active=False):
    lhs = frame[frame.strategy.eq(a)]
    if active:
        lhs = lhs[lhs.active]
    rhs = frame.loc[frame.strategy.eq(b), ["forecast_id", "point"]]
    matched = lhs.merge(rhs, on="forecast_id", validate="one_to_one", suffixes=("", "_ref"))
    if matched.empty:
        return {}
    spread = matched.point - matched.point_ref
    delta = (matched.point - matched.actual).abs() - (matched.point_ref - matched.actual).abs()
    return {
        **paired_days(delta, matched.case_id, cfg),
        "mean_shift": spread.mean(),
        "shift_abs_mean": spread.abs().mean(),
        "shift_abs_p95": spread.abs().quantile(0.95),
        "shift_abs_max": spread.abs().max(),
        "share_up": spread.gt(0).mean(),
        "share_down": spread.lt(0).mean(),
        "strategy_mae": (matched.point - matched.actual).abs().mean(),
        "reference_mae": (matched.point_ref - matched.actual).abs().mean(),
    }


def matched_results(rows, cfg):
    contrasts, news, sensitivity = [], [], []
    for mode, full in rows.groupby("mode", sort=False):
        strict = full[full.spread_forecast_eligible] if mode == "H60" else full
        for cohort, frame in (("all", full), ("auction_eligible", strict)):
            if cohort == "auction_eligible" and mode != "H60":
                continue
            for a, b in cfg["primary_comparisons"]:
                contrasts.append(
                    {
                        "mode": mode,
                        "cohort": cohort,
                        "strategy": a,
                        "reference": b,
                        **compare(frame, a, b, cfg),
                    }
                )
        for arm, base in [
            ("weather_news", "weather"),
            ("weather_news_archive", "weather_archive"),
            ("numeric_plus_news", "numeric_anchor"),
            *((f"news_{c}", "weather") for c in CATEGORIES),
        ]:
            slices = [("events_with_news", strict), *strict.groupby("case_id")]
            if arm.startswith("news_"):
                slices = slices[:1]
            for subset, frame in slices:
                result = compare(frame, arm, base, cfg, active=True)
                if result:
                    news.append(
                        {
                            "mode": mode,
                            "subset": subset,
                            "strategy": arm,
                            "reference": base,
                            **result,
                        }
                    )
        for a, b in [
            ("paraphrase", "factual"),
            ("long", "factual"),
            ("repeated", "factual"),
            ("redundant", "weather"),
            ("weak_up", "factual"),
            ("weak_down", "factual"),
            ("strong_up", "factual"),
            ("strong_down", "factual"),
            ("strong_up", "weak_up"),
            ("strong_down", "weak_down"),
            ("strong_up", "strong_down"),
            ("unlocated_up", "strong_up"),
            ("direction", "economic"),
            ("revision", "factual"),
        ]:
            lower, upper = cfg["diagnostic_hours"]
            active = a in ("direction", "revision")
            for subset, frame in (
                ("all", full),
                ("in_window", full[full.local_hour.between(lower, upper - 1)]),
                ("outside_window", full[~full.local_hour.between(lower, upper - 1)]),
            ):
                sensitivity.append(
                    {
                        "mode": mode,
                        "subset": subset,
                        "strategy": a,
                        "reference": b,
                        **compare(frame, a, b, cfg, active=active),
                    }
                )
    paired = pd.DataFrame(contrasts)
    # One predeclared family across both clocks, counting each hypothesis once.
    primary = paired.cohort.eq("all")
    paired["holm_p"] = holm(paired.loc[primary, "sign_flip_p"])
    return paired, pd.DataFrame(news), pd.DataFrame(sensitivity)


def main():
    inputs = StudyInputs()
    predictions = finalized(inputs)
    labels = load_labels(inputs)
    rows = (
        predictions.merge(inputs.features, on="forecast_id", validate="many_to_one")
        .merge(
            labels[["product_id", "actual_idaep_eur_mwh", "target_observed_at_utc"]],
            on="product_id",
            validate="many_to_one",
        )
        .rename(columns={"actual_idaep_eur_mwh": "actual"})
    )
    if not rows.target_observed_at_utc.gt(rows.forecast_issue_time_utc).all():
        raise ValueError("Evaluation label already visible to corresponding issue")
    activity = {
        (c, a): boundaries(pd.Series({"case_id": c, "strategy": a}), inputs)
        for c in inputs.cases.index
        for a in rows.strategy.unique()
    }
    rows["active"] = [activity[c, a] for c, a in zip(rows.case_id, rows.strategy, strict=True)]
    rows["direction_base"] = rows.day_ahead_price_eur_mwh.fillna(rows.last_observable_idaep_eur_mwh)
    save(rows, ROOT / "scored-local.parquet")
    high = inputs.cfg["extreme_high_eur_mwh"]
    metric, case, hourly, calibrated = [], [], [], []
    for (mode, arm), frame in rows.groupby(["mode", "strategy"]):
        for cohort, subset in (
            ("all_available", frame),
            ("auction_eligible", frame[frame.spread_forecast_eligible]),
            ("direct_price", frame[~frame.spread_forecast_eligible]),
        ):
            if not subset.empty:
                metric.append(
                    {"mode": mode, "strategy": arm, "cohort": cohort, **score(subset, high)}
                )
        if arm in MAIN:
            for name, subset in frame.groupby("case_id"):
                case.append({"mode": mode, "strategy": arm, "case": name, **score(subset, high)})
        if arm in MAIN or arm in DIAGNOSTICS:
            for hour, subset in frame.groupby("local_hour"):
                err = subset.point - subset.actual
                hourly.append(
                    {
                        "mode": mode,
                        "strategy": arm,
                        "hour": hour,
                        "products": len(subset),
                        "events": subset.case_id.nunique(),
                        "mae": err.abs().mean(),
                        "bias": err.mean(),
                    }
                )
        if frame.text_words.notna().any():
            calibrated.append(
                {
                    "mode": mode,
                    "strategy": arm,
                    "mean_words": frame.text_words.mean(),
                    "mean_batch_seconds_per_path": frame.runtime_per_path_s.mean(),
                    "mean_batch_encoding_seconds_per_path": frame.encoding_per_path_s.mean(),
                }
            )
    paired, news, sensitivity = matched_results(rows, inputs.cfg)
    benchmark = []
    for mode, block in rows.groupby("mode", sort=False):
        cohort = block[block.spread_forecast_eligible] if mode == "H60" else block
        for arm in MAIN:
            base = "DA" if mode == "H60" else "D1_adapted"
            if arm == base:
                continue
            result = compare(cohort, arm, base, inputs.cfg)
            if result:
                benchmark.append({"mode": mode, "strategy": arm, "reference": base, **result})
    for arm, base in [("B5", "A06"), ("B8", "B5")]:
        h60 = rows[rows["mode"].eq("H60") & rows.spread_forecast_eligible]
        benchmark.append(
            {
                "mode": "H60",
                "strategy": arm,
                "reference": base,
                **compare(h60, arm, base, inputs.cfg),
            }
        )
    PUBLIC.mkdir(parents=True, exist_ok=True)
    for name, table in {
        "metrics": metric,
        "event-scores": case,
        "hourly-errors": hourly,
        "paired": paired,
        "benchmark-paired": benchmark,
        "news": news,
        "sensitivity": sensitivity,
        "inference": calibrated,
    }.items():
        pd.DataFrame(table).to_csv(PUBLIC / f"{name}.csv", index=False, float_format="%.8g")
    weather_complete = inputs.features.groupby("mode").weather_common_prior_vintage.sum()
    (PUBLIC / "coverage.json").write_text(
        json.dumps(
            {
                "retrospective_year": 2026,
                "event_days": 10,
                "products": len(labels),
                "requests": len(inputs.features),
                "independently_verified_versions": int(
                    inputs.sources.historical_version_independently_verified.sum()
                ),
                "source_records": len(inputs.sources),
                "clock_eligible_sources": int(inputs.sources.eligible_by_clock.sum()),
                "stronger_reconstructed_sources": int(inputs.sources.stronger_archive_arm.sum()),
                "same_hour_prior_weather_products": weather_complete.to_dict(),
                "auction_eligible": inputs.features.groupby("mode")
                .spread_forecast_eligible.sum()
                .to_dict(),
                "recorded_auction_products": int(
                    labels[["reference_day_ahead_eur_mwh", "reference_da_available_at_utc"]]
                    .notna()
                    .all(axis=1)
                    .sum()
                ),
                "archive_zip_sha256": inputs.cfg["compound_zip_sha256"],
                "prospective_rows_scored": 0,
                "source_selection_blinded_to_target": False,
                "d1_adapter": json.loads((ROOT / "d1-adapter.json").read_text()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Scored {len(rows)} frozen forecasts on {len(labels)} 2026 products")


if __name__ == "__main__":
    main()
