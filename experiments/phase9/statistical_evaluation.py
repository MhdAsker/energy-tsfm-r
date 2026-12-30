"""Verify the frozen forecast ledger before opening quarantined retrospective labels."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from bias_analysis import interface_audit, sensitivity  # noqa: E402
from narrative_generation import ROOT, Study  # noqa: E402
from phase7_inputs import digest, save  # noqa: E402
from phase7_score import holm, paired_days  # noqa: E402
from temporal_analysis import evaluate, metric, segments  # noqa: E402
from text_strategies import ARMS, SETS, schedule  # noqa: E402

from energy_tsfm_r.evaluation.phase2 import QCOLS  # noqa: E402

PUBLIC = Path("results/phase9")


def freeze_check(study):
    root = study.root
    lock = json.loads((root / "forecast-lock.json").read_text())
    check = {
        "baseline_sha256": root / "baselines.parquet",
        "completed_sha256": root / "text/completed.json",
        "prompts_sha256": root / "prompt-ledger.parquet",
        "product_map_sha256": root / "prompt-product-map.parquet",
        "design_sha256": root / "design-lock.json",
    }
    if any(digest(path) != lock[name] for name, path in check.items()):
        raise ValueError("Phase 9 forecast lock mismatch")
    registered = json.loads(check["design_sha256"].read_text(encoding="utf-8"))
    if registered["primary"] != study.cfg["primary"] or registered["arms"] != schedule():
        raise ValueError("Primary contrasts differ from the frozen design")
    if any(digest(Path(path)) != sha for path, sha in registered["forecast_inputs"].items()):
        raise ValueError("Registered numerical inputs or native recipe changed")
    completed = json.loads(check["completed_sha256"].read_text())
    if set(completed) != set(schedule()):
        raise ValueError("Incomplete native forecast ledger")
    frames = [pd.read_parquet(check["baseline_sha256"]).assign(status="reference")]
    for name, record in completed.items():
        path = root / "text" / f"{name}.parquet"
        if digest(path) != record["sha256"]:
            raise ValueError(f"Native artifact changed for {name}")
        frame = pd.read_parquet(path)
        if len(frame) != len(study.features) or not frame.forecast_id.is_unique:
            raise ValueError(f"Unexpected native cohort for {name}")
        frames.append(frame)
    forecast = pd.concat(frames, ignore_index=True)
    if (
        forecast.duplicated(["forecast_id", "strategy"]).any()
        or not np.isfinite(forecast.point).all()
    ):
        raise ValueError("Duplicate or invalid forecasts")
    ordered = forecast[QCOLS].dropna().to_numpy()
    if (np.diff(ordered, axis=1) < -1e-5).any():
        raise ValueError("Crossed quantile forecasts")
    f = forecast.set_index(["strategy", "forecast_id"])
    shift = f.loc["T01_both"].point - f.loc["T01_weather"].point
    control = f.loc["C_control"].reset_index()
    delta = control.forecast_id.map(shift)
    control[["point", *QCOLS]] = control[["point", *QCOLS]].add(delta, axis=0)
    control["strategy"] = "C_news"
    return pd.concat([forecast, control], ignore_index=True)


def evaluation_labels(study):
    path = study.root / "materialized/evaluation_labels_ONLY.parquet"
    if digest(path) != study.manifest["outputs"][path.name]:
        raise ValueError("Evaluation label hash mismatch")
    frame = pd.read_parquet(path)
    if (
        len(frame) != 1152
        or not frame.product_id.is_unique
        or not frame.delivery_start.dt.year.eq(2026).all()
    ):
        raise ValueError("Evaluation labels outside registered products")
    return frame


def pair(frame, left, right, cfg, active=False):
    a = frame[frame.strategy.eq(left)]
    if active:
        a = a[a.status.eq("active")]
    b = frame[frame.strategy.eq(right)][["forecast_id", "point"]]
    m = a.merge(b, on="forecast_id", suffixes=("", "_ref"), validate="one_to_one")
    if m.empty:
        return {}
    x, ref, y = m.point, m.point_ref, m.actual
    d = (x - y).abs() - (ref - y).abs()
    result = paired_days(d, m.case_id, cfg)
    return {
        **result,
        "equal_day_improvement": -result["equal_day_delta"],
        "mean_shift": (x - ref).mean(),
        "mean_absolute_shift": (x - ref).abs().mean(),
        "left_mae": (x - y).abs().mean(),
        "reference_mae": (ref - y).abs().mean(),
    }


def comparisons(rows, study):
    result = []
    info = []
    archive_news_cases = [
        case for case in study.cases.index if not study.select(case, "news", archive=True).empty
    ]
    for mode, full in rows.groupby("mode", sort=False):
        eligible = full[full.spread_forecast_eligible] if mode == "H60" else full
        for is_primary, (arm, base) in [
            *((True, tuple(v)) for v in study.cfg["primary"]),
            *((False, (arm, "B02")) for arm in [*schedule(), "B01", "B03", "B04", "B05", "B06"]),
        ]:
            for scope, block in (
                ("matched_reference", eligible),
                ("all_available", full),
                ("news_covered", eligible[eligible.news_covered]),
            ):
                if scope == "news_covered" and (arm, base) not in (
                    ("T01_both", "T01_weather"),
                    ("C_news", "C_control"),
                ):
                    continue
                p = pair(block, arm, base, study.cfg)
                if p:
                    result.append(
                        {
                            "mode": mode,
                            "strategy": arm,
                            "reference": base,
                            "cohort": scope,
                            "primary": is_primary,
                            **p,
                        }
                    )
        for arm in ARMS:
            subsets = SETS if arm != "T11" else ("context",)
            for subset in subsets:
                name = f"{arm}_{subset}"
                for cohort, block in (
                    ("all", eligible),
                    ("news_covered", eligible[eligible.news_covered]),
                    ("no_news", eligible[~eligible.news_covered]),
                ):
                    comparisons_ = ["B02"]
                    if subset != "weather" and arm != "T11":
                        comparisons_.append(f"{arm}_weather")
                    for base in comparisons_:
                        matched = pair(block, name, base, study.cfg)
                        if matched:
                            info.append(
                                {
                                    "mode": mode,
                                    "strategy": arm,
                                    "information": subset,
                                    "cohort": cohort,
                                    "reference": base,
                                    **matched,
                                }
                            )
        for arm, base in [
            ("T01_both_archive", "T01_weather_archive"),
            ("T01_news_archive", "B02"),
            ("C_news", "C_control"),
            ("R_text", "R_same"),
        ]:
            cohorts = [
                ("all", eligible),
                ("news_covered", eligible[eligible.news_covered]),
            ]
            if arm.endswith("_archive"):
                cohorts.append(
                    ("archive_news_covered", eligible[eligible.case_id.isin(archive_news_cases)])
                )
            for label, block in cohorts:
                p = pair(block, arm, base, study.cfg)
                if p:
                    info.append(
                        {
                            "mode": mode,
                            "strategy": arm,
                            "information": "control",
                            "reference": base,
                            "cohort": label,
                            **p,
                        }
                    )
    result = pd.DataFrame(result)
    primary = result.primary & result.cohort.eq("matched_reference")
    result["holm_p"] = result.loc[primary].groupby("mode").sign_flip_p.transform(holm)
    return result, pd.DataFrame(info)


def main():
    study = Study()
    forecasts = freeze_check(study)
    # This audit opens compiled input strings and no scoring targets.
    equivalence = interface_audit(study)
    labels = evaluation_labels(study)
    observed = labels[["product_id", "actual_idaep_eur_mwh", "target_observed_at_utc"]]
    frame = (
        forecasts.merge(study.features, on="forecast_id", validate="many_to_one")
        .merge(observed, on="product_id", validate="many_to_one")
        .rename(columns={"actual_idaep_eur_mwh": "actual"})
    )
    scored = frame[frame.actual.notna()].copy()
    if not scored.target_observed_at_utc.gt(scored.forecast_issue_time_utc).all():
        raise ValueError("Forecast was created outside its label maturity boundary")
    scored["direction_base"] = scored.day_ahead_price_eur_mwh.fillna(
        scored.last_observable_idaep_eur_mwh
    )
    covered = {case for case in study.cases.index if not study.select(case, "news").empty}
    scored["news_covered"] = scored.case_id.isin(covered)
    scored["segment"] = segments(scored, study.windows())
    save(scored, ROOT / "scored-local.parquet")
    product, day, hourly = [], [], []
    for (mode, arm), group in scored.groupby(["mode", "strategy"]):
        for cohort, batch in (
            ("all_available", group),
            ("auction_eligible", group[group.spread_forecast_eligible]),
            ("direct_price", group[~group.spread_forecast_eligible]),
        ):
            if batch.empty:
                continue
            mode_features = study.features[study.features["mode"].eq(mode)]
            expected = len(mode_features)
            if cohort != "all_available":
                expected = int(
                    mode_features.spread_forecast_eligible.eq(cohort == "auction_eligible").sum()
                )
            n_abstained = int(batch.status.eq("abstained").sum())
            product.append(
                {
                    "mode": mode,
                    "strategy": arm,
                    "cohort": cohort,
                    "expected_products": expected,
                    "unavailable_products": expected - len(batch),
                    "abstained": n_abstained,
                    "abstention_rate": n_abstained / expected,
                    "model_failure_rate": float(batch.status.eq("failure").sum() / expected),
                    "active": int(batch.status.eq("active").sum()),
                    **metric(batch, study.cfg["high_price"]),
                }
            )
            for case, event in batch.groupby("case_id"):
                day.append(
                    {
                        "mode": mode,
                        "strategy": arm,
                        "cohort": cohort,
                        "case": case,
                        **metric(event, study.cfg["high_price"]),
                    }
                )
        for hour, batch in group.groupby("local_hour"):
            hourly.append(
                {
                    "mode": mode,
                    "strategy": arm,
                    "hour": hour,
                    "products": len(batch),
                    "mae": (batch.point - batch.actual).abs().mean(),
                    "bias": (batch.point - batch.actual).mean(),
                }
            )
    paired, ablation = comparisons(scored, study)
    coverage = pd.read_csv(ROOT / "materialized/coverage_audit.csv")
    coverage["reconstructed_sources"] = coverage.case_id.map(
        study.sources.groupby("case_id").size()
    )
    coverage["stronger_sources"] = coverage.case_id.map(
        study.sources.groupby("case_id").stronger_archive_arm.sum()
    )
    coverage["verified_original_sources"] = 0
    coverage["operational_news"] = coverage.case_id.isin(covered)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    baseline = json.loads((ROOT / "baseline-lock.json").read_text(encoding="utf-8"))
    completed = json.loads((ROOT / "text/completed.json").read_text(encoding="utf-8"))
    for name, table in {
        "strategy_comparison": product,
        "event_level_metrics": day,
        "paired_comparisons": paired,
        "paraphrase_sensitivity": sensitivity(scored, study),
        "temporal_localization": evaluate(scored, study),
        "information_ablation": ablation,
        "coverage_audit": coverage,
        "compiled_equivalence": equivalence,
        "hourly_aggregates": hourly,
    }.items():
        pd.DataFrame(table).to_csv(
            PUBLIC / f"{name}.csv", index=False, lineterminator="\n", float_format="%.8g"
        )
    (PUBLIC / "registration.json").write_text(
        json.dumps(
            {
                "parent_commit": study.cfg["reference_commit"],
                "bundle_sha256": study.cfg["bundle_sha256"],
                "primary_contrasts": study.cfg["primary"],
                "baseline_sha256": baseline["sha256"],
                "design_sha256": digest(ROOT / "design-lock.json"),
                "forecast_lock_sha256": digest(ROOT / "forecast-lock.json"),
                "forecast_arms": len(schedule()),
                "text_taxonomy_arms": len(ARMS),
                "new_native_text_paths": sum(v["paths"] for v in completed.values()),
                "forecast_rows_scored": len(scored),
                "products": labels.product_id.nunique(),
                "event_days": len(study.cases),
                "weather_reference_pre2026_products": baseline["weather_pre2026_products"],
                "strict_source_records": len(study.sources),
                "stronger_reconstructed_source_records": int(
                    study.sources.stronger_archive_arm.sum()
                ),
                "verified_original_versions": int(
                    study.sources.historical_version_independently_verified.sum()
                ),
                "point_in_time_optional_fundamentals": len(study.fundamentals),
                "prospective_2027_rows_scored": 0,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"Scored {len(scored)} locked forecast rows and {labels.product_id.nunique()} targets.")


if __name__ == "__main__":
    main()
