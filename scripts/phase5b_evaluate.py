"""Score the staged native text experiment, audit leakage and build replay files."""

import json
from time import perf_counter

import numpy as np
import pandas as pd
import yaml
from chronos.chronos3.text.translation import ForecastTexts
from phase5a_evaluate import paired
from phase5a_zero_shot import ROOT as PHASE5A
from phase5b_news import ROOT
from phase5b_prepare import CONFIG, verify_baseline
from run_phase2 import json_file, save_frame

from energy_tsfm_r.evaluation.phase2 import QCOLS, holm, scores
from energy_tsfm_r.models.text_steered_chronos import translate
from intelligence.market_narrator import describe_site, weather_fact_vector, weather_language
from intelligence.replay import replay_at

PAIRS = [
    ("T04", "T03L", "factual text minus numeric levels"),
    ("T05", "T03", "text representation minus matched numeric information"),
    ("T05", "T04", "revision narrative minus absolute factual narrative"),
    ("T06", "T05", "economic interpretation minus factual revision"),
    ("T07", "T06", "directional minus economic interpretation"),
    ("T07", "T05", "directional minus factual revision"),
    ("T08", "T02", "analogue text minus no-text"),
    ("T08", "B5", "analogue text minus numerical analogue blend"),
    ("T04", "T02", "factual weather text minus no-text"),
    ("T05", "T02", "revision text minus no-text"),
    ("T07", "T02", "directional text minus no-text"),
    ("T12", "T02", "contemporaneous irrelevant control"),
    ("T13", "T02", "time-valid mismatched weather control"),
    ("T05", "T13", "matched revisions minus mismatched weather"),
    ("T05", "T00", "revision text minus day-ahead"),
    ("T08", "T00", "analogue text minus day-ahead"),
    ("T08", "B2", "analogue text minus frozen XGBoost spread"),
    ("T04", "R_levels", "factual text versus fitted numeric measurement sensitivity"),
    ("T05", "R_vintages", "revision text versus fitted numeric measurement sensitivity"),
    ("T01_correction", "T01", "validation-selected incremental correction"),
]


def ledger():
    sample = pd.read_parquet(ROOT / "experiment-sample.parquet")
    narrative = pd.read_parquet(ROOT / "narratives.parquet")
    raw = pd.concat(
        [
            pd.read_parquet(ROOT / f"forecasts-{name}.parquet")
            for name in ("development", "validation", "evaluation")
        ],
        ignore_index=True,
    )
    if "actual" in raw or "target_release" in raw:
        raise ValueError("the issue side contains an outcome")
    sensitivity = pd.read_parquet(
        ROOT / "weather-ablation-forecasts.parquet",
        columns=["episode_id", "matched_weather_levels", "matched_weather_vintages"],
    ).set_index("episode_id")
    reference = raw[raw.partition.eq("evaluation") & raw.arm.eq("T00")].copy()
    b2_cols = ["B2_point", *[f"B2_{q}" for q in QCOLS]]
    xgb = (
        pd.read_parquet(PHASE5A / "dense-forecasts.parquet", columns=["episode_id", *b2_cols])
        .set_index("episode_id")
        .reindex(reference.episode_id)
    )
    frozen_xgb = reference.assign(
        arm="B2",
        point=xgb.B2_point.to_numpy(),
        **dict(zip(QCOLS, xgb[b2_cols[1:]].to_numpy().T, strict=True)),
    )
    reference[QCOLS] = np.nan
    numeric = [
        reference.assign(arm=arm, point=reference.episode_id.map(sensitivity[column]))
        for arm, column in (
            ("R_levels", "matched_weather_levels"),
            ("R_vintages", "matched_weather_vintages"),
        )
    ]
    raw = pd.concat([raw, frozen_xgb, *numeric], ignore_index=True)
    scope = ["episode_id", "actual", "target_release"]
    combined = raw.merge(sample[scope], on="episode_id", validate="many_to_one").merge(
        narrative[["episode_id", "direction"]], on="episode_id", validate="many_to_one"
    )
    note = json.loads((ROOT / "frozen.json").read_text())["fixed_correction"]
    evaluate = combined[combined.partition.eq("evaluation")]
    basis = evaluate[evaluate.arm.eq("T01")].set_index("episode_id")
    piv = evaluate.pivot(index="episode_id", columns="arm", values="point").reindex(basis.index)
    shift = note["weight"] * (piv[note["arm"]] - piv.T02)
    corrected = basis.copy()
    corrected["point"] += shift
    corrected[QCOLS] = corrected[QCOLS].add(shift, axis="index")
    corrected["arm"] = "T01_correction"
    combined = pd.concat([combined, corrected.reset_index()], ignore_index=True)
    return combined, sample, narrative


def cohort_filters(part):
    general = part["sample"].eq("representative")
    transition = part.wind_turn | part.front_like_signal
    auction_tail = part.auction.le(0) | part.auction.ge(200)
    eventful = auction_tail | transition | part.rapid_wind_revision | part.rapid_solar_revision
    return {
        "representative": general,
        "event_enriched": ~general,
        "ordinary_representative": general & ~eventful,
        "verified_revisions": part.revision_supported,
        "current_vintage_only": ~part.revision_supported,
        "wind_revision": part.rapid_wind_revision,
        "solar_revision": part.rapid_solar_revision,
        "wind_turn_or_front": transition,
        "known_auction_tail": auction_tail,
        "negative_price_ex_post": part.actual.lt(0),
        "spike_200_ex_post": part.actual.ge(200),
        "large_spread_ex_post": (part.actual - part.auction).abs().ge(100),
        "upward_hypothesis": part.direction.eq("upward"),
        "downward_hypothesis": part.direction.eq("downward"),
        "unspecified_hypothesis": part.direction.eq("unspecified"),
    }


def paired_results(combined, cfg):
    pairs, shifts = [], []
    for partition, split in combined.groupby("partition"):
        for label, valid in cohort_filters(split).items():
            group = split.loc[valid]
            if group.empty:
                continue
            point = group.pivot(index="episode_id", columns="arm", values="point")
            targets = (
                group.drop_duplicates("episode_id").set_index("episode_id").reindex(point.index)
            )
            for left, right, purpose in PAIRS:
                if left not in point or right not in point:
                    continue
                eligible = point[left].notna() & point[right].notna()
                if eligible.sum() < 2:
                    continue
                a, b, y = (
                    point.loc[eligible, left].to_numpy(),
                    point.loc[eligible, right].to_numpy(),
                    targets.loc[eligible, "actual"].to_numpy(),
                )
                dates = targets.loc[eligible, "issue"].dt.floor("D").dt.tz_localize(None)
                kwargs = {
                    "seed": cfg["seed"],
                    "draws": cfg["bootstrap_draws"],
                    "days": cfg["bootstrap_days"],
                }
                mae = np.abs(a - y) - np.abs(b - y)
                row = {
                    "partition": partition,
                    "cohort": label,
                    "arm": left,
                    "reference": right,
                    "purpose": purpose,
                }
                pairs.append(
                    {
                        **row,
                        **paired(dates, mae, **kwargs),
                        "left_mae": np.abs(a - y).mean(),
                        "right_mae": np.abs(b - y).mean(),
                    }
                )
                moved = a - b
                signed = paired(dates, moved, **kwargs)
                direction = targets.loc[eligible, "direction"].map({"upward": 1, "downward": -1})
                stated = direction.notna().to_numpy()
                alignment = (
                    np.mean(np.sign(moved[stated]) == direction.to_numpy()[stated])
                    if left == "T07" and stated.any()
                    else np.nan
                )
                shifts.append(
                    {
                        **row,
                        **signed,
                        "mean_price_shift": moved.mean(),
                        "mean_absolute_price_shift": np.abs(moved).mean(),
                        "p95_absolute_shift": np.quantile(np.abs(moved), 0.95),
                        "max_absolute_shift": np.max(np.abs(moved)),
                        "share_absolute_shift_gt_50": np.mean(np.abs(moved) > 50),
                        "share_absolute_shift_gt_100": np.mean(np.abs(moved) > 100),
                        "stated_direction_alignment": alignment,
                        "left_bias": (a - y).mean(),
                        "right_bias": (b - y).mean(),
                    }
                )
    for name, rows in [("paired", pairs), ("bias-and-shifts", shifts)]:
        frame = pd.DataFrame(rows)
        frame["holm_p"] = frame.groupby(["partition", "cohort"]).p.transform(holm)
        frame.to_csv(ROOT / f"{name}.csv", index=False)


def summarize(combined):
    scale = pd.read_parquet(
        "data/processed/market_panel.parquet", columns=["actual_price", "target_observed_at"]
    )
    weekly = (
        scale.loc[scale.target_observed_at < "2025-01-01", "actual_price"].diff(672).abs().mean()
    )
    values, times = [], []
    for partition, phase in combined.groupby("partition"):
        common = set.intersection(
            *[
                set(phase.loc[phase.arm.eq(k) & phase["sample"].eq("representative"), "episode_id"])
                for k in ("T02", "T03", "T03L", "T04", "T05", "T06", "T07", "T08", "T12", "T13")
            ]
        )
        sections = {**cohort_filters(phase), "matched_styles": phase.episode_id.isin(common)}
        for label, mask in sections.items():
            for arm, part in phase[mask].groupby("arm"):
                base = scores(part, weekly)
                extreme = (part.actual < 0) | (part.actual >= 200)
                base["extreme_mae"] = (
                    (part.loc[extreme, "point"] - part.loc[extreme, "actual"]).abs().mean()
                )
                base["extreme_n"] = int(extreme.sum())
                values.append({"partition": partition, "cohort": label, "arm": arm, **base})
        for arm, part in phase.groupby("arm"):
            times.append(
                {
                    "partition": partition,
                    "arm": arm,
                    "n": len(part),
                    "mean_seconds": part.seconds.mean(),
                    "p95_seconds": part.seconds.quantile(0.95),
                    "total_seconds": part.seconds.sum(),
                    "missing_translation_n": int(part.translation_missing.sum()),
                }
            )
    pd.DataFrame(values).to_csv(ROOT / "scores.csv", index=False)
    pd.DataFrame(times).to_csv(ROOT / "timings.csv", index=False)


def describe_samples(sample):
    eligible = pd.read_parquet(ROOT / "eligible-origins.parquet")
    cfg = yaml.safe_load(CONFIG.read_text())
    eligible = eligible[
        eligible.weather_supported & eligible.effective_steps.le(cfg["prediction_quarters"])
    ]
    comparison = pd.concat([eligible.assign(sample="eligible_census"), sample], ignore_index=True)
    stats = []
    for (period, design), group in comparison.groupby(["partition", "sample"]):
        auction = group.auction
        delivery = group.delivery.dt.tz_convert("Europe/Berlin")
        extremes = (group.actual < 0) | (group.actual >= 200)
        stats.append(
            {
                "partition": period,
                "sample": design,
                "n": len(group),
                "first_issue": group.issue.min(),
                "last_issue": group.issue.max(),
                "distinct_issue_days": group.issue.dt.floor("D").nunique(),
                "local_months": delivery.dt.month.nunique(),
                "weekend_share": delivery.dt.day_of_week.ge(5).mean(),
                "overnight_share": delivery.dt.hour.lt(6).mean(),
                "auction_median_eur_mwh": auction.median(),
                "auction_tail_share": (auction.le(0) | auction.ge(200)).mean(),
                "realized_extreme_share": extremes.mean(),
                "verified_revision_share": group.revision_supported.mean(),
                "rapid_wind_revision_share": group.rapid_wind_revision.mean(),
                "rapid_solar_revision_share": group.rapid_solar_revision.mean(),
            }
        )
    pd.DataFrame(stats).to_csv(ROOT / "sample-representativeness.csv", index=False)


def replay(combined, sample, narrative, cfg):
    no_text = combined[combined.arm.eq("T02")].set_index("episode_id").point
    combined["point_delta_no_text"] = combined.point - combined.episode_id.map(no_text)
    visible = combined[combined.partition.eq("evaluation")].drop(
        columns=["actual", "target_release"]
    )
    visible = visible.merge(
        narrative,
        on=["episode_id", "issue", "delivery"],
        validate="many_to_one",
        suffixes=("", "_briefing"),
    )
    evaluated = combined[combined.partition.eq("evaluation")].copy()
    evaluated["text_improvement_ae"] = (
        evaluated.episode_id.map(no_text) - evaluated.actual
    ).abs() - (evaluated.point - evaluated.actual).abs()
    published = evaluated[
        ["episode_id", "arm", "delivery", "target_release", "actual", "text_improvement_ae"]
    ]
    save_frame(ROOT / "replay-issued.parquet", visible)
    save_frame(ROOT / "replay-releases.parquet", published.sort_values("target_release"))
    assert (published.target_release > published.delivery).all()
    source = pd.read_parquet(ROOT / "historical-documents.parquet")
    documents = []
    for row in narrative.itertuples():
        for ident in [*row.operational_source_ids, *row.background_source_ids]:
            document = source[source.document_id.eq(ident)].copy()
            document["episode_id"], document["query_issue"] = row.episode_id, row.issue
            documents.append(document)
    if documents:
        docs = pd.concat(documents, ignore_index=True)
        assert (pd.to_datetime(docs.available, utc=True) <= docs.query_issue).all()
        save_frame(ROOT / "replay-document-evidence.parquet", docs)
    counts = narrative.merge(
        sample[["episode_id", "partition", "sample"]], on="episode_id", validate="one_to_one"
    )
    coverage = (
        counts.assign(
            operational=counts.operational_source_ids.map(len).gt(0),
            background=counts.background_source_ids.map(len).gt(0),
        )
        .groupby("partition")
        .agg(
            n=("episode_id", "size"),
            operational=("operational", "sum"),
            background=("background", "sum"),
        )
    )
    distinct = counts[["partition", "operational_source_ids"]].explode("operational_source_ids")
    coverage["operational_source_ids"] = distinct.groupby(
        "partition"
    ).operational_source_ids.nunique()
    coverage["minimum_operational_coverage_met"] = coverage.operational.ge(
        cfg["fit_minimum_operational_origins"]
    ) & coverage.operational_source_ids.ge(cfg["fit_minimum_unique_operational_events"])
    coverage.to_csv(ROOT / "news-coverage.csv")


def weather_replay(narrative):
    evidence = pd.read_parquet(ROOT / "weather-evidence.parquet")
    evidence = evidence[evidence.episode_id.isin(narrative.episode_id)].copy()
    duration = pd.read_parquet(ROOT / "weather-event-duration.parquet")
    keys = ["episode_id", "location", "valid_hour"]
    fields = ["wind_revision_expected_hours", "solar_revision_expected_hours"]
    evidence = evidence.merge(duration[[*keys, *fields]], on=keys, validate="one_to_one")
    evidence["revision_confidence"] = np.where(
        evidence.old_available_at.notna(), "two_verified_vintages", "current_only"
    )
    grouped = evidence.groupby("episode_id")
    evidence["wind_revision_sites"] = grouped.rapid_wind_revision.transform("sum")
    evidence["solar_revision_sites"] = grouped.rapid_solar_revision.transform("sum")
    wind = evidence.change_old_wind_speed_100m
    counts = wind.groupby(evidence.episode_id).agg(["min", "max"])
    conflict = (counts["min"] < 0) & (counts["max"] > 0)
    evidence["cross_site_wind_revision_conflict"] = evidence.episode_id.map(conflict)
    evidence["site_briefing"] = [describe_site(site) for site in evidence.itertuples()]
    save_frame(ROOT / "replay-weather-evidence.parquet", evidence)


def verify(sample, narrative):
    sample = sample.set_index("episode_id")
    n = narrative.set_index("episode_id")
    for row in n.itertuples():
        for release in row.analogue_releases:
            if pd.Timestamp(release) > row.issue:
                raise ValueError("unreleased analogue in native briefing")
        if pd.notna(row.donor_release) and row.donor_release > row.issue:
            raise ValueError("future placebo input")
        if row.weather_run_release > row.issue:
            raise ValueError("future weather input")
    evidence = pd.read_parquet(ROOT / "weather-evidence.parquet")
    count = 0
    for identifier, rows in evidence[evidence.episode_id.isin(n.index)].groupby("episode_id"):
        values = weather_fact_vector(rows)
        np.testing.assert_array_equal(values, n.loc[identifier, "numerical_vector"])
        variants, direction = weather_language(values)
        for arm, field in (
            ("T04", "narrative_factual"),
            ("T05", "narrative_revision"),
            ("T06", "narrative_informed"),
            ("T07", "narrative_directional"),
        ):
            assert variants[arm] == n.loc[identifier, field]
        assert direction == n.loc[identifier, "direction"]
        count += 1
    translations = []
    for path in (ROOT / "experiments").glob("*/*/*.json"):
        x = json.loads(path.read_text())
        assert ForecastTexts.load(path).text_version == x["text_version"]
        for key, item in x["items"].items():
            row = sample.loc[key]
            cutoff = pd.Timestamp(item["cutoff"], tz="UTC")
            assert cutoff == row.last_delivery
            for statement in item["statements"]:
                assert statement["variate"] == "target" and not statement["value_hints"]
                first, last = statement["episodes"][0]
                assert 0 <= first <= last < x["prediction_length"]
                assert cutoff + pd.Timedelta(minutes=15 * (first + 1)) == row.delivery
                started = perf_counter()
                recreated = translate(
                    row, statement["sentence"], x["prediction_length"], x["text_version"]
                )
                assert recreated.statements[0].episodes == ((first, last),)
                translations.append(
                    {
                        "episode_id": key,
                        "issue": row.issue,
                        "delivery": row.delivery,
                        "partition": path.parent.parent.name,
                        "arm": path.parent.name,
                        "cutoff": cutoff,
                        "text_version": x["text_version"],
                        "sentence": statement["sentence"],
                        "target": "ID-AEP minus day-ahead",
                        "first_step": first,
                        "last_step": last,
                        "duration_minutes": (last - first + 1) * 15,
                        "conditional_direction": (
                            n.loc[key, "direction"] if path.parent.name == "T07" else "unspecified"
                        ),
                        "statement_seconds": perf_counter() - started,
                        "source_file": path.relative_to(ROOT).as_posix(),
                    }
                )
    translated = pd.DataFrame(translations)
    save_frame(ROOT / "replay-translations.parquet", translated)
    query = pd.read_parquet(ROOT / "replay-issued.parquet")
    outcome = pd.read_parquet(ROOT / "replay-releases.parquet")
    a, b = query.issue.min(), outcome.target_release.max()
    before = replay_at(query, outcome, a)
    after = replay_at(query, outcome, b)
    assert len(before) > 0 and before.actual.isna().all()
    assert len(after) == len(outcome) and after.actual.notna().all()
    assert replay_at(query, outcome, a).equals(before)
    assert (
        verify_baseline() == json.loads((ROOT / "preparation.json").read_text())["baseline_sha256"]
    )
    json_file(
        ROOT / "verification.json",
        {
            "verified_unique_briefings": count,
            "verified_native_statements": len(translated),
            "deterministic_translation_total_seconds": translated.statement_seconds.sum(),
            "deterministic_translation_mean_seconds": translated.statement_seconds.mean(),
            "free_form_translator_calls": 0,
            "phase5a_baseline_unchanged": True,
            "rewind_hides_later_targets": True,
            "forecast_arm_status": {
                k: "data-limited: no eligible historical operational sample"
                for k in ("T09", "T10", "T11")
            },
        },
    )


def main():
    cfg = yaml.safe_load(CONFIG.read_text())
    combined, sample, narrative = ledger()
    paired_results(combined, cfg)
    summarize(combined)
    describe_samples(sample)
    replay(combined, sample, narrative, cfg)
    weather_replay(narrative)
    verify(sample, narrative)
    save_frame(ROOT / "scoring-rows.parquet", combined)
    print(
        pd.read_csv(ROOT / "scores.csv")
        .query("partition == 'evaluation' and cohort == 'representative'")[
            ["arm", "n", "mae", "bias", "wis"]
        ]
        .sort_values("mae")
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
