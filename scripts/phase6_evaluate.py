"""Matched statistical evaluation, linguistic sensitivity and causal replay export."""

import json

import numpy as np
import pandas as pd
from chronos.chronos3.text import ForecastTexts
from phase5a_evaluate import paired
from phase5a_zero_shot import ROOT as PHASE5A
from phase5b_prepare import verify_baseline
from phase6_native import PHASE5B, ROOT, settings
from run_phase2 import json_file, save_frame

from energy_tsfm_r.evaluation.phase2 import QCOLS, holm, scores
from intelligence.replay import replay_at

MARKET_COHORTS = {
    "representative": lambda g: g.phase6_cohort.eq("representative"),
    "enriched": lambda g: g.phase6_cohort.eq("event_enriched"),
    "expansion": lambda g: g.phase6_cohort.eq("expansion"),
    "verified_revision": lambda g: g.revision_supported,
    "wind_revision": lambda g: g.rapid_wind_revision,
    "solar_revision": lambda g: g.rapid_solar_revision,
    "conflicting_weather": lambda g: g.weather_conflict,
    "realized_extreme": lambda g: g.actual.lt(0) | g.actual.ge(200),
}


def aliases(frame, lock):
    duplicates = [
        frame[frame.arm.eq(lock[name])].assign(arm=name) for name in ("vocabulary", "analogue")
    ]
    return pd.concat([frame, *duplicates], ignore_index=True)


def add_adapted(frame, lock):
    keys = ["partition", "episode_id"]
    a06 = frame[frame.arm.eq("A06")].set_index(keys)
    points = frame.pivot(index=keys, columns="arm", values="point").reindex(a06.index)
    info = lock["adapted"]
    candidate = points[info["arm"]]
    active = frame.loc[frame.arm.eq(info["arm"])].set_index(keys).translated.reindex(a06.index)
    shift = info["weight"] * (candidate - points.S0).where(active.eq(True), 0).fillna(0)
    adjusted = a06.copy()
    adjusted["point"] += shift
    adjusted[QCOLS] = adjusted[QCOLS].add(shift, axis="index")
    adjusted["translated"] = shift.ne(0)
    adjusted["arm"] = "adapted_correction"
    adjusted["family"] = "adaptation"
    return pd.concat([frame, adjusted.reset_index()], ignore_index=True)


def load():
    sample = pd.read_parquet(ROOT / "origins.parquet")
    lock = json.loads((ROOT / "validation-lock.json").read_text())
    paths = [
        ROOT / f"forecasts-{part}.parquet" for part in ("development", "validation", "evaluation")
    ]
    issued = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    if "actual" in issued or "target_release" in issued or issued.offline.any():
        raise ValueError("An empirical forecast includes offline or release-only information")
    dense = pd.read_parquet(
        PHASE5A / "dense-forecasts.parquet", columns=["episode_id", "B8_point", "B2_point"]
    ).set_index("episode_id")
    for arm, source in (("B8", "B8_point"), ("XGBoost", "B2_point")):
        use = issued.arm.eq(arm) & issued.partition.eq("evaluation")
        issued.loc[use, "point"] = issued.loc[use, "episode_id"].map(dense[source])
    issued = add_adapted(aliases(issued, lock), lock)
    parity = ROOT / "same-neighbor-residual.parquet"
    if parity.exists():
        archived = pd.read_parquet(parity).set_index("episode_id").same_neighbor_residual
        adapted = issued[issued.arm.eq("A06")].copy()
        correction = adapted.episode_id.map(archived)
        if correction.isna().any():
            raise ValueError("Same-neighbor residual is missing an adapted forecast origin")
        adapted["point"] += correction
        adapted[QCOLS] = adapted[QCOLS].add(correction, axis="index")
        adapted["arm"] = "same_neighbor_residual"
        issued = pd.concat([issued, adapted], ignore_index=True)
    offline = pd.read_parquet(ROOT / "offline-diagnostic-forecasts.parquet")
    extra = ROOT / "offline-supplements.parquet"
    if extra.exists():
        offline = pd.concat([offline, pd.read_parquet(extra)], ignore_index=True)
    if not offline.offline.all():
        raise ValueError("Diagnostic forecast not marked as offline")
    outcomes = sample[["episode_id", "actual", "target_release"]]
    signed_weather = pd.read_parquet(
        ROOT / "source-evidence.parquet", columns=["episode_id", "weather_conflict"]
    )
    forecast = issued.merge(outcomes, on="episode_id", validate="many_to_one").merge(
        signed_weather, on="episode_id", validate="many_to_one"
    )
    offline = offline.merge(outcomes, on="episode_id", validate="many_to_one")
    return forecast, offline, lock, sample


def effects(groups, comparisons, cfg):
    output = []
    for (period, cohort), frame in groups.items():
        point = frame.pivot(index="episode_id", columns="arm", values="point")
        observed = frame.drop_duplicates("episode_id").set_index("episode_id").reindex(point.index)
        for family, arm, base in comparisons:
            if arm not in point or base not in point:
                continue
            good = point[arm].notna() & point[base].notna()
            if good.sum() < 2:
                continue
            x, r, y = [s[good].to_numpy() for s in (point[arm], point[base], observed.actual)]
            when = observed.loc[good, "issue"].dt.floor("D").dt.tz_localize(None)
            settings = {
                "seed": cfg["seed"],
                "draws": cfg["bootstrap_draws"],
                "days": cfg["bootstrap_days"],
            }
            loss = np.abs(x - y) - np.abs(r - y)
            moved = x - r
            result = paired(when, loss, **settings)
            movement = paired(when, moved, **settings)
            output.append(
                {
                    "partition": period,
                    "cohort": cohort,
                    "comparison_family": family,
                    "arm": arm,
                    "reference": base,
                    "left_mae": np.abs(x - y).mean(),
                    "right_mae": np.abs(r - y).mean(),
                    **result,
                    "signed_shift": moved.mean(),
                    "shift_lo_7d": movement["lo_7d"],
                    "shift_hi_7d": movement["hi_7d"],
                    "mean_abs_shift": np.abs(moved).mean(),
                    "max_abs_shift": np.abs(moved).max(),
                    "left_bias": (x - y).mean(),
                    "right_bias": (r - y).mean(),
                }
            )
    table = pd.DataFrame(output)
    table["holm_p"] = table.groupby(["partition", "cohort", "comparison_family"]).p.transform(holm)
    return table


def summarize(groups):
    summary = []
    for (part, cohort), group in groups.items():
        baseline = group.loc[group.arm.isin(["S0", "diagnostic_S0"])].set_index("episode_id").point
        for arm, frame in group.groupby("arm"):
            result = scores(frame, np.nan)
            result.pop("mase_weekly")
            delta = frame.point - frame.episode_id.map(baseline)
            declared = frame.hypothesis_sign.fillna(0).ne(0)
            valid = declared & delta.notna()
            agreement = (np.sign(delta[valid]) == frame.loc[valid, "hypothesis_sign"]).mean()
            extreme = frame.actual.lt(0) | frame.actual.ge(200)
            rows = (
                frame[
                    [
                        "token_count",
                        "native_token_count",
                        "forecast_seconds",
                        "encoder_seconds",
                        "translation_seconds",
                        "rss_bytes",
                    ]
                ]
                .mean()
                .to_dict()
            )
            summary.append(
                {
                    "partition": part,
                    "cohort": cohort,
                    "arm": arm,
                    **result,
                    "translation_n": int(frame.translated.eq(True).sum()),
                    "declared": int(valid.sum()),
                    "directional_compliance": agreement,
                    "extreme_n": int(extreme.sum()),
                    "extreme_mae": (frame.loc[extreme, "point"] - frame.loc[extreme, "actual"])
                    .abs()
                    .mean(),
                    "absolute_shift_gt_50_share": delta.abs().gt(50).mean(),
                    "absolute_shift_gt_100_share": delta.abs().gt(100).mean(),
                    "abs_shift_mean": delta.abs().mean(),
                    "max_abs_shift": delta.abs().max(),
                    **rows,
                }
            )
    return pd.DataFrame(summary)


def efficiency(summary, offline):
    choices = summary[
        (summary.partition == "offline") & summary.arm.str.match("^(same|add)_facts_")
    ].copy()
    choices["design"] = choices.arm.str.rsplit("_", n=1).str[0]
    choices["budget"] = choices.arm.str.rsplit("_", n=1).str[1].astype(int)
    base = summary[(summary.partition == "offline") & summary.arm.eq("diagnostic_S0")].iloc[0]
    choices["mae_gain"] = base.mae - choices.mae
    choices["gain_per_token"] = choices.mae_gain / choices.token_count
    choices["added_seconds"] = (
        choices.forecast_seconds + choices.translation_seconds - base.forecast_seconds
    )
    choices["gain_per_added_second"] = choices.mae_gain / choices.added_seconds
    choices["pareto"] = False
    for _, group in choices.groupby("design"):
        for row in group.itertuples():
            slower = group.added_seconds.le(row.added_seconds)
            worse = group.mae.le(row.mae)
            strict = group.mae.lt(row.mae) | group.added_seconds.lt(row.added_seconds)
            choices.loc[row.Index, "pareto"] = not (slower & worse & strict).any()
    choices.to_csv(ROOT / "text-efficiency.csv", index=False)
    points = offline.pivot(index="episode_id", columns="arm", values="point")
    matched = points[["paraphrase_a", "paraphrase_b", "paraphrase_c"]].dropna()
    span = matched.max(axis=1) - matched.min(axis=1)
    matched["population_std"] = matched.std(axis=1, ddof=0)
    matched["range"] = span
    save_frame(ROOT / "paraphrase-sensitivity.parquet", matched.reset_index())
    matched[["population_std", "range"]].describe().to_csv(ROOT / "paraphrase-sensitivity.csv")


def collect_translations(forecast, sample):
    mapping = sample.set_index("episode_id")
    rows = []
    root = ROOT / "batches"
    for path in root.glob("*/*/*/[0-9][0-9][0-9][0-9].json"):
        artifact = ForecastTexts.load(path)
        for key, entry in artifact.items.items():
            origin = mapping.loc[key]
            cutoff = pd.Timestamp(entry.cutoff, tz="UTC")
            assert cutoff == origin.last_delivery
            for sentence in entry.statements:
                if sentence.variate != "target":
                    raise ValueError("Archived steering targets a different variable")
                for first, last in sentence.episodes:
                    assert 0 <= first <= last < artifact.prediction_length
                    offline = path.parent.parent.name == "offline"
                    if not offline:
                        assert first <= origin.effective_steps - 1 <= last
                        if sentence.value_hints and path.parent.name != "analogue_waypoint":
                            raise ValueError("A weather statement supplied a target magnitude")
                    rows.append(
                        {
                            "episode_id": key,
                            "issue": origin.issue,
                            "delivery": origin.delivery,
                            "partition": path.parent.parent.parent.name,
                            "arm": path.parent.name,
                            "offline": offline,
                            "type": sentence.type,
                            "sentence": sentence.sentence,
                            "variate": sentence.variate,
                            "value_hints": list(sentence.value_hints),
                            "first_step": first,
                            "last_step": last,
                            "start_delivery": cutoff + pd.Timedelta(minutes=15 * (first + 1)),
                            "end_delivery": cutoff + pd.Timedelta(minutes=15 * (last + 1)),
                            "target_step": origin.effective_steps - 1,
                            "duration_minutes": 15 * (last - first + 1),
                            "source": path.relative_to(ROOT).as_posix(),
                        }
                    )
    local = pd.DataFrame(rows)
    save_frame(ROOT / "native-translations.parquet", local)
    inherited = pd.read_parquet(PHASE5B / "replay-translations.parquet")
    reuse = forecast[forecast.legacy_arm.fillna("").ne("")][["episode_id", "arm", "legacy_arm"]]
    inherited = reuse.merge(
        inherited,
        left_on=["episode_id", "legacy_arm"],
        right_on=["episode_id", "arm"],
        suffixes=("", "_earlier"),
    )
    save_frame(ROOT / "legacy-native-translations.parquet", inherited)
    return local, inherited


def replay(forecast, offline, sample):
    s0 = forecast[forecast.arm.eq("S0")].set_index("episode_id").point
    forecast["native_no_text"] = forecast.episode_id.map(s0)
    forecast["text_delta"] = forecast.point - forecast.native_no_text
    forecast["incremental_usefulness"] = (forecast.actual - forecast.native_no_text).abs() - (
        forecast.actual - forecast.point
    ).abs()
    replay = forecast[forecast.partition.eq("evaluation")].copy()
    comparison = [
        "episode_id",
        "arm",
        "delivery",
        "target_release",
        "actual",
        "incremental_usefulness",
    ]
    release = replay[comparison].rename(columns={"incremental_usefulness": "text_improvement_ae"})
    issue = replay.drop(columns=["target_release", "actual", "incremental_usefulness"])
    text = pd.read_parquet(ROOT / "source-evidence.parquet")
    issue = issue.merge(
        text,
        on=["episode_id", "issue", "delivery", "auction"],
        validate="many_to_one",
        suffixes=("", "_source"),
    )
    assert not issue.offline.any() and (release.target_release > release.delivery).all()
    first = replay_at(issue, release, issue.issue.min())
    last = replay_at(issue, release, release.target_release.max())
    assert len(first) and first.actual.isna().all() and last.actual.notna().all()
    assert replay_at(issue, release, issue.issue.min()).equals(first)
    save_frame(ROOT / "replay-issued.parquet", issue)
    save_frame(ROOT / "replay-releases.parquet", release.sort_values("target_release"))
    save_frame(ROOT / "empirical-scoring.parquet", forecast)
    save_frame(ROOT / "offline-scoring.parquet", offline)
    local, inherited = collect_translations(forecast, sample)
    registration = json.loads((ROOT / "registration.json").read_text())
    assert verify_baseline() == registration["phase5a_identity"]
    earlier = pd.concat(
        [
            pd.read_parquet(PHASE5B / f"forecasts-{split}.parquet")
            for split in ("development", "validation", "evaluation")
        ],
        ignore_index=True,
    )
    prior = earlier[earlier.arm.eq("T02")].set_index("episode_id").point
    no_text_common = s0.index.intersection(prior.index)
    np.testing.assert_allclose(
        s0.loc[no_text_common], prior.loc[no_text_common], atol=0.005, rtol=3e-4
    )
    np.testing.assert_array_equal(
        forecast[forecast.arm.eq("phase5b")].set_index("episode_id").point.sort_index(),
        earlier.query("arm == 'T05'")
        .set_index("episode_id")
        .point.reindex(forecast[forecast.arm.eq("phase5b")].episode_id.sort_values()),
    )
    json_file(
        ROOT / "verification.json",
        {
            "phase5a_baseline_unchanged": True,
            "phase5b_baseline_exact": True,
            "phase5b_no_text_reproduced_n": len(no_text_common),
            "phase5b_no_text_max_absolute_difference": float(
                (s0.loc[no_text_common] - prior.loc[no_text_common]).abs().max()
            ),
            "point_in_time_replay_passes": True,
            "new_native_statement_intervals": len(local),
            "inherited_statement_intervals": len(inherited),
            "offline_forecasting_rows": len(offline),
            "retrospective_issued_rows": len(issue),
            "uses_2027_targets": False,
        },
    )


def analyze_active_cases(forecast, sample, cfg):
    results = []
    for (period, arm), frame in forecast[forecast.translated.eq(True)].groupby(
        ["partition", "arm"]
    ):
        if arm == "adapted_correction":
            continue
        reference = forecast.loc[(forecast.partition == period) & forecast.arm.eq("S0")]
        merged = frame.merge(
            reference[["episode_id", "point"]],
            on="episode_id",
            validate="one_to_one",
            suffixes=("", "_s0"),
        )
        if merged.empty:
            continue
        a = (merged.point - merged.actual).abs()
        b = (merged.point_s0 - merged.actual).abs()
        result = {
            "partition": period,
            "arm": arm,
            "n": len(merged),
            "left_mae": a.mean(),
            "right_mae": b.mean(),
            "delta_mae": (a - b).mean(),
        }
        if len(merged) >= 2:
            result.update(
                paired(
                    merged.issue.dt.floor("D").dt.tz_localize(None),
                    (a - b).to_numpy(),
                    seed=cfg["seed"],
                    days=cfg["bootstrap_days"],
                    draws=cfg["bootstrap_draws"],
                )
            )
        results.append(result)
    pd.DataFrame(results).to_csv(ROOT / "active-statement-effects.csv", index=False)
    if (ROOT / "adapted-latent-forecasts.parquet").exists():
        latent = pd.read_parquet(ROOT / "adapted-latent-forecasts.parquet").merge(
            sample[["episode_id", "actual"]], on="episode_id", validate="many_to_one"
        )
        groups = {(part, "paired_latents"): panel for part, panel in latent.groupby("partition")}
        comparisons = [
            ("same_head", name, "same_window_no_text")
            for name in ("weather_target_text", "analogue_target_text", "A06_exact")
        ]
        effects(groups, comparisons, cfg).to_csv(ROOT / "adapted-latent-paired.csv", index=False)


def prospective_lock(cfg, validation):
    registration = json.loads((ROOT / "native-run.json").read_text())
    names = [validation["vocabulary"], "constrained", validation["analogue"]]
    shadows = {name: registration["core_arms"][name] for name in names}
    json_file(
        ROOT / "prospective-lock.json",
        {
            "issue_start_inclusive": "2027-01-01T00:00:00Z",
            "issue_end_exclusive": "2028-01-01T00:00:00Z",
            "target": "German quarter-hour ID-AEP in EUR/MWh at 60 minutes",
            "context_quarters": cfg["context_quarters"],
            "prediction_quarters": cfg["prediction_quarters"],
            "operational_reference": "Phase 5A day-ahead",
            "reference_arms": ["DA", "A06", "B5", "S0"],
            "shadow_only": shadows,
            "primary_contrasts": [
                ["B5", "A06"],
                *[[name, "S0"] for name in names],
                [validation["analogue"], "B5"],
            ],
            "cohorts": [
                "unconditional_eligible",
                "statement_active",
                "wind_revision",
                "solar_revision",
            ],
            "primary_score": "paired median-forecast MAE",
            "primary_block_days": 7,
            "sensitivity_block_days": cfg["bootstrap_days"],
            "bootstrap_draws": cfg["bootstrap_draws"],
            "inference": "daily HAC, Holm adjustment in text family",
            "baseline_identity": registration["registration"]["phase5a_identity"],
            "chronos_checkpoint": registration["chronos_checkpoint"],
            "chronos_package": registration["chronos_package"],
            "encoder_revision": cfg["encoder_revision"],
            "registered_market_recipe_identity": registration["config"],
            "native_text_version": registration["native_text_version"],
            "historical_news_training_allowed": False,
            "collection_only_news_qualification": {"matched_issues": 25, "distinct_events": 5},
            "observed_2027_targets": 0,
        },
    )


def main():
    cfg = settings()
    forecast, offline, lock, sample = load()
    groups = {
        (part, cohort): split.loc[fn(split)]
        for part, split in forecast.groupby("partition")
        for cohort, fn in MARKET_COHORTS.items()
        if fn(split).any()
    }
    groups["offline", "matched_validation_controls"] = offline
    summary = summarize(groups)
    summary.to_csv(ROOT / "scores.csv", index=False)
    primary = [("primary", a, b) for a, b in cfg["primary_comparisons"]]
    pairs = (
        primary
        + [
            ("representation", name, "S0")
            for name in (
                "factual",
                "temporal",
                "phase5b",
                "economic",
                "directional",
                "briefing",
                "vocab_quarter",
                "vocab_duration",
                "llm",
            )
        ]
        + [
            ("representation", "economic", "phase5b"),
            ("representation", "directional", "economic"),
            ("representation", "uncertainty", "phase5b"),
            ("translation", lock["vocabulary"], "phase5b"),
            ("translation", "vocab_duration", "vocab_quarter"),
            ("translation", "llm", "constrained"),
            ("translation", "constrained", lock["vocabulary"]),
            ("retrieval", "analogue", "analogue_numeric"),
            ("retrieval", "analogue", "residual_numeric"),
            ("retrieval", "analogue", "same_neighbor_residual"),
            ("retrieval", "same_neighbor_residual", "A06"),
            ("retrieval", "analogue_original", "B5"),
            ("retrieval", "B5", "A06"),
            ("retrieval", "analogue_numeric", "A06"),
            *[
                ("retrieval", name, "S0")
                for name in (
                    "analogue_compact",
                    "analogue_detailed",
                    "analogue_uncertain",
                    "analogue_waypoint",
                )
            ],
        ]
        + [
            (fam, name, "diagnostic_S0")
            for name, fam in offline[["arm", "family"]].drop_duplicates().itertuples(index=False)
            if name != "diagnostic_S0"
        ]
        + [
            ("matched_robustness", name, "supported_reference")
            for name in ("reversed", "shifted", "contradictory", "multiple")
        ]
        + [("matched_robustness", name, "factual_reference") for name in ("redundant", "duplicate")]
        + [
            ("matched_robustness", name, "compact_reference")
            for name in ("mismatched", "wrong_magnitude")
        ]
    )
    effects(groups, pairs, cfg).to_csv(ROOT / "paired.csv", index=False)
    efficiency(summary, offline)
    analyze_active_cases(forecast, sample, cfg)
    replay(forecast, offline, sample)
    prospective_lock(cfg, lock)
    print(
        summary.query("partition == 'evaluation' and cohort == 'representative'")[
            ["arm", "n", "mae", "bias", "translation_n"]
        ]
        .sort_values("mae")
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
