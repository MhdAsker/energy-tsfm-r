"""Freeze Phase 6 cohorts and verified source evidence before model scoring."""

import hashlib

import numpy as np
import pandas as pd
from phase5_signals import ROOT as PHASE5
from phase5a_zero_shot import ROOT as PHASE5A
from phase5b_news import import_history
from phase5b_prepare import analogue_records, representative, verify_baseline
from phase6_native import CONFIG, PHASE5B, ROOT, settings
from run_phase2 import json_file, save_frame

from intelligence.market_narrator import briefing
from news.relevance import contextual_documents, operational_documents


def register(cfg, old, eligible):
    rng = np.random.default_rng(cfg["seed"])
    sample = old.assign(
        phase6_cohort=old["sample"].where(old["sample"].eq("representative"), "event_enriched")
    ).copy()
    extra = eligible.loc[
        eligible.partition.eq("evaluation")
        & eligible.weather_supported
        & eligible.effective_steps.le(cfg["prediction_quarters"])
        & ~eligible.episode_id.isin(old.episode_id)
    ]
    draw = representative(extra, cfg["expanded_representative_n"], rng)
    addition = extra.loc[draw].assign(sample="representative", phase6_cohort="expansion")
    sample = pd.concat([sample, addition], ignore_index=True).sort_values("issue")
    sample["phase6_panel"] = False
    for partition, count in (
        ("development", cfg["development_n"]),
        ("validation", cfg["validation_representative_n"]),
    ):
        subset = sample[sample.partition.eq(partition) & sample["sample"].eq("representative")]
        ix = np.linspace(0, len(subset) - 1, num=count).round().astype(int)
        sample.loc[subset.index[ix], "phase6_panel"] = True
    enriched = sample[sample.partition.eq("validation") & sample.phase6_cohort.eq("event_enriched")]
    chosen = enriched.groupby("sample", sort=True).head(cfg["validation_enriched_n"] // 4)
    sample.loc[chosen.index, "phase6_panel"] = True
    validation = sample[sample.partition.eq("validation") & sample.revision_supported]
    ix = np.linspace(0, len(validation) - 1, cfg["validation_diagnostic_n"]).round().astype(int)
    sample["phase6_diagnostic"] = sample.index.isin(validation.index[ix])
    return sample.reset_index(drop=True)


def evidence_frame(sample, old_narrative, weather, durations, docs):
    additions = sample[~sample.episode_id.isin(old_narrative.episode_id)]
    analogues = analogue_records(additions, weather)
    weather = weather[weather.episode_id.isin(sample.episode_id)].merge(
        durations[
            [
                "episode_id",
                "location",
                "wind_revision_expected_hours",
                "solar_revision_expected_hours",
            ]
        ],
        on=["episode_id", "location"],
        validate="one_to_one",
    )
    existing = old_narrative.set_index("episode_id")
    quantile_keys = ["analogue_fixed_q0.05", "analogue_fixed_q0.5", "analogue_fixed_q0.95"]
    dense = pd.read_parquet(
        PHASE5A / "dense-forecasts.parquet", columns=["episode_id", *quantile_keys]
    ).set_index("episode_id")
    earlier = pd.read_parquet(PHASE5 / "origins.parquet", columns=["episode_id"])
    with np.load(PHASE5 / "signals.npz") as cached:
        past = pd.DataFrame(
            cached["analog_quantiles"][:, 0, :][:, [0, 3, 6]],
            index=earlier.episode_id,
            columns=quantile_keys,
        )
    quantiles = dense.combine_first(past)
    sites = dict(tuple(weather.groupby("episode_id")))
    result = []
    for origin in sample.itertuples():
        group = sites[origin.episode_id]
        if origin.episode_id in existing.index:
            row = existing.loc[origin.episode_id].to_dict()
        else:
            found = analogues.get(origin.episode_id)
            row = briefing(
                origin,
                group,
                found,
                operational_documents(docs, origin.issue, origin.delivery),
                contextual_documents(docs, origin.issue),
            )
            row.update(
                analogue_dates=found["display_dates"],
                analogue_releases=found["releases"],
                analogue_spreads=found["spreads"],
                donor_vector=None,
                donor_issue=pd.NaT,
                donor_release=pd.NaT,
            )
        north = group.set_index("location").loc["north_onshore"]
        sea = group.set_index("location").loc["north_sea"]
        south = group.set_index("location").loc["south"]
        active = (
            north.wind_revision_expected_hours,
            sea.wind_revision_expected_hours,
            south.solar_revision_expected_hours,
        )
        on, offshore, solar, old_on, old_offshore, old_solar = row["numerical_vector"]
        revisions = np.array([on - old_on, offshore - old_offshore, (solar - old_solar) / 50])
        med = np.nanmedian(revisions) if np.isfinite(revisions).any() else np.nan
        sign = 1 if row["direction"] == "upward" else -1 if row["direction"] == "downward" else 0
        conflict = bool((revisions >= 1).any() and (revisions <= -1).any())
        strength = float(np.nansum(np.abs(revisions)))
        tag = "supported" if np.isfinite(med) else "missing_vintage"
        signed = tuple(int(np.sign(x)) if np.isfinite(x) else 0 for x in revisions)
        low, median, high = quantiles.loc[origin.episode_id].to_numpy() - origin.auction
        if not (group.new_available_at.dropna() <= origin.issue).all():
            raise ValueError("Phase 6 evidence includes a future weather run")
        if any(pd.Timestamp(x) > origin.issue for x in row["analogue_releases"]):
            raise ValueError("Phase 6 evidence includes an unreleased historical analogue")
        result.append(
            {
                **row,
                "episode_id": origin.episode_id,
                "spread_hypothesis": sign,
                "expected_revision_hours": int(max(active)),
                "revision_evidence": tag,
                "weather_conflict": conflict,
                "revision_strength": strength,
                "revision_signs": signed,
                "yesterday_wind": float(north.yesterday_wind_speed_100m),
                "auction_wind_change": float(north.change_auction_wind_speed_100m),
                "seasonal_wind_change": float(north.seasonal_anomaly_wind_speed_100m),
                "next_hour_wind_ramp": float(north.ramp_wind_speed_100m),
                "low_resource_hours": int(north.persistent_low_wind_solar_hours),
                "archive_gap_hours": float(north.run_gap_hours),
                "forecast_age_hours": float(north.forecast_age_hours),
                "auction": float(origin.auction),
                "analogue_low": float(low),
                "analogue_median": float(median),
                "analogue_high": float(high),
            }
        )
    return pd.DataFrame(result), weather


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = settings()
    frozen = verify_baseline()
    origin_file = PHASE5B / "experiment-sample.parquet"
    prior = pd.read_parquet(origin_file)
    eligible = pd.read_parquet(PHASE5B / "eligible-origins.parquet")
    sample = register(cfg, prior, eligible)
    previous = pd.read_parquet(PHASE5B / "narratives.parquet")
    evidence, weather = evidence_frame(
        sample,
        previous,
        pd.read_parquet(PHASE5B / "weather-evidence.parquet"),
        pd.read_parquet(PHASE5B / "weather-event-duration.parquet"),
        import_history(),
    )
    for row in sample.itertuples():
        if not row.last_release <= row.issue < row.delivery < row.target_release:
            raise ValueError("Issue time does not separate eligible history from the future target")
    save_frame(ROOT / "origins.parquet", sample)
    save_frame(ROOT / "source-evidence.parquet", evidence)
    save_frame(ROOT / "weather-evidence.parquet", weather)
    combined = sample.groupby(["partition", "phase6_cohort"]).agg(
        n=("episode_id", "size"),
        validation_panel=("phase6_panel", "sum"),
        diagnostic_panel=("phase6_diagnostic", "sum"),
    )
    combined.to_csv(ROOT / "registration-counts.csv")
    json_file(
        ROOT / "registration.json",
        {
            "phase5a_identity": frozen,
            "phase5b_sample_sha256": hashlib.sha256(origin_file.read_bytes()).hexdigest(),
            "protocol_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
            "source_evidence_sha256": hashlib.sha256(
                (ROOT / "source-evidence.parquet").read_bytes()
            ).hexdigest(),
            "n": len(sample),
            "uses_2027_targets": False,
        },
    )
    print(combined.to_string(), flush=True)


if __name__ == "__main__":
    main()
