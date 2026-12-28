"""Replay public document evidence and fit structured fusion if coverage permits."""

from time import perf_counter

import numpy as np
import pandas as pd
import yaml
from phase4_memory import CONFIG, ROOT
from run_phase2 import json_file, save_frame
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from energy_tsfm_r.retrieval.documents import DocumentIndex, event_features

QUERY = (
    "Germany Strommarkt electricity generation wind solar outage renewable redispatch "
    "grid measures exports forecast transmission interconnector capacity Kraftwerk "
    "Wind Solar Stromerzeugung Ausfall Engpass Netz Reserve"
)


def replay():
    config = yaml.safe_load(CONFIG.read_text())
    docs = pd.read_parquet(ROOT / "documents.parquet")
    sources = pd.read_parquet(ROOT / "document-public-metadata.parquet")
    smard = pd.read_parquet(ROOT / "document-smard-metadata.parquet")
    rows = pd.read_parquet(ROOT / "episodes.parquet")
    started = perf_counter()
    index = DocumentIndex(docs)
    build = (perf_counter() - started) * 1000
    requested = ["train_query", "validation_query", "evaluation_query", "census_probe"]
    query_rows = rows.loc[rows[requested].any(axis=1)]
    usage, evidence = [], []
    for row in query_rows.itertuples():
        query = QUERY
        if np.isfinite(row.wind_speed_ms) and row.wind_speed_ms >= 8:
            query += " weather storm wind Sturm weather warning"
        started = perf_counter()
        for control in ("relevant", "irrelevant", "shuffled"):
            matches = index.search(
                row.issue,
                "DE-LU",
                query,
                days=config["document_recent_days"],
                control=control,
                seed=config["seed"] + int(row.Index),
            )
            f = event_features(matches, row.delivery)
            usage.append(
                {
                    "episode_id": row.episode_id,
                    "issue": row.issue,
                    "delivery": row.delivery,
                    "control": control,
                    "count": len(matches),
                    "age_hours": matches.age_hours.min(),
                    "relevance": matches.relevance.max(),
                    "row": row.Index,
                    **{name: bool(getattr(row, name)) for name in requested},
                    **{f"event_feature_{i}": value for i, value in enumerate(f)},
                }
            )
            if not matches.empty:
                evidence.append(
                    matches.assign(
                        query_episode=row.episode_id,
                        query_issue=row.issue,
                        control=control,
                        rank=np.arange(1, len(matches) + 1),
                    )
                )
        for rec in usage[-3:]:
            rec["three_searches_ms"] = (perf_counter() - started) * 1000
    stats = pd.DataFrame(usage)
    found = pd.concat(evidence, ignore_index=True) if evidence else pd.DataFrame()
    save_frame(ROOT / "document-evidence.parquet", found)
    save_frame(ROOT / "document-replay.parquet", stats)
    count = []
    for split in requested:
        for control in ("relevant", "irrelevant", "shuffled"):
            group = stats[stats[split] & stats.control.eq(control)]
            related = (
                found[found.query_episode.isin(group.episode_id) & found.control.eq(control)]
                if not found.empty
                else pd.DataFrame()
            )
            count.append(
                {
                    "split": split,
                    "control": control,
                    "origins": len(group),
                    "covered": int(group["count"].gt(0).sum()),
                    "distinct_docs": related.document_id.nunique() if len(related) else 0,
                }
            )
    coverage = pd.DataFrame(count)
    coverage.to_csv(ROOT / "document-coverage.csv", index=False)
    operational = docs[docs.source.eq("Webware REMIT IIP")]
    event_checks = []
    for row in operational.itertuples():
        delivery = max(row.event_start, row.available_at_utc + pd.Timedelta(hours=1)).ceil("15min")
        if pd.isna(row.event_end) or delivery >= row.event_end:
            continue
        issue = delivery - pd.Timedelta(hours=1)
        active = index.active_events(issue, "DE-LU", delivery)
        if row.document_id not in set(active.document_id):
            raise ValueError(f"eligible event missing from structured retrieval: {row.document_id}")
        values = event_features(active, delivery)
        event_checks.append(
            {
                "issue": issue,
                "delivery": delivery,
                "document_id": row.document_id,
                "available_at_utc": row.available_at_utc,
                "source_url": row.source_url,
                "active_events": len(active),
                "unavailable_mw": 1000 * values[4],
            }
        )
    pd.DataFrame(event_checks).to_csv(ROOT / "structured-event-checks.csv", index=False)
    applicable = coverage.query("control == 'relevant' and split != 'census_probe'")
    enough = bool(
        (applicable.covered >= config["minimum_document_origins"]).all()
        and (applicable.distinct_docs >= 5).all()
    )
    if enough:
        fit_document_fusion(rows, stats, config)
    metadata = {
        "official_webware_versions": len(sources),
        "official_webware_document_ids": sources.document_id.nunique(),
        "official_webware_german_versions": int(docs.source.eq("Webware REMIT IIP").sum()),
        "webware_publication_first": sources.source_publication_time_utc.min().isoformat(),
        "webware_publication_last": sources.source_publication_time_utc.max().isoformat(),
        "webware_zones": sources.zone.value_counts().to_dict(),
        "official_smard_total": len(smard),
        "admitted": len(docs),
        "official_smard_historical": int(docs.source.eq("Bundesnetzagentur SMARD RSS").sum()),
        "admitted_publication_first": docs.source_publication_time_utc.min().isoformat(),
        "admitted_publication_last": docs.source_publication_time_utc.max().isoformat(),
        "minimum_origins_per_partition": config["minimum_document_origins"],
        "minimum_distinct_documents_per_partition": 5,
        "fit_supported": enough,
        "structured_event_retrieval_checks": len(event_checks),
        "bm25_build_ms": build,
        "bm25_three_queries_median_ms": stats.three_searches_ms.median(),
        "dense_ranking_cost_file": "text-compute.json",
    }
    json_file(ROOT / "document-audit.json", metadata)
    attach_document_diagnostics(stats, enough)
    print(coverage.to_string(index=False), flush=True)


def fit_document_fusion(rows, stats, config):
    features = [f"event_feature_{i}" for i in range(7)]
    relevant = stats[stats.control.eq("relevant") & stats["count"].gt(0)].copy()
    residual = rows.chronological_residual.to_numpy()
    fit = relevant[relevant.train_query]
    val = relevant[relevant.validation_query]
    model = make_pipeline(StandardScaler(with_mean=False), Ridge(alpha=30, fit_intercept=False))
    model.fit(fit[features], residual[fit.row])
    predictions = model.predict(val[features])
    strength = min(
        config["blend_weights"], key=lambda w: np.abs(residual[val.row] - w * predictions).mean()
    )
    combined = relevant[relevant.train_query | relevant.validation_query]
    model.fit(combined[features], residual[combined.row])
    test = stats[stats.evaluation_query | stats.census_probe].copy()
    test["document_correction"] = strength * model.predict(test[features])
    json_file(
        ROOT / "document-head.json",
        {
            "scale": model.named_steps["standardscaler"].scale_.tolist(),
            "weights": model.named_steps["ridge"].coef_.tolist(),
            "strength": strength,
            "train_covered": len(fit),
            "refit_covered": len(combined),
        },
    )
    save_frame(ROOT / "document-corrections.parquet", test)


def attach_document_diagnostics(stats, enough):
    path = ROOT / "diagnostics.parquet"
    if not path.exists():
        return
    frame = pd.read_parquet(path)
    relevant = stats[stats.control.eq("relevant")].set_index("episode_id")
    frame["document_count"] = frame.episode_id.map(relevant["count"])
    frame["document_freshness_hours"] = frame.episode_id.map(relevant.age_hours)
    frame["document_relevance"] = frame.episode_id.map(relevant.relevance)
    frame["document_status"] = np.where(
        frame.document_count.gt(0), "matched_uncalibrated" if not enough else "matched", "no_match"
    )
    if enough:
        corrections = pd.read_parquet(ROOT / "document-corrections.parquet")
        relevant = corrections[corrections.control.eq("relevant")].set_index("episode_id")
        adjustment = frame.episode_id.map(relevant.document_correction)
        frame["document_conditioned_forecast"] = frame.forecast_base + adjustment
        frame["dual_forecast"] = frame.forecast_after + adjustment
        frame["document_correction"] = adjustment
    else:
        frame["dual_forecast"] = np.nan
        frame["document_correction"] = np.nan
    save_frame(path, frame)


if __name__ == "__main__":
    replay()
