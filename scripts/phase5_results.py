"""Export matched evidence, causal playback and research diagnostics for Phase 5."""

from time import perf_counter

import numpy as np
import pandas as pd
from phase4_document_replay import QUERY
from phase4_memory import ROOT as PHASE4
from phase5_replay import REGIMES
from phase5_signals import EXPERTS, ROOT, ROUTES
from run_phase2 import json_file, save_frame
from scipy.stats import spearmanr

from energy_tsfm_r.evaluation.phase2 import QCOLS, Q, holm, paired_loss, scores
from energy_tsfm_r.models.online_fusion import HistoricalReplay
from energy_tsfm_r.regimes.phase5 import RULES
from energy_tsfm_r.retrieval.documents import DocumentIndex

KEYS = ["issue", "delivery", "lead_minutes"]


def build_forecasts(bench):
    s = bench.study
    data = s.rows[[*KEYS, "episode_id", "actual", "auction", "target_release"]]
    samples = {
        "matched": s.primary,
        "probe": s.rows.census_probe.to_numpy(),
        "archive_replay": s.test,
    }
    return pd.concat(
        [
            data.loc[keep].assign(
                experiment=arm,
                sample=sample,
                point=point[keep],
                **dict(zip(QCOLS, bench.quantiles[arm][keep].T, strict=True)),
            )
            for sample, mask in samples.items()
            for arm, point in bench.points.items()
            if (sample == "matched" or np.isfinite(point[mask]).all())
            and (keep := mask & np.isfinite(point)).any()
        ],
        ignore_index=True,
    )


def comparisons(forecasts):
    panel = pd.read_parquet(
        "data/processed/market_panel.parquet", columns=["actual_price", "target_observed_at"]
    )
    weekly = (
        panel.loc[panel.target_observed_at < "2025-01-01", "actual_price"].diff(672).abs().mean()
    )
    metrics, paired = [], []
    for (sample, experiment), group in forecasts.groupby(["sample", "experiment"]):
        error = group.point - group.actual
        extreme = group.actual.ge(200) | group.actual.lt(0)
        metrics.append(
            {
                "sample": sample,
                "experiment": experiment,
                **scores(group, weekly),
                "improvement_vs_da_pct": 100
                * (1 - error.abs().sum() / (group.auction - group.actual).abs().sum()),
                "extreme_n": int(extreme.sum()),
                "extreme_mae": error[extreme].abs().mean(),
            }
        )
        if experiment == "G18_oracle":
            continue
        for comparator in ("G00", "G01", "G03", "G04", "G07", "G14", "G17"):
            if comparator == experiment:
                continue
            base = forecasts[(forecasts["sample"] == sample) & (forecasts.experiment == comparator)]
            if base.empty:
                continue
            paired.append(
                {
                    "sample": sample,
                    "experiment": experiment,
                    "comparator": comparator,
                    **paired_loss(group, base),
                }
            )
        if experiment != "G14" and group[QCOLS].notna().all().all():
            base = forecasts[(forecasts["sample"] == sample) & (forecasts.experiment == "G14")]
            temp = []
            for frame in (group, base):
                resid = frame.actual.to_numpy()[:, None] - frame[QCOLS].to_numpy()
                loss = 2 * np.maximum(np.asarray(Q) * resid, (np.asarray(Q) - 1) * resid).mean(
                    axis=1
                )
                temp.append(frame.assign(point=loss, actual=0))
            paired.append(
                {
                    "sample": sample,
                    "experiment": experiment,
                    "comparator": "G14_WIS",
                    **paired_loss(*temp),
                }
            )
    metrics = pd.DataFrame(metrics)
    paired = pd.DataFrame(paired)
    paired["holm_p"] = paired.groupby(["sample", "comparator"]).p.transform(holm)
    metrics.to_csv(ROOT / "scores.csv", index=False)
    paired.to_csv(ROOT / "paired.csv", index=False)
    return metrics


def retrieval_comparisons(bench):
    s = bench.study
    records = []
    for sample, selected in {
        "validation": s.val,
        "matched": s.primary,
        "probe": s.rows.census_probe.to_numpy(),
        "archive_replay": s.test,
    }.items():
        for i, route in enumerate(ROUTES):
            quantiles = s.arrays["analog_quantiles"][selected, i]
            forecast = quantiles[:, 3]
            delta = s.y[selected, None] - quantiles
            wis = 2 * np.nanmean(np.maximum(np.asarray(Q) * delta, (np.asarray(Q) - 1) * delta))
            r = s.arrays["retrieval_features"][selected, i]
            blend = 0.5 * (s.base[selected, 3] + forecast)
            records.append(
                {
                    "sample": sample,
                    "route": route,
                    "n": int(selected.sum()),
                    "coverage": float(np.isfinite(forecast).mean()),
                    "direct_mae": np.nanmean(np.abs(forecast - s.y[selected])),
                    "direct_wis": wis,
                    "fixed_half_blend_mae": np.nanmean(np.abs(blend - s.y[selected])),
                    "mean_disagreement": np.nanmean(r[:, 2]),
                    "mean_neighbors": np.nanmean(r[:, 7]),
                }
            )
    pd.DataFrame(records).to_csv(ROOT / "retrieval-evaluation.csv", index=False)


def regime_analysis(bench, frozen):
    s = bench.study
    rows = s.rows
    metrics, associations = [], []
    for name in REGIMES:
        weights = s.arrays[name]
        dominant = weights.argmax(axis=1)
        for year in (2024, 2025, 2026):
            mask = rows.issue.dt.year.eq(year).to_numpy()
            states = dominant[mask]
            change = np.r_[True, states[1:] != states[:-1]]
            duration = np.diff(np.r_[np.flatnonzero(change), len(states)])
            for i in range(weights.shape[1]):
                ids = mask & (dominant == i)
                label = RULES[i] if name == "rule" else f"state_{i}"
                features = rows.loc[
                    ids,
                    ["auction", "spread_volatility", "wind_speed_ms", "shortwave_radiation_wm2"],
                ]
                metrics.append(
                    {
                        "method": name,
                        "year": year,
                        "regime": label,
                        "n": int(ids.sum()),
                        "share": ids.sum() / mask.sum(),
                        "transition_rate": float(change[1:].mean()),
                        "median_run_issues": float(np.median(duration)),
                        **features.mean().to_dict(),
                    }
                )
                for key in ["G00", "G03", "G04", "G07", "G11", "G14"]:
                    if year == 2026 and ids.any():
                        associations.append(
                            {
                                "method": name,
                                "regime": label,
                                "experiment": key,
                                "year": year,
                                "n": int(ids.sum()),
                                "mae": np.abs(bench.points[key][ids] - s.y[ids]).mean(),
                            }
                        )
    pd.DataFrame(metrics).to_csv(ROOT / "regime-persistence.csv", index=False)
    pd.DataFrame(associations).to_csv(ROOT / "regime-associations.csv", index=False)
    conditions = {name: s.rule[:, i] >= 0.55 for i, name in enumerate(RULES)}
    for name, mask in {
        "large_dayahead_ramp": rows["auction_delta_4"].abs()
        > rows.loc[s.val, "auction_delta_4"].abs().quantile(0.90),
        "realized_spike": s.y >= 200,
        "realized_negative": s.y < 0,
        "large_realized_spread": np.abs(s.y - s.anchor) >= 100,
    }.items():
        conditions[name] = np.asarray(mask)
    detailed = []
    chosen = (
        "G00",
        "G03",
        "G04",
        "G07",
        "G11",
        "G13",
        "G14",
        "G15",
        "G16",
        "G18_oracle",
        frozen["validation_champion"],
    )
    for sample, sample_mask in (
        ("matched", s.primary),
        ("probe", rows.census_probe.to_numpy()),
        ("archive_replay", s.test),
    ):
        for name, condition in conditions.items():
            ids = condition & sample_mask
            if ids.sum() == 0:
                continue
            for key in dict.fromkeys(chosen):
                point = bench.points[key][ids]
                quantiles = bench.quantiles[key][ids]
                y = s.y[ids]
                detailed.append(
                    {
                        "sample": sample,
                        "regime": name,
                        "experiment": key,
                        "n": int(ids.sum()),
                        "mae": np.abs(point - y).mean(),
                        "gain_vs_G04": (
                            np.abs(bench.points["G04"][ids] - y) - np.abs(point - y)
                        ).mean(),
                        "coverage_90": ((quantiles[:, 0] <= y) & (y <= quantiles[:, -1])).mean(),
                    }
                )
    pd.DataFrame(detailed).to_csv(ROOT / "regime-subgroups.csv", index=False)
    monthly = []
    months = rows.issue.dt.strftime("%Y-%m")
    for month in months[s.test].unique():
        for name, condition in conditions.items():
            part = months.eq(month).to_numpy() & condition
            if part.sum() < 5:
                continue
            monthly.append(
                {
                    "month": month,
                    "regime": name,
                    "n": int(part.sum()),
                    "adaptive_mae": np.abs(bench.points["G14"][part] - s.y[part]).mean(),
                    "static_mae": np.abs(bench.points["G07"][part] - s.y[part]).mean(),
                }
            )
    pd.DataFrame(monthly).to_csv(ROOT / "monthly-regimes.csv", index=False)
    oracle = pd.DataFrame(
        {
            "regime": np.array(RULES)[s.rule.argmax(axis=1)],
            "branch": np.array(EXPERTS)[bench.oracle_branch],
        }
    )
    oracle.loc[s.test].value_counts().rename("n").reset_index().to_csv(
        ROOT / "oracle-usage.csv", index=False
    )


def drift_and_adaptation(bench):
    s = bench.study
    alarms = bench.drift_alarms
    state = s.rule.argmax(axis=1)
    transitions = (
        np.flatnonzero(
            (state[1:-2] != state[:-3]) & (state[1:-2] == state[2:-1]) & (state[1:-2] == state[3:])
        )
        + 1
    )
    transitions = transitions[s.test[transitions]]
    records, stability = [], []
    branch_weights = (
        "G06",
        "G07",
        "G08",
        "G10",
        "G13",
        "G14",
        "G15",
        "G15_no_hysteresis",
        "G16",
        "G16_active",
        "G14_quarterly",
        "no_switch_regularization",
    )
    for key in branch_weights:
        w = bench.weights[key]
        increments = np.abs(np.diff(w, axis=0)).sum(axis=1)
        chosen = w.argmax(axis=1)
        effective = 1 / (w**2).sum(axis=-1)
        selected = w[s.test]
        stability.append(
            {
                "experiment": key,
                "mean_weight_variation": float(increments[s.test[1:]].mean()),
                "dominant_switch_count": int(np.sum((chosen[1:] != chosen[:-1]) & s.test[1:])),
                "effective_experts": float(effective[s.test].mean()),
                "retrieval_active_pct": float(np.mean(selected[:, 2] >= 0.1)),
                **{
                    f"weight_{k}": value
                    for k, value in zip(EXPERTS, selected.mean(axis=0), strict=True)
                },
            }
        )
        for j in transitions:
            end = min(j + 13, len(w))
            valid = np.flatnonzero(np.abs(w[j:end] - w[j - 1]).sum(axis=1) >= 0.20)
            k = j + valid[0] if len(valid) else None
            window = slice(j, min(len(w), j + 4))
            base = np.abs(bench.points["G04"][window] - s.y[window])
            estimate = np.abs(bench.points[key][window] - s.y[window])
            records.append(
                {
                    "experiment": key,
                    "issue": s.rows.issue.iloc[j],
                    "regime": RULES[state[j]],
                    "previous": RULES[state[j - 1]],
                    "delay_issues": valid[0] if len(valid) else np.nan,
                    "delay_hours": (s.timestamps[k] - s.timestamps[j]) / 3.6e12
                    if k is not None
                    else np.nan,
                    "gain_vs_fixed_next4": float(np.mean(base - estimate)),
                }
            )
    pd.DataFrame(stability).to_csv(ROOT / "weight-stability.csv", index=False)
    pd.DataFrame(records).to_csv(ROOT / "transition-delays.csv", index=False)
    names = ("covariate", "latent", "prediction", "error", "retrieval")
    drift = np.column_stack((bench.stream.drift, bench.stream.retrieval_drift))
    out = []
    for i, channel in enumerate(names):
        ind = alarms[:, i] & s.test
        starts = np.flatnonzero(ind & ~np.r_[False, ind[:-1]])
        for j in starts:
            for key in ("G03", "G04", "G14", "G16", "G16_active"):
                loss = np.abs(bench.points[key] - s.y)
                out.append(
                    {
                        "channel": channel,
                        "issue": s.rows.issue.iloc[j],
                        "measurement": drift[j, i],
                        "experiment": key,
                        "mae_before": loss[max(0, j - 8) : j].mean(),
                        "mae_after": loss[j : j + 8].mean(),
                    }
                )
    pd.DataFrame(out).to_csv(ROOT / "drift-events.csv", index=False)
    relationships = []
    useful = np.abs(s.base[:, 3] - s.y) - np.abs(bench.stream.points[:, 2] - s.y)
    for name, col in zip(
        ("distance", "mean_distance", "disagreement", "ess"),
        bench.stream.coverage.T[:4],
        strict=True,
    ):
        rho, p = spearmanr(col[s.primary], useful[s.primary], nan_policy="omit")
        relationships.append({"metric": name, "rho": rho, "p_descriptive": p})
    pd.DataFrame(relationships).to_csv(ROOT / "retrieval-usefulness.csv", index=False)
    regime_resp = pd.DataFrame(
        {
            "useful": useful[s.test] > 0,
            "retrieval_weight": bench.weights["G14"][s.test, 2],
            "retrieval_gain": useful[s.test],
        }
    )
    regime_resp.groupby("useful").agg(
        n=("retrieval_weight", "size"),
        mean_weight=("retrieval_weight", "mean"),
        mean_gain=("retrieval_gain", "mean"),
    ).to_csv(ROOT / "retrieval-response.csv")


def evidence(bench, frozen):
    s = bench.study
    query = s.rows.loc[s.test]
    archive = pd.read_parquet(
        PHASE4 / "episodes.parquet",
        columns=[
            "episode_id",
            "issue",
            "delivery",
            "memory_release",
            "continuation_end",
            "chronological_residual",
            "spread",
            "auction",
            "continuation_price",
        ],
    )
    idx = ROUTES.index(frozen["selected_route"])
    records = []
    for route in sorted(
        set((idx, ROUTES.index("fixed"), ROUTES.index(frozen["regime_retrieval"]["route"])))
    ):
        ranked = s.arrays["ranks"][s.test, route, :8]
        keep = ranked >= 0
        i, rank = np.nonzero(keep)
        items = archive.iloc[ranked[keep]].reset_index(drop=True)
        records.append(
            items.rename(
                columns={
                    "issue": "episode_issue",
                    "delivery": "episode_delivery",
                    "memory_release": "release",
                }
            ).assign(
                query_episode=query.episode_id.iloc[i].to_numpy(),
                query_issue=query.issue.iloc[i].reset_index(drop=True),
                route=ROUTES[route],
                rank=rank + 1,
                distance=s.arrays["distances"][s.test, route, :8][keep],
                mass=s.arrays["mass"][s.test, route, :8][keep],
            )
        )
    analogues = pd.concat(records, ignore_index=True)
    if not (
        (analogues.release <= analogues.query_issue)
        & (analogues.episode_issue < analogues.query_issue)
    ).all():
        raise ValueError("unreleased analogue in dashboard replay")
    docs = DocumentIndex(pd.read_parquet(PHASE4 / "documents.parquet"))
    evidence_rows = []
    for row in query.itertuples():
        text = (
            QUERY
            if not np.isfinite(row.wind_speed_ms) or row.wind_speed_ms < 8
            else QUERY + " storm wind Sturm"
        )
        found = docs.search(row.issue, "DE-LU", text, limit=3)
        if len(found):
            evidence_rows.append(found.assign(query_episode=row.episode_id, query_issue=row.issue))
    document = pd.concat(evidence_rows, ignore_index=True)
    if (document.available_at_utc > document.query_issue).any():
        raise ValueError("unreleased document in dashboard replay")
    return analogues, document


def write_replay(bench, frozen):
    s, stream = bench.study, bench.stream
    out = s.rows.loc[
        s.test,
        [
            *KEYS,
            "episode_id",
            "auction",
            "last_delivery",
            "last_release",
            "weather_release",
            "auction_release",
            "completeness",
            "wind_speed_ms",
            "temperature_c",
            "shortwave_radiation_wm2",
            "spread_volatility",
            "wind_speed_ms_ramp",
            "shortwave_radiation_wm2_ramp",
        ],
    ].copy()
    champion = frozen["validation_champion"]
    selected_route = {"G04": "fixed", "G11": frozen["regime_retrieval"]["route"]}.get(
        champion, frozen["selected_route"]
    )
    selected_stream = bench.get_stream(selected_route)
    out["selected_experiment"] = champion
    out["point"] = bench.points[champion][s.test]
    out["G14_point"] = bench.points["G14"][s.test]
    out["regime"] = np.array(RULES)[s.rule[s.test].argmax(axis=1)]
    out["last_feedback_release"] = pd.to_datetime(stream.last_release[s.test], utc=True)
    out["price_context_age_hours"] = (out.issue - out.last_release).dt.total_seconds() / 3600
    out["weather_vintage_age_hours"] = (out.issue - out.weather_release).dt.total_seconds() / 3600
    out["outcomes_released_since_previous_issue"] = stream.released_now[s.test]
    out["pending_outcomes"] = stream.pending[s.test] + 1
    out["retrieval_gate"] = bench.gain[s.test]
    out["residual_gate"] = bench.residual_gain[s.test]
    out["nearest_distance"] = stream.coverage[s.test, 0]
    out["analogue_disagreement"] = stream.coverage[s.test, 2]
    out["analogue_ess"] = stream.coverage[s.test, 3]
    out["analogue_pool_size"] = stream.coverage[s.test, 4]
    out["document_forecast_available"] = False
    out["document_branch_status"] = "data-limited"
    out["retrieval_route"] = frozen["selected_route"]
    out["selected_retrieval_route"] = selected_route
    for i, name in enumerate(QCOLS):
        out[name] = bench.quantiles[champion][s.test, i]
        out[f"G14_{name}"] = bench.quantiles["G14"][s.test, i]
    for i, branch in enumerate(EXPERTS):
        out[f"forecast_{branch}"] = stream.points[s.test, i]
        out[f"selected_forecast_{branch}"] = selected_stream.points[s.test, i]
        out[f"available_{branch}"] = stream.mask[s.test, i]
        out[f"G14_weight_{branch}"] = bench.weights["G14"][s.test, i]
        out[f"G14_raw_weight_{branch}"] = bench.raw[s.test, i]
        out[f"G16_weight_{branch}"] = bench.weights["G16"][s.test, i]
        out[f"released_rolling_mae_{branch}"] = stream.feedback[s.test, len(EXPERTS) * 3 + i]
        out[f"selected_weight_{branch}"] = bench.weights.get(champion, bench.weights["G14"])[
            s.test, i
        ]
    for i, name in enumerate(("covariate", "latent", "prediction", "error", "retrieval")):
        out[f"drift_{name}"] = np.column_stack((stream.drift, stream.retrieval_drift))[s.test, i]
        out[f"alarm_{name}"] = bench.drift_alarms[s.test, i]
    for i, name in enumerate(RULES):
        out[f"regime_{name}"] = s.rule[s.test, i]
    for name, influence in bench.influences.items():
        out[f"weight_delta_retrieval_from_{name}"] = influence[s.test, 2]
    out["largest_retrieval_weight_input"] = np.array(list(bench.influences))[
        np.argmax(
            np.abs(np.column_stack([v[s.test, 2] for v in bench.influences.values()])), axis=1
        )
    ]
    analog, docs = evidence(bench, frozen)
    out = out.copy()
    out["document_evidence_count"] = (
        out.episode_id.map(docs.groupby("query_episode").size()).fillna(0).astype(int)
    )
    outcome = (
        s.rows.loc[s.test, ["episode_id", "delivery", "target_release", "actual"]]
        .rename(columns={"target_release": "release"})
        .sort_values(["release", "delivery"], kind="stable")
    )
    save_frame(ROOT / "replay-issues.parquet", out)
    save_frame(ROOT / "replay-target-releases.parquet", outcome)
    warm = (~s.test) & (s.rows.target_release >= s.cutoff).to_numpy()
    opening = s.rows.loc[warm, [*KEYS, "episode_id", "target_release"]].copy()
    for i, expert in enumerate(EXPERTS):
        opening[f"forecast_{expert}"] = stream.points[warm, i]
    save_frame(ROOT / "replay-opening-pending.parquet", opening)
    released_opening = s.rows.loc[
        warm, ["episode_id", "delivery", "target_release", "actual"]
    ].rename(columns={"target_release": "release"})
    save_frame(ROOT / "replay-opening-releases.parquet", released_opening)
    save_frame(ROOT / "replay-analogues.parquet", analog)
    save_frame(ROOT / "replay-documents.parquet", docs)
    timeline = HistoricalReplay(out, outcome, analog, docs)
    first, last = out.issue.iloc[0], out.issue.iloc[-1]
    an_early_view = timeline.at(first)
    timeline.at(last)
    rewind = timeline.at(first)
    pd.testing.assert_frame_equal(an_early_view["released"], rewind["released"])
    assert rewind["released"].empty and len(rewind["pending"]) == 1
    assert (out.last_feedback_release <= out.issue).all()
    return {
        "replay_issues": len(out),
        "replay_analogues": len(analog),
        "replay_documents": len(docs),
        "opening_pending_outcomes": len(opening),
        "rewind_tested": True,
    }


def write_results(bench, frozen, *, elapsed):
    started = perf_counter()
    forecasts = build_forecasts(bench)
    genuine = forecasts[forecasts.experiment != "G18_oracle"]
    oracle = forecasts[forecasts.experiment == "G18_oracle"].assign(deployable=False)
    save_frame(ROOT / "forecasts.parquet", genuine)
    save_frame(ROOT / "oracle-diagnostic.parquet", oracle)
    metrics = comparisons(forecasts)
    retrieval_comparisons(bench)
    regime_analysis(bench, frozen)
    drift_and_adaptation(bench)
    replay = write_replay(bench, frozen)
    s = bench.study
    json_file(
        ROOT / "compute.json",
        {
            **replay,
            "fit_and_inference_seconds_before_scoring": elapsed,
            "postprocess_seconds": perf_counter() - started,
            "signal_build_seconds": s.cert["elapsed_seconds"],
            "retrieval_search_ms_per_origin_all_routes": 1000
            * s.cert["search_seconds"]
            / s.cert["origins"],
            "online_stream_seconds_per_variant": {
                str(key): stream.duration for key, stream in bench.streams.items()
            },
            "primary_n": int(s.primary.sum()),
            "probe_n": int(s.rows.census_probe.sum()),
            "development_n": int(bench.dev.sum()),
            "validation_n": int(s.val.sum()),
        },
    )
    values = metrics.query("sample == 'matched'")[["experiment", "n", "mae", "wis"]].sort_values(
        "mae"
    )
    print(values.to_string(index=False), flush=True)
