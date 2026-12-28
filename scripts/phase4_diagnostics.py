"""Verify replay evidence and generate Phase 4 evaluation tables and figures."""

import json
from pathlib import Path
from time import perf_counter

import matplotlib
import numpy as np
import pandas as pd
from phase4_memory import FUND, ROOT
from run_phase2 import json_file, save_frame
from run_phase4 import Replay, head_correction
from threadpoolctl import threadpool_limits

from energy_tsfm_r.data.features.adaptation import REGIMES
from energy_tsfm_r.evaluation.phase2 import QCOLS, Q, holm, paired_loss
from energy_tsfm_r.retrieval.numerical import TemporalIndex, Vectors, confidence_score, standardized

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIGURES = Path("reports/figures/phase4")
ARMS = ["R00", "R03", "R05", "R08", "R09", "R09_mixture", "R10", "R10_guarded", "R11"]


def verify(episodes, vectors, neighbors, sample, document_evidence):
    history = episodes.set_index("episode_id")
    current = history.loc[neighbors.query_episode]
    original = history.loc[neighbors.episode_id]
    assert (neighbors.release <= neighbors.query_issue).all()
    assert (neighbors.episode_id != neighbors.query_episode).all()
    assert (neighbors.episode_issue < neighbors.query_issue).all()
    assert (neighbors.continuation_end.to_numpy() < current.context_start.to_numpy()).all()
    assert (neighbors.release.to_numpy() == original.memory_release.to_numpy()).all()
    cap = pd.Timestamp("2026-01-01", tz="UTC")
    assert (neighbors.query("snapshot == 'frozen'").release < cap).all()
    errors = neighbors[neighbors.kind == "residual"]
    assert (errors.fit_cutoff <= errors.episode_issue).all()
    assert (
        (errors.residual - original.chronological_residual.to_numpy()[neighbors.kind == "residual"])
        == 0
    ).all()
    spacing = (
        neighbors.sort_values("episode_delivery")
        .groupby(["query_episode", "snapshot", "kind"])
        .episode_delivery.diff()
        .dropna()
    )
    assert (spacing >= pd.Timedelta(hours=36)).all()
    if not document_evidence.empty:
        assert (document_evidence.available_at_utc <= document_evidence.query_issue).all()
        assert (
            document_evidence.source_publication_time_utc <= document_evidence.query_issue
        ).all()

    idx = TemporalIndex(episodes)
    sample_idx = np.flatnonzero(sample)
    standardized_latent = standardized(vectors["latent"], episodes.memory_release < "2024-01-01")
    exact = Vectors(standardized_latent)
    checked = 0
    for query in sample_idx[::7]:
        for cutoff in (None, cap):
            eligible = idx.eligible(query, cutoff)
            distance = exact.distance(query, eligible)
            reference = np.linalg.norm(
                standardized_latent[eligible] - standardized_latent[query], axis=1
            )
            np.testing.assert_allclose(distance, reference, rtol=2e-5, atol=3e-6)
            # Compare the distance of each exact order statistic, including any floating ties.
            order, _ = idx.ranked(eligible, distance, 0, 50)
            simple = reference[np.lexsort((eligible, reference))[:50]]
            direct = np.linalg.norm(standardized_latent[order] - standardized_latent[query], axis=1)
            np.testing.assert_allclose(direct, simple, rtol=2e-5, atol=3e-6)
            checked += 1
    return {
        "verified_neighbour_rows": len(neighbors),
        "verified_document_rows": len(document_evidence),
        "exact_reference_requests": checked,
        "distance": "standardized frozen Chronos-3 Mini",
    }


def subgroup(episodes, diagnostics, forecasts):
    groups = episodes.set_index("episode_id")
    q25 = episodes[episodes.validation_query]
    numeric = groups.loc[diagnostics.episode_id].reset_index()
    source = diagnostics.set_index("episode_id")
    score = forecasts.pivot(index="episode_id", columns="experiment", values="point").reindex(
        source.index
    )
    qmap = {
        arm: forecasts[forecasts.experiment == arm].set_index("episode_id").reindex(source.index)
        for arm in ARMS
    }
    absolute = score.sub(source.actual, axis=0).abs()
    numeric.set_index("episode_id", inplace=True)
    masks = {
        "all": source.actual.notna(),
        "realized_negative": source.actual < 0,
        "realized_spike_ge_200": source.actual >= 200,
        "realized_abs_spread_ge_100": (source.actual - numeric.auction).abs() >= 100,
        "auction_negative": numeric.auction < 0,
        "high_volatility_2025_p90": numeric.spread_volatility > q25.spread_volatility.quantile(0.9),
        "high_wind_2025_p90": numeric.wind_speed_ms > q25.wind_speed_ms.quantile(0.9),
        "large_dayahead_ramp_2025_p90": numeric["auction_delta_4"].abs()
        > q25["auction_delta_4"].abs().quantile(0.9),
        "retrieval_guard_accepts": source.accepted,
        "retrieval_guard_rejects": ~source.accepted,
    }
    data = []
    for name, mask in masks.items():
        if not mask.sum():
            continue
        for arm in ARMS:
            forecast = qmap[arm].loc[mask]
            cover = (forecast.actual >= forecast["q0.05"]) & (forecast.actual <= forecast["q0.95"])
            data.append(
                {
                    "group": name,
                    "experiment": arm,
                    "n": int(mask.sum()),
                    "mae": absolute.loc[mask, arm].mean(),
                    "gain_vs_A06": (absolute.loc[mask, "R03"] - absolute.loc[mask, arm]).mean(),
                    "coverage_90": cover.mean() if forecast["q0.05"].notna().all() else np.nan,
                    "width_90": (forecast["q0.95"] - forecast["q0.05"]).mean(),
                }
            )
    return pd.DataFrame(data)


def matched_controls(forecasts):
    results = []
    pairs = [
        ("R07", "R12"),
        ("R07", "recency"),
        ("R07", "calendar"),
        ("R07", "shuffled"),
        ("R07", "R06"),
        ("R07", "R05"),
        ("R15", "R05"),
        ("R09", "R10"),
        ("R09", "R09_mixture"),
        ("R09", "R11"),
    ]
    for (split, snapshot), section in forecasts.groupby(["split", "snapshot"]):
        for treatment, control in pairs:
            left = section[section.experiment == treatment]
            right = section[section.experiment == control]
            results.append(
                {
                    "split": split,
                    "snapshot": snapshot,
                    "treatment": treatment,
                    "control": control,
                    **paired_loss(left, right),
                }
            )
    table = pd.DataFrame(results)
    table["holm_p"] = table.groupby(["split", "snapshot"]).p.transform(holm)
    return table


def reproduce_diagnostics(frame, frozen):
    """Reconstruct released neighbors for every saved request and time head inference."""
    spec = frozen["fusion"]["R10"]["recipe"]
    head = frozen["head"]
    correction_method = spec[0]
    head_method = head["recipe"][0]
    extra, inference = [], []
    with threadpool_limits(limits=1):
        memory = Replay()
        positions = dict(zip(memory.rows.episode_id, memory.rows.index, strict=True))
        for row in frame.itertuples():
            origin = positions[row.episode_id]
            cap = memory.cutoff if row.snapshot == "frozen" else None
            ranks = memory.rankings(
                origin, [correction_method], cutoff=cap, residual_methods=[correction_method]
            )[0]
            delta, ids, _, weights = memory.residual(origin, ranks, spec)
            np.testing.assert_allclose(delta, row.retrieved_residual, atol=1e-8, rtol=1e-7)
            shares = (
                weights @ (memory.regimes[ids] > 0.5) if len(ids) else np.full(len(REGIMES), np.nan)
            )
            extra.append(shares)
            if row.split == "evaluation_query" and row.snapshot == "expanding":
                head_ranks = memory.rankings(
                    origin, [head_method], cutoff=cap, residual_methods=[head_method]
                )[0]
                started = perf_counter()
                head_correction(memory, origin, head_ranks, head["recipe"], head["final"])
                inference.append((perf_counter() - started) * 1000)
    for offset, risk in enumerate(REGIMES):
        frame[f"analogue_{risk}_above_center_share"] = np.asarray(extra)[:, offset]
    return {
        "reproduced_residual_requests": len(frame),
        "ridge_head_inference_median_ms": float(np.median(inference)),
        "ridge_head_inference_p95_ms": float(np.quantile(inference, 0.95)),
    }


def event_details(episodes, arrays, diagnostic, neighbors):
    data = episodes.set_index("episode_id", drop=False)
    field_names = list(FUND)
    norms = standardized(episodes[field_names], episodes.memory_release < "2024-01-01")
    features = pd.DataFrame(
        norms * np.sqrt(len(field_names)), columns=field_names, index=data.index
    )
    sample = diagnostic.copy()
    sample["gain"] = (sample.actual - sample.forecast_base).abs() - (
        sample.actual - sample.forecast_after
    ).abs()
    chosen = sample.loc[sample.gain.ne(0)].sort_values("gain")
    cases = pd.concat([chosen.head(2), chosen.tail(2)]).drop_duplicates("episode_id")
    outcome, heat, prices = [], [], []
    for key in cases.episode_id:
        top = neighbors[(neighbors.query_episode == key) & (neighbors.kind == "residual")].head(5)
        ids = [key, *top.episode_id]
        for index, name in enumerate(ids):
            row = data.loc[name]
            dist = features.loc[name] - features.loc[key]
            for measured in field_names:
                heat.append(
                    {
                        "query_episode": key,
                        "episode_id": name,
                        "rank": index,
                        "feature": measured,
                        "value": row[measured],
                        "query_value": data.loc[key, measured],
                        "standardized_difference": dist[measured],
                    }
                )
            past = arrays["price"][int(row.history_key), -288:]
            last_slot = arrays["price"].shape[1] - 1
            observed = row.context_start + pd.Timedelta(minutes=15 * last_slot)
            origin = (observed - row.delivery).total_seconds() / 3600
            for offset, price in enumerate(past):
                prices.append(
                    {
                        "query_episode": key,
                        "episode_id": name,
                        "rank": index,
                        "hours_from_delivery": origin + (offset - len(past) + 1) / 4,
                        "price": float(price),
                        "segment": "released_context",
                    }
                )
            for offset, value in enumerate(row.continuation_price):
                prices.append(
                    {
                        "query_episode": key,
                        "episode_id": name,
                        "rank": index,
                        "hours_from_delivery": offset / 4,
                        "price": float(value),
                        "segment": "observed_continuation",
                    }
                )
            outcome.append(
                {
                    "query_episode": key,
                    "episode_id": name,
                    "rank": index,
                    "issue": row.issue,
                    "delivery": row.delivery,
                    "memory_release": row.memory_release,
                    "realized": row.actual,
                    "auction": row.auction,
                    "rolling_a06": row["q0.5"],
                    "chronological_residual": row.chronological_residual,
                }
            )
    return cases, pd.DataFrame(outcome), pd.DataFrame(heat), pd.DataFrame(prices)


def charts(forecasts, diagnostic, score_table, cases, heat, prices):
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 120})
    fig, grid = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    arms = [a for a in ARMS if a != "R09_mixture"]
    metric = score_table.set_index("experiment").loc[arms]
    grid[0, 0].barh(arms[::-1], metric.mae.iloc[::-1], color="#12727D")
    grid[0, 0].set(xlabel="MAE (EUR/MWh)", title="Matched 2026 forecast errors")
    for arm in ("R03", "R05", "R09", "R09_mixture", "R10"):
        part = forecasts[forecasts.experiment == arm]
        cal = (part.actual.to_numpy()[:, None] <= part[QCOLS].to_numpy()).mean(axis=0)
        grid[0, 1].plot(Q, cal, marker=".", label=arm)
    grid[0, 1].plot([0, 1], [0, 1], "--", color="#64748b")
    grid[0, 1].set(
        xlabel="Nominal quantile", ylabel="Observed fraction", title="Quantile calibration"
    )
    grid[0, 1].legend(frameon=False, ncol=2)
    gain = (diagnostic.actual - diagnostic.forecast_base).abs() - (
        diagnostic.actual - diagnostic.forecast_after
    ).abs()
    for state, group in diagnostic.groupby("accepted"):
        grid[1, 0].scatter(
            group.nearest,
            gain.loc[group.index],
            label="Correction used" if state else "Fallback",
            alpha=0.62,
            s=22,
        )
    grid[1, 0].axhline(0, color="#64748b", lw=1)
    grid[1, 0].set(
        xlabel="Nearest residual analogue distance",
        ylabel="AE improvement (EUR/MWh)",
        title="Distance and forecast improvement",
    )
    grid[1, 0].legend(frameon=False)
    grid[1, 1].hist(diagnostic.nearest, bins=25, color="#247787", alpha=0.85)
    grid[1, 1].set(
        xlabel="Nearest distance", ylabel="Forecast issues", title="Nearest-neighbor distances"
    )
    fig.savefig(FIGURES / "retrieval-summary.png")
    plt.close(fig)
    for case in cases.itertuples():
        subset = prices[prices.query_episode == case.episode_id]
        f, axes = plt.subplots(2, 1, figsize=(12, 7), layout="constrained")
        for (rank, key, segment), path in subset.groupby(
            ["rank", "episode_id", "segment"], sort=True
        ):
            color = "black" if rank == 0 else plt.cm.tab10((rank - 1) % 10)
            axes[0].plot(
                path.hours_from_delivery,
                path.price,
                color=color,
                lw=1.6 if rank == 0 else 0.9,
                label=key.removeprefix("de-idaep-") if segment == "released_context" else None,
                alpha=1 if rank == 0 else 0.7,
            )
        axes[0].scatter(
            [0, 0],
            [case.forecast_base, case.forecast_after],
            color=["#da5263", "#0f8a60"],
            s=45,
            zorder=5,
            label="A06 / correction",
        )
        axes[0].set(
            xlabel="Hours relative to delivery",
            ylabel="EUR/MWh",
            title=(
                f"{case.delivery:%Y-%m-%d %H:%M} UTC, absolute error gain {case.gain:.1f} EUR/MWh"
            ),
        )
        axes[0].legend(frameon=False, ncol=4, fontsize=8)
        diff = heat[heat.query_episode == case.episode_id].pivot(
            index="rank", columns="feature", values="standardized_difference"
        )
        im = axes[1].imshow(diff.iloc[1:].to_numpy(), aspect="auto", cmap="RdBu", vmin=-3, vmax=3)
        axes[1].set_xticks(
            range(len(diff.columns)), diff.columns, rotation=35, ha="right", fontsize=8
        )
        axes[1].set_yticks(
            range(len(diff) - 1), [f"Neighbor {n}" for n in diff.index[1:]], fontsize=8
        )
        axes[1].set_title("Point-in-time fundamentals relative to the query")
        f.colorbar(im, ax=axes[1], label="Training standard deviations")
        f.savefig(FIGURES / f"{case.episode_id}.png")
        plt.close(f)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    episodes = pd.read_parquet(ROOT / "episodes.parquet")
    arrays = dict(np.load(ROOT / "features.npz"))
    all_forecasts = pd.read_parquet(ROOT / "forecasts.parquet")
    matched_controls(all_forecasts).to_csv(ROOT / "paired-controls.csv", index=False)
    forecasts = all_forecasts.query(
        "split == 'evaluation_query' and snapshot == 'expanding'"
    ).copy()
    forecasts["episode_id"] = "de-idaep-" + forecasts.delivery.dt.strftime("%Y%m%dT%H%MZ")
    all_diagnostics = pd.read_parquet(ROOT / "diagnostics.parquet")
    frozen = json.loads((ROOT / "frozen.json").read_text())
    thresholds = frozen["thresholds"]
    all_diagnostics["confidence_score"] = confidence_score(
        all_diagnostics.nearest, all_diagnostics.disagreement, all_diagnostics.quality, thresholds
    )
    all_diagnostics["weak_similarity"] = all_diagnostics.nearest.gt(thresholds["nearest"])
    all_diagnostics["high_disagreement"] = all_diagnostics.disagreement.gt(
        thresholds["disagreement"]
    )
    all_diagnostics["low_completeness"] = all_diagnostics.quality.lt(0.75)
    reproduction = reproduce_diagnostics(all_diagnostics, frozen)
    save_frame(ROOT / "diagnostics.parquet", all_diagnostics)
    diagnostic = all_diagnostics.query(
        "split == 'evaluation_query' and snapshot == 'expanding'"
    ).copy()
    neighbors = pd.read_parquet(ROOT / "neighbors.parquet")
    docs = pd.read_parquet(ROOT / "document-evidence.parquet")
    checks = verify(episodes, arrays, neighbors, episodes.evaluation_query, docs)
    checks.update(reproduction)
    summary = pd.read_csv(ROOT / "scores.csv").query(
        "split == 'evaluation_query' and snapshot == 'expanding'"
    )
    subgroup(episodes, diagnostic, forecasts).to_csv(ROOT / "subgroups.csv", index=False)
    cases, timeline, heat, prices = event_details(
        episodes, arrays, diagnostic, neighbors[neighbors.snapshot == "expanding"]
    )
    for key, table in {
        "example-cases": cases,
        "example-timeline": timeline,
        "example-feature-heatmap": heat,
        "example-trajectories": prices,
    }.items():
        save_frame(ROOT / f"{key}.parquet", table)
    checks["fallback_count_expanding"] = int((~diagnostic.accepted).sum())
    checks["neighbors_median_expanding"] = float(diagnostic.neighbors.median())
    checks["effective_size_median_expanding"] = float(diagnostic.ess.median())
    checks["months_median_expanding"] = float(diagnostic.distinct_months.median())
    checks["eligible_range_expanding"] = [
        int(diagnostic.eligible.min()),
        int(diagnostic.eligible.max()),
    ]
    checks["median_nearest_expanding"] = float(diagnostic.nearest.median())
    checks["fallback_examples"] = list(cases.episode_id)
    checks["primary_probe_overlap"] = int((episodes.evaluation_query & episodes.census_probe).sum())
    json_file(ROOT / "verification.json", checks)
    charts(forecasts, diagnostic, summary, cases, heat, prices)
    print(json.dumps(checks, indent=2), flush=True)


if __name__ == "__main__":
    main()
