"""Chronological Phase 4 search, validation lock, evaluation and diagnostics."""

import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import yaml
from phase4_memory import CAL, CONFIG, FUND, PHASE3, ROOT
from run_phase2 import json_file, save_frame
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from energy_tsfm_r.data.features.adaptation import REGIMES
from energy_tsfm_r.evaluation.phase2 import QCOLS, Q, holm, paired_loss, scores
from energy_tsfm_r.retrieval.numerical import (
    TemporalIndex,
    Vectors,
    blend_quantiles,
    confidence_score,
    dtw_distance,
    local_ridge,
    normalized,
    standardized,
    weighted_quantiles,
    weights,
)

KEYS = ["issue", "delivery", "lead_minutes"]
BASELINES = {
    "A00": "R00",
    "A01": "R01",
    "A03": "R02",
    "ridge_archive": "ridge_archive",
    "adaptive_archive": "adaptive_archive",
}
DIRECT = {
    "fundamental": "R05",
    "latent": "R06",
    "adapted": "R07",
    "learned": "R15",
    "random": "R12",
    "recency": "recency",
    "calendar": "calendar",
    "shuffled": "shuffled",
}
FAMILY = ("R04", "R05", "R06", "R07", "R08", "R15")


class Replay:
    def __init__(self):
        started = perf_counter()
        self.cfg = yaml.safe_load(CONFIG.read_text())
        self.cutoff = pd.Timestamp("2026-01-01", tz="UTC")
        self.rows = pd.read_parquet(ROOT / "episodes.parquet")
        self.arrays = dict(np.load(ROOT / "features.npz"))
        self.index = TemporalIndex(self.rows)
        self.keys = self.rows.history_key.to_numpy()
        self.actual = self.rows.actual.to_numpy()
        self.auction = self.rows.auction.to_numpy()
        self.s = self.rows.spread.to_numpy()
        self.e = self.rows.chronological_residual.to_numpy()
        self.base = self.rows[QCOLS].to_numpy()
        self.complete = self.rows.completeness.to_numpy()
        self.regimes = self.rows[list(REGIMES)].to_numpy()
        eligible = self.rows.memory_release < self.cfg["metric_cutoff"]
        initial = self.rows.memory_release < "2024-01-01"
        fundamental = standardized(self.rows[list(FUND + CAL)], initial)
        self.vectors = {
            "fundamental": Vectors(fundamental),
            "calendar": Vectors(standardized(self.rows[list(CAL)], initial)),
            "latent": Vectors(standardized(self.arrays["latent"], initial)),
            "adapted": Vectors(standardized(self.arrays["adapted"], initial)),
        }
        train = eligible & self.rows.train_query
        x = fundamental * np.sqrt(fundamental.shape[1])
        fit = Ridge(alpha=30).fit(x[train], self.s[train])
        gain = np.clip(np.abs(fit.coef_) / max(np.abs(fit.coef_).mean(), 1e-6), 0.25, 4)
        self.vectors["learned"] = Vectors((fundamental * np.sqrt(gain)).astype("float32"))
        json_file(ROOT / "learned-metric.json", dict(zip(FUND + CAL, gain.tolist(), strict=True)))
        self.raw = {}
        self.dtw = None
        for field in ("price", "spread"):
            for size in self.cfg["contexts"]:
                window = self.arrays[field][:, -size:].copy()
                if field == "spread":
                    missing = ~np.isfinite(window)
                    available = (~missing).any(axis=1)
                    center = np.zeros(len(window), dtype=window.dtype)
                    center[available] = np.nanmedian(window[available], axis=1)
                    window[missing] = center[np.where(missing)[0]]
                scale = np.std(window[np.unique(self.keys[initial])])
                self.raw[f"raw-{field}-euclidean-{size}"] = Vectors(
                    window / (max(scale, 1) * np.sqrt(size))
                )
                self.raw[f"raw-{field}-cosine-{size}"] = Vectors(normalized(window, center=False))
                self.raw[f"raw-{field}-correlation-{size}"] = Vectors(
                    normalized(window, center=True)
                )
                if field == "price" and size == self.cfg["context_default"]:
                    self.dtw = normalized(
                        window.reshape(len(window), 24, -1).mean(axis=-1), center=True
                    )
        self.construction_seconds = perf_counter() - started

    @property
    def methods(self):
        return [
            *self.raw,
            "dtw",
            *DIRECT,
            *[f"hybrid-{i}" for i in range(len(self.cfg["hybrid_weights"]))],
        ]

    def rankings(self, query, methods, *, cutoff=None, residual_methods=()):
        started = perf_counter()
        pool = self.index.eligible(query, cutoff)
        cache, output = {}, {}
        history_keys = np.unique(self.keys[pool], return_inverse=True)
        search_ms = {}
        seed = self.cfg["seed"] + int(query)
        overlap = self.cfg["separation_hours"]
        for name in methods:
            step = perf_counter()
            distances = self.distances(name, query, pool, seed, cache, history_keys)
            # DTW refines a fixed exact correlation shortlist. It is not a full-index DTW search.
            if name == "dtw":
                short = np.lexsort((pool, distances))[:256]
                rank_pool = pool[short]
                distances = dtw_distance(self.dtw[self.keys[query]], self.dtw[self.keys[rank_pool]])
            else:
                rank_pool = pool
            output[name] = self.index.ranked(rank_pool, distances, overlap, max(self.cfg["counts"]))
            if name == "shuffled":
                random_distances = self.distances("random", query, pool, seed + 1, {}, history_keys)
                output["shuffled-labels"] = self.index.ranked(
                    pool, random_distances, overlap, max(self.cfg["counts"])
                )
            if name in residual_methods:
                ok = self.index.residual_ok[rank_pool]
                output[name + ":residual"] = self.index.ranked(
                    rank_pool[ok], distances[ok], overlap, max(self.cfg["counts"])
                )
            search_ms[name] = (perf_counter() - step) * 1000
        return output, len(pool), search_ms, (perf_counter() - started) * 1000

    def distances(self, name, query, pool, seed, cache, history_keys):
        if name in cache:
            return cache[name]
        if name in self.vectors:
            result = self.vectors[name].distance(query, pool)
        elif name.startswith("hybrid-"):
            mix = self.cfg["hybrid_weights"][int(name.split("-")[-1])]
            result = sum(
                w * self.distances(k, query, pool, seed, cache, history_keys)
                for w, k in zip(mix, ("latent", "fundamental", "calendar"), strict=True)
            )
        elif name in self.raw:
            unique, inverse = history_keys
            result = self.raw[name].distance(self.keys[query], unique)[inverse]
        elif name == "dtw":
            result = self.distances(
                f"raw-price-correlation-{self.cfg['context_default']}",
                query,
                pool,
                seed,
                cache,
                history_keys,
            )
        elif name == "shuffled":
            result = self.distances("fundamental", query, pool, seed, cache, history_keys)
        elif name == "recency":
            result = (self.index.issue[query] - self.index.issue[pool]) / pd.Timedelta(
                days=365
            ).value
        else:
            result = np.random.default_rng(seed + int(name == "shuffled")).random(len(pool))
        cache[name] = result
        return result

    def search(self, split, methods, *, cutoff=None, residual_methods=()):
        ids = np.flatnonzero(self.rows[split].to_numpy())
        result = {}
        for q in ids:
            result[q] = self.rankings(q, methods, cutoff=cutoff, residual_methods=residual_methods)
        print(f"{split} {len(result)} queries, {len(methods)} methods", flush=True)
        return result

    def get(self, q, ranks, recipe, *, residual=False):
        method, k, temp, _ = recipe
        if residual:
            method += ":residual"
        ids, d = (values[:k] for values in ranks[method])
        return ids, d, weights(d, temp)

    def direct(self, q, ranks, recipe, *, probabilistic=False):
        ids, d, mass = self.get(q, ranks, recipe)
        if not len(ids):
            return self.base[q, 3], self.base[q], ids, d, mass
        target = self.s[ids]
        if recipe[0] == "shuffled":
            labels = ranks["shuffled-labels"][0][: len(ids)]
            ids, d = ids[: len(labels)], d[: len(labels)]
            target, mass = self.s[labels], weights(d, recipe[2])
        agg = recipe[3]
        if agg == "ridge":
            x = self.vectors["fundamental"].values
            spread = local_ridge(x[ids] - x[q], target, mass)
        elif agg == "median":
            spread = weighted_quantiles(target, mass, [0.5])[0]
        else:
            spread = mass @ target
        support = self.auction[q] + target
        quantiles = weighted_quantiles(support, mass) if probabilistic else None
        if probabilistic and agg == "ridge":
            quantiles += spread - quantiles[3] + self.auction[q]
        return self.auction[q] + spread, quantiles, ids, d, mass

    def residual(self, q, ranks, recipe):
        ids, d, mass = self.get(q, ranks, recipe, residual=True)
        return (mass @ self.e[ids] if len(ids) else 0), ids, d, mass

    def head_inputs(self, q, ranks, recipe):
        correction, ids, d, w = self.residual(q, ranks, recipe)
        if not len(ids):
            return None
        x = self.vectors["fundamental"].values
        adapted = self.vectors["adapted"].values
        return np.r_[
            correction,
            w @ self.s[ids],
            self.base[q, 3] - self.auction[q],
            self.base[q, 6] - self.base[q, 0],
            np.std(self.e[ids]),
            d[0],
            1 / (w @ w),
            np.linalg.norm(w @ adapted[ids] - adapted[q]),
            x[q, :4],
        ]


def direct_selection(replay, validation):
    trial = []
    truth = replay.actual[list(validation)]
    for method in replay.methods:
        family = (
            "R04"
            if method in replay.raw or method == "dtw"
            else "R08"
            if method.startswith("hybrid-")
            else DIRECT[method]
        )
        for k in replay.cfg["counts"]:
            for temp in (None, *replay.cfg["temperatures"]):
                for agg in ("mean", "median", "ridge") if method != "shuffled" else ("mean",):
                    if agg == "ridge" and (k < 3 or family not in ("R04", "R05", "R08")):
                        continue
                    recipe = (method, k, temp, agg)
                    forecast = [replay.direct(q, v[0], recipe)[0] for q, v in validation.items()]
                    trial.append(
                        {
                            "family": family,
                            "method": method,
                            "k": k,
                            "temperature": temp,
                            "aggregation": agg,
                            "mae": np.abs(np.asarray(forecast) - truth).mean(),
                            "recipe": recipe,
                        }
                    )
    table = pd.DataFrame(trial).sort_values("mae", kind="stable")
    table.drop(columns="recipe").to_csv(ROOT / "validation-direct.csv", index=False)
    chosen = table.drop_duplicates("family").set_index("family")
    return chosen.recipe.to_dict(), chosen.mae.to_dict(), table


def fusion_selection(replay, validation, selected):
    ids = list(validation)
    truth, foundation = replay.actual[ids], replay.base[ids, 3]
    trials = []
    for family in FAMILY:
        recipe = selected[family]
        analog = np.asarray([replay.direct(q, v[0], recipe)[0] for q, v in validation.items()])
        for strength in replay.cfg["blend_weights"]:
            pred = foundation + strength * (analog - foundation)
            trials.append(("R09", family, recipe, strength, np.abs(pred - truth).mean()))
        # Select residual neighbors independently of the direct-return aggregator.
        for k in replay.cfg["counts"]:
            for temp in (None, *replay.cfg["temperatures"]):
                recipe = (selected[family][0], k, temp, "mean")
                delta = np.asarray(
                    [replay.residual(q, v[0], recipe)[0] for q, v in validation.items()]
                )
                for strength in replay.cfg["blend_weights"]:
                    trials.append(
                        (
                            "R10",
                            family,
                            recipe,
                            strength,
                            np.abs(foundation + strength * delta - truth).mean(),
                        )
                    )
    table = pd.DataFrame(trials, columns=["experiment", "family", "recipe", "strength", "mae"])
    table.sort_values("mae", kind="stable").to_csv(ROOT / "validation-fusion.csv", index=False)
    best = table[table.strength > 0].sort_values("mae", kind="stable").drop_duplicates("experiment")
    options = {
        r.experiment: {
            "family": r.family,
            "recipe": r.recipe,
            "strength": r.strength,
            "mae": r.mae,
            "selected_strength": r.strength if r.mae < np.abs(foundation - truth).mean() else 0.0,
        }
        for r in best.itertuples(index=False)
    }
    return options


def fit_head(replay, history, recipe):
    features, targets = [], []
    for q, result in history.items():
        x = replay.head_inputs(q, result[0], recipe)
        if x is not None:
            features.append(x)
            targets.append(replay.e[q])
    model = make_pipeline(StandardScaler(), Ridge(alpha=30)).fit(features, targets)
    rng = model.named_steps["standardscaler"]
    fit = model.named_steps["ridge"]
    return {
        "center": rng.mean_.tolist(),
        "scale": rng.scale_.tolist(),
        "weights": fit.coef_.tolist(),
        "intercept": fit.intercept_,
        "n": len(targets),
    }


def head_correction(replay, q, ranks, recipe, fit):
    inputs = replay.head_inputs(q, ranks, recipe)
    if inputs is None:
        return 0
    return (inputs - fit["center"]) / fit["scale"] @ fit["weights"] + fit["intercept"]


def diagnostics(replay, ids, d, w, pool, *, residual=False):
    target = (replay.e if residual else replay.s)[ids]
    mean = w @ target if len(ids) else np.nan
    regime_share = w @ (replay.regimes[ids] > 0.5) if len(ids) else np.full(len(REGIMES), np.nan)
    return {
        "eligible": pool,
        "neighbors": len(ids),
        "nearest": d[0] if len(ids) else np.nan,
        "mean_distance": w @ d if len(ids) else np.nan,
        "distance_std": np.std(d) if len(d) else np.nan,
        "ess": 1 / (w @ w) if len(ids) else 0,
        "disagreement": np.sqrt(w @ (target - mean) ** 2) if len(ids) else np.nan,
        "analogue_completeness": w @ replay.complete[ids] if len(ids) else np.nan,
        "distinct_months": len({(t.year, t.month) for t in replay.rows.delivery.iloc[ids]}),
        "span_days": np.ptp(replay.index.delivery[ids]) / pd.Timedelta(days=1).value
        if len(ids)
        else 0,
        **{
            f"analogue_{name}_above_center_share": share
            for name, share in zip(REGIMES, regime_share, strict=True)
        },
    }


def metadata(replay, q, experiment, point, quantiles):
    row = replay.rows.iloc[q]
    data = {field: row[field] for field in [*KEYS, "actual", "auction", "episode_id"]}
    return {
        **data,
        "experiment": experiment,
        "point": point,
        **dict(zip(QCOLS, quantiles, strict=True)),
    }


def outputs(replay, history, frozen, snapshot, split):
    records, request, evidence, timings = [], [], [], []
    pick = frozen["direct"]
    mix, residual = [frozen["fusion"][k] for k in ("R09", "R10")]
    head = frozen["head"]
    for q, (ranks, pool, search, elapsed) in history.items():
        start = perf_counter()
        a06 = replay.base[q]
        records.append(metadata(replay, q, "R03", a06[3], a06))
        for name, recipe in pick.items():
            point, quantiles, *_ = replay.direct(q, ranks, recipe, probabilistic=True)
            records.append(metadata(replay, q, name, point, quantiles))
        direct, _, bid, bd, bw = replay.direct(q, ranks, mix["recipe"])
        support = replay.auction[q] + replay.s[bid]
        strength = mix["strength"]
        blend_point = a06[3] + strength * (direct - a06[3])
        blend = blend_quantiles(a06, support, bw, strength)
        records.append(metadata(replay, q, "R09", blend_point, blend))
        mixture = blend_quantiles(a06, support, bw, strength, mixture=True)
        records.append(metadata(replay, q, "R09_mixture", mixture[3], mixture))
        delta, rid, rd, rw = replay.residual(q, ranks, residual["recipe"])
        scale = residual["strength"]
        records.append(metadata(replay, q, "R10", a06[3] + scale * delta, a06 + scale * delta))
        if residual["selected_strength"] == 0:
            records.append(metadata(replay, q, "R10_validation_policy", a06[3], a06))
        if mix["selected_strength"] == 0:
            records.append(metadata(replay, q, "R09_validation_policy", a06[3], a06))
        hx = head_correction(replay, q, ranks, head["recipe"], head["final"])
        hx *= head["tested_strength"]
        records.append(metadata(replay, q, "R11", a06[3] + hx, a06 + hx))
        diag = diagnostics(replay, rid, rd, rw, pool, residual=True)
        conf = frozen["thresholds"]
        accepted = (
            diag["neighbors"] >= min(3, residual["recipe"][1])
            and diag["nearest"] <= conf["nearest"]
            and diag["disagreement"] <= conf["disagreement"]
            and replay.complete[q] >= 0.75
        )
        guarded = scale * delta if accepted else 0
        records.append(metadata(replay, q, "R10_guarded", a06[3] + guarded, a06 + guarded))
        row = replay.rows.iloc[q]
        request.append(
            {
                "episode_id": row.episode_id,
                "issue": row.issue,
                "delivery": row.delivery,
                "split": split,
                "snapshot": snapshot,
                **diag,
                "quality": replay.complete[q],
                "accepted": accepted,
                "confidence_score": float(
                    confidence_score(
                        diag["nearest"], diag["disagreement"], replay.complete[q], conf
                    )
                ),
                "weak_similarity": bool(diag["nearest"] > conf["nearest"]),
                "high_disagreement": bool(diag["disagreement"] > conf["disagreement"]),
                "low_completeness": bool(replay.complete[q] < 0.75),
                "forecast_base": a06[3],
                "foundation_90_width": a06[6] - a06[0],
                "numerical_forecast": direct,
                "retrieved_residual": delta,
                "residual_correction": guarded,
                "forecast_after": a06[3] + guarded,
                "actual": replay.actual[q],
                "document_conditioned_forecast": np.nan,
                "document_status": "no_eligible_corpus",
                "document_count": 0,
                "document_freshness_hours": np.nan,
                "document_relevance": np.nan,
                "historical_downside_5pct": blend_quantiles(a06, support, bw, 1.0)[0],
                "analogue_negative_probability": bw @ (support < 0) if len(bw) else np.nan,
                "analogue_spike_probability_ge_200": bw @ (support >= 200) if len(bw) else np.nan,
                "genuine_mixture_negative_probability": (
                    (1 - strength) * np.interp(0, a06, Q, left=0, right=1)
                    + strength * (bw @ (support < 0))
                    if len(bw)
                    else np.nan
                ),
            }
        )
        if split == "evaluation_query":
            for kind, indices, distances, mass, recipe in (
                ("blend", bid, bd, bw, mix["recipe"]),
                ("residual", rid, rd, rw, residual["recipe"]),
            ):
                for rank, (i, d, w) in enumerate(zip(indices, distances, mass, strict=True), 1):
                    historical = replay.rows.iloc[i]
                    evidence.append(
                        {
                            "query_episode": row.episode_id,
                            "query_issue": row.issue,
                            "episode_id": historical.episode_id,
                            "episode_issue": historical.issue,
                            "episode_delivery": historical.delivery,
                            "release": historical.memory_release,
                            "continuation_end": historical.continuation_end,
                            "fit_cutoff": historical.forecast_fit_cutoff,
                            "kind": kind,
                            "snapshot": snapshot,
                            "rank": rank,
                            "distance": d,
                            "weight": w,
                            "representation": recipe[0],
                            "spread": replay.s[i],
                            "residual": replay.e[i],
                            "known_auction": historical.auction,
                            "weighted_contribution": w
                            * (replay.s[i] if kind == "blend" else replay.e[i]),
                        }
                    )
        timings.append(
            {
                "total_search_ms": elapsed,
                "fusion_ms": (perf_counter() - start) * 1000,
                "direct_search_ms": search[mix["recipe"][0]],
                "residual_search_ms": search[residual["recipe"][0]],
            }
        )
    return (
        pd.DataFrame(records).assign(snapshot=snapshot, split=split),
        pd.DataFrame(request),
        pd.DataFrame(evidence),
        pd.DataFrame(timings),
    )


def score_outputs(frame):
    panel = pd.read_parquet(
        Path("data/processed/market_panel.parquet"),
        columns=["target_observed_at", "actual_price"],
    )
    scale = (
        panel.loc[panel.target_observed_at < "2025-01-01", "actual_price"].diff(672).abs().mean()
    )
    measurements, comparisons = [], []
    for (split, snapshot), section in frame.groupby(["split", "snapshot"]):
        a06 = section[section.experiment == "R03"]
        for name, rows in section.groupby("experiment"):
            key = {"split": split, "snapshot": snapshot, "experiment": name}
            measurements.append({**key, **scores(rows, scale)})
            for comparator in ("R03", "R00"):
                base = section[section.experiment == comparator]
                if (
                    name in (comparator, "R09_validation_policy", "R10_validation_policy")
                    or base.empty
                ):
                    continue
                paired = paired_loss(rows, base)
                comparisons.append({**key, "comparator": comparator, **paired})
        # Use the same seven quantile losses and daily block inference for WIS changes.
        q_base = np.asarray(Q)
        for name, rows in section.groupby("experiment"):
            if name == "R03" or not rows[QCOLS].notna().all().all():
                continue
            transformed = []
            for data in (rows, a06):
                err = data.actual.to_numpy()[:, None] - data[QCOLS].to_numpy()
                loss = 2 * np.maximum(q_base * err, (q_base - 1) * err).mean(axis=1)
                transformed.append(data.assign(actual=0, point=loss))
            paired = paired_loss(*transformed)
            comparisons.append(
                {
                    "split": split,
                    "snapshot": snapshot,
                    "experiment": name,
                    "comparator": "R03_WIS",
                    **paired,
                }
            )
    results = pd.DataFrame(comparisons)
    results["holm_p"] = results.groupby(["split", "snapshot", "comparator"]).p.transform(holm)
    return pd.DataFrame(measurements), results


def save_ablation(replay, history, frozen):
    """Same validation-locked representations, prespecified alternate counts and aggregators."""
    truth = replay.actual[list(history)]
    trials = []
    candidates = frozen["ablation"]
    for label, chosen in candidates.items():
        method, _, temp, aggregator = chosen
        for k in replay.cfg["counts"]:
            recipe = (method, k, temp, aggregator)
            point = [replay.direct(q, r[0], recipe)[0] for q, r in history.items()]
            trials.append(
                {
                    "family": label,
                    "method": method,
                    "aggregation": aggregator,
                    "k": k,
                    "mae": np.abs(np.asarray(point) - truth).mean(),
                }
            )
    pd.DataFrame(trials).to_csv(ROOT / "evaluation-counts.csv", index=False)


def main():
    replay = Replay()
    preliminary = replay.search("validation_query", replay.methods)
    pick, mae, table = direct_selection(replay, preliminary)
    representatives = list(dict.fromkeys(pick[n][0] for n in FAMILY))
    head_recipe = ("fundamental", 10, 0.75, "mean")
    val = replay.search("validation_query", representatives, residual_methods=representatives)
    fusion = fusion_selection(replay, val, pick)
    t = replay.search("train_query", ["fundamental"], residual_methods=["fundamental"])
    initial = fit_head(replay, t, head_recipe)
    base_mae = np.abs(replay.e[list(val)]).mean()
    head_mae = {
        strength: float(
            np.mean(
                [
                    abs(
                        replay.e[q]
                        - strength * head_correction(replay, q, r[0], head_recipe, initial)
                    )
                    for q, r in val.items()
                ]
            )
        )
        for strength in replay.cfg["blend_weights"]
    }
    chosen = min((k for k in head_mae if k > 0), key=head_mae.get)
    fitted = fit_head(replay, t | val, head_recipe)
    recipe = fusion["R10"]["recipe"]
    val_diag = [
        diagnostics(replay, *replay.get(q, r[0], recipe, residual=True), r[1], residual=True)
        for q, r in val.items()
    ]
    thresholds = (
        pd.DataFrame(val_diag)[["nearest", "disagreement"]]
        .quantile(replay.cfg["confidence_quantile"])
        .to_dict()
    )
    # Lock representative raw forms in addition to the family champions for held-out ablations.
    raw_table = table[table.family == "R04"].copy()
    raw_table["distance"] = raw_table.method.str.split("-").str[-2].fillna("dtw")
    raw_forms = raw_table.drop_duplicates("distance").set_index("distance").recipe.to_dict()
    by_agg = (
        table[table.family.isin(FAMILY)]
        .drop_duplicates("aggregation")
        .set_index("aggregation")
        .recipe.to_dict()
    )
    frozen = {
        "direct": pick,
        "validation_mae": mae,
        "validation_base_mae": base_mae,
        "fusion": fusion,
        "head": {
            "recipe": head_recipe,
            "development": initial,
            "final": fitted,
            "validation_mae": head_mae,
            "tested_strength": chosen,
            "selected_strength": chosen if head_mae[chosen] < base_mae else 0.0,
        },
        "thresholds": thresholds,
        "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
        "ablation": {**{k: pick[k] for k in FAMILY}, **raw_forms, **by_agg},
    }
    json_file(ROOT / "frozen.json", frozen)
    predictions, diagnostic, neighbors, compute = [], [], [], []
    for split, snapshot, cap in [
        ("evaluation_query", "frozen", replay.cutoff),
        ("evaluation_query", "expanding", None),
        ("census_probe", "expanding", None),
    ]:
        methods = list(
            dict.fromkeys(
                [r[0] for r in pick.values()]
                + [frozen["head"]["recipe"][0], *[r[0] for r in frozen["ablation"].values()]]
            )
        )
        residual_methods = [fusion["R10"]["recipe"][0], "fundamental"]
        history = replay.search(split, methods, cutoff=cap, residual_methods=residual_methods)
        result, diagnostics_table, evidence, timings = outputs(
            replay, history, frozen, snapshot, split
        )
        if split == "evaluation_query" and snapshot == "expanding":
            save_ablation(replay, history, frozen)
        legacy = pd.read_parquet(
            PHASE3 / ("forecasts.parquet" if split == "evaluation_query" else "census.parquet")
        )
        legacy = legacy[legacy.experiment.isin(BASELINES)].copy()
        legacy["experiment"] = legacy.experiment.map(BASELINES)
        legacy = legacy.merge(
            result[result.experiment == "R03"][KEYS], on=KEYS, validate="many_to_one"
        )
        for name in ("R00", "R01"):
            if len(legacy[legacy.experiment == name]) != len(history):
                raise ValueError(f"{name} has a different matched sample from {split}")
        legacy = legacy.assign(split=split, snapshot=snapshot)
        predictions.extend([result, legacy[result.columns.intersection(legacy.columns)]])
        diagnostic.append(diagnostics_table)
        neighbors.append(evidence)
        compute.append(timings.assign(split=split, snapshot=snapshot))
    all_forecasts = pd.concat(predictions, ignore_index=True)
    all_diag = pd.concat(diagnostic, ignore_index=True)
    all_neighbors = pd.concat(neighbors, ignore_index=True)
    save_frame(ROOT / "forecasts.parquet", all_forecasts)
    save_frame(ROOT / "diagnostics.parquet", all_diag)
    save_frame(ROOT / "neighbors.parquet", all_neighbors)
    performance, comparison = score_outputs(all_forecasts)
    performance.to_csv(ROOT / "scores.csv", index=False)
    comparison.to_csv(ROOT / "paired.csv", index=False)
    times = pd.concat(compute, ignore_index=True)
    times.to_csv(ROOT / "timings.csv", index=False)
    json_file(
        ROOT / "compute.json",
        {
            "index_construction_seconds": replay.construction_seconds,
            "normalization_and_index_array_bytes": sum(
                v.values.nbytes + v.norm2.nbytes
                for v in [*replay.vectors.values(), *replay.raw.values()]
            ),
            "mean_ms": times.select_dtypes("number").mean().to_dict(),
            "p95_ms": times.select_dtypes("number").quantile(0.95).to_dict(),
            "conditioned_head_trainable_parameters": len(fitted["weights"]) + 1,
            "learned_metric_scales": len(FUND + CAL),
        },
    )
    selected = all_diag.query("split == 'evaluation_query' and snapshot == 'expanding'").copy()
    selected["gain"] = np.abs(selected.actual - selected.forecast_base) - np.abs(
        selected.actual - selected.forecast_after
    )
    selected["gain_unguarded"] = np.abs(selected.actual - selected.forecast_base) - np.abs(
        selected.actual
        - selected.forecast_base
        - fusion["R10"]["strength"] * selected.retrieved_residual
    )
    relationships = []
    for label in [
        "nearest",
        "ess",
        "disagreement",
        "eligible",
        "distinct_months",
        "quality",
        "foundation_90_width",
    ]:
        rho, p = spearmanr(selected[label], selected.gain_unguarded, nan_policy="omit")
        relationships.append({"measure": label, "spearman_rho": rho, "p_descriptive": p})
    pd.DataFrame(relationships).to_csv(ROOT / "confidence.csv", index=False)
    print(
        performance.query("split == 'evaluation_query'")[
            ["snapshot", "experiment", "n", "mae", "wis"]
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
