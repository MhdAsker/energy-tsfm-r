"""Generate chronological Phase 5 branch forecasts and analogue diagnostics."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import yaml
from phase3_data import Corpus
from phase4_memory import ROOT as PHASE4
from run_phase2 import json_file, save_frame
from run_phase4 import PHASE3, Replay
from threadpoolctl import threadpool_limits
from xgboost import Booster

from energy_tsfm_r.data.features.adaptation import training_mask
from energy_tsfm_r.evaluation.phase2 import QCOLS
from energy_tsfm_r.models.baselines import Baseline
from energy_tsfm_r.regimes.phase5 import RULES, UNSUPPORTED, MarketRegimes, compatible_episodes
from energy_tsfm_r.retrieval.numerical import Vectors, weighted_quantiles, weights
from energy_tsfm_r.training.adaptation import fit, predict, selected_arrays

ROOT = Path("artifacts/phase5")
CONFIG = Path("configs/experiments/phase_5/fusion.yaml")
EXPERTS = ("da", "a06", "retrieval", "fundamental", "document")
ROUTES = (
    "fixed",
    "soft",
    "strict",
    "importance",
    "adaptive_k",
    "latent_regime",
    "learned",
    "market",
)
RDIAG = (
    "distance",
    "mean_distance",
    "disagreement",
    "ess",
    "eligible",
    "months",
    "completeness",
    "k",
)
RESIDUAL_RECIPE = "raw-spread-euclidean-24"


def conventional(corpus, rows, out):
    """Recreate the Phase 2 spread XGBoost recipe at successive prior-only cutoffs."""
    m = corpus.market.market
    schedules = pd.to_datetime(
        ["2024-01-01", "2024-07-01", "2025-01-01", "2026-01-01", "2027-01-01"], utc=True
    )
    forecast = np.full(len(rows), np.nan)
    lineage = []
    for start, stop in zip(schedules[:-1], schedules[1:], strict=True):
        begun = perf_counter()
        train = np.flatnonzero((m.release < start) & (m.time < start - corpus.embargo))
        train = train[train >= 1344]
        origins = m.origins(train, 60)
        keep = origins.auction.notna()
        file = out / f"xgb-{start:%Y%m%d}.ubj"
        if file.exists():
            booster = Booster()
            booster.load_model(file)
            booster.set_param({"nthread": corpus.phase2["threads"]})
        else:
            model = Baseline("xgb", 3, corpus.phase2["threads"])
            x = m.tabular(train, origins, "F4")
            model.fit(x.loc[keep], (m.y[train] - origins.auction.to_numpy())[keep])
            booster = model.estimator.get_booster()
            booster.save_model(file)
        selected = rows.issue.between(start, stop, inclusive="left").to_numpy()
        positions = rows.delivery_index[selected].to_numpy()
        predict_origins = m.origins(positions, 60)
        prediction_x = m.tabular(positions, predict_origins, "F4")
        forecast[selected] = predict_origins.auction + booster.inplace_predict(prediction_x)
        lhs = train[keep]
        lineage.append(
            {
                "model": "xgb",
                "fit_cutoff": start.isoformat(),
                "n": int(keep.sum()),
                "last_train_release": m.release[lhs].max().isoformat(),
                "seconds": perf_counter() - begun,
                "package": str(file),
            }
        )
        print(f"XGBoost {start:%Y-%m-%d}, {int(keep.sum()):,} matured observations", flush=True)
    # Match the saved 2026 reference exactly after verifying functional reproduction.
    p = (
        pd.read_parquet(PHASE3 / "census.parquet")
        .query("experiment == 'A01'")
        .set_index("delivery")
    )
    test = rows.issue >= schedules[-2]
    original = p.point.reindex(rows.delivery[test]).to_numpy()
    np.testing.assert_allclose(forecast[test], original, rtol=2e-6, atol=3e-4)
    forecast[test] = original
    return forecast, lineage


def backbone_controls(corpus, rows, out):
    """Frozen-prior path and same-head random encoder control across the gated folds."""
    pre, x_pre = corpus.load("development")
    post, x_post = corpus.load("evaluation")
    backbone = np.full((len(rows), len(QCOLS)), np.nan)
    ablation = np.full_like(backbone, np.nan)
    dev_cut = pd.Timestamp("2024-07-01", tz="UTC")
    schedules = (
        dev_cut,
        corpus.fit_cutoff,
        corpus.test_cutoff,
        pd.Timestamp("2027-01-01", tz="UTC"),
    )
    recipe = json.loads((PHASE3 / "frozen.json").read_text())["runs"]["A06_random"]
    arr = {key: np.concatenate([x_pre[key], x_post[key]]) for key in ("random", "prior")}
    source = pd.concat([pre.delivery_index, post.delivery_index], ignore_index=True)
    match = pd.Index(source).get_indexer(rows.delivery_index)
    if (match < 0).any():
        raise ValueError("Phase 5 origin missing from the frozen context corpus")
    backbone[:] = rows.auction.to_numpy()[:, None] + arr["prior"][match]
    lineage = []
    for start, stop in zip(schedules[:-1], schedules[1:], strict=True):
        mask = rows.issue.between(start, stop, inclusive="left").to_numpy()
        if start == dev_cut:
            eligible = training_mask(pre, start, corpus.embargo)
            path = out / f"random-{start:%Y%m%d}"
            fit(
                path,
                pre.loc[eligible],
                selected_arrays(x_pre, eligible),
                recipe["recipe"],
                corpus.cfg,
                {
                    "cache": corpus.identity,
                    "cutoff": start.isoformat(),
                    "method": "phase5 random control",
                },
                device=corpus.device,
                lr=recipe["lr"],
                epochs=recipe["epoch"],
            )
            package = path / "head.pt"
        elif start == corpus.fit_cutoff:
            package = PHASE3 / "selection/A06_random/head.pt"
        else:
            package = PHASE3 / "models/A06_random/head.pt"
        assert pd.Timestamp(pd.to_datetime(start)) <= rows.issue[mask].min()
        ready = training_mask(pre, start, corpus.embargo)
        lineage.append(
            {
                "model": "random",
                "fit_cutoff": start.isoformat(),
                "n": int(ready.sum()),
                "last_train_release": pre.target_release[ready].max().isoformat(),
                "package": str(package),
            }
        )
        ablation[mask], _ = predict(
            package, rows.loc[mask], selected_arrays(arr, match[mask]), corpus.device
        )
    return backbone, ablation, lineage


def analogues(replay, probabilities, q, cfg, p4, regime_vector, regime_state, months):
    idx = replay.index
    eligible = idx.eligible(q)
    adapted = replay.vectors["adapted"].distance(q, eligible)
    fundamental = replay.vectors["fundamental"].distance(q, eligible)
    calendar = replay.vectors["calendar"].distance(q, eligible)
    rule_distance = regime_vector.distance(q, eligible)
    state_distance = regime_state.distance(q, eligible)
    rule = probabilities["rule"]
    context = replay.vectors["fundamental"].values
    delta = context[eligible] - context[q]
    gains = np.ones(delta.shape[1])
    gains[9] += 3 * rule[q, 0]
    gains[11] += 3 * rule[q, 1]
    focused = np.sqrt((delta**2) @ gains)
    soft = 0.45 * adapted + 0.20 * fundamental + 0.25 * rule_distance + 0.10 * calendar
    comparable = compatible_episodes(rule, eligible, q, minimum=60)
    dynamic_k = cfg["retrieval_counts"][int(max(rule[q, 2:6]) <= 0.63)]
    learned = replay.vectors["learned"].distance(q, eligible)
    recipes = [
        (adapted, 50, p4["direct"]["R07"][2]),
        (soft, 50, 0.25),
        (np.where(comparable, adapted, np.inf), 50, 0.25),
        (0.40 * adapted + 0.35 * focused + 0.20 * rule_distance + 0.05 * calendar, 50, 0.25),
        (soft, dynamic_k, 0.25),
        (0.50 * adapted + 0.20 * fundamental + 0.25 * state_distance + 0.05 * calendar, 50, 0.25),
        (learned, 50, p4["direct"]["R15"][2]),
        (fundamental, 50, p4["direct"]["R05"][2]),
    ]
    output = np.empty((len(ROUTES), len(QCOLS)))
    diagnostics = np.empty((len(ROUTES), len(RDIAG)))
    ranks = np.full((len(ROUTES), 50), -1, dtype=np.int32)
    distances, mass_out = (
        np.full_like(ranks, np.nan, dtype="float32"),
        np.zeros_like(ranks, dtype="float32"),
    )
    for j, (distance, k, temp) in enumerate(recipes):
        ids, d = idx.ranked(eligible, distance, cfg["separation_hours"], k)
        if not len(ids):
            output[j], diagnostics[j] = np.nan, np.nan
            continue
        mass = weights(d, temp)
        targets = replay.s[ids]
        output[j] = replay.auction[q] + weighted_quantiles(targets, mass)
        disagreement = np.sqrt(mass @ (targets - mass @ targets) ** 2)
        distinct_months = np.unique(months[ids]).size
        diagnostics[j] = [
            d[0],
            mass @ d,
            disagreement,
            1 / (mass @ mass),
            np.isfinite(distance).sum(),
            distinct_months,
            mass @ replay.complete[ids],
            len(ids),
        ]
        ranks[j, : len(ids)], distances[j, : len(ids)], mass_out[j, : len(ids)] = ids, d, mass
    unique = np.unique(replay.keys[eligible], return_inverse=True)
    raw = replay.distances(RESIDUAL_RECIPE, q, eligible, 0, {}, unique)
    valid = idx.residual_ok[eligible]
    residual_ids, residual_distance = idx.ranked(
        eligible[valid], raw[valid], cfg["separation_hours"], 3
    )
    if len(residual_ids) == 0:
        residual = (0.0, np.nan, 0.0)
    else:
        residual = (
            float(np.mean(replay.e[residual_ids])),
            residual_distance[0],
            float(np.std(replay.e[residual_ids])),
        )
    return output, diagnostics, ranks, distances, mass_out, residual


def main():
    begun = perf_counter()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(CONFIG.read_text())
    p4 = json.loads((PHASE4 / "frozen.json").read_text())
    replay = Replay()
    if not replay.rows.issue.is_monotonic_increasing:
        raise ValueError("market memory must be ordered by issue")
    origin_map = replay.rows.index
    q_ids = origin_map[replay.rows.issue >= "2024-01-01"]
    rows = replay.rows.loc[q_ids].reset_index(names="memory_row")
    corp = Corpus()
    models = ROOT / "branches"
    models.mkdir(exist_ok=True)
    xgb, cert = conventional(corp, rows, models)
    prior, random, controls = backbone_controls(corp, rows, models)
    a06_ok = rows.forecast_fit_cutoff.notna() & (rows.forecast_fit_cutoff <= rows.issue)
    if not a06_ok.all():
        raise ValueError("missing chronological A06 forecast")
    cfg_cut = pd.Timestamp(cfg["regime_fit_cutoff"])
    latent = replay.arrays["latent"]
    model = MarketRegimes(cfg["regime_states"], cfg["seed"], cfg["state_step_hours"])
    model.fit(replay.rows, latent, cutoff=cfg_cut)
    probabilities, drift = model.transform(replay.rows, latent)
    joblib.dump(model, ROOT / "regime-model.joblib", compress=3)
    regvec = Vectors((probabilities["rule"] / np.sqrt(len(RULES))).astype("float32"))
    statevec = Vectors(probabilities["hybrid"].astype("float32"))
    months = (100 * replay.rows.delivery.dt.year + replay.rows.delivery.dt.month).to_numpy()
    parts = []
    started = perf_counter()
    for i, row in enumerate(q_ids, 1):
        parts.append(analogues(replay, probabilities, row, cfg, p4, regvec, statevec, months))
        if i % 1500 == 0:
            print(f"Retrieved {i:,}/{len(q_ids):,} chronological origins", flush=True)
    output, diag, ranks, distances, mass, residual = map(np.asarray, zip(*parts, strict=True))
    stage_s = perf_counter() - started
    val_end = pd.Timestamp(cfg["evaluation_start"])
    ruleset = (
        (rows.issue >= cfg_cut)
        & (rows.issue < cfg["validation_start"])
        & (rows.target_release < cfg["validation_start"])
    ).to_numpy()
    rows["gate_train"] = ruleset
    rows["gate_validation"] = (
        (rows.issue >= cfg["validation_start"])
        & (rows.issue < val_end)
        & (rows.target_release < val_end)
    )
    rows["gate_evaluation"] = rows.issue >= val_end
    rows["xgb_fit_cutoff"] = pd.to_datetime(
        np.select(
            [rows.issue < cfg_cut, rows.issue < cfg["validation_start"], rows.issue < val_end],
            ["2024-01-01", "2024-07-01", "2025-01-01"],
            default="2026-01-01",
        ),
        utc=True,
    )
    pv = (
        pd.read_parquet(PHASE4 / "forecasts.parquet")
        .query("snapshot == 'expanding' and experiment == 'R07' and split == 'evaluation_query'")
        .set_index("delivery")
    )
    evaluation = rows.evaluation_query.to_numpy()
    np.testing.assert_allclose(
        output[evaluation, 0, 3], pv.point.reindex(rows.delivery[evaluation]), atol=2e-5, rtol=1e-6
    )
    features = rows[
        [
            col
            for col in rows
            if col not in ("continuation_price", "known_auction_path", "continuation_spread")
        ]
    ].copy()
    for name in UNSUPPORTED:
        features[f"regime_{name}"] = np.nan
    for i, name in enumerate(RULES):
        features[f"regime_{name}"] = probabilities["rule"][q_ids, i]
    save_frame(ROOT / "origins.parquet", features)
    np.savez_compressed(
        ROOT / "signals.npz",
        analog_quantiles=output,
        retrieval_features=diag,
        ranks=ranks,
        distances=distances,
        mass=mass,
        residual=residual,
        xgb=xgb,
        random=random,
        prior=prior,
        **{n: m[q_ids] for n, m in probabilities.items()},
        latent_projection=drift["latent"][q_ids],
        cov_drift=drift["cov_drift"][q_ids],
        latent_drift=drift["latent_drift"][q_ids],
    )
    json_file(
        ROOT / "signal-lineage.json",
        {
            "phase4_memory_sha256": hashlib.sha256(
                (PHASE4 / "memory.json").read_bytes()
            ).hexdigest(),
            "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
            "phase3_cache": corp.identity,
            "regime_fit_cutoff": cfg_cut.isoformat(),
            "regime_fit_n": int(model.mask.sum()),
            "routes": ROUTES,
            "retrieval_fields": RDIAG,
            "expert_order": EXPERTS,
            "elapsed_seconds": perf_counter() - begun,
            "search_seconds": stage_s,
            "origins": len(rows),
            "branch_lineage": cert + controls,
        },
    )
    print(f"Phase 5 signals saved for {len(rows):,} origins", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
