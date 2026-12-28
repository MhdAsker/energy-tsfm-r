"""Fit the compact relevance gate and lock simple policies before dense scoring."""

import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import yaml
from phase5_replay import Study
from phase5_signals import ROOT as PHASE5
from phase5a_zero_shot import CONFIG, ROOT
from run_phase2 import json_file
from run_phase5 import era_rows
from scipy.special import expit, logit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from energy_tsfm_r.models.online_fusion import normalize_weights
from energy_tsfm_r.models.phase5_gate import fit_gate

RELEVANCE_FEATURES = (
    "nearest",
    "disagreement",
    "ess",
    "completeness",
    "a06_90_width",
    "analogue_spread_gap",
    "wind_surplus",
    "solar_surplus",
    "ramp",
    "volatility",
    "negative_risk",
)


def relevance_features(diagnostics, completeness, a06, analogue, rule):
    return np.column_stack(
        (
            diagnostics[:, 0],
            diagnostics[:, 2],
            diagnostics[:, 3],
            completeness,
            a06[:, -1] - a06[:, 0],
            np.abs(analogue[:, 3] - a06[:, 3]),
            rule[:, :5],
        )
    )


def risk_flags(x, thresholds):
    return (x[:, 4] > thresholds[0]) | (x[:, 0] > thresholds[1]) | (x[:, 1] > thresholds[2])


def policies(a06, analogue, anchor, rule, features, probability, frozen):
    base = a06[:, 3]
    fixed = (base + analogue[:, 3]) / 2
    active = np.isfinite(analogue[:, 3]) & (probability >= frozen["relevance_threshold"])
    configs = {
        "C_relevance": (
            np.where(active, fixed, base),
            np.where(active[:, None], (a06 + analogue) / 2, a06),
        ),
    }
    for label, item in frozen["shrinkage"].items():
        if item["basis"] == "fixed":
            mean, q = fixed, (a06 + analogue) / 2
        else:
            mean, q = base, a06
        if item["condition"] == "constant":
            strength = np.full(len(base), item["strength"][0])
        elif item["condition"] == "regime":
            strength = np.asarray(item["strength"])[rule.argmax(axis=1)]
        else:
            strength = np.asarray(item["strength"])[
                risk_flags(features, item["thresholds"]).astype(int)
            ]
        point = anchor + strength * (mean - anchor)
        # Point calibration only. Preserve the issued component interval shape around the new point.
        configs[label] = (point, q + (point - mean)[:, None])
    return configs


def choose_shrinkage(study, x, cfg):
    results = {}
    rows = []
    for basis, raw in (
        ("a06", study.base[:, 3]),
        ("fixed", (study.base[:, 3] + study.arrays["analog_quantiles"][:, 0, 3]) / 2),
    ):
        for condition in ("constant", "regime", "risk"):
            trials = [None] if condition != "risk" else cfg["risk_quantiles"]
            pool = []
            for percentile in trials:
                thresholds = None
                if condition == "regime":
                    groups, count = study.rule.argmax(axis=1), study.rule.shape[1]
                elif condition == "risk":
                    thresholds = np.nanquantile(
                        x[study.train][:, [4, 0, 1]], percentile, axis=0
                    ).tolist()
                    groups, count = risk_flags(x, thresholds).astype(int), 2
                else:
                    groups, count = np.zeros(len(x), dtype=int), 1
                spread = raw - study.anchor
                error = np.abs(
                    study.anchor[:, None]
                    + spread[:, None] * np.asarray(cfg["shrinkage_grid"])
                    - study.y[:, None]
                )
                default = int(error[study.val].mean(axis=0).argmin())
                indexes = [
                    int(error[study.val & (groups == k)].mean(axis=0).argmin())
                    if (study.val & (groups == k)).sum() >= 40
                    else default
                    for k in range(count)
                ]
                best = np.asarray(indexes)[groups]
                metric = float(error[study.val, best[study.val]].mean())
                spec = {
                    "basis": basis,
                    "condition": condition,
                    "thresholds": thresholds,
                    "strength": [cfg["shrinkage_grid"][i] for i in indexes],
                    "risk_quantile": percentile,
                }
                label = f"C_{basis}_{condition}"
                rows.append({"arm": label, "validation_mae": metric, "recipe": json.dumps(spec)})
                pool.append((metric, spec))
            results[label] = min(pool, key=lambda x: x[0])[1]
    return results, rows


def load_phase5_gate(name):
    import torch

    from energy_tsfm_r.models.phase5_gate import FittedGate, Gate

    saved = torch.load(PHASE5 / "gates" / f"{name}.pt", map_location="cpu", weights_only=False)
    model = Gate(len(saved["center"]), 5, saved["recipe"]["hidden"])
    model.load_state_dict(saved["state_dict"])
    return FittedGate(model.eval(), saved["center"], saved["scale"]), saved["recipe"]


def gate_validation(study, stream, phase5):
    dev = era_rows(study, pd.Timestamp(study.cfg["validation_start"]))
    chosen = phase5["gates"]["G10"]
    x = stream.matrix(chosen["inputs"], chosen["regime"])
    g10 = fit_gate(
        x[dev],
        stream.points[dev],
        stream.mask[dev],
        stream.quantiles[dev],
        study.y[dev],
        settings=chosen,
        cfg=study.cfg,
    )
    fund = phase5["gates"]["G09"]
    xf = stream.matrix(fund["inputs"], fund["regime"])
    g09 = fit_gate(
        xf[dev],
        stream.points[dev],
        stream.mask[dev],
        stream.quantiles[dev],
        study.y[dev],
        settings=fund,
        cfg=study.cfg,
    )
    static = normalize_weights(np.asarray(phase5["static_weights"]), stream.mask)
    nominal = g10.weights(x, stream.mask)
    forecasts = {
        "G10": stream.blend(nominal),
        "G07": stream.blend(static),
        "G09": stream.blend(g09.weights(xf, stream.mask)),
    }
    for shift in (-0.25, 0.25):
        state = joblib.load(PHASE5 / "regime-model.joblib")
        perturbed = study.rule.copy()
        perturbed[:, :6] = expit(logit(perturbed[:, :6].clip(1e-6, 1 - 1e-6)) + shift)
        perturbed[:, 6] = 1 - perturbed[:, :6].max(axis=1)
        hybrid = state.hybrid_gmm.predict_proba(
            np.column_stack((2 * perturbed, study.arrays["latent_projection"]))
        )
        forecasts[f"G10_rule_logit_shift_{shift:+.2f}"] = stream.blend(
            g10.weights(hybrid, stream.mask)
        )
    records = []
    months = study.rows.issue.dt.strftime("%Y-%m")
    for key, point in forecasts.items():
        for month in ["all", *months[study.val].unique()]:
            keep = study.val if month == "all" else study.val & months.eq(month).to_numpy()
            records.append(
                {
                    "month": month,
                    "experiment": key,
                    "n": int(keep.sum()),
                    "mae": float(np.abs(point[keep] - study.y[keep]).mean()),
                }
            )
    pd.DataFrame(records).to_csv(ROOT / "g10-validation-sensitivity.csv", index=False)
    return forecasts


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(CONFIG.read_text())
    study = Study()
    phase5 = json.loads((PHASE5 / "frozen.json").read_text())
    stream = study.stream(phase5["selected_route"])
    dev, pre = study.train, era_rows(study, study.cutoff)
    fixed = study.arrays["analog_quantiles"][:, 0]
    x = relevance_features(
        study.arrays["retrieval_features"][:, 0],
        study.rows.completeness,
        study.base,
        fixed,
        study.rule,
    )

    def mae(point):
        return float(np.mean(np.abs(point[study.val] - study.y[study.val])))

    candidate = (study.base[:, 3] + fixed[:, 3]) / 2
    improved = np.abs(study.base[:, 3] - study.y) > np.abs(candidate - study.y)
    model = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=0.25, random_state=cfg["seed"]),
    )
    model.fit(x[dev], improved[dev])
    probability = model.predict_proba(x)[:, 1]
    thresholds = {
        float(k): mae(np.where(probability >= k, candidate, study.base[:, 3]))
        for k in cfg["relevance_thresholds"]
    }
    chosen = min(thresholds, key=thresholds.get)
    shrink, trials = choose_shrinkage(study, x, cfg)
    validation = gate_validation(study, stream, phase5)
    frozen = {
        "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
        "phase5_parent_sha256": hashlib.sha256((PHASE5 / "frozen.json").read_bytes()).hexdigest(),
        "relevance_threshold": chosen,
        "relevance_features": RELEVANCE_FEATURES,
        "relevance_development_n": int(dev.sum()),
        "relevance_final_n": int(pre.sum()),
        "validation_n": int(study.val.sum()),
        "relevance_auc_validation": roc_auc_score(improved[study.val], probability[study.val]),
        "relevance_brier_validation": brier_score_loss(improved[study.val], probability[study.val]),
        "shrinkage": shrink,
    }
    offers = {
        "B0": study.anchor,
        "B2": stream.points[:, 3],
        "B4": study.base[:, 3],
        "B5": candidate,
        "B6": stream.blend(normalize_weights(np.ones(5), stream.mask)),
        "B7": validation["G07"],
        "B9": validation["G10"],
    }
    offers.update(
        {
            key: pt
            for key, (pt, _) in policies(
                study.base, fixed, study.anchor, study.rule, x, probability, frozen
            ).items()
        }
    )
    validation_scores = {key: mae(point) for key, point in offers.items()}
    shortlist = (
        "B0",
        "B2",
        "B4",
        "B5",
        "B6",
        "B7",
        "C_fixed_constant",
        "C_a06_constant",
        "C_relevance",
        "C_a06_risk",
        "C_fixed_risk",
    )
    top = min(validation_scores[k] for k in shortlist)
    simple = next(k for k in shortlist if validation_scores[k] <= top + 0.10)
    frozen.update(
        validation_scores=validation_scores,
        sparsity_tolerance=0.10,
        validation_minimal_candidate=simple,
        prospective_comparator="B0",
        confirmatory_year=2027,
        documents="experimental evidence interface only",
    )
    for threshold, score in thresholds.items():
        trials.append(
            {"arm": "C_relevance", "validation_mae": score, "recipe": f"probability >= {threshold}"}
        )
    pd.DataFrame(trials).to_csv(ROOT / "simple-policy-validation.csv", index=False)
    model.fit(x[pre], improved[pre])
    joblib.dump(model, ROOT / "retrieval-relevance.joblib")
    json_file(ROOT / "frozen.json", frozen)
    print(
        f"Phase 5A policies locked. Minimal validation candidate "
        f"{simple} ({validation_scores[simple]:.3f}).",
        flush=True,
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
