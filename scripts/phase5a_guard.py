"""Fit the monotone day-ahead fallback using only the archived pre-2026 data."""

import hashlib
import json

import numpy as np
import pandas as pd
import yaml
from phase5_replay import Study
from phase5a_lock import relevance_features, risk_flags
from phase5a_zero_shot import CONFIG, ROOT
from run_phase2 import json_file, save_frame

from energy_tsfm_r.evaluation.phase2 import QCOLS


def main():
    cfg = yaml.safe_load(CONFIG.read_text())
    study = Study()
    analog = study.arrays["analog_quantiles"][:, 0]
    x = relevance_features(
        study.arrays["retrieval_features"][:, 0],
        study.rows.completeness,
        study.base,
        analog,
        study.rule,
    )
    grid = cfg["shrinkage_grid"]
    guards, trials = {}, []
    for arm, point in [("B4", study.base[:, 3]), ("B5", (study.base[:, 3] + analog[:, 3]) / 2)]:
        key = "C_a06_guard" if arm == "B4" else "C_fixed_guard"
        winner = None
        for percentile in cfg["risk_quantiles"]:
            limits = np.nanquantile(x[study.train][:, [4, 0, 1]], percentile, axis=0).tolist()
            risk = risk_flags(x, limits)
            for usual in grid:
                for uncertain in grid:
                    if uncertain > 0.5 * usual:
                        continue
                    weights = np.where(risk, uncertain, usual)
                    estimate = study.anchor + weights * (point - study.anchor)
                    err = float(np.abs(estimate[study.val] - study.y[study.val]).mean())
                    recipe = {
                        "arm": arm,
                        "strength": [usual, uncertain],
                        "thresholds": limits,
                        "risk_percentile": percentile,
                        "validation_mae": err,
                        "validation_risk_n": int((risk & study.val).sum()),
                    }
                    trials.append({"name": key, **recipe})
                    if winner is None or err < winner["validation_mae"]:
                        winner = recipe
        guards[key] = winner
    lock = {
        "parent_sha256": hashlib.sha256((ROOT / "frozen.json").read_bytes()).hexdigest(),
        "maximum_high_risk_fraction_of_normal": 0.5,
        "guards": guards,
    }
    path = ROOT / "risk-guard-lock.json"
    if path.exists() and json.loads(path.read_text()) != lock:
        raise ValueError("the day-ahead fallback policy differs from its existing validation lock")
    json_file(path, lock)
    pd.DataFrame(trials).to_csv(ROOT / "risk-guard-validation.csv", index=False)
    columns = [
        "delivery",
        "auction",
        "nearest",
        "analogue_disagreement",
        "B4_point",
        "B5_point",
        *[f"{a}_{q}" for a in ("B4", "B5") for q in QCOLS],
    ]
    dense = pd.read_parquet(ROOT / "dense-forecasts.parquet", columns=columns)
    obs = np.zeros((len(dense), 5))
    obs[:, 4] = dense["B4_q0.95"] - dense["B4_q0.05"]
    obs[:, 0], obs[:, 1] = dense.nearest, dense.analogue_disagreement
    output = {"delivery": dense.delivery}
    for arm, spec in guards.items():
        risk = risk_flags(obs, spec["thresholds"])
        strength = np.where(risk, *spec["strength"][::-1])
        base = dense[f"{spec['arm']}_point"]
        point = dense.auction + strength * (base - dense.auction)
        output[f"{arm}_point"] = point
        output[f"{arm}_high_risk"] = risk
        output[f"{arm}_strength"] = strength
        for key in QCOLS:
            output[f"{arm}_{key}"] = dense[f"{spec['arm']}_{key}"] + point - base
    save_frame(ROOT / "guard-forecasts.parquet", pd.DataFrame(output))
    print(json.dumps(lock, indent=2), flush=True)


if __name__ == "__main__":
    main()
