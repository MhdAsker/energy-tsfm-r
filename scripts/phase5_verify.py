"""Verify the frozen champion handoff and timing on saved historical requests."""

import hashlib
import json
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from phase5_signals import EXPERTS, ROOT
from run_phase2 import json_file

from energy_tsfm_r.evaluation.phase2 import QCOLS
from energy_tsfm_r.models.phase5_gate import FittedGate, Gate


def main():
    torch.set_num_threads(1)
    frozen = json.loads((ROOT / "frozen.json").read_text())
    replay = pd.read_parquet(ROOT / "replay-issues.parquet")
    outcomes = pd.read_parquet(ROOT / "replay-target-releases.parquet")
    forecast = pd.read_parquet(ROOT / "forecasts.parquet")
    assert "G18_oracle" not in set(forecast.experiment)
    assert len(replay) == len(outcomes) and replay.episode_id.is_unique
    assert (replay.last_feedback_release <= replay.issue).all()
    assert (replay.last_release <= replay.issue).all()
    valid_weather = replay.weather_release.notna()
    assert (
        replay.loc[valid_weather, "weather_release"] <= replay.loc[valid_weather, "issue"]
    ).all()
    expert = replay[[f"selected_forecast_{name}" for name in EXPERTS]].to_numpy()
    weights = replay[[f"selected_weight_{name}" for name in EXPERTS]].to_numpy()
    np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-6)
    assert (weights >= 0).all() and (weights[~np.isfinite(expert)] == 0).all()
    np.testing.assert_allclose(
        (np.nan_to_num(expert) * weights).sum(axis=1), replay.point, atol=2e-6
    )
    q = forecast[QCOLS].dropna().to_numpy()
    assert (np.diff(q, axis=1) >= -1e-8).all()
    champion = frozen["validation_champion"]
    certificate = {
        "checked_2026_forecasts": len(replay),
        "checked_quantile_forecasts": len(q),
        "validation_champion": champion,
        "scores_sha256": hashlib.sha256((ROOT / "scores.csv").read_bytes()).hexdigest(),
    }
    if champion == "G10":
        saved = torch.load(ROOT / "gates" / "G10.pt", map_location="cpu", weights_only=False)
        regime = saved["recipe"]["regime"]
        rows = pd.read_parquet(ROOT / "origins.parquet", columns=["episode_id", "gate_evaluation"])
        with np.load(ROOT / "signals.npz") as signals:
            x = signals[regime][rows.gate_evaluation.to_numpy()]
        np.testing.assert_array_equal(rows.episode_id[rows.gate_evaluation], replay.episode_id)
        model = Gate(x.shape[1], len(EXPERTS), saved["recipe"]["hidden"])
        model.load_state_dict(saved["state_dict"])
        gate = FittedGate(model.eval(), saved["center"], saved["scale"])
        mask = np.isfinite(expert)
        np.testing.assert_allclose(gate.weights(x, mask), weights, rtol=2e-6, atol=2e-7)
        timings = []
        for i in np.linspace(0, len(x) - 1, 221, dtype=int):
            begin = perf_counter()
            gate.weights(x[i : i + 1], mask[i : i + 1])
            timings.append((perf_counter() - begin) * 1000)
        certificate["champion_gate_parameters"] = saved["parameters"]
        certificate["champion_gate_median_ms"] = float(np.median(timings))
        certificate["champion_gate_p95_ms"] = float(np.quantile(timings, 0.95))
    delay_hours = (outcomes.release - outcomes.delivery).dt.total_seconds() / 3600 + 1
    certificate["feedback_delay_hours_quantiles"] = delay_hours.quantile([0, 0.5, 1]).to_dict()
    json_file(ROOT / "verification.json", certificate)
    print(json.dumps(certificate, indent=2))


if __name__ == "__main__":
    main()
