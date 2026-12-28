from __future__ import annotations

import pandas as pd

from energy_tsfm_r.regimes.features import RegimeTransformer


def test_regime_scaling_is_fitted_on_training_only() -> None:
    issue = pd.to_datetime(["2024-01-01T00:00Z", "2024-02-01T00:00Z", "2026-01-01T00:00Z"])
    frame = pd.DataFrame({"forecast_issue_time_utc": issue})
    for name in RegimeTransformer.FEATURES:
        frame[name] = [0.0, 2.0, 10_000.0]
    fitted = RegimeTransformer().fit(frame, training_end_utc=pd.Timestamp("2025-01-01T00:00Z"))
    assert fitted.medians["wind_share"] == 1.0
    scores = fitted.transform(frame)
    assert scores.ge(0).all().all() and scores.le(1).all().all()
