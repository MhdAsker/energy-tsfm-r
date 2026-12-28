from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

from energy_tsfm_r.models.context_conditioning import ContextEvidence, issue_context


def test_context_revision_preserves_information_at_historical_issue():
    utc = datetime(2026, 1, 1, tzinfo=UTC)
    newer = ContextEvidence(
        "forecast_revision", "IFS", 2, utc, utc + timedelta(days=1), "source", "new"
    )
    older = ContextEvidence("forecast_revision", "IFS", 1, utc, utc, "source", "old")
    evidence = [newer, older]
    assert issue_context(utc, evidence) == (older,)
    assert issue_context(utc + timedelta(days=1), evidence) == (newer,)


def test_dense_replay_uses_original_clock_without_future_covariates(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    from phase5a_dense import anchored_distance

    time = np.arange(8) * 10
    values = np.arange(8, dtype=float).reshape(-1, 1)
    fitted = np.array([True, True] + [False] * 6)
    x = np.array([[3.5], [4.0]])
    query = np.array([35, 40])
    ref = anchored_distance(values, x, fitted, time, query, width=3)
    values[5:] += 1e4
    np.testing.assert_array_equal(ref, anchored_distance(values, x, fitted, time, query, width=3))


def test_block_bootstrap_uses_paired_observation_counts(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    from phase5a_evaluate import paired

    issue = pd.to_datetime(["2026-01-01", "2026-01-01", "2026-01-03"])
    result = paired(issue, np.array([2.0, 2.0, -1.0]), seed=12, draws=100, days=[1, 3])
    assert result["n"] == 3 and result["days"] == 2
    assert result["delta_mae"] == 1
    assert result["lo_3d"] <= 1 <= result["hi_3d"]
