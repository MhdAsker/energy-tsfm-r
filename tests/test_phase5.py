import numpy as np
import pandas as pd
import pytest

from energy_tsfm_r.models.online_fusion import (
    DelayedFeedback,
    HistoricalReplay,
    combine_quantiles,
    hard_trajectory,
    mask_softmax,
    normalize_weights,
    soft_trajectory,
)
from energy_tsfm_r.models.phase5_gate import fit_gate, training_rows
from energy_tsfm_r.regimes.phase5 import compatible_episodes, forward_filter, regime_inputs


def test_released_feedback_is_the_only_error_and_drift_input():
    online = DelayedFeedback(2, [0.8, 0.9], 0.01, (20, 10))
    values = np.array([10.0, 50.0])
    q = np.tile(values[:, None], (1, 7))
    online.submit(0, 0, 48, values, q, 0)
    online.submit(2, 1, 48, values, q, 1)
    calls = []

    def realized(key):
        calls.append(key)
        return 80

    before = online.snapshot(0)
    assert online.advance(47, realized) == []
    after = online.snapshot(0)
    np.testing.assert_array_equal(before[0], after[0])
    assert not calls and online.cusum.state == 0
    assert len(online.advance(48, realized)) == 2
    assert calls == [0, 1] and online.cusum.state > 0
    assert online.snapshot(0)[0][0] == 70
    assert online.advance(48, realized) == []
    with pytest.raises(ValueError):
        online.advance(46, realized)


def test_forward_filter_cannot_be_smoothed_from_future_regime_observations():
    emission = np.array([[0.9, 0.1], [0.25, 0.75], [0.1, 0.9], [0.7, 0.3]])
    prior = np.array([0.5, 0.5])
    transition = np.array([[0.9, 0.1], [0.1, 0.9]])
    clock = np.arange(4, dtype=np.int64) * int(3.6e12)
    original = forward_filter(emission, prior, transition, clock, 1)
    altered = emission.copy()
    altered[2:] = [1.0, 0.0]
    changed = forward_filter(altered, prior, transition, clock, 1)
    np.testing.assert_allclose(changed[:2], original[:2])
    np.testing.assert_allclose(original.sum(axis=1), 1)
    assert not np.allclose(changed[2:], original[2:])


def test_regime_selection_changes_historical_community_and_can_fall_back():
    scores = np.array([[0.9, 0.1], [0.8, 0.2], [0.1, 0.9], [0.2, 0.8]])
    pool = np.array([1, 2, 3])
    np.testing.assert_array_equal(compatible_episodes(scores, pool, 0, 1), [True, False, False])
    np.testing.assert_array_equal(compatible_episodes(scores, pool, 2, 2), [False, True, True])
    np.testing.assert_array_equal(compatible_episodes(scores, pool, 0, 2), [True, True, True])


def test_masked_weights_hysteresis_and_probabilistic_fallback():
    available = np.array([[True, True, False], [True, False, False], [True, True, False]])
    logits = np.array([[0, 8, 99], [0, 8, 99], [0, 8, 99]], dtype=float)
    w = mask_softmax(logits, available)
    np.testing.assert_array_equal(w[1], [1, 0, 0])
    np.testing.assert_array_equal(normalize_weights(np.zeros_like(w), available)[:, 0], 1)
    for policy in [w, hard_trajectory(w, available, 0.5, 6), soft_trajectory(w, available, 0.7)]:
        assert np.all(policy[~available] == 0)
        assert (policy >= 0).all()
        np.testing.assert_allclose(policy.sum(axis=1), 1)
    q = np.broadcast_to(np.array([np.arange(7), np.arange(7) + 10, np.arange(7) + 30]), (3, 3, 7))
    blend = combine_quantiles(w, q)
    mixture = combine_quantiles(w, q, mixture=True)
    np.testing.assert_array_equal(blend[1], q[1, 0])
    assert (np.diff(mixture, axis=1) >= 0).all() and (np.diff(blend, axis=1) >= 0).all()


def test_issue_clocks_and_cross_fit_lineage():
    issue = pd.Timestamp("2025-01-05T00:00Z")
    cutoff = issue + pd.Timedelta(days=5)
    frame = pd.DataFrame(
        {
            "issue": [issue],
            "last_release": [issue],
            "weather_release": [issue],
            "auction_release": [issue],
            "target_release": [issue + pd.Timedelta(days=2)],
            "forecast_fit_cutoff": [issue],
            "xgb_fit_cutoff": [issue],
        }
    )
    regime_inputs(frame)
    assert training_rows(frame, cutoff=cutoff).tolist() == [True]
    assert training_rows(frame, cutoff=issue + pd.Timedelta(days=1)).tolist() == [False]
    frame.loc[0, "xgb_fit_cutoff"] = issue + pd.Timedelta(hours=1)
    with pytest.raises(ValueError):
        training_rows(frame, cutoff=cutoff)
    frame.loc[0, "wind_speed_ms_available_at"] = issue + pd.Timedelta(hours=1)
    with pytest.raises(ValueError):
        regime_inputs(frame)


def test_replay_rewind_removes_later_releases_and_context():
    d = pd.date_range("2026-01-01", periods=5, tz="UTC")
    issued = pd.DataFrame({"issue": d[:2], "episode_id": ["a", "b"], "point": [10, 11]})
    outcomes = pd.DataFrame({"release": d[2:4], "episode_id": ["a", "b"], "actual": [32, 99]})
    evidence = pd.DataFrame(
        {"release": d[:2], "query_issue": d[:2], "episode_id": ["old1", "old2"]}
    )
    docs = pd.DataFrame({"available_at_utc": d[:2], "query_issue": d[:2], "name": ["x", "y"]})
    replay = HistoricalReplay(issued, outcomes, evidence, docs)
    first = replay.at(d[0])
    assert first["released"].empty and len(first["pending"]) == 1
    assert len(replay.at(d[4])["released"]) == 2
    rewound = replay.at(d[0])
    for key in ("issued", "pending", "released", "analogues", "documents"):
        pd.testing.assert_frame_equal(first[key], rewound[key])
    with pytest.raises(ValueError):
        HistoricalReplay(issued.assign(actual=0), outcomes)


def test_identical_gate_training_reproduces_masked_forecasts():
    x = np.arange(60, dtype=float).reshape(30, 2)
    points = np.column_stack((x[:, 0], x[:, 1], np.full(len(x), np.nan)))
    available = np.isfinite(points)
    quantiles = np.repeat(points[:, :, None], 7, axis=2)
    settings = {"hidden": 4, "loss": "mae", "smooth": 0.5}
    config = {"seed": 12, "epochs": 4, "gate_lr": 0.03, "gate_l2": 0.01}
    first = fit_gate(x, points, available, quantiles, x[:, 0], settings=settings, cfg=config)
    second = fit_gate(x, points, available, quantiles, x[:, 0], settings=settings, cfg=config)
    np.testing.assert_array_equal(first.weights(x, available), second.weights(x, available))
    np.testing.assert_array_equal(first.weights(x, available)[:, 2], 0)
