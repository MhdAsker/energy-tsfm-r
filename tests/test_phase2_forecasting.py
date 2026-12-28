import numpy as np
import pandas as pd
import pytest

from energy_tsfm_r.data.features.forecasting import DA, WEATHER, Market
from energy_tsfm_r.data.sources.netztransparenz import conservative_availability
from energy_tsfm_r.evaluation.phase2 import QCOLS, Q, holm, paired_loss, scores
from energy_tsfm_r.models.baselines import Baseline


@pytest.fixture
def panel():
    time = pd.Series(pd.date_range("2025-03-19", periods=20 * 96, tz="UTC", freq="15min"))
    availability = time.dt.tz_convert("Europe/Berlin").dt.normalize().dt.tz_convert("UTC")
    frame = pd.DataFrame(
        {
            "delivery_start": time,
            "target_observed_at": conservative_availability(time),
            "actual_price": np.arange(len(time), dtype=float),
            DA: 30.0,
            f"{DA}_available_at": availability,
        }
    )
    for name in WEATHER:
        frame[name] = 5.0
        frame[f"{name}_available_at"] = time - pd.Timedelta(hours=3)
    return frame


def test_context_ignores_recent_unreleased_targets_across_dst(panel):
    indices = np.array([1037, 1112])
    m = Market(panel.copy(), "fixture")
    before = m.request(indices, 60, 96, "direct", "F4", Q, "test")
    cutoff = before.origins.issue.min()
    panel.loc[panel.target_observed_at > before.origins.issue.max(), "actual_price"] = -1.0e6
    after = Market(panel, "fixture").request(indices, 60, 96, "direct", "F4", Q, "test")
    np.testing.assert_array_equal(before.history, after.history)
    pd.testing.assert_frame_equal(before.features, after.features)
    assert (before.origins.last_release <= before.origins.issue).all()
    assert (before.origins.effective_steps > 96).all()
    assert before.origins.last_delivery.min() < cutoff


def test_per_origin_clock_masks_weather_and_distant_batch_padding(panel):
    indices = np.array([1037, 1112])
    panel.loc[1037, "temperature_c_available_at"] = panel.delivery_start.iloc[1037]
    r = Market(panel, "fixture").request(indices, 60, 96, "spread", "F4", Q, "test")
    np.testing.assert_array_equal(r.history[:, -1], r.features.delayed - 30)
    steps = r.origins.effective_steps.to_numpy()
    assert np.isnan(r.future["temperature_c"][0, steps[0] - 1])
    assert np.isfinite(r.future["temperature_c"][1, steps[1] - 1])
    for matrix in r.future.values():
        for i, step in enumerate(steps):
            assert np.isnan(matrix[i, step:]).all()
    assert (r.origins.delivery - r.origins.issue == pd.Timedelta(hours=1)).all()


def test_daily_persistence_uses_an_eligible_local_clock(panel):
    m = Market(panel, "fixture")
    r = m.request(np.array([1010]), 60, 96, "direct", "F0", Q, "test")
    value = Baseline("daily").predict(r).point[0]
    assert np.isfinite(value)
    assert m.release[int(value)] <= r.origins.issue.iat[0]
    assert m.time[int(value)].tz_convert("Europe/Berlin").time() == (
        r.origins.delivery.iat[0].tz_convert("Europe/Berlin").time()
    )


def test_scores_use_native_quantiles_and_direction_of_spread():
    frame = pd.DataFrame({"actual": [10.0, -15.0], "point": [10.0, -15.0], "auction": [1.0, 1.0]})
    for col in QCOLS:
        frame[col] = frame.point
    result = scores(frame, 10)
    assert result["wis"] == 0
    assert result["spread_direction_accuracy"] == 1
    assert result["negative_f1"] == 1
    frame["q0.05"] = np.nan
    assert "wis" not in scores(frame, 10)


def test_calendar_block_comparison_and_holm():
    issue = pd.date_range("2025-01-01", periods=90, freq="D", tz="UTC")
    frame = pd.DataFrame(
        {
            "issue": issue,
            "delivery": issue + pd.Timedelta(hours=1),
            "lead_minutes": 60,
            "actual": 10.0,
            "point": 10.0,
        }
    )
    other = frame.assign(point=np.arange(90) % 4 + 11.0)
    result = paired_loss(frame, other)
    assert result["n"] == result["days"] == 90
    assert result["ci_hi"] < 0
    np.testing.assert_allclose(holm(pd.Series([0.02, 0.001, 0.2])), [0.04, 0.003, 0.2])
