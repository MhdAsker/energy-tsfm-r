from __future__ import annotations

import pandas as pd
import pytest

from energy_tsfm_r.data.availability.joins import InformationBoundaryError, point_in_time_join
from energy_tsfm_r.data.validation.contracts import validate_market_panel


def test_point_in_time_join_never_selects_future_revision() -> None:
    issue = pd.DataFrame(
        {
            "product": ["x", "x"],
            "forecast_issue_time_utc": pd.to_datetime(["2026-01-01T10:00Z", "2026-01-01T12:00Z"]),
        }
    )
    revisions = pd.DataFrame(
        {
            "product": ["x", "x"],
            "available_at_utc": pd.to_datetime(["2026-01-01T09:00Z", "2026-01-01T11:00Z"]),
            "revision_id": [1, 2],
            "value": [10.0, 20.0],
        }
    )
    result = point_in_time_join(issue, revisions, by=["product"])
    assert result["value"].tolist() == [10.0, 20.0]
    assert (result["available_at_utc"] <= result["forecast_issue_time_utc"]).all()


def test_same_availability_keeps_latest_revision() -> None:
    issue = pd.DataFrame(
        {"product": ["x"], "forecast_issue_time_utc": pd.to_datetime(["2026-01-01T10:00Z"])}
    )
    revisions = pd.DataFrame(
        {
            "product": ["x", "x"],
            "available_at_utc": pd.to_datetime(["2026-01-01T09:00Z"] * 2),
            "revision_id": [1, 2],
            "value": [10.0, 11.0],
        }
    )
    assert point_in_time_join(issue, revisions, by=["product"]).loc[0, "value"] == 11.0


def test_delayed_target_cannot_be_own_feature() -> None:
    panel = _panel().assign(target_observed_at=pd.Timestamp("2026-01-01T09:00Z"))
    with pytest.raises(InformationBoundaryError):
        validate_market_panel(panel)


def test_future_feature_is_rejected() -> None:
    panel = _panel().assign(
        wind_speed_ms=5.0,
        wind_speed_ms_available_at=pd.Timestamp("2026-01-01T09:30Z"),
    )
    with pytest.raises(InformationBoundaryError):
        validate_market_panel(panel)


def test_horizon_must_be_sixty_minutes() -> None:
    panel = _panel().assign(forecast_issued_at=pd.Timestamp("2026-01-01T09:15Z"))
    with pytest.raises(ValueError, match="60 minutes"):
        validate_market_panel(panel)


def _panel() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "delivery_start": pd.to_datetime(["2026-01-01T10:00Z"]),
            "delivery_end": pd.to_datetime(["2026-01-01T10:15Z"]),
            "forecast_issued_at": pd.to_datetime(["2026-01-01T09:00Z"]),
            "target_observed_at": pd.to_datetime(["2026-01-03T00:00Z"]),
            "actual_price": [100.0],
        }
    )
