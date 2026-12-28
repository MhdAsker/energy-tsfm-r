from __future__ import annotations

import pandas as pd

from energy_tsfm_r.data.sources.netztransparenz import conservative_availability


def test_spring_dst_has_92_unique_utc_quarter_hours() -> None:
    grid = pd.date_range("2026-03-28T23:00Z", "2026-03-29T22:00Z", freq="15min", inclusive="left")
    local = grid.tz_convert("Europe/Berlin")
    assert len(grid) == 92
    assert not local.duplicated().any()


def test_fall_dst_has_100_unique_utc_quarter_hours() -> None:
    grid = pd.date_range("2026-10-24T22:00Z", "2026-10-25T23:00Z", freq="15min", inclusive="left")
    assert len(grid) == 100
    assert not grid.duplicated().any()


def test_d_plus_two_release_uses_berlin_calendar() -> None:
    delivery = pd.Series(pd.to_datetime(["2026-03-29T00:00Z", "2026-10-25T00:00Z"]))
    release = conservative_availability(delivery)
    assert (release.dt.tz_convert("Europe/Berlin").dt.hour == 0).all()
    assert (release > delivery).all()
