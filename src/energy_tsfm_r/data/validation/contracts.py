"""Contracts for the canonical quarter-hour market panel."""

from __future__ import annotations

import pandas as pd

from energy_tsfm_r.data.availability.joins import InformationBoundaryError

REQUIRED = {
    "delivery_start",
    "delivery_end",
    "forecast_issued_at",
    "target_observed_at",
    "actual_price",
}


def validate_market_panel(frame: pd.DataFrame) -> dict[str, int]:
    missing = REQUIRED - set(frame)
    if missing:
        raise ValueError(f"market panel is missing {sorted(missing)}")
    data = frame.copy()
    for column in ("delivery_start", "delivery_end", "forecast_issued_at", "target_observed_at"):
        data[column] = pd.to_datetime(data[column], utc=True)
    if data["delivery_start"].duplicated().any():
        raise ValueError("delivery_start must be unique")
    ordered = data.sort_values("delivery_start")
    if not (ordered["delivery_end"] - ordered["delivery_start"]).eq(pd.Timedelta("15min")).all():
        raise ValueError("all delivery products must be 15 minutes")
    if not (ordered["delivery_start"] - ordered["forecast_issued_at"]).eq(pd.Timedelta("1h")).all():
        raise ValueError("primary issue time must be 60 minutes before delivery")
    if (ordered["target_observed_at"] <= ordered["forecast_issued_at"]).any():
        raise InformationBoundaryError("target is visible at or before its own issuance")
    clocks = [c for c in data if c.endswith("_available_at")]
    for clock in clocks:
        value = clock.removesuffix("_available_at")
        if value in data:
            present = data[value].notna()
            if data.loc[present, clock].isna().any():
                raise InformationBoundaryError(f"{value} has no availability timestamp")
            if (data.loc[present, clock] > data.loc[present, "forecast_issued_at"]).any():
                raise InformationBoundaryError(f"{value} is used before availability")
    return {
        "rows": len(data),
        "targets": int(data["actual_price"].notna().sum()),
        "availability_clocks": len(clocks),
    }
