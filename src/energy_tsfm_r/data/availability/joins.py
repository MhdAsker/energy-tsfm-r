"""Availability-time joins; event time alone is never an information boundary."""

from __future__ import annotations

import pandas as pd


class InformationBoundaryError(ValueError):
    """Raised when a row crosses its historical information boundary."""


def _utc(series: pd.Series, name: str) -> pd.Series:
    try:
        return pd.to_datetime(series, utc=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be parseable as UTC timestamps") from exc


def assert_available(
    frame: pd.DataFrame,
    *,
    issuance_column: str = "forecast_issue_time_utc",
    availability_column: str = "available_at_utc",
) -> None:
    """Reject non-null values that were not available at forecast issuance."""
    issue = _utc(frame[issuance_column], issuance_column)
    available = _utc(frame[availability_column], availability_column)
    invalid = available.notna() & (available > issue)
    if invalid.any():
        raise InformationBoundaryError(
            f"{int(invalid.sum())} rows have {availability_column} after {issuance_column}"
        )


def point_in_time_join(
    forecasts: pd.DataFrame,
    revisions: pd.DataFrame,
    *,
    by: list[str],
    issuance_column: str = "forecast_issue_time_utc",
    availability_column: str = "available_at_utc",
    revision_column: str = "revision_id",
) -> pd.DataFrame:
    """Select the latest eligible revision for each forecast row.

    The right table may contain multiple revisions of the same event. Rows are matched by
    ``by`` keys and by availability, never by retrieval time or delivery time alone.
    """
    missing_left = set([issuance_column, *by]) - set(forecasts)
    missing_right = set([availability_column, *by]) - set(revisions)
    if missing_left or missing_right:
        raise KeyError(f"missing join columns: {sorted(missing_left | missing_right)}")
    left = forecasts.copy()
    right = revisions.copy()
    left[issuance_column] = _utc(left[issuance_column], issuance_column)
    right[availability_column] = _utc(right[availability_column], availability_column)
    if revision_column in right:
        right = right.sort_values([availability_column, revision_column], kind="stable")
        right = right.drop_duplicates([*by, availability_column], keep="last")
    # pandas merge_asof requires global monotonicity on the time key.
    left["__row_order"] = range(len(left))
    left = left.sort_values([issuance_column, *by], kind="stable")
    right = right.sort_values([availability_column, *by], kind="stable")
    result = pd.merge_asof(
        left,
        right,
        left_on=issuance_column,
        right_on=availability_column,
        by=by,
        direction="backward",
        allow_exact_matches=True,
        suffixes=("", "_source"),
    ).sort_values("__row_order")
    matched = result[availability_column].notna()
    if matched.any():
        assert_available(
            result.loc[matched],
            issuance_column=issuance_column,
            availability_column=availability_column,
        )
    return result.drop(columns="__row_order").reset_index(drop=True)
