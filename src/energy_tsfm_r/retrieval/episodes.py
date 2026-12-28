"""Leakage-safe episode metadata for a future numerical retrieval index."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class EpisodeSpec:
    context: pd.Timedelta
    horizon: pd.Timedelta
    frequency: pd.Timedelta = pd.Timedelta("15min")

    def __post_init__(self) -> None:
        if self.context <= pd.Timedelta(0) or self.horizon <= pd.Timedelta(0):
            raise ValueError("context and horizon must be positive")
        if self.context % self.frequency or self.horizon % self.frequency:
            raise ValueError("context and horizon must align to the product frequency")


def build_episode_index(
    panel: pd.DataFrame,
    spec: EpisodeSpec,
    *,
    target_available_column: str = "target_observed_at",
) -> pd.DataFrame:
    """Build episode boundaries without computing embeddings or fitting normalization."""
    data = panel.sort_values("delivery_start").copy()
    data["delivery_start"] = pd.to_datetime(data["delivery_start"], utc=True)
    data[target_available_column] = pd.to_datetime(data[target_available_column], utc=True)
    by_time = data.set_index("delivery_start")
    rows: list[dict[str, object]] = []
    context_steps = int(spec.context / spec.frequency)
    horizon_steps = int(spec.horizon / spec.frequency)
    for end_position in range(context_steps - 1, len(data) - horizon_steps):
        context_end = data.iloc[end_position]["delivery_start"]
        context_start = context_end - spec.context + spec.frequency
        continuation_end = context_end + spec.horizon
        expected = pd.date_range(context_start, continuation_end, freq=spec.frequency)
        observed = by_time.reindex(expected)
        if observed["actual_price"].isna().any():
            continue
        continuation = observed.loc[context_end + spec.frequency : continuation_end]
        available = continuation[target_available_column].max()
        rows.append(
            {
                "episode_id": f"ep-{context_end:%Y%m%dT%H%MZ}-{context_steps}-{horizon_steps}",
                "context_start_utc": context_start,
                "context_end_utc": context_end,
                "continuation_end_utc": continuation_end,
                "continuation_available_at_utc": available,
                "context_steps": context_steps,
                "horizon_steps": horizon_steps,
            }
        )
    return pd.DataFrame(rows)


def eligible_episodes(
    episodes: pd.DataFrame,
    *,
    forecast_issue_time_utc: pd.Timestamp,
    query_context_start_utc: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Filter an index to episodes whose continuation was already released.

    Overlap with the live query context is also excluded when its start is supplied.
    """
    issue = pd.Timestamp(forecast_issue_time_utc)
    if issue.tzinfo is None:
        raise ValueError("forecast_issue_time_utc must be timezone aware")
    available = pd.to_datetime(episodes["continuation_available_at_utc"], utc=True)
    mask = available <= issue
    if query_context_start_utc is not None:
        start = pd.Timestamp(query_context_start_utc)
        mask &= pd.to_datetime(episodes["continuation_end_utc"], utc=True) < start
    return episodes.loc[mask].copy()
