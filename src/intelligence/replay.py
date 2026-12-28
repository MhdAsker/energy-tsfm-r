"""Reconstruct forecasts and outcomes visible at a replay clock."""

import pandas as pd


def replay_at(issued, releases, clock):
    """Expose outcomes only when the corresponding issue and release are visible."""
    at = pd.Timestamp(clock)
    if pd.isna(at) or at.tzinfo is None:
        raise ValueError("the replay clock needs an explicit timezone")
    keys = ["episode_id", "arm", "delivery"]
    if {"actual", "target_release", "text_improvement_ae"} & set(issued.columns):
        raise ValueError("the issue ledger must contain only issuance-time information")
    forecasts = issued.loc[issued.issue <= at]
    realized = releases.loc[releases.target_release <= at]
    return forecasts.merge(realized, on=keys, how="left", validate="one_to_one")
