"""Frozen chronological research splits."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class ChronologicalSplit:
    name: str
    start: pd.Timestamp
    end: pd.Timestamp | None

    @classmethod
    def from_iso(cls, name: str, start: str, end: str | None) -> ChronologicalSplit:
        return cls(name, pd.Timestamp(start), pd.Timestamp(end) if end else None)


def validate_splits(splits: list[ChronologicalSplit], *, embargo: pd.Timedelta) -> None:
    if not splits:
        raise ValueError("at least one split is required")
    ordered = sorted(splits, key=lambda x: x.start)
    for split in ordered:
        if split.start.tzinfo is None or (split.end is not None and split.end.tzinfo is None):
            raise ValueError("split boundaries must be timezone aware")
        if split.end is not None and split.start >= split.end:
            raise ValueError(f"invalid split {split.name}")
    for earlier, later in zip(ordered, ordered[1:], strict=False):
        if earlier.end is None:
            raise ValueError("only the last split may be open ended")
        if earlier.end > later.start:
            raise ValueError(f"splits {earlier.name} and {later.name} overlap")
        # Contiguous calendar splits are permitted; training selection must separately enforce
        # label maturity and the configured embargo before fit cutoffs.
        if embargo < pd.Timedelta(0):
            raise ValueError("embargo cannot be negative")
