from __future__ import annotations

import pandas as pd
import pytest

from energy_tsfm_r.evaluation.splits import ChronologicalSplit, validate_splits


def test_chronological_splits_do_not_overlap() -> None:
    splits = [
        ChronologicalSplit.from_iso("development", "2023-01-01T00:00Z", "2025-01-01T00:00Z"),
        ChronologicalSplit.from_iso("validation", "2025-01-01T00:00Z", "2026-01-01T00:00Z"),
        ChronologicalSplit.from_iso("evaluation", "2026-01-01T00:00Z", "2027-01-01T00:00Z"),
    ]
    validate_splits(splits, embargo=pd.Timedelta("14d"))


def test_overlapping_splits_are_rejected() -> None:
    splits = [
        ChronologicalSplit.from_iso("train", "2023-01-01T00:00Z", "2025-02-01T00:00Z"),
        ChronologicalSplit.from_iso("validation", "2025-01-01T00:00Z", "2026-01-01T00:00Z"),
    ]
    with pytest.raises(ValueError, match="overlap"):
        validate_splits(splits, embargo=pd.Timedelta("14d"))
