from __future__ import annotations

import pandas as pd

from energy_tsfm_r.retrieval.documents import documents_available_at


def test_documents_cannot_be_retrieved_before_publication() -> None:
    docs = pd.DataFrame(
        {
            "document_id": ["a", "a"],
            "source_publication_time_utc": pd.to_datetime(
                ["2026-01-01T09:00Z", "2026-01-01T11:00Z"]
            ),
            "available_at_utc": pd.to_datetime(["2026-01-01T09:05Z", "2026-01-01T11:05Z"]),
            "source_url": ["https://example.test/a"] * 2,
            "title": ["original", "revision"],
            "text_or_excerpt": ["x", "y"],
            "region": ["DE-LU"] * 2,
            "market_component": ["outage"] * 2,
            "revision_id": [1, 2],
            "source": ["fixture"] * 2,
            "license_constraints": ["test fixture"] * 2,
        }
    )
    early = documents_available_at(docs, pd.Timestamp("2026-01-01T10:00Z"))
    assert early.iloc[0]["title"] == "original"
    late = documents_available_at(docs, pd.Timestamp("2026-01-01T12:00Z"))
    assert late.iloc[0]["title"] == "revision"
