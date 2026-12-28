import numpy as np
import pandas as pd
import pytest

from energy_tsfm_r.retrieval.documents import DocumentIndex, event_features
from energy_tsfm_r.retrieval.numerical import (
    TemporalIndex,
    Vectors,
    blend_quantiles,
    dtw_distance,
    normalized,
    weighted_quantiles,
    weights,
)


def memory():
    def utc(days):
        return pd.to_datetime(days, utc=True, format="mixed")

    return pd.DataFrame(
        {
            "issue": utc(
                [
                    "2026-03-01",
                    "2026-01-01",
                    "2026-01-10",
                    "2026-03-05",
                    "2026-02-20",
                    "2025-12-01",
                    "2026-01-02",
                ]
            ),
            "delivery": utc(
                [
                    "2026-03-01 01:00",
                    "2026-01-01 01:00",
                    "2026-01-10 01:00",
                    "2026-03-05 01:00",
                    "2026-02-20 01:00",
                    "2025-12-01 01:00",
                    "2026-01-02 01:00",
                ]
            ),
            "continuation_end": utc(
                [
                    "2026-03-01 01:45",
                    "2026-01-01 01:45",
                    "2026-01-10 01:45",
                    "2026-03-05 01:45",
                    "2026-02-20 01:45",
                    "2025-12-01 01:45",
                    "2026-01-02 01:45",
                ]
            ),
            "context_start": utc(["2026-02-15"] * 7),
            "memory_release": utc(
                [
                    "2026-03-03",
                    "2026-03-01",
                    "2026-03-02",
                    "2026-03-07",
                    "2026-02-22",
                    "2025-12-03",
                    "2026-01-04",
                ]
            ),
            "forecast_fit_cutoff": utc(
                [
                    "2026-01-01",
                    "2025-12-31",
                    "2026-01-01",
                    "2026-01-01",
                    "2026-01-01",
                    None,
                    "2026-01-03",
                ]
            ),
            "index_candidate": [True] * 7,
            "episode_id": ["q", "r", "x", "f", "o", "n", "l"],
            "chronological_residual": [12, 8, 24, 54, 2, np.nan, 87],
        }
    )


def test_release_overlap_and_residual_cutoff():
    rows = memory()
    idx = TemporalIndex(rows)
    assert idx.eligible(0).tolist() == [5, 6, 1]
    assert idx.eligible(0, "2026-01-01T00:00Z").tolist() == [5]
    assert idx.eligible(0, residual=True).tolist() == [1]
    rows.loc[1, "episode_id"] = "q"
    assert TemporalIndex(rows).eligible(0).tolist() == [5, 6]
    rows.loc[2, "memory_release"] = pd.Timestamp("2026-03-01", tz="UTC")
    assert 2 in TemporalIndex(rows).eligible(0)


def test_exact_distances_and_deterministic_diversity():
    idx = TemporalIndex(memory())
    source = np.random.default_rng(59).normal(size=(7, 9)).astype("float32")
    pool = idx.eligible(0)
    vectors = Vectors(source)
    distance = vectors.distance(0, pool)
    expected = np.linalg.norm(source[pool] - source[0], axis=1)
    np.testing.assert_allclose(distance, expected, rtol=2e-6)
    rank, _ = idx.ranked(pool, distance, 36, 3)
    for _ in range(3):
        np.testing.assert_array_equal(idx.ranked(pool, distance, 36, 3)[0], rank)
    assert (1 in rank) + (6 in rank) == 1
    assert 5 in rank
    np.testing.assert_array_equal(idx.ranked(pool, expected, 0, 3)[0], pool[np.argsort(expected)])


def test_query_similarity_requires_only_supplied_features():
    data = memory()
    fixed = np.arange(21, dtype=np.float32).reshape(7, 3)
    vectors = Vectors(fixed)
    result = vectors.distance(0, TemporalIndex(data).eligible(0))
    data["actual"] = 1e10
    data["chronological_residual"] = -1e10
    np.testing.assert_array_equal(result, vectors.distance(0, TemporalIndex(data).eligible(0)))


def test_weighting_fallback_and_valid_probabilistic_output():
    np.testing.assert_allclose(weights(np.array([1e20, 1e20])), [0.5, 0.5])
    np.testing.assert_array_equal(weights(np.array([10000.0, 20000.0]), 0.0001), [1, 0])
    with pytest.raises(ValueError):
        weights(np.array([13.0]), 0)
    base = np.arange(7, dtype=float)
    np.testing.assert_array_equal(blend_quantiles(base, np.array([]), np.array([]), 0.4), base)
    empirical = np.array([-50.0, -20.0, 100.0])
    mass = np.array([0.3, 0.1, 0.6])
    for quantiles in (
        weighted_quantiles(empirical, mass),
        blend_quantiles(base, empirical, mass, 0.5),
        blend_quantiles(base, empirical, mass, 0.5, mixture=True),
    ):
        assert np.isfinite(quantiles).all() and (np.diff(quantiles) >= 0).all()
    assert not np.allclose(
        blend_quantiles(base, empirical, mass, 0.5),
        blend_quantiles(base, empirical, mass, 0.5, mixture=True),
    )
    dc = normalized(np.array([[1.0, 1.0, 1.0], [1.0, 2.0, 3.0]]), center=True)
    assert (dc[0] == 0).all()
    assert dtw_distance(dc[1], dc, radius=1)[1] == 0


def test_document_versions_are_time_filtered_before_search_and_event_features():
    days = pd.to_datetime(["2025-02-01", "2025-02-02", "2025-02-03"], utc=True)
    rows = pd.DataFrame(
        {
            "document_id": ["a"] * 3,
            "revision_id": [1, 2, 3],
            "available_at_utc": days,
            "source_publication_time_utc": days,
            "region": ["DE-LU"] * 3,
            "title": ["Wind outage", "Wind corrected", "Wind ended"],
            "text_or_excerpt": [""] * 3,
            "status": ["active", "active", "dismissed"],
            "event_start": [days[0]] * 3,
            "event_end": [days[2]] * 3,
            "unavailable_mw": [100, None, None],
            "category": ["wind"] * 3,
        }
    )
    idx = DocumentIndex(rows)
    assert idx.search(days[0] - pd.Timedelta(seconds=1), "DE-LU", "wind").empty
    first = idx.search(days[0], "DE-LU", "wind")
    assert first.revision_id.tolist() == [1]
    assert event_features(first, days[1])[4] == 0.1
    assert idx.search(days[1], "DE-LU", "wind").revision_id.tolist() == [2]
    assert idx.search(days[1], "DE-LU", "fuel", control="irrelevant").revision_id.tolist() == [2]
    assert idx.search(days[2], "DE-LU", "wind").empty
    assert idx.search(days[1], "FR", "wind", control="shuffled").empty
    delayed = rows.iloc[:2].copy()
    delayed.loc[0, "available_at_utc"] = days[2]
    later = DocumentIndex(delayed)
    assert later.search(days[2], "DE-LU", "wind").revision_id.tolist() == [2]
    assert later.active_events(days[1], "DE-LU", days[1]).revision_id.tolist() == [2]
