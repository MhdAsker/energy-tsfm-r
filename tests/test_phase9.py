"""ECS-12 controls with optional integration against the locally materialized archive."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "experiments/phase9"))

from narrative_generation import ROOT, Study  # noqa: E402


@pytest.fixture(scope="module")
def study():
    if not (ROOT / "materialized/materialization_manifest.json").is_file():
        pytest.skip("Optional integration requires the local ECS-12 archive")
    return Study()


def test_source_compact_and_prose_share_every_fact(study):
    pytest.importorskip("chronos")
    from text_strategies import factual, render

    for (case, _mode), frame in study.features.groupby(["case_id", "mode"]):
        row = frame.iloc[0]
        facts = study.select(case, "both")
        notes = [line.removeprefix("- ") for line in factual(facts, "T01").splitlines()]
        assert notes == list(facts.note)
        compact = render(study, row, "T01_both", "")
        prose = render(study, row, "T02_both", "")
        assert " ".join(notes) == prose.parts[0].sentence
        assert compact.fact_ids == prose.fact_ids
        assert compact.source_ids == prose.source_ids
        assert all(not part.value_hints and not part.episodes for part in prose.parts)
        news = render(study, row, "T01_news", "")
        if case in {"N01", "N05", "N12"}:
            assert news.status == "abstained" and not news.parts


def test_issue_stage_does_not_read_quarantined_target_prices(study, monkeypatch):
    read = pd.read_parquet

    def inspect(path, *args, **kwargs):
        assert "evaluation_labels_ONLY" not in str(path)
        return read(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", inspect)
    material = Study(study.root)
    assert material.features.groupby("mode").spread_forecast_eligible.sum().to_dict() == {
        "D1_1800": 0,
        "H60": 1104,
    }
    assert not material.sources.historical_version_independently_verified.any()
    assert material.fundamentals.empty


def test_after_cutoff_source_rejected(study, monkeypatch):
    corrupted = study.sources.copy()
    case = corrupted.loc["S001", "case_id"]
    corrupted.loc["S001", "available_at_utc"] = study.cases.loc[
        case, "issue_time_utc"
    ] + pd.Timedelta(seconds=1)
    monkeypatch.setattr(study, "sources", corrupted)
    with pytest.raises(ValueError, match="preceding-day"):
        study.audit_sources()


def test_documented_window_uses_released_target_origin():
    pytest.importorskip("chronos")
    from text_strategies import episode

    first = pd.Timestamp("2026-08-12T17:15Z")
    fact = SimpleNamespace(
        exact_effective_start_utc=first,
        exact_effective_end_utc=first + pd.Timedelta(minutes=135),
    )
    row = SimpleNamespace(latest_observable_target_utc=first - pd.Timedelta(hours=30))
    assert episode(fact, row, 288) == ((119, 127),)
    assert episode(fact, row, 124) == ()


def test_retrieval_release_and_equal_information(study):
    path = ROOT / "retrieval"
    if not (path / "matched-information.parquet").exists():
        pytest.skip("Local Phase 9 retrieval has not run")
    ledger = pd.read_parquet(path / "neighbor-ledger.parquet")
    assert ledger.release.le(ledger.selection_issue).all()
    assert ledger["last"].lt(ledger.query_context_start).all()
    assert ledger.delivery.dt.year.lt(2026).all()
    assert ledger.groupby("analogue_block").size().eq(50).all()
    np.testing.assert_allclose(ledger.groupby("analogue_block").weight.sum(), 1)
    info = pd.read_parquet(path / "matched-information.parquet")
    assert set(info.forecast_id) == set(study.features.forecast_id)
    assert info.groupby(["analogue_block", "band"])["q0.5"].nunique().eq(1).all()
    native = pd.read_parquet(ROOT / "baselines.parquet")
    r = native[native.strategy.eq("R_same")].set_index("forecast_id")
    values = r.loc[info.forecast_id, "q0.5"].to_numpy()
    np.testing.assert_allclose(values, info["q0.5"] + info.day_ahead_price_eur_mwh.fillna(0))


def test_day_cluster_reproducibility(study):
    pytest.importorskip("chronos")
    from phase7_score import paired_days

    base = paired_days([-2, 4], ["N01", "N02"], study.cfg)
    repeat = paired_days([-2, -2, -2, 4], ["N01", "N01", "N01", "N02"], study.cfg)
    assert base["equal_day_delta"] == repeat["equal_day_delta"]
    for key in ("ci_low", "ci_high", "sign_flip_p"):
        assert base[key] == repeat[key]
    assert base["delta_mae"] != repeat["delta_mae"]


def test_replay_honors_release_and_frozen_source_cutoffs(study):
    pytest.importorskip("chronos")
    from dashboard import Replay

    if not (ROOT / "compiled-interfaces.parquet").exists():
        pytest.skip("Local finalized Phase 9 replay has not run")
    service = Replay(study)
    row = study.cases.loc["N07"]
    before = row.issue_time_utc - pd.Timedelta(minutes=1)
    snap = service.replay("N07", "D1_1800", "T04_both", before.isoformat())
    assert snap["issued"] == 0 and not snap["prompts"] and not snap["outcomes"]
    first = service.replay("N07", "D1_1800", "T04_both", row.issue_time_utc.isoformat())
    assert first["issued"] == 96 and not first["outcomes"]
    assert len(first["windows"]) == 1
    target_clock = pd.Timestamp(row.target_release_utc)
    mature = service.replay("N07", "D1_1800", "T04_both", target_clock.isoformat())
    assert mature["released"] == 96 and mature["heatmap"]
    assert first["sources"] == mature["sources"]
    with pytest.raises(ValueError):
        service.replay("N07", "D1_1800", "T04_both", "2027-01-01T00:00Z")
