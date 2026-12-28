"""Phase 7 boundary and matching tests, with optional local empirical integration."""

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from phase7_inputs import ROOT, StudyInputs, digest, render  # noqa: E402
from run_phase7 import extract  # noqa: E402


def test_extract_rejects_path_escape_before_writing_evidence(tmp_path):
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as file:
        file.writestr("ecs10/README.md", "legitimate")
        file.writestr("ecs10/../../escaped", "must never be extracted")
    destination = tmp_path / "local"
    with pytest.raises(ValueError, match="Unexpected ECS-10"):
        extract(archive, destination)
    assert not destination.exists()


def test_equivalent_styles_preserve_scope_roles_and_quantities():
    facts = pd.DataFrame(
        [
            {
                "variable": "outage_revision",
                "value": 500,
                "unit": "MW",
                "evidence_role": "forecast_revision",
                "reported_scope": "preceding day",
                "reference_value": 400,
                "reference_role": "prior run",
                "derived_difference": 100,
                "exact_effective_start_utc": "2026-01-05T00:00:00Z",
                "exact_effective_end_utc": "2026-01-05T03:00:00Z",
                "note": "The figure describes the published forecast.",
            }
        ]
    )
    texts = [render(facts, style) for style in ("compact", "factual", "paraphrase", "long")]
    assert len(set(texts)) == 4
    for text in texts:
        for field in (
            "preceding day",
            "500 MW",
            "400 (prior run)",
            "100 MW",
            "forecast_revision",
            "2026-01-05T00:00:00Z",
            "2026-01-05T03:00:00Z",
        ):
            assert field in text


def test_whole_day_inference_ignores_within_day_duplication():
    pytest.importorskip("chronos")
    from phase7_score import holm, paired_days

    cfg = {"seed": 12, "bootstrap_draws": 300}
    one = paired_days(np.array([-3.0, -1.0, 3.0]), ["A", "A", "B"], cfg)
    duplicate = paired_days(np.array([-3.0, -1.0, -3.0, -1.0, 3.0]), list("AAAAB"), cfg)
    assert one["equal_day_delta"] == duplicate["equal_day_delta"]
    assert one["sign_flip_p"] == duplicate["sign_flip_p"]
    assert one["ci_low"] == duplicate["ci_low"]
    assert one["delta_mae"] != duplicate["delta_mae"]
    adjusted = holm(pd.Series([0.04, 0.01, np.nan, 0.05]))
    np.testing.assert_allclose(adjusted, [0.08, 0.03, np.nan, 0.08], equal_nan=True)


@pytest.fixture(scope="module")
def inputs():
    if not (ROOT / "materialized/materialization_manifest.json").is_file():
        pytest.skip("Optional integration requires the authorized local ECS-10 files")
    return StudyInputs()


def test_forecast_inputs_exclude_the_quarantined_labels(inputs, monkeypatch):
    reader = pd.read_parquet

    def guarded(path, *args, **kwargs):
        assert "evaluation_labels" not in str(path)
        return reader(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", guarded)
    audited = StudyInputs(inputs.root)
    assert audited.features.groupby("mode").spread_forecast_eligible.sum().to_dict() == {
        "D1_1800": 0,
        "H60": 920,
    }
    assert not audited.sources.loc["S08", "eligible_by_clock"]
    assert "F024" in set(audited.fact_set("E06").fact_id)
    assert audited.fact_set("E06").set_index("fact_id").loc["F024", "evidence_role"] == (
        "prior_observation"
    )
    assert not audited.weather_brief("E03", revision=True)
    assert audited.narrative("E03", "revision") == audited.narrative("E03", "factual")


def test_same_neighbors_use_only_mature_nonoverlapping_days(inputs):
    pytest.importorskip("chronos")
    from phase7_forecast import analogue_groups

    path = inputs.root / "retrieval/neighbor-ledger.parquet"
    if not path.is_file():
        pytest.skip("Local retrieval ledger is not available")
    trace = pd.read_parquet(path)
    assert trace.release.le(trace.selection_issue).all()
    assert trace["last"].lt(trace.query_context_start).all()
    assert trace.delivery.dt.year.lt(2026).all()
    groups = trace.groupby("analogue_block")
    assert groups.size().eq(50).all()
    np.testing.assert_allclose(groups.weight.sum(), 1)
    information = pd.read_parquet(path.parent / "analogue-information.parquet")
    assert information.forecast_id.is_unique
    assert set(information.forecast_id) == set(inputs.features.forecast_id)
    for block, statements in analogue_groups(inputs, information):
        assert len(statements) == 1
        assert not statements[0].value_hints
        for row in block.drop_duplicates("local_hour").itertuples(index=False, name=None):
            payload = dict(zip(block.columns, row, strict=True))
            quantiles = ", ".join(
                f"{payload[f'q{q}']:.2f}"
                for q in ("0.05", "0.1", "0.25", "0.5", "0.75", "0.9", "0.95")
            )
            assert quantiles in statements[0].sentence


def test_replay_never_returns_future_forecasts_or_labels(inputs):
    pytest.importorskip("chronos")
    from phase7_dashboard import Replay

    lock = inputs.root / "forecast-lock.json"
    if not lock.is_file():
        pytest.skip("Local finalized forecasts are not available")
    replay = Replay(inputs)
    case = inputs.cases.loc["E01"]
    before = (case.issue_time_utc - pd.Timedelta(seconds=1)).isoformat()
    early = replay.replay("E01", "D1_1800", before)
    assert early["forecast"] == early["outcomes"] == early["heatmap"] == []
    issued = replay.replay("E01", "D1_1800", case.issue_time_utc.isoformat())
    assert sum(r["strategy"] == "S0" for r in issued["forecast"]) == 96
    assert not issued["outcomes"] and not issued["auction"] and not issued["later_auction"]
    mature = replay.replay("E01", "D1_1800", "2026-01-10T23:00:00Z")
    assert len(mature["outcomes"]) == 96
    assert len(mature["later_auction"]) == 92
    with pytest.raises(ValueError):
        replay.replay("E01", "D1_1800", "2027-01-01T00:00:00Z")
    assert (
        digest(inputs.root / "forecasts-finalized.parquet")
        == json.loads(lock.read_text())["sha256"]
    )
