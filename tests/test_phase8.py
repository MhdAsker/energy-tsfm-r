import json
import sqlite3
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from energy_tsfm_r.prospective import ledger as clocking
from energy_tsfm_r.prospective.evidence import direct_record, operational, render
from energy_tsfm_r.prospective.ledger import (
    HOUR,
    QUARTER,
    Fact,
    Facts,
    Issues,
    briefing_clock,
    connection,
    fingerprint,
    iso,
    release_clock,
    utc,
)
from energy_tsfm_r.prospective.sources import parse_entsoe, parse_inbox, parse_smard

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
CFG = yaml.safe_load(Path("configs/experiments/phase_8/prospective.yaml").read_text())
URL = "https://www.smard.de"
ISSUE = utc("2026-11-08T10:00:00Z")


def source_fact(at, source="smard_auction", **extra):
    detail = {
        "key": "de-lu-quarter",
        "variable": "auction",
        "role": "auction",
        "region": "DE-LU",
        "valid_from": iso(ISSUE + HOUR),
        "valid_to": iso(ISSUE + HOUR + QUARTER),
        "available": iso(at),
        "acquired": iso(at),
        "value": 45.0,
        "unit": "EUR/MWh",
        "source": source,
        "receipt": fingerprint(b"source"),
        "url": URL,
    }
    return Fact(**{**detail, **extra})


def payload(at=ISSUE):
    return {
        "inputs": [{"available": iso(at)}],
        "auction": 45.0,
        "regimes": [],
        "news_events": [],
        "forecasts": {
            "S0": {
                "point": 47.0,
                "quantiles": [10, 20, 33, 47, 55, 62, 70],
                "seconds": 0.01,
                "status": "ok",
            },
            "T1": {
                "point": 49.0,
                "quantiles": [12, 21, 33, 49, 56, 64, 71],
                "seconds": 0.01,
                "status": "ok",
            },
        },
    }


def test_berlin_clocks_preserve_dst_and_physical_h60():
    delivery = utc("2027-03-28T01:15:00Z")
    assert briefing_clock(delivery) == utc("2027-03-27T17:00:00Z")
    assert release_clock(delivery) == utc("2027-03-29T22:00:00Z")
    assert delivery - HOUR == utc("2027-03-28T00:15:00Z")
    later = utc("2027-10-31T01:00:00Z")
    assert briefing_clock(later) == utc("2027-10-30T16:00:00Z")
    with pytest.raises(ValueError):
        utc("2027-10-31T02:00:00")


def test_source_versions_keep_first_seen_and_do_not_resurface_shifted_old_scope(tmp_path):
    evidence = Facts(tmp_path, "dry")
    first = ISSUE - HOUR
    raw = b"source"
    for acquired, value in [(first, 45), (first + QUARTER, 45), (ISSUE, 46), (ISSUE + QUARTER, 45)]:
        row = source_fact(acquired, value=value)
        evidence.record(row.source, acquired, URL, "ok", 0, raw, [row])
    start, stop = ISSUE + HOUR, ISSUE + HOUR * 2
    all_versions = evidence.visible(ISSUE + QUARTER, start, stop)
    assert [r.value for _, r in all_versions] == [45, 46, 45]
    assert evidence.visible(first + QUARTER, start, stop, latest=True)[0][1].available == iso(first)
    assert evidence.visible(first - QUARTER, start, stop) == []
    shift_at = ISSUE + HOUR
    shifted = source_fact(shift_at, valid_from=iso(stop), valid_to=iso(stop + QUARTER))
    evidence.record(shifted.source, shift_at, URL, "ok", 0, raw, [shifted])
    assert evidence.visible(shift_at, start, stop, latest=True) == []
    with pytest.raises(ValueError, match="belongs"):
        Facts(tmp_path, "live")


def test_archive_and_outcome_watermarks_are_fail_closed(tmp_path):
    labels = Facts(tmp_path, "dry", outcomes=True)
    delivery = ISSUE + HOUR
    with pytest.raises(ValueError, match=r"D\+2"):
        source_fact(ISSUE, "idaep", variable="idaep", role="observation")
    published = release_clock(delivery)
    late = published + QUARTER
    outcome = source_fact(late, "idaep", variable="idaep", role="observation")
    labels.record("idaep", late, URL, "ok", 0, b"source", [outcome])
    assert labels.visible(published, delivery, delivery + QUARTER) == []
    assert len(labels.visible(late, delivery, delivery + QUARTER)) == 1


def test_forecast_deduplication_does_not_replace_first_row(tmp_path):
    ledger = Issues(tmp_path, CFG, "fixture", "dry")
    assert ledger.append(ISSUE, "issued", payload(), dry_clock=ISSUE + timedelta(seconds=2))
    reloaded = Issues(tmp_path, CFG, "fixture", "dry")
    assert not reloaded.append(ISSUE, "error", {}, dry_clock=ISSUE + HOUR)
    assert reloaded.verify() == ledger.verify()
    with (
        connection(reloaded.path) as db,
        pytest.raises(sqlite3.IntegrityError, match="append-only"),
    ):
        db.execute("DELETE FROM issues")
    assert reloaded.read(ISSUE) == []
    assert reloaded.read(ISSUE + QUARTER)[0]["status"] == "issued"


def test_future_inputs_and_late_recording_are_rejected(tmp_path, monkeypatch):
    ledger = Issues(tmp_path, CFG, "fixture", "dry")
    with pytest.raises(ValueError, match="Input availability"):
        ledger.append(ISSUE, "issued", payload(ISSUE + QUARTER), dry_clock=ISSUE)
    ledger.append(ISSUE, "issued", payload(), dry_clock=ISSUE + QUARTER)
    assert ledger.read(ISSUE + QUARTER)[0]["status"] == "missed"
    actual = utc(CFG["issue_start"])
    live = Issues(tmp_path / "live", CFG, "fixture", "live")
    monkeypatch.setattr(clocking, "now", lambda: actual - QUARTER)
    with pytest.raises(ValueError, match="not occurred"):
        live.append(actual, "issued", payload(actual))
    with pytest.raises(ValueError, match="system clock"):
        live.append(actual, "issued", payload(actual), dry_clock=actual)


def test_auction_parsers_keep_quarters_and_reconstruct_only_documented_steps():
    epoch = int(ISSUE.timestamp() * 1000)
    raw = json.dumps({"series": [[epoch, -8], [epoch + 900000, None]]}).encode()
    found = list(parse_smard(raw, ISSUE, URL, fingerprint(raw)))
    assert len(found) == 1 and found[0].value == -8
    raw = b"""<Publication_MarketDocument><TimeSeries><currency_Unit.name>EUR</currency_Unit.name>
      <price_Measure_Unit.name>MWH</price_Measure_Unit.name><curveType>A03</curveType><Period>
      <timeInterval><start>2026-11-08T11:00Z</start><end>2026-11-08T12:00Z</end></timeInterval>
      <resolution>PT15M</resolution><Point><position>1</position><price.amount>66</price.amount>
      </Point><Point><position>3</position><price.amount>-1</price.amount></Point></Period>
      </TimeSeries></Publication_MarketDocument>"""
    facts = list(parse_entsoe(raw, ISSUE, URL, fingerprint(raw), "entsoe_auction"))
    assert [r.value for r in facts] == [66, 66, -1, -1]
    assert all(r.available == iso(ISSUE) for r in facts)
    with pytest.raises(ValueError, match="acknowledgement"):
        list(parse_entsoe(b"<Acknowledgement_MarketDocument/>", ISSUE, URL, "x", "entsoe_auction"))


def test_operational_deduplication_and_role_preservation():
    fields = {
        "id": "operator-A",
        "event": "canonical-event",
        "variable": "plant_availability",
        "url": "https://www.transnetbw.de/notice",
        "published": iso(ISSUE - HOUR),
        "region": "DE-LU",
        "start": iso(ISSUE),
        "end": iso(ISSUE + HOUR * 2),
        "fact": "Status",
        "unit": "MW",
        "value": 350,
    }
    raw = json.dumps([fields, {**fields, "id": "operator-B"}]).encode()
    facts = list(parse_inbox(raw, ISSUE, URL, fingerprint(raw)))
    available = operational([(r.content, r) for r in facts], ISSUE + HOUR, ISSUE)
    assert len(available) == 1
    row = direct_record(*available[0])
    for form in ("compact", "factual", "paraphrase"):
        text = render([row], form)
        assert "350 MW" in text and "announcement" in text and "DE-LU" in text
        assert "higher price" not in text


def test_maturity_monitor_and_leave_one_event_out(tmp_path):
    from phase8_score import leave_one_event_out, monitor

    ledger = Issues(tmp_path, CFG, "fixture", "dry")
    outcomes = Facts(tmp_path, "dry", outcomes=True)
    assert ledger.append(ISSUE, "issued", payload(), dry_clock=ISSUE)
    release = release_clock(ISSUE + HOUR)
    label = source_fact(release, "idaep", variable="idaep", role="observation")
    outcomes.record("idaep", release, URL, "ok", 0, b"source", [label])
    assert monitor(ledger, outcomes, ISSUE, CFG)["matured_products"] == 0
    assert monitor(ledger, outcomes, release, CFG)["matured_products"] == 1
    with pytest.raises(ValueError, match="complete issue"):
        monitor(ledger, outcomes, release, CFG, full=True)
    effect = leave_one_event_out(
        pd.DataFrame({"events": [["A"], ["A", "B"], ["B"]], "delta": np.array([4.0, 0.0, -2.0])})
    )
    assert {row["excluded_event"]: row["change_mae"] for row in effect} == {"A": -2.0, "B": 4.0}
