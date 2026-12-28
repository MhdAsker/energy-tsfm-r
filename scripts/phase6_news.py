"""Extend the prospective notice corpus without touching the historical ledger."""

import argparse
from functools import partial

import pandas as pd
import yaml
from phase5b_news import (
    SOURCES,
    export_warning_measurements,
    poll_smard,
    poll_webware,
    versions_frame,
)
from phase6_native import PHASE5B, ROOT
from run_phase2 import json_file, save_frame

from news.collector import run_polling
from news.document_store import ObservationStore
from news.event_extraction import dwd_cap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=int, default=1)
    args = parser.parse_args()
    live = ROOT / "prospective"
    cfg = yaml.safe_load(SOURCES.read_text())
    logs = run_polling(
        cfg["sources"],
        {"smard": poll_smard, "webware": partial(poll_webware, root=live), "dwd_cap": dwd_cap},
        live,
        cycles=args.cycles,
        interval_seconds=cfg["minimum_poll_seconds"],
    )
    json_file(live / "last-poll.json", logs)
    seen = ObservationStore(live / "observations.sqlite").read()
    archived = ObservationStore(PHASE5B / "prospective" / "observations.sqlite").read()
    if not seen and not archived:
        raise ValueError("No verifiable source observations are available")
    current = versions_frame(seen)
    if len(current):
        save_frame(live / "observed-versions.parquet", current)
        export_warning_measurements(live, current)
    previous = versions_frame(archived)
    phase5b_hashes = set(previous.content_hash)
    previous = previous.assign(receipt_collection="phase5b")
    merged = (
        pd.concat([previous, current.assign(receipt_collection="phase6")], ignore_index=True)
        .sort_values("first_seen")
        .drop_duplicates("content_hash")
    )
    save_frame(live / "cumulative-first-seen.parquet", merged)
    out = {
        "historical_documents": 24,
        "historical_distinct_operational_events": 6,
        "historical_matched_operational_events": 0,
        "phase6_observed_versions": len(current),
        "genuinely_new_versions": int((~merged.content_hash.isin(phase5b_hashes)).sum()),
        "cumulative_distinct_versions": len(merged),
        "cumulative_sources": merged.source.value_counts().to_dict(),
        "historical_effect_estimable": False,
        "collects_2027_forecast_outcomes": False,
    }
    json_file(ROOT / "news-coverage.json", out)
    print(out, flush=True)


if __name__ == "__main__":
    main()
