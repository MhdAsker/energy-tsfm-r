"""Publish only aggregate receipt health and day-ahead source parity."""

import json
from datetime import timedelta
from pathlib import Path

import pandas as pd
from phase8_identity import ROOT, settings
from run_phase8 import stores

from energy_tsfm_r.prospective.ledger import iso, now, utc


def main():
    evidence, outcomes = stores(ROOT / "live", "live")
    cutoff = min(now(), utc(settings()["issue_start"]))
    data = evidence.visible(
        cutoff, cutoff - timedelta(days=21), cutoff, variable="auction", latest=True
    )
    captured = pd.DataFrame(
        [
            {"delivery_start": pd.Timestamp(row.valid_from), "captured": row.value}
            for _, row in data
            if row.source == "smard_auction"
        ],
        columns=["delivery_start", "captured"],
    )
    panel = pd.read_parquet(
        "data/processed/market_panel.parquet",
        columns=["delivery_start", "day_ahead_price_eur_mwh"],
    )
    matched = captured.merge(panel, on="delivery_start", validate="one_to_one").dropna()
    errors = abs(matched.captured - matched.day_ahead_price_eur_mwh)
    polls = evidence.health(cutoff, limit=500) + outcomes.health(cutoff, limit=500)
    statuses = {}
    for row in sorted(polls, key=lambda row: row["at"], reverse=True):
        source = row["source"]
        statuses.setdefault(source, {"status": row["status"], "records": row["records"]})
    result = {
        "audit_cutoff": iso(cutoff),
        "source_health": statuses,
        "smard_to_frozen_entsoe": {
            "matched_quarters": len(matched),
            "within_1e_8": int(errors.le(1e-8).sum()),
            "maximum_eur_mwh_difference": None if errors.empty else float(errors.max()),
        },
        "prospective_targets_read": 0,
    }
    out = Path("results/phase8")
    out.mkdir(parents=True, exist_ok=True)
    (out / "source-verification.json").write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
