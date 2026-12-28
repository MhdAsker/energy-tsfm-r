"""Verify the Phase 4 public evidence and collect a separate live source snapshot."""

import argparse
import hashlib
from dataclasses import asdict
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

import httpx
import pandas as pd
import yaml
from acquire_phase4_documents import enrich_notice, parse, smard_items
from run_phase2 import json_file, save_frame

from news.collector import receipt, run_polling
from news.document_store import Document, ObservationStore, read_clock
from news.event_extraction import cluster_key, dwd_cap, optional_clock, warning_measurements

ROOT = Path("artifacts/phase5b")
SOURCES = Path("configs/news_sources.yaml")


def document(row, *, source, mode, stamp, receipt_hash):
    published = optional_clock(row["source_publication_time_utc"])
    vintage = (
        max(read_clock(published), read_clock(stamp)).isoformat()
        if mode == "prospective"
        else optional_clock(row["available_at_utc"])
    )
    value = row.get("unavailable_mw")
    return Document(
        source=source,
        mode=mode,
        document_id=row["document_id"],
        version=str(row["revision_id"]),
        published=published,
        first_seen=stamp,
        retrieved=stamp,
        available=vintage,
        canonical_url=row["source_url"],
        title=row["title"],
        region=row["region"],
        category=row["category"],
        asset=row.get("facility", ""),
        technology=row.get("affected_technology", ""),
        event_effective=optional_clock(row.get("event_start")),
        event_end=optional_clock(row.get("event_end")),
        capacity_mw=float(value) if pd.notna(value) else None,
        planning=row.get("planned", ""),
        status=row.get("status", "published"),
        reliability=row["source"],
        license_status=row["license_constraints"],
        receipt_sha256=receipt_hash,
    )


def import_history():
    base = Path("artifacts/phase4")
    previous = pd.read_parquet(base / "documents.parquet")
    receipts = base / "document-receipts"
    rss = {}
    for language in ("de", "en"):
        path = receipts / f"smard-{language}.rss"
        blob = path.read_bytes()
        digest = hashlib.sha256(blob).hexdigest()
        for item in smard_items(blob, pd.Timestamp(path.stat().st_mtime, unit="s", tz="UTC")):
            rss[item["document_id"]] = (digest, item["title"])
    historical = []
    for row in previous.to_dict("records"):
        provider = "webware" if row["source"] == "Webware REMIT IIP" else "smard"
        if provider == "smard":
            digest, title = rss[row["document_id"]]
            if title != row["title"]:
                raise ValueError("RSS statement differs from the original captured version")
        else:
            sample = receipts / f"{row['document_id']}-{row['revision_id']}.html"
            digest = hashlib.sha256(sample.read_bytes()).hexdigest()
            if digest != row["detail_sha256"]:
                raise ValueError("REMIT source-detail receipt changed")
        historical.append(
            document(
                row,
                source=provider,
                mode="historical",
                stamp=optional_clock(row["acquired_at_utc"]),
                receipt_hash=digest,
            )
        )
    return historical


def versions_frame(rows):
    return pd.DataFrame(
        [
            {
                **asdict(row),
                "content_hash": row.content_hash,
                "event_id": "|".join(cluster_key(row)),
            }
            for row in rows
        ]
    )


def poll_smard(raw, url, stamp, digest):
    return (
        document(row, source="smard", mode="prospective", stamp=stamp, receipt_hash=digest)
        for row in smard_items(raw, pd.Timestamp(stamp))
    )


def poll_webware(raw, url, stamp, digest, *, root):
    with httpx.Client(timeout=15) as client:
        for row in parse(raw):
            eligible = row["region"] == "DE-LU" and "unavailability" in row["category"].casefold()
            clock, source_hash = stamp, digest
            address = urlparse(row["source_url"])
            if eligible and address.hostname == "platform.inside-information.de":
                try:
                    response = client.get(row["source_url"])
                    response.raise_for_status()
                    details = enrich_notice(SimpleNamespace(**row), response.content)
                except (httpx.HTTPError, ValueError):
                    details = {}
                if details:
                    clock = pd.Timestamp.now(tz="UTC").isoformat()
                    source_hash = receipt(response.content, row["source_url"], root, clock)
                    row.update(details)
            yield document(
                row, source="webware", mode="prospective", stamp=clock, receipt_hash=source_hash
            )


def export_warning_measurements(live, observed):
    """Derive literal values from immutable CAP receipts at their recorded clocks."""
    data = []
    alerts = observed[observed.source.eq("dwd_cap")]
    for digest, items in alerts.groupby("receipt_sha256"):
        raw = (live / "receipts" / f"{digest}.payload").read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("CAP receipt changed")
        for value in warning_measurements(raw):
            matching = items[items.document_id.eq(value["document_id"])]
            for record in matching.itertuples():
                data.append(
                    {
                        **value,
                        "available": record.available,
                        "canonical_url": record.canonical_url,
                        "receipt_sha256": digest,
                    }
                )
    fields = [
        "document_id",
        "language",
        "parameter",
        "publisher_value",
        "available",
        "canonical_url",
        "receipt_sha256",
    ]
    save_frame(
        live / "warning-measurements.parquet", pd.DataFrame(data, columns=fields).drop_duplicates()
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observe", action="store_true", help="Capture prospective snapshots")
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--interval", type=int, default=900)
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    historical = import_history()
    historical_frame = versions_frame(historical)
    save_frame(ROOT / "historical-documents.parquet", historical_frame)
    count = {
        "historical_records": len(historical),
        "historical_source_counts": historical_frame.source.value_counts().to_dict(),
        "historical_unique_operational_events": historical_frame.loc[
            historical_frame.source.eq("webware"), "event_id"
        ].nunique(),
        "historical_editorial_clusters": historical_frame.loc[
            historical_frame.source.eq("smard"), "event_id"
        ].nunique(),
    }
    if args.observe:
        conf = yaml.safe_load(SOURCES.read_text())
        live = ROOT / "prospective"
        receipts = run_polling(
            conf["sources"],
            {
                "smard": poll_smard,
                "webware": partial(poll_webware, root=live),
                "dwd_cap": dwd_cap,
            },
            live,
            cycles=args.cycles,
            interval_seconds=max(args.interval, conf["minimum_poll_seconds"]),
        )
        json_file(live / "last-poll.json", receipts)
        store = ObservationStore(live / "observations.sqlite")
        observed = versions_frame(store.read())
        if not observed.empty:
            save_frame(live / "observed-versions.parquet", observed)
            export_warning_measurements(live, observed)
        count["prospective_distinct_versions"] = len(observed)
        count["prospective_sources"] = (
            observed.source.value_counts().to_dict() if len(observed) else {}
        )
    json_file(ROOT / "news-audit.json", count)
    print(count, flush=True)


if __name__ == "__main__":
    main()
