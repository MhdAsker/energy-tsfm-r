"""Store immutable news versions and expose conservative as-of views."""

import hashlib
import json
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class Document:
    source: str
    document_id: str
    canonical_url: str
    version: str
    published: str
    first_seen: str
    retrieved: str
    available: str
    title: str
    region: str
    category: str
    reliability: str
    license_status: str
    mode: str
    modified: str | None = None
    event_occurred: str | None = None
    event_effective: str | None = None
    event_end: str | None = None
    asset: str = ""
    technology: str = ""
    capacity_mw: float | None = None
    planning: str = ""
    severity: str = ""
    zone: str = ""
    status: str = "published"
    references: tuple[str, ...] = ()
    receipt_sha256: str = ""

    def __post_init__(self):
        bounds = [
            read_clock(getattr(self, field))
            for field in ("published", "first_seen", "retrieved", "available")
        ]
        published, first_seen, retrieved, available = bounds
        if available < published or retrieved < first_seen:
            raise ValueError("inconsistent evidence clocks")
        if self.mode not in {"historical", "prospective"}:
            raise ValueError("document collection mode must be explicit")
        if self.mode == "prospective" and available < first_seen:
            raise ValueError("prospective evidence cannot be backdated")
        if self.modified is not None and read_clock(self.modified) > available:
            raise ValueError("available payload must reflect its modification clock")

    @property
    def content_hash(self):
        fields = asdict(self)
        for field in ("first_seen", "retrieved", "available", "mode", "receipt_sha256"):
            fields.pop(field)
        return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def read_clock(value):
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp) or timestamp.tzinfo is None:
        raise ValueError("a verified timezone-aware source timestamp is required")
    return timestamp.tz_convert("UTC")


def as_of(documents, issue, mode="historical"):
    time = read_clock(issue)
    latest = {}
    visible = sorted(
        (d for d in documents if d.mode == mode and read_clock(d.available) <= time),
        key=lambda d: (read_clock(d.modified or d.published), read_clock(d.available), d.version),
    )
    for row in visible:
        latest[row.source, row.document_id] = row
        for reference in row.references:
            latest.pop((row.source, reference), None)
    return [
        row
        for row in latest.values()
        if row.status.casefold() not in {"cancel", "dismissed", "withdrawn"}
    ]


class ObservationStore:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def save(self, documents):
        rows = list(documents)
        if any(row.mode != "prospective" for row in rows):
            raise ValueError("the first-seen ledger accepts only new prospective captures")
        with sqlite3.connect(self.path) as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS versions "
                "(hash TEXT PRIMARY KEY, source TEXT, first_seen TEXT, payload TEXT)"
            )
            changes = connection.total_changes
            connection.executemany(
                "INSERT OR IGNORE INTO versions VALUES (?, ?, ?, ?)",
                [
                    (r.content_hash, r.source, r.first_seen, json.dumps(asdict(r), sort_keys=True))
                    for r in rows
                ],
            )
            return connection.total_changes - changes

    def read(self):
        if not self.path.exists():
            return []
        with sqlite3.connect(self.path) as connection:
            records = connection.execute(
                "SELECT payload FROM versions ORDER BY first_seen,source,hash"
            ).fetchall()
        documents = []
        for (payload,) in records:
            fields = json.loads(payload)
            fields["references"] = tuple(fields["references"])
            documents.append(Document(**fields))
        return documents
