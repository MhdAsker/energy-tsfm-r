"""Versioned source capture and transactional, append-only issue records."""

import hashlib
import json
import math
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

BERLIN = ZoneInfo("Europe/Berlin")
QUARTER = timedelta(minutes=15)
HOUR = timedelta(hours=1)


def utc(value):
    value = datetime.fromisoformat(value) if isinstance(value, str) else value
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("An explicit timezone-aware timestamp is required")
    return value.astimezone(UTC)


def iso(value):
    return utc(value).isoformat(timespec="microseconds")


def now():
    return datetime.now(UTC)


def floor_quarter(value):
    value = utc(value)
    return value.replace(minute=value.minute // 15 * 15, second=0, microsecond=0)


def release_clock(delivery):
    day = utc(delivery).astimezone(BERLIN).date() + timedelta(days=2)
    return datetime.combine(day, time(), BERLIN).astimezone(UTC)


def briefing_clock(delivery):
    day = utc(delivery).astimezone(BERLIN).date() - timedelta(days=1)
    return datetime.combine(day, time(18), BERLIN).astimezone(UTC)


def canonical(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    )


def fingerprint(value):
    return hashlib.sha256(
        value if isinstance(value, bytes) else canonical(value).encode()
    ).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


@dataclass(frozen=True)
class Fact:
    source: str
    key: str
    variable: str
    role: str
    region: str
    valid_from: str
    valid_to: str
    acquired: str
    available: str
    url: str
    receipt: str
    value: float | None = None
    unit: str = ""
    published: str | None = None
    initialized: str | None = None
    status: str = "captured"
    uncertainty: str = "unspecified"
    event: str = ""
    detail: str = ""
    mechanism: str = ""
    previous: float | None = None
    previous_ref: str | None = None
    supersedes: tuple[str, ...] = ()

    def __post_init__(self):
        for field in (
            "valid_from",
            "valid_to",
            "acquired",
            "available",
            "published",
            "initialized",
        ):
            value = getattr(self, field)
            if value is not None:
                object.__setattr__(self, field, iso(value))
        if (
            self.valid_to <= self.valid_from
            or self.available < self.acquired
            or any(x is not None and x > self.available for x in (self.published, self.initialized))
        ):
            raise ValueError("Inconsistent source, availability or effective clocks")
        if self.value is not None and (not math.isfinite(self.value) or not self.unit):
            raise ValueError("A numeric fact needs a finite value with its unit")
        if self.previous is not None and (
            not self.previous_ref or self.value is None or not math.isfinite(self.previous)
        ):
            raise ValueError("A revision needs two comparable values and a prior reference")
        if not self.url.startswith("https://"):
            raise ValueError("Evidence URL must be HTTPS")
        if self.variable == "idaep" and (
            self.role != "observation" or self.available < iso(release_clock(self.valid_from))
        ):
            raise ValueError("ID-AEP violates Berlin D+2 maturity")

    @property
    def content(self):
        fields = asdict(self)
        for key in ("acquired", "available", "receipt"):
            fields.pop(key)
        return fingerprint(fields)


@contextmanager
def connection(path):
    db = sqlite3.connect(path, timeout=30)
    db.row_factory = sqlite3.Row
    try:
        with db:
            yield db
    finally:
        db.close()


def initialize(path, schema, tables):
    with connection(path) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=FULL")
        db.executescript(schema)
        db.execute(
            "CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        for table in (*tables, "metadata"):
            for operation in ("UPDATE", "DELETE"):
                db.execute(
                    f"CREATE TRIGGER IF NOT EXISTS append_{table}_{operation} "
                    f"BEFORE {operation} ON {table} BEGIN "
                    "SELECT RAISE(ABORT, 'append-only ledger'); END"
                )


def bind(path, mode, key="mode"):
    with connection(path) as db:
        db.execute("INSERT OR IGNORE INTO metadata VALUES (?,?)", (key, mode))
        found = db.execute("SELECT value FROM metadata WHERE key=?", (key,)).fetchone()[0]
        if found != mode:
            raise ValueError(f"{path.name} belongs to {found}, not {mode}")


FACTS_SQL = """
CREATE TABLE IF NOT EXISTS versions (
    hash TEXT PRIMARY KEY, source TEXT NOT NULL, variable TEXT NOT NULL,
    item_key TEXT NOT NULL, available TEXT NOT NULL, valid_from TEXT NOT NULL,
    valid_to TEXT NOT NULL, epoch INTEGER NOT NULL, body TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS version_lookup ON versions (variable, valid_from, available);
CREATE INDEX IF NOT EXISTS version_key ON versions (source, item_key, epoch);
CREATE TABLE IF NOT EXISTS receipts (
    hash TEXT PRIMARY KEY, payload BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS polls (
    rowid INTEGER PRIMARY KEY, source TEXT NOT NULL, at TEXT NOT NULL, status TEXT NOT NULL,
    records INTEGER NOT NULL, receipt TEXT, endpoint TEXT NOT NULL, seconds REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS poll_source ON polls (source, at);
"""

ISSUES_SQL = """
CREATE TABLE IF NOT EXISTS issues (
    issue TEXT PRIMARY KEY, delivery TEXT NOT NULL UNIQUE, recorded TEXT NOT NULL,
    mode TEXT NOT NULL, status TEXT NOT NULL, experiment TEXT NOT NULL,
    previous_digest TEXT, digest TEXT NOT NULL, payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runtime_events (
    rowid INTEGER PRIMARY KEY, at TEXT NOT NULL, kind TEXT NOT NULL, details TEXT NOT NULL
);
"""


class Facts:
    def __init__(self, root, mode, *, outcomes=False):
        self.path = Path(root) / ("outcomes.sqlite" if outcomes else "evidence.sqlite")
        self.mode = mode
        self.outcomes = outcomes
        self.path.parent.mkdir(parents=True, exist_ok=True)
        initialize(self.path, FACTS_SQL, ("versions", "receipts", "polls"))
        bind(self.path, mode)

    def record(self, source, stamp, endpoint, status, seconds, raw=None, facts=()):
        stamp = iso(stamp)
        receipt = fingerprint(raw) if raw is not None else None
        rows = list(facts)
        for row in rows:
            valid_mode = row.status != "engineering" or self.mode == "dry"
            if (
                not valid_mode
                or row.source != source
                or row.acquired != stamp
                or row.receipt != receipt
                or ("idaep" == row.variable) != self.outcomes
            ):
                raise ValueError("Fact is attached to the wrong receipt, ledger or mode")
        with connection(self.path) as db:
            if raw is not None:
                db.execute("INSERT OR IGNORE INTO receipts VALUES (?,?)", (receipt, raw))
            for row in rows:
                # Preserve A -> B -> A as three versions, while repeated polls of A are idempotent.
                prior = db.execute(
                    "SELECT hash,epoch FROM versions WHERE source=? AND item_key=? "
                    "ORDER BY epoch DESC LIMIT 1",
                    (row.source, row.key),
                ).fetchone()
                epoch = 0 if prior is None else prior["epoch"] + 1
                if prior is not None and prior["hash"] == fingerprint([row.content, epoch - 1]):
                    continue
                db.execute(
                    "INSERT INTO versions VALUES (?,?,?,?,?,?,?,?,?)",
                    (
                        fingerprint([row.content, epoch]),
                        row.source,
                        row.variable,
                        row.key,
                        row.available,
                        row.valid_from,
                        row.valid_to,
                        epoch,
                        canonical(asdict(row)),
                    ),
                )
            db.execute(
                "INSERT INTO polls(source,at,status,records,receipt,endpoint,seconds) "
                "VALUES (?,?,?,?,?,?,?)",
                (source, stamp, status, len(rows), receipt, endpoint, seconds),
            )

    def visible(self, cutoff, start, end, *, variable=None, latest=False):
        where = "available<=? AND valid_to>? AND valid_from<?"
        params = [iso(cutoff), iso(start), iso(end)]
        if variable is not None:
            where += " AND variable=?"
            params.append(variable)
        if latest:
            where += (
                " AND NOT EXISTS (SELECT 1 FROM versions n WHERE n.source=v.source "
                "AND n.item_key=v.item_key AND n.epoch>v.epoch AND n.available<=?)"
            )
            params.append(iso(cutoff))
        statement = (
            "SELECT hash,body FROM versions v WHERE "
            + where
            + " ORDER BY available DESC,epoch DESC,rowid DESC"
        )
        with connection(self.path) as db:
            records = [
                (r["hash"], Fact(**json.loads(r["body"]))) for r in db.execute(statement, params)
            ]
        known, active = set(), []
        for ref, row in records:
            key = row.source, row.key
            if key not in known:
                active.append((ref, row))
                known.update((row.source, label) for label in (row.key, *row.supersedes))
        return active if latest else records

    def health(self, cutoff, *, limit=100):
        with connection(self.path) as db:
            return [
                dict(r)
                for r in db.execute(
                    "SELECT * FROM polls WHERE at<=? ORDER BY rowid DESC LIMIT ?",
                    (iso(cutoff), limit),
                )
            ]


class Issues:
    def __init__(self, root, config, experiment, mode):
        self.path = Path(root) / "forecasts.sqlite"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.cfg, self.experiment, self.mode = config, experiment, mode
        initialize(self.path, ISSUES_SQL, ("issues", "runtime_events"))
        bind(self.path, mode)
        bind(self.path, experiment, key="experiment")

    def event(self, kind, **details):
        with connection(self.path) as db:
            db.execute(
                "INSERT INTO runtime_events(at,kind,details) VALUES (?,?,?)",
                (iso(now()), kind, canonical(details)),
            )

    def last(self):
        with connection(self.path) as db:
            row = db.execute("SELECT MAX(issue) FROM issues").fetchone()[0]
        return utc(row) if row else None

    def append(self, issue, status, payload, *, dry_clock=None):
        issue = utc(issue)
        delivery = issue + timedelta(minutes=self.cfg["lead_minutes"])
        if issue != floor_quarter(issue):
            raise ValueError("Issue must lie on the physical UTC quarter-hour grid")
        if self.mode == "live":
            if dry_clock or not utc(self.cfg["issue_start"]) <= issue < utc(self.cfg["issue_end"]):
                raise ValueError("Live issues require the independent period and the system clock")
        else:
            if issue.year >= 2027 or dry_clock is None:
                raise ValueError("Engineering issues require a pre-2027 clock")
        with connection(self.path) as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM issues WHERE issue=?", (iso(issue),)).fetchone():
                return False
            recorded = now() if self.mode == "live" else utc(dry_clock)
            if recorded < issue:
                raise ValueError("Issue has not occurred")
            if status == "issued" and (
                recorded >= delivery
                or recorded > issue + timedelta(seconds=self.cfg["commit_grace_seconds"])
            ):
                status, payload = "missed", {"reason": "issue_commit_deadline"}
            if status == "issued":
                validate_payload(payload, issue)
            prior = db.execute("SELECT digest FROM issues ORDER BY rowid DESC LIMIT 1").fetchone()
            previous = prior["digest"] if prior else None
            core = [
                iso(issue),
                iso(delivery),
                iso(recorded),
                self.mode,
                status,
                self.experiment,
                previous,
            ]
            db.execute(
                "INSERT INTO issues VALUES (?,?,?,?,?,?,?,?,?)",
                (*core, fingerprint([core, payload]), canonical(payload)),
            )
        return True

    def read(self, cutoff, *, limit=None, lower=None):
        query = "SELECT * FROM issues WHERE recorded<=? AND mode=?"
        params = [iso(cutoff), self.mode]
        if lower is not None:
            query += " AND issue>=?"
            params.append(iso(lower))
        query += " ORDER BY issue DESC"
        if limit:
            query += " LIMIT ?"
            params.append(limit)
        with connection(self.path) as db:
            return [
                {**dict(r), "payload": json.loads(r["payload"])} for r in db.execute(query, params)
            ]

    def verify(self):
        previous = None
        with connection(self.path) as db:
            for row in db.execute("SELECT * FROM issues ORDER BY rowid"):
                core = list(row)[:7]
                if row["previous_digest"] != previous or row["digest"] != fingerprint(
                    [core, json.loads(row["payload"])]
                ):
                    raise ValueError("Issue digest chain failed")
                previous = row["digest"]
        return previous


def validate_payload(payload, issue):
    for record in payload["inputs"]:
        if utc(record["available"]) > issue:
            raise ValueError("Input availability exceeds issue cutoff")
    for item in payload.get("neighbors", []):
        context_start = payload.get("retrieval_context_start", payload["history_start"])
        if utc(item["released"]) > issue or utc(item["end"]) >= utc(context_start):
            raise ValueError("Unreleased or overlapping historical analogue")
    for branch in payload["forecasts"].values():
        point, q = branch.get("point"), branch.get("quantiles")
        if point is not None and not math.isfinite(point):
            raise ValueError("Nonfinite point forecast")
        if q is not None and (
            len(q) != 7
            or not all(map(math.isfinite, q))
            or any(a > b for a, b in zip(q[:-1], q[1:], strict=True))
        ):
            raise ValueError("Invalid forecast quantiles")
