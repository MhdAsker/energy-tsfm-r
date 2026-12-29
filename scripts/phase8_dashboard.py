"""Loopback research observatory for prospective and engineering issue ledgers."""

import argparse
import json
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from phase8_identity import LOCK, ROOT, settings
from phase8_score import monitor
from run_phase8 import qualify, stores

from energy_tsfm_r.prospective.ledger import Issues, connection, iso, now, release_clock, utc

HTML = Path("dashboard/phase8.html")


class Observatory:
    def __init__(self, root):
        self.root = root
        self.cfg = settings()
        registration = json.loads(LOCK.read_text(encoding="utf-8"))
        self.identity = registration["implementation_identity"]

    def mode(self, mode):
        if mode not in {"live", "dry"}:
            raise ValueError("Choose live or engineering")
        folder = self.root / mode
        evidence, outcomes = stores(folder, mode)
        return Issues(folder, self.cfg, self.identity, mode), evidence, outcomes

    def cutoff(self, ledger, supplied):
        if ledger.mode == "live":
            clock = utc(supplied) if supplied else now()
            if clock > now():
                raise ValueError("The live clock cannot be advanced")
            return clock
        if supplied:
            clock = utc(supplied)
            if clock.year >= 2027:
                raise ValueError("Engineering replay is limited to pre-2027 dates")
            return clock
        latest = ledger.last()
        return release_clock(latest) if latest is not None else utc("2026-12-29T00:00:00Z")

    def snapshot(self, mode, supplied, chosen):
        ledger, evidence, outcomes = self.mode(mode)
        clock = self.cutoff(ledger, supplied)
        items = ledger.read(clock, limit=36)
        selected = next(
            (row for row in items if row["issue"] == chosen), items[0] if items else None
        )
        timeline = []
        if items:
            oldest = min(row["delivery"] for row in items)
            label_versions = outcomes.visible(clock, oldest, clock, variable="idaep")
            labels = {}
            for ref, row in reversed(label_versions):
                labels[row.valid_from] = {
                    "value": row.value,
                    "released": row.available,
                    "receipt": ref,
                }
            timeline = [
                {
                    "issue": row["issue"],
                    "delivery": row["delivery"],
                    "recorded": row["recorded"],
                    "status": row["status"],
                    "target_release": iso(release_clock(row["delivery"])),
                    "outcome": labels.get(row["delivery"]),
                    "auction": row["payload"].get("auction"),
                    "native": row["payload"].get("forecasts", {}).get("S0", {}).get("point"),
                    "compact": row["payload"].get("forecasts", {}).get("T1", {}).get("point"),
                }
                for row in items
            ]
        health = evidence.health(clock, limit=120) + outcomes.health(clock, limit=35)
        latest = {}
        for poll in sorted(health, key=lambda row: row["at"], reverse=True):
            latest.setdefault(poll["source"], poll)
        with connection(ledger.path) as db:
            summary = [
                dict(row)
                for row in db.execute(
                    "SELECT status,COUNT(*) AS count FROM issues "
                    "WHERE recorded<=? AND mode=? GROUP BY status",
                    (iso(clock), mode),
                )
            ]
            events = [
                dict(row)
                for row in db.execute(
                    "SELECT * FROM runtime_events WHERE at<=? ORDER BY rowid DESC LIMIT 10",
                    (iso(clock),),
                )
            ]
        notices = evidence.visible(clock, clock.replace(hour=0, minute=0), clock, latest=True)
        return {
            "mode": mode,
            "at": iso(clock),
            "timeline": timeline,
            "selected": selected,
            "summary": summary,
            "health": list(latest.values()),
            "alerts": events,
            "news": {"matched_issues": 0, "distinct_events": 0, "qualified": False}
            if mode == "dry"
            else qualify(ledger, self.cfg, clock),
            "source_notices": [
                {
                    "source": row.source,
                    "url": row.url,
                    "published": row.published,
                    "acquired": row.acquired,
                    "status": row.status,
                    "detail": row.detail,
                }
                for _, row in notices
                if row.role == "announcement"
            ][:25],
        }

    def performance(self, mode, supplied):
        ledger, _, outcomes = self.mode(mode)
        return monitor(ledger, outcomes, self.cutoff(ledger, supplied), self.cfg)


class Handler(BaseHTTPRequestHandler):
    def __init__(self, obs, *args, **kwargs):
        self.obs = obs
        super().__init__(*args, **kwargs)

    def respond(self, status, value, *, media="application/json"):
        raw = (
            json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
            if isinstance(value, dict)
            else value
        )
        self.send_response(status)
        self.send_header("Content-Type", media)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        request = urlsplit(self.path)
        args = parse_qs(request.query)
        mode = args.get("mode", ["live"])[0]
        clock = args.get("at", [None])[0]
        try:
            if request.path == "/":
                self.respond(200, HTML.read_bytes(), media="text/html; charset=utf-8")
            elif request.path == "/api/status":
                self.respond(200, self.obs.snapshot(mode, clock, args.get("issue", [None])[0]))
            elif request.path == "/api/performance":
                self.respond(200, self.obs.performance(mode, clock))
            else:
                self.respond(404, {"error": "Unknown route"})
        except (ValueError, KeyError) as error:
            self.respond(422, {"error": str(error)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--port", type=int, default=8768)
    args = cli.parse_args()
    with ThreadingHTTPServer(
        ("127.0.0.1", args.port), partial(Handler, Observatory(args.root))
    ) as server:
        print(f"Phase 8 observatory at http://127.0.0.1:{args.port}", flush=True)
        server.serve_forever()
