"""Run Phase 8 collection, exact-clock shadow inference, or one-time registration."""

import argparse
import json
import logging
import signal
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from logging.handlers import RotatingFileHandler
from pathlib import Path
from threading import Event
from time import monotonic

import psutil
from acquire_phase4_documents import parse, smard_items
from phase8_identity import LOCK, ROOT, settings, show, verified

from energy_tsfm_r.prospective.ledger import (
    BERLIN,
    QUARTER,
    Facts,
    Issues,
    canonical,
    connection,
    fingerprint,
    floor_quarter,
    iso,
    now,
    utc,
)
from energy_tsfm_r.prospective.sources import Collectors


def stores(root, mode):
    return Facts(root, mode), Facts(root, mode, outcomes=True)


def collector(evidence, labels, config, root):
    return Collectors(
        evidence,
        labels,
        config["collection"],
        root,
        {"smard_rss": smard_items, "webware": lambda raw, _: parse(raw)},
    )


def log_setup(root):
    root.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("phase8")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)sZ %(levelname)s %(message)s")
    fmt.converter = __import__("time").gmtime
    file = RotatingFileHandler(
        root / "service.log", maxBytes=3_000_000, backupCount=4, encoding="utf-8"
    )
    for handler in (logging.StreamHandler(), file):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


def qualify(issues, config, clock):
    with connection(issues.path) as db:
        rows = db.execute(
            """SELECT json_extract(payload,'$.news_events') AS events FROM issues
               WHERE mode='live' AND recorded<=? AND status='issued'
               AND json_extract(payload,'$.forecasts.T1.status')='ok'
               AND json_array_length(payload,'$.news_events')>0""",
            (iso(clock),),
        )
        candidates = [json.loads(row["events"]) for row in rows]
    distinct = {event for group in candidates for event in group}
    fence = config["text"]["news_qualification"]
    return {
        "matched_issues": len(candidates),
        "distinct_events": len(distinct),
        "qualified": len(candidates) >= fence["matched_issues"]
        and len(distinct) >= fence["distinct_events"],
        "enabled": (issues.path.parent / "news-registration.json").is_file(),
    }


def seal_news(ledger, config):
    clock = now()
    counts = qualify(ledger, config, clock)
    if not counts["qualified"] or clock >= utc(config["issue_end"]):
        raise ValueError("News qualification requires 25 matched issues and five distinct events")
    start = floor_quarter(clock) + QUARTER
    lock = {
        "registered": iso(clock),
        "start": iso(start),
        "parent": ledger.experiment,
        "strategy": "T6",
        "primary": ["T6", "T1"],
        "mode": "qualified_exploratory",
        "counts": counts,
        "uses_outcome_values_for_qualification": False,
    }
    with (ledger.path.parent / "news-registration.json").open("x", encoding="utf-8") as file:
        file.write(canonical({**lock, "identity": fingerprint(lock)}) + "\n")
    return lock


def news_identity(ledger, issue):
    file = ledger.path.parent / "news-registration.json"
    if not file.exists():
        return None
    record = json.loads(file.read_text(encoding="utf-8"))
    identity = record.pop("identity")
    if (
        fingerprint(record) != identity
        or record["parent"] != ledger.experiment
        or not utc(record["registered"]) < utc(record["start"])
        or not record["counts"]["qualified"]
    ):
        raise ValueError("News registration does not match the live protocol")
    return identity if issue >= utc(record["start"]) else None


def due(ledger, config, runner, clock, logger):
    start, stop = map(utc, (config["issue_start"], config["issue_end"]))
    last = ledger.last()
    cursor = start if last is None else last + QUARTER
    final = min(floor_quarter(clock), stop - QUARTER)
    if cursor > final:
        return
    missed = 0
    while cursor <= final:
        current = now()
        if current > cursor + timedelta(seconds=config["start_grace_seconds"]):
            ledger.append(cursor, "missed", {"reason": "service_not_ready_at_issue"})
            missed += 1
        else:
            try:
                news = news_identity(ledger, cursor)
                body, reason = runner.paths(
                    cursor, cursor + timedelta(hours=1), qualified=bool(news)
                )
                if body and news:
                    body["news_registration"] = news
                changed = ledger.append(
                    cursor, "issued" if body else "ineligible", body or {"reason": reason}
                )
                if changed:
                    logger.info("issue %s %s", cursor.isoformat(), reason or "processed")
            except Exception:
                logger.exception("forecast failure at %s", cursor.isoformat())
                ledger.append(cursor, "error", {"reason": "forecast_failed_see_local_log"})
        cursor += QUARTER
    if missed:
        logger.warning("Recorded %d missed issue slots without backfilling", missed)
        ledger.event("missed_issue", count=missed)


def jobs(instance):
    return {
        "auction": lambda: instance.smard(now()) + instance.entsoe(now(), ["entsoe_auction"]),
        "forecasts": lambda: instance.entsoe(now(), ["entsoe_load", "entsoe_renewables"]),
        "weather": lambda: instance.weather(now()),
        "news": instance.news,
        "outcome": lambda: instance.idaep(now()),
    }


def service(root, cfg, args):
    evidence, labels = stores(root, "live")
    instance = collector(evidence, labels, cfg, root)
    queue, deadlines, warned = {}, {}, {}
    status = log_setup(root)
    source_jobs = jobs(instance)
    process = psutil.Process()
    stopped = Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: stopped.set())
    ledger, runner = None, None
    try:
        with ThreadPoolExecutor(max_workers=len(source_jobs)) as workers:
            for name in source_jobs:
                deadlines[name] = monotonic()
            status.info(
                "Starting %s", "collectors" if args.collect_only else "collectors and inference"
            )
            if not args.collect_only:
                from phase8_models import Runner

                seal = verified(cfg)
                ledger = Issues(root, cfg, seal["implementation_identity"], "live")
                runner = Runner(cfg, seal["manifest"], evidence, labels)
            telemetry = monotonic()
            while not stopped.is_set():
                tick = monotonic()
                for name, task in source_jobs.items():
                    if name in queue and queue[name].done():
                        try:
                            verdict = queue.pop(name).result()
                        except Exception as error:
                            verdict = [
                                {"source": name, "status": type(error).__name__, "records": 0}
                            ]
                        status.info("collection %s", canonical(verdict))
                        if verdict and not any(row["status"] == "ok" for row in verdict):
                            failures = warned.get(name, 0) + 1
                            warned[name] = failures
                            if failures == cfg["collection"]["source_outage_multiplier"]:
                                status.warning("Source group %s is unavailable", name)
                                if ledger:
                                    ledger.event("source_outage", group=name, cycles=failures)
                        else:
                            warned[name] = 0
                    if tick >= deadlines[name] and name not in queue:
                        queue[name] = workers.submit(task)
                        deadlines[name] = (
                            float("inf")
                            if args.once
                            else tick + cfg["collection"][f"{name}_seconds"]
                        )
                if args.once and not queue:
                    break
                if ledger:
                    clock = now()
                    due(ledger, cfg, runner, clock, status)
                    into_quarter = (clock - floor_quarter(clock)).total_seconds()
                    ceiling = cfg["text"]
                    if (
                        ceiling["prewarm_from_seconds"]
                        <= into_quarter
                        < ceiling["prewarm_until_seconds"]
                    ):
                        for delivery in (clock, clock.astimezone(BERLIN) + timedelta(days=1)):
                            try:
                                if runner.prewarm(delivery, clock):
                                    status.info("Daily text cache ready for %s", delivery.date())
                            except (OSError, RuntimeError, ValueError):
                                status.exception("Daily text preparation failed")
                if tick >= telemetry:
                    peak = process.memory_info()
                    details = {
                        "resident_mib": round(peak.rss / 2**20, 1),
                        "cpu_seconds": round(sum(process.cpu_times()[:2]), 2),
                    }
                    status.info("resource %s", canonical(details))
                    if ledger:
                        ledger.event("resource", **details)
                    telemetry = tick + 900
                stopped.wait(0.75)
    finally:
        instance.close()
        status.info("Stopped cleanly")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "freeze",
            "verify",
            "start",
            "collect",
            "status",
            "qualify-news",
            "recover-labels",
        ),
    )
    parser.add_argument("--root", type=Path, default=ROOT / "live")
    parser.add_argument("--once", action="store_true", help="Run one acquisition cycle")
    parser.add_argument("--days", type=int, default=30, help="Lookback for recover-labels")
    args = parser.parse_args()
    cfg = settings()
    if args.command in {"freeze", "verify"}:
        show(verified(cfg, seal=args.command == "freeze"))
    elif args.command == "recover-labels":
        if not 1 <= args.days <= 370:
            parser.error("--days must be between 1 and 370")
        evidence, labels = stores(args.root, "live")
        instance = collector(evidence, labels, cfg, args.root)
        try:
            batches = [
                instance.idaep(now(), lookback=min(18, args.days - lag + 1), days_ago=lag)
                for lag in range(0, args.days, 17)
            ]
            print(canonical(batches), flush=True)
        finally:
            instance.close()
    elif args.command in {"status", "qualify-news"}:
        seal = json.loads(LOCK.read_text(encoding="utf-8"))
        ledger = Issues(args.root, cfg, seal["implementation_identity"], "live")
        if args.command == "qualify-news":
            print(canonical(seal_news(ledger, cfg)), flush=True)
            return
        evidence, labels = stores(args.root, "live")
        print(
            canonical(
                {
                    "last_issue": ledger.last().isoformat() if ledger.last() else None,
                    "last_digest": ledger.verify(),
                    "news": qualify(ledger, cfg, now()),
                    "source_health": evidence.health(now(), limit=14)
                    + labels.health(now(), limit=5),
                }
            )
        )
    else:
        if args.once and args.command != "collect":
            parser.error("--once is a collection-only check")
        args.collect_only = args.command == "collect"
        service(args.root, cfg, args)


if __name__ == "__main__":
    main()
