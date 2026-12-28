"""Deterministic adapters and a bounded polling loop for public source snapshots."""

import hashlib
import json
import xml.etree.ElementTree as ET
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from time import sleep

import httpx

from news.document_store import ObservationStore, read_clock


def receipt(raw, url, root, stamp):
    digest = hashlib.sha256(raw).hexdigest()
    folder = root / "receipts"
    folder.mkdir(parents=True, exist_ok=True)
    binary = folder / f"{digest}.payload"
    if not binary.exists():
        binary.write_bytes(raw)
    with (root / "poll-log.jsonl").open("a", encoding="utf-8") as file:
        file.write(
            json.dumps({"url": url, "retrieved": stamp, "sha256": digest, "bytes": len(raw)}) + "\n"
        )
    return digest


def run_polling(sources, adapters, root: Path, *, cycles=1, interval_seconds=900):
    if cycles < 1 or interval_seconds < 900:
        raise ValueError("use at least one cycle and a 15 minute minimum interval")
    store = ObservationStore(root / "observations.sqlite")
    observations = []
    with httpx.Client(timeout=25, follow_redirects=True) as client:
        for i in range(cycles):
            for name, cfg in sources.items():
                for url in cfg["urls"]:
                    try:
                        res = client.get(url)
                        res.raise_for_status()
                        stamp = datetime.now(UTC).isoformat()
                        digest = receipt(res.content, url, root, stamp)
                        docs = list(adapters[name](res.content, url, stamp, digest))
                        if any(read_clock(d.available) < read_clock(stamp) for d in docs):
                            raise ValueError(
                                "new source snapshot cannot establish older availability"
                            )
                        observations.append(
                            {
                                "source": name,
                                "url": url,
                                "status": res.status_code,
                                "retrieved": stamp,
                                "records": len(docs),
                                "new_versions": store.save(docs),
                                "sha256": digest,
                            }
                        )
                    except (httpx.HTTPError, ValueError, ET.ParseError, zipfile.BadZipFile) as err:
                        observations.append(
                            {"source": name, "url": url, "error": type(err).__name__}
                        )
                        print(f"{name} capture failed: {type(err).__name__}", flush=True)
            if i + 1 < cycles:
                sleep(interval_seconds)
    return observations
