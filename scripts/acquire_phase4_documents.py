"""Collect public, versioned REMIT electricity bulletin metadata."""

import hashlib
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urljoin

import httpx
import pandas as pd
from bs4 import BeautifulSoup

ROOT = Path("artifacts/phase4")
BASE = "https://platform.inside-information.de"
BOARD = BASE + "/de/site/index"
DE_ZONES = {"10Y1001A1001A82H"}
DE_OPERATORS = {"11XSWROSTOCK---Y": "Stadtwerke Rostock AG"}
SMARD = "https://www.smard.de"


def parse(html):
    soup = BeautifulSoup(html, "html.parser")
    for row in soup.select("table tbody tr"):
        cells = row.find_all("td")
        route = row.find("a", href=re.compile(r"^/electricity/electricity/view\?id="))
        if route is None or len(cells) != 15:
            continue
        x = [c.get_text(" ", strip=True) for c in cells]
        match = re.fullmatch(r"(\d+)_(\d+)", x[2])
        if match is None:
            raise ValueError(f"unrecognized bulletin version {x[2]}")
        published = pd.to_datetime(x[9], utc=True)
        german = x[13] in DE_ZONES or DE_OPERATORS.get(x[13]) == x[3]
        yield {
            "document_id": "webware-power-" + match[1],
            "revision_id": int(match[2]),
            "source_publication_time_utc": published,
            "available_at_utc": published,
            "source_url": urljoin(BASE, route["href"]),
            "title": f"{x[5]} — {x[14]} ({x[12]})",
            "text_or_excerpt": "",
            "source": "Webware REMIT IIP",
            "region": "DE-LU" if german else x[13],
            "zone": x[13],
            "market_component": "electricity",
            "category": x[5],
            "affected_technology": x[12],
            "operator": x[3],
            "facility": x[14],
            "status": x[4],
            "planned": x[8],
            "event_start": pd.to_datetime(x[6], utc=True, errors="coerce"),
            "event_end": pd.to_datetime(x[7], utc=True, errors="coerce"),
            "installed_mw": pd.to_numeric(x[11], errors="coerce") if x[10] == "MW" else None,
            "unavailable_mw": None,
            "license_constraints": "Public bulletin metadata and source link only",
            "provenance": "Provider UTC publication column for this version; public IIP origin",
        }


def smard_items(raw, feed_date):
    for item in ET.fromstring(raw).findall("./channel/item"):
        url = urljoin(SMARD, item.findtext("link", ""))
        match = re.search(r"(?:/|-)(\d{6})(?:/|$)", url)
        if match is None:
            continue
        title = item.findtext("title", "")
        stamp = pd.to_datetime(item.findtext("pubDate"), utc=True)
        text = title.casefold()
        if re.search(r"tsos|dsos|measures|redispatch|netz", text):
            category = "grid"
        elif re.search(r"generation|feed-in|wholesale|forecast|großhandel", text):
            category = "market"
        else:
            category = "other"
        yield {
            "document_id": "smard-" + match[1],
            "revision_id": 1,
            "source_publication_time_utc": stamp,
            "available_at_utc": stamp,
            "source_url": url,
            "title": title,
            "text_or_excerpt": "",
            "source": "Bundesnetzagentur SMARD RSS",
            "region": "DE-LU",
            "zone": "Germany",
            "market_component": "electricity",
            "category": category,
            "affected_technology": "",
            "operator": "",
            "facility": "",
            "status": "published",
            "planned": "",
            "event_start": pd.NaT,
            "event_end": pd.NaT,
            "installed_mw": None,
            "unavailable_mw": None,
            "license_constraints": "RSS headline and public source link",
            "provenance": "Official RSS item pubDate for headline metadata; no revision history",
            "acquired_at_utc": feed_date,
        }


def enrich_notice(row, raw):
    detail = {}
    soup = BeautifulSoup(raw, "html.parser")
    for tr in soup.select("table tr"):
        cells = tr.find_all(["th", "td"], recursive=False)
        if len(cells) == 2:
            label, value = (c.get_text(" ", strip=True) for c in cells)
            detail[label] = value
    expected = row.source_publication_time_utc
    published = pd.to_datetime(detail.get("Publication date/time (UTC)"), utc=True)
    if expected != published:
        raise ValueError(f"inconsistent detail publication timestamp for {row.document_id}")
    payload = detail.get("Capacity Intervals", "")
    values = re.findall(r"unavail:\s*([\d.]+)", payload)
    capacity = (
        float(values[0]) if detail.get("Unit of Measurement") == "MW" and len(values) == 1 else None
    )
    status = row.status
    if status.casefold() == "inactive":
        # The board mutates lifecycle status, including from active to inactive at event end.
        status = "published"
    return {
        "unavailable_mw": capacity,
        "status": status,
        "snapshot_status": row.status,
        "detail_sha256": hashlib.sha256(raw).hexdigest(),
        "provenance": "Provider UTC bulletin and matching version detail",
    }


def collect():
    folder = ROOT / "document-receipts"
    folder.mkdir(parents=True, exist_ok=True)
    records, receipts = [], []
    with httpx.Client(timeout=25, follow_redirects=True) as client:
        for page in range(1, 51):
            cache = folder / f"power-{page:02}.html"
            if not cache.exists():
                response = client.get(BOARD, params={"page": page})
                response.raise_for_status()
                cache.write_bytes(response.content)
            raw = cache.read_bytes()
            rows = list(parse(raw))
            receipts.append(
                {
                    "page": page,
                    "url": f"{BOARD}?page={page}",
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "rows": len(rows),
                }
            )
            if not rows or rows[0]["source_url"] in {r["source_url"] for r in records}:
                break
            records.extend(rows)
            print(f"Bulletin page {page}: {len(rows)} public records", flush=True)
            if len(rows) < 20:
                break
    data = pd.DataFrame(records).drop_duplicates(["document_id", "revision_id"])
    data["acquired_at_utc"] = pd.Timestamp.now(tz="UTC")
    data.to_parquet(ROOT / "document-public-metadata.parquet", index=False)
    admitted = data[
        data.region.eq("DE-LU")
        & data.source_publication_time_utc.between(
            pd.Timestamp("2023-01-01", tz="UTC"),
            pd.Timestamp("2027-01-01", tz="UTC"),
            inclusive="left",
        )
    ].copy()
    with httpx.Client(timeout=25, follow_redirects=True) as client:
        enriched = []
        for row in admitted.itertuples(index=False):
            cache = folder / f"{row.document_id}-{row.revision_id}.html"
            if not cache.exists():
                response = client.get(row.source_url)
                response.raise_for_status()
                cache.write_bytes(response.content)
            raw = cache.read_bytes()
            fields = enrich_notice(row, raw)
            enriched.append({**row._asdict(), **fields})
            receipts.append(
                {
                    "page": cache.stem,
                    "url": row.source_url,
                    "sha256": fields["detail_sha256"],
                    "rows": 1,
                }
            )
        if enriched:
            admitted = pd.DataFrame(enriched)
        rss_rows = []
        for language in ("de", "en"):
            url = f"{SMARD}/service/rss/{language}/feed.rss"
            cache = folder / f"smard-{language}.rss"
            if not cache.exists():
                response = client.get(url)
                response.raise_for_status()
                cache.write_bytes(response.content)
            raw = cache.read_bytes()
            fetched = pd.Timestamp(cache.stat().st_mtime, unit="s", tz="UTC")
            items = list(smard_items(raw, fetched))
            receipts.append(
                {
                    "page": f"smard-{language}",
                    "url": url,
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "rows": len(items),
                }
            )
            rss_rows.extend(items)
    rss = pd.DataFrame(rss_rows).drop_duplicates(["document_id", "revision_id"])
    rss.to_parquet(ROOT / "document-smard-metadata.parquet", index=False)
    rss_admitted = rss[
        rss.source_publication_time_utc.between(
            pd.Timestamp("2023-01-01", tz="UTC"),
            pd.Timestamp("2027-01-01", tz="UTC"),
            inclusive="left",
        )
    ]
    combined = pd.concat([admitted, rss_admitted], ignore_index=True)
    for field in ("event_start", "event_end"):
        combined[field] = pd.to_datetime(combined[field], utc=True)
    combined.to_parquet(ROOT / "documents.parquet", index=False)
    pd.DataFrame(receipts).to_csv(ROOT / "document-receipts.csv", index=False)
    print(
        f"{len(data)} public revisions, {len(admitted)} German historical REMIT versions, "
        f"{len(rss_admitted)} historical SMARD headlines",
        flush=True,
    )


if __name__ == "__main__":
    collect()
