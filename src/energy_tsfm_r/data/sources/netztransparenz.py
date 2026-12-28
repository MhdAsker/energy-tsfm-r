"""Public Netztransparenz ID-AEP export client.

The provider's public CSV contains latest values, not an original revision history. The
parser therefore applies a conservative start-of-Berlin-D+2 availability clock.
"""

from __future__ import annotations

import base64
import json
import re
from datetime import date
from io import BytesIO
from pathlib import Path

import httpx
import pandas as pd

from energy_tsfm_r.data.sources.common import store_payload

BASE = "https://www.netztransparenz.de"
PAGE = BASE + "/Regelenergie/Ausgleichsenergiepreis/Index-Ausgleichsenergiepreis"


def conservative_availability(delivery_start: pd.Series) -> pd.Series:
    local_day = delivery_start.dt.tz_convert("Europe/Berlin").dt.tz_localize(None).dt.normalize()
    return (local_day + pd.Timedelta(days=2)).dt.tz_localize("Europe/Berlin").dt.tz_convert("UTC")


def parse_idaep(payload: bytes) -> pd.DataFrame:
    raw = pd.read_csv(
        BytesIO(payload), sep=";", encoding="utf-8-sig", dtype=str, keep_default_na=False
    )
    if len(raw.columns) != 6 or "ID AEP" not in raw.columns[-1].strip():
        raise ValueError("unexpected ID-AEP CSV schema")
    day, begin, tz_from, finish, tz_to, value = (raw.iloc[:, i].str.strip() for i in range(6))
    if not tz_from.eq("UTC").all() or not tz_to.eq("UTC").all():
        raise ValueError("ID-AEP acquisition must request UTC")
    start = pd.to_datetime(day + " " + begin, format="%d.%m.%Y %H:%M", utc=True)
    end = start + pd.Timedelta("15min")
    if start.duplicated().any() or not finish.eq(end.dt.strftime("%H:%M")).all():
        raise ValueError("duplicate or misaligned ID-AEP products")
    prices = pd.to_numeric(value.replace({"": None, "-": None, "–": None}).str.replace(",", "."))
    return pd.DataFrame(
        {
            "delivery_start_utc": start,
            "delivery_end_utc": end,
            "idaep_eur_mwh": prices,
            "available_at_utc": conservative_availability(start),
            "source": "Netztransparenz ID-AEP UTC CSV",
            "availability_confidence": "conservatively_reconstructed",
            "is_forecast": False,
            "is_realized": True,
        }
    )


def download_idaep(start: date, end: date, output: Path) -> dict[str, object]:
    if start >= end:
        raise ValueError("start must precede end")
    with httpx.Client(timeout=60, follow_redirects=False) as client:
        page = client.get(PAGE)
        page.raise_for_status()
        match = re.search(r"const downloadHandlerConfig = (\{[^\n]+?\});", page.text)
        if not match:
            raise RuntimeError("provider CSV configuration was not found")
        config = json.loads(match.group(1))
        settings = config["Settings"]
        route = config["CsvDownloadApiRoute"]
        fields = {"LocalFrom": str(start), "LocalTo": str(end), "ResultTimeZone": "utc"}
        request = json.dumps({**fields, "Settings": settings}, ensure_ascii=False).encode()
        response = client.get(
            BASE + route, params={"request": base64.b64encode(request).decode("ascii")}
        )
        response.raise_for_status()
    parse_idaep(response.content)
    return store_payload(
        response.content,
        output,
        source="netztransparenz_idaep",
        suffix="csv",
        source_url=BASE + route,
        query=fields,
        license_constraints="Public download; redistribution permission not established",
    )
