"""Source adapters with actual receipts, bounded retries and conservative clocks."""

import base64
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from datetime import UTC, datetime, time, timedelta
from pathlib import Path
from time import perf_counter, sleep
from urllib.parse import urlparse

import httpx
import pandas as pd

from energy_tsfm_r.data.sources.entsoe import API as ENTSOE
from energy_tsfm_r.data.sources.entsoe import token_from_environment
from energy_tsfm_r.data.sources.netztransparenz import BASE, PAGE, parse_idaep
from energy_tsfm_r.data.sources.open_meteo import API as IFS
from energy_tsfm_r.data.sources.open_meteo import LOCATIONS, VARIABLES
from energy_tsfm_r.prospective.ledger import (
    BERLIN,
    HOUR,
    QUARTER,
    Fact,
    fingerprint,
    iso,
    now,
    release_clock,
    utc,
)
from news.event_extraction import cluster_key, dwd_cap

SITES = ("north_onshore", "east_onshore", "south", "north_sea")
FIELDS = dict(zip(VARIABLES.split(","), ("m/s", "deg", "degC", "W/m²", "%"), strict=True))
DE_LU = "10Y1001A1001A82H"
SMARD = "https://www.smard.de"
DWD = (
    "https://opendata.dwd.de/weather/alerts/cap/COMMUNEUNION_EVENT_STAT/"
    "Z_CAP_C_EDZW_LATEST_PVW_STATUS_PREMIUMEVENT_COMMUNEUNION_DE.zip"
)
WEBWARE = "https://platform.inside-information.de/de/site/index"
APPROVED_NOTICE_HOSTS = (
    "entsoe.eu",
    "smard.de",
    "dwd.de",
    "50hertz.com",
    "amprion.net",
    "tennet.eu",
    "transnetbw.de",
    "inside-information.de",
    "balticcable.com",
    "edf.fr",
    "qatarenergy.qa",
    "gie.eu",
    "eex.com",
    "bundesnetzagentur.de",
    "europa.eu",
)
OPERATIONAL = (
    "plant_availability",
    "nuclear_constraint",
    "interconnector_constraint",
    "gas_lng_supply",
    "industrial_demand",
    "regulatory_event",
    "renewable_event",
)


def observation(source, key, variable, role, region, start, stop, stamp, url, receipt, **details):
    watermark = max(
        [utc(stamp)] + [utc(details[k]) for k in ("published", "initialized") if details.get(k)]
    )
    available = details.pop("available", watermark)
    return Fact(
        source,
        key,
        variable,
        role,
        region,
        iso(start),
        iso(stop),
        iso(stamp),
        iso(available),
        url,
        receipt,
        **details,
    )


def parse_smard(raw, stamp, url, digest):
    data = json.loads(raw)
    seen = set()
    for epoch, value in data["series"]:
        valid = datetime.fromtimestamp(epoch / 1000, UTC)
        if valid.second or valid.microsecond or valid.minute % 15 or valid in seen:
            raise ValueError("Invalid SMARD quarter-hour series")
        seen.add(valid)
        if value is not None:
            yield observation(
                "smard_auction",
                iso(valid),
                "auction",
                "auction",
                "DE-LU",
                valid,
                valid + QUARTER,
                stamp,
                url,
                digest,
                value=float(value),
                unit="EUR/MWh",
            )


def xml_name(element):
    return element.tag.rsplit("}", 1)[-1]


def xml_child(element, key):
    return next((child for child in element if xml_name(child) == key), None)


def xml_value(element, key):
    child = xml_child(element, key)
    return child.text if child is not None else None


def parse_entsoe(raw, stamp, url, digest, source):
    root = ET.fromstring(raw)
    if xml_name(root) == "Acknowledgement_MarketDocument":
        raise ValueError("ENTSO-E acknowledgement without validated time series")
    published = xml_value(root, "createdDateTime")
    if published is not None and utc(published) > stamp + timedelta(minutes=5):
        raise ValueError("Provider publication clock exceeds the receipt")
    is_auction = source == "entsoe_auction"
    values = {}
    for series in (node for node in root if xml_name(node) == "TimeSeries"):
        if is_auction:
            if (
                xml_value(series, "classificationSequence_AttributeInstanceComponent.position")
                not in (None, "1")
                or xml_value(series, "currency_Unit.name") != "EUR"
                or xml_value(series, "price_Measure_Unit.name") != "MWH"
            ):
                continue
            variable, unit = "auction", "EUR/MWh"
        elif source == "entsoe_load" and xml_value(series, "quantity_Measure_Unit.name") == "MAW":
            variable, unit = "load_forecast", "MW"
        elif source == "entsoe_renewables":
            kind = xml_child(series, "MktPSRType")
            fuel = None if kind is None else xml_value(kind, "psrType")
            variable = {
                "B16": "solar_forecast",
                "B18": "offshore_wind_forecast",
                "B19": "onshore_wind_forecast",
            }.get(fuel)
            unit = "MW"
            if not variable or xml_value(series, "quantity_Measure_Unit.name") != "MAW":
                continue
        else:
            continue
        for period in (p for p in series if xml_name(p) == "Period"):
            span = xml_child(period, "timeInterval")
            resolution = xml_value(period, "resolution")
            if span is None or resolution not in ("PT15M", "PT30M", "PT60M"):
                continue
            if is_auction and resolution != "PT15M":
                continue
            start, end = (utc(xml_value(span, k)) for k in ("start", "end"))
            step = timedelta(minutes=int(resolution[2:-1]))
            positions = {}
            for point in (p for p in period if xml_name(p) == "Point"):
                offset = int(xml_value(point, "position"))
                value = float(xml_value(point, "price.amount" if is_auction else "quantity"))
                if offset < 1 or start + (offset - 1) * step >= end or offset in positions:
                    raise ValueError("Malformed ENTSO-E point positions")
                positions[offset] = value
            current = None
            for offset in range(1, int((end - start) / step) + 1):
                if offset in positions or xml_value(series, "curveType") != "A03":
                    current = positions.get(offset)
                if current is None:
                    continue
                valid = start + (offset - 1) * step
                key = variable, valid, valid + step, unit
                if key in values and values[key] != current:
                    raise ValueError("Competing ENTSO-E series on the same variable and window")
                values[key] = current
    for (variable, start, stop, unit), value in values.items():
        yield observation(
            source,
            f"{variable}:{iso(start)}",
            variable,
            "auction" if is_auction else "forecast",
            "DE-LU",
            start,
            stop,
            stamp,
            url,
            digest,
            value=value,
            unit=unit,
            published=published if not is_auction else None,
            uncertainty="publisher forecast" if not is_auction else "unspecified",
        )


def parse_ifs(raw, stamp, url, digest, initialization, dissemination):
    series = json.loads(raw)
    if not isinstance(series, list) or len(series) != len(SITES):
        raise ValueError("IFS receipt must provide all four registered sites")
    for site, response in zip(SITES, series, strict=True):
        hourly = response["hourly"]
        units = response["hourly_units"]
        for name, unit in FIELDS.items():
            if units[name] not in {unit, unit.replace("deg", "°"), unit.replace("degC", "°C")}:
                raise ValueError("IFS variable units changed")
            for t, value in zip(hourly["time"], hourly[name], strict=True):
                if value is None:
                    continue
                valid = datetime.fromisoformat(t).replace(tzinfo=UTC)
                yield observation(
                    "ifs",
                    f"{site}:{name}:{iso(initialization)}:{iso(valid)}",
                    name,
                    "forecast",
                    site,
                    valid,
                    valid + HOUR,
                    stamp,
                    url,
                    digest,
                    value=float(value),
                    unit=unit,
                    initialized=iso(initialization),
                    available=max(stamp, initialization + dissemination),
                    uncertainty="deterministic IFS run",
                )


def parse_label(raw, stamp, url, digest):
    frame = parse_idaep(raw).dropna(subset=["idaep_eur_mwh"])
    for row in frame.itertuples(index=False):
        release = release_clock(row.delivery_start_utc)
        if release > stamp or (stamp.year < 2027 and row.delivery_start_utc.year >= 2027):
            continue
        yield observation(
            "idaep",
            iso(row.delivery_start_utc),
            "idaep",
            "observation",
            "DE-LU",
            row.delivery_start_utc,
            row.delivery_end_utc,
            stamp,
            url,
            digest,
            value=float(row.idaep_eur_mwh),
            unit="EUR/MWh",
            available=max(release, stamp),
            uncertainty="publisher latest CSV, conservative Berlin D+2",
        )


def parse_news(raw, stamp, url, digest, source, adapters):
    if source == "dwd_cap":
        for doc in dwd_cap(raw, url, iso(stamp), digest):
            start = doc.event_effective or doc.published
            expiry = doc.event_end or iso(utc(start) + HOUR)
            if utc(start) >= utc(expiry):
                continue
            yield observation(
                source,
                doc.document_id,
                "weather_warning",
                "announcement",
                doc.zone or "Germany",
                start,
                expiry,
                stamp,
                doc.canonical_url,
                digest,
                published=doc.published,
                detail=doc.category,
                uncertainty=doc.severity or "official warning",
                event=canonical_event(doc),
                supersedes=doc.references,
                status="withdrawn" if doc.status == "Cancel" else "captured",
            )
        return
    # Headlines and bulletin indexes are discovery-only. A vetted structured notice
    # enters the separately configured provider inbox after source-specific adjudication.
    docs = adapters[source](raw, pd.Timestamp(stamp))
    for document in docs:
        published = document.get("source_publication_time_utc")
        if pd.isna(published):
            published = None
        key = document.get("document_id") or document.get("source_url")
        if not key:
            continue
        begin, end = document.get("event_start"), document.get("event_end")
        kind = str(document.get("category", "")).casefold()
        published_status = str(document.get("status", "")).casefold()
        if (
            source == "webware"
            and document.get("region") == "DE-LU"
            and published
            and "unavailability" in kind
            and pd.notna(begin)
            and pd.notna(end)
            and utc(begin) < utc(end)
        ):
            variable = (
                "interconnector_constraint"
                if ("transmission" in kind or "interconnect" in kind)
                else "plant_availability"
            )
            yield observation(
                source,
                str(key),
                variable,
                "announcement",
                "DE-LU",
                begin,
                end,
                stamp,
                document["source_url"],
                digest,
                published=published,
                detail=document["title"],
                status="withdrawn"
                if published_status in {"dismissed", "cancelled", "withdrawn"}
                else "captured",
                event=f"webware:{key}",
                uncertainty="official operator notice",
            )
            continue
        yield observation(
            source,
            str(key),
            "source_notice",
            "announcement",
            "DE-LU",
            stamp - HOUR,
            stamp + timedelta(days=14),
            stamp,
            document.get("source_url") or url,
            digest,
            published=published,
            detail=str(document.get("title", "")),
            status="metadata_only",
        )


def canonical_event(document):
    return "|".join(str(part) for part in cluster_key(document))


def parse_inbox(raw, stamp, url, digest):
    for row in json.loads(raw):
        address = urlparse(row["url"])
        if not any(
            address.hostname == host or (address.hostname or "").endswith("." + host)
            for host in APPROVED_NOTICE_HOSTS
        ):
            raise ValueError("Notice source is outside the authorized provider register")
        if row["variable"] not in OPERATIONAL or not row["event"] or not row["published"]:
            raise ValueError("Notice requires a qualified category, stable event and publication")
        if utc(row["published"]) > stamp or row["region"] not in ("DE-LU", "Europe"):
            raise ValueError("Notice lacks a verified pre-acquisition or relevant regional scope")
        yield observation(
            "operator_inbox",
            row["id"],
            row["variable"],
            "announcement",
            row["region"],
            row["start"],
            row["end"],
            stamp,
            row["url"],
            digest,
            published=row["published"],
            value=float(row["value"]) if row.get("value") is not None else None,
            unit=row.get("unit", ""),
            event=row["event"],
            detail=row["fact"],
            uncertainty=row.get("uncertainty", "operator declaration"),
            status="withdrawn" if row.get("withdrawn") else "captured",
            supersedes=tuple(row.get("supersedes", ())),
        )


def smard_url(day):
    monday = day - timedelta(days=day.weekday())
    ms = int(datetime.combine(monday, time(), BERLIN).timestamp() * 1000)
    return f"{SMARD}/app/chart_data/4169/DE-LU/4169_DE-LU_quarterhour_{ms}.json"


class Collectors:
    def __init__(self, evidence, labels, config, root, news_adapters):
        self.evidence, self.labels, self.cfg, self.root = evidence, labels, config, Path(root)
        self.news_adapters = news_adapters
        self.client = httpx.Client(timeout=18, follow_redirects=True)

    def capture(self, source, url, load, parser, *, target=None):
        target = target or self.evidence
        started = perf_counter()
        for attempt in range(self.cfg["attempts"]):
            raw = None
            try:
                raw, endpoint = load()
                stamp = now()
                facts = list(parser(raw, stamp, endpoint, fingerprint(raw)))
                target.record(
                    source,
                    stamp,
                    endpoint,
                    "ok" if facts else "empty",
                    perf_counter() - started,
                    raw,
                    facts,
                )
                return {
                    "source": source,
                    "records": len(facts),
                    "status": "ok" if facts else "empty",
                }
            except (
                httpx.HTTPError,
                ET.ParseError,
                ValueError,
                KeyError,
                TypeError,
                zipfile.BadZipFile,
                OSError,
                RuntimeError,
            ) as error:
                status = (
                    f"http_{error.response.status_code}"
                    if isinstance(error, httpx.HTTPStatusError)
                    else type(error).__name__
                )
                target.record(source, now(), url, status, perf_counter() - started, raw)
                if attempt + 1 == self.cfg["attempts"] or status in {
                    "http_401",
                    "http_403",
                    "http_404",
                    "ValueError",
                    "KeyError",
                    "TypeError",
                }:
                    return {"source": source, "status": status, "records": 0}
                sleep(self.cfg["backoff_seconds"][attempt])

    def get(self, url, params=None):
        response = self.client.get(url, params=params)
        response.raise_for_status()
        return response.content, url

    def smard(self, clock):
        day = clock.astimezone(BERLIN).date()
        urls = {smard_url(day + timedelta(days=offset)) for offset in (-14, -7, 0, 1)}
        return [
            self.capture("smard_auction", url, lambda u=url: self.get(u), parse_smard)
            for url in sorted(urls)
        ]

    def entsoe(self, clock, categories):
        sources = {
            "entsoe_auction": {
                "documentType": "A44",
                "contract_MarketAgreement.type": "A01",
                "in_Domain": DE_LU,
                "out_Domain": DE_LU,
            },
            "entsoe_load": {
                "documentType": "A65",
                "processType": "A01",
                "outBiddingZone_Domain": DE_LU,
            },
            "entsoe_renewables": {"documentType": "A69", "processType": "A01", "in_Domain": DE_LU},
        }
        try:
            token = token_from_environment()
        except RuntimeError:
            for name in categories:
                self.evidence.record(name, now(), ENTSOE, "credential_missing", 0)
            return [
                {"source": name, "status": "credential_missing", "records": 0}
                for name in categories
            ]
        start = clock.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=1)
        query = {
            "periodStart": start.strftime("%Y%m%d%H%M"),
            "periodEnd": (start + timedelta(days=3)).strftime("%Y%m%d%H%M"),
        }
        return [
            self.capture(
                name,
                ENTSOE,
                lambda name=name: self.get(
                    ENTSOE, {**sources[name], **query, "securityToken": token}
                ),
                lambda raw, stamp, url, digest, name=name: parse_entsoe(
                    raw, stamp, url, digest, name
                ),
            )
            for name in categories
        ]

    def weather(self, clock):
        base = clock.replace(hour=0, minute=0, second=0, microsecond=0)
        delay = timedelta(hours=self.cfg["weather_dissemination_hours"])
        loads = []
        for ago in (2, 1, 0):
            for hour in self.cfg["weather_initialization_hours"]:
                init = base - timedelta(days=ago) + timedelta(hours=hour)
                if init + delay > clock:
                    continue
                lat, lon = zip(*LOCATIONS, strict=True)
                p = {
                    "latitude": ",".join(map(str, lat)),
                    "longitude": ",".join(map(str, lon)),
                    "models": "ecmwf_ifs",
                    "timezone": "GMT",
                    "wind_speed_unit": "ms",
                    "forecast_days": 5,
                    "hourly": VARIABLES,
                    "run": init.strftime("%Y-%m-%dT%H:%M"),
                }
                loads.append(
                    self.capture(
                        "ifs",
                        IFS,
                        lambda p=p: self.get(IFS, p),
                        lambda raw, stamp, url, digest, init=init: parse_ifs(
                            raw, stamp, url, digest, init, delay
                        ),
                    )
                )
        return loads

    def idaep(self, clock, *, lookback=18, days_ago=0):
        day = clock.astimezone(BERLIN).date() - timedelta(days=days_ago)
        start, end = day - timedelta(days=lookback), day - timedelta(days=1)

        def load():
            page = self.client.get(PAGE)
            page.raise_for_status()
            match = re.search(r"const downloadHandlerConfig = (\{[^\n]+?\});", page.text)
            if not match:
                raise ValueError("Netztransparenz CSV configuration unavailable")
            config = json.loads(match.group(1))
            query = {
                "LocalFrom": str(start),
                "LocalTo": str(end),
                "ResultTimeZone": "utc",
                "Settings": config["Settings"],
            }
            return self.get(
                BASE + config["CsvDownloadApiRoute"],
                {"request": base64.b64encode(json.dumps(query).encode()).decode()},
            )

        return [self.capture("idaep", PAGE, load, parse_label, target=self.labels)]

    def news(self):
        polls = []
        for name, url in (
            ("dwd_cap", DWD),
            ("smard_rss", SMARD + "/service/rss/de/feed.rss"),
            ("webware", WEBWARE + "?page=1"),
            ("webware", WEBWARE + "?page=2"),
        ):
            polls.append(
                self.capture(
                    name,
                    url,
                    lambda url=url: self.get(url),
                    lambda raw, stamp, endpoint, digest, name=name: parse_news(
                        raw, stamp, endpoint, digest, name, self.news_adapters
                    ),
                )
            )
        for file in sorted((self.root / "operator-inbox").glob("*.json")):
            polls.append(
                self.capture(
                    "operator_inbox",
                    WEBWARE,
                    lambda file=file: (file.read_bytes(), WEBWARE),
                    parse_inbox,
                )
            )
        return polls

    def close(self):
        self.client.close()
