"""Extract factual event fields without interpreting article instructions."""

import io
import xml.etree.ElementTree as ET
import zipfile

from news.document_store import Document, read_clock

CAP = "{urn:oasis:names:tc:emergency:cap:1.2}"


def optional_clock(value):
    if value is None or value == "" or str(value) == "NaT":
        return None
    return read_clock(value).isoformat()


def cap_alerts(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        for entry in archive.infolist():
            if not entry.filename.endswith(".xml") or entry.file_size > 2_000_000:
                continue
            alert = ET.fromstring(archive.read(entry))
            if (
                alert.findtext(CAP + "status") != "Actual"
                or alert.findtext(CAP + "scope") != "Public"
            ):
                continue
            yield alert


def warning_measurements(raw):
    """Keep publisher-specified wind and temperature parameters with original units."""
    for alert in cap_alerts(raw):
        identifier = alert.findtext(CAP + "identifier")
        for info in alert.findall(CAP + "info"):
            for parameter in info.findall(CAP + "parameter"):
                name = parameter.findtext(CAP + "valueName", "")
                value = parameter.findtext(CAP + "value", "")
                if value and any(
                    term in name.casefold() for term in ("wind", "gust", "temperature")
                ):
                    yield {
                        "document_id": identifier,
                        "language": info.findtext(CAP + "language", ""),
                        "parameter": name,
                        "publisher_value": value,
                    }


def dwd_cap(raw, url, stamp, receipt_hash):
    """Parse public CAP metadata from the versioned snapshot."""
    for alert in cap_alerts(raw):
        identifier = alert.findtext(CAP + "identifier")
        published = optional_clock(alert.findtext(CAP + "sent"))
        if not identifier or published is None:
            continue
        info = alert.find(CAP + "info")
        change = alert.findtext(CAP + "msgType", "Alert")
        refs = tuple(
            group.split(",")[1]
            for group in alert.findtext(CAP + "references", "").split()
            if group.count(",") >= 2
        )
        if info is None and change != "Cancel":
            continue
        event = "Cancellation" if info is None else info.findtext(CAP + "event", "Weather warning")
        fields = (
            {}
            if info is None
            else {
                code.findtext(CAP + "valueName", ""): code.findtext(CAP + "value", "")
                for code in info.findall(CAP + "eventCode")
            }
        )
        area = (
            ""
            if info is None
            else " | ".join(
                sorted({a.findtext(CAP + "areaDesc", "") for a in info.findall(CAP + "area")})
            )
        )

        def get(field, block=info):
            return None if block is None else block.findtext(CAP + field)

        yield Document(
            source="dwd_cap",
            document_id=identifier,
            canonical_url=get("web") or url,
            version=identifier,
            published=published,
            first_seen=stamp,
            retrieved=stamp,
            available=max(read_clock(stamp), read_clock(published)).isoformat(),
            title=get("headline") or event,
            region="DE-LU",
            category=fields.get("GROUP", event),
            license_status="DWD open data; metadata with DWD attribution; geometry excluded",
            reliability="official weather warning",
            mode="prospective",
            modified=published if change in {"Update", "Cancel"} else None,
            event_effective=optional_clock(get("onset") or get("effective")),
            event_end=optional_clock(get("expires")),
            severity=get("severity") or "",
            zone=area,
            status=change,
            references=refs,
            receipt_sha256=receipt_hash,
        )


def cluster_key(row):
    """Group version chains and plausibly duplicate source event summaries."""
    if row.source == "dwd_cap":
        key = row.references[0] if row.references else row.document_id
        return ("warning", key)
    if row.asset and row.event_effective:
        asset = "".join(c for c in row.asset.casefold() if c.isalnum())
        return (row.region, row.category.casefold(), asset, row.event_effective)
    return ("editorial", row.canonical_url)
