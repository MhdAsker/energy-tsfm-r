"""Causal weather vintages and deterministic evidence-to-briefing representations."""

import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import time, timedelta
from statistics import mean

import pandas as pd

from energy_tsfm_r.prospective.ledger import (
    BERLIN,
    HOUR,
    briefing_clock,
    fingerprint,
    iso,
    utc,
)
from energy_tsfm_r.prospective.sources import FIELDS, OPERATIONAL, SITES

LEVELS = ("wind_speed_100m", "temperature_2m", "shortwave_radiation", "cloud_cover")
CONDITIONAL = {
    "wind_speed_100m": (
        "Wind resource can affect renewable generation subject to plant availability."
    ),
    "shortwave_radiation": (
        "Irradiance can affect photovoltaic generation given installed capacity."
    ),
    "temperature_2m": "Temperature can affect heating or cooling demand depending on conditions.",
}


@dataclass(frozen=True)
class Brief:
    cutoff: str
    active: bool
    statements: dict
    records: list
    refs: list


def references(rows):
    # One timestamped receipt reference per source snapshot, with a fingerprint of selected facts.
    by_receipt = defaultdict(list)
    for ref, row in rows:
        by_receipt[row.source, row.receipt].append((ref, row.available))
    return [
        {
            "source": source,
            "receipt": receipt,
            "selection": fingerprint(sorted(ref for ref, _ in xs)),
            "available": max(available for _, available in xs),
            "facts": len(xs),
        }
        for (source, receipt), xs in sorted(by_receipt.items())
    ]


def group_weather(rows):
    grouped = defaultdict(dict)
    for ref, row in rows:
        if row.variable not in FIELDS or row.initialized is None:
            continue
        key = row.valid_from, row.region, row.variable
        grouped[key].setdefault(row.initialized, (ref, row))
    return {key: sorted(group.items(), reverse=True) for key, group in grouped.items()}


def at_hour(group, valid, *, previous=False):
    hour = iso(valid)
    rows = {}
    for site in SITES:
        for key in FIELDS:
            entries = group.get((hour, site, key), [])
            offset = int(previous)
            if len(entries) > offset:
                rows[site, key] = entries[offset][1]
    return rows


def row_mean(rows, key):
    values = [rows[site, key][1].value for site in SITES if (site, key) in rows]
    return mean(values) if len(values) == len(SITES) else None


def same_hour_revision(current, prior, key):
    pairs = [(current.get((site, key)), prior.get((site, key))) for site in SITES]
    if any(not a or not b for a, b in pairs):
        return []
    return [(a, b) for a, b in pairs if a[1].initialized > b[1].initialized]


def direction_delta(current, prior):
    return (current - prior + 180) % 360 - 180


def band_record(variable, points, hours, *, revision=False):
    first, last = hours[0], hours[-1] + HOUR
    values = [fact.value for _, fact in points]
    return {
        "variable": variable,
        "value": round(mean(values), 2),
        "unit": FIELDS[variable],
        "region": "four project sites, equal weights",
        "role": "forecast" if not revision else ("forecast_revision"),
        "effective_start": iso(first),
        "effective_end": iso(last),
        "effective_hours": [iso(hour) for hour in hours],
        "scope": f"{len(hours)} valid forecast hours, four project sites with equal weights",
        "uncertainty": "deterministic IFS; dispersion unavailable",
        "previous": None,
        "change": None,
        "initializations": sorted({row.initialized for _, row in points}),
        "publication": None,
        "acquired": max(row.acquired for _, row in points),
        "available": max(row.available for _, row in points),
        "source": "ifs",
        "fact_refs": [ref for ref, _ in points],
        "mechanism": CONDITIONAL.get(variable, ""),
    }


def weather_records(rows, day_start, day_end):
    index = group_weather(rows)
    clocks = pd.date_range(day_start, day_end, freq="h", inclusive="left")
    bands = defaultdict(list)
    for clock in clocks:
        bands[clock.tz_convert(BERLIN).hour // 6].append(clock.to_pydatetime())
    levels, changes, used = [], [], {}
    for hours in bands.values():
        snapshots = [
            (at_hour(index, clock), at_hour(index, clock, previous=True)) for clock in hours
        ]
        for variable in (*LEVELS, "wind_direction_100m"):
            current = [
                (ref, row)
                for new, _ in snapshots
                for (site, key), (ref, row) in new.items()
                if key == variable
            ]
            if variable in LEVELS and len(current) == len(SITES) * len(hours):
                levels.append(band_record(variable, current, hours))
                used.update(current)
            aligned = [
                (clock, pairs)
                for clock, (new, old) in zip(hours, snapshots, strict=True)
                if len(pairs := same_hour_revision(new, old, variable)) == len(SITES)
            ]
            if not aligned:
                continue
            pairs = [pair for _, batch in aligned for pair in batch]
            new, old = map(list, zip(*pairs, strict=True))
            supported = [clock for clock, _ in aligned]
            record = band_record(variable, new, supported, revision=True)
            record["prior_initializations"] = sorted({row.initialized for _, row in old})
            record["previous"] = round(mean(row.value for _, row in old), 2)
            record["change"] = round(
                mean(
                    direction_delta(a.value, b.value)
                    if variable == "wind_direction_100m"
                    else a.value - b.value
                    for (_, a), (_, b) in pairs
                ),
                2,
            )
            if variable == "wind_direction_100m":
                # Ordinary angular means have no stable circular interpretation.
                record["value"], record["previous"] = record["change"], None
                record["scope"] += ", mean shortest signed angular revision"
            record["fact_refs"].extend(ref for ref, _ in old)
            record["prior_available"] = max(row.available for _, row in old)
            record["scope"] += ", compared at the same sites and valid hours"
            changes.append(record)
            used.update(new + old)
    return levels, changes, list(used.items())


def direct_record(ref, row):
    return {
        "variable": row.variable,
        "value": row.value,
        "unit": row.unit,
        "region": row.region,
        "role": row.role,
        "effective_start": row.valid_from,
        "effective_end": row.valid_to,
        "scope": row.region,
        "uncertainty": row.uncertainty,
        "previous": row.previous,
        "change": None if row.previous is None else row.value - row.previous,
        "initializations": [row.initialized] if row.initialized else [],
        "publication": row.published,
        "acquired": row.acquired,
        "available": row.available,
        "source": row.source,
        "source_url": row.url,
        "fact_refs": [ref],
        "mechanism": row.mechanism,
        "event": row.event,
    }


def render(records, form):
    output = []
    for row in records:
        variable = row["variable"].replace("_", " ")
        value = row["value"]
        quantity = f"{value:g} {row['unit']}" if value is not None else "reported"
        interval = (
            f"; exact UTC window {row['effective_start'][:16]} to {row['effective_end'][:16]}"
        )
        extra = ""
        if row["previous"] is not None:
            extra = (
                f"; reference {row['previous']:g} (prior same-valid-hour run)"
                f"; reported difference {row['change']:+g} {row['unit']}"
            )
        role, scope = row["role"], row["scope"]
        if form == "compact":
            body = f"{variable}={quantity} [{role}; {scope}{extra}{interval}]"
        elif form == "paraphrase":
            body = f"For {scope}, {quantity} is listed for {variable} as {role}{extra}{interval}"
        else:
            body = f"The {role} records {variable} of {quantity} for {scope}{extra}{interval}"
        output.append(body + ".")
    return " ".join(output)


def operational(rows, delivery, cutoff):
    seen, selected = set(), []
    for ref, row in rows:
        if (
            row.variable not in OPERATIONAL
            or row.status != "captured"
            or not row.published
            or not row.event
            or not row.valid_from <= iso(delivery) < row.valid_to
            or row.available > iso(cutoff)
            or row.event in seen
        ):
            continue
        seen.add(row.event)
        selected.append((ref, row))
    return selected


def build(evidence, delivery, settings, *, cutoff_limit=None):
    cut = briefing_clock(delivery)
    if cutoff_limit is not None and cut > cutoff_limit:
        raise ValueError("Briefing starts after the schedule")
    local = delivery.astimezone(BERLIN).date()
    start = utc(pd.Timestamp.combine(local, time()).tz_localize(BERLIN).to_pydatetime())
    end = utc(
        pd.Timestamp.combine(local + timedelta(days=1), time()).tz_localize(BERLIN).to_pydatetime()
    )
    rows = evidence.visible(cut, start, end, latest=True)
    levels, changes, used = weather_records(rows, start, end)
    cap = settings["maximum_base_facts"]
    priority = ("wind_speed_100m", "shortwave_radiation")
    base = [row for row in levels if row["variable"] in priority]
    # Use one deterministic snapshot per non-weather variable only where it
    # covers the complete delivery day. Hourly power forecasts remain visible
    # as evidence and are not represented as an unsupported all-day number.
    for ref, row in rows:
        if (
            len(base) < cap
            and row.source.startswith("entsoe_")
            and row.variable.endswith("_forecast")
            and row.valid_from <= iso(start)
            and row.valid_to >= iso(end)
            and row.status in {"captured", "engineering"}
        ):
            base.append(direct_record(ref, row))
            used.append((ref, row))
    base = base[:cap]
    prose = render(base, "factual")
    compact = render(base, "compact")
    mechanisms = " ".join(dict.fromkeys(row["mechanism"] for row in base if row["mechanism"]))
    revisions = sorted(changes, key=lambda row: row["variable"] not in priority)
    scenarios = {
        "T0": "",
        "T1": compact,
        "T2": prose,
        "T3": " ".join(
            filter(
                None,
                (
                    prose,
                    render(revisions[: settings["maximum_revision_facts"]], "factual"),
                ),
            )
        ),
        "T4": prose
        + (
            " These are deterministic weather forecasts for four sites. Ensemble spread "
            "and future market effects are unavailable."
            if prose
            else ""
        ),
        "T5": " ".join(filter(None, (prose, mechanisms))),
        "T6": compact,
        "T7": "",
        "T8": "",
        "T1_paraphrase": render(base, "paraphrase"),
    }
    return Brief(iso(cut), bool(compact), scenarios, levels + changes, references(used))


def add_news(brief, notices, cap):
    relevant = [direct_record(ref, row) for ref, row in notices[:cap]]
    return " ".join(filter(None, (brief.statements["T1"], render(relevant, "compact"))))


def issue_weather(evidence, issue, delivery):
    start = delivery.replace(minute=0, second=0, microsecond=0) - HOUR
    end = delivery.replace(minute=0, second=0, microsecond=0) + timedelta(hours=5)
    rows = evidence.visible(issue, start, end, latest=True)
    weather = [(ref, row) for ref, row in rows if row.variable in FIELDS]
    index = group_weather(weather)
    hour = delivery.replace(minute=0, second=0, microsecond=0)
    current, old = at_hour(index, hour), at_hour(index, hour, previous=True)
    revisions = {}
    for key in FIELDS:
        pairs = same_hour_revision(current, old, key)
        if len(pairs) == len(SITES):
            revisions[key] = mean(
                direction_delta(a[1].value, b[1].value)
                if key == "wind_direction_100m"
                else a[1].value - b[1].value
                for a, b in pairs
            )
    return index, current, old, revisions, references(weather)


def analogue_text(quantiles):
    values = ", ".join(f"{float(value):.2f}" for value in quantiles)
    if not all(math.isfinite(float(value)) for value in quantiles):
        raise ValueError("Incomplete analogue quantiles")
    return (
        "Released historical spread scenarios in EUR/MWh. "
        f"Weighted 5%, 10%, 25%, 50%, 75%, 90%, 95% quantiles are {values}."
    )
