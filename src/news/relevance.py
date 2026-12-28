"""Filter minute-to-hour relevance separately from background publications."""

import pandas as pd

from news.document_store import as_of, read_clock


def operational_documents(documents, issue, delivery, mode="historical"):
    delivery = read_clock(delivery)
    results = []
    for row in as_of(documents, issue, mode):
        if row.region != "DE-LU" or row.event_effective is None or row.event_end is None:
            continue
        if not (read_clock(row.event_effective) <= delivery < read_clock(row.event_end)):
            continue
        if row.source == "webware" and "unavailability" in row.category.casefold():
            results.append((1.0, row))
        elif row.source == "dwd_cap" and row.category in {"WIND", "THUNDERSTORM", "HEAT", "FROST"}:
            results.append((0.7, row))
    return sorted(results, key=lambda item: (-item[0], item[1].source, item[1].document_id))


def contextual_documents(documents, issue, days=14):
    t = read_clock(issue)
    return [
        row
        for row in as_of(documents, t)
        if row.region == "DE-LU" and read_clock(row.published) >= t - pd.Timedelta(days=days)
    ]
