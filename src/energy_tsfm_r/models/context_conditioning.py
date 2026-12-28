"""Issue-visible evidence contract for a future, independently evaluated branch."""

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

EvidenceKind = Literal[
    "weather_narrative",
    "forecast_revision",
    "structured_event",
    "market_notice",
    "historical_analogue",
]


@dataclass(frozen=True)
class ContextEvidence:
    kind: EvidenceKind
    source_id: str
    revision: int
    published_at: datetime
    available_at: datetime
    source_reference: str
    text: str

    def __post_init__(self):
        if self.published_at.utcoffset() is None or self.available_at.utcoffset() is None:
            raise ValueError("evidence timestamps must be timezone aware")
        if self.available_at < self.published_at or not self.source_id or not self.source_reference:
            raise ValueError("evidence requires traceable publication and availability")


def issue_context(issue: datetime, entries: list[ContextEvidence]) -> tuple[ContextEvidence, ...]:
    """Expose the latest verified revision visible at the forecast issue."""
    if issue.utcoffset() is None:
        raise ValueError("forecast issue must be timezone aware")
    result = {}
    for entry in sorted(entries, key=lambda x: (x.published_at, x.revision, x.available_at)):
        if entry.available_at <= issue:
            result[entry.kind, entry.source_id] = entry
    return tuple(result.values())
