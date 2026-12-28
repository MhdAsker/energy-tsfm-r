"""Immutable raw-data cache with checksummed provenance receipts."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def store_payload(
    payload: bytes,
    root: Path,
    *,
    source: str,
    suffix: str,
    source_url: str,
    query: dict[str, Any],
    license_constraints: str,
) -> dict[str, Any]:
    digest = hashlib.sha256(payload).hexdigest()
    folder = root / source
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{digest}.{suffix.lstrip('.')}"
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() != digest:
        raise RuntimeError(f"checksum collision at {target}")
    if not target.exists():
        target.write_bytes(payload)
    receipt = {
        "source": source,
        "source_url": source_url,
        "query": query,
        "retrieved_at_utc": datetime.now(UTC).isoformat(),
        "sha256": digest,
        "bytes": len(payload),
        "local_path": str(target.relative_to(root)),
        "license_constraints": license_constraints,
    }
    receipt_path = folder / f"{digest}.metadata.json"
    if not receipt_path.exists():
        receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt
