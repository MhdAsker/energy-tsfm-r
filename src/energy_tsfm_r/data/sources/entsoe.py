"""Minimal ENTSO-E client that keeps exact XML responses and never logs tokens."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import httpx

from energy_tsfm_r.data.sources.common import store_payload

API = "https://web-api.tp.entsoe.eu/api"


def token_from_environment() -> str:
    token = os.environ.get("ENTSOE_API_TOKEN") or os.environ.get("ENTSOE_API_KEY")
    if not token:
        raise RuntimeError("ENTSOE_API_TOKEN is not set")
    return token


def download_xml(query: dict[str, Any], output: Path, *, source: str) -> dict[str, object]:
    params = {**query, "securityToken": token_from_environment()}
    response = httpx.get(API, params=params, timeout=90)
    response.raise_for_status()
    if "xml" not in response.headers.get("content-type", "").lower():
        raise RuntimeError("ENTSO-E returned a non-XML payload")
    # Store a redacted query; credentials never enter receipts, paths, or logs.
    return store_payload(
        response.content,
        output,
        source=source,
        suffix="xml",
        source_url=API,
        query=query,
        license_constraints="ENTSO-E Transparency Platform terms apply",
    )
