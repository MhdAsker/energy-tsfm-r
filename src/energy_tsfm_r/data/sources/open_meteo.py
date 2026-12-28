"""Archived model-run weather acquisition using explicit initialization times."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import httpx

from energy_tsfm_r.data.sources.common import store_payload

API = "https://single-runs-api.open-meteo.com/v1/forecast"
LOCATIONS = ((53.9, 9.5), (51.2, 11.3), (48.9, 11.6), (54.7, 6.8))
VARIABLES = "wind_speed_100m,wind_direction_100m,temperature_2m,shortwave_radiation,cloud_cover"


def download_ifs_run(initialization: datetime, output: Path) -> dict[str, object]:
    latitude, longitude = zip(*LOCATIONS, strict=True)
    query = {
        "latitude": ",".join(map(str, latitude)),
        "longitude": ",".join(map(str, longitude)),
        "models": "ecmwf_ifs",
        "timezone": "GMT",
        "wind_speed_unit": "ms",
        "forecast_days": 5,
        "hourly": VARIABLES,
        "run": initialization.strftime("%Y-%m-%dT%H:%M"),
    }
    response = httpx.get(API, params=query, timeout=90)
    response.raise_for_status()
    response.json()  # fail closed on invalid responses
    return store_payload(
        response.content,
        output,
        source="open_meteo_ifs_run",
        suffix="json",
        source_url=API,
        query=query,
        license_constraints="Open-Meteo attribution and API plan terms",
    )
