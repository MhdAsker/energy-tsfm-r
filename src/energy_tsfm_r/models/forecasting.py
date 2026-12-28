"""Batch contract for timestamped quarter-hour point and quantile forecasts."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ForecastRequest:
    origins: pd.DataFrame
    history: np.ndarray
    past: dict[str, np.ndarray]
    future: dict[str, np.ndarray]
    features: pd.DataFrame
    quantiles: tuple[float, ...]
    configuration: str
    provenance: str
    formulation: str


@dataclass(frozen=True)
class Forecast:
    point: np.ndarray
    quantiles: np.ndarray | None = None


class Forecaster(Protocol):
    def predict(self, request: ForecastRequest) -> Forecast: ...
