"""Continuous, interpretable regime descriptors fitted on training data only."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class RegimeTransformer:
    fit_end_utc: pd.Timestamp | None = None
    medians: dict[str, float] = field(default_factory=dict)
    scales: dict[str, float] = field(default_factory=dict)

    FEATURES = (
        "wind_share",
        "solar_share",
        "residual_load_ratio",
        "renewable_ramp",
        "capacity_margin",
        "spread_volatility",
        "day_ahead_price_level",
    )

    def fit(self, frame: pd.DataFrame, *, training_end_utc: pd.Timestamp) -> RegimeTransformer:
        end = pd.Timestamp(training_end_utc)
        if end.tzinfo is None:
            raise ValueError("training_end_utc must be timezone aware")
        issue = pd.to_datetime(frame["forecast_issue_time_utc"], utc=True)
        train = frame.loc[issue < end]
        if train.empty:
            raise ValueError("no training rows before training_end_utc")
        missing = set(self.FEATURES) - set(train)
        if missing:
            raise ValueError(f"missing regime inputs: {sorted(missing)}")
        for name in self.FEATURES:
            values = pd.to_numeric(train[name], errors="coerce")
            median = float(values.median())
            q25, q75 = values.quantile([0.25, 0.75])
            scale = float(q75 - q25)
            self.medians[name] = median
            self.scales[name] = scale if np.isfinite(scale) and scale > 0 else 1.0
        self.fit_end_utc = end
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        if self.fit_end_utc is None:
            raise RuntimeError("RegimeTransformer must be fitted first")
        z = {
            name: (pd.to_numeric(frame[name], errors="coerce") - self.medians[name])
            / self.scales[name]
            for name in self.FEATURES
        }

        def sigmoid(value: pd.Series) -> pd.Series:
            return 1.0 / (1.0 + np.exp(-value.clip(-30, 30)))

        return pd.DataFrame(
            {
                "wind_surplus_score": sigmoid(z["wind_share"]),
                "solar_surplus_score": sigmoid(z["solar_share"]),
                "high_residual_load_score": sigmoid(z["residual_load_ratio"]),
                "supply_scarcity_score": sigmoid(-z["capacity_margin"]),
                "high_volatility_score": sigmoid(z["spread_volatility"]),
                "negative_price_risk_score": sigmoid(
                    z["wind_share"] + z["solar_share"] - z["day_ahead_price_level"]
                ),
                "renewable_ramp_score": sigmoid(z["renewable_ramp"].abs()),
            },
            index=frame.index,
        )
