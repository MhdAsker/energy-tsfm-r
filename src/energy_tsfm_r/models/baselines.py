"""Causal persistence and fitted electricity-price benchmarks."""

from __future__ import annotations

import numpy as np

from energy_tsfm_r.models.forecasting import Forecast, ForecastRequest


def fourier_clock(time) -> np.ndarray:
    local = time.tz_convert("Europe/Berlin")
    day = (local.hour * 60 + local.minute).to_numpy() / 1440
    week = (local.dayofweek.to_numpy() + day) / 7
    year = (local.dayofyear.to_numpy() + day) / 365.25
    phase = np.column_stack(
        [day * k for k in range(1, 13)] + [week * k for k in range(1, 9)] + [year, 2 * year]
    ) * (2 * np.pi)
    return np.column_stack([np.ones(len(time)), np.sin(phase), np.cos(phase)])


class Baseline:
    def __init__(self, kind: str, parameter: float = 1.0, threads: int = 4) -> None:
        self.kind = kind
        self.estimator = None
        if kind == "ridge":
            from sklearn.impute import SimpleImputer
            from sklearn.linear_model import Ridge
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler

            self.estimator = make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                StandardScaler(),
                Ridge(alpha=parameter),
            )
        if kind == "xgb":
            from xgboost import XGBRegressor

            self.estimator = XGBRegressor(
                objective="reg:absoluteerror",
                n_estimators=350,
                max_depth=int(parameter),
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.9,
                n_jobs=threads,
                random_state=20261225,
                tree_method="hist",
            )

    def fit(self, features, labels) -> None:
        self.estimator.fit(features, labels)

    def predict(self, request: ForecastRequest) -> Forecast:
        if self.estimator is not None:
            values = self.estimator.predict(request.features)
        elif self.kind == "auction":
            values = request.origins.auction.to_numpy()
        elif self.kind in ("delayed", "daily", "weekly"):
            values = request.features[self.kind].to_numpy()
        elif self.kind == "median":
            values = np.nanmedian(request.history, axis=1)
        elif self.kind == "fourier":
            import pandas as pd

            last = pd.DatetimeIndex(request.origins.last_delivery)
            delivery = pd.DatetimeIndex(request.origins.delivery)
            steps = np.arange(1 - request.history.shape[1], 1)
            hist = fourier_clock(
                pd.to_datetime((last.asi8[:, None] + steps * 900_000_000_000).ravel(), utc=True)
            ).reshape(len(last), len(steps), -1)
            identity = np.eye(hist.shape[-1]) * 12
            identity[0, 0] = 0
            coeff = np.linalg.solve(
                hist.transpose(0, 2, 1) @ hist + identity,
                hist.transpose(0, 2, 1) @ request.history[:, :, None],
            )
            values = np.einsum("ni,ni->n", fourier_clock(delivery), coeff[:, :, 0])
        else:
            raise ValueError(f"unknown baseline {self.kind}")
        return Forecast(np.asarray(values))
