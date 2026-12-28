"""Causal feature rows and daily release-window keys for Phase 3."""

import hashlib
import json

import numpy as np
import pandas as pd

from energy_tsfm_r.data.features.forecasting import DA, STEP, WEATHER, Market

FEATURE_VERSION = "idaep-asof-v1"
RISK_INPUTS = ("spread_volatility", "auction", "wind_speed_ms", "shortwave_radiation_wm2")
REGIMES = ("volatility_score", "negative_price_risk", "wind_speed_score", "irradiance_score")


def cache_key(metadata: dict) -> str:
    return hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()


def training_mask(rows: pd.DataFrame, cutoff: pd.Timestamp, embargo: pd.Timedelta, months=0):
    eligible = (rows.issue < cutoff) & (rows.delivery < cutoff - embargo)
    eligible &= rows.target_release < cutoff
    if months:
        eligible &= rows.delivery >= cutoff - embargo - pd.DateOffset(months=months)
    return eligible.to_numpy()


class AdaptationMarket:
    def __init__(self, market: Market, context: int, lead: int):
        self.market = market
        self.context = context
        self.lead = lead
        # A spread can become observable only after both its ID-AEP and auction have matured.
        m = market
        self.auction_clock = pd.DatetimeIndex(m.data[f"{DA}_available_at"])
        self.auction = m.data[DA].to_numpy()

    def history(self, end: np.ndarray, *, spread: bool) -> np.ndarray:
        m = self.market
        j = end[:, None] + np.arange(1 - self.context, 1)
        if (j < 0).any():
            raise ValueError("insufficient released context")
        raw = m.y[j].copy()
        if spread:
            # Use a fixed vintage at the last target's release. This makes sharing safe
            # across all subsequent issue times with the same released history.
            raw -= m.visible(DA, j, m.release[end])
        return raw.astype(np.float32)

    def table(self, positions: np.ndarray) -> pd.DataFrame:
        m = self.market
        start = m.release[self.context - 1]
        extra = pd.Timedelta(minutes=self.lead)
        pos = positions[m.time[positions] - extra >= start]
        rows = m.origins(pos, self.lead)
        good = rows.auction.notna()
        rows, pos = rows.loc[good].reset_index(drop=True), pos[good]
        issue = pd.DatetimeIndex(rows.issue)
        end = pos - rows.effective_steps.to_numpy()
        features = m.tabular(pos, rows, "F4").drop(columns=["effective_steps", DA])
        rows = pd.concat([rows, features], axis=1)
        rows["target_release"] = m.release[pos]
        rows["auction_release"] = self.auction_clock[pos]
        rows["weather_release"] = (
            m.data.weather_available_at.iloc[pos]
            .reset_index(drop=True)
            .where(rows[list(WEATHER)].notna().any(axis=1))
        )
        for field in WEATHER:
            clock = f"{field}_available_at"
            rows[clock] = m.data[clock].iloc[pos].reset_index(drop=True).where(rows[field].notna())
        rows["actual"] = m.y[pos]
        rows["end_index"] = end
        rows["delivery_index"] = pos
        for shift in (-8, 8, 16):
            neighbor = np.clip(pos + shift, 0, len(m.y) - 1)
            rows[f"auction_path_{shift}"] = np.where(
                neighbor == pos + shift, m.visible(DA, neighbor, issue), np.nan
            )
        for field in ("wind_speed_ms", "shortwave_radiation_wm2"):
            neighbor = np.maximum(0, pos - 4)
            rows[f"{field}_ramp"] = rows[field] - m.visible(field, neighbor, issue)
        # Use the same frozen-vintage spread history as the path baseline.
        unique, rev = np.unique(end, return_inverse=True)
        values = self.history(unique, spread=True)[:, -96:]
        rows["spread_volatility"] = np.nanstd(values, axis=1)[rev]
        if not (
            (rows.last_release <= rows.issue).all()
            and (rows.auction_release <= rows.issue).all()
            and (rows.target_release > rows.issue).all()
            and (rows.delivery - rows.last_delivery == rows.effective_steps * STEP).all()
        ):
            raise ValueError("as-of alignment failed")
        return rows


def regime_parameters(rows: pd.DataFrame) -> dict:
    q = rows[list(RISK_INPUTS)].quantile([0.25, 0.5, 0.75])
    return {
        key: [float(q[key].loc[0.5]), max(1e-3, float(q[key].loc[0.75] - q[key].loc[0.25]))]
        if np.isfinite(q[key].loc[0.5])
        else [0.0, 1.0]
        for key in RISK_INPUTS
    }


def regime_values(rows: pd.DataFrame, parameters: dict) -> pd.DataFrame:
    return pd.DataFrame(
        {
            name: 1
            / (
                1
                + np.exp(
                    -np.clip((rows[key] - parameters[key][0]) / parameters[key][1] * sign, -20, 20)
                )
            )
            for name, key, sign in zip(REGIMES, RISK_INPUTS, (1, -1, 1, 1), strict=True)
        },
        index=rows.index,
    )
