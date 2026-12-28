"""Build issue-time views while keeping delayed labels outside model requests."""

from __future__ import annotations

import numpy as np
import pandas as pd
from dateutil.easter import easter

from energy_tsfm_r.models.forecasting import ForecastRequest

STEP = pd.Timedelta(minutes=15)
DA = "day_ahead_price_eur_mwh"
WEATHER = ("wind_speed_ms", "temperature_c", "shortwave_radiation_wm2", "cloud_cover_pct")


class Market:
    def __init__(self, data: pd.DataFrame, provenance: str) -> None:
        self.data = data.sort_values("delivery_start").reset_index(drop=True)
        self.time = pd.DatetimeIndex(self.data.delivery_start)
        self.release = pd.DatetimeIndex(self.data.target_observed_at)
        if (
            self.time.tz is None
            or self.release.hasnans
            or not self.release.is_monotonic_increasing
            or not (self.release >= self.time + STEP).all()
            or not (self.time[1:] - self.time[:-1] == STEP).all()
        ):
            raise ValueError("expected contiguous UTC quarters and ordered delayed releases")
        self.y = self.data.actual_price.to_numpy()
        if not np.isfinite(self.y).all():
            raise ValueError("market panel must contain finite targets")
        self.provenance = provenance
        self.calendar = self._calendar()
        self.stats = {
            "volatility": pd.Series(self.y).rolling(96).std().to_numpy(),
            "change": pd.Series(self.y).diff().to_numpy(),
        }

    def _calendar(self) -> dict[str, np.ndarray]:
        local = self.time.tz_convert("Europe/Berlin")
        hour = (local.hour + local.minute / 60).to_numpy()
        dow = local.dayofweek.to_numpy()
        fixed = {"01-01", "05-01", "10-03", "12-25", "12-26"}
        movable = {
            easter(int(y)) + pd.Timedelta(days=d)
            for y in local.year.unique()
            for d in (-2, 1, 39, 50)
        }
        return {
            "hour_sin": np.sin(hour * np.pi / 12),
            "hour_cos": np.cos(hour * np.pi / 12),
            "weekday_sin": np.sin(dow * 2 * np.pi / 7),
            "weekday_cos": np.cos(dow * 2 * np.pi / 7),
            "holiday": np.asarray(
                local.strftime("%m-%d").isin(fixed) | pd.Index(local.date).isin(movable), float
            ),
        }

    def visible(self, field: str, pos: np.ndarray, issue: pd.DatetimeIndex) -> np.ndarray:
        clocks = pd.DatetimeIndex(self.data[f"{field}_available_at"]).asi8[pos]
        cut = issue.asi8.reshape((-1,) + (1,) * (pos.ndim - 1))
        value = self.data[field].to_numpy()[pos]
        return np.where((clocks != pd.NaT.value) & (clocks <= cut), value, np.nan)

    def origins(self, pos: np.ndarray, lead: int) -> pd.DataFrame:
        if lead <= 0 or lead % 15:
            raise ValueError("lead must be a positive multiple of 15 minutes")
        issue = self.time[pos] - pd.Timedelta(minutes=lead)
        last = self.release.searchsorted(issue, side="right") - 1
        if (last < 0).any():
            raise ValueError("no released history for one or more origins")
        return pd.DataFrame(
            {
                "issue": issue,
                "delivery": self.time[pos],
                "last_delivery": self.time[last],
                "last_release": self.release[last],
                "effective_steps": pos - last,
                "lead_minutes": lead,
                "auction": self.visible(DA, pos, issue),
            }
        )

    def covariates(self, feature_set: str) -> tuple[str, ...]:
        return {
            "F0": (),
            "F1": (DA,),
            "F2": (DA, *self.calendar, *self.stats),
            "F3": WEATHER,
            "F4": (DA, *self.calendar, *self.stats, *WEATHER),
        }[feature_set]

    def request(
        self,
        pos: np.ndarray,
        lead: int,
        context: int,
        formulation: str,
        feature_set: str,
        quantiles: tuple[float, ...],
        configuration: str,
    ) -> ForecastRequest:
        origins = self.origins(pos, lead)
        issue = pd.DatetimeIndex(origins.issue)
        last = pos - origins.effective_steps.to_numpy()
        past_pos = last[:, None] + np.arange(1 - context, 1)
        if (past_pos < 0).any():
            raise ValueError("insufficient warm-up history")
        future_pos = last[:, None] + np.arange(1, int(origins.effective_steps.max()) + 1)
        future_mask = future_pos > pos[:, None]
        future_pos = np.minimum(future_pos, pos[:, None])
        target = self.y[past_pos].copy()
        if formulation == "spread":
            target -= self.visible(DA, past_pos, issue)
        past, future = {}, {}
        columns = self.covariates(feature_set)
        for field in columns:
            if field in self.stats:
                past[field] = self.stats[field][past_pos]
                continue
            if field in self.calendar:
                past[field] = self.calendar[field][past_pos]
                future[field] = self.calendar[field][future_pos]
            else:
                past[field] = self.visible(field, past_pos, issue)
                future[field] = self.visible(field, future_pos, issue)
            future[field] = np.where(future_mask, np.nan, future[field])
        return ForecastRequest(
            origins,
            target,
            past,
            future,
            self.tabular(pos, origins, feature_set),
            quantiles,
            configuration,
            self.provenance,
            formulation,
        )

    def tabular(self, pos: np.ndarray, origins: pd.DataFrame, feature_set: str) -> pd.DataFrame:
        issue = pd.DatetimeIndex(origins.issue)
        last = pos - origins.effective_steps.to_numpy()
        features = {"delayed": self.y[last], "effective_steps": pos - last}
        for day in (1, 2, 7, 14):
            lag = pos - 96 * day
            safe = np.maximum(0, lag)
            features[f"lag_{day}d"] = np.where(
                (lag >= 0) & (self.release[safe] <= issue), self.y[safe], np.nan
            )
        for name, days in [("daily", 1), ("weekly", 7)]:
            # Match Berlin wall-clock quarter; on repeated clocks take latest released.
            loc = self.time.tz_convert("Europe/Berlin").tz_localize(None)
            ref = loc[pos] - pd.Timedelta(days=days)
            if not hasattr(self, "_local_lookup"):
                self._local_lookup = pd.Series(np.arange(len(loc)), index=loc)
            for back in (0, 1):
                by_clock = self._local_lookup
                keep = "last" if back == 0 else "first"
                if not hasattr(self, f"_lookup_{keep}"):
                    setattr(
                        self, f"_lookup_{keep}", by_clock[~by_clock.index.duplicated(keep=keep)]
                    )
                ix = getattr(self, f"_lookup_{keep}").reindex(ref).fillna(-1).to_numpy(int)
                eligible = (ix >= 0) & (self.release[np.maximum(ix, 0)] <= issue)
                if back == 0:
                    features[name] = np.where(eligible, self.y[ix], np.nan)
                else:
                    features[name] = np.where(
                        np.isnan(features[name]) & eligible, self.y[ix], features[name]
                    )
            if name == "daily":
                # Most recent eligible same-clock value, usually two Berlin days old.
                for extra in (2, 3):
                    older = loc[pos] - pd.Timedelta(days=extra)
                    idx = self._lookup_last.reindex(older).fillna(-1).to_numpy(int)
                    ok = (idx >= 0) & (self.release[np.maximum(idx, 0)] <= issue)
                    features[name] = np.where(
                        np.isnan(features[name]) & ok, self.y[idx], features[name]
                    )
        for field in self.covariates(feature_set):
            if field in self.stats:
                features[field] = self.stats[field][last]
            elif field in self.calendar:
                features[field] = self.calendar[field][pos]
            else:
                features[field] = self.visible(field, pos, issue)
        if feature_set in ("F2", "F4"):
            for delta in (-4, -1, 1, 4):
                index = np.clip(pos + delta, 0, len(self.y) - 1)
                price = self.visible(DA, index, issue)
                features[f"auction_delta_{delta}"] = np.where(
                    index == pos + delta, price - features[DA], np.nan
                )
            for day in (2, 7, 14):
                index = np.maximum(pos - 96 * day, 0)
                features[f"spread_lag_{day}d"] = features[f"lag_{day}d"] - self.visible(
                    DA, index, issue
                )
        return pd.DataFrame(features)
