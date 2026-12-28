"""Issue-visible market regime features and forward-only state inference."""

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

MARKET = (
    "auction",
    "spread_volatility",
    "wind_speed_ms",
    "shortwave_radiation_wm2",
    "wind_speed_ms_ramp",
    "shortwave_radiation_wm2_ramp",
    "temperature_c",
    "hour_sin",
    "hour_cos",
)
RULES = (
    "wind_surplus",
    "solar_surplus",
    "renewable_ramp",
    "volatility",
    "negative_risk",
    "structural_shift",
    "balanced",
)
UNSUPPORTED = ("demand_pressure", "residual_load", "supply_scarcity")


def forward_filter(posterior, prior, transition, times, cadence_hours):
    """Convert mixture posteriors to emissions and apply only forward recursion."""
    filtered = np.empty_like(posterior)
    state = np.asarray(prior)
    steps = np.r_[0, np.maximum(1, np.rint(np.diff(times) / (cadence_hours * 3.6e12)))].astype(int)
    powers = {0: np.eye(len(prior))}
    for i, step in enumerate(steps):
        if step not in powers:
            powers[step] = np.linalg.matrix_power(transition, int(step))
        predictive = state @ powers[step]
        state = predictive * np.maximum(posterior[i], 1e-14) / np.maximum(prior, 1e-14)
        state /= state.sum()
        filtered[i] = state
    return filtered


class CausalDrift:
    """Trailing distribution summaries referenced to a fixed development baseline."""

    def __init__(self, width=48):
        self.width = width

    def transform(self, features, fit):
        ref = features[fit]
        supported = np.isfinite(ref).any(axis=0)
        med, scale = np.zeros(ref.shape[1]), np.ones(ref.shape[1])
        med[supported] = np.nanmedian(ref[:, supported], axis=0)
        q25, q75 = np.nanquantile(ref[:, supported], [0.25, 0.75], axis=0)
        scale[supported] = np.maximum(q75 - q25, 1e-5)
        z = np.where(np.isfinite(features), np.clip((features - med) / scale, -8, 8), 0)
        z[:, ~supported] = 0
        trailing = pd.DataFrame(z).rolling(self.width, min_periods=1).mean().to_numpy()
        distance = np.sqrt(np.mean(trailing**2, axis=1))
        return distance


def regime_inputs(rows):
    """Only predictors supplying an issue timestamp and an already verified snapshot."""
    if not (rows.last_release <= rows.issue).all():
        raise ValueError("unreleased market context")
    if "weather_release" in rows:
        known = rows.weather_release.notna()
        if (rows.loc[known, "weather_release"] > rows.loc[known, "issue"]).any():
            raise ValueError("unreleased forecast vintage")
    for clock in ("auction_release", *(f"{field}_available_at" for field in MARKET)):
        if clock in rows and (rows[clock].notna() & (rows[clock] > rows.issue)).any():
            raise ValueError(f"unreleased regime feature: {clock}")
    return rows.reindex(columns=MARKET).to_numpy(dtype=float)


def compatible_episodes(scores, pool, query, minimum):
    """Keep the dominant rule state when that community has enough candidates."""
    dominant = scores.argmax(axis=1)
    compatible = dominant[pool] == dominant[query]
    return compatible if compatible.sum() >= minimum else np.ones(len(pool), dtype=bool)


class MarketRegimes:
    def __init__(self, states, seed, cadence_hours):
        self.states, self.seed, self.cadence_hours = states, seed, cadence_hours

    def fit(self, rows, latent, *, cutoff):
        features = regime_inputs(rows)
        mask = ((rows.issue < cutoff) & rows.index_candidate).to_numpy()
        if mask.sum() < 100:
            raise ValueError("insufficient development snapshots for regime fitting")
        calibration = features[mask]
        self.center = np.nanmedian(calibration, axis=0)
        q25, q75 = np.nanquantile(calibration, [0.25, 0.75], axis=0)
        self.scale = np.maximum(q75 - q25, 1e-5)
        self.center[~np.isfinite(self.center)] = 0
        self.scale[~np.isfinite(self.scale)] = 1
        self.ramp_center = np.nanmedian(np.abs(calibration[:, 4:6]), axis=0)
        self.ramp_scale = np.maximum(
            np.nanquantile(np.abs(calibration[:, 4:6]), 0.75, axis=0), 1e-5
        )
        self.pca = PCA(n_components=6, svd_solver="randomized", random_state=self.seed).fit(
            latent[mask]
        )
        z = self.pca.transform(latent)
        self.latent_scale = np.maximum(np.std(z[mask], axis=0), 1e-5)
        stats = self.continuous(features, z, mask)
        self.drift_center = np.quantile(stats["cov_drift"][mask], 0.75)
        rule = self.economic(features, stats["cov_drift"])
        market = self.market(features)
        self.market_gmm = self.cluster(market[mask])
        self.latent_gmm = self.cluster(stats["latent"][mask])
        hybrid = np.column_stack((2 * rule, stats["latent"]))
        self.hybrid_gmm = self.cluster(hybrid[mask])
        posterior = self.market_gmm.predict_proba(market[mask])
        counts = posterior[:-1].T @ posterior[1:] + 0.5
        self.transition = counts / counts.sum(axis=1, keepdims=True)
        self.mask = mask
        self.cutoff = pd.Timestamp(cutoff)
        return self

    def cluster(self, matrix):
        return GaussianMixture(
            n_components=self.states,
            covariance_type="diag",
            reg_covar=0.05,
            n_init=2,
            random_state=self.seed,
        ).fit(matrix)

    def market(self, features):
        return np.nan_to_num(np.clip((features - self.center) / self.scale, -8, 8))

    def continuous(self, features, latent, calibration):
        monitor = CausalDrift()
        return {
            "cov_drift": monitor.transform(features[:, :7], calibration),
            "latent_drift": monitor.transform(latent, calibration),
            "latent": np.clip(latent / self.latent_scale, -8, 8),
        }

    def economic(self, features, drift):
        x = self.market(features)
        low_auction = expit(-x[:, 0] + 0.25)
        wind = expit(2 * (x[:, 2] - 0.35)) * low_auction
        solar = expit(2 * (x[:, 3] - 0.50)) * low_auction
        ramp_features = (np.abs(features[:, 4:6]) - self.ramp_center) / self.ramp_scale
        ramp = expit(2 * (np.nan_to_num(ramp_features).max(axis=1) - 0.45))
        volatility = expit(2 * (x[:, 1] - 0.45))
        negative = expit(-2.2 * (features[:, 0] - 8) / max(self.scale[0], 5))
        shift = expit(6 * (drift - self.drift_center - 0.25))
        wind[~np.isfinite(features[:, 2])] = np.nan
        solar[~np.isfinite(features[:, 3])] = np.nan
        ramp[~np.isfinite(features[:, 4:6]).any(axis=1)] = np.nan
        scores = np.column_stack((wind, solar, ramp, volatility, negative, shift))
        balanced = 1 - np.nanmax(scores, axis=1)
        return np.column_stack((np.nan_to_num(scores), balanced))

    def transform(self, rows, latent):
        features = regime_inputs(rows)
        stat = self.continuous(features, self.pca.transform(latent), self.mask)
        rule = self.economic(features, stat["cov_drift"])
        market = self.market_gmm.predict_proba(self.market(features))
        times = pd.DatetimeIndex(rows.issue).as_unit("ns").asi8
        filtered = forward_filter(
            market, self.market_gmm.weights_, self.transition, times, self.cadence_hours
        )
        result = {
            "rule": rule,
            "gmm": market,
            "hmm": filtered,
            "latent": self.latent_gmm.predict_proba(stat["latent"]),
            "hybrid": self.hybrid_gmm.predict_proba(np.column_stack((2 * rule, stat["latent"]))),
        }
        return result, stat
