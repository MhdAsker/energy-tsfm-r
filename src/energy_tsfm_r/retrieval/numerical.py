"""Time-filtered exact search and forecast summaries for the market memory."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numba import njit

from energy_tsfm_r.evaluation.phase2 import Q


def timestamps(values):
    return pd.DatetimeIndex(values).as_unit("ns").asi8


@njit(cache=True)
def diverse_offsets(order, dates, distances, separation, limit):
    selected = np.empty(limit, dtype=np.int64)
    size = 0
    for offset in order:
        if not np.isfinite(distances[offset]):
            break
        for j in range(size):
            if abs(dates[selected[j]] - dates[offset]) < separation:
                break
        else:
            selected[size] = offset
            size += 1
            if size == limit:
                break
    return selected[:size]


class TemporalIndex:
    def __init__(self, rows):
        self.issue = timestamps(rows.issue)
        self.end = timestamps(rows.continuation_end)
        self.start = timestamps(rows.context_start)
        self.release = timestamps(rows.memory_release)
        self.delivery = timestamps(rows.delivery)
        self.episode = rows.episode_id.to_numpy()
        fit = timestamps(rows.forecast_fit_cutoff)
        self.residual_ok = (
            np.isfinite(rows.chronological_residual.to_numpy())
            & (fit != pd.NaT.value)
            & (fit <= self.issue)
        )
        candidates = np.flatnonzero(
            rows.index_candidate.to_numpy(dtype=bool)
            & (self.release != pd.NaT.value)
            & (self.issue != pd.NaT.value)
            & (self.end != pd.NaT.value)
            & (self.delivery != pd.NaT.value)
        )
        self.order = candidates[np.argsort(self.release[candidates], kind="stable")]
        self.releases = self.release[self.order]

    def eligible(self, query, cutoff=None, *, residual=False):
        issue = self.issue[query]
        if issue == pd.NaT.value or self.start[query] == pd.NaT.value:
            return self.order[:0]
        limit = issue if cutoff is None else min(issue, pd.Timestamp(cutoff).value - 1)
        pool = self.order[: np.searchsorted(self.releases, limit, side="right")]
        mask = (
            (self.issue[pool] < issue)
            & (self.end[pool] < self.start[query])
            & (self.episode[pool] != self.episode[query])
        )
        if residual:
            mask &= self.residual_ok[pool]
        return pool[mask]

    def ranked(self, pool, distances, separation_hours, limit):
        if not len(pool):
            return pool, np.asarray(distances, dtype=float)
        if limit < 1:
            raise ValueError("neighbor limit must be positive")
        order = np.lexsort((pool, distances))
        separation = pd.Timedelta(hours=separation_hours).value
        chosen = diverse_offsets(order, self.delivery[pool], distances, separation, limit)
        return pool[chosen], distances[chosen]


@dataclass
class Vectors:
    values: np.ndarray

    def __post_init__(self):
        self.norm2 = np.einsum("ij,ij->i", self.values, self.values)

    def distance(self, query, pool):
        squared = self.norm2[pool] + self.norm2[query]
        squared -= 2 * (self.values[pool] @ self.values[query])
        return np.sqrt(np.maximum(squared, 0))


def standardized(values, fitted):
    """Median-impute and standardize from the supplied matured fit partition."""
    data = np.asarray(values, dtype=np.float32)
    sample = data[fitted]
    supported = np.isfinite(sample).any(axis=0)
    center = np.zeros(data.shape[1], dtype=np.float32)
    scale = np.ones(data.shape[1], dtype=np.float32)
    center[supported] = np.nanmedian(sample[:, supported], axis=0)
    scale[supported] = np.nanstd(sample[:, supported], axis=0)
    scale = np.where(scale > 1e-6, scale, 1)
    standardized_values = ((data - center) / scale).clip(-12, 12)
    standardized_values[:, ~supported] = 0
    return np.nan_to_num(standardized_values) / np.sqrt(data.shape[1])


def normalized(data, *, center):
    if center:
        data = data - np.mean(data, axis=1, keepdims=True)
    norms = np.linalg.norm(data, axis=1, keepdims=True)
    return data / np.maximum(norms, 1e-6)


def dtw_distance(query, examples, radius=4):
    """Constrained DTW over short, aggregated and normalized context vectors."""
    width = len(query)
    prev = np.full((len(examples), width + 1), np.inf)
    prev[:, 0] = 0
    for i, value in enumerate(query, 1):
        current = np.full_like(prev, np.inf)
        for j in range(max(1, i - radius), min(width, i + radius) + 1):
            cost = (examples[:, j - 1] - value) ** 2
            current[:, j] = cost + np.minimum(
                np.minimum(prev[:, j], prev[:, j - 1]), current[:, j - 1]
            )
        prev = current
    return np.sqrt(prev[:, -1])


def weights(distances, temperature=None):
    if len(distances) == 0:
        return np.empty(0)
    if temperature is None:
        return np.full(len(distances), 1 / len(distances))
    if temperature <= 0 or not np.isfinite(distances).all():
        raise ValueError("distance weighting requires finite distances and positive temperature")
    weights = np.exp(-(distances - distances.min()) / temperature)
    return weights / weights.sum()


def weighted_quantiles(values, mass, levels=Q):
    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("predictive distribution requires finite support")
    ordered = np.argsort(values, kind="stable")
    cdf = np.cumsum(mass[ordered])
    index = np.searchsorted(cdf / cdf[-1], levels, side="left")
    return values[ordered[index]]


def blend_quantiles(base, analog, mass, strength, *, mixture=False):
    if strength == 0 or not len(analog):
        return np.asarray(base).copy()
    if mixture:
        uniform = (np.arange(200) + 0.5) / 200
        support = np.concatenate((np.interp(uniform, Q, base), analog))
        probability = np.concatenate((np.full(200, (1 - strength) / 200), strength * mass))
        return weighted_quantiles(support, probability)
    return (1 - strength) * base + strength * weighted_quantiles(analog, mass)


def confidence_score(nearest, disagreement, completeness, thresholds):
    """Monotonic diagnostic for the fixed distance and dispersion thresholds."""
    distance_ratio = np.asarray(nearest) / max(thresholds["nearest"], 1e-8)
    dispersion_ratio = np.asarray(disagreement) / max(thresholds["disagreement"], 1e-8)
    score = np.asarray(completeness) / (1 + np.maximum(distance_ratio, dispersion_ratio))
    return np.nan_to_num(score)


def local_ridge(features, target, mass, ridge=0.25):
    """Query-centered local regression with an unpenalized intercept."""
    x = np.column_stack((np.ones(len(features)), features))
    penalty = np.eye(x.shape[1]) * ridge
    penalty[0, 0] = 0
    return np.linalg.solve(x.T @ (mass[:, None] * x) + penalty, x.T @ (mass * target))[0]
