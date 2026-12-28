"""Delayed expert feedback, causal forecasting policies and probabilistic pooling."""

from collections import deque
from heapq import heappop, heappush

import numpy as np
import pandas as pd
from scipy.special import softmax

from energy_tsfm_r.evaluation.phase2 import Q


def normalize_weights(values, available, *, fallback=0):
    """Keep weights on valid experts and use the anchor if all proposals vanish."""
    mask = np.asarray(available, dtype=bool)
    if not mask.any(axis=-1).all():
        raise ValueError("the forecast requires at least one available branch")
    eligible = np.where(mask, np.maximum(np.nan_to_num(values), 0), 0.0)
    valid_fallback = np.where(mask[..., fallback], fallback, np.argmax(mask, axis=-1))
    default = np.eye(mask.shape[-1])[valid_fallback]
    mass = eligible.sum(axis=-1, keepdims=True)
    return np.divide(eligible, np.where(mass > 0, mass, 1)) + (mass == 0) * default


def mask_softmax(logits, available):
    mask = np.asarray(available, dtype=bool)
    if not mask.any(axis=-1).all():
        raise ValueError("the forecast requires at least one available branch")
    return softmax(np.where(mask, logits, -np.inf), axis=-1)


class CumulativeError:
    """Positive standardized residual-error CUSUM against a fixed development mean."""

    def __init__(self, value=35.0, scale=30.0, slack=0.15):
        self.value, self.scale, self.slack = value, max(1.0, scale), slack
        self.state = 0.0

    def update(self, observation):
        increment = np.clip((observation - self.value) / self.scale, -5, 5) - self.slack
        self.state = max(0.0, 0.98 * self.state + increment)


class DelayedFeedback:
    def __init__(self, branches, decays, fixed_share, error_reference, windows=(50, 180)):
        self.branches = branches
        self.decays = np.asarray(decays)
        self.ewma = np.full((len(decays), branches), np.nan)
        self.bias = np.full(branches, np.nan)
        self.share = fixed_share
        self.expert = np.full(branches, 1 / branches)
        self.regimes = {}
        self.windows = windows
        self.errors = deque(maxlen=max(windows))
        self.pinball = deque(maxlen=50)
        self.extreme = deque(maxlen=max(windows))
        self.cusum = CumulativeError(*error_reference)
        self.pending = {}
        self.queue = []
        self.released = 0
        self.last_release = None
        self.last_clock = None

    def submit(self, stamp, key, release, points, quantiles, regime):
        if release <= stamp or key in self.pending:
            raise ValueError("pending forecast must be unique and precede its target release")
        self.pending[key] = (release, np.copy(points), np.copy(quantiles), regime)
        heappush(self.queue, (release, key))

    def advance(self, clock, target_value):
        if self.last_clock is not None and clock < self.last_clock:
            raise ValueError("feedback must advance in chronological order")
        self.last_clock = clock
        events = []
        while self.queue and self.queue[0][0] <= clock:
            release, key = heappop(self.queue)
            _, points, quantiles, regime = self.pending.pop(key)
            actual = target_value(key)
            error = actual - points
            absolute = np.abs(error)
            present = np.isfinite(absolute)
            self.errors.append(error)
            pinball = actual - quantiles
            self.pinball.append(
                np.maximum(np.asarray(Q) * pinball, (np.asarray(Q) - 1) * pinball).mean(axis=-1)
            )
            self.extreme.append(
                absolute if actual < 0 or actual >= 200 else np.full(len(error), np.nan)
            )
            self.ewma[:, present] = self.update(
                self.ewma[:, present], absolute[present], self.decays[:, None]
            )
            self.bias[present] = self.update(self.bias[present], error[present], 0.96)
            regional = self.regimes.setdefault(regime, np.full(self.branches, np.nan))
            regional[present] = self.update(regional[present], absolute[present], 0.92)
            update = np.where(present, np.exp(-0.0125 * np.nan_to_num(absolute)), 1.0)
            self.expert *= update
            self.expert /= self.expert.sum()
            self.expert = (1 - self.share) * self.expert + self.share / self.branches
            if present[0]:
                self.cusum.update(absolute[0])
            self.last_release = release
            self.released += 1
            events.append((key, release, actual))
        return events

    @staticmethod
    def update(previous, new, decay):
        return np.where(np.isfinite(previous), decay * previous + (1 - decay) * new, new)

    @staticmethod
    def mean(values, axis=0):
        n = np.isfinite(values).sum(axis=axis)
        return np.divide(
            np.nansum(values, axis=axis), n, out=np.zeros_like(n, dtype=float), where=n > 0
        )

    def snapshot(self, regime):
        errors = np.asarray(self.errors).reshape(-1, self.branches)
        fast, slow = self.windows
        rolling = self.mean(np.abs(errors[-fast:]))
        rmse = np.sqrt(self.mean(errors[-slow:] ** 2))
        regional = self.regimes.get(regime, self.ewma[0])
        pinball = self.mean(np.asarray(self.pinball).reshape(-1, self.branches))
        tail = self.mean(np.asarray(self.extreme).reshape(-1, self.branches))
        return np.concatenate(
            (*self.ewma, self.bias, rolling, rmse, regional, pinball, tail)
        ), self.expert.copy()

    def residual_quantiles(self):
        history = np.asarray(self.errors).reshape(-1, self.branches)
        output = np.zeros((self.branches, len(Q)))
        for i in range(self.branches):
            errors = history[np.isfinite(history[:, i]), i]
            if len(errors) >= 20:
                output[i] = np.quantile(errors, Q)
        return output


def soft_trajectory(weights, available, smoothing):
    if smoothing == 0:
        return normalize_weights(weights, available)
    result = np.empty_like(weights)
    for i, current in enumerate(weights):
        proposal = current if i == 0 else (1 - smoothing) * current + smoothing * result[i - 1]
        result[i] = normalize_weights(proposal, available[i])
    return result


def hard_trajectory(probabilities, available, penalty, dwell):
    result = np.zeros_like(probabilities)
    branch, since = -1, 0
    for i, row in enumerate(probabilities):
        score = np.where(available[i], np.log(np.maximum(row, 1e-12)), -np.inf)
        choice = int(np.argmax(score))
        if branch < 0 or not available[i, branch]:
            branch, since = choice, i
        elif choice != branch and i - since >= dwell and score[choice] > score[branch] + penalty:
            branch, since = choice, i
        result[i, branch] = 1.0
    return result


def combine_quantiles(weights, quantiles, *, mixture=False, empirical=None):
    quantiles = np.nan_to_num(quantiles)
    if not mixture:
        return np.einsum("ij,ijk->ik", weights, quantiles)
    levels = (np.arange(100) + 0.5) / 100
    output = np.empty((len(weights), len(Q)))
    for i, (mass, distribution) in enumerate(zip(weights, quantiles, strict=True)):
        atoms, probability = [], []
        for branch in np.flatnonzero(mass > 0):
            if empirical is not None and branch == 2 and np.any(empirical[1][i] > 0):
                support, weights_i = empirical[0][i], empirical[1][i]
                use = weights_i > 0
                atoms.extend(support[use])
                probability.extend(mass[branch] * weights_i[use] / weights_i[use].sum())
            else:
                atoms.extend(np.interp(levels, Q, distribution[branch]))
                probability.extend(np.repeat(mass[branch] / len(levels), len(levels)))
        atoms, probability = np.asarray(atoms), np.asarray(probability)
        order = np.argsort(atoms, kind="stable")
        cdf = np.cumsum(probability[order])
        output[i] = atoms[order[np.searchsorted(cdf / cdf[-1], Q)]]
    return output


class HistoricalReplay:
    """Read-only point-in-time view. Realized values only enter through released events."""

    def __init__(self, issues, outcomes, neighbors=None, documents=None):
        forbidden = {"actual", "realized_price", "chronological_residual"}
        if forbidden.intersection(issues.columns):
            raise ValueError("forecast replay must keep outcomes in the separate release stream")
        self.issues = issues
        self.outcomes = outcomes
        self.neighbors = neighbors
        self.documents = documents

    def at(self, clock):
        t = pd.Timestamp(clock)
        if t.tzinfo is None:
            raise ValueError("a timezone-aware replay clock is required")
        visible = self.issues[self.issues.issue <= t].copy()
        released = self.outcomes[
            (self.outcomes.release <= t) & self.outcomes.episode_id.isin(visible.episode_id)
        ]
        pending = visible[~visible.episode_id.isin(released.episode_id)]
        analogues = (
            None
            if self.neighbors is None
            else self.neighbors[(self.neighbors.query_issue <= t) & (self.neighbors.release <= t)]
        )
        documents = (
            None
            if self.documents is None
            else self.documents[
                (self.documents.query_issue <= t) & (self.documents.available_at_utc <= t)
            ]
        )
        return {
            "issued": visible,
            "pending": pending,
            "released": released.copy(),
            "analogues": analogues,
            "documents": documents,
        }
