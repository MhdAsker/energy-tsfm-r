"""Matched forecasting scores and serial-dependence-aware comparisons."""

import numpy as np
import pandas as pd
from scipy.stats import norm

Q = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
QCOLS = [f"q{q:g}" for q in Q]


def scores(frame: pd.DataFrame, mase_scale: float) -> dict:
    sample = frame.dropna(subset=["point", "actual", "auction"])
    actual, forecast, anchor = (sample[k].to_numpy() for k in ("actual", "point", "auction"))
    err = forecast - actual
    tp = np.sum((forecast < 0) & (actual < 0))
    precision = tp / np.sum(forecast < 0) if np.any(forecast < 0) else np.nan
    recall = tp / np.sum(actual < 0) if np.any(actual < 0) else np.nan
    mae = np.abs(err).mean()
    result = {
        "n": len(err),
        "mae": mae,
        "rmse": np.sqrt(np.mean(err**2)),
        "median_ae": np.median(np.abs(err)),
        "bias": err.mean(),
        "mase_weekly": mae / mase_scale,
        "relative_mae_da": mae / np.abs(anchor - actual).mean(),
        "spread_direction_accuracy": np.mean(
            np.sign(forecast - anchor) == np.sign(actual - anchor)
        ),
        "negative_precision": precision,
        "negative_recall": recall,
        "negative_f1": 2 * tp / max(1, np.sum(forecast < 0) + np.sum(actual < 0)),
    }
    if set(QCOLS).issubset(sample) and sample[QCOLS].notna().all().all():
        q = sample[QCOLS].to_numpy()
        residual = actual[:, None] - q
        loss = np.maximum(np.asarray(Q) * residual, (np.asarray(Q) - 1) * residual)
        result.update(
            pinball=loss.mean(),
            wis=2 * loss.mean(),
            crossings=np.mean(np.any(np.diff(q) < 0, axis=1)),
        )
        for index, level in enumerate(Q):
            result[f"cal_{level:g}"] = (actual <= q[:, index]).mean()
        for lo, hi in [(0, 6), (1, 5), (2, 4)]:
            coverage = Q[hi] - Q[lo]
            result[f"coverage_{coverage:.2f}"] = (
                (actual >= q[:, lo]) & (actual <= q[:, hi])
            ).mean()
            result[f"width_{coverage:.2f}"] = (q[:, hi] - q[:, lo]).mean()
    return result


def paired_loss(left: pd.DataFrame, right: pd.DataFrame, *, seed: int = 20261225) -> dict:
    keys = ["issue", "delivery", "lead_minutes"]
    both = left.merge(right, on=keys, suffixes=("_a", "_b"), validate="one_to_one")
    both = both.dropna(subset=["point_a", "point_b"])
    if both.empty or not np.allclose(both.actual_a, both.actual_b):
        raise ValueError("paired sample lacks a consistent target")
    delta = (both.point_a - both.actual_a).abs() - (both.point_b - both.actual_b).abs()
    means = delta.mean()
    daily = both.assign(delta=delta).set_index("issue").delta.resample("1D").agg(["sum", "count"])
    n = len(daily)
    gd = daily["sum"].to_numpy()
    counts = daily["count"].to_numpy()
    centered = gd - means * counts
    lag = min(7, n - 1)
    hac = float(centered @ centered)
    for k in range(1, lag + 1):
        hac += 2 * (1 - k / (lag + 1)) * float(centered[k:] @ centered[:-k])
    stat = means / (np.sqrt(hac) / counts.sum()) if hac > 0 else np.nan
    rng = np.random.default_rng(seed)
    ids = (rng.integers(0, n, size=(2000, (n + 6) // 7, 1)) + np.arange(7)) % n
    ids = ids.reshape(2000, -1)[:, :n]
    draw = gd[ids].sum(axis=1) / counts[ids].sum(axis=1)
    return {
        "n": len(both),
        "days": n,
        "delta_mae": means,
        "dm_hac": stat,
        "p": float(2 * norm.sf(abs(stat))),
        "ci_lo": np.quantile(draw, 0.025),
        "ci_hi": np.quantile(draw, 0.975),
    }


def holm(p: pd.Series) -> pd.Series:
    ordered = p.dropna().sort_values()
    return (ordered * np.arange(len(ordered), 0, -1)).cummax().clip(upper=1).reindex(p.index)
