"""Audit coverage, paired robustness and conditional retrieval gains on saved forecasts."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from phase5a_lock import risk_flags
from phase5a_zero_shot import CONFIG, ROOT
from run_phase2 import json_file
from scipy.stats import norm, spearmanr
from sklearn.metrics import brier_score_loss, roc_auc_score

from energy_tsfm_r.evaluation.phase2 import QCOLS, holm, scores
from energy_tsfm_r.regimes.phase5 import RULES

ARMS = (
    "B0",
    "B1",
    "B2",
    "B3_F2",
    "B3_path",
    "B4",
    "B5",
    "B6",
    "B7",
    "B8",
    "B9",
    "B10",
    "C_relevance",
    "C_a06_constant",
    "C_fixed_constant",
    "C_a06_regime",
    "C_fixed_regime",
    "C_a06_risk",
    "C_fixed_risk",
    "C_a06_guard",
    "C_fixed_guard",
    "R10_residual",
    "analogue_fixed",
    "analogue_regime",
)


def paired(day, loss_difference, *, seed, draws, days):
    observed = pd.DataFrame({"delta": loss_difference, "day": pd.to_datetime(day)})
    daily = observed.groupby("day").delta.agg(["sum", "count"])
    days_in = len(daily)
    span = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(span, fill_value=0)
    n = len(daily)
    losses, counts = daily["sum"].to_numpy(), daily["count"].to_numpy()
    delta = losses.sum() / counts.sum()
    centered = losses - delta * counts
    lag = min(7, n - 1)
    estimate = centered @ centered
    for k in range(1, lag + 1):
        estimate += 2 * (1 - k / (lag + 1)) * (centered[k:] @ centered[:-k])
    stat = delta / (np.sqrt(estimate) / counts.sum()) if estimate > 1e-14 else np.nan
    rng = np.random.default_rng(seed)
    output = {
        "n": int(counts.sum()),
        "days": days_in,
        "delta_mae": float(delta),
        "dm_hac": stat,
        "p": 2 * norm.sf(abs(stat)),
    }
    for block in days:
        picked = (
            rng.integers(0, n, size=(draws, (n + block - 1) // block, 1)) + np.arange(block)
        ) % n
        indices = picked.reshape((draws, -1))[:, :n]
        weights = counts[indices].sum(axis=1)
        occupied = weights > 0
        sample = losses[indices].sum(axis=1)[occupied] / weights[occupied]
        output[f"lo_{block}d"], output[f"hi_{block}d"] = np.quantile(sample, [0.025, 0.975])
    return output


def frame_for(frame, arm):
    data = frame[["issue", "delivery", "lead_minutes", "actual", "auction", f"{arm}_point"]].rename(
        columns={f"{arm}_point": "point"}
    )
    for key in QCOLS:
        if f"{arm}_{key}" in frame:
            data[key] = frame[f"{arm}_{key}"].to_numpy()
    return data


def metric(frame, arm, scale):
    f = frame_for(frame, arm)
    outcome = scores(f, scale)
    extreme = f.actual.lt(0) | f.actual.ge(200)
    outcome.update(
        extreme_n=int(extreme.sum()),
        extreme_mae=(f.point[extreme] - f.actual[extreme]).abs().mean(),
        relative_gain_vs_da_pct=100 * (1 - outcome["relative_mae_da"]),
    )
    return outcome


def compare(frame, a, b, cfg):
    left = frame[f"{a}_point"].to_numpy()
    right = frame[f"{b}_point"].to_numpy()
    y = frame.actual.to_numpy()
    valid = np.isfinite(left) & np.isfinite(right)
    left_loss = np.abs(left[valid] - y[valid])
    right_loss = np.abs(right[valid] - y[valid])
    result = paired(
        frame.day.to_numpy()[valid],
        left_loss - right_loss,
        seed=cfg["seed"],
        draws=cfg["bootstrap_draws"],
        days=cfg["bootstrap_days"],
    )
    return {
        "arm": a,
        "comparator": b,
        **result,
        "relative_gain_pct": 100 * (1 - left_loss.mean() / right_loss.mean())
        if right_loss.mean() > 0
        else np.nan,
    }


def group_results(frame, cfg):
    conditions = {name: (frame[f"regime_{i}"] >= 0.55).to_numpy() for i, name in enumerate(RULES)}
    dominant = frame[[f"regime_{i}" for i in range(len(RULES))]].to_numpy().argmax(axis=1)
    for i, name in enumerate(RULES):
        conditions[f"dominant_{name}"] = dominant == i
    conditions.update(
        realized_negative=frame.actual.lt(0).to_numpy(),
        realized_spike=frame.actual.ge(200).to_numpy(),
        realized_large_spread=(frame.actual - frame.auction).abs().ge(100).to_numpy(),
        weak_weather=frame.weather_release.isna().to_numpy(),
        negative_auction=frame.auction.lt(0).to_numpy(),
    )
    contrasts = [
        ("B5", "B4"),
        ("B5", "B0"),
        ("C_relevance", "B5"),
        ("R10_residual", "B5"),
        ("B9", "B7"),
        ("B9", "B0"),
        ("B10", "B0"),
        ("C_fixed_guard", "B0"),
    ]
    output = []
    for name, pick in conditions.items():
        if not pick.any():
            continue
        for a, b in contrasts:
            output.append({"cohort": name, **compare(frame.loc[pick], a, b, cfg)})
    result = pd.DataFrame(output)
    result["holm_p"] = result.groupby(["arm", "comparator"]).p.transform(holm)
    result.to_csv(ROOT / "regime-paired.csv", index=False)
    sensitivity = []
    for level in (0.45, 0.55, 0.65):
        for i, name in enumerate(RULES):
            part = frame[frame[f"regime_{i}"] >= level]
            if len(part):
                sensitivity.append(
                    {"threshold": level, "cohort": name, **compare(part, "B9", "B7", cfg)}
                )
    pd.DataFrame(sensitivity).to_csv(ROOT / "regime-thresholds.csv", index=False)


def correction_diagnostics(frame, frozen):
    y, da, base, retrieved = (
        frame[key].to_numpy() for key in ("actual", "auction", "B4_point", "B5_point")
    )
    realized, predicted = y - da, base - da
    ga = np.abs(y - base) - np.abs(y - retrieved)
    positive = ga > 0
    cor = []
    for field in (
        "nearest",
        "analogue_disagreement",
        "effective_neighbors",
        "historical_months",
        "retrieval_probability",
    ):
        rho, p = spearmanr(frame[field], ga, nan_policy="omit")
        cor.append({"feature": field, "spearman_rho_actual_gain": rho, "p_descriptive": p})
    pd.DataFrame(cor).to_csv(ROOT / "retrieval-confidence.csv", index=False)
    fit = json.loads((ROOT / "risk-guard-lock.json").read_text())["guards"]["C_fixed_guard"]
    x = np.zeros((len(frame), 5))
    x[:, 4] = frame["B4_q0.95"] - frame["B4_q0.05"]
    x[:, 0], x[:, 1] = frame.nearest, frame.analogue_disagreement
    risk = risk_flags(x, fit["thresholds"])
    groups = []
    for name, ids in {
        "all": np.ones(len(frame), dtype=bool),
        "higher_uncertainty_or_weak_memory": risk,
        "other": ~risk,
        "realized_spike": y >= 200,
        "realized_negative": y < 0,
    }.items():
        obs, pred = realized[ids], predicted[ids]
        groups.append(
            {
                "cohort": name,
                "n": int(ids.sum()),
                "mean_spread": obs.mean(),
                "mean_a06_spread": pred.mean(),
                "median_abs_actual_spread": np.median(np.abs(obs)),
                "median_abs_a06_spread": np.median(np.abs(pred)),
                "a06_helps": (np.abs(y[ids] - base[ids]) < np.abs(obs)).mean(),
                "a06_hurts": (np.abs(y[ids] - base[ids]) > np.abs(obs)).mean(),
                "sign_match": (np.sign(obs) == np.sign(pred)).mean(),
                "absolute_spread_overshoot": (np.abs(pred) > np.abs(obs)).mean(),
                "retrieval_gain": ga[ids].mean(),
                "retrieval_wins": positive[ids].mean(),
            }
        )
    pd.DataFrame(groups).to_csv(ROOT / "auction-diagnostics.csv", index=False)
    tops = frame.evidence_fixed.map(lambda v: v[0] if len(v) else -1)
    top_counts = tops.value_counts()
    useful = {
        "auc_relevance_expanded": roc_auc_score(positive, frame.retrieval_probability),
        "brier_relevance_expanded": brier_score_loss(positive, frame.retrieval_probability),
        "validation_threshold": frozen["relevance_threshold"],
        "activation_rate": float(
            frame.retrieval_probability.ge(frozen["relevance_threshold"]).mean()
        ),
        "helps": int(positive.sum()),
        "hurts": int((ga < 0).sum()),
        "ties": int((ga == 0).sum()),
        "nearest_distinct_episodes": int(tops.nunique()),
        "largest_single_nearest_share": float(top_counts.max() / len(frame)),
        "top_ten_nearest_share": float(top_counts.head(10).sum() / len(frame)),
        "median_ess": float(frame.effective_neighbors.median()),
        "median_distinct_months": float(frame.historical_months.median()),
        "feedback_delay_hours_median": float(
            (frame.target_release - frame.issue).dt.total_seconds().median() / 3600
        ),
        "released_context_age_hours_median": float(
            (frame.issue - frame.last_release).dt.total_seconds().median() / 3600
        ),
        "released_outcome_history_age_hours_median": float(
            (frame.issue - frame.last_delivery).dt.total_seconds().median() / 3600
        ),
    }
    json_file(ROOT / "retrieval-diagnostics.json", useful)


def main():
    frozen = json.loads((ROOT / "frozen.json").read_text())
    cfg = yaml.safe_load(CONFIG.read_text())
    frame = pd.read_parquet(ROOT / "dense-forecasts.parquet")
    frame = frame.merge(
        pd.read_parquet(ROOT / "eligibility.parquet")[
            ["delivery", "primary_221", "probe_618", "day", "month", "last_delivery"]
        ],
        on="delivery",
        validate="one_to_one",
    )
    frame = frame.merge(
        pd.read_parquet(ROOT / "guard-forecasts.parquet"), on="delivery", validate="one_to_one"
    )
    qf2 = pd.read_parquet(ROOT / "zero-shot-f2.parquet").rename(
        columns={key: f"B3_F2_{key}" for key in QCOLS}
    )
    qf2["B3_F2_point"] = qf2["B3_F2_q0.5"]
    selected = [
        "delivery",
        "stratified",
        "legacy",
        *(key for key in qf2 if key.startswith("B3_F2")),
    ]
    frame = frame.merge(qf2[selected], on="delivery", how="left", validate="one_to_one")
    price = pd.read_parquet(
        "data/processed/market_panel.parquet", columns=["actual_price", "target_observed_at"]
    )
    scale = (
        price.loc[price.target_observed_at < "2025-01-01", "actual_price"].diff(672).abs().mean()
    )
    samples = {
        "full": np.ones(len(frame), dtype=bool),
        "f2_stratified": frame.stratified.eq(True).to_numpy(),
        "f2_common": frame.B3_F2_point.notna().to_numpy(),
        "primary_221": frame.primary_221.to_numpy(),
        "probe_618": frame.probe_618.to_numpy(),
    }
    metrics, comparisons, coverage = [], [], []
    for sample, sel in samples.items():
        subset = frame.loc[sel]
        arms = [arm for arm in ARMS if subset[f"{arm}_point"].notna().all()]
        for arm in ARMS:
            n = int(subset[f"{arm}_point"].notna().sum())
            coverage.append(
                {
                    "sample": sample,
                    "arm": arm,
                    "eligible": len(subset),
                    "forecasted": n,
                    "coverage_pct": 100 * n / len(subset),
                }
            )
        for arm in arms:
            metrics.append({"sample": sample, "arm": arm, **metric(subset, arm, scale)})
            for opponent in ("B0", "B4", "B5", "B7"):
                if arm != opponent and (sample in ("full", "f2_stratified") or opponent == "B0"):
                    comparisons.append({"sample": sample, **compare(subset, arm, opponent, cfg)})
    table = pd.DataFrame(comparisons)
    table["holm_p"] = table.groupby(["sample", "comparator"]).p.transform(holm)
    table.to_csv(ROOT / "paired.csv", index=False)
    output = pd.DataFrame(metrics)
    output.to_csv(ROOT / "scores.csv", index=False)
    pd.DataFrame(coverage).to_csv(ROOT / "model-coverage.csv", index=False)
    monthly = []
    for month, rows in frame.groupby("month"):
        for arm in ARMS:
            available = rows[rows[f"{arm}_point"].notna()]
            if arm != "B3_F2" and not len(available) == len(rows):
                raise ValueError(f"{arm} lost census coverage")
            monthly.append({"month": month, "arm": arm, **metric(available, arm, scale)})
    pd.DataFrame(monthly).to_csv(ROOT / "monthly-scores.csv", index=False)
    group_results(frame, cfg)
    correction_diagnostics(frame, frozen)
    eligible = json.loads((ROOT / "coverage.json").read_text())
    if len(frame) != eligible["eligible"]:
        raise ValueError("the census evaluation is incomplete")
    evidence = pd.read_parquet(
        "artifacts/phase4/episodes.parquet", columns=["issue", "memory_release", "continuation_end"]
    )
    issue = frame.issue.to_numpy()
    context_start = (frame.last_delivery - pd.Timedelta(minutes=1343 * 15)).to_numpy()
    for column in ("evidence_fixed", "evidence_regime"):
        stored = np.stack(frame[column])
        present = stored >= 0
        source = evidence.memory_release.to_numpy()[stored[present]]
        if not (source <= np.broadcast_to(issue[:, None], stored.shape)[present]).all():
            raise ValueError("future analogue in census results")
        continuation = evidence.continuation_end.to_numpy()[stored[present]]
        if not (
            continuation < np.broadcast_to(context_start[:, None], stored.shape)[present]
        ).all():
            raise ValueError("overlapping analogue in census results")
    json_file(
        ROOT / "verification.json",
        {
            "genuine_available": eligible["genuine_available_2026_local"],
            "evaluated": len(frame),
            "exact_f2_n": int(samples["f2_common"].sum()),
            "core_coverage_pct": 100.0,
            "exploratory_2026": True,
            "stratified_exact_f2_n": int(samples["f2_stratified"].sum()),
            "checked_neighbor_ids": int(
                sum((np.stack(frame[k]) >= 0).sum() for k in ("evidence_fixed", "evidence_regime"))
            ),
        },
    )
    metadata_files = (
        CONFIG,
        ROOT / "frozen.json",
        ROOT / "risk-guard-lock.json",
        ROOT / "dense-months/run.json",
        Path("artifacts/phase5/frozen.json"),
        Path("artifacts/phase4/frozen.json"),
    )
    json_file(
        ROOT / "phase5b-baseline.json",
        {
            "primary_comparison": "B0",
            "primary_point": "issue-visible day-ahead price",
            "primary_intervals": "empirical quantiles of up to 180 released Phase 5 auction errors",
            "locked_numerical_challenger": "B8",
            "locked_analogue_comparison": ["B5", "B4"],
            "validation_only_minimal_candidate": frozen["validation_minimal_candidate"],
            "prospective_year": 2027,
            "data_scope": "DE-LU quarter-hour ID-AEP, 60 min",
            "lock_scope": "Forecast baseline; no text model trained",
            "source_hashes": {
                str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in metadata_files
            },
        },
    )
    print(
        output.query("sample == 'full'")[["arm", "n", "mae", "wis"]]
        .sort_values("mae")
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
