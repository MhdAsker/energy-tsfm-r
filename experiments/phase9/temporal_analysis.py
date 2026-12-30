"""Use only source-declared delivery windows, with no outcome-based selection."""

import numpy as np
import pandas as pd
from phase7_score import score


def segments(rows, windows):
    result = pd.Series("day_only", index=rows.index)
    for window in windows.itertuples():
        case = rows.case_id.eq(window.case_id)
        when = rows.delivery_start_utc
        inside = when.ge(window.exact_effective_start_utc) & when.lt(window.exact_effective_end_utc)
        result.loc[case & when.lt(window.exact_effective_start_utc)] = "pre"
        result.loc[case & inside] = "event"
        result.loc[case & when.ge(window.exact_effective_end_utc)] = "post"
    return result


def metric(frame, high):
    out = score(frame, high)
    ordered = frame.sort_values(["case_id", "delivery_start_utc"])
    gap = ordered.groupby("case_id").delivery_start_utc.diff()
    consecutive = gap.eq(pd.Timedelta(minutes=15))
    change = ordered.groupby("case_id")[["point", "actual"]].diff()
    errors = (change.point - change.actual)[consecutive]
    return {
        **out,
        "ramps": len(errors),
        "ramp_mae": errors.abs().mean(),
        "ramp_rmse": np.sqrt((errors**2).mean()),
    }


def evaluate(scored, study):
    track = scored[scored.segment.ne("day_only")]
    reference = track[track.strategy.eq("B02")][["forecast_id", "point"]]
    joined = track.merge(reference, on="forecast_id", suffixes=("", "_ref"))
    joined["shift"] = joined.point - joined.point_ref
    joined["loss_delta"] = (joined.point - joined.actual).abs() - (
        joined.point_ref - joined.actual
    ).abs()
    records = []
    for (mode, case, arm), frame in joined.groupby(["mode", "case_id", "strategy"]):
        batches = [*frame.groupby("segment"), ("outside_event", frame[frame.segment.ne("event")])]
        for segment, g in batches:
            if g.empty:
                continue
            records.append(
                {
                    "mode": mode,
                    "case": case,
                    "strategy": arm,
                    "segment": segment,
                    "n": len(g),
                    "days": 1,
                    "active_products": int(g.status.eq("active").sum()),
                    "abstained_products": int(g.status.eq("abstained").sum()),
                    "mean_shift": g["shift"].mean(),
                    "mean_absolute_shift": g["shift"].abs().mean(),
                    "max_absolute_shift": g["shift"].abs().max(),
                    "delta_mae_vs_native": g.loss_delta.mean(),
                    **metric(g, study.cfg["high_price"]),
                }
            )
    return pd.DataFrame(records)
