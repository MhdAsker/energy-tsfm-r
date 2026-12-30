"""Matched briefing perturbations and audit of the actual native interface."""

import hashlib
import json

import numpy as np
import pandas as pd
from chronos.chronos3.text import ItemTranslation, Statement
from chronos.chronos3.text.encoding import _build_item_text
from phase7_inputs import save
from phase7_score import paired_days


def compiled_digest(row):
    if not json.loads(row.model_statement):
        return "no_text"
    parts = tuple(Statement(**s) for s in json.loads(row.model_statement))
    item = _build_item_text(
        ItemTranslation(row.last_target.tz_localize(None), parts),
        columns=["target"],
        n_targets=1,
        context_length=288,
        prediction_length=row.horizon,
    )
    h = hashlib.sha256()
    h.update(json.dumps([item.texts, item.tags, item.scale_hints], ensure_ascii=False).encode())
    for values in (item.position_rows, item.floor, item.ceiling):
        h.update(values.tobytes())
    return h.hexdigest()


def interface_audit(study):
    ledger = pd.read_parquet(study.root / "prompt-ledger.parquet")
    ledger["compiled_sha256"] = [compiled_digest(row) for row in ledger.itertuples()]
    save(ledger, study.root / "compiled-interfaces.parquet")
    pairs = [
        ("T01_both", "T02_both"),
        ("T08_both", "T02_both"),
        ("T04_both", "T02_both"),
        ("P_order", "T02_both"),
        ("P_number", "T02_both"),
        ("P_technical", "T02_both"),
        ("D_located", "D_unlocated"),
    ]
    records = []
    for (_, mode), frame in ledger.groupby(["status", "mode"]):
        for left, right in pairs:
            a = frame[frame.strategy.eq(left) & frame.status.eq("active")]
            b = frame[frame.strategy.eq(right) & frame.status.eq("active")]
            matched = a.merge(b, on="group", suffixes=("_x", "_y"))
            if len(matched):
                same = matched.compiled_sha256_x.eq(matched.compiled_sha256_y)
                distinct = matched.text_x.ne(matched.text_y)
                records.append(
                    {
                        "mode": mode,
                        "strategy": left,
                        "reference": right,
                        "contexts": len(matched),
                        "identical_compiled": int(same.sum()),
                        "distinct_text_collapsed": int((same & distinct).sum()),
                        "identical_facts": int(matched.fact_ids_x.eq(matched.fact_ids_y).sum()),
                    }
                )
    return pd.DataFrame(records)


def sensitivity(rows, study):
    refs = rows[rows.strategy.eq("T02_both")][["forecast_id", "point"]]
    stress = rows[rows.strategy.str.startswith(("P_", "D_")) & rows.status.eq("active")]
    variants = pd.concat([stress, rows[rows.strategy.isin(["T01_both", "T08_both"])]])
    matched = variants.merge(refs, on="forecast_id", suffixes=("", "_ref"))
    data = []
    for (mode, strategy), frame in matched.groupby(["mode", "strategy"]):
        for case, batch in [("all", frame), *frame.groupby("case_id")]:
            p, b, y = batch.point, batch.point_ref, batch.actual
            shift = p - b
            sign = 1 if strategy.endswith("_up") else -1 if strategy.endswith("_down") else 0
            data.append(
                {
                    "mode": mode,
                    "strategy": strategy,
                    "case": case,
                    "reference": "T02_both",
                    "mean_shift": shift.mean(),
                    "shift_abs_mean": shift.abs().mean(),
                    "shift_abs_p95": shift.abs().quantile(0.95),
                    "shift_abs_max": shift.abs().max(),
                    "share_up": shift.gt(0).mean(),
                    "share_down": shift.lt(0).mean(),
                    "direction_compliance": np.sign(shift).eq(sign).mean() if sign else np.nan,
                    **paired_days((p - y).abs() - (b - y).abs(), batch.case_id, study.cfg),
                }
            )
    for mode, frame in rows.groupby("mode"):
        equivalent = [
            "T01_both",
            "T02_both",
            "T08_both",
            "P_order",
            "P_structure",
            "P_number",
            "P_technical",
            "P_length",
        ]
        subset = frame[frame.strategy.isin(equivalent)]
        pivot = subset.pivot(index=["case_id", "forecast_id"], columns="strategy", values="point")
        for case, block in [("all", pivot), *pivot.groupby(level=0)]:
            deviation = block.std(axis=1, ddof=0)
            data.append(
                {
                    "mode": mode,
                    "strategy": "equivalent_format_dispersion",
                    "case": case,
                    "n": len(block),
                    "days": block.index.get_level_values(0).nunique(),
                    "within_product_mean_sd": deviation.mean(),
                    "within_product_p95_sd": deviation.quantile(0.95),
                    "max_variant_range": (block.max(axis=1) - block.min(axis=1)).max(),
                }
            )
    return pd.DataFrame(data)
