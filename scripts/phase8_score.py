"""Maturity-aware monitoring and locked paired inference for Phase 8."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from phase5a_evaluate import paired
from phase8_identity import LOCK, PARENT, ROOT, settings

from energy_tsfm_r.evaluation.phase2 import QCOLS, holm, scores
from energy_tsfm_r.prospective.ledger import (
    HOUR,
    QUARTER,
    Facts,
    Issues,
    connection,
    iso,
    now,
    release_clock,
    utc,
)


def scoring_rows(ledger, outcomes, cutoff):
    with connection(ledger.path) as db:
        rows = db.execute(
            """SELECT issue, delivery,
                json_extract(payload,'$.auction') AS auction,
                json_extract(payload,'$.regimes') AS regimes,
                json_extract(payload,'$.news_events') AS events,
                arm.key AS arm, json_extract(arm.value,'$.point') AS point,
                json_extract(arm.value,'$.quantiles') AS quantiles,
                json_extract(arm.value,'$.seconds') AS seconds,
                json_extract(arm.value,'$.status') AS branch_status
               FROM issues, json_each(issues.payload, '$.forecasts') AS arm
               WHERE issues.mode=? AND recorded<=? AND issues.status='issued'""",
            (ledger.mode, iso(cutoff)),
        ).fetchall()
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame([dict(row) for row in rows])
    start, stop = utc(frame.delivery.min()), utc(frame.delivery.max()) + QUARTER
    labels = outcomes.visible(cutoff, start, stop, variable="idaep")
    # Use the first mature receipt; preserve later revisions in the outcome database.
    by_delivery = {}
    for ref, row in sorted(labels, key=lambda x: (x[1].available, x[1].acquired)):
        by_delivery.setdefault(row.valid_from, (row.value, ref))
    frame["actual"] = frame.delivery.map({key: value for key, (value, _) in by_delivery.items()})
    frame["label_ref"] = frame.delivery.map({key: ref for key, (_, ref) in by_delivery.items()})
    frame["day"] = pd.to_datetime(frame.issue, utc=True).dt.floor("D").dt.tz_localize(None)
    frame["regimes"] = frame.regimes.map(lambda value: json.loads(value or "[]"))
    frame["events"] = frame.events.map(lambda value: json.loads(value or "[]"))
    quantiles = [json.loads(value) if value else [None] * 7 for value in frame.quantiles]
    frame[QCOLS] = pd.DataFrame(quantiles, columns=QCOLS, dtype=float)
    return frame


def eligible_pair(frame, arm, base, *, active=False):
    keys = ["issue", "point", "actual", "day", "branch_status", "events"]
    a = frame.loc[frame.arm.eq(arm), keys]
    if active:
        a = a[a.branch_status.eq("ok")]
    b = frame.loc[frame.arm.eq(base), ["issue", "point"]]
    matched = a.merge(b, on="issue", validate="one_to_one", suffixes=("", "_ref"))
    matched = matched.dropna(subset=["point", "point_ref", "actual"]).copy()
    matched["delta"] = abs(matched.point - matched.actual) - abs(matched.point_ref - matched.actual)
    return matched


def leave_one_event_out(matched):
    event_names = sorted({event for group in matched.events for event in group})
    records = []
    for event in event_names:
        rest = matched[~matched.events.map(lambda names, event=event: event in names)]
        records.append(
            {
                "excluded_event": event,
                "matched_issues": len(rest),
                "change_mae": float(rest.delta.mean()) if len(rest) else None,
            }
        )
    return records


def score(frame, cfg, *, infer):
    if frame.empty:
        return [], [], []
    metrics, comparisons, influence = [], [], []
    frozen = json.loads(PARENT.read_text(encoding="utf-8"))["primary_contrasts"]
    hypotheses = [
        ("legacy_numerical", *frozen[0]),
        *(("legacy_text", *pair) for pair in frozen[1:]),
        ("phase8_compact", *cfg["text"]["primary"]),
        ("exploratory", "B8", "DA"),
        ("exploratory", "T2", "T1"),
        ("exploratory", "T3", "T2"),
        ("exploratory", "T4", "T2"),
        ("exploratory", "T5", "T2"),
        ("exploratory_news", "T6", "T1"),
        ("exploratory_news", "B5_plus_news", "B5"),
        ("exploratory", "T7", "T8"),
        ("exploratory", "T1_paraphrase", "T1"),
    ]
    for regime in ("all", "negative_auction", "wind_revision", "solar_revision"):
        block = (
            frame
            if regime == "all"
            else frame[frame.regimes.map(lambda tags, regime=regime: regime in tags)]
        )
        for arm, part in block.groupby("arm"):
            sample = part.dropna(subset=["point", "actual"])
            high_mask = sample.actual.ge(cfg["inference"]["high_price_eur_mwh"])
            low_mask = sample.actual.lt(0)
            with np.errstate(divide="ignore", invalid="ignore"):
                point_scores = scores(sample, np.nan) if len(sample) else {}
            metrics.append(
                {
                    "regime": regime,
                    "arm": arm,
                    "eligible_issues": len(part),
                    "coverage": float(part.point.notna().mean()),
                    "active": int(part.branch_status.eq("ok").sum()),
                    "abstained": int(part.branch_status.eq("abstained").sum()),
                    "mean_native_allocated_seconds": float(part.seconds.mean()),
                    "matured_scored": len(sample),
                    **point_scores,
                    "negative_n": int(low_mask.sum()),
                    "high_n": int(high_mask.sum()),
                    "high_mae": float(
                        abs(sample.point[high_mask] - sample.actual[high_mask]).mean()
                    ),
                }
            )
        for family, arm, base in hypotheses:
            for identity, active in (("matched", False), ("active", True)):
                if active and (
                    not family.startswith(("legacy_text", "phase8", "exploratory_news"))
                ):
                    continue
                matched = eligible_pair(block, arm, base, active=active)
                if matched.empty:
                    continue
                record = {
                    "regime": regime,
                    "cohort": identity,
                    "family": family,
                    "arm": arm,
                    "reference": base,
                    "n": len(matched),
                    "days": matched.day.nunique(),
                    "delta_mae": float(matched.delta.mean()),
                }
                if arm == "T1_paraphrase":
                    record["mean_absolute_point_shift"] = float(
                        abs(matched.point - matched.point_ref).mean()
                    )
                if infer and matched.day.nunique() >= 2:
                    options = cfg["inference"]
                    record.update(
                        paired(
                            matched.day,
                            matched.delta.to_numpy(),
                            seed=options["seed"],
                            draws=options["bootstrap_draws"],
                            days=options["bootstrap_blocks_days"],
                        )
                    )
                comparisons.append(record)
                if regime == "all" and identity == "matched" and family == "exploratory_news":
                    influence.extend(
                        {"arm": arm, "reference": base, **row}
                        for row in leave_one_event_out(matched)
                    )
    if infer and comparisons:
        df = pd.DataFrame(comparisons)
        if "p" in df:
            selected = (
                df.regime.eq("all")
                & df.cohort.eq("matched")
                & df.family.isin(["legacy_numerical", "legacy_text", "phase8_compact"])
            )
            df["holm_p"] = df.loc[selected].groupby("family").p.transform(holm)
        comparisons = df.to_dict("records")
    return metrics, comparisons, influence


def clean(value):
    if isinstance(value, dict):
        return {key: clean(child) for key, child in value.items()}
    if isinstance(value, list):
        return [clean(child) for child in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def monitor(ledger, outcomes, cutoff, cfg, *, full=False):
    last_delivery = utc(cfg["issue_end"]) + HOUR - QUARTER
    expected = (utc(cfg["issue_end"]) - utc(cfg["issue_start"])) // QUARTER
    if full:
        with connection(ledger.path) as db:
            count = db.execute("SELECT COUNT(*) FROM issues WHERE mode='live'").fetchone()[0]
        if count != expected:
            raise ValueError("Confirmatory results require a complete issue disposition ledger")
    if full and (
        ledger.mode != "live"
        or cutoff < release_clock(last_delivery)
        or ledger.last() != utc(cfg["issue_end"]) - QUARTER
    ):
        raise ValueError(
            "Confirmatory results require the complete registered period and mature clock"
        )
    frame = scoring_rows(ledger, outcomes, cutoff)
    metrics, paired_results, influence = score(frame, cfg, infer=full or ledger.mode == "dry")
    return clean(
        {
            "mode": ledger.mode,
            "status": "confirmatory_full_period"
            if full
            else ("engineering_only" if ledger.mode == "dry" else "preliminary_monitoring"),
            "as_of": iso(cutoff),
            "metrics": metrics,
            "comparisons": paired_results,
            "leave_one_event_out": influence,
            "matured_products": 0
            if frame.empty
            else int(frame[frame.actual.notna()].issue.nunique()),
        }
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "live")
    parser.add_argument("--full-period", action="store_true")
    parser.add_argument("--as-of", type=utc)
    args = parser.parse_args()
    clock = args.as_of or now()
    if clock > now():
        parser.error("Live monitoring cannot advance the real clock")
    cfg = settings()
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    ledger = Issues(args.root, cfg, lock["implementation_identity"], "live")
    outcomes = Facts(args.root, "live", outcomes=True)
    print(json.dumps(monitor(ledger, outcomes, clock, cfg, full=args.full_period), indent=2))
