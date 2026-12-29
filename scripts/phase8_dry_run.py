"""Verify Phase 8 with pre-2027 fixtures, model parity and native perturbations."""

import argparse
import json
from datetime import timedelta
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from chronos.chronos3.text import Statement
from phase8_identity import ROOT, settings, verified
from phase8_models import PANEL, Runner
from phase8_score import monitor
from run_phase8 import stores
from threadpoolctl import threadpool_limits

from energy_tsfm_r.prospective.ledger import (
    HOUR,
    QUARTER,
    Issues,
    fingerprint,
    floor_quarter,
    iso,
    now,
    release_clock,
    utc,
)
from energy_tsfm_r.prospective.sources import FIELDS, observation

ISSUES = (
    "2026-01-09T08:00:00Z",
    "2026-01-09T08:15:00Z",
    "2026-01-09T08:30:00Z",
    "2026-06-25T10:00:00Z",
    "2026-06-25T10:15:00Z",
    "2026-06-25T10:30:00Z",
    "2026-10-24T11:00:00Z",
    "2026-10-24T11:15:00Z",
    "2026-10-24T11:30:00Z",
)


def historical_weather(evidence):
    p = Path("data/processed/weather_runs.parquet")
    weather = pd.read_parquet(p)
    if not weather.initialization_time.dt.year.lt(2027).all():
        raise ValueError("Dry weather input must be pre-2027")
    dates = pd.DatetimeIndex(ISSUES).normalize().unique()
    wanted = np.zeros(len(weather), dtype=bool)
    for day in dates:
        wanted |= weather.valid_hour.between(day - pd.Timedelta(days=1), day + pd.Timedelta(days=2))
    for at, group in weather[wanted].groupby("available_at"):
        stamp = utc(at)
        url = "https://open-meteo.com/en/docs/single-runs-api"
        raw = group.to_json(orient="records", date_format="iso").encode()
        receipt = fingerprint(raw)
        facts = []
        for row in group.itertuples():
            for name, unit in FIELDS.items():
                value = getattr(row, name)
                if pd.notna(value):
                    facts.append(
                        observation(
                            "ifs",
                            f"{row.location}:{name}:{iso(row.initialization_time)}:{iso(row.valid_hour)}",
                            name,
                            "forecast",
                            row.location,
                            row.valid_hour,
                            row.valid_hour + HOUR,
                            stamp,
                            url,
                            receipt,
                            value=float(value),
                            unit=unit,
                            initialized=iso(row.initialization_time),
                            status="engineering",
                            uncertainty="engineering archive vintage",
                        )
                    )
        evidence.record("ifs", stamp, url, "engineering", 0, raw, facts)


def historical_labels(outcomes, deliveries):
    panel = pd.read_parquet(PANEL, columns=["delivery_start", "actual_price"])
    url = "https://www.netztransparenz.de/de-de/Regelenergie/Ausgleichsenergiepreis/Index-Ausgleichsenergiepreis"
    for row in panel[panel.delivery_start.isin(deliveries)].itertuples():
        release = release_clock(row.delivery_start)
        raw = f"engineering,{iso(row.delivery_start)},{row.actual_price}".encode()
        digest = fingerprint(raw)
        fact = observation(
            "idaep",
            iso(row.delivery_start),
            "idaep",
            "observation",
            "DE-LU",
            row.delivery_start,
            row.delivery_start + QUARTER,
            release,
            url,
            digest,
            value=float(row.actual_price),
            unit="EUR/MWh",
            status="engineering",
        )
        outcomes.record("idaep", release, url, "engineering", 0, raw, [fact])


def diagnostic(runner, output):
    panel = Path("artifacts/phase7/materialized")
    if not panel.is_dir():
        return []
    features = pd.read_parquet(panel / "forecast_features.parquet")
    history = pd.read_parquet(panel / "released_history_contexts.parquet")
    picks = features[features.spread_forecast_eligible & features.local_hour.eq(13)]
    picks = picks[picks.case_id.isin(["E01", "E04", "E09"])].drop_duplicates("case_id")
    rows = []
    for item in picks.itertuples():
        h = history[history.context_id.eq(item.context_id)].sort_values("delivery_start")
        window, step = h.context_spread_eur_mwh.to_numpy(np.float32), item.native_zero_based_offset
        text = "Forecast 100 m wind is 6 m/s at the northern site."
        localized = ((step, step + 3),)
        variants = {
            "no_text": (),
            "neutral": (Statement(text, "waypoint", "target"),),
            "numeric_change": (Statement(text.replace("6 m/s", "16 m/s"), "waypoint", "target"),),
            "wording": (
                Statement(
                    "At the northern site, 100 m winds are forecast at 6 m/s.", "waypoint", "target"
                ),
            ),
            "repeat": (Statement(f"{text} {text}", "waypoint", "target"),),
            "semantic_placebo": (
                Statement("The container holds 6 generic objects.", "waypoint", "target"),
            ),
            "located_waypoint": (Statement(text, "waypoint", "target", localized),),
            "located_mean_trend": (Statement(text, "mean_trend", "target", localized),),
            "earlier": (Statement(text, "waypoint", "target", ((step - 8, step - 5),)),),
            "hypothetical_up": (
                Statement("The target is expected to rise.", "level_shift", "target", localized),
            ),
            "hypothetical_down": (
                Statement("The target is expected to fall.", "level_shift", "target", localized),
            ),
        }
        forecasts, _, _ = runner.native_path(item.latest_observable_target_utc, window, variants)
        base = forecasts["neutral"][step, 3]
        for arm, path in forecasts.items():
            rows.append(
                {
                    "strategy": arm,
                    "shift": float(path[step, 3] - base),
                    "off_target_abs_shift": float(
                        abs(path[step - 8, 3] - forecasts["neutral"][step - 8, 3])
                    ),
                }
            )
    table = (
        pd.DataFrame(rows)
        .groupby("strategy")
        .agg(
            fixtures=("shift", "size"),
            mean_shift=("shift", "mean"),
            mean_abs_shift=("shift", lambda x: x.abs().mean()),
            mean_off_target_abs_shift=("off_target_abs_shift", "mean"),
        )
        .reset_index()
    )
    table.to_csv(
        output / "native-diagnostics.csv", index=False, lineterminator="\n", float_format="%.8g"
    )
    return table.strategy.to_list()


def receipt_smoke(runner):
    seen_sources, seen_targets = stores(ROOT / "live", "live")
    cutoff = min(floor_quarter(now()), utc("2026-12-31T22:45:00Z"))
    observed = floor_quarter(cutoff - QUARTER)
    original = runner.sources, runner.outcomes, runner.engineering
    try:
        runner.sources, runner.outcomes, runner.engineering = seen_sources, seen_targets, False
        begun = perf_counter()
        forecast, reason = runner.paths(observed, observed + HOUR)
        if not forecast:
            return {"status": "ineligible", "reason": reason, "clock": iso(observed)}
        return {
            "status": "engineering_only",
            "clock": iso(observed),
            "elapsed_seconds": perf_counter() - begun,
            "branches": {k: v["status"] for k, v in forecast["forecasts"].items()},
            "issue_weather_fields": len(forecast["observatory"]["latest_weather"]),
            "matured_history_quarters": next(
                (r["quarters"] for r in forecast["inputs"] if r["source"] == "ID-AEP context"), 0
            ),
        }
    finally:
        runner.sources, runner.outcomes, runner.engineering = original


def main(root, *, run_diagnostics, run_receipt_smoke):
    cfg = settings()
    lock = verified(cfg, dry=True)
    evidence, outcomes = stores(root, "dry")
    ledger = Issues(root, cfg, lock["implementation_identity"], "dry")
    historical_weather(evidence)
    runner = Runner(cfg, lock["manifest"], evidence, outcomes, engineering=True)
    timings, prewarm, progress = [], [], {}
    for issue in map(utc, ISSUES):
        preparatory = perf_counter()
        if runner.prewarm(issue + HOUR, issue):
            duration = perf_counter() - preparatory
            prewarm.append(duration)
            print(f"Prepared daily text for {iso(issue)} in {duration:.1f} s", flush=True)
        begun = perf_counter()
        body, reason = runner.paths(issue, issue + HOUR, engineering_panel=True)
        if not body:
            raise ValueError(f"Engineering fixture incomplete: {reason}")
        ledger.append(issue, "issued", body, dry_clock=issue + timedelta(seconds=1))
        timings.append(perf_counter() - begun)
        progress[iso(issue)] = body
        print(
            f"Engineering issue {iso(issue)} persisted with {len(body['forecasts'])} arms",
            flush=True,
        )
    cutoff = max(map(utc, ISSUES))
    assert monitor(ledger, outcomes, cutoff, cfg)["matured_products"] == 0
    deliveries = [utc(issue) + HOUR for issue in ISSUES]
    historical_labels(outcomes, deliveries)
    maturity = max(map(release_clock, deliveries))
    persisted = ledger.read(maturity)
    assert len(persisted) == len(ISSUES) and monitor(ledger, outcomes, maturity, cfg)[
        "matured_products"
    ] == len(ISSUES)
    assert (
        monitor(ledger, outcomes, release_clock(deliveries[0]) - timedelta(seconds=1), cfg)[
            "matured_products"
        ]
        == 0
    )
    assert not ledger.append(
        utc(ISSUES[0]),
        "issued",
        progress[iso(ISSUES[0])],
        dry_clock=utc(ISSUES[0]) + timedelta(seconds=1),
    )
    array = pd.read_parquet(
        "artifacts/phase5a/dense-forecasts.parquet",
        columns=["issue", "B4_point", "B5_point", "B8_point"],
    ).set_index("issue")
    gap = {}
    for arm, column in (("A06", "B4_point"), ("B5", "B5_point"), ("B8", "B8_point")):
        gap[arm] = max(
            abs(row["payload"]["forecasts"][arm]["point"] - array.loc[row["issue"], column])
            for row in persisted
        )
    if max(gap.values()) >= 0.001:
        raise ValueError(f"Frozen benchmark parity failed: {gap}")
    output = Path("results/phase8")
    output.mkdir(parents=True, exist_ok=True)
    diagnostics = diagnostic(runner, output) if run_diagnostics else []
    report = {
        "mode": "pre_2027_engineering",
        "issues": len(persisted),
        "prospective_issues": 0,
        "prospective_outcomes_read": 0,
        "maturity_checks_passed": True,
        "restart_duplicate_rejected": True,
        "digest_chain_verified": bool(ledger.verify()),
        "max_issue_compute_seconds": max(timings),
        "median_issue_compute_seconds": float(np.median(timings)),
        "daily_prewarm_seconds": prewarm,
        "native_diagnostics": diagnostics,
        "max_absolute_point_parity_eur_mwh": gap,
        "active_branches": {
            arm: sum(row["payload"]["forecasts"][arm]["status"] == "ok" for row in persisted)
            for arm in cfg["arms"]
        },
    }
    if run_receipt_smoke:
        report["current_receipt_smoke"] = receipt_smoke(runner)
    (output / "engineering.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "dry")
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument("--receipt-smoke", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        main(
            args.root,
            run_diagnostics=args.diagnostics,
            run_receipt_smoke=args.receipt_smoke,
        )
