"""Loopback-only ECS-10 replay and offline native narrative sandbox."""

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pandas as pd
from phase6_native import NativeEngine, settings
from phase7_forecast import DIAGNOSTICS, run_native, statement
from phase7_inputs import CATEGORIES, CORE, MODES, ROOT, StudyInputs, digest
from phase7_score import MAIN

from energy_tsfm_r.evaluation.phase2 import QCOLS

HTML = Path("dashboard/phase7.html")
DISPLAY = (
    *MAIN,
    "weather_archive",
    "weather_news_archive",
    *(f"news_{category}" for category in CATEGORIES),
    *(arm for arm in CORE if arm in DIAGNOSTICS),
)


def records(frame):
    return json.loads(frame.to_json(orient="records", date_format="iso"))


class Replay:
    def __init__(self, inputs):
        self.inputs = inputs
        self.f = inputs.features
        path = inputs.root / "forecasts-finalized.parquet"
        lock = json.loads((inputs.root / "forecast-lock.json").read_text())
        if digest(path) != lock["sha256"]:
            raise ValueError("Finalized forecast file failed its integrity check")
        self.forecasts = pd.read_parquet(path)
        self.neighbors = pd.read_parquet(inputs.root / "retrieval/neighbor-ledger.parquet")
        self.engine = None
        self.model_lock = threading.Lock()

    def clock(self, value):
        clock = pd.Timestamp(value)
        if pd.isna(clock) or clock.tzinfo is None or clock.year != 2026:
            raise ValueError("Replay clock must be an explicit, timezone-aware 2026 timestamp")
        return clock.tz_convert("UTC")

    def forecast_features(self, case, mode, cutoff):
        if case not in self.inputs.cases.index or mode not in MODES:
            raise ValueError("Unknown event or forecast clock")
        return self.f[
            self.f.case_id.eq(case)
            & self.f["mode"].eq(mode)
            & self.f.forecast_issue_time_utc.le(cutoff)
        ].copy()

    def catalogue(self):
        cases = self.inputs.cases.reset_index()
        return {
            "cases": records(
                cases[
                    [
                        "case_id",
                        "title",
                        "event_type",
                        "delivery_day_berlin",
                        "issue_time_utc",
                        "delivery_start_utc",
                        "delivery_end_utc",
                    ]
                ]
            ),
            "strategies": [s for s in DISPLAY if s in self.forecasts.strategy.values],
            "modes": MODES,
        }

    def replay(self, case, mode, at):
        cutoff = self.clock(at)
        features = self.forecast_features(case, mode, cutoff)
        case_info = self.inputs.cases.loc[case]
        frozen = min(cutoff, case_info.issue_time_utc)
        evidence = self.inputs.sources.reset_index()
        evidence = evidence[
            evidence.case_id.eq(case)
            & evidence.reconstructed_arm
            & evidence.available_at_utc.le(frozen)
        ]
        facts = self.inputs.fact_set(case)
        facts = facts[facts.available_at_utc.le(frozen)]
        f = features[
            [
                "forecast_id",
                "product_id",
                "case_id",
                "local_hour",
                "local_minute",
                "delivery_start_utc",
                "forecast_issue_time_utc",
                "day_ahead_price_eur_mwh",
                "day_ahead_available_at_utc",
            ]
        ]
        forecasts = self.forecasts[self.forecasts.strategy.isin(DISPLAY)].merge(f, on="forecast_id")
        weather = self.inputs.weather[self.inputs.weather.forecast_id.isin(f.forecast_id)]
        weather_columns = [
            "forecast_id",
            "site",
            "weather_valid_hour_utc",
            "weather_initialized_at",
            "weather_available_at",
            "prior_weather_initialized_at",
            "prior_weather_available_at",
            "revision_wind_speed_ms",
            "revision_temperature_c",
            "revision_shortwave_radiation_wm2",
            "revision_cloud_cover_pct",
        ]
        neighbors = self.neighbors[
            self.neighbors.case_id.eq(case)
            & self.neighbors["mode"].eq(mode)
            & self.neighbors.selection_issue.le(cutoff)
        ]
        # Outcome access is isolated from live inference and filtered before serialization.
        labels = pd.read_parquet(
            self.inputs.root / "materialized/evaluation_labels_ONLY.parquet",
            filters=[("target_observed_at_utc", "<=", cutoff)],
        )
        visible = labels[labels.case_id.eq(case)]
        late_auction = pd.read_parquet(
            self.inputs.root / "materialized/evaluation_labels_ONLY.parquet",
            columns=[
                "case_id",
                "product_id",
                "delivery_start",
                "reference_day_ahead_eur_mwh",
                "reference_da_available_at_utc",
            ],
            filters=[("reference_da_available_at_utc", "<=", cutoff), ("case_id", "=", case)],
        )
        late_auction = late_auction[
            ~late_auction.product_id.isin(f.loc[f.day_ahead_price_eur_mwh.notna(), "product_id"])
        ]
        known = labels[["product_id", "actual_idaep_eur_mwh"]]
        scored = forecasts.merge(known, on="product_id")
        scored["error"] = (scored.point - scored.actual_idaep_eur_mwh).abs()
        hourly = (
            scored.groupby(["strategy", "local_hour"]).error.agg(["mean", "size"]).reset_index()
        )
        issued = self.f[self.f["mode"].eq(mode) & self.f.forecast_issue_time_utc.le(cutoff)]
        heat = (
            self.forecasts[self.forecasts.strategy.isin(DISPLAY)]
            .merge(issued[["forecast_id", "product_id", "case_id"]], on="forecast_id")
            .merge(known, on="product_id")
        )
        heat["error"] = (heat.point - heat.actual_idaep_eur_mwh).abs()
        heat = heat.groupby(["case_id", "strategy"]).error.agg(["mean", "size"]).reset_index()
        return {
            "case": case,
            "mode": mode,
            "at": cutoff.isoformat(),
            "forecast": records(
                forecasts[
                    [
                        "forecast_id",
                        "strategy",
                        "delivery_start_utc",
                        "point",
                        QCOLS[0],
                        QCOLS[-1],
                    ]
                ]
            ),
            "auction": records(
                f[f.day_ahead_price_eur_mwh.notna()].drop_duplicates("product_id")[
                    [
                        "delivery_start_utc",
                        "day_ahead_price_eur_mwh",
                        "day_ahead_available_at_utc",
                    ]
                ]
            ),
            "later_auction": records(late_auction),
            "outcomes": records(
                visible[
                    [
                        "delivery_start",
                        "actual_idaep_eur_mwh",
                        "target_observed_at_utc",
                    ]
                ]
            ),
            "sources": records(
                evidence[
                    [
                        "source",
                        "title",
                        "source_url",
                        "source_publication_time_utc",
                        "last_displayed_modification_utc",
                        "available_at_utc",
                        "availability_tier",
                        "historical_version_independently_verified",
                        "summary_paraphrase",
                    ]
                ]
            ),
            "facts": records(
                facts[
                    [
                        "fact_id",
                        "source_id",
                        "category",
                        "variable",
                        "evidence_role",
                        "value",
                        "unit",
                        "reported_scope",
                        "available_at_utc",
                        "note",
                    ]
                ]
            ),
            "weather": records(weather[weather_columns]),
            "neighbors": records(
                neighbors[
                    [
                        "analogue_block",
                        "rank",
                        "delivery",
                        "release",
                        "selection_issue",
                        "weight",
                        "distance",
                    ]
                ]
            ),
            "hourly": records(hourly),
            "heatmap": records(heat),
            "narrative": self.inputs.narrative(case, "factual")
            if cutoff >= (case_info.issue_time_utc)
            else "",
        }

    def scenario(self, case, mode, at, narrative):
        cutoff = self.clock(at)
        if not isinstance(narrative, str) or not 1 <= len(narrative.strip()) <= 5000:
            raise ValueError("Provide 1 to 5,000 characters for the experimental narrative")
        f = self.forecast_features(case, mode, cutoff)
        if f.empty:
            raise ValueError("No forecasts had been issued by that replay time")
        key = ["latest_observable_target_utc", "spread_forecast_eligible"]
        groups = [(rows, statement(narrative)) for _, rows in f.groupby(key, sort=False)]
        ordered = pd.concat([rows for rows, _ in groups], ignore_index=True)
        with self.model_lock:
            if self.engine is None:
                self.engine = NativeEngine(settings())
            output = run_native(self.engine, self.inputs, groups)
        return records(
            output.merge(
                ordered[["forecast_id", "delivery_start_utc"]],
                on="forecast_id",
                validate="one_to_one",
            )[["delivery_start_utc", "point", QCOLS[0], QCOLS[-1]]]
        )


def handler(replay):
    class Handler(BaseHTTPRequestHandler):
        def finish_response(self, payload, media="application/json", status=200):
            body = json.dumps(payload).encode() if media == "application/json" else payload
            self.send_response(status)
            self.send_header("Content-Type", media)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            req = urlsplit(self.path)
            try:
                if req.path == "/":
                    self.finish_response(HTML.read_bytes(), "text/html; charset=utf-8")
                elif req.path == "/api/catalogue":
                    self.finish_response(replay.catalogue())
                elif req.path == "/api/replay":
                    q = parse_qs(req.query)
                    self.finish_response(replay.replay(q["case"][0], q["mode"][0], q["at"][0]))
                else:
                    self.finish_response({"error": "Unknown route"}, status=404)
            except (KeyError, TypeError, ValueError) as e:
                self.finish_response({"error": str(e)}, status=422)

        def do_POST(self):
            if (
                self.path != "/api/scenario"
                or self.headers.get_content_type() != "application/json"
            ):
                self.finish_response({"error": "Unknown route"}, status=404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length < 25_000:
                    raise ValueError("Incorrect request length")
                data = json.loads(self.rfile.read(length))
                self.finish_response(
                    replay.scenario(
                        data["case"],
                        data["mode"],
                        data["at"],
                        data["narrative"],
                    )
                )
            except (KeyError, TypeError, ValueError) as e:
                self.finish_response({"error": str(e)}, status=422)

    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    app = Replay(StudyInputs(ROOT))
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler(app)) as server:
        print(f"ECS-10 replay at http://127.0.0.1:{args.port}", flush=True)
        server.serve_forever()
