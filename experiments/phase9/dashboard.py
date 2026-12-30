"""Loopback ECS-12 forecast replay with separately release-filtered price outcomes."""

import argparse
import json
import sys
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import pandas as pd  # noqa: E402
from narrative_generation import ROOT, Study  # noqa: E402
from phase7_inputs import MODES, digest  # noqa: E402
from statistical_evaluation import freeze_check  # noqa: E402
from text_strategies import schedule  # noqa: E402

HTML = Path("dashboard/phase9.html")


def records(frame):
    return json.loads(frame.to_json(orient="records", date_format="iso"))


class Replay:
    def __init__(self, study):
        self.study = study
        self.predictions = freeze_check(study)
        self.prompts = pd.read_parquet(study.root / "compiled-interfaces.parquet")
        self.groups = pd.read_parquet(study.root / "prompt-product-map.parquet")
        self.neighbors = pd.read_parquet(study.root / "retrieval/neighbor-ledger.parquet")
        self.labels = study.root / "materialized/evaluation_labels_ONLY.parquet"
        if digest(self.labels) != study.manifest["outputs"][self.labels.name]:
            raise ValueError("Invalid quarantined outcome file")

    def catalogue(self):
        cols = [
            "case_id",
            "title",
            "delivery_day_berlin",
            "delivery_start_utc",
            "delivery_end_utc",
            "issue_time_utc",
            "target_release_utc",
        ]
        return {
            "cases": records(self.study.cases.reset_index()[cols]),
            "modes": MODES,
            "strategies": schedule(),
        }

    def replay(self, case, mode, strategy, at):
        cutoff = pd.Timestamp(at)
        if cutoff.tzinfo is None or cutoff.year != 2026:
            raise ValueError("Replay requires an explicit 2026 cut-off timestamp")
        if case not in self.study.cases.index or mode not in MODES or strategy not in schedule():
            raise ValueError("Unknown event, mode or strategy")
        cutoff = cutoff.tz_convert("UTC")
        study = self.study
        issued = study.features[
            study.features["mode"].eq(mode) & study.features.forecast_issue_time_utc.le(cutoff)
        ]
        one = issued[issued.case_id.eq(case)]
        key = [
            "forecast_id",
            "product_id",
            "case_id",
            "delivery_start_utc",
            "local_hour",
            "local_minute",
            "day_ahead_price_eur_mwh",
        ]
        methods = ["B02", "B03", "B05", "B06", strategy]
        if strategy in {"R_text", "T11_context"}:
            methods.append("R_same")
        live = self.predictions[self.predictions.strategy.isin(methods)].merge(
            one[key], on="forecast_id"
        )
        outcome = pd.read_parquet(
            self.labels,
            columns=[
                "case_id",
                "product_id",
                "delivery_start",
                "actual_idaep_eur_mwh",
                "target_observed_at_utc",
            ],
            filters=[("target_observed_at_utc", "<=", cutoff)],
        )
        actual = outcome[outcome.case_id.eq(case)]
        known_later = pd.read_parquet(
            self.labels,
            columns=[
                "case_id",
                "delivery_start",
                "reference_day_ahead_eur_mwh",
                "reference_da_available_at_utc",
            ],
            filters=[("case_id", "=", case), ("reference_da_available_at_utc", "<=", cutoff)],
        )
        valid = actual.set_index("product_id").actual_idaep_eur_mwh
        trace = live.copy()
        trace["actual"] = trace.product_id.map(valid)
        trace["absolute_error"] = (trace.point - trace.actual).abs()
        base = trace[trace.strategy.eq("B02")].set_index("forecast_id").point
        trace["shift"] = trace.point - trace.forecast_id.map(base)
        text_group = self.groups[self.groups.forecast_id.isin(one.forecast_id)].group.unique()
        prompt = self.prompts[
            self.prompts.group.isin(text_group) & self.prompts.strategy.eq(strategy)
        ]
        source_cut = min(cutoff, study.cases.loc[case, "issue_time_utc"])
        source = study.sources[
            study.sources.case_id.eq(case) & study.sources.available_at_utc.le(source_cut)
        ].reset_index()
        facts = study.facts[
            study.facts.case_id.eq(case) & study.facts.available_at_utc.le(source_cut)
        ]
        window = study.windows()
        window = window[window.case_id.eq(case) & window.available_at_utc.le(source_cut)]
        neighbors = self.neighbors[
            self.neighbors.case_id.eq(case)
            & self.neighbors["mode"].eq(mode)
            & self.neighbors.selection_issue.le(cutoff)
        ]
        weather = one.drop_duplicates("local_hour")
        heat = (
            self.predictions[
                self.predictions.strategy.isin(
                    ["B02", *(f"T{i:02d}_both" for i in range(1, 13)), "T11_context"]
                )
            ]
            .merge(issued[key], on="forecast_id")
            .merge(outcome[["product_id", "actual_idaep_eur_mwh"]], on="product_id")
        )
        heat["loss"] = (heat.point - heat.actual_idaep_eur_mwh).abs()
        ma = heat.groupby(["case_id", "strategy"]).loss.agg(["mean", "size"]).reset_index()
        return {
            "case": case,
            "mode": mode,
            "at": cutoff.isoformat(),
            "forecasts": records(
                trace[
                    [
                        "forecast_id",
                        "strategy",
                        "delivery_start_utc",
                        "point",
                        "q0.05",
                        "q0.95",
                        "actual",
                        "absolute_error",
                        "shift",
                    ]
                ]
            ),
            "outcomes": records(actual),
            "auction": records(
                one[one.spread_forecast_eligible][
                    [
                        "delivery_start_utc",
                        "day_ahead_price_eur_mwh",
                        "day_ahead_available_at_utc",
                    ]
                ]
            ),
            "reference_auction": records(known_later),
            "prompts": records(
                prompt[
                    [
                        "case_id",
                        "strategy",
                        "group",
                        "status",
                        "text",
                        "model_statement",
                        "compiled_sha256",
                        "fact_ids",
                        "source_ids",
                        "cutoff",
                        "last_target",
                    ]
                ]
            ),
            "sources": records(
                source[
                    [
                        "source_id",
                        "source",
                        "title",
                        "source_url",
                        "source_publication_time_utc",
                        "available_at_utc",
                        "availability_tier",
                        "historical_version_independently_verified",
                    ]
                ]
            ),
            "facts": records(facts[["fact_id", "source_id", "note", "topic", "evidence_role"]]),
            "windows": records(
                window[
                    [
                        "fact_id",
                        "exact_effective_start_utc",
                        "exact_effective_end_utc",
                        "reported_scope",
                    ]
                ]
            ),
            "weather": records(
                weather[
                    [
                        "local_hour",
                        "wind_speed_ms_4site_mean",
                        "temperature_c_4site_mean",
                        "shortwave_radiation_wm2_4site_mean",
                        "revision_wind_speed_ms_4site_mean",
                        "revision_shortwave_radiation_wm2_4site_mean",
                    ]
                ]
            ),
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
            "heatmap": records(ma),
            "issued": len(one),
            "released": len(actual),
        }


class Handler(BaseHTTPRequestHandler):
    def __init__(self, replay, *args, **kwargs):
        self.replay = replay
        super().__init__(*args, **kwargs)

    def respond(self, status, value, media="application/json"):
        raw = (
            json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
            if isinstance(value, dict)
            else value
        )
        self.send_response(status)
        self.send_header("Content-Type", media)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        request = urlsplit(self.path)
        try:
            if request.path == "/":
                self.respond(200, HTML.read_bytes(), "text/html; charset=utf-8")
            elif request.path == "/api/catalogue":
                self.respond(200, self.replay.catalogue())
            elif request.path == "/api/replay":
                query = parse_qs(request.query)
                self.respond(
                    200,
                    self.replay.replay(
                        *[query[field][0] for field in ("case", "mode", "strategy", "at")]
                    ),
                )
            else:
                self.respond(404, {"error": "Unknown route"})
        except (ValueError, KeyError) as error:
            self.respond(422, {"error": str(error)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=8769)
    args = cli.parse_args()
    with ThreadingHTTPServer(
        ("127.0.0.1", args.port), partial(Handler, Replay(Study(ROOT)))
    ) as server:
        print(f"ECS-12 event replay at http://127.0.0.1:{args.port}", flush=True)
        server.serve_forever()
