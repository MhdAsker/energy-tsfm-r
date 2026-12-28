"""ECS-10 forecast inputs. This module has no evaluation-label reader."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path("artifacts/phase7")
CONFIG = Path("configs/experiments/phase_7/ecs10.yaml")
MODES = ("D1_1800", "H60")
CATEGORIES = ("generation", "interconnector", "fuel", "demand")
WEATHER = {
    "wind_speed_ms": "wind m/s",
    "temperature_c": "temperature degC",
    "shortwave_radiation_wm2": "shortwave W/m2",
    "cloud_cover_pct": "cloud %",
}
CATEGORY = {
    **dict.fromkeys(("F016", "F017", "F018", "F019", "F024", "F025"), "generation"),
    "F030": "interconnector",
    **dict.fromkeys(("F011", "F012", "F013"), "fuel"),
    **dict.fromkeys(("F006", "F007", "F008"), "demand"),
}
CORE = (
    "S0",
    "compact",
    "factual",
    "detailed",
    "revision",
    "uncertainty",
    "economic",
    "direction",
    "paraphrase",
    "weather",
    "weather_news",
    "weather_archive",
    "weather_news_archive",
    "long",
    "repeated",
    "redundant",
    "weak_up",
    "strong_up",
    "weak_down",
    "strong_down",
    "unlocated_up",
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def ids(cell):
    return set(filter(None, str(cell).split("|")))


def clock(table, columns):
    for column in columns:
        table[column] = pd.to_datetime(table[column], utc=True)
    return table


class StudyInputs:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        raw = self.root / "ecs10/data"
        materialized = self.root / "materialized"
        manifest = json.loads((materialized / "materialization_manifest.json").read_text())
        self.files = [CONFIG, Path(__file__)]
        for name in (
            "forecast_features.parquet",
            "released_history_contexts.parquet",
            "weather_site_vintages.parquet",
        ):
            path = materialized / name
            if digest(path) != manifest["outputs"][name]:
                raise ValueError(f"Materialized input hash mismatch: {name}")
            self.files.append(path)
        self.features = pd.read_parquet(materialized / "forecast_features.parquet")
        self.weather = pd.read_parquet(materialized / "weather_site_vintages.parquet")
        self.history = pd.read_parquet(materialized / "released_history_contexts.parquet")
        corpus = json.loads((raw / "manifest.json").read_text(encoding="utf-8-sig"))
        expected = corpus["files"]
        tables = {}
        for name in ("cases", "sources", "event_facts", "narratives", "forecast_requests"):
            path = raw / f"{name}.csv"
            if digest(path) != expected.get(path.name, expected.get(f"data/{path.name}")):
                raise ValueError(f"ECS-10 input hash mismatch: {path.name}")
            self.files.append(path)
            tables[name] = pd.read_csv(path, keep_default_na=False)
        self.cases = clock(
            tables["cases"], ["issue_time_utc", "delivery_start_utc", "delivery_end_utc"]
        ).set_index("case_id", verify_integrity=True)
        self.sources = clock(tables["sources"], ["available_at_utc"]).set_index(
            "source_id", verify_integrity=True
        )
        self.facts = clock(tables["event_facts"], ["available_at_utc"])
        self.facts["category"] = self.facts.fact_id.map(CATEGORY).fillna("weather")
        self.presets = clock(tables["narratives"], ["issue_time_utc"])
        self.requests = tables["forecast_requests"]
        self.audit()
        self.contexts = {
            key: group.sort_values("delivery_start")
            for key, group in self.history.groupby("context_id", sort=False)
        }

    def audit(self):
        f = self.features
        issue = f.forecast_issue_time_utc
        delivery = f.delivery_start_utc
        d1 = f["mode"].eq("D1_1800")
        da = f.spread_forecast_eligible
        berlin_issue = issue.dt.tz_convert("Europe/Berlin")
        berlin_delivery = delivery.dt.tz_convert("Europe/Berlin")
        delta = (delivery - f.latest_observable_target_utc) / pd.Timedelta(minutes=15)
        checks = (
            f.forecast_id.is_unique,
            len(f) == 1920,
            f.product_id.nunique() == 960,
            f.groupby(["case_id", "mode"]).size().eq(96).all(),
            set(f.forecast_id) == set(self.requests.forecast_id),
            delivery.dt.year.eq(2026).all(),
            (issue < delivery).all(),
            f[d1].frozen_news_cutoff_utc.eq(issue[d1]).all(),
            (f.frozen_news_cutoff_utc <= issue).all(),
            berlin_issue[d1].dt.hour.eq(18).all(),
            berlin_issue[d1].dt.minute.eq(0).all(),
            (
                (berlin_delivery[d1].dt.date - berlin_issue[d1].dt.date) == pd.Timedelta(days=1)
            ).all(),
            (delivery[~d1] - issue[~d1]).eq(pd.Timedelta(hours=1)).all(),
            (f.last_target_availability_utc <= issue).all(),
            f.native_zero_based_offset.eq(delta - 1).all(),
            f.context_count.eq(self.cfg["context_quarters"]).all(),
            f.history_contiguous.all(),
            f[da].day_ahead_available_at_utc.le(issue[da]).all(),
            f.day_ahead_price_eur_mwh.notna().eq(da).all(),
        )
        if not all(checks):
            raise ValueError(f"Bad forecast boundary checks: {list(enumerate(checks))}")
        w = self.weather.merge(
            f[["forecast_id", "forecast_issue_time_utc", "delivery_start_utc"]],
            on="forecast_id",
            validate="many_to_one",
        )
        prior = w.prior_weather_initialized_at.notna()
        if (
            w.duplicated(["forecast_id", "site"]).any()
            or not w.groupby("forecast_id").size().eq(4).all()
            or not w.weather_valid_hour_utc.eq(w.delivery_start_utc.dt.floor("h")).all()
            or not w.weather_available_at.le(w.forecast_issue_time_utc).all()
            or not w.weather_available_at.ge(w.weather_initialized_at + pd.Timedelta(hours=8)).all()
            or not w.loc[prior, "prior_weather_available_at"]
            .le(w.loc[prior, "forecast_issue_time_utc"])
            .all()
            or not w.loc[prior, "prior_weather_available_at"]
            .ge(w.loc[prior, "prior_weather_initialized_at"] + pd.Timedelta(hours=8))
            .all()
            or not w.loc[prior, "prior_weather_initialized_at"]
            .lt(w.loc[prior, "weather_initialized_at"])
            .all()
        ):
            raise ValueError("Weather vintage audit failed")
        for variable in WEATHER:
            np.testing.assert_allclose(
                w[f"revision_{variable}"], w[variable] - w[f"prior_{variable}"]
            )
        h = f[
            [
                "context_id",
                "forecast_issue_time_utc",
                "latest_observable_target_utc",
                "last_target_availability_utc",
            ]
        ].drop_duplicates()
        summary = self.history.groupby("context_id").agg(
            release=("label_release", "max"),
            end=("delivery_start", "max"),
            start=("delivery_start", "min"),
            count=("delivery_start", "nunique"),
        )
        h = h.join(summary, on="context_id")
        if (
            not h.release.le(h.forecast_issue_time_utc).all()
            or not h.release.eq(h.last_target_availability_utc).all()
            or not h.end.eq(h.latest_observable_target_utc).all()
            or not h["count"].eq(self.cfg["context_quarters"]).all()
            or not (h.end - h.start).eq(pd.Timedelta(minutes=15 * 287)).all()
        ):
            raise ValueError("Released target history audit failed")
        for row in self.facts.itertuples():
            source = self.sources.loc[row.source_id]
            cutoff = self.cases.loc[row.case_id, "issue_time_utc"]
            if row.reconstructed_arm and (
                not source.reconstructed_arm
                or not source.eligible_by_clock
                or not source.available_at_utc <= row.available_at_utc <= cutoff
                or (row.stronger_archive_arm and not source.stronger_archive_arm)
            ):
                raise ValueError(f"Noncausal evidence fact: {row.fact_id}")
        for row in self.presets.itertuples():
            case = self.cases.loc[row.case_id]
            subset = self.fact_set(row.case_id, archive=row.evidence_arm == "archive_only")
            if (
                case.issue_time_utc != row.issue_time_utc
                or not ids(row.fact_ids) <= set(subset.fact_id)
                or not ids(row.source_ids) <= set(subset.source_id)
            ):
                raise ValueError(f"Noncausal briefing: {row.case_id} {row.strategy_id}")
        for row in f.itertuples():
            if row.frozen_news_cutoff_utc != self.cases.loc[row.case_id, "issue_time_utc"]:
                raise ValueError("Briefing cutoff changed between D1 and H60")
            for key, arm in (("archive_source_ids", True), ("reconstructed_source_ids", False)):
                eligible = self.sources[
                    self.sources.case_id.eq(row.case_id)
                    & self.sources["stronger_archive_arm" if arm else "reconstructed_arm"]
                ]
                if ids(getattr(row, key)) != set(eligible.index):
                    raise ValueError(f"Incorrect source registry at {row.forecast_id}")
        signatures = pd.util.hash_pandas_object(
            self.history[["delivery_start", "context_idaep_eur_mwh", "context_spread_eur_mwh"]],
            index=False,
        )
        context_signature = signatures.groupby(self.history.context_id).sum()
        cohorts = f.assign(history_signature=f.context_id.map(context_signature))
        shared = cohorts.groupby(
            ["case_id", "mode", "latest_observable_target_utc", "spread_forecast_eligible"]
        ).history_signature.nunique()
        if not shared.eq(1).all():
            raise ValueError("A native path would share nonidentical released histories")

    def fact_set(self, case, archive=False):
        flag = "stronger_archive_arm" if archive else "reconstructed_arm"
        return self.facts[self.facts.case_id.eq(case) & self.facts[flag]]

    def historical_values(self, row):
        h = self.contexts[row.context_id]
        column = (
            "context_spread_eur_mwh" if row.spread_forecast_eligible else "context_idaep_eur_mwh"
        )
        return h[column].to_numpy(dtype=np.float32)

    def weather_brief(self, case, revision=False):
        day = self.features[self.features.case_id.eq(case) & self.features["mode"].eq(MODES[0])]
        suffix = "_4site_mean"
        if revision:
            day = day[day.weather_common_prior_vintage]
            prefix = (
                "Change from preceding eligible run for the same valid hour, current minus prior"
            )
            columns = [f"revision_{v}{suffix}" for v in WEATHER]
        else:
            prefix = "Forecast, equal-weight four-site IFS means"
            columns = [f"{v}{suffix}" for v in WEATHER]
        paragraphs = []
        for band, subset in day.groupby(day.local_hour // 6):
            means = subset[columns].mean()
            payload = ", ".join(
                f"{label} {val:.1f}" for label, val in zip(WEATHER.values(), means, strict=True)
            )
            paragraphs.append(
                f"{band * 6:02d}-{band * 6 + 6:02d} Berlin ({subset.local_hour.nunique()} hours): "
                f"{payload}"
            )
        return f"{prefix}. " + "; ".join(paragraphs) + "." if paragraphs else ""

    def narrative(self, case, strategy):
        if strategy == "S0":
            return ""
        facts = self.fact_set(case)
        prose = render(facts, "factual")
        weather = self.weather_brief(case)
        if strategy in ("compact", "factual", "paraphrase"):
            return render(facts, strategy)
        if strategy == "detailed":
            return prose + " " + weather
        if strategy == "revision":
            revision = self.weather_brief(case, revision=True)
            return f"{prose} {revision}" if revision else prose
        if strategy == "uncertainty":
            return prose + (
                " These records describe forecasts, schedules or observations in their stated "
                "scope. Future generation, power flows and realized prices are uncertain. "
                "The influence on the intraday price relative to the auction is uncertain."
            )
        if strategy in ("economic", "direction"):
            return prose + " " + self.cases.loc[case, "conditional_economic_hypothesis"]
        if strategy.startswith("weather") or strategy.startswith("news_"):
            arm = self.fact_set(case, archive=strategy.endswith("_archive"))
            weather_facts = arm[arm.category.eq("weather")]
            baseline = f"{weather} {render(weather_facts, 'factual')}".strip()
            if strategy in ("weather", "weather_archive"):
                return baseline
            extra = arm[arm.category.ne("weather")]
            if strategy.startswith("news_"):
                extra = extra[extra.category.eq(strategy.removeprefix("news_"))]
            return f"{baseline} {render(extra, 'factual')}".strip()
        if strategy == "repeated":
            return f"{prose} {prose}"
        if strategy == "long":
            return render(facts, "long")
        if strategy == "redundant":
            return weather + " " + weather
        if strategy in ("weak_up", "strong_up", "weak_down", "strong_down", "unlocated_up"):
            direction = "rise" if strategy.endswith("_up") else "fall"
            force = (
                "is strongly expected to"
                if strategy.startswith("strong") or strategy == "unlocated_up"
                else "could"
            )
            return f"{prose} The forecast series {force} {direction} during the stated window."
        raise KeyError(strategy)


def render(facts, style):
    rows = []
    for r in facts.itertuples():
        name = r.variable.replace("_", " ")
        val = f"{r.value} {r.unit}"
        reference = (
            f"; reference {r.reference_value} ({r.reference_role})" if r.reference_value else ""
        )
        diff = (
            f"; reported difference {r.derived_difference} {r.unit}" if r.derived_difference else ""
        )
        window = (
            f"; exact UTC window {r.exact_effective_start_utc} to {r.exact_effective_end_utc}"
            if r.exact_effective_start_utc
            else ""
        )
        scope = r.reported_scope
        qualifier = f"{reference}{diff}{window}"
        if style == "compact":
            content = f"{name}={val} [{r.evidence_role}; {scope}{qualifier}]"
        elif style == "paraphrase":
            content = f"For {scope}, {val} is listed for {name} as {r.evidence_role}{qualifier}"
        elif style == "long":
            content = (
                f"The record identifies a variable called {name}. "
                f"The value given in that record is {val}, and its evidence role is "
                f"{r.evidence_role}. Its stated scope is {scope}{qualifier}"
            )
        else:
            content = f"The {r.evidence_role} records {name} of {val} for {scope}{qualifier}"
        rows.append(f"{content}. {r.note}")
    return " ".join(rows)
