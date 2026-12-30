"""Reconstructed ECS-12 evidence registries and strictly causal forecast inputs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from phase7_inputs import MODES, WEATHER, clock, digest, ids

ROOT = Path("artifacts/phase9")
CONFIG = Path("configs/experiments/phase_9/ecs12.yaml")


class Study:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        raw = self.root / "ecs12_d1/data"
        material = self.root / "materialized"
        self.manifest = json.loads((material / "materialization_manifest.json").read_text())
        self.files = [CONFIG]
        for name in (
            "forecast_features.parquet",
            "weather_site_vintages.parquet",
            "released_history_contexts.parquet",
            "eligible_fundamentals.parquet",
        ):
            file = material / name
            if digest(file) != self.manifest["outputs"][name]:
                raise ValueError(f"Unverified materialized input {name}")
            self.files.append(file)
        self.features, self.weather, self.history, self.fundamentals = (
            pd.read_parquet(file) for file in self.files[1:]
        )
        corpus = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
        for name, sha in corpus["sha256"].items():
            path = raw / name
            if digest(path) != sha:
                raise ValueError(f"Unverified corpus record {name}")
            self.files.append(path)
        self.cases = clock(
            pd.read_csv(raw / "cases.csv", keep_default_na=False),
            ["issue_time_utc", "delivery_start_utc", "delivery_end_utc"],
        ).set_index("case_id", verify_integrity=True)
        self.sources = clock(
            pd.read_csv(raw / "sources.csv", keep_default_na=False),
            ["source_publication_time_utc", "available_at_utc", "last_displayed_modification_utc"],
        ).set_index("source_id", verify_integrity=True)
        self.facts = clock(
            pd.read_csv(raw / "event_facts.csv", keep_default_na=False),
            ["available_at_utc", "exact_effective_start_utc", "exact_effective_end_utc"],
        )
        self.presets = clock(
            pd.read_csv(raw / "narratives.csv", keep_default_na=False), ["issue_time_utc"]
        )
        self.requests = pd.read_csv(raw / "forecast_requests.csv")
        self.contexts = {
            key: group.sort_values("delivery_start")
            for key, group in self.history.groupby("context_id", sort=False)
        }
        self.audit()

    def audit(self):
        f = self.features
        issue = f.forecast_issue_time_utc
        delivery = f.delivery_start_utc
        d1 = f["mode"].eq(MODES[0])
        a = f.spread_forecast_eligible
        timestamps = f.join(self.cases[["issue_time_utc"]], on="case_id")
        local = issue[d1].dt.tz_convert("Europe/Berlin")
        conditions = (
            len(f) == 2304,
            f.forecast_id.is_unique,
            f.product_id.nunique() == 1152,
            set(f.forecast_id) == set(self.requests.forecast_id),
            not self.requests.label_present.any(),
            f.groupby(["case_id", "mode"]).size().eq(96).all(),
            delivery.dt.year.eq(2026).all(),
            (issue < delivery).all(),
            local.dt.strftime("%H:%M").eq("18:00").all(),
            (
                (delivery[d1].dt.tz_convert("Europe/Berlin").dt.date - local.dt.date)
                == pd.Timedelta(days=1)
            ).all(),
            f.frozen_news_cutoff_utc.eq(timestamps.issue_time_utc).all(),
            (f.frozen_news_cutoff_utc <= issue).all(),
            (f.frozen_news_cutoff_utc[d1] == issue[d1]).all(),
            (delivery[~d1] - issue[~d1]).eq(pd.Timedelta(hours=1)).all(),
            (f.last_target_availability_utc <= issue).all(),
            f.context_count.eq(self.cfg["context_quarters"]).all(),
            f.history_contiguous.all(),
            f.day_ahead_price_eur_mwh.notna().eq(a).all(),
            f.day_ahead_available_at_utc[a].le(issue[a]).all(),
        )
        if not all(conditions):
            raise ValueError(f"Failed issue audit: {list(enumerate(conditions))}")
        offset = (delivery - f.latest_observable_target_utc) / pd.Timedelta(minutes=15) - 1
        if not offset.eq(f.native_zero_based_offset).all():
            raise ValueError("Incorrect physical forecast offset")
        h = self.history.groupby("context_id").agg(
            start=("delivery_start", "min"),
            end=("delivery_start", "max"),
            release=("label_release", "max"),
            n=("delivery_start", "nunique"),
        )
        history = f.join(h, on="context_id")
        signature = (
            pd.util.hash_pandas_object(
                self.history[["delivery_start", "context_idaep_eur_mwh", "context_spread_eur_mwh"]],
                index=False,
            )
            .groupby(self.history.context_id)
            .sum()
        )
        groups = f.assign(signature=f.context_id.map(signature)).groupby(
            ["case_id", "mode", "latest_observable_target_utc", "spread_forecast_eligible"]
        )
        if not (
            history.end.eq(history.latest_observable_target_utc).all()
            and history.release.eq(history.last_target_availability_utc).all()
            and history.n.eq(288).all()
            and (history.end - history.start).eq(pd.Timedelta(minutes=15 * 287)).all()
            and groups.signature.nunique().eq(1).all()
        ):
            raise ValueError("Invalid released histories or nonidentical batched inputs")
        w = self.weather.merge(
            f[["forecast_id", "forecast_issue_time_utc", "delivery_start_utc"]],
            on="forecast_id",
            validate="many_to_one",
        )
        prior = w[w.prior_weather_initialized_at.notna()]
        if not (
            not w.duplicated(["forecast_id", "site"]).any()
            and len(w) == 4 * len(f)
            and w.weather_valid_hour_utc.eq(w.delivery_start_utc.dt.floor("h")).all()
            and w.weather_available_at.between(
                w.weather_initialized_at + pd.Timedelta(hours=8), w.forecast_issue_time_utc
            ).all()
            and prior.prior_weather_available_at.between(
                prior.prior_weather_initialized_at + pd.Timedelta(hours=8),
                prior.forecast_issue_time_utc,
            ).all()
            and prior.prior_weather_initialized_at.lt(prior.weather_initialized_at).all()
        ):
            raise ValueError("Invalid weather vintage")
        self.audit_sources()

    def audit_sources(self):
        sources = self.sources.join(self.cases[["issue_time_utc"]], on="case_id")
        date = sources.issue_time_utc.dt.tz_convert("Europe/Berlin").dt.date
        pub = sources.source_publication_time_utc
        seen = sources.available_at_utc
        modified = sources.last_displayed_modification_utc.dropna()
        if not (
            pub.dt.tz_convert("Europe/Berlin").dt.date.eq(date).all()
            and seen.dt.tz_convert("Europe/Berlin").dt.date.eq(date).all()
            and seen.between(pub, sources.issue_time_utc).all()
            and modified.le(seen.loc[modified.index]).all()
            and sources.eligible_by_clock.all()
        ):
            raise ValueError("Source fails strict preceding-day eligibility")
        for fact in self.facts.itertuples():
            source = sources.loc[fact.source_id]
            if not (
                source.case_id == fact.case_id
                and source.available_at_utc <= fact.available_at_utc <= source.issue_time_utc
                and (not fact.stronger_archive_arm or source.stronger_archive_arm)
                and (not fact.reconstructed_arm or source.reconstructed_arm)
            ):
                raise ValueError(f"Invalid source linkage for {fact.fact_id}")
        for row in self.presets.itertuples():
            facts = self.select(row.case_id, "both", archive=row.evidence_arm == "archive_only")
            if not (
                row.issue_time_utc == self.cases.loc[row.case_id, "issue_time_utc"]
                and ids(row.source_ids) <= set(facts.source_id)
                and ids(row.fact_ids) <= set(facts.fact_id)
            ):
                raise ValueError("Invalid supplied briefing provenance")
        for row in self.features.drop_duplicates(
            ["case_id", "archive_source_ids", "reconstructed_source_ids"]
        ).itertuples():
            pool = sources[sources.case_id.eq(row.case_id)]
            for field, arm in (
                ("archive_source_ids", "stronger_archive_arm"),
                ("reconstructed_source_ids", "reconstructed_arm"),
            ):
                cell = getattr(row, field)
                if ids("" if pd.isna(cell) else cell) != set(pool[pool[arm]].index):
                    raise ValueError("Frozen source list changed")

    def select(self, case, information, archive=False):
        flag = "stronger_archive_arm" if archive else "reconstructed_arm"
        facts = self.facts[self.facts.case_id.eq(case) & self.facts[flag]]
        if information == "weather":
            facts = facts[facts.topic.eq("weather")]
        if information == "news":
            facts = facts[facts.topic.ne("weather") & facts.evidence_role.ne("calendar")]
        return facts

    def historical_values(self, row):
        name = "context_spread_eur_mwh" if row.spread_forecast_eligible else "context_idaep_eur_mwh"
        return self.contexts[row.context_id][name].to_numpy(dtype=np.float32)

    def revisions(self, case):
        frame = self.features[self.features.case_id.eq(case) & self.features["mode"].eq(MODES[0])]
        supported = frame[frame.weather_common_prior_vintage].drop_duplicates("local_hour")
        messages = []
        for band, group in supported.groupby(supported.local_hour // 6):
            fields = [
                f"{group[f'revision_{key}_4site_mean'].mean():+.1f} {unit}"
                for key, unit in WEATHER.items()
                if group[f"revision_{key}_4site_mean"].notna().all()
            ]
            messages.append(
                f"{band * 6:02d}–{band * 6 + 6:02d} Berlin, "
                f"{len(group)} eligible hours: {', '.join(fields)}."
            )
        return (
            (
                "Same-hour IFS change from the preceding eligible run, four equal-weight sites: "
                + " ".join(messages)
            )
            if messages
            else ""
        )

    def windows(self):
        exact = self.facts[self.facts.exact_effective_start_utc.notna()].copy()
        if (
            exact.exact_effective_end_utc.isna().any()
            or not exact.exact_effective_end_utc.gt(exact.exact_effective_start_utc).all()
        ):
            raise ValueError("Invalid declared event windows")
        return exact
