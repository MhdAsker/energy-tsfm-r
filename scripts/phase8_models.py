"""Online inputs for the existing Phase 3, 5A and 6 forecast recipes."""

import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import torch
from chronos.chronos3.text import ItemTranslation, Statement
from chronos.chronos3.text.encoding import _build_item_text
from phase3_data import pool
from phase4_memory import CAL, FUND
from phase5_replay import Study
from phase5a_dense import anchored_distance, batch_distance
from phase6_native import NativeEngine, context_frame, settings
from xgboost import Booster

from energy_tsfm_r.data.features.adaptation import AdaptationMarket
from energy_tsfm_r.data.features.forecasting import DA, WEATHER, Market
from energy_tsfm_r.evaluation.phase2 import QCOLS, Q
from energy_tsfm_r.models.online_fusion import DelayedFeedback, mask_softmax
from energy_tsfm_r.prospective.evidence import (
    LEVELS,
    add_news,
    analogue_text,
    at_hour,
    build,
    issue_weather,
    operational,
    references,
    row_mean,
)
from energy_tsfm_r.prospective.ledger import (
    HOUR,
    QUARTER,
    briefing_clock,
    fingerprint,
    iso,
    release_clock,
)
from energy_tsfm_r.regimes.phase5 import regime_inputs
from energy_tsfm_r.retrieval.numerical import (
    TemporalIndex,
    Vectors,
    standardized,
    timestamps,
    weighted_quantiles,
    weights,
)
from energy_tsfm_r.training.adaptation import predict
from intelligence.contextual_steering import candidate_arms, make_statements
from intelligence.market_narrator import weather_language

PANEL = Path("data/processed/market_panel.parquet")
A06 = Path("artifacts/phase3/models/A06/head.pt")
R_HEAD = Path("artifacts/phase4/historical-models/20230701/head.pt")
R_ARCHIVE = Path("artifacts/phase4/episodes.parquet")
R_FEATURES = Path("artifacts/phase4/features.npz")
XGB = Path("artifacts/phase5/branches/xgb-20260101.ubj")
R_STATE = Path("artifacts/phase5/regime-model.joblib")
REVISION_LOCK = Path("artifacts/phase5b/preparation.json")
DATA = [
    PANEL,
    A06,
    R_HEAD,
    R_ARCHIVE,
    R_FEATURES,
    XGB,
    R_STATE,
    Path("artifacts/phase5/signals.npz"),
    Path("artifacts/phase5/origins.parquet"),
    Path("artifacts/phase5/signal-lineage.json"),
    Path("artifacts/phase5b/native-interface.json"),
    REVISION_LOCK,
]


class CausalMarket(Market):
    """Reuse the original feature methods with physically absent unreleased targets."""

    def __init__(self, frame):
        self.data = frame
        self.time = pd.DatetimeIndex(frame.delivery_start).as_unit("ns")
        self.release = pd.DatetimeIndex(frame.target_observed_at).as_unit("ns")
        if not self.release.is_monotonic_increasing:
            raise ValueError("Nonmonotone availability clock")
        self.y = frame.actual_price.to_numpy()
        self.calendar = self._calendar()
        self.stats = {
            "volatility": frame.actual_price.rolling(96).std().to_numpy(),
            "change": frame.actual_price.diff().to_numpy(),
        }


def choose_auction(rows):
    grouped = {}
    for ref, row in rows:
        by_source = grouped.setdefault(row.valid_from, {})
        by_source.setdefault(row.source, (ref, row))
    selected, conflicts = {}, 0
    for key, sources in grouped.items():
        if len({round(row.value, 3) for _, row in sources.values()}) > 1:
            conflicts += 1
            continue
        selected[key] = (
            sources.get("entsoe_auction")
            or sources.get("smard_auction")
            or next(iter(sources.values()))
        )
    return selected, conflicts


def market_frame(panel, sources, outcomes, issue, delivery, weather, *, engineering_native=False):
    start, stop = delivery - pd.Timedelta(days=17), delivery + 16 * QUARTER
    dates = pd.date_range(start, stop, freq="15min")
    frame = panel.reindex(dates).copy()
    frame["delivery_start"] = dates
    receipt_rows = sources.visible(issue, start, stop + QUARTER, variable="auction", latest=True)
    auctions, conflicts = choose_auction(receipt_rows)
    labels = outcomes.visible(issue, start, issue, variable="idaep", latest=True)
    used = list(auctions.values()) + labels
    for _, row in auctions.values():
        stamp = pd.Timestamp(row.valid_from)
        frame.loc[stamp, [DA, f"{DA}_available_at"]] = [row.value, pd.Timestamp(row.available)]
    for _, row in labels:
        frame.loc[pd.Timestamp(row.valid_from), ["actual_price", "target_observed_at"]] = [
            row.value,
            pd.Timestamp(row.available),
        ]
    frame["actual_price"] = frame.actual_price.where(frame.target_observed_at.le(issue))
    frame[DA] = frame[DA].where(frame[f"{DA}_available_at"].le(issue))
    # Conflicting anchor providers invalidate that product, including any archive copy.
    blocked = {row.valid_from for _, row in receipt_rows}.difference(auctions)
    if blocked:
        frame.loc[pd.to_datetime(sorted(blocked), utc=True), DA] = np.nan
    if not engineering_native:
        for field in WEATHER:
            frame[field] = np.nan
            frame[f"{field}_available_at"] = pd.Series(
                pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]"
            )
        for hour in (pd.Timestamp(delivery).floor("h") - HOUR, pd.Timestamp(delivery).floor("h")):
            snapshot = at_hour(weather, hour)
            covered = frame.index.floor("h") == hour
            for name, field in zip(LEVELS, WEATHER, strict=True):
                value = row_mean(snapshot, name)
                if value is not None:
                    release = max(
                        row.available for (site, key), (_, row) in snapshot.items() if key == name
                    )
                    frame.loc[covered, field] = value
                    frame.loc[covered, f"{field}_available_at"] = pd.Timestamp(release)
    frame["weather_available_at"] = frame[[f"{name}_available_at" for name in WEATHER]].max(axis=1)
    frame["target_observed_at"] = frame.target_observed_at.fillna(
        pd.Series([release_clock(t) for t in dates], index=dates, dtype="datetime64[ns, UTC]")
    )
    known = frame.actual_price.notna()
    frame.loc[
        frame.index > (frame.index[known][-1] if known.any() else frame.index[0] - QUARTER),
        "target_observed_at",
    ] = pd.Timestamp(issue + HOUR)
    frame["target_observed_at"] = frame.target_observed_at.cummax()
    return frame.reset_index(drop=True), references(used), conflicts


class FrozenMemory:
    def __init__(self):
        self.archive = pd.read_parquet(R_ARCHIVE)
        with np.load(R_FEATURES) as file:
            self.adapted, self.latent = file["adapted"], file["latent"]
            self.context_quarters = int(file["spread"].shape[1])
        a = self.archive
        self.fit = a.memory_release.lt("2024-01-01").to_numpy()
        self.index = TemporalIndex(a)
        self.state = joblib.load(R_STATE)
        aligned, _ = self.state.transform(a, self.latent)
        self.probabilities = aligned["hybrid"]
        self.study = Study()
        self.stream = self.study.stream("latent_regime")
        self.xgb = Booster()
        self.xgb.load_model(XGB)
        self.xgb.set_param({"nthread": 1})
        self.schedule_cut = pd.Timestamp("2027-01-01", tz="UTC").value
        self.cache = {}

    @staticmethod
    def distance(history, query, fit, candidates):
        values = standardized(np.vstack((history, query)), np.r_[fit, False])
        return batch_distance(Vectors(values), [len(history)], candidates)[0]

    def search(self, row, encoding, latent, *, b8=True):
        a, t = self.archive, self.index
        issue = pd.Timestamp(row.issue.iloc[0]).value
        begin = pd.Timestamp(row.context_start.iloc[0]).value
        candidates = t.order[: np.searchsorted(t.releases, issue, side="right")]
        candidates = candidates[(t.issue[candidates] < issue) & (t.end[candidates] < begin)]
        if not len(candidates):
            return None, None, [], {}
        distance = self.distance(self.adapted, encoding, self.fit, candidates)
        indices, distances = t.ranked(candidates, distance, 36, 50)
        mass = weights(distances, 0.25)
        q = weighted_quantiles(a.spread.to_numpy()[indices], mass)
        neighbors = [
            {
                "id": a.episode_id.iloc[i],
                "released": iso(a.memory_release.iloc[i]),
                "end": iso(a.continuation_end.iloc[i]),
                "weight": float(w),
                "spread": float(a.spread.iloc[i]),
            }
            for i, w in zip(indices, mass, strict=True)
        ]
        if not b8:
            return q, None, neighbors, {}
        before, current = regime_inputs(a), regime_inputs(row)
        query_z = self.state.pca.transform(latent)
        old_times = timestamps(a.issue)
        drift = anchored_distance(
            before[:, :7], current[:, :7], self.state.mask, old_times, [issue]
        )
        rule = self.state.economic(current, drift)
        ze = np.clip(query_z / self.state.latent_scale, -8, 8)
        state = self.state.hybrid_gmm.predict_proba(np.column_stack((2 * rule, ze)))
        # A06 plus the published, fixed regime route. No new gate is fitted.
        blend = (
            0.50 * distance
            + 0.20
            * self.distance(
                a[list(FUND + CAL)].to_numpy(), row[list(FUND + CAL)], self.fit, candidates
            )
            + 0.25
            * batch_distance(
                Vectors(np.vstack((self.probabilities, state)).astype(np.float32)),
                [len(a)],
                candidates,
            )[0]
            + 0.05 * self.distance(a[list(CAL)].to_numpy(), row[list(CAL)], self.fit, candidates)
        )
        pick, ds = t.ranked(candidates, blend, 36, 50)
        q_regime = weighted_quantiles(a.spread.to_numpy()[pick], weights(ds, 0.25))
        meta = {"regime": int(rule.argmax(axis=1)[0])}
        return q, q_regime, neighbors, meta

    def delayed(self, at, regime):
        time = min(pd.Timestamp(at).value, self.schedule_cut - 1)
        s = self.study
        position = int(np.searchsorted(s.timestamps, time, side="left"))
        mature = int(np.count_nonzero(s.publish[:position] <= time))
        key = position, mature
        if key not in self.cache:
            queue = DelayedFeedback(5, s.cfg["decays"], s.cfg["fixed_share"], s.error_reference)
            for i in range(position):
                queue.submit(
                    s.timestamps[i],
                    i,
                    s.publish[i],
                    self.stream.points[i],
                    self.stream.quantiles[i],
                    s.rule[i].argmax(),
                )
            queue.advance(time, s.y.__getitem__)
            self.cache[key] = queue
        queue = self.cache[key]
        return queue.snapshot(regime)[0][5:10], queue.residual_quantiles()


def result(q=None, *, point=None, status="ok", reason="", parts=(), seconds=0.0):
    return {
        "point": float(q[3]) if point is None and q is not None else point,
        "quantiles": [float(x) for x in q] if q is not None else None,
        "status": status,
        "reason": reason,
        "statements": [asdict(part) for part in parts],
        "seconds": seconds,
    }


def neutral(text):
    return (Statement(text, "waypoint", "target"),) if text else ()


def net_load_support(store, issue, delivery):
    variables = (
        "load_forecast",
        "onshore_wind_forecast",
        "offshore_wind_forecast",
        "solar_forecast",
    )
    forecasts = store.visible(issue, delivery, delivery + QUARTER)
    baselines, selected = [], []
    for variable in variables:
        rows = [
            (ref, row)
            for ref, row in forecasts
            if row.variable == variable
            and row.published is not None
            and row.source.startswith("entsoe_")
            and row.valid_from <= iso(delivery) < row.valid_to
        ]
        if not rows:
            return 0, []
        latest = rows[0]
        older = next(
            (
                pair
                for pair in rows[1:]
                if (
                    pair[1].published < latest[1].published
                    and pair[1].valid_to == latest[1].valid_to
                    and pair[1].valid_from == latest[1].valid_from
                )
            ),
            None,
        )
        if older is None:
            return 0, []
        baselines.append(latest[1].value - older[1].value)
        selected.extend([latest, older])
    return int(np.sign(baselines[0] - sum(baselines[1:]))), selected


def legacy_weather(index, current, previous, thresholds, delivery, independent, news):
    """Reproduce Phase 6's duration evidence when a separate published revision corroborates it."""
    variables = (
        ("north_onshore", "wind_speed_100m", 1),
        ("north_sea", "wind_speed_100m", 1),
        ("south", "shortwave_radiation", 0),
    )
    if not independent or not all(
        (site, key) in current and (site, key) in previous for site, key, _ in variables
    ):
        return None
    before = [round(previous[site, key][1].value, digits) for site, key, digits in variables]
    after = [round(current[site, key][1].value, digits) for site, key, digits in variables]
    variants, hypothesis = weather_language((*after, *before))
    sign = {"upward": 1, "downward": -1, "unspecified": 0}[hypothesis]
    if sign != independent:
        return None
    hour = pd.Timestamp(delivery).floor("h")
    duration = [0, 0, 0]
    for i, (site, key, _) in enumerate(variables):
        new_init, old_init = current[site, key][1].initialized, previous[site, key][1].initialized
        original = current[site, key][1].value - previous[site, key][1].value
        solar = key == "shortwave_radiation"
        threshold = thresholds["solar_revision" if solar else "wind_revision"]
        for offset in range(4):
            options = dict(index.get((iso(hour + offset * HOUR), site, key), ()))
            if new_init not in options or old_init not in options:
                break
            new, old = (options[k][1].value for k in (new_init, old_init))
            delta = new - old
            if abs(delta) < threshold or delta * original <= 0 or (solar and max(new, old) < 50):
                break
            duration[i] += 1
    shifts = np.asarray(after) - np.asarray(before)
    shifts[2] /= 50
    return variants["T07"], {
        "spread_hypothesis": sign,
        "revision_evidence": "supported",
        "weather_conflict": bool((shifts >= 1).any() and (shifts <= -1).any()),
        "expected_revision_hours": max(duration),
        "operational_source_ids": [r.event for _, r in news],
    }


class Runner:
    static_arms = ("T1", "T2", "T3", "T4", "T5", "T1_paraphrase")

    def __init__(self, config, manifest, sources, outcomes, *, engineering=False):
        self.cfg, self.manifest, self.sources, self.outcomes = config, manifest, sources, outcomes
        self.engineering = engineering
        self.native = NativeEngine(settings())
        self.memory = FrozenMemory()
        self.thresholds = json.loads(REVISION_LOCK.read_text(encoding="utf-8"))[
            "wind_and_solar_revision_thresholds"
        ]
        cols = [
            "delivery_start",
            "actual_price",
            "target_observed_at",
            DA,
            f"{DA}_available_at",
            *WEATHER,
            *(f"{name}_available_at" for name in WEATHER),
        ]
        self.panel = pd.read_parquet(
            PANEL,
            columns=cols,
            filters=[("delivery_start", "<", pd.Timestamp(config["issue_start"]))],
        ).set_index("delivery_start")
        self.cache, self.briefs, self.native_cache, self.warmed = {}, {}, {}, set()

    def brief(self, delivery, issue):
        cut = briefing_clock(delivery)
        if cut not in self.briefs:
            self.briefs[cut] = build(self.sources, delivery, self.cfg["text"], cutoff_limit=issue)
            while len(self.briefs) > 4:
                self.briefs.pop(next(iter(self.briefs)))
        return self.briefs[cut]

    def prewarm(self, delivery, clock):
        cut = briefing_clock(delivery)
        if cut > clock or cut in self.warmed:
            return False
        brief = self.brief(delivery, clock)
        encoder = self.native.encoder
        keys = set()
        for arm in self.static_arms:
            text = brief.statements[arm]
            if not text:
                continue
            item = _build_item_text(
                ItemTranslation(pd.Timestamp(cut).tz_localize(None), neutral(text)),
                columns=["target"],
                n_targets=1,
                context_length=self.cfg["context_quarters"],
                prediction_length=self.cfg["path_quarters"],
            )
            keys.update(
                (text, "marker" if tag >= 0 else "series")
                for text, tag in zip(item.texts, item.tags, strict=True)
                if text
            )
        if not keys:
            self.warmed.add(cut)
            return True
        identity = fingerprint([self.manifest["checkpoint_files"], sorted(keys)])
        folder = self.sources.path.parent / "text-cache"
        folder.mkdir(exist_ok=True)
        artifact = folder / f"{identity}.npz"
        ordered = sorted(keys)
        if artifact.exists():
            with np.load(artifact, allow_pickle=False) as data:
                for i, key in enumerate(ordered):
                    tensor = data[str(i)]
                    if not np.isfinite(tensor).all() or tensor.shape[-1] != encoder.spec.embed_dim:
                        raise ValueError("Invalid cached text embedding")
                    encoder.cached[key] = torch.from_numpy(tensor)
        else:
            # Encode separately to avoid padding every daily text up to the longest strategy.
            with torch.inference_mode():
                for key in ordered:
                    encoder._embed([key])
            with artifact.with_suffix(".tmp").open("wb") as file:
                np.savez(file, **{str(i): encoder.cached[k].numpy() for i, k in enumerate(ordered)})
            artifact.with_suffix(".tmp").replace(artifact)
        self.warmed.add(cut)
        return True

    def native_path(self, cutoff, history, mapping):
        time = pd.Timestamp(cutoff).tz_localize(None)
        # Reuse the CPU inference only when both the exact history and statements match.
        keys = {arm: (str(time), history.tobytes(), parts) for arm, parts in mapping.items()}
        pending = {}
        for arm, key in keys.items():
            if key not in self.native_cache:
                pending.setdefault(key, arm)
        if pending:
            item_ids = list(pending.values())
            cutoff_by_item = dict.fromkeys(item_ids, time)
            frame = context_frame(item_ids, [time] * len(item_ids), [history] * len(item_ids))
            prediction, _, elapsed, encode, _ = self.native.predict(
                frame,
                cutoff_by_item,
                {arm: mapping[arm] for arm in item_ids},
                self.cfg["path_quarters"],
                self.cfg["context_quarters"],
            )
            for key, arm in pending.items():
                self.native_cache[key] = prediction[prediction.item_id.eq(arm)][QCOLS].to_numpy()
            while len(self.native_cache) > 160:
                self.native_cache.pop(next(iter(self.native_cache)))
        else:
            elapsed = encode = 0.0
        return {arm: self.native_cache[key] for arm, key in keys.items()}, elapsed, encode

    def paths(self, issue, delivery, *, engineering_panel=False, qualified=False):
        started = perf_counter()
        f = {
            name: result(status="unavailable", reason="missing_anchor") for name in self.cfg["arms"]
        }
        index, current, previous, revisions, refs = issue_weather(self.sources, issue, delivery)
        panel, market_refs, conflict = market_frame(
            self.panel,
            self.sources,
            self.outcomes,
            issue,
            delivery,
            index,
            engineering_native=engineering_panel,
        )
        pos = len(panel) - 17
        anchor = panel[DA].iloc[pos]
        if not np.isfinite(anchor):
            return None, "auction_missing_or_conflicting"
        body = {
            "forecasts": f,
            "auction": float(anchor),
            "inputs": refs + market_refs,
            "model_hashes": self.manifest["local_files"],
            "revisions": revisions,
            "observatory": {
                "auction_conflicts": conflict,
                "latest_weather": [
                    {
                        "site": site,
                        "variable": key,
                        "value": row.value,
                        "previous": previous[site, key][1].value
                        if (site, key) in previous
                        else None,
                        "initialized": row.initialized,
                        "available": row.available,
                        "receipt": row.receipt,
                        "source": row.url,
                    }
                    for (site, key), (_, row) in sorted(current.items())
                ],
            },
            "regimes": [],
            "news_events": [],
        }
        f["DA"] = result(point=float(anchor))
        m = CausalMarket(panel)
        a = AdaptationMarket(m, self.cfg["context_quarters"], self.cfg["lead_minutes"])
        known = np.flatnonzero(panel.actual_price.notna())
        end = int(known[-1]) if len(known) else -1
        first = end + 1 - a.context
        if (
            first < 0
            or pos - end > self.cfg["path_quarters"]
            or (not np.isfinite(m.y[first : end + 1]).all())
        ):
            for name in f.keys() - {"DA"}:
                f[name] = result(status="unavailable", reason="missing_released_history")
            return body, ""
        h = pd.DatetimeIndex(m.time[first : end + 1])
        body["history_start"], body["history_end"] = iso(h[0]), iso(h[-1])
        retrieval_start = h[-1] - (self.memory.context_quarters - 1) * QUARTER
        body["retrieval_context_start"] = iso(retrieval_start)
        body["inputs"].append(
            {
                "source": "ID-AEP context",
                "available": iso(m.release[end]),
                "last_delivery": iso(h[-1]),
                "quarters": len(h),
            }
        )
        row = a.table(np.array([pos]))
        row["context_start"] = retrieval_start
        offset = pos - end - 1
        if len(row) != 1 or row.last_delivery.iloc[0] != h[-1]:
            raise ValueError("Frozen A06 context and release metadata differ")
        fixed_history = a.history(np.array([end]), spread=True)
        native_history = (
            m.y[first : end + 1]
            - m.visible(DA, np.arange(first, end + 1)[None, :], pd.DatetimeIndex([issue]))[0]
        ).astype(np.float32)
        body["numerical_context"] = {
            "native_spread_sha256": fingerprint(native_history.tobytes()),
            "adaptation_spread_sha256": fingerprint(fixed_history.tobytes()),
            "path_offset": offset,
        }
        if not np.isfinite(native_history).any() or not np.isfinite(fixed_history).any():
            for name in f.keys() - {"DA"}:
                f[name] = result(status="unavailable", reason="released_spread_history_missing")
            return body, ""
        key = (str(h[-1]), m.y[first : end + 1].tobytes(), fixed_history.tobytes())
        if key not in self.cache:
            with torch.inference_mode():
                latent = pool(self.native.pipe, a.history(np.array([end]), spread=False))
                q, _ = self.native.pipe.predict_quantiles(
                    fixed_history[:, None, :],
                    prediction_length=self.cfg["path_quarters"],
                    quantile_levels=list(Q),
                    cross_learning=False,
                    symmetric_averaging=False,
                    context_upsampling=False,
                    clip_nonnegative=False,
                    snap_integers=False,
                    nan_context_fallback=None,
                    batch_size=1,
                )
            self.cache = {key: (latent, q[0][0].float().cpu().numpy())}
        latent, numeric = self.cache[key]
        arrays = {"latent": latent, "prior": numeric[offset][None, :]}
        head, _ = predict(A06, row, arrays)
        _, encoded = predict(R_HEAD, row, arrays, return_encoding=True)
        analogue, regime_analogue, neighbors, meta = self.memory.search(row, encoded, latent)
        body["neighbors"] = neighbors
        f["A06"] = result(head[0])
        if analogue is not None:
            f["B5"] = result((head[0] + analogue + anchor) / 2)
            f["T8"] = result(np.round(analogue, 2) + anchor)
        slow, residuals = self.memory.delayed(issue, meta.get("regime", 0))
        f["DA"] = result(residuals[0] + anchor, point=float(anchor))
        if regime_analogue is not None:
            features = m.tabular(np.array([pos]), row, "F4")
            xgb = float(self.memory.xgb.inplace_predict(features)[0]) + anchor
            points = np.array([anchor, head[0, 3], regime_analogue[3] + anchor, xgb, np.nan])
            mass = mask_softmax(-np.nan_to_num(slow, nan=35) / 8, np.isfinite(points))
            q = points[:, None] + residuals
            q[1], q[2] = head[0], regime_analogue + anchor
            f["B8"] = result(mass @ np.nan_to_num(q), point=float(mass @ np.nan_to_num(points)))
            body["B8_weights"] = mass.tolist()
        if anchor < 0:
            body["regimes"].append("negative_auction")
        if (
            abs(revisions.get("wind_speed_100m", 0))
            >= self.cfg["inference"]["wind_revision_threshold_ms"]
        ):
            body["regimes"].append("wind_revision")
        if (
            abs(revisions.get("shortwave_radiation", 0))
            >= self.cfg["inference"]["solar_revision_threshold_wm2"]
        ):
            body["regimes"].append("solar_revision")
        cut = briefing_clock(delivery)
        brief = self.brief(delivery, issue)
        body["inputs"].extend(brief.refs)
        body["observatory"]["briefing_cutoff"] = brief.cutoff
        body["observatory"]["structured_evidence"] = brief.records
        news_rows = self.sources.visible(cut, delivery, delivery + QUARTER, latest=True)
        news = operational(news_rows, delivery, cut)
        body["news_events"] = sorted({row.event for _, row in news})
        body["observatory"]["operational_notices"] = [
            {
                "source": row.source,
                "url": row.url,
                "published": row.published,
                "available": row.available,
                "event": row.event,
                "variable": row.variable,
            }
            for _, row in news
        ]
        body["inputs"].extend(references(news))
        ready = cut in self.warmed or self.engineering
        mapping = {
            "S0": (),
            **{arm: neutral(brief.statements[arm]) if ready else () for arm in self.static_arms},
        }
        if qualified and news and brief.active and ready:
            mapping["T6"] = neutral(add_news(brief, news, self.cfg["text"]["maximum_news_facts"]))
        if analogue is not None:
            mapping["T7"] = neutral(analogue_text(analogue))
            origin = SimpleNamespace(last_delivery=h[-1], delivery=pd.Timestamp(delivery))
            evidence = dict(
                zip(
                    ("analogue_low", "analogue_median", "analogue_high"),
                    analogue[[0, 3, 6]],
                    strict=True,
                )
            )
            arm = candidate_arms()["analogue_waypoint"]
            parts, reason, _ = make_statements(
                origin,
                evidence,
                analogue_text(analogue),
                arm,
                self.cfg["path_quarters"],
                1,
            )
            mapping["analogue_waypoint"] = parts
            body["observatory"]["analogue_abstention"] = reason
        corroboration, supporting = net_load_support(self.sources, issue, delivery)
        supported = legacy_weather(
            index,
            current,
            previous,
            self.thresholds,
            delivery,
            corroboration,
            news,
        )
        if supported:
            body["inputs"].extend(references(supporting))
        origin = SimpleNamespace(last_delivery=h[-1], delivery=pd.Timestamp(delivery))
        legacy_reasons = {}
        for arm in ("vocab_duration", "constrained"):
            if supported is None:
                mapping[arm], legacy_reasons[arm] = (), "independent_direction_unavailable"
                continue
            text, evidence = supported
            parts, reason, _ = make_statements(
                origin,
                evidence,
                text,
                candidate_arms()[arm],
                self.cfg["path_quarters"],
                1,
            )
            mapping[arm], legacy_reasons[arm] = parts, reason
        forecasts, runtime, encoding = self.native_path(h[-1], native_history, mapping)
        for arm, path in forecasts.items():
            parts = mapping[arm]
            reason = (
                ""
                if parts or arm == "S0"
                else (
                    "briefing_embedding_not_ready"
                    if arm in self.static_arms and not ready
                    else legacy_reasons[arm]
                    if arm in legacy_reasons
                    else body["observatory"].get("analogue_abstention", "no_eligible_briefing")
                    if arm == "analogue_waypoint"
                    else "no_eligible_briefing"
                )
            )
            f[arm] = result(
                path[offset] + anchor,
                status="ok" if not reason else "abstained",
                parts=parts,
                reason=reason,
                seconds=runtime / len(forecasts),
            )
        f["T0"] = f["S0"]
        if "T6" not in mapping:
            f["T6"] = result(status="not_qualified", reason="separate_news_registration_required")
        if "T6" in mapping and f["B5"]["point"] is not None:
            increment = f["T6"]["point"] - f["T1"]["point"]
            f["B5_plus_news"] = result(np.asarray(f["B5"]["quantiles"]) + increment)
        else:
            f["B5_plus_news"] = result(
                status="not_qualified",
                reason="qualified_matched_news_unavailable",
            )
        body["elapsed_seconds"] = perf_counter() - started
        body["embedding_seconds"] = encoding
        return body, ""
