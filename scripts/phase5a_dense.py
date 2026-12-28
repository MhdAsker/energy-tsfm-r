"""Extend the frozen Phase 4/5 forecast arms to all eligible 2026 issue times."""

import hashlib
import json
from itertools import groupby
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from phase3_data import ROOT as PHASE3
from phase3_data import Corpus
from phase4_memory import CAL, FUND
from phase4_memory import ROOT as PHASE4
from phase5_replay import Study
from phase5_signals import EXPERTS, ROUTES
from phase5_signals import ROOT as PHASE5
from phase5a_lock import load_phase5_gate, policies, relevance_features
from phase5a_zero_shot import CONFIG, ROOT
from run_phase2 import json_file, save_frame
from threadpoolctl import threadpool_limits

from energy_tsfm_r.data.features.forecasting import DA
from energy_tsfm_r.evaluation.phase2 import QCOLS
from energy_tsfm_r.models.online_fusion import (
    DelayedFeedback,
    combine_quantiles,
    mask_softmax,
    normalize_weights,
    soft_trajectory,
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

MID = 3


def anchored_distance(archive, query, fit, archive_time, query_time, width=48):
    """Keep the original issue cadence while admitting the current query's features."""
    reference = archive[fit]
    valid = np.isfinite(reference).any(axis=0)
    centers, scales = np.zeros(archive.shape[1]), np.ones(archive.shape[1])
    centers[valid] = np.nanmedian(reference[:, valid], axis=0)
    low, high = np.nanquantile(reference[:, valid], [0.25, 0.75], axis=0)
    scales[valid] = np.maximum(high - low, 1e-5)
    original = np.nan_to_num(np.clip((archive - centers) / scales, -8, 8))
    current = np.nan_to_num(np.clip((query - centers) / scales, -8, 8))
    original[:, ~valid] = 0
    current[:, ~valid] = 0
    moments = np.vstack((np.zeros((1, archive.shape[1])), np.cumsum(original, axis=0)))
    right = np.searchsorted(archive_time, query_time, side="left")
    left = np.maximum(right - width + 1, 0)
    mean = (moments[right] - moments[left] + current) / (right - left + 1)[:, None]
    return np.sqrt(np.mean(mean**2, axis=1))


def batch_distance(vectors, query, pool):
    product = vectors.values[query] @ vectors.values[pool].T
    squared = vectors.norm2[query, None] + vectors.norm2[pool] - 2 * product
    return np.sqrt(np.maximum(squared, 0))


def fill_spreads(values):
    present = np.isfinite(values)
    supported = present.any(axis=1)
    center = np.zeros(len(values), dtype=values.dtype)
    center[supported] = np.nanmedian(values[supported], axis=1)
    return np.where(present, values, center[:, None])


class Dense:
    def __init__(self):
        begun = perf_counter()
        self.cfg = yaml.safe_load(CONFIG.read_text())
        self.freeze = json.loads((ROOT / "frozen.json").read_text())
        if self.freeze["config_sha256"] != hashlib.sha256(CONFIG.read_bytes()).hexdigest():
            raise ValueError("Phase 5A configuration differs from the frozen policy")
        self.phase5 = json.loads((PHASE5 / "frozen.json").read_text())
        if (
            self.phase5["selected_route"] != "latent_regime"
            or self.phase5["error_policy"] != "slow_ewma-8"
        ):
            raise ValueError(
                "dense replay needs the recorded Phase 5 route and feedback configuration"
            )
        self.study = Study()
        self.stream = self.study.stream(self.phase5["selected_route"])
        self.relevance = joblib.load(ROOT / "retrieval-relevance.joblib")
        self.market = Corpus()
        self.rows, arrays = self.market.load("evaluation")
        self.rows["episode_id"] = "de-idaep-" + self.rows.delivery.dt.strftime("%Y%m%dT%H%MZ")
        self.t = timestamps(self.rows.issue)
        p3 = pd.read_parquet(PHASE3 / "census.parquet")
        aligned = p3.pivot(index="delivery", columns="experiment", values="point").reindex(
            self.rows.delivery
        )
        self.baselines = aligned
        self.q_a06 = (
            p3[p3.experiment.eq("A06")]
            .set_index("delivery")
            .reindex(self.rows.delivery)[QCOLS]
            .to_numpy()
        )
        self.q_prior = arrays["prior"] + self.rows.auction.to_numpy()[:, None]
        np.testing.assert_array_equal(aligned.A00, self.rows.auction)
        np.testing.assert_array_equal(aligned.A06, self.q_a06[:, MID])
        self.archive = pd.read_parquet(PHASE4 / "episodes.parquet")
        with np.load(PHASE4 / "features.npz") as cached:
            history = dict(cached)
        m = self.market.market.market
        end = self.rows.end_index.to_numpy()
        context = history["spread"].shape[1]
        self.rows["context_start"] = m.time[end - context + 1]
        flags = self.rows[list(FUND)].notna().mean(axis=1).to_numpy()
        self.quality = flags
        self.rows["index_candidate"] = False
        catalog = pd.concat((self.archive, self.rows), ignore_index=True)
        self.archive_n = len(self.archive)
        self.idx = TemporalIndex(catalog)
        self.idx_month = (
            self.archive.delivery.dt.year * 100 + self.archive.delivery.dt.month
        ).to_numpy()
        self.replay_init = (self.archive.memory_release < "2024-01-01").to_numpy()
        self.archive_quality = self.archive.completeness.to_numpy()
        self.spread = self.archive.spread.to_numpy()
        self.error = self.archive.chronological_residual.to_numpy()
        self.archive_t = timestamps(self.archive.issue)
        self.state = joblib.load(PHASE5 / "regime-model.joblib")
        self.rule, self.hybrid, self.latent, self.cov_drift, self.latent_drift = self.regimes(
            history["latent"], arrays["latent"]
        )
        _, encoding = predict(
            PHASE4 / "historical-models/20230701/head.pt",
            self.rows,
            arrays,
            self.market.device,
            return_encoding=True,
        )
        self.vectors = {
            "adapted": Vectors(
                standardized(
                    np.vstack((history["adapted"], encoding)),
                    np.r_[self.replay_init, np.zeros(len(self.rows), dtype=bool)],
                )
            ),
            "fundamental": self.standard_vector(FUND + CAL),
            "calendar": self.standard_vector(CAL),
            "state": Vectors(np.vstack((self.archive_hybrid, self.hybrid)).astype(np.float32)),
        }
        short = 24
        locations = end[:, None] + np.arange(1 - short, 1)
        query_spread = m.y[locations].astype(np.float32) - m.visible(
            DA, locations, m.release[end]
        ).astype(np.float32)
        past = fill_spreads(history["spread"][:, -short:])
        spread_scale = np.std(past[np.unique(self.archive.history_key[self.replay_init])])
        norm = max(spread_scale, 1) * np.sqrt(short)
        self.raw = Vectors(
            np.vstack((past[self.archive.history_key], fill_spreads(query_spread))) / norm
        )
        self.old = pd.Index(self.study.rows.delivery).get_indexer(self.rows.delivery)
        self.g10, self.g10_recipe = load_phase5_gate("G10")
        self.g14, self.g14_recipe = load_phase5_gate("G14")
        original_x = self.stream.matrix(self.g14_recipe["inputs"], self.g14_recipe["regime"])
        original_w = self.g14.weights(original_x, self.stream.mask)
        self.original_smoothed = soft_trajectory(
            original_w, self.stream.mask, self.phase5["full_smoothing"]
        )
        self.delay = self.delayed()
        self.phase4 = json.loads((PHASE4 / "frozen.json").read_text())
        self.prepare_seconds = perf_counter() - begun

    def standard_vector(self, columns):
        data = np.vstack((self.archive[list(columns)], self.rows[list(columns)]))
        use = np.r_[self.replay_init, np.zeros(len(self.rows), dtype=bool)]
        return Vectors(standardized(data, use))

    def regimes(self, archive_latent, query_latent):
        old_inputs = regime_inputs(self.archive)
        new_inputs = regime_inputs(self.rows)
        old_z = self.state.pca.transform(archive_latent)
        new_z = self.state.pca.transform(query_latent)
        fit = self.state.mask
        cv = anchored_distance(old_inputs[:, :7], new_inputs[:, :7], fit, self.archive_t, self.t)
        latent_shift = anchored_distance(old_z, new_z, fit, self.archive_t, self.t)
        archived, _ = self.state.transform(self.archive, archive_latent)
        self.archive_hybrid = archived["hybrid"]
        rule = self.state.economic(new_inputs, cv)
        latent = np.clip(new_z / self.state.latent_scale, -8, 8)
        hybrid = self.state.hybrid_gmm.predict_proba(np.column_stack((2 * rule, latent)))
        return rule, hybrid, latent, cv, latent_shift

    def delayed(self):
        s, stream = self.study, self.stream
        queue = DelayedFeedback(
            len(EXPERTS), s.cfg["decays"], s.cfg["fixed_share"], s.error_reference
        )
        old_class = s.rule.argmax(axis=1)
        issue_class = self.rule.argmax(axis=1)
        old_pos = 0
        error_data, q_data, cusum, last = [], [], [], []
        prior = -1
        for i, t in enumerate(self.t):
            while old_pos < len(s.timestamps) and s.timestamps[old_pos] < t:
                queue.submit(
                    s.timestamps[old_pos],
                    old_pos,
                    s.publish[old_pos],
                    stream.points[old_pos],
                    stream.quantiles[old_pos],
                    old_class[old_pos],
                )
                old_pos += 1
            queue.advance(t, s.y.__getitem__)
            if queue.released != prior:
                feedback = np.stack([queue.snapshot(j)[0] for j in range(self.rule.shape[1])])
                quantiles = queue.residual_quantiles()
                prior = queue.released
            error_data.append(feedback[issue_class[i]])
            q_data.append(quantiles)
            cusum.append(queue.cusum.state)
            last.append(queue.last_release)
        result = tuple(np.asarray(x) for x in (error_data, q_data, cusum, last))
        dense_match = self.old >= 0
        np.testing.assert_allclose(
            result[0][dense_match],
            stream.feedback[self.old[dense_match]],
            rtol=2e-6,
            atol=1e-5,
            equal_nan=True,
        )
        return result

    def neighbors(self, rows):
        n = len(rows)
        q = np.full((n, 2, len(QCOLS)), np.nan)
        d = np.full((n, 2, 8), np.nan)
        ids = np.full((n, 2, 8), -1, dtype=int)
        correction = np.full(n, np.nan)
        base = self.study.arrays
        old = self.old[rows]
        existing = old >= 0
        for slot, route in enumerate((0, ROUTES.index("latent_regime"))):
            q[existing, slot] = base["analog_quantiles"][old[existing], route]
            d[existing, slot] = base["retrieval_features"][old[existing], route]
            ids[existing, slot] = base["ranks"][old[existing], route, :8]
        correction[existing] = base["residual"][old[existing], 0]
        query_index = rows + self.archive_n
        released = np.searchsorted(self.idx.releases, self.idx.issue[query_index], side="right")
        starts = self.idx.start[query_index]
        anchor = self.rows.auction.to_numpy()
        for _, group in groupby(np.flatnonzero(~existing), key=lambda j: (released[j], starts[j])):
            block = np.asarray(list(group))
            outside = query_index[block]
            pool = self.idx.eligible(outside[0])
            np.testing.assert_array_equal(pool, self.idx.eligible(outside[-1]))
            valid = self.idx.residual_ok[pool]
            for start in range(0, len(block), self.cfg["retrieval_batch"]):
                take = block[start : start + self.cfg["retrieval_batch"]]
                jj = query_index[take]
                a = batch_distance(self.vectors["adapted"], jj, pool)
                market = batch_distance(self.vectors["fundamental"], jj, pool)
                cal = batch_distance(self.vectors["calendar"], jj, pool)
                state = batch_distance(self.vectors["state"], jj, pool)
                residual = batch_distance(self.raw, jj, pool[valid])
                for j, k in enumerate(take):
                    residual_ix, _ = self.idx.ranked(pool[valid], residual[j], 36, 3)
                    correction[k] = self.error[residual_ix].mean() if len(residual_ix) else 0
                    for arm, distance in enumerate(
                        (a[j], 0.50 * a[j] + 0.20 * market[j] + 0.25 * state[j] + 0.05 * cal[j])
                    ):
                        picked, ds = self.idx.ranked(pool, distance, 36, 50)
                        if not len(picked):
                            continue
                        w = weights(ds, 0.25)
                        targets = self.spread[picked]
                        q[k, arm] = anchor[rows[k]] + weighted_quantiles(targets, w)
                        d[k, arm] = [
                            ds[0],
                            w @ ds,
                            np.sqrt(w @ ((targets - w @ targets) ** 2)),
                            1 / (w @ w),
                            len(pool),
                            np.unique(self.idx_month[picked]).size,
                            w @ self.archive_quality[picked],
                            len(picked),
                        ]
                        ids[k, arm, : min(8, len(picked))] = picked[:8]
        return q, d, ids, correction

    def monthly(self, i):
        q, diagnostics, evidence, residual = self.neighbors(i)
        anchor = self.rows.auction.to_numpy()[i]
        a06 = self.q_a06[i]
        points = np.column_stack(
            (
                anchor,
                a06[:, MID],
                q[:, 1, MID],
                self.baselines.A01.to_numpy()[i],
                np.full(len(i), np.nan),
            )
        )
        mask = np.isfinite(points)
        delivered, past_q, error_drift, last_release = self.delay
        quantiles = points[:, :, None] + past_q[i]
        quantiles[:, 1] = a06
        quantiles[:, 2] = q[:, 1]
        stream = self.stream
        reference = (self.study.rows.issue < self.study.first).to_numpy()
        forecast_drift = anchored_distance(
            stream.points[:, 1:4] - self.study.anchor[:, None],
            points[:, 1:4] - anchor[:, None],
            reference,
            self.study.timestamps,
            self.t[i],
        )
        retrieval_drift = anchored_distance(
            stream.coverage[:, :3],
            diagnostics[:, 1, :3],
            reference,
            self.study.timestamps,
            self.t[i],
        )
        age = (self.t[i] - last_release[i].astype(float)) / 3.6e12
        blocks = {
            "fund": self.rows[list(FUND + CAL)].iloc[i].to_numpy(),
            "regime": self.rule[i],
            "context": self.latent[i],
            "confidence": np.column_stack((diagnostics[:, 1], self.quality[i])),
            "errors": np.column_stack((delivered[i], age)),
            "uncertainty": np.column_stack(
                (quantiles[:, :4, -1] - quantiles[:, :4, 0], np.nanstd(points, axis=1))
            ),
            "drift": np.column_stack(
                (self.cov_drift[i], self.latent_drift[i], forecast_drift, error_drift[i])
            ),
            "retrieval_drift": retrieval_drift[:, None],
        }
        full = self.g14.weights(
            np.column_stack([blocks[k] for k in self.g14_recipe["inputs"]]), mask
        )
        prior = np.searchsorted(self.study.timestamps, self.t[i], side="left") - 1
        factor = self.phase5["full_smoothing"]
        blend_full = normalize_weights(
            (1 - factor) * full + factor * self.original_smoothed[prior], mask
        )
        weights_by_arm = {
            "B6": normalize_weights(np.ones(5), mask),
            "B7": normalize_weights(np.asarray(self.phase5["static_weights"]), mask),
            "B8": mask_softmax(-np.nan_to_num(delivered[i, 5:10], nan=35) / 8, mask),
            "B9": self.g10.weights(self.hybrid[i], mask),
            "B10": blend_full,
        }
        forecasts = {
            "B0": (anchor, quantiles[:, 0]),
            "B1": (self.baselines.ridge_archive.to_numpy()[i], None),
            "B2": (points[:, 3], quantiles[:, 3]),
            "B3_path": (self.q_prior[i, MID], self.q_prior[i]),
            "B4": (a06[:, MID], a06),
            "B5": ((a06[:, MID] + q[:, 0, MID]) / 2, (a06 + q[:, 0]) / 2),
            "R10_residual": (a06[:, MID] + 0.10 * residual, a06 + 0.10 * residual[:, None]),
            "analogue_fixed": (q[:, 0, MID], q[:, 0]),
            "analogue_regime": (q[:, 1, MID], q[:, 1]),
        }
        for name, w in weights_by_arm.items():
            forecasts[name] = (
                (w * np.nan_to_num(points)).sum(axis=1),
                combine_quantiles(w, quantiles),
            )
        features = relevance_features(
            diagnostics[:, 0], self.quality[i], a06, q[:, 0], self.rule[i]
        )
        probability = self.relevance.predict_proba(features)[:, 1]
        forecasts.update(
            policies(a06, q[:, 0], anchor, self.rule[i], features, probability, self.freeze)
        )
        core = self.rows.iloc[i][
            [
                "issue",
                "delivery",
                "episode_id",
                "lead_minutes",
                "actual",
                "auction",
                "target_release",
                "last_release",
                "auction_release",
                "weather_release",
                "wind_speed_ms",
                "shortwave_radiation_wm2",
                "spread_volatility",
                "wind_speed_ms_ramp",
                "shortwave_radiation_wm2_ramp",
                "auction_delta_4",
            ]
        ]
        values = {f"{arm}_point": point for arm, (point, _) in forecasts.items()}
        values.update(
            {
                f"{arm}_{key}": qq[:, j]
                for arm, (_, qq) in forecasts.items()
                if qq is not None
                for j, key in enumerate(QCOLS)
            }
        )
        values.update({f"regime_{j}": self.rule[i, j] for j in range(self.rule.shape[1])})
        values.update(
            {
                f"w_{arm}_{expert}": w[:, j]
                for arm, w in weights_by_arm.items()
                for j, expert in enumerate(EXPERTS)
            }
        )
        values.update(
            retrieval_probability=probability,
            nearest=diagnostics[:, 0, 0],
            analogue_disagreement=diagnostics[:, 0, 2],
            effective_neighbors=diagnostics[:, 0, 3],
            historical_months=diagnostics[:, 0, 5],
            eligible_analogues=diagnostics[:, 0, 4],
            completeness=self.quality[i],
            last_feedback_release=pd.to_datetime(last_release[i], utc=True),
            evidence_fixed=evidence[:, 0].tolist(),
            evidence_regime=evidence[:, 1].tolist(),
        )
        return pd.concat((core.reset_index(drop=True), pd.DataFrame(values)), axis=1)


def main():
    if not (ROOT / "frozen.json").exists():
        raise FileNotFoundError("Run phase5a_lock.py before dense evaluation")
    started = perf_counter()
    model = Dense()
    folder = ROOT / "dense-months"
    folder.mkdir(exist_ok=True)
    digest = hashlib.sha256()
    for path in (
        CONFIG,
        ROOT / "frozen.json",
        ROOT / "retrieval-relevance.joblib",
        PHASE3 / "census.parquet",
        PHASE4 / "episodes.parquet",
        PHASE4 / "features.npz",
        PHASE5 / "signals.npz",
        PHASE5 / "gates/G10.pt",
        PHASE5 / "gates/G14.pt",
        PHASE5 / "regime-model.joblib",
    ):
        digest.update(path.read_bytes())
    context = {
        "signature": digest.hexdigest(),
        "cache": model.market.identity,
        "n": len(model.rows),
    }
    manifest = folder / "run.json"
    if manifest.exists() and json.loads(manifest.read_text()) != context:
        raise ValueError("dense checkpoint lineage changed")
    json_file(manifest, context)
    recent = []
    elapsed_months = {}
    for month, rows in model.rows.groupby(model.rows.delivery.dt.strftime("%Y-%m"), sort=True):
        path = folder / f"{month}.parquet"
        count = len(rows)
        if not path.exists():
            begin = perf_counter()
            result = model.monthly(rows.index.to_numpy())
            save_frame(path, result)
            elapsed_months[month] = perf_counter() - begin
        record = pd.read_parquet(path)
        pd.testing.assert_series_equal(record.delivery, rows.delivery.reset_index(drop=True))
        recent.append(record)
        print(f"Dense replay {month}: {count:,} products", flush=True)
    result = pd.concat(recent, ignore_index=True)
    reference = pd.read_parquet(PHASE5 / "forecasts.parquet").query("sample == 'archive_replay'")
    for arm, other in [
        ("B5", "G04"),
        ("B6", "G06"),
        ("B7", "G07"),
        ("B8", "G08"),
        ("B9", "G10"),
        ("B10", "G14"),
    ]:
        targets = reference[reference.experiment.eq(other)].set_index("delivery")
        np.testing.assert_allclose(
            result.set_index("delivery").loc[targets.index, f"{arm}_point"],
            targets.point,
            atol=0.015,
            rtol=3e-5,
            err_msg=arm,
        )
    save_frame(ROOT / "dense-forecasts.parquet", result)
    json_file(
        ROOT / "dense-compute.json",
        {
            **context,
            "setup_seconds": model.prepare_seconds,
            "monthly_seconds_this_pass": elapsed_months,
            "wall_seconds_this_pass": perf_counter() - started,
            "rows": len(result),
            "reproduced_phase5_origins": reference[reference.experiment.eq("G04")].shape[0],
            "target_information": "Phase 5 feedback cadence and release ordering held fixed",
        },
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        main()
