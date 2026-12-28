"""Causal episode replay that supplies forecast gates with released branch feedback."""

import json
from time import perf_counter

import numpy as np
import pandas as pd
import yaml
from phase4_memory import CAL, FUND
from phase5_signals import CONFIG, EXPERTS, ROOT, ROUTES

from energy_tsfm_r.evaluation.phase2 import QCOLS, Q
from energy_tsfm_r.models.online_fusion import DelayedFeedback
from energy_tsfm_r.regimes.phase5 import CausalDrift

MEDIAN = Q.index(0.5)
REGIMES = ("rule", "gmm", "hmm", "latent", "hybrid")


class Study:
    def __init__(self):
        self.cfg = yaml.safe_load(CONFIG.read_text())
        self.rows = pd.read_parquet(ROOT / "origins.parquet")
        self.arrays = dict(np.load(ROOT / "signals.npz"))
        self.cert = json.loads((ROOT / "signal-lineage.json").read_text())
        self.y, self.anchor = (self.rows[key].to_numpy() for key in ("actual", "auction"))
        self.train = self.rows.gate_train.to_numpy()
        self.val = self.rows.gate_validation.to_numpy()
        self.test = self.rows.gate_evaluation.to_numpy()
        self.cutoff = pd.Timestamp(self.cfg["evaluation_start"])
        self.first = pd.Timestamp(self.cfg["regime_fit_cutoff"])
        cold = (self.rows.target_release < self.first).to_numpy()
        error = np.abs(self.y[cold] - self.anchor[cold])
        self.error_reference = (float(np.mean(error)), float(np.std(error)))
        self.timestamps = pd.DatetimeIndex(self.rows.issue).as_unit("ns").asi8
        self.publish = pd.DatetimeIndex(self.rows.target_release).as_unit("ns").asi8
        self.base = self.rows[QCOLS].to_numpy()
        self.rule = self.arrays["rule"]
        self.primary = self.rows.evaluation_query.to_numpy()

    def choose_route(self):
        records = []
        for j, route in enumerate(ROUTES):
            analogous = self.arrays["analog_quantiles"][self.val, j, MEDIAN]
            for strength in [0.0, 0.25, 0.50, 0.75, 1.0]:
                b = self.base[self.val, MEDIAN]
                f = b + strength * np.nan_to_num(analogous - b)
                records.append(
                    {
                        "route": route,
                        "strength": strength,
                        "validation_mae": np.abs(self.y[self.val] - f).mean(),
                    }
                )
        table = pd.DataFrame(records).sort_values("validation_mae", kind="stable")
        table.to_csv(ROOT / "retrieval-validation.csv", index=False)
        soft = table[~table.route.isin(["fixed", "learned", "market"]) & table.strength.gt(0)]
        # R15's Phase 4 metric was fitted through 2024, overlapping the gate's training labels.
        eligible = table[table.route != "learned"]
        return str(eligible.iloc[0].route), soft.iloc[0].to_dict(), table

    def stream(self, route, *, variant="full", drop=()):
        return IssueStream(self, route, variant=variant, drop=drop)


class IssueStream:
    def __init__(self, study, route, *, variant, drop):
        started = perf_counter()
        self.study, self.route = study, route
        a = study.arrays
        index = ROUTES.index(route)
        analog = a["analog_quantiles"][:, index]
        backbone = {"full": study.base, "random": a["random"], "prior": a["prior"]}[variant]
        n = len(study.rows)
        self.quantiles = np.full((n, len(EXPERTS), len(Q)), np.nan)
        self.quantiles[:, 1] = backbone
        self.quantiles[:, 2] = analog
        self.points = np.column_stack(
            (study.anchor, backbone[:, MEDIAN], analog[:, MEDIAN], a["xgb"], np.full(n, np.nan))
        )
        for k in drop:
            branch = EXPERTS.index(k)
            self.points[:, branch] = np.nan
            self.quantiles[:, branch] = np.nan
        self.mask = np.isfinite(self.points)
        if not self.mask.any(axis=-1).all():
            raise ValueError("no point-in-time expert")
        self.coverage = a["retrieval_features"][:, index]
        self.feedback = np.full((n, (len(study.cfg["decays"]) + 6) * len(EXPERTS)), np.nan)
        self.fixed_share = np.zeros_like(self.points)
        self.error_drift = np.zeros(n)
        self.pending = np.zeros(n, dtype="int32")
        self.released_now = np.zeros(n, dtype="int32")
        self.last_release = np.full(n, pd.NaT.value, dtype=np.int64)
        online = DelayedFeedback(
            len(EXPERTS), study.cfg["decays"], study.cfg["fixed_share"], study.error_reference
        )
        dominant = study.rule.argmax(axis=1)
        for j, stamp in enumerate(study.timestamps):
            events = online.advance(stamp, study.y.__getitem__)
            self.released_now[j] = len(events)
            if online.last_release is not None:
                self.last_release[j] = online.last_release
            self.feedback[j], self.fixed_share[j] = online.snapshot(dominant[j])
            self.error_drift[j] = online.cusum.state
            self.pending[j] = len(online.pending)
            estimated = online.residual_quantiles()
            for i in np.flatnonzero(self.mask[j] & ~np.isfinite(self.quantiles[j]).all(axis=-1)):
                self.quantiles[j, i] = self.points[j, i] + estimated[i]
            online.submit(
                stamp, j, study.publish[j], self.points[j], self.quantiles[j], dominant[j]
            )
        self.duration = perf_counter() - started
        monitor = CausalDrift(width=48)
        reference = (study.rows.issue < study.first).to_numpy()
        forecast_divergence = monitor.transform(
            self.points[:, 1:4] - study.anchor[:, None], reference
        )
        confidence_shift = monitor.transform(self.coverage[:, :3], reference)
        self.drift = np.column_stack(
            (a["cov_drift"], a["latent_drift"], forecast_divergence, self.error_drift)
        )
        self.retrieval_drift = confidence_shift[:, None]
        self.blocks = self.build_blocks()

    def build_blocks(self):
        a = self.study.arrays
        fund = self.study.rows[list(FUND + CAL)].to_numpy()
        historical_age = (self.study.timestamps - self.last_release.astype(float)) / 3.6e12
        historical_age[self.last_release == pd.NaT.value] = np.nan
        finite = self.mask.sum(axis=1)
        points = np.where(self.mask, self.points, 0)
        mean = points.sum(axis=1) / finite
        dispersion = np.sqrt(
            (np.where(self.mask, self.points - mean[:, None], 0) ** 2).sum(axis=1) / finite
        )
        widths = self.quantiles[:, :, -1] - self.quantiles[:, :, 0]
        return {
            "fund": fund,
            "context": a["latent_projection"],
            "confidence": np.column_stack((self.coverage, self.study.rows.completeness)),
            "errors": np.column_stack((self.feedback, historical_age)),
            "uncertainty": np.column_stack((widths[:, :4], dispersion)),
            "drift": self.drift,
            "retrieval_drift": self.retrieval_drift,
        }

    def matrix(self, inputs, regime):
        return np.column_stack(
            [self.study.arrays[regime] if n == "regime" else self.blocks[n] for n in inputs]
        )

    def blend(self, weights):
        return (np.nan_to_num(self.points) * weights).sum(axis=1)
