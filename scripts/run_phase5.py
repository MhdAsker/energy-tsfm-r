"""Fit, lock and evaluate regime-aware fusion on chronological expert forecasts."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from phase4_memory import ROOT as PHASE4
from phase5_replay import MEDIAN, REGIMES, Study
from phase5_signals import CONFIG, EXPERTS, ROOT, ROUTES
from run_phase2 import json_file
from scipy.optimize import linprog
from scipy.sparse import eye, hstack, vstack
from threadpoolctl import threadpool_limits

from energy_tsfm_r.evaluation.phase2 import QCOLS, Q
from energy_tsfm_r.models.online_fusion import (
    combine_quantiles,
    hard_trajectory,
    mask_softmax,
    normalize_weights,
    soft_trajectory,
)
from energy_tsfm_r.models.phase5_gate import fit_gate, training_rows

FULL = (
    "fund",
    "regime",
    "context",
    "confidence",
    "errors",
    "uncertainty",
    "drift",
    "retrieval_drift",
)
GAIN_INPUTS = ("regime", "context", "confidence", "uncertainty", "errors", "drift")
SETTINGS = {"hidden": 0, "loss": "mae", "smooth": 0.0}
KEYS = ["issue", "delivery", "lead_minutes"]


def static_ensemble(points, actual, available):
    observed = available.any(axis=0)
    forecast = np.where(available, points, points[:, :1])[:, observed]
    n, m = forecast.shape
    losses = hstack([forecast, -eye(n)])
    bound_matrix = vstack([losses, hstack([-forecast, -eye(n)])]).tocsr()
    result = linprog(
        np.r_[np.zeros(m), np.full(n, 1 / n)],
        A_ub=bound_matrix,
        b_ub=np.r_[actual, -actual],
        A_eq=[np.r_[np.ones(m), np.zeros(n)]],
        b_eq=[1],
        bounds=(0, None),
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"static validation ensemble failed: {result.message}")
    output = np.zeros(points.shape[1])
    output[observed] = result.x[:m]
    return output


def era_rows(study, cutoff):
    eligible = training_rows(study.rows, cutoff=cutoff)
    return eligible & (study.rows.issue >= study.first).to_numpy()


def weight_policy(weights, mask, alpha):
    prior = normalize_weights(np.ones_like(weights), mask)
    return normalize_weights((1 - alpha) * weights + alpha * prior, mask)


class Bench:
    def __init__(self, study):
        begin = perf_counter()
        self.study = study
        self.route, self.aware, _ = study.choose_route()
        self.streams = {}
        self.stream = self.get_stream(self.route)
        self.points, self.quantiles, self.weights = {}, {}, {}
        self.learned = {}
        self.trials = []
        self.fit_times = []
        self.stream_seconds = perf_counter() - begin
        self.validation_mae = {}
        self.dev = era_rows(study, pd.Timestamp(study.cfg["validation_start"]))
        self.pre = era_rows(study, study.cutoff)
        self.model_dir = ROOT / "gates"
        self.model_dir.mkdir(exist_ok=True)

    def get_stream(self, route, variant="full", drop=()):
        key = route, variant, drop
        if key not in self.streams:
            self.streams[key] = self.study.stream(route, variant=variant, drop=drop)
        return self.streams[key]

    def error(self, points):
        return float(np.mean(np.abs(points[self.study.val] - self.study.y[self.study.val])))

    def register(self, name, stream, w, *, mixture=False):
        self.points[name] = stream.blend(w)
        self.quantiles[name] = combine_quantiles(w, stream.quantiles, mixture=mixture)
        self.weights[name] = w

    def register_points(self, name, points, quantiles):
        self.points[name], self.quantiles[name] = points, quantiles

    def single(self, key, stream, branch):
        w = np.zeros_like(stream.points)
        w[:, EXPERTS.index(branch)] = 1
        self.register(key, stream, normalize_weights(w, stream.mask))

    def train(self, name, stream, matrix, settings, train):
        started = perf_counter()
        gate = fit_gate(
            matrix[train],
            stream.points[train],
            stream.mask[train],
            stream.quantiles[train],
            self.study.y[train],
            cfg=self.study.cfg,
            settings=settings,
        )
        self.fit_times.append(
            {
                "arm": name,
                "n": int(train.sum()),
                "seconds": perf_counter() - started,
                "parameters": gate.package()["parameters"],
            }
        )
        return gate

    def tune_gate(self, name, inputs, regimes, presets, *, stream=None):
        stream = self.stream if stream is None else stream
        best = None
        for regime in regimes:
            matrix = stream.matrix(inputs, regime)
            for settings in presets:
                gate = self.train(name, stream, matrix, settings, self.dev)
                w = gate.weights(matrix, stream.mask)
                metric = self.error(stream.blend(w))
                config = {"inputs": list(inputs), "regime": regime, **settings}
                self.trials.append(
                    {
                        "arm": name,
                        "validation_mae": metric,
                        "configuration": json.dumps(config, sort_keys=True),
                    }
                )
                if best is None or metric < best[0]:
                    best = metric, config, w, gate
        ma, recipe, w, gate = best
        self.validation_mae[name] = ma
        self.learned[name] = (stream, recipe)
        return recipe, w, gate

    def refit(self, name, stream, recipe):
        matrix = stream.matrix(recipe["inputs"], recipe["regime"])
        gate = self.train(name, stream, matrix, recipe, self.pre)
        torch.save(
            {**gate.package(), "recipe": recipe, "cutoff": self.study.cutoff.isoformat()},
            self.model_dir / f"{name}.pt",
        )
        return gate, matrix

    def error_policy(self):
        stream = self.stream
        n = len(EXPERTS)
        tables = {
            "fast_ewma": stream.feedback[:, :n],
            "slow_ewma": stream.feedback[:, n : 2 * n],
            "rolling_mae": stream.feedback[:, 3 * n : 4 * n],
            "rolling_rmse": stream.feedback[:, 4 * n : 5 * n],
            "regime_ewma": stream.feedback[:, 5 * n : 6 * n],
        }
        candidates = {"fixed_share": normalize_weights(stream.fixed_share, stream.mask)}
        for label, e in tables.items():
            for temp in self.study.cfg["error_temperatures"]:
                candidates[f"{label}-{temp}"] = mask_softmax(
                    -np.nan_to_num(e, nan=35) / temp, stream.mask
                )
        scores = {name: self.error(stream.blend(w)) for name, w in candidates.items()}
        key = min(scores, key=scores.get)
        self.register("G08", stream, candidates[key])
        self.validation_mae["G08"] = scores[key]
        for name, ma in scores.items():
            self.trials.append({"arm": "G08", "validation_mae": ma, "configuration": name})
        return key

    def relevance(self, name, *, residual=False):
        stream = self.stream
        route = ROUTES.index(self.route)
        a = self.study
        if residual:
            delta = a.arrays["residual"][:, 0]
            alt_point, alt_q = a.base[:, MEDIAN] + 0.5 * delta, a.base + 0.5 * delta[:, None]
            x = np.column_stack((stream.matrix(GAIN_INPUTS, "rule"), a.arrays["residual"][:, 1:]))
        else:
            alt_q = a.arrays["analog_quantiles"][:, route]
            alt_point = alt_q[:, MEDIAN]
            x = stream.matrix(GAIN_INPUTS, "rule")
        points = np.column_stack((a.base[:, MEDIAN], alt_point))
        q = np.stack((a.base, alt_q), axis=1)
        eligible = np.isfinite(points)
        settings = {**SETTINGS, "smooth": 0.30}
        begun = perf_counter()
        dev = fit_gate(
            x[self.dev],
            points[self.dev],
            eligible[self.dev],
            q[self.dev],
            a.y[self.dev],
            cfg=a.cfg,
            settings=settings,
        )
        w_dev = dev.weights(x, eligible)
        self.validation_mae[name] = self.error((np.nan_to_num(points) * w_dev).sum(axis=1))
        final = fit_gate(
            x[self.pre],
            points[self.pre],
            eligible[self.pre],
            q[self.pre],
            a.y[self.pre],
            cfg=a.cfg,
            settings=settings,
        )
        torch.save(
            {
                **final.package(),
                "route": self.route,
                "residual": residual,
                "cutoff": a.cutoff.isoformat(),
            },
            self.model_dir / f"{name}.pt",
        )
        w = final.weights(x, eligible)
        self.register_points(name, (np.nan_to_num(points) * w).sum(axis=1), combine_quantiles(w, q))
        self.fit_times.append(
            {
                "arm": name,
                "n": int(self.pre.sum()),
                "seconds": perf_counter() - begun,
                "parameters": final.package()["parameters"],
            }
        )
        return w[:, 1]

    def drift_choice(self, base, values):
        best = None
        for percentile in self.study.cfg["drift_percentiles"]:
            limits = np.quantile(values[self.study.val], percentile, axis=0)
            alarm = values > limits
            for factor in (0.0, 0.30, 0.65):
                w = self.apply_drift(base, alarm, factor, self.stream.mask)
                score = self.error(self.stream.blend(w))
                self.trials.append(
                    {
                        "arm": "G16",
                        "validation_mae": score,
                        "configuration": f"percentile={percentile},factor={factor}",
                    }
                )
                if best is None or score < best[0]:
                    best = score, percentile, factor, limits.tolist()
        return best

    @staticmethod
    def apply_drift(weights, alarms, factor, mask):
        # Covariate/latent changes are warnings. Respond only to retrieval or error alarms.
        reliability = np.ones_like(weights)
        reliability[:, 2] -= factor * alarms[:, 4]
        reliability[:, 1] -= 0.5 * factor * alarms[:, 3]
        w = weights * reliability
        w[:, 0] += (weights - w).sum(axis=1)
        return normalize_weights(w, mask)

    def run(self):
        s = self.study
        stream = self.stream
        fixed = self.get_stream("fixed")
        self.single("G00", stream, "da")
        self.single("G01", stream, "fundamental")
        self.single("G03", stream, "a06")
        for name in ("G00", "G01", "G03"):
            self.validation_mae[name] = self.error(self.points[name])
        self.register_points("G02_path", s.arrays["prior"][:, MEDIAN], s.arrays["prior"])
        r15 = s.arrays["analog_quantiles"][:, ROUTES.index("learned")].copy()
        r15[s.rows.issue < s.cfg["validation_start"]] = np.nan
        self.register_points("R15_archive", r15[:, MEDIAN], r15)
        self.register("G04", fixed, normalize_weights(np.array([0, 0.5, 0.5, 0, 0]), fixed.mask))
        self.validation_mae["G04"] = self.error(self.points["G04"])
        self.register("G06", stream, normalize_weights(np.ones_like(stream.points), stream.mask))
        self.validation_mae["G06"] = self.error(self.points["G06"])
        static = static_ensemble(stream.points[s.val], s.y[s.val], stream.mask[s.val])
        self.register("G07", stream, normalize_weights(static, stream.mask))
        self.validation_mae["G07"] = self.error(self.points["G07"])
        error = self.error_policy()
        strength = self.aware["strength"]
        aware_stream = self.get_stream(self.aware["route"])
        self.register(
            "G11",
            aware_stream,
            normalize_weights(np.array([0, 1 - strength, strength, 0, 0]), aware_stream.mask),
        )
        self.validation_mae["G11"] = self.aware["validation_mae"]
        presets = [SETTINGS, {**SETTINGS, "loss": "huber", "smooth": 0.7}]
        plans = {
            "G09": (("fund",), ("rule",)),
            "G10": (("regime",), REGIMES),
            "G12": (("confidence",), ("rule",)),
            "G13": (("regime", "confidence"), REGIMES),
        }
        chosen = {}
        for name, (inputs, regimes) in plans.items():
            chosen[name], _, _ = self.tune_gate(name, inputs, regimes, presets)
        full_presets = [
            *presets,
            {**SETTINGS, "hidden": 12, "smooth": 1.2},
            {**SETTINGS, "loss": "quantile", "smooth": 0.7},
            {**SETTINGS, "loss": "wis", "smooth": 0.7},
        ]
        candidate_regimes = tuple(
            dict.fromkeys(["rule", chosen["G10"]["regime"], chosen["G13"]["regime"]])
        )
        full, raw_dev, dev_gate = self.tune_gate("G14", FULL, candidate_regimes, full_presets)
        chosen["G14"] = full
        smooth = min(
            s.cfg["smooth_values"],
            key=lambda a: self.error(stream.blend(soft_trajectory(raw_dev, stream.mask, a))),
        )
        for a in s.cfg["smooth_values"]:
            score = self.error(stream.blend(soft_trajectory(raw_dev, stream.mask, a)))
            self.trials.append(
                {"arm": "G14_smoothing", "validation_mae": score, "configuration": str(a)}
            )
        soft_dev = soft_trajectory(raw_dev, stream.mask, smooth)
        self.validation_mae["G14"] = self.error(stream.blend(soft_dev))
        candidates = []
        for k in s.cfg["switch_penalties"]:
            for dwell in s.cfg["dwell_issues"]:
                v = self.error(stream.blend(hard_trajectory(raw_dev, stream.mask, k, dwell)))
                candidates.append((v, k, dwell))
                self.trials.append(
                    {"arm": "G15", "validation_mae": v, "configuration": f"{k},{dwell}"}
                )
        self.validation_mae["G15"], penalty, dwell = min(candidates)
        drift_data = np.column_stack((stream.drift, stream.retrieval_drift))
        self.validation_mae["G16"], percentile, factor, limits = self.drift_choice(
            soft_dev, drift_data
        )
        best = min(self.validation_mae, key=self.validation_mae.get)
        frozen = {
            "configuration_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
            "signal_config_sha256": s.cert["config_sha256"],
            "selected_route": self.route,
            "regime_retrieval": self.aware,
            "static_weights": static.tolist(),
            "error_policy": error,
            "gates": chosen,
            "full_smoothing": smooth,
            "hard_penalty": penalty,
            "hard_dwell": dwell,
            "drift": {"percentile": percentile, "factor": factor, "thresholds": limits},
            "development_origins": int(self.dev.sum()),
            "validation_origins": int(s.val.sum()),
            "pre2026_refit_origins": int(self.pre.sum()),
            "validation_mae": self.validation_mae.copy(),
            "validation_champion": best,
            "expert_order": EXPERTS,
            "document_status": "data-limited",
        }
        json_file(ROOT / "frozen.json", frozen)
        print(
            f"Locked Phase 5 configurations. Validation winner {best}. Retrieval {self.route}",
            flush=True,
        )
        for name in plans:
            gate, x = self.refit(name, stream, chosen[name])
            self.register(name, stream, gate.weights(x, stream.mask))
        full_gate, x = self.refit("G14", stream, full)
        raw = full_gate.weights(x, stream.mask)
        w = soft_trajectory(raw, stream.mask, smooth)
        self.raw, self.drift_alarms = raw, drift_data > np.array(limits)
        self.register("G14", stream, w)
        self.register("G15", stream, hard_trajectory(raw, stream.mask, penalty, dwell))
        self.register("G16", stream, self.apply_drift(w, self.drift_alarms, factor, stream.mask))
        self.register(
            "G16_active", stream, self.apply_drift(w, self.drift_alarms, 0.65, stream.mask)
        )
        self.register("G15_no_hysteresis", stream, hard_trajectory(raw, stream.mask, 0, 1))
        self.gain, self.residual_gain = (
            self.relevance("G_relevance"),
            self.relevance("G_residual_relevance", residual=True),
        )
        self.ablations(full, raw)
        self.scheduled(stream, full, raw, smooth)
        self.probabilistic(stream, soft_dev, frozen)
        self.influences = self.explain(full_gate, x, full["inputs"])
        self.oracle_and_legacy()
        frozen["additional_validation_mae"] = {
            k: v for k, v in self.validation_mae.items() if k not in frozen["validation_mae"]
        }
        json_file(ROOT / "final-evaluation.json", frozen)
        pd.DataFrame(self.trials).to_csv(ROOT / "validation.csv", index=False)
        pd.DataFrame(self.fit_times).to_csv(ROOT / "training-timings.csv", index=False)
        return frozen

    def ablations(self, full, raw):
        s = self.study
        specification = {
            "no_pretraining": ("market", "random", (), ("context",)),
            "no_adapted_head": ("market", "prior", (), ()),
            "no_retrieval": (self.route, "full", ("retrieval",), ("confidence", "retrieval_drift")),
            "no_regime": (self.route, "full", (), ("regime",)),
            "no_fundamental_expert": (self.route, "full", ("fundamental",), ()),
            "no_auction_expert": (self.route, "full", ("da",), ()),
            "no_retrieval_confidence": (self.route, "full", (), ("confidence", "retrieval_drift")),
            "no_delayed_errors": (self.route, "full", (), ("errors",)),
            "no_drift": (self.route, "full", (), ("drift", "retrieval_drift")),
            "no_uncertainty": (self.route, "full", (), ("uncertainty",)),
            "fixed_retrieval_route": ("fixed", "full", (), ()),
        }
        for name, (route, variant, dropped, remove) in specification.items():
            stream = self.get_stream(route, variant, dropped)
            inputs = [key for key in FULL if key not in remove]
            regime = "rule" if name == "no_pretraining" else full["regime"]
            x = stream.matrix(inputs, regime)
            if name in {"no_delayed_errors", "no_pretraining"}:
                drift_ends = sum(
                    stream.matrix([key], full["regime"]).shape[1]
                    for key in inputs[: inputs.index("drift") + 1]
                )
                x[:, drift_ends - (1 if name == "no_delayed_errors" else 3)] = 0
            recipe = {**full, "inputs": inputs, "regime": regime}
            config = {**recipe, "dropped_branches": dropped, "variant": variant, "route": route}
            gate = self.train(name, stream, x, recipe, self.pre)
            torch.save(
                {**gate.package(), "recipe": config, "cutoff": s.cutoff.isoformat()},
                self.model_dir / f"{name}.pt",
            )
            self.register(name, stream, gate.weights(x, stream.mask))
        self.register("no_document", self.stream, self.weights["G14"])
        if full["smooth"] > 0:
            unsmoothed = self.refit(
                "no_switch_regularization", self.stream, {**full, "smooth": 0.0}
            )
            raw = unsmoothed[0].weights(unsmoothed[1], self.stream.mask)
        self.register("no_switch_regularization", self.stream, raw)
        if self.route == "fixed":
            self.register("fixed_retrieval_route", self.stream, self.weights["G14"])

    def scheduled(self, stream, full, raw, smoothing):
        s = self.study
        weights = raw.copy()
        x = stream.matrix(full["inputs"], full["regime"])
        cert = []
        for month in s.cfg["online_refit_months"]:
            cutoff = pd.Timestamp(year=2026, month=month, day=1, tz="UTC")
            selected = s.rows.issue.ge(cutoff).to_numpy()
            training = era_rows(s, cutoff)
            gate = self.train("G14_quarterly", stream, x, full, training)
            weights[selected] = gate.weights(x[selected], stream.mask[selected])
            cert.append(
                {
                    "cutoff": cutoff.isoformat(),
                    "n": int(training.sum()),
                    "last_training_release": s.rows.target_release[training].max().isoformat(),
                }
            )
            torch.save(
                {**gate.package(), "recipe": full, "cutoff": cutoff.isoformat()},
                self.model_dir / f"G14_quarterly_{month:02}.pt",
            )
        self.register("G14_quarterly", stream, soft_trajectory(weights, stream.mask, smoothing))
        json_file(ROOT / "quarterly-refit-lineage.json", cert)

    def probabilistic(self, stream, dev_weights, frozen):
        s = self.study
        w = self.weights["G14"]
        historical_spread = pd.read_parquet(
            PHASE4 / "episodes.parquet", columns=["spread"]
        ).spread.to_numpy()
        route = ROUTES.index(stream.route)
        ids = s.arrays["ranks"][:, route].clip(min=0)
        atoms = s.anchor[:, None] + historical_spread[ids]
        actual_distribution = combine_quantiles(
            w, stream.quantiles, mixture=True, empirical=(atoms, s.arrays["mass"][:, route])
        )
        self.register_points("G14_mixture", stream.blend(w), actual_distribution)
        q_dev = combine_quantiles(dev_weights, stream.quantiles)
        raw = self.quantiles["G14"].copy()
        risk = stream.blocks["uncertainty"][:, -1] + 0.5 * stream.coverage[:, 2] + 20 * s.rule[:, 3]
        threshold = np.nanquantile(risk[s.val], 0.75)
        wide = risk > threshold
        normalized = (s.y - q_dev[:, MEDIAN]) / np.maximum(12, (q_dev[:, -1] - q_dev[:, 0]) / 2)
        factors = np.stack(
            [np.quantile(normalized[s.val & (wide == state)], Q) for state in (False, True)]
        )
        scale = np.maximum(12, (raw[:, -1] - raw[:, 0]) / 2)
        calibrated = raw[:, MEDIAN, None] + scale[:, None] * factors[wide.astype(int)]
        self.register_points("G14_calibrated", self.points["G14"], calibrated)
        json_file(
            ROOT / "uncertainty-calibration.json",
            {
                "fit_partition": "2025 / initial gate",
                "risk_p75": threshold,
                "factors": factors.tolist(),
                "groups_n": [int((s.val & (wide == state)).sum()) for state in (False, True)],
            },
        )

    def explain(self, gate, matrix, inputs):
        stream = self.stream
        start = 0
        summary = {}
        for name in inputs:
            size = stream.matrix([name], self.learned["G14"][1]["regime"]).shape[1]
            counterfactual = matrix.copy()
            counterfactual[:, start : start + size] = gate.center[start : start + size]
            summary[name] = self.raw - gate.weights(counterfactual, stream.mask)
            start += size
        return summary

    def oracle_and_legacy(self):
        s = self.study
        unknown = np.where(self.stream.mask, np.abs(self.stream.points - s.y[:, None]), np.inf)
        winner = unknown.argmin(axis=1)
        self.oracle_branch = winner
        self.register_points(
            "G18_oracle",
            self.stream.points[np.arange(len(winner)), winner],
            self.stream.quantiles[np.arange(len(winner)), winner],
        )
        path = Path("artifacts/phase3/forecasts.parquet")
        archived = pd.read_parquet(path).set_index(["experiment", "delivery"])
        for original, arm in (
            ("A03", "G02"),
            ("adaptive_archive", "G17"),
            ("ridge_archive", "ridge_archive"),
            ("lightgbm", "lightgbm_archive"),
            ("A06_no_anchor", "A06_no_anchor_reference"),
        ):
            aligned = archived.loc[original].reindex(s.rows.delivery)
            self.register_points(arm, aligned.point.to_numpy(), aligned[QCOLS].to_numpy())


def main():
    begun = perf_counter()
    study = Study()
    bench = Bench(study)
    frozen = bench.run()
    from phase5_results import write_results

    write_results(bench, frozen, elapsed=perf_counter() - begun)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
