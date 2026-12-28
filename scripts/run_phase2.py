"""Chronological Phase 2 execution with resumable, per-experiment forecast partitions."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
import torch
import yaml

from energy_tsfm_r.data.features.forecasting import Market
from energy_tsfm_r.data.validation import validate_market_panel
from energy_tsfm_r.models.baselines import Baseline
from energy_tsfm_r.models.chronos import Chronos

CONFIG = Path("configs/experiments/phase_2/benchmark.yaml")
ROOT = Path("artifacts/phase2")


def json_file(path: Path, obj: dict) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def save_frame(path: Path, frame: pd.DataFrame) -> None:
    temp = path.with_suffix(".tmp")
    frame.to_parquet(temp, index=False)
    temp.replace(path)


class Study:
    def __init__(self, device: str) -> None:
        self.cfg = yaml.safe_load(CONFIG.read_text())
        self.protocol = yaml.safe_load(Path("configs/phase1.yaml").read_text())
        self.config_hash = hashlib.sha256(CONFIG.read_bytes()).hexdigest()
        self.levels = tuple(self.cfg["quantiles"])
        self.device = (
            ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        )
        torch.set_num_threads(self.cfg["threads"])
        torch.set_num_interop_threads(1)
        manifest = json.loads(Path("data/manifests/phase1.json").read_text())
        entry = next(d for d in manifest["datasets"] if d["name"] == "market_panel")
        path = Path(entry["path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError("Phase 1 market checksum failed")
        panel = pd.read_parquet(path)
        validate_market_panel(panel)
        self.market = Market(panel, entry["sha256"])
        ROOT.mkdir(parents=True, exist_ok=True)
        json_file(
            ROOT / "environment.json",
            {
                "device": self.device,
                "torch_cuda_available": torch.cuda.is_available(),
                "cpu_logical": os.cpu_count(),
                "threads": self.cfg["threads"],
                "ram_bytes": psutil.virtual_memory().total,
                "platform": platform.platform(),
                "packages": {
                    name: version(name)
                    for name in (
                        "torch",
                        "chronos-forecasting",
                        "transformers",
                        "numpy",
                        "pandas",
                        "scikit-learn",
                        "xgboost",
                        "huggingface-hub",
                        "pyarrow",
                    )
                },
                "config_sha256": self.config_hash,
                "data_sha256": entry["sha256"],
            },
        )

    def sample(self, split: str, lead: int, mode: str) -> np.ndarray:
        start, stop = map(pd.Timestamp, self.protocol["splits"][split])
        m = self.market
        issue = m.time - pd.Timedelta(minutes=lead)
        pos = np.flatnonzero((issue >= start) & (issue < stop))
        if split == "validation":
            pos = pos[m.release[pos] < stop]
        pos = pos[np.isfinite(m.origins(pos, lead).auction)]
        if mode in ("smoke", "select"):
            n = 8 if mode == "smoke" else self.cfg["selection_rows"]
            return pos[np.linspace(0, len(pos) - 1, n, dtype=int)]
        stride = self.cfg[
            "evaluation_stride" if lead == self.cfg["primary_horizon"] else "secondary_stride"
        ]
        # Select on the regular UTC grid before masking unavailable anchors.
        return pos[(pos - m.time.searchsorted(start)) % stride == 0]

    def fit(self, kind: str, theta: float, feature: str, form: str, lead: int, state: str):
        baseline = Baseline(kind, theta, self.cfg["threads"])
        if kind not in ("ridge", "xgb"):
            return baseline, None
        cutoff = pd.Timestamp(self.protocol["splits"][state][0])
        embargo = pd.Timedelta(self.protocol["embargo"])
        m = self.market
        pos = np.flatnonzero((m.release < cutoff) & (m.time < cutoff - embargo))
        pos = pos[pos >= 1344]
        origins = m.origins(pos, lead)
        features = m.tabular(pos, origins, feature)
        eligible = np.isfinite(origins.auction.to_numpy())
        y = m.y[pos] - (origins.auction.to_numpy() if form == "spread" else 0)
        baseline.fit(features.loc[eligible], y[eligible])
        return baseline, cutoff.isoformat()

    def run(
        self,
        model,
        key: str,
        spec: list,
        context: int,
        pos: np.ndarray,
        lead: int,
        mode: str,
        theta: float = 1,
        fit_cutoff: str | None = None,
    ) -> pd.DataFrame:
        kind, form, fs = spec
        config_id = f"{mode}-{key}-{fs}-{context}-{lead}-{theta}"
        folder = ROOT / mode / f"{config_id}-{self.config_hash[:8]}"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "forecasts.parquet"
        resolved = {
            "id": config_id,
            "experiment": key,
            "model": kind,
            "form": form,
            "features": fs,
            "context": context,
            "lead": lead,
            "parameter": theta,
            "fit_cutoff": fit_cutoff,
            "config_sha256": self.config_hash,
            "data_sha256": self.market.provenance,
            "quantiles": self.levels,
            "sample_sha256": hashlib.sha256(pos.tobytes()).hexdigest(),
            "checkpoint": self.cfg["models"].get(kind),
        }
        source = folder / "config.json"
        prior = json.loads(source.read_text()) if source.exists() else None
        if prior is not None and prior != json.loads(json.dumps(resolved)):
            raise RuntimeError(f"experiment inputs changed in {folder}")
        json_file(source, resolved)
        if path.exists():
            return pd.read_parquet(path)

        process = psutil.Process()
        peak_rss = process.memory_info().rss
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        partitions = []
        size = min(self.cfg["batch"], 6) if fs in ("F2", "F4") else self.cfg["batch"]
        if kind not in self.cfg["models"]:
            size = max(size, 64)
        for i in range(0, len(pos), size):
            part = folder / f"part-{i:06}.parquet"
            if part.exists():
                partitions.append(pd.read_parquet(part))
                continue
            batch = pos[i : i + size]
            req = self.market.request(batch, lead, context, form, fs, self.levels, config_id)
            started = perf_counter()
            forecast = model.predict(req)
            if self.device == "cuda":
                torch.cuda.synchronize()
            elapsed = perf_counter() - started
            peak_rss = max(peak_rss, process.memory_info().rss)
            out = req.origins.assign(
                model=kind,
                experiment=key,
                configuration=config_id,
                context=context,
                actual=self.market.y[batch],
                fit_cutoff=fit_cutoff,
                data_sha256=req.provenance,
                inference_seconds=elapsed / len(batch),
                batch_index=i,
                batch_seconds=elapsed,
            )
            target_idx = batch - req.origins.effective_steps.to_numpy()
            out["volatility"] = self.market.stats["volatility"][target_idx]
            out["wind_speed"] = self.market.visible(
                "wind_speed_ms", batch, pd.DatetimeIndex(out.issue)
            )
            offset = out.auction.to_numpy() if form == "spread" else 0
            out["point"] = forecast.point + offset
            if forecast.quantiles is not None:
                for j, q in enumerate(self.levels):
                    out[f"q{q:g}"] = forecast.quantiles[:, j] + offset
            if np.isinf(out.point).any():
                raise ValueError("infinite model forecast")
            save_frame(part, out)
            partitions.append(out)
        frame = pd.concat(partitions, ignore_index=True)
        seconds = float(frame.drop_duplicates("batch_index").batch_seconds.sum())
        json_file(
            folder / "execution.json",
            {
                "rows": len(frame),
                "inference_seconds": seconds,
                "forecast_per_second": len(frame) / seconds,
                "mean_inference_ms": float(frame.inference_seconds.mean() * 1000),
                "p95_inference_ms": float(frame.inference_seconds.quantile(0.95) * 1000),
                "sampled_process_rss_bytes": peak_rss,
                "peak_cuda_bytes": torch.cuda.max_memory_allocated()
                if self.device == "cuda"
                else None,
                "load_seconds": getattr(model, "load_seconds", None),
                "parameters": getattr(model, "parameters", None),
                "checkpoint_bytes": getattr(model, "disk_bytes", None),
            },
        )
        save_frame(path, frame)
        print(f"{config_id} n={len(frame)} seconds={seconds:.2f}", flush=True)
        return frame

    def smoke(self) -> None:
        for kind, key in [("chronos3", "E10"), ("chronos2", "E07"), ("bolt", "E17")]:
            model = Chronos(self.cfg["models"][kind], self.device)
            self.run(
                model,
                key,
                self.cfg["experiments"][key],
                288,
                self.sample("validation", 60, "smoke"),
                60,
                "smoke",
            )
            del model

    @staticmethod
    def mae(frame: pd.DataFrame) -> float:
        score = float((frame.point - frame.actual).abs().mean())
        if not np.isfinite(score):
            raise ValueError("no finite validation errors")
        return score

    def select(self) -> None:
        lead = self.cfg["primary_horizon"]
        sample = self.sample("validation", lead, "select")
        chosen = {
            "contexts": {},
            "parameters": {},
            "features": {},
            "config_sha256": self.config_hash,
        }
        for kind, key in [("chronos2", "E06"), ("chronos3", "E09"), ("bolt", "E17")]:
            spec = self.cfg["models"][kind]
            model = Chronos(spec, self.device)
            texts = self.cfg["experiments"]
            scores = {
                n: self.mae(self.run(model, key, texts[key], n, sample, lead, "select"))
                for n in self.cfg["context_lengths"]
                if n <= spec["max_context"]
            }
            chosen["contexts"][kind] = min(self.cfg["production_contexts"], key=scores.get)
            if kind != "bolt":
                spread_key = "E08" if kind == "chronos2" else "E11"
                ctx = chosen["contexts"][kind]
                feature_scores = {}
                for fs in ("F1", "F2", "F3", "F4"):
                    feature_scores[fs] = self.mae(
                        self.run(
                            model,
                            spread_key,
                            [kind, "spread", fs],
                            ctx,
                            sample,
                            lead,
                            "select",
                        )
                    )
                chosen["features"][kind] = min(feature_scores, key=feature_scores.get)
            del model
        # Sample every seventh quarter for classical parameter selection.
        full = self.market
        a, b = map(pd.Timestamp, self.protocol["splits"]["validation"])
        issue = full.time - pd.Timedelta(minutes=lead)
        val = np.flatnonzero((issue >= a) & (issue < b) & (full.release < b))[::7]
        val = val[np.isfinite(full.origins(val, lead).auction)]
        for key, parameters in (("E03", (1, 100, 1000)), ("E04", (3, 5)), ("E05", (3, 5))):
            k, form, fs = self.cfg["experiments"][key]
            scores = {}
            for theta in parameters:
                model, cutoff = self.fit(k, theta, fs, form, lead, "validation")
                scores[theta] = self.mae(
                    self.run(
                        model,
                        key,
                        [k, form, fs],
                        96,
                        val,
                        lead,
                        "select",
                        theta,
                        cutoff,
                    )
                )
            chosen["parameters"][key] = min(scores, key=scores.get)
        json_file(ROOT / "frozen.json", chosen)

    def evaluate(self, group: str, only_model: str | None = None) -> None:
        frozen = json.loads((ROOT / "frozen.json").read_text())
        if frozen["config_sha256"] != self.config_hash:
            raise RuntimeError("configuration differs from 2025 selection")
        kinds = ["chronos2", "chronos3", "bolt"] if group == "foundation" else []
        kinds = kinds if group != "all" else ["chronos2", "chronos3", "bolt"]
        kinds += ["baseline"] if group in ("all", "baseline") else []
        if only_model:
            if only_model not in kinds:
                raise ValueError(f"{only_model} is outside group {group}")
            kinds = [only_model]
        for kind in kinds:
            model = None if kind == "baseline" else Chronos(self.cfg["models"][kind], self.device)
            candidates = dict(self.cfg["experiments"])
            if kind in frozen["features"]:
                fs = frozen["features"][kind]
                if fs != "F4":
                    candidates[f"{kind}-selected"] = [kind, "spread", fs]
            for key, spec in candidates.items():
                k, form, fs = spec
                if (kind == "baseline" and k in self.cfg["models"]) or (
                    kind != "baseline" and k != kind
                ):
                    continue
                theta = frozen["parameters"].get(key, 1)
                context = frozen["contexts"].get(k, 672 if k in ("fourier", "median") else 96)
                for lead in self.cfg["horizons"]:
                    test = self.sample("evaluation", lead, "evaluation")
                    fitted, cutoff = (
                        (model, None)
                        if model
                        else self.fit(
                            k,
                            theta,
                            fs,
                            form,
                            lead,
                            "evaluation",
                        )
                    )
                    self.run(fitted, key, spec, context, test, lead, "evaluation", theta, cutoff)
            del model

    def full_baselines(self) -> None:
        """Check sensitivity of baseline rankings on every eligible primary delivery."""
        frozen = json.loads((ROOT / "frozen.json").read_text())
        if frozen["config_sha256"] != self.config_hash:
            raise RuntimeError("configuration differs from 2025 selection")
        lead = self.cfg["primary_horizon"]
        start, stop = map(pd.Timestamp, self.protocol["splits"]["evaluation"])
        issue = self.market.time - pd.Timedelta(minutes=lead)
        pos = np.flatnonzero((issue >= start) & (issue < stop))
        origins = self.market.origins(pos, lead)
        pos = pos[origins.auction.notna()]
        origins = self.market.origins(pos, lead)
        results = []
        from energy_tsfm_r.evaluation.phase2 import scores

        eligible = self.market.y[self.market.release < pd.Timestamp("2025-01-01", tz="UTC")]
        scale = np.abs(eligible[672:] - eligible[:-672]).mean()
        for key in ("E02", "E03", "E04", "E05"):
            kind, form, fs = self.cfg["experiments"][key]
            theta = frozen["parameters"].get(key, 1)
            model, fit_cutoff = self.fit(kind, theta, fs, form, lead, "evaluation")
            auction = origins.auction.to_numpy()
            started = perf_counter()
            forecast = (
                auction
                if kind == "auction"
                else model.estimator.predict(self.market.tabular(pos, origins, fs))
            )
            point = forecast + auction if form == "spread" else forecast
            frame = origins.assign(
                actual=self.market.y[pos],
                point=point,
                experiment=key,
                fit_cutoff=fit_cutoff,
            )
            save_frame(ROOT / f"full-primary-{key}.parquet", frame)
            results.append(
                {
                    "experiment": key,
                    "seconds": perf_counter() - started,
                    **scores(frame, float(scale)),
                }
            )
        pd.DataFrame(results).to_csv(ROOT / "full-primary-baselines.csv", index=False)
        print(pd.DataFrame(results)[["experiment", "n", "mae", "rmse"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "select", "evaluate", "full_baselines"))
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--group", default="all", choices=("all", "foundation", "baseline"))
    parser.add_argument("--only-model", choices=("chronos2", "chronos3", "bolt", "baseline"))
    args = parser.parse_args()
    study = Study(args.device)
    if args.stage == "evaluate":
        study.evaluate(args.group, args.only_model)
    else:
        getattr(study, args.stage)()
