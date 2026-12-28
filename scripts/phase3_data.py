"""Reproduce the audited adaptation corpus and cache frozen features by release window."""

import argparse
import hashlib
import json
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import yaml
from run_phase2 import CONFIG as PHASE2
from run_phase2 import json_file, save_frame

from energy_tsfm_r.data.features.adaptation import FEATURE_VERSION, AdaptationMarket, cache_key
from energy_tsfm_r.data.features.forecasting import Market
from energy_tsfm_r.data.validation import validate_market_panel
from energy_tsfm_r.evaluation.phase2 import Q
from energy_tsfm_r.models.chronos import Chronos

ROOT = Path("artifacts/phase3")
CONFIG = Path("configs/experiments/phase_3/adaptation.yaml")


def module_digest(model) -> str:
    digest = hashlib.sha256()
    for key, tensor in model.state_dict().items():
        digest.update(key.encode())
        digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


class Corpus:
    def __init__(self) -> None:
        self.cfg = yaml.safe_load(CONFIG.read_text())
        self.protocol = yaml.safe_load(Path("configs/phase1.yaml").read_text())
        self.phase2 = yaml.safe_load(PHASE2.read_text())
        self.spec = self.phase2["models"]["chronos3"]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.set_num_threads(self.cfg["threads"])
        self.manifest = Path("data/manifests/phase1.json")
        entry = json.loads(self.manifest.read_text())["datasets"][0]
        self.data_hash = hashlib.sha256(Path(entry["path"]).read_bytes()).hexdigest()
        if self.data_hash != entry["sha256"]:
            raise ValueError("Phase 1 panel checksum failed")
        self.manifest_hash = hashlib.sha256(self.manifest.read_bytes()).hexdigest()
        panel = pd.read_parquet(entry["path"])
        validate_market_panel(panel)
        market = Market(panel, self.data_hash)
        self.market = AdaptationMarket(market, self.cfg["context"], self.cfg["lead"])
        self.fit_cutoff = pd.Timestamp(self.protocol["splits"]["validation"][0])
        self.test_cutoff = pd.Timestamp(self.protocol["splits"]["evaluation"][0])
        self.embargo = pd.Timedelta(self.protocol["embargo"])
        self.meta = {
            "model": self.spec,
            "feature_version": FEATURE_VERSION,
            "context": self.cfg["context"],
            "path_steps": self.cfg["path_steps"],
            "lead": self.cfg["lead"],
            "device": self.device,
            "manifest_sha256": self.manifest_hash,
            "data_sha256": self.data_hash,
            "representation": "Chronos3Pipeline.embed mean target context patch excluding REG and future",
            "random_control_seed": self.cfg["seed"],
            "extractor_sha256": {
                path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                for path in (
                    "scripts/phase3_data.py",
                    "src/energy_tsfm_r/data/features/adaptation.py",
                    "src/energy_tsfm_r/data/features/forecasting.py",
                )
            },
            "versions": {
                key: version(key) for key in ("torch", "chronos-forecasting", "numpy", "pandas")
            },
        }
        self.identity = cache_key(self.meta)
        self.folder = ROOT / "cache" / self.identity[:16]
        self.folder.mkdir(parents=True, exist_ok=True)

    def rows(self, stage: str) -> pd.DataFrame:
        t = self.market.market.time - pd.Timedelta(minutes=self.cfg["lead"])
        mask = (
            t < self.test_cutoff
            if stage == "development"
            else (
                (t >= self.test_cutoff)
                & (t < pd.Timestamp(self.protocol["splits"]["evaluation"][1]))
            )
        )
        return self.market.table(np.flatnonzero(mask))

    def prepare(self, stage: str) -> None:
        from chronos import Chronos3Pipeline

        model = Chronos(self.spec, self.device)
        pipe = model.pipeline
        torch.manual_seed(self.cfg["seed"])
        random_net = type(pipe.model)(deepcopy(pipe.model.config)).to(self.device)
        random_pipe = Chronos3Pipeline(random_net.eval().requires_grad_(False))
        before = module_digest(pipe.model)
        rows = self.rows(stage)
        if rows.effective_steps.max() > self.cfg["path_steps"]:
            raise ValueError("release gap exceeds the fixed forecast path")
        ends = np.unique(rows.end_index.to_numpy())
        k = self.cfg["embedding_batch"]
        started = perf_counter()
        calls = []
        pieces = []
        for i in range(0, len(ends), k):
            batch = ends[i : i + k]
            part = self.folder / f"{stage}-{i:05}.npz"
            if not part.exists():
                history = self.market.history(batch, spread=False)
                spread = self.market.history(batch, spread=True)
                elapsed = perf_counter()
                with torch.inference_mode():
                    latents = [pool(p, history) for p in (pipe, random_pipe)]
                    q, _ = pipe.predict_quantiles(
                        spread[:, None, :],
                        prediction_length=self.cfg["path_steps"],
                        quantile_levels=list(Q),
                        cross_learning=False,
                        symmetric_averaging=False,
                        context_upsampling=False,
                        clip_nonnegative=False,
                        snap_integers=False,
                        nan_context_fallback=None,
                        batch_size=len(spread),
                    )
                calls.append(perf_counter() - elapsed)
                quantiles = np.stack([item[0].float().cpu().numpy() for item in q])
                if not all(np.isfinite(a).all() for a in [quantiles, *latents]):
                    raise ValueError("nonfinite backbone output")
                with part.with_suffix(".tmp").open("wb") as stream:
                    np.savez(
                        stream, ends=batch, latent=latents[0], random=latents[1], prior=quantiles
                    )
                part.with_suffix(".tmp").replace(part)
                if i % (k * 5) == 0:
                    print(f"{stage} {i + len(batch)}/{len(ends)} released windows", flush=True)
            with np.load(part) as stored:
                np.testing.assert_array_equal(stored["ends"], batch)
                pieces.append(dict(stored))
        np.savez(
            self.folder / f"{stage}.npz",
            **{key: np.concatenate([p[key] for p in pieces]) for key in pieces[0]},
        )
        if before != module_digest(pipe.model) or any(
            p.requires_grad for p in pipe.model.parameters()
        ):
            raise RuntimeError("backbone changed during frozen feature generation")
        save_frame(self.folder / f"{stage}.parquet", rows)
        source = self.folder / f"{stage}.json"
        if calls or not source.exists():
            json_file(
                source,
                {
                    **self.meta,
                    "identity": self.identity,
                    "rows": len(rows),
                    "release_windows": len(ends),
                    "parameters": model.parameters,
                    "backbone_state_sha256": before,
                    "frozen_weights_verified": True,
                    "wall_seconds_this_pass": perf_counter() - started,
                    "backbone_seconds_this_pass": sum(calls),
                    "computed_windows_this_pass": len(ends) if len(calls) == len(pieces) else None,
                },
            )

    def load(self, stage: str):
        source = json.loads((self.folder / f"{stage}.json").read_text())
        if source["identity"] != self.identity:
            raise ValueError("stale frozen cache")
        rows = pd.read_parquet(self.folder / f"{stage}.parquet")
        with np.load(self.folder / f"{stage}.npz") as arrays:
            ends = arrays["ends"]
            keys = np.searchsorted(ends, rows.end_index.to_numpy())
            np.testing.assert_array_equal(ends[keys], rows.end_index.to_numpy())
            return rows, {
                "latent": arrays["latent"][keys],
                "random": arrays["random"][keys],
                "prior": arrays["prior"][keys, rows.effective_steps.to_numpy() - 1],
            }


def pool(pipeline, history: np.ndarray) -> np.ndarray:
    tokens, _ = pipeline.embed(
        history[:, None, :], batch_size=len(history), context_length=history.shape[-1]
    )
    return np.stack([x[0, :-2].float().mean(dim=0).cpu().numpy() for x in tokens])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("development", "evaluation"))
    args = parser.parse_args()
    Corpus().prepare(args.stage)
