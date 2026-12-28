"""Phase 6 native Chronos invocation, with measured text encoding."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
import torch
import yaml
from chronos.chronos3.text import Chronos3TextEncoder, ForecastTexts, ItemTranslation
from huggingface_hub import snapshot_download

from energy_tsfm_r.evaluation.phase2 import QCOLS, Q
from energy_tsfm_r.models.chronos import Chronos
from energy_tsfm_r.models.text_steered_chronos import TARGET

ROOT = Path("artifacts/phase6")
PHASE5B = Path("artifacts/phase5b")
CONFIG = Path("configs/experiments/phase_6/steering.yaml")
NATIVE_QUANTILES = [f"{q:g}" for q in Q]


def settings():
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


class MeasuredEncoder(Chronos3TextEncoder):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.seconds = 0.0
        self.cached = {}

    def __call__(self, items):
        start = perf_counter()
        out = super().__call__(items)
        self.seconds += perf_counter() - start
        return out

    def _embed(self, texts):
        missing = [key for key in texts if key not in self.cached]
        if missing:
            self.cached.update(zip(missing, super()._embed(missing), strict=True))
        return [self.cached[key] for key in texts]


class NativeEngine:
    def __init__(self, cfg):
        torch.set_num_threads(cfg["torch_threads"])
        spec = json.loads((PHASE5B / "native-interface.json").read_text())["model"]
        self.model = Chronos(spec, "cpu")
        self.pipe = self.model.pipeline
        self.cfg = self.pipe.model.text_config
        self.version = self.cfg.text_version
        if self.version != 1:
            raise RuntimeError("Phase 6 was registered for text version 1")
        path = snapshot_download(
            cfg["encoder_repo"], revision=cfg["encoder_revision"], local_files_only=True
        )
        self.encoder = MeasuredEncoder(self.cfg, model_id=path, device="cpu")
        self.pipe.text_encoder = self.encoder
        self.process = psutil.Process()

    @property
    def tokenizer(self):
        if self.encoder._tokenizer is None:
            from transformers import AutoTokenizer

            return AutoTokenizer.from_pretrained(self.encoder.model_id, local_files_only=True)
        return self.encoder._tokenizer

    def predict(self, context, cutoff, statements, horizon, context_length):
        items = {
            key: ItemTranslation(cutoff[key], tuple(parts))
            for key, parts in statements.items()
            if parts
        }
        translated = ForecastTexts("15min", horizon, self.version, items)
        self.encoder.seconds = 0.0
        start = perf_counter()
        with torch.inference_mode():
            path = self.pipe.predict_df(
                context,
                target=TARGET,
                freq="15min",
                quantile_levels=list(Q),
                prediction_length=horizon,
                context_length=context_length,
                text=translated if items else None,
                cross_learning=False,
                symmetric_averaging=False,
                context_upsampling=False,
                trend_differencing=False,
                clip_nonnegative=False,
                snap_integers=False,
                nan_context_fallback=None,
            )
        elapsed = perf_counter() - start
        if not path.target_name.eq(TARGET).all():
            raise ValueError("Native inference selected an unexpected target")
        if not np.isfinite(path[NATIVE_QUANTILES].to_numpy()).all():
            raise ValueError("Native inference returned a nonfinite forecast")
        return (
            path.drop(columns="target_name").rename(
                columns=dict(zip(NATIVE_QUANTILES, QCOLS, strict=True))
            ),
            translated,
            elapsed,
            self.encoder.seconds,
            self.process.memory_info().rss,
        )


def context_frame(ids, cutoffs, values):
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "item_id": key,
                    "timestamp": pd.date_range(end=cut, periods=len(history), freq="15min"),
                    TARGET: history,
                }
            )
            for key, cut, history in zip(ids, cutoffs, values, strict=True)
        ],
        ignore_index=True,
    )
