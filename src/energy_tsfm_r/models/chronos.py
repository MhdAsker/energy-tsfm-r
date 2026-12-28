"""Adapters for the pinned Amazon Chronos checkpoints."""

from __future__ import annotations

from time import perf_counter

import numpy as np

from energy_tsfm_r.models.forecasting import Forecast, ForecastRequest


class Chronos:
    def __init__(self, spec: dict, device: str) -> None:
        import torch
        from chronos import BaseChronosPipeline
        from huggingface_hub import hf_hub_download

        self.torch = torch
        self.device = device
        self.spec = spec
        started = perf_counter()
        self.pipeline = BaseChronosPipeline.from_pretrained(
            spec["repo"],
            revision=spec["revision"],
            device_map=device,
            dtype=torch.float16 if device == "cuda" else torch.float32,
        )
        self.pipeline.model.eval().requires_grad_(False)
        self.load_seconds = perf_counter() - started
        self.parameters = sum(p.numel() for p in self.pipeline.model.parameters())
        from pathlib import Path

        weights = hf_hub_download(
            spec["repo"], "model.safetensors", revision=spec["revision"], local_files_only=True
        )
        self.disk_bytes = Path(weights).stat().st_size
        self.bolt = "bolt" in spec["repo"]

    def predict(self, request: ForecastRequest) -> Forecast:
        context = request.history.shape[1]
        if context > self.spec["max_context"]:
            raise ValueError(f"context {context} exceeds checkpoint support")
        steps = request.origins.effective_steps.to_numpy(dtype=int)
        if self.bolt:
            inputs = self.torch.tensor(request.history, dtype=self.torch.float32)
            settings = {"limit_prediction_length": False}
        else:
            inputs = [
                {
                    "target": series.astype(np.float32),
                    "past_covariates": {
                        k: v[i].astype(np.float32) for k, v in request.past.items()
                    },
                    "future_covariates": {
                        k: v[i].astype(np.float32) for k, v in request.future.items()
                    },
                }
                for i, series in enumerate(request.history)
            ]
            settings = {
                "context_length": context,
                "cross_learning": False,
                "batch_size": len(inputs) * (1 + len(request.past)),
            }
            if "chronos-3" in self.spec["repo"]:
                settings.update(
                    symmetric_averaging=False,
                    context_upsampling=False,
                    clip_nonnegative=False,
                    snap_integers=False,
                    nan_context_fallback=None,
                )
        levels = [q for q in request.quantiles if not self.bolt or 0.1 <= q <= 0.9]
        with self.torch.inference_mode():
            native, _ = self.pipeline.predict_quantiles(
                inputs,
                prediction_length=int(steps.max()),
                quantile_levels=levels,
                **settings,
            )
        rows = np.stack(
            [
                (out[step - 1] if self.bolt else out[0, step - 1]).float().cpu().numpy()
                for out, step in zip(native, steps, strict=True)
            ]
        )
        quantiles = np.full((len(steps), len(request.quantiles)), np.nan, dtype=rows.dtype)
        quantiles[:, [request.quantiles.index(q) for q in levels]] = rows
        return Forecast(rows[:, levels.index(0.5)], quantiles)

    def representations(self, request: ForecastRequest) -> tuple[np.ndarray, np.ndarray]:
        """Return full history tokens and normalization for target plus historical variates."""
        inputs = np.stack([request.history, *request.past.values()], axis=1).astype(np.float32)
        with self.torch.inference_mode():
            tokens, scales = self.pipeline.embed(
                inputs,
                batch_size=len(inputs) * inputs.shape[1],
                context_length=inputs.shape[-1],
            )
        values = np.stack([value.float().numpy() for value in tokens])
        normalization = np.stack(
            [np.stack([value.float().numpy() for value in pair]) for pair in scales]
        )
        if not (np.isfinite(values).all() and np.isfinite(normalization).all()):
            raise ValueError("nonfinite embeddings or normalization")
        return values, normalization
