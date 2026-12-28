"""Use the public Chronos-3 translation objects and native forecast path."""

from pathlib import Path

import numpy as np
import pandas as pd

STEP = pd.Timedelta(minutes=15)
TARGET = "target"


def delivery_step(last_context, delivery, prediction_length):
    """Zero-based offset from the first unreleased quarter, not from issuance."""
    context = pd.Timestamp(last_context)
    target = pd.Timestamp(delivery)
    if context.tzinfo is None or target.tzinfo is None:
        raise ValueError("the cutoff and target need explicit timezone offsets")
    delta = target - context
    step = delta // STEP - 1
    if delta % STEP or not 0 <= step < prediction_length:
        raise ValueError("delivery must fall on the forecast quarter-hour grid")
    return int(step)


def utc_naive(stamp):
    return pd.Timestamp(stamp).tz_convert("UTC").tz_localize(None)


def translate(origin, sentence, window, text_version):
    """Attach the prose to the spread target with no numerical price-level hint."""
    from chronos.chronos3.text.translation import ItemTranslation, Statement

    if text_version != 1:
        raise ValueError("the Phase 5B translator is pinned to Chronos-3 text version 1")
    step = delivery_step(origin.last_delivery, origin.delivery, window)
    return ItemTranslation(
        utc_naive(origin.last_delivery),
        (Statement(sentence, "waypoint", variate=TARGET, episodes=((step, step),)),),
    )


def build_inputs(request, ids, window, numerical=None):
    """Place numeric counterparts only at the delivery offset shared with text."""
    if len(request.origins) != len(ids):
        raise ValueError("each issue requires one unique model item")
    ids = list(ids)
    size = request.history.shape[1]
    context, future = [], []
    for i, origin in enumerate(request.origins.itertuples()):
        stamp = utc_naive(origin.last_delivery)
        history = pd.DataFrame(
            {
                "item_id": ids[i],
                "timestamp": pd.date_range(end=stamp, periods=size, freq=STEP),
                TARGET: request.history[i],
            }
        )
        if numerical is not None:
            step = delivery_step(origin.last_delivery, origin.delivery, window)
            known = pd.DataFrame(
                {
                    "item_id": ids[i],
                    "timestamp": pd.date_range(start=stamp + STEP, periods=window, freq=STEP),
                }
            )
            for name, value in numerical[i].items():
                history[name] = 0.0
                known[name] = 0.0
                known.loc[step, name] = value
            future.append(known)
        context.append(history)
    return pd.concat(context, ignore_index=True), pd.concat(
        future, ignore_index=True
    ) if future else None


class NativeTextForecaster:
    def __init__(self, backbone, encoder_path, window, quantiles):
        self.backbone = backbone
        self.pipe = backbone.pipeline
        self.native = self.pipe.model.text_config
        if self.native is None:
            raise RuntimeError("Checkpoint does not expose a native Chronos-3 text configuration")
        self.window, self.quantiles = window, quantiles
        self.encoder_path = encoder_path

    def apply(self, request, ids, *, sentences=None, numerical=None, cache: Path | None = None):
        from chronos.chronos3.text.encoding import Chronos3TextEncoder
        from chronos.chronos3.text.translation import ForecastTexts

        context, future = build_inputs(request, ids, self.window, numerical)
        translated = None
        failures = {}
        if sentences is not None:
            items = {}
            for key, origin in zip(ids, request.origins.itertuples(), strict=True):
                sentence = sentences.get(key)
                if sentence:
                    items[key] = translate(origin, sentence, self.window, self.native.text_version)
                else:
                    failures[key] = "No issue-eligible evidence for this arm"
            translated = ForecastTexts(
                "15min", self.window, self.native.text_version, items, failures
            )
            translated.check_window(
                freq="15min",
                prediction_length=self.window,
                item_ids=np.asarray(ids),
                cutoffs=np.asarray([utc_naive(t) for t in request.origins.last_delivery]),
            )
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                if cache.exists():
                    recorded = ForecastTexts.load(cache)
                    if recorded != translated:
                        raise ValueError("cached text translation changed for the same forecast")
                    translated = recorded
                else:
                    temp = cache.with_suffix(".tmp")
                    translated.save(temp)
                    temp.replace(cache)
            if getattr(self.pipe, "text_encoder", None) is None:
                self.pipe.text_encoder = Chronos3TextEncoder(
                    self.native, model_id=str(self.encoder_path), device=self.backbone.device
                )
        with self.backbone.torch.inference_mode():
            path = self.pipe.predict_df(
                context,
                future_df=future,
                target=TARGET,
                text=translated,
                prediction_length=self.window,
                quantile_levels=list(self.quantiles),
                context_length=request.history.shape[1],
                cross_learning=False,
                symmetric_averaging=False,
                context_upsampling=False,
                trend_differencing=False,
                clip_nonnegative=False,
                snap_integers=False,
                nan_context_fallback=None,
                freq="15min",
            )
        target = pd.DataFrame(
            {"item_id": list(ids), "timestamp": [utc_naive(t) for t in request.origins.delivery]}
        )
        result = target.merge(path, on=["item_id", "timestamp"], validate="one_to_one", how="left")
        cols = [f"{q:g}" for q in self.quantiles]
        prices = result[cols].to_numpy(dtype=float)
        if (result.target_name != TARGET).any() or not np.isfinite(prices).all():
            raise ValueError("native forecast must reproduce the intended target and delivery")
        return prices + request.origins.auction.to_numpy()[:, None], failures
