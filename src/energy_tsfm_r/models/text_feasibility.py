"""Use public Chronos-3 text objects with deterministic, time-stamped price anchors."""

import numpy as np
import pandas as pd


def forecast_text_conditions(model, request, placebo: np.ndarray, encoder_path: str):
    from chronos.chronos3.text.encoding import Chronos3TextEncoder
    from chronos.chronos3.text.translation import ForecastTexts, ItemTranslation, Statement

    pipe = model.pipeline
    config = pipe.model.text_config
    pipe.text_encoder = Chronos3TextEncoder(config, model_id=encoder_path, device=model.device)
    window = int(request.origins.effective_steps.max())
    context = request.history.shape[1]
    ids = [str(i) for i in range(len(request.history))]
    inputs = pd.concat(
        [
            pd.DataFrame(
                {
                    "item_id": key,
                    "timestamp": pd.date_range(
                        row.last_delivery.tz_localize(None), periods=context, freq="-15min"
                    )[::-1],
                    "target": request.history[i],
                }
            )
            for i, (key, row) in enumerate(zip(ids, request.origins.itertuples(), strict=True))
        ],
        ignore_index=True,
    )
    conditions = {
        "no_text": None,
        "contemporaneous": request.origins.auction.to_numpy(),
        "placebo_prior_day": placebo,
    }
    for condition, prices in conditions.items():
        translation = None
        if prices is not None:
            items = {}
            for idx, row in enumerate(request.origins.itertuples()):
                step = row.effective_steps - 1
                price = float(prices[idx])
                sentence = (
                    f"The published German day-ahead price for forecast step {step + 1} "
                    f"is {price:.2f} euros per megawatt-hour. This is a price anchor."
                )
                items[ids[idx]] = ItemTranslation(
                    row.last_delivery.tz_localize(None),
                    (
                        Statement(
                            sentence, "waypoint", episodes=((step, step),), value_hints=(price,)
                        ),
                    ),
                )
            translation = ForecastTexts("15min", window, config.text_version, items)
        with model.torch.inference_mode():
            path = pipe.predict_df(
                inputs,
                prediction_length=window,
                quantile_levels=list(request.quantiles),
                context_length=context,
                cross_learning=False,
                text=translation,
                symmetric_averaging=False,
                context_upsampling=False,
                trend_differencing=False,
                clip_nonnegative=False,
                snap_integers=False,
                nan_context_fallback=None,
                freq="15min",
            )
        target_times = pd.DatetimeIndex(request.origins.delivery).tz_localize(None)
        target = pd.DataFrame({"item_id": ids, "timestamp": target_times})
        yield (
            condition,
            target.merge(path, on=["item_id", "timestamp"], validate="one_to_one"),
            translation,
        )
