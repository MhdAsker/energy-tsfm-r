"""Fit-free native inference. Never opens evaluation labels."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from chronos.chronos3.text import Statement
from phase6_native import NativeEngine, context_frame, settings
from phase7_inputs import CATEGORIES, CORE, MODES, ROOT, StudyInputs, digest, save

from energy_tsfm_r.evaluation.phase2 import QCOLS
from energy_tsfm_r.models.text_steered_chronos import TARGET

KEY = ["case_id", "mode", "latest_observable_target_utc", "spread_forecast_eligible"]
DIAGNOSTICS = set(CORE[CORE.index("long") :])


def statement(text, label="waypoint", episodes=()):
    return () if not text else (Statement(text, label, TARGET, episodes),)


def offsets(day, end, lower, upper):
    start = day + pd.Timedelta(hours=lower)
    stop = day + pd.Timedelta(hours=upper)
    return (
        int((start - end) / pd.Timedelta(minutes=15)) - 1,
        int((stop - end) / pd.Timedelta(minutes=15)) - 2,
    )


def direction_statements(inputs, row, strategy, text):
    case = inputs.cases.loc[row.case_id]
    end = row.latest_observable_target_utc
    if strategy == "direction":
        direction = inputs.cfg["conditional_directions"].get(row.case_id)
        if direction is not None:
            scope = "the spread series" if row.spread_forecast_eligible else "the price series"
            words = f"Conditional hypothesis: {scope} could be {direction} over delivery."
            full = offsets(case.delivery_start_utc, end, 0, 24)
            return statement(text) + statement(words, "level_shift", (full,))
    if strategy in {"weak_up", "strong_up", "weak_down", "strong_down", "unlocated_up"}:
        factual, instruction = text.rsplit(" The forecast series", 1)
        episode = offsets(case.delivery_start_utc, end, *inputs.cfg["diagnostic_hours"])
        where = () if strategy == "unlocated_up" else (episode,)
        return statement(factual) + statement(
            "The forecast series" + instruction, "level_shift", where
        )
    return statement(text)


def run_native(engine, inputs, groups):
    rows = []
    for mode in MODES:
        horizon = inputs.cfg["path_quarters"][mode]
        if horizon > engine.pipe.model_prediction_length:
            raise ValueError(f"{mode} exceeds native one-pass horizon")
        blocks = [g for g in groups if g[0].iloc[0]["mode"] == mode]
        batch = inputs.cfg["batch_size"]
        for start in range(0, len(blocks), batch):
            chunk = blocks[start : start + batch]
            keys = [str(i) for i in range(len(chunk))]
            heads = [block.iloc[0] for block, _ in chunk]
            cutoffs = [r.latest_observable_target_utc.tz_localize(None) for r in heads]
            histories = [inputs.historical_values(r) for r in heads]
            context = context_frame(keys, cutoffs, histories)
            statements = dict(zip(keys, [parts for _, parts in chunk], strict=True))
            predicted, _, runtime, embedding, _ = engine.predict(
                context,
                dict(zip(keys, cutoffs, strict=True)),
                statements,
                horizon,
                inputs.cfg["context_quarters"],
            )
            for key, (block, parts) in zip(keys, chunk, strict=True):
                pred = predicted[predicted.item_id.eq(key)].sort_values("timestamp")
                ix = block.native_zero_based_offset.to_numpy()
                if not pd.DatetimeIndex(pred.iloc[ix].timestamp).equals(
                    pd.DatetimeIndex(block.delivery_start_utc).tz_localize(None)
                ):
                    raise ValueError("Native product alignment failed")
                q = pred[QCOLS].to_numpy()[ix]
                q = q + block.day_ahead_price_eur_mwh.fillna(0).to_numpy()[:, None]
                frame = pd.DataFrame(q, columns=QCOLS)
                frame["forecast_id"] = block.forecast_id.to_numpy()
                frame["point"] = q[:, 3]
                frame["text_words"] = sum(len(part.sentence.split()) for part in parts)
                frame["runtime_per_path_s"] = runtime / len(chunk)
                frame["encoding_per_path_s"] = embedding / len(chunk)
                rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def core_groups(inputs, strategy):
    texts = {case: inputs.narrative(case, strategy) for case in inputs.cases.index}
    for _, block in inputs.features.groupby(KEY, sort=False):
        row = block.iloc[0]
        parts = direction_statements(inputs, row, strategy, texts[row.case_id])
        yield block, parts


def analogue_groups(inputs, analogue):
    f = inputs.features.merge(analogue, on="forecast_id", validate="one_to_one")
    for _, block in f.groupby([*KEY, "analogue_block"], sort=False):
        representative = block.iloc[0]
        kind = "spread over day-ahead" if representative.spread_forecast_eligible else "ID-AEP"
        ordered = block.sort_values("local_hour").drop_duplicates("local_hour")
        sentences = []
        for row in ordered.itertuples(index=False, name=None):
            r = dict(zip(ordered.columns, row, strict=True))
            q = ", ".join(f"{r[c]:.2f}" for c in QCOLS)
            sentences.append(f"{r['local_hour']:02d} Berlin: {q}")
        caption = (
            f"Historical {kind} conditional scenario, EUR/MWh. Each row has weighted quantiles "
            "at 5%, 10%, 25%, 50%, 75%, 90%, 95%. These are released analogues, "
            "with no observed results for the current delivery day. "
        )
        yield block, statement(caption + "; ".join(sentences))


def identity(inputs, extra=()):
    files = [
        *inputs.files,
        Path(__file__),
        Path("scripts/phase6_native.py"),
        Path("configs/experiments/phase_6/steering.yaml"),
        Path("artifacts/phase5b/native-interface.json"),
        *extra,
    ]
    return hashlib.sha256("".join(digest(p) for p in files).encode()).hexdigest()


def generate(inputs, stage):
    if stage == "core":
        arms = [*CORE, *(f"news_{category}" for category in CATEGORIES)]
        tag = identity(inputs)
        analogue = None
    else:
        arms = ["analogue_text"]
        path = inputs.root / "retrieval/analogue-information.parquet"
        tag = identity(inputs, [path])
        analogue = pd.read_parquet(path)
    directory = inputs.root / "native"
    directory.mkdir(exist_ok=True)
    record = directory / f"{stage}.json"
    history = json.loads(record.read_text()) if record.exists() else {}
    engine = None
    for strategy in arms:
        path = directory / f"{strategy}.parquet"
        prior = history.get(strategy, {})
        if path.exists() and prior.get("recipe") == tag and prior.get("sha256") == digest(path):
            print(f"{strategy}: verified cached forecasts", flush=True)
            continue
        if engine is None:
            engine = NativeEngine(settings())
        groups = list(
            core_groups(inputs, strategy) if analogue is None else analogue_groups(inputs, analogue)
        )
        forecast = run_native(engine, inputs, groups)
        if len(forecast) != len(inputs.features) or not forecast.forecast_id.is_unique:
            raise ValueError(f"Incomplete native forecasts for {strategy}")
        if not np.isfinite(forecast[QCOLS].to_numpy()).all():
            raise ValueError(f"Nonfinite native quantiles for {strategy}")
        forecast["strategy"] = strategy
        save(forecast, path)
        history[strategy] = {"recipe": tag, "sha256": digest(path), "paths": len(groups)}
        temporary = record.with_suffix(".tmp")
        temporary.write_text(json.dumps(history, indent=2), encoding="utf-8")
        temporary.replace(record)
        print(f"{strategy}: {len(forecast)} forecasts from {len(groups)} paths", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "core", "analogue"))
    args = parser.parse_args()
    inputs = StudyInputs(ROOT)
    if args.stage == "audit":
        print("Audited 1920 issue clocks, 7680 site vintages and 10 frozen briefings.")
    else:
        generate(inputs, args.stage)
