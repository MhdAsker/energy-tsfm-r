"""Verify the native steering mechanism on explicitly synthetic trajectories."""

import numpy as np
import pandas as pd
from chronos.chronos3.text import Statement
from phase6_native import ROOT, NativeEngine, context_frame, settings
from run_phase2 import save_frame

HISTORY, HORIZON = 160, 64
START = 12


def cases(seed, repeats):
    rng = np.random.default_rng(seed)
    step = np.arange(HORIZON)
    for mechanism, tag, duration, direction in (
        ("temporary_shift", "level_shift", 20, 1),
        ("permanent_shift", "jump", 52, 1),
        ("upward_trend", "mean_trend", 36, 1),
        ("downward_trend", "mean_trend", 36, -1),
        ("short_spike", "spike", 1, 1),
        ("gradual_ramp", "mean_trend", 18, 1),
        ("seasonal_change", "seasonality", 48, 1),
    ):
        for repeat in range(repeats):
            base = 40 + 3 * repeat
            amplitude = 9 + 3 * repeat
            active = (step >= START) & (step < START + duration)
            if mechanism == "seasonal_change":
                effect = amplitude * np.cos((step - START) * np.pi / 6) * active
            elif tag == "mean_trend":
                effect = direction * amplitude * np.clip((step - START + 1) / duration, 0, 1)
            else:
                effect = direction * amplitude * active
            yield {
                "item": f"synthetic-{mechanism}-{repeat}",
                "mechanism": mechanism,
                "tag": tag,
                "duration": duration,
                "sign": direction,
                "base": base,
                "amplitude": amplitude,
                "history": base + rng.normal(0, 1.0, HISTORY),
                "future": base + effect + rng.normal(0, 1.0, HORIZON),
                "effect": effect,
                "active": active,
            }


def synthetic_statement(case, mode):
    shift = 16 if mode == "shifted" else 0
    sign = -case["sign"] if mode == "incorrect" else case["sign"]
    first = START + shift
    last = min(first + case["duration"] - 1, HORIZON - 1)
    base, amount, tag = case["base"], case["amplitude"], case["tag"]
    adjective = "positive" if sign > 0 else "negative"
    value = base + sign * amount
    end = f" from forecast step {first} through step {last}"
    hints = () if mode == "correct_no_hint" else (float(value),)
    if tag == "seasonality":
        peak = first + (6 if sign < 0 else 0)
        highs = list(range(peak, last + 1, 12))
        lows = list(range(first if sign < 0 else first + 6, last + 1, 12))
        sentence = (
            f"A seasonality of period 12 steps, with highs at steps {highs} "
            f"and lows at steps {lows}{end}. The oscillation has amplitude {amount}."
        )
        return Statement(
            sentence,
            tag,
            "target",
            tuple((x, x) for x in sorted(highs + lows)),
            period_steps=12,
            lows=tuple(lows),
            value_hints=() if not hints else (float(base - amount), float(base + amount)),
        )
    if tag == "jump":
        sentence = f"A permanent {adjective} jump at forecast step {first}."
        episode = (first, first)
    elif tag == "spike":
        sentence = f"A {adjective} spike at forecast step {first}."
        episode = (first, first)
    else:
        note = {"level_shift": "temporary level shift", "mean_trend": "trend in the mean"}[tag]
        sentence = f"A {adjective} {note}{end}."
        episode = (first, last)
    if hints:
        sentence += f" The target reaches approximately {value}."
    return Statement(sentence, tag, "target", (episode,), value_hints=hints)


def main():
    cfg = settings()
    directory = ROOT / "synthetic"
    directory.mkdir(parents=True, exist_ok=True)
    engine = NativeEngine(cfg)
    all_cases = list(cases(cfg["seed"], cfg["synthetic_repeats"]))
    ids = [row["item"] for row in all_cases]
    stamp = pd.Timestamp("2000-01-01")
    cutoff = dict.fromkeys(ids, stamp)
    context = context_frame(ids, cutoff.values(), [row["history"] for row in all_cases])
    data = pd.concat(
        [
            pd.DataFrame(
                {
                    "item_id": row["item"],
                    "mechanism": row["mechanism"],
                    "step": np.arange(HORIZON),
                    "synthetic_actual": row["future"],
                    "programmed_effect": row["effect"],
                    "active": row["active"],
                }
            )
            for row in all_cases
        ],
        ignore_index=True,
    )
    outputs = []
    for mode in ("no_text", "correct", "correct_no_hint", "incorrect", "shifted"):
        statements = (
            {r["item"]: (synthetic_statement(r, mode),) for r in all_cases}
            if (mode != "no_text")
            else {}
        )
        path, translated, elapsed, enc, rss = engine.predict(
            context, cutoff, statements, HORIZON, HISTORY
        )
        translated.save(directory / f"{mode}.json")
        path["step"] = (path.timestamp - stamp) // pd.Timedelta(minutes=15) - 1
        output = path.merge(data, on=["item_id", "step"], validate="one_to_one")
        output = output.assign(
            mode=mode, seconds=elapsed / len(ids), encoder_seconds=enc / len(ids), rss_bytes=rss
        )
        outputs.append(output)
        print(f"synthetic {mode}: {len(ids)} cases, {elapsed:.1f} s", flush=True)
    paths = pd.concat(outputs, ignore_index=True)
    prior = outputs[0].set_index(["item_id", "step"])["q0.5"]
    lookup = pd.MultiIndex.from_frame(paths[["item_id", "step"]])
    paths["induced_change"] = paths["q0.5"] - prior.reindex(lookup).to_numpy()
    paths["absolute_error"] = (paths["q0.5"] - paths.synthetic_actual).abs()
    paths["direction_agrees"] = np.sign(paths.induced_change) == np.sign(paths.programmed_effect)
    paths["effect_error"] = (paths.induced_change - paths.programmed_effect).abs()
    context.to_parquet(directory / "inputs.parquet", index=False)
    save_frame(directory / "forecast-trajectories.parquet", paths)
    paths.groupby(["mechanism", "mode", "active"]).agg(
        steps=("step", "size"),
        cases=("item_id", "nunique"),
        mae=("absolute_error", "mean"),
        signed_shift=("induced_change", "mean"),
        direction_agreement=("direction_agrees", "mean"),
        effect_error=("effect_error", "mean"),
    ).to_csv(directory / "mechanism-scores.csv")


if __name__ == "__main__":
    main()
