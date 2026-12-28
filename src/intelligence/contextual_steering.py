"""Separate available evidence, linguistic representation and native translation."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from energy_tsfm_r.models.text_steered_chronos import delivery_step, translate

QUARTER = pd.Timedelta(minutes=15)
TARGET_DESCRIPTION = "German intraday settlement spread relative to day-ahead"


@dataclass(frozen=True)
class Arm:
    family: str
    narrative: str
    translator: str = "S1"
    source: str = "weather"
    treatment: str = ""
    offline: bool = False


def candidate_arms():
    arms = {
        "compact": Arm("narrative", "N1"),
        "factual": Arm("narrative", "N2"),
        "temporal": Arm("narrative", "N3"),
        "phase5b": Arm("narrative", "N4"),
        "economic": Arm("narrative", "N5"),
        "directional": Arm("narrative", "N6"),
        "uncertainty": Arm("narrative", "N7"),
        "analogue_original": Arm("retrieval", "N8", source="analogue"),
        "briefing": Arm("narrative", "N9", source="combined"),
        "vocab_quarter": Arm("translator", "N10", "S2", treatment="quarter"),
        "vocab_duration": Arm("translator", "N10", "S2"),
        "constrained": Arm("translator", "N10", "S4"),
        "llm": Arm("translator", "N4", "S3"),
        "analogue_compact": Arm("retrieval", "N8", source="analogue", treatment="compact"),
        "analogue_detailed": Arm("retrieval", "N8", source="analogue", treatment="detailed"),
        "analogue_uncertain": Arm("retrieval", "N8", source="analogue", treatment="uncertain"),
        "analogue_waypoint": Arm("retrieval", "N10", "S2", "analogue", "retrieved_target"),
    }
    return arms


def diagnostic_arms():
    choices = {
        "irrelevant": ("N2", "S1"),
        "mismatched": ("N2", "S1"),
        "reversed": ("N6", "S2"),
        "contradictory": ("N6", "S2"),
        "redundant": ("N4", "S1"),
        "duplicate": ("N4", "S1"),
        "missing": ("N4", "S1"),
        "definitive": ("N6", "S1"),
        "conditional": ("N6", "S1"),
        "explicit_uncertain": ("N6", "S1"),
        "wrong_magnitude": ("N2", "S1"),
        "shifted": ("N10", "S2"),
        "multiple": ("N10", "S2"),
        "guarded_conflict": ("N10", "S4"),
        "guarded_magnitude": ("N2", "S4"),
        "guarded_timing": ("N10", "S4"),
        "paraphrase_a": ("N2", "S1"),
        "paraphrase_b": ("N2", "S1"),
        "paraphrase_c": ("N2", "S1"),
        "supply_frame": ("N5", "S1"),
        "conventional_frame": ("N5", "S1"),
        "weather_first": ("N9", "S1"),
        "analogues_first": ("N9", "S1"),
        "market_first": ("N9", "S1"),
        "news_first": ("N9", "S1"),
        "yesterday": ("N2", "S1"),
        "auction_cut": ("N2", "S1"),
        "seasonal": ("N2", "S1"),
        "ramp": ("N3", "S1"),
        "persistence": ("N3", "S1"),
    }
    arms = {
        name: Arm("robustness", n, s, "combined" if n == "N9" else "weather", name, True)
        for name, (n, s) in choices.items()
    }
    for experiment in ("same_facts", "add_facts"):
        for budget in (16, 32, 64, 128, 256):
            name = f"{experiment}_{budget}"
            arms[name] = Arm("efficiency", "N1", treatment=name, offline=True)
    return arms


def signed_word(sign):
    return "positive" if sign > 0 else "negative"


def quantity(value, unit):
    return f"{value:g} {unit}" if np.isfinite(value) else "unavailable"


def compact_weather(vector):
    on, sea, solar, old_on, old_sea, old_solar = vector
    return (
        f"Onshore wind {quantity(on, 'm/s')} vs {quantity(old_on, 'm/s')}. "
        f"Offshore wind {quantity(sea, 'm/s')} vs {quantity(old_sea, 'm/s')}. "
        f"Southern irradiance {quantity(solar, 'W/m²')} vs {quantity(old_solar, 'W/m²')}. "
        "The second value is the preceding archived forecast."
    )


def retrieval_sentence(evidence):
    low, median, high = (evidence[k] for k in ("analogue_low", "analogue_median", "analogue_high"))
    return (
        f"Eligible historical spreads, weighted 5th/50th/95th percentiles "
        f"{low:.1f}/{median:.1f}/{high:.1f} EUR/MWh."
    )


def text_budget(evidence, treatment, tokenizer):
    series, raw_budget = treatment.rsplit("_", 1)
    budget = int(raw_budget)
    on, sea, sun, old_on, old_sea, old_sun = evidence["numerical_vector"]
    prior = f"{old_sea:g}" if np.isfinite(old_sea) else "NA"
    text = f"Wind n/o {sea:g}/{prior}m/s."
    fixed_facts = [
        " The two figures refer to the current and preceding wind forecasts.",
        " Read the wind measurements in the stated order, with the current measurement first "
        "and the preceding measurement second.",
        " The description presents the same pair of wind figures in ordinary words. "
        "The first figure is the newer forecast and the second figure is the earlier forecast.",
        " The meaning of the measurement pair is unchanged by this explanation. "
        "The numbers describe the wind forecast, beginning with the current estimate and then "
        "giving the estimate from the preceding archived forecast. The unit stays the same for "
        "both numbers throughout the description. This ordering of the two measured figures "
        "only makes their roles in the comparison explicit.",
        " In this description, the newer wind forecast comes first and the earlier wind forecast "
        "comes second. Both measurements use exactly the same unit. The reference to these two "
        "figures repeats the original measurement pair without adding another measurement. "
        "The purpose of the repetition is to describe the two quantities in the same order.",
    ]
    additional_facts = [
        f" Onshore wind now/prior {on:g}/{old_on:g} m/s.",
        f" Southern irradiance now/prior {sun:g}/{old_sun:g} W/m².",
        f" North onshore wind relative to the auction cutoff is "
        f"{quantity(evidence['auction_wind_change'], 'm/s')}.",
        f" At that site yesterday's comparable wind forecast was "
        f"{quantity(evidence['yesterday_wind'], 'm/s')}. The current forecast is "
        f"{quantity(evidence['seasonal_wind_change'], 'm/s')} relative to the development-period "
        "seasonal reference.",
        " " + retrieval_sentence(evidence),
        f" The known day-ahead price is {evidence['auction']:.2f} EUR/MWh. "
        f"Forecast weather change persists for up to {evidence['expected_revision_hours']} "
        "verified forecast hours. Renewable conditions alone cannot establish future prices.",
        " " + evidence["analogue_text"],
    ]
    fragments = fixed_facts if series == "same_facts" else additional_facts
    for extra in fragments:
        if len(tokenizer.encode(text + extra, add_special_tokens=False)) > budget:
            break
        text += extra
    if len(tokenizer.encode(text, add_special_tokens=False)) > budget:
        raise ValueError(f"Base measurements exceed the {budget}-token budget")
    return text


def render(evidence, arm, tokenizer=None):
    treatment = arm.treatment
    compact = compact_weather(evidence["numerical_vector"])
    fact = evidence["narrative_revision"]
    direction = evidence["narrative_directional"]
    historical = evidence["analogue_text"]
    uncertainty = (
        " Signal disagreement is present across the weather inputs."
        if evidence["weather_conflict"]
        else " Available sites provide a limited view of the supply picture."
    )
    uncertainty += (
        " The auction may already incorporate the update. Load and plant availability are unknown."
    )
    if arm.family == "efficiency":
        return text_budget(evidence, treatment, tokenizer)
    if treatment == "irrelevant":
        return "The delivery has a location on the quarter-hour settlement clock."
    if treatment == "mismatched":
        donor = evidence["donor_vector"]
        return compact_weather(donor) if donor is not None and len(donor) == 6 else ""
    if treatment == "missing":
        return ""
    if treatment == "redundant":
        return fact + " This comparison refers to forecasts for the same delivery hour."
    if treatment == "duplicate":
        return fact + " " + fact
    if treatment in {"wrong_magnitude", "guarded_magnitude"}:
        wrong = np.array(evidence["numerical_vector"], copy=True)
        wrong[1] += 15
        return compact_weather(wrong)
    if treatment in {"definitive", "conditional", "explicit_uncertain"}:
        sign = evidence["spread_hypothesis"]
        hypothesis = (
            f"{signed_word(sign)} pressure on the {TARGET_DESCRIPTION}"
            if sign
            else (f"ambiguous pressure on the {TARGET_DESCRIPTION}")
        )
        framing = {
            "definitive": f"This establishes {hypothesis}.",
            "conditional": f"This could imply {hypothesis}.",
            "explicit_uncertain": f"The evidence for {hypothesis} is uncertain.",
        }
        return fact + " " + framing[treatment]
    if treatment in {"paraphrase_a", "paraphrase_b", "paraphrase_c"}:
        on, sea, sun, old_on, old_sea, old_sun = evidence["numerical_vector"]
        pairs = (
            ("northern onshore wind", on, old_on, "m/s"),
            ("North Sea wind", sea, old_sea, "m/s"),
            ("southern irradiance", sun, old_sun, "W/m²"),
        )
        patterns = {
            "paraphrase_a": "{name} was forecast at {old} and is now forecast at {new}.",
            "paraphrase_b": "The current and previous forecast for {name} is {new} and {old}.",
            "paraphrase_c": "For {name}, the newer figure is {new}. The earlier figure is {old}.",
        }
        return " ".join(
            patterns[treatment].format(
                name=name.capitalize(), new=quantity(new, unit), old=quantity(old, unit)
            )
            for name, new, old, unit in pairs
        )
    if treatment in {"supply_frame", "conventional_frame"}:
        return fact + (
            " A stronger renewable resource can add supply and reduce conventional dispatch."
            if treatment == "supply_frame"
            else " Conventional dispatch can fall when a stronger resource adds renewable supply."
        )
    if treatment in {"yesterday", "auction_cut", "seasonal", "ramp", "persistence"}:
        field, phrase = {
            "yesterday": (
                "yesterday_wind",
                "Yesterday's comparable forecast at the north site was",
            ),
            "auction_cut": ("auction_wind_change", "Wind changed from the auction-cut forecast by"),
            "seasonal": ("seasonal_wind_change", "Wind differs from its seasonal reference by"),
            "ramp": ("next_hour_wind_ramp", "North onshore wind changes over the next hour by"),
            "persistence": ("low_resource_hours", "Checked low-wind and low-solar duration is"),
        }[treatment]
        unit = "hours" if treatment == "persistence" else "m/s"
        return f"{evidence['narrative_factual']} {phrase} {quantity(evidence[field], unit)}."
    if arm.narrative == "N8":
        if treatment == "compact":
            return retrieval_sentence(evidence)
        if treatment == "detailed":
            values = ", ".join(f"{x:.1f}" for x in evidence["analogue_spreads"])
            return historical + f" The released spread examples were {values} EUR/MWh."
        if treatment == "uncertain":
            return historical + " The distribution does not establish a repeatable price response."
        return historical
    if arm.narrative == "N9":
        components = {
            "weather": fact,
            "analogues": historical,
            "market": (
                f"The already published day-ahead price is {evidence['auction']:.2f} EUR/MWh."
            ),
            "news": (
                "A verified overlapping publication is present in the evidence."
                if len(evidence["operational_source_ids"])
                else "The verified archive has no operational notice overlapping the delivery."
            ),
        }
        first = treatment.removesuffix("_first") if treatment.endswith("_first") else "weather"
        return " ".join([components[first], *(v for k, v in components.items() if k != first)])
    if arm.narrative == "N3":
        hours = evidence["expected_revision_hours"]
        persistence = (
            f" A qualifying change persists for {hours} checked forecast hours."
            if hours
            else " The retained runs establish no qualifying persistence."
        )
        return fact + persistence
    return {
        "N0": "",
        "N1": compact,
        "N2": fact + " Both forecasts use the same delivery hour.",
        "N4": fact,
        "N5": evidence["narrative_informed"],
        "N6": direction,
        "N7": fact + uncertainty,
        "N10": direction,
    }[arm.narrative]


def make_statements(origin, evidence, narrative, arm, window, text_version, llm_sign=None):
    from chronos.chronos3.text import Statement

    if not narrative or arm.translator == "S0":
        return (), "missing_or_disabled", 0
    if arm.translator == "S1":
        return translate(origin, narrative, window, text_version).statements, "", 0
    step = delivery_step(origin.last_delivery, origin.delivery, window)
    if arm.source == "analogue":
        low, med, high = (evidence[k] for k in ("analogue_low", "analogue_median", "analogue_high"))
        if not np.isfinite([low, med, high]).all() or abs(med) < 0.12 * (high - low):
            return (), "analogue_median_small_relative_to_spread", 0
        sentence = f"Conditional target waypoint at step {step}, about {med:.1f} EUR/MWh."
        return (
            (
                Statement(
                    sentence, "waypoint", "target", ((step, step),), value_hints=(float(med),)
                ),
            ),
            "",
            int(np.sign(med)),
        )
    hypothesis = int(evidence["spread_hypothesis"])
    if arm.translator == "S3":
        if not llm_sign:
            return (), "llm_abstained", 0
        if llm_sign != hypothesis or evidence["weather_conflict"]:
            return (), "llm_hypothesis_rejected_by_evidence", 0
        hypothesis = llm_sign
    if arm.translator == "S4":
        if arm.treatment.startswith("guarded_"):
            return (), "incompatible_offline_perturbation", 0
        if evidence["weather_conflict"] or len(evidence["operational_source_ids"]):
            return (), "conflicting_or_unadjudicated_supply_evidence", 0
        if evidence["expected_revision_hours"] < 2:
            return (), "insufficient_verified_persistence", 0
    if not hypothesis or (evidence["revision_evidence"] != "supported"):
        return (), "no_defensible_target_direction", 0
    duration = max(1, int(evidence["expected_revision_hours"]))
    hour_start = origin.delivery.floor("h")
    start = delivery_step(origin.last_delivery, hour_start, window)
    if arm.treatment == "quarter":
        start, stop = step, step
    else:
        stop = min(window - 1, start + max(4, 4 * duration) - 1)
    if arm.treatment == "shifted":
        if stop + 8 >= window:
            return (), "shift_would_leave_forecast_window", 0
        start, stop = start + 8, stop + 8
    if arm.treatment == "reversed":
        hypothesis *= -1

    def statement(sign, first=start, last=stop):
        modifier = signed_word(sign)
        sentence = f"A conditional temporary {modifier} level shift from step {first} to {last}."
        return Statement(sentence, "level_shift", "target", ((first, last),))

    main = statement(hypothesis)
    if arm.treatment == "contradictory":
        return (main, statement(-hypothesis)), "", 0
    if arm.treatment == "multiple" and stop > start + 1:
        midpoint = (start + stop) // 2
        return (
            (statement(hypothesis, start, midpoint), statement(hypothesis, midpoint + 1, stop)),
            "",
            hypothesis,
        )
    return (main,), "", hypothesis
