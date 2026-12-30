"""Algebra of registered briefing changes and explicitly hypothetical controls."""

import re
from dataclasses import dataclass

import pandas as pd
from phase7_forecast import statement

ARMS = tuple(f"T{i:02d}" for i in range(1, 13))
SETS = ("weather", "news", "both", "context")
ROBUST = (
    "P_order",
    "P_structure",
    "P_number",
    "P_technical",
    "P_length",
    "P_anonymous",
    "P_identity",
    "P_uncertain",
    "P_positive",
    "P_negative",
    "D_strong_up",
    "D_strong_down",
    "D_conditional_up",
    "D_conditional_down",
    "D_placebo",
    "D_located",
    "D_unlocated",
)
PRIMARY = ("T01_both", "T02_both", "T12_both", "T01_weather", "R_text")

MECHANISMS = {
    "weather": "Weather can change renewable output or demand depending on local exposure.",
    "generation": "A production constraint can change residual supply if replacement is limited.",
    "fuel": "Fuel-market conditions can change marginal costs where affected plants set prices.",
    "transport": "A constraint can alter feasible exchanges given direction and scheduled flows.",
}
CONTEXT = {
    "weather": "Weather-sensitive renewable output or demand is relevant.",
    "generation": "Conventional availability is a relevant supply condition.",
    "fuel": "Fuel-cost and supply uncertainty is relevant.",
    "transport": "Cross-border availability is relevant.",
}
PLACEBO = (
    "The office inventory describes folders, labels and shelves. ",
    "It separates storage locations and the order in which containers are catalogued. ",
    "Different folders are indexed by color for routine administration. ",
)


@dataclass(frozen=True)
class Briefing:
    parts: tuple
    fact_ids: tuple
    source_ids: tuple
    status: str


def match_names(facts):
    return tuple(facts.fact_id), tuple(dict.fromkeys(facts.source_id))


def factual(facts, layout):
    # Format-only arms share these exact source-linked factual sentences.
    notes = tuple(facts.note)
    if layout == "T01":
        return "\n".join(f"- {note}" for note in notes)
    if layout == "T08":
        return "\n".join(f"Fact {i} | {note}" for i, note in enumerate(notes, 1))
    return " ".join(notes)


def select_minimal(facts):
    ranked = facts.assign(
        window=facts.exact_effective_start_utc.notna(),
        forward=facts.evidence_role.isin(["forecast", "announced"]),
        numeric=facts.unit.ne("category") & facts.unit.ne("flag") & facts.unit.ne(""),
    ).sort_values(
        ["window", "forward", "numeric", "fact_id"], ascending=[False, False, False, True]
    )
    return ranked.head(2).sort_values("fact_id")


def scoped(facts, lookup):
    return " ".join(dict.fromkeys(lookup[t] for t in facts.topic if t in lookup))


def episode(fact, representative, horizon):
    if pd.isna(fact.exact_effective_start_utc):
        return ()
    end = representative.latest_observable_target_utc
    step = pd.Timedelta(minutes=15)
    a = (fact.exact_effective_start_utc - end) / step
    b = (fact.exact_effective_end_utc - end) / step
    if not float(a).is_integer() or not float(b).is_integer():
        raise ValueError("Exact source window is off the product grid")
    first, last = int(a) - 1, int(b) - 2
    return ((first, last),) if 0 <= first <= last < horizon else ()


def render(study, row, arm, analogue):
    if arm == "R_text":
        return Briefing(statement(analogue), (), (), "active")
    strategy, _, information = arm.partition("_")
    if arm in ROBUST:
        strategy, information = arm, "both"
    archive = arm.endswith("_archive")
    if archive:
        strategy, information = arm.split("_")[:2]
    facts = study.select(row.case_id, information, archive=archive)
    if facts.empty and information != "context":
        return Briefing((), (), (), "abstained")
    note = factual(facts, strategy)
    extra, positions = "", ()
    exact = facts[facts.exact_effective_start_utc.notna()]
    if strategy == "T03":
        extra = study.revisions(row.case_id) if information != "news" else ""
        if not extra:
            compared = facts[facts.reference_value.ne("")]
            extra = " ".join(
                f"The reported comparison is {r.value} versus {r.reference_value} {r.unit} "
                f"for the stated reference, {r.reference_role}."
                for r in compared.itertuples()
            )
    elif strategy == "T04":
        note = factual(facts.sort_values("exact_effective_start_utc", na_position="last"), "T02")
        for item in exact.itertuples():
            where = episode(item, row, study.cfg["path_quarters"][row["mode"]])
            if where:
                positions += statement(item.note, episodes=where)
    elif strategy == "T05":
        extra = scoped(facts, MECHANISMS) + " Effects depend on offsets and expectations."
    elif strategy == "T06":
        extra = scoped(facts, CONTEXT)
    elif strategy == "T07":
        extra = (
            "These are source-scoped forecasts, schedules or prior observations. Countervailing "
            "conditions and the direction and size of any price response are uncertain."
        )
    elif strategy == "T09":
        extra = (
            "Limit any response to supported times and locations. Keep the numerical "
            "forecast where the evidence does not justify a change."
        )
    elif strategy == "T10":
        extra = (
            "A supply constraint could put upward pressure on prices. Replacement generation, "
            "imports or weaker demand could offset it. Prior pricing can absorb known news. "
            "Net pressure remains uncertain."
        )
    elif strategy == "T11":
        extra = (
            "The historical matches use released price-context shapes. They do not establish "
            "matching weather, asset conditions or dispatch. The quantiles describe variability."
            if information == "context"
            else ""
        )
    elif strategy == "T12":
        facts = select_minimal(facts)
        note = factual(facts, "T01")
    elif strategy == "P_order":
        note = factual(facts.iloc[::-1], "T02")
    elif strategy == "P_structure":
        note = " ".join(f"Source observation or outlook: {x}" for x in facts.note)
    elif strategy == "P_number":
        note = re.sub(r"(?<![\w\d.,:–-])([1-9]\d?)(?=\s+(?:GW|MW|°C|TWh)\b)", r"\1.0", note)
    elif strategy == "P_technical":
        note = re.sub(r"\bsolar power\b", "photovoltaic power", note, flags=re.I)
        note = re.sub(r"\bgas storage\b", "natural gas storage", note, flags=re.I)
    elif strategy == "P_length":
        note = " ".join(
            f"The following statement is limited to the source's scope. {x}" for x in facts.note
        )
    elif strategy == "P_identity":
        note = study.cases.loc[row.case_id, "delivery_day_berlin"] + ". " + note
    elif strategy == "P_anonymous":
        note = note.replace("NordLink", "the named interconnector").replace(
            "Pentecost Sunday", "a public holiday"
        )
    elif strategy == "P_uncertain":
        extra = "The size and direction of a price reaction remain uncertain."
    elif strategy in {"P_positive", "P_negative"}:
        label = "potential resilience" if strategy == "P_positive" else "potential risks"
        note = f"Read for {label}. {note}"
    elif strategy.startswith(("D_strong_", "D_conditional_")):
        direction = "rise" if strategy.endswith("_up") else "fall"
        if strategy.startswith("D_strong"):
            sentence = f"The forecast series is strongly expected to {direction}."
        else:
            sentence = f"The forecast series could {direction}."
        positions = statement(sentence, "level_shift")
    elif strategy == "D_placebo":
        goal = len(note.split())
        note = "".join(PLACEBO) * (goal // 35 + 2)
        note = " ".join(note.split()[:goal]).rstrip(".") + "."
        facts = facts.iloc[:0]
    elif strategy in {"D_located", "D_unlocated"}:
        if exact.empty:
            return Briefing((), (), (), "abstained")
        note = ""
        for item in exact.itertuples():
            where = episode(item, row, study.cfg["path_quarters"][row["mode"]])
            if where:
                positions += statement(item.note, episodes=where if strategy == "D_located" else ())
        facts = exact
    if information == "context":
        extra = " ".join(filter(None, (extra, analogue)))
    content = " ".join(filter(None, (note, extra)))
    all_parts = statement(content) + positions
    return Briefing(all_parts, *match_names(facts), "active" if all_parts else "abstained")


def schedule():
    arms = [f"{arm}_{scope}" for arm in ARMS if arm != "T11" for scope in SETS]
    extra = ["T01_both_archive", "T01_weather_archive", "T01_news_archive"]
    return [
        *PRIMARY,
        "T11_context",
        *(name for name in arms if name not in PRIMARY),
        *extra,
        *ROBUST,
    ]
