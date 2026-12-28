import re
from collections import Counter
from types import SimpleNamespace

import pandas as pd
import pytest

from intelligence.contextual_steering import (
    Arm,
    diagnostic_arms,
    make_statements,
    render,
    text_budget,
)


@pytest.fixture
def issue():
    return SimpleNamespace(
        last_delivery=pd.Timestamp("2025-03-01T04:30:00Z"),
        delivery=pd.Timestamp("2025-03-02T18:45:00Z"),
    )


@pytest.fixture
def evidence():
    return {
        "numerical_vector": [13.5, 15.2, 220, 7.7, 9.1, 180],
        "narrative_factual": "The current delivery forecasts are published.",
        "narrative_revision": "Verified renewable forecasts changed.",
        "narrative_informed": "Conventional output may respond.",
        "narrative_directional": "Conditional downward spread pressure.",
        "weather_conflict": False,
        "spread_hypothesis": -1,
        "expected_revision_hours": 3,
        "revision_evidence": "supported",
        "operational_source_ids": [],
        "auction": 70.0,
        "auction_wind_change": 2.3,
        "seasonal_wind_change": -1.2,
        "yesterday_wind": 8.3,
        "analogue_low": -35.0,
        "analogue_median": -12.0,
        "analogue_high": 25.0,
        "analogue_text": "Released analogue distributions remain uncertain.",
    }


def test_native_clock_is_anchored_to_the_delayed_context(issue, evidence):
    pytest.importorskip("chronos")
    arm = Arm("translation", "N10", "S2")
    assert (issue.delivery - issue.last_delivery) / pd.Timedelta(minutes=15) == 153
    result, reason, sign = make_statements(issue, evidence, render(evidence, arm), arm, 208, 1)
    assert sign == -1 and not reason
    assert result[0].type == "level_shift"
    assert result[0].variate == "target" and not result[0].value_hints
    assert result[0].episodes == ((149, 160),)
    quarter = Arm("translation", "N10", "S2", treatment="quarter")
    one, *_ = make_statements(issue, evidence, "conditional", quarter, 208, 1)
    assert one[0].episodes == ((152, 152),)


def test_constrained_policy_abstains_and_keeps_misleading_stress_offline(issue, evidence):
    pytest.importorskip("chronos")
    arm = Arm("translation", "N10", "S4")
    changed = {**evidence, "weather_conflict": True}
    statements, reason, sign = make_statements(issue, changed, "conditional", arm, 208, 1)
    assert not statements and "conflict" in reason and sign == 0
    for label in ("guarded_conflict", "guarded_magnitude", "guarded_timing"):
        stress = diagnostic_arms()[label]
        assert stress.offline
        outcome, reason, sign = make_statements(issue, evidence, "test", stress, 208, 1)
        assert not outcome and reason and sign == 0


def test_compatible_llm_choice_cannot_insert_unverified_direction(issue, evidence):
    pytest.importorskip("chronos")
    arm = Arm("translator", "N4", "S3")
    rejected = make_statements(issue, evidence, "weather", arm, 208, 1, llm_sign=1)
    valid = make_statements(issue, evidence, "weather", arm, 208, 1, llm_sign=-1)
    assert rejected[0] == () and "rejected" in rejected[1]
    assert valid[2] == -1 and valid[0][0].value_hints == ()


def test_analogue_waypoint_uses_only_the_released_spread_median(issue, evidence):
    pytest.importorskip("chronos")
    arm = Arm("retrieval", "N10", "S2", "analogue", "retrieved_target")
    statement, _, sign = make_statements(issue, evidence, "verified distribution", arm, 208, 1)
    assert statement[0].type == "waypoint"
    assert statement[0].value_hints == (-12.0,)
    assert sign == -1
    weak, reason, _ = make_statements(
        issue, {**evidence, "analogue_median": 0.1}, "verified distribution", arm, 208, 1
    )
    assert weak == () and "small" in reason


def test_paraphrases_preserve_the_six_numbers(evidence):
    expected = Counter(str(float(v)).removesuffix(".0") for v in evidence["numerical_vector"])
    sent = [render(evidence, diagnostic_arms()[f"paraphrase_{k}"]) for k in "abc"]
    assert len(set(sent)) == 3
    for text in sent:
        found = Counter(re.findall(r"[0-9]+(?:\.[0-9]+)?", text))
        assert found == expected


def test_wording_budget_preserves_the_base_facts(evidence):
    class WordTokenizer:
        def encode(self, text, *, add_special_tokens):
            return text.split()

    tokenizer = WordTokenizer()
    short = text_budget(evidence, "same_facts_16", tokenizer)
    long = text_budget(evidence, "same_facts_128", tokenizer)
    additional = text_budget(evidence, "add_facts_128", tokenizer)
    assert len(short.split()) <= 16
    assert long.startswith(short)
    assert re.findall(r"\d+\.\d+", short) == re.findall(r"\d+\.\d+", long)
    assert len(re.findall(r"\d+\.\d+", additional)) > len(re.findall(r"\d+\.\d+", short))
