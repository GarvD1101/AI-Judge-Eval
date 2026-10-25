"""Tests for JSON parsing of judge outputs across edge cases."""
import pytest
from src.prompts import extract_balanced_json
from src.run_judge import parse_judgment


def test_fenced_json():
    text = "```json\n{\"verdict\": \"pass\", \"reason\": \"All facts align accurately.\"}\n```"
    ok, verdict, criteria, reason, inconsistent = parse_judgment(text, "C0_bare")
    assert ok
    assert verdict == "pass"
    assert reason == "All facts align accurately."


def test_extra_text_around_json():
    text = (
        "Here is my evaluation after considering the context:\n"
        "{\"verdict\": \"fail\", \"reason\": \"Wrong ANC visits.\"}\n"
        "Hope this helps!"
    )
    ok, verdict, criteria, reason, inconsistent = parse_judgment(text, "C2_reference")
    assert ok
    assert verdict == "fail"
    assert reason == "Wrong ANC visits."


def test_missing_field_in_rubric():
    # C1 requires 4 boolean criteria
    text = "{\"verdict\": \"pass\", \"reason\": \"Good answer.\"}"
    ok, verdict, criteria, reason, inconsistent = parse_judgment(text, "C1_rubric")
    assert not ok
    assert verdict is None


def test_wrong_enum():
    text = "{\"verdict\": \"maybe\", \"reason\": \"Not sure.\"}"
    ok, verdict, criteria, reason, inconsistent = parse_judgment(text, "C0_bare")
    assert not ok
    assert verdict is None


def test_empty_string_and_none():
    assert not parse_judgment("", "C0_bare")[0]
    assert not parse_judgment("   ", "C0_bare")[0]
    assert not parse_judgment(None, "C0_bare")[0]


def test_c3_rubric_parsing_and_inconsistent_verdict():
    # Valid C3 pass with all true criteria
    text_pass = """{
        "verdict": "pass",
        "criteria": {
            "factual_accuracy": true,
            "completeness": true,
            "no_unsupported_claims": true,
            "relevance": true
        },
        "reason": "Matches reference completely."
    }"""
    ok, verdict, criteria, reason, inconsistent = parse_judgment(text_pass, "C3_rubric_reference")
    assert ok
    assert verdict == "pass"
    assert criteria.factual_accuracy is True
    assert not inconsistent

    # Inconsistent verdict: verdict is pass, but factual_accuracy is false
    text_inconsistent = """{
        "verdict": "pass",
        "criteria": {
            "factual_accuracy": false,
            "completeness": true,
            "no_unsupported_claims": true,
            "relevance": true
        },
        "reason": "Passing anyway."
    }"""
    ok2, verdict2, criteria2, reason2, inconsistent2 = parse_judgment(
        text_inconsistent, "C3_rubric_reference"
    )
    assert ok2
    assert verdict2 == "pass"
    assert criteria2.factual_accuracy is False
    assert inconsistent2 is True
