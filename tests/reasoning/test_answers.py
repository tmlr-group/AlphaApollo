"""Shared boxed-answer extraction used by the scorer, package, and verifier."""

from __future__ import annotations

from alphaapollo.reasoning.answers import extract_boxed_answer


def test_extracts_simple_boxed_value() -> None:
    assert extract_boxed_answer("Work: 40 + 2 = 42. \\boxed{42}") == "42"


def test_last_box_wins_when_multiple() -> None:
    assert extract_boxed_answer("First \\boxed{7}, on reflection \\boxed{42}") == "42"


def test_nested_latex_box_is_extracted_whole() -> None:
    assert extract_boxed_answer("Final: \\boxed{\\text{204}}") == "204"


def test_frac_box_is_kept_whole() -> None:
    # A \frac is unscoreable by the integer checker, which is safe (checker returns None).
    assert extract_boxed_answer("\\boxed{\\frac{408}{2}}") == "\\frac{408}{2}"


def test_unclosed_box_returns_none_not_truncated() -> None:
    assert extract_boxed_answer("oops \\boxed{204 and the rest is missing") is None


def test_no_box_or_empty_returns_none() -> None:
    assert extract_boxed_answer("I think it is 42.") is None
    assert extract_boxed_answer("") is None
    assert extract_boxed_answer(None) is None
