"""Shared boxed-answer extraction used by the scorer, package, and verifier."""

from __future__ import annotations

from alphaapollo.workflows.evaluation.answers import extract_boxed_answer, extract_final_answer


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


# ---- extract_final_answer: the forgiving fallback used for no-box runs ----


def test_final_answer_prefers_box_over_prose() -> None:
    assert extract_final_answer("The answer is 7. On reflection \\boxed{42}") == "42"


def test_final_answer_from_explicit_statement_when_no_box() -> None:
    assert extract_final_answer("Long derivation...\nTherefore the final answer is 204.") == "204"
    assert extract_final_answer("...\nanswer = 371") == "371"
    assert extract_final_answer("...\nAnswer: 55") == "55"


def test_final_answer_from_trailing_standalone_integer_line() -> None:
    assert extract_final_answer("... so we get\n\n$204$") == "204"
    assert extract_final_answer("work work\n**113**") == "113"
    assert extract_final_answer("work\n204") == "204"


def test_final_answer_last_statement_wins() -> None:
    assert extract_final_answer("answer is 7 ... but actually the answer is 42") == "42"


def test_final_answer_ignores_midreasoning_and_years() -> None:
    # A number only mentioned mid-reasoning (not in the tail, not a standalone
    # line, no answer cue) is not surfaced.
    prose = "We consider 500 cases. " + ("filler. " * 200) + "The proof concludes here."
    assert extract_final_answer(prose) is None
    # A 4-digit year is out of the AIME 0-999 range and is not matched.
    assert extract_final_answer("This was first posed in\n2026") is None


def test_final_answer_none_when_no_candidate() -> None:
    assert extract_final_answer("") is None
    assert extract_final_answer(None) is None
    assert extract_final_answer("A purely prose conclusion with no number at the end.") is None
