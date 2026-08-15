"""AIME checker coverage plus the canonical benchmark API seam.

Gold is not bundled with the package: it comes from the private projection of a
prepared dataset, so these tests supply their own fixtures.
"""

from __future__ import annotations

from pathlib import Path

from alphaapollo.workflows.evaluation import (
    AimeProblem,
    check_aime_answer,
    normalize_integer_answer,
)


def _problem(gold: str = "204") -> AimeProblem:
    return AimeProblem(
        id="1",
        problem="Reasoning... The final answer is 204",
        gold_answer=gold,
        year="2024",
        url="",
    )


def test_package_no_longer_ships_gold_answers() -> None:
    import alphaapollo.workflows.evaluation as evaluation

    assert not hasattr(evaluation, "load_dataset")
    assert not hasattr(evaluation, "DATASETS")
    assert normalize_integer_answer("204") == 204


def test_checker_is_integer_normalized() -> None:
    assert check_aime_answer("204", "204") is True
    assert check_aime_answer("$204$", "204") is True
    assert check_aime_answer("204.", "204") is True
    assert check_aime_answer("205", "204") is False
    assert check_aime_answer(None, "204") is None
    assert check_aime_answer("no number here", "204") is None


def test_checker_rejects_disclaimers_and_prose() -> None:
    assert check_aime_answer("204 is not justified", "204") is None
    assert check_aime_answer("I cannot solve this; maybe 204?", "204") is None
    assert check_aime_answer("between 1 and 2", "1") is None


def test_checker_accepts_integral_decimal_and_prefixes() -> None:
    assert check_aime_answer("204.0", "204") is True
    assert check_aime_answer("answer: 204", "204") is True
    assert check_aime_answer("= 204", "204") is True


def _canonical_mapping(tmp_path: Path) -> dict:
    return {
        "version": 1,
        "workflow": {
            "version": 1,
            "name": "aime_harness_test",
            "roles": [
                {
                    "id": "solver",
                    "target": "solver",
                    "system_prompt": "Solve the public problem.",
                }
            ],
            "steps": [
                {
                    "id": "solve",
                    "kind": "agent",
                    "role": "solver",
                    "output": True,
                }
            ],
            "entry_step": "solve",
            "transitions": [],
        },
        "dataset": {"path": str(tmp_path / "unused.jsonl")},
        "runtimes": {
            "solver": {
                "type": "alphaapollo",
                "options": {
                    "backend": {
                        "type": "fake",
                        "options": {"text": "Reasoning... The final answer is 204"},
                    },
                    "model": "offline",
                    "sampling": {"temperature": 0.0, "max_tokens": 32},
                    "max_turns": 1,
                },
            }
        },
        "verifiers": {},
        "environment": {"type": "text_only", "options": {}},
        "output": {"directory": str(tmp_path / "configured")},
        "matrix": {"dataset": "aime2024_30", "conditions": ["no_tool"]},
    }
