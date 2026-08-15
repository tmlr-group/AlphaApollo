"""AIME checker coverage plus the canonical benchmark API seam.

Gold is not bundled with the package: it comes from the private projection of a
prepared dataset, so these tests supply their own fixtures.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from alphaapollo.workflows.evaluation import (
    AimeProblem,
    check_aime_answer,
    normalize_integer_answer,
    run_aime2024,
)
from alphaapollo.workflows.evaluation.config import parse_config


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


def test_harness_requires_explicit_problems(tmp_path: Path) -> None:
    config = parse_config(_canonical_mapping(tmp_path))
    with pytest.raises(ValueError, match="problems is required"):
        run_aime2024(config, workdir=tmp_path / "runs")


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
        "evaluation": {"dataset": "aime2024_30", "conditions": ["no_tool"]},
    }


def test_harness_accepts_only_canonical_config_and_scores_out_of_band(tmp_path: Path) -> None:
    report = run_aime2024(
        parse_config(_canonical_mapping(tmp_path)),
        workdir=tmp_path / "runs",
        problems=[_problem()],
    )

    assert report.n == 1
    assert report.n_correct == 1
    assert report.n_certified == 0
    assert report.false_positive_certifications == 0


def test_harness_rejects_negative_limit_before_execution(tmp_path: Path) -> None:
    config = parse_config(_canonical_mapping(tmp_path))
    with pytest.raises(ValueError, match="non-negative"):
        run_aime2024(config, workdir=tmp_path, problems=[_problem()], limit=-1)
