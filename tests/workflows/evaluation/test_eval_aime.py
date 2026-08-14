"""AIME data/checker coverage plus the canonical benchmark API seam."""

from __future__ import annotations

from pathlib import Path

import pytest

from alphaapollo.workflows.evaluation import (
    DATASETS,
    check_aime_answer,
    load_aime2024,
    load_aime2026,
    load_dataset,
    normalize_integer_answer,
    run_aime2024,
)
from alphaapollo.workflows.evaluation.config import parse_config


def test_dataset_loads_thirty_problems_with_gold() -> None:
    problems = load_aime2024()
    assert len(problems) == 30
    assert all(problem.problem and problem.gold_answer for problem in problems)
    assert all(normalize_integer_answer(problem.gold_answer) is not None for problem in problems)


def test_aime2026_loads_thirty_problems_with_scoreable_gold() -> None:
    problems = load_aime2026()
    assert len(problems) == 30
    assert all(problem.problem and problem.gold_answer for problem in problems)
    assert all(problem.year == "2026" for problem in problems)
    golds = [normalize_integer_answer(problem.gold_answer) for problem in problems]
    assert all(gold is not None and 0 <= gold <= 999 for gold in golds)
    assert len({problem.id for problem in problems}) == 30


def test_load_dataset_dispatches_by_name_and_rejects_unknown() -> None:
    assert set(DATASETS) == {"aime2024_30", "aime2026_30"}
    assert len(load_dataset("aime2024_30")) == 30
    assert len(load_dataset("aime2026_30")) == 30
    with pytest.raises(ValueError, match="unknown dataset"):
        load_dataset("aime2099_30")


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
    problem = load_aime2024()[0]
    problem = type(problem)(
        id=problem.id,
        problem=problem.problem,
        gold_answer="204",
        year=problem.year,
        url=problem.url,
    )
    report = run_aime2024(
        parse_config(_canonical_mapping(tmp_path)),
        workdir=tmp_path / "runs",
        problems=[problem],
    )

    assert report.n == 1
    assert report.n_correct == 1
    assert report.n_certified == 0
    assert report.false_positive_certifications == 0


def test_harness_rejects_negative_limit_before_execution(tmp_path: Path) -> None:
    config = parse_config(_canonical_mapping(tmp_path))
    with pytest.raises(ValueError, match="non-negative"):
        run_aime2024(config, workdir=tmp_path, limit=-1)
