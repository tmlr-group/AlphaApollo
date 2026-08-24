from __future__ import annotations

import pytest

from alphaapollo.evolving.memory.extraction import extract_memory_content
from alphaapollo.evolving.memory.metrics import RunSummary, memory_effect


def test_extraction_keeps_verified_answer_and_drops_unclosed_thinking() -> None:
    content = extract_memory_content(
        "work\nTherefore x=204\n\\boxed{204}\n<think>private unfinished reasoning",
        is_solve=True,
    )

    assert "verified answer: 204" in content
    assert "private unfinished" not in content


def test_failure_extraction_binds_bounded_feedback() -> None:
    content = extract_memory_content(
        "candidate \\boxed{7}",
        is_solve=False,
        failure_feedback="contradiction in parity check",
    )

    assert "failed candidate: 7" in content
    assert "contradiction in parity check" in content


def test_memory_effect_reports_rrr_accuracy_and_tokens() -> None:
    effect = memory_effect(
        memory_on=RunSummary(redundant_weighted=2, accuracy=0.8, tokens=90),
        no_memory=RunSummary(redundant_weighted=4, accuracy=0.7, tokens=100),
    )

    assert effect.rrr == pytest.approx(0.5)
    assert effect.delta_acc == pytest.approx(0.1)
    assert effect.delta_token == -10
    assert effect.passes_gate
