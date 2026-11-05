"""Legacy consumers use the canonical formal providers and their safeguards."""

import importlib

import pytest


@pytest.mark.parametrize(
    ("legacy", "canonical"),
    [
        *[
            (f"common.grader.{name}", f"scorer.formal.{name}")
            for name in ("base", "exact", "environment", "registry")
        ],
        ("common.grader.math.symbolic", "scorer.math.symbolic"),
        ("common.grader.bio.models", "scorer.bio.models"),
        ("common.grader.bio.bundle", "scorer.bio.bundle"),
        ("data_preprocess.bio.task_package", "data_preprocess.bio.task_package"),
        ("data_preprocess.bio.perturbhd.evaluator", "data_preprocess.bio.perturbhd.evaluator"),
    ],
)
def test_legacy_modules_share_canonical_identity(legacy, canonical):
    assert importlib.import_module(f"alphaapollo.{legacy}") is importlib.import_module(
        f"alphadiana.{canonical}"
    )


def test_legacy_symbolic_entry_rejects_programming_payload(tmp_path):
    pytest.importorskip("sympy")
    from alphaapollo.integrations.diana.grading.math.symbolic import (
        MathExpressionGrader,
        check_math_expression,
    )

    marker = tmp_path / "must-not-be-created"
    payload = f"__import__('pathlib').Path({str(marker)!r}).write_text('unexpected')"
    assert MathExpressionGrader.protocol == "apollo.math_expression.v2"
    assert check_math_expression(payload, "1", timeout_s=5) is None
    assert not marker.exists()
    assert check_math_expression("f(x) + f(x)", "2*f(x)", timeout_s=5) is True


def test_online_answer_policies_remain_apollo_owned():
    from alphaapollo.domains.math.answers import equivalence, latex
    from alphaapollo.reasoning.verification.answers import declared

    assert declared.__name__.startswith("alphaapollo.")
    assert equivalence.__name__.startswith("alphaapollo.")
    assert latex.__name__.startswith("alphaapollo.")
