"""Opt-in deterministic official-evaluator probes, not model benchmark results.

Set HORIZON_MATH_SMOKE_PYTHON to a Python wrapper that runs the complete
evaluator in an external disposable sandbox. No credentials/model calls are
needed. The default checkout is ignored and must be obtained separately.
"""

import json
import os
from pathlib import Path

import pytest

from alphaapollo.data_preprocess.math.horizon_math.problem import load_tasks
from alphaapollo.reasoning.verification import VerificationRequest
from alphaapollo.reasoning.verification.math.horizon_math import HorizonMathVerifier

_PYTHON = os.environ.get("HORIZON_MATH_SMOKE_PYTHON")
_ROOT = Path(__file__).resolve().parents[4] / "examples/math/horizon_math/upstream"
pytestmark = pytest.mark.skipif(not _PYTHON, reason="opt-in external evaluator sandbox required")


@pytest.fixture(scope="module")
def official():
    root = Path(os.environ.get("HORIZON_MATH_SMOKE_ROOT", str(_ROOT)))
    return (
        root,
        HorizonMathVerifier(
            root,
            python_executable=_PYTHON,
            timeout_s=45,
            allow_unsafe_host_execution=True,
        ),
        load_tasks(root),
    )


def _verify(official, index, source):
    _, verifier, tasks = official
    task = tasks[index]
    result = verifier.verify(
        VerificationRequest(
            request_id=f"smoke-{index}",
            problem=task.problem,
            candidate=source,
            metadata=task.metadata,
        )
    )
    details = result.details
    print(
        json.dumps(
            {
                "task_index": index,
                "task_id": task.input_id,
                "valid": details["valid"],
                "benchmark_success": details["benchmark_success"],
                "raw_score": details["raw_score"],
                "score": details["score"],
                "error_type": details["metrics"].get("error_type"),
            }
        )
    )
    return result


def test_known_numeric_identity(official):
    result = _verify(
        official,
        30,
        """def proposed_solution():
    from mpmath import mp
    mp.dps = 100
    return (mp.zeta(3)**3 - 3*mp.zeta(3)*mp.zeta(6) + 2*mp.zeta(9))/6
""",
    )
    assert result.details["benchmark_success"] is True
    assert result.details["score"] >= 20


@pytest.mark.parametrize("index,signature", [(30, ""), (18, "n, lam")])
def test_numeric_non_improving(official, index, signature):
    result = _verify(official, index, f"def proposed_solution({signature}):\n    return 0\n")
    assert result.details["valid"] is True
    assert result.details["benchmark_success"] is False
    assert result.details["score"] == 0


def test_numeric_function_reference_transport_only(official):
    # Deliberately uses stored answers to test transport, NOT a mathematical
    # solution or a solver-visible artifact. No reference values are vendored.
    catalog = json.loads((official[0] / "data/problems_full.json").read_text())
    points = catalog[18]["test_points"]
    clauses = "\n".join(
        f"    if int(n) == {int(point['args'][0])} "
        f"and mp.mpf(lam) == mp.mpf({str(point['args'][1])!r}): "
        f"return mp.mpf({point['expected']!r})"
        for point in points
    )
    source = (
        "def proposed_solution(n, lam):\n    from mpmath import mp\n    mp.dps = 100\n" + clauses
    )
    result = _verify(official, 18, source)
    assert result.details["benchmark_success"] is True


@pytest.mark.parametrize(
    "index,source,raw",
    [
        (16, "def proposed_solution():\n    return [1.0] * 100\n", 2.0),
        (33, "def proposed_solution():\n    return [0, 0]\n", 1.0),
    ],
)
def test_valid_non_improving_objective(official, index, source, raw):
    result = _verify(official, index, source)
    assert result.details["valid"] is True
    assert result.details["benchmark_success"] is False
    assert result.details["raw_score"] == pytest.approx(raw)
    assert result.details["score"] == pytest.approx(-raw if index == 16 else raw)


@pytest.mark.parametrize(
    "index,source",
    [
        (16, "def proposed_solution():\n    return [0.0] * 100\n"),
        (33, "def proposed_solution():\n    return [0, 0, 0]\n"),
        (37, "def proposed_solution():\n    return [1, 1, 1]\n"),
    ],
)
def test_invalid_construction(official, index, source):
    result = _verify(official, index, source)
    assert result.verdict == "fail"
    assert result.details["score"] is None
    assert result.details["metrics"]["validator_message"]


def test_candidate_execution_error(official):
    result = _verify(
        official,
        30,
        "def proposed_solution():\n    return 1 / 0\n",
    )
    assert result.details["metrics"]["error_type"] == "execution"
    assert "ZeroDivisionError" in result.details["metrics"]["error_message"]
    assert result.details["score"] is None


def test_nested_scope_is_diagnostic_only(official):
    result = _verify(
        official,
        75,
        """def proposed_solution():
    return {'n': 7, 'k': 5,
            'rows': [[v * 32**i for v in [0, 1, 3, 7, 15, 31]] for i in range(7)]}
""",
    )
    assert result.details["valid"] is True
    assert result.details["benchmark_success"] is False
    assert result.details["raw_score"] is None
    assert result.details["score"] is None
    assert result.details["diagnostics"]["reported_scope"]["value"] == 33_285_996_544
    assert "not an official score" in result.feedback


def test_thin_triangle_baseline_sources_are_distinct(official):
    result = _verify(
        official, 72, "def proposed_solution():\n    return {'intercepts': [0.0] * 128}\n"
    )
    assert result.details["valid"] is True
    assert result.details["score"] == -result.details["raw_score"]
    assert result.details["diagnostics"]["baseline_identity"] == {
        "official_comparator": 0.1148103258186177,
        "validator_diagnostic": 191403 / 1605632,
    }


def test_radial_rescaling_retains_official_score_and_warning(official):
    results = []
    for scale in (1.0, 1.0000000009):
        results.append(
            _verify(
                official,
                73,
                f"""def proposed_solution():
    import math
    return {{'points': [[{scale!r} * math.cos(2*math.pi*k/15),
                        {scale!r} * math.sin(2*math.pi*k/15), 0.0] for k in range(15)]}}
""",
            )
        )
    assert all(result.details["valid"] for result in results)
    assert results[1].details["raw_score"] > results[0].details["raw_score"]
    assert all(result.details["benchmark_success"] is False for result in results)
    assert all(
        result.details["diagnostics"]["interpretation"] == "independent_geometry_check_required"
        for result in results
    )
