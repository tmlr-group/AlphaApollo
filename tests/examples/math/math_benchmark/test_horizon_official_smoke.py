"""Opt-in deterministic official-evaluator probes, not model benchmark results.

Set HORIZON_MATH_SMOKE_PYTHON to a Python wrapper that runs the complete
evaluator in an external disposable sandbox. No credentials/model calls are
needed. The default checkout is ignored and must be obtained separately.
"""

import json
import os
from pathlib import Path

import pytest

from alphaapollo.reasoning.verification import VerificationRequest
from examples.math.horizon_math import HorizonMathVerifier, load_tasks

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
