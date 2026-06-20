"""Behaviour tests for the Qwen3-4B-Instruct-2507 step-judge ``WeakVerifier`` (D-17b / D-19a).

Runs GPU/Ray-free against the CPU ``FakeJudgeClient`` from
``tests/verifiers/conftest.py``. The load-bearing assertions:

  - the judge IS the weak layer: ``verify`` calls ``judge.judge(problem=..,
    solution=.., steps=..)`` and maps the structured verdict onto a trust-1
    advisory ``VerifierResult`` (never certifies);
  - an actionable wrong-step verdict → WEAK ``FAIL`` with structured
    ``weak_step_feedback`` / ``wrong_step`` in ``details`` (the GT-free revise
    signal graph.py routes into ``repairable_failures``, D-17c);
  - a converged verdict → WEAK ``PASS`` at trust 1 (advisory — ``is_solve`` can
    never be reached from WEAK);
  - never-raise + defensive-parse: a raising judge AND a malformed / non-dict
    verdict (the shape a stray ``<think>``-polluted parse could produce even though
    the prod judge runs thinking-off, D-19a) both collapse to ``INCONCLUSIVE``,
    ``verify`` never raises;
  - the step feedback lives in the existing ``VerifierResult.details`` dict — NO
    new frozen field (XCUT-03).
"""

from __future__ import annotations

import pathlib

import pytest

from alphaapollo.schema.enums import Domain, Verdict, VerifierLayer
from alphaapollo.schema.models import ProblemSpec
from alphaapollo.verifiers.weak import WeakVerifier

# Import the CPU fake from the verifier conftest (no GPU/Ray).
from tests.verifiers.conftest import FakeJudgeClient

_WEAK_SOURCE = pathlib.Path("alphaapollo/verifiers/weak.py").read_text(encoding="utf-8")


def _spec(statement: str = "Find n such that n^2 = 49.") -> ProblemSpec:
    """A minimal valid frozen ProblemSpec for the weak step-judge."""
    return ProblemSpec(problem_statement=statement, domain=Domain.MATH)


# ---------------------------------------------------------------------------
# The judge IS the weak layer — wiring + injected seam
# ---------------------------------------------------------------------------
def test_verify_calls_injected_judge_with_problem_and_solution() -> None:
    judge = FakeJudgeClient({"converged": True})
    WeakVerifier(judge=judge).verify("Step 1. n = 7.", _spec("the-problem"))
    assert len(judge.calls) == 1
    call = judge.calls[0]
    assert call["problem"] == "the-problem"
    assert call["solution"] == "Step 1. n = 7."


def test_constructor_is_keyword_only_judge() -> None:
    judge = FakeJudgeClient({"converged": True})
    # keyword-only: positional construction must fail (no Scorer positional anymore).
    with pytest.raises(TypeError):
        WeakVerifier(judge)  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Wrong-step verdict → WEAK FAIL with structured step feedback (D-17b/c)
# ---------------------------------------------------------------------------
def test_wrong_step_verdict_fails_with_step_feedback_in_details() -> None:
    judge = FakeJudgeClient({
        "converged": False,
        "wrong_step": 2,
        "step_feedback": "Step 2 squares incorrectly: 7^2 = 49, not 14.",
        "format_issue": None,
    })
    result = WeakVerifier(judge=judge).verify("Step 1...\nStep 2...", _spec())
    assert result.verdict is Verdict.FAIL
    assert result.layer is VerifierLayer.WEAK
    assert result.trust_level == 1  # advisory — never certifies/blocks
    assert result.details["weak_step_feedback"] == (
        "Step 2 squares incorrectly: 7^2 = 49, not 14."
    )
    assert result.details["wrong_step"] == 2


def test_converged_false_without_wrong_step_still_fails() -> None:
    # converged is False is itself actionable even if wrong_step is None.
    judge = FakeJudgeClient({"converged": False, "step_feedback": "incomplete"})
    result = WeakVerifier(judge=judge).verify("partial", _spec())
    assert result.verdict is Verdict.FAIL
    assert result.details["wrong_step"] is None
    assert result.details["weak_step_feedback"] == "incomplete"


# ---------------------------------------------------------------------------
# Converged verdict → WEAK PASS at trust 1 (advisory — never a solve)
# ---------------------------------------------------------------------------
def test_converged_verdict_passes_at_trust_one() -> None:
    judge = FakeJudgeClient({"converged": True, "wrong_step": None})
    result = WeakVerifier(judge=judge).verify(r"\boxed{7}", _spec())
    assert result.verdict is Verdict.PASS
    assert result.layer is VerifierLayer.WEAK
    assert result.trust_level == 1  # advisory — is_solve can never reach this


# ---------------------------------------------------------------------------
# Never-raise + defensive-parse (VERIFY-04 / D-19a boundary)
# ---------------------------------------------------------------------------
def test_raising_judge_yields_inconclusive_not_raise() -> None:
    judge = FakeJudgeClient(raises=True)
    result = WeakVerifier(judge=judge).verify("anything", _spec())  # must NOT raise
    assert result.verdict is Verdict.INCONCLUSIVE
    assert result.trust_level == 1


@pytest.mark.parametrize(
    "malformed",
    [
        "not a dict — e.g. a stray <think> trace leaked through",
        ["converged", "wrong_step"],
        None,
        42,
    ],
)
def test_malformed_non_dict_verdict_yields_inconclusive(malformed: object) -> None:
    # A malformed/non-dict judgement (the shape a stray <think>-polluted parse could
    # produce even though the prod judge is thinking-off, D-19a) → INCONCLUSIVE via
    # the never-raise/defensive-parse boundary.
    judge = FakeJudgeClient(verdict=malformed)
    result = WeakVerifier(judge=judge).verify("x", _spec())
    assert result.verdict is Verdict.INCONCLUSIVE
    assert result.trust_level == 1


@pytest.mark.parametrize("garbage", ["", "\x00\x01garbage", "🙂" * 50, "}{][)("])
def test_garbage_candidate_never_raises(garbage: str) -> None:
    judge = FakeJudgeClient({"converged": True})
    result = WeakVerifier(judge=judge).verify(garbage, _spec())
    assert result.verdict in (Verdict.PASS, Verdict.FAIL, Verdict.INCONCLUSIVE)
    assert result.trust_level == 1


# ---------------------------------------------------------------------------
# Source assertions — no reasoning/openai/ray import; thinking-off documented
# ---------------------------------------------------------------------------
def test_source_no_reasoning_or_gpu_imports_at_module_top() -> None:
    code_lines = [
        ln for ln in _WEAK_SOURCE.splitlines()
        if ln.startswith(("import ", "from "))
    ]
    code = "\n".join(code_lines)
    assert "alphaapollo.reasoning" not in code
    assert "import openai" not in code
    assert "import ray" not in code


def test_source_pins_trust_at_one_and_uses_judge_seam() -> None:
    assert "trust_level=2" not in _WEAK_SOURCE
    assert "JudgeClient" in _WEAK_SOURCE
    assert "Verdict.INCONCLUSIVE" in _WEAK_SOURCE


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-x", "-q"]))
