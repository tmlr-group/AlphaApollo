"""Shared GPU-free / Docker-free fakes + fixtures for tests/verifiers.

The verifier layer keeps every expensive collaborator behind an injectable seam
(the house GPU-free idiom — RESEARCH.md Pattern 1; mirrors
``reward_model/scalar_rm.py`` ``score()`` + the ``tests/poc-scaffold`` Mock
idiom). This conftest defines the three in-process fakes for those seams so the
entire ``tests/verifiers`` suite runs without a GPU, a Docker daemon, or a real
pytest subprocess:

  - ``FakeScorer``  — CPU stand-in for the ArmoRM ``Scorer`` (WeakVerifier, 02-04).
  - ``FakeLeanRunner`` — stand-in for the Lean-runner callable (FormalVerifier,
    02-05); returns a configurable ``(exit_code, stdout, stderr)`` triple.
  - ``FakePytestRunner`` — stand-in for the pytest-runner callable
    (ExecutableVerifier, 02-04); returns a configurable parsed-report dict.

The synthetic ``ProblemSpec`` / ``VerifierResult`` builders from
``tests/schema/conftest.py`` are re-used as references for valid frozen-contract
inputs (imported lazily inside fixtures so this module imports with zero GPU /
Docker / Ray dependency).

No GPU/Docker/Ray imports at module top level (acceptance criterion).
"""

from __future__ import annotations

import logging
from typing import Callable

import pytest

from alphaapollo.schema.enums import Verdict, VerifierLayer
from alphaapollo.schema.models import VerifierResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Scorer fake (WeakVerifier seam — D-06)
# ---------------------------------------------------------------------------
class FakeScorer:
    """CPU stand-in for the ArmoRM ``Scorer`` protocol (``score`` -> float).

    The production scorer is the GPU ``ScalarRewardModel`` Ray actor; this fake
    keeps the WeakVerifier wiring + the "never raises on malformed text" test
    GPU-free. The returned score is either a fixed constant or, when
    ``score_fn`` is supplied, computed from ``(prompt, completion)`` so a test
    can drive pass/fail thresholds deterministically. Setting ``raises=True``
    makes ``score`` raise to exercise the WeakVerifier never-raise contract.
    """

    def __init__(
        self,
        constant: float = 1.0,
        *,
        score_fn: Callable[[str, str], float] | None = None,
        raises: bool = False,
    ) -> None:
        self._constant = constant
        self._score_fn = score_fn
        self._raises = raises

    def score(self, prompt: str, completion: str) -> float:
        """Return a deterministic CPU score for ``(prompt, completion)``."""
        if self._raises:
            raise RuntimeError("FakeScorer configured to raise")
        if self._score_fn is not None:
            return float(self._score_fn(prompt, completion))
        return float(self._constant)


# ---------------------------------------------------------------------------
# Judge-client fake (WeakVerifier step-judge seam — D-17b)
# ---------------------------------------------------------------------------
class FakeJudgeClient:
    """CPU stand-in for the ``JudgeClient`` protocol (``judge`` -> verdict dict).

    The production judge is the Qwen3-4B-Instruct-2507 solver model self-judging via a thin
    adapter over the reasoning ``SessionLLM`` (thinking-off, D-19a); this fake keeps
    the WeakVerifier step-judge wiring + its never-raise/defensive-parse contract
    GPU-free. ``judge`` returns either a fixed ``verdict`` dict or, when
    ``judge_fn`` is supplied, one computed from ``(problem, solution, steps)`` so a
    test can drive convergence / wrong-step / malformed paths deterministically.
    Setting ``raises=True`` makes ``judge`` raise to exercise the never-raise
    contract; ``verdict`` may also be a NON-dict (e.g. a stray ``<think>``-polluted
    string) to exercise the defensive-parse boundary.
    """

    _UNSET = object()

    def __init__(
        self,
        verdict: object = _UNSET,
        *,
        judge_fn: Callable[[str, str, "list[str] | None"], object] | None = None,
        raises: bool = False,
    ) -> None:
        # Distinguish "no verdict supplied" (default converged) from an explicit
        # ``verdict=None`` (a malformed non-dict verdict the defensive-parse path
        # must collapse to INCONCLUSIVE).
        self._verdict = {"converged": True} if verdict is self._UNSET else verdict
        self._judge_fn = judge_fn
        self._raises = raises
        self.calls: list[dict] = []

    def judge(
        self,
        *,
        problem: str,
        solution: str,
        steps: "list[str] | None" = None,
    ) -> object:
        """Return a deterministic CPU judgement for ``(problem, solution, steps)``."""
        self.calls.append({"problem": problem, "solution": solution, "steps": steps})
        if self._raises:
            raise RuntimeError("FakeJudgeClient configured to raise")
        if self._judge_fn is not None:
            return self._judge_fn(problem, solution, steps)
        return self._verdict


# ---------------------------------------------------------------------------
# Lean-runner fake (FormalVerifier seam — D-03/D-04)
# ---------------------------------------------------------------------------
class FakeLeanRunner:
    """Stand-in for the Lean-runner callable (proof -> exit/stdout/stderr).

    Lets ``test_formal`` run the FormalVerifier compile-check logic without the
    pinned Lean Docker image. ``__call__`` ignores the candidate proof text and
    returns the configured ``(exit_code, stdout, stderr)`` triple — the
    FormalVerifier maps that triple onto a ``VerifierResult`` (exit 0 + no
    "sorry"/"error:" -> pass trust 3).
    """

    def __init__(
        self,
        exit_code: int = 0,
        stdout: str = "",
        stderr: str = "",
    ) -> None:
        self._exit_code = exit_code
        self._stdout = stdout
        self._stderr = stderr

    def __call__(self, proof: str) -> tuple[int, str, str]:
        """Return the configured ``(exit_code, stdout, stderr)`` for ``proof``."""
        return self._exit_code, self._stdout, self._stderr


# ---------------------------------------------------------------------------
# pytest-runner fake (ExecutableVerifier seam — VERIFY-03)
# ---------------------------------------------------------------------------
class FakePytestRunner:
    """Stand-in for the pytest-runner callable (code+test -> parsed report).

    Lets ``test_executable`` run the ExecutableVerifier parsing logic without a
    real pytest subprocess. ``__call__`` returns the configured parsed-report
    dict (the stable ``pytest-json-report`` subset: ``tests`` list with
    ``nodeid`` / ``outcome``), so the ExecutableVerifier can extract the first
    failing case into ``VerifierResult.details`` deterministically.
    """

    def __init__(self, report: dict | None = None) -> None:
        self._report = report if report is not None else {"tests": [], "exitcode": 0}

    def __call__(self, code: str, test: str) -> dict:
        """Return the configured parsed-report dict for ``(code, test)``."""
        return self._report


# ---------------------------------------------------------------------------
# Fixtures exposing the fakes
# ---------------------------------------------------------------------------
@pytest.fixture
def fake_scorer() -> FakeScorer:
    """A passing CPU ``FakeScorer`` (constant score 1.0)."""
    return FakeScorer(constant=1.0)


@pytest.fixture
def fake_scorer_factory() -> Callable[..., FakeScorer]:
    """Factory so a test can build a ``FakeScorer`` with custom behavior."""
    return FakeScorer


@pytest.fixture
def fake_judge_client() -> FakeJudgeClient:
    """A ``FakeJudgeClient`` reporting a converged (no-issue) judgement."""
    return FakeJudgeClient({"converged": True})


@pytest.fixture
def fake_judge_client_factory() -> Callable[..., FakeJudgeClient]:
    """Factory so a test can build a ``FakeJudgeClient`` with custom behavior."""
    return FakeJudgeClient


@pytest.fixture
def fake_lean_runner() -> FakeLeanRunner:
    """A ``FakeLeanRunner`` that reports a clean compile (exit 0, no output)."""
    return FakeLeanRunner(exit_code=0, stdout="", stderr="")


@pytest.fixture
def fake_lean_runner_factory() -> Callable[..., FakeLeanRunner]:
    """Factory so a test can build a ``FakeLeanRunner`` with custom output."""
    return FakeLeanRunner


@pytest.fixture
def fake_pytest_runner() -> FakePytestRunner:
    """A ``FakePytestRunner`` reporting an all-pass run (no failing tests)."""
    return FakePytestRunner({"tests": [{"nodeid": "t::ok", "outcome": "passed"}], "exitcode": 0})


@pytest.fixture
def fake_pytest_runner_factory() -> Callable[..., FakePytestRunner]:
    """Factory so a test can build a ``FakePytestRunner`` with a custom report."""
    return FakePytestRunner


@pytest.fixture
def make_verifier_result() -> Callable[..., VerifierResult]:
    """Build a minimal valid frozen ``VerifierResult`` for synthetic inputs.

    Mirrors ``tests/schema/conftest.py:_make_verifier_result`` but
    parameterized so verifier tests can assert on layer/verdict/trust without
    re-deriving the frozen shape. ``extra="forbid"`` — no new fields.
    """

    def _make(
        *,
        verifier_id: str = "fake",
        layer: VerifierLayer = VerifierLayer.WEAK,
        trust_level: int = 1,
        verdict: Verdict = Verdict.PASS,
        score: float = 1.0,
    ) -> VerifierResult:
        return VerifierResult(
            verifier_id=verifier_id,
            layer=layer,
            trust_level=trust_level,
            verdict=verdict,
            score=score,
        )

    return _make
