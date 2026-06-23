"""Verifier interface contracts (the Wave-1 interface-first skeleton).

This module defines the protocol surface every later verifier plan implements
against (02-04 Weak/Executable, 02-05 Formal/stubs, 02-06 VerifierGraph) so the
implementation order is interface-first, not a scavenger hunt. It is CONTRACTS
ONLY — no behavior, no I/O, no GPU/Docker/Ray, ZERO verl coupling (XCUT-02).

Two seam shapes (RESEARCH.md Pattern 1; mirrors ``core/.../base_env.py`` ABC
idiom + the injectable-collaborator idiom from ``reward_model/scalar_rm.py``):

  - ``Verifier`` — the verifier contract itself: ``verify(candidate, spec) ->
    VerifierResult``. Modeled as a ``runtime_checkable`` ``Protocol`` so concrete
    verifiers need not inherit it; the frozen ``VerifierResult`` is the return
    shape (``extra="forbid`` — never add fields).
  - ``Scorer`` / ``LeanRunner`` / ``PytestRunner`` — the injectable expensive
    collaborators each concrete verifier takes by constructor injection, so the
    whole test suite runs against the CPU/in-process fakes in
    ``tests/verifiers/conftest.py``.

Constraints (CONVENTIONS.md): ``from __future__ import annotations`` first;
stdlib -> third-party -> ``alphaapollo.*`` import groups; ``%``-style logger args;
no field added to any frozen schema model.
"""

from __future__ import annotations

import logging
from typing import Any, Protocol, runtime_checkable

from alphaapollo.schema.models import ProblemSpec, VerifierResult

logger = logging.getLogger(__name__)


@runtime_checkable
class Verifier(Protocol):
    """Contract for a single verifier layer (weak / executable / formal / ...).

    A verifier judges a candidate solution against a problem and emits a frozen
    ``VerifierResult``. Concrete implementations live in later plans
    (``WeakVerifier`` 02-04, ``ExecutableVerifier`` 02-04, ``FormalVerifier``
    02-05, scientific/meta stubs 02-05); the ``VerifierGraph`` (02-06) composes
    them cheap -> expensive.

    The contract is intentionally minimal so it composes uniformly across layers.
    """

    def verify(self, candidate: Any, spec: ProblemSpec) -> VerifierResult:
        """Judge ``candidate`` against ``spec`` and return a ``VerifierResult``.

        Args:
            candidate: The candidate solution to judge. Its concrete shape is
                layer-specific (free-text completion for weak; code+test for
                executable; a Lean proof string for formal).
            spec: The frozen ``ProblemSpec`` carrying ``domain`` +
                ``success_criteria`` used for routing and the gold answer.

        Returns:
            A frozen ``VerifierResult`` with ``layer`` / ``trust_level`` /
            ``verdict`` / ``score`` populated. A verifier MUST NOT add fields to
            the frozen model; per-run extras go in ``VerifierResult.details``.
            Soft verifiers (weak) MUST NOT raise on malformed input — they
            return an ``inconclusive`` verdict instead (VERIFY-04 / D-07).
        """
        ...


@runtime_checkable
class Scorer(Protocol):
    """Injectable soft-scoring collaborator for ``WeakVerifier`` (D-06).

    Production implementation = the ArmoRM ``ScalarRewardModel`` Ray GPU actor
    consumed via its ``score(prompt, completion) -> float`` text interface (NOT
    via ``DataProto`` — keep zero verl coupling). Tests inject the CPU
    ``FakeScorer``.
    """

    def score(self, prompt: str, completion: str) -> float:
        """Return a scalar reward in ``[0, 1]`` for the ``(prompt, completion)`` pair."""
        ...


@runtime_checkable
class JudgeClient(Protocol):
    """Injectable LLM step-judge collaborator for ``WeakVerifier`` (D-17b).

    The weak layer is the *solver model judging its own solution and its
    intermediate steps* (D-17b/D-17e): the SAME Qwen3-4B-Instruct-2507 that proposes/revises
    is asked, as a judge, whether the solution converged and — if not — WHICH
    step is wrong. The structured verdict it returns is what drives the GT-free
    revise signal (D-17c).

    Production implementation = a thin adapter wrapping the reasoning-layer
    ``SessionLLM`` (03-03), built at the loop-wiring site (03-06), NOT here. This
    Protocol lives in ``verifiers/base.py`` (mirroring the ``Scorer`` seam) SO
    THAT ``verifiers/`` NEVER imports ``alphaapollo.reasoning`` — keeping the
    import direction one-way (no ``verifiers → reasoning`` cycle, threat
    T-03-08-05). Tests inject a CPU recorded/fake ``JudgeClient``
    (``FakeJudgeClient`` in ``tests/verifiers/conftest.py``) so the verifier
    suite stays GPU-free.

    Thinking-off (D-19a): the production ``SessionLLM`` runs with thinking OFF by
    default, so the adapter's judge completion is a bare, parseable structured
    verdict (the ``{"converged", "wrong_step", "step_feedback", "format_issue"}``
    dict) — NOT a ``<think>`` trace. The ``WeakVerifier`` therefore parses a plain
    dict; it does not strip a reasoning block. It still parses DEFENSIVELY (a
    malformed / non-dict verdict collapses to ``INCONCLUSIVE`` via the weak layer's
    never-raise boundary).
    """

    def judge(
        self,
        *,
        problem: str,
        solution: str,
        steps: list[str] | None = None,
    ) -> dict[str, Any]:
        """Judge ``solution`` (and its ``steps``) for ``problem``; return a verdict dict.

        Args:
            problem: The problem statement the solution answers.
            solution: The candidate solution text being judged.
            steps: The candidate's parsed intermediate steps (or ``None`` when no
                step structure could be extracted) — the judge points at the first
                wrong one.

        Returns:
            A structured judgement dict, e.g.
            ``{"converged": bool, "wrong_step": int | None, "step_feedback": str,
            "format_issue": str | None}``. The ``WeakVerifier`` maps this onto an
            advisory (trust-1) ``VerifierResult`` — it NEVER certifies a solve.
        """
        ...


@runtime_checkable
class LeanRunner(Protocol):
    """Injectable Lean compile-check collaborator for ``FormalVerifier`` (D-03/D-04).

    Production implementation drives the pinned Lean Docker image via the Docker
    sandbox backend (``lake env lean <proof>``); tests inject ``FakeLeanRunner``.
    A clean compile is ``exit_code == 0`` with no ``"sorry"`` / ``"error:"`` in
    the output (-> pass, trust 3).
    """

    def __call__(self, proof: str) -> tuple[int, str, str]:
        """Compile ``proof`` and return ``(exit_code, stdout, stderr)``."""
        ...


@runtime_checkable
class PytestRunner(Protocol):
    """Injectable test-running collaborator for ``ExecutableVerifier`` (VERIFY-03).

    Production implementation runs pytest (``--json-report``) over a candidate
    code + test pair in the sandbox and returns the parsed report; tests inject
    ``FakePytestRunner``. The returned dict carries a stable subset
    (``tests`` list with ``nodeid`` / ``outcome``) so the first failing case can
    be extracted into ``VerifierResult.details`` deterministically (XCUT-04).
    """

    def __call__(self, code: str, test: str) -> dict[str, Any]:
        """Run ``test`` against ``code`` and return the parsed pytest report dict."""
        ...


__all__ = [
    "Verifier",
    "Scorer",
    "JudgeClient",
    "LeanRunner",
    "PytestRunner",
]
