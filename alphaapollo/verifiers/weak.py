"""The trust-1 advisory ``WeakVerifier`` — a Qwen3-4B-Instruct-2507 LLM step-judge (D-17b/D-19a).

Post-D-17b the weak layer IS the solver model judging its own solution and its
intermediate steps (NOT a separate scalar-RM stage). It wraps the solver model
behind the injectable :class:`~alphaapollo.verifiers.base.JudgeClient` protocol
(defined in ``verifiers/base.py`` — consumed here, NOT redefined):

  - **Production** judge = a thin adapter over the reasoning-layer ``SessionLLM``
    (03-03), built at the loop-wiring site (03-06), NOT here. The adapter inherits
    the ``SessionLLM`` **thinking-off default (D-19a)**, so the judge completion is a
    bare parseable structured verdict (a ``{"converged", "wrong_step",
    "step_feedback", "format_issue"}`` dict) — NOT a ``<think>`` trace. ``verifiers/``
    NEVER imports ``alphaapollo.reasoning`` (the ``JudgeClient`` Protocol seam keeps
    the import direction one-way — threat T-03-08-05).
  - **Tests** inject the CPU ``FakeJudgeClient`` from ``tests/verifiers/conftest.py``.

Two structural invariants are load-bearing and must never be relaxed:

  - **Never-raise + defensive-parse (VERIFY-04 / D-07 / threat T-02-13).** Any judge
    failure (an exception, a malformed / non-dict verdict — including the shape a
    stray ``<think>``-polluted parse could produce even though the prod judge is
    thinking-off) is caught and mapped to an ``INCONCLUSIVE`` verdict — ``verify``
    never raises across its boundary.
  - **Advisory-only trust cap (D-07 / threat T-02-12).** Every result is
    ``trust_level == 1``, *including a pass*. A weak pass raises a branch's
    score/priority but can never alone certify a verified solve — a verified solve
    requires trust >= 2 from a deterministic layer (the executable / formal
    verifiers). This is the structural FP=0 protection. The judge's structured
    wrong-step feedback (in ``details``) drives revise (D-17c) but never certifies
    or blocks the trust-bearing layers.

Conventions (CONVENTIONS.md): ``from __future__ import annotations`` first; stdlib
-> ``alphaapollo.*`` import groups; ``%``-style lazy logger args; custom exceptions
end in ``Error``; no field added to the frozen ``VerifierResult`` (the step feedback
lives in the existing ``details`` dict — XCUT-03).
"""

from __future__ import annotations

import logging
import re
from typing import Any

from alphaapollo.schema.enums import Verdict, VerifierLayer
from alphaapollo.schema.models import ProblemSpec, VerifierResult
from alphaapollo.verifiers.base import JudgeClient

logger = logging.getLogger(__name__)

# False-positive-risk floors for a weak verdict (D-08). A weak PASS is a SOFT
# signal, so its FP risk is deliberately high (a pass must never be trusted on its
# own); a weak FAIL carries a low floor; an INCONCLUSIVE (judge error) is maximal.
_FP_RISK_ON_PASS = 0.8
_FP_RISK_ON_FAIL = 0.2
_FP_RISK_INCONCLUSIVE = 1.0

# The weak layer is structurally pinned at trust 1 — it can NEVER certify a solve.
_WEAK_TRUST_LEVEL = 1

_VERIFIER_ID = "weak"

# Minimal step splitter: "Step N", numbered lines ("1.", "2)"), or blank-line
# paragraphs. Advisory heuristic only — NOT a parser contract; the judge points at
# the first wrong step regardless of how cleanly the candidate is segmented.
_STEP_MARKER_RE = re.compile(
    r"(?im)^\s*(?:step\s*\d+\b|\d+\s*[.)])"
)


def _parse_steps(text: str) -> list[str] | None:
    """Split a candidate completion into advisory intermediate steps (or ``None``).

    Splits on "Step N" / numbered-line markers; falls back to blank-line paragraph
    blocks. Returns ``None`` when no multi-step structure is discernible (a single
    blob) so the judge sees ``steps=None`` rather than a spurious one-element list.
    This is an ADVISORY heuristic (documented, not a contract): the judge's wrong-step
    pointer is meaningful even on a coarse split.
    """
    if not isinstance(text, str) or not text.strip():
        return None

    marks = list(_STEP_MARKER_RE.finditer(text))
    if len(marks) >= 2:
        steps = []
        for i, mark in enumerate(marks):
            end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
            chunk = text[mark.start():end].strip()
            if chunk:
                steps.append(chunk)
        if len(steps) >= 2:
            return steps

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(paragraphs) >= 2:
        return paragraphs
    return None


class WeakVerifier:
    """Trust-1 advisory step-judge over an injectable ``JudgeClient`` (D-17b/D-07).

    ``verify(candidate, spec)`` asks the injected judge whether the candidate
    solution converged and — if not — which step is wrong, then maps the structured
    verdict onto a ``VerifierResult`` at ``layer=WEAK`` / ``trust_level=1``:

      - an actionable wrong step (``wrong_step`` set or ``converged is False``) →
        ``FAIL`` with structured ``weak_step_feedback`` / ``wrong_step`` in
        ``details`` (the GT-free revise signal graph.py routes into
        ``repairable_failures``, D-17c);
      - a converged / no-issue verdict → ``PASS`` at trust 1 (advisory — NEVER a
        solve);
      - any judge failure / malformed (non-dict) verdict → ``INCONCLUSIVE``.

    ALWAYS at ``trust_level == 1`` and NEVER raising (VERIFY-04). The judge IS the
    weak layer; correctness / FP=0 stays the deterministic layers' + the eval
    oracle's job. The production judge runs thinking-off (D-19a) so the verdict is a
    bare parseable dict; this verifier parses it DEFENSIVELY all the same.
    """

    def __init__(self, *, judge: JudgeClient) -> None:
        self._judge = judge

    def verify(self, candidate: Any, spec: ProblemSpec) -> VerifierResult:
        """Step-judge ``candidate`` against ``spec``; never raises (VERIFY-04).

        Args:
            candidate: The candidate solution text (free-form completion). May be
                malformed / ``None`` / adversarial — that path is mapped to an
                ``INCONCLUSIVE`` verdict, never an exception.
            spec: The frozen ``ProblemSpec`` whose ``problem_statement`` is the
                judge prompt's problem.

        Returns:
            A frozen ``VerifierResult`` at ``layer=WEAK`` / ``trust_level=1`` —
            ``PASS``/``FAIL`` on a parseable verdict, ``INCONCLUSIVE`` on ANY judge
            failure or malformed verdict. A weak pass can never alone certify a
            verified solve (D-07).
        """
        try:
            solution = candidate if isinstance(candidate, str) else str(candidate)
            steps = _parse_steps(solution)
            verdict = self._judge.judge(
                problem=spec.problem_statement,
                solution=solution,
                steps=steps,
            )
            if not isinstance(verdict, dict):
                # Defensive parse (D-19a): a non-dict verdict (e.g. a stray
                # <think>-polluted string) is not actionable → INCONCLUSIVE.
                raise TypeError(
                    f"judge returned a non-dict verdict: {type(verdict).__name__!r}"
                )
        except Exception as exc:  # noqa: BLE001 — never-raise boundary (VERIFY-04/T-02-13)
            # A judge call failure (GPU/Ray error, malformed / non-dict verdict, an
            # adversarial candidate) all collapse to an advisory INCONCLUSIVE — the
            # soft layer must never crash the verifier graph.
            logger.warning("WeakVerifier judge failed; returning INCONCLUSIVE: %s", exc)
            return VerifierResult(
                verifier_id=_VERIFIER_ID,
                layer=VerifierLayer.WEAK,
                trust_level=_WEAK_TRUST_LEVEL,
                verdict=Verdict.INCONCLUSIVE,
                score=0.0,
                false_positive_risk=_FP_RISK_INCONCLUSIVE,
                details={"error": type(exc).__name__},
            )

        converged = bool(verdict.get("converged", False))
        wrong_step = verdict.get("wrong_step")
        actionable = (wrong_step is not None) or (not converged)

        if actionable:
            # A wrong step → advisory FAIL carrying the structured "which step is
            # wrong" feedback (D-17b/c). graph.py routes this into repairable_failures
            # so it reaches the revise prompt, but WEAK can neither certify nor block.
            feedback = str(verdict.get("step_feedback", "") or "")
            return VerifierResult(
                verifier_id=_VERIFIER_ID,
                layer=VerifierLayer.WEAK,
                trust_level=_WEAK_TRUST_LEVEL,  # advisory-only — never certifies (D-07)
                verdict=Verdict.FAIL,
                score=0.0,
                false_positive_risk=_FP_RISK_ON_FAIL,
                details={
                    "weak_step_feedback": feedback,
                    "wrong_step": wrong_step,
                    "format_issue": verdict.get("format_issue"),
                },
            )

        # Converged / no actionable issue → advisory PASS at trust 1 (NEVER a solve).
        return VerifierResult(
            verifier_id=_VERIFIER_ID,
            layer=VerifierLayer.WEAK,
            trust_level=_WEAK_TRUST_LEVEL,  # advisory-only — never certifies (D-07)
            verdict=Verdict.PASS,
            score=1.0,
            false_positive_risk=_FP_RISK_ON_PASS,
            details={"weak_converged": True},
        )


__all__ = ["WeakVerifier"]
