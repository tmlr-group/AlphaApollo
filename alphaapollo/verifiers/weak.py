"""The trust-1 advisory ``WeakVerifier`` (scalar-RM via an injectable Scorer).

This is the cheapest, soft verifier layer (VERIFY-04, D-06/D-07). It wraps a
scalar reward model behind the injectable :class:`~alphaapollo.verifiers.base.Scorer`
protocol (created in plan 02-01 — consumed here, NOT redefined):

  - **Production** scorer = the ArmoRM ``ScalarRewardModel`` Ray GPU actor consumed
    through its ``score(prompt, completion) -> float`` *text* interface. The Ray
    actor is wrapped in the thin :class:`RayScorerAdapter` so ``WeakVerifier``
    itself stays Ray-agnostic and consumes only the text interface (XCUT-02 — NO
    ``DataProto`` coupling).
  - **Tests** inject the CPU ``FakeScorer`` from ``tests/verifiers/conftest.py``.

Two structural invariants are load-bearing and must never be relaxed:

  - **Never-raise (VERIFY-04 / D-07 / threat T-02-13).** Any failure of the scorer
    call (malformed / ``None`` / adversarial text, a GPU/Ray error, a non-numeric
    return) is caught and mapped to an ``INCONCLUSIVE`` verdict — ``verify`` never
    raises across its boundary.
  - **Advisory-only trust cap (D-07 / threat T-02-12).** Every result is
    ``trust_level == 1``, *including a pass*. A weak pass raises a branch's
    score/priority but can never alone certify a verified solve — a verified solve
    requires trust >= 2 from a deterministic layer (the executable / formal
    verifiers). This is the structural FP=0 protection.

Conventions (CONVENTIONS.md): ``from __future__ import annotations`` first; stdlib
-> ``alphaapollo.*`` import groups; ``%``-style lazy logger args; custom exceptions
end in ``Error``; no field added to the frozen ``VerifierResult``.
"""

from __future__ import annotations

import logging
from typing import Any

from alphaapollo.schema.enums import Verdict, VerifierLayer
from alphaapollo.schema.models import ProblemSpec, VerifierResult
from alphaapollo.verifiers.base import Scorer

logger = logging.getLogger(__name__)

# False-positive-risk floors for a weak verdict (D-08). A weak PASS is a SOFT
# signal, so its FP risk is deliberately high (a pass must never be trusted on its
# own); a weak FAIL carries a low floor; an INCONCLUSIVE (scorer error) is maximal.
_FP_RISK_ON_PASS = 0.8
_FP_RISK_ON_FAIL = 0.2
_FP_RISK_INCONCLUSIVE = 1.0

# The weak layer is structurally pinned at trust 1 — it can NEVER certify a solve.
_WEAK_TRUST_LEVEL = 1

_VERIFIER_ID = "weak"


class RayScorerAdapter:
    """Thin prod adapter turning a Ray ``ScalarRewardModel`` actor into a ``Scorer``.

    Keeps ``WeakVerifier`` Ray-agnostic: the verifier sees only the synchronous
    ``score(prompt, completion) -> float`` text interface, while this adapter does
    the ``ray.get(actor.score.remote(...))`` round-trip. ``ray`` is imported lazily
    inside ``score`` so importing this module (and the whole verifiers package)
    never pulls in Ray — the unit suite runs GPU/Ray-free with the CPU ``FakeScorer``.
    """

    def __init__(self, actor: Any) -> None:
        self._actor = actor

    def score(self, prompt: str, completion: str) -> float:
        """Return the scalar reward by driving the Ray actor (``ray.get`` round-trip)."""
        import ray  # lazy: keep the module import path Ray-free (XCUT-02)

        return float(ray.get(self._actor.score.remote(prompt, completion)))


class WeakVerifier:
    """Trust-1 advisory verifier over an injectable scalar ``Scorer`` (D-06/D-07).

    ``verify(candidate, spec)`` scores ``(spec.problem_statement, candidate)`` and
    maps ``score >= threshold`` to ``PASS`` else ``FAIL`` — but ALWAYS at
    ``trust_level == 1`` and NEVER raising: any scorer failure becomes an
    ``INCONCLUSIVE`` verdict (VERIFY-04). The ``threshold`` is a calibrated
    constructor argument (calibration itself is plan 02-06's harness).
    """

    def __init__(self, scorer: Scorer, threshold: float = 0.5) -> None:
        self._scorer = scorer
        self._threshold = float(threshold)

    def verify(self, candidate: Any, spec: ProblemSpec) -> VerifierResult:
        """Soft-judge ``candidate`` against ``spec``; never raises (VERIFY-04).

        Args:
            candidate: The candidate solution text (free-form completion). May be
                malformed / ``None`` / adversarial — that path is mapped to an
                ``INCONCLUSIVE`` verdict, never an exception.
            spec: The frozen ``ProblemSpec`` whose ``problem_statement`` is the
                scorer prompt.

        Returns:
            A frozen ``VerifierResult`` at ``layer=WEAK`` / ``trust_level=1`` —
            ``PASS``/``FAIL`` on a successful score, ``INCONCLUSIVE`` on ANY scorer
            failure. A weak pass can never alone certify a verified solve (D-07).
        """
        try:
            raw = self._scorer.score(spec.problem_statement, candidate)
            score = float(raw)
        except Exception as exc:  # noqa: BLE001 — never-raise boundary (VERIFY-04/T-02-13)
            # Malformed / adversarial text, a GPU/Ray error, or a non-numeric
            # return all collapse to an advisory INCONCLUSIVE — the soft layer must
            # never crash the verifier graph.
            logger.warning("WeakVerifier scorer failed; returning INCONCLUSIVE: %s", exc)
            return VerifierResult(
                verifier_id=_VERIFIER_ID,
                layer=VerifierLayer.WEAK,
                trust_level=_WEAK_TRUST_LEVEL,
                verdict=Verdict.INCONCLUSIVE,
                score=0.0,
                false_positive_risk=_FP_RISK_INCONCLUSIVE,
                details={"error": type(exc).__name__},
            )

        passed = score >= self._threshold
        verdict = Verdict.PASS if passed else Verdict.FAIL
        return VerifierResult(
            verifier_id=_VERIFIER_ID,
            layer=VerifierLayer.WEAK,
            trust_level=_WEAK_TRUST_LEVEL,  # advisory-only — never certifies (D-07)
            verdict=verdict,
            score=score,
            false_positive_risk=_FP_RISK_ON_PASS if passed else _FP_RISK_ON_FAIL,
            details={"threshold": self._threshold},
        )


__all__ = ["WeakVerifier", "RayScorerAdapter"]
