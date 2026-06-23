"""SolutionPackageBuilder — pure deterministic §3.5 assembly (SESSION-04, D-13).

``build()`` turns a verified run into the frozen ``SolutionPackage`` that is the
loop's output and the replay-equivalence target (XCUT-04). It is a PURE function
of its inputs (no I/O, no randomness) — the same arguments always yield a
byte-identical package — mirroring ``VerifierGraph.aggregate`` (the canonical
"deterministic compose of ``VerifierResult``s" analog):

  - ``trust_level`` = the highest trust among PASSED results only. A failing higher
    layer never inflates trust (T-03-05-03). When NO layer passed, ``trust_level``
    is 0.
  - This already handles the AIME case (D-17a): a format-only ``AnswerChecker``
    PASS at trust < 2 simply yields a LOW ``trust_level`` (e.g. 1) and a low
    confidence — ``build()`` does NOT crash and does NOT claim a solve. Correctness
    for AIME is the eval-layer GT oracle's call (D-16, 03-07), not the package's
    trust.
  - ``confidence`` = ``clamp(base(trust_level) * (1 - fp_risk), 0, 1)`` where
    ``base`` is the module-level ``_CONFIDENCE_BASE`` table (monotonic in trust)
    and ``fp_risk`` is the false-positive risk of the passing layer AT the top
    trust level (the max fp_risk among ties — the conservative pick).

The assembly adds ZERO fields to the frozen contract (XCUT-03) and imports NO verl
symbols (XCUT-02). Witnesses on the passing results are routed into the matching
``SolutionPackage`` evidence slots (``formal_proof`` / ``executable_evidence``).
"""

from __future__ import annotations

import logging

from alphaapollo.schema.enums import Verdict, VerifierLayer
from alphaapollo.schema.models import SolutionPackage, VerifierResult
from alphaapollo.schema.refs import ArtifactRef, TrajectoryRef

logger = logging.getLogger(__name__)

# Confidence base per trust level (D-13 discretion). Monotonic in trust: a higher
# certified trust level yields a higher base confidence, scaled down by the
# passing layer's false-positive risk. Trust 0 (nothing passed) → 0 confidence.
_CONFIDENCE_BASE: dict[int, float] = {
    0: 0.0,
    1: 0.3,
    2: 0.7,
    3: 0.9,
    4: 0.97,
}


class SolutionPackageError(Exception):
    """Raised on a malformed build input (missing repro / trajectory_ref)."""


def _clamp(value: float, low: float, high: float) -> float:
    """Clamp ``value`` to the inclusive ``[low, high]`` interval."""
    return max(low, min(high, value))


class SolutionPackageBuilder:
    """Assemble a frozen ``SolutionPackage`` purely from verifier outputs (D-13).

    Stateless: the builder holds no mutable run state, so a single instance can
    build any number of packages and the result depends ONLY on the call args
    (replay-safe, XCUT-04).
    """

    def build(
        self,
        *,
        verifier_results: list[VerifierResult],
        final_answer: str,
        reasoning_summary: str,
        trajectory_ref: TrajectoryRef,
        reproducibility_instructions: str,
        artifacts: list[ArtifactRef] | None = None,
    ) -> SolutionPackage:
        """Build the §3.5 ``SolutionPackage`` (pure, deterministic).

        Raises ``SolutionPackageError`` if ``reproducibility_instructions`` is empty
        or ``trajectory_ref`` is None — SESSION-04 requires both present.
        """
        if not reproducibility_instructions:
            raise SolutionPackageError(
                "reproducibility_instructions must be non-empty (SESSION-04)"
            )
        if trajectory_ref is None:
            raise SolutionPackageError("trajectory_ref must be provided (SESSION-04)")

        # Trust = highest trust among PASSED results ONLY (T-03-05-03; mirrors
        # VerifierGraph.aggregate). A failing higher layer cannot inflate it; an
        # empty `passed` set yields 0 (the AIME no-trust-2 case stays graceful).
        passed = [r for r in verifier_results if r.verdict is Verdict.PASS]
        trust_level = max((r.trust_level for r in passed), default=0)

        # fp_risk: the passing result(s) AT the top trust level. On ties take the
        # MAX false-positive risk — the conservative (confidence-lowering) pick.
        top = [r for r in passed if r.trust_level == trust_level]
        fp_risk = max((r.false_positive_risk for r in top), default=0.0)

        # WR-03: clamp the lookup to the defined table range so a future trust level
        # above the table's max (e.g. a new verifier emitting trust 5) maps to the
        # top base instead of raising an unguarded KeyError. Trust is schema-bounded
        # 0..4 today, so this is a forward-compatibility guard, not live behavior.
        _max_trust = max(_CONFIDENCE_BASE)
        base = _CONFIDENCE_BASE[min(max(trust_level, 0), _max_trust)]
        confidence = _clamp(base * (1.0 - fp_risk), 0.0, 1.0)

        formal_proof, executable_evidence = self._route_witnesses(passed)

        package = SolutionPackage(
            final_answer=final_answer,
            reasoning_summary=reasoning_summary,
            verifier_results=verifier_results,
            trust_level=trust_level,
            reproducibility_instructions=reproducibility_instructions,
            trajectory_summary=trajectory_ref,
            confidence=confidence,
            artifacts=list(artifacts) if artifacts else [],
            formal_proof=formal_proof,
            executable_evidence=executable_evidence,
        )
        logger.debug(
            "built SolutionPackage trust=%d confidence=%.4f (%d passed of %d)",
            trust_level,
            confidence,
            len(passed),
            len(verifier_results),
        )
        return package

    # ------------------------------------------------------------------
    # internal
    # ------------------------------------------------------------------
    @staticmethod
    def _route_witnesses(
        passed: list[VerifierResult],
    ) -> tuple[ArtifactRef | None, list[ArtifactRef]]:
        """Route passing-layer witnesses into the matching evidence slots.

        A formal-layer PASS witness populates ``formal_proof``; executable-layer
        PASS witnesses populate ``executable_evidence`` (in result order). Results
        without a witness contribute nothing.
        """
        formal_proof: ArtifactRef | None = None
        executable_evidence: list[ArtifactRef] = []
        for result in passed:
            if result.witness is None:
                continue
            if result.layer is VerifierLayer.FORMAL and formal_proof is None:
                formal_proof = result.witness
            elif result.layer is VerifierLayer.EXECUTABLE:
                executable_evidence.append(result.witness)
        return formal_proof, executable_evidence
