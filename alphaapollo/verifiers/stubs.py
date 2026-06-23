"""Scientific & Meta pass-through stubs (D-05).

The ``VerifierGraph`` ordering is ``weak → executable → scientific → formal →
meta`` (RESEARCH.md System Architecture). The scientific and meta layers are
PRESENT in that ordering — so the graph shape is final and Phase-3's ``emit()`` can
consume a uniform per-layer result — but in Phase 2 they are pass-through stubs:
they return an ``INCONCLUSIVE`` verdict at ``trust_level == 0`` with **NO trust
contribution** (D-05). A stub can therefore never raise, never pass, never fail —
it simply does not vote.

The real implementations (``ScientificVerifier`` = numeric/dimensional/statistical
checks; ``MetaVerifier`` = consistency/provenance/contamination checks) are
**VERIFY-P1-01 (extended)**, NOT Phase 2's VERIFY-01..07. Do NOT build them here.

Both stubs implement the :class:`~alphaapollo.verifiers.base.Verifier` protocol
(``verify(candidate, spec) -> VerifierResult``) so they slot into the graph exactly
like the trust-bearing layers.

Conventions (CONVENTIONS.md): ``from __future__ import annotations`` first; stdlib
-> ``alphaapollo.*`` import groups; ``%``-style lazy logger args; no field added to
the frozen ``VerifierResult``.
"""

from __future__ import annotations

import logging
from typing import Any

from alphaapollo.schema.enums import Verdict, VerifierLayer
from alphaapollo.schema.models import ProblemSpec, VerifierResult

logger = logging.getLogger(__name__)

# A pass-through stub contributes NO trust and carries NO false-positive risk: it
# is not a vote, so it can neither falsely pass nor be a false positive (D-05).
_STUB_TRUST_LEVEL = 0
_STUB_FP_RISK = 0.0


def _passthrough_result(verifier_id: str, layer: VerifierLayer) -> VerifierResult:
    """Build the canonical no-trust ``INCONCLUSIVE`` pass-through result (D-05)."""
    return VerifierResult(
        verifier_id=verifier_id,
        layer=layer,
        trust_level=_STUB_TRUST_LEVEL,  # no trust contribution — present-but-skipped (D-05)
        verdict=Verdict.INCONCLUSIVE,
        score=0.0,
        false_positive_risk=_STUB_FP_RISK,
        details={"stub": "passthrough_deferred_verify_p1_01"},
    )


class ScientificVerifier:
    """Pass-through scientific-layer stub (D-05) — present in the ordering, no trust.

    The real scientific layer (numeric/dimensional/statistical verification) is
    VERIFY-P1-01 (extended). This stub returns ``INCONCLUSIVE`` at ``trust_level=0``
    so the graph ordering ``... → scientific → ...`` is final without the layer
    contributing any trust this phase.
    """

    def verify(self, candidate: Any, spec: ProblemSpec) -> VerifierResult:  # noqa: ARG002
        """Return a no-trust ``INCONCLUSIVE`` pass-through result (never passes/fails)."""
        return _passthrough_result("scientific", VerifierLayer.SCIENTIFIC)


class MetaVerifier:
    """Pass-through meta-layer stub (D-05) — present in the ordering, no trust.

    The real meta layer (consistency/provenance/contamination verification) is
    VERIFY-P1-01 (extended). This stub returns ``INCONCLUSIVE`` at ``trust_level=0``
    so the graph ordering ``... → formal → meta`` is final without the layer
    contributing any trust this phase.
    """

    def verify(self, candidate: Any, spec: ProblemSpec) -> VerifierResult:  # noqa: ARG002
        """Return a no-trust ``INCONCLUSIVE`` pass-through result (never passes/fails)."""
        return _passthrough_result("meta", VerifierLayer.META)


__all__ = [
    "ScientificVerifier",
    "MetaVerifier",
]
