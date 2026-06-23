"""Deterministic per-layer ``false_positive_risk`` floors+bumps + witness storage (D-08/D-09).

Two pieces of the truth-oracle's "how trustworthy is this pass" machinery live
here, shared across the formal/executable/weak layers:

``false_positive_risk(layer, verdict, signals)`` (D-08)
    A PURE, DETERMINISTIC function mapping a ``(VerifierLayer, Verdict, risk
    signals)`` triple to the ``false_positive_risk`` float that goes on the emitted
    ``VerifierResult``. Same inputs → same float, always, with no side effects
    (XCUT-04). The per-layer base FLOOR encodes "how trustworthy is a pass from a
    layer of this kind":

      - formal   pass → 0.0   (a deterministic "compiles, no sorry" check; T-02-17)
      - executable pass → 0.02 (low: a real test suite ran, but environment/flake
        risk is non-zero)
      - weak     pass → 0.8   (HIGH: a soft RM judge is advisory, never trusted alone)

    then RISK SIGNALS bump the floor upward (flaky/timeout test, low coverage, an
    answer that was extracted-not-executed, …), clamped to ``[0.0, 1.0]``. A FAIL /
    INCONCLUSIVE has its own deterministic floor (a fail is certain → low risk; an
    inconclusive scorer error → maximal).

``write_witness(...)`` / :class:`WitnessWriter` (D-09)
    On a PASS, build the layer-typed full-evidence bytes (formal → proof source +
    compile log; executable → test file + run report; weak → RM score record),
    ``ArtifactStore.put(...)`` them with provenance, and return an ``ArtifactRef``
    to set into ``VerifierResult.witness``. The witness is retrievable by ref with a
    STABLE sha256 hash (VERIFY-06) because the bytes are CANONICAL (sorted keys, no
    timestamps), so the same evidence hashes identically across replay (T-02-20).

This module imports only stdlib + the frozen schema bus + the ArtifactStore (02-03);
ZERO verl coupling (XCUT-02); it does NOT extend any frozen contract.

Conventions (CONVENTIONS.md): ``from __future__ import annotations`` first; stdlib
-> ``alphaapollo.*`` import groups; ``%``-style lazy logger args; custom exceptions
end in ``Error``.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from typing import Any

from alphaapollo.execution.artifact_store import ArtifactStore
from alphaapollo.schema.enums import Verdict, VerifierLayer
from alphaapollo.schema.refs import ArtifactRef, ProvenanceRef

logger = logging.getLogger(__name__)


# ===========================================================================
# Per-layer base floors (D-08) — DETERMINISTIC
# ===========================================================================
# A PASS floor per layer: how trustworthy is a pass from a layer of this kind.
_PASS_FLOOR: dict[VerifierLayer, float] = {
    VerifierLayer.FORMAL: 0.0,  # deterministic "compiles, no sorry" — gold standard
    VerifierLayer.EXECUTABLE: 0.02,  # a real test suite ran — low residual risk
    VerifierLayer.WEAK: 0.8,  # soft RM judge — advisory only, HIGH risk alone
    VerifierLayer.SCIENTIFIC: 0.5,  # stub this phase (no trust contribution anyway)
    VerifierLayer.META: 0.5,  # stub this phase
}

# A FAIL is a certain negative for the deterministic layers (the proof/test really
# did not pass) → very low FP risk. The weak FAIL floor is a little higher (a soft
# judge can be wrong either way) but still advisory.
_FAIL_FLOOR: dict[VerifierLayer, float] = {
    VerifierLayer.FORMAL: 0.0,
    VerifierLayer.EXECUTABLE: 0.0,
    VerifierLayer.WEAK: 0.2,
    VerifierLayer.SCIENTIFIC: 0.0,
    VerifierLayer.META: 0.0,
}

# An INCONCLUSIVE (e.g. a scorer error, or a present-but-skipped stub) carries no
# usable signal. For the weak layer a scorer error is maximal-risk; the stubs add 0.
_INCONCLUSIVE_FLOOR: dict[VerifierLayer, float] = {
    VerifierLayer.WEAK: 1.0,
    VerifierLayer.FORMAL: 0.0,
    VerifierLayer.EXECUTABLE: 0.0,
    VerifierLayer.SCIENTIFIC: 0.0,
    VerifierLayer.META: 0.0,
}

# Risk-signal bumps applied ON TOP of a PASS floor (D-08). Deterministic, additive,
# then clamped to [0, 1]. A signal absent from this table is ignored (forward-safe).
_SIGNAL_BUMPS: dict[str, float] = {
    "flaky_test": 0.15,  # a test that passed only after a retry / is order-dependent
    "timeout": 0.10,  # the run hit (and recovered from) a timeout
    "low_coverage": 0.05,  # the passing suite exercised little of the solution
    "answer_extracted_not_executed": 0.10,  # answer read from text, not computed
}

_RISK_MIN = 0.0
_RISK_MAX = 1.0


def false_positive_risk(
    layer: VerifierLayer,
    verdict: Verdict,
    signals: Iterable[str] | None = None,
) -> float:
    """Deterministic ``false_positive_risk`` for a verifier result (D-08).

    Pure function: ``(layer, verdict, signals)`` → float in ``[0.0, 1.0]``. Same
    inputs always produce the same output with no side effects (XCUT-04). The
    per-layer base floor encodes the layer's trustworthiness (formal pass = 0.0,
    executable pass ≈ 0.02, weak pass = 0.8); recognized risk ``signals`` bump a
    PASS floor upward (clamped). ``signals`` is order-independent (deduplicated).

    Args:
        layer: The verifier layer that produced the result.
        verdict: ``PASS`` / ``FAIL`` / ``INCONCLUSIVE``.
        signals: Optional risk-signal names (e.g. ``"flaky_test"``, ``"timeout"``)
            that bump a pass's floor. Unknown names are ignored.

    Returns:
        The ``false_positive_risk`` float, clamped to ``[0.0, 1.0]``.
    """
    if verdict is Verdict.PASS:
        base = _PASS_FLOOR.get(layer, 0.5)
        bump = 0.0
        for signal in sorted(set(signals or ())):  # sorted+set → order-independent
            bump += _SIGNAL_BUMPS.get(signal, 0.0)
        return _clamp(base + bump)
    if verdict is Verdict.FAIL:
        return _clamp(_FAIL_FLOOR.get(layer, 0.0))
    # INCONCLUSIVE
    return _clamp(_INCONCLUSIVE_FLOOR.get(layer, 0.0))


def _clamp(value: float) -> float:
    """Clamp ``value`` to the inclusive ``[0.0, 1.0]`` risk range."""
    return max(_RISK_MIN, min(_RISK_MAX, float(value)))


# ===========================================================================
# Witness storage (D-09 / VERIFY-06) — layer-typed full-evidence, stable hash
# ===========================================================================
def _canonical_bytes(payload: dict[str, Any]) -> bytes:
    """Serialize ``payload`` to CANONICAL bytes (sorted keys, no whitespace drift).

    Canonical bytes are what make the witness hash STABLE across replay (T-02-20):
    two passes producing the same logical evidence hash to the same sha256, so the
    witness is independently re-checkable by ref alone (VERIFY-06). No timestamps or
    absolute paths are included by the callers below — only the evidence content.
    """
    return json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")


class WitnessWriter:
    """Stores layer-typed full-evidence witnesses via ``ArtifactStore`` (D-09).

    A passing verifier (formal/executable/weak) calls the matching ``write_*``
    method to persist its evidence and gets back an ``ArtifactRef`` to set into
    ``VerifierResult.witness``. The stored bytes are canonical, so the ref's sha256
    is stable and the witness is retrievable + re-checkable (VERIFY-06).

    Layer-typed evidence (D-09):
      - formal     → proof source + compile log (exit/stdout/stderr).
      - executable → test file + run report.
      - weak       → RM score record (prompt + completion + score).
    """

    def __init__(self, store: ArtifactStore, *, created_by: str = "verifier") -> None:
        self._store = store
        self._created_by = created_by

    def _put(self, payload: dict[str, Any], *, type_: str) -> ArtifactRef:
        provenance = ProvenanceRef(id=type_)
        artifact = self._store.put(
            _canonical_bytes(payload),
            type_=type_,
            created_by=self._created_by,
            provenance=provenance,
        )
        return self._store.ref(artifact)

    def write_formal_witness(
        self,
        *,
        proof: str,
        exit_code: int,
        stdout: str,
        stderr: str,
        problem_statement: str = "",
    ) -> ArtifactRef:
        """Store a formal witness (proof source + compile log) → ``ArtifactRef`` (D-09)."""
        payload = {
            "kind": "formal_witness",
            "proof": proof,
            "compile_log": {"exit_code": exit_code, "stdout": stdout, "stderr": stderr},
            "problem_statement": problem_statement,
        }
        return self._put(payload, type_="formal_witness")

    def write_executable_witness(
        self,
        *,
        code: str,
        test: str,
        report: dict[str, Any],
        problem_statement: str = "",
    ) -> ArtifactRef:
        """Store an executable witness (test file + run report) → ``ArtifactRef`` (D-09)."""
        payload = {
            "kind": "executable_witness",
            "code": code,
            "test": test,
            "report": report,
            "problem_statement": problem_statement,
        }
        return self._put(payload, type_="executable_witness")

    def write_weak_witness(
        self,
        *,
        prompt: str,
        completion: str,
        score: float,
    ) -> ArtifactRef:
        """Store a weak witness (RM score record) → ``ArtifactRef`` (D-09)."""
        payload = {
            "kind": "weak_witness",
            "prompt": prompt,
            "completion": completion,
            "score": float(score),
        }
        return self._put(payload, type_="weak_witness")


__all__ = [
    "false_positive_risk",
    "WitnessWriter",
]
