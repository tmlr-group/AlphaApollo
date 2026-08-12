"""Stable, batch-first contracts for Reasoning verification.

Verification is a semantic Workflow step.  It is deliberately smaller than an
agent Runtime: a verifier receives public problem/candidate data and returns one
ordered judgment for every request.  Agent-backed verification and deterministic
verification share these records so Workflow orchestration does not need to know
how a judgment was produced.
"""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from alphaapollo.reasoning.runtime.agent_runtime import AgentResult

VerificationVerdict = Literal["pass", "fail", "inconclusive"]

_VERDICTS: frozenset[str] = frozenset(("pass", "fail", "inconclusive"))


class VerificationContractError(RuntimeError):
    """A verifier violated ordered, one-result-per-request batch semantics."""


@dataclass(frozen=True, slots=True)
class VerificationRequest:
    """One candidate judgment requested by a Workflow step.

    ``request_id`` is the authoritative identity.  Adapters must copy it to the
    corresponding downstream task/check and return it unchanged.  ``problem`` and
    ``candidate`` are intentionally plain text: dataset conversion and Workflow
    state projection happen above Reasoning.  ``metadata`` is attribution only and
    must not override any of the three authoritative fields.
    """

    request_id: str
    problem: str
    candidate: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ValueError("request_id must be a non-empty string")
        if not isinstance(self.problem, str):
            raise TypeError("problem must be a string")
        if not isinstance(self.candidate, str):
            raise TypeError("candidate must be a string")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        object.__setattr__(self, "metadata", copy.deepcopy(dict(self.metadata)))


@dataclass(frozen=True, slots=True)
class VerificationResult:
    """Normalized verifier output with optional agent trajectory provenance.

    ``agent_result`` is retained by identity rather than projected into another
    wrapper.  This keeps the complete agent trajectory reachable from the Workflow
    result while deterministic verifiers simply leave it as ``None``.
    """

    request_id: str
    verdict: VerificationVerdict | str
    feedback: str = ""
    details: Mapping[str, Any] = field(default_factory=dict)
    agent_result: AgentResult | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ValueError("request_id must be a non-empty string")
        if not isinstance(self.verdict, str):
            raise TypeError("verdict must be a string")
        verdict = self.verdict.strip().lower()
        if verdict not in _VERDICTS:
            raise ValueError("verdict must be pass, fail, or inconclusive")
        if not isinstance(self.feedback, str):
            raise TypeError("feedback must be a string")
        if not isinstance(self.details, Mapping):
            raise TypeError("details must be a mapping")
        if self.agent_result is not None and not isinstance(self.agent_result, AgentResult):
            raise TypeError("agent_result must be an AgentResult when provided")
        object.__setattr__(self, "verdict", verdict)
        object.__setattr__(self, "details", copy.deepcopy(dict(self.details)))

    @property
    def passed(self) -> bool:
        return self.verdict == "pass"

    @property
    def failed(self) -> bool:
        return self.verdict == "fail"

    @property
    def trajectory(self) -> object | None:
        """Return the original agent trajectory without copying it."""

        if self.agent_result is None:
            return None
        return self.agent_result.trajectory


class Verifier(ABC):
    """Batch-first semantic interface consumed by ``WorkflowExecutor``."""

    @abstractmethod
    def verify_batch(
        self,
        requests: Sequence[VerificationRequest],
    ) -> list[VerificationResult]:
        """Return one ordered result with matching identity per request."""

    def verify(self, request: VerificationRequest) -> VerificationResult:
        """Batch-size-one convenience method with contract validation."""

        if not isinstance(request, VerificationRequest):
            raise TypeError("request must be a VerificationRequest")
        results = self.verify_batch((request,))
        _validate_result_batch((request,), results, verifier=type(self).__name__)
        return results[0]


def _validate_result_batch(
    requests: Sequence[VerificationRequest],
    results: object,
    *,
    verifier: str,
) -> list[VerificationResult]:
    """Validate the cardinality, type, identity, and order of a verifier batch."""

    if not isinstance(results, list):
        raise VerificationContractError(f"{verifier}.verify_batch() must return a list")
    if len(results) != len(requests):
        raise VerificationContractError(
            f"{verifier}.verify_batch() returned {len(results)} results for "
            f"{len(requests)} requests"
        )
    for index, (request, result) in enumerate(zip(requests, results, strict=True)):
        if not isinstance(result, VerificationResult):
            raise VerificationContractError(
                f"{verifier}.verify_batch() result {index} is not a VerificationResult"
            )
        if result.request_id != request.request_id:
            raise VerificationContractError(
                f"{verifier}.verify_batch() changed request identity at index {index}: "
                f"expected {request.request_id!r}, got {result.request_id!r}"
            )
    return results


__all__ = [
    "VerificationContractError",
    "VerificationRequest",
    "VerificationResult",
    "VerificationVerdict",
    "Verifier",
]
