"""Shared evidence envelope and sandbox receipt for Apollo-Bio.

Every scientific tool publishes one of these envelopes, so a downstream consumer
sees a single, strict shape for provenance, coverage, sandbox attestation, and the
tool-specific ``data`` payload. The models are frozen and reject extra fields, and
``data`` is validated to be JSON-safe at construction.
"""

from __future__ import annotations

import math
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_STRICT_FROZEN = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")
_SCHEMA_VERSION = 1


class BioSandboxReceipt(BaseModel):
    """Verifiable identity of one sandboxed scientific-tool execution."""

    model_config = _STRICT_FROZEN

    image_digest: str
    policy_digest: str
    request_digest: str
    output_digest: str
    exit_code: int
    timed_out: bool
    duration_ms: int
    cost_usd: float | None = None
    cost_unavailable: bool = True

    @field_validator("image_digest", "policy_digest", "request_digest", "output_digest")
    @classmethod
    def _image_digest_shape(cls, value: str) -> str:
        if not value.startswith("sha256:"):
            raise ValueError("sandbox digests must use a sha256: prefix")
        if not _SHA256_HEX.fullmatch(value.removeprefix("sha256:")):
            raise ValueError("sandbox digests must be sha256:<64 lowercase hex>")
        return value

    @field_validator("duration_ms")
    @classmethod
    def _non_negative_duration(cls, value: int) -> int:
        if value < 0:
            raise ValueError("duration_ms must be non-negative")
        return value

    @field_validator("cost_usd")
    @classmethod
    def _finite_cost(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("cost_usd must be finite when provided")
        return value

    @model_validator(mode="after")
    def _cost_availability_is_consistent(self) -> BioSandboxReceipt:
        if self.cost_unavailable != (self.cost_usd is None):
            raise ValueError("cost_unavailable must be true exactly when cost_usd is absent")
        if self.timed_out and self.exit_code == 0:
            raise ValueError("a timed-out execution cannot have exit_code=0")
        return self


class Provenance(BaseModel):
    """Who produced an artifact and what frozen assets they consumed."""

    model_config = _STRICT_FROZEN

    source: str
    tool_id: str
    call_id: str
    session_id: str
    branch_id: str
    input_artifact_ids: tuple[str, ...] = ()
    backend_revision: str | None = None
    backend_digest: str | None = None
    captured: bool = False


class RejectedCandidate(BaseModel):
    """One candidate that could not be resolved to a scorable identity."""

    model_config = _STRICT_FROZEN

    candidate_id: str
    reason_code: str


class Coverage(BaseModel):
    """Requested vs. resolved candidate identities for one evidence result."""

    model_config = _STRICT_FROZEN

    requested_candidate_ids: tuple[str, ...]
    resolved_candidate_ids: tuple[str, ...]
    rejected: tuple[RejectedCandidate, ...] = ()

    @model_validator(mode="after")
    def _partition_requested_candidates(self) -> Coverage:
        requested = self.requested_candidate_ids
        resolved = self.resolved_candidate_ids
        rejected = tuple(row.candidate_id for row in self.rejected)
        if len(set(requested)) != len(requested):
            raise ValueError("requested_candidate_ids must be unique")
        if len(set(resolved)) != len(resolved) or len(set(rejected)) != len(rejected):
            raise ValueError("resolved and rejected candidate IDs must be unique")
        if set(resolved).intersection(rejected):
            raise ValueError("a candidate cannot be both resolved and rejected")
        if set(resolved).union(rejected) != set(requested):
            raise ValueError("resolved and rejected candidates must partition the request")
        request_positions = {candidate_id: index for index, candidate_id in enumerate(requested)}
        if tuple(sorted(resolved, key=request_positions.__getitem__)) != resolved:
            raise ValueError("resolved_candidate_ids must preserve request order")
        if tuple(sorted(rejected, key=request_positions.__getitem__)) != rejected:
            raise ValueError("rejected candidates must preserve request order")
        return self


class EvidenceArtifact(BaseModel):
    """One stored artifact and the downstream tools allowed to consume it."""

    model_config = _STRICT_FROZEN

    artifact_id: str
    kind: str
    usable_by: tuple[str, ...] = ()


class EvidenceEnvelope(BaseModel):
    """The common, strict envelope wrapping every Apollo-Bio evidence artifact."""

    model_config = _STRICT_FROZEN

    schema_version: Literal[1] = _SCHEMA_VERSION
    kind: str
    revision: str
    provenance: Provenance
    sandbox_receipt: BioSandboxReceipt
    coverage: Coverage | None = None
    artifacts: tuple[EvidenceArtifact, ...] = ()
    data: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_data_is_json(self) -> EvidenceEnvelope:
        from alphaapollo.records.artifacts.schemas import require_json_value

        require_json_value(self.data, path="$.data")
        return self
