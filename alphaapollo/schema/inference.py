"""Durable inference capture contracts.

These models describe immutable, backend-neutral records.  A verl DataProto is
an optional runtime view reconstructed from a record; it is not the durable
source of truth.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from alphaapollo.schema.refs import ArtifactRef
from alphaapollo.schema.version import SCHEMA_VERSION

_STRICT = ConfigDict(extra="forbid", validate_assignment=True)
_STRICT_FROZEN = ConfigDict(extra="forbid", validate_assignment=True, frozen=True)
V2_ROLLOUT_TENSOR_FIELDS = frozenset(
    {
        "prompts",
        "responses",
        "input_ids",
        "rollout_log_probs",
        "attention_mask",
        "position_ids",
    }
)


class CapturePreset(str, Enum):
    NONE = "none"
    SEMANTIC = "semantic"
    TRAINING = "training"
    FULL = "full"


class CaptureStatus(str, Enum):
    CAPTURED = "captured"
    UNAVAILABLE = "unavailable"
    OMITTED = "omitted"
    REJECTED = "rejected"


class CapturePolicy(BaseModel):
    """Select durable fields without silently widening raw-data capture."""

    model_config = _STRICT

    preset: CapturePreset = CapturePreset.TRAINING
    include_fields: frozenset[str] = Field(default_factory=frozenset)
    exclude_fields: frozenset[str] = Field(default_factory=frozenset)
    capture_raw_backend: bool = False
    raw_backend_allowlist: frozenset[str] = Field(default_factory=frozenset)
    max_raw_field_bytes: int = Field(default=1_000_000, ge=1)
    # Required training fields are selected by a Learning-owned profile. The
    # durable Common record itself accepts any safely encoded tensor set.
    required_tensor_fields: frozenset[str] = Field(default_factory=frozenset)


class CaptureDisposition(BaseModel):
    model_config = _STRICT_FROZEN

    field: str
    status: CaptureStatus
    reason_code: str
    detail: str | None = None


class ArrayArtifact(BaseModel):
    """A safe array artifact; no pickle or executable object graph."""

    model_config = _STRICT_FROZEN

    artifact: ArtifactRef
    encoding: Literal["numpy-npy", "torch-raw", "json-array"]
    dtype: str
    shape: list[int]
    device: str | None = None
    byte_order: Literal["little", "big"] = "little"


class InferenceCaptureRecord(BaseModel):
    """Immutable base inference record used for audit and later training."""

    model_config = _STRICT_FROZEN

    record_id: str
    created_at: AwareDatetime
    schema_version: str = SCHEMA_VERSION
    hash_algorithm: Literal["sha256"] = "sha256"
    session_id: str | None = None
    request_id: str | None = None
    model: str
    request: dict[str, Any] | None = None
    response: dict[str, Any] | None = None
    input_batch_size: int | None = Field(default=None, ge=0)
    input_tensor_batch: dict[str, ArrayArtifact] = Field(default_factory=dict)
    input_non_tensor_batch: dict[str, ArrayArtifact] = Field(default_factory=dict)
    input_meta_info: dict[str, Any] = Field(default_factory=dict)
    input_manifest_ref: ArtifactRef | None = None
    output_manifest_ref: ArtifactRef | None = None
    batch_size: int | None = Field(default=None, ge=0)
    output_to_input: ArrayArtifact | None = None
    tensor_batch: dict[str, ArrayArtifact] = Field(default_factory=dict)
    non_tensor_batch: dict[str, ArrayArtifact] = Field(default_factory=dict)
    meta_info: dict[str, Any] = Field(default_factory=dict)
    backend_metadata: dict[str, Any] = Field(default_factory=dict)
    raw_backend: dict[str, Any] = Field(default_factory=dict)
    dispositions: list[CaptureDisposition] = Field(default_factory=list)

    @model_validator(mode="after")
    def _dispositions_are_unique(self) -> InferenceCaptureRecord:
        fields = [item.field for item in self.dispositions]
        if len(fields) != len(set(fields)):
            raise ValueError("capture dispositions must contain each field exactly once")
        if self.output_to_input is not None:
            if self.batch_size is None or self.input_batch_size is None:
                raise ValueError("output_to_input requires both batch sizes")
            if self.output_to_input.shape != [self.batch_size]:
                raise ValueError("output_to_input must contain one index per output row")
            if self.output_to_input.dtype != "int64":
                raise ValueError("output_to_input must use int64 indices")
        return self


class InferenceCaptureRevision(BaseModel):
    """Append-only post-inference fields such as rewards or advantages."""

    model_config = _STRICT_FROZEN

    revision_id: str
    base_record_id: str
    previous_revision_id: str | None = None
    created_at: AwareDatetime
    schema_version: str = SCHEMA_VERSION
    tensor_fields: dict[str, ArrayArtifact] = Field(default_factory=dict)
    non_tensor_fields: dict[str, ArrayArtifact] = Field(default_factory=dict)
    meta_info: dict[str, Any] = Field(default_factory=dict)


__all__ = [
    "ArrayArtifact",
    "CaptureDisposition",
    "CapturePolicy",
    "CapturePreset",
    "CaptureStatus",
    "InferenceCaptureRecord",
    "InferenceCaptureRevision",
    "V2_ROLLOUT_TENSOR_FIELDS",
]
