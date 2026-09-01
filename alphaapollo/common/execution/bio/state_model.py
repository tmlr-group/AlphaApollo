"""Typed, digest-verified STATE model and runtime bindings.

The coordinator loads one YAML document before an Agent session starts.  The
document resolves one logical ``StateModelSpec v1`` to one digest-pinned OCI
image and one baked checkpoint.  The Agent still calls the existing
``state_predict`` tool; it cannot select a model, checkpoint path, or image.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

_SCHEMA_VERSION = 1
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")
_OCI_DIGEST_REFERENCE = re.compile(r"^[^@\s]+@sha256:[0-9a-f]{64}$")
_STRICT_FROZEN = ConfigDict(
    extra="forbid",
    frozen=True,
    strict=True,
    allow_inf_nan=False,
)


def _require_non_empty(value: str, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _require_sha256_hex(value: str, *, field_name: str) -> str:
    if not isinstance(value, str) or _SHA256_HEX.fullmatch(value) is None:
        raise ValueError(f"{field_name} must be 64 lowercase hexadecimal characters")
    return value


def validate_sha256_digest(value: str, *, field_name: str = "digest") -> str:
    """Validate a standalone SHA-256 identity outside the binding models."""

    return _require_sha256_hex(value, field_name=field_name)


def validate_digest_pinned_image_reference(value: str) -> str:
    """Return ``value`` when it is an immutable OCI image reference.

    ``repository@sha256:<64 hex>`` is accepted.  A mutable tag (``repo:v1``)
    is rejected, even when a digest is also present, so the binding cannot be
    silently re-pointed by pushing a tag.
    """

    if not isinstance(value, str) or _OCI_DIGEST_REFERENCE.fullmatch(value) is None:
        raise ValueError("image reference must use repository@sha256:<64 lowercase hex>")
    repository = value.rsplit("@", 1)[0]
    last_path_segment = repository.rsplit("/", 1)[-1]
    if ":" in last_path_segment:
        raise ValueError("image reference must not include a mutable tag")
    return value


def _canonical_digest(payload: dict[str, Any]) -> str:
    """SHA-256 of a recursively sorted JSON encoding of a canonical object."""

    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class StateModelSpec(BaseModel):
    """The reviewed logical identity of one frozen STATE checkpoint."""

    model_config = _STRICT_FROZEN

    id: str
    state_revision: str
    arc_state_version: str
    mode: Literal["fewshot", "zero-shot"]
    cell_context: str
    checkpoint_sha256: str
    configuration_digest: str
    public_mapping_digest: str
    seed: int
    perturbation_axis_digest: str
    gene_axis_digest: str
    license_disposition: str

    @field_validator(
        "id",
        "state_revision",
        "arc_state_version",
        "cell_context",
        "license_disposition",
    )
    @classmethod
    def _non_empty_string(cls, value: str, info: Any) -> str:
        return _require_non_empty(value, field_name=info.field_name)

    @field_validator(
        "checkpoint_sha256",
        "configuration_digest",
        "public_mapping_digest",
        "perturbation_axis_digest",
        "gene_axis_digest",
    )
    @classmethod
    def _sha256_field(cls, value: str, info: Any) -> str:
        return _require_sha256_hex(value, field_name=info.field_name)

    @field_validator("seed")
    @classmethod
    def _non_negative_seed(cls, value: int) -> int:
        if value < 0:
            raise ValueError("seed must be non-negative")
        return value

    @property
    def digest(self) -> str:
        """Canonical digest of this spec, excluding the runtime cross-reference."""

        return _canonical_digest(self.model_dump(mode="json"))


class StateRuntimeBinding(BaseModel):
    """One digest-pinned runtime image bound to exactly one model spec."""

    model_config = _STRICT_FROZEN

    model_spec_digest: str
    image_reference: str
    tool_contract_version: str
    gpu_count: int

    @field_validator("model_spec_digest")
    @classmethod
    def _spec_digest(cls, value: str) -> str:
        return _require_sha256_hex(value, field_name="model_spec_digest")

    @field_validator("image_reference")
    @classmethod
    def _image_reference(cls, value: str) -> str:
        return validate_digest_pinned_image_reference(value)

    @field_validator("tool_contract_version")
    @classmethod
    def _tool_contract_version(cls, value: str) -> str:
        return _require_non_empty(value, field_name="tool_contract_version")

    @field_validator("gpu_count")
    @classmethod
    def _positive_gpu_count(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("gpu_count must be positive")
        return value


class StateModelBinding(BaseModel):
    """One packaged STATE model/runtime binding YAML document."""

    model_config = _STRICT_FROZEN

    schema_version: Literal[1]
    model_spec: StateModelSpec
    runtime_binding: StateRuntimeBinding

    @property
    def model_id(self) -> str:
        return self.model_spec.id

    @property
    def checkpoint_sha256(self) -> str:
        return self.model_spec.checkpoint_sha256

    @property
    def image_reference(self) -> str:
        return self.runtime_binding.image_reference

    @property
    def seed(self) -> int:
        return self.model_spec.seed

    @property
    def gpu_count(self) -> int:
        return self.runtime_binding.gpu_count

    @property
    def model_spec_digest(self) -> str:
        return self.runtime_binding.model_spec_digest


def load_state_model_binding(path: str | Path) -> StateModelBinding:
    """Load one strict binding YAML and verify its model/runtime cross-reference."""

    path = Path(path)
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"STATE model binding is missing or a symlink: {path}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("STATE model binding must be a YAML mapping")
    try:
        binding = StateModelBinding.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(f"invalid STATE model binding: {exc}") from exc
    actual_spec_digest = binding.model_spec.digest
    if binding.runtime_binding.model_spec_digest != actual_spec_digest:
        raise ValueError(
            "runtime_binding.model_spec_digest does not match the canonical model spec: "
            f"declared={binding.runtime_binding.model_spec_digest}, "
            f"computed={actual_spec_digest}"
        )
    return binding


StateModelSpec.model_rebuild()
StateRuntimeBinding.model_rebuild()
StateModelBinding.model_rebuild()

__all__ = [
    "StateModelBinding",
    "StateModelSpec",
    "StateRuntimeBinding",
    "load_state_model_binding",
    "validate_digest_pinned_image_reference",
    "validate_sha256_digest",
]
