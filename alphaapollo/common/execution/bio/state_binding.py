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
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator, model_validator

STATE_MODEL_DIRECTORY = "/models/state-model"
STATE_CONTROL_PERTURBATION = "non-targeting"

_SCHEMA_VERSION = 1
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")
_GIT_COMMIT = re.compile(r"^[0-9a-f]{40}$")
_OCI_DIGEST_REFERENCE = re.compile(r"^[^@\s]+@sha256:[0-9a-f]{64}$")
_CELL_CONTEXTS = ("k562", "rpe1", "hepg2", "jurkat")
_PUBLIC_MAPPING_ROOT = Path(__file__).resolve().parents[3] / "configs/bio/state/public_mappings"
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


def _ordered_axis_digest(values: tuple[str, ...]) -> str:
    encoded = json.dumps(
        values,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class StatePublicSource(BaseModel):
    """Immutable public-data source used to reconstruct a mapping."""

    model_config = _STRICT_FROZEN

    repository: str
    revision: str
    immutable_url: str
    files: dict[str, str]

    @field_validator("repository", "revision", "immutable_url")
    @classmethod
    def _non_empty(cls, value: str, info: Any) -> str:
        return _require_non_empty(value, field_name=info.field_name)

    @field_validator("files")
    @classmethod
    def _file_digests(cls, value: dict[str, str]) -> dict[str, str]:
        if not value:
            raise ValueError("files must contain at least one public source object")
        for name, digest in value.items():
            _require_non_empty(name, field_name="files key")
            _require_sha256_hex(digest, field_name=f"files[{name!r}]")
        return value


class StateSplitMembership(BaseModel):
    """Perturbation membership for one public cell context."""

    model_config = _STRICT_FROZEN

    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]

    @field_validator("train", "validation", "test", mode="before")
    @classmethod
    def _tuple_from_json(cls, value: Any) -> Any:
        return tuple(value) if isinstance(value, list) else value

    @model_validator(mode="after")
    def _disjoint_unique_memberships(self) -> StateSplitMembership:
        named = {
            "train": self.train,
            "validation": self.validation,
            "test": self.test,
        }
        for name, values in named.items():
            if any(not value for value in values) or len(values) != len(set(values)):
                raise ValueError(f"{name} perturbations must be unique non-empty strings")
        if any(
            set(named[left]) & set(named[right])
            for left, right in (("train", "validation"), ("train", "test"), ("validation", "test"))
        ):
            raise ValueError("train, validation, and test perturbations must be disjoint")
        return self


class StatePublicMapping(BaseModel):
    """Resolvable public identities and split membership for one model spec."""

    model_config = _STRICT_FROZEN

    schema_version: Literal[1]
    model_id: str
    mode: Literal["fewshot", "zero-shot"]
    cell_context: Literal["k562", "rpe1", "hepg2", "jurkat"]
    input_type: Literal["X_hvg"]
    source: StatePublicSource
    perturbation_axis: tuple[str, ...]
    gene_axis: tuple[str, ...]
    split_membership: dict[str, StateSplitMembership]

    @field_validator("model_id")
    @classmethod
    def _model_id(cls, value: str) -> str:
        return _require_non_empty(value, field_name="model_id")

    @field_validator("perturbation_axis", "gene_axis", mode="before")
    @classmethod
    def _axis_tuple_from_json(cls, value: Any) -> Any:
        return tuple(value) if isinstance(value, list) else value

    @field_validator("perturbation_axis", "gene_axis")
    @classmethod
    def _ordered_axis(cls, value: tuple[str, ...], info: Any) -> tuple[str, ...]:
        if not value or any(not item for item in value) or len(value) != len(set(value)):
            raise ValueError(f"{info.field_name} must contain unique non-empty strings")
        return value

    @field_validator("split_membership")
    @classmethod
    def _split_contexts(
        cls, value: dict[str, StateSplitMembership]
    ) -> dict[str, StateSplitMembership]:
        if set(value) != set(_CELL_CONTEXTS):
            raise ValueError(f"split_membership must cover exactly {_CELL_CONTEXTS}")
        return value

    @model_validator(mode="after")
    def _identity_is_consistent(self) -> StatePublicMapping:
        mode_id = "fewshot" if self.mode == "fewshot" else "zeroshot"
        expected_id = f"state-{mode_id}-{self.cell_context}"
        if self.model_id != expected_id:
            raise ValueError(f"model_id must be {expected_id!r}")
        axis = set(self.perturbation_axis)
        for context, membership in self.split_membership.items():
            unknown = (
                set(membership.train) | set(membership.validation) | set(membership.test)
            ) - axis
            if unknown:
                raise ValueError(
                    f"split_membership[{context!r}] contains perturbations outside the model axis"
                )
        return self

    @property
    def digest(self) -> str:
        return _canonical_digest(self.model_dump(mode="json"))


class StateModelSpec(BaseModel):
    """The reviewed logical identity of one frozen STATE checkpoint."""

    model_config = _STRICT_FROZEN

    id: str
    state_revision: str
    arc_state_version: str
    mode: Literal["fewshot", "zero-shot"]
    cell_context: Literal["k562", "rpe1", "hepg2", "jurkat"]
    checkpoint_sha256: str
    configuration_digest: str
    public_mapping_digest: str
    seed: int
    perturbation_axis_digest: str
    gene_axis_digest: str
    license_disposition: str

    @field_validator(
        "id",
        "arc_state_version",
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

    @field_validator("state_revision")
    @classmethod
    def _state_revision(cls, value: str) -> str:
        if not isinstance(value, str) or _GIT_COMMIT.fullmatch(value) is None:
            raise ValueError("state_revision must be a 40-character lowercase Git commit")
        return value

    @field_validator("seed")
    @classmethod
    def _non_negative_seed(cls, value: int) -> int:
        if value < 0:
            raise ValueError("seed must be non-negative")
        return value

    @model_validator(mode="after")
    def _id_matches_mode_and_context(self) -> StateModelSpec:
        mode_id = "fewshot" if self.mode == "fewshot" else "zeroshot"
        expected = f"state-{mode_id}-{self.cell_context}"
        if self.id != expected:
            raise ValueError(f"id must be {expected!r} for mode and cell_context")
        return self

    @property
    def digest(self) -> str:
        """Canonical digest of this spec, excluding the runtime cross-reference."""

        return _canonical_digest(self.model_dump(mode="json"))


class StateRuntimeBinding(BaseModel):
    """One digest-pinned runtime image bound to exactly one model spec."""

    model_config = _STRICT_FROZEN

    model_spec_digest: str
    image_reference: str
    tool_contract_version: Literal["1"]
    gpu_count: int

    @field_validator("model_spec_digest")
    @classmethod
    def _spec_digest(cls, value: str) -> str:
        return _require_sha256_hex(value, field_name="model_spec_digest")

    @field_validator("image_reference")
    @classmethod
    def _image_reference(cls, value: str) -> str:
        return validate_digest_pinned_image_reference(value)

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


def load_state_public_mapping(
    model_spec: StateModelSpec,
    *,
    mapping_root: str | Path = _PUBLIC_MAPPING_ROOT,
) -> StatePublicMapping:
    """Resolve and verify the content-addressed public mapping for ``model_spec``."""

    path = Path(mapping_root) / f"sha256-{model_spec.public_mapping_digest}.json"
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"STATE public mapping is missing or a symlink: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        mapping = StatePublicMapping.model_validate(payload)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise ValueError(f"invalid STATE public mapping: {exc}") from exc
    if mapping.digest != model_spec.public_mapping_digest:
        raise ValueError(
            "public mapping digest mismatch: "
            f"declared={model_spec.public_mapping_digest}, computed={mapping.digest}"
        )
    expected = (model_spec.id, model_spec.mode, model_spec.cell_context)
    actual = (mapping.model_id, mapping.mode, mapping.cell_context)
    if actual != expected:
        raise ValueError(f"public mapping identity mismatch: expected={expected}, actual={actual}")
    if _ordered_axis_digest(mapping.perturbation_axis) != model_spec.perturbation_axis_digest:
        raise ValueError("public mapping perturbation axis digest mismatch")
    if _ordered_axis_digest(mapping.gene_axis) != model_spec.gene_axis_digest:
        raise ValueError("public mapping gene axis digest mismatch")
    return mapping


StateModelSpec.model_rebuild()
StateRuntimeBinding.model_rebuild()
StateModelBinding.model_rebuild()
StatePublicSource.model_rebuild()
StateSplitMembership.model_rebuild()
StatePublicMapping.model_rebuild()

__all__ = [
    "StateModelBinding",
    "StateModelSpec",
    "StateRuntimeBinding",
    "StatePublicMapping",
    "StatePublicSource",
    "StateSplitMembership",
    "load_state_model_binding",
    "load_state_public_mapping",
    "validate_digest_pinned_image_reference",
    "validate_sha256_digest",
]
