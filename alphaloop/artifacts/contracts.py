"""Identity for optimizable artifacts without redefining runtime schemas."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class ArtifactRef:
    """One versioned payload plus provider-neutral lineage metadata."""

    artifact_id: str
    kind: str
    media_type: str
    digest: str
    parent_id: str | None
    payload: Any = field(repr=False)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("artifact_id", "kind", "media_type", "digest"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be non-empty")
        if self.parent_id is not None and (
            not isinstance(self.parent_id, str) or not self.parent_id.strip()
        ):
            raise ValueError("parent_id must be None or non-empty")
        if self.parent_id == self.artifact_id:
            raise ValueError("an artifact cannot be its own parent")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping")


@dataclass(frozen=True, slots=True)
class ArtifactMutation:
    """One provider-classified semantic change to a serialized artifact."""

    kind: str
    paths: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or not self.kind.strip():
            raise ValueError("kind must be non-empty")
        if not self.paths or any(not isinstance(path, str) or not path for path in self.paths):
            raise ValueError("paths must contain non-empty strings")


__all__ = ["ArtifactMutation", "ArtifactRef"]
