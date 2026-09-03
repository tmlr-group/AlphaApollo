"""Provider-neutral identity and mutation records for optimizable artifacts."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ArtifactVersion:
    """Identity, lineage, and provider-owned location for one artifact version."""

    version_id: str
    parent_version_id: str | None
    artifact_ref: str
    artifact_digest: str

    def __post_init__(self) -> None:
        for name in ("version_id", "artifact_ref", "artifact_digest"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be non-empty")
        if self.parent_version_id is not None and (
            not isinstance(self.parent_version_id, str) or not self.parent_version_id.strip()
        ):
            raise ValueError("parent_version_id must be None or non-empty")
        if self.parent_version_id == self.version_id:
            raise ValueError("an artifact version cannot be its own parent")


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


__all__ = ["ArtifactMutation", "ArtifactVersion"]
