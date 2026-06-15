"""Lightweight reference types for the frozen schema bus (HLD §3).

These are *pointers*, not embedded data — they carry only the identifiers
needed to locate a resource, not the resource itself. Keeping them separate
avoids circular imports between models.py and the rest of the bus.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

_STRICT = ConfigDict(extra="forbid", validate_assignment=True)


class ArtifactRef(BaseModel):
    """Pointer to a stored Artifact (§3.8). Carries id + optional content hash."""

    model_config = _STRICT

    artifact_id: str
    hash: str | None = None
    media_type: str | None = None


class ProvenanceRef(BaseModel):
    """Pointer to the provenance record for a TrajectoryEvent or Artifact (§3.6)."""

    model_config = _STRICT

    session_id: str
    branch_id: str | None = None
    step: int | None = None
    tool_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class TrajectoryRef(BaseModel):
    """Summary pointer to a session's trajectory (§3.5 SolutionPackage)."""

    model_config = _STRICT

    session_id: str
    event_count: int = 0
    branch_count: int = 0
    storage_ref: str | None = None
