"""Stable, JSON-serializable references for persisted AlphaApollo records."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class Ref(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    id: str
    location: str | None = None
    version: str | None = None
    hash: str | None = None


class ProblemRef(Ref):
    pass


class ProvenanceRef(Ref):
    pass


class ArtifactRef(Ref):
    """One durable occurrence of content-addressed artifact data.

    The hash identifies the immutable bytes. The remaining fields describe this
    occurrence so provenance and contamination labels are not lost when an
    ``Artifact`` is reduced to a reference inside a trajectory event.
    """

    type: str | None = None
    created_by: str | None = None
    provenance: ProvenanceRef | None = None
    contamination_flags: list[str] = Field(default_factory=list)


class TrajectoryRef(Ref):
    pass


__all__ = [
    "ArtifactRef",
    "ProblemRef",
    "ProvenanceRef",
    "Ref",
    "TrajectoryRef",
]
