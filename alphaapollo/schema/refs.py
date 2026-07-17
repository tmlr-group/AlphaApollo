"""Stable, JSON-serializable references for persisted AlphaApollo records."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class Ref(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    id: str
    location: str | None = None
    version: str | None = None
    hash: str | None = None


class ProblemRef(Ref):
    pass


class ArtifactRef(Ref):
    pass


class TrajectoryRef(Ref):
    pass


class ProvenanceRef(Ref):
    pass


__all__ = [
    "ArtifactRef",
    "ProblemRef",
    "ProvenanceRef",
    "Ref",
    "TrajectoryRef",
]
