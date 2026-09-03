"""Provider boundary for validating and materializing Workflow artifacts."""

from __future__ import annotations

from typing import Protocol, TypeVar

from alphahebe.artifacts.version import ArtifactVersion

CandidateT = TypeVar("CandidateT")


class WorkflowArtifactAdapter(Protocol[CandidateT]):
    """Provider-owned validation and materialization used by the controller."""

    def read_config(self, version: ArtifactVersion) -> CandidateT: ...

    def candidate_digest(self, candidate: CandidateT) -> str: ...

    def validate_candidate(
        self,
        incumbent: CandidateT,
        candidate: CandidateT,
        mutation_policy: object,
    ) -> None: ...

    def materialize_workflow(
        self,
        parent: ArtifactVersion,
        candidate: CandidateT,
        candidate_id: str,
    ) -> ArtifactVersion: ...


__all__ = ["WorkflowArtifactAdapter"]
