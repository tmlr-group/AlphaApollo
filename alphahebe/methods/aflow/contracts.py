"""Provider-neutral records for bounded AFlow search."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, Protocol, TypeVar

from alphahebe.artifacts import ArtifactMutation

CandidateT = TypeVar("CandidateT")


class AFlowArtifactAdapter(Protocol[CandidateT]):
    """Provider operations required by AFlow's serialized search protocol."""

    @property
    def artifact_name(self) -> str: ...

    @property
    def operator_name(self) -> str: ...

    def validate_artifact(self, candidate: CandidateT) -> None: ...

    def artifact_digest(self, candidate: CandidateT) -> str: ...

    def serialize_artifact(self, candidate: CandidateT) -> str: ...

    def deserialize_artifact(self, serialized: str) -> CandidateT: ...

    def parse_artifact(
        self,
        parent: CandidateT,
        serialized: str,
    ) -> tuple[CandidateT, ArtifactMutation]: ...

    def operator_description(self) -> str: ...

    def proposal_instructions(self) -> str: ...


@dataclass(frozen=True, slots=True)
class AFlowTrialResult:
    """One controller-issued artifact trial projected into AFlow's ledger."""

    candidate_id: str
    proposal_label: str
    score: float
    avg_cost: float = 0.0
    total_cost: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not self.candidate_id.strip():
            raise ValueError("candidate_id must be non-empty")
        if not isinstance(self.proposal_label, str) or not self.proposal_label.strip():
            raise ValueError("proposal_label must be non-empty")
        for name, value in (
            ("score", self.score),
            ("avg_cost", self.avg_cost),
            ("total_cost", self.total_cost),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a number")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.avg_cost < 0:
            raise ValueError("avg_cost must be non-negative")
        if self.total_cost < 0:
            raise ValueError("total_cost must be non-negative")


@dataclass(frozen=True, slots=True)
class AFlowSearchRecord:
    """One AFlow round reconstructed from its durable workspace."""

    round_index: int
    parent_round: int | None
    parent_digest: str | None
    candidate_digest: str | None
    modification: str
    change: ArtifactMutation | None
    trial_ids: tuple[str, ...]
    scores: tuple[float, ...]
    avg_cost: float
    total_cost: float
    accepted: bool
    error: str | None = None


@dataclass(frozen=True, slots=True)
class AFlowSearchResult(Generic[CandidateT]):
    """Best candidate and AFlow's auditable round evidence."""

    upstream_digest: str
    initial_score: float
    best_score: float
    best_candidate: CandidateT
    records: tuple[AFlowSearchRecord, ...]
    workspace: Path


__all__ = [
    "AFlowArtifactAdapter",
    "AFlowTrialResult",
    "AFlowSearchRecord",
    "AFlowSearchResult",
]
