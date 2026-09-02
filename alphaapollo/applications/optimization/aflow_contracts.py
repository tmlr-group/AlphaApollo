"""Evidence records for complete-Workflow optimization."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from alphaapollo.workflows.config import RunConfig

WorkflowChangeKind = Literal["prompt", "topology", "transition", "ensemble"]


@dataclass(frozen=True, slots=True)
class WorkflowChange:
    """One semantic modification derived from complete parent and child Workflows."""

    kind: WorkflowChangeKind
    paths: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.kind not in {"prompt", "topology", "transition", "ensemble"}:
            raise ValueError(f"unsupported Workflow change kind: {self.kind!r}")
        if not self.paths or any(not isinstance(path, str) or not path for path in self.paths):
            raise ValueError("Workflow change paths must be non-empty strings")


@dataclass(frozen=True, slots=True)
class WorkflowEvaluation:
    """One controller-issued Workflow trial projected into AFlow's ledger."""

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
class WorkflowSearchRecord:
    """One complete AFlow round reconstructed from its durable workspace."""

    round_index: int
    parent_round: int | None
    parent_digest: str | None
    candidate_digest: str | None
    modification: str
    change: WorkflowChange | None
    trial_ids: tuple[str, ...]
    scores: tuple[float, ...]
    avg_cost: float
    total_cost: float
    accepted: bool
    error: str | None = None


@dataclass(frozen=True, slots=True)
class WorkflowSearchResult:
    """Best complete candidate and AFlow's auditable round evidence."""

    upstream_digest: str
    initial_score: float
    best_score: float
    best_config: RunConfig
    records: tuple[WorkflowSearchRecord, ...]
    workspace: Path


__all__ = [
    "WorkflowChange",
    "WorkflowChangeKind",
    "WorkflowEvaluation",
    "WorkflowSearchRecord",
    "WorkflowSearchResult",
]
