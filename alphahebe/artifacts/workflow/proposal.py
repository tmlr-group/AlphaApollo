"""Provider-neutral proposals for changing a Workflow artifact."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class WorkflowCandidateProposal:
    """One provider-owned candidate and its method-owned search record."""

    method_id: str
    parent_artifact_digest: str
    candidate_config: Any = field(repr=False)
    mutation_record: dict[str, Any] = field(default_factory=dict)
    search_record: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("method_id", "parent_artifact_digest"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be non-empty")
        for name in ("mutation_record", "search_record"):
            if not isinstance(getattr(self, name), dict):
                raise TypeError(f"{name} must be a dict")


__all__ = ["WorkflowCandidateProposal"]
