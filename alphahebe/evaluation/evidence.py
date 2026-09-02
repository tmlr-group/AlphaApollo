"""Evidence returned by a protected promotion evaluator."""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class ExecutionCost:
    """Cost measured during one complete artifact evaluation."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    model_calls: int = 0
    tool_calls: int = 0
    wall_seconds: float = 0.0

    def __post_init__(self) -> None:
        for name in ("prompt_tokens", "completion_tokens", "model_calls", "tool_calls"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value < 0:
                raise ValueError(f"{name} must be non-negative")
        if isinstance(self.wall_seconds, bool) or not isinstance(self.wall_seconds, (int, float)):
            raise TypeError("wall_seconds must be numeric")
        if not math.isfinite(self.wall_seconds) or self.wall_seconds < 0:
            raise ValueError("wall_seconds must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class ExecutionEvidence:
    """Independent evidence used only by the promotion gate."""

    candidate_id: str
    status: str
    workflow_digest: str | None = None
    execution_digest: str | None = None
    evaluator_digest: str | None = None
    score: float | None = None
    rewards: tuple[float, ...] = ()
    successes: tuple[bool, ...] = ()
    trajectory_refs: tuple[str, ...] = ()
    trajectory_path: str | None = None
    cost: ExecutionCost = field(default_factory=ExecutionCost)
    error: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not self.candidate_id.strip():
            raise ValueError("candidate_id must be non-empty")
        if self.status not in {"complete", "failed"}:
            raise ValueError("status must be 'complete' or 'failed'")
        if self.status == "complete" and self.score is None:
            raise ValueError("complete evidence requires a score")
        if self.status == "failed" and not self.error:
            raise ValueError("failed evidence requires an error")
        if self.score is not None:
            if isinstance(self.score, bool) or not isinstance(self.score, (int, float)):
                raise TypeError("score must be numeric")
            if not math.isfinite(self.score):
                raise ValueError("score must be finite")
        for name in ("workflow_digest", "execution_digest", "evaluator_digest"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be None or non-empty")

    @property
    def artifact_digest(self) -> str | None:
        """Provider-neutral projection of the legacy serialized field name."""

        return self.workflow_digest


__all__ = ["ExecutionCost", "ExecutionEvidence"]
