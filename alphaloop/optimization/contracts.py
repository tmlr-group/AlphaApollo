"""Immutable records exchanged by the fixed Stage-1 loop."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import sha256
from typing import Any, Protocol

OPTIMIZATION_INTERFACE_VERSION = "reasoning-module.prompt.v2"


def text_digest(text: str) -> str:
    """Return the content identity used to guard a text patch."""

    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class RolePromptTarget:
    """One inline role system-prompt slot in an AlphaApollo Workflow."""

    role_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.role_id, str) or not self.role_id.strip():
            raise ValueError("role_id must be non-empty")


@dataclass(frozen=True, slots=True)
class PromptPatch:
    """A text-only mutation; it cannot express Workflow or tool changes."""

    target: RolePromptTarget
    before_digest: str
    after_text: str
    operator: str

    def __post_init__(self) -> None:
        if not isinstance(self.target, RolePromptTarget):
            raise TypeError("target must be a RolePromptTarget")
        if not isinstance(self.before_digest, str) or not self.before_digest.strip():
            raise ValueError("before_digest must be non-empty")
        if not isinstance(self.after_text, str) or not self.after_text.strip():
            raise ValueError("after_text must be non-empty")
        if not isinstance(self.operator, str) or not self.operator.strip():
            raise ValueError("operator must be non-empty")


@dataclass(frozen=True, slots=True)
class ReasoningModuleVersion:
    """Identity, lineage, and artifact location for one executable module."""

    version_id: str
    parent_version_id: str | None
    artifact_ref: str
    workflow_digest: str

    def __post_init__(self) -> None:
        for name in ("version_id", "artifact_ref", "workflow_digest"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be non-empty")
        if self.parent_version_id is not None and (
            not isinstance(self.parent_version_id, str) or not self.parent_version_id.strip()
        ):
            raise ValueError("parent_version_id must be None or non-empty")
        if self.parent_version_id == self.version_id:
            raise ValueError("a version cannot be its own parent")


@dataclass(frozen=True, slots=True)
class CandidateProposal:
    """One prompt patch and the search-only record that produced it."""

    patch: PromptPatch
    search_record: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.patch, PromptPatch):
            raise TypeError("patch must be a PromptPatch")
        if not isinstance(self.search_record, dict):
            raise TypeError("search_record must be a dict")

    @property
    def text(self) -> str:
        """Compatibility projection for consumers that only need candidate text."""

        return self.patch.after_text

    @property
    def optimizer(self) -> str:
        """Compatibility projection for the text operator name."""

        return self.patch.operator


@dataclass(frozen=True, slots=True)
class ExecutionCost:
    """Cost measured during one complete Workflow evaluation."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    model_calls: int = 0
    tool_calls: int = 0
    wall_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class ExecutionEvidence:
    """Independent promotion evidence from a complete Workflow execution."""

    candidate_id: str
    status: str
    workflow_digest: str | None = None
    score: float | None = None
    rewards: tuple[float, ...] = ()
    successes: tuple[bool, ...] = ()
    trajectory_refs: tuple[str, ...] = ()
    trajectory_path: str | None = None
    cost: ExecutionCost = field(default_factory=ExecutionCost)
    error: str | None = None

    def __post_init__(self) -> None:
        if self.status not in {"complete", "failed"}:
            raise ValueError("status must be 'complete' or 'failed'")
        if self.status == "complete" and self.score is None:
            raise ValueError("complete evidence requires a score")
        if self.status == "failed" and not self.error:
            raise ValueError("failed evidence requires an error")


@dataclass(frozen=True, slots=True)
class OptimizationResult:
    """Auditable retain-or-rollback outcome for one Stage-1 iteration."""

    selected: str
    selected_version: ReasoningModuleVersion
    reason: str
    proposal: CandidateProposal
    incumbent_version: ReasoningModuleVersion
    candidate_version: ReasoningModuleVersion
    incumbent: ExecutionEvidence
    candidate: ExecutionEvidence
    interface_version: str = OPTIMIZATION_INTERFACE_VERSION

    @property
    def promoted(self) -> bool:
        return self.selected == "candidate"

    def to_record(self) -> dict[str, Any]:
        """Return the complete JSON-shaped experiment record."""

        return asdict(self)


class PromptOperator(Protocol):
    @property
    def target(self) -> RolePromptTarget: ...

    def propose(self, incumbent_text: str) -> CandidateProposal: ...


class ReasoningModuleAdapter(Protocol):
    def read_prompt(
        self,
        version: ReasoningModuleVersion,
        target: RolePromptTarget,
    ) -> str: ...

    def materialize(
        self,
        parent: ReasoningModuleVersion,
        patch: PromptPatch,
        candidate_id: str,
    ) -> ReasoningModuleVersion: ...

    def evaluate(
        self,
        version: ReasoningModuleVersion,
        candidate_id: str,
    ) -> ExecutionEvidence: ...
