"""alphaapollo.schema — frozen HLD §3 cross-module bus (public surface).

Re-exports the public data-contract surface from ``enums``, ``refs``, ``models``,
and the lifecycle event-registry skeleton from ``events``.
This barrel is the frozen public bus; downstream phases import from here.

Import direction (circular-import-safe): enums -> refs -> models -> events -> __init__.
Does NOT import ``export``/``ingest`` — those are utilities that pull in
``datasets``/``json`` at import time and are not part of the data-contract surface
(PATTERNS.md ``__init__.py``). NO verl import (XCUT-02).
"""

from __future__ import annotations

from alphaapollo.schema.enums import (
    BranchStatus,
    ContaminationPolicy,
    Domain,
    LoggingPolicy,
    TrajectoryEventType,
    Verdict,
    VerifierComposition,
    VerifierLayer,
)
from alphaapollo.schema.events import (
    LIFECYCLE_EMITS_TRAJECTORY,
    EventRegistry,
    LifecycleEvent,
    Override,
    Patch,
    Veto,
)
from alphaapollo.schema.models import (
    AgentSpec,
    Artifact,
    BenchmarkAdapterSpec,
    BranchState,
    Budget,
    Checkpoint,
    ComponentSpec,
    CostProgressRecord,
    Edge,
    EnvironmentSpec,
    MemoryContext,
    MemorySpec,
    ProblemSession,
    ProblemSpec,
    ProbabilityFloat,
    ProgramGraph,
    ProgramNode,
    RouterSpec,
    Skill,
    SkillSpec,
    SolutionPackage,
    ToolCallRecord,
    ToolSpec,
    TrajectoryEvent,
    TrustLevel,
    VerifierGraphConfig,
    VerifierResult,
    VerifierSpec,
    Workspace,
)
from alphaapollo.schema.refs import (
    ArtifactId,
    ArtifactRef,
    BranchId,
    CheckpointId,
    ComponentId,
    EventId,
    NodeId,
    ProblemId,
    ProblemRef,
    ProvenanceRef,
    Ref,
    SessionId,
    SkillId,
    ToolId,
    TrajectoryId,
    TrajectoryRef,
    VerifierId,
)

__all__ = [
    # enums
    "BranchStatus",
    "ContaminationPolicy",
    "Domain",
    "LoggingPolicy",
    "TrajectoryEventType",
    "Verdict",
    "VerifierComposition",
    "VerifierLayer",
    # refs: Id aliases
    "ArtifactId",
    "BranchId",
    "CheckpointId",
    "ComponentId",
    "EventId",
    "NodeId",
    "ProblemId",
    "SessionId",
    "SkillId",
    "ToolId",
    "TrajectoryId",
    "VerifierId",
    # refs: Ref base + subclasses
    "Ref",
    "ArtifactRef",
    "ProblemRef",
    "ProvenanceRef",
    "TrajectoryRef",
    # models: §3.1 component specs
    "ComponentSpec",
    "ToolSpec",
    "VerifierSpec",
    "AgentSpec",
    "RouterSpec",
    "MemorySpec",
    "SkillSpec",
    "BenchmarkAdapterSpec",
    "EnvironmentSpec",
    # models: §3.2 problem
    "ProblemSpec",
    "ProblemSession",
    "Workspace",
    "MemoryContext",
    # models: §3.3 program graph
    "ProgramNode",
    "Edge",
    "ProgramGraph",
    "BranchState",
    # models: §3.4 verifier
    "VerifierGraphConfig",
    "VerifierResult",
    # models: §3.5 solution
    "SolutionPackage",
    # models: §3.6 trajectory
    "TrajectoryEvent",
    # models: §3.7 cost
    "CostProgressRecord",
    # models: §3.8 supporting
    "ToolCallRecord",
    "Artifact",
    "Skill",
    "Budget",
    "Checkpoint",
    # shared annotations
    "ProbabilityFloat",
    "TrustLevel",
    # events: §5.7 lifecycle + §5.8 effect types + §5.7 emission map
    "LifecycleEvent",
    "EventRegistry",
    "Veto",
    "Patch",
    "Override",
    "LIFECYCLE_EMITS_TRAJECTORY",
]
