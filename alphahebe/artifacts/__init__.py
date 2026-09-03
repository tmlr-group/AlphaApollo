"""Provider-neutral identity and kind-specific artifact contracts."""

from alphahebe.artifacts.prompt import (
    PromptArtifactAdapter,
    PromptCandidateProposal,
    PromptPatch,
    RolePromptTarget,
    text_digest,
)
from alphahebe.artifacts.version import ArtifactMutation, ArtifactVersion
from alphahebe.artifacts.workflow import WorkflowArtifactAdapter, WorkflowCandidateProposal

__all__ = [
    "ArtifactMutation",
    "ArtifactVersion",
    "PromptArtifactAdapter",
    "PromptCandidateProposal",
    "PromptPatch",
    "RolePromptTarget",
    "WorkflowArtifactAdapter",
    "WorkflowCandidateProposal",
    "text_digest",
]
