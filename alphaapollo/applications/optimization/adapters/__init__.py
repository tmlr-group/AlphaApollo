"""AlphaApollo-owned artifact adapters used by optimization composition."""

from alphaapollo.applications.optimization.adapters.prompt import (
    ConfiguredPromptSearchMethod,
    PromptArtifactAdapter,
    WorkflowPromptSampler,
)
from alphaapollo.applications.optimization.adapters.workflow import (
    WorkflowArtifactAdapter,
    WorkflowEvidenceCollector,
    WorkflowMutationPolicy,
)

SUPPORTED_ARTIFACT_KINDS = frozenset({"prompt", "workflow"})

__all__ = [
    "PromptArtifactAdapter",
    "SUPPORTED_ARTIFACT_KINDS",
    "ConfiguredPromptSearchMethod",
    "WorkflowArtifactAdapter",
    "WorkflowEvidenceCollector",
    "WorkflowMutationPolicy",
    "WorkflowPromptSampler",
]
