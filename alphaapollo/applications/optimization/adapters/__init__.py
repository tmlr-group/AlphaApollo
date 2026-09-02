"""AlphaApollo-owned artifact adapters used by optimization composition."""

from alphaapollo.applications.optimization.adapters.prompt import (
    PromptArtifactAdapter,
    TextOptPromptOptimizer,
    WorkflowPromptSampler,
)
from alphaapollo.applications.optimization.adapters.workflow import (
    WorkflowArtifactAdapter,
    WorkflowMutationPolicy,
)

SUPPORTED_ARTIFACT_KINDS = frozenset({"prompt", "workflow"})

__all__ = [
    "PromptArtifactAdapter",
    "SUPPORTED_ARTIFACT_KINDS",
    "TextOptPromptOptimizer",
    "WorkflowArtifactAdapter",
    "WorkflowMutationPolicy",
    "WorkflowPromptSampler",
]
