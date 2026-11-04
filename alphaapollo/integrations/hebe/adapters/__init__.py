"""AlphaApollo-owned artifact adapters used by optimization composition."""

from alphaapollo.integrations.hebe.adapters.prompt import (
    ConfiguredPromptSearchMethod,
    PromptArtifactAdapter,
    WorkflowPromptSampler,
)
from alphaapollo.integrations.hebe.adapters.workflow import (
    WorkflowArtifactAdapter,
    WorkflowEvidenceCollector,
    WorkflowMutationPolicy,
)

AVAILABLE_ARTIFACT_ADAPTER_KINDS = frozenset({"prompt", "workflow"})

__all__ = [
    "PromptArtifactAdapter",
    "AVAILABLE_ARTIFACT_ADAPTER_KINDS",
    "ConfiguredPromptSearchMethod",
    "WorkflowArtifactAdapter",
    "WorkflowEvidenceCollector",
    "WorkflowMutationPolicy",
    "WorkflowPromptSampler",
]
