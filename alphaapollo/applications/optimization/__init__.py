"""Compose provider-neutral AlphaHebe with AlphaApollo artifact adapters."""

from alphaapollo.applications.optimization.adapters import (
    AVAILABLE_ARTIFACT_ADAPTER_KINDS,
    PromptArtifactAdapter,
    WorkflowArtifactAdapter,
    WorkflowEvidenceCollector,
)

__all__ = [
    "PromptArtifactAdapter",
    "AVAILABLE_ARTIFACT_ADAPTER_KINDS",
    "WorkflowArtifactAdapter",
    "WorkflowEvidenceCollector",
]
