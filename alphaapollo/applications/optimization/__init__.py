"""Compose provider-neutral AlphaHebe with AlphaApollo artifact adapters."""

from alphaapollo.applications.optimization.adapters import (
    SUPPORTED_ARTIFACT_KINDS,
    PromptArtifactAdapter,
    WorkflowArtifactAdapter,
    WorkflowEvidenceCollector,
)

__all__ = [
    "PromptArtifactAdapter",
    "SUPPORTED_ARTIFACT_KINDS",
    "WorkflowArtifactAdapter",
    "WorkflowEvidenceCollector",
]
