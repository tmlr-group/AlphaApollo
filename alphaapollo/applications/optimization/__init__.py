"""Compose provider-neutral AlphaLoop with AlphaApollo artifact adapters."""

from alphaapollo.applications.optimization.adapters import (
    SUPPORTED_ARTIFACT_KINDS,
    PromptArtifactAdapter,
    WorkflowArtifactAdapter,
    WorkflowEvaluator,
)

__all__ = [
    "PromptArtifactAdapter",
    "SUPPORTED_ARTIFACT_KINDS",
    "WorkflowArtifactAdapter",
    "WorkflowEvaluator",
]
