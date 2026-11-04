"""Lazy Apollo artifact adapters for the optional AlphaHebe integration."""

from importlib import import_module

__all__ = [
    "PromptArtifactAdapter",
    "AVAILABLE_ARTIFACT_ADAPTER_KINDS",
    "WorkflowArtifactAdapter",
    "WorkflowEvidenceCollector",
]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    return getattr(import_module("alphaapollo.integrations.hebe.adapters"), name)
