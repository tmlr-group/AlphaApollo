"""Versioned native execution port for optional training consumers.

These are the existing runtime objects, with their existing task/result wire
contracts and episode cleanup. Apollo owns execution; callers own the injected
generation backend, training workers, environment pools and optimizer state.
This module does not create another agent loop or import training providers.
"""

from importlib import import_module
from typing import Any

NATIVE_RUNTIME_API_VERSION = 1

_EXPORTS = {
    "AgentTask": "alphaapollo.reasoning.agents",
    "AgentResult": "alphaapollo.reasoning.agents",
    "AlphaApolloAgentRuntime": "alphaapollo.reasoning.agents",
    "NativeSchedulingOptions": "alphaapollo.reasoning.agents.native_scheduling",
    "NativeCleanupError": "alphaapollo.reasoning.agents.native_scheduling",
    "EnvironmentProvider": "alphaapollo.tool_execution.environments.provider",
    "make_environment_provider": "alphaapollo.tool_execution.environments.provider",
    "GenerationResponse": "alphacore.generation.base",
    "GenerationBackend": "alphacore.generation.base",
    "BackendCapabilities": "alphacore.generation.base",
    "Provenance": "alphacore.generation.base",
    "ToolCall": "alphacore.generation.base",
    "VerlLLMServerGenerationBackend": "alphacore.generation.backends.verl_llm_server",
    "fingerprint": "alphacore.generation.base",
    "RuntimeStage": "alphaapollo.records.runtime_events",
    "RuntimeStageEvent": "alphaapollo.records.runtime_events",
    "ArtifactStore": "alphacore.artifacts.store",
    "integer": "alphaapollo.tool_execution.environments.registry",
    "value_or_default": "alphaapollo.tool_execution.environments.registry",
}


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(module), name)


__all__ = ["NATIVE_RUNTIME_API_VERSION", *_EXPORTS]
