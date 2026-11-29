"""Lazy generation facade; optional serving bootstrap needs no installed providers."""

from importlib import import_module

_EXPORTS = {
    "CodexSubscriptionGenerationBackend": "alphacore.generation.backends.codex_subscription",
    "OpenAICompatibleGenerationBackend": (
        "alphaapollo.reasoning.agents.model.backends.openai_compatible"
    ),
    "VerlLLMServerGenerationBackend": "alphacore.generation.backends.verl_llm_server",
    "BATCH_EXECUTION_CLIENT_CONCURRENT": "alphacore.generation.base",
    "BATCH_EXECUTION_SEQUENTIAL": "alphacore.generation.base",
    "BATCH_EXECUTION_SERVER_BATCHED": "alphacore.generation.base",
    "POLICY_SOURCE_LOCAL_ENGINE": "alphacore.generation.base",
    "POLICY_SOURCE_REMOTE_ENGINE": "alphacore.generation.base",
    "BackendCapabilities": "alphacore.generation.base",
    "CapabilityError": "alphacore.generation.base",
    "GenerationBackend": "alphacore.generation.base",
    "GenerationError": "alphacore.generation.base",
    "GenerationRequest": "alphacore.generation.base",
    "GenerationResponse": "alphacore.generation.base",
    "Provenance": "alphacore.generation.base",
    "SamplingOptions": "alphacore.generation.base",
    "ToolCall": "alphacore.generation.base",
    "fingerprint": "alphacore.generation.base",
    "reject_standard_key_overrides": "alphacore.generation.base",
    "require_trainable": "alphacore.generation.base",
    "verify_batch_identity": "alphacore.generation.base",
    "with_backend_metadata": "alphacore.generation.base",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(name)
    return getattr(import_module(module), name)
