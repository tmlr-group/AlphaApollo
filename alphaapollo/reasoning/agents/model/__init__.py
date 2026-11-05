"""Lazy generation facade; optional serving bootstrap needs no installed providers."""

from importlib import import_module

_EXPORTS = {
    "CodexSubscriptionGenerationBackend": "backends.codex_subscription",
    "OpenAICompatibleGenerationBackend": "backends.openai_compatible",
    "VerlLLMServerGenerationBackend": "backends.verl_llm_server",
    "BATCH_EXECUTION_CLIENT_CONCURRENT": "base",
    "BATCH_EXECUTION_SEQUENTIAL": "base",
    "BATCH_EXECUTION_SERVER_BATCHED": "base",
    "POLICY_SOURCE_LOCAL_ENGINE": "base",
    "POLICY_SOURCE_REMOTE_ENGINE": "base",
    "BackendCapabilities": "base",
    "CapabilityError": "base",
    "GenerationBackend": "base",
    "GenerationError": "base",
    "GenerationRequest": "base",
    "GenerationResponse": "base",
    "Provenance": "base",
    "SamplingOptions": "base",
    "ToolCall": "base",
    "fingerprint": "base",
    "reject_standard_key_overrides": "base",
    "require_trainable": "base",
    "verify_batch_identity": "base",
    "with_backend_metadata": "base",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(name)
    return getattr(import_module(f"alphaapollo.reasoning.agents.model.{module}"), name)
