"""Canonical, import-light Reasoning public surface.

Legacy evaluation and certification modules remain directly importable while
their durable semantics are migrated, but they are intentionally not re-exported
here.  This keeps the singular Runtime and Verification contracts unambiguous.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_RUNTIME_EXPORTS = {
    name: ("alphaapollo.reasoning.runtime", name)
    for name in (
        "AgentResult",
        "AgentRuntime",
        "AgentTask",
        "AgentTurn",
        "AlphaApolloAgentRuntime",
        "EnvironmentProjector",
    )
}

_VERIFICATION_EXPORTS = {
    name: ("alphaapollo.reasoning.verification", name)
    for name in (
        "AgentVerifier",
        "AgentVerifierConfig",
        "Lean4Verifier",
        "VerificationContractError",
        "VerificationRequest",
        "VerificationResult",
        "Verifier",
    )
}

_EXPORTS = {**_RUNTIME_EXPORTS, **_VERIFICATION_EXPORTS}
__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(name) from exc
    value = getattr(import_module(module_name), attribute)
    globals()[name] = value
    return value
