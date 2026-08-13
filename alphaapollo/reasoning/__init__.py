"""Canonical, import-light Reasoning Runtime and Verification surface.

Evaluation remains an application package for scoring, resume, and reporting;
it executes only the canonical Runtime/Workflow path. Superseded Runtime,
Workflow, solver/session, and certification engines have no compatibility
exports or import paths.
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
