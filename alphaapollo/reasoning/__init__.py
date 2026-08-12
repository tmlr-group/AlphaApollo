"""Import-light Reasoning public surface.

New Runtime and Verification consumers should import their semantic subpackages
directly.  Legacy exports remain lazy while evaluation/reporting consumers are
migrated, so importing a new contract never initializes sandboxes or providers.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LEGACY_EXPORTS = {
    "extract_boxed_answer": ("alphaapollo.reasoning.answers", "extract_boxed_answer"),
    "LoopContractError": ("alphaapollo.reasoning.loop", "LoopContractError"),
    "LoopResult": ("alphaapollo.reasoning.loop", "LoopResult"),
    "SingleBranchLoop": ("alphaapollo.reasoning.loop", "SingleBranchLoop"),
    "Solver": ("alphaapollo.reasoning.protocols", "Solver"),
    "Verifier": ("alphaapollo.reasoning.protocols", "Verifier"),
    "repair_feedback": ("alphaapollo.reasoning.protocols", "repair_feedback"),
    "RunDirLayout": ("alphaapollo.reasoning.rundir", "RunDirLayout"),
    "ProblemSession": ("alphaapollo.reasoning.session", "ProblemSession"),
    "SolveOutcome": ("alphaapollo.reasoning.session", "SolveOutcome"),
    "build_store": ("alphaapollo.reasoning.session", "build_store"),
    "score_answer": ("alphaapollo.reasoning.session", "score_answer"),
    "GenerationSolver": ("alphaapollo.reasoning.solver", "GenerationSolver"),
    "GenerationTelemetry": ("alphaapollo.reasoning.telemetry", "GenerationTelemetry"),
    "InMemoryTelemetrySink": ("alphaapollo.reasoning.telemetry", "InMemoryTelemetrySink"),
    "TelemetrySink": ("alphaapollo.reasoning.telemetry", "TelemetrySink"),
    "to_cost_delta": ("alphaapollo.reasoning.telemetry", "to_cost_delta"),
    "AgentVerifier": ("alphaapollo.reasoning.verifier", "AgentVerifier"),
    "DeterministicCheck": ("alphaapollo.reasoning.verifier", "DeterministicCheck"),
    "DeterministicVerifier": ("alphaapollo.reasoning.verifier", "DeterministicVerifier"),
    "Lean4Verifier": ("alphaapollo.reasoning.verifier", "Lean4Verifier"),
    "MajorityVerifier": ("alphaapollo.reasoning.verifier", "MajorityVerifier"),
    "PersistedDeterministicChecker": (
        "alphaapollo.reasoning.verifier",
        "PersistedDeterministicChecker",
    ),
    "RecomputeResult": ("alphaapollo.reasoning.verifier", "RecomputeResult"),
    "SandboxLean4Runner": ("alphaapollo.reasoning.verifier", "SandboxLean4Runner"),
    "SingleAgentVerifier": ("alphaapollo.reasoning.verifier", "SingleAgentVerifier"),
    "VerifierRunOutcome": ("alphaapollo.reasoning.verifier", "VerifierRunOutcome"),
    "WitnessRecorder": ("alphaapollo.reasoning.verifier", "WitnessRecorder"),
    "aggregate_verifier_judgments": (
        "alphaapollo.reasoning.verifier",
        "aggregate_verifier_judgments",
    ),
}

_RUNTIME_EXPORTS = {
    name: ("alphaapollo.reasoning.runtime", name)
    for name in (
        "AgentResult",
        "AgentRuntime",
        "AgentTask",
        "AgentTurn",
        "AlphaApolloAgentRuntime",
        "TokenUsage",
        "TrajectorySlot",
    )
}

_VERIFICATION_EXPORTS = {
    name: ("alphaapollo.reasoning.verification", name)
    for name in (
        "AgentVerifierConfig",
        "VerificationRequest",
        "VerificationResult",
    )
}

_EXPORTS = {**_LEGACY_EXPORTS, **_RUNTIME_EXPORTS, **_VERIFICATION_EXPORTS}
__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(name) from exc
    value = getattr(import_module(module_name), attribute)
    globals()[name] = value
    return value
