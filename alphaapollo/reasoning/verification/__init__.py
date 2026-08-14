"""Batch-first agent and deterministic verification interfaces."""

from alphaapollo.reasoning.verification.agent import (
    AgentVerifier,
    AgentVerifierConfig,
)
from alphaapollo.reasoning.verification.base import (
    VerificationContractError,
    VerificationRequest,
    VerificationResult,
    VerificationVerdict,
    Verifier,
)
from alphaapollo.reasoning.verification.deterministic import (
    DeterministicCheck,
    DeterministicVerificationError,
    DeterministicVerifier,
    PersistedDeterministicChecker,
)
from alphaapollo.reasoning.verification.lean4 import (
    Lean4InputError,
    Lean4ProofError,
    Lean4Runner,
    Lean4RunResult,
    Lean4Source,
    Lean4SourceBuilder,
    Lean4TemplateError,
    Lean4Verifier,
    SandboxLean4Runner,
    TemplateLean4SourceBuilder,
    assert_safe_lean4_proof,
    build_lean4_command,
    extract_lean4_proof,
)
from alphaapollo.reasoning.verification.witness import (
    WITNESS_KIND,
    WITNESS_MEDIA_TYPE,
    WITNESS_SCHEMA_VERSION,
    RecomputeResult,
    ValidatedWitness,
    WitnessRecorder,
    request_fingerprint,
    witness_reference,
)

__all__ = [
    "AgentVerifier",
    "AgentVerifierConfig",
    "DeterministicCheck",
    "DeterministicVerificationError",
    "DeterministicVerifier",
    "Lean4InputError",
    "Lean4ProofError",
    "Lean4RunResult",
    "Lean4Runner",
    "Lean4Source",
    "Lean4SourceBuilder",
    "Lean4TemplateError",
    "Lean4Verifier",
    "PersistedDeterministicChecker",
    "RecomputeResult",
    "SandboxLean4Runner",
    "TemplateLean4SourceBuilder",
    "ValidatedWitness",
    "VerificationContractError",
    "VerificationRequest",
    "VerificationResult",
    "VerificationVerdict",
    "Verifier",
    "WITNESS_KIND",
    "WITNESS_MEDIA_TYPE",
    "WITNESS_SCHEMA_VERSION",
    "WitnessRecorder",
    "assert_safe_lean4_proof",
    "build_lean4_command",
    "extract_lean4_proof",
    "request_fingerprint",
    "witness_reference",
]
