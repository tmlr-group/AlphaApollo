"""Legacy certification and witness verifier package.

New Workflow verification uses :mod:`alphaapollo.reasoning.verification`. This
package remains for witness persistence and FP=0 certification until those
durable semantics migrate.
"""

from alphaapollo.reasoning.protocols import Verifier
from alphaapollo.reasoning.verifier.adapters import (
    PersistedDeterministicChecker,
    build_verifier,
)
from alphaapollo.reasoning.verifier.core import (
    DeterministicCheck,
    DeterministicVerifier,
    SingleAgentVerifier,
)
from alphaapollo.reasoning.verifier.lean4 import (
    Lean4Runner,
    Lean4Source,
    Lean4SourceBuilder,
    Lean4Verifier,
    SandboxLean4Runner,
    TemplateLean4SourceBuilder,
    assert_safe_lean4_proof,
    build_lean4_command,
    extract_lean4_proof,
)
from alphaapollo.reasoning.verifier.vote import (
    AgentVerifier,
    MajorityVerifier,
    ToolResultCache,
    VerifierRunOutcome,
    aggregate_verifier_judgments,
    cache_key,
)
from alphaapollo.reasoning.verifier.witness import (
    WITNESS_KIND,
    WITNESS_MEDIA_TYPE,
    WITNESS_SCHEMA_VERSION,
    RecomputeResult,
    WitnessRecorder,
    WitnessStore,
    submission_fingerprint,
)

__all__ = [
    "AgentVerifier",
    "DeterministicCheck",
    "DeterministicVerifier",
    "Lean4Runner",
    "Lean4Source",
    "Lean4SourceBuilder",
    "Lean4Verifier",
    "MajorityVerifier",
    "PersistedDeterministicChecker",
    "RecomputeResult",
    "SandboxLean4Runner",
    "SingleAgentVerifier",
    "ToolResultCache",
    "TemplateLean4SourceBuilder",
    "Verifier",
    "VerifierRunOutcome",
    "WITNESS_KIND",
    "WITNESS_MEDIA_TYPE",
    "WITNESS_SCHEMA_VERSION",
    "WitnessRecorder",
    "WitnessStore",
    "aggregate_verifier_judgments",
    "assert_safe_lean4_proof",
    "build_verifier",
    "build_lean4_command",
    "cache_key",
    "submission_fingerprint",
    "extract_lean4_proof",
]
