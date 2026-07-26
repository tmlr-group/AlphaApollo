"""Reasoning-owned verifier package.

The package preserves the original ``alphaapollo.reasoning.verifier`` import
surface while separating core policy, witness persistence, vote aggregation,
and composition adapters.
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
    "MajorityVerifier",
    "PersistedDeterministicChecker",
    "RecomputeResult",
    "SingleAgentVerifier",
    "ToolResultCache",
    "Verifier",
    "VerifierRunOutcome",
    "WITNESS_KIND",
    "WITNESS_MEDIA_TYPE",
    "WITNESS_SCHEMA_VERSION",
    "WitnessRecorder",
    "WitnessStore",
    "aggregate_verifier_judgments",
    "build_verifier",
    "cache_key",
    "submission_fingerprint",
]
