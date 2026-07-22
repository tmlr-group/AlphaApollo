"""Minimal serialized vocabulary retained from the Phase 03-05 schema bus."""

from __future__ import annotations

from enum import Enum


class Domain(str, Enum):
    MATH = "math"
    PHYSICS = "physics"
    BIO = "bio"
    CODE = "code"
    FORMAL = "formal"
    SCIENCE = "science"
    OTHER = "other"


class Verdict(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    INCONCLUSIVE = "inconclusive"


class VerifierLayer(str, Enum):
    WEAK = "weak"
    EXECUTABLE = "executable"
    SCIENTIFIC = "scientific"
    FORMAL = "formal"
    META = "meta"


class VerifierComposition(str, Enum):
    AND = "and"
    OR = "or"
    WEIGHTED = "weighted"


class TrajectoryEventType(str, Enum):
    """The historical 16-value Phase 03-05 event vocabulary."""

    PROBLEM_UNDERSTOOD = "ProblemUnderstood"
    PROBLEM_DECOMPOSED = "ProblemDecomposed"
    HYPOTHESIS_CREATED = "HypothesisCreated"
    EVIDENCE_ADDED = "EvidenceAdded"
    CLAIM_VERIFIED = "ClaimVerified"
    TOOL_CALLED = "ToolCalled"
    TOOL_FAILED = "ToolFailed"
    BRANCH_FORKED = "BranchForked"
    BRANCH_PRUNED = "BranchPruned"
    VERIFIER_PASSED = "VerifierPassed"
    VERIFIER_FAILED = "VerifierFailed"
    ASSUMPTION_CHANGED = "AssumptionChanged"
    SKILL_APPLIED = "SkillApplied"
    ARTIFACT_GENERATED = "ArtifactGenerated"
    HUMAN_INTERVENED = "HumanIntervened"
    SOLUTION_PACKAGED = "SolutionPackaged"


__all__ = [
    "Domain",
    "TrajectoryEventType",
    "Verdict",
    "VerifierComposition",
    "VerifierLayer",
]
