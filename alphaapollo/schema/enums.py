"""Shared (str, Enum) vocabulary for the frozen HLD §3 cross-module bus.

This module is the HLD §8 dependency-graph root for enums. It defines every
domain enumeration used by the §3 data contracts as ``(str, Enum)`` subclasses
(D-04) so that each serializes to a bare JSON string and produces a string
JSON-Schema enum automatically.

Critical constraints:
  - Pure stdlib only — NO ``pydantic`` import here. ``models.py`` and ``refs.py``
    import *from* this module; keeping it dependency-free removes any circular
    import risk (PATTERNS.md "enums.py").
  - NO verl import (XCUT-02 — schema package has zero verl dependency).
  - ``trust_level`` is deliberately NOT an enum. It is a constrained ``int`` 0-4
    handled via ``Annotated[int, Field(ge=0, le=4)]`` in ``models.py`` (D-04).
  - All enums subclass ``(str, Enum)`` — never ``IntEnum``.
"""

from __future__ import annotations

from enum import Enum


class Verdict(str, Enum):
    """VerifierResult verdict (§3.4). Exactly {pass, fail, inconclusive}."""

    PASS = "pass"
    FAIL = "fail"
    INCONCLUSIVE = "inconclusive"


class Domain(str, Enum):
    """ProblemSpec domain tag (§3.2: math/physics/bio/code/...)."""

    MATH = "math"
    PHYSICS = "physics"
    BIO = "bio"
    CODE = "code"
    FORMAL = "formal"
    SCIENCE = "science"
    OTHER = "other"


class VerifierLayer(str, Enum):
    """VerifierGraph layer (§3.4, cheap -> expensive)."""

    WEAK = "weak"
    EXECUTABLE = "executable"
    SCIENTIFIC = "scientific"
    FORMAL = "formal"
    META = "meta"


class BranchStatus(str, Enum):
    """BranchState lifecycle status (§3.3)."""

    ACTIVE = "active"
    CHECKPOINTED = "checkpointed"
    PRUNED = "pruned"
    VERIFIED = "verified"
    FAILED = "failed"


class LoggingPolicy(str, Enum):
    """ComponentSpec.logging_policy (§3.1)."""

    NONE = "none"
    MINIMAL = "minimal"
    STANDARD = "standard"
    VERBOSE = "verbose"
    FULL = "full"


class ContaminationPolicy(str, Enum):
    """ComponentSpec.contamination_policy (§3.1)."""

    NONE = "none"
    FLAG = "flag"
    QUARANTINE = "quarantine"
    REJECT = "reject"


class VerifierComposition(str, Enum):
    """VerifierGraphConfig composition mode (§3.4 — AND/OR/weighted only, D-13).

    Phase 1 encodes ONLY the composition mode. Layer routing (which layer judges
    which problem) is deferred to Phase 2 (VERIFY-*) per D-13.
    """

    AND = "and"
    OR = "or"
    WEIGHTED = "weighted"


class TrajectoryEventType(str, Enum):
    """The exactly-16 §3.6 TrajectoryEvent.type values (verbatim, D-10).

    ``len(TrajectoryEventType) == 16`` is asserted by the validation suite and is
    a frozen-bus invariant. Do NOT add, rename, or remove members without review.
    """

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
