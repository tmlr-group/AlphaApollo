"""HLD §3 enum definitions for the frozen schema bus.

All enums are ``str`` mixins so they round-trip through JSON without a custom
encoder (Pydantic v2 serialises them as plain strings).
"""

from __future__ import annotations

from enum import Enum


class Domain(str, Enum):
    """Problem domain (§3.2 ProblemSpec.domain)."""

    MATH = "math"
    FORMAL = "formal"
    CODING = "coding"
    SCIENCE = "science"
    BIOLOGY = "biology"


class BranchStatus(str, Enum):
    """Execution status of a BranchState (§3.3)."""

    ACTIVE = "active"
    SUSPENDED = "suspended"
    COMPLETED = "completed"
    FAILED = "failed"
    PRUNED = "pruned"


class Verdict(str, Enum):
    """Verifier verdict (§3.4 VerifierResult.verdict)."""

    PASS = "pass"
    FAIL = "fail"
    PARTIAL = "partial"
    UNKNOWN = "unknown"


class VerifierLayer(str, Enum):
    """Verifier trust layer (§3.4, D-04)."""

    WEAK = "weak"
    STRONG = "strong"
    ORACLE = "oracle"


class VerifierComposition(str, Enum):
    """How multiple verifier results are composed (§3.4 VerifierGraphConfig)."""

    AND = "and"
    OR = "or"
    MAJORITY = "majority"
    WEIGHTED = "weighted"


class LoggingPolicy(str, Enum):
    """Logging verbosity policy for ComponentSpec (§3.1)."""

    STANDARD = "standard"
    VERBOSE = "verbose"
    SILENT = "silent"


class ContaminationPolicy(str, Enum):
    """Contamination-handling policy for ComponentSpec (§3.1)."""

    NONE = "none"
    QUARANTINE = "quarantine"
    REJECT = "reject"


class TrajectoryEventType(str, Enum):
    """Typed trajectory event categories (§3.6 TrajectoryEvent.type, §5.7 table)."""

    PROBLEM_UNDERSTOOD = "problem_understood"
    HYPOTHESIS_CREATED = "hypothesis_created"
    PROBLEM_DECOMPOSED = "problem_decomposed"
    BRANCH_FORKED = "branch_forked"
    TOOL_CALLED = "tool_called"
    EVIDENCE_ADDED = "evidence_added"
    VERIFIER_PASSED = "verifier_passed"
    ASSUMPTION_CHANGED = "assumption_changed"
    HUMAN_INTERVENED = "human_intervened"
    ARTIFACT_GENERATED = "artifact_generated"
    BRANCH_PRUNED = "branch_pruned"
    SOLUTION_PACKAGED = "solution_packaged"
