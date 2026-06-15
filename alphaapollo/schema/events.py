"""Lifecycle event-registry skeleton for the §5.6-5.8 ProblemSession lifecycle.

This module freezes three frozen-bus contracts (Phase 1 scope, D-09 — the
registry + return-type contract + emission table only; live ``emit()`` wiring
into a propose/verify/revise loop is deferred to Phase 3, LIFECYCLE-01):

  1. ``LifecycleEvent`` — a ``(str, Enum)`` containing EVERY HLD §5.7 lifecycle
     event name, verbatim (OQ-3). The ``tool_exec_start`` / ``tool_exec_update``
     / ``tool_exec_end`` compound table row is expanded to its 3 distinct
     members, so ``len(LifecycleEvent) == 43`` (41 rendered §5.7 rows + 2 from
     that expansion).
  2. The §5.8 handler-effect return-type sentinels ``Veto`` / ``Patch`` /
     ``Override`` (D-09). No live dispatch behavior — they freeze the return
     contract so Phase 3 builds against a stable surface.
  3. ``LIFECYCLE_EMITS_TRAJECTORY`` — a declarative, static lifecycle ->
     ``TrajectoryEventType | None`` map encoding the §5.7 "Emits TrajectoryEvent"
     column (D-10), so Phase 3 reads the table instead of re-deriving it.

Plus the instance ``EventRegistry`` (D-08).

Critical constraints:
  - Imports ONLY from ``alphaapollo.schema.enums`` (for ``TrajectoryEventType``).
    NOT ``models``, NOT ``refs``, and ZERO upstream-trainer dependency. This
    preserves the circular-import-safe direction
    enums -> refs -> models -> events -> __init__ (XCUT-02).
  - The §5.7 name set + count is pinned by a snapshot test (D-10/OQ-3); a
    missing/extra event fails the gate (T-03-01).
"""

from __future__ import annotations

import logging
from collections import defaultdict
from enum import Enum
from typing import Any, Callable, Optional, Union

from alphaapollo.schema.enums import TrajectoryEventType

logger = logging.getLogger(__name__)


# --- §5.8 handler-effect return-type sentinels (D-09, frozen now) ------------
# These freeze the §5.8 return-value contract: a handler returns None (observe),
# a Veto (cancel/block/skip), a Patch (mutate named payload fields), or an
# Override (replace the payload wholesale). Phase 1 ships the TYPES only; the
# dispatch loop that interprets them is Phase 3 (LIFECYCLE-01, D-09).


class Veto:
    """Handler effect: cancel / block / skip the proposed action (§5.8).

    Only valid for events whose §5.7 Handler column allows ``veto``. Carries an
    optional human-readable ``reason`` for provenance/replay.
    """

    def __init__(self, reason: str | None = None) -> None:
        self.reason = reason

    def __repr__(self) -> str:
        return f"Veto(reason={self.reason!r})"


class Patch:
    """Handler effect: mutate named payload fields (§5.8).

    ``updates`` holds the mutated named fields; per §5.8 patches compose across
    handlers (last-writer-wins per field).
    """

    def __init__(self, **updates: Any) -> None:
        self.updates: dict[str, Any] = dict(updates)

    def __repr__(self) -> str:
        return f"Patch(updates={self.updates!r})"


class Override:
    """Handler effect: replace the payload wholesale (§5.8).

    Only valid for ``model_route`` / ``before_model_request`` / ``registry_discover``
    per §5.8. ``replacement`` is the wholesale replacement value.
    """

    def __init__(self, replacement: Any) -> None:
        self.replacement = replacement

    def __repr__(self) -> str:
        return f"Override(replacement={self.replacement!r})"


# --- §5.7 lifecycle event names (verbatim, OQ-3) -----------------------------
class LifecycleEvent(str, Enum):
    """Every HLD §5.7 lifecycle event name (verbatim, OQ-3).

    Member count == 43: the 41 rendered §5.7 table rows, with the compound
    ``tool_exec_start`` / ``tool_exec_update`` / ``tool_exec_end`` row expanded
    to its 3 distinct events (+2). The snapshot test (``test_emission_map``)
    pins this exact set + count; do NOT add, rename, or drop members without
    review (frozen bus, T-03-01).
    """

    # Session & checkpoint events (§5.7) -- 6
    SESSION_OPEN = "session_open"
    SESSION_CHECKPOINT = "session_checkpoint"
    SESSION_BEFORE_FORK = "session_before_fork"
    SESSION_BEFORE_ROLLBACK = "session_before_rollback"
    SESSION_ROLLBACK = "session_rollback"
    SESSION_CLOSE = "session_close"

    # Discovery events (§5.7) -- 1
    REGISTRY_DISCOVER = "registry_discover"

    # Run & schedule events (§5.7) -- 3
    RUN_START = "run_start"
    SCHEDULE_TICK = "schedule_tick"
    RUN_END = "run_end"

    # Branch events (§5.7) -- 6
    BRANCH_CREATE = "branch_create"
    BRANCH_BEFORE_STEP = "branch_before_step"
    BRANCH_STEP_END = "branch_step_end"
    BRANCH_FORK = "branch_fork"
    BRANCH_PRUNE = "branch_prune"
    BRANCH_PROMOTE = "branch_promote"

    # Propose & model events (§5.7) -- 6
    MEMORY_RETRIEVE = "memory_retrieve"
    PROPOSE_START = "propose_start"
    MODEL_ROUTE = "model_route"
    BEFORE_MODEL_REQUEST = "before_model_request"
    AFTER_MODEL_RESPONSE = "after_model_response"
    PROPOSE_END = "propose_end"

    # Tool events (§5.7) -- 5 (compound exec row expanded to 3 distinct events)
    TOOL_BEFORE = "tool_before"
    TOOL_EXEC_START = "tool_exec_start"
    TOOL_EXEC_UPDATE = "tool_exec_update"
    TOOL_EXEC_END = "tool_exec_end"
    TOOL_RESULT = "tool_result"

    # Verify events (§5.7) -- 5
    VERIFY_START = "verify_start"
    BEFORE_VERIFIER = "before_verifier"
    VERIFIER_RESULT = "verifier_result"
    TRUST_PROMOTE = "trust_promote"
    VERIFY_END = "verify_end"

    # Revise events (§5.7) -- 3
    REVISE_START = "revise_start"
    REVISE_PLAN = "revise_plan"
    REVISE_END = "revise_end"

    # Budget events (§5.7) -- 3
    BUDGET_CHARGE = "budget_charge"
    BUDGET_THRESHOLD = "budget_threshold"
    BUDGET_EXHAUSTED = "budget_exhausted"

    # Memory, steering & solution events (§5.7) -- 5
    MEMORY_WRITE = "memory_write"
    STEER_REQUEST = "steer_request"
    STEER_APPLY = "steer_apply"
    SOLUTION_BUILD = "solution_build"
    SOLUTION_FINALIZE = "solution_finalize"


# --- §5.7 "Emits TrajectoryEvent" column (declarative, static, D-10) ---------
# Every LifecycleEvent maps to the TrajectoryEventType it emits into the
# TrajectoryStore, or None when the §5.7 "Emits TrajectoryEvent" column is "—".
# For rows whose column lists several possible emissions, the representative
# documented mapping is chosen here and the alternatives are noted inline; the
# live (runtime-conditional) selection is Phase 3's concern (D-10):
#   - tool_result -> ToolCalled / ToolFailed (representative: ToolCalled)
#   - verifier_result -> VerifierPassed / VerifierFailed / ClaimVerified
#     (representative: VerifierPassed)
# Per §5.7, SkillApplied is emitted by propose_start / revise_plan when a Skill
# is invoked; it is NOT a separate lifecycle event, so those rows keep their
# documented primary emission (None / AssumptionChanged) here.
LIFECYCLE_EMITS_TRAJECTORY: dict[LifecycleEvent, TrajectoryEventType | None] = {
    # Session & checkpoint
    LifecycleEvent.SESSION_OPEN: None,
    LifecycleEvent.SESSION_CHECKPOINT: None,
    LifecycleEvent.SESSION_BEFORE_FORK: None,
    LifecycleEvent.SESSION_BEFORE_ROLLBACK: None,
    LifecycleEvent.SESSION_ROLLBACK: None,
    LifecycleEvent.SESSION_CLOSE: TrajectoryEventType.SOLUTION_PACKAGED,  # "if finalized"
    # Discovery
    LifecycleEvent.REGISTRY_DISCOVER: None,
    # Run & schedule
    LifecycleEvent.RUN_START: TrajectoryEventType.PROBLEM_UNDERSTOOD,
    LifecycleEvent.SCHEDULE_TICK: None,
    LifecycleEvent.RUN_END: None,
    # Branch
    LifecycleEvent.BRANCH_CREATE: TrajectoryEventType.PROBLEM_DECOMPOSED,  # "on split"
    LifecycleEvent.BRANCH_BEFORE_STEP: None,
    LifecycleEvent.BRANCH_STEP_END: None,
    LifecycleEvent.BRANCH_FORK: TrajectoryEventType.BRANCH_FORKED,
    LifecycleEvent.BRANCH_PRUNE: TrajectoryEventType.BRANCH_PRUNED,
    LifecycleEvent.BRANCH_PROMOTE: None,
    # Propose & model
    LifecycleEvent.MEMORY_RETRIEVE: TrajectoryEventType.EVIDENCE_ADDED,
    LifecycleEvent.PROPOSE_START: None,  # SkillApplied emitted here when a Skill is invoked (§5.7 note)
    LifecycleEvent.MODEL_ROUTE: None,
    LifecycleEvent.BEFORE_MODEL_REQUEST: None,
    LifecycleEvent.AFTER_MODEL_RESPONSE: None,
    LifecycleEvent.PROPOSE_END: TrajectoryEventType.HYPOTHESIS_CREATED,  # "optional"
    # Tool (the compound exec sub-events observe-only; only tool_result emits)
    LifecycleEvent.TOOL_BEFORE: None,
    LifecycleEvent.TOOL_EXEC_START: None,
    LifecycleEvent.TOOL_EXEC_UPDATE: None,
    LifecycleEvent.TOOL_EXEC_END: None,
    LifecycleEvent.TOOL_RESULT: TrajectoryEventType.TOOL_CALLED,  # alt: ToolFailed (runtime-conditional)
    # Verify
    LifecycleEvent.VERIFY_START: None,
    LifecycleEvent.BEFORE_VERIFIER: None,
    LifecycleEvent.VERIFIER_RESULT: TrajectoryEventType.VERIFIER_PASSED,  # alt: VerifierFailed / ClaimVerified
    LifecycleEvent.TRUST_PROMOTE: None,
    LifecycleEvent.VERIFY_END: TrajectoryEventType.ARTIFACT_GENERATED,  # witness
    # Revise
    LifecycleEvent.REVISE_START: None,
    LifecycleEvent.REVISE_PLAN: TrajectoryEventType.ASSUMPTION_CHANGED,  # "optional"; SkillApplied note (§5.7)
    LifecycleEvent.REVISE_END: None,
    # Budget
    LifecycleEvent.BUDGET_CHARGE: None,
    LifecycleEvent.BUDGET_THRESHOLD: None,
    LifecycleEvent.BUDGET_EXHAUSTED: None,
    # Memory, steering & solution
    LifecycleEvent.MEMORY_WRITE: None,
    LifecycleEvent.STEER_REQUEST: None,
    LifecycleEvent.STEER_APPLY: TrajectoryEventType.HUMAN_INTERVENED,
    LifecycleEvent.SOLUTION_BUILD: None,
    LifecycleEvent.SOLUTION_FINALIZE: TrajectoryEventType.SOLUTION_PACKAGED,
}


# --- Instance registry (D-08) ------------------------------------------------
# Handler signature is (event, ctx) -> None | Veto | Patch | Override. Phase 1
# only stores + returns handlers in order; it does NOT invoke them (no live
# emit(), D-09). ctx is Any until Phase 3 firms up the SessionContext type.
HandlerFn = Callable[["LifecycleEvent", Any], "Optional[Union[Veto, Patch, Override]]"]


class EventRegistry:
    """Per-session lifecycle event registry (D-08).

    DIVERGENCE FROM THE HOUSE IDIOM (documented per CONTEXT.md D-08): the
    established alphaapollo pattern is a *global* import-side-effect registry —
    the ``@register_adv_est("codapo")`` decorator in
    ``alphaapollo/trainer/codapo.py`` populates a module-level dict. This class
    DELIBERATELY diverges to an *instance* registry (no module-global mutable
    state). Rationale:
      - session isolation: parallel ProblemSessions each own a private registry;
      - deterministic replay (XCUT-04): a replayed session builds a fresh
        instance instead of inheriting global state;
      - test teardown: no cross-test pollution without monkeypatching.
    A ``@hook`` convenience decorator may later bind to an explicit instance, but
    the registry instance is the source of truth.

    Phase 1 scope (D-09): ``register`` / ``handlers_for`` only. Live dispatch
    (``emit()`` interpreting Veto/Patch/Override against a real loop) is Phase 3.
    """

    def __init__(self) -> None:
        self._handlers: dict[LifecycleEvent, list[HandlerFn]] = defaultdict(list)

    def register(self, event: LifecycleEvent, handler: HandlerFn) -> None:
        """Append ``handler`` for ``event`` (registration order preserved).

        Raises ``ValueError`` (fail loud, CONVENTIONS.md) if ``event`` is not a
        ``LifecycleEvent`` member — an unknown event name is a programming error,
        never a silent no-op.
        """
        if not isinstance(event, LifecycleEvent):
            raise ValueError(f"Unknown LifecycleEvent: {event!r}")
        self._handlers[event].append(handler)

    def handlers_for(self, event: LifecycleEvent) -> list[HandlerFn]:
        """Return registered handlers for ``event`` in registration order.

        Returns an empty list for an event with no handlers (a fresh copy each
        call, so callers cannot mutate the registry's internal list).
        """
        return list(self._handlers[event])
