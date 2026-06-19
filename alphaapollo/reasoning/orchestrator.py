"""Orchestrator — the live lifecycle ``emit()`` dispatcher (LIFECYCLE-01, D-14).

Phase 1 (``alphaapollo/schema/events.py``) froze three contracts but never
*invoked* them: the ``LIFECYCLE_EMITS_TRAJECTORY`` §5.7 emission map, the §5.8
handler-effect sentinels (``Veto`` / ``Patch`` / ``Override``), and the instance
``EventRegistry``. This module builds the live dispatcher that interprets that
static surface — it is the Phase-3 deliverable that turns the lifecycle bus on.

Responsibilities (a THIN driver, kept separate from the pure loop so Phase-4's
``RunManager`` reuses this exact hook seam):

  (a) **Static-map lookup → construct → append.** ``emit(event, ctx)`` looks up
      ``LIFECYCLE_EMITS_TRAJECTORY[event]``; an observe-only (``None``) row
      appends NOTHING, any other row constructs a :class:`TrajectoryEvent` of the
      resolved type and ``append``s it to the injected :class:`TrajectoryStore`.

  (b) **Runtime-conditional type resolution (TRAJ-02).** The two §5.7 rows whose
      emission depends on the live record are resolved here from the AUTHORITATIVE
      record (never a caller-supplied type string — T-03-04-01):
        - ``TOOL_RESULT`` → ``TOOL_CALLED`` (``ToolCallRecord.exit_code == 0``)
          vs ``TOOL_FAILED`` (nonzero).
        - ``VERIFIER_RESULT`` → ``VERIFIER_FAILED`` (verdict FAIL),
          ``CLAIM_VERIFIED`` (a verified formal claim — PASS at trust >= 3 on the
          formal layer, the documented rule), else ``VERIFIER_PASSED``.

  (c) **§5.8 handler dispatch.** Before constructing the event, ``emit`` runs the
      registered handlers for the event in REGISTRATION ORDER and interprets each
      return per §5.8. Effect precedence on the emission is
      ``Veto > Override > Patch > observe``:
        - ``Veto`` short-circuits the WHOLE emission (no TrajectoryEvent, later
          handlers do not run) — §5.8 "the first Veto short-circuits the rest".
        - ``Override`` replaces the working payload wholesale (last-writer-wins).
        - ``Patch`` merges ``.updates`` into the working payload (last-writer-wins
          per field, patches compose).
        - ``None`` is observe-only (no effect).

  (d) **Single payload choke point (D-07 + D-15).** Every appended payload is
      routed through :meth:`TrajectoryStore.stamp_payload`, which stamps
      ``contamination_flags`` + a conservative ``training_eligibility`` (D-07) AND
      strips ground truth (``gold`` / ``expected``) recursively (D-15). The
      orchestrator NEVER appends a raw, unstamped payload (T-03-04-04).

Constraints (the Phase-3 house contract): ``from __future__ import annotations``
first; ``%``-style lazy logging; custom exception ends in ``Error``; fail loud on
a bad invariant; ZERO field added to any frozen ``alphaapollo/schema/`` contract
(``extra="forbid"``); NO verl import (XCUT-02). The registry is an injected
*instance* (NOT a module-global) — session isolation + deterministic replay +
clean test teardown (preserving the ``events.py`` D-08 rationale).
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Any

from alphaapollo.schema.enums import TrajectoryEventType, Verdict, VerifierLayer
from alphaapollo.schema.events import (
    LIFECYCLE_EMITS_TRAJECTORY,
    EventRegistry,
    HandlerFn,
    LifecycleEvent,
    Override,
    Patch,
    Veto,
)
from alphaapollo.schema.models import TrajectoryEvent
from alphaapollo.schema.refs import ProvenanceRef
from alphaapollo.trajectory.store import TrajectoryStore

logger = logging.getLogger(__name__)

# The trust bar at/above which a formal-layer PASS is recorded as a VERIFIED
# CLAIM rather than a plain VerifierPassed (§5.8 ClaimVerified). Formal/SMT
# (trust 3+) is the layer that produces a machine-checked claim; weaker/executable
# passes (trust < 3) record VerifierPassed. Kept local — this is the orchestrator's
# documented runtime-conditional rule, not a frozen-contract constant.
_CLAIM_TRUST_BAR = 3

# §5.6 per-step lifecycle ORDER (the single source of truth the loop iterates so
# LIFECYCLE-01 conformance is structural, not ad-hoc). Transcribed verbatim from
# HLD §5.6: branch_before_step → propose_* → tool_* → verify_*/verifier_result →
# revise_* → budget_charge → branch_step_end, then the finalize tail
# solution_build → solution_finalize. The loop (03-06) iterates THIS constant; the
# §5.6-ordering conformance test (03-06) asserts emit() in this sequence yields a
# §5.6-consistent TrajectoryEvent order.
STEP_EVENT_ORDER: tuple[LifecycleEvent, ...] = (
    # --- per-step body (§5.6) ---
    LifecycleEvent.BRANCH_BEFORE_STEP,
    LifecycleEvent.PROPOSE_START,
    LifecycleEvent.TOOL_BEFORE,
    LifecycleEvent.TOOL_EXEC_START,
    LifecycleEvent.TOOL_EXEC_UPDATE,
    LifecycleEvent.TOOL_EXEC_END,
    LifecycleEvent.TOOL_RESULT,
    LifecycleEvent.PROPOSE_END,
    LifecycleEvent.VERIFY_START,
    LifecycleEvent.BEFORE_VERIFIER,
    LifecycleEvent.VERIFIER_RESULT,
    LifecycleEvent.VERIFY_END,
    LifecycleEvent.REVISE_START,
    LifecycleEvent.REVISE_PLAN,
    LifecycleEvent.REVISE_END,
    LifecycleEvent.BUDGET_CHARGE,
    LifecycleEvent.BRANCH_STEP_END,
    # --- finalize tail (§5.6) ---
    LifecycleEvent.SOLUTION_BUILD,
    LifecycleEvent.SOLUTION_FINALIZE,
)


class OrchestratorError(Exception):
    """Raised on a bad emit invariant (fail loud, never silent).

    Covers: an ``event`` that is not a :class:`LifecycleEvent` member (unknown to
    the static map), and a runtime-conditional row missing its required ``ctx``
    record (so a mis-typed event can never be silently emitted — T-03-04-01).
    """


class Orchestrator:
    """Live lifecycle dispatcher over the static §5.7 map + §5.8 handler effects.

    Keyword-only injected deps (mirrors ``VerifierGraph.__init__``)::

        orch = Orchestrator(store=traj_store, session_id="sess-1")
        orch.register(LifecycleEvent.TOOL_BEFORE, my_handler)   # hook seam (D-14)
        orch.emit(LifecycleEvent.TOOL_RESULT, {"tool_record": rec})

    ``registry`` defaults to a fresh :class:`EventRegistry` instance (NOT a
    module-global) — session isolation + deterministic replay + clean test
    teardown (the events.py D-08 rationale).
    """

    def __init__(
        self,
        *,
        store: TrajectoryStore,
        session_id: str,
        registry: EventRegistry | None = None,
    ) -> None:
        self._store = store
        self._session_id = session_id
        self._registry = registry if registry is not None else EventRegistry()

    # -- hook seam (D-14) ---------------------------------------------------
    def register(self, event: LifecycleEvent, handler: HandlerFn) -> None:
        """Register ``handler`` for ``event`` (delegates to the injected registry).

        The loop/tests wire lifecycle hooks through the orchestrator (the single
        loop-hooks seam, D-14) rather than touching the registry directly.
        """
        self._registry.register(event, handler)

    # -- the live dispatcher (LIFECYCLE-01) ---------------------------------
    def emit(self, event: LifecycleEvent, ctx: dict[str, Any]) -> None:
        """Run handlers, resolve the mapped type, stamp the payload, and append.

        Steps (per §5.6/§5.7/§5.8):

          1. Validate ``event`` is a known :class:`LifecycleEvent` (fail loud).
          2. Run the registered handlers in registration order, applying the §5.8
             effects to a working payload: ``Veto`` cancels the whole emission
             (short-circuits later handlers), ``Override`` replaces the payload
             wholesale, ``Patch`` merges (last-writer-wins), ``None`` observes.
          3. Look up ``LIFECYCLE_EMITS_TRAJECTORY[event]``; if ``None`` (observe-
             only row), append NOTHING.
          4. Resolve the concrete :class:`TrajectoryEventType` (runtime-conditional
             for ``TOOL_RESULT`` / ``VERIFIER_RESULT``, TRAJ-02).
          5. Stamp the working payload via :meth:`TrajectoryStore.stamp_payload`
             (D-07 + D-15) — the single choke point; never append raw.
          6. Construct + ``append`` the :class:`TrajectoryEvent`.
        """
        if not isinstance(event, LifecycleEvent):
            raise OrchestratorError(f"Unknown LifecycleEvent: {event!r}")

        # Working payload that handler effects mutate (a copy, so the caller's dict
        # is never altered by Patch/Override).
        working_payload: dict[str, Any] = dict(ctx.get("payload", {}))

        # --- §5.8 handler dispatch in registration order -------------------
        for handler in self._registry.handlers_for(event):
            effect = handler(event, ctx)
            if effect is None:
                continue  # observe-only
            if isinstance(effect, Veto):
                logger.debug(
                    "Orchestrator: emission of %s vetoed (reason=%r)",
                    event.value,
                    effect.reason,
                )
                return  # cancel the WHOLE emission; later handlers do not run
            if isinstance(effect, Override):
                # Wholesale replacement; last-writer-wins.
                working_payload = (
                    dict(effect.replacement)
                    if isinstance(effect.replacement, dict)
                    else {"override": effect.replacement}
                )
            elif isinstance(effect, Patch):
                # Merge named fields; last-writer-wins per field (patches compose).
                working_payload.update(effect.updates)
            else:  # pragma: no cover - defensive; handlers must return the sentinels
                raise OrchestratorError(
                    f"handler for {event.value} returned an unsupported effect: "
                    f"{type(effect).__name__}"
                )

        # --- static-map lookup --------------------------------------------
        mapped = LIFECYCLE_EMITS_TRAJECTORY[event]
        if mapped is None:
            logger.debug("Orchestrator: %s is observe-only; nothing appended", event.value)
            return

        resolved = self._resolve_type(event, mapped, ctx)

        # --- single payload choke point (D-07 + D-15) ---------------------
        stamped = self._store.stamp_payload(
            working_payload,
            source_flags=ctx.get("contamination_flags", []),
            training_eligible=ctx.get("training_eligible", False),
        )

        trajectory_event = TrajectoryEvent(
            type=resolved,
            event_id=uuid.uuid4().hex,
            session_id=self._session_id,
            branch_id=ctx.get("branch_id"),
            timestamp=datetime.now(timezone.utc),
            payload=stamped,
            cost_delta=ctx.get("cost_delta", None) or {},
            provenance=ProvenanceRef(id=f"emit:{event.value}"),
        )
        self._store.append(trajectory_event)
        logger.debug(
            "Orchestrator: emitted %s -> %s (event_id=%s)",
            event.value,
            resolved.value,
            trajectory_event.event_id,
        )

    # -- runtime-conditional type resolution (TRAJ-02, T-03-04-01) ----------
    def _resolve_type(
        self,
        event: LifecycleEvent,
        mapped: TrajectoryEventType,
        ctx: dict[str, Any],
    ) -> TrajectoryEventType:
        """Resolve the concrete TrajectoryEventType from the live record.

        Only ``TOOL_RESULT`` and ``VERIFIER_RESULT`` are runtime-conditional; every
        other event uses ``mapped`` directly. The decision is read from the
        AUTHORITATIVE record in ``ctx`` (``ToolCallRecord.exit_code`` /
        ``VerifierResult.verdict``+``trust_level``+``layer``), never a caller type
        string — a missing required record fails loud (T-03-04-01).
        """
        if event is LifecycleEvent.TOOL_RESULT:
            record = ctx.get("tool_record")
            if record is None:
                raise OrchestratorError(
                    "TOOL_RESULT emit requires ctx['tool_record'] (a ToolCallRecord)"
                )
            return (
                TrajectoryEventType.TOOL_CALLED
                if record.exit_code == 0
                else TrajectoryEventType.TOOL_FAILED
            )

        if event is LifecycleEvent.VERIFIER_RESULT:
            result = ctx.get("verifier_result")
            if result is None:
                raise OrchestratorError(
                    "VERIFIER_RESULT emit requires ctx['verifier_result'] "
                    "(a VerifierResult)"
                )
            if result.verdict is Verdict.FAIL:
                return TrajectoryEventType.VERIFIER_FAILED
            # A PASS: a machine-checked formal claim (formal layer, trust >= 3) is a
            # verified CLAIM; any other PASS is a plain VerifierPassed.
            if (
                result.verdict is Verdict.PASS
                and result.layer is VerifierLayer.FORMAL
                and result.trust_level >= _CLAIM_TRUST_BAR
            ):
                return TrajectoryEventType.CLAIM_VERIFIED
            return TrajectoryEventType.VERIFIER_PASSED

        return mapped
