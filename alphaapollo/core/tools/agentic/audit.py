"""Deterministic audit trail helpers for Phase 4 agentic workflows."""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping

from .models import AgenticAuditTrail, AgenticQueryPlan, AuditEvent

__all__ = ["create_audit_trail", "record_audit_event", "finalize_audit_trail"]


def _next_event_id(trail: AgenticAuditTrail) -> str:
    """Return the next append-order ID; an empty trail starts at event-001."""

    return f"event-{len(trail.events) + 1:03d}"


def create_audit_trail(question: str, plan: AgenticQueryPlan | None = None) -> AgenticAuditTrail:
    """Create a structured audit trail and record the plan when provided."""

    trail = AgenticAuditTrail(question=question, plan=plan, provenance=("create_audit_trail:v1",))
    if plan is None:
        return trail
    return record_audit_event(
        trail,
        event_type="plan_created",
        payload={"plan": plan.to_dict()},
        provenance=("create_audit_trail:v1",),
    )


def record_audit_event(
    trail: AgenticAuditTrail,
    event_type: str,
    step_id: str | None = None,
    payload: Mapping[str, Any] | None = None,
    provenance: tuple[str, ...] = (),
) -> AgenticAuditTrail:
    """Append one deterministic event to an immutable audit trail."""

    event = AuditEvent(
        event_id=_next_event_id(trail),
        event_type=event_type,
        step_id=step_id,
        payload=dict(payload or {}),
        provenance=provenance,
    )
    return replace(trail, events=(*trail.events, event))


def finalize_audit_trail(trail: AgenticAuditTrail, final_answer: Mapping[str, Any]) -> AgenticAuditTrail:
    """Record the final answer event and store the answer payload on the trail."""

    answer_payload = dict(final_answer)
    updated = record_audit_event(trail, event_type="final_answer", payload=answer_payload)
    return replace(updated, final_answer=answer_payload)
