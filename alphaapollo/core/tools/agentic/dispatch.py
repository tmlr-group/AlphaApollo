"""Deterministic specialist dispatch for Phase 4 agentic query plans."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .audit import record_audit_event
from .models import AgenticAuditTrail, AgenticQueryPlan, SpecialistResult
from .specialists import SpecialistCallable, default_specialist_registry

__all__ = ["dispatch_specialists"]


def _unknown_specialist_result(specialist: str, step_id: str) -> SpecialistResult:
    return SpecialistResult(
        specialist=specialist,
        step_id=step_id,
        status="error",
        summary=f"Unknown specialist {specialist!r} for {step_id}.",
        artifacts={},
        provenance=("dispatch_specialists:v1",),
        warnings=("unknown_specialist",),
    )


def dispatch_specialists(
    plan: AgenticQueryPlan,
    registry: Mapping[str, SpecialistCallable] | None = None,
    context: Mapping[str, Any] | None = None,
    audit_trail: AgenticAuditTrail | None = None,
) -> tuple[tuple[SpecialistResult, ...], AgenticAuditTrail | None]:
    """Execute plan steps through local specialists while preserving audit order."""

    active_registry = default_specialist_registry() if registry is None else registry
    active_context: Mapping[str, Any] = {} if context is None else context
    results: list[SpecialistResult] = []
    updated_trail = audit_trail

    for step in plan.steps:
        specialist = active_registry.get(step.specialist)
        if specialist is None:
            result = _unknown_specialist_result(step.specialist, step.step_id)
        else:
            result = specialist(step, active_context)
        results.append(result)

        if updated_trail is not None:
            updated_trail = record_audit_event(
                updated_trail,
                event_type="step_completed",
                step_id=step.step_id,
                payload={
                    "specialist": result.specialist,
                    "status": result.status,
                    "summary": result.summary,
                    "artifacts": result.artifacts,
                    "warnings": result.warnings,
                },
                provenance=("dispatch_specialists:v1",),
            )

    return tuple(results), updated_trail
