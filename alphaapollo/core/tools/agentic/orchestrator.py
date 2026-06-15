"""End-to-end deterministic agentic orchestration entry point."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .audit import create_audit_trail, finalize_audit_trail
from .dispatch import dispatch_specialists
from .models import AgenticQueryPlan, AgenticRunResult
from .planner import decompose_biology_question
from .specialists import SpecialistCallable
from .synthesis import synthesize_agentic_response

__all__ = ["orchestrate_biology_question"]


def _default_registry_for_plan(plan: AgenticQueryPlan) -> Mapping[str, SpecialistCallable] | None:
    """Return the default registry needed by the generated plan.

    Phase 5 expanded-biology specialists live in the bio package to avoid
    import-time cycles in the Phase 4 default registry. When the public
    planner emits bio_* steps, select that expanded registry automatically so
    one-call orchestration remains end-to-end wired.
    """

    if not any(step.specialist.startswith("bio_") for step in plan.steps):
        return None

    from alphaapollo.core.tools.bio import default_expanded_specialist_registry

    return default_expanded_specialist_registry()


def orchestrate_biology_question(
    question: str,
    context: Mapping[str, Any] | None = None,
    registry: Mapping[str, SpecialistCallable] | None = None,
) -> AgenticRunResult:
    """Run planning, specialist dispatch, synthesis, and audit finalization."""

    active_context: Mapping[str, Any] = context or {}
    plan = decompose_biology_question(question, context=active_context)
    audit_trail = create_audit_trail(question, plan)
    active_registry = registry if registry is not None else _default_registry_for_plan(plan)
    specialist_results, audit_trail = dispatch_specialists(
        plan,
        registry=active_registry,
        context=active_context,
        audit_trail=audit_trail,
    )
    answer = synthesize_agentic_response(question, plan, specialist_results)
    audit_trail = finalize_audit_trail(audit_trail, answer.to_dict())
    return AgenticRunResult(
        question=question,
        plan=plan,
        specialist_results=specialist_results,
        answer=answer,
        audit_trail=audit_trail,
        provenance=(*plan.provenance, "orchestrate_biology_question:v1"),
        warnings=answer.warnings,
    )
