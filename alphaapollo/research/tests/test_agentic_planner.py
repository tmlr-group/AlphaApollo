"""Offline regression tests for Phase 4 agentic orchestration."""
from __future__ import annotations


def test_agentic_contracts_import_from_public_root() -> None:
    from alphaapollo.core.tools.agentic import (
        AgenticAuditTrail,
        AgenticQueryPlan,
        AgenticRunResult,
        AgenticToolStep,
        AuditEvent,
    )

    assert AgenticToolStep
    assert AgenticQueryPlan
    assert AuditEvent
    assert AgenticAuditTrail
    assert AgenticRunResult


def test_tool_step_serializes_stable_public_fields() -> None:
    from alphaapollo.core.tools.agentic import AgenticToolStep

    payload = AgenticToolStep(
        step_id="step-001",
        specialist="kegg",
        action="lookup_pathway",
        inputs={"genes": ["GATA1"]},
        purpose="map genes",
    ).to_dict()

    assert list(payload) == [
        "step_id",
        "specialist",
        "action",
        "inputs",
        "depends_on",
        "purpose",
        "provenance",
        "warnings",
    ]
    assert payload["inputs"] == {"genes": ["GATA1"]}


def test_query_plan_serializes_nested_steps() -> None:
    from alphaapollo.core.tools.agentic import AgenticQueryPlan, AgenticToolStep

    step = AgenticToolStep(
        step_id="step-001",
        specialist="kegg",
        action="lookup_pathway",
        inputs={"genes": ["GATA1"]},
        purpose="map genes",
    )

    payload = AgenticQueryPlan(
        question="How does GATA1 affect apoptosis?",
        steps=(step,),
        assumptions=("offline deterministic planner",),
        warnings=(),
    ).to_dict()

    assert payload["steps"][0]["specialist"] == "kegg"
    assert payload["assumptions"] == ["offline deterministic planner"]


def test_decompose_biology_question_orders_kegg_graph_omics_steps() -> None:
    from alphaapollo.core.tools.agentic import decompose_biology_question

    plan = decompose_biology_question(
        "Which KEGG pathway hubs connect GATA1 erythroid markers to apoptosis "
        "and what omics evidence supports them?"
    )

    assert [step.specialist for step in plan.steps[:3]] == ["kegg", "graph", "omics"]
    assert plan.steps[1].depends_on == ("step-001",)
    assert plan.steps[0].inputs["genes"] == ["KEGG", "GATA1"]


def test_decompose_biology_question_adds_offline_literature_step() -> None:
    from alphaapollo.core.tools.agentic import decompose_biology_question

    plan = decompose_biology_question("Summarize literature evidence for EGFR resistance")

    literature_steps = [step for step in plan.steps if step.specialist == "literature"]
    assert literature_steps
    assert literature_steps[-1].action == "offline_literature_search"
    assert literature_steps[-1].inputs["offline"] is True


def test_decompose_biology_question_assigns_stable_unique_step_ids() -> None:
    from alphaapollo.core.tools.agentic import decompose_biology_question

    plan = decompose_biology_question(
        "Find pathway graph hubs, omics markers, and literature evidence for EGFR"
    )

    step_ids = [step.step_id for step in plan.steps]
    assert step_ids == [f"step-{index:03d}" for index in range(1, len(step_ids) + 1)]
    assert len(step_ids) == len(set(step_ids))
    assert plan.assumptions == ("offline deterministic planner", "keyword-based decomposition")
    assert plan.provenance == ("decompose_biology_question:v1",)


def test_decompose_biology_question_rejects_empty_input() -> None:
    import pytest

    from alphaapollo.core.tools.agentic import decompose_biology_question

    with pytest.raises(ValueError, match="question must be non-empty"):
        decompose_biology_question("   ")


def test_create_audit_trail_records_plan_created_event() -> None:
    from alphaapollo.core.tools.agentic import create_audit_trail, decompose_biology_question

    plan = decompose_biology_question("KEGG GATA1 pathway")
    trail = create_audit_trail(plan.question, plan)

    assert trail.question == "KEGG GATA1 pathway"
    assert trail.plan == plan
    assert len(trail.events) == 1
    assert trail.events[0].event_id == "event-001"
    assert trail.events[0].event_type == "plan_created"
    assert trail.events[0].payload["plan"]["steps"][0]["step_id"] == "step-001"


def test_record_audit_event_appends_deterministic_event_id() -> None:
    from alphaapollo.core.tools.agentic import (
        create_audit_trail,
        decompose_biology_question,
        record_audit_event,
    )

    plan = decompose_biology_question("KEGG GATA1 pathway")
    trail = create_audit_trail(plan.question, plan)
    updated = record_audit_event(
        trail, event_type="step_completed", step_id="step-001", payload={"status": "ok"}
    )

    assert [event.event_id for event in updated.events] == ["event-001", "event-002"]
    assert updated.events[-1].event_type == "step_completed"
    assert updated.events[-1].payload == {"status": "ok"}
    assert trail.events != updated.events


def test_finalize_audit_trail_records_final_answer_payload() -> None:
    from alphaapollo.core.tools.agentic import (
        create_audit_trail,
        decompose_biology_question,
        finalize_audit_trail,
    )

    plan = decompose_biology_question("KEGG GATA1 pathway")
    trail = finalize_audit_trail(create_audit_trail(plan.question, plan), {"answer": "done"})

    assert trail.final_answer["answer"] == "done"
    assert trail.events[-1].event_id == "event-002"
    assert trail.events[-1].event_type == "final_answer"
    assert trail.to_dict()["final_answer"] == {"answer": "done"}
