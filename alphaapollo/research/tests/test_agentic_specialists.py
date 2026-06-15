"""Offline regression tests for Phase 4 specialist dispatch."""
from __future__ import annotations


def test_default_specialist_registry_has_expected_lanes() -> None:
    from alphaapollo.core.tools.agentic import default_specialist_registry

    assert set(default_specialist_registry()) == {"kegg", "graph", "omics", "literature"}


def test_literature_specialist_matches_local_corpus() -> None:
    from alphaapollo.core.tools.agentic import AgenticToolStep, default_specialist_registry

    step = AgenticToolStep(
        step_id="step-001",
        specialist="literature",
        action="offline_literature_search",
        inputs={
            "question": "EGFR resistance",
            "local_corpus": [
                {
                    "id": "paper-1",
                    "title": "EGFR resistance",
                    "summary": "EGFR bypass signaling",
                }
            ],
        },
    )

    result = default_specialist_registry()["literature"](step, {})

    assert result.status == "ok"
    assert "paper-1" in result.summary
    assert result.artifacts["matches"][0]["id"] == "paper-1"


def test_literature_specialist_warns_when_no_local_corpus() -> None:
    from alphaapollo.core.tools.agentic import AgenticToolStep, default_specialist_registry

    step = AgenticToolStep(
        step_id="step-001",
        specialist="literature",
        action="offline_literature_search",
        inputs={"question": "EGFR resistance"},
    )

    result = default_specialist_registry()["literature"](step, {})

    assert result.status == "skipped"
    assert result.warnings == ("offline_literature_no_corpus",)


def test_dispatch_specialists_returns_results_in_plan_order() -> None:
    from alphaapollo.core.tools.agentic import AgenticQueryPlan, AgenticToolStep, dispatch_specialists

    plan = AgenticQueryPlan(
        question="offline specialist dispatch",
        steps=(
            AgenticToolStep(step_id="step-001", specialist="kegg", action="lookup", inputs={"genes": ["EGFR"]}),
            AgenticToolStep(
                step_id="step-002",
                specialist="graph",
                action="trace",
                inputs={"hub_scores": [{"node_id": "EGFR", "rank": 1}]},
            ),
            AgenticToolStep(
                step_id="step-003",
                specialist="omics",
                action="analyze",
                inputs={"deg": [{"gene": "EGFR", "logfc": 2.0}]},
            ),
            AgenticToolStep(
                step_id="step-004",
                specialist="literature",
                action="offline_literature_search",
                inputs={
                    "question": "EGFR resistance",
                    "genes": ["EGFR"],
                    "local_corpus": [{"id": "paper-1", "title": "EGFR resistance"}],
                },
            ),
        ),
    )

    results, trail = dispatch_specialists(plan)

    assert [result.specialist for result in results] == ["kegg", "graph", "omics", "literature"]
    assert [result.step_id for result in results] == ["step-001", "step-002", "step-003", "step-004"]
    assert trail is None


def test_dispatch_specialists_returns_error_for_unknown_specialist() -> None:
    from alphaapollo.core.tools.agentic import AgenticQueryPlan, AgenticToolStep, dispatch_specialists

    plan = AgenticQueryPlan(
        question="unknown",
        steps=(AgenticToolStep(step_id="step-001", specialist="unknown", action="x"),),
    )

    results, _ = dispatch_specialists(plan)

    assert results[0].status == "error"
    assert results[0].warnings == ("unknown_specialist",)


def test_dispatch_specialists_records_step_completed_events() -> None:
    from alphaapollo.core.tools.agentic import (
        AgenticQueryPlan,
        AgenticToolStep,
        create_audit_trail,
        dispatch_specialists,
    )

    plan = AgenticQueryPlan(
        question="audit",
        steps=(
            AgenticToolStep(step_id="step-001", specialist="kegg", action="lookup", inputs={"genes": ["EGFR"]}),
            AgenticToolStep(
                step_id="step-002",
                specialist="literature",
                action="offline_literature_search",
                inputs={"question": "EGFR resistance"},
            ),
        ),
    )
    trail = create_audit_trail(plan.question, plan)

    results, updated_trail = dispatch_specialists(plan, audit_trail=trail)

    assert len(results) == 2
    assert updated_trail is not None
    step_events = [event for event in updated_trail.events if event.event_type == "step_completed"]
    assert len(step_events) == 2
    assert step_events[0].payload["specialist"] == "kegg"
    assert step_events[0].payload["status"] == "ok"
    assert "summary" in step_events[0].payload
