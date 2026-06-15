"""Offline integration tests for Phase 5 biology specialists in agentic dispatch."""
from __future__ import annotations


def test_expanded_biology_registry_has_deterministic_phase5_keys() -> None:
    from alphaapollo.core.tools.bio import expanded_biology_specialist_registry

    assert list(expanded_biology_specialist_registry()) == [
        "bio_literature",
        "bio_expression",
        "bio_protein",
        "bio_target",
        "bio_drug",
    ]


def test_dispatch_bio_literature_returns_structured_evidence_artifact() -> None:
    from alphaapollo.core.tools.agentic import AgenticQueryPlan, AgenticToolStep, dispatch_specialists
    from alphaapollo.core.tools.bio import expanded_biology_specialist_registry

    plan = AgenticQueryPlan(
        question="Find PubMed evidence for EGFR resistance",
        steps=(
            AgenticToolStep(
                step_id="step-001",
                specialist="bio_literature",
                action="search_literature",
                inputs={"query": "EGFR resistance", "literature_fixture": "pubmed_egfr_resistance.json"},
            ),
        ),
    )

    results, _ = dispatch_specialists(plan, registry=expanded_biology_specialist_registry())

    assert len(results) == 1
    result = results[0]
    assert result.specialist == "bio_literature"
    assert result.status == "ok"
    assert "evidence_result" in result.artifacts
    assert result.artifacts["evidence_result"]["provider"] == "fixture"
    assert result.artifacts["evidence_result"]["records"]


def test_default_expanded_registry_appends_phase5_keys_after_phase4_defaults() -> None:
    from alphaapollo.core.tools.bio import default_expanded_specialist_registry

    assert list(default_expanded_specialist_registry()) == [
        "kegg",
        "graph",
        "omics",
        "literature",
        "bio_literature",
        "bio_expression",
        "bio_protein",
        "bio_target",
        "bio_drug",
    ]


def test_planner_routes_pubmed_geo_and_chembl_activity_to_bio_lanes() -> None:
    from alphaapollo.core.tools.agentic import decompose_biology_question

    plan = decompose_biology_question(
        "Find PubMed and GEO evidence for EGFR expression and gefitinib activity"
    )
    bio_steps = [step for step in plan.steps if step.specialist.startswith("bio_")]

    assert [step.specialist for step in bio_steps] == [
        "bio_literature",
        "bio_expression",
        "bio_drug",
    ]
    assert [step.action for step in bio_steps] == [
        "search_literature",
        "lookup_expression_dataset",
        "lookup_drug_evidence",
    ]
    assert all(step.inputs["question"] == plan.question for step in bio_steps)
    assert all(step.inputs["query"] == plan.question for step in bio_steps)
    assert all(step.inputs["genes"] == ["EGFR"] for step in bio_steps)
    assert bio_steps[-1].inputs["target"] == "EGFR"
    assert all(step.provenance == ("decompose_biology_question:bio:v1",) for step in bio_steps)
    assert [step.step_id for step in plan.steps] == [
        f"step-{index:03d}" for index in range(1, len(plan.steps) + 1)
    ]


def test_planner_routes_uniprot_and_open_targets_lung_cancer_to_bio_lanes() -> None:
    from alphaapollo.core.tools.agentic import decompose_biology_question

    plan = decompose_biology_question(
        "What UniProt protein and Open Targets disease association evidence supports EGFR in lung cancer?"
    )
    bio_steps = [step for step in plan.steps if step.specialist.startswith("bio_")]

    assert [step.specialist for step in bio_steps] == ["bio_protein", "bio_target"]
    assert [step.action for step in bio_steps] == [
        "lookup_protein",
        "lookup_target_disease_evidence",
    ]
    assert all(step.inputs["target"] == "EGFR" for step in bio_steps)
    assert bio_steps[-1].inputs["disease"] == "lung cancer"
    assert [step.step_id for step in plan.steps] == [
        f"step-{index:03d}" for index in range(1, len(plan.steps) + 1)
    ]


def test_orchestrated_expanded_biology_run_records_bio_step_completed_audit() -> None:
    from alphaapollo.core.tools.agentic import orchestrate_biology_question
    from alphaapollo.core.tools.bio import default_expanded_specialist_registry

    run = orchestrate_biology_question(
        "Find PubMed and GEO evidence for EGFR expression and gefitinib activity",
        registry=default_expanded_specialist_registry(),
    )

    payload = run.audit_trail.to_dict()
    events = payload["events"]
    completed_bio_events = [
        event
        for event in events
        if event["event_type"] == "step_completed"
        and str(event["payload"].get("specialist", "")).startswith("bio_")
    ]

    assert completed_bio_events
    assert run.answer.to_dict()["answer"]
    assert run.to_dict()["audit_trail"]["final_answer"]["answer"]


def test_public_orchestrator_auto_wires_expanded_biology_specialists() -> None:
    from alphaapollo.core.tools.agentic import orchestrate_biology_question

    run = orchestrate_biology_question(
        "Find PubMed and GEO evidence for EGFR expression and gefitinib activity"
    )

    statuses = {result.specialist: result.status for result in run.specialist_results}
    assert statuses["bio_literature"] == "ok"
    assert statuses["bio_expression"] == "ok"
    assert statuses["bio_drug"] == "ok"
    assert "unknown_specialist" not in {warning for result in run.specialist_results for warning in result.warnings}
    assert run.audit_trail.to_dict()["final_answer"]["answer"]
