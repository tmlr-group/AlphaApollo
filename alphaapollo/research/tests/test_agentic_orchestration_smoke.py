from alphaapollo.core.tools.agentic import AgenticQueryPlan, AgenticToolStep, SpecialistResult, synthesize_agentic_response


def test_synthesis_preserves_ordered_ok_and_skipped_summaries():
    plan = AgenticQueryPlan(
        question="How does GATA1 connect to apoptosis?",
        steps=(
            AgenticToolStep(step_id="step-001", specialist="kegg", action="lookup"),
            AgenticToolStep(step_id="step-002", specialist="graph", action="trace"),
        ),
    )
    results = (
        SpecialistResult(specialist="kegg", step_id="step-001", status="ok", summary="KEGG evidence"),
        SpecialistResult(specialist="graph", step_id="step-002", status="skipped", summary="No graph evidence"),
    )

    answer = synthesize_agentic_response(plan.question, plan, results)

    assert list(answer.specialist_summaries.items()) == [
        ("step-001:kegg", "[ok] KEGG evidence"),
        ("step-002:graph", "[skipped] No graph evidence"),
    ]
    assert "- step-001/kegg: [ok] KEGG evidence" in answer.answer
    assert "- step-002/graph: [skipped] No graph evidence" in answer.answer


def test_synthesis_reports_primitive_artifact_conflicts():
    plan = AgenticQueryPlan(question="Q")
    results = (
        SpecialistResult(
            specialist="kegg",
            step_id="step-001",
            status="ok",
            summary="first",
            artifacts={"score": 1, "shared": "A"},
        ),
        SpecialistResult(
            specialist="omics",
            step_id="step-002",
            status="ok",
            summary="second",
            artifacts={"score": 2, "shared": "A"},
        ),
    )

    answer = synthesize_agentic_response("Q", plan, results)

    assert answer.conflicts == (
        {"artifact_key": "score", "specialists": ("kegg", "omics"), "values": (1, 2)},
    )


def test_agentic_answer_to_dict_contains_public_keys():
    from alphaapollo.core.tools.agentic import AgenticAnswer

    payload = AgenticAnswer(question="q", answer="a").to_dict()

    assert set(payload) == {
        "question",
        "answer",
        "specialist_summaries",
        "evidence",
        "conflicts",
        "provenance",
        "warnings",
    }


def test_orchestrates_multi_step_question_with_kegg_graph_and_omics_steps():
    from alphaapollo.core.tools.agentic import orchestrate_biology_question

    context = {
        "genes": ["GATA1"],
        "pathways": ["hsa04210"],
        "graph_summary": {"nodes": 2},
        "deg": {"top_gene": "GATA1"},
    }

    run = orchestrate_biology_question(
        "Which KEGG pathway hubs connect GATA1 markers to apoptosis and what omics evidence supports them?",
        context=context,
    )

    assert {step.specialist for step in run.plan.steps} >= {"kegg", "graph", "omics"}


def test_orchestration_records_plan_steps_and_final_answer_events_in_order():
    from alphaapollo.core.tools.agentic import orchestrate_biology_question

    run = orchestrate_biology_question(
        "Which KEGG pathway hubs connect GATA1 markers to apoptosis and what omics evidence supports them?",
        context={"genes": ["GATA1"], "pathways": ["hsa04210"], "graph_summary": {"nodes": 2}, "deg": {"top_gene": "GATA1"}},
    )

    event_types = [event.event_type for event in run.audit_trail.events]
    assert event_types[0] == "plan_created"
    assert "step_completed" in event_types
    assert event_types[-1] == "final_answer"


def test_orchestration_returns_integrated_agentic_answer():
    from alphaapollo.core.tools.agentic import orchestrate_biology_question

    run = orchestrate_biology_question("KEGG GATA1 pathway", context={"genes": ["GATA1"], "pathways": ["hsa04210"]})

    assert "Integrated response:" in run.answer.answer
    assert "- step-001/kegg:" in run.answer.answer


def test_offline_agentic_smoke_serializes_phase_inputs_without_network():
    from alphaapollo.core.tools.agentic import orchestrate_biology_question

    context = {
        "genes": ["GATA1"],
        "pathways": ["hsa04210"],
        "graph_summary": {"nodes": 2, "edges": 1, "hub": "GATA1"},
        "deg": {"top_gene": "GATA1", "direction": "up", "adjusted_p_value": 0.01},
        "pathway_activity": {"pathway_id": "hsa04210", "activity_score": 0.75},
        "local_corpus": (
            {
                "id": "local-gata1-apoptosis",
                "title": "GATA1 apoptosis marker evidence",
                "summary": "Local offline corpus links GATA1 markers to apoptosis pathway activity.",
            },
        ),
    }

    run = orchestrate_biology_question(
        "Which KEGG pathway hubs connect GATA1 markers to apoptosis, what omics evidence supports them, and what literature evidence is available?",
        context=context,
    )

    payload = run.to_dict()
    assert payload["answer"]["answer"].splitlines()[1] == "Integrated response:"
    assert payload["audit_trail"]["final_answer"]["question"] == run.question
    assert payload["audit_trail"]["events"][0]["event_type"] == "plan_created"
    assert payload["audit_trail"]["events"][-1]["event_type"] == "final_answer"
    assert {step["specialist"] for step in payload["plan"]["steps"]} >= {"kegg", "graph", "omics", "literature"}
