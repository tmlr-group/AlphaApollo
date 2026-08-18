from __future__ import annotations

import json
from typing import Any

import pytest

from alphaapollo.common.environment.bio import build_bio_tool_bridge
from alphaapollo.common.execution import ArtifactStore, ExecutionContext, ToolRequest
from alphaapollo.common.execution.tools.bio import (
    BioScientificToolExecutor,
    PathwayEnricher,
    PathwayEnrichmentProfile,
)


def _de_payload() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "kind": "differential_expression_evidence",
        "revision": "vc-de-fixture-v1",
        "data": {
            "rows": [
                {"candidate_id": "PERT_A", "gene_id": "A", "effect_size": 4.0},
                {"candidate_id": "PERT_A", "gene_id": "B", "effect_size": 3.0},
                {"candidate_id": "PERT_A", "gene_id": "C", "effect_size": 2.0},
                {"candidate_id": "PERT_A", "gene_id": "D", "effect_size": -4.0},
                {"candidate_id": "PERT_A", "gene_id": "E", "effect_size": -3.0},
                {"candidate_id": "PERT_A", "gene_id": "F", "effect_size": 0.1},
            ]
        },
    }


def _setup(tmp_path):
    store = ArtifactStore(tmp_path / "artifacts")
    differential = store.put(
        json.dumps(_de_payload()).encode(),
        type_="application/vnd.alphaapollo.bio+json",
        created_by="captured-vc-de-fixture",
    )
    differential_ref = store.ref(differential)
    profile = PathwayEnrichmentProfile(
        revision="toy-hallmark-v1",
        gene_sets={
            "HALLMARK_SIGNALING": ("A", "B", "C"),
            "HALLMARK_STRESS": ("D", "E"),
            "HALLMARK_NO_MATCH": ("X", "Y"),
        },
        universe_gene_ids=("A", "B", "C", "D", "E", "F", "X", "Y"),
        genes_per_direction=3,
    )
    executor = BioScientificToolExecutor(
        artifact_store=store,
        state_predictor=lambda **_: {},
        benchmark_validator=lambda **_: {},
        state_revision="unused-state",
        benchmark_revision="unused-benchmark",
        frozen_candidate_ids=("PERT_A",),
        granted_artifacts=(differential_ref,),
        allowed_tool_ids=("pathway_enrich",),
        pathway_enricher=PathwayEnricher(profile),
    )
    return store, differential_ref, executor, ExecutionContext(session_id="model-session")


def _body(response) -> dict[str, Any]:
    assert response.exit_code == 0, response.stderr
    return json.loads(response.stdout)


def test_pathway_enrich_is_model_callable_from_visible_artifact_id(tmp_path) -> None:
    store, differential_ref, executor, context = _setup(tmp_path)
    spec = executor.catalog.get("pathway_enrich")
    assert set(spec.parameters["properties"]) == {
        "differential_expression_artifact_id",
        "top_n",
    }
    assert spec.parameters["required"] == ("differential_expression_artifact_id",)

    bridge = build_bio_tool_bridge(executor, max_tool_calls=1)
    action = {
        "id": "model-call-1",
        "type": "function",
        "function": {
            "name": "pathway_enrich",
            "arguments": json.dumps(
                {
                    "differential_expression_artifact_id": differential_ref.id,
                    "top_n": 2,
                }
            ),
        },
    }
    dispatched = bridge.dispatch(action, context)
    assert dispatched.refusal_code is None
    assert dispatched.response is not None
    body = _body(dispatched.response)

    rows = body["result"]["rows"]
    assert [(row["pathway_id"], row["direction"]) for row in rows] == [
        ("HALLMARK_SIGNALING", "up"),
        ("HALLMARK_STRESS", "down"),
    ]
    assert all(0.0 <= row["adjusted_p_value"] <= 1.0 for row in rows)
    assert rows[0]["leading_edge_gene_ids"] == ["A", "B", "C"]
    assert body["result"]["candidate_dispositions"] == [
        {"candidate_id": "PERT_A", "status": "matched"}
    ]
    stored = json.loads(store.get(dispatched.response.artifacts[0]))
    assert stored["kind"] == "pathway_evidence"
    assert stored["revision"] == "toy-hallmark-v1"
    assert stored["provenance"]["input_artifact_ids"] == [differential_ref.id]


def test_pathway_enrich_rejects_non_de_artifact_and_hidden_arguments(tmp_path) -> None:
    store, _, executor, context = _setup(tmp_path)
    response = store.put(
        json.dumps({"kind": "state_response", "data": {"effects": {"PERT_A": 1.0}}}).encode(),
        type_="application/vnd.alphaapollo.bio+json",
        created_by="old-vc-response",
    )
    response_ref = store.ref(response)
    executor.grant_artifact(response_ref)

    wrong_kind = executor.execute(
        ToolRequest(
            call_id="wrong-kind",
            tool_id="pathway_enrich",
            arguments={"differential_expression_artifact_id": response_ref.id},
            source="test-model",
        ),
        context,
    )
    assert wrong_kind.exit_code == 2
    assert json.loads(wrong_kind.stderr)["error"]["code"] == "invalid_tool_input"

    hidden = executor.execute(
        ToolRequest(
            call_id="hidden-arg",
            tool_id="pathway_enrich",
            arguments={
                "differential_expression_artifact_id": response_ref.id,
                "gene_set_artifact_id": "/host/private.gmt",
            },
            source="test-model",
        ),
        context,
    )
    assert hidden.exit_code == 2
    assert json.loads(hidden.stderr)["error"]["code"] == "invalid_arguments"


def test_pathway_enrich_configuration_fails_before_execution(tmp_path) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    common = dict(
        artifact_store=store,
        state_predictor=lambda **_: {},
        benchmark_validator=lambda **_: {},
        state_revision="unused-state",
        benchmark_revision="unused-benchmark",
        frozen_candidate_ids=("PERT_A",),
    )
    with pytest.raises(ValueError, match="requires a task-bound"):
        BioScientificToolExecutor(**common, allowed_tool_ids=("pathway_enrich",))

    profile = PathwayEnrichmentProfile(
        revision="profile-v1",
        gene_sets={"P": ("A",)},
        universe_gene_ids=("A", "B"),
    )
    with pytest.raises(ValueError, match="not allowed"):
        BioScientificToolExecutor(
            **common,
            allowed_tool_ids=("artifact_get",),
            pathway_enricher=PathwayEnricher(profile),
        )


def test_pathway_profile_rejects_genes_outside_task_universe() -> None:
    with pytest.raises(ValueError, match="outside the task universe"):
        PathwayEnrichmentProfile(
            revision="invalid-profile-v1",
            gene_sets={"P": ("A", "UNKNOWN")},
            universe_gene_ids=("A", "B"),
        )
