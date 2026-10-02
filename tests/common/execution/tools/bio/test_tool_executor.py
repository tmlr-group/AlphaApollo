from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.common.environment.bio import build_bio_tool_bridge
from alphaapollo.common.execution import ArtifactStore, ExecutionContext, ToolRequest
from alphaapollo.common.execution.tools.bio import (
    BIO_TOOL_IDS,
    BIO_TOOL_SPECS,
    PREDICTED_CELLS_ARTIFACT_TYPE,
    STATE_RESPONSE_MANIFEST_ARTIFACT_TYPE,
    BioScientificToolExecutor,
    StatePrediction,
    bio_tool_catalog,
)


class FakeState:
    def __init__(self, predicted_cells) -> None:
        self.calls: list[dict[str, Any]] = []
        self.predicted_cells = predicted_cells

    def __call__(self, **kwargs: Any) -> StatePrediction:
        self.calls.append(kwargs)
        return StatePrediction(
            data={
                "score_direction": "absolute_magnitude",
                "execution_mode": "cached_response",
                "effects": {
                    candidate: index + 0.5
                    for index, candidate in enumerate(kwargs["candidate_ids"])
                },
            },
            predicted_cells=self.predicted_cells,
        )


class FakeValidationSandbox:
    def __init__(self) -> None:
        self.rankings: list[tuple[str, ...]] = []

    def __call__(self, *, ranking: tuple[str, ...]) -> dict[str, Any]:
        self.rankings.append(ranking)
        return {
            "recall_at_budget": 0.75,
            "recall_at_fdr": 0.5,
            "evaluation_receipt_digest": "sha256:receipt",
            "sandboxed": True,
            # This resembles a hidden per-candidate answer and must be dropped.
            "labels": {"G1": True, "G2": False},
            "internal_path": "/isolated/test/labels.json",
        }


def _request(tool_id: str, arguments: dict[str, Any], index: int = 1) -> ToolRequest:
    return ToolRequest(call_id=f"call-{index}", tool_id=tool_id, arguments=arguments, source="test")


def _setup(tmp_path):
    store = ArtifactStore(tmp_path / "artifacts")
    basal = store.put(
        json.dumps({"cells": [[0.0, 1.0]]}).encode(),
        type_="application/json",
        created_by="fixture",
    )
    basal_ref = store.ref(basal)
    predicted_cells = store.ref(
        store.put(
            b"constructed-h5ad-fixture",
            type_=PREDICTED_CELLS_ARTIFACT_TYPE,
            created_by="fixture",
        )
    )
    state = FakeState(predicted_cells)
    validator = FakeValidationSandbox()
    executor = BioScientificToolExecutor(
        artifact_store=store,
        state_predictor=state,
        benchmark_validator=validator,
        state_revision="state@frozen",
        benchmark_revision="perturbhd@frozen",
        state_basal_artifact=basal_ref,
        frozen_candidate_ids=("G1", "G2"),
    )
    context = ExecutionContext(session_id="bio-run")
    return store, basal_ref, state, validator, executor, context


def _stdout(response) -> dict[str, Any]:
    assert response.exit_code == 0, response.stderr
    return json.loads(response.stdout)


def test_specs_are_strict_apollo_bio_catalog_without_test_evaluator() -> None:
    assert tuple(spec.tool_id for spec in BIO_TOOL_SPECS) == BIO_TOOL_IDS
    assert all(spec.source == "apollo-bio" for spec in BIO_TOOL_SPECS)
    assert all(spec.parameters["additionalProperties"] is False for spec in BIO_TOOL_SPECS)
    assert {spec.tool_id for spec in bio_tool_catalog().list_specs()} == set(BIO_TOOL_IDS)
    assert all("test" not in spec.tool_id for spec in BIO_TOOL_SPECS)
    serialized_schemas = repr([spec.parameters for spec in BIO_TOOL_SPECS])
    assert all(
        f'"{keyword}"' not in serialized_schemas for keyword in ("default", "minLength", "title")
    )


@pytest.mark.parametrize("question", [None, "Does the boundary change under another seed?", "   "])
def test_state_question_is_recorded_and_validated_before_inference(tmp_path, question):
    store, _, state, _, executor, context = _setup(tmp_path)
    arguments = {"candidate_ids": ["G1", "G2"]}
    if question is not None:
        arguments["question"] = question
    response = executor.execute(_request("state_predict", arguments), context)
    if question == "   ":
        assert response.exit_code != 0
        assert not state.calls
    else:
        body = _stdout(response)
        assert body["result"].get("experiment_question") == question
        manifest = json.loads(store.get(response.artifacts[0]))
        assert manifest["data"].get("experiment_question") == question


@pytest.mark.parametrize("retain_counts", [True, False])
def test_captured_coverage_counts_all_candidates_and_keeps_unknown_counts_absent(
    tmp_path, retain_counts
):
    captured = json.loads(
        (Path(__file__).parent / "fixtures/k562_adaptive_coverage.json").read_text()
    )
    cumulative = captured["cumulative_evidence"]
    if not retain_counts:
        cumulative = {gene: {} for gene in cumulative}
    store, basal, state, validator, _, context = _setup(tmp_path)
    executor = BioScientificToolExecutor(
        artifact_store=store,
        state_predictor=state,
        benchmark_validator=validator,
        state_revision="captured",
        benchmark_revision="unused",
        state_basal_artifact=basal,
        frozen_candidate_ids=tuple(cumulative),
    )
    ref = store.ref(
        store.put(
            json.dumps(
                {
                    "kind": "state_response",
                    "data": {
                        "effects": captured["effects"],
                        "cumulative_evidence": cumulative,
                    },
                }
            ).encode(),
            type_=STATE_RESPONSE_MANIFEST_ARTIFACT_TYPE,
            created_by="captured-fixture",
        )
    )
    executor.grant_artifact(ref)
    body = _stdout(
        executor.execute(
            _request("response_analyze", {"response_artifact_id": ref.id}),
            context,
        )
    )
    assert body["result"]["coverage"] == {
        "frozen_candidate_count": 76,
        "latest_candidate_count": 20,
        "cumulative_candidate_count": 76,
        "single_observation_candidate_count": 56 if retain_counts else None,
        "repeated_candidate_count": 20 if retain_counts else None,
    }


def test_state_analysis_ranking_and_validation_are_artifact_backed(tmp_path) -> None:
    store, basal_ref, state, validator, executor, context = _setup(tmp_path)

    predicted = executor.execute(
        _request(
            "state_predict",
            {"candidate_ids": ["G1", "G2"]},
        ),
        context,
    )
    predicted_body = _stdout(predicted)
    assert predicted.call_id == "call-1"
    assert predicted.tool_id == "state_predict"
    assert "location" not in predicted.stdout
    assert state.calls[0]["candidate_ids"] == ("G1", "G2")
    assert (
        predicted_body["result"]["response_manifest_artifact_id"]
        == predicted_body["artifact"]["id"]
    )
    assert predicted_body["artifact"]["type"] == STATE_RESPONSE_MANIFEST_ARTIFACT_TYPE
    assert predicted_body["result"]["predicted_cells_artifact_id"] == state.predicted_cells.id
    assert executor.resolve_response_matrix(predicted_body["artifact"]["id"]) == (
        state.predicted_cells
    )
    assert predicted.artifacts == (predicted.artifacts[0], state.predicted_cells)

    analyzed = executor.execute(
        _request(
            "response_analyze",
            {"response_artifact_id": predicted_body["artifact"]["id"]},
            2,
        ),
        context,
    )
    analysis_body = _stdout(analyzed)
    assert analysis_body["result"]["source_execution_mode"] == "cached_response"
    assert analysis_body["provenance"]["input_artifact_ids"] == [predicted_body["artifact"]["id"]]
    ranked = executor.execute(
        _request(
            "effect_to_hit_rank",
            {"analysis_artifact_id": analysis_body["artifact"]["id"]},
            3,
        ),
        context,
    )
    ranking_body = _stdout(ranked)
    assert ranking_body["result"]["ranking"] == ["G2", "G1"]

    validated = executor.execute(
        _request(
            "benchmark_validate",
            {"ranking_artifact_id": ranking_body["artifact"]["id"]},
            4,
        ),
        context,
    )
    validation_body = _stdout(validated)
    assert validation_body["result"] == {
        "recall_at_budget": 0.75,
        "recall_at_fdr": 0.5,
        "evaluation_receipt_digest": "sha256:receipt",
        "sandboxed": True,
    }
    assert "labels" not in validated.stdout
    assert "internal_path" not in validated.stdout
    assert validator.rankings == [("G2", "G1")]

    stored = json.loads(store.get(validated.artifacts[0]))
    assert stored["revision"] == "perturbhd@frozen"
    assert stored["provenance"]["call_id"] == "call-4"
    assert stored["provenance"]["input_artifact_ids"] == [ranking_body["artifact"]["id"]]


def test_strict_inputs_allowlist_grants_and_backend_failure_are_typed(tmp_path) -> None:
    store, basal_ref, _, _, executor, context = _setup(tmp_path)

    extra = executor.execute(
        _request(
            "state_predict",
            {
                "candidate_ids": ["G1"],
                "adata_path": "/host/hidden.h5ad",
            },
        ),
        context,
    )
    assert extra.exit_code == 2
    assert json.loads(extra.stderr)["error"]["code"] == "invalid_arguments"

    ungranted = executor.execute(
        _request(
            "state_predict",
            {"candidate_ids": ["G1"], "basal_artifact_id": "0" * 64},
            2,
        ),
        context,
    )
    assert ungranted.exit_code == 2
    assert json.loads(ungranted.stderr)["error"]["code"] == "invalid_arguments"

    forbidden_candidate = executor.execute(
        _request(
            "state_predict",
            {"candidate_ids": ["NOT_FROZEN"]},
            3,
        ),
        context,
    )
    assert forbidden_candidate.exit_code == 2

    failing = BioScientificToolExecutor(
        artifact_store=store,
        state_predictor=lambda **_: (_ for _ in ()).throw(RuntimeError("secret path")),
        benchmark_validator=lambda **_: {},
        state_revision="state@frozen",
        benchmark_revision="benchmark@frozen",
        state_basal_artifact=basal_ref,
        frozen_candidate_ids=("G1",),
    )
    response = failing.execute(
        _request(
            "state_predict",
            {"candidate_ids": ["G1"]},
            4,
        ),
        context,
    )
    assert response.exit_code == 1
    assert response.call_id == "call-4"
    assert response.tool_id == "state_predict"
    assert json.loads(response.stderr) == {"error": {"code": "backend_failure"}}
    assert "secret" not in response.stderr


def test_artifact_get_has_no_host_path_and_bridge_enforces_budget(tmp_path) -> None:
    _, basal_ref, _, _, executor, context = _setup(tmp_path)
    fetched = executor.execute(_request("artifact_get", {"artifact_id": basal_ref.id}), context)
    body = _stdout(fetched)
    assert body["content"] == {"cells": [[0.0, 1.0]]}
    assert "location" not in body["artifact"]
    assert str(tmp_path) not in fetched.stdout

    bridge = build_bio_tool_bridge(executor, max_tool_calls=1)
    action = {
        "id": "first",
        "type": "function",
        "function": {
            "name": "artifact_get",
            "arguments": json.dumps({"artifact_id": basal_ref.id}),
        },
    }
    assert bridge.dispatch(action, context).response is not None
    action["id"] = "second"
    refused = bridge.dispatch(action, context)
    assert refused.refusal_code == "budget_exhausted"


@pytest.mark.parametrize("signed, expected", [(False, ["G1", "G2"]), (True, ["G2", "G1"])])
def test_effect_ranking_retains_declared_target_direction(tmp_path, signed, expected):
    store, _, _, _, executor, context = _setup(tmp_path)
    data = {
        "effects": {"G1": -10.0, "G2": 1.0},
        "score_direction": "absolute_magnitude",
    }
    if signed:
        data.update(score_direction="higher_is_better", target_mapping_digest="frozen-mapping")
    ref = store.ref(
        store.put(
            json.dumps({"kind": "state_response", "data": data}).encode(),
            type_=STATE_RESPONSE_MANIFEST_ARTIFACT_TYPE,
            created_by="fixture",
        )
    )
    executor.grant_artifact(ref)
    analysis = _stdout(
        executor.execute(_request("response_analyze", {"response_artifact_id": ref.id}), context)
    )
    if signed:
        assert analysis["result"]["target_mapping_digest"] == "frozen-mapping"
    ranking = _stdout(
        executor.execute(
            _request("effect_to_hit_rank", {"analysis_artifact_id": analysis["artifact"]["id"]}, 2),
            context,
        )
    )
    assert ranking["result"]["ranking"] == expected


@pytest.mark.parametrize("direction", [None, "lower_is_better", "", 1, []])
def test_ranking_refuses_to_guess_an_unknown_direction(tmp_path, direction):
    store, _, _, _, executor, context = _setup(tmp_path)
    data = {"effects": {"G1": -10.0, "G2": 1.0}}
    if direction is not None:
        data["score_direction"] = direction
    ref = store.ref(
        store.put(
            json.dumps({"kind": "response_analysis", "data": data}).encode(),
            type_="application/vnd.alphaapollo.bio+json",
            created_by="fixture",
        )
    )
    executor.grant_artifact(ref)
    response = executor.execute(
        _request("effect_to_hit_rank", {"analysis_artifact_id": ref.id}), context
    )
    assert response.exit_code == 2
    assert json.loads(response.stderr)["error"]["code"] == "missing_or_invalid_score_direction"
    assert response.artifacts == ()


def test_captured_k562_negative_scores_cannot_displace_positive_scores(tmp_path):
    captured = json.loads(
        (Path(__file__).parent / "fixtures" / "k562_signed_effects.json").read_text()
    )
    store, basal, state, validator, _, context = _setup(tmp_path)
    executor = BioScientificToolExecutor(
        artifact_store=store,
        state_predictor=state,
        benchmark_validator=validator,
        state_revision="capture",
        benchmark_revision="unused",
        state_basal_artifact=basal,
        frozen_candidate_ids=tuple(captured["effects"]),
    )
    ref = store.ref(
        store.put(
            json.dumps({"kind": "state_response", "data": captured}).encode(),
            type_=STATE_RESPONSE_MANIFEST_ARTIFACT_TYPE,
            created_by="captured-fixture",
        )
    )
    executor.grant_artifact(ref)
    analysis = _stdout(
        executor.execute(_request("response_analyze", {"response_artifact_id": ref.id}), context)
    )
    ranked = _stdout(
        executor.execute(
            _request("effect_to_hit_rank", {"analysis_artifact_id": analysis["artifact"]["id"]}, 2),
            context,
        )
    )
    assert ranked["result"]["ranking"] == ["HSPE1", "RBMX2", "PNPT1", "TRAPPC4"]
    assert analysis["result"]["source_execution_mode"] == "cached_response"


@pytest.mark.parametrize(
    "scope, expected",
    [("auto", ["G1", "G2"]), ("cumulative", ["G1", "G2"]), ("latest", ["G2", "G1"])],
)
def test_ranking_does_not_mistake_latest_call_for_cumulative_evidence(tmp_path, scope, expected):
    store, _, _, _, executor, context = _setup(tmp_path)
    data = {
        "effects": {"G1": -1.0, "G2": 2.0},
        "score_direction": "higher_is_better",
        "cumulative_evidence": {"G1": {"effect_mean": 3.0}, "G2": {"effect_mean": 0.0}},
    }
    ref = store.ref(
        store.put(
            json.dumps({"kind": "response_analysis", "data": data}).encode(),
            type_="application/vnd.alphaapollo.bio+json",
            created_by="fixture",
        )
    )
    executor.grant_artifact(ref)
    response = _stdout(
        executor.execute(
            _request("effect_to_hit_rank", {"analysis_artifact_id": ref.id, "score_scope": scope}),
            context,
        )
    )
    assert response["result"]["ranking"] == expected
    assert response["result"]["score_scope"] == ("latest" if scope == "latest" else "cumulative")
    assert response["result"]["scores"]["G1"] == (-1.0 if scope == "latest" else 3.0)


@pytest.mark.parametrize(
    "tool, field, code",
    [
        ("response_analyze", "response_artifact_id", "expected_state_response_manifest"),
        ("effect_to_hit_rank", "analysis_artifact_id", "expected_response_analysis_artifact"),
    ],
)
def test_scoring_rejects_raw_sandbox_evidence_even_when_it_contains_effects(
    tmp_path, tool, field, code
):
    store, _, _, _, executor, context = _setup(tmp_path)
    payload = {
        "kind": "state_predict_evidence",
        "data": {
            "effects": {"G1": 10.0, "G2": 1.0},
            "effect_semantics": "mean absolute predicted change from control",
        },
    }
    ref = store.ref(
        store.put(
            json.dumps(payload).encode(),
            type_="application/vnd.alphaapollo.bio+json",
            created_by="fixture",
        )
    )
    executor.grant_artifact(ref)
    response = executor.execute(_request(tool, {field: ref.id}), context)
    assert response.exit_code == 2
    assert json.loads(response.stderr) == {"error": {"code": code}}
    assert response.artifacts == ()
