"""Configured Workflow -> real Runtime/Environment -> controller contract checks.

The model responses and simulator are constructed fixtures; no service is used.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

import alphaapollo.workflows._resources.lifecycle as lifecycle_resources
import alphaapollo.workflows._resources.runtime as runtime_resources
import alphaapollo.workflows._robotics.backends as robot_backends
import alphaapollo.workflows._robotics.methods as robot_methods
from alphaapollo.common.execution.robotics import RobotObservation, RobotTransition
from alphaapollo.common.generation import ToolCall
from alphaapollo.reasoning.robotics import EpisodeOutcome, EpisodeValidity, run_robot_episode
from alphaapollo.reasoning.robotics.controller import InteractiveRoboticsEvaluationMethod
from alphaapollo.reasoning.runtime import AgentRuntime
from alphaapollo.reasoning.runtime.evidence import json_value
from alphaapollo.workflows._robotics import resources as resources_module
from alphaapollo.workflows._robotics.config import parse_robotics_run_config as parse_run_config
from tests.reasoning.robotics.methods.test_workflow_session import _Adapter, _Backend
from tests.reasoning.robotics.test_controller import _spec
from tests.workflows.test_robotics_workflow_config import _workflow_raw_config


def _compose(
    tmp_path,
    monkeypatch,
    *,
    budget=20,
    success_after=None,
    fail_review=False,
    finish_content="",
    stop_review=False,
    review_details=None,
):
    raw = _workflow_raw_config(tmp_path)
    if stop_review:
        raw["verifiers"]["judge"]["options"]["stop_review"] = True
    raw["driver"]["options"].update(max_turns=budget, max_vla_actions=1)
    for resource in raw["runtimes"].values():
        resource["options"].update(backend={"type": "fake", "options": {}}, tools=[], max_turns=4)
    config = parse_run_config(raw)
    verifier_specs = resources_module._resolve_composition_config(config)[1]
    requests = []
    counts = {"execute": 0, "review": 0}
    original = runtime_resources._FakeBackend._generate_one

    def generate(backend, request):
        requests.append(request)
        response = original(backend, request)
        system = request.messages[0]["content"]
        if system.startswith("Execute"):
            counts["execute"] += 1
            if counts["execute"] % 2:
                call = ToolCall(
                    id="act",
                    name="vla_act",
                    arguments=json.dumps({"instruction": "move toward cup", "max_actions": 1}),
                )
            else:
                call = ToolCall(
                    id="finish",
                    name="finish",
                    arguments=json.dumps({"status": "failure", "summary": "moved one step"}),
                )
            return replace(
                response,
                content=finish_content if call.name == "finish" else "",
                finish_reason="tool_calls",
                tool_calls=(call,),
            )
        if system.startswith("Review"):
            counts["review"] += 1
            verdict = "fail" if fail_review and counts["review"] == 1 else "pass"
            judgment = {"verdict": verdict, "feedback": "check motion"}
            if review_details is not None:
                judgment["details"] = review_details
            return replace(response, content=json.dumps(judgment))
        return replace(response, content="move toward cup")

    monkeypatch.setattr(runtime_resources._FakeBackend, "_generate_one", generate)
    adapter = _Adapter()
    infer = adapter.infer

    def infer_native_chunk(**kwargs):
        result = infer(**kwargs)
        return replace(result, actions=result.actions * 5)

    adapter.infer = infer_native_chunk
    adapter.quarantine = lambda _error: None
    owned = []
    method, identity = robot_methods._build_robotics_workflow_method(
        config,
        spec=robot_methods._validate_robotics_workflow_options(config, verifier_specs),
        verifier_specs=verifier_specs,
        adapter=adapter,
        load_artifact=lambda _ref: b"",
        root=tmp_path,
        owned=owned,
    )
    backend = _Backend(
        initial_observation=RobotObservation(state={"secret": "private-sentinel"}),
        transitions=tuple(
            RobotTransition(
                observation=RobotObservation(state={"step": index}),
                steps_used=index,
                terminated=index == (success_after + 1 if success_after else None),
                truncated=False,
                success=True if index == (success_after + 1 if success_after else None) else None,
                termination_reason="task_success"
                if index == (success_after + 1 if success_after else None)
                else None,
            )
            for index in range(1, (success_after + 1 if success_after else 11) + 1)
        ),
    )
    return method, identity, backend, requests, owned


def _run(method, backend, **changes):
    return run_robot_episode(
        _spec(prediction_horizon=10, replan_steps=5, policy_horizon=10, **changes), method, backend
    )


def _evidence(result):
    return result.driver_attempts[0].decision.evidence["agent"]


@pytest.mark.parametrize("finish_content", ["", "I will end this phase now."])
def test_configured_workflow_preserves_episode_and_passes_stage_output(
    tmp_path, monkeypatch, finish_content
):
    method, identity, backend, requests, owned = _compose(
        tmp_path, monkeypatch, finish_content=finish_content
    )
    # The configured graph reaches the Controller as a method. AgentRuntime is
    # reserved for the actual stages and agent-backed verifiers.
    assert isinstance(method, InteractiveRoboticsEvaluationMethod)
    assert not isinstance(method, AgentRuntime)
    assert not hasattr(method, "run_batch")
    try:
        result = _run(method, backend)
    finally:
        lifecycle_resources._shutdown_resources(owned)
    assert result.validity is EpisodeValidity.VALID, result.error
    assert result.outcome is EpisodeOutcome.FAILURE  # Verifier pass is not simulator success.
    assert backend.reset_calls == 1
    assert result.policy_steps == 1
    evidence = _evidence(result)
    stages = evidence["workflow"]["stages"]
    assert [stage["step_id"] for stage in stages] == ["plan", "execute", "review", "final"]
    assert stages[1]["final_text"] == "moved one step"
    finish_turn = evidence["trajectory"]["turns"][2]
    assert finish_turn["generation_response"]["content"] == finish_content
    assert finish_turn["generation_response"]["tool_calls"][0]["function"]["name"] == "finish"
    assert evidence["workflow"]["verifications"][0]["output"]["candidate"] == "moved one step"
    assert sum(stage["turn_count"] for stage in stages) == 5
    assert evidence["workflow"]["status"] == "completed"
    assert identity["orchestration"] == "workflow"
    assert "private-sentinel" not in json.dumps(json_value(evidence))
    review_request = next(
        request for request in requests if request.messages[0]["content"].startswith("Review")
    )
    assert "moved one step" in json.dumps(review_request.messages)
    assert "check motion" in json.dumps(requests[-1].messages)


def test_oracle_success_stops_before_review_and_final(tmp_path, monkeypatch):
    method, _, backend, requests, owned = _compose(tmp_path, monkeypatch, success_after=1)
    try:
        result = _run(method, backend)
    finally:
        lifecycle_resources._shutdown_resources(owned)
    assert result.validity is EpisodeValidity.VALID, result.error
    assert result.outcome is EpisodeOutcome.SUCCESS
    assert len(requests) == 2
    assert [s["step_id"] for s in _evidence(result)["workflow"]["stages"]] == ["plan", "execute"]
    assert _evidence(result)["workflow"]["selected_step_id"] == "execute"
    assert _evidence(result)["workflow"]["status"] == "incomplete"


def test_total_agent_budget_includes_planning_and_verification(tmp_path, monkeypatch):
    method, _, backend, requests, owned = _compose(tmp_path, monkeypatch, budget=4)
    try:
        result = _run(method, backend)
    finally:
        lifecycle_resources._shutdown_resources(owned)
    assert result.validity is EpisodeValidity.VALID, result.error
    assert result.terminal_reason == "driver_stop:method_budget_exhausted"
    assert len(requests) == 4
    evidence = _evidence(result)
    assert evidence["method_budget"] == {
        "kind": "environment_turns",
        "limit": 4,
        "used": 4,
        "exhausted": True,
    }
    assert [s["step_id"] for s in evidence["workflow"]["stages"]] == ["plan", "execute", "review"]


def test_verifier_feedback_loop_keeps_same_episode(tmp_path, monkeypatch):
    method, _, backend, requests, owned = _compose(tmp_path, monkeypatch, fail_review=True)
    try:
        result = _run(method, backend)
    finally:
        lifecycle_resources._shutdown_resources(owned)
    assert result.validity is EpisodeValidity.VALID, result.error
    assert backend.reset_calls == 1
    assert result.policy_steps == 2
    assert [s["step_id"] for s in _evidence(result)["workflow"]["stages"]] == [
        "plan",
        "execute",
        "review",
        "execute",
        "review",
        "final",
    ]
    assert len(requests) == 8
    assert _evidence(result)["workflow"]["stages"][3]["iteration"] == 2


def test_workflow_failure_retains_completed_stage_evidence(tmp_path, monkeypatch):
    method, _, backend, requests, owned = _compose(tmp_path, monkeypatch)
    original = runtime_resources._FakeBackend._generate_one

    def fail(backend, request):
        if request.messages[0]["content"].startswith("Execute"):
            raise RuntimeError("model unavailable")
        return original(backend, request)

    monkeypatch.setattr(runtime_resources._FakeBackend, "_generate_one", fail)
    try:
        result = _run(method, backend)
    finally:
        lifecycle_resources._shutdown_resources(owned)
    assert result.validity is not EpisodeValidity.VALID
    assert result.policy_steps == 0
    evidence = _evidence(result)
    assert [s["step_id"] for s in evidence["workflow"]["stages"]] == ["plan", "execute"]
    assert evidence["workflow"]["stages"][1]["error_type"] == "RuntimeError"
    assert len(evidence["trajectory"]["turns"]) == 1


def _prepared_workflow_config(tmp_path):
    from alphaapollo.data_preprocess.core import BuildRequest, OutputFormat, prepare_dataset
    from alphaapollo.data_preprocess.robotics._prepare_libero.rows import canonical_normalizer
    from tests.workflows.test_robotics_evaluation import _real_libero_input

    raw = _workflow_raw_config(tmp_path)
    for resource in raw["runtimes"].values():
        resource["options"].update(backend={"type": "fake", "options": {}}, tools=[])
    raw["workflow"]["roles"][1]["tools"] = ["finish"]
    raw["evaluation_profile"]["benchmark_revision"] = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
    raw["evaluation_profile"]["suites"][0]["name"] = "libero_spatial"
    raw["execution"]["coverage"]["suites"] = ["libero_spatial"]
    expected_input = _real_libero_input(0)
    task_payload = json_value(expected_input.task_payload)
    metadata = task_payload["backend_metadata"]
    prepared = prepare_dataset(
        BuildRequest(
            dataset_name="libero_spatial",
            dataset_version="v1",
            data_source="libero://workflow-composition-test/libero_spatial/0",
            revision=metadata["source_revision"],
            splits=("test",),
            output_root=tmp_path / "prepared",
            output_format=OutputFormat.JSONL,
        ),
        canonical_normalizer(
            suite="libero_spatial",
            environment_version=task_payload["environment_version"],
            source_revision=metadata["source_revision"],
            dataset_license="test-only",
            original_content_owner="test-only",
            original_content_license="test-only",
        ),
        builder_name="workflow-composition-test",
        builder_version="1",
        build_options={"suite": "libero_spatial"},
        source_rows={
            "test": [
                {
                    **metadata,
                    "source_record_id": "libero_spatial:0:0:task_0:0",
                    "language": expected_input.problem,
                }
            ]
        },
    )
    raw["dataset"] = {
        "path": str(prepared.public_splits["test"]),
        "format": "jsonl",
        "split": "test",
        "input_key": "statement",
        "id_key": "task_uid",
        "task_payload_path": str(prepared.private_splits["test"]),
        "task_payload_key": "env_payload",
        "task_payload_envelope": "robot_task",
    }
    return raw, expected_input


def test_workflow_composition_persists_manifest_and_episode_before_cleanup(tmp_path, monkeypatch):
    import alphaapollo.common.generation.vla as vla_module
    from alphaapollo.workflows.data import load_prepared_inputs
    from alphaapollo.workflows.robotics import run_robotics_evaluation
    from tests.workflows.test_robotics_resources import _install_healthy_policy

    raw, expected_input = _prepared_workflow_config(tmp_path)
    policies = _install_healthy_policy(monkeypatch)
    backend = _Backend(
        initial_observation=RobotObservation(state={}),
        transitions=(
            RobotTransition(
                observation=RobotObservation(state={}),
                steps_used=1,
                terminated=False,
                truncated=False,
                success=None,
            ),
        ),
    )
    root = tmp_path / "output"
    cleanup = []

    def record_cleanup(resource):
        cleanup.append(
            (
                resource,
                (root / "run_manifest.json").is_file(),
                len(list(root.glob("episodes/*/episode.json"))),
                len(list(root.glob("episodes/*/result.json"))),
            )
        )

    close_backend = backend.close
    close_policy = vla_module.OpenPIClientPolicy.close

    def backend_cleanup():
        record_cleanup("backend")
        close_backend()

    def policy_cleanup(policy):
        record_cleanup("policy")
        close_policy(policy)

    monkeypatch.setattr(backend, "close", backend_cleanup)
    monkeypatch.setattr(vla_module.OpenPIClientPolicy, "close", policy_cleanup)
    monkeypatch.setattr(robot_backends, "_libero_robot_backend", lambda *a, **kw: backend)
    original = runtime_resources._FakeBackend._generate_one

    def generate(model, request):
        response = original(model, request)
        system = request.messages[0]["content"]
        if system.startswith("Execute"):
            return replace(
                response,
                content="",
                finish_reason="tool_calls",
                tool_calls=(
                    ToolCall(
                        id="finish",
                        name="finish",
                        arguments=json.dumps({"status": "stuck", "summary": "No action attempted"}),
                    ),
                ),
            )
        content = (
            '{"verdict":"pass","feedback":"stop this attempt"}'
            if system.startswith("Review")
            else "Consider the visible scene."
        )
        return replace(response, content=content, tool_calls=(), finish_reason="stop")

    monkeypatch.setattr(runtime_resources._FakeBackend, "_generate_one", generate)
    config = parse_run_config(raw)
    prepared_inputs = load_prepared_inputs(config)
    assert len(prepared_inputs) == 1
    assert prepared_inputs[0].problem == expected_input.problem
    assert prepared_inputs[0].task_payload == expected_input.task_payload
    report = run_robotics_evaluation(config)
    manifest = json.loads((root / "run_manifest.json").read_text())
    trace = json.loads(next(root.glob("episodes/*/episode.json")).read_text())
    evidence = trace["driver_attempts"][0]["decision"]["evidence"]["agent"]
    assert manifest["method"]["orchestration"] == "workflow"
    assert manifest["method_identity"] == report["provenance"]["driver_identity"]
    assert manifest["dataset"]["type"] == "prepared_dataset"
    assert manifest["dataset"]["rows"] == 1
    assert trace["result"]["validity"] == "VALID"
    assert [stage["step_id"] for stage in evidence["workflow"]["stages"]] == [
        "plan",
        "execute",
        "review",
        "final",
    ]
    assert len(evidence["trajectory"]["turns"]) == 4
    assert backend.reset_calls == backend.close_calls == policies[0].close_calls == 1
    assert sorted(cleanup) == [("backend", True, 1, 1), ("policy", True, 1, 1)]
    assert json.loads((root / "report.json").read_text()) == report
    assert (root / "report.md").is_file()


def test_stage_requests_handlers_and_native_actions_share_persisted_causal_links(
    tmp_path, monkeypatch
):
    from alphaapollo.reasoning.robotics.accounting import project_robotics_accounting
    from alphaapollo.workflows._robotics.records import write_robot_episode_evidence

    method, _, backend, _, owned = _compose(tmp_path, monkeypatch)
    try:
        result = _run(method, backend)
    finally:
        lifecycle_resources._shutdown_resources(owned)
    path = tmp_path / "episode.json"
    write_robot_episode_evidence(path, result, evaluator_identity="constructed-workflow-fixture")
    payload = json.loads(path.read_text())
    accounting = project_robotics_accounting(payload)
    assert accounting["status"] == "available", accounting["rejection"]
    metrics = accounting["metrics"]
    assert metrics["driver_invocations"]["value"] == 1
    assert metrics["handler_entries"]["value"] == 1
    assert metrics["provider_invocations"]["value"] == 1
    assert metrics["normalized_requests"]["value"] == 2
    assert metrics["confirmed_policy_steps"]["value"] == 1
    env = payload["driver_attempts"][0]["decision"]["evidence"]["agent"]["robotics_execution"]
    handler = next(row for row in env["boundaries"]["occurrences"] if row["kind"] == "handler")
    action = next(
        row for row in payload["execution"]["boundaries"]["occurrences"] if row["phase"] == "policy"
    )
    public_action = next(
        row for row in env["boundaries"]["occurrences"] if row["id"] == action["parent_id"]
    )
    assert public_action["parent_id"] == handler["id"]
    turn = next(t for t in env["turns"] if t.get("request_id") == handler["parent_id"])
    assert turn["scope"]["step_id"] == "execute"
    inference = next(
        row
        for row in env["boundaries"]["occurrences"]
        if row["id"] == action["inference"]["occurrence_id"]
    )
    assert inference["kind"] == "provider"
    assert action["chunk_index"] < inference["exposed_action_count"]


@pytest.mark.parametrize(
    "details",
    [
        {"stop_reason": "completed"},
        {"stop_reason": "budget_exhausted", "budget_kind": "policy_steps"},
        None,
    ],
)
def test_stop_review_rejects_unsupported_stop_and_reaches_oracle_success(
    tmp_path, monkeypatch, details
):
    method, _, backend, requests, owned = _compose(
        tmp_path, monkeypatch, stop_review=True, review_details=details, success_after=2
    )
    try:
        result = _run(method, backend)
    finally:
        lifecycle_resources._shutdown_resources(owned)
    assert result.validity is EpisodeValidity.VALID, result.error
    assert result.outcome is EpisodeOutcome.SUCCESS
    assert result.policy_steps == 2
    assert backend.reset_calls == 1
    verification = _evidence(result)["workflow"]["verifications"][0]["output"]
    assert verification["verdict"] in {"fail", "inconclusive"}
    assert verification["details"]["robotics_stop"]["raw_verdict"] == "pass"
    # The model really returned pass; only the evidence-aware adapter refused it.
    review_stage = next(
        s for s in _evidence(result)["workflow"]["stages"] if s["role"] == "reviewer"
    )
    assert json.loads(review_stage["final_text"])["verdict"] == "pass"
    review_request = next(r for r in requests if r.messages[0]["content"].startswith("Review"))
    contents = "\n".join(
        message["content"]
        for message in review_request.messages
        if isinstance(message["content"], str)
    )
    assert '"remaining_steps": 9' in contents or '"remaining_steps":9' in contents


def test_stop_review_rejects_model_assessed_unrecoverable_and_keeps_executing(
    tmp_path, monkeypatch
):
    method, _, backend, _, owned = _compose(
        tmp_path,
        monkeypatch,
        stop_review=True,
        review_details={
            "stop_reason": "unrecoverable",
            "observed_evidence": "Object is outside the reachable work surface.",
            "why_no_useful_next_action": "No available actuator can reach the object.",
        },
    )
    try:
        result = _run(method, backend)
    finally:
        lifecycle_resources._shutdown_resources(owned)
    assert result.validity is EpisodeValidity.VALID, result.error
    assert result.outcome is EpisodeOutcome.FAILURE
    assert result.policy_steps == 2
    verification = _evidence(result)["workflow"]["verifications"][0]["output"]
    assert verification["verdict"] == "fail"
    assert verification["certified"] is False
    assert verification["details"]["robotics_stop"]["raw_verdict"] == "pass"
