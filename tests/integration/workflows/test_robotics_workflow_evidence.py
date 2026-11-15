"""Normalized verifier evidence using constructed graph and runtime fixtures."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from alphaapollo.domains.robotics.planning import AgenticRunFailure
from alphaapollo.reasoning.agents import AgentTask
from alphaapollo.reasoning.agents.evidence import json_value
from alphaapollo.reasoning.verification import AgentVerifier, AgentVerifierConfig
from alphaapollo.workflows.config import parse_workflow_config
from alphaapollo.workflows.plans import WorkflowPlan as Workflow
from alphaapollo.workflows.setup.robotics.workflow import RoboticsWorkflowMethod
from tests.integration.workflows.core.test_executor import (
    FakeRuntime,
    FakeVerifier,
    _single_agent_config,
)


class _LiveEpisode:
    def episode_done(self) -> bool:
        return False

    def remaining_environment_turns(self) -> int:
        return 20


def _graph(*, fail_at: str | None = None):
    workflow = Workflow.from_config(
        parse_workflow_config(
            {
                "version": 1,
                "name": "verifier-evidence",
                "roles": [
                    {"id": "solver", "target": "runtime", "system_prompt": "solve"},
                    {"id": "checker", "target": "custom"},
                    {"id": "reviewer", "target": "agent"},
                    {"id": "finalizer", "target": "runtime", "system_prompt": "final"},
                ],
                "steps": [
                    {"id": "solve", "kind": "agent", "role": "solver"},
                    {"id": "check", "kind": "verifier", "role": "checker"},
                    {"id": "review", "kind": "verifier", "role": "reviewer"},
                    {"id": "final", "kind": "agent", "role": "finalizer", "output": True},
                ],
                "entry_step": "solve",
                "transitions": [
                    {"source": "solve", "target": "check"},
                    {"source": "check", "target": "review"},
                    {"source": "review", "target": "final"},
                ],
            }
        )
    )

    def answer(task: AgentTask) -> str:
        if task.system == fail_at:
            raise RuntimeError(f"{fail_at} unavailable")
        if task.system == "review":
            return json.dumps(
                {"verdict": "pass", "feedback": "agent judgment", "details": {"checked": True}}
            )
        return "actual candidate"

    runtime = FakeRuntime(answer)
    graph = RoboticsWorkflowMethod(workflow, _LiveEpisode(), {"runtime": runtime, "judge": runtime})

    class CustomVerifier(FakeVerifier):
        def verify_batch(self, requests):
            if fail_at == "check":
                raise RuntimeError("custom checker unavailable")
            results = super().verify_batch(requests)
            return [
                replace(result, feedback="custom judgment", details={"recomputed": True})
                for result in results
            ]

    custom = CustomVerifier(lambda _request: "pass")
    agent = AgentVerifier(
        graph.runtimes["judge"],
        AgentVerifierConfig(
            system_prompt="review",
            input_template="{problem}\n{candidate}",
            role="reviewer",
            model="fixture",
            tools=(),
            output_format="json",
        ),
    )
    graph.bind_verifiers({"custom": custom, "agent": agent})
    return graph


def _run(graph, task):
    # This fixture exercises graph evidence only. Resource-composed controller
    # tests cover run_episode, the session scope, and memory settlement.
    return graph._run_workflow(task, graph._session)


def test_custom_and_agent_verifier_outputs_are_preserved_without_duplicate_trajectories() -> None:
    result = _run(_graph(), AgentTask(task_id="episode", system="episode", prompt="robot task"))
    workflow = json_value(result.metadata["workflow"])

    assert workflow["status"] == "completed"
    assert [step["step_id"] for step in workflow["steps"]] == ["solve", "check", "review", "final"]
    assert [stage["step_id"] for stage in workflow["stages"]] == ["solve", "review", "final"]
    custom, agent = workflow["verifications"]
    assert [custom["step_id"], agent["step_id"]] == ["check", "review"]
    assert custom["output"]["feedback"] == "custom judgment"
    assert custom["output"]["details"] == {"recomputed": True}
    assert custom["output"]["agent_trajectory_ref"] is None
    assert agent["output"]["feedback"] == "agent judgment"
    assert agent["output"]["details"]["checked"] is True
    assert agent["output"]["agent_trajectory_ref"] == workflow["stages"][1]["invocation_id"]
    for verification in (custom, agent):
        output = verification["output"]
        assert output["verdict"] == "pass"
        assert output["candidate"] == "actual candidate"
        assert output["candidate_ref"] == workflow["stages"][0]["invocation_id"]
        assert output["candidate_sha256"] == verification["candidate_sha256"]
        assert output["request_id"] == verification["request_id"]
        assert "agent_result" not in output and "turns" not in output
        assert verification["error_type"] is None


@pytest.mark.parametrize("fail_at", ["final", "review", "check"])
def test_verifier_evidence_survives_later_runtime_or_verifier_failure(fail_at: str) -> None:
    with pytest.raises(AgenticRunFailure) as caught:
        _run(
            _graph(fail_at=fail_at),
            AgentTask(task_id="episode", system="episode", prompt="robot task"),
        )

    workflow = caught.value.evidence["workflow"]
    assert workflow["status"] == "failed"
    assert workflow["steps"] is None
    verifications = workflow["verifications"]
    if fail_at == "check":
        assert len(verifications) == 1
        assert verifications[0]["output"] is None
        assert verifications[0]["error_type"] == "RuntimeError"
        assert [stage["step_id"] for stage in workflow["stages"]] == ["solve"]
    else:
        assert len(verifications) == 2
        assert verifications[0]["output"]["feedback"] == "custom judgment"
        if fail_at == "review":
            assert verifications[1]["output"] is None
            assert verifications[1]["error_type"] == "RuntimeError"
        else:
            assert verifications[1]["output"]["feedback"] == "agent judgment"
            assert verifications[1]["error_type"] is None
        assert workflow["stages"][-1]["error_type"] == "RuntimeError"


def test_verifier_evidence_does_not_leak_between_episodes() -> None:
    graph = _graph()
    _run(graph, AgentTask(task_id="first", system="episode", prompt="first task"))
    result = _run(graph, AgentTask(task_id="second", system="episode", prompt="second task"))
    verifications = result.metadata["workflow"]["verifications"]

    assert len(verifications) == 2
    assert all(verification["request_id"].startswith("second:") for verification in verifications)


def test_single_agent_runtime_receives_the_episode_system_prompt() -> None:
    # The episode task appends declared task requirements to the session prompt;
    # the single Agent role must run with that prompt, not the bare role prompt.
    runtime = FakeRuntime(lambda _task: "done")
    graph = RoboticsWorkflowMethod(
        Workflow.from_config(parse_workflow_config(_single_agent_config())),
        _LiveEpisode(),
        {"runtime": runtime},
        single_agent=True,
    )
    graph.bind_verifiers({})
    system = "solve\n\n## Additional task requirements\n\n- keep digits upright"
    _run(graph, AgentTask(task_id="benchmark-task", system=system, prompt="robot task"))

    assert runtime.batches[0][0].system == system


@pytest.mark.parametrize(
    "reason", ["finish", "max_turns", "external_error", "timeout", "truncated"]
)
def test_single_agent_graph_retains_runtime_result_for_controller_classification(reason) -> None:
    class Runtime(FakeRuntime):
        def run_batch(self, tasks):
            return [
                replace(
                    result,
                    termination_reason=reason,
                    initial_observation="original scene",
                    metadata={
                        **result.metadata,
                        "external": {"provider": "fixture", "session_id": "provider-session"},
                        "environment_init": {"task_id": "benchmark-task"},
                    },
                )
                for result in super().run_batch(tasks)
            ]

    runtime = Runtime(lambda _task: "original final text")
    graph = RoboticsWorkflowMethod(
        Workflow.from_config(parse_workflow_config(_single_agent_config())),
        _LiveEpisode(),
        {"runtime": runtime},
        single_agent=True,
    )
    graph.bind_verifiers({})
    result = _run(graph, AgentTask(task_id="benchmark-task", system="solve", prompt="robot task"))

    assert len(runtime.batches) == 1
    assert result.task_id == "benchmark-task"
    assert result.termination_reason == reason
    assert result.final_text == "original final text"
    assert result.initial_observation == "original scene"
    assert result.metadata["external"] == {
        "provider": "fixture",
        "session_id": "provider-session",
    }
    assert result.metadata["environment_init"] == {"task_id": "benchmark-task"}
    workflow = result.metadata["workflow"]
    assert workflow["status"] == "completed"
    assert workflow["stages"][0]["termination_reason"] == reason
    assert workflow["stages"][0]["invocation_id"] == runtime.batches[0][0].task_id
