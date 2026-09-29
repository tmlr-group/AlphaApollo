"""Independent ensemble attempts, persistence, selection, and command exit semantics."""

import json
from dataclasses import replace

import pytest

import alphaapollo.common.generation.vla as vla_module
import alphaapollo.workflows._resources.runtime as runtime_resources
import alphaapollo.workflows._robotics.backends as robot_backends
from alphaapollo.common.execution.robotics import (
    RobotAction,
    RobotObservation,
    RobotTransition,
)
from alphaapollo.common.execution.tools.robotics import VLAResult
from alphaapollo.common.generation import ToolCall
from alphaapollo.workflows import run as workflow_run
from alphaapollo.workflows._robotics.ensemble import _vote_key
from alphaapollo.workflows.config import ConfigError, parse_run_config
from alphaapollo.workflows.report import format_report_markdown
from alphaapollo.workflows.robotics import run_robotics_evaluation
from tests.reasoning.robotics.methods.test_workflow_runner import _Backend
from tests.workflows.test_robotics_resources import _install_healthy_policy
from tests.workflows.test_robotics_workflow import _prepared_workflow_config


def _setup(
    tmp_path,
    monkeypatch,
    *,
    strategy="majority_vote",
    fail_replica=None,
    final_texts=("minority", "majority", "majority"),
    rollouts=1,
):
    raw, _ = _prepared_workflow_config(tmp_path)
    raw["workflow"]["ensemble"] = {"replicas": 3, "strategy": strategy}
    raw["evaluation_profile"]["rollouts_per_task"] = rollouts
    policies = _install_healthy_policy(monkeypatch)
    backends = []

    def backend_factory(*args, **kwargs):
        assert not backends or backends[-1].close_calls == 1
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
        backends.append(backend)
        return backend

    monkeypatch.setattr(robot_backends, "_libero_robot_backend", backend_factory)
    original = runtime_resources._FakeBackend._generate_one

    def generate(model, request):
        index = len(backends) - 1
        assert request.sample_id == index
        assert f":branch-{index}:" in request.request_id
        if index == fail_replica:
            raise RuntimeError("replica model failed")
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
                        arguments=json.dumps(
                            {"status": "stuck", "summary": "No physical action attempted"}
                        ),
                    ),
                ),
            )
        content = (
            '{"verdict":"pass","feedback":"stop"}'
            if system.startswith("Review")
            else final_texts[index]
        )
        return replace(response, content=content, tool_calls=(), finish_reason="stop")

    monkeypatch.setattr(runtime_resources._FakeBackend, "_generate_one", generate)
    return parse_run_config(raw), policies, backends


@pytest.mark.parametrize(("strategy", "selected"), [("majority_vote", 1), ("first", 0)])
def test_ensemble_runs_fresh_replicas_and_selects_actual_output(
    tmp_path, monkeypatch, strategy, selected
):
    config, policies, backends = _setup(tmp_path, monkeypatch, strategy=strategy)
    report = run_robotics_evaluation(config)

    assert report["type"] == "robotics_ensemble"
    assert report["ensemble_schema_version"] == 2
    assert report["status"] == "COMPLETE"
    assert report["abstentions"] == []
    assert report["selected_successes"] == 0
    assert report["selected_success_rate"] == 0.0
    assert report["total_attempts"] == 3
    assert report["total_policy_steps"] == 0
    assert report["selections"][0]["replica"] == selected
    assert report["selections"][0]["correct"] is False  # A vote is not oracle success.
    assert len(policies) == len(backends) == 3
    assert all(backend.reset_calls == backend.close_calls == 1 for backend in backends)
    assert all(policy.close_calls == 1 for policy in policies)
    assert len({replica["episodes"][0]["episode_id"] for replica in report["replicas"]}) == 3
    assert all(replica["status"] == "COMPLETE" for replica in report["replicas"])
    root = tmp_path / "output"
    assert len(list(root.glob("replicas/*/run_manifest.json"))) == 3
    assert len(list(root.glob("replicas/*/episodes/*/episode.json"))) == 3
    assert (root / report["selections"][0]["evidence"]).is_file()
    assert json.loads((root / "report.json").read_text()) == report
    assert (root / "report.md").read_text() == format_report_markdown(report)
    with pytest.raises(ConfigError, match="fresh|already|existing"):
        run_robotics_evaluation(config)


def test_failed_replica_is_retained_and_cannot_be_voted_away(tmp_path, monkeypatch):
    config, _, backends = _setup(tmp_path, monkeypatch, fail_replica=1)
    with pytest.raises(RuntimeError, match="invalid episode"):
        run_robotics_evaluation(config)
    assert len(backends) == 2
    root = tmp_path / "output"
    report = json.loads((root / "ensemble.json").read_text())
    assert report["status"] == "FAILED"
    assert [(replica["index"], replica["status"]) for replica in report["replicas"]] == [
        (0, "COMPLETE"),
        (1, "FAILED"),
    ]
    failed = report["replicas"][1]
    assert "invalid episode" in failed["error"]
    assert failed["method_identity"]
    assert list((root / failed["directory"]).glob("episodes/*/episode.json"))
    assert report["selections"] == []
    markdown = format_report_markdown(report)
    assert "[directory](replicas/1/)" in markdown
    assert "invalid episode" in markdown
    assert "Actual attempts: unavailable" in markdown
    assert len(list(root.glob("replicas/*/episodes/*/episode.json"))) == 2
    assert not (root / "report.json").exists()


def test_replica_is_registered_even_when_resource_construction_fails(tmp_path, monkeypatch):
    from alphaapollo.workflows._robotics import run as run_module

    config, policies, backends = _setup(tmp_path, monkeypatch)
    root = tmp_path / "output"

    def fail_before_run(*_args, **_kwargs):
        report = json.loads((root / "ensemble.json").read_text())
        assert report["replicas"] == [{"index": 0, "directory": "replicas/0", "status": "RUNNING"}]
        raise OSError("resource unavailable")

    monkeypatch.setattr(run_module, "_run_robotics_evaluation_replica", fail_before_run)
    with pytest.raises(OSError, match="resource unavailable"):
        run_robotics_evaluation(config)

    report = json.loads((root / "ensemble.json").read_text())
    assert report["status"] == "FAILED"
    assert report["replicas"] == [
        {
            "index": 0,
            "directory": "replicas/0",
            "status": "FAILED",
            "error": "OSError: resource unavailable",
        }
    ]
    assert policies == backends == []
    assert not (root / "report.json").exists()


def test_all_undeclared_answers_are_persisted_as_no_selection(tmp_path, monkeypatch):
    config, _, _ = _setup(tmp_path, monkeypatch)
    config = replace(
        config,
        workflow=replace(
            config.workflow,
            ensemble=replace(config.workflow.ensemble, selection_key="declared_answer"),
        ),
    )
    report = run_robotics_evaluation(config)

    assert report["ensemble_schema_version"] == 2
    assert report["status"] == "NO_SELECTION"
    assert len(report["replicas"]) == 3
    assert all(replica["status"] == "COMPLETE" for replica in report["replicas"])
    assert all("error" not in replica for replica in report["replicas"])
    assert "error" not in report
    assert report["selections"] == []
    assert report["abstentions"] == [
        {
            "problem_index": 0,
            "task_uid": report["replicas"][0]["episodes"][0]["task_uid"],
            "rollout_index": 0,
            "initial_state_index": 0,
            "reason": "no_eligible_candidates",
        }
    ]
    assert report["selected_successes"] is None
    assert report["selected_success_rate"] is None
    assert report["total_attempts"] == 3
    assert report["total_policy_steps"] == 0
    root = tmp_path / "output"
    assert json.loads((root / "ensemble.json").read_text()) == report
    assert json.loads((root / "report.json").read_text()) == report
    markdown = (root / "report.md").read_text()
    assert markdown == format_report_markdown(report)
    assert "NO_SELECTION" in markdown
    assert "success rate is unavailable" in markdown
    assert "no_eligible_candidates" in markdown


@pytest.mark.parametrize("strategy", ["majority_vote", "first"])
def test_oracle_success_with_empty_workflow_output_keeps_complete_episode_evidence(
    tmp_path, monkeypatch, strategy
):
    # Constructed model and simulator fixtures exercise the actual composition,
    # controller, evidence validation, persistence, and cleanup paths.
    raw, _ = _prepared_workflow_config(tmp_path)
    raw["workflow"]["ensemble"] = {"replicas": 2, "strategy": strategy}
    raw["workflow"]["roles"][1]["tools"] = ["vla_act", "finish"]
    raw["driver"]["options"]["max_vla_actions"] = 1
    policies = _install_healthy_policy(monkeypatch)
    backends = []
    requests = []
    inferences = []

    def backend_factory(*_args, **_kwargs):
        assert not backends or backends[-1].close_calls == 1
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
                RobotTransition(
                    observation=RobotObservation(state={}),
                    steps_used=2,
                    terminated=True,
                    truncated=False,
                    success=True,
                    termination_reason="task_success",
                ),
            ),
        )
        backends.append(backend)
        return backend

    def infer(adapter, *, observation, prompt):
        inferences.append((adapter, observation, prompt))
        return VLAResult(
            actions=(RobotAction(kind="continuous", arguments={"values": [0.0] * 7}),)
            * vla_module.LIBERO_OPENPI_ADAPTER_IDENTITY.native_action_chunk_size,
            provider="constructed-openpi",
        )

    original = runtime_resources._FakeBackend._generate_one

    def generate(model, request):
        requests.append(request)
        response = original(model, request)
        if request.messages[0]["content"].startswith("Execute"):
            return replace(
                response,
                content="",
                finish_reason="tool_calls",
                tool_calls=(
                    ToolCall(
                        id="act",
                        name="vla_act",
                        arguments=json.dumps({"instruction": "move toward cup", "max_actions": 1}),
                    ),
                ),
            )
        assert request.messages[0]["content"].startswith("Plan")
        return replace(
            response, content="Move toward the cup.", tool_calls=(), finish_reason="stop"
        )

    monkeypatch.setattr(robot_backends, "_libero_robot_backend", backend_factory)
    monkeypatch.setattr(vla_module.LiberoOpenPIAdapter, "infer", infer)
    monkeypatch.setattr(runtime_resources._FakeBackend, "_generate_one", generate)
    report = run_robotics_evaluation(parse_run_config(raw))

    assert report["ensemble_schema_version"] == 2
    assert report["total_attempts"] == report["total_policy_steps"] == 2
    assert len(requests) == 4  # Each attempt stops before review or final summarization.
    assert len(inferences) == len(policies) == len(backends) == 2
    assert all(backend.reset_calls == backend.close_calls == 1 for backend in backends)
    assert all(len(backend.actions) == 2 for backend in backends)  # Settling + policy.
    assert all(policy.close_calls == 1 for policy in policies)
    root = tmp_path / "output"
    for replica in report["replicas"]:
        assert replica["status"] == "COMPLETE"
        episode = replica["episodes"][0]
        assert episode["correct"] is True
        assert episode["policy_steps"] == 1
        assert episode["output"]["kind"] == "agent"
        assert episode["output"]["final_text"] == ""
        trace = json.loads((root / episode["evidence"]).read_text())
        assert trace["result"]["validity"] == "VALID"
        assert trace["result"]["outcome"] == "SUCCESS"
        assert trace["result"]["policy_steps"] == 1
        assert [(action["phase"], action["consumed"]) for action in trace["action_attempts"]] == [
            ("settling", True),
            ("policy", True),
        ]
        evidence = trace["driver_attempts"][0]["decision"]["evidence"]["agent"]
        assert [stage["step_id"] for stage in evidence["workflow"]["stages"]] == [
            "plan",
            "execute",
        ]
        assert evidence["workflow"]["output"] == episode["output"]
        assert evidence["trajectory"]["turns"][-1]["generation_response"]["content"] == ""
        replica_report = json.loads((root / replica["directory"] / "report.json").read_text())
        assert replica_report["status"] == "DIAGNOSTIC_COMPLETE"
    if strategy == "majority_vote":
        assert report["status"] == "NO_SELECTION"
        assert report["selections"] == []
        assert len(report["abstentions"]) == 1
        assert report["abstentions"][0]["reason"] == "no_eligible_candidates"
        assert report["selected_successes"] is report["selected_success_rate"] is None
    else:
        assert report["status"] == "COMPLETE"
        assert report["abstentions"] == []
        assert report["selections"][0]["replica"] == 0
        assert report["selections"][0]["output"]["final_text"] == ""
        assert report["selected_successes"] == report["selected_success_rate"] == 1
    assert json.loads((root / "ensemble.json").read_text()) == report
    assert json.loads((root / "report.json").read_text()) == report
    assert (root / "report.md").read_text() == format_report_markdown(report)


def test_empty_replica_abstains_without_changing_eligible_majority_vote(tmp_path, monkeypatch):
    config, _, _ = _setup(tmp_path, monkeypatch, final_texts=("", "majority", "majority"))

    report = run_robotics_evaluation(config)

    assert report["status"] == "COMPLETE"
    assert report["abstentions"] == []
    assert report["replicas"][0]["episodes"][0]["output"]["final_text"] == ""
    assert report["selections"][0]["replica"] == 1
    assert report["selections"][0]["output"]["final_text"] == "majority"
    assert report["selected_successes"] == report["selected_success_rate"] == 0
    assert report["total_attempts"] == 3


def test_partially_selected_schedule_preserves_abstention_and_has_no_success_rate(
    tmp_path, monkeypatch
):
    config, _, backends = _setup(
        tmp_path, monkeypatch, final_texts=("\\boxed{42}",) * 3, rollouts=2
    )
    config = replace(
        config,
        workflow=replace(
            config.workflow,
            ensemble=replace(config.workflow.ensemble, selection_key="declared_answer"),
        ),
    )
    original = runtime_resources._FakeBackend._generate_one

    def generate(model, request):
        response = original(model, request)
        if backends[-1].reset_calls == 2 and request.messages[0]["content"].startswith("Plan"):
            return replace(response, content="No declared answer for this rollout.")
        return response

    monkeypatch.setattr(runtime_resources._FakeBackend, "_generate_one", generate)
    report = run_robotics_evaluation(config)

    assert report["status"] == "PARTIAL_SELECTION"
    assert len(report["selections"]) == len(report["abstentions"]) == 1
    assert report["selections"][0]["problem_index"] == 0
    assert report["selections"][0]["rollout_index"] == 0
    assert report["selections"][0]["replica"] == 0
    assert report["abstentions"] == [
        {
            "problem_index": 1,
            "task_uid": report["selections"][0]["task_uid"],
            "rollout_index": 1,
            "initial_state_index": 0,
            "reason": "no_eligible_candidates",
        }
    ]
    assert report["selected_successes"] == 0
    assert report["selected_success_rate"] is None
    assert report["total_attempts"] == 6
    assert report["total_policy_steps"] == 0
    assert all(len(replica["episodes"]) == 2 for replica in report["replicas"])
    assert all(backend.reset_calls == 2 and backend.close_calls == 1 for backend in backends)
    root = tmp_path / "output"
    assert json.loads((root / "ensemble.json").read_text()) == report
    assert json.loads((root / "report.json").read_text()) == report
    assert (root / "report.md").read_text() == format_report_markdown(report)


def test_durable_vote_key_matches_main_selection():
    from alphaapollo.reasoning.runtime import AgentResult
    from alphaapollo.workflows.selection import _output_key

    for text in ["plain plan", "\\boxed{42}", ""]:
        result = AgentResult(
            task_id="actual", final_text=text, turns=(), termination_reason="final"
        )
        for key in ["exact_text", "declared_answer"]:
            assert _vote_key({"kind": "agent", "final_text": text}, key) == _output_key(result, key)
    assert (
        _vote_key({"kind": "verification", "verdict": "fail", "candidate": "42"}, "exact_text")
        is None
    )


@pytest.mark.parametrize(
    ("status", "selected_successes", "abstentions", "expected_exit"),
    [
        ("NO_SELECTION", None, [{"reason": "no_eligible_candidates"}], 1),
        ("PARTIAL_SELECTION", 1, [{"reason": "no_eligible_candidates"}], 1),
        ("COMPLETE", 0, [], 0),
    ],
)
def test_cli_reports_missing_selections_without_discarding_valid_replica_outcomes(
    tmp_path, monkeypatch, capsys, status, selected_successes, abstentions, expected_exit
):
    raw, _ = _prepared_workflow_config(tmp_path)
    raw["workflow"]["ensemble"] = {"replicas": 2, "strategy": "majority_vote"}
    source = tmp_path / "run.json"
    source.write_text(json.dumps(raw), encoding="utf-8")
    report = {
        "type": "robotics_ensemble",
        "ensemble_schema_version": 2,
        "status": status,
        "selected_successes": selected_successes,
        "selected_success_rate": None if abstentions else 0.0,
        "abstentions": abstentions,
    }
    calls = []

    def evaluate(config, **kwargs):
        assert config.execution.mode == "robotics_evaluation"
        assert config.workflow.ensemble.replicas == 2
        calls.append(config)
        return report

    monkeypatch.setattr(workflow_run, "run_robotics_evaluation", evaluate)

    assert workflow_run.main(["--config", str(source), "--quiet"]) == expected_exit
    assert len(calls) == 1
    stderr = capsys.readouterr().err
    if abstentions:
        assert "1 scheduled Episode(s) have no eligible candidates" in stderr
        assert "valid replica results are preserved" in stderr
        assert "see abstentions in the ensemble report" in stderr
        assert "workflow failed" not in stderr
        assert "every Episode was invalid" not in stderr
    else:
        assert stderr == ""
