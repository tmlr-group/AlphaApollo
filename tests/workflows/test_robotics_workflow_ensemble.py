"""Independent ensemble attempts through the real composition and persistence path."""

import json
from dataclasses import replace

import pytest

import alphaapollo.workflows._resources.runtime as runtime_resources
import alphaapollo.workflows._robotics.backends as robot_backends
from alphaapollo.common.execution.robotics import RobotObservation, RobotTransition
from alphaapollo.common.generation import ToolCall
from alphaapollo.workflows._robotics.ensemble import _vote_key
from alphaapollo.workflows.config import ConfigError, parse_run_config
from alphaapollo.workflows.report import format_report_markdown
from alphaapollo.workflows.robotics import run_robotics_evaluation
from tests.reasoning.robotics.methods.test_workflow_runner import _Backend
from tests.workflows.test_robotics_resources import _install_healthy_policy
from tests.workflows.test_robotics_workflow import _prepared_workflow_config


def _setup(tmp_path, monkeypatch, *, strategy="majority_vote", fail_replica=None):
    raw, _ = _prepared_workflow_config(tmp_path)
    raw["workflow"]["ensemble"] = {"replicas": 3, "strategy": strategy}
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
            else ["minority", "majority", "majority"][index]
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
    assert report["status"] == "COMPLETE"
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


def test_selection_failure_does_not_mark_a_completed_replica_failed(tmp_path, monkeypatch):
    config, _, _ = _setup(tmp_path, monkeypatch)
    config = replace(
        config,
        workflow=replace(
            config.workflow,
            ensemble=replace(config.workflow.ensemble, selection_key="declared_answer"),
        ),
    )
    with pytest.raises(ValueError, match="non-abstaining"):
        run_robotics_evaluation(config)

    report = json.loads((tmp_path / "output" / "ensemble.json").read_text())
    assert report["status"] == "FAILED"
    assert len(report["replicas"]) == 3
    assert all(replica["status"] == "COMPLETE" for replica in report["replicas"])
    assert all("error" not in replica for replica in report["replicas"])
    assert report["selections"] == []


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
