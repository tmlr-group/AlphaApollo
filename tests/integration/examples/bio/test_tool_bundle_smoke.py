"""Configuration success must not be reported as runtime acceptance."""

import hashlib
import json
import os
from types import SimpleNamespace

import pytest

from examples.bio.tool_bundle_smoke import main
from tests.integration.examples.bio.test_tool_bundle_config import config_payload


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFO check requires POSIX")
def test_preflight_rejects_fifo_without_waiting_for_a_writer(tmp_path, capsys):
    pipe = tmp_path / "snapshot.pipe"
    os.mkfifo(pipe)
    raw = config_payload()
    raw["retrieval"]["snapshot"]["path"] = str(pipe)
    config = tmp_path / "bundle.json"
    config.write_text(json.dumps(raw))
    assert main(["--check-config", str(config)]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "configuration_failed"


def test_malformed_yaml_returns_failure_without_private_paths(tmp_path, capsys):
    config = tmp_path / "private.yaml"
    config.write_text("task_id: [")
    assert main(["--check-config", str(config)]) == 2
    report = capsys.readouterr().out
    assert json.loads(report)["status"] == "configuration_failed"
    assert str(tmp_path) not in report


@pytest.mark.parametrize(
    ("truncated", "required_tools", "status", "termination"),
    [
        (False, ("bio_retrieve",), "model_execution_passed", "final"),
        (False, ("bio_retrieve",), "model_execution_passed", "model_output"),
        (False, ("bio_retrieve",), "model_execution_incomplete", "external_error"),
        (False, ("bio_retrieve",), "model_execution_incomplete", "max_steps"),
        (True, ("bio_retrieve",), "model_execution_failed", "final"),
        # The YAML has been narrowed after the invocation; its original grants win.
        (False, ("bio_retrieve", "anndata_qc"), "model_execution_incomplete", "final"),
    ],
)
def test_model_cli_requires_complete_model_visible_science(
    tmp_path, capsys, monkeypatch, truncated, required_tools, status, termination
):
    from examples.bio import tool_bundle_runtime

    config = tmp_path / "bundle.json"
    config.write_text(json.dumps(config_payload()))
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Use the granted tools.")
    science = json.dumps({"result": {"record_count": 0}})
    payload = {"stdout": science, "exit_code": 0, "tool_id": "bio_retrieve"}
    visible = dict(payload, stdout="truncated" if truncated else science)
    transition = SimpleNamespace(
        metadata={"tool_response": payload},
        observation="<tool_response>\n" + json.dumps(visible) + "\n</tool_response>",
    )
    result = SimpleNamespace(
        termination_reason=termination,
        turns=[SimpleNamespace(environment_transition=transition)],
        metadata={"effective_tool_ids": required_tools},
    )
    options = []

    def episode(*_args, **kwargs):
        options.append(kwargs)
        return result

    monkeypatch.setattr(tool_bundle_runtime, "run_tool_bundle_episode", episode)
    assert main(
        [
            "--run-model",
            str(config),
            "--run-dir",
            str(tmp_path / "run"),
            "--agent",
            "claude_code",
            "--model",
            "test",
            "--thinking",
            "medium",
            "--prompt-file",
            str(prompt),
        ]
    ) == (0 if status == "model_execution_passed" else 2)
    assert json.loads(capsys.readouterr().out)["status"] == status
    assert options[0]["thinking"] == "medium"


def test_preflight_verifies_relative_bytes_and_reports_its_limit(tmp_path, capsys):
    payload = b"captured bytes"
    (tmp_path / "snapshot.jsonl").write_bytes(payload)
    raw = config_payload()
    raw["retrieval"]["snapshot"] = {
        "path": "snapshot.jsonl",
        "digest": "sha256:" + hashlib.sha256(payload).hexdigest(),
    }
    config = tmp_path / "bundle.yaml"
    config.write_text(json.dumps(raw))
    assert main(["--check-config", str(config)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["runtime_acceptance"] == "not_run"
    assert report["status"] == "configuration_validated"
    assert "snapshot.jsonl" not in json.dumps(report)

    (tmp_path / "snapshot.jsonl").write_bytes(b"changed")
    assert main(["--check-config", str(config)]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "configuration_failed"


@pytest.mark.parametrize("truncate_first", [False, True])
def test_parallel_calls_validate_every_model_visible_result(truncate_first):
    from alphaapollo.reasoning.runtime.external_agent_runtime import (
        _aggregate_environment_transitions,
    )
    from alphaapollo.tool_execution.environments.base import EnvironmentTransition
    from examples.bio.tool_bundle_smoke import _successful_model_tools

    transitions = []
    for index, tool in enumerate(("feature_lookup", "anndata_qc")):
        science = json.dumps({"result": {"tool": tool}})
        response = {"tool_id": tool, "exit_code": 0, "stdout": science}
        visible = dict(response)
        if truncate_first and index == 0:
            visible["stdout"] = "truncated"
        transitions.append(
            EnvironmentTransition(
                reward=0.0,
                done=False,
                observation="<tool_response>\n" + json.dumps(visible) + "\n</tool_response>",
                metadata={"tool_response": response},
            )
        )
    result = SimpleNamespace(
        turns=[
            SimpleNamespace(environment_transition=_aggregate_environment_transitions(transitions))
        ]
    )
    if truncate_first:
        with pytest.raises(ValueError):
            _successful_model_tools(result)
    else:
        assert _successful_model_tools(result) == {"feature_lookup", "anndata_qc"}
