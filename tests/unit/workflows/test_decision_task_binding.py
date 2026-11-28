"""Canonical task identity stays local and binds execution to the prepared public row."""

import hashlib
import io
import json
from pathlib import Path

import pytest

from alphaapollo.workflows import decisions
from alphaapollo.workflows.config import ConfigError

EXAMPLE = Path(__file__).resolve().parents[3] / "tests/fixtures/workflow_decisions/manifest.json"
ENDPOINT = "http://localhost/v1/systemone"
TASK = {"id": "canonical-task-02", "problem": "A public statement."}


@pytest.fixture
def manifest(tmp_path):
    data = json.loads(EXAMPLE.read_text())
    data["host"]["dataset"]["metadata_keys"] = ["public_limit"]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(data))
    return path


@pytest.fixture
def requests(monkeypatch):
    sent = []

    def respond(request, timeout):
        payload = json.loads(request.data)
        sent.append(payload)
        key, question = next(iter(payload["questions"].items()))
        choice = next(iter(question["criteria"]))
        answer = {"model": payload["model"], "answers": {key: {"type": "choice", "choice": choice}}}
        return io.BytesIO(json.dumps(answer).encode())

    monkeypatch.setattr(decisions, "urlopen", respond)
    return sent


def test_freeze_binds_id_without_loading_dataset_or_sending_id(manifest, tmp_path, requests):
    directory = tmp_path / "frozen"
    decisions.decide(manifest, TASK, directory, endpoint=ENDPOINT)
    assert json.loads((directory / "task.json").read_text()) == TASK
    status = json.loads((directory / "status.json").read_text())
    assert status["task_id"] == TASK["id"]
    assert (
        status["run_yaml_sha256"]
        == hashlib.sha256((directory / "run.yaml").read_bytes()).hexdigest()
    )
    assert requests and TASK["id"] not in json.dumps(requests)
    log = json.loads((directory / "decisions.json").read_text())
    with pytest.raises(ConfigError, match="different task"):
        decisions._advance(json.loads(manifest.read_text()), dict(TASK, id="other-id"), log)


def test_execution_uses_exact_prepared_row(manifest, tmp_path, requests, monkeypatch):
    rows = [
        dict(TASK, id="same-problem-other-id", public_limit=1),
        dict(TASK, public_limit=42, gold="private annotation"),
    ]
    (tmp_path / "tasks.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    received = []
    native_run = decisions.run_workflow

    def capture(config, *, inputs):
        received.extend(inputs)
        return native_run(config, inputs=inputs)

    monkeypatch.setattr(decisions, "run_workflow", capture)
    decisions.decide(manifest, TASK, tmp_path / "run", endpoint=ENDPOINT, execute=True)
    receipt = json.loads((tmp_path / "run/status.json").read_text())
    assert receipt["state"] == "completed" and receipt["task_id"] == TASK["id"]
    assert (
        receipt["run_yaml_sha256"]
        == hashlib.sha256((tmp_path / "run/run.yaml").read_bytes()).hexdigest()
    )
    (row,) = received
    assert (row.input_id, row.problem, dict(row.metadata)) == (
        TASK["id"],
        TASK["problem"],
        {"public_limit": 42},
    )
    assert requests and "private annotation" not in json.dumps(requests)
    assert "public_limit" not in json.dumps(requests)


@pytest.mark.parametrize(
    "task,payload,error",
    [
        (dict(TASK, id="unknown"), False, "absent"),
        (dict(TASK, problem="Different statement."), False, "differs"),
        (TASK, True, "without task_payload_path"),
    ],
)
def test_invalid_prepared_binding_stops_before_policy(
    manifest, tmp_path, requests, task, payload, error
):
    (tmp_path / "tasks.jsonl").write_text(json.dumps(dict(TASK, public_limit=42)) + "\n")
    if payload:
        data = json.loads(manifest.read_text())
        data["host"]["dataset"]["task_payload_path"] = "must-never-be-read.jsonl"
        manifest.write_text(json.dumps(data))
    directory = tmp_path / "run"
    with pytest.raises(ConfigError, match=error):
        decisions.decide(manifest, task, directory, endpoint=ENDPOINT, execute=True)
    assert not (directory / "policy").exists()
    assert json.loads((directory / "status.json").read_text())["stage"] == "validation"


@pytest.mark.parametrize("value", ["", None, 7])
def test_invalid_id_stops_before_decision(manifest, tmp_path, requests, value):
    with pytest.raises(ConfigError, match="Task id"):
        decisions.decide(manifest, dict(TASK, id=value), tmp_path / "run", endpoint=ENDPOINT)
    assert not requests
