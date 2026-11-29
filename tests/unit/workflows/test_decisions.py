"""Decision calls go through the real bridge, validators and policy executor."""

import io
import json
from pathlib import Path

import pytest

from alphaapollo.workflows import decisions
from alphaapollo.workflows.config import ConfigError, load_run_config

EXAMPLE = Path(__file__).resolve().parents[3] / "tests/fixtures/workflow_decisions"


def chooser(monkeypatch, choices=None, *, invalid=False, fail_at=None):
    requests = []
    choices = choices or {}

    def send(request, timeout):
        index = len(requests)
        payload = json.loads(request.data)
        requests.append(payload)
        assert timeout == 120
        assert request.get_header("Authorization") == "Bearer secret"
        assert "Authorization" not in request.headers  # urllib forwards regular headers on redirect
        if index == fail_at:
            raise TimeoutError("uncertain request")
        key, question = next(iter(payload["questions"].items()))
        node = key.rsplit("_", 1)[0]
        value = choices.get(node, next(iter(question["criteria"])))
        answer = dict(model=payload["model"], answers={key: dict(type="choice", choice=value)})
        if invalid:
            answer["model"] = "wrong-model"
        return io.BytesIO(json.dumps(answer).encode())

    monkeypatch.setattr(decisions, "urlopen", send)
    return requests


@pytest.mark.parametrize(
    "choices,steps",
    [
        ({}, ["draft", "propose"]),
        (
            dict(
                drafts="two",
                roles="two",
                review="yes",
                on_review="revise",
                revision_input="draft",
                replicas="three",
                reducer="vote",
            ),
            ["draft", "draft", "propose", "review", "revise", "deliver"],
        ),
    ],
)
def test_live_protocol_to_native_execution(tmp_path, monkeypatch, choices, steps):
    requests = chooser(monkeypatch, choices)
    output = tmp_path / "evidence"
    task = dict(problem="A different public task.")
    manifest = json.loads((EXAMPLE / "manifest.json").read_text())
    manifest["host"]["defaults"] = ["_self_"]
    manifest["host"]["dataset"]["path"] = str(EXAMPLE / "tasks.jsonl")
    manifest["host"]["runtimes"]["reviewer"]["options"]["backend"]["options"]["verdict"] = "fail"
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    original_run = decisions.run_workflow

    def observe_run(config, **kwargs):
        results = original_run(config, **kwargs)
        for branch in range(3 if choices else 1):
            assert [s.step_id for s in results[0].steps if s.branch_index == branch] == steps
        return results

    monkeypatch.setattr(decisions, "run_workflow", observe_run)
    config = decisions.decide(
        manifest_path,
        task,
        output,
        endpoint="http://localhost/v1/systemone",
        api_key="secret",
        execute=True,
    )
    assert all(r["state"]["public_problem"] == task["problem"] for r in requests)
    assert load_run_config(output / "run.yaml") == config
    status = json.loads((output / "status.json").read_text())
    assert status["state"] == "completed"
    assert status["calls"] == len(requests)
    assert "secret" not in "".join(p.read_text() for p in output.glob("*.json"))
    assert all(c["usage"] is None for c in json.loads((output / "calls.json").read_text()))
    assert config.dataset.path == EXAMPLE / "tasks.jsonl"
    policy = list((output / "policy").rglob("*.jsonl"))
    assert policy
    trace = json.loads((output / "trace.json").read_text())
    assert trace
    assert [s.id for s in config.workflow.steps][:2] == ["draft", "propose"]
    expected_replicas = 3 if choices else 1
    assert (
        config.workflow.ensemble.replicas if config.workflow.ensemble else 1
    ) == expected_replicas
    # Native persisted trajectories include actual per-branch execution steps.
    contents = "\n".join(p.read_text() for p in policy)
    assert '"draft"' in contents and '"propose"' in contents
    if choices:
        assert '"review"' in contents and '"deliver"' in contents
    with pytest.raises(FileExistsError):
        decisions.decide(
            EXAMPLE / "manifest.json", task, output, endpoint="http://localhost/v1/systemone"
        )


@pytest.mark.parametrize("mode", ["invalid", "timeout"])
def test_failures_preserve_evidence_and_stop_before_policy(tmp_path, monkeypatch, mode):
    requests = chooser(
        monkeypatch, invalid=mode == "invalid", fail_at=0 if mode == "timeout" else None
    )
    output = tmp_path / mode
    with pytest.raises(ConfigError if mode == "invalid" else TimeoutError):
        decisions.decide(
            EXAMPLE / "manifest.json",
            dict(problem="Public task"),
            output,
            endpoint="http://localhost/v1/systemone",
            api_key="secret",
            execute=True,
        )
    assert len(requests) == 1
    assert json.loads((output / "status.json").read_text())["state"] == "failed"
    assert (output / "request-000.json").is_file()
    assert (output / "response-000.json").exists() == (mode == "invalid")
    assert not (output / "policy").exists()


@pytest.mark.parametrize("seed", [2**53 + 1, -(2**53 + 1)])
def test_inexact_json_seed_stops_before_decision(tmp_path, monkeypatch, seed):
    requests = chooser(monkeypatch)
    manifest = json.loads((EXAMPLE / "manifest.json").read_text())
    manifest["host"]["execution"]["seed"] = seed
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ConfigError, match="safe integer range"):
        decisions.decide(
            path, {"problem": "Public task"}, tmp_path / "out", endpoint="http://localhost/test"
        )
    assert not requests


def test_invalid_manifest_never_calls_endpoint(tmp_path, monkeypatch):
    requests = chooser(monkeypatch)
    manifest = json.loads((EXAMPLE / "manifest.json").read_text())
    manifest["nodes"][0]["options"][0]["ops"].append(dict(op="output_step", value="missing"))
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ConfigError):
        decisions.decide(
            path,
            dict(problem="Public task"),
            tmp_path / "out",
            endpoint="http://localhost/v1/systemone",
        )
    assert not requests


def test_unknown_environment_is_rejected_before_decisions(tmp_path, monkeypatch):
    requests = chooser(monkeypatch)
    manifest = json.loads((EXAMPLE / "manifest.json").read_text())
    manifest["host"]["environment"] = {"type": "unsupported_environment"}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ConfigError, match=r"environment\.type"):
        decisions.decide(
            path, {"problem": "Public task"}, tmp_path / "out", endpoint="http://localhost"
        )
    assert not requests


def test_host_with_unresolved_defaults_is_rejected_before_decisions(tmp_path, monkeypatch):
    requests = chooser(monkeypatch)
    manifest = json.loads((EXAMPLE / "manifest.json").read_text())
    manifest["host"]["defaults"] = ["other-config", "_self_"]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ConfigError, match=r"host\.defaults"):
        decisions.decide(
            path, {"problem": "Public task"}, tmp_path / "out", endpoint="http://localhost"
        )
    assert not requests


def test_native_validation_stops_policy_after_decision(tmp_path, monkeypatch):
    chooser(monkeypatch)
    manifest = json.loads((EXAMPLE / "manifest.json").read_text())
    manifest["host"]["runtimes"]["writer"]["options"]["backend"]["options"]["unknown"] = True
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises((ConfigError, ValueError)):
        decisions.decide(
            path,
            dict(problem="Public task"),
            tmp_path / "out",
            endpoint="http://localhost/v1/systemone",
            api_key="secret",
            execute=True,
        )
    assert (tmp_path / "out/run.yaml").exists()
    assert json.loads((tmp_path / "out/status.json").read_text())["stage"] == "validation"
    assert not (tmp_path / "out/policy").exists()


def test_every_example_leaf_passes_native_admission():
    import subprocess

    program = r"""
const fs=require('node:fs'),path=require('node:path');
const {inspect}=require(path.join(process.argv[1],'bridge.cjs'));
const manifest=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
const task=JSON.parse(fs.readFileSync(process.argv[3],'utf8'));
const engine=inspect(manifest,task),configs=[];
function walk(log) {
 const state=engine.advance(log);
 if(state.config){configs.push(state.config);return;}
 const key=Object.keys(state.request.questions)[0];
 for(const choice of Object.keys(state.request.questions[key].criteria))
   walk(engine.accept(log,{model:manifest.model,answers:{[key]:{type:'choice',choice}}}));
}
walk(null);
process.stdout.write(JSON.stringify(configs));
"""
    data = subprocess.check_output(
        [
            "node",
            "-e",
            program,
            str(decisions._DRIVER.parent),
            str(EXAMPLE / "manifest.json"),
            str(EXAMPLE / "task.json"),
        ],
        text=True,
    )
    configs = json.loads(data)
    assert len(configs) == 252
    for raw in configs:
        config = decisions.parse_run_config(raw, base_dir=EXAMPLE)
        decisions.validate_composition_config(config)
        decisions.validate_local_workflow(config, input_count=1)


@pytest.mark.parametrize(
    "environment,memory",
    [
        ("text_only", None),
        (
            "default",
            {"mode": "working", "adapter": "verification", "profile": "semantic", "top_k": 2},
        ),
    ],
)
def test_resource_decisions_reach_export_and_native_validation(
    tmp_path, monkeypatch, environment, memory
):
    chooser(monkeypatch)
    manifest = json.loads((EXAMPLE / "manifest.json").read_text())
    host = manifest["host"]
    host["dataset"]["path"] = str(EXAMPLE / "tasks.jsonl")
    host["verifiers"] = {}
    host["runtimes"] = {}
    resource = dict(type="alphaapollo", options=dict(backend=dict(type="fake"), model="offline"))

    def option(id, ops):
        return dict(id=id, description=id, ops=ops)

    manifest["nodes"] = [
        dict(
            id="resources",
            question="Where should the task run?",
            options=[
                option(
                    "selected",
                    [
                        dict(op="environment", value=dict(type=environment)),
                        dict(op="memory", value=memory),
                        dict(op="runtime", id="chosen", value=resource),
                    ],
                ),
            ],
        ),
        dict(
            id="writer",
            question="Who delivers?",
            options=[
                option(
                    "writer",
                    [
                        dict(
                            op="role",
                            value=dict(
                                id="writer", kind="agent", target="chosen", system_prompt="Answer."
                            ),
                        ),
                        dict(op="step", value=dict(id="deliver", role="writer")),
                        dict(op="entry_step", value="deliver"),
                        dict(op="output_step", value="deliver"),
                    ],
                ),
            ],
        ),
    ]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    config = decisions.decide(
        path,
        dict(problem="Public task"),
        tmp_path / "out",
        endpoint="http://localhost/v1/systemone",
        api_key="secret",
    )
    assert config.environment.type == environment
    assert list(config.runtimes) == ["chosen"]
    assert (config.memory is None) == (memory is None)
    assert json.loads((tmp_path / "out/status.json").read_text())["calls"] == 0
