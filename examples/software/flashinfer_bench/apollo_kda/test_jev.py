"""Real Jev bridge/admission and KDA loop, with synthetic model and scorer I/O."""

import copy
import hashlib
import io
import json
from dataclasses import dataclass

import jev
import pytest
import run_one

from alphaapollo.workflows.config import ConfigError


@pytest.fixture
def config(tmp_path):
    task = {
        "task_id": "official-task",
        "problem": "PUBLIC KERNEL CONTRACT",
        "metadata": {"flashinfer": {"private_marker": "LOCAL-METADATA-ONLY"}},
    }
    task_file = tmp_path / "task.json"
    task_file.write_text(json.dumps(task))
    return {
        "run_id": "jev-smoke",
        "task_file": str(task_file),
        "output_directory": str(tmp_path / "old-output"),
        "rounds": 3,
        "system": "Write the complete candidate to main.py.",
        "model": "fixed-policy",
        "provider": "offline",
        "thinking": "medium",
        "max_turns": 8,
        "context_limit": 8192,
        "sampling": {"temperature": 1.0, "seed": 0},
        "pi_cli": "pi",
        "workspace_root": str(tmp_path / "workspaces"),
        "audit_directory": str(tmp_path / "audit"),
        "skills_directory": str(tmp_path / "skills"),
        "ncu_config": str(tmp_path / "ncu.json"),
        "queue_directory": str(tmp_path / "queue"),
        "timing_protocol": {"warmup_runs": 3, "iterations": 100, "num_trials": 5},
        "reuse_session": True,
    }


def chooser(monkeypatch, choice="fresh", failure=None):
    requests = []

    def send(request, timeout):
        payload = json.loads(request.data)
        requests.append(payload)
        assert timeout == 120
        assert request.get_header("Authorization") == "Bearer secret-fixture"
        assert payload["state"]["public_problem"] == "PUBLIC KERNEL CONTRACT"
        assert "LOCAL-METADATA-ONLY" not in json.dumps(payload)
        assert "official-task" not in json.dumps(payload)
        if failure == "timeout":
            raise TimeoutError("synthetic uncertain call")
        key = next(iter(payload["questions"]))
        if failure == "stale":
            key = "previous_task_question"
        response = {
            "model": payload["model"],
            "answers": {key: {"type": "choice", "choice": choice}},
        }
        if failure == "model":
            response["model"] = "different-model"
        return io.BytesIO(json.dumps(response).encode())

    monkeypatch.setattr(jev.decisions, "urlopen", send)
    return requests


def execute(config, output, **kwargs):
    return jev.select_and_run(
        config,
        output,
        model="decision-fixture",
        endpoint="http://unused/v1/systemone",
        api_key="secret-fixture",
        **kwargs,
    )


@pytest.mark.parametrize("choice", ["fresh", "retained"])
def test_selection_freezes_inputs_and_changes_only_session(config, tmp_path, monkeypatch, choice):
    from pathlib import Path

    original = copy.deepcopy(config)
    requests = chooser(monkeypatch, choice)
    monkeypatch.setattr(run_one, "run", lambda _: pytest.fail("Selection launched KDA"))
    out = tmp_path / choice
    adapted = execute(config, out)
    expected = {
        **original,
        "reuse_session": choice == "retained",
        "task_file": str(out / "task.json"),
        "output_directory": str(out / "policy"),
    }
    assert adapted == expected and config == original
    assert len(requests) == 1
    assert not (out / "policy").exists()
    assert json.loads((out / "status.json").read_text())["state"] == "prepared"
    receipt = json.loads((out / "receipt.json").read_text())
    for field, path in [
        ("task_sha256", out / "task.json"),
        ("run_yaml_sha256", out / "selection/run.yaml"),
        ("kda_config_sha256", out / "kda-config.json"),
    ]:
        assert receipt[field] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert receipt["task_id"] == "official-task"
    assert json.loads((out / "selection/calls.json").read_text())[0]["usage"] is None
    assert "secret-fixture" not in "".join(p.read_text() for p in out.rglob("*.json"))
    Path(config["task_file"]).write_text("{}")
    assert json.loads((out / "task.json").read_text())["problem"] == "PUBLIC KERNEL CONTRACT"
    with pytest.raises(FileExistsError):
        execute(original, out)


@pytest.mark.parametrize("choice", ["fresh", "retained"])
def test_complete_round_loop_preserves_source_feedback_and_budget(
    config, tmp_path, monkeypatch, choice
):
    chooser(monkeypatch, choice)
    requests, evaluations, closed, runtime_configs = [], [], [], []

    @dataclass
    class Result:
        final_text: str
        termination_reason: str = "final"

    class Runtime:
        def run_batch(self, batch):
            requests.extend(batch)
            return [Result(f"def run(): return {len(requests)}")]

        def close(self):
            closed.append(True)

    def runtime(selected):
        runtime_configs.append(copy.deepcopy(selected))
        return Runtime()

    def evaluate(selected, task, source, folder, generation):
        evaluations.append(source)
        assert task.task_id == "official-task"
        assert selected["timing_protocol"] == config["timing_protocol"]
        assert generation["seconds"] >= 0
        return {
            "correct": False,
            "metadata": {
                "flashinfer": {
                    "category": "candidate_format_error",
                    "scorable": False,
                    "candidate_error": "REPAIR THE SIGNATURE",
                }
            },
        }

    monkeypatch.setattr(run_one, "make_runtime", runtime)
    monkeypatch.setattr(run_one, "evaluate", evaluate)
    out = tmp_path / choice
    adapted = execute(config, out, execute=True)
    assert len(requests) == len(evaluations) == config["rounds"]
    assert closed == [True] and runtime_configs == [adapted]
    assert "REPAIR THE SIGNATURE" in requests[1].prompt
    assert ("PUBLIC KERNEL CONTRACT" in requests[1].prompt) == (choice == "fresh")
    if choice == "fresh":
        assert evaluations[0] in requests[1].prompt
        assert evaluations[1] in requests[2].prompt
    assert adapted["max_turns"] == config["max_turns"]
    assert json.loads((out / "status.json").read_text())["state"] == "completed"
    for index, source in enumerate(evaluations, 1):
        folder = out / "policy" / f"round-{index:02d}"
        assert (folder / "candidate.py").read_text() == source
        record = json.loads((folder / "result.json").read_text())
        assert record["source_sha256"] == hashlib.sha256(source.encode()).hexdigest()
        assert record["official_valid"] is False


@pytest.mark.parametrize(
    "failure,choice,error",
    [
        ("timeout", "fresh", TimeoutError),
        ("stale", "fresh", ConfigError),
        ("model", "fresh", ConfigError),
        (None, "unlisted", ConfigError),
    ],
)
def test_decision_failures_stop_without_fallback(
    config, tmp_path, monkeypatch, failure, choice, error
):
    requests = chooser(monkeypatch, choice, failure)
    monkeypatch.setattr(run_one, "run", lambda _: pytest.fail("Failed selection launched KDA"))
    out = tmp_path / "failed"
    with pytest.raises(error):
        execute(config, out, execute=True)
    assert len(requests) == 1 and not (out / "policy").exists()
    assert not (out / "kda-config.json").exists()
    assert json.loads((out / "status.json").read_text()) == {
        "stage": "selection",
        "state": "failed",
        "error": error.__name__,
    }
    assert (out / "selection/request-000.json").exists()


def test_out_of_contract_valid_workflow_cannot_be_silently_projected(config, tmp_path, monkeypatch):
    from dataclasses import replace

    chooser(monkeypatch)
    decide = jev.decisions.decide

    def altered(*args, **kwargs):
        selected = decide(*args, **kwargs)
        return replace(selected, execution=replace(selected.execution, samples=2))

    monkeypatch.setattr(jev.decisions, "decide", altered)
    monkeypatch.setattr(run_one, "run", lambda _: pytest.fail("Broader graph launched KDA"))
    with pytest.raises(ConfigError, match="fixed KDA"):
        execute(config, tmp_path / "altered", execute=True)


@pytest.mark.parametrize(
    "change", [{"rounds": 0}, {"rounds": True}, {"history_window": 2}, {"max_turns": 0}]
)
def test_bad_fixed_configuration_is_rejected_before_request(config, tmp_path, monkeypatch, change):
    requests = chooser(monkeypatch)
    out = tmp_path / "invalid"
    with pytest.raises((ValueError, ConfigError)):
        execute({**config, **change}, out)
    assert requests == [] and not out.exists()


def test_policy_failure_keeps_evidence_and_closes_runtime(config, tmp_path, monkeypatch):
    chooser(monkeypatch)
    closed = []

    class Runtime:
        def run_batch(self, batch):
            raise RuntimeError("synthetic policy failure")

        def close(self):
            closed.append(True)

    monkeypatch.setattr(run_one, "make_runtime", lambda _: Runtime())
    out = tmp_path / "runtime-failed"
    with pytest.raises(RuntimeError, match="synthetic policy"):
        execute(config, out, execute=True)
    assert closed == [True]
    assert json.loads((out / "status.json").read_text())["state"] == "failed"
    assert json.loads((out / "policy/status.json").read_text())["status"] == "failed"
    assert (out / "receipt.json").exists()


@pytest.mark.parametrize("choice", ["fresh", "retained"])
def test_selected_configuration_reaches_real_kda_factory(config, tmp_path, monkeypatch, choice):
    from pathlib import Path

    import session

    from alphaapollo.reasoning.agents import external_agent_runtime
    from alphaapollo.reasoning.agents.external.agents import pi

    chooser(monkeypatch, choice)
    selected = execute(config, tmp_path / choice)
    skills = [Path("/pinned/kernel-wiki"), Path("/pinned/ncu-report")]
    observed = {}
    monkeypatch.setattr(session, "verify", lambda directory: skills)
    monkeypatch.setattr(pi, "PiSession", lambda **kwargs: observed.update(session=kwargs))

    def runtime(factory, **kwargs):
        observed["runtime"] = kwargs
        factory()

    monkeypatch.setattr(external_agent_runtime, "ExternalAgentRuntime", runtime)
    session.make_runtime(selected)
    options = observed["session"]
    assert options["continuation"] == (choice == "retained")
    assert observed["runtime"]["reuse_session"] == options["continuation"]
    assert observed["runtime"]["reuse_workspace"] is True
    assert observed["runtime"]["candidate_file"] == "main.py"
    assert options["max_turns"] == config["max_turns"]
    assert options["sampling"] == config["sampling"]
    assert options["extra_args"] == ["--skill", str(skills[0]), "--skill", str(skills[1])]
    assert options["tools"][-2:] == ("ncu_profile", "ncu_report")
    assert options["mcp_servers"]["flashinfer_ncu"]["args"][-1] == config["ncu_config"]


def test_cli_selection_uses_real_http_without_starting_policy(config, tmp_path):
    import os
    import subprocess
    import sys
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from pathlib import Path

    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(payload)
            key = next(iter(payload["questions"]))
            body = json.dumps(
                {
                    "model": payload["model"],
                    "answers": {
                        key: {"type": "choice", "choice": "fresh"},
                    },
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps(config))
    output = tmp_path / "cli"
    try:
        result = subprocess.run(
            [
                sys.executable,
                str(Path(jev.__file__)),
                str(config_file),
                "--output",
                str(output),
                "--model",
                "loopback-fixture",
                "--endpoint",
                f"http://127.0.0.1:{server.server_port}/v1/systemone",
            ],
            env={**os.environ, "JEV_API_KEY": ""},
            capture_output=True,
            text=True,
            timeout=30,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    assert result.returncode == 0, result.stderr
    assert len(requests) == 1
    assert json.loads((output / "status.json").read_text())["state"] == "prepared"
    assert json.loads((output / "kda-config.json").read_text())["reuse_session"] is False
    assert not (output / "policy").exists()
