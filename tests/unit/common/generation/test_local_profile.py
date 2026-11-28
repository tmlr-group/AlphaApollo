"""Opt-in policy, real SDK transport doubles, and unchanged generic contracts."""

from __future__ import annotations

import copy
import importlib.util
import json
import runpy
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import openai
import pytest

from alphaapollo.reasoning.agents.model import GenerationRequest, SamplingOptions
from alphaapollo.reasoning.agents.model.backends.openai_compatible import (
    OpenAICompatibleGenerationBackend,
)
from alphaapollo.reasoning.agents.model.local import LocalBudgetExceeded, file_sha256
from alphaapollo.tool_execution.control import RunControl
from alphaapollo.workflows import WorkflowInput, run_workflow
from alphaapollo.workflows.config import (
    ConfigError,
    compose_config_mapping,
    config_digest,
    parse_run_config,
)
from alphaapollo.workflows.local import local_run_record, validate_local_workflow
from alphaapollo.workflows.setup.composition import validate_composition_config

ROOT = Path(__file__).resolve().parents[4]
# Use the SDK's installed transport dependency (httpx or httpx2), without
# installing a second HTTP stack for these controlled transport fixtures.
httpx = __import__(
    next(
        cls.__module__.split(".")[0]
        for cls in openai.DefaultHttpxClient.__mro__
        if cls.__module__.startswith("httpx")
    )
)
spec = importlib.util.spec_from_file_location("local_doctor", ROOT / "scripts/doctor.py")
doctor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(doctor)


@pytest.fixture
def raw(tmp_path):
    value = compose_config_mapping(ROOT / "examples/basic/local_inference/workflow.yaml")
    value["output"]["directory"] = str(tmp_path / "run")
    return value


@pytest.fixture
def endpoint(monkeypatch):
    state = {"mode": "ok", "calls": 0, "active": 0, "maximum": 0}
    lock = threading.Lock()

    def handle(request):
        with lock:
            state["calls"] += 1
            state["active"] += 1
            state["maximum"] = max(state["maximum"], state["active"])
        try:
            time.sleep(0.01)
            assert request.url.host == "127.0.0.1"
            mode = state["mode"]
            if mode == "redirect":
                return httpx.Response(
                    307, headers={"location": "https://example.invalid/v1/chat/completions"}
                )
            if mode == "timeout":
                raise httpx.ReadTimeout("private provider body", request=request)
            if mode == "transport":
                raise httpx.ConnectError("private provider body", request=request)
            if mode in {"model_unavailable", "provider_rejected"}:
                return httpx.Response(
                    404 if mode == "model_unavailable" else 400,
                    json={"error": {"message": "private provider body"}},
                )
            payload = json.loads(request.content)
            assert payload["seed"] == 0
            return httpx.Response(
                200,
                json={
                    "id": "controlled-response",
                    "object": "chat.completion",
                    "created": 1,
                    "model": None
                    if mode == "model_identity_unavailable"
                    else "different"
                    if mode == "model_mismatch"
                    else payload["model"],
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "" if mode == "invalid_response" else "5",
                            },
                        }
                    ],
                    "usage": None
                    if mode == "missing_usage"
                    else {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                },
            )
        finally:
            with lock:
                state["active"] -= 1

    original = openai.OpenAI

    def factory(**kwargs):
        kwargs.pop("http_client").close()
        return original(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(handle)))

    monkeypatch.setattr(openai, "OpenAI", factory)
    monkeypatch.setattr(
        "alphaapollo.reasoning.agents.model.local.server_properties",
        lambda *a: {"status": "unavailable"},
    )
    return state


def options(raw):
    return raw["runtimes"]["solver"]["options"]


def test_local_identity_checks_deadline_before_artifact_open(tmp_path):
    from alphaapollo.reasoning.agents.model.local import local_identity

    control = RunControl(timeout_s=1)
    control.deadline = time.monotonic() - 1
    with pytest.raises(TimeoutError, match="deadline expired"):
        local_identity(
            {"artifact_path": str(tmp_path / "missing.gguf")},
            "http://127.0.0.1:1/v1",
            execution_control=control,
        )


def test_local_identity_probe_obeys_trial_deadline():
    from alphaapollo.reasoning.agents.model.local import local_identity

    entered, release = threading.Event(), threading.Event()

    class Properties(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            assert self.path == "/props"
            entered.set()
            release.wait(2)
            self.close_connection = True

    server = ThreadingHTTPServer(("127.0.0.1", 0), Properties)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        started = time.monotonic()
        with pytest.raises(TimeoutError, match="deadline expired"):
            local_identity(
                {},
                f"http://127.0.0.1:{server.server_port}/v1",
                execution_control=RunControl(timeout_s=0.15),
            )
        assert entered.is_set() and time.monotonic() - started < 1
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        assert not thread.is_alive()


def test_local_evidence_stops_owned_subprocess_at_trial_deadline(raw, monkeypatch):
    original_run = subprocess.run
    calls = []

    def stalled_git(argv, **kwargs):
        calls.append((argv, kwargs["timeout"]))
        return original_run([sys.executable, "-c", "import time; time.sleep(2)"], **kwargs)

    monkeypatch.setattr(subprocess, "run", stalled_git)
    started = time.monotonic()
    with pytest.raises(TimeoutError, match="deadline expired"):
        local_run_record(parse_run_config(raw), execution_control=RunControl(timeout_s=0.15))
    assert time.monotonic() - started < 1
    assert len(calls) == 1 and 0 < calls[0][1] <= 0.15


def test_bounded_sampler_admits_local_profile(raw, endpoint, tmp_path):
    from alphaapollo.integrations.hebe.adapters.prompt import WorkflowPromptSampler

    role = raw["workflow"]["roles"][0]
    role.pop("prompt_ref")
    role["system_prompt"] = "Answer briefly."
    sampler = WorkflowPromptSampler(
        parse_run_config(raw),
        role_id="solver",
        inputs=[WorkflowInput("sum", "What is 2 + 3?")],
        output_root=tmp_path / "search",
        evaluator_id="deadline-admission-fixture",
        score_result=lambda result: (float(result.output.final_text == "5"), "Public fixture"),
    )
    sample = sampler.sample_with_timeout("Answer briefly.", "What is 2 + 3?", timeout_s=5)
    assert sample.completion == "5"
    assert endpoint["calls"] == 1


@pytest.mark.parametrize("initial", ["accepted", "running"])
def test_optional_manifest_preserves_completed_history_and_recovery(
    raw, endpoint, tmp_path, monkeypatch, initial
):
    from alphaapollo.task_service.service import TaskService
    from alphaapollo.task_service.storage import atomic_json
    from alphaapollo.task_service.tasks.projections import project_run

    state = tmp_path / "state"
    folder = state / "saved"
    raw["output"]["directory"] = str(folder / "run")
    config = parse_run_config(raw)
    run_workflow(config, inputs=[WorkflowInput("saved", "What is 2 + 3?")])

    trajectory = json.loads((folder / "run/trajectories.jsonl").read_text())
    response = trajectory["turns"][0]["generation_response"]
    assert response["backend_metadata"]["local_identity"]["server_manifest"] is None

    projected = project_run(folder / "run")
    assert projected["complete"] and not projected["notices"]
    assert projected["outputs"][0]["text"] == "5"
    assert projected["usage"]["total_tokens"] == 12
    manifest = projected["identity"]["server_manifest"]
    assert manifest["sha256"] is None and manifest["backend_version"] is None
    assert all(value is None for value in manifest["serving"].values())

    registry = tmp_path / "registry.json"
    atomic_json(
        registry,
        {
            "version": 1,
            "projects": [
                {
                    "id": "local",
                    "name": "Synthetic",
                    "profiles": [],
                    "runs": [{"id": "prior", "directory": str(folder / "run")}],
                }
            ],
        },
    )
    atomic_json(
        folder / "task.json",
        {
            "id": "saved",
            "project_id": "local",
            "status": initial,
            "ownership_version": 1,
            "attempt": "nonce",
            "config_digest": config_digest(config),
            "events": [{"seq": 1, "state": initial}],
        },
    )
    monkeypatch.setattr(
        "alphaapollo.task_service.tasks.lifecycle.subprocess.Popen",
        lambda *a, **k: pytest.fail("completed evidence must not replay"),
    )
    service = TaskService(registry, state)
    try:
        assert service.view("history-local-prior")["status"] == "completed"
        recovered = service.view("saved")
        assert recovered["status"] == "completed"
        assert recovered["failure"]["category"] == "recovered_completion"
        assert recovered["evidence"]["complete"]
        assert service.worker is None
        assert endpoint["calls"] == 1
    finally:
        service.shutdown()


def test_scoped_runtime_tools_accept_supported_grants_before_dispatch(tmp_path):
    prepare = runpy.run_path(
        str(ROOT / "examples/basic/local_inference/prepare_edit_workspace.py")
    )["prepare"]
    manifest = prepare(tmp_path / "fixture")
    raw = compose_config_mapping(ROOT / "examples/basic/local_inference/scoped_edit.yaml")
    raw["environment"]["options"].update(workspace_root=manifest["root"], files=manifest["files"])
    validate_composition_config(parse_run_config(raw))
    options(raw)["tools"] = ["read", "edit", "run_tests"]
    validate_composition_config(parse_run_config(raw))
    options(raw)["tools"].append("bash")
    with pytest.raises(ConfigError):
        validate_composition_config(parse_run_config(raw))


@pytest.mark.parametrize("installed", [False, True])
def test_local_identity_does_not_inherit_enclosing_repository(
    raw, tmp_path, monkeypatch, installed
):
    from alphaapollo.workflows import local

    origin = tmp_path / (
        ".venv/site-packages/alphaapollo/__init__.py" if installed else "alphaapollo/__init__.py"
    )
    monkeypatch.setattr(local.alphaapollo, "__file__", str(origin))
    calls = []

    def git(args, **kwargs):
        calls.append(args[3:])
        result = (
            str(tmp_path)
            if args[3:] == ["rev-parse", "--show-toplevel"]
            else "revision"
            if args[3:] == ["rev-parse", "HEAD"]
            else ""
        )
        return SimpleNamespace(returncode=0, stdout=result)

    monkeypatch.setattr(local.subprocess, "run", git)
    monkeypatch.setattr(
        local.importlib.metadata,
        "distribution",
        lambda _: SimpleNamespace(version="fixture", read_text=lambda _: "{}"),
    )
    identity = local_run_record(parse_run_config(raw))["apollo"]
    assert identity["revision"] == (None if installed else "revision")
    assert identity["dirty"] is (None if installed else False)
    assert not identity["editable"]
    if installed:
        assert ["rev-parse", "HEAD"] not in calls


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_concurrency", 5),
        ("max_concurrency", True),
        ("timeout", 61),
        ("max_retries", 1),
        ("base_url", "https://example.com/v1"),
        ("base_url", "http://127.0.0.1:8080/v1?key=secret"),
    ],
)
def test_invalid_transport_before_client(raw, endpoint, field, value):
    options(raw)["backend"]["options"][field] = value
    with pytest.raises(ConfigError):
        run_workflow(parse_run_config(raw), inputs=[WorkflowInput("one", "public")])
    assert endpoint["calls"] == 0


@pytest.mark.parametrize(
    "change", ["tokens", "turns", "provider", "model", "limit", "ensemble", "inputs"]
)
def test_admission_before_generation(raw, endpoint, change):
    count = 1
    if change == "tokens":
        options(raw)["sampling"]["max_tokens"] = 257
    if change == "turns":
        options(raw)["max_turns"] = 2
    if change == "provider":
        options(raw)["sampling"]["provider_options"] = {"extra_body": {}}
    if change == "model":
        options(raw)["model"] = "wrong"
    if change == "limit":
        raw["execution"]["limit"] = 121
    if change == "ensemble":
        raw["workflow"]["ensemble"] = {"replicas": 2}
    if change == "inputs":
        count = 129
    with pytest.raises(ConfigError):
        run_workflow(
            parse_run_config(raw), inputs=[WorkflowInput(str(i), "public") for i in range(count)]
        )
    assert endpoint["calls"] == 0


def test_seed_concurrency_order_evidence_and_preservation(raw, endpoint):
    options(raw)["backend"]["options"]["max_concurrency"] = 2
    config = parse_run_config(raw)
    results = run_workflow(config, inputs=[WorkflowInput(str(i), "public") for i in range(8)])
    assert [r.input_id for r in results] == [str(i) for i in range(8)]
    assert all(r.output.final_text == "5" for r in results)
    assert endpoint["maximum"] == 2
    path = config.output.directory / "local-run.json"
    saved = path.read_text()
    assert json.loads(saved)["status"] == "completed"
    with pytest.raises(ValueError, match="empty"):
        run_workflow(config, inputs=[WorkflowInput("x", "public")])
    assert path.read_text() == saved
    assert endpoint["calls"] == 8


@pytest.mark.parametrize(
    "mode",
    [
        "transport",
        "timeout",
        "model_unavailable",
        "provider_rejected",
        "invalid_response",
        "model_mismatch",
        "model_identity_unavailable",
    ],
)
def test_diagnostic_categories_and_recovery(tmp_path, endpoint, mode):
    endpoint["mode"] = mode
    recipe = ROOT / "examples/basic/local_inference/workflow.yaml"
    report = doctor.diagnose_local(recipe, [], tmp_path / "failed")
    assert report["category"] == mode
    assert "private provider body" not in json.dumps(report)
    endpoint["mode"] = "ok"
    assert doctor.diagnose_local(recipe, [], tmp_path / "recovered")["status"] == "ok"


def test_missing_usage_is_unknown(tmp_path, endpoint):
    endpoint["mode"] = "missing_usage"
    report = doctor.diagnose_local(
        ROOT / "examples/basic/local_inference/workflow.yaml", [], tmp_path / "probe"
    )
    assert report["status"] == "ok"
    assert report["accounting"] == "unavailable"
    assert report["usage"] == {}  # Historical response contract; no zero token count is invented.


def test_digest_ignores_only_ephemeral_local_fields(raw):
    original = config_digest(parse_run_config(raw))
    profile = options(raw)["backend"]["options"]["local_profile"]
    profile.update(
        artifact_path="/tmp/model.gguf", server_manifest="/tmp/server.json", dispatch_deadline=1
    )
    assert config_digest(parse_run_config(raw)) == original
    options(raw)["backend"]["options"]["max_concurrency"] = 2
    assert config_digest(parse_run_config(raw)) != original


def test_artifact_mismatch_before_generation(raw, endpoint, tmp_path):
    artifact = tmp_path / "model.gguf"
    artifact.write_bytes(b"controlled fixture")
    profile = options(raw)["backend"]["options"]["local_profile"]
    profile["artifact_path"] = str(artifact)
    with pytest.raises(ValueError, match="checksum"):
        run_workflow(parse_run_config(raw), inputs=[WorkflowInput("one", "public")])
    assert endpoint["calls"] == 0
    assert file_sha256(artifact) != profile["artifact"]["sha256"]


def test_deadline_and_mutation_cannot_dispatch(raw, endpoint):
    backend_options = copy.deepcopy(options(raw)["backend"]["options"])
    profile = backend_options["local_profile"]
    profile["dispatch_deadline"] = time.monotonic() - 1
    backend = OpenAICompatibleGenerationBackend(**backend_options)
    identity = backend.run_identity
    profile["artifact"]["sha256"] = "0" * 64
    profile["dispatch_deadline"] = time.monotonic() + 60
    request = GenerationRequest(
        request_id="one",
        model=profile["served_model"],
        messages=[{"role": "user", "content": "public"}],
        sampling=SamplingOptions(temperature=0, max_tokens=64),
        provider_options={"seed": 0},
    )
    try:
        with pytest.raises(LocalBudgetExceeded):
            backend.generate_batch([request])
        assert identity["local_profile"]["artifact"]["sha256"] != "0" * 64
        assert endpoint["calls"] == 0
    finally:
        backend._client.close()


def test_limits_cannot_be_raised(raw):
    options(raw)["backend"]["options"]["local_profile"]["limits"]["concurrency"] = 100
    with pytest.raises(ConfigError, match="limits.concurrency"):
        validate_composition_config(parse_run_config(raw))


def test_reserved_output_boundary(raw):
    options(raw)["sampling"]["max_tokens"] = 256
    config = parse_run_config(raw)
    validate_local_workflow(config, 120)
    with pytest.raises(ConfigError, match="reserved output"):
        validate_local_workflow(config, 121)


def test_missing_git_is_unknown(raw, monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("controlled missing executable")

    monkeypatch.setattr("alphaapollo.workflows.local.subprocess.run", missing)
    record = local_run_record(parse_run_config(raw))
    assert record["apollo"]["revision"] is None
    assert record["apollo"]["dirty"] is None


def test_redirect_does_not_leave_loopback(tmp_path, endpoint):
    endpoint["mode"] = "redirect"
    report = doctor.diagnose_local(
        ROOT / "examples/basic/local_inference/workflow.yaml", [], tmp_path / "probe"
    )
    assert report["status"] == "failed"
    assert endpoint["calls"] == 1


def test_doctor_requires_profile_for_probe(tmp_path):
    with pytest.raises(SystemExit) as error:
        doctor.main(["--probe-output", str(tmp_path)])
    assert error.value.code == 2


def test_benchmark_unknown_accounting_stays_unknown():
    from examples.basic.local_inference.benchmark import summarize

    row = {
        "usage": {},
        "quality_pass": False,
        "truncated": True,
        "timing": {"service_s": 1, "dispatch_started_monotonic_s": 2, "completed_monotonic_s": 3},
        "batch_timing": {"started_monotonic_s": 2, "elapsed_s": 1},
    }
    result = summarize([row], 2)
    assert result["completion_tokens"] is None
    assert result["completion_tokens_per_s"] is None
    assert result["usage_samples"] == 0
    assert result["generation_requests_per_s"] == 1
    assert result["requests_per_s"] == 0.5


@pytest.mark.parametrize(
    "recipe,base",
    [
        ("qwen3_4b_readonly.yaml", "readonly_stream.yaml"),
        ("qwen3_4b_scoped.yaml", "scoped_edit.yaml"),
    ],
)
def test_qwen3_overlay_preserves_tool_scope_and_admission_limits(tmp_path, recipe, base):
    recipes = ROOT / "examples/basic/local_inference"
    inherited = compose_config_mapping(recipes / base)
    raw = compose_config_mapping(recipes / recipe)
    runtime = options(raw)
    backend = runtime["backend"]["options"]
    profile = backend["local_profile"]
    original = options(inherited)["backend"]["options"]
    assert runtime["model"] == profile["served_model"] == "qwen3-4b"
    assert backend["base_url"] == "http://127.0.0.1:8081/v1"
    assert profile["context_tokens"] == 4096
    assert profile["artifact"]["source"] == "Qwen/Qwen3-4B-GGUF"
    assert profile["artifact"]["sha256"] != original["local_profile"]["artifact"]["sha256"]

    # Opting into another model must not expand execution authority or budgets.
    assert raw["workflow"]["roles"] == inherited["workflow"]["roles"]
    assert raw["environment"] == inherited["environment"]
    assert profile["mode"] == original["local_profile"]["mode"]
    assert profile["limits"] == original["local_profile"]["limits"]
    assert runtime["max_turns"] == options(inherited)["max_turns"] == 4
    assert backend["max_concurrency"] == 1
    assert backend["max_retries"] == 0
    assert original["base_url"] == "http://127.0.0.1:8080/v1"
    assert options(inherited)["model"] == "qwen2.5-0.5b-instruct"

    prepare = runpy.run_path(str(recipes / "prepare_edit_workspace.py"))["prepare"]
    manifest = prepare(tmp_path / "fixture")
    raw["environment"]["options"].update(workspace_root=manifest["root"], files=manifest["files"])
    config = parse_run_config(raw)
    validate_composition_config(config)
    validate_local_workflow(config, 1)
    for change in ("tokens", "context", "turns"):
        invalid = copy.deepcopy(raw)
        changed = options(invalid)
        if change == "tokens":
            changed["sampling"]["max_tokens"] = 257
        elif change == "context":
            changed["backend"]["options"]["local_profile"]["context_tokens"] = 4097
        else:
            changed["max_turns"] = 5
        with pytest.raises(ConfigError):
            config = parse_run_config(invalid)
            validate_composition_config(config)
            validate_local_workflow(config, 1)


def test_doctor_applies_set_overrides_like_the_workflow_command(tmp_path, monkeypatch):
    """`doctor --local-config ... --set` accepts what `alpha-workflow --set` accepts."""

    monkeypatch.delenv("ALPHAAPOLLO_TEST_UNSET_BASE_URL", raising=False)
    local = ROOT / "examples/basic/local_inference"
    recipe = tmp_path / "doctor_recipe.yaml"
    recipe.write_text(
        f"""\
hydra:
  searchpath: ["file://{local}"]
defaults:
  - workflow
  - _self_
dataset:
  path: {local / "single.jsonl"}
runtimes:
  solver:
    options:
      backend:
        options:
          base_url: ${{oc.env:ALPHAAPOLLO_TEST_UNSET_BASE_URL}}
""",
        encoding="utf-8",
    )

    unresolved = doctor.diagnose_local(recipe, [], None)
    assert unresolved["status"] != "ok"
    report = doctor.diagnose_local(
        recipe, ["runtimes.solver.options.backend.options.base_url=http://127.0.0.1:8080/v1"], None
    )
    assert report["status"] == "ok", report
    assert report["mode"] == "inspect"
