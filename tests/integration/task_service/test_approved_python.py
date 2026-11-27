"""Exact-code consent, capability transitions and canonical Python history."""

import copy
import hashlib
import time

import pytest
from alphacore.generation.base import (
    BackendCapabilities,
    GenerationBackend,
    GenerationResponse,
    ToolCall,
)

import alphaapollo.workflows.setup.runtime as runtime
from alphaapollo.task_service.conversations.history import completed_history, validate_history
from alphaapollo.task_service.errors import RequestError
from alphaapollo.task_service.storage import atomic_json, read_json
from alphaapollo.task_service.tasks.capabilities import python_recipe
from alphaapollo.task_service.tasks.control import TaskControl, operation_views
from alphaapollo.task_service.tasks.recovery import (
    binding,
    supports_boundary,
    supports_conversation,
)
from alphaapollo.tool_execution.tools.approved_python import ApprovedPythonExecutor
from alphaapollo.tool_execution.tools.base import ToolRequest
from alphaapollo.workflows import WorkflowInput, run_workflow
from alphaapollo.workflows.config import config_digest, parse_run_config
from alphaapollo.workflows.local import validate_local_workflow
from alphaapollo.workflows.setup.composition import validate_composition_config

from .test_conversations import conversation  # noqa: F401
from .test_recovery import boundary  # noqa: F401
from .test_scoped import CONTEXT, decide

IMAGE = "sha256:" + "a" * 64


@pytest.fixture
def python_executor(tmp_path, monkeypatch):
    from alphaapollo.tool_execution.sandbox import approved_python as sandbox

    root = tmp_path / "python-workspace"
    root.mkdir()
    (root / "examples.basic.replay.txt").write_text("Public fixture")
    files = {"examples.basic.replay.txt": hashlib.sha256(b"Public fixture").hexdigest()}
    folder = tmp_path / "python-task"
    folder.mkdir()
    control = TaskControl(folder, time.monotonic() + 5)
    calls = []
    monkeypatch.setattr(
        sandbox, "runtime", lambda image, **_: (["docker", "--host", "unix:///fixture.sock"], {})
    )

    def execute(code, image, command, env, cancellation, timeout, name):
        calls.append(code)
        return {
            "stdout": "147852",
            "stderr": "",
            "exit_code": 0,
            "container_removed": True,
            "image_id": image,
            "container": name,
        }

    monkeypatch.setattr(sandbox, "execute", execute)
    executor = ApprovedPythonExecutor(str(root), files, IMAGE, control)
    yield executor, control, calls
    executor.close()


def request(code="print(333 * 444)", identity="python-1"):
    return ToolRequest(identity, "run_python", {"code": code})


def test_exact_code_approved_once_and_deny_never_dispatches(python_executor):
    executor, control, calls = python_executor
    responder = decide(control)
    result = executor.execute(request(), CONTEXT)
    responder.join()
    assert result.stdout == "147852" and result.exit_code == 0
    assert calls == ["print(333 * 444)"]
    assert executor.preflight(request(), CONTEXT).code == "duplicate_call"
    receipt = operation_views(control.folder)[0]
    assert receipt["proposal"]["arguments"] == {"code": "print(333 * 444)"}
    assert receipt["proposal"]["scope"]["network"] == "none"
    responder = decide(control, "deny")
    assert executor.preflight(request(identity="denied"), CONTEXT).code == "permission_denied"
    responder.join()
    assert len(calls) == 1


def test_changed_program_cannot_consume_earlier_approval(python_executor):
    executor, control, calls = python_executor
    responder = decide(control)
    assert executor.preflight(request(), CONTEXT) is None
    responder.join()
    error = executor.preflight(request("print('changed')"), CONTEXT)
    assert error.code == "python_unavailable" and "stale" in error.message
    assert calls == [] and operation_views(control.folder)[0]["state"] == "stale"


@pytest.mark.parametrize(
    "arguments",
    [{"code": ""}, {"code": "x" * 8193}, {"code": "x\x00"}, {"code": "print(1)", "command": "sh"}],
)
def test_invalid_source_or_extra_authority_fails_before_approval(python_executor, arguments):
    executor, control, calls = python_executor
    assert executor.preflight(ToolRequest("invalid", "run_python", arguments), CONTEXT)
    assert not calls and not operation_views(control.folder)


def register_python(store, raw):
    recipe = python_recipe(raw, IMAGE)
    store.service.profiles[("local", "read")]["python_profile_id"] = "python"
    store.service.profiles[("local", "python")] = {"recipe": recipe}
    config = parse_run_config(recipe)
    validate_composition_config(config)
    validate_local_workflow(config, 1)
    assert supports_conversation(recipe) and not supports_boundary(recipe)
    return recipe


def test_enable_keeps_same_chat_and_requires_explicit_pinned_transition(request, monkeypatch):
    store, raw, _ = request.getfixturevalue("conversation")
    recipe = register_python(store, raw)
    source = completed_history(store.service.state / "first")
    source = {k: source[k] for k in ("task_id", "sha256")}
    with pytest.raises(ValueError, match="changed"):
        validate_history(store.service.state, source, recipe)
    before_jobs = copy.deepcopy(store.service.jobs)
    view = store.mutate("a", "enable-python", {"head": "first", "profile_id": "python"})
    assert view["id"] == "a" and view["profile_id"] == "python"
    assert store.service.jobs == before_jobs  # Enabling dispatches nothing.
    transition = view["python_transition"]
    messages = validate_history(store.service.state, source, recipe, transition)
    assert "run_python" in messages[0]["content"]
    assert messages[1:] == completed_history(store.service.state / "first")["messages"][1:]
    assert (
        store.mutate("a", "enable-python", {"head": "first", "profile_id": "python"})["id"] == "a"
    )
    changed = copy.deepcopy(recipe)
    changed["runtimes"]["solver"]["options"]["sampling"]["temperature"] = 0.23
    with pytest.raises(ValueError, match="changed"):
        validate_history(store.service.state, source, changed, transition)
    branch = store.mutate("a", "branch", {"id": "code-branch", "task_id": "first", "title": "Code"})
    assert branch["profile_id"] == "python"
    assert (
        validate_history(store.service.state, source, recipe, branch["python_transition"])
        == messages
    )
    import alphaapollo.task_service.conversations.actions as conversations

    monkeypatch.setattr(
        conversations,
        "binding",
        lambda *args: {**transition["to_binding"], "application_sha256": "changed"},
    )
    with pytest.raises(RequestError, match="cannot authorize migration"):
        store.mutate("a", "branch", {"id": "drift-branch", "task_id": "first", "title": "Drift"})


@pytest.mark.parametrize("case", ["stale", "active", "pending", "wrong_profile"])
def test_enable_refuses_stale_active_pending_or_unregistered_target(request, case):
    store, raw, _ = request.getfixturevalue("conversation")
    register_python(store, raw)
    body = {"head": "first", "profile_id": "python"}
    if case == "stale":
        body["head"] = None
    elif case == "active":
        store.service.jobs["first"]["status"] = "running"
        store.service._reconcile = lambda: None
    elif case == "wrong_profile":
        body["profile_id"] = "other"
    else:
        store.mutate(
            "a", "input", {"id": "held", "prompt": "Later", "mode": "followup", "head": "first"}
        )
    with pytest.raises(RequestError):
        store.mutate("a", "enable-python", body)
    assert store.read("a")["profile_id"] == "read"


@pytest.mark.parametrize("decision", ["allow", "deny"])
def test_canonical_python_result_or_denial_reused_without_execution(
    request, python_executor, monkeypatch, decision
):
    store, raw, _ = request.getfixturevalue("conversation")
    recipe = register_python(store, raw)
    folder = store.service.state / "code-result"
    folder.mkdir()
    recipe["output"]["directory"] = str(folder / "run")
    control = TaskControl(folder, time.monotonic() + 30)
    observed = []

    class Provider(GenerationBackend):
        capabilities = BackendCapabilities(False, False, True, "remote_engine")

        def _generate_batch(self, requests):
            observed.extend(requests)
            results = []
            for item in requests:
                tool = (
                    []
                    if len(observed) > 1
                    else [ToolCall("code-call", "run_python", '{"code":"print(333 * 444)"}')]
                )
                results.append(
                    GenerationResponse(
                        request_id=item.request_id,
                        group_id=item.group_id,
                        sample_id=item.sample_id,
                        content=""
                        if tool
                        else "147852"
                        if decision == "allow"
                        else "Denied; nothing ran.",
                        tool_calls=tool,
                        finish_reason="tool_calls" if tool else "stop",
                    )
                )
            return results

    monkeypatch.setattr(runtime, "_build_backend", lambda *a, **kw: Provider())
    responder = decide(control, decision)
    run_workflow(
        parse_run_config(recipe),
        inputs=[WorkflowInput("code-result", "Run this Python")],
        execution_control=control,
    )
    responder.join()
    identity = binding(recipe, "")
    atomic_json(
        folder / "task.json",
        {"status": "completed", "config_digest": config_digest(parse_run_config(recipe))},
    )
    atomic_json(folder / "request.json", {"recipe": recipe, "conversation": {"binding": identity}})
    before = len(python_executor[2])
    saved = completed_history(folder)
    assert validate_history(store.service.state, saved, recipe)[-1]["role"] == "assistant"
    assert len(python_executor[2]) == before == (1 if decision == "allow" else 0)
    receipt = next(
        p for p in (folder / "operations").glob("*.json") if not p.name.endswith(".decision.json")
    )
    record = read_json(receipt.parent, receipt.name)
    record["state"] = "started"
    atomic_json(receipt, record)
    with pytest.raises(ValueError, match="settled"):
        completed_history(folder)
