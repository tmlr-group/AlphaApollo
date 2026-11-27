"""Local container endpoint selection and approval identity contracts."""

import json
from types import SimpleNamespace

import pytest

from alphaapollo.task_service.tasks.control import operation_views
from alphaapollo.tool_execution.sandbox import approved_python as sandbox

from .test_approved_python import IMAGE, python_executor, request  # noqa: F401
from .test_scoped import CONTEXT, decide

INSPECT_RUNTIME = sandbox.runtime


def inspector(monkeypatch, context="unix:///default.sock"):
    calls = []
    monkeypatch.setattr(sandbox.shutil, "which", lambda _: "/fixture/docker")

    def inspect(argv, **options):
        calls.append((argv, options))
        output = json.dumps(context) if argv[1] == "context" else IMAGE
        return SimpleNamespace(returncode=0, stdout=output)

    monkeypatch.setattr(sandbox.subprocess, "run", inspect)
    return calls


@pytest.mark.parametrize("value", [None, ""])
def test_unset_endpoint_preserves_current_context(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("DOCKER_HOST", raising=False)
    else:
        monkeypatch.setenv("DOCKER_HOST", value)
    calls = inspector(monkeypatch)
    command, env = INSPECT_RUNTIME(IMAGE)
    assert command == ["/fixture/docker", "--host", "unix:///default.sock"]
    assert calls[0][0][1:3] == ["context", "inspect"]
    assert calls[1][0] == [*command, "image", "inspect", "--format", "{{.Id}}", IMAGE]
    assert set(env) == {"PATH", "HOME"}


def test_explicit_local_endpoint_avoids_global_context(monkeypatch):
    monkeypatch.setenv("DOCKER_HOST", "unix:///task/private.sock")
    monkeypatch.setenv("DOCKER_CONTEXT", "unrelated")
    monkeypatch.setenv("DOCKER_CONFIG", "/unrelated/credentials")
    calls = inspector(monkeypatch, context="tcp://remote:2375")
    command, env = INSPECT_RUNTIME(IMAGE)
    assert command == ["/fixture/docker", "--host", "unix:///task/private.sock"]
    assert len(calls) == 1
    assert calls[0][0] == [*command, "image", "inspect", "--format", "{{.Id}}", IMAGE]
    assert calls[0][1]["env"] == env and set(env) == {"PATH", "HOME"}


@pytest.mark.parametrize(
    "host",
    [
        "tcp://127.0.0.1:2375",
        "ssh://host",
        "unix://host/tmp/daemon.sock",
        "unix://relative.sock",
        "/tmp/daemon.sock",
        "unix:///tmp/daemon.sock?host=remote",
        "unix:///tmp/daemon.sock#fragment",
        " unix:///tmp/daemon.sock",
        "unix:///tmp/daemon.sock\n",
    ],
)
def test_invalid_explicit_endpoint_is_rejected_before_any_command(monkeypatch, host):
    monkeypatch.setenv("DOCKER_HOST", host)
    calls = inspector(monkeypatch)
    with pytest.raises(ValueError, match="local Unix-socket"):
        INSPECT_RUNTIME(IMAGE)
    assert not calls


def test_remote_current_context_is_still_refused(monkeypatch):
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    calls = inspector(monkeypatch, context="tcp://remote:2375")
    with pytest.raises(ValueError, match="remote engines"):
        INSPECT_RUNTIME(IMAGE)
    assert len(calls) == 1


def test_control_character_in_context_is_refused_before_image_lookup(monkeypatch):
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    calls = inspector(monkeypatch, context="unix:///tmp/daemon\x00.sock")
    with pytest.raises(ValueError, match="local Unix-socket"):
        INSPECT_RUNTIME(IMAGE)
    assert len(calls) == 1


def test_explicit_endpoint_drift_invalidates_program_grant(python_executor, monkeypatch):  # noqa: F811
    executor, control, executed = python_executor
    monkeypatch.setattr(sandbox, "runtime", INSPECT_RUNTIME)
    inspector(monkeypatch)
    monkeypatch.setenv("DOCKER_HOST", "unix:///task/first.sock")
    responder = decide(control)
    assert executor.preflight(request(), CONTEXT) is None
    responder.join()
    monkeypatch.setenv("DOCKER_HOST", "unix:///task/second.sock")
    error = executor.preflight(request(), CONTEXT)
    assert error.code == "python_unavailable" and "stale" in error.message
    assert not executor.grants and not executed
    assert operation_views(control.folder)[0]["state"] == "stale"
