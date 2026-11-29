"""The public math callable keeps exact-program approval and existing Workflow semantics."""

import hashlib
import time
from dataclasses import replace

import pytest

from alphaapollo.task_service.tasks.control import TaskControl, operation_views
from alphaapollo.tool_execution.sandbox import approved_python as sandbox
from alphaapollo.workflows.config import ConfigError, ResourceConfig
from alphaapollo.workflows.setup.domains.math import solve_math
from tests.integration.task_service.test_scoped import decide
from tests.integration.workflows.test_environment_binding import config

from ._tools import use_backend

IMAGE = "sha256:" + "a" * 64


@pytest.mark.parametrize("decision", ["allow", "deny"])
def test_public_math_retains_allow_or_deny_without_extra_dispatch(tmp_path, monkeypatch, decision):
    root = tmp_path / "workspace"
    root.mkdir()
    content = b"Solve the public equations.\n"
    (root / "problem.txt").write_bytes(content)
    cfg = replace(
        config(tmp_path, tools=("run_python",), max_turns=3),
        environment=ResourceConfig(
            "local_python",
            {
                "workspace_root": str(root),
                "files": {"problem.txt": hashlib.sha256(content).hexdigest()},
                "python_image": IMAGE,
                "max_tool_calls": 1,
            },
        ),
    )
    folder = tmp_path / "task"
    folder.mkdir()
    control = TaskControl(folder, time.monotonic() + 5)
    monkeypatch.setattr(
        sandbox, "runtime", lambda *a, **kw: (["docker", "--host", "unix:///fixture.sock"], {})
    )
    executions = []

    def execute(code, image, command, env, cancellation, timeout, name):
        executions.append(code)
        return {
            "stdout": "x=3 y=1",
            "stderr": "",
            "exit_code": 0,
            "container_removed": True,
            "image_id": image,
            "container": name,
        }

    monkeypatch.setattr(sandbox, "execute", execute)
    backend = use_backend(monkeypatch, [("run_python", {"code": "print('x=3 y=1')"})])
    responder = decide(control, decision)
    try:
        result = solve_math(cfg, task_id="math", problem="Solve the equations.", control=control)
    finally:
        responder.join(5)
    assert not responder.is_alive() and backend.closed == 1
    assert result[0].status == "completed"
    assert executions == (["print('x=3 y=1')"] if decision == "allow" else [])
    assert operation_views(folder)[0]["state"] == ("completed" if decision == "allow" else "denied")
    assert any(m.get("tool_call_id") == "domain-0" for m in backend.requests[-1].messages)


def test_wrong_environment_or_missing_approval_control_refuses(tmp_path):
    cfg = config(tmp_path)
    with pytest.raises(ConfigError, match="local_python"):
        solve_math(cfg, task_id="math", problem="Solve", control=None)
    cfg = replace(cfg, environment=ResourceConfig("local_python", {}))
    with pytest.raises(TypeError, match="approval"):
        solve_math(cfg, task_id="math", problem="Solve", control=None)
