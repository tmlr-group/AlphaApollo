from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.common.environment import GatewayToolBridge, ToolBridgeResult
from alphaapollo.common.execution import ExecutionContext, ExecutionRuntime, ToolGateway
from alphaapollo.schema.models import ToolCallRecord

PUBLIC_TOOL_IDS = ("read", "bash", "edit", "write", "grep", "find", "ls")


class _LocalWorkspaceBackend:
    """Execute real adapters locally while mapping virtual /workspace per session."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True)
        self.commands: list[str] = []
        self.released = False
        self.release_count = 0

    def exec(self, command: str) -> ToolCallRecord:
        self.commands.append(command)
        mapped = command.replace("/workspace", str(self.root))
        if mapped.startswith("python -c "):
            mapped = f"{shlex.quote(sys.executable)} -c {mapped.removeprefix('python -c ')}"
        completed = subprocess.run(
            ["bash", "-lc", mapped],
            cwd=self.root,
            check=False,
            capture_output=True,
            text=True,
        )
        return ToolCallRecord(
            tool_id="local-m4",
            stdout=completed.stdout,
            stderr=completed.stderr,
            exit_code=completed.returncode,
        )

    def copy_out(self, container_path: str, host_dest: str) -> None:
        source = Path(container_path.replace("/workspace", str(self.root)))
        shutil.copyfile(source, host_dest)

    def release(self) -> None:
        self.release_count += 1
        self.released = True


class _LocalWorkspaceManager:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.backends: list[_LocalWorkspaceBackend] = []

    def acquire(self, kind: str, **_: Any) -> _LocalWorkspaceBackend:
        assert kind == "podman"
        backend = _LocalWorkspaceBackend(self.root / f"session-{len(self.backends)}")
        self.backends.append(backend)
        return backend


def _action(tool_id: str, **arguments: object) -> dict[str, object]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": f"m4-{tool_id}",
                "type": "function",
                "function": {
                    "name": tool_id,
                    "arguments": json.dumps(arguments, separators=(",", ":")),
                },
            }
        ],
    }


def _successful(result: ToolBridgeResult, tool_id: str) -> ToolBridgeResult:
    assert result.request is not None
    assert result.request.tool_id == tool_id
    assert result.response is not None
    assert result.response.tool_id == tool_id
    assert result.response.exit_code == 0
    assert result.record is not None
    assert result.record.tool_id == tool_id
    assert result.record.exit_code == 0
    payload = result.observation_payload()
    assert payload["ok"] is True
    assert payload["tool_id"] == tool_id
    return result


def _exercise_all_tools(
    gateway: ToolGateway,
    *,
    while_open: Callable[[], None] | None = None,
) -> tuple[dict[str, ToolBridgeResult], ToolBridgeResult]:
    solver_context = ExecutionContext(
        session_id="m4-all-tools",
        branch_id="candidate/solver",
        actor="solver",
        mode="isolated",
        timeout_s=20,
    )
    verifier_context = ExecutionContext(
        session_id="m4-all-tools",
        branch_id="candidate/verifier",
        actor="verifier",
        mode="isolated",
        timeout_s=20,
    )
    solver = GatewayToolBridge(
        gateway,
        max_tool_calls=len(PUBLIC_TOOL_IDS),
        allowed_tool_ids=PUBLIC_TOOL_IDS,
    )
    verifier = GatewayToolBridge(gateway, max_tool_calls=1, allowed_tool_ids=PUBLIC_TOOL_IDS)
    results: dict[str, ToolBridgeResult] = {}
    try:
        results["write"] = solver.dispatch(
            _action(
                "write",
                path="src/example.py",
                content="value = 1\nprint(value)\n",
            ),
            solver_context,
        )
        results["read"] = solver.dispatch(_action("read", path="src/example.py"), solver_context)
        results["edit"] = solver.dispatch(
            _action(
                "edit",
                path="src/example.py",
                edits=[{"oldText": "value = 1", "newText": "value = 42"}],
            ),
            solver_context,
        )
        results["grep"] = solver.dispatch(
            _action("grep", pattern="value = 42", path=".", literal=True), solver_context
        )
        results["find"] = solver.dispatch(
            _action("find", pattern="**/*.py", path="."), solver_context
        )
        results["ls"] = solver.dispatch(_action("ls", path="src"), solver_context)
        results["bash"] = solver.dispatch(
            _action("bash", command="cat /workspace/src/example.py"), solver_context
        )
        isolated = verifier.dispatch(_action("read", path="src/example.py"), verifier_context)
        if while_open is not None:
            while_open()
    finally:
        solver.close()
        verifier.close()

    for tool_id, result in results.items():
        _successful(result, tool_id)
        assert result.record is not None
        assert result.record.sandbox is not None
        assert result.record.sandbox["actor"] == "solver"
        assert result.record.sandbox["workspace_root"] == "/workspace"

    assert results["read"].response is not None
    assert results["read"].response.stdout == "value = 1\nprint(value)\n"
    assert results["grep"].response is not None
    assert "src/example.py:1: value = 42" in results["grep"].response.stdout
    assert results["find"].response is not None
    assert results["find"].response.stdout == "src/example.py"
    assert results["ls"].response is not None
    assert results["ls"].response.stdout == "example.py"
    assert results["bash"].response is not None
    assert results["bash"].response.stdout == "value = 42\nprint(value)\n"

    assert isolated.response is not None
    assert isolated.response.exit_code == 2
    assert isolated.record is not None
    assert isolated.record.sandbox is not None
    assert isolated.record.sandbox["actor"] == "verifier"
    assert isolated.record.sandbox["tool_error"]["code"] == "path_not_found"
    assert isolated.observation_payload()["ok"] is False
    return results, isolated


def _podman(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["podman", *args],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def _require_rootless_podman() -> None:
    if os.environ.get("ALPHAAPOLLO_RUN_REAL_PODMAN") != "1":
        pytest.skip("set ALPHAAPOLLO_RUN_REAL_PODMAN=1 on a rootless-Podman host")
    if shutil.which("podman") is None:
        pytest.skip("podman CLI is not installed")
    info = _podman("info", "--format", "{{.Host.Security.Rootless}}")
    if info.returncode != 0:
        pytest.skip(f"podman is unavailable: {info.stderr.strip()}")
    if info.stdout.strip().lower() != "true":
        pytest.skip("M4 integration requires rootless Podman")


def _apollo_containers() -> set[str]:
    result = _podman("ps", "-a", "--filter", "name=apollo_pod_", "--format", "{{.Names}}")
    if result.returncode != 0:
        return set()
    return {name for name in result.stdout.splitlines() if name}


def test_all_seven_tools_share_one_production_bridge_session_and_isolate_actors(
    tmp_path: Path,
) -> None:
    manager = _LocalWorkspaceManager(tmp_path)
    gateway = ToolGateway(
        runtime=ExecutionRuntime(sandbox_manager=manager)  # type: ignore[arg-type]
    )

    def assert_open() -> None:
        assert len(manager.backends) == 2
        assert all(not backend.released for backend in manager.backends)

    _exercise_all_tools(gateway, while_open=assert_open)

    assert len(manager.backends) == 2
    assert all(backend.released for backend in manager.backends)
    assert all(backend.release_count == 1 for backend in manager.backends)
    assert (manager.backends[0].root / "src/example.py").read_text() == (
        "value = 42\nprint(value)\n"
    )
    assert not (manager.backends[1].root / "src/example.py").exists()


def test_real_podman_all_seven_tools_use_production_bridge_and_cleanup() -> None:
    _require_rootless_podman()
    containers_before = _apollo_containers()

    def assert_open() -> None:
        assert len(_apollo_containers() - containers_before) == 2

    _exercise_all_tools(ToolGateway(), while_open=assert_open)

    assert _apollo_containers() == containers_before
