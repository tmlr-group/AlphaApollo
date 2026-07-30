from __future__ import annotations

import json
import os
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.common.environment import (
    EnvironmentComponentRegistry,
    EnvironmentConfig,
    EnvironmentFactory,
    EnvironmentToolConfig,
    SandboxSelection,
    ToolAcquisitionError,
    ToolRegistration,
    TrajectoryEnvironmentEventSink,
)
from alphaapollo.common.execution import (
    ArtifactStore,
    ExecutionContext,
    ToolRequest,
    ToolResponse,
)
from alphaapollo.common.execution.sandbox.manager import SandboxManager
from alphaapollo.common.execution.tools.specs import ToolSpec, get_tool_spec
from alphaapollo.common.trajectory import TrajectoryStore

COMMAND_SPEC = ToolSpec(
    tool_id="toy_command",
    description="Run a command through an injected toy sandbox.",
    parameters={
        "type": "object",
        "properties": {"command": {"type": "string"}},
        "required": ["command"],
    },
    source="environment integration fixture",
)


class _ToySandboxBackend:
    def __init__(self, kind: str, profile: str | None) -> None:
        self.kind = kind
        self.profile = profile
        self.commands: list[str] = []
        self.released = False

    def exec(self, command: str) -> Any:
        self.commands.append(command)
        return type(
            "ToyRecord",
            (),
            {
                "stdout": f"{self.kind}:{self.profile}:{command}",
                "stderr": "",
                "exit_code": 0,
            },
        )()

    def release(self) -> None:
        self.released = True


class _ToySandboxManager:
    def __init__(self) -> None:
        self.backends: list[_ToySandboxBackend] = []

    def acquire(self, kind: str, **kwargs: Any) -> _ToySandboxBackend:
        backend = _ToySandboxBackend(kind, kwargs.get("profile_name"))
        self.backends.append(backend)
        return backend


class _SandboxExecutor:
    def __init__(self, manager: Any, selection: SandboxSelection, tool_id: str) -> None:
        self._manager = manager
        self._selection = selection
        self._tool_id = tool_id

    def execute(
        self,
        request: ToolRequest,
        context: ExecutionContext,
    ) -> ToolResponse:
        kwargs = dict(self._selection.options)
        if self._selection.profile is not None:
            kwargs["profile_name"] = self._selection.profile
        if self._selection.kind == "podman":
            kwargs.setdefault("tool_id", request.tool_id)
        try:
            backend = self._manager.acquire(self._selection.kind, **kwargs)
        except Exception as exc:
            raise ToolAcquisitionError() from exc
        try:
            command = _command_for(request)
            record = backend.exec(command)
        finally:
            backend.release()
        return ToolResponse(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stdout=record.stdout,
            stderr=record.stderr,
            exit_code=record.exit_code,
        )


@dataclass
class _SandboxExecutorFactory:
    manager: Any

    def build(
        self,
        *,
        tool: EnvironmentToolConfig,
        sandbox: SandboxSelection | None,
    ) -> _SandboxExecutor:
        if sandbox is None:
            raise ValueError(f"tool {tool.tool_id!r} requires a sandbox selection")
        return _SandboxExecutor(self.manager, sandbox, tool.tool_id)


def _command_for(request: ToolRequest) -> str:
    if request.tool_id == "python":
        return f"python3 -c {shlex.quote(request.arguments['code'])}"
    return request.arguments["command"]


def _tool_call(tool_id: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "message": {
            "tool_calls": [
                {
                    "id": f"call-{tool_id}",
                    "type": "function",
                    "function": {
                        "name": tool_id,
                        "arguments": json.dumps(arguments),
                    },
                }
            ]
        }
    }


@pytest.mark.parametrize("kind", ["python", "cli", "podman"])
def test_environment_config_selects_injected_toy_sandbox(kind: str) -> None:
    manager = _ToySandboxManager()
    registry = EnvironmentComponentRegistry(
        tools={"toy_command": ToolRegistration(COMMAND_SPEC, "sandbox")},
        executor_factories={"sandbox": _SandboxExecutorFactory(manager)},
    )
    env = EnvironmentFactory(registry).build(
        EnvironmentConfig(
            tools=(EnvironmentToolConfig(id="toy_command"),),
            sandbox=SandboxSelection(kind=kind, profile=f"{kind}_toy"),
        )
    )
    env.init(session_id=f"toy-{kind}", actor="solver")

    result = env.step(_tool_call("toy_command", {"command": "echo 42"}))
    env.close()

    assert f"{kind}:{kind}_toy:echo 42" in result["observations"]
    assert manager.backends[0].released is True


@pytest.mark.skipif(
    os.environ.get("ALPHAAPOLLO_RUN_SANDBOX_SMOKE") != "1",
    reason="set ALPHAAPOLLO_RUN_SANDBOX_SMOKE=1 on a Docker/Podman host",
)
def test_real_isolated_python_round_trip_is_captured(tmp_path: Path) -> None:
    sandbox_kind = os.environ.get("ALPHAAPOLLO_SANDBOX_KIND", "podman")
    if sandbox_kind == "podman":
        sandbox = SandboxSelection(
            kind="podman",
            profile="podman_default",
        )
    elif sandbox_kind == "cli":
        sandbox = SandboxSelection(
            kind="cli",
            options={
                "image": "python:3.11-slim",
                "network": False,
                "workdir": "/",
            },
        )
    else:
        raise AssertionError(f"unsupported smoke sandbox kind: {sandbox_kind}")
    store = TrajectoryStore(
        jsonl_path=tmp_path / "events.jsonl",
        artifacts=ArtifactStore(tmp_path / "artifacts"),
    )
    manager = SandboxManager()
    registry = EnvironmentComponentRegistry(
        tools={"python": ToolRegistration(get_tool_spec("python"), "sandbox")},
        executor_factories={"sandbox": _SandboxExecutorFactory(manager)},
    )
    env = EnvironmentFactory(registry).build(
        EnvironmentConfig(
            execution_mode="isolated",
            tool_timeout_s=30,
            tools=(EnvironmentToolConfig(id="python"),),
            sandbox=sandbox,
        ),
        event_sink=TrajectoryEnvironmentEventSink(store),
    )
    env.init(
        session_id="real-podman-smoke",
        actor="solver",
        workspace_snapshot_ref="podman-workspace",
        initial_observation="Compute six times seven.",
    )

    result = env.step("<python_code>print(6 * 7)</python_code>")
    final = env.step("The answer is 42.")
    env.close()

    assert result["done"] is False
    assert '"stdout": "42\\n"' in result["observations"]
    assert final["done"] is True
    serialized = "\n".join(event.model_dump_json() for event in store.read_events())
    assert "real-podman-smoke" in serialized
    assert "tool_execution_completed" in serialized
    store.close()
