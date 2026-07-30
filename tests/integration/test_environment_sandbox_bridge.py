from __future__ import annotations

import json
import os
import shlex
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.common.environment import (
    AgentEnvironment,
    EnvironmentCaptureKind,
    EnvironmentTrajectoryReader,
    TrajectoryEnvironmentEventSink,
)
from alphaapollo.common.execution import (
    ArtifactStore,
    ExecutionContext,
    ToolRequest,
    ToolResponse,
)
from alphaapollo.common.execution.sandbox.manager import SandboxManager
from alphaapollo.common.execution.tools.catalog import ToolCatalog
from alphaapollo.common.execution.tools.specs import ToolSpec, get_tool_spec
from alphaapollo.common.trajectory import TrajectoryStore
from tests.common.environment.fakes import CanonicalTestToolBridge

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
    def __init__(self, label: str) -> None:
        self.label = label
        self.commands: list[str] = []
        self.released = False

    def exec(self, command: str) -> Any:
        self.commands.append(command)
        return type(
            "ToyRecord",
            (),
            {
                "stdout": f"{self.label}:{command}",
                "stderr": "",
                "exit_code": 0,
            },
        )()

    def release(self) -> None:
        self.released = True


class _InjectedSandboxExecutor:
    """Test-only adapter; production routing remains downstream-owned."""

    def __init__(
        self,
        *,
        manager: Any,
        kind: str,
        profile_name: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> None:
        self._manager = manager
        self._kind = kind
        self._profile_name = profile_name
        self._options = dict(options or {})
        self.backends: list[Any] = []

    def execute(
        self,
        request: ToolRequest,
        context: ExecutionContext,
    ) -> ToolResponse:
        kwargs = dict(self._options)
        if self._profile_name is not None:
            kwargs["profile_name"] = self._profile_name
        if self._kind == "podman":
            kwargs.setdefault("tool_id", request.tool_id)
        backend = self._manager.acquire(self._kind, **kwargs)
        self.backends.append(backend)
        try:
            record = backend.exec(_command_for(request))
        finally:
            backend.release()
        return ToolResponse(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stdout=record.stdout,
            stderr=record.stderr,
            exit_code=record.exit_code,
        )


class _ToySandboxManager:
    def __init__(self, label: str) -> None:
        self.label = label
        self.backends: list[_ToySandboxBackend] = []

    def acquire(self, kind: str, **kwargs: Any) -> _ToySandboxBackend:
        profile = kwargs.get("profile_name")
        suffix = f":{profile}" if profile else ""
        backend = _ToySandboxBackend(f"{self.label}:{kind}{suffix}")
        self.backends.append(backend)
        return backend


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


@pytest.mark.parametrize("downstream_label", ["python", "cli", "podman"])
def test_environment_is_agnostic_to_injected_toy_sandbox(
    downstream_label: str,
) -> None:
    manager = _ToySandboxManager("resolved-downstream")
    executor = _InjectedSandboxExecutor(
        manager=manager,
        kind=downstream_label,
        profile_name=f"{downstream_label}_toy",
    )
    env = AgentEnvironment(
        tool_bridge=CanonicalTestToolBridge(
            executor,
            catalog=ToolCatalog([COMMAND_SPEC]),
        )
    )
    env.init(session_id=f"toy-{downstream_label}", actor="solver")

    result = env.step(_tool_call("toy_command", {"command": "echo 42"}))
    env.close()

    assert (
        f"resolved-downstream:{downstream_label}:{downstream_label}_toy:echo 42"
        in result["observations"]
    )
    assert manager.backends[0].released is True


@pytest.mark.skipif(
    os.environ.get("ALPHAAPOLLO_RUN_SANDBOX_SMOKE") != "1",
    reason="set ALPHAAPOLLO_RUN_SANDBOX_SMOKE=1 on a Docker/Podman host",
)
def test_real_resolved_sandbox_round_trip_is_captured(tmp_path: Path) -> None:
    sandbox_kind = os.environ.get("ALPHAAPOLLO_SANDBOX_KIND", "podman")
    if sandbox_kind == "podman":
        executor = _InjectedSandboxExecutor(
            manager=SandboxManager(),
            kind="podman",
            profile_name="podman_default",
        )
    elif sandbox_kind == "cli":
        executor = _InjectedSandboxExecutor(
            manager=SandboxManager(),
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
    env = AgentEnvironment(
        tool_bridge=CanonicalTestToolBridge(
            executor,
            catalog=ToolCatalog([get_tool_spec("python")]),
        ),
        event_sink=TrajectoryEnvironmentEventSink(store),
        execution_mode="isolated",
        tool_timeout_s=30,
    )
    env.init(
        session_id="real-sandbox-smoke",
        actor="solver",
        workspace_snapshot_ref="resolved-workspace",
        initial_observation="Compute six times seven.",
        episode_context={
            "runtime_snapshot": {
                "task": "aime-smoke",
                "model": "fixture",
                "budget": 30,
            },
            "tool_sandbox_snapshot": {
                "resolved_kind": sandbox_kind,
            },
        },
    )

    result = env.step("<python_code>print(6 * 7)</python_code>")
    final = env.step("The answer is 42.")
    env.close()

    assert result["done"] is False
    assert '"stdout": "42\\n"' in result["observations"]
    assert final["done"] is True
    serialized = "\n".join(event.model_dump_json() for event in store.read_events())
    assert "real-sandbox-smoke" in serialized
    assert "tool_execution_completed" in serialized
    assert '"runtime_snapshot"' not in serialized
    model_input = EnvironmentTrajectoryReader(store).read_session(
        "real-sandbox-smoke"
    ).records_of(EnvironmentCaptureKind.MODEL_INPUT)[0]
    assert model_input.content["episode_context"] == {
        "runtime_snapshot": {
            "task": "aime-smoke",
            "model": "fixture",
            "budget": 30,
        },
        "tool_sandbox_snapshot": {
            "resolved_kind": sandbox_kind,
        },
    }
    store.close()
