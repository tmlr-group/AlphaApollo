from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.common.environment import (
    EnvironmentCaptureKind,
    EnvironmentComponentRegistry,
    EnvironmentConfig,
    EnvironmentConfigError,
    EnvironmentFactory,
    EnvironmentToolConfig,
    EnvironmentTrajectoryReader,
    RecordingEnvironmentEventSink,
    SandboxSelection,
    ToolAcquisitionError,
    ToolRegistration,
    TrajectoryEnvironmentEventSink,
    WorkspaceLease,
    load_environment_config,
    make_environment_run_id,
)
from alphaapollo.common.execution import (
    ArtifactStore,
    ExecutionContext,
    ToolRequest,
    ToolResponse,
)
from alphaapollo.common.execution.tools.specs import ToolSpec
from alphaapollo.common.trajectory import TrajectoryStore


def _object_schema(
    properties: dict[str, dict[str, Any]],
    *required: str,
) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(required),
    }


ECHO_SPEC = ToolSpec(
    tool_id="echo",
    description="Return a configured message.",
    parameters=_object_schema(
        {"message": {"type": "string"}},
        "message",
    ),
    source="environment test fixture",
)
ADD_SPEC = ToolSpec(
    tool_id="add",
    description="Add two finite numbers.",
    parameters=_object_schema(
        {
            "a": {"type": "number"},
            "b": {"type": "number"},
        },
        "a",
        "b",
    ),
    source="environment test fixture",
)
FAIL_SPEC = ToolSpec(
    tool_id="fail",
    description="Return a deterministic command failure.",
    parameters=_object_schema({}),
    source="environment test fixture",
)


class _ToyExecutor:
    def __init__(self, tool_id: str, closed: list[str]) -> None:
        self._tool_id = tool_id
        self._closed = closed

    def execute(
        self,
        request: ToolRequest,
        context: ExecutionContext,
    ) -> ToolResponse:
        assert request.tool_id == self._tool_id
        if request.tool_id == "echo":
            stdout = request.arguments["message"]
            exit_code = 0
        elif request.tool_id == "add":
            stdout = str(request.arguments["a"] + request.arguments["b"])
            exit_code = 0
        else:
            stdout = ""
            exit_code = 7
        return ToolResponse(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stdout=stdout,
            stderr="toy failure" if exit_code else "",
            exit_code=exit_code,
        )

    def close(self) -> None:
        self._closed.append(self._tool_id)


@dataclass
class _ToyExecutorFactory:
    builds: list[tuple[EnvironmentToolConfig, SandboxSelection | None]] = field(
        default_factory=list
    )
    closed: list[str] = field(default_factory=list)

    def build(
        self,
        *,
        tool: EnvironmentToolConfig,
        sandbox: SandboxSelection | None,
    ) -> _ToyExecutor:
        self.builds.append((tool, sandbox))
        return _ToyExecutor(tool.tool_id, self.closed)


def _registry(factory: _ToyExecutorFactory) -> EnvironmentComponentRegistry:
    return EnvironmentComponentRegistry(
        tools={
            spec.tool_id: ToolRegistration(spec=spec, executor_factory="toy")
            for spec in (ECHO_SPEC, ADD_SPEC, FAIL_SPEC)
        },
        executor_factories={"toy": factory},
    )


def _tool_call(tool_id: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "message": {
            "content": None,
            "tool_calls": [
                {
                    "id": f"call-{tool_id}",
                    "type": "function",
                    "function": {
                        "name": tool_id,
                        "arguments": json.dumps(arguments),
                    },
                }
            ],
        }
    }


def test_json_and_yaml_load_the_same_versioned_config(tmp_path: Path) -> None:
    mapping = {
        "environment": {
            "version": 1,
            "execution_mode": "isolated",
            "max_steps": 4,
            "tool_timeout_s": 12,
            "sandbox": {
                "kind": "podman",
                "profile": "toy_isolated",
                "options": {"network": False},
            },
            "tools": [
                {"id": "echo"},
                {
                    "id": "add",
                    "sandbox": {
                        "kind": "cli",
                        "profile": "toy_cli",
                    },
                },
            ],
        }
    }
    json_path = tmp_path / "environment.json"
    yaml_path = tmp_path / "environment.yaml"
    json_path.write_text(json.dumps(mapping), encoding="utf-8")
    yaml_path.write_text(
        """
environment:
  version: 1
  execution_mode: isolated
  max_steps: 4
  tool_timeout_s: 12
  sandbox:
    kind: podman
    profile: toy_isolated
    options:
      network: false
  tools:
    - id: echo
    - id: add
      sandbox:
        kind: cli
        profile: toy_cli
""",
        encoding="utf-8",
    )

    from_json = load_environment_config(json_path)
    from_yaml = load_environment_config(yaml_path)

    assert from_json == from_yaml
    assert from_json.snapshot()["tools"][0]["id"] == "echo"
    assert from_json.sandbox_for(from_json.enabled_tools()[1]) == SandboxSelection(
        kind="cli",
        profile="toy_cli",
    )


def test_invalid_or_duplicate_configuration_fails_closed() -> None:
    with pytest.raises(EnvironmentConfigError):
        load_environment_config(
            {
                "environment": {
                    "tools": [{"id": "echo"}, {"id": "echo"}],
                }
            }
        )
    with pytest.raises(EnvironmentConfigError):
        load_environment_config("environment: [not, an, object]", format="yaml")
    with pytest.raises(ValueError, match="finite and positive"):
        EnvironmentConfig(tool_timeout_s=float("inf"))


def test_factory_routes_arbitrary_structured_tools_and_records_config() -> None:
    toy_factory = _ToyExecutorFactory()
    config = EnvironmentConfig(
        execution_mode="isolated",
        tool_timeout_s=5,
        sandbox=SandboxSelection(kind="recording", profile="default-toy"),
        tools=(
            EnvironmentToolConfig(id="echo"),
            EnvironmentToolConfig(
                id="add",
                sandbox=SandboxSelection(kind="recording", profile="math-toy"),
            ),
        ),
    )
    events = RecordingEnvironmentEventSink()
    env = EnvironmentFactory(_registry(toy_factory)).build(
        config,
        event_sink=events,
    )

    _, metadata = env.reset(
        session_id="configured-tools",
        actor="solver",
        workspace_snapshot_ref="solver-workspace",
        initial_observation="Use a tool.",
    )
    echo = env.step(_tool_call("echo", {"message": "hello"}))
    add = env.step(_tool_call("add", {"a": 20, "b": 22}))
    final = env.step("The answer is 42.")
    env.close()

    assert '"stdout": "hello"' in echo["observations"]
    assert '"stdout": "42"' in add["observations"]
    assert final["done"] is True
    assert metadata["session"]["execution_mode"] == "isolated"
    assert [selection.profile for _, selection in toy_factory.builds if selection] == [
        "default-toy",
        "math-toy",
    ]
    assert sorted(toy_factory.closed) == ["add", "echo"]
    initialized = events.events[0]
    assert initialized.capture is not None
    assert initialized.capture["content"]["episode_context"][
        "environment_config"
    ] == config.snapshot()


def test_disabled_or_unregistered_tools_never_reach_executor() -> None:
    toy_factory = _ToyExecutorFactory()
    config = EnvironmentConfig(
        tools=(
            EnvironmentToolConfig(id="echo"),
            EnvironmentToolConfig(id="fail", enabled=False),
        )
    )
    env = EnvironmentFactory(_registry(toy_factory)).build(config)
    env.init(session_id="allowlist", actor="verifier")

    result = env.step(_tool_call("fail", {}))

    assert result["metadata"]["observation"]["error_stage"] == "catalog"
    assert result["metadata"]["observation"]["error_code"] == "unknown_tool"
    assert [tool.tool_id for tool, _ in toy_factory.builds] == ["echo"]

    with pytest.raises(ValueError, match="unregistered tool"):
        EnvironmentFactory(_registry(toy_factory)).build(
            EnvironmentConfig(tools=(EnvironmentToolConfig(id="missing"),))
        )


def test_nonzero_toy_tool_remains_a_nonterminal_structured_observation() -> None:
    toy_factory = _ToyExecutorFactory()
    env = EnvironmentFactory(_registry(toy_factory)).build(
        EnvironmentConfig(tools=(EnvironmentToolConfig(id="fail"),))
    )
    env.init(session_id="toy-failure", actor="solver")

    result = env.step(_tool_call("fail", {}))

    observation = result["metadata"]["observation"]
    assert result["done"] is False
    assert observation["kind"] == "tool_error"
    assert observation["attempted"] is True
    assert observation["exit_code"] == 7
    assert observation["error_code"] == "nonzero_exit"


class _ToyWorkspaceProvider:
    def __init__(self) -> None:
        self.acquired: list[tuple[str, str, str]] = []
        self.released: list[str] = []

    def acquire(
        self,
        *,
        session_id: str,
        actor: str,
        branch_id: str,
    ) -> WorkspaceLease:
        self.acquired.append((session_id, actor, branch_id))
        ref = f"toy-workspace://{session_id}/{branch_id}/{actor}"
        return WorkspaceLease(ref, lambda: self.released.append(ref))


def test_factory_acquires_distinct_solver_and_verifier_workspace_leases() -> None:
    toy_factory = _ToyExecutorFactory()
    workspaces = _ToyWorkspaceProvider()
    factory = EnvironmentFactory(_registry(toy_factory))
    config = EnvironmentConfig(tools=(EnvironmentToolConfig(id="echo"),))
    solver = factory.build(config, workspace_provider=workspaces)
    verifier = factory.build(config, workspace_provider=workspaces)

    _, solver_metadata = solver.init(
        session_id="shared-run",
        actor="solver",
        branch_id="solver",
    )
    _, verifier_metadata = verifier.init(
        session_id="shared-run",
        actor="verifier",
        branch_id="verifier",
    )
    solver_ref = solver_metadata["session"]["workspace_snapshot_ref"]
    verifier_ref = verifier_metadata["session"]["workspace_snapshot_ref"]
    assert solver_ref != verifier_ref

    solver.close()
    assert workspaces.released == [solver_ref]
    assert verifier.state.value == "active"
    verifier.close()
    assert workspaces.released == [solver_ref, verifier_ref]


class _UnavailableExecutor:
    def execute(
        self,
        request: ToolRequest,
        context: ExecutionContext,
    ) -> ToolResponse:
        raise ToolAcquisitionError("toy_unavailable", "toy sandbox unavailable")


class _UnavailableFactory:
    def build(
        self,
        *,
        tool: EnvironmentToolConfig,
        sandbox: SandboxSelection | None,
    ) -> _UnavailableExecutor:
        return _UnavailableExecutor()


def test_real_registry_acquisition_failure_is_not_marked_attempted() -> None:
    registry = EnvironmentComponentRegistry(
        tools={"echo": ToolRegistration(ECHO_SPEC, "unavailable")},
        executor_factories={"unavailable": _UnavailableFactory()},
    )
    env = EnvironmentFactory(registry).build(
        EnvironmentConfig(tools=(EnvironmentToolConfig(id="echo"),))
    )
    env.init(session_id="acquire-error", actor="solver")

    result = env.step(_tool_call("echo", {"message": "never runs"}))

    observation = result["metadata"]["observation"]
    assert observation["attempted"] is False
    assert observation["error_stage"] == "acquire"
    assert observation["error_code"] == "toy_unavailable"


def test_run_id_is_stable_and_keyed_by_condition_problem_and_seed() -> None:
    first = make_environment_run_id(
        condition="python_code",
        problem_id="aime2024-01",
        seed=7,
    )
    repeated = make_environment_run_id(
        condition="python_code",
        problem_id="aime2024-01",
        seed=7,
    )
    assert first == repeated
    assert first.startswith("environment-run-")
    assert first != make_environment_run_id(
        condition="no_tool",
        problem_id="aime2024-01",
        seed=7,
    )
    assert first != make_environment_run_id(
        condition="python_code",
        problem_id="aime2024-02",
        seed=7,
    )
    assert first != make_environment_run_id(
        condition="python_code",
        problem_id="aime2024-01",
        seed=8,
    )


def test_factory_config_snapshot_is_persisted_and_readable(tmp_path: Path) -> None:
    toy_factory = _ToyExecutorFactory()
    config = EnvironmentConfig(
        execution_mode="isolated",
        tools=(EnvironmentToolConfig(id="echo"),),
        sandbox=SandboxSelection(kind="recording", profile="trajectory-toy"),
    )
    store = TrajectoryStore(
        jsonl_path=tmp_path / "events.jsonl",
        artifacts=ArtifactStore(tmp_path / "artifacts"),
    )
    env = EnvironmentFactory(_registry(toy_factory)).build(
        config,
        event_sink=TrajectoryEnvironmentEventSink(store),
    )
    env.init(
        session_id="configured-trajectory",
        actor="solver",
        initial_observation="Say hello.",
    )
    env.step("hello")
    env.close()

    model_input = EnvironmentTrajectoryReader(store).read_session(
        "configured-trajectory"
    ).records_of(EnvironmentCaptureKind.MODEL_INPUT)[0]
    assert model_input.content["episode_context"]["environment_config"] == (
        config.snapshot()
    )
    store.close()
