"""Math tools share the candidate-loop bridge; vendor runtimes remain optional."""

import os
from dataclasses import replace
from pathlib import Path

import pytest

from alphaapollo.common.execution import ExecutionContext
from alphaapollo.common.execution.tools.math import MATH_TOOL_IDS
from alphaapollo.reasoning.runtime.external.bridge.environment_socket import (
    EnvironmentSocketToolBridge,
)
from alphaapollo.reasoning.runtime.external.bridge.mcp_config import alphaapollo_bridge
from alphaapollo.workflows import resources
from alphaapollo.workflows._resources import runtime as runtime_resources
from alphaapollo.workflows.config import ResourceConfig, load_run_config

ROOT = Path(__file__).parents[3]
MODE = "final_response_with_tools"


@pytest.mark.parametrize("tool_id", MATH_TOOL_IDS)
def test_math_tool_grant_uses_tools_endpoint_and_candidate_evaluator(tool_id, tmp_path):
    config = load_run_config(ROOT / "examples/circle_packing/configs/topk.yaml")
    resource = ResourceConfig(
        type="external",
        options={
            "agent": "codex",
            "model": "fixture",
            "environment_mode": MODE,
            "tools": [tool_id],
        },
    )
    config = replace(config, runtimes={"solver": resource})
    specs = {"solver": runtime_resources._validate_runtime_resource("solver", resource)}
    resources._validate_environment_requirement(config, {})
    resolved = resources._validate_tool_composition(config, {}, specs)
    session = runtime_resources._external_session_options(
        resource, (tool_id,), where="solver", environment_backed=True
    )
    args = session["mcp_servers"]["alphaapollo"]["args"]
    assert args[-2:] == ["--tool-socket", ".alphaapollo-tools.json"]
    assert args[args.index("--tools") + 1] == tool_id
    assert session["mcp_auto_approve_tools"] == {"alphaapollo": [tool_id]}

    runtime = runtime_resources._build_external_runtime(
        resolved["solver"], environment_factory=lambda task: None
    )
    try:
        owner = runtime._tool_bridge_factory(tmp_path)
        try:
            proxy = EnvironmentSocketToolBridge(tmp_path / ".alphaapollo-tools.json")
            payload = proxy.dispatch(
                {"id": "invalid", "function": {"name": tool_id, "arguments": {}}},
                ExecutionContext(session_id="constructed-runtime"),
            ).observation_payload()
            assert payload["error"]["code"] == "invalid_arguments"
            assert not owner.errors
        finally:
            owner.close()
    finally:
        runtime.close()
    assert not (tmp_path / ".alphaapollo-tools.json").exists()


@pytest.mark.parametrize("tool_id", MATH_TOOL_IDS)
def test_parent_tool_endpoint_validates_math_arguments_without_starting_engines(tool_id, tmp_path):
    from alphaapollo.reasoning.runtime.external.bridge.tool_socket import open_runtime_tool_socket

    owner = open_runtime_tool_socket((tool_id,), tmp_path)
    try:
        bridge = EnvironmentSocketToolBridge(tmp_path / ".alphaapollo-tools.json")
        payload = bridge.dispatch(
            {"id": "invalid-arguments", "function": {"name": tool_id, "arguments": {}}},
            ExecutionContext(session_id="client"),
        ).observation_payload()
        assert payload["ok"] is False
        assert payload["error"]["code"] == "invalid_arguments"
        assert payload["error"]["attempted"] is False
        assert not owner.errors
    finally:
        owner.close()
    assert not (tmp_path / ".alphaapollo-tools.json").exists()


@pytest.mark.parametrize(
    "options",
    [
        {"environment_socket": "env.json"},
        {"timeout_s": 1},
        {"max_tool_calls": 2},
    ],
)
def test_runtime_owned_tool_endpoint_rejects_competing_owners_or_limits(options):
    with pytest.raises(ValueError):
        alphaapollo_bridge(tool_ids=("bash",), tool_socket="tools.json", **options)


def test_math_preset_expands_to_one_allowlist_for_candidate_mode():
    resource = ResourceConfig(
        type="external",
        options={
            "agent": "codex",
            "model": "fixture",
            "environment_mode": MODE,
            "tools": ["bash", "preset-math-all", "python_execute"],
        },
    )
    tools = runtime_resources._configured_runtime_tools(resource)
    assert tools == ("bash", *MATH_TOOL_IDS)
    session = runtime_resources._external_session_options(
        resource, tools, where="solver", environment_backed=True
    )
    assert session["mcp_auto_approve_tools"]["alphaapollo"] == list(tools)


@pytest.mark.parametrize("tool_id", MATH_TOOL_IDS)
def test_parent_endpoint_dispatches_selected_math_tool_and_closes_engine(
    tool_id, tmp_path, monkeypatch
):
    """Exercise catalog/socket/executor routing with only the engine replaced."""
    from alphaapollo.common.execution import ToolResponse
    from alphaapollo.common.execution.sandbox.manager import SandboxManager
    from alphaapollo.common.execution.tools import ToolCallRecord
    from alphaapollo.common.execution.tools.cgal import CgalSurfaceRemeshTool
    from alphaapollo.common.execution.tools.math import ReginaToolExecutor
    from alphaapollo.common.execution.tools.matlab import MatlabExecuteTool
    from alphaapollo.common.execution.tools.sage import SageExecuteTool
    from alphaapollo.reasoning.runtime.external.bridge.tool_socket import open_runtime_tool_socket

    calls, closed = [], []

    class Backend:
        def exec(self, command):
            calls.append(command)
            return ToolCallRecord(tool_id="bash", stdout="42\n", exit_code=0)

        def release(self):
            closed.append("sandbox")

        def copy_out(self, container_path, host_dest):
            return None

    def execute(self, request, context):
        calls.append((type(self).__name__, request.tool_id, dict(request.arguments)))
        if request.tool_id == "cgal_surface_remesh":
            assert self._workspace == tmp_path.resolve()
            assert context.timeout_s == 600
        elif request.tool_id in {"matlab_execute", "sage_execute"}:
            assert self._working_directory == tmp_path.resolve()
        return ToolResponse(call_id=request.call_id, tool_id=request.tool_id, stdout="42\n")

    def close(self):
        closed.append(type(self).__name__)

    monkeypatch.setattr(SandboxManager, "acquire", lambda *_args, **_kwargs: Backend())
    for cls in (CgalSurfaceRemeshTool, MatlabExecuteTool, ReginaToolExecutor, SageExecuteTool):
        monkeypatch.setattr(cls, "execute", execute)
        monkeypatch.setattr(cls, "close", close, raising=False)
    state = {
        "pd": [],
        "zero_crossing_components": 1,
        "crossing_count": 0,
        "component_count": 1,
        "digest": "fixture-state",
    }
    arguments = {
        "python_execute": {"code": "print(42)"},
        "cgal_surface_remesh": {
            "input_mesh": "input.ply",
            "output_mesh": "output.ply",
            "face_budget": 100,
            "focus": "quality",
            "batch_faces": 100,
            "target_edge_scale": 0.8,
            "placement_policy": "lindstrom_turk",
        },
        "matlab_execute": {"code": "disp(42)"},
        "sage_execute": {"code": "print(42)"},
        "regina_inspect": {"state": state},
        "regina_propose_or_apply": {"mode": "enumerate", "state": state},
    }[tool_id]
    monkeypatch.setenv("HTTPS_PROXY", "http://localhost:12345")
    owner = open_runtime_tool_socket((tool_id,), tmp_path)
    try:
        bridge = EnvironmentSocketToolBridge(tmp_path / ".alphaapollo-tools.json")
        result = bridge.dispatch(
            {"id": "selected", "function": {"name": tool_id, "arguments": arguments}},
            ExecutionContext(session_id="client"),
        )
        payload = result.observation_payload()
        assert payload["ok"] and payload["stdout"] == "42\n"
        assert payload["tool_id"] == tool_id
        assert len(calls) == 1
        assert not closed
        denied = bridge.dispatch(
            {
                "id": "denied",
                "function": {"name": "write", "arguments": {"path": "x", "content": "y"}},
            },
            ExecutionContext(session_id="client"),
        ).observation_payload()
        assert not denied["ok"]
        assert len(calls) == 1
        assert not owner.errors
    finally:
        owner.close()
    assert len(closed) == 1
    assert os.environ["HTTPS_PROXY"] == "http://localhost:12345"


def test_new_endpoint_supports_real_mcp_discovery_failure_guidance_and_shared_budget(tmp_path):
    """Real stdio MCP and loopback transport; invalid calls never start vendors."""
    import sys

    import anyio

    stdio = pytest.importorskip("mcp.client.stdio")
    session_module = pytest.importorskip("mcp.client.session")
    from alphaapollo.reasoning.runtime.external.bridge.tool_socket import open_runtime_tool_socket

    tools = ("bash", *MATH_TOOL_IDS)
    owner = open_runtime_tool_socket(tools, tmp_path)
    config = alphaapollo_bridge(
        tool_ids=tools, tool_socket=str(tmp_path / ".alphaapollo-tools.json")
    )
    params = stdio.StdioServerParameters(
        command=sys.executable, args=config["args"], env=config["env"]
    )

    async def run():
        async with stdio.stdio_client(params) as (read, write):
            async with session_module.ClientSession(read, write) as client:
                await client.initialize()
                assert [tool.name for tool in (await client.list_tools()).tools] == list(tools)
                for _ in range(4):
                    result = await client.call_tool("sage_execute", {})
                    assert result.isError
                    assert result.structuredContent["error"]["code"] == "invalid_arguments"
                    assert "SageMath" in result.structuredContent["guidance"]
                result = await client.call_tool("python_execute", {"code": "print(42)"})
                assert result.isError
                assert result.structuredContent["error"]["code"] == "tool_budget_exhausted"
                assert "do not retry" in result.structuredContent["guidance"]

    try:
        anyio.run(run)
        assert not owner.errors
    finally:
        owner.close()


@pytest.mark.skipif(
    os.environ.get("ALPHAAPOLLO_RUN_REAL_PODMAN") != "1",
    reason="opt-in cached rootless Podman image; never calls a model",
)
def test_real_mcp_bash_and_python_share_parent_owned_sandbox(tmp_path):
    import subprocess
    import sys

    import anyio

    from alphaapollo.reasoning.runtime.external.bridge.tool_socket import open_runtime_tool_socket

    stdio = pytest.importorskip("mcp.client.stdio")
    session_module = pytest.importorskip("mcp.client.session")

    def podman(*args):
        return subprocess.run(["podman", *args], text=True, capture_output=True, timeout=20)

    ready = podman("info", "--format", "{{.Host.Security.Rootless}}")
    if ready.returncode or ready.stdout.strip() != "true":
        pytest.skip("a running rootless Podman service is required")
    if podman("image", "exists", "python:3.11-slim").returncode:
        pytest.skip("cached python:3.11-slim image is required; do not pull for this test")
    before = podman("ps", "-aq", "--filter", "name=apollo_pod_")
    assert before.returncode == 0
    tools = ("bash", "python_execute")
    owner = open_runtime_tool_socket(tools, tmp_path)
    config = alphaapollo_bridge(
        tool_ids=tools, tool_socket=str(tmp_path / ".alphaapollo-tools.json")
    )
    params = stdio.StdioServerParameters(
        command=sys.executable, args=config["args"], env=config["env"]
    )

    async def run():
        async with stdio.stdio_client(params) as (read, write):
            async with session_module.ClientSession(read, write) as client:
                await client.initialize()
                first = await client.call_tool(
                    "bash", {"command": "printf 204 > value.txt; cat value.txt"}
                )
                assert not first.isError
                assert first.structuredContent["stdout"].strip() == "204"
                second = await client.call_tool(
                    "python_execute", {"code": "print(int(open('value.txt').read()) + 1)"}
                )
                assert not second.isError
                assert second.structuredContent["stdout"].strip() == "205"

    try:
        anyio.run(run)
        assert not owner.errors
    finally:
        owner.close()
    after = podman("ps", "-aq", "--filter", "name=apollo_pod_")
    assert after.returncode == 0
    assert set(after.stdout.splitlines()) == set(before.stdout.splitlines())
    assert not (tmp_path / ".alphaapollo-tools.json").exists()
