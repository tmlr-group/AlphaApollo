"""Operator-owned observation limits reach native and direct MCP projections."""

from __future__ import annotations

import asyncio
import json
import sys

import pytest

from alphaapollo.reasoning.runtime import AgentTask
from alphaapollo.reasoning.runtime.external.bridge.mcp_config import alphaapollo_bridge
from alphaapollo.tool_execution import ExecutionContext, ToolRequest, ToolResponse
from alphaapollo.tool_execution.environments.default import (
    MAX_OBSERVATION_STREAM_BYTES,
    FakeToolBridge,
    ToolBridgeResult,
)
from alphaapollo.tool_execution.tools import ToolCallRecord, ToolSpec
from alphaapollo.workflows.config import ConfigError, ResourceConfig
from alphaapollo.workflows.setup.resources import environment as environment_resources
from alphaapollo.workflows.setup.resources import runtime as runtime_resources

JSON_TEXT = json.dumps({"value": "界" * 800}, ensure_ascii=False)
SPEC = ToolSpec("structured_fixture", "Constructed structured output fixture", {"type": "object"})


def _result(tool_id=SPEC.tool_id):
    request = ToolRequest("fixture-call", tool_id, {})
    response = ToolResponse(
        request.call_id, request.tool_id, stdout=JSON_TEXT, stdout_format="json"
    )
    return ToolBridgeResult(
        request=request,
        response=response,
        record=ToolCallRecord(tool_id=tool_id, stdout=JSON_TEXT),
    )


@pytest.mark.parametrize("budget", [None, 4096], ids=["default", "explicit"])
def test_native_config_controls_generic_structured_projection(monkeypatch, budget):
    canonical = _result()
    monkeypatch.setattr(
        environment_resources,
        "_default_tool_bridge",
        lambda *args, **kwargs: FakeToolBridge([canonical]),
    )
    options = {} if budget is None else {"max_observation_stream_bytes": budget}
    environment_resources._validate_environment_resource(ResourceConfig("default", options))
    environment = environment_resources._build_environment(
        "default", options, AgentTask("fixture", "system", "prompt", tools=(SPEC.tool_id,))
    )
    try:
        environment.init(session_id="configured-stream", actor="fixture")
        transition = environment.step(
            {"id": canonical.request.call_id, "function": {"name": SPEC.tool_id, "arguments": {}}}
        )
        text = transition["observations"]
        payload = json.loads(
            text.removeprefix("<tool_response>\n").removesuffix("\n</tool_response>")
        )
        assert payload["ok"] is (budget is not None)
        if budget is None:
            assert payload["error"]["code"] == "observation_too_large"
            assert payload["error"]["max_bytes"] == MAX_OBSERVATION_STREAM_BYTES
            assert payload["stdout"] == ""
        else:
            assert payload["stdout"] == JSON_TEXT
        assert transition["metadata"]["tool_record"]["stdout"] == JSON_TEXT
        assert canonical.response.stdout == JSON_TEXT
    finally:
        environment.close()


@pytest.mark.parametrize("budget", [0, -1, True, None, 2 * 1024 * 1024 + 1])
def test_invalid_native_limit_is_rejected_before_bridge_construction(monkeypatch, budget):
    def forbidden(*args, **kwargs):
        raise AssertionError("invalid configuration must not acquire a bridge")

    monkeypatch.setattr(environment_resources, "_default_tool_bridge", forbidden)
    with pytest.raises(ConfigError, match="max_observation_stream_bytes"):
        environment_resources._validate_environment_resource(
            ResourceConfig("default", {"max_observation_stream_bytes": budget})
        )


def _external_options(**extra):
    return ResourceConfig(
        "external", {"agent": "codex", "model": "fixture", "tools": ["bash"], **extra}
    )


def test_external_limit_is_validated_and_reaches_direct_bridge_arguments():
    resource = _external_options(max_observation_stream_bytes=4096)
    runtime_resources._validate_external_runtime_resource(resource, where="runtimes.fixture")
    session = runtime_resources._external_session_options(
        resource, ("bash",), where="runtimes.fixture"
    )
    args = session["mcp_servers"]["alphaapollo"]["args"]
    index = args.index("--max-observation-stream-bytes")
    assert args[index + 1] == "4096"
    default_args = runtime_resources._external_session_options(
        _external_options(), ("bash",), where="runtimes.fixture"
    )["mcp_servers"]["alphaapollo"]["args"]
    assert "--max-observation-stream-bytes" not in default_args


@pytest.mark.parametrize("budget", [0, -1, True, None, 1.5])
def test_invalid_external_limit_fails_preflight(budget):
    with pytest.raises(ConfigError, match="max_observation_stream_bytes"):
        runtime_resources._validate_external_runtime_resource(
            _external_options(max_observation_stream_bytes=budget), where="runtimes.fixture"
        )


@pytest.mark.parametrize("mode", ["tool_loop", "final_response_with_tools"])
def test_external_runtime_rejects_competing_owned_projection_limit(mode):
    resource = _external_options(environment_mode=mode, max_observation_stream_bytes=4096)
    with pytest.raises(ConfigError, match="owning Environment or tool socket"):
        runtime_resources._external_session_options(
            resource, ("bash",), where="runtimes.fixture", environment_backed=True
        )


@pytest.mark.parametrize("endpoint", ["environment_socket", "tool_socket"])
def test_bridge_declaration_rejects_competing_projection_owner(endpoint):
    with pytest.raises(ValueError, match="Runtime-owned projection limits"):
        alphaapollo_bridge(
            tool_ids=("bash",), max_observation_stream_bytes=4096, **{endpoint: "endpoint.json"}
        )


@pytest.mark.parametrize("budget", [0, -1, True, 1.5])
def test_bridge_declaration_requires_a_positive_integer_limit(budget):
    with pytest.raises(ValueError, match="positive integer"):
        alphaapollo_bridge(tool_ids=("bash",), max_observation_stream_bytes=budget)


@pytest.mark.parametrize("budget", [MAX_OBSERVATION_STREAM_BYTES, 4096, None])
def test_real_mcp_round_trip_obeys_generic_projection_budget(budget):
    mcp_server = pytest.importorskip("alphaapollo.tool_execution.tools.mcp")
    memory = pytest.importorskip("mcp.shared.memory")
    canonical = _result()
    server = mcp_server.build_resolved_mcp_server(
        FakeToolBridge([canonical]),
        ExecutionContext(session_id="projection-fixture"),
        tools=mcp_server.ResolvedMCPTools((SPEC.tool_id,), specs=(SPEC,)),
        max_stream_bytes=budget,
    )

    async def scenario():
        async with memory.create_connected_server_and_client_session(
            server, raise_exceptions=True
        ) as client:
            return await client.call_tool(SPEC.tool_id, {})

    reply = asyncio.run(scenario())
    assert reply.isError is (budget == MAX_OBSERVATION_STREAM_BYTES)
    payload = reply.structuredContent
    if reply.isError:
        assert payload["error"]["code"] == "observation_too_large"
        assert payload["error"]["max_bytes"] == budget
    else:
        assert payload["stdout"] == JSON_TEXT
    assert canonical.response.stdout == JSON_TEXT
    assert canonical.record.stdout == JSON_TEXT


@pytest.mark.parametrize("budget", [None, 4096], ids=["default", "explicit"])
def test_real_stdio_cli_uses_operator_projection_budget(budget):
    stdio = pytest.importorskip("mcp.client.stdio")
    session = pytest.importorskip("mcp.client.session")
    # The actual MCP CLI and transport run with a constructed local executor;
    # no shell, provider or model endpoint is contacted.
    bootstrap = """
import json
from alphaapollo.tool_execution.environments.default import ExecutorToolBridge
from alphaapollo.tool_execution import ToolResponse
from alphaapollo.reasoning.runtime.external.bridge import mcp_server
class Executor:
    def execute(self, request, context):
        return ToolResponse(request.call_id, request.tool_id,
            stdout=json.dumps({"value": "界" * 800}, ensure_ascii=False), stdout_format="json")
mcp_server._local_tool_bridge = lambda *args, **kwargs: ExecutorToolBridge(Executor())
mcp_server.main()
"""
    arguments = ["-c", bootstrap, "--tools", "bash"]
    if budget is not None:
        arguments.extend(("--max-observation-stream-bytes", str(budget)))

    async def scenario():
        params = stdio.StdioServerParameters(command=sys.executable, args=arguments)
        async with stdio.stdio_client(params) as (read, write):
            async with session.ClientSession(read, write) as client:
                await client.initialize()
                return await client.call_tool("bash", {"command": "constructed fixture"})

    reply = asyncio.run(scenario())
    assert reply.isError is (budget is None)
    if budget is None:
        assert reply.structuredContent["error"]["max_bytes"] == MAX_OBSERVATION_STREAM_BYTES
    else:
        assert reply.structuredContent["stdout"] == JSON_TEXT


@pytest.mark.parametrize(
    "arguments",
    [
        ["--max-observation-stream-bytes", "0"],
        ["--max-observation-stream-bytes", "-1"],
        ["--max-observation-stream-bytes", "1.5"],
        ["--environment-socket", "endpoint.json", "--max-observation-stream-bytes", "4096"],
        ["--tool-socket", "endpoint.json", "--max-observation-stream-bytes", "4096"],
    ],
)
def test_invalid_cli_budget_is_rejected_before_tool_acquisition(monkeypatch, arguments):
    mcp_server = pytest.importorskip("alphaapollo.reasoning.runtime.external.bridge.mcp_server")

    def forbidden(*args, **kwargs):
        raise AssertionError("invalid CLI settings must not acquire or discover tools")

    monkeypatch.setattr(mcp_server, "_resolve_tools", forbidden)
    monkeypatch.setattr(mcp_server, "_local_tool_bridge", forbidden)
    with pytest.raises(SystemExit) as caught:
        mcp_server.main(arguments)
    assert caught.value.code == 2
