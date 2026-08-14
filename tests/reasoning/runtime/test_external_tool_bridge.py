from __future__ import annotations

import json
import os
import shutil
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import anyio
import pytest

from alphaapollo.common.environment.default.environment import (
    FakeToolBridge,
    GatewayToolBridge,
    ToolBridgeResult,
)
from alphaapollo.common.execution import (
    ExecutionContext,
    ExecutionRuntime,
    ToolError,
    ToolGateway,
    ToolRequest,
    ToolResponse,
)
from alphaapollo.common.execution.tools.base import PUBLIC_TOOL_IDS, get_tool_spec
from alphaapollo.schema.models import ToolCallRecord

tool_bridge = pytest.importorskip(
    "alphaapollo.reasoning.runtime.external.tool_bridge",
    reason="the MCP tool bridge needs the optional 'mcp' extra",
)
memory = pytest.importorskip("mcp.shared.memory")

CONTEXT = ExecutionContext(session_id="mcp-bridge-test")


class _Backend:
    """A sandbox that never runs anything but answers like one that did."""

    def __init__(self, record: ToolCallRecord) -> None:
        self.record = record
        self.commands: list[str] = []

    def exec(self, command: str) -> ToolCallRecord:
        self.commands.append(command)
        return self.record

    def copy_out(self, container_path: str, host_dest: str) -> None:
        return None

    def release(self) -> None:
        return None


class _Manager:
    def __init__(self, backend: _Backend) -> None:
        self.backend = backend

    def acquire(self, kind: str, **kwargs: Any) -> _Backend:
        return self.backend


def _fake_bridge(results: Iterable[ToolBridgeResult]) -> FakeToolBridge:
    return FakeToolBridge(results)


def _gateway_bridge(
    record: ToolCallRecord, *, allowed: Iterable[str] | None = None
) -> GatewayToolBridge:
    """A bridge with the real catalog, policy, and adapters over a fake sandbox."""

    runtime = ExecutionRuntime(sandbox_manager=_Manager(_Backend(record)))  # type: ignore[arg-type]
    return GatewayToolBridge(ToolGateway(runtime=runtime), allowed_tool_ids=allowed)


def _ok_result(*, stdout: str = "hi\n", exit_code: int = 0) -> ToolBridgeResult:
    request = ToolRequest(call_id="c1", tool_id="bash", arguments={"command": "echo hi"})
    return ToolBridgeResult(
        request=request,
        response=ToolResponse(call_id="c1", tool_id="bash", stdout=stdout, exit_code=exit_code),
        record=ToolCallRecord(tool_id="bash", exit_code=exit_code),
    )


def _call(bridge: Any, name: str, arguments: dict[str, Any], **kwargs: Any) -> Any:
    """Drive one real MCP round trip against an in-memory client."""

    server = tool_bridge.build_server(bridge, CONTEXT, **kwargs)

    async def _run() -> Any:
        async with memory.create_connected_server_and_client_session(
            server, raise_exceptions=True
        ) as client:
            return await client.call_tool(name, arguments)

    return anyio.run(_run)


def _listed(bridge: Any, **kwargs: Any) -> Any:
    server = tool_bridge.build_server(bridge, CONTEXT, **kwargs)

    async def _run() -> Any:
        async with memory.create_connected_server_and_client_session(
            server, raise_exceptions=True
        ) as client:
            return await client.list_tools()

    return anyio.run(_run)


def _plain(value: Any) -> Any:
    """Independently unfreeze a spec schema, so the test does not reuse the code."""

    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def test_listed_tools_mirror_the_canonical_catalog() -> None:
    listed = _listed(_fake_bridge(()), tool_ids=("bash", "read"))

    assert [tool.name for tool in listed.tools] == ["bash", "read"]
    for tool in listed.tools:
        spec = get_tool_spec(tool.name)
        assert tool.description == spec.description
        assert tool.inputSchema == _plain(spec.parameters)


def test_every_public_tool_is_advertised_by_default() -> None:
    listed = _listed(_fake_bridge(()))

    assert [tool.name for tool in listed.tools] == list(PUBLIC_TOOL_IDS)


def test_successful_call_returns_the_canonical_observation_payload() -> None:
    bridge = _fake_bridge([_ok_result()])

    result = _call(bridge, "bash", {"command": "echo hi"}, tool_ids=("bash",))

    assert result.isError is False
    assert result.structuredContent == {
        "ok": True,
        "call_id": "c1",
        "tool_id": "bash",
        "artifacts": [],
        "stdout": "hi\n",
        "stderr": "",
        "exit_code": 0,
    }
    # The text block is the same payload, so a client that ignores structured
    # content still reads exactly what the native path puts in <tool_response>.
    assert json.loads(result.content[0].text) == result.structuredContent


def test_failed_command_is_reported_as_an_error_result() -> None:
    bridge = _fake_bridge([_ok_result(stdout="", exit_code=2)])

    result = _call(bridge, "bash", {"command": "false"}, tool_ids=("bash",))

    assert result.isError is True
    assert result.structuredContent["status"] == "failed"
    assert result.structuredContent["error"] == {
        "stage": "execute",
        "code": "nonzero_exit",
        "attempted": True,
    }


def test_pre_execution_refusal_keeps_its_stage_and_code() -> None:
    request = ToolRequest(call_id="c1", tool_id="bash", arguments={"command": "echo hi"})
    refused = ToolBridgeResult(
        request=request,
        error=ToolError(
            stage="policy",
            code="path_forbidden",
            message="tool path must stay within /workspace",
            call_id="c1",
            tool_id="bash",
        ),
    )

    result = _call(_fake_bridge([refused]), "bash", {"command": "echo hi"}, tool_ids=("bash",))

    assert result.isError is True
    assert result.structuredContent["status"] == "rejected"
    assert result.structuredContent["error"]["code"] == "path_forbidden"


def test_exhausted_tool_budget_is_reported_to_the_agent() -> None:
    runtime = ExecutionRuntime(sandbox_manager=_Manager(_Backend(ToolCallRecord(tool_id="bash"))))
    bridge = GatewayToolBridge(ToolGateway(runtime=runtime), max_tool_calls=1)  # type: ignore[arg-type]
    server = tool_bridge.build_server(bridge, CONTEXT, tool_ids=("bash",))

    async def _run() -> Any:
        async with memory.create_connected_server_and_client_session(
            server, raise_exceptions=True
        ) as client:
            await client.call_tool("bash", {"command": "echo hi"})
            return await client.call_tool("bash", {"command": "echo hi"})

    second = anyio.run(_run)

    assert second.isError is True
    assert second.structuredContent["error"]["code"] == "tool_budget_exhausted"


def test_arguments_reach_the_gateway_exactly_as_sent() -> None:
    # MCP-side schema validation is off on purpose: the catalog decides. A
    # wrongly typed argument must therefore arrive, and be rejected by us.
    bridge = _gateway_bridge(ToolCallRecord(tool_id="bash"))

    result = _call(bridge, "bash", {"command": 17}, tool_ids=("bash",))

    assert result.isError is True
    assert result.structuredContent["error"] == {
        "stage": "catalog",
        "code": "invalid_arguments",
        "message": "$.arguments.command must be a string",
        "attempted": False,
    }


def test_unknown_tool_is_rejected_by_the_catalog_not_the_protocol() -> None:
    bridge = _gateway_bridge(ToolCallRecord(tool_id="bash"))

    result = _call(bridge, "not_a_tool", {}, tool_ids=("bash",))

    assert result.isError is True
    assert result.structuredContent["error"]["code"] == "unknown_tool"


def test_call_of_an_ungranted_tool_is_refused_by_the_bridge_allowlist() -> None:
    bridge = _gateway_bridge(ToolCallRecord(tool_id="bash"), allowed=("read",))

    result = _call(bridge, "bash", {"command": "echo hi"}, tool_ids=("bash", "read"))

    assert result.isError is True
    assert result.structuredContent["error"]["code"] == "tool_not_granted"


def test_build_server_rejects_an_unknown_tool_id() -> None:
    with pytest.raises(KeyError):
        tool_bridge.build_server(_fake_bridge(()), CONTEXT, tool_ids=("not_a_tool",))


def test_build_server_refuses_to_bridge_an_internal_tool() -> None:
    with pytest.raises(ValueError, match="internal"):
        tool_bridge.build_server(_fake_bridge(()), CONTEXT, tool_ids=("python",))


def test_build_server_requires_at_least_one_tool() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        tool_bridge.build_server(_fake_bridge(()), CONTEXT, tool_ids=())


def test_build_server_rejects_a_tool_id_string() -> None:
    with pytest.raises(TypeError, match="sequence"):
        tool_bridge.build_server(_fake_bridge(()), CONTEXT, tool_ids="bash")


def test_build_server_requires_a_bridge_and_a_context() -> None:
    with pytest.raises(TypeError, match="dispatch"):
        tool_bridge.build_server(object(), CONTEXT)
    with pytest.raises(TypeError, match="ExecutionContext"):
        tool_bridge.build_server(_fake_bridge(()), "session")


def test_render_result_requires_a_bridge_result() -> None:
    with pytest.raises(TypeError, match="ToolBridgeResult"):
        tool_bridge.render_result(object())


def test_the_entrypoint_serves_the_selected_tools_over_real_stdio() -> None:
    # What an agent CLI actually spawns. No sandbox is acquired: the gateway
    # session opens lazily on the first call, so listing needs no container.
    stdio = pytest.importorskip("mcp.client.stdio")
    session = pytest.importorskip("mcp.client.session")

    params = stdio.StdioServerParameters(
        command=sys.executable,
        args=["-m", "alphaapollo.reasoning.runtime.external.tool_bridge", "--tools", "read,bash"],
    )

    async def _run() -> list[str]:
        async with stdio.stdio_client(params) as (read_stream, write_stream):
            async with session.ClientSession(read_stream, write_stream) as client:
                initialized = await client.initialize()
                assert initialized.serverInfo.name == tool_bridge.SERVER_NAME
                listed = await client.list_tools()
                return [tool.name for tool in listed.tools]

    assert anyio.run(_run) == ["read", "bash"]


@pytest.mark.skipif(
    os.environ.get("ALPHAAPOLLO_LIVE_BRIDGED_CLAUDE") != "1" or shutil.which("claude") is None,
    reason="needs ALPHAAPOLLO_LIVE_BRIDGED_CLAUDE=1, the claude CLI, and podman",
)
def test_live_claude_code_solves_a_task_with_only_bridged_tools(tmp_path: Path) -> None:
    from alphaapollo.reasoning.runtime.agent_runtime import AgentTask
    from alphaapollo.reasoning.runtime.external import ClaudeCodeSession, alphaapollo_bridge
    from alphaapollo.reasoning.runtime.external_agent_runtime import ExternalAgentRuntime

    runtime = ExternalAgentRuntime(
        lambda: ClaudeCodeSession(
            model="sonnet",
            safe_mode=False,
            tools=[],
            permission_mode="bypassPermissions",
            mcp_servers={"alphaapollo": alphaapollo_bridge(tool_ids=("bash",), timeout_s=60)},
            timeout_s=300.0,
        ),
        agent="claude_code",
        model="sonnet",
        workspace_root=tmp_path,
    )
    task = AgentTask(
        task_id="bridged-1",
        system="End with exactly: Final answer: <number>",
        prompt="Run `python -c 'print(9//3*60 + 24)'` in the shell and report what it printed.",
    )
    result = runtime.run(task)

    assert result.termination_reason == "final"
    assert "204" in result.final_text
    # Built-ins are off and MCP config is strict, so this is the only tool the
    # model had: the answer came out of AlphaApollo's sandbox, not Claude's.
    called = [call.name for turn in result.turns for call in turn.generation_response.tool_calls]
    assert called == ["mcp__alphaapollo__bash"]
    assert all(turn.generation_response.is_trainable is False for turn in result.turns)
