"""MCP registration consumes one validated catalog snapshot."""

from __future__ import annotations

from dataclasses import replace

import anyio
import pytest

from alphaapollo.tool_execution import ExecutionContext
from alphaapollo.tool_execution.environments.default import FakeToolBridge
from alphaapollo.tool_execution.tools import PUBLIC_TOOL_IDS, ToolSpec, get_tool_spec

mcp = pytest.importorskip("alphaapollo.tool_execution.tools.mcp")
memory = pytest.importorskip("mcp.shared.memory")

CONTEXT = ExecutionContext(session_id="resolved-mcp-tools")


def _list_tools(server):
    async def run():
        async with memory.create_connected_server_and_client_session(
            server, raise_exceptions=True
        ) as client:
            return (await client.list_tools()).tools

    return anyio.run(run)


def test_public_facade_keeps_workspace_defaults_and_explicit_catalogs():
    defaults = mcp.build_mcp_server(FakeToolBridge(()), CONTEXT)
    assert tuple(tool.name for tool in _list_tools(defaults)) == PUBLIC_TOOL_IDS
    custom = ToolSpec(tool_id="custom", description="Custom", parameters={"type": "object"})
    explicit = mcp.build_mcp_server(
        FakeToolBridge(()), CONTEXT, tool_ids=("custom",), specs=(custom,)
    )
    assert [tool.name for tool in _list_tools(explicit)] == ["custom"]
    with pytest.raises(KeyError, match="python_execute"):
        mcp.build_mcp_server(FakeToolBridge(()), CONTEXT, tool_ids=("python_execute",))


def test_registration_uses_the_resolved_snapshot_without_catalog_discovery(monkeypatch):
    selected = replace(get_tool_spec("bash"), description="Environment-specific shell")
    supplied = [get_tool_spec("read"), selected]
    tools = mcp.ResolvedMCPTools(("bash",), specs=supplied)
    supplied.clear()

    def unexpected(*args, **kwargs):
        raise AssertionError("registration must not resolve a catalog")

    class Bridge:
        tool_specs = unexpected

    monkeypatch.setattr(mcp, "get_tool_spec", unexpected)
    server = mcp.build_resolved_mcp_server(Bridge(), CONTEXT, tools=tools)
    listed = _list_tools(server)
    assert [(tool.name, tool.description) for tool in listed] == [
        ("bash", "Environment-specific shell")
    ]
    assert tools.specs == (selected,)
    assert _list_tools(server) == listed


@pytest.mark.parametrize(
    "specs,error,message",
    [
        ((), KeyError, "unknown injected tool"),
        ("bash", TypeError, "sequence of ToolSpec"),
        ((object(),), TypeError, "contain ToolSpec"),
        ((get_tool_spec("bash"),) * 2, ValueError, "unique tool ids"),
        ((replace(get_tool_spec("bash"), model_visible=False),), ValueError, "internal"),
    ],
)
def test_invalid_catalogs_fail_at_the_public_boundary(specs, error, message):
    with pytest.raises(error, match=message):
        mcp.build_mcp_server(FakeToolBridge(()), CONTEXT, tool_ids=("bash",), specs=specs)


@pytest.mark.parametrize("tool_ids", [(), "bash", b"bash"])
def test_invalid_tool_selections_fail_before_registration(tool_ids):
    with pytest.raises(ValueError, match="non-empty sequence"):
        mcp.ResolvedMCPTools(tool_ids)


def test_registration_requires_a_resolved_selection_and_selected_failure_guidance():
    with pytest.raises(TypeError, match="ResolvedMCPTools"):
        mcp.build_resolved_mcp_server(FakeToolBridge(()), CONTEXT, tools=(get_tool_spec("bash"),))
    tools = mcp.ResolvedMCPTools(("bash",))
    with pytest.raises(ValueError, match="unselected tool ids"):
        mcp.build_resolved_mcp_server(
            FakeToolBridge(()), CONTEXT, tools=tools, failure_guidance={"read": "Read again."}
        )
