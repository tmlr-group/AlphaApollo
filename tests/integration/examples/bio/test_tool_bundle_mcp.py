"""Exercise the real child-process MCP entrypoint, not a direct socket substitute."""

import sys
from pathlib import Path

import anyio
import pytest

from alphaapollo.reasoning.agents.external.bridge.environment_socket import (
    RuntimeEnvironmentSocket,
)
from examples.bio.tool_bundle_config import FIRST_RELEASE_TOOL_IDS
from tests.integration.examples.bio.test_tool_bundle_runtime import setup_environment


def test_bio_specs_require_the_environment_socket_catalog():
    pytest.importorskip("mcp")
    from alphaapollo.reasoning.agents.external.bridge.mcp_server import _resolve_tools

    assert (
        tuple(
            spec.tool_id
            for spec in _resolve_tools(FIRST_RELEASE_TOOL_IDS, environment_owned=True).specs
        )
        == FIRST_RELEASE_TOOL_IDS
    )
    with pytest.raises(KeyError):
        _resolve_tools(("bio_retrieve",))


def test_unknown_external_grant_fails_before_session_creation(monkeypatch):
    from alphaapollo.reasoning.agents import external
    from alphaapollo.workflows.config import ConfigError, ResourceConfig
    from alphaapollo.workflows.setup.composition import validate_external_runtime_config

    def unexpected(*_args, **_kwargs):
        raise AssertionError("invalid grants must not construct an external session")

    monkeypatch.setattr(external, "session_factory", unexpected)
    resource = ResourceConfig(type="external", options={"agent": "claude_code", "model": "test"})
    with pytest.raises(ConfigError, match="unknown tool"):
        validate_external_runtime_config(
            resource, tool_ids=("unregistered_tool",), environment_backed=True
        )


def test_mcp_child_discovers_and_calls_runtime_owned_bio_environment(tmp_path):
    mcp = pytest.importorskip("mcp")
    from mcp.client.stdio import stdio_client

    env, backend = setup_environment(tmp_path)
    endpoint = tmp_path / "endpoint.json"
    owner = RuntimeEnvironmentSocket(env, endpoint)

    async def run():
        parameters = mcp.StdioServerParameters(
            command=sys.executable,
            args=[
                "-m",
                "alphaapollo.reasoning.agents.external.bridge.mcp_server",
                "--tools",
                "bio_retrieve",
                "--environment-socket",
                str(endpoint),
            ],
            env={"PYTHONPATH": str(Path(__file__).resolve().parents[4])},
        )
        async with stdio_client(parameters) as streams:
            async with mcp.ClientSession(*streams) as client:
                await client.initialize()
                listed = await client.list_tools()
                assert [tool.name for tool in listed.tools] == ["bio_retrieve"]
                result = await client.call_tool(
                    "bio_retrieve", {"candidate_ids": ["PERT_A"], "evidence_kinds": ["gene"]}
                )
                assert result.isError is False
                assert result.structuredContent["ok"] is True

    try:
        anyio.run(run)
        assert len(backend.requests) == 1
        assert len(owner.transitions) == 1
    finally:
        owner.close()
        env.close()
