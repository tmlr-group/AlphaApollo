"""Web tool discovery, native continuation and direct external bridge composition."""

from __future__ import annotations

import base64
import json
from dataclasses import replace
from pathlib import Path

import pytest

from alphaapollo.reasoning.agents.model.base import GenerationResponse, ToolCall
from alphaapollo.reasoning.runtime import AgentTask, AlphaApolloAgentRuntime
from alphaapollo.tool_execution.tools.web import WebToolExecutor
from alphaapollo.workflows import resources
from alphaapollo.workflows.config import ConfigError, load_run_config
from alphaapollo.workflows.setup.resources import runtime as runtime_resources

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def configured(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPHAAPOLLO_MODEL", "test-model")
    monkeypatch.setenv("ALPHAAPOLLO_WEB_ARTIFACT_DIR", str(tmp_path / "evidence"))
    monkeypatch.setenv("ALPHAAPOLLO_WEB_SEARCH_PROVIDER", "serper")
    monkeypatch.setenv("SERPER_API_KEY", "test-only")
    return load_run_config(ROOT / "examples/basic/deep_search/web.yaml")


def test_native_search_result_reaches_next_model_turn(configured, monkeypatch):
    validators = resources._validate_composition_config(configured)
    schemas = resources._runtime_tool_schemas(configured, validators, "solver")
    assert [s["function"]["name"] for s in schemas] == ["web_search", "web_fetch"]
    monkeypatch.setattr(
        WebToolExecutor,
        "_request",
        lambda *args: {
            "url": "https://google.serper.dev/search",
            "content_type": "application/json",
            "body_base64": base64.b64encode(
                json.dumps(
                    {
                        "organic": [
                            {
                                "title": "Documentation",
                                "link": "https://example.org/",
                                "snippet": "source-evidence",
                            }
                        ]
                    }
                ).encode()
            ).decode(),
        },
    )

    class Backend:
        calls = 0

        def generate_batch(self, requests):
            results = []
            for request in requests:
                if self.calls == 0:
                    calls = (
                        ToolCall(
                            id="search-1", name="web_search", arguments='{"query":"documentation"}'
                        ),
                    )
                    text = ""
                else:
                    assert "source-evidence" in str(request.messages)
                    calls, text = (), "Final answer from source-evidence."
                results.append(
                    GenerationResponse(
                        request_id=request.request_id,
                        group_id=request.group_id,
                        sample_id=request.sample_id,
                        content=text,
                        tool_calls=calls,
                        finish_reason="tool_calls" if calls else "stop",
                    )
                )
                self.calls += 1
            return results

    backend = Backend()
    runtime = AlphaApolloAgentRuntime(
        backend,
        model="test-model",
        max_turns=3,
        tools=schemas,
        environment_factory=resources._environment_factory(configured.environment),
    )
    (result,) = runtime.run_batch(
        [AgentTask("web", "Research", "Find documentation", tools=("web_search", "web_fetch"))]
    )
    assert backend.calls == 2
    assert len(result.turns) == 2
    assert result.turns[0].environment_transition.metadata["tool_record"]["tool_id"] == "web_search"


def test_missing_key_fails_before_model_construction(configured, monkeypatch):
    monkeypatch.delenv("SERPER_API_KEY")
    with pytest.raises(ConfigError, match="SERPER_API_KEY"):
        resources.validate_composition_config(configured)


def test_external_bridge_forwards_only_selected_provider(configured, monkeypatch):
    monkeypatch.setenv("EXA_API_KEY", "unselected-secret")
    from alphaapollo.workflows.config import ResourceConfig

    resource = ResourceConfig(
        type="external",
        options={
            "agent": "codex",
            "model": "test-model",
            "session": {},
        },
    )
    options = runtime_resources._external_session_options(
        resource,
        ("web_search", "web_fetch"),
        where="runtimes.solver",
    )
    env = options["mcp_servers"]["alphaapollo"]["env"]
    assert env["SERPER_API_KEY"] == "test-only"
    assert "EXA_API_KEY" not in env
    assert options["mcp_auto_approve_tools"]["alphaapollo"] == ["web_search", "web_fetch"]


def test_public_web_tools_bind_to_runtime_owned_tool_mode(configured):
    from alphaapollo.workflows.config import ResourceConfig

    resource = ResourceConfig(
        type="external",
        options={
            "agent": "pi",
            "model": "fixture",
            "environment_mode": "final_response_with_tools",
            "tools": ["web_search", "web_fetch"],
        },
    )
    runtime_resources._validate_external_runtime_resource(resource, where="runtimes.fixture")
    options = runtime_resources._external_session_options(
        resource, ("web_search", "web_fetch"), where="runtimes.fixture", environment_backed=True
    )
    arguments = options["mcp_servers"]["alphaapollo"]["args"]
    assert "--tool-socket" in arguments
    assert arguments[arguments.index("--tools") + 1] == "web_search,web_fetch"


def test_mcp_discovery_and_direct_route(configured, monkeypatch):
    from alphaapollo.reasoning.runtime.external.bridge.local_tools import (
        build_tool_bridge as _local_tool_bridge,
    )
    from alphaapollo.reasoning.runtime.external.bridge.mcp_server import _resolve_tools
    from alphaapollo.tool_execution import ExecutionContext

    specs = _resolve_tools(["web_fetch"]).specs
    monkeypatch.setattr(
        WebToolExecutor,
        "_request",
        lambda *args: {
            "url": "https://example.org/",
            "content_type": "text/plain",
            "body_base64": base64.b64encode(b"page evidence").decode(),
        },
    )
    bridge = _local_tool_bridge(["web_fetch"], specs=specs, max_tool_calls=1)
    try:
        result = bridge.dispatch(
            {
                "id": "f",
                "function": {"name": "web_fetch", "arguments": {"url": "https://example.org/"}},
            },
            ExecutionContext(session_id="mcp-web"),
        )
        assert result.record is not None
        assert json.loads(result.observation_payload()["stdout"])["text"] == "page evidence"
    finally:
        bridge.close()


@pytest.mark.parametrize(
    "provider,key_name",
    [("serper", "SERPER_API_KEY"), ("tavily", "TAVILY_API_KEY"), ("exa", "EXA_API_KEY")],
)
def test_external_bridge_only_receives_selected_provider_settings(
    configured, monkeypatch, provider, key_name
):
    from alphaapollo.tool_execution.tools.web.web_search import API_KEY_NAMES
    from alphaapollo.workflows.config import ResourceConfig

    monkeypatch.setenv("ALPHAAPOLLO_WEB_SEARCH_PROVIDER", provider)
    for name in API_KEY_NAMES.values():
        monkeypatch.setenv(name, "fixture-" + name)
    resource = ResourceConfig(type="external", options={"agent": "codex", "model": "fixture"})

    env = runtime_resources._external_session_options(
        resource, ("web_search",), where="runtimes.fixture"
    )["mcp_servers"]["alphaapollo"]["env"]

    assert env["ALPHAAPOLLO_WEB_SEARCH_PROVIDER"] == provider
    assert env[key_name] == "fixture-" + key_name
    assert set(env).intersection(API_KEY_NAMES.values()) == {key_name}


def test_fetch_only_needs_no_search_provider_and_starts_no_sandbox(configured, monkeypatch):
    from alphaapollo.common import execution
    from alphaapollo.tool_execution.tools.web.web_search import API_KEY_NAMES
    from alphaapollo.workflows.config import ResourceConfig
    from alphaapollo.workflows.setup.resources.environment import _default_tool_bridge

    for name in API_KEY_NAMES.values():
        monkeypatch.delenv(name, raising=False)
    options = {**configured.runtimes["solver"].options, "tools": ["web_fetch"]}
    runtime = replace(configured.runtimes["solver"], options=options)
    resources.validate_composition_config(replace(configured, runtimes={"solver": runtime}))

    def unavailable_sandbox(*args, **kwargs):
        raise AssertionError("a web-only grant must not construct a sandbox")

    monkeypatch.setattr(execution, "ExecutionRuntime", unavailable_sandbox)
    bridge = _default_tool_bridge(("web_fetch",), max_tool_calls=1)
    bridge.close()
    external = ResourceConfig(type="external", options={"agent": "codex", "model": "fixture"})
    env = runtime_resources._external_session_options(
        external, ("web_fetch",), where="runtimes.fixture"
    )["mcp_servers"]["alphaapollo"]["env"]
    assert not set(env).intersection(API_KEY_NAMES.values())


def test_mixed_web_and_sandbox_grants_share_a_budget_and_close_once(configured, monkeypatch):
    from alphaapollo.tool_execution import ExecutionContext
    from alphaapollo.tool_execution.environments.default import GatewayToolBridge
    from alphaapollo.workflows.setup.resources.environment import _default_tool_bridge

    closed = []
    original_close = WebToolExecutor.close

    def close(executor):
        closed.append(executor)
        original_close(executor)

    def forbidden_dispatch(*args, **kwargs):
        raise AssertionError("global budget must reject before sandbox dispatch")

    monkeypatch.setattr(WebToolExecutor, "close", close)
    monkeypatch.setattr(GatewayToolBridge, "dispatch", forbidden_dispatch)
    monkeypatch.setattr(
        WebToolExecutor,
        "_request",
        lambda *args: {
            "url": "https://example.org/",
            "content_type": "text/plain",
            "body_base64": base64.b64encode(b"page evidence").decode(),
        },
    )
    bridge = _default_tool_bridge(("web_fetch", "web_search", "bash"), max_tool_calls=1)
    try:
        context = ExecutionContext(session_id="mixed-web")
        first = bridge.dispatch(
            {
                "id": "fetch",
                "function": {"name": "web_fetch", "arguments": {"url": "https://example.org/"}},
            },
            context,
        )
        second = bridge.dispatch(
            {"id": "bash", "function": {"name": "bash", "arguments": {"command": "true"}}},
            context,
        )
        assert first.attempted
        assert second.refusal_code == "tool_budget_exhausted"
    finally:
        bridge.close()
        bridge.close()
    assert len(closed) == 1


def test_mixed_web_preserves_explicit_python_code_compatibility(configured, monkeypatch):
    from alphaapollo.tool_execution import ExecutionContext, ToolRequest, ToolResponse
    from alphaapollo.tool_execution.environments.default import (
        GatewayToolBridge,
        ToolBridgeResult,
        normalize,
    )
    from alphaapollo.tool_execution.tools import ToolCallRecord
    from alphaapollo.workflows.setup.resources.environment import _default_tool_bridge

    def dispatch(_bridge, action, context):
        request = normalize(action)
        assert isinstance(request, ToolRequest)
        response = ToolResponse(request.call_id, request.tool_id, stdout="1")
        return ToolBridgeResult(
            request=request,
            response=response,
            record=ToolCallRecord(tool_id=request.tool_id, stdout=response.stdout),
        )

    monkeypatch.setattr(GatewayToolBridge, "dispatch", dispatch)
    bridge = _default_tool_bridge(
        ("web_fetch", "python"), max_tool_calls=2, allow_internal_tools=True
    )
    try:
        result = bridge.dispatch(
            "<python_code>print(1)</python_code>", ExecutionContext(session_id="mixed-python")
        )
        assert result.response.tool_id == "python"
        assert not bridge._catalog.get("python").model_visible
    finally:
        bridge.close()


@pytest.mark.parametrize("failure", ["web_environment", "router"])
def test_external_bridge_construction_failure_closes_owned_children(
    configured, monkeypatch, failure
):
    from alphaapollo.reasoning.runtime.external.bridge.local_tools import (
        build_tool_bridge as _local_tool_bridge,
    )
    from alphaapollo.reasoning.runtime.external.bridge.mcp_server import _resolve_tools
    from alphaapollo.tool_execution.environments.default import GatewayToolBridge

    gateway_closed, web_closed = [], []
    original_gateway_close = GatewayToolBridge.close
    original_web_close = WebToolExecutor.close

    def gateway_close(bridge):
        gateway_closed.append(bridge)
        original_gateway_close(bridge)

    def web_close(executor):
        web_closed.append(executor)
        original_web_close(executor)

    monkeypatch.setattr(GatewayToolBridge, "close", gateway_close)
    monkeypatch.setattr(WebToolExecutor, "close", web_close)
    if failure == "web_environment":
        monkeypatch.delenv("ALPHAAPOLLO_WEB_ARTIFACT_DIR")
    tool_ids = ("read", "web_fetch")
    with pytest.raises(
        ValueError, match="ARTIFACT_DIR" if failure == "web_environment" else "max_tool_calls"
    ):
        _local_tool_bridge(
            tool_ids,
            specs=_resolve_tools(tool_ids).specs,
            max_tool_calls=0 if failure == "router" else 1,
        )

    assert len(gateway_closed) == 1
    assert len(web_closed) == (1 if failure == "router" else 0)
