"""Web tool discovery, native continuation and direct external bridge composition."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

from alphaapollo.common.execution.tools.web import WebToolExecutor
from alphaapollo.common.generation.base import GenerationResponse, ToolCall
from alphaapollo.reasoning.runtime import AgentTask, AlphaApolloAgentRuntime
from alphaapollo.workflows import resources
from alphaapollo.workflows._resources import runtime as runtime_resources
from alphaapollo.workflows.config import ConfigError, load_run_config

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def configured(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPHAAPOLLO_MODEL", "test-model")
    monkeypatch.setenv("ALPHAAPOLLO_WEB_ARTIFACT_DIR", str(tmp_path / "evidence"))
    monkeypatch.setenv("ALPHAAPOLLO_WEB_SEARCH_PROVIDER", "serper")
    monkeypatch.setenv("SERPER_API_KEY", "test-only")
    return load_run_config(ROOT / "examples/deep_search/web.yaml")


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


def test_mcp_discovery_and_direct_route(configured, monkeypatch):
    from alphaapollo.common.execution import ExecutionContext
    from alphaapollo.reasoning.runtime.external.bridge.mcp_server import (
        _local_tool_bridge,
        _tool_specs,
    )

    specs = _tool_specs(["web_fetch"])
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
