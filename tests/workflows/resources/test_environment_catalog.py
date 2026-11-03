"""The public composer preserves the tool catalogs its Environments execute."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from alphaapollo.common.execution import ExecutionContext
from alphaapollo.common.execution.tools import ToolSpec
from alphaapollo.common.execution.tools.math import MATH_TOOL_SPECS
from alphaapollo.common.execution.tools.web import WEB_TOOL_SPECS
from alphaapollo.reasoning.runtime import AgentTask
from alphaapollo.reasoning.runtime.external.bridge.environment_socket import (
    ENVIRONMENT_SOCKET_NAME,
    EnvironmentSocketToolBridge,
    RuntimeEnvironmentSocket,
)
from alphaapollo.workflows import resources
from alphaapollo.workflows._resources.environment import _OwnedEnvironment
from alphaapollo.workflows.config import parse_run_config

FIXTURE = Path(__file__).parents[1] / "fixtures/main_v4"


def _config(tmp_path, domain, agent, monkeypatch):
    fixture = "python" if domain.startswith("web") else domain
    raw = json.loads((FIXTURE / f"{fixture}-external.json").read_text())
    options = raw["runtimes"]["solver"]["options"]
    if domain.startswith("web"):
        monkeypatch.setenv("ALPHAAPOLLO_WEB_ARTIFACT_DIR", str(tmp_path / "evidence"))
        options["tools"] = ["web_fetch"]
        if domain == "web-mixed":
            options["tools"].append("python_execute")
    if agent == "alphaapollo":
        raw["runtimes"]["solver"] = {
            "type": "alphaapollo",
            "options": {"backend": {"type": "fake"}, "model": "offline", "tools": options["tools"]},
        }
    elif agent == "codex_app_server":
        options.update(agent=agent, model="gpt-6-astra", session={"reasoning_effort": "low"})
    return parse_run_config(raw, base_dir=tmp_path)


def _task(config):
    options = config.runtimes["solver"].options
    return AgentTask(
        task_id="tool-catalog",
        system="Solve.",
        prompt="Compute.",
        model=options["model"],
        tools=tuple(options["tools"]),
    )


@pytest.mark.parametrize("domain", ["python", "regina", "web", "web-mixed"])
@pytest.mark.parametrize("agent", ["alphaapollo", "claude_code", "codex_app_server"])
def test_composed_environments_publish_the_executor_catalog(tmp_path, domain, agent, monkeypatch):
    config = _config(tmp_path, domain, agent, monkeypatch)
    task = _task(config)
    with resources.compose_resources(config) as composed:
        environment = composed.environment_factory(task)
        try:
            specs = environment.tool_specs()
            assert {spec.tool_id for spec in specs} == set(task.tools)
            expected = {spec.tool_id: spec for spec in (*MATH_TOOL_SPECS, *WEB_TOOL_SPECS)}
            assert all(spec == expected[spec.tool_id] for spec in specs)
            endpoint = tmp_path / ENVIRONMENT_SOCKET_NAME
            owner = RuntimeEnvironmentSocket(environment, endpoint)
            bridge = EnvironmentSocketToolBridge(endpoint)
            try:
                assert [spec.to_openai_tool() for spec in bridge.tool_specs()] == [
                    spec.to_openai_tool() for spec in specs
                ]
            finally:
                bridge.close()
                owner.close()
        finally:
            environment.close()


@pytest.mark.parametrize("domain", ["python", "regina", "web", "web-mixed"])
def test_composed_catalog_initializes_mcp_without_static_fallback(tmp_path, domain, monkeypatch):
    mcp_server = pytest.importorskip("alphaapollo.reasoning.runtime.external.bridge.mcp_server")
    config = _config(tmp_path, domain, "claude_code", monkeypatch)
    task = _task(config)
    with resources.compose_resources(config) as composed:
        environment = composed.environment_factory(task)
        owner = RuntimeEnvironmentSocket(environment, tmp_path / ENVIRONMENT_SOCKET_NAME)
        bridge = EnvironmentSocketToolBridge(tmp_path / ENVIRONMENT_SOCKET_NAME)
        try:
            server = mcp_server.build_server(
                bridge,
                ExecutionContext(session_id="math-catalog"),
                tool_ids=task.tools,
                environment_owned=True,
            )
            assert server is not None
        finally:
            bridge.close()
            owner.close()
            environment.close()


@pytest.mark.parametrize("domain", ["python", "regina", "web", "web-mixed"])
def test_app_server_starts_with_composed_dynamic_tools(tmp_path, domain, monkeypatch):
    from alphaapollo.reasoning.runtime.external.agents.codex_app_server import CodexAppServerSession
    from tests.reasoning.runtime.test_codex_app_server import ScriptedTransport

    class StartupTransport(ScriptedTransport):
        def request(self, method, params, timeout):
            if method == "turn/start":
                raise RuntimeError("intentional stop after verified startup")
            return super().request(method, params, timeout)

    config = _config(tmp_path, domain, "codex_app_server", monkeypatch)
    task = _task(config)
    transport = StartupTransport()
    with resources.compose_resources(config) as composed:
        environment = composed.environment_factory(task)
        owner = RuntimeEnvironmentSocket(environment, tmp_path / ENVIRONMENT_SOCKET_NAME)
        session = CodexAppServerSession(
            model=task.model,
            tools=task.tools,
            reasoning_effort="low",
            transport_factory=lambda *args, **kwargs: transport,
        )
        try:
            result = session.run(task, workspace=tmp_path)
            assert result.provider_metadata["error"] == "intentional stop after verified startup"
            request = next(
                params for method, params in transport.requests if method == "thread/start"
            )
            assert {tool["name"] for tool in request["dynamicTools"]} == set(task.tools)
            assert result.provider_metadata["identity_verified"] is True
        finally:
            session.close()
            owner.close()
            environment.close()


@pytest.mark.parametrize("capability", ["absent", "none", "empty", "dynamic"])
def test_optional_catalog_forwarding_preserves_absence_empty_and_dynamic_specs(
    tmp_path, capability
):
    class Environment:
        def step(self, action):
            raise AssertionError("catalog discovery must not execute tools")

    inner = Environment()
    specs = None if capability == "none" else ()
    if capability != "absent":
        inner.tool_specs = lambda: specs
    environment = _OwnedEnvironment(inner)
    owner = RuntimeEnvironmentSocket(environment, tmp_path / ENVIRONMENT_SOCKET_NAME)
    bridge = EnvironmentSocketToolBridge(tmp_path / ENVIRONMENT_SOCKET_NAME)
    try:
        assert bridge.tool_specs() == (None if capability in {"absent", "none"} else ())
        if capability == "dynamic":
            specs = (
                ToolSpec(
                    tool_id="dynamic_tool",
                    description="current capabilities",
                    parameters={"type": "object"},
                ),
            )
            assert bridge.tool_specs() == specs
    finally:
        bridge.close()
        owner.close()


@pytest.mark.parametrize("tool_id", ["python_execute", "regina_inspect", "regina_propose_or_apply"])
def test_legacy_environment_keeps_main_math_mcp_fallback(tool_id):
    mcp_server = pytest.importorskip("alphaapollo.reasoning.runtime.external.bridge.mcp_server")

    class LegacyBridge:
        def tool_specs(self):
            return None

    assert (
        mcp_server.build_server(
            LegacyBridge(),
            ExecutionContext(session_id="legacy-math"),
            tool_ids=(tool_id,),
            environment_owned=True,
        )
        is not None
    )


def test_explicit_specs_survive_absent_catalog_but_never_override_empty_catalog():
    mcp_server = pytest.importorskip("alphaapollo.reasoning.runtime.external.bridge.mcp_server")

    class Bridge:
        def tool_specs(self):
            return catalog

    spec = ToolSpec(tool_id="custom", description="Custom tool", parameters={"type": "object"})
    catalog = None
    assert (
        mcp_server.build_server(
            Bridge(),
            ExecutionContext(session_id="explicit"),
            tool_ids=("custom",),
            environment_owned=True,
            specs=(spec,),
        )
        is not None
    )
    catalog = ()
    with pytest.raises(KeyError, match="unknown injected tool"):
        mcp_server.build_server(
            Bridge(),
            ExecutionContext(session_id="empty"),
            tool_ids=("custom",),
            environment_owned=True,
            specs=(spec,),
        )
