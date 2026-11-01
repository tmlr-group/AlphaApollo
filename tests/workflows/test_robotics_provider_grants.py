"""Robotics grants, provider capabilities, method identity, and resource ownership."""

from __future__ import annotations

import json
from typing import Any

import pytest

import alphaapollo.common.execution.tools.robotics.mcp as mcp
from alphaapollo.workflows._resources import runtime as runtime_resources
from alphaapollo.workflows._robotics import backends, providers, resources
from alphaapollo.workflows._robotics.config import parse_robotics_run_config as parse_run_config
from alphaapollo.workflows.config import ConfigError
from tests.reasoning.robotics.methods.test_workflow_session import (
    _call,
    _Generation,
    _interaction,
)
from tests.workflows.test_robotics_resources import _agent_raw_config, _install_healthy_policy


class _PerceptionClient:
    def __init__(self, endpoint: str, *, default_timeout_s: float) -> None:
        self.endpoint = endpoint
        self.default_timeout_s = default_timeout_s
        self.calls = []
        self.close_calls = 0

    def call_tool(self, name: str, arguments: object, **kwargs: Any) -> object:
        self.calls.append((name, arguments))
        return {"items": []}

    def close(self) -> None:
        self.close_calls += 1


def _perception_config(tmp_path, route, perception):
    raw = _agent_raw_config(tmp_path, ["segment", "finish"], perception=perception)
    if route == "evaluation_workflow":
        raw["driver"]["options"] = {"max_turns": 4, "perception": perception}
        raw["workflow"] = {
            "version": 1,
            "name": "inspect-episode",
            "roles": [
                {
                    "id": "perceiver",
                    "target": "robot_agent",
                    "system_prompt": "Inspect the cup.",
                    "tools": ["segment", "finish"],
                }
            ],
            "steps": [{"id": "inspect", "kind": "agent", "role": "perceiver", "output": True}],
            "entry_step": "inspect",
            "transitions": [],
        }
    return raw


@pytest.mark.parametrize("route", ["evaluation", "evaluation_workflow"])
@pytest.mark.parametrize("point_prompts", [None, False, True])
def test_bound_capabilities_match_model_schema_requests_and_identity(
    tmp_path, monkeypatch, route, point_prompts
):
    clients = []

    def client_factory(*args, **kwargs):
        client = _PerceptionClient(*args, **kwargs)
        clients.append(client)
        return client

    monkeypatch.setattr(mcp, "StreamableHTTPMCPClient", client_factory)
    _install_healthy_policy(monkeypatch)
    generation = _Generation(
        [
            _call("segment", query="cup", point=[0.25, 0.5]),
            _call("finish", status="stuck", summary="Inspection complete."),
        ]
    )
    monkeypatch.setattr(runtime_resources, "_build_backend", lambda *args, **kwargs: generation)
    perception = {
        "type": "mcp",
        "options": {"endpoint": "http://unused/mcp", "provider": "declared", "model": "fixture"},
    }
    if point_prompts is not None:
        perception["options"]["capabilities"] = {
            "point_prompts": point_prompts,
            "cameras": ["fixed_camera"],
        }
    config = parse_run_config(_perception_config(tmp_path, route, perception))
    physical = []
    original_backend = backends._fake_robot_backend

    def build_backend(value):
        backend = original_backend(value)
        physical.append(backend)
        return backend

    monkeypatch.setattr(backends, "_fake_robot_backend", build_backend)
    interaction, backend = _interaction()
    physical.append(backend)
    try:
        with resources.compose_robotics_evaluation_resources(config) as owned:
            outcome = owned.evaluation_method.run_episode(interaction)
            assert outcome.usage["agent_turns"] == 2
            identity = owned.method["perception"]
            assert identity["identity_verified"] is False
            assert "endpoint" not in json.dumps(identity)
            if point_prompts is None:
                assert "declared_capabilities" not in identity
            else:
                assert identity["declared_capabilities"] == {
                    "point_prompts": point_prompts,
                    "cameras": ["fixed_camera"],
                    "default_camera": "fixed_camera",
                    "metric_depth": True,
                    "camera_calibration": True,
                }
    finally:
        backend.close()
    expected = False if point_prompts is None else point_prompts
    assert len(generation.requests) == 2
    schema = next(
        tool["function"]["parameters"]
        for tool in generation.requests[0].tools
        if tool["function"]["name"] == "segment"
    )
    assert ("point" in schema["properties"]) is expected
    if point_prompts is not None:
        assert tuple(schema["properties"]["camera"]["enum"]) == ("fixed_camera",)
    assert len(clients) == 1
    assert len(clients[0].calls) == int(expected)
    if expected:
        assert clients[0].calls[0][1]["point"] == [0.25, 0.5]
    assert clients[0].close_calls == 1
    assert all(backend.steps_used == 0 for backend in physical)


@pytest.mark.parametrize("route", ["evaluation", "evaluation_workflow"])
@pytest.mark.parametrize(
    "capabilities",
    [
        {"point_prompts": "false"},
        {"cameras": []},
        {"cameras": ["wrist_camera"]},
        {"cameras": ["fixed_camera", "fixed_camera"]},
        {"unknown": True},
    ],
)
def test_invalid_capability_declarations_fail_before_resources(
    tmp_path, monkeypatch, route, capabilities
):
    perception = {"type": "fake", "options": {"capabilities": capabilities}}
    config = parse_run_config(_perception_config(tmp_path, route, perception))

    def forbidden(*args, **kwargs):
        pytest.fail("invalid capabilities must fail before resource acquisition")

    monkeypatch.setattr(providers._PerceptionSpec, "build", forbidden)
    monkeypatch.setattr(backends, "_fake_robot_backend", forbidden)
    monkeypatch.setattr(runtime_resources, "_build_backend", forbidden)
    with pytest.raises(ConfigError, match=r"perception.options.capabilities"):
        resources.validate_composition_config(config)


def test_failed_perception_construction_closes_the_acquired_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _PerceptionClient("http://127.0.0.1:1/mcp", default_timeout_s=30)
    monkeypatch.setattr(mcp, "StreamableHTTPMCPClient", lambda *args, **kwargs: client)

    def fail_provider(*args: object, **kwargs: object) -> object:
        raise RuntimeError("provider construction failed")

    monkeypatch.setattr(mcp, "MCPPerceptionProvider", fail_provider)
    spec = providers._perception_spec(
        {"type": "mcp", "options": {"endpoint": client.endpoint, "provider": "sam3"}}
    )
    assert client.close_calls == 0
    with pytest.raises(RuntimeError, match="provider construction failed"):
        spec.build()
    assert client.close_calls == 1
    assert client.calls == []
