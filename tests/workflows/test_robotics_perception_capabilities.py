"""Declared perception capabilities reach schemas, tools, and method identity."""

from __future__ import annotations

import json

import pytest

import alphaapollo.common.execution.tools.robotics.mcp as mcp
from alphaapollo.reasoning.runtime import AgentTask
from alphaapollo.workflows import resources
from alphaapollo.workflows._resources import runtime as runtime_resources
from alphaapollo.workflows._robotics import backends, providers
from alphaapollo.workflows.config import ConfigError, parse_run_config
from tests.reasoning.robotics.methods.test_workflow_runner import _call, _Generation, _interaction
from tests.workflows.test_robotics import _robot_task, _robotics_options, _run_mapping
from tests.workflows.test_robotics_resources import _agent_raw_config, _install_healthy_policy


def _config(tmp_path, route, perception):
    if route == "ordinary":
        raw = _run_mapping(tmp_path)
        options = _robotics_options()
        options["providers"]["perception"] = perception
        raw["environment"] = {"type": "robotics", "options": options}
        raw["workflow"]["roles"][0]["tools"] = ["segment", "finish"]
        raw["runtimes"]["solver"]["options"]["max_turns"] = 2
        return raw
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


@pytest.mark.parametrize("route", ["ordinary", "evaluation", "evaluation_workflow"])
@pytest.mark.parametrize("point_prompts", [None, False, True])
def test_bound_capabilities_match_model_schema_requests_and_identity(
    tmp_path, monkeypatch, route, point_prompts
):
    clients = []

    class Client:
        def __init__(self, endpoint, *, default_timeout_s):
            self.calls = []
            self.closes = 0
            clients.append(self)

        def call_tool(self, name, arguments, **kwargs):
            self.calls.append((name, arguments))
            return {"items": []}

        def close(self):
            self.closes += 1

    monkeypatch.setattr(mcp, "StreamableHTTPMCPClient", Client)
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
    config = parse_run_config(_config(tmp_path, route, perception))
    physical = []
    original_backend = backends._fake_robot_backend

    def build_backend(value):
        backend = original_backend(value)
        physical.append(backend)
        return backend

    monkeypatch.setattr(backends, "_fake_robot_backend", build_backend)
    if route == "ordinary":
        task = _robot_task(tools=("segment", "finish"))
        with resources.compose_resources(config) as owned:
            result = owned.runtimes["solver"].run(
                AgentTask(
                    task_id=task.task_id,
                    system="Inspect the cup.",
                    prompt=task.prompt,
                    tools=task.tools,
                    task_payload=task.task_payload,
                )
            )
            first_transition = result.turns[0].environment_transition
    else:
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
    expected = route == "ordinary" if point_prompts is None else point_prompts
    if route == "ordinary":
        assert first_transition.env_action_valid is expected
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
    assert clients[0].closes == 1
    assert all(backend.steps_used == 0 for backend in physical)


@pytest.mark.parametrize("route", ["ordinary", "evaluation", "evaluation_workflow"])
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
    config = parse_run_config(_config(tmp_path, route, perception))

    def forbidden(*args, **kwargs):
        pytest.fail("invalid capabilities must fail before resource acquisition")

    monkeypatch.setattr(providers._PerceptionSpec, "build", forbidden)
    monkeypatch.setattr(backends, "_fake_robot_backend", forbidden)
    monkeypatch.setattr(runtime_resources, "_build_backend", forbidden)
    with pytest.raises(ConfigError, match=r"perception.options.capabilities"):
        resources.validate_composition_config(config)


def test_declaration_uses_resolved_values_without_claiming_server_verification():
    from alphaapollo.common.execution.tools.robotics import PerceptionCapabilities

    spec = providers._perception_spec(
        {
            "type": "mcp",
            "options": {
                "endpoint": "http://private/mcp",
                "provider": "declared",
                "capabilities": {"cameras": ["wrist_camera"], "default_camera": "wrist_camera"},
            },
        },
        default_capabilities=PerceptionCapabilities(point_prompts=False),
    )
    identity = spec.identity()
    assert (
        identity["declared_capabilities"]
        == spec.capabilities.to_dict()
        == {
            "point_prompts": False,
            "cameras": ["wrist_camera"],
            "default_camera": "wrist_camera",
            "metric_depth": True,
            "camera_calibration": True,
        }
    )
    assert identity["identity_verified"] is False
    assert "private" not in json.dumps(identity)
