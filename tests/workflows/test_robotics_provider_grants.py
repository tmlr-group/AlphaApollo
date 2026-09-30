"""Robotics grants, provider capabilities, method identity, and resource ownership."""

from __future__ import annotations

import json
from typing import Any

import pytest

import alphaapollo.common.execution.tools.robotics.mcp as mcp
from alphaapollo.common.environment.base import EnvironmentContext
from alphaapollo.reasoning.runtime import AgentTask
from alphaapollo.workflows import resources
from alphaapollo.workflows._resources import runtime as runtime_resources
from alphaapollo.workflows._robotics import backends, environment, providers
from alphaapollo.workflows._robotics.environment import _robotics_environment
from alphaapollo.workflows.config import ConfigError, parse_run_config
from tests.reasoning.robotics.methods.test_workflow_session import (
    _call,
    _Generation,
    _interaction,
)
from tests.workflows.test_robotics import _robot_task, _robotics_options, _run_mapping
from tests.workflows.test_robotics_resources import _agent_raw_config, _install_healthy_policy


def _unexpected(*args, **kwargs):
    raise AssertionError("ungranted resource was acquired")


def _ordinary_grant_config(tmp_path, tools, options):
    raw = _run_mapping(tmp_path)
    raw["environment"] = {"type": "robotics", "options": options}
    raw["workflow"]["roles"][0]["tools"] = list(tools)
    return raw


def _environment_context(task):
    return EnvironmentContext(
        session_id="grant-test",
        actor="solver",
        task_id=task.task_id,
        user_prompt=task.prompt,
        task_payload=task.task_payload,
    )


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


@pytest.mark.parametrize("tools", [(), ("finish",), ("view_env_state",), ("control_arm",)])
def test_provider_free_grants_validate_and_construct_without_providers(
    tmp_path, monkeypatch, tools
):
    options = _robotics_options()
    del options["providers"]
    raw = _ordinary_grant_config(tmp_path, tools, options)
    monkeypatch.setattr(providers, "_robotics_vla_provider", _unexpected)
    monkeypatch.setattr(providers._PerceptionSpec, "build", _unexpected)
    resources.validate_composition_config(parse_run_config(raw))
    owned = environment._robotics_environment(_robot_task(tools=tools), options)
    owned.close()
    owned.close()


@pytest.mark.parametrize("tools,missing", [(("vla_act",), "vla"), (("segment",), "perception")])
def test_missing_granted_provider_fails_before_resource_acquisition(
    tmp_path, monkeypatch, tools, missing
):
    options = _robotics_options()
    del options["providers"][missing]
    raw = _ordinary_grant_config(tmp_path, tools, options)
    monkeypatch.setattr(backends, "_fake_robot_backend", _unexpected)
    monkeypatch.setattr(providers, "_robotics_vla_provider", _unexpected)
    monkeypatch.setattr(providers._PerceptionSpec, "build", _unexpected)
    message = rf"requires environment.options.providers.{missing}"
    with pytest.raises(ConfigError, match=message):
        resources.compose_resources(parse_run_config(raw))
    with pytest.raises(ConfigError, match=message):
        environment._robotics_environment(_robot_task(tools=tools), options)


@pytest.mark.parametrize(
    "kind,tools", [("vla", ("vla_act",)), ("perception", ("segment", "detect_objects"))]
)
def test_unused_configured_provider_is_not_acquired_and_used_provider_closes_once(
    monkeypatch, kind, tools
):
    options = _robotics_options()
    factory_name = f"_robotics_{kind}_provider"
    unused = "perception" if kind == "vla" else "vla"
    factory_owner = providers if kind == "vla" else providers._PerceptionSpec
    factory_name = factory_name if kind == "vla" else "build"
    original = getattr(factory_owner, factory_name)
    closed = []

    def tracked(resource, **kwargs):
        provider = original(resource, **kwargs)
        provider.close = lambda: closed.append(provider)
        return provider

    monkeypatch.setattr(factory_owner, factory_name, tracked)
    if unused == "vla":
        monkeypatch.setattr(providers, "_robotics_vla_provider", _unexpected)
    else:
        monkeypatch.setattr(providers._PerceptionSpec, "build", _unexpected)
    owned = environment._robotics_environment(_robot_task(tools=tools), options)
    owned.close()
    owned.close()
    assert len(closed) == 1


def test_empty_grant_keeps_existing_permission_refusal_and_finish_boundary(monkeypatch):
    options = _robotics_options()
    task = _robot_task()
    monkeypatch.setattr(providers, "_robotics_vla_provider", _unexpected)
    monkeypatch.setattr(providers._PerceptionSpec, "build", _unexpected)
    owned = environment._robotics_environment(task, options)
    try:
        owned.init(_environment_context(task))
        transition = owned.step(
            {
                "tool_calls": [
                    {
                        "id": "denied-vla",
                        "type": "function",
                        "function": {
                            "name": "vla_act",
                            "arguments": json.dumps({"instruction": task.prompt}),
                        },
                    }
                ]
            }
        )
        assert not transition.env_action_valid
        assert transition.metadata["episode_steps_used"] == 0
        payload = json.loads(transition.observation)
        assert payload["tool"]["status"] == "rejected"
        assert payload["tool"]["error"] == "tool 'vla_act' is not granted to this role"
        assert "finish" in {spec.tool_id for spec in owned.tool_specs()}
    finally:
        owned.close()


def test_partial_provider_failure_closes_acquired_provider_and_episode(monkeypatch):
    options = _robotics_options()
    original = providers._robotics_vla_provider
    original_backend = backends._fake_robot_backend
    closed = []
    acquired = []

    def tracked_backend(resource):
        backend = original_backend(resource)
        acquired.append(backend)
        return backend

    def tracked(resource, **kwargs):
        provider = original(resource, **kwargs)
        provider.close = lambda: closed.append(provider)
        return provider

    def unavailable(resource):
        raise RuntimeError("perception unavailable")

    monkeypatch.setattr(providers, "_robotics_vla_provider", tracked)
    monkeypatch.setattr(providers._PerceptionSpec, "build", unavailable)
    monkeypatch.setattr(backends, "_fake_robot_backend", tracked_backend)
    with pytest.raises(RuntimeError, match="perception unavailable"):
        environment._robotics_environment(_robot_task(tools=("vla_act", "segment")), options)
    assert len(closed) == 1
    assert len(acquired) == 1
    with pytest.raises(RuntimeError, match="fake backend is closed"):
        acquired[0].reset(object(), object())


@pytest.mark.parametrize("granted,measured", [(False, False), (False, True), (True, True)])
def test_direct_control_catalog_and_feedback_require_explicit_grant(granted, measured):
    options = _robotics_options()
    if measured:
        options["backend"]["options"]["initial_observation"]["state"] = {
            "robot0_eef_pos": [0.1, 0.2, 0.3],
            "robot0_eef_quat": [0.0, 0.0, 0.0, 1.0],
        }
    task = _robot_task(tools=("vla_act", "control_arm") if granted else ("vla_act",))
    environment = _robotics_environment(task, options)
    try:
        assert ("control_arm" in {spec.tool_id for spec in environment.tool_specs()}) is granted
        initial = environment.init(_environment_context(task))
        payload = json.loads(initial.observation.split("\n\n", 1)[1])
        assert ("proprio" in payload["observation"]) is granted
        if granted:
            assert payload["observation"]["proprio"]["end_effector_position_m"] == [0.1, 0.2, 0.3]
            assert payload["observation"]["proprio"]["end_effector_quaternion_xyzw"] == [
                0.0,
                0.0,
                0.0,
                1.0,
            ]
            assert payload["remaining_steps"] == 4
    finally:
        environment.close()


def test_explicit_direct_control_still_refuses_missing_measured_pose():
    task = _robot_task(tools=("vla_act", "control_arm"))
    environment = _robotics_environment(task, _robotics_options())
    try:
        with pytest.raises(ValueError, match="control_arm requires measured EEF"):
            environment.init(_environment_context(task))
    finally:
        environment.close()


def _perception_config(tmp_path, route, perception):
    if route == "ordinary":
        options = _robotics_options()
        options["providers"]["perception"] = perception
        raw = _ordinary_grant_config(tmp_path, ["segment", "finish"], options)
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
    assert clients[0].close_calls == 1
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
