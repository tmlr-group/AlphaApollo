"""Provider acquisition follows ordinary Workflow grants, including an empty grant."""

import json

import pytest

from alphaapollo.common.environment.base import EnvironmentContext
from alphaapollo.workflows import resources
from alphaapollo.workflows._robotics import backends, environment, providers
from alphaapollo.workflows.config import ConfigError, parse_run_config
from tests.workflows.test_robotics import _robot_task, _robotics_options, _run_mapping


def _unexpected(*args, **kwargs):
    raise AssertionError("ungranted resource was acquired")


@pytest.mark.parametrize("tools", [(), ("finish",), ("view_env_state",), ("control_arm",)])
def test_provider_free_grants_validate_and_construct_without_providers(
    tmp_path, monkeypatch, tools
):
    options = _robotics_options()
    del options["providers"]
    raw = _run_mapping(tmp_path)
    raw["environment"] = {"type": "robotics", "options": options}
    raw["workflow"]["roles"][0]["tools"] = list(tools)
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
    raw = _run_mapping(tmp_path)
    raw["environment"] = {"type": "robotics", "options": options}
    raw["workflow"]["roles"][0]["tools"] = list(tools)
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


def test_configured_unused_provider_is_still_validated(tmp_path):
    options = _robotics_options()
    options["providers"]["perception"]["options"]["misspelled"] = True
    raw = _run_mapping(tmp_path)
    raw["environment"] = {"type": "robotics", "options": options}
    raw["workflow"]["roles"][0]["tools"] = ["vla_act"]
    with pytest.raises(ConfigError, match="misspelled"):
        resources.validate_composition_config(parse_run_config(raw))


def test_empty_grant_keeps_existing_permission_refusal_and_finish_boundary(monkeypatch):
    options = _robotics_options()
    task = _robot_task()
    monkeypatch.setattr(providers, "_robotics_vla_provider", _unexpected)
    monkeypatch.setattr(providers._PerceptionSpec, "build", _unexpected)
    owned = environment._robotics_environment(task, options)
    try:
        owned.init(
            EnvironmentContext(
                session_id="empty-grant",
                actor="solver",
                task_id=task.task_id,
                user_prompt=task.prompt,
                task_payload=task.task_payload,
            )
        )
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
