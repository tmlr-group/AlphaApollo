"""Recorded Runtime settings describe the sessions that composition constructs."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy

import pytest

from alphaapollo.workflows import resources
from alphaapollo.workflows._resources import runtime as runtime_resources
from alphaapollo.workflows._robotics import resources as robot_resources
from alphaapollo.workflows._robotics.config import parse_robotics_run_config
from alphaapollo.workflows.config import ConfigError, parse_run_config
from tests.workflows.test_robotics_resources import (
    _agent_raw_config,
    _configured_default_pi_raw_config,
    _install_healthy_policy,
)
from tests.workflows.test_robotics_workflow_config import _workflow_raw_config


def _external_config(tmp_path, *, workflow, agent, model_in_session=True, timeout=None):
    raw = (
        _workflow_raw_config(tmp_path)
        if workflow
        else _agent_raw_config(tmp_path, ["vla_act", "finish"])
    )
    for runtime in raw["runtimes"].values():
        runtime["options"]["backend"] = {"type": "fake"}
    name = "executor" if workflow else "robot_agent"
    session = {"model": "test-model"} if model_in_session else {}
    if agent == "pi":
        session["provider"] = "test-provider"
    if timeout is not None:
        session["timeout_s"] = timeout
    raw["runtimes"][name] = {
        "type": "external",
        "options": {
            "agent": agent,
            "model": "test-model",
            "tools": [] if workflow else ["vla_act", "finish"],
            "session": session,
        },
    }
    return raw, name


def _capture_runtimes(monkeypatch, config):
    built = {}
    build = runtime_resources._build_runtime
    names = {id(resource): name for name, resource in config.runtimes.items()}

    def capture(resolved, **kwargs):
        result = build(resolved, **kwargs)
        built[names[id(resolved.resource)]] = result[0]
        return result

    monkeypatch.setattr(runtime_resources, "_build_runtime", capture)
    return built


@pytest.mark.parametrize("workflow", [False, True], ids=["single-agent", "workflow"])
def test_explicit_pi_sampling_identity_matches_session(tmp_path, monkeypatch, workflow):
    raw, name = _external_config(tmp_path, workflow=workflow, agent="pi")
    sampling = {"temperature": 0, "top_p": 1, "seed": 7, "max_tokens": 16384}
    raw["runtimes"][name]["options"]["session"]["sampling"] = sampling
    _install_healthy_policy(monkeypatch)
    config = parse_robotics_run_config(raw)
    built = _capture_runtimes(monkeypatch, config)
    with robot_resources.compose_robotics_evaluation_resources(config) as owned:
        identity = (
            owned.method["runtimes"][name]["sampling"] if workflow else owned.method["sampling"]
        )
        session = built[name]._session_factory()
        try:
            assert session._sampling == sampling
            assert all(identity[key] == value for key, value in sampling.items())
        finally:
            session.close()


@pytest.mark.parametrize("workflow", [False, True], ids=["single-agent", "workflow"])
@pytest.mark.parametrize("agent", ["codex", "codex_app_server", "pi"])
@pytest.mark.parametrize("timeout", [None, 17], ids=["default-timeout", "explicit-timeout"])
def test_external_identity_uses_the_constructed_session_settings(
    tmp_path, monkeypatch, workflow, agent, timeout
):
    raw, name = _external_config(tmp_path, workflow=workflow, agent=agent, timeout=timeout)
    _install_healthy_policy(monkeypatch)
    config = parse_robotics_run_config(raw)
    built = _capture_runtimes(monkeypatch, config)
    with robot_resources.compose_robotics_evaluation_resources(config) as owned:
        session = built[name]._session_factory()
        try:
            identity = (
                owned.method["runtimes"][name]
                if workflow
                else owned.method["generation_backend"]["config"]
            )
            assert identity["session_timeout_s"] == session._settings.timeout_s
            assert session._model == "test-model"
            # The raw hash remains raw: injected tool bridges and defaults do
            # not silently change the meaning of an existing identity field.
            raw_options = raw["runtimes"][name]["options"]
            payload = raw_options if workflow else raw_options["session"]
            field = "config_sha256" if workflow else "session_config_sha256"
            expected = hashlib.sha256(
                json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            assert identity[field] == expected
        finally:
            session.close()


@pytest.mark.parametrize("workflow", [False, True], ids=["single-agent", "workflow"])
@pytest.mark.parametrize("agent", ["codex", "codex_app_server", "pi"])
def test_model_is_inherited_when_omitted_but_conflicts_fail_before_acquisition(
    tmp_path, monkeypatch, workflow, agent
):
    raw, name = _external_config(tmp_path, workflow=workflow, agent=agent, model_in_session=False)
    _install_healthy_policy(monkeypatch)
    config = parse_robotics_run_config(raw)
    built = _capture_runtimes(monkeypatch, config)
    with robot_resources.compose_robotics_evaluation_resources(config):
        session = built[name]._session_factory()
        try:
            assert session._model == "test-model"
        finally:
            session.close()
    built.clear()
    raw["runtimes"][name]["options"]["session"]["model"] = "different-model"
    with pytest.raises(ConfigError, match="must match"):
        robot_resources.compose_robotics_evaluation_resources(parse_robotics_run_config(raw))
    assert not built


@pytest.mark.parametrize("route", ["ordinary", "single-agent", "workflow"])
def test_composition_resolves_each_runtime_and_session_once(tmp_path, monkeypatch, route):
    from collections import Counter

    from tests.workflows.test_external_runtime import _run_mapping

    if route == "ordinary":
        raw = _run_mapping(tmp_path)
        compose = resources.compose_resources
    else:
        raw, _ = _external_config(tmp_path, workflow=route == "workflow", agent="codex_app_server")
        compose = robot_resources.compose_robotics_evaluation_resources
        _install_healthy_policy(monkeypatch)
    runtime_calls, session_calls = Counter(), Counter()
    validate = runtime_resources._validate_runtime_resource
    bind = runtime_resources._external_session_options

    def validate_once(name, resource):
        runtime_calls[name] += 1
        return validate(name, resource)

    def bind_once(resource, *args, **kwargs):
        session_calls[resource.options["agent"]] += 1
        return bind(resource, *args, **kwargs)

    monkeypatch.setattr(runtime_resources, "_validate_runtime_resource", validate_once)
    monkeypatch.setattr(runtime_resources, "_external_session_options", bind_once)
    with compose(
        (parse_run_config if route == "ordinary" else parse_robotics_run_config)(
            raw, base_dir=tmp_path
        )
    ):
        assert runtime_calls == {name: 1 for name in raw["runtimes"]}
        assert session_calls == {"fake" if route == "ordinary" else "codex_app_server": 1}


def test_fake_external_identity_does_not_invent_a_session_timeout(tmp_path, monkeypatch):
    raw = _workflow_raw_config(tmp_path)
    for resource in raw["runtimes"].values():
        resource["options"]["backend"] = {"type": "fake"}
    raw["runtimes"]["planner"] = {
        "type": "external",
        "options": {"agent": "fake", "model": "scripted", "session": {}},
    }
    _install_healthy_policy(monkeypatch)
    config = parse_robotics_run_config(raw)
    built = _capture_runtimes(monkeypatch, config)
    with robot_resources.compose_robotics_evaluation_resources(config) as owned:
        assert owned.method["runtimes"]["planner"]["session_timeout_s"] is None
        session = built["planner"]._session_factory()
        try:
            assert not hasattr(session, "_settings")
        finally:
            session.close()


@pytest.mark.parametrize("model", ["default", "Codex CLI default"])
def test_single_agent_does_not_mislabel_delegated_model_selection(tmp_path, monkeypatch, model):
    raw, name = _external_config(tmp_path, workflow=False, agent="codex", model_in_session=False)
    raw["runtimes"][name]["options"]["model"] = model
    config = parse_robotics_run_config(raw)
    built = _capture_runtimes(monkeypatch, config)
    with pytest.raises(ConfigError, match="requires an explicit model"):
        robot_resources.compose_robotics_evaluation_resources(config)
    assert not built


@pytest.mark.parametrize("explicit", [False, True], ids=["defaults", "overrides"])
def test_native_identity_matches_actual_runtime_and_generation_settings(
    tmp_path, monkeypatch, explicit
):
    raw = _agent_raw_config(tmp_path, ["vla_act", "finish"])
    options = raw["runtimes"]["robot_agent"]["options"]
    backend_options = options["backend"]["options"]
    if explicit:
        options.update(max_turns=11, image_history_messages=2)
        options["sampling"].update(temperature=0, max_tokens=23, top_p=0.5, seed=8)
        backend_options.update(timeout=17, max_retries=2)
    constructed = []

    class Backend:
        def __init__(self, **kwargs):
            self.options = kwargs
            constructed.append(self)

    monkeypatch.setattr(runtime_resources, "_canonical_openai_backend_type", lambda: Backend)
    _install_healthy_policy(monkeypatch)
    config = parse_robotics_run_config(raw)
    built = _capture_runtimes(monkeypatch, config)
    with robot_resources.compose_robotics_evaluation_resources(config) as owned:
        runtime = built["robot_agent"]
        sampling = owned.method["sampling"]
        assert sampling["temperature"] == runtime._sampling.temperature
        assert sampling["max_tokens"] == runtime._sampling.max_tokens
        assert sampling["top_p"] == runtime._sampling.top_p
        assert sampling["seed"] == runtime._seed
        assert owned.method["max_turns"] == runtime._max_turns
        assert owned.method["image_history_messages"] == runtime._image_history_messages
        assert owned.method["generation_backend"]["config"] == {
            name: constructed[0].options[name]
            for name in ("max_retries", "timeout", "return_token_ids")
        }


@pytest.mark.parametrize(
    "backend_options",
    [{}, {"timeout_s": 17, "max_retries": 2, "max_concurrency": 3, "reasoning_effort": "high"}],
    ids=["defaults", "overrides"],
)
def test_codex_subscription_identity_describes_the_constructed_backend(
    tmp_path, monkeypatch, backend_options
):
    constructed = []

    class Backend:
        def __init__(self, **kwargs):
            constructed.append(kwargs)

    monkeypatch.setattr("alphaapollo.common.generation.CodexSubscriptionGenerationBackend", Backend)
    _install_healthy_policy(monkeypatch)
    raw = _agent_raw_config(tmp_path, ["vla_act", "finish"])
    raw["runtimes"]["robot_agent"]["options"]["backend"] = {
        "type": "codex_subscription",
        "options": backend_options,
    }
    with robot_resources.compose_robotics_evaluation_resources(
        parse_robotics_run_config(raw)
    ) as owned:
        backend = owned.method["generation_backend"]
        assert backend["type"] == "codex_subscription"
        assert backend["identity_verified"] is False
        assert backend["config"] == constructed[0]
        subscription_identity = owned.method_identity
    raw["runtimes"]["robot_agent"]["options"]["backend"] = {"type": "fake", "options": {}}
    with robot_resources.compose_robotics_evaluation_resources(
        parse_robotics_run_config(raw)
    ) as owned:
        assert owned.method_identity != subscription_identity
        assert owned.method["generation_backend"]["type"] == "fake"
        assert owned.method["generation_backend"]["identity_verified"] is True


@pytest.mark.parametrize(
    "overrides",
    [
        {"tool_result_feedback": "raw"},
        {"reuse_workspace": True},
        {"reuse_workspace": True, "reuse_session": True},
        {"concurrency": 2},
    ],
)
def test_external_runtime_behavior_changes_the_robotics_method_identity(
    tmp_path, monkeypatch, overrides
):
    _install_healthy_policy(monkeypatch)
    raw, name = _external_config(tmp_path, workflow=False, agent="codex")
    identities = []
    for changes in ({}, overrides):
        candidate = deepcopy(raw)
        candidate["runtimes"][name]["options"].update(changes)
        config = parse_robotics_run_config(candidate)
        with robot_resources.compose_robotics_evaluation_resources(config) as owned:
            identities.append(owned.method_identity)
    assert identities[0] != identities[1]


def test_configured_default_pi_identity_includes_effective_feedback(tmp_path, monkeypatch):
    _install_healthy_policy(monkeypatch)
    monkeypatch.setattr(
        "alphaapollo.workflows._robotics.methods._probe_agent_runtime",
        lambda spec: (True, "pi-test-version"),
    )
    identities = []
    for feedback in ("guided", "raw"):
        raw = _configured_default_pi_raw_config(tmp_path)
        raw["runtimes"]["robot_agent"]["options"]["tool_result_feedback"] = feedback
        config = parse_robotics_run_config(raw)
        with robot_resources.compose_robotics_evaluation_resources(config) as owned:
            backend = owned.method["generation_backend"]
            assert backend["model_selection"] == "pi_configured_default"
            assert backend["config"]["tool_result_feedback"] == feedback
            identities.append(owned.method_identity)
    assert identities[0] != identities[1]


@pytest.mark.parametrize("agent", ["codex", "codex_app_server", "pi"])
def test_external_identity_normalizes_runtime_defaults_and_omits_workspace_location(
    tmp_path, monkeypatch, agent
):
    _install_healthy_policy(monkeypatch)
    raw, name = _external_config(tmp_path, workflow=False, agent=agent)
    defaults = {
        "concurrency": 1,
        "reuse_workspace": False,
        "reuse_session": False,
        "environment_mode": "tool_loop",
        "tool_result_feedback": "guided",
    }
    identities = []
    for overrides in (
        {},
        defaults,
        {**defaults, "workspace_root": str(tmp_path / "private-workspace")},
    ):
        candidate = deepcopy(raw)
        candidate["runtimes"][name]["options"].update(overrides)
        config = parse_robotics_run_config(candidate)
        with robot_resources.compose_robotics_evaluation_resources(config) as owned:
            identity = owned.method["generation_backend"]["config"]
            assert {key: identity[key] for key in defaults} == defaults
            assert "private-workspace" not in json.dumps(owned.method)
            identities.append(owned.method_identity)
    assert all(identity == identities[0] for identity in identities)
