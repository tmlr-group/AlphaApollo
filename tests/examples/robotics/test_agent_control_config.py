"""Agent recipe composition: direct control, reviewed VLA, and preset isolation."""

import hashlib
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from alphaapollo.reasoning.runtime import AgentRuntime
from alphaapollo.reasoning.runtime.external.agents.codex_app_server import CodexAppServerSession
from alphaapollo.workflows._robotics import methods
from alphaapollo.workflows._robotics.config import parse_robotics_run_config as parse_run_config
from alphaapollo.workflows._robotics.methods import (
    _build_robotics_workflow_method,
    _single_agent_workflow,
    _validate_agent_method_options,
)
from alphaapollo.workflows._robotics.resources import (
    compose_robotics_evaluation_resources,
    validate_composition_config,
)
from alphaapollo.workflows.config import ConfigError, compose_config_mapping
from tests.examples.robotics.test_robotics_evaluation_runs import (
    _install_offline_robotics_resources,
)
from tests.examples.robotics.test_robotics_evaluation_runs import (
    robotics_run_environment as robotics_run_environment,
)

_RUNS = Path("examples/robotics/configs/runs")
_TOOLS = ("control_arm", "vla_act")


@contextmanager
def _agent_method(config):
    options = config.runtimes["robot_agent"].options
    configured_default = options.get("session", {}).get("configured_default", False)
    owned = []
    try:
        yield _build_robotics_workflow_method(
            config,
            spec=_single_agent_workflow(config, _validate_agent_method_options(config)),
            verifier_specs={},
            root=None,
            adapter=None if config.deployment is None else _UnstartedVLA(),
            load_artifact=lambda ref: pytest.fail("composition must not load observations"),
            owned=owned,
            pi_configured_default=configured_default,
            pi_runner_version="test-pi-version" if configured_default else None,
        )
    finally:
        for resource in reversed(owned):
            if resource is not None:
                resource.close()


@pytest.mark.parametrize("model", ["DeepSeek-V4.1-Flash", "qwen-test", "gpt-6-astra"])
def test_pi_review_preset_binds_review_tools_without_changing_model(
    robotics_run_environment, monkeypatch, model
):
    monkeypatch.setenv("ALPHAAPOLLO_AGENT_MODEL", model)
    monkeypatch.setenv("ALPHAAPOLLO_PI_PROVIDER", "openai")
    config = parse_run_config(compose_config_mapping(_RUNS / "libero_openpi_pi05_pi_reviewed.yaml"))
    validate_composition_config(config)
    with _agent_method(config) as (method, identity):
        schemas = {
            s.tool_id: s.to_openai_tool()["function"]["parameters"]
            for s in method._session.tool_specs()
        }
        assert schemas["vla_act"]["properties"]["operation"]["enum"] == ["propose", "execute"]
        assert schemas["control_arm"]["properties"]["mode"]["enum"] == ["eef", "edit"]
        assert identity["model"] == model
        assert identity["max_vla_actions"] == 15
        assert identity["control_protocol"]["name"] == "gpt6_vla_review_v1"
        assert method._session._system_prompt == config.driver.options["system_prompt"]


@pytest.mark.parametrize(
    "change,match",
    [
        ({"vla_review": "true"}, "must be a boolean"),
        ({"gpt6_review": None}, "was removed"),
        ({"max_vla_actions": 25}, "max_vla_actions=15"),
    ],
)
def test_explicit_review_rejects_conflicting_or_malformed_options(
    robotics_run_environment, monkeypatch, change, match
):
    monkeypatch.setenv("ALPHAAPOLLO_AGENT_MODEL", "DeepSeek-V4.1-Flash")
    monkeypatch.setenv("ALPHAAPOLLO_PI_PROVIDER", "openai")
    mapping = compose_config_mapping(_RUNS / "libero_openpi_pi05_pi_reviewed.yaml")
    mapping["driver"]["options"].update(change)
    with pytest.raises(ConfigError, match=match):
        validate_composition_config(parse_run_config(mapping))


@pytest.mark.parametrize("model", ["gpt-6-astra", "DeepSeek-V4.1-Flash"])
def test_model_name_never_implicitly_enables_review(robotics_run_environment, monkeypatch, model):
    monkeypatch.setenv("ALPHAAPOLLO_AGENT_MODEL", model)
    monkeypatch.setenv("ALPHAAPOLLO_PI_PROVIDER", "openai")
    mapping = compose_config_mapping(_RUNS / "libero_openpi_pi05_pi_reviewed.yaml")
    del mapping["driver"]["options"]["vla_review"]
    assert not _validate_agent_method_options(parse_run_config(mapping)).vla_review


@pytest.mark.parametrize("tools", [["vla_act"], ["control_arm"], [*_TOOLS, "finish"]])
def test_explicit_review_requires_the_two_tool_contract(
    robotics_run_environment, monkeypatch, tools
):
    monkeypatch.setenv("ALPHAAPOLLO_AGENT_MODEL", "deepseek-test")
    monkeypatch.setenv("ALPHAAPOLLO_PI_PROVIDER", "openai")
    mapping = compose_config_mapping(_RUNS / "libero_openpi_pi05_pi_reviewed.yaml")
    mapping["runtimes"]["robot_agent"]["options"]["tools"] = tools
    with pytest.raises(ConfigError, match="control_arm and vla_act"):
        validate_composition_config(parse_run_config(mapping))


@pytest.fixture
def codex_config(robotics_run_environment, monkeypatch):
    monkeypatch.setenv("ALPHAAPOLLO_AGENT_MODEL", "gpt-6-astra")
    mapping = compose_config_mapping(_RUNS / "libero_openpi_pi05_codex_agentic.yaml")
    config = parse_run_config(mapping)
    validate_composition_config(config)
    return config


@pytest.mark.parametrize("reasoning_effort", ["xhigh", "low"])
def test_codex_agentic_composition_exposes_both_actions_to_one_actual_session(
    codex_config, reasoning_effort
):
    runtime = codex_config.runtimes["robot_agent"]
    runtime_options = dict(runtime.options)
    runtime_options["session"] = {
        **runtime_options["session"],
        "reasoning_effort": reasoning_effort,
    }
    codex_config = replace(
        codex_config,
        runtimes={
            **codex_config.runtimes,
            "robot_agent": replace(runtime, options=runtime_options),
        },
    )
    validate_composition_config(codex_config)

    with _agent_method(codex_config) as (method, identity):
        session = None
        try:
            schemas = {
                spec.tool_id: spec.to_openai_tool()["function"]["parameters"]
                for spec in method._session.tool_specs()
            }
            assert set(schemas) == set(_TOOLS)
            assert schemas["vla_act"]["properties"]["steps"]["maximum"] == 15
            assert schemas["vla_act"]["properties"]["operation"]["enum"] == ["propose", "execute"]
            assert schemas["control_arm"]["properties"]["steps"]["maximum"] == 5
            assert schemas["control_arm"]["properties"]["mode"]["enum"] == ["eef", "edit"]
            assert method._session._system_prompt == codex_config.driver.options["system_prompt"]
            runtime = method.runtimes["robot_agent"]._runtime
            session = runtime._session_factory()
            assert isinstance(session, CodexAppServerSession)
            assert session._allowed_tools == frozenset(_TOOLS)
            assert session._model == "gpt-6-astra"
            assert session._effort == reasoning_effort
            assert session._settings.timeout_s == 7200
            assert session.episode_options.max_continuations == 2
            assert session.episode_options.network_retries == 3

            assert identity["driver"] == "agent"
            assert "policy_mode" not in identity
            assert identity["tools"] == list(_TOOLS)
            assert identity["max_vla_actions"] == 15
            assert method._session._max_vla_actions == 15
            assert identity["image_frame"] == "libero_policy"
            assert identity["sampling"]["reasoning"] == reasoning_effort
            assert (
                identity["system_prompt_digest"]
                == hashlib.sha256(codex_config.driver.options["system_prompt"].encode()).hexdigest()
            )
            backend = identity["generation_backend"]
            assert backend["agent"] == "codex_app_server"
            assert backend["model"] == "gpt-6-astra"
            assert backend["config"]["prompt_role"] == "developer"
            assert backend["config"]["observation_history"] == "episode_files_v1"
        finally:
            if session is not None:
                session.close()


def test_codex_agentic_history_stays_inside_fresh_episode_workspaces(codex_config):
    options = codex_config.runtimes["robot_agent"].options
    assert options["tools"] == _TOOLS
    assert options["keep_workspaces"] is True
    assert options["reuse_workspace"] is False
    assert options["workspace_root"].endswith("/agent-workspaces")
    assert options["session"]["sandbox"] == "workspace-write"
    assert codex_config.memory is None
    assert "finish" not in options["tools"]


@pytest.mark.parametrize("model", ["gpt-5.6-sol", "not-gpt-6-astra"])
def test_explicitly_disabled_review_selects_ordinary_tools_for_any_model(
    robotics_run_environment, monkeypatch, model
):
    monkeypatch.setenv("ALPHAAPOLLO_AGENT_MODEL", model)
    mapping = compose_config_mapping(_RUNS / "libero_openpi_pi05_codex_agentic.yaml")
    mapping["driver"]["options"]["vla_review"] = False
    mapping["evaluation_profile"]["profile_id"] = "ordinary_51_step_candidate_test"
    mapping["driver"]["options"]["max_vla_actions"] = 25
    mapping["driver"]["options"]["system_prompt"] = "VLA infers and executes immediately."
    mapping["runtimes"]["robot_agent"]["options"]["session"]["reasoning_effort"] = "low"
    mapping["evaluation_profile"]["prediction_horizon"] = 51
    mapping["evaluation_profile"]["replan_steps"] = 51
    options = mapping["runtimes"]["robot_agent"]["options"]
    assert options["model"] == options["session"]["model"] == model
    config = parse_run_config(mapping)
    # The method supports larger chunks; the deployed OpenPI adapter separately
    # fixes its native horizon, so test the model-specific method boundary here.
    _validate_agent_method_options(config)

    with _agent_method(config) as (method, identity):
        session = None
        try:
            schemas = {spec.tool_id: spec.parameters for spec in method._session.tool_specs()}
            assert method._session._prediction_horizon == 51
            assert method._session._replan_steps == 51
            assert schemas["vla_act"]["properties"]["max_actions"]["maximum"] == 25
            assert "operation" not in schemas["vla_act"]["properties"]
            assert schemas["control_arm"]["properties"]["steps"]["maximum"] == 10
            assert "mode" not in schemas["control_arm"]["properties"]
            assert method._session._system_prompt == config.driver.options["system_prompt"]
            assert "infers and executes immediately" in method._session._system_prompt
            assert (
                identity["system_prompt_digest"]
                == hashlib.sha256(config.driver.options["system_prompt"].encode()).hexdigest()
            )
            assert identity["max_vla_actions"] == 25
            assert identity["sampling"]["reasoning"] == "low"
            session = method.runtimes["robot_agent"]._runtime._session_factory()
            assert session._effort == "low"
        finally:
            if session is not None:
                session.close()


def test_review_rejects_oversized_horizon(robotics_run_environment, monkeypatch):
    monkeypatch.setenv("ALPHAAPOLLO_AGENT_MODEL", "gpt-6-astra")
    mapping = compose_config_mapping(_RUNS / "libero_openpi_pi05_codex_agentic.yaml")
    mapping["evaluation_profile"]["profile_id"] = "reviewed_oversized_candidate_test"
    mapping["evaluation_profile"]["prediction_horizon"] = 51
    mapping["evaluation_profile"]["replan_steps"] = 51
    config = parse_run_config(mapping)

    with pytest.raises(ConfigError, match=r"VLA review.*prediction_horizon.*1\.\.50"):
        _validate_agent_method_options(config)


@pytest.mark.parametrize("model", ["gpt-6-astra", "gpt-5.6-sol"])
def test_two_action_agent_with_vla_deployment_gets_full_native_horizon(
    robotics_run_environment, monkeypatch, model
):
    import alphaapollo.workflows._robotics.backends as backends

    _install_offline_robotics_resources(monkeypatch)
    monkeypatch.setenv("ALPHAAPOLLO_AGENT_MODEL", model)
    original_builder = backends._libero_robot_backend
    acquired = []

    def build(*args, **kwargs):
        acquired.append(kwargs)
        return original_builder(*args, **kwargs)

    monkeypatch.setattr(backends, "_libero_robot_backend", build)
    mapping = compose_config_mapping(_RUNS / "libero_openpi_pi05_codex_agentic.yaml")
    mapping["evaluation_profile"]["profile_id"] = "two_action_2000_step_test"
    for suite in mapping["evaluation_profile"]["suites"]:
        suite["policy_horizon"] = 2000
    config = parse_run_config(mapping)
    validate_composition_config(config)
    resources = compose_robotics_evaluation_resources(config)
    try:
        assert config.deployment is not None
        assert resources.method_identity["tools"] == list(_TOOLS)
        reviewed = True
        session = resources.evaluation_method._session
        assert session._vla_review is reviewed
        assert ("control_protocol" in resources.method_identity) is reviewed
        assert session._max_vla_actions == resources.method_identity["max_vla_actions"] == 15
        assert resources.method_identity["sampling"]["reasoning"] == "xhigh"
        resources.activate_backend()
        assert len(acquired) == 1
        assert acquired[0]["native_horizon"] == 2011
        assert resources.backend_identity["native_horizon"] == 2011
    finally:
        resources.close()


@pytest.fixture
def direct_mapping(robotics_run_environment):
    return compose_config_mapping(_RUNS / "liberopro_gpt_direct.yaml")


def test_gpt_preset_has_no_vla_and_preserves_requested_budget(direct_mapping, monkeypatch):
    config = parse_run_config(direct_mapping)
    validate_composition_config(config)
    assert config.deployment is None
    assert config.driver.options["image_frame"] == "libero_policy"
    assert config.evaluation_profile.rollouts_per_task == 10
    assert all(s.policy_horizon == 2000 for s in config.evaluation_profile.suites)
    assert config.runtimes["robot_agent"].options["tools"] == ("control_arm",)
    session = config.runtimes["robot_agent"].options["session"]
    assert session["sandbox"] == "workspace-write"
    assert session["reasoning_effort"] == "low"
    assert config.runtimes["robot_agent"].options["agent"] == "codex_app_server"

    import alphaapollo.workflows._robotics.backends as backends
    import alphaapollo.workflows._robotics.deployment as deployment
    import alphaapollo.workflows._robotics.methods as methods

    def build(*args, adapter, **kwargs):
        assert adapter is None
        return object(), {"driver": "agent"}

    def forbidden(*args, **kwargs):
        pytest.fail("pure GPT composition must not acquire an OpenPI service")

    monkeypatch.setattr(methods, "_build_evaluation_method", build)
    monkeypatch.setattr(deployment, "_start_managed_openpi", forbidden)

    def build_backend(*args, native_horizon, **kwargs):
        assert native_horizon == 2011
        return object()

    monkeypatch.setattr(backends, "_libero_robot_backend", build_backend)
    resources = compose_robotics_evaluation_resources(config)
    try:
        assert resources.adapter_identity == {"type": "none"}
        assert resources.deployment_identity == {"type": "none"}
        assert not resources.checkpoint_identity_verified
        assert resources.backend_identity["native_horizon"] == 2011
        resources.activate_backend()
    finally:
        resources.close()


@pytest.mark.parametrize(
    ("tools", "message"),
    [
        (["control_arm", "segment"], "requires driver.options.perception"),
        (["vla_act"], "vla_act requires deployment"),
    ],
)
def test_tools_require_their_provider_in_policy_frame(direct_mapping, tools, message):
    direct_mapping["driver"]["options"]["image_frame"] = "upright"
    direct_mapping["runtimes"]["robot_agent"]["options"]["tools"] = tools
    with pytest.raises(ConfigError, match=message):
        validate_composition_config(parse_run_config(direct_mapping))


def test_policy_frame_rejects_pixel_tools_until_their_frames_are_adapted(direct_mapping):
    direct_mapping["runtimes"]["robot_agent"]["options"]["tools"] = [
        "control_arm",
        "inspect_image",
        "review_history",
        "view_env_state",
    ]
    with pytest.raises(ConfigError, match="pixel-based tools require"):
        validate_composition_config(parse_run_config(direct_mapping))


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("session", "model"), "another-model", "must match"),
        (("session", "tools"), ["control_arm"], "options.session.tools"),
        (("reuse_workspace",), True, "fresh workspace"),
        (("session", "mcp_servers"), {}, "mcp_servers"),
    ],
)
def test_app_server_conflicting_configuration_fails_before_acquisition(
    direct_mapping, path, value, message
):
    options = direct_mapping["runtimes"]["robot_agent"]["options"]
    target = options
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ConfigError, match=message):
        validate_composition_config(parse_run_config(direct_mapping))


@pytest.mark.parametrize("image_frame", [None, "upright", "libero_policy"])
def test_direct_identity_records_prompt_role_and_explicit_policy_mode(
    direct_mapping, image_frame, monkeypatch
):
    import alphaapollo.workflows._robotics.deployment as deployment

    def forbidden(*args, **kwargs):
        pytest.fail("pure GPT composition must not acquire an OpenPI service")

    monkeypatch.setattr(deployment, "_start_managed_openpi", forbidden)
    if image_frame is None:
        direct_mapping["driver"]["options"].pop("image_frame")
    else:
        direct_mapping["driver"]["options"]["image_frame"] = image_frame
    config = parse_run_config(direct_mapping)
    # Exercise the public composer and its no-deployment builder call together.
    with compose_robotics_evaluation_resources(config) as resources:
        identity = resources.method_identity
        session = resources.evaluation_method._session
        assert session._image_frame == (image_frame or "upright")
        assert session._vla_review is False
        assert ("image_frame" in identity) == (image_frame is not None)
        if image_frame is not None:
            assert identity["image_frame"] == image_frame
        assert identity["policy_mode"] == "gpt_direct"
        assert identity["tools"] == ["control_arm"]
        assert identity["max_vla_actions"] is None
        assert identity["sampling"]["reasoning"] == "low"
        backend = identity["generation_backend"]
        assert backend["agent"] == "codex_app_server"
        assert backend["config"]["prompt_role"] == "developer"
        assert backend["config"]["observation_history"] == "episode_files_v1"


class _UnstartedRuntime(AgentRuntime):
    def run_batch(self, tasks):
        pytest.fail("composition must not run an Agent or acquire a model")

    def close(self):
        pass


class _UnstartedVLA:
    def infer(self, *, observation, prompt):
        pytest.fail("composition must not perform VLA inference")

    def quarantine(self, error):
        pytest.fail("composition must not quarantine a VLA")


@pytest.mark.parametrize(
    "normal_filename",
    [
        "libero_openpi_pi05_agentic.yaml",
        "libero_openpi_pi05_pi_agentic.yaml",
        "libero_openpi_pi05_pi_configured_default.yaml",
    ],
)
def test_gpt_direct_does_not_change_agent_vla_composition(
    robotics_run_environment, monkeypatch, normal_filename
):
    """Exercise the shared method builder in normal -> Direct -> normal order."""
    monkeypatch.setenv("ALPHAAPOLLO_PI_PROVIDER", "deepseek")
    monkeypatch.setenv("ALPHAAPOLLO_AGENT_MODEL", "deepseek-model")
    sessions = []
    runtime_arguments = []

    def build_runtime(resolved, **kwargs):
        runtime_arguments.append((resolved.resource, kwargs))
        return _UnstartedRuntime(), None

    monkeypatch.setattr(methods.runtime_resources, "_build_runtime", build_runtime)

    def compose(filename):
        mapping = compose_config_mapping(_RUNS / filename)
        config = parse_run_config(mapping)
        validate_composition_config(config)
        return mapping, config

    def build(config):
        with _agent_method(config) as (method, identity):
            sessions.append(method._session)
            assert identity["orchestration"] == "workflow"
            assert method._workflow.get_role("agent").system_prompt == (
                config.driver.options["system_prompt"].strip()
            )
            return identity

    before_mapping, before = compose(normal_filename)
    before_snapshot = deepcopy(before_mapping)
    before_identity = build(before)

    _, direct = compose("liberopro_gpt_direct.yaml")
    direct_identity = build(direct)

    after_mapping, after = compose(normal_filename)
    after_identity = build(after)

    assert before_mapping == before_snapshot == after_mapping
    assert before == after
    assert before_identity == after_identity
    assert before.deployment is not None
    assert direct.deployment is None
    assert "policy_mode" not in before_identity
    assert direct_identity["policy_mode"] == "gpt_direct"

    normal_prompt = before.driver.options["system_prompt"]
    direct_prompt = direct.driver.options["system_prompt"]
    assert direct_prompt != normal_prompt
    assert [session._system_prompt for session in sessions] == [
        normal_prompt.strip(),
        direct_prompt.strip(),
        normal_prompt.strip(),
    ]
    assert [session._tool_ids for session in sessions] == [
        ("vla_act", "finish"),
        ("control_arm",),
        ("vla_act", "finish"),
    ]
    assert [session._image_frame for session in sessions] == [
        "upright",
        "libero_policy",
        "upright",
    ]
    assert runtime_arguments[0][0] == runtime_arguments[2][0]
    assert runtime_arguments[0][1]["tools"] == runtime_arguments[2][1]["tools"]
    assert runtime_arguments[1][0].options["agent"] == "codex_app_server"
    assert runtime_arguments[1][0].options["session"]["reasoning_effort"] == "low"
    assert [tool["function"]["name"] for tool in runtime_arguments[1][1]["tools"]] == [
        "control_arm"
    ]
    normal_options = runtime_arguments[0][0].options
    assert "reasoning_effort" not in normal_options.get("session", {})
    if normal_options.get("agent") == "pi":
        assert normal_options["session"]["image_history_messages"] == 2
