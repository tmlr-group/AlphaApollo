"""The existing Agent+VLA preset composes one planner with both action tools."""

import hashlib
from dataclasses import replace
from pathlib import Path

import pytest

from alphaapollo.reasoning.runtime.external.agents.codex_app_server import CodexAppServerSession
from alphaapollo.workflows._robotics.methods import (
    _build_agent_method,
    _resolve_review_policy,
    _validate_agent_method_options,
)
from alphaapollo.workflows.config import ConfigError, compose_config_mapping, parse_run_config
from alphaapollo.workflows.resources import (
    compose_robotics_evaluation_resources,
    validate_composition_config,
)
from tests.examples.robotics.test_robotics_evaluation_runs import (
    _install_offline_robotics_resources,
)
from tests.examples.robotics.test_robotics_evaluation_runs import (
    robotics_run_environment as robotics_run_environment,
)

_RUNS = Path("examples/robotics/configs/runs")
_TOOLS = ("control_arm", "vla_act")


@pytest.mark.parametrize("agent", ["pi", "codex_app_server", "codex"])
def test_explicit_review_runtime_contract(codex_config, agent):
    runtime = codex_config.runtimes["robot_agent"]
    runtime = replace(
        runtime, options={**runtime.options, "agent": agent, "model": "deepseek-test"}
    )
    options = {"vla_review": True, "max_vla_actions": 15, "system_prompt": "review"}
    if agent == "codex":
        with pytest.raises(ConfigError, match="external pi or codex_app_server"):
            _resolve_review_policy(options, runtime, _TOOLS)
    else:
        resolved, returned, enabled = _resolve_review_policy(options, runtime, _TOOLS)
        assert returned is runtime
        assert enabled is True
        assert resolved["system_prompt"] == "review"


@pytest.mark.parametrize("model", ["DeepSeek-V4.1-Flash", "qwen-test", "gpt-6-astra"])
def test_pi_review_preset_binds_review_tools_without_changing_model(
    robotics_run_environment, monkeypatch, model
):
    monkeypatch.setenv("ALPHAAPOLLO_AGENT_MODEL", model)
    monkeypatch.setenv("ALPHAAPOLLO_PI_PROVIDER", "openai")
    config = parse_run_config(compose_config_mapping(_RUNS / "libero_openpi_pi05_pi_reviewed.yaml"))
    validate_composition_config(config)
    spec = _validate_agent_method_options(config)

    class Adapter:
        quarantine = None

        def infer(self, *, observation, prompt):
            pytest.fail("composition must not infer")

    owned = []
    try:
        method, identity = _build_agent_method(
            config,
            spec=spec,
            root=None,
            adapter=Adapter(),
            load_artifact=lambda ref: b"",
            owned=owned,
            pi_configured_default=False,
            pi_runner_version=None,
        )
        schemas = {
            s.tool_id: s.to_openai_tool()["function"]["parameters"]
            for s in method._runner.tool_specs()
        }
        assert schemas["vla_act"]["properties"]["operation"]["enum"] == ["propose", "execute"]
        assert schemas["control_arm"]["properties"]["mode"]["enum"] == ["eef", "edit"]
        assert identity["model"] == model
        assert identity["max_vla_actions"] == 15
        assert identity["control_protocol"]["name"] == "gpt6_vla_review_v1"
        assert method._runner._system_prompt == config.driver.options["system_prompt"]
    finally:
        for resource in reversed(owned):
            resource.close()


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


def test_explicit_review_false_preserves_immediate_tools(robotics_run_environment, monkeypatch):
    monkeypatch.setenv("ALPHAAPOLLO_AGENT_MODEL", "gpt-6-astra")
    monkeypatch.setenv("ALPHAAPOLLO_PI_PROVIDER", "openai")
    mapping = compose_config_mapping(_RUNS / "libero_openpi_pi05_pi_reviewed.yaml")
    mapping["driver"]["options"]["vla_review"] = False
    spec = _validate_agent_method_options(parse_run_config(mapping))
    assert spec.vla_review is False


@pytest.mark.parametrize("model", ["gpt-6-astra", "DeepSeek-V4.1-Flash"])
def test_model_name_never_implicitly_enables_review(robotics_run_environment, monkeypatch, model):
    monkeypatch.setenv("ALPHAAPOLLO_AGENT_MODEL", model)
    monkeypatch.setenv("ALPHAAPOLLO_PI_PROVIDER", "openai")
    mapping = compose_config_mapping(_RUNS / "libero_openpi_pi05_pi_reviewed.yaml")
    del mapping["driver"]["options"]["vla_review"]
    assert not _validate_agent_method_options(parse_run_config(mapping)).vla_review


def test_pi_and_codex_presets_share_the_review_policy(robotics_run_environment, monkeypatch):
    monkeypatch.setenv("ALPHAAPOLLO_AGENT_MODEL", "gpt-6-astra")
    monkeypatch.setenv("ALPHAAPOLLO_PI_PROVIDER", "openai")
    configs = [
        parse_run_config(compose_config_mapping(_RUNS / name))
        for name in ("libero_openpi_pi05_pi_reviewed.yaml", "libero_openpi_pi05_codex_agentic.yaml")
    ]
    for key in ("vla_review", "max_vla_actions", "system_prompt"):
        assert configs[0].driver.options[key] == configs[1].driver.options[key]


@pytest.mark.parametrize("tools", [["vla_act"], ["control_arm"], [*_TOOLS, "finish"]])
def test_explicit_review_requires_the_two_tool_contract(
    robotics_run_environment, monkeypatch, tools
):
    monkeypatch.setenv("ALPHAAPOLLO_AGENT_MODEL", "deepseek-test")
    monkeypatch.setenv("ALPHAAPOLLO_PI_PROVIDER", "openai")
    mapping = compose_config_mapping(_RUNS / "libero_openpi_pi05_pi_reviewed.yaml")
    mapping["runtimes"]["robot_agent"]["options"]["tools"] = tools
    with pytest.raises(ConfigError, match="exactly control_arm and vla_act"):
        validate_composition_config(parse_run_config(mapping))


@pytest.fixture
def codex_config(robotics_run_environment, monkeypatch):
    monkeypatch.setenv("ALPHAAPOLLO_AGENT_MODEL", "gpt-6-astra")
    mapping = compose_config_mapping(_RUNS / "libero_openpi_pi05_codex_agentic.yaml")
    config = parse_run_config(mapping)
    validate_composition_config(config)
    return config


def test_codex_control_tools_keep_existing_agentic_dataset_deployment_and_coverage(
    codex_config, monkeypatch
):
    # The sibling Pi preset shares the unchanged external-Agent+VLA parent.
    monkeypatch.setenv("ALPHAAPOLLO_PI_PROVIDER", "openai")
    baseline = parse_run_config(
        compose_config_mapping(_RUNS / "libero_openpi_pi05_pi_agentic.yaml")
    )
    assert codex_config.dataset == baseline.dataset
    assert codex_config.deployment == baseline.deployment
    assert codex_config.evaluation_profile == baseline.evaluation_profile
    assert codex_config.execution.coverage == baseline.execution.coverage
    assert codex_config.execution.scope == baseline.execution.scope == "diagnostic"
    assert codex_config.driver.options["max_vla_actions"] == 15
    assert codex_config.workflow is None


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

    class Adapter:
        quarantine = None

        def infer(self, *, observation, prompt):
            pytest.fail("configuration composition must not invoke a learned policy")

    owned = []
    session = None
    try:
        method, identity = _build_agent_method(
            codex_config,
            spec=_validate_agent_method_options(codex_config),
            root=None,
            adapter=Adapter(),
            load_artifact=lambda ref: b"",
            owned=owned,
            pi_configured_default=False,
            pi_runner_version=None,
        )
        schemas = {
            spec.tool_id: spec.to_openai_tool()["function"]["parameters"]
            for spec in method._runner.tool_specs()
        }
        assert set(schemas) == set(_TOOLS)
        assert schemas["vla_act"]["properties"]["steps"]["maximum"] == 15
        assert schemas["vla_act"]["properties"]["operation"]["enum"] == ["propose", "execute"]
        assert schemas["control_arm"]["properties"]["steps"]["maximum"] == 5
        assert schemas["control_arm"]["properties"]["mode"]["enum"] == ["eef", "edit"]
        assert method._runner._system_prompt == codex_config.driver.options["system_prompt"]
        runtime = method._runner._runtime
        session = runtime._session_factory()
        assert isinstance(session, CodexAppServerSession)
        assert session._tools == _TOOLS
        assert session._model == "gpt-6-astra"
        assert session._effort == reasoning_effort
        assert session._settings.timeout_s == 7200
        assert session._max_continuations == 2 and session._network_retries == 3

        assert identity["driver"] == "agent"
        assert "policy_mode" not in identity
        assert identity["tools"] == list(_TOOLS)
        assert identity["max_vla_actions"] == 15
        assert method._runner._max_vla_actions == 15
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
        for resource in reversed(owned):
            resource.close()


@pytest.mark.parametrize("reasoning_effort", ["", "automatic", None, True, []])
def test_review_rejects_invalid_reasoning_effort_before_composition(
    robotics_run_environment, monkeypatch, reasoning_effort
):
    monkeypatch.setenv("ALPHAAPOLLO_AGENT_MODEL", "gpt-6-astra")
    mapping = compose_config_mapping(_RUNS / "libero_openpi_pi05_codex_agentic.yaml")
    mapping["runtimes"]["robot_agent"]["options"]["session"]["reasoning_effort"] = reasoning_effort
    config = parse_run_config(mapping)
    with pytest.raises(ConfigError, match=r"session"):
        validate_composition_config(config)


def test_codex_agentic_history_stays_inside_fresh_episode_workspaces(codex_config):
    options = codex_config.runtimes["robot_agent"].options
    assert options["tools"] == _TOOLS
    assert options["keep_workspaces"] is True
    assert options["reuse_workspace"] is False
    assert options["workspace_root"].endswith("/agent-workspaces")
    assert options["session"]["sandbox"] == "workspace-write"
    assert codex_config.memory is None
    assert "finish" not in options["tools"]


def test_codex_agentic_defaults_to_gpt6_when_model_environment_is_absent(
    robotics_run_environment, monkeypatch
):
    monkeypatch.delenv("ALPHAAPOLLO_AGENT_MODEL")
    mapping = compose_config_mapping(_RUNS / "libero_openpi_pi05_codex_agentic.yaml")
    config = parse_run_config(mapping)
    validate_composition_config(config)
    options = config.runtimes["robot_agent"].options
    assert options["model"] == options["session"]["model"] == "gpt-6-astra"
    assert _validate_agent_method_options(config).vla_review


def test_review_recipe_describes_fresh_proposals_and_two_distinct_judgments(codex_config):
    recipe = codex_config.driver.options
    assert recipe["max_vla_actions"] == 15
    prompt = recipe["system_prompt"]
    for field in (
        "task_progress",
        "verified_completed",
        "currently_attempting",
        "remaining",
        "current_subgoal",
        "execution_status",
        "execution_evidence",
        "expected_next_intent",
        "predicted_next_intent",
        "intent_status",
        "intent_evidence",
    ):
        assert field in prompt
    assert 'operation="propose"' in prompt and 'operation="execute"' in prompt
    assert 'mode="eef"' in prompt and 'mode="edit"' in prompt
    assert "1-15 native steps" in prompt and "1-5 native steps" in prompt
    assert "new proposal before acting again" in prompt
    assert "candidate_actions" in prompt
    assert 'execution_status="failed"' in prompt and 'intent_status="misaligned"' in prompt
    assert "controller_targets" in prompt and "robot_fk" in prompt
    assert "Neither is a simulated physical rollout" in prompt
    assert "no SAM service is supplied" in prompt
    assert "original task instruction" in prompt
    assert "infers and executes immediately" not in prompt
    assert "default of 25" not in prompt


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

    class Adapter:
        quarantine = None

        def infer(self, *, observation, prompt):
            pytest.fail("configuration composition must not invoke a learned policy")

    owned = []
    session = None
    try:
        method, identity = _build_agent_method(
            config,
            spec=_validate_agent_method_options(config),
            root=None,
            adapter=Adapter(),
            load_artifact=lambda ref: b"",
            owned=owned,
            pi_configured_default=False,
            pi_runner_version=None,
        )
        schemas = {spec.tool_id: spec.parameters for spec in method._runner.tool_specs()}
        assert method._runner._prediction_horizon == 51
        assert method._runner._replan_steps == 51
        assert schemas["vla_act"]["properties"]["max_actions"]["maximum"] == 25
        assert "operation" not in schemas["vla_act"]["properties"]
        assert schemas["control_arm"]["properties"]["steps"]["maximum"] == 10
        assert "mode" not in schemas["control_arm"]["properties"]
        assert method._runner._system_prompt == config.driver.options["system_prompt"]
        assert "infers and executes immediately" in method._runner._system_prompt
        assert (
            identity["system_prompt_digest"]
            == hashlib.sha256(config.driver.options["system_prompt"].encode()).hexdigest()
        )
        assert identity["max_vla_actions"] == 25
        assert identity["sampling"]["reasoning"] == "low"
        session = method._runner._runtime._session_factory()
        assert session._effort == "low"
    finally:
        if session is not None:
            session.close()
        for resource in reversed(owned):
            resource.close()


def test_review_rejects_oversized_horizon_before_runtime_resource_construction(
    robotics_run_environment, monkeypatch
):
    from alphaapollo.workflows._robotics import methods

    monkeypatch.setenv("ALPHAAPOLLO_AGENT_MODEL", "gpt-6-astra")
    mapping = compose_config_mapping(_RUNS / "libero_openpi_pi05_codex_agentic.yaml")
    mapping["evaluation_profile"]["profile_id"] = "reviewed_oversized_candidate_test"
    mapping["evaluation_profile"]["prediction_horizon"] = 51
    mapping["evaluation_profile"]["replan_steps"] = 51
    config = parse_run_config(mapping)

    def unexpected_runtime(*args, **kwargs):
        pytest.fail("invalid reviewed horizons must fail before acquiring a runtime")

    monkeypatch.setattr(methods.runtime_resources, "_build_runtime", unexpected_runtime)
    with pytest.raises(ConfigError, match=r"VLA review.*prediction_horizon.*1\.\.50"):
        _validate_agent_method_options(config)

    class Adapter:
        quarantine = None

        def infer(self, *, observation, prompt):
            pytest.fail("invalid reviewed horizons must not invoke the VLA")

    owned = []
    with pytest.raises(ValueError, match=r"VLA review.*prediction_horizon.*1\.\.50"):
        _build_agent_method(
            config,
            spec=_validate_agent_method_options(config),
            root=None,
            adapter=Adapter(),
            load_artifact=lambda ref: pytest.fail("invalid horizons must not load artifacts"),
            owned=owned,
            pi_configured_default=False,
            pi_runner_version=None,
        )
    assert owned == []


def test_existing_robocasa_agentic_recipe_accepts_both_action_tools(
    robotics_run_environment, monkeypatch, tmp_path
):
    monkeypatch.setenv("ALPHAAPOLLO_ROBOCASA_DATASET", str(tmp_path / "robocasa"))
    monkeypatch.setenv("ALPHAAPOLLO_ROBOCASA_CKPT_IDENTITY", "robocasa-test-checkpoint")
    mapping = compose_config_mapping(_RUNS / "robocasa365_openpi_pi05_agentic.yaml")
    mapping["runtimes"]["robot_agent"]["options"]["tools"] = list(_TOOLS)
    mapping["driver"]["options"]["image_frame"] = "upright"
    config = parse_run_config(mapping)
    validate_composition_config(config)
    assert config.evaluation_profile.benchmark == "robocasa"
    assert "perception" not in config.driver.options
    assert config.runtimes["robot_agent"].options["tools"] == _TOOLS
    assert config.driver.options["max_vla_actions"] == 100
    assert config.driver.options["image_frame"] == "upright"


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
        assert resources.method["tools"] == list(_TOOLS)
        reviewed = True
        runner = resources.evaluation_method._runner
        assert runner._vla_review is reviewed
        assert ("control_protocol" in resources.method) is reviewed
        assert runner._max_vla_actions == resources.method["max_vla_actions"] == 15
        assert resources.method["sampling"]["reasoning"] == "xhigh"
        resources.activate_backend()
        assert len(acquired) == 1
        assert acquired[0]["native_horizon"] == 2011
        assert resources.backend_identity["native_horizon"] == 2011
    finally:
        resources.close()
