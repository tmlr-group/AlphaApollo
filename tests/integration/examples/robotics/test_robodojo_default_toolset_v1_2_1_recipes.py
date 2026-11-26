"""The v1.2.1 recipes: v1.1 plus two named changes (toolset, continuation), and GPT."""

from copy import deepcopy

import pytest

from alphaapollo.domains.robotics.tools import default_toolset
from alphaapollo.workflows.config import ConfigError
from alphaapollo.workflows.setup.robotics.config import parse_robotics_run_config
from alphaapollo.workflows.setup.robotics.resources import validate_composition_config
from tests.integration.examples.robotics.test_robodojo_default_toolset_recipes import (
    _SESSION,
    V1_GRANT,
    V1_IMAGE,
    V1_VARIANTS,
    _changed,
    _compose_v1,
    _validate,
)
from tests.integration.examples.robotics.test_robodojo_default_toolset_recipes import (
    integrated as integrated,
)
from tests.integration.workflows.test_robodojo_evaluation import prepared as prepared

V1_1 = "robodojo_default_toolset_v1_1.yaml"
V1_1_GPT = "robodojo_default_toolset_v1_1_gpt.yaml"
V1_2_1 = "robodojo_default_toolset_v1_2_1.yaml"
V1_2_1_GPT = "robodojo_default_toolset_v1_2_1_gpt.yaml"
# Every key v1.2.1 changes relative to robodojo_default_toolset_v1_1.yaml.
V1_2_1_CHANGES = {"driver.options.toolset", f"{_SESSION}.continue_limit"}


@pytest.mark.parametrize(("base", "name"), [(V1_1, V1_2_1), (V1_1_GPT, V1_2_1_GPT)])
def test_v1_2_1_recipe_is_v1_1_with_two_changes(prepared, monkeypatch, tmp_path, base, name):
    before = _compose_v1(monkeypatch, tmp_path, base)
    raw = _compose_v1(monkeypatch, tmp_path, name)
    assert _changed(before, raw) == {"execution.run_id", *V1_2_1_CHANGES}
    assert raw["driver"]["options"]["toolset"] == default_toolset.TOOLSET_V1_2_1_ID
    session = raw["runtimes"]["robot_agent"]["options"]["session"]
    assert session["continue_limit"] == 2
    assert "continue_limit" not in before["runtimes"]["robot_agent"]["options"]["session"]


def test_v1_2_1_gpt_changes_only_the_model_side(prepared, monkeypatch, tmp_path):
    base = _compose_v1(monkeypatch, tmp_path, V1_2_1)
    raw = _compose_v1(monkeypatch, tmp_path, V1_2_1_GPT)
    assert _changed(base, raw) == {
        "execution.run_id",
        *V1_VARIANTS["robodojo_default_toolset_v1_gpt.yaml"],
    }
    session = raw["runtimes"]["robot_agent"]["options"]["session"]
    assert session["provider"] == "openai" and session["model"] == "gpt-6.1-terra"
    assert session["thinking"] == "low"
    for key in ("sampling", "context_limit", "audit_directory"):
        assert key in session and session[key] is None, key


@pytest.mark.parametrize("name", [V1_2_1, V1_2_1_GPT])
def test_v1_2_1_recipe_method(prepared, monkeypatch, tmp_path, integrated, name):
    from alphaapollo.workflows.setup.robotics import methods

    raw = _compose_v1(monkeypatch, tmp_path, name)
    config = parse_robotics_run_config(raw)
    validate_composition_config(config)
    spec = _validate(raw)
    assert spec.toolset == default_toolset.TOOLSET_V1_2_1_ID
    assert spec.capabilities.runtime_tool_ids == tuple(V1_GRANT)
    assert spec.capabilities.workspace_tool_ids == default_toolset.GENERAL_TOOL_IDS
    assert spec.system_prompt == default_toolset.build_system_prompt_v1_2_1()
    assert default_toolset.is_system_prompt(spec.toolset, spec.system_prompt)
    assert spec.workspace["image"] == V1_IMAGE
    assert spec.workspace["robot_cli"] == {
        "bash_timeout_s": 600,
        "max_actions_per_call": 16,
        "stop_after_failure": True,
    }
    assert spec.runtime_spec.session_options["continue_limit"] == 2
    monkeypatch.setattr(methods, "workspace_interface_sha256", lambda *args, **kwargs: kwargs)
    identity = methods._agent_method_identity(
        config, spec=spec, pi_configured_default=False, pi_runner_version=None
    )
    assert identity["toolset"] == default_toolset.toolset_identity(spec.toolset)
    assert identity["toolset"]["version"] == "v1.2.1"


def test_v1_2_1_prompt_needs_the_relay_rule(prepared, monkeypatch, tmp_path, integrated):
    raw = _compose_v1(monkeypatch, tmp_path, V1_2_1)
    changed = deepcopy(raw)
    changed["driver"]["options"]["workspace"]["robot_cli"]["stop_after_failure"] = False
    with pytest.raises(ConfigError, match="requires driver.options.workspace.robot_cli.stop"):
        _validate(changed)


@pytest.mark.parametrize(
    ("base", "name", "toolset"),
    [
        (V1_2_1, "robodojo_default_toolset_v1_2_2.yaml", default_toolset.TOOLSET_V1_2_2_ID),
        (V1_2_1_GPT, "robodojo_default_toolset_v1_2_2_gpt.yaml", default_toolset.TOOLSET_V1_2_2_ID),
        (V1_2_1, "robodojo_default_toolset_v1_2_3.yaml", default_toolset.TOOLSET_V1_2_3_ID),
        (V1_2_1_GPT, "robodojo_default_toolset_v1_2_3_gpt.yaml", default_toolset.TOOLSET_V1_2_3_ID),
        (V1_2_1, "robodojo_default_toolset_v1_2_4.yaml", default_toolset.TOOLSET_V1_2_4_ID),
        (V1_2_1_GPT, "robodojo_default_toolset_v1_2_4_gpt.yaml", default_toolset.TOOLSET_V1_2_4_ID),
    ],
)
def test_v1_2_2_changes_only_the_toolset(
    prepared, monkeypatch, tmp_path, integrated, base, name, toolset
):
    before = _compose_v1(monkeypatch, tmp_path, base)
    raw = _compose_v1(monkeypatch, tmp_path, name)
    assert _changed(before, raw) == {"execution.run_id", "driver.options.toolset"}
    spec = _validate(raw)
    assert spec.toolset == toolset
    assert spec.system_prompt == default_toolset.build_system_prompt_v1_2_1()


def test_v1_2_4_time_pace_is_lean_v1_2_4_with_only_the_toolset_changed(
    prepared, monkeypatch, tmp_path, integrated
):
    base = _compose_v1(monkeypatch, tmp_path, "robodojo_default_toolset_v1_2_4_lean.yaml")
    raw = _compose_v1(monkeypatch, tmp_path, "robodojo_default_toolset_v1_2_4_time_pace.yaml")
    assert _changed(base, raw) == {"execution.run_id", "driver.options.toolset"}
    assert base["driver"]["options"]["toolset"] == default_toolset.TOOLSET_V1_2_4_ID
    spec = _validate(raw)
    assert spec.toolset == default_toolset.TOOLSET_V1_2_4_TIME_PACE_ID
    assert spec.system_prompt == default_toolset.build_system_prompt_v1_2_1()
    assert default_toolset.toolset_identity(spec.toolset)["version"] == "v1.2.4"


# Recipes of the skills and programs goal (P1, P3): the lean v1.2.4 GPT recipe (the GPT
# default before 11-26) with the toolset and the relay's actions per bash call changed.
PROGRAMS_CHANGES = {
    "execution.run_id",
    "driver.options.toolset",
    "driver.options.workspace.robot_cli.max_actions_per_call",
}


@pytest.mark.parametrize(
    ("name", "toolset"),
    [
        (
            "robodojo_default_toolset_programs_gpt.yaml",
            default_toolset.TOOLSET_V1_2_4_PROGRAMS_ID,
        ),
        (
            "robodojo_default_toolset_programs_forced_gpt.yaml",
            default_toolset.TOOLSET_V1_2_4_PROGRAMS_FORCED_ID,
        ),
    ],
)
def test_programs_recipes_are_lean_v1_2_4_gpt_with_toolset_and_relay_limit(
    prepared, monkeypatch, tmp_path, integrated, name, toolset
):
    from alphaapollo.workflows.setup.robotics import methods

    base = _compose_v1(monkeypatch, tmp_path, "robodojo_default_toolset_v1_2_4_lean_gpt.yaml")
    raw = _compose_v1(monkeypatch, tmp_path, name)
    assert _changed(base, raw) == PROGRAMS_CHANGES
    assert base["driver"]["options"]["toolset"] == default_toolset.TOOLSET_V1_2_4_ID
    assert base["driver"]["options"]["workspace"]["robot_cli"]["max_actions_per_call"] == 16
    assert raw["execution"]["run_id"] != base["execution"]["run_id"]
    config = parse_robotics_run_config(raw)
    validate_composition_config(config)
    spec = _validate(raw)
    assert spec.toolset == toolset
    assert spec.capabilities.runtime_tool_ids == tuple(V1_GRANT)
    assert spec.capabilities.workspace_tool_ids == default_toolset.GENERAL_TOOL_IDS
    assert spec.system_prompt == default_toolset.system_prompt(toolset)
    assert spec.system_prompt != default_toolset.system_prompt(default_toolset.TOOLSET_V1_2_4_ID)
    assert default_toolset.is_system_prompt(spec.toolset, spec.system_prompt)
    assert spec.workspace["robot_cli"] == {
        "bash_timeout_s": 600,
        "max_actions_per_call": 32,
        "stop_after_failure": True,
    }
    monkeypatch.setattr(methods, "workspace_interface_sha256", lambda *args, **kwargs: kwargs)
    identity = methods._agent_method_identity(
        config, spec=spec, pi_configured_default=False, pi_runner_version=None
    )
    assert identity["toolset"] == default_toolset.toolset_identity(toolset)
    assert identity["toolset"]["version"] == "v1.2.4"


def test_p1_recipe_is_the_gpt_default_apart_from_its_run_id(
    prepared, monkeypatch, tmp_path, integrated
):
    default = _compose_v1(monkeypatch, tmp_path, "robodojo_default_toolset_gpt.yaml")
    p1 = _compose_v1(monkeypatch, tmp_path, "robodojo_default_toolset_programs_gpt.yaml")
    assert _changed(default, p1) == {"execution.run_id"}


# General baselines (AlphaDiana's method recipes inherit the default and change only the
# toolset and, for the Vanilla model, the grant): workspace: null drops the inherited
# workspace, as removing the key does.
@pytest.mark.parametrize(
    "recipe", ["robodojo_default_toolset_gpt.yaml", "robodojo_default_toolset.yaml"]
)
@pytest.mark.parametrize("general_tools", [True, False])
def test_general_toolset_on_the_default_recipe(
    prepared, monkeypatch, tmp_path, integrated, recipe, general_tools
):
    from alphaapollo.workflows.setup.robotics import methods

    general = default_toolset.TOOLSET_GENERAL_V1_2_4_ID
    raw = deepcopy(_compose_v1(monkeypatch, tmp_path, recipe))
    raw["driver"]["options"]["toolset"] = general
    if not general_tools:
        raw["driver"]["options"]["workspace"] = None
        raw["runtimes"]["robot_agent"]["options"]["tools"] = list(default_toolset.TOOL_IDS)
    config = parse_robotics_run_config(raw)
    validate_composition_config(config)
    spec = _validate(raw)
    assert spec.toolset == general
    assert spec.capabilities.tool_ids == default_toolset.TOOL_IDS
    assert spec.system_prompt == default_toolset.system_prompt(general, general_tools=general_tools)
    monkeypatch.setattr(methods, "workspace_interface_sha256", lambda *args, **kwargs: kwargs)
    identity = methods._agent_method_identity(
        config, spec=spec, pi_configured_default=False, pi_runner_version=None
    )
    if general_tools:
        assert spec.capabilities.workspace_tool_ids == default_toolset.GENERAL_TOOL_IDS
        assert spec.workspace["robot_cli"] == {
            "bash_timeout_s": 600,
            "max_actions_per_call": 32,
            "stop_after_failure": True,
        }
    else:
        assert spec.capabilities.workspace_tool_ids == () and spec.workspace is None
        assert "workspace" not in identity
        popped = deepcopy(raw)
        popped["driver"]["options"].pop("workspace")
        popped_config = parse_robotics_run_config(popped)
        popped_spec = _validate(popped)
        assert identity == methods._agent_method_identity(
            popped_config,
            spec=popped_spec,
            pi_configured_default=False,
            pi_runner_version=None,
        )


def test_workspace_null_with_the_general_tools_is_refused(
    prepared, monkeypatch, tmp_path, integrated
):
    raw = deepcopy(_compose_v1(monkeypatch, tmp_path, "robodojo_default_toolset_gpt.yaml"))
    raw["driver"]["options"]["workspace"] = None
    with pytest.raises(ConfigError, match="only together with driver.options.workspace"):
        _validate(raw)


def test_general_toolset_refuses_workspace_skills(prepared, monkeypatch, tmp_path, integrated):
    import sys

    from alphaapollo.domains.robotics.planning.methods._agentic.session import AgentEpisodeSession

    general = default_toolset.TOOLSET_GENERAL_V1_2_4_ID
    raw = deepcopy(_compose_v1(monkeypatch, tmp_path, "robodojo_default_toolset_gpt.yaml"))
    raw["driver"]["options"]["toolset"] = general
    raw["driver"]["options"]["workspace"]["skills"] = {"enabled": True}
    with pytest.raises(ConfigError, match="has no skills"):
        _validate(raw)
    # Refused even when the skills package lists no skills yet.
    skills_module = sys.modules["alphaapollo.domains.robotics.skills"]
    monkeypatch.setattr(skills_module, "discover_skills", lambda: [])
    with pytest.raises(ConfigError, match="has no skills"):
        _validate(raw)
    with pytest.raises(ValueError, match="has no skills"):
        AgentEpisodeSession(
            adapter=None,
            load_artifact=lambda ref: b"",
            system_prompt=default_toolset.system_prompt(general),
            prediction_horizon=50,
            replan_steps=10,
            max_vla_actions=15,
            tool_timeout_s=120,
            runtime_max_turns=None,
            quarantine=None,
            memory=None,
            tool_ids=default_toolset.TOOL_IDS,
            perception_provider=None,
            perception_capabilities=None,
            perception_provider_identity=None,
            arm_names=("left", "right"),
            toolset=general,
            workspace={"image": V1_IMAGE, "skills": True},
        )
