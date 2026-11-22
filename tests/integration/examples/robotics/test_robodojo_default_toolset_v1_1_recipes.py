"""The v1.1 recipes: v1 plus three named changes, and the variants of v1.1."""

from copy import deepcopy

import pytest

from alphaapollo.domains.robotics.tools import default_toolset
from alphaapollo.workflows.config import ConfigError
from alphaapollo.workflows.setup.robotics.config import parse_robotics_run_config
from alphaapollo.workflows.setup.robotics.resources import validate_composition_config
from tests.integration.examples.robotics.test_robodojo_default_toolset_recipes import (
    _SESSION,
    FAKE_SKILLS,
    V1,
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
_CLI = "driver.options.workspace.robot_cli"
# Every key v1.1 changes relative to robodojo_default_toolset_v1.yaml.
V1_1_CHANGES = {
    "driver.options.toolset",
    f"{_CLI}.stop_after_failure",
    f"{_CLI}.max_actions_per_call",
    f"{_SESSION}.sampling.thinking_token_budget",
}
# Every key a variant changes relative to robodojo_default_toolset_v1_1.yaml.
V1_1_VARIANTS = {
    "robodojo_default_toolset_v1_1_skills.yaml": {"driver.options.workspace.skills"},
    "robodojo_default_toolset_v1_1_single_view.yaml": {
        "driver.options.toolset",
        "driver.options.locate_service",
    },
    "robodojo_default_toolset_v1_1_gpt.yaml": V1_VARIANTS["robodojo_default_toolset_v1_gpt.yaml"],
}
V1_1_NAMES = (V1_1, *V1_1_VARIANTS)


def test_v1_1_recipe_is_v1_with_three_changes(prepared, monkeypatch, tmp_path):
    base = _compose_v1(monkeypatch, tmp_path, V1)
    raw = _compose_v1(monkeypatch, tmp_path, V1_1)
    assert _changed(base, raw) == {"execution.run_id", *V1_1_CHANGES}
    session = raw["runtimes"]["robot_agent"]["options"]["session"]
    assert session["sampling"] == {
        "temperature": 1,
        "top_p": 0.95,
        "seed": 0,
        "thinking_token_budget": 1536,
    }
    driver = raw["driver"]["options"]
    assert driver["toolset"] == default_toolset.TOOLSET_V1_1_ID
    assert driver["workspace"]["robot_cli"] == {
        "enabled": True,
        "bash_timeout_s": 600,
        "stop_after_failure": True,
        "max_actions_per_call": 16,
    }
    # v1 itself keeps the relay without the rule and no budget.
    assert base["driver"]["options"]["workspace"]["robot_cli"] == {
        "enabled": True,
        "bash_timeout_s": 600,
    }
    assert (
        "thinking_token_budget"
        not in base["runtimes"]["robot_agent"]["options"]["session"]["sampling"]
    )


@pytest.mark.parametrize("name", V1_1_VARIANTS)
def test_v1_1_variant_changes_only_what_it_names(prepared, monkeypatch, tmp_path, name):
    base = _compose_v1(monkeypatch, tmp_path, V1_1)
    raw = _compose_v1(monkeypatch, tmp_path, name)
    assert _changed(base, raw) == {"execution.run_id", *V1_1_VARIANTS[name]}
    session = raw["runtimes"]["robot_agent"]["options"]["session"]
    if "gpt" in name:
        # B and C, not A: sampling (with the vLLM budget) is null for OpenAI's provider.
        assert session["provider"] == "openai" and session["model"] == "gpt-6.1-terra"
        assert session["thinking"] == "low"
        for key in ("sampling", "context_limit", "audit_directory"):
            assert key in session and session[key] is None, key
    else:
        assert session["sampling"]["thinking_token_budget"] == 1536
    assert raw["driver"]["options"]["workspace"]["robot_cli"]["stop_after_failure"] is True


@pytest.mark.parametrize("name", V1_1_NAMES)
def test_v1_1_recipe_method_follows_the_grant(prepared, monkeypatch, tmp_path, integrated, name):
    from alphaapollo.workflows.setup.robotics import methods

    raw = _compose_v1(monkeypatch, tmp_path, name)
    config = parse_robotics_run_config(raw)
    validate_composition_config(config)
    spec = _validate(raw)
    single_view = "single_view" in name
    assert spec.toolset == (
        default_toolset.TOOLSET_V1_1_SINGLE_VIEW_ID
        if single_view
        else default_toolset.TOOLSET_V1_1_ID
    )
    assert spec.capabilities.runtime_tool_ids == tuple(V1_GRANT)
    assert spec.capabilities.workspace_tool_ids == default_toolset.GENERAL_TOOL_IDS
    skills = tuple(FAKE_SKILLS) if "skills" in name else None
    assert spec.system_prompt == default_toolset.build_system_prompt_v1_1(skills)
    assert default_toolset.is_system_prompt(spec.toolset, spec.system_prompt)
    assert spec.workspace["image"] == V1_IMAGE
    assert spec.workspace["robot_cli"] == {
        "bash_timeout_s": 600,
        "max_actions_per_call": 16,
        "stop_after_failure": True,
    }
    sampling = spec.runtime_spec.session_options.get("sampling")
    assert (sampling or {}).get("thinking_token_budget") == (None if "gpt" in name else 1536)
    monkeypatch.setattr(methods, "workspace_interface_sha256", lambda *args, **kwargs: kwargs)
    service = {"model": "MoGe-2", "weights_sha256": "a" * 64, "code_sha256": "b" * 64}
    if single_view:
        with pytest.raises(ValueError, match="identity its /health reported"):
            methods._agent_method_identity(
                config, spec=spec, pi_configured_default=False, pi_runner_version=None
            )
    identity = methods._agent_method_identity(
        config,
        spec=spec,
        pi_configured_default=False,
        pi_runner_version=None,
        locate_service_identity=service if single_view else None,
    )
    # The service is named by its model and digests; where it runs is not the method.
    assert identity.get("locate_service") == (service if single_view else None)
    assert "18990" not in repr(identity)
    assert identity["toolset"] == default_toolset.toolset_identity(spec.toolset, skills=skills)
    assert identity["toolset"]["version"] == "v1.1"
    assert identity["workspace"]["interface_sha256"]["robot_cli"]["stop_after_failure"] is True


def test_v1_1_prompt_needs_the_relay_rule(prepared, monkeypatch, tmp_path, integrated):
    raw = _compose_v1(monkeypatch, tmp_path, V1_1)
    for value in (False, None):
        changed = deepcopy(raw)
        cli = changed["driver"]["options"]["workspace"]["robot_cli"]
        if value is None:
            cli.pop("stop_after_failure")
        else:
            cli["stop_after_failure"] = value
        with pytest.raises(ConfigError, match="requires driver.options.workspace.robot_cli.stop"):
            _validate(changed)
    v1 = _compose_v1(monkeypatch, tmp_path, V1)
    v1["driver"]["options"]["workspace"]["robot_cli"]["stop_after_failure"] = "yes"
    with pytest.raises(ConfigError, match="stop_after_failure must be a boolean"):
        _validate(v1)


def test_v1_identity_is_unchanged_by_an_absent_rule(prepared, monkeypatch, tmp_path, integrated):
    from alphaapollo.domains.robotics.environment.robot_relay import module_identity

    spec = _validate(_compose_v1(monkeypatch, tmp_path, V1))
    assert spec.workspace["robot_cli"] == {"bash_timeout_s": 600, "max_actions_per_call": 64}
    assert "stop_after_failure" not in module_identity(**spec.workspace["robot_cli"])
    # The rule may be set for v1 (an ablation); it then enters the workspace identity.
    raw = _compose_v1(monkeypatch, tmp_path, V1)
    raw["driver"]["options"]["workspace"]["robot_cli"]["stop_after_failure"] = True
    assert _validate(raw).workspace["robot_cli"]["stop_after_failure"] is True
