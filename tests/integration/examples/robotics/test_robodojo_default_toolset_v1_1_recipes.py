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


V1_1_VLA = "robodojo_default_toolset_v1_1_vla.yaml"
VLA_GRANT = [*default_toolset.TOOL_IDS_BY_TOOLSET[default_toolset.TOOLSET_V1_1_VLA_ID]]
_VLA_REPORTED = {
    "checkpoint_sha256": "a" * 64,
    "config": "pi05_base_aloha_full_sim_arx-x5_seed_0",
    "implementation": "native_harness_shared_v1",
}


def test_v1_1_vla_recipe_is_v1_1_with_vla_act_and_a_shared_policy(prepared, monkeypatch, tmp_path):
    base = _compose_v1(monkeypatch, tmp_path, V1_1)
    raw = _compose_v1(monkeypatch, tmp_path, V1_1_VLA)
    assert _changed(base, raw) == {
        "execution.run_id",
        "driver.options.toolset",
        "runtimes.robot_agent.options.tools",
        "deployment",
    }
    assert raw["driver"]["options"]["toolset"] == default_toolset.TOOLSET_V1_1_VLA_ID
    tools = raw["runtimes"]["robot_agent"]["options"]["tools"]
    assert tools == [*VLA_GRANT, *default_toolset.GENERAL_TOOL_IDS]
    # One operator-owned service on this host; its digest comes from the environment.
    assert raw["deployment"] == {
        "type": "robodojo_native",
        "options": {
            "lifecycle": "external",
            "checkpoint_sha256": "a" * 64,
            "port": 18830,
            "startup_timeout_s": 180,
            "infer_timeout_s": 300,
        },
    }
    monkeypatch.setenv("APOLLO_ROBODOJO_POLICY_PORT", "18840")
    assert _compose_v1(monkeypatch, tmp_path, V1_1_VLA)["deployment"]["options"]["port"] == 18840


def test_v1_1_vla_recipe_method_records_the_policy_not_its_location(
    prepared, monkeypatch, tmp_path, integrated
):
    from alphaapollo.workflows.setup.robotics import methods

    raw = _compose_v1(monkeypatch, tmp_path, V1_1_VLA)
    config = parse_robotics_run_config(raw)
    validate_composition_config(config)
    spec = _validate(raw)
    assert spec.toolset == default_toolset.TOOLSET_V1_1_VLA_ID
    assert spec.capabilities.tool_ids == tuple(VLA_GRANT)
    assert spec.capabilities.workspace_tool_ids == default_toolset.GENERAL_TOOL_IDS
    assert spec.system_prompt == default_toolset.system_prompt(spec.toolset)
    assert spec.system_prompt == default_toolset.build_system_prompt_v1_1(vla=True)
    assert spec.workspace["robot_cli"]["stop_after_failure"] is True
    monkeypatch.setattr(methods, "workspace_interface_sha256", lambda *args, **kwargs: kwargs)
    with pytest.raises(ValueError, match="identity it reported at run start"):
        methods._agent_method_identity(
            config, spec=spec, pi_configured_default=False, pi_runner_version=None
        )
    identity = methods._agent_method_identity(
        config,
        spec=spec,
        pi_configured_default=False,
        pi_runner_version=None,
        vla_service_identity=_VLA_REPORTED,
    )
    assert identity["vla_service"] == {"lifecycle": "external", **_VLA_REPORTED}
    assert identity["max_vla_actions"] == default_toolset.VLA_MAX_ACTIONS
    assert "18830" not in repr(identity)
    assert identity["toolset"] == default_toolset.toolset_identity(spec.toolset)
    assert identity["toolset"]["version"] == "v1.1"
    # v1.1 itself records no VLA service and no vla_act bound (it has no policy).
    base = _compose_v1(monkeypatch, tmp_path, V1_1)
    base_spec = _validate(base)
    base_identity = methods._agent_method_identity(
        parse_robotics_run_config(base),
        spec=base_spec,
        pi_configured_default=False,
        pi_runner_version=None,
    )
    assert "vla_service" not in base_identity and base_identity["max_vla_actions"] is None
    with pytest.raises(ValueError, match="only recorded with a vla_act toolset"):
        methods._agent_method_identity(
            parse_robotics_run_config(base),
            spec=base_spec,
            pi_configured_default=False,
            pi_runner_version=None,
            vla_service_identity=_VLA_REPORTED,
        )


def test_v1_1_vla_needs_a_policy_and_owns_the_vla_options(
    prepared, monkeypatch, tmp_path, integrated
):
    raw = _compose_v1(monkeypatch, tmp_path, V1_1_VLA)
    no_policy = deepcopy(raw)
    no_policy.pop("deployment")
    with pytest.raises(ConfigError, match="vla_act"):
        _validate(no_policy)
    for key, value in (
        ("max_vla_actions", 15),
        ("vla_action_receipts", True),
        ("require_original_vla_instruction", True),
        ("min_vla_actions", 5),
    ):
        extra = deepcopy(raw)
        extra["driver"]["options"][key] = value
        with pytest.raises(ConfigError, match=key):
            _validate(extra)
    # vla_act stays outside every other toolset's grant.
    for toolset in (default_toolset.TOOLSET_V1_1_ID, default_toolset.TOOLSET_V1_ID):
        other = deepcopy(raw)
        other["driver"]["options"]["toolset"] = toolset
        with pytest.raises(ConfigError, match="vla_act"):
            _validate(other)


def _vla_agent_raw(prepared):
    raw = deepcopy(prepared.raw)
    raw["deployment"] = {
        "type": "robodojo_native",
        "options": {
            "lifecycle": "external",
            "checkpoint_sha256": "a" * 64,
            "port": 18830,
            "startup_timeout_s": 180,
            "infer_timeout_s": 300,
        },
    }
    raw["environment"]["options"]["backend"]["options"]["enable_calibration"] = True
    raw["driver"] = {
        "type": "agent",
        "options": {"runtime": "robot_agent", "toolset": default_toolset.TOOLSET_V1_1_VLA_ID},
    }
    raw["runtimes"] = {
        "robot_agent": {
            "type": "alphaapollo",
            "options": {
                "backend": {"type": "fake", "options": {}},
                "model": "fixture-model",
                "tools": list(VLA_GRANT),
            },
        }
    }
    return raw


def test_v1_1_vla_run_checks_the_shared_service_before_any_episode(prepared, monkeypatch):
    import alphaapollo.workflows.setup.runtime as runtime_resources
    from alphaapollo.domains.robotics.policy.serving import robodojo
    from alphaapollo.workflows.setup.robotics.resources import compose_robotics_evaluation_resources

    probes = []

    def probe(*, port, checkpoint_sha256):
        probes.append((port, checkpoint_sha256))
        return dict(_VLA_REPORTED)

    monkeypatch.setattr(robodojo, "shared_policy_identity", probe)
    published = []
    build = runtime_resources._build_runtime

    def capture(spec, **kwargs):
        published.append(kwargs["tools"])
        return build(spec, **kwargs)

    monkeypatch.setattr(runtime_resources, "_build_runtime", capture)
    raw = _vla_agent_raw(prepared)
    with compose_robotics_evaluation_resources(parse_robotics_run_config(raw)) as resources:
        names = [tool["function"]["name"] for tool in published[0]]
        assert names == VLA_GRANT
        descriptions = {t["function"]["name"]: t["function"]["description"] for t in published[0]}
        assert descriptions["vla_act"] == default_toolset.VLA_ACT_DESCRIPTION
        identity = resources.method_identity
        assert identity["vla_service"] == {"lifecycle": "external", **_VLA_REPORTED}
        assert identity["toolset"] == default_toolset.toolset_identity(
            default_toolset.TOOLSET_V1_1_VLA_ID, general_tools=False
        )
        assert resources.deployment_identity["type"] == "task_worker_shared_policy"
    assert probes == [(18830, "a" * 64)]

    def dead(**_):
        raise robodojo.SharedPolicyServiceError("shared VLA service on port 18830 is not usable")

    monkeypatch.setattr(robodojo, "shared_policy_identity", dead)
    with pytest.raises(robodojo.SharedPolicyServiceError, match="not usable"):
        with compose_robotics_evaluation_resources(parse_robotics_run_config(raw)):
            pass


# The keys the lean recipes add to their v1.2.4 base: JPEG images and the image window.
LEAN_CONTEXT = {
    "driver.options.model_image_format",
    f"{_SESSION}.image_history_messages",
    f"{_SESSION}.image_history_slack",
}
# The keys both default recipes change on their lean v1.2.4 recipe since 11-26: P1's toolset
# and the relay's robot actions per bash call.
PROGRAMS_CHANGES = {
    "driver.options.toolset",
    "driver.options.workspace.robot_cli.max_actions_per_call",
}


@pytest.mark.parametrize(
    ("alias", "base", "run_id"),
    [
        (
            "robodojo_default_toolset_v1_2_4_lean.yaml",
            "robodojo_default_toolset_v1_2_4.yaml",
            "robodojo-default-toolset-v1-2-4-lean",
        ),
        (
            "robodojo_default_toolset_v1_2_4_lean_gpt.yaml",
            "robodojo_default_toolset_v1_2_4_gpt.yaml",
            "robodojo-default-toolset-v1-2-4-lean-gpt",
        ),
    ],
)
def test_lean_recipes_are_v1_2_4_with_the_lean_image_context(
    prepared, monkeypatch, tmp_path, integrated, alias, base, run_id
):
    from alphaapollo.workflows.setup.robotics import methods

    expected = _compose_v1(monkeypatch, tmp_path, base)
    actual = _compose_v1(monkeypatch, tmp_path, alias)
    assert _changed(expected, actual) == {"execution.run_id", *LEAN_CONTEXT}
    assert actual["execution"]["run_id"] == run_id
    assert actual["driver"]["options"]["toolset"] == default_toolset.TOOLSET_V1_2_4_ID
    assert actual["driver"]["options"]["model_image_format"] == "jpeg"
    session = actual["runtimes"]["robot_agent"]["options"]["session"]
    assert (session["image_history_messages"], session["image_history_slack"]) == (2, 6)
    monkeypatch.setattr(methods, "workspace_interface_sha256", lambda *args, **kwargs: kwargs)
    identity = methods._agent_method_identity(
        parse_robotics_run_config(actual),
        spec=_validate(actual),
        pi_configured_default=False,
        pi_runner_version=None,
    )
    assert identity["model_image_format"] == "jpeg"
    assert identity["image_history_messages"] == 2
    expected_identity = methods._agent_method_identity(
        parse_robotics_run_config(expected),
        spec=_validate(expected),
        pi_configured_default=False,
        pi_runner_version=None,
    )
    no_slack = deepcopy(actual)
    no_slack["runtimes"]["robot_agent"]["options"]["session"]["image_history_slack"] = 0
    no_slack_identity = methods._agent_method_identity(
        parse_robotics_run_config(no_slack),
        spec=_validate(no_slack),
        pi_configured_default=False,
        pi_runner_version=None,
    )
    session_sha = identity["generation_backend"]["config"]["session_config_sha256"]
    assert session_sha != expected_identity["generation_backend"]["config"]["session_config_sha256"]
    assert session_sha != no_slack_identity["generation_backend"]["config"]["session_config_sha256"]


@pytest.mark.parametrize(
    ("alias", "lean", "run_id"),
    [
        (
            "robodojo_default_toolset.yaml",
            "robodojo_default_toolset_v1_2_4_lean.yaml",
            "robodojo-default-toolset",
        ),
        (
            "robodojo_default_toolset_gpt.yaml",
            "robodojo_default_toolset_v1_2_4_lean_gpt.yaml",
            "robodojo-default-toolset-gpt",
        ),
    ],
)
def test_default_recipes_are_p1_programs_on_the_lean_v1_2_4_recipe(
    prepared, monkeypatch, tmp_path, integrated, alias, lean, run_id
):
    from alphaapollo.workflows.setup.robotics import methods

    expected = _compose_v1(monkeypatch, tmp_path, lean)
    actual = _compose_v1(monkeypatch, tmp_path, alias)
    assert _changed(expected, actual) == {"execution.run_id", *PROGRAMS_CHANGES}
    assert actual["execution"]["run_id"] == run_id
    assert actual["driver"]["options"]["toolset"] == default_toolset.DEFAULT_TOOLSET_ID
    assert default_toolset.DEFAULT_TOOLSET_ID == default_toolset.TOOLSET_V1_2_4_PROGRAMS_ID
    spec = _validate(actual)
    assert spec.system_prompt == default_toolset.system_prompt(
        default_toolset.TOOLSET_V1_2_4_PROGRAMS_ID
    )
    assert spec.workspace["robot_cli"] == {
        "bash_timeout_s": 600,
        "max_actions_per_call": 32,
        "stop_after_failure": True,
    }
    monkeypatch.setattr(methods, "workspace_interface_sha256", lambda *args, **kwargs: kwargs)
    identity = methods._agent_method_identity(
        parse_robotics_run_config(actual),
        spec=spec,
        pi_configured_default=False,
        pi_runner_version=None,
    )
    assert identity["toolset"] == default_toolset.toolset_identity(
        default_toolset.TOOLSET_V1_2_4_PROGRAMS_ID
    )
    assert identity["model_image_format"] == "jpeg"
    assert identity["image_history_messages"] == 2


def test_qwen_default_follows_the_gpt_default(prepared, monkeypatch, tmp_path, integrated):
    # Until the Qwen default is tuned on its own, the two defaults differ only where their
    # v1.2.4 base recipes differ (the model settings), and in run id.
    qwen = _compose_v1(monkeypatch, tmp_path, "robodojo_default_toolset.yaml")
    gpt = _compose_v1(monkeypatch, tmp_path, "robodojo_default_toolset_gpt.yaml")
    qwen_base = _compose_v1(monkeypatch, tmp_path, "robodojo_default_toolset_v1_2_4.yaml")
    gpt_base = _compose_v1(monkeypatch, tmp_path, "robodojo_default_toolset_v1_2_4_gpt.yaml")
    assert _changed(qwen, gpt) - {"execution.run_id"} == _changed(qwen_base, gpt_base) - {
        "execution.run_id"
    }


def test_model_image_format_is_a_validated_part_of_the_method(
    prepared, monkeypatch, tmp_path, integrated
):
    from alphaapollo.workflows.setup.robotics import methods

    raw = _compose_v1(monkeypatch, tmp_path, "robodojo_default_toolset_v1_1_gpt.yaml")
    monkeypatch.setattr(methods, "workspace_interface_sha256", lambda *args, **kwargs: kwargs)
    plain = _validate(raw)
    assert plain.model_image_format is None
    lean = deepcopy(raw)
    lean["driver"]["options"]["model_image_format"] = "jpeg"
    spec = _validate(lean)
    assert spec.model_image_format == "jpeg"
    config = parse_robotics_run_config(lean)
    identity = methods._agent_method_identity(
        config, spec=spec, pi_configured_default=False, pi_runner_version=None
    )
    assert identity["model_image_format"] == "jpeg"
    base = methods._agent_method_identity(
        parse_robotics_run_config(raw),
        spec=plain,
        pi_configured_default=False,
        pi_runner_version=None,
    )
    assert "model_image_format" not in base
    lean["driver"]["options"]["model_image_format"] = "webp"
    with pytest.raises(ConfigError, match="model_image_format must be one of"):
        _validate(lean)
    no_toolset = deepcopy(raw)
    no_toolset["driver"]["options"].pop("toolset")
    no_toolset["driver"]["options"]["system_prompt"] = "test prompt"
    no_toolset["driver"]["options"]["model_image_format"] = "jpeg"
    no_toolset["runtimes"]["robot_agent"]["options"]["tools"] = ["view_env_state"]
    with pytest.raises(ConfigError, match="model_image_format requires driver.options.toolset"):
        _validate(no_toolset)
