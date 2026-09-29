"""Configuration and prompt contracts for Workflow-driven Robotics evaluation."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

import pytest
import yaml

import alphaapollo.common.generation.vla as vla_module
import alphaapollo.workflows._resources.runtime as runtime_resources
import alphaapollo.workflows._robotics.deployment as robot_deployment
import alphaapollo.workflows.resources as resources_module
from alphaapollo.common.prompts import resolve_prompt
from alphaapollo.workflows.config import ConfigError, parse_run_config, parse_workflow_config
from alphaapollo.workflows.resources import validate_composition_config
from tests.workflows.test_robotics_evaluation import _raw_config as _fake_raw_config
from tests.workflows.test_robotics_resources import (
    _PERCEPTION_RESOURCE,
    _agent_raw_config,
    _configured_default_pi_raw_config,
)
from tests.workflows.test_robotics_resources import (
    _raw_config as _direct_raw_config,
)


def _workflow_raw_config(tmp_path: Path) -> dict[str, Any]:
    raw = _agent_raw_config(tmp_path, ["view_env_state"])
    native_runtime = raw["runtimes"].pop("robot_agent")
    raw["runtimes"] = {
        "planner": copy.deepcopy(native_runtime),
        "executor": copy.deepcopy(native_runtime),
        "judge_runtime": copy.deepcopy(native_runtime),
    }
    raw["runtimes"]["judge_runtime"]["options"]["tools"] = []
    raw["driver"] = {"type": "agent", "options": {"max_turns": 12}}
    raw["verifiers"] = {"judge": {"type": "agent", "options": {"runtime": "judge_runtime"}}}
    raw["workflow"] = {
        "version": 1,
        "name": "robotics-plan-execute-review",
        "roles": [
            {"id": "planner", "target": "planner", "system_prompt": "Plan the robot task."},
            {
                "id": "executor",
                "target": "executor",
                "system_prompt": "Execute the plan using the robot tools.",
                "tools": ["vla_act", "finish"],
            },
            {
                "id": "reviewer",
                "target": "judge",
                "system_prompt": "Review the reported progress and return a JSON verdict.",
                "input_template": "{problem}\n{candidate}",
                "output_format": "json",
            },
        ],
        "steps": [
            {"id": "plan", "kind": "agent", "role": "planner"},
            {
                "id": "execute",
                "kind": "agent",
                "role": "executor",
                "input_template": "{problem}\nPrevious result: {candidate}\n{feedback}",
            },
            {
                "id": "review",
                "kind": "verifier",
                "role": "reviewer",
                "candidate_from": "execute",
            },
            {
                "id": "final",
                "kind": "agent",
                "role": "planner",
                "input_template": "{candidate}\n{feedback}",
                "output": True,
            },
        ],
        "entry_step": "plan",
        "transitions": [
            {"source": "plan", "target": "execute"},
            {"source": "execute", "target": "review"},
            {"source": "review", "target": "final", "condition": "passed"},
            {
                "source": "review",
                "target": "execute",
                "condition": "not_passed",
                "max_iterations": 1,
            },
            {"source": "review", "target": "final", "condition": "not_passed"},
        ],
    }
    return raw


@pytest.mark.parametrize("source", ["inline", "yaml"])
def test_robotics_uses_the_shared_workflow_dsl(tmp_path: Path, source: str) -> None:
    raw = _workflow_raw_config(tmp_path)
    expected = parse_workflow_config(raw["workflow"])
    if source == "yaml":
        (tmp_path / "workflow.yaml").write_text(yaml.safe_dump(raw["workflow"]), encoding="utf-8")
        raw["workflow"] = "workflow.yaml"

    config = parse_run_config(raw, base_dir=tmp_path)
    validate_composition_config(config)

    assert config.workflow == expected
    assert config.driver.options == {"max_turns": 12}
    assert set(config.runtimes) == {"planner", "executor", "judge_runtime"}
    assert config.verifiers["judge"].options["runtime"] == "judge_runtime"


@pytest.mark.parametrize("driver_type", ["fake", "direct", "native_agent", "external_agent"])
def test_robotics_without_workflow_keeps_legacy_driver_configuration(
    tmp_path: Path, driver_type: str
) -> None:
    if driver_type == "fake":
        raw = _fake_raw_config(tmp_path)
    elif driver_type == "direct":
        raw = _direct_raw_config(tmp_path)
    elif driver_type == "native_agent":
        raw = _agent_raw_config(tmp_path, ["vla_act", "finish"])
    else:
        raw = _configured_default_pi_raw_config(tmp_path)

    config = parse_run_config(raw)
    validate_composition_config(config)

    assert config.workflow is None
    assert "max_turns" not in config.driver.options
    if driver_type.endswith("agent"):
        assert config.driver.options["runtime"] == "robot_agent"
        assert config.driver.options["system_prompt"] == "Control the robot."


@pytest.mark.parametrize("driver_type", ["fake", "direct"])
def test_non_agent_robotics_driver_rejects_workflow(tmp_path: Path, driver_type: str) -> None:
    raw = _workflow_raw_config(tmp_path)
    raw["driver"] = {"type": driver_type, "options": {}}

    with pytest.raises(ConfigError, match="workflow"):
        parse_run_config(raw)


@pytest.mark.parametrize("field", ["runtime", "system_prompt"])
def test_workflow_rejects_driver_runtime_and_prompt_overrides(tmp_path: Path, field: str) -> None:
    raw = _workflow_raw_config(tmp_path)
    raw["driver"]["options"][field] = "conflicting value"

    with pytest.raises(ConfigError, match=field):
        parse_run_config(raw)


@pytest.mark.parametrize("budget", [None, 0, -1, True, 1.5, "12"])
def test_workflow_requires_a_positive_integer_total_turn_budget(
    tmp_path: Path, budget: Any
) -> None:
    raw = _workflow_raw_config(tmp_path)
    if budget is None:
        raw["driver"]["options"].pop("max_turns")
    else:
        raw["driver"]["options"]["max_turns"] = budget

    with pytest.raises(ConfigError, match=r"driver.options.max_turns"):
        parse_run_config(raw)


@pytest.mark.parametrize("strategy", ["first", "majority_vote"])
def test_robotics_workflow_supports_diagnostic_ensemble(tmp_path: Path, strategy: str) -> None:
    raw = _workflow_raw_config(tmp_path)
    raw["workflow"]["ensemble"] = {"replicas": 2, "strategy": strategy}

    config = parse_run_config(raw)
    validate_composition_config(config)
    assert config.workflow.ensemble.replicas == 2
    raw["execution"]["scope"] = "formal"
    with pytest.raises(ConfigError, match="diagnostic scope"):
        parse_run_config(raw)


@pytest.mark.parametrize(("role_index", "resource_kind"), [(0, "runtime"), (2, "verifier")])
def test_workflow_rejects_unknown_role_target_at_parse(
    tmp_path: Path, role_index: int, resource_kind: str
) -> None:
    raw = _workflow_raw_config(tmp_path)
    raw["workflow"]["roles"][role_index]["target"] = "missing"

    with pytest.raises(ConfigError, match=f"unknown {resource_kind}.*missing"):
        parse_run_config(raw)


@pytest.mark.parametrize("runtime_name", ["planner", "executor", "judge_runtime"])
def test_workflow_accepts_external_runtime_without_resource_acquisition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runtime_name: str
) -> None:
    raw = _workflow_raw_config(tmp_path)
    external = _configured_default_pi_raw_config(tmp_path)["runtimes"]["robot_agent"]
    raw["runtimes"][runtime_name] = external

    def unexpected_acquisition(*_args: object, **_kwargs: object) -> None:
        pytest.fail("invalid Workflow must fail before acquiring runtime or deployment resources")

    monkeypatch.setattr(robot_deployment, "_start_managed_openpi", unexpected_acquisition)
    monkeypatch.setattr(runtime_resources, "_build_runtime", unexpected_acquisition)
    validate_composition_config(parse_run_config(raw))


def test_workflow_preserves_native_provider_options(tmp_path: Path) -> None:
    raw = _workflow_raw_config(tmp_path)
    raw["runtimes"]["planner"]["options"]["sampling"] = {
        "provider_options": {"reasoning_effort": "high"}
    }
    config = parse_run_config(raw)
    validate_composition_config(config)
    assert config.runtimes["planner"].options["sampling"]["provider_options"] == {
        "reasoning_effort": "high"
    }


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("output_format", "plain", "output_format"),
        ("input_template", "", "input_template"),
        ("system_prompt", "", "system_prompt"),
    ],
)
def test_workflow_keeps_agent_verifier_role_validation(
    tmp_path: Path, field: str, value: str, match: str
) -> None:
    raw = _workflow_raw_config(tmp_path)
    raw["workflow"]["roles"][2][field] = value

    with pytest.raises(ConfigError, match=match):
        validate_composition_config(parse_run_config(raw))


def test_workflow_rejects_unknown_agent_verifier_runtime(tmp_path: Path) -> None:
    raw = _workflow_raw_config(tmp_path)
    raw["verifiers"]["judge"]["options"]["runtime"] = "missing"

    with pytest.raises(ConfigError, match="unknown runtime.*missing"):
        validate_composition_config(parse_run_config(raw))


@pytest.mark.parametrize("tool_source", ["role", "runtime"])
def test_workflow_validates_both_sources_of_merged_robotics_tool_grants(
    tmp_path: Path, tool_source: str
) -> None:
    raw = _workflow_raw_config(tmp_path)
    if tool_source == "role":
        raw["workflow"]["roles"][1]["tools"].append("view_camera_meta")
    else:
        raw["runtimes"]["executor"]["options"]["tools"].append("view_camera_meta")

    with pytest.raises(ConfigError, match="view_camera_meta"):
        validate_composition_config(parse_run_config(raw))


def test_workflow_perception_grant_requires_provider(tmp_path: Path) -> None:
    raw = _workflow_raw_config(tmp_path)
    raw["workflow"]["roles"][1]["tools"].append("segment")

    with pytest.raises(ConfigError, match=r"driver.options.perception"):
        validate_composition_config(parse_run_config(raw))


def test_workflow_accepts_optional_driver_limits_and_perception(tmp_path: Path) -> None:
    raw = _workflow_raw_config(tmp_path)
    raw["workflow"]["roles"][1]["tools"].append("segment")
    raw["driver"]["options"].update(
        max_vla_actions=5,
        tool_timeout_s=30,
        perception=copy.deepcopy(_PERCEPTION_RESOURCE),
    )

    validate_composition_config(parse_run_config(raw))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_vla_actions", 0),
        ("max_vla_actions", 101),
        ("max_vla_actions", True),
        ("tool_timeout_s", 0),
        ("tool_timeout_s", float("inf")),
        ("unexpected", "ignored"),
    ],
)
def test_workflow_rejects_invalid_driver_options_before_resource_acquisition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, value: Any
) -> None:
    raw = _workflow_raw_config(tmp_path)
    raw["driver"]["options"][field] = value

    def unexpected_acquisition(*_args: object, **_kwargs: object) -> None:
        pytest.fail("invalid driver options must fail before deployment acquisition")

    monkeypatch.setattr(robot_deployment, "_start_managed_openpi", unexpected_acquisition)
    with pytest.raises(ConfigError, match=field):
        resources_module.compose_robotics_evaluation_resources(parse_run_config(raw))


def test_unused_runtime_tools_cannot_hide_empty_active_tool_grants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = _workflow_raw_config(tmp_path)
    unused = copy.deepcopy(raw["runtimes"]["planner"])
    for runtime in raw["runtimes"].values():
        runtime["options"]["tools"] = []
    for role in raw["workflow"]["roles"]:
        role["tools"] = []
    raw["runtimes"]["unused"] = unused

    def unexpected_acquisition(*_args: object, **_kwargs: object) -> None:
        pytest.fail("empty active tool grants must fail before acquiring the policy")

    monkeypatch.setattr(robot_deployment, "_start_managed_openpi", unexpected_acquisition)
    monkeypatch.setattr(vla_module, "OpenPIClientPolicy", unexpected_acquisition)
    with pytest.raises(ConfigError, match="at least one tool"):
        resources_module.compose_robotics_evaluation_resources(parse_run_config(raw))


def test_unused_runtime_perception_tools_do_not_require_an_episode_provider(tmp_path: Path) -> None:
    raw = _workflow_raw_config(tmp_path)
    raw["runtimes"]["unused"] = copy.deepcopy(raw["runtimes"]["planner"])
    raw["runtimes"]["unused"]["options"]["tools"] = ["segment"]

    config = parse_run_config(raw)
    validate_composition_config(config)

    assert "perception" not in config.driver.options


def test_robotics_preserves_shared_workflow_rejection_of_unused_roles(tmp_path: Path) -> None:
    raw = _workflow_raw_config(tmp_path)
    raw["workflow"]["roles"].append(
        {
            "id": "unused_perception_role",
            "target": "executor",
            "system_prompt": "Unused capability must not influence the episode.",
            "tools": ["segment"],
        }
    )

    with pytest.raises(ConfigError, match="unused roles.*unused_perception_role"):
        parse_run_config(raw)


@pytest.mark.parametrize("adapter", ["robotics", "unified"])
@pytest.mark.parametrize("scope", ["diagnostic", "formal"])
def test_workflow_memory_accepts_diagnostic_and_keeps_formal_rejection(
    tmp_path: Path, adapter: str, scope: str
) -> None:
    raw = _workflow_raw_config(tmp_path)
    raw["execution"]["scope"] = scope
    raw["memory"] = {"mode": "working", "adapter": adapter, "profile": "full"}

    if scope == "formal":
        with pytest.raises(ConfigError, match="scope='diagnostic'"):
            parse_run_config(raw)
    else:
        config = parse_run_config(raw)
        validate_composition_config(config)
        assert config.workflow is not None
        assert config.memory.adapter == adapter


@pytest.mark.parametrize("adapter", ["robotics", "unified"])
@pytest.mark.parametrize("scope", ["diagnostic", "formal"])
def test_legacy_agent_memory_keeps_diagnostic_support_and_formal_rejection(
    tmp_path: Path, adapter: str, scope: str
) -> None:
    raw = _agent_raw_config(tmp_path, ["vla_act", "finish"])
    raw["execution"]["scope"] = scope
    raw["memory"] = {"mode": "working", "adapter": adapter, "profile": "full"}

    if scope == "formal":
        with pytest.raises(ConfigError, match="scope='diagnostic'"):
            parse_run_config(raw)
    else:
        config = parse_run_config(raw)
        validate_composition_config(config)
        assert config.workflow is None
        assert config.memory.adapter == adapter


def _c2_workflow(**extra):
    return {
        "version": 1,
        "name": "c2-explicit-selection",
        "roles": [{"id": "executor", "target": "robot_agent", **extra}],
        "steps": [{"id": "execute", "kind": "agent", "role": "executor", "output": True}],
        "entry_step": "execute",
        "transitions": [],
    }


def test_c2_resolves_through_workflow_role_without_granting_tools():
    prompt = resolve_prompt("roles.robotics_c2")
    config = parse_workflow_config(_c2_workflow(prompt_ref="roles.robotics_c2"))
    role = config.roles[0]

    assert role.system_prompt == prompt.system
    assert role.input_template == "{problem}"
    assert role.tools == ()
    assert prompt.render_user(problem="Put the mug on the left plate.") == (
        "Put the mug on the left plate."
    )


@pytest.mark.parametrize("field", ["system_prompt", "input_template"])
def test_c2_rejects_conflicting_inline_prompt(field):
    with pytest.raises(ConfigError, match="cannot combine prompt_ref"):
        parse_workflow_config(
            _c2_workflow(prompt_ref="roles.robotics_c2", **{field: "conflicting prompt"})
        )


def test_c2_preserves_the_historical_policy_revision():
    # Pins the reviewed experimental artifact, not a claim of runtime enforcement.
    prompt = resolve_prompt("roles.robotics_c2")
    assert prompt.version == 1
    assert (
        hashlib.sha256(prompt.system.encode()).hexdigest()
        == "8a553dd7835427d760931f2e67cc7a5fe2412d44f61e87d62dd0a49ebf4a8575"
    )
