"""Configuration and prompt contracts for Workflow-driven Robotics evaluation."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

import pytest
import yaml

import alphaapollo.common.generation.vla as vla_module
import alphaapollo.workflows._robotics.deployment as robot_deployment
import alphaapollo.workflows._robotics.resources as resources_module
from alphaapollo.common.prompts import resolve_prompt
from alphaapollo.workflows._robotics.config import parse_robotics_run_config as parse_run_config
from alphaapollo.workflows._robotics.resources import validate_composition_config
from alphaapollo.workflows.config import ConfigError, parse_workflow_config
from tests.workflows.test_robotics_resources import _agent_raw_config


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


@pytest.mark.parametrize("field", ["runtime", "system_prompt"])
def test_workflow_rejects_driver_runtime_and_prompt_overrides(tmp_path: Path, field: str) -> None:
    raw = _workflow_raw_config(tmp_path)
    raw["driver"]["options"][field] = "conflicting value"

    with pytest.raises(ConfigError, match=field):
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


def _tool_grants_raw_config(tmp_path: Path, route: str, tools: list[str]) -> dict[str, Any]:
    if route == "single-agent":
        return _agent_raw_config(tmp_path, tools)
    raw = _workflow_raw_config(tmp_path)
    for runtime in raw["runtimes"].values():
        runtime["options"]["tools"] = []
    raw["workflow"]["roles"][1]["tools"] = tools if route == "workflow-role" else []
    if route == "workflow-runtime":
        raw["runtimes"]["executor"]["options"]["tools"] = tools
    return raw


@pytest.mark.parametrize("route", ["single-agent", "workflow-role", "workflow-runtime"])
@pytest.mark.parametrize("benchmark", ["libero", "liberopro", "robocasa"])
def test_body_control_capability_is_independent_of_orchestration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str, benchmark: str
) -> None:
    raw = _tool_grants_raw_config(tmp_path, route, ["control_body", "finish"])
    raw.pop("deployment")
    raw["evaluation_profile"]["benchmark"] = benchmark
    if benchmark == "robocasa":
        raw["evaluation_profile"]["settling_steps"] = 0
        raw["environment"]["options"]["backend"] = {
            "type": "robocasa",
            "options": {"environment_version": "robocasa-921c9a5+robosuite-5ce6643"},
        }
    config = parse_run_config(raw)
    if benchmark == "robocasa":
        validate_composition_config(config)
    else:

        def unexpected_acquisition(*_args: object, **_kwargs: object) -> None:
            pytest.fail("unsupported tools must fail before acquiring any run resources")

        monkeypatch.setattr(resources_module, "_compose_resources", unexpected_acquisition)
        with pytest.raises(ConfigError, match="control_body.*RoboCasa"):
            resources_module.compose_robotics_evaluation_resources(config)


@pytest.mark.parametrize("route", ["single-agent", "workflow-role", "workflow-runtime"])
@pytest.mark.parametrize(
    ("tools", "options", "error"),
    [
        (["vla_act", "finish"], {}, "vla_act requires deployment or policy"),
        (["finish"], {"max_vla_actions": 5}, "max_vla_actions requires deployment or policy"),
        (["segment", "finish"], {}, "requires driver.options.perception"),
        (
            ["finish"],
            {"perception": {"type": "fake", "options": {}}},
            "no perception tool is granted",
        ),
    ],
)
def test_agent_capability_dependencies_fail_before_resource_acquisition(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    tools: list[str],
    options: dict[str, Any],
    error: str,
) -> None:
    raw = _tool_grants_raw_config(tmp_path, route, tools)
    raw.pop("deployment")
    raw["driver"]["options"].update(options)

    def unexpected_acquisition(*_args: object, **_kwargs: object) -> None:
        pytest.fail("invalid capabilities must fail before acquiring any run resources")

    monkeypatch.setattr(resources_module, "_compose_resources", unexpected_acquisition)
    with pytest.raises(ConfigError, match=error):
        resources_module.compose_robotics_evaluation_resources(parse_run_config(raw))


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


@pytest.mark.parametrize("workflow", [False, True], ids=["single-agent", "workflow"])
@pytest.mark.parametrize("adapter", ["robotics", "unified"])
@pytest.mark.parametrize("scope", ["diagnostic", "formal"])
def test_agent_memory_accepts_diagnostic_and_keeps_formal_rejection(
    tmp_path, workflow, adapter, scope
):
    raw = (
        _workflow_raw_config(tmp_path)
        if workflow
        else _agent_raw_config(tmp_path, ["vla_act", "finish"])
    )
    raw["execution"]["scope"] = scope
    raw["memory"] = {"mode": "working", "adapter": adapter, "profile": "full"}
    if scope == "formal":
        with pytest.raises(ConfigError, match="scope='diagnostic'"):
            parse_run_config(raw)
    else:
        config = parse_run_config(raw)
        validate_composition_config(config)
        assert (config.workflow is not None) is workflow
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


def test_c2_preserves_the_historical_policy_revision():
    # Pins the reviewed experimental artifact, not a claim of runtime enforcement.
    prompt = resolve_prompt("roles.robotics_c2")
    assert prompt.version == 1
    assert (
        hashlib.sha256(prompt.system.encode()).hexdigest()
        == "8a553dd7835427d760931f2e67cc7a5fe2412d44f61e87d62dd0a49ebf4a8575"
    )


@pytest.mark.parametrize("value", ["true", 1, None])
def test_stop_review_rejects_non_boolean_option(tmp_path, value):
    raw = _workflow_raw_config(tmp_path)
    raw["verifiers"]["judge"]["options"]["stop_review"] = value
    with pytest.raises(ConfigError, match="stop_review.*boolean"):
        validate_composition_config(parse_run_config(raw))


@pytest.mark.parametrize("location", ["role", "runtime", "format", "resource"])
def test_stop_review_rejects_unsafe_binding_before_acquisition(tmp_path, monkeypatch, location):
    raw = _workflow_raw_config(tmp_path)
    raw["verifiers"]["judge"]["options"]["stop_review"] = True
    role = next(role for role in raw["workflow"]["roles"] if role["id"] == "reviewer")
    if location == "role":
        role["tools"] = ["finish"]
    elif location == "runtime":
        raw["runtimes"]["judge_runtime"]["options"]["tools"] = ["finish"]
    elif location == "format":
        role["output_format"] = "verdict-line"
    else:
        raw["verifiers"]["judge"]["type"] = "lean4"

    def forbidden(*args, **kwargs):
        pytest.fail("invalid stop review must fail before acquiring resources")

    monkeypatch.setattr(resources_module, "_compose_resources", forbidden)
    with pytest.raises(ConfigError, match="stop_review"):
        resources_module.compose_robotics_evaluation_resources(parse_run_config(raw))


def test_stop_review_opt_in_reuses_shared_agent_spec_without_mutating_recipe(tmp_path):
    raw = _workflow_raw_config(tmp_path)
    raw["verifiers"]["judge"]["options"]["stop_review"] = True
    config = parse_run_config(raw)
    _, specs = resources_module._resolve_composition_config(config)
    assert config.verifiers["judge"].options["stop_review"] is True
    assert specs["judge"].runtime_key == "judge_runtime"
    assert specs["judge"].config.output_format == "json"

    from alphaapollo.workflows._resources.verifier import _validate_verifier_resource

    # The Robotics-only acceptance policy is not silently accepted by Math/Bio.
    with pytest.raises(ConfigError, match="stop_review"):
        _validate_verifier_resource("judge", config.verifiers["judge"], config)
