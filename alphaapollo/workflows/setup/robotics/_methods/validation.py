# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Validate single-Agent and Workflow Robotics method options."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from alphaapollo.records._json import _thaw_json
from alphaapollo.workflows.config import (
    ConfigError,
    _closed_options,
    _non_empty_string,
    _non_empty_string_value,
    _positive_int,
)
from alphaapollo.workflows.plans import WorkflowPlan as Workflow
from alphaapollo.workflows.setup import runtime as runtime_resources
from alphaapollo.workflows.setup import verifier as verifier_resources
from alphaapollo.workflows.setup.robotics._methods.capabilities import _resolve_agent_capabilities
from alphaapollo.workflows.setup.robotics._methods.policies import (
    _agent_limits,
    _idle_fallback,
    _min_vla_actions,
    _resolve_review_policy,
    _validate_alphaapollo_provider_options,
    _validate_external_agent_runtime,
    _vla_stall_policy,
)
from alphaapollo.workflows.setup.robotics._methods.specs import (
    _AgentCapabilities,
    _AgentMethodSpec,
    _require_bool,
    _WorkflowMethodSpec,
)
from alphaapollo.workflows.setup.robotics._methods.workspace import (
    _toolset_skills,
    _workspace_options,
)

if TYPE_CHECKING:
    from alphaapollo.workflows.setup.robotics.config import RoboticsRunConfig

_AGENT_DRIVER_OPTIONS_ALLOWED = frozenset(
    {
        "runtime",
        "system_prompt",
        "max_vla_actions",
        "control_arm_limits",
        "tool_timeout_s",
        "perception",
        "image_frame",
        "gpt6_review",
        "vla_review",
        "require_original_vla_instruction",
        "action_feedback",
        "vla_action_receipts",
        "min_vla_actions",
        "idle_fallback",
        "vla_stall_policy",
        "public_time_budget",
        "workspace",
        "prompt_layers",
        "task_requirements",
        "toolset",
        "locate_service",
        "model_image_format",
        "workflow_control",
        "physical_form_routing",
    }
)

_LIBERO_POLICY_ALLOWED_TOOLS = frozenset(
    {
        "control_arm",
        "vla_act",
        "view_env_state",
        "read_robotics_skill",
        "finish",
    }
)


def _validate_image_frame(
    driver_options: Mapping[str, Any], granted: Sequence[str], benchmark: str
) -> None:
    image_frame = driver_options.get("image_frame", "upright")
    if image_frame not in {"upright", "libero_policy"}:
        raise ConfigError("driver.options.image_frame must be 'upright' or 'libero_policy'")
    if image_frame == "libero_policy" and benchmark not in {"libero", "liberopro"}:
        raise ConfigError("libero_policy feedback requires LIBERO or LIBERO-Pro")
    if image_frame == "libero_policy" and set(granted) - _LIBERO_POLICY_ALLOWED_TOOLS:
        raise ConfigError("pixel-based tools require image_frame='upright'")


def _validate_task_requirements(raw: object) -> dict[str, tuple[str, ...]] | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping) or not all(
        isinstance(name, str)
        and name
        and isinstance(lines, list)
        and all(isinstance(line, str) and line.strip() for line in lines)
        for name, lines in raw.items()
    ):
        raise ConfigError(
            "driver.options.task_requirements must map task names to lists of non-empty strings"
        )
    return {name: tuple(lines) for name, lines in raw.items()}


def _validate_prompt_layers(
    options: Mapping[str, Any], granted: Sequence[str]
) -> Mapping[str, Any] | None:
    if "prompt_layers" in options:
        from alphaapollo.domains.robotics.prompt_layers import check_skill_grant, normalize

        try:
            prompt_layers = normalize(options["prompt_layers"])
            check_skill_grant(prompt_layers, granted)
        except (ValueError, TypeError) as exc:
            raise ConfigError(str(exc)) from exc
        return prompt_layers
    if "read_robotics_skill" in granted:
        raise ConfigError("read_robotics_skill requires opt-in L4")
    return None


def _resolve_agent_system_prompt(
    driver_options: Mapping[str, Any],
    *,
    toolset: str | None,
    workspace: Mapping[str, Any] | None,
    capabilities: _AgentCapabilities,
) -> tuple[str, Mapping[str, Any] | None, tuple[Any, ...] | None]:
    toolset_skills = None
    if toolset is not None:
        from alphaapollo.domains.robotics.tools import default_toolset

        if (
            toolset == default_toolset.TOOLSET_GENERAL_ID
            and workspace is not None
            and workspace.get("skills")
        ):
            raise ConfigError(f"driver.options.toolset: toolset {toolset!r} has no skills")
        toolset_skills = _toolset_skills(workspace)
        try:
            # v0 prompts are fixed; a v1 prompt follows the grant (general tools, skills).
            effective_system_prompt = default_toolset.system_prompt(
                toolset,
                general_tools=bool(capabilities.workspace_tool_ids),
                skills=toolset_skills,
            )
        except ValueError as exc:
            raise ConfigError(f"driver.options.toolset: {exc}") from exc
    else:
        effective_system_prompt = driver_options["system_prompt"]
    prompt_layers = _validate_prompt_layers(driver_options, capabilities.tool_ids)
    if prompt_layers is not None:
        from alphaapollo.domains.robotics.prompt_layers import system_prompt

        effective_system_prompt = system_prompt(
            effective_system_prompt, prompt_layers, capabilities.tool_ids
        )
    return effective_system_prompt, prompt_layers, toolset_skills


def _validate_routing_and_control(
    config: RoboticsRunConfig, driver_options: Mapping[str, Any], granted: Sequence[str]
) -> tuple[Any | None, Any | None]:
    workflow_control = None
    if "workflow_control" in driver_options:
        from alphaapollo.domains.robotics.environment.workflow_control import (
            parse_workflow_control_config,
        )

        try:
            workflow_control = parse_workflow_control_config(driver_options["workflow_control"])
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
    physical_form_routing = None
    if "physical_form_routing" in driver_options:
        from alphaapollo.domains.robotics.environment.physical_form_routing import (
            parse_physical_form_routing_config,
        )

        try:
            physical_form_routing = parse_physical_form_routing_config(
                driver_options["physical_form_routing"]
            )
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
        if physical_form_routing is not None and not physical_form_routing.allow_vla_fallback:
            if physical_form_routing.mode == "vla_tool_hint" and "vla_act" not in granted:
                raise ConfigError(
                    "driver.options.physical_form_routing mode 'vla_tool_hint' with "
                    "allow_vla_fallback=false requires vla_act"
                )
            if (
                physical_form_routing.mode == "vla_direct"
                and config.deployment is None
                and config.policy is None
            ):
                raise ConfigError(
                    "driver.options.physical_form_routing mode 'vla_direct' with "
                    "allow_vla_fallback=false requires a configured VLA deployment or policy"
                )
    return workflow_control, physical_form_routing


@dataclass(frozen=True, slots=True)
class _AgentVlaOptions:
    driver_options: Mapping[str, Any]
    runtime: Any
    max_vla_actions: int
    vla_review: bool
    action_feedback: bool
    require_original: bool
    action_receipts: bool
    public_time_budget: bool
    min_vla_actions: int | None
    idle_fallback: Any
    vla_stall_policy: Any


def _validate_agent_vla_options(
    config: RoboticsRunConfig,
    driver_options: Mapping[str, Any],
    runtime: Any,
    granted: Sequence[str],
    max_vla_actions: int,
) -> _AgentVlaOptions:
    action_feedback = _require_bool(
        driver_options.get("action_feedback", False), "driver.options.action_feedback"
    )
    require_original = _require_bool(
        driver_options.get("require_original_vla_instruction", False),
        "driver.options.require_original_vla_instruction",
    )
    if require_original and "vla_act" not in granted:
        raise ConfigError("driver.options.require_original_vla_instruction requires vla_act")
    driver_options, runtime, vla_review = _resolve_review_policy(driver_options, runtime, granted)
    action_receipts = _require_bool(
        driver_options.get("vla_action_receipts", False), "driver.options.vla_action_receipts"
    )
    if action_receipts and ("vla_act" not in granted or vla_review):
        raise ConfigError("driver.options.vla_action_receipts requires vla_act without vla_review")
    vla_stall_policy = _vla_stall_policy(driver_options, granted, vla_review)
    public_time_budget = _require_bool(
        driver_options.get("public_time_budget", False), "driver.options.public_time_budget"
    )
    if vla_review:
        max_vla_actions = driver_options["max_vla_actions"]
    min_vla_actions = _min_vla_actions(driver_options, granted, vla_review, max_vla_actions)
    idle_fallback = _idle_fallback(driver_options, granted, vla_review)
    if vla_review and not 1 <= config.evaluation_profile.prediction_horizon <= 50:
        raise ConfigError("VLA review requires evaluation_profile.prediction_horizon in 1..50")
    if vla_review and config.memory is not None:
        raise ConfigError(
            "VLA review uses only current-episode history; remove cross-episode memory"
        )
    return _AgentVlaOptions(
        driver_options=driver_options,
        runtime=runtime,
        max_vla_actions=max_vla_actions,
        vla_review=vla_review,
        action_feedback=action_feedback,
        require_original=require_original,
        action_receipts=action_receipts,
        public_time_budget=public_time_budget,
        min_vla_actions=min_vla_actions,
        idle_fallback=idle_fallback,
        vla_stall_policy=vla_stall_policy,
    )


def _validate_agent_workspace(
    driver_options: Mapping[str, Any],
    runtime: Any,
    workspace_tool_ids: Sequence[str],
    tool_timeout: float | None,
) -> Mapping[str, Any] | None:
    # workspace: null is no workspace, so a recipe can drop the one it inherits.
    workspace = (
        _workspace_options(driver_options["workspace"], runtime, workspace_tool_ids)
        if driver_options.get("workspace") is not None
        else None
    )
    if workspace is not None and "robot_cli" in workspace and tool_timeout is None:
        # Every action a program relays is bounded by the Environment's tool timeout.
        raise ConfigError(
            "driver.options.workspace.robot_cli requires driver.options.tool_timeout_s"
        )
    if (
        workspace is not None
        and "robot_cli" in workspace
        and tool_timeout >= workspace["robot_cli"]["bash_timeout_s"]
    ):
        # The relay admits an action only while a whole tool timeout is left in
        # the bash call; programs act during bash_timeout_s - tool_timeout_s.
        raise ConfigError(
            "driver.options.tool_timeout_s must be smaller than "
            "driver.options.workspace.robot_cli.bash_timeout_s"
        )
    return workspace


def _validate_agent_method_options(config: RoboticsRunConfig) -> _AgentMethodSpec:
    """Validate a single-Agent method before any evaluation resource is acquired."""

    assert config.driver is not None
    driver_options = _closed_options(
        config.driver.options,
        allowed=set(_AGENT_DRIVER_OPTIONS_ALLOWED),
        required=(
            {"runtime"}
            if isinstance(config.driver.options, Mapping)
            and config.driver.options.get("toolset") is not None
            else {"runtime", "system_prompt"}
        ),
        where="driver.options",
    )
    runtime_name = _non_empty_string_value(driver_options["runtime"], "driver.options.runtime")
    toolset = driver_options.get("toolset")
    if toolset is None:
        _non_empty_string(driver_options["system_prompt"], "driver.options.system_prompt")
    max_vla_actions, tool_timeout = _agent_limits(driver_options)

    runtime = config.runtimes[runtime_name]
    if runtime.type not in {"alphaapollo", "external"}:
        raise ConfigError("robotics Agent runtime.type must be 'alphaapollo' or 'external'")
    runtime_spec = runtime_resources._validate_runtime_resource(runtime_name, runtime)
    tools = runtime_resources._configured_runtime_tools(runtime, where=f"runtime {runtime_name!r}")
    capabilities = _resolve_agent_capabilities(
        config, tools, where=f"runtime {runtime_name!r}.options.tools"
    )
    granted = capabilities.tool_ids
    vla = _validate_agent_vla_options(config, driver_options, runtime, granted, max_vla_actions)
    driver_options, runtime = vla.driver_options, vla.runtime
    runtime_options = _thaw_json(runtime.options)
    _validate_image_frame(driver_options, granted, config.evaluation_profile.benchmark)
    task_requirements = _validate_task_requirements(driver_options.get("task_requirements"))
    configured_default = (
        runtime.type == "external"
        and runtime_resources._uses_pi_configured_default(runtime_options)
    )
    workspace = _validate_agent_workspace(
        driver_options, runtime, capabilities.workspace_tool_ids, tool_timeout
    )
    runtime_spec = runtime_resources._bind_runtime_tools(
        runtime_name, runtime_spec, capabilities.runtime_tool_ids, environment_backed=True
    )
    effective_system_prompt, prompt_layers, toolset_skills = _resolve_agent_system_prompt(
        driver_options, toolset=toolset, workspace=workspace, capabilities=capabilities
    )
    workflow_control, physical_form_routing = _validate_routing_and_control(
        config, driver_options, granted
    )
    spec = _AgentMethodSpec(
        runtime_spec=runtime_spec,
        system_prompt=effective_system_prompt,
        prompt_layers=prompt_layers,
        max_vla_actions=vla.max_vla_actions,
        tool_timeout_s=tool_timeout,
        capabilities=capabilities,
        pi_configured_default=configured_default,
        vla_review=vla.vla_review,
        require_original_vla_instruction=vla.require_original,
        vla_action_receipts=vla.action_receipts,
        public_time_budget=vla.public_time_budget,
        image_frame=driver_options.get("image_frame"),
        min_vla_actions=vla.min_vla_actions,
        idle_fallback=vla.idle_fallback,
        vla_stall_policy=vla.vla_stall_policy,
        workspace=workspace,
        action_feedback=vla.action_feedback,
        task_requirements=task_requirements,
        toolset=toolset,
        toolset_skills=toolset_skills,
        locate_service=driver_options.get("locate_service"),
        model_image_format=driver_options.get("model_image_format"),
        workflow_control=workflow_control,
        physical_form_routing=physical_form_routing,
    )
    if runtime.type == "external":
        _validate_external_agent_runtime(
            config,
            runtime_name=runtime_name,
            runtime_options=runtime_options,
            runtime_spec=runtime_spec,
            granted=granted,
            configured_default=configured_default,
        )
        return spec
    _validate_alphaapollo_provider_options(runtime_options)
    return spec


def _validate_robotics_workflow_options(
    config: RoboticsRunConfig,
    verifier_specs: Mapping[str, verifier_resources._AgentVerifierSpec | None],
    *,
    runtime_specs: Mapping[str, runtime_resources._ResolvedRuntime] | None = None,
) -> _WorkflowMethodSpec:
    """Validate the capabilities the shared graph can use in one live episode."""

    assert config.workflow is not None and config.driver is not None
    options = _closed_options(
        config.driver.options,
        allowed={
            "max_turns",
            "max_vla_actions",
            "tool_timeout_s",
            "perception",
            "prompt_layers",
        },
        required={"max_turns"},
        where="driver.options",
    )
    _positive_int(options["max_turns"], "driver.options.max_turns")
    maximum, tool_timeout = _agent_limits(options)
    runtime_resources._validate_external_runtime_role_models(config, verifier_specs)
    if runtime_specs is None:
        runtime_specs = {
            name: runtime_resources._bind_runtime_tools(
                name,
                runtime_resources._validate_runtime_resource(name, runtime),
                runtime_resources._runtime_tool_ids(config, verifier_specs, name),
                environment_backed=True,
            )
            for name, runtime in config.runtimes.items()
        }
    for runtime in config.runtimes.values():
        if runtime.type == "external" and config.execution.scope != "diagnostic":
            raise ConfigError(
                "external robotics runs are diagnostic-only: the external agent owns "
                "model selection and sampling"
            )
    effective = Workflow.from_config(
        runtime_resources._effective_workflow_config(config, verifier_specs)
    )
    tools = {
        tool for step in effective.config.steps for tool in effective.get_role(step.role).tools
    }
    capabilities = _resolve_agent_capabilities(
        config, sorted(tools), where="Robotics Workflow tool grants"
    )
    prompt_layers = _validate_prompt_layers(options, capabilities.tool_ids)
    if prompt_layers is not None:
        from alphaapollo.domains.robotics.prompt_layers import enabled, system_prompt

        if enabled(prompt_layers, "L0"):
            effective = Workflow.from_config(
                replace(
                    effective.config,
                    roles=tuple(
                        replace(
                            role,
                            system_prompt=system_prompt("", prompt_layers, role.tools)
                            + "\nWorkflow role instructions:\n"
                            + role.system_prompt,
                        )
                        for role in effective.config.roles
                    ),
                )
            )
    return _WorkflowMethodSpec(
        prompt_layers=prompt_layers,
        workflow=effective,
        runtimes=runtime_specs,
        runtime_tools={
            name: runtime_resources._runtime_tool_ids(config, verifier_specs, name)
            for name in runtime_resources._needed_runtime_keys(config, verifier_specs)
        },
        max_turns=options["max_turns"],
        max_vla_actions=maximum,
        tool_timeout_s=tool_timeout,
        capabilities=capabilities,
    )
