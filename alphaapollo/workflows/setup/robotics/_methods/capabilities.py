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

"""Resolve Robotics tool grants and default-toolset capabilities."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from alphaapollo.tool_execution.tools.episode_workspace import WORKSPACE_TOOL_IDS
from alphaapollo.workflows.config import ConfigError
from alphaapollo.workflows.setup.robotics._methods.specs import (
    _AgentCapabilities,
    _mapping_enabled,
)

if TYPE_CHECKING:
    from alphaapollo.workflows.setup.robotics.config import RoboticsRunConfig

_TOOLSET_CLASHING_OPTIONS = (
    "system_prompt",
    "perception",
    "prompt_layers",
    "task_requirements",
    "action_feedback",
    "vla_review",
    # A toolset has no control_arm.
    "control_arm_limits",
    # A vla_act toolset owns its vla_act bounds, receipts and instruction rule.
    "max_vla_actions",
    "min_vla_actions",
    "vla_action_receipts",
    "idle_fallback",
    "vla_stall_policy",
    "require_original_vla_instruction",
)


def _resolve_agent_capabilities(
    config: RoboticsRunConfig, tools: Sequence[str], *, where: str
) -> _AgentCapabilities:
    """Resolve robot capabilities after grants are known and before acquiring resources."""

    assert config.driver is not None and config.evaluation_profile is not None
    if config.driver.options.get("toolset") is not None:
        return _resolve_toolset_capabilities(config, tools, where=where)
    if config.driver.options.get("model_image_format") is not None:
        raise ConfigError("driver.options.model_image_format requires driver.options.toolset")
    workspace_tools = tuple(t for t in WORKSPACE_TOOL_IDS if t in set(tools))
    if workspace_tools and config.driver.options.get("workspace") is None:
        raise ConfigError(
            f"{where} grants {list(workspace_tools)}, which requires driver.options.workspace"
        )
    if config.driver.options.get("workspace") is not None and not workspace_tools:
        raise ConfigError(
            "driver.options.workspace is configured but no workspace tool is granted; "
            f"add some of {list(WORKSPACE_TOOL_IDS)} to {where}"
        )

    from alphaapollo.domains.robotics.planning.methods.agentic import (
        PERCEPTION_TOOL_IDS,
        validate_evaluation_tool_ids,
    )

    try:
        granted = validate_evaluation_tool_ids([t for t in tools if t not in workspace_tools])
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{where} is invalid: {exc}") from exc
    benchmark = config.evaluation_profile.benchmark
    if {"control_body", "navigate_to"}.intersection(granted) and benchmark != "robocasa":
        raise ConfigError("control_body and navigate_to require the RoboCasa mobile-body backend")
    if "back_project" in granted:
        backend = config.environment.options.get("backend", {})
        backend_options = backend.get("options", {})
        if not (backend_options.get("enable_depth") or backend_options.get("monocular_depth")):
            raise ConfigError(
                "back_project requires environment.options.backend.options.enable_depth"
                " or monocular_depth"
            )
    if config.deployment is None and config.policy is None:
        if "vla_act" in granted:
            raise ConfigError("granting vla_act requires deployment or policy")
        if "max_vla_actions" in config.driver.options:
            raise ConfigError("driver.options.max_vla_actions requires deployment or policy")
    perception = config.driver.options.get("perception")
    granted_perception = sorted(set(granted).intersection(PERCEPTION_TOOL_IDS))
    if granted_perception and perception is None:
        raise ConfigError(
            f"{where} grants {granted_perception}, which requires driver.options.perception"
        )
    if perception is not None and not granted_perception:
        raise ConfigError(
            "driver.options.perception is configured but no perception tool is granted; "
            f"add one of {sorted(PERCEPTION_TOOL_IDS)} to {where} or remove the provider"
        )
    perception_spec = None
    if perception is not None:
        from alphaapollo.domains.robotics.tools.perception import PerceptionCapabilities
        from alphaapollo.workflows.setup.robotics import providers

        perception_spec = providers._perception_spec(
            perception,
            where="driver.options.perception",
            require_model=True,
            default_capabilities=PerceptionCapabilities(point_prompts=False),
        )
    return _AgentCapabilities(
        tool_ids=granted,
        perception=perception_spec,
        arm_names=("left", "right") if benchmark == "robodojo" else (),
        workspace_tool_ids=workspace_tools,
        control_arm_limits=_control_arm_limits(config.driver.options, granted),
    )


def _control_arm_limits(options: Mapping[str, Any], granted: Sequence[str]) -> Any:
    """Read the run's per-call bounds for ``control_arm``; None keeps the tool's own."""

    where = "driver.options.control_arm_limits"
    value = options.get("control_arm_limits")
    if value is None:
        return None
    if "control_arm" not in granted:
        raise ConfigError(f"{where} requires the control_arm tool")
    if options.get("vla_review"):
        raise ConfigError(f"{where} cannot be combined with vla_review, which fixes its own bounds")
    from alphaapollo.domains.robotics.tools.control_arm import ControlArmLimits

    try:
        return ControlArmLimits(**value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(
            f"{where} must map max_steps, max_distance_m and max_rotation_rad to positive "
            f"numbers: {exc}"
        ) from exc


def _resolve_toolset_capabilities(
    config: RoboticsRunConfig, tools: Sequence[str], *, where: str
) -> _AgentCapabilities:
    """An opt-in toolset owns its grant vocabulary; it needs calibrated RoboDojo cameras."""

    from alphaapollo.domains.robotics.tools import default_toolset

    assert config.driver is not None and config.evaluation_profile is not None
    options = config.driver.options
    try:
        default_toolset.check_toolset(options["toolset"])
    except ValueError as exc:
        raise ConfigError(f"driver.options.toolset: {exc}") from exc
    single_view = options["toolset"] in default_toolset.SINGLE_VIEW_TOOLSET_IDS
    service = options.get("locate_service")
    if single_view != (service is not None):
        raise ConfigError(
            "driver.options.locate_service is required by, and only allowed with, "
            f"the toolsets {list(default_toolset.SINGLE_VIEW_TOOLSET_IDS)}"
        )
    if service is not None and (
        not isinstance(service, str) or not service.startswith(("http://", "https://"))
    ):
        raise ConfigError("driver.options.locate_service must be an http(s) URL")
    image_format = options.get("model_image_format")
    if image_format is not None and image_format not in default_toolset.MODEL_IMAGE_FORMATS:
        raise ConfigError(
            "driver.options.model_image_format must be one of "
            f"{list(default_toolset.MODEL_IMAGE_FORMATS)}"
        )
    if config.evaluation_profile.benchmark != "robodojo":
        raise ConfigError(f"{options['toolset']} requires the RoboDojo backend")
    clashing = sorted(key for key in _TOOLSET_CLASHING_OPTIONS if key in options)
    if clashing:
        raise ConfigError(f"driver.options.toolset owns its prompt and tools; remove {clashing}")
    if config.memory is not None:
        raise ConfigError(
            f"{options['toolset']} sends only the official task description; "
            "remove cross-episode memory"
        )
    # The episode workspace (opt-in, Pi only) adds its own file tools next to the toolset's.
    # A toolset owns its general tools: Pi's read, bash, edit and write, all or none.
    try:
        workspace_tools = default_toolset.validate_general_tool_ids(
            tools, options["toolset"], available=WORKSPACE_TOOL_IDS
        )
    except ValueError as exc:
        raise ConfigError(f"{where} is invalid: {exc}") from exc
    if bool(workspace_tools) != (options.get("workspace") is not None):
        raise ConfigError(
            "the toolset grants workspace file tools only together with driver.options.workspace "
            f"(tools {list(workspace_tools)})"
        )
    if workspace_tools:
        # The toolset prompt tells the model to run programs that import the robot module.
        workspace = options["workspace"]
        for name in ("shell", "robot_cli"):
            if not _mapping_enabled(workspace, name):
                raise ConfigError(
                    f"toolset {options['toolset']!r} with general tools requires "
                    f"driver.options.workspace.{name}.enabled"
                )
        # The prompts say a program stops at its first failed grasp or move.
        if workspace["robot_cli"].get("stop_after_failure") is not True:
            raise ConfigError(
                f"toolset {options['toolset']!r} with general tools requires "
                "driver.options.workspace.robot_cli.stop_after_failure: true"
            )
    try:
        granted = default_toolset.validate_tool_ids(
            [t for t in tools if t not in workspace_tools], options["toolset"]
        )
    except ValueError as exc:
        raise ConfigError(f"{where} is invalid: {exc}") from exc
    if "vla_act" in granted and config.deployment is None and config.policy is None:
        raise ConfigError("granting vla_act requires deployment or policy")
    backend_options = config.environment.options.get("backend", {}).get("options", {})
    if "locate" in granted and not (
        backend_options.get("enable_calibration") or backend_options.get("enable_depth")
    ):
        raise ConfigError("toolset locate requires backend.options.enable_calibration")
    if backend_options.get("enable_depth") or backend_options.get("monocular_depth"):
        raise ConfigError(
            "the default toolset uses RGB and calibration only; disable simulator depth"
        )
    return _AgentCapabilities(
        tool_ids=granted,
        perception=None,
        arm_names=("left", "right"),
        workspace_tool_ids=workspace_tools,
    )
