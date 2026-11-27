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

"""Validate and bind Robotics evaluation methods to shared execution resources."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from alphaapollo.domains.robotics.planning.controller import (
    InteractiveRoboticsEvaluationMethod,
    RoboticsEvaluationMethod,
)
from alphaapollo.domains.robotics.planning.manifests import validate_location_free_identity
from alphaapollo.domains.robotics.planning.methods._agentic.idle_fallback import (
    IdleFallbackPolicy,
)
from alphaapollo.domains.robotics.planning.methods.agentic import (
    PERCEPTION_TOOL_IDS,
    validate_evaluation_tool_ids,
)
from alphaapollo.domains.robotics.tools.grasp import GROUNDED_TOOL_IDS
from alphaapollo.domains.robotics.tools.locate_tool import LocatePolicy
from alphaapollo.domains.robotics.tools.perception import PerceptionCapabilities
from alphaapollo.domains.robotics.tools.vla import MAX_ACTIONS_LIMIT, VLAStallPolicy
from alphaapollo.records.values import _freeze_json_mapping, _thaw_json
from alphaapollo.tool_execution.tools.episode_workspace import (
    EPISODE_SPECS,
    WORKSPACE_TOOL_IDS,
)
from alphaapollo.tool_execution.tools.episode_workspace import (
    interface_sha256 as workspace_interface_sha256,
)
from alphaapollo.tool_execution.tools.pi_file_tools import PiFileTools
from alphaapollo.tool_execution.tools.pi_shell_tools import (
    SHELL_TOOL_IDS,
    PiShellTools,
    ShellOptions,
)
from alphaapollo.workflows.config import (
    ConfigError,
    MemoryConfig,
    ResourceConfig,
    RoleConfig,
    StepConfig,
    WorkflowConfig,
    _closed_options,
    _jsonable,
    _non_empty_string,
    _non_empty_string_value,
    _positive_finite_number,
    _positive_int,
)
from alphaapollo.workflows.plans import WorkflowPlan as Workflow
from alphaapollo.workflows.setup import runtime as runtime_resources
from alphaapollo.workflows.setup import verifier as verifier_resources
from alphaapollo.workflows.setup.robotics import providers
from alphaapollo.workflows.setup.robotics import verification as robotics_verification
from alphaapollo.workflows.setup.robotics.config import RoboticsRunConfig
from alphaapollo.workflows.setup.robotics.memory import build_robotics_episode_memory

_PI_CONFIGURED_DEFAULT_LABEL = "pi-configured-default"
_PI_CONFIGURED_DEFAULT_TOOLS = ("vla_act", "finish")
# Bounds for the opt-in idle-Agent VLA handoff (driver.options.idle_fallback).
_MAX_IDLE_TURNS = 1000
_MAX_IDLE_MIN_STEPS = 1000
# Bounds for the opt-in vla_act no-motion stop (driver.options.vla_stall_policy).
_MAX_STALL_WINDOW = 50
_MAX_STALL_MOTION_M = 1.0


@dataclass(frozen=True, slots=True)
class _AgentCapabilities:
    """Robot tool bindings shared by single-Agent and Workflow execution."""

    tool_ids: tuple[str, ...]
    perception: providers._PerceptionSpec | None
    arm_names: tuple[str, ...]
    # Episode-workspace tools; granted to the runtime, served by the workspace.
    workspace_tool_ids: tuple[str, ...] = ()
    locate_policy: LocatePolicy | None = None

    @property
    def runtime_tool_ids(self) -> tuple[str, ...]:
        return (*self.tool_ids, *self.workspace_tool_ids)


@dataclass(frozen=True, slots=True)
class _AgentMethodSpec:
    runtime_spec: runtime_resources._ResolvedRuntime
    system_prompt: str
    max_vla_actions: int
    tool_timeout_s: int | float | None
    capabilities: _AgentCapabilities
    pi_configured_default: bool
    vla_review: bool
    require_original_vla_instruction: bool
    vla_action_receipts: bool
    public_time_budget: bool
    # None preserves the omitted identity field; the runner uses upright.
    image_frame: str | None
    min_vla_actions: int | None = None
    idle_fallback: IdleFallbackPolicy | None = None
    vla_stall_policy: VLAStallPolicy | None = None
    workspace: Mapping[str, Any] | None = None
    action_feedback: bool = False
    act_motion_policies: bool = False
    prompt_layers: Mapping[str, Any] | None = None
    region_identification: Mapping[str, Any] | None = None
    task_requirements: Mapping[str, tuple[str, ...]] | None = None
    toolset: str | None = None
    # (name, one-line description) of the skills a v1 toolset lists in its prompt.
    toolset_skills: tuple[tuple[str, str], ...] | None = None
    locate_service: str | None = None
    model_image_format: str | None = None
    workflow_control: Any | None = None
    physical_form_routing: Any | None = None

    @property
    def runtime(self) -> ResourceConfig:
        return self.runtime_spec.resource

    @property
    def runtime_max_turns(self) -> int | None:
        return None if self.runtime.type == "external" else self.runtime_spec.options["max_turns"]


@dataclass(frozen=True, slots=True)
class _WorkflowMethodSpec:
    workflow: Workflow
    runtimes: Mapping[str, runtime_resources._ResolvedRuntime]
    runtime_tools: Mapping[str, tuple[str, ...]]
    max_turns: int | None
    max_vla_actions: int
    tool_timeout_s: int | float | None
    capabilities: _AgentCapabilities
    single_agent: _AgentMethodSpec | None = None
    prompt_layers: Mapping[str, Any] | None = None


def _single_agent_workflow(
    config: RoboticsRunConfig, spec: _AgentMethodSpec
) -> _WorkflowMethodSpec:
    """Normalize the supported Agent recipe into the shared one-node graph."""

    assert config.driver is not None
    runtime_name = config.driver.options["runtime"]
    workflow = Workflow.from_config(
        WorkflowConfig(
            version=1,
            name="robotics_agent",
            roles=(
                RoleConfig(
                    id="agent",
                    target=runtime_name,
                    system_prompt=spec.system_prompt.strip(),
                    tools=spec.capabilities.runtime_tool_ids,
                    input_template="{problem}",
                ),
            ),
            steps=(StepConfig(id="agent", kind="agent", role="agent", output=True),),
            entry_step="agent",
        )
    )
    return _WorkflowMethodSpec(
        workflow=workflow,
        runtimes={runtime_name: spec.runtime_spec},
        runtime_tools={runtime_name: spec.capabilities.runtime_tool_ids},
        max_turns=spec.runtime_max_turns,
        max_vla_actions=spec.max_vla_actions,
        tool_timeout_s=spec.tool_timeout_s,
        capabilities=spec.capabilities,
        single_agent=spec,
        prompt_layers=spec.prompt_layers,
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
    try:
        granted = validate_evaluation_tool_ids([t for t in tools if t not in workspace_tools])
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{where} is invalid: {exc}") from exc
    benchmark = config.evaluation_profile.benchmark
    if {"control_body", "navigate_to"}.intersection(granted) and benchmark != "robocasa":
        raise ConfigError("control_body and navigate_to require the RoboCasa mobile-body backend")
    if {"grasp_plan", "execute_grasp"}.intersection(granted):
        if benchmark != "robodojo" or "back_project" not in granted:
            raise ConfigError("X5 grasp tools require RoboDojo and back_project")
    depth_tools = sorted({"back_project", "locate_objects"}.intersection(granted))
    if depth_tools:
        backend = config.environment.options.get("backend", {})
        backend_options = backend.get("options", {})
        if not (backend_options.get("enable_depth") or backend_options.get("monocular_depth")):
            raise ConfigError(
                f"{depth_tools[0]} requires environment.options.backend.options.enable_depth"
                " or monocular_depth"
            )
    if config.deployment is None and config.policy is None:
        if "vla_act" in granted:
            raise ConfigError("granting vla_act requires deployment or policy")
        if "max_vla_actions" in config.driver.options:
            raise ConfigError("driver.options.max_vla_actions requires deployment or policy")
    policy_data = config.driver.options.get("locate_policy")
    if ("locate" in granted) != (policy_data is not None):
        raise ConfigError(
            "locate grant requires explicit driver.options.locate_policy and vice versa"
        )
    locate_policy = None
    if policy_data is not None:
        if not isinstance(policy_data, Mapping):
            raise ConfigError("driver.options.locate_policy must be an operator mapping")
        try:
            locate_policy = LocatePolicy(**dict(policy_data))
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"invalid driver.options.locate_policy: {exc}") from exc
    if locate_policy is not None:
        backend = config.environment.options.get("backend", {})
        options = backend.get("options", {})
        if locate_policy.requires_metric_depth and not options.get("enable_depth", False):
            raise ConfigError("single-view locate methods require backend.options.enable_depth")
        if benchmark == "robodojo" and not (
            options.get("enable_depth", False) or options.get("enable_calibration", False)
        ):
            raise ConfigError("RoboDojo locate requires camera calibration")
    locate_segment = locate_policy is not None and "segment" in locate_policy.methods
    perception = config.driver.options.get("perception")
    granted_perception = sorted(set(granted).intersection(PERCEPTION_TOOL_IDS))
    if (granted_perception or locate_segment) and perception is None:
        raise ConfigError(
            f"{where} grants {granted_perception}, which requires driver.options.perception"
        )
    if perception is not None and not (granted_perception or locate_segment):
        raise ConfigError(
            "driver.options.perception is configured but no perception tool is granted; "
            f"add one of {sorted(PERCEPTION_TOOL_IDS)} to {where} or remove the provider"
        )
    perception_spec = (
        providers._perception_spec(
            perception,
            where="driver.options.perception",
            require_model=True,
            default_capabilities=PerceptionCapabilities(point_prompts=False),
        )
        if perception is not None
        else None
    )
    if (
        locate_policy is not None
        and perception_spec is not None
        and (
            (locate_policy.requires_metric_depth and not perception_spec.capabilities.metric_depth)
            or not perception_spec.capabilities.camera_calibration
        )
    ):
        raise ConfigError("locate requires authorized metric depth and calibration")
    return _AgentCapabilities(
        tool_ids=granted,
        perception=perception_spec,
        locate_policy=locate_policy,
        arm_names=("left", "right") if benchmark == "robodojo" else (),
        workspace_tool_ids=workspace_tools,
    )


def _resolve_toolset_capabilities(
    config: RoboticsRunConfig, tools: Sequence[str], *, where: str
) -> _AgentCapabilities:
    """An opt-in toolset owns its grant vocabulary; it needs calibrated RoboDojo cameras."""

    from alphaapollo.domains.robotics.tools import default_toolset

    assert config.driver is not None and config.evaluation_profile is not None
    options = config.driver.options
    if options["toolset"] not in default_toolset.TOOLSET_IDS:
        raise ConfigError(
            f"driver.options.toolset must be one of {list(default_toolset.TOOLSET_IDS)}, "
            f"got {options['toolset']!r}"
        )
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
        raise ConfigError(f"{default_toolset.TOOLSET_ID} requires the RoboDojo backend")
    clashing = sorted(
        key
        for key in (
            "system_prompt",
            "perception",
            "locate_policy",
            "prompt_layers",
            "task_requirements",
            "action_feedback",
            "vla_review",
            # A vla_act toolset owns its vla_act bounds, receipts and instruction rule.
            "max_vla_actions",
            "min_vla_actions",
            "vla_action_receipts",
            "idle_fallback",
            "vla_stall_policy",
            "require_original_vla_instruction",
        )
        if key in options
    )
    if clashing:
        raise ConfigError(f"driver.options.toolset owns its prompt and tools; remove {clashing}")
    if config.memory is not None:
        raise ConfigError(
            f"{default_toolset.TOOLSET_ID} sends only the official task description; "
            "remove cross-episode memory"
        )
    # The episode workspace (opt-in, Pi only) adds its own file tools next to the toolset's.
    v1 = options["toolset"] in default_toolset.V1_FAMILY_TOOLSET_IDS
    if v1:
        # v1 owns its general tools: Pi's read, bash, edit and write, all or none.
        try:
            workspace_tools = default_toolset.validate_general_tool_ids(
                tools, options["toolset"], available=WORKSPACE_TOOL_IDS
            )
        except ValueError as exc:
            raise ConfigError(f"{where} is invalid: {exc}") from exc
    else:
        workspace_tools = tuple(t for t in WORKSPACE_TOOL_IDS if t in set(tools))
    if bool(workspace_tools) != (options.get("workspace") is not None):
        raise ConfigError(
            "the toolset grants workspace file tools only together with driver.options.workspace "
            f"(tools {list(workspace_tools)})"
        )
    if v1 and workspace_tools:
        # The v1 prompt tells the model to run programs that import the robot module.
        workspace = options["workspace"]
        for name in ("shell", "robot_cli"):
            entry = workspace.get(name) if isinstance(workspace, Mapping) else None
            if not isinstance(entry, Mapping) or entry.get("enabled") is not True:
                raise ConfigError(
                    f"toolset {options['toolset']!r} with general tools requires "
                    f"driver.options.workspace.{name}.enabled"
                )
        # The v1.1 and v1.2 prompts say a program stops at its first failed grasp or move.
        if (
            options["toolset"] in default_toolset.PROGRAM_STOP_TOOLSET_IDS
            and workspace["robot_cli"].get("stop_after_failure") is not True
        ):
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


# Opt-in in-episode memory aids, each switchable for ablations:
# image_pointers names the workspace copy of each new observation's frames;
# protect_key_frames removes the initial and note-cited frames last;
# facts_guide adds the same note-taking guide to the README for every task.
# compaction_guide summarizes a compaction as one episode, with a fixed robot focus.
WORKSPACE_MEMORY_AIDS = ("image_pointers", "protect_key_frames", "facts_guide", "compaction_guide")


def _workspace_options(
    value: object, runtime: ResourceConfig, tools: Sequence[str] | None = None
) -> dict[str, Any]:
    """Validate the opt-in episode workspace before any resource is built.

    ``tools`` are the granted workspace tools: ``bash`` and ``edit`` are
    granted exactly when the shell is enabled.
    """

    options = _closed_options(
        value,
        allowed={
            "image",
            "python",
            "timeout_s",
            "archive_dir",
            "memory_aids",
            "file_tools",
            "node",
            "pi_package",
            "shell",
            "robot_cli",
            "skills",
        },
        required={"image"},
        where="driver.options.workspace",
    )
    if runtime.type != "external" or runtime.options.get("agent") != "pi":
        raise ConfigError("driver.options.workspace currently requires the external Pi runtime")
    image = options["image"]
    if not isinstance(image, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        raise ConfigError("driver.options.workspace.image must be a local sha256 image ID")
    python = options.get("python", "/usr/local/bin/python")
    if python not in {"/usr/bin/python3", "/usr/local/bin/python"}:
        raise ConfigError("driver.options.workspace.python must be an approved interpreter path")
    timeout = options.get("timeout_s", 20)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout <= 30:
        raise ConfigError("driver.options.workspace.timeout_s must be within (0, 30]")
    archive = options.get("archive_dir")
    if archive is not None and (not isinstance(archive, str) or not Path(archive).is_absolute()):
        raise ConfigError("driver.options.workspace.archive_dir must be an absolute path")
    aids = _closed_options(
        options.get("memory_aids", {}),
        allowed=set(WORKSPACE_MEMORY_AIDS),
        required=set(),
        where="driver.options.workspace.memory_aids",
    )
    if any(type(flag) is not bool for flag in aids.values()):
        raise ConfigError("driver.options.workspace.memory_aids values must be booleans")
    resolved = {"image": image, "python": python, "timeout_s": timeout}
    if archive is not None:
        resolved["archive_dir"] = archive
    enabled = [name for name in WORKSPACE_MEMORY_AIDS if aids.get(name)]
    session = runtime.options.get("session") or {}
    if "compaction_guide" in enabled and not (
        session.get("context_limit") is not None or session.get("sampling")
    ):
        # Only the extension's own compaction request (sampling or context_limit)
        # carries the guide; Pi's unconfigured native summary would ignore it.
        raise ConfigError(
            "driver.options.workspace.memory_aids.compaction_guide requires the Pi session "
            "to set context_limit or sampling"
        )
    if enabled:
        resolved["memory_aids"] = enabled
    file_tools = options.get("file_tools", "apollo")
    if file_tools not in {"apollo", "pi"}:
        raise ConfigError("driver.options.workspace.file_tools must be 'apollo' or 'pi'")
    if file_tools == "pi":
        # Pi's own read/ls/grep/find/write; their file operations run in the container.
        try:
            PiFileTools(options.get("node"), options.get("pi_package"))
        except ValueError as exc:
            raise ConfigError(f"driver.options.workspace: {exc}") from exc
        resolved.update(file_tools="pi", node=options["node"], pi_package=options["pi_package"])
    elif "node" in options or "pi_package" in options:
        raise ConfigError("driver.options.workspace.node and pi_package require file_tools: pi")
    shell = _shell_options(options.get("shell"), file_tools)
    robot_cli = _robot_cli_options(options)
    if robot_cli is not None:
        # One limit for a command that drove the robot: robot_cli.bash_timeout_s is
        # both the relay's admission window and the shell's extended command limit.
        try:
            shell = asdict(
                ShellOptions(**{**shell, "robot_timeout_s": robot_cli["bash_timeout_s"]})
            )
        except ValueError as exc:
            raise ConfigError(
                "driver.options.workspace.robot_cli.bash_timeout_s must be within "
                "[driver.options.workspace.shell.timeout_s, 1800]"
            ) from exc
        resolved["robot_cli"] = robot_cli
    if shell is not None:
        resolved["shell"] = shell
    skills = _workspace_skills(options)
    if skills:
        # Absent when off, so earlier configurations resolve exactly as before.
        resolved["skills"] = skills
    if tools is not None:
        granted = [tool for tool in SHELL_TOOL_IDS if tool in set(tools)]
        if granted and shell is None:
            raise ConfigError(
                f"granting {granted} requires driver.options.workspace.shell.enabled: true"
            )
        if shell is not None and not granted:
            raise ConfigError(
                "driver.options.workspace.shell is enabled but neither bash nor edit is granted"
            )
    return resolved


def _shell_options(value: object, file_tools: str) -> dict[str, Any] | None:
    """Validate ``workspace.shell``; ``None`` unless it is enabled.

    The longer limit of a command that drove the robot is not a shell key: it is
    ``robot_cli.bash_timeout_s`` (see :func:`_workspace_options`).
    """

    where = "driver.options.workspace.shell"
    if value is None:
        return None
    options = _closed_options(
        value,
        allowed={"enabled", "timeout_s", "pids_limit", "memory", "cpus"},
        required={"enabled"},
        where=where,
    )
    if type(options["enabled"]) is not bool:
        raise ConfigError(f"{where}.enabled must be a boolean")
    limits = {key: value for key, value in options.items() if key != "enabled"}
    try:
        resolved = asdict(ShellOptions(**limits))
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{where}: {str(exc).removeprefix('shell.')}") from exc
    if not options["enabled"]:
        return None
    if file_tools != "pi":
        raise ConfigError(f"{where} requires driver.options.workspace.file_tools: pi")
    return resolved


# Skills are programs: they need the container shell to run and the robot entry to act.
WORKSPACE_SKILLS_REQUIRE = ("shell", "robot_cli")
WORKSPACE_SKILLS_MODES = ("pull", "inline")


def _workspace_skills(options: Mapping[str, Any]) -> bool | dict[str, Any]:
    """Validated ``driver.options.workspace.skills`` selection.

    Returns ``False`` when off, ``True`` for legacy pull mode with default skills
    (preserving earlier resolved options), or a dict carrying ``mode`` (and optional
    ``names``) when inline mode or explicit skill selection is requested.
    """

    skills = _closed_options(
        options.get("skills", {}),
        allowed={"enabled", "mode", "names"},
        required=set(),
        where="driver.options.workspace.skills",
    )
    enabled = skills.get("enabled", False)
    if type(enabled) is not bool:
        raise ConfigError("driver.options.workspace.skills.enabled must be a boolean")
    mode = skills.get("mode", "pull")
    if not isinstance(mode, str) or mode not in WORKSPACE_SKILLS_MODES:
        raise ConfigError(
            "driver.options.workspace.skills.mode must be one of "
            f"{list(WORKSPACE_SKILLS_MODES)}"
        )
    names = skills.get("names")
    if names is not None:
        if (
            isinstance(names, (str, bytes))
            or not isinstance(names, Sequence)
            or not names
            or any(not isinstance(item, str) or not item for item in names)
            or len(set(names)) != len(names)
        ):
            raise ConfigError(
                "driver.options.workspace.skills.names must be a non-empty list of distinct strings"
            )
    if not enabled:
        return False
    for name in WORKSPACE_SKILLS_REQUIRE:
        entry = options.get(name)
        if not isinstance(entry, Mapping) or entry.get("enabled") is not True:
            raise ConfigError(
                f"driver.options.workspace.skills requires driver.options.workspace.{name}.enabled"
            )
    if mode == "pull" and names is None:
        return True
    resolved: dict[str, Any] = {"mode": mode}
    if names is not None:
        resolved["names"] = list(names)
    return resolved


def _robot_cli_options(workspace: Mapping[str, Any]) -> dict[str, Any] | None:
    """The opt-in ``robot`` module for programs run by the container ``bash``."""

    if "robot_cli" not in workspace:
        return None
    where = "driver.options.workspace.robot_cli"
    options = _closed_options(
        workspace["robot_cli"],
        allowed={"enabled", "bash_timeout_s", "max_actions_per_call", "stop_after_failure"},
        required={"enabled"},
        where=where,
    )
    if type(options["enabled"]) is not bool:
        raise ConfigError(f"{where}.enabled must be a boolean")
    timeout = options.get("bash_timeout_s", 600)
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not 0 < timeout <= 1800
    ):
        raise ConfigError(f"{where}.bash_timeout_s must be within (0, 1800]")
    actions = options.get("max_actions_per_call", 64)
    if type(actions) is not int or not 1 <= actions <= 128:
        raise ConfigError(f"{where}.max_actions_per_call must be an integer within 1..128")
    stop_after_failure = options.get("stop_after_failure", False)
    if type(stop_after_failure) is not bool:
        raise ConfigError(f"{where}.stop_after_failure must be a boolean")
    if not options["enabled"]:
        return None  # Off is the same method as leaving the option out.
    shell = workspace.get("shell")
    if not isinstance(shell, Mapping) or shell.get("enabled") is not True:
        raise ConfigError(f"{where} requires driver.options.workspace.shell.enabled")
    resolved = {"bash_timeout_s": timeout, "max_actions_per_call": actions}
    if stop_after_failure:
        # Absent when off, so earlier configurations resolve (and hash) exactly as before.
        resolved["stop_after_failure"] = True
    return resolved


def workspace_pi_tools(workspace: Mapping[str, Any] | None) -> PiFileTools | None:
    """The Pi file tools a validated workspace option selects, if any."""

    if workspace is None or workspace.get("file_tools") != "pi":
        return None
    return PiFileTools(workspace["node"], workspace["pi_package"])


def _with_conversation_header(runtime_spec, toolset):
    """The runtime a RoboDojo default-toolset method runs Pi with: the routing header on.

    Every default toolset (v0, v0.1 and v1 alike, so arms compared in one batch
    are served alike) sends ``X-Conversation-ID`` so a balancing gateway keeps an
    episode on one replica's prefix cache. Transport only: the option is added to
    the options the session is built from, never to the configuration the method
    and runtime identities (``session_config_sha256``) are computed from.
    """

    session = runtime_spec.session_options
    if (
        toolset is None
        or session is None
        or runtime_spec.options.get("agent") not in ("pi", "codex_via_pi")
    ):
        return runtime_spec
    return replace(
        runtime_spec,
        session_options=_freeze_json_mapping({**session, "conversation_header": True}, "session"),
    )


def _toolset_skills(workspace: Mapping[str, Any] | None) -> tuple[Any, ...] | None:
    """Skills passed to ``default_toolset.system_prompt`` for a validated workspace."""

    if workspace is None or not workspace.get("skills"):
        return None
    skills_opt = workspace["skills"]
    if skills_opt is True:
        try:
            from alphaapollo.domains.robotics.skills import discover_skills
        except ImportError as exc:
            raise ConfigError(
                "driver.options.workspace.skills is enabled, but this build has no "
                "alphaapollo.domains.robotics.skills.discover_skills to list them"
            ) from exc
        return tuple((str(name), str(description)) for name, description in discover_skills())
    mode = skills_opt.get("mode", "pull")
    names = skills_opt.get("names")
    if mode == "inline":
        try:
            from alphaapollo.domains.robotics.skills import inline_skills
            from alphaapollo.domains.robotics.tools.default_toolset import InlineSkill
        except ImportError as exc:
            raise ConfigError(
                "driver.options.workspace.skills mode='inline' requires "
                "alphaapollo.domains.robotics.skills.inline_skills"
            ) from exc
        try:
            entries = inline_skills(names=names)
        except ValueError as exc:
            raise ConfigError(f"driver.options.workspace.skills: {exc}") from exc
        return tuple(
            InlineSkill(str(name), str(description), str(body))
            for name, description, body in entries
        )
    try:
        from alphaapollo.domains.robotics.skills import discover_skills
    except ImportError as exc:
        raise ConfigError(
            "driver.options.workspace.skills is enabled, but this build has no "
            "alphaapollo.domains.robotics.skills.discover_skills to list them"
        ) from exc
    try:
        entries = discover_skills(names=names)
    except ValueError as exc:
        raise ConfigError(f"driver.options.workspace.skills: {exc}") from exc
    return tuple((str(name), str(description)) for name, description in entries)


def workspace_shell_tools(workspace: Mapping[str, Any] | None) -> PiShellTools | None:
    """Pi's bash and edit, when a validated workspace option enables the shell."""

    pi_tools = workspace_pi_tools(workspace)
    if pi_tools is None or workspace.get("shell") is None:
        return None
    return PiShellTools(pi_tools, ShellOptions(**workspace["shell"]))


def _grounded_grasp_identity(tool_ids: Sequence[str]) -> dict[str, Any]:
    """Mark simulator-depth grants as an ablation outside the compliant main setting."""
    granted = sorted(GROUNDED_TOOL_IDS.intersection(tool_ids))
    if not granted:
        return {}
    return {"grounded_grasp_ablation": {"tools": granted, "observation": "simulator_metric_depth"}}


def _agent_limits(options: Mapping[str, Any]) -> tuple[int, int | float | None]:
    maximum = _positive_int(options.get("max_vla_actions", 25), "driver.options.max_vla_actions")
    if maximum > MAX_ACTIONS_LIMIT:
        raise ConfigError(f"driver.options.max_vla_actions must be <= {MAX_ACTIONS_LIMIT}")
    timeout = options.get("tool_timeout_s")
    if timeout is not None:
        _positive_finite_number(timeout, "driver.options.tool_timeout_s")
    return maximum, timeout


def _min_vla_actions(
    options: Mapping[str, Any], granted: Sequence[str], vla_review: bool, max_vla_actions: int
) -> int | None:
    """Validate the opt-in floor that raises small vla_act requests."""

    if "min_vla_actions" not in options:
        return None
    where = "driver.options.min_vla_actions"
    value = _positive_int(options["min_vla_actions"], where)
    if value > max_vla_actions:
        raise ConfigError(f"{where} must be <= driver.options.max_vla_actions")
    if "vla_act" not in granted:
        raise ConfigError(f"{where} requires vla_act")
    if vla_review:
        raise ConfigError(f"{where} is not supported with vla_review")
    return value


def _idle_fallback(
    options: Mapping[str, Any], granted: Sequence[str], vla_review: bool
) -> IdleFallbackPolicy | None:
    """Validate the opt-in harness VLA handoff after consecutive idle Agent turns."""

    if "idle_fallback" not in options:
        return None
    where = "driver.options.idle_fallback"
    raw = _closed_options(
        options["idle_fallback"],
        allowed={"max_idle_turns", "min_steps_per_turn"},
        required={"max_idle_turns", "min_steps_per_turn"},
        where=where,
    )
    turns = _positive_int(raw["max_idle_turns"], f"{where}.max_idle_turns")
    if turns > _MAX_IDLE_TURNS:
        raise ConfigError(f"{where}.max_idle_turns must be <= {_MAX_IDLE_TURNS}")
    steps = _positive_int(raw["min_steps_per_turn"], f"{where}.min_steps_per_turn")
    if steps > _MAX_IDLE_MIN_STEPS:
        raise ConfigError(f"{where}.min_steps_per_turn must be <= {_MAX_IDLE_MIN_STEPS}")
    if "vla_act" not in granted:
        raise ConfigError(f"{where} requires vla_act")
    if vla_review:
        raise ConfigError(f"{where} is not supported with vla_review")
    return IdleFallbackPolicy(max_idle_turns=turns, min_steps_per_turn=steps)


def _vla_stall_policy(
    options: Mapping[str, Any], granted: Sequence[str], vla_review: bool
) -> VLAStallPolicy | None:
    """Validate the opt-in public end-effector no-motion stop for vla_act."""

    if "vla_stall_policy" not in options:
        return None
    where = "driver.options.vla_stall_policy"
    raw = _closed_options(
        options["vla_stall_policy"],
        allowed={"window_replans", "min_ee_motion_m"},
        required={"window_replans", "min_ee_motion_m"},
        where=where,
    )
    window = _positive_int(raw["window_replans"], f"{where}.window_replans")
    if window > _MAX_STALL_WINDOW:
        raise ConfigError(f"{where}.window_replans must be <= {_MAX_STALL_WINDOW}")
    motion = _positive_finite_number(raw["min_ee_motion_m"], f"{where}.min_ee_motion_m")
    if motion > _MAX_STALL_MOTION_M:
        raise ConfigError(f"{where}.min_ee_motion_m must be <= {_MAX_STALL_MOTION_M}")
    if "vla_act" not in granted:
        raise ConfigError(f"{where} requires vla_act")
    if vla_review:
        raise ConfigError(f"{where} is not supported with vla_review")
    return VLAStallPolicy(window_replans=window, min_ee_motion_m=motion)


def _resolve_review_policy(
    options: Mapping[str, Any], runtime: ResourceConfig, tools: Sequence[str]
) -> tuple[dict[str, Any], ResourceConfig, bool]:
    """Select the same explicit review contract for every planner model."""
    resolved = _thaw_json(options)
    if "gpt6_review" in resolved:
        raise ConfigError(
            "driver.options.gpt6_review was removed; use vla_review: true, "
            "system_prompt and max_vla_actions=15; set reasoning effort on the runtime session"
        )
    enabled = resolved.pop("vla_review", False)
    if type(enabled) is not bool:
        raise ConfigError("driver.options.vla_review must be a boolean")
    if not enabled:
        return resolved, runtime, False
    if set(tools) not in ({"control_arm", "vla_act"}, {"control_arm", "control_body", "vla_act"}):
        raise ConfigError("VLA review grants control_arm and vla_act, optionally control_body")
    if runtime.type == "external" and runtime.options.get("agent") not in {
        "pi",
        "codex_app_server",
    }:
        raise ConfigError("VLA review requires external pi or codex_app_server, or alphaapollo")
    if resolved.get("max_vla_actions") != 15:
        raise ConfigError("driver.options.vla_review requires max_vla_actions=15")
    return resolved, runtime, True


def _validate_agent_method_options(config: RoboticsRunConfig) -> _AgentMethodSpec:
    """Validate a single-Agent method before any evaluation resource is acquired."""

    assert config.driver is not None
    driver_options = _closed_options(
        config.driver.options,
        allowed={
            "runtime",
            "system_prompt",
            "max_vla_actions",
            "tool_timeout_s",
            "perception",
            "locate_policy",
            "image_frame",
            "region_identification",
            "gpt6_review",
            "vla_review",
            "require_original_vla_instruction",
            "action_feedback",
            "act_motion_policies",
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
        },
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
    action_feedback = driver_options.get("action_feedback", False)
    if type(action_feedback) is not bool:
        raise ConfigError("driver.options.action_feedback must be a boolean")
    require_original = driver_options.get("require_original_vla_instruction", False)
    if type(require_original) is not bool:
        raise ConfigError("driver.options.require_original_vla_instruction must be a boolean")
    if require_original and "vla_act" not in granted:
        raise ConfigError("driver.options.require_original_vla_instruction requires vla_act")
    act_motion_policies = driver_options.get("act_motion_policies", False)
    if type(act_motion_policies) is not bool:
        raise ConfigError("driver.options.act_motion_policies must be a boolean")
    if act_motion_policies and "act" not in granted:
        raise ConfigError("driver.options.act_motion_policies requires an explicit act grant")
    driver_options, runtime, vla_review = _resolve_review_policy(driver_options, runtime, granted)
    action_receipts = driver_options.get("vla_action_receipts", False)
    if type(action_receipts) is not bool:
        raise ConfigError("driver.options.vla_action_receipts must be a boolean")
    if action_receipts and ("vla_act" not in granted or vla_review):
        raise ConfigError("driver.options.vla_action_receipts requires vla_act without vla_review")
    vla_stall_policy = _vla_stall_policy(driver_options, granted, vla_review)
    public_time_budget = driver_options.get("public_time_budget", False)
    if type(public_time_budget) is not bool:
        raise ConfigError("driver.options.public_time_budget must be a boolean")
    if vla_review:
        max_vla_actions = driver_options["max_vla_actions"]
    min_vla_actions = _min_vla_actions(driver_options, granted, vla_review, max_vla_actions)
    idle_fallback = _idle_fallback(driver_options, granted, vla_review)
    if vla_review and not 1 <= config.evaluation_profile.prediction_horizon <= 50:
        raise ConfigError("VLA review requires evaluation_profile.prediction_horizon in 1..50")
    runtime_options = _thaw_json(runtime.options)
    if vla_review and config.memory is not None:
        raise ConfigError(
            "VLA review uses only current-episode history; remove cross-episode memory"
        )
    image_frame = driver_options.get("image_frame", "upright")
    if image_frame not in {"upright", "libero_policy"}:
        raise ConfigError("driver.options.image_frame must be 'upright' or 'libero_policy'")
    if image_frame == "libero_policy" and config.evaluation_profile.benchmark not in {
        "libero",
        "liberopro",
    }:
        raise ConfigError("libero_policy feedback requires LIBERO or LIBERO-Pro")
    if image_frame == "libero_policy" and set(granted) - {
        "control_arm",
        "vla_act",
        "view_env_state",
        "read_robotics_skill",
        "finish",
    }:
        raise ConfigError("pixel-based tools require image_frame='upright'")
    region_identification = driver_options.get("region_identification")
    if region_identification is not None:
        from alphaapollo.domains.robotics.environment.region_identity import RegionIdentifier

        if not isinstance(region_identification, Mapping) or "locate_objects" not in granted:
            raise ConfigError("region_identification requires a mapping and locate_objects")
        try:
            RegionIdentifier.from_options(region_identification)
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
    task_requirements = driver_options.get("task_requirements")
    if task_requirements is not None:
        if not isinstance(task_requirements, Mapping) or not all(
            isinstance(name, str)
            and name
            and isinstance(lines, list)
            and all(isinstance(line, str) and line.strip() for line in lines)
            for name, lines in task_requirements.items()
        ):
            raise ConfigError(
                "driver.options.task_requirements must map task names to lists of non-empty strings"
            )
        task_requirements = {name: tuple(lines) for name, lines in task_requirements.items()}
    configured_default = (
        runtime.type == "external"
        and runtime_resources._uses_pi_configured_default(runtime_options)
    )
    # workspace: null is no workspace, so a recipe can drop the one it inherits.
    workspace = (
        _workspace_options(driver_options["workspace"], runtime, capabilities.workspace_tool_ids)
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
    runtime_spec = runtime_resources._bind_runtime_tools(
        runtime_name, runtime_spec, capabilities.runtime_tool_ids, environment_backed=True
    )
    prompt_layers = None
    toolset_skills = None
    if toolset is not None:
        from alphaapollo.domains.robotics.tools import default_toolset

        if (
            toolset == default_toolset.TOOLSET_GENERAL_V1_2_4_ID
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
    if "prompt_layers" in driver_options:
        from alphaapollo.domains.robotics.prompt_layers import (
            check_skill_grant,
            normalize,
            system_prompt,
        )

        try:
            prompt_layers = normalize(driver_options["prompt_layers"])
            check_skill_grant(prompt_layers, granted)
        except (ValueError, TypeError) as exc:
            raise ConfigError(str(exc)) from exc
        effective_system_prompt = system_prompt(effective_system_prompt, prompt_layers, granted)
    elif "read_robotics_skill" in granted:
        raise ConfigError("read_robotics_skill requires opt-in L4")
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
    spec = _AgentMethodSpec(
        runtime_spec=runtime_spec,
        system_prompt=effective_system_prompt,
        prompt_layers=prompt_layers,
        max_vla_actions=max_vla_actions,
        tool_timeout_s=tool_timeout,
        capabilities=capabilities,
        pi_configured_default=configured_default,
        vla_review=vla_review,
        require_original_vla_instruction=require_original,
        vla_action_receipts=action_receipts,
        public_time_budget=public_time_budget,
        image_frame=driver_options.get("image_frame"),
        min_vla_actions=min_vla_actions,
        idle_fallback=idle_fallback,
        vla_stall_policy=vla_stall_policy,
        workspace=workspace,
        action_feedback=action_feedback,
        act_motion_policies=act_motion_policies,
        region_identification=region_identification,
        task_requirements=task_requirements,
        toolset=toolset,
        toolset_skills=toolset_skills,
        locate_service=driver_options.get("locate_service"),
        model_image_format=driver_options.get("model_image_format"),
        workflow_control=workflow_control,
        physical_form_routing=physical_form_routing,
    )
    if runtime.type == "external":
        if runtime_options["model"] == _PI_CONFIGURED_DEFAULT_LABEL and not configured_default:
            raise ConfigError(
                "configured-default Pi robotics requires session.configured_default=true"
            )
        if not configured_default:
            if runtime_options["agent"] not in {
                "agy",
                "claude_code",
                "codex",
                "codex_app_server",
                "pi",
                "served",
            }:
                raise ConfigError(
                    "external robotics requires agent 'agy', 'claude_code', 'codex', "
                    "'codex_app_server', 'pi' or 'served'"
                )
            if config.execution.scope != "diagnostic":
                raise ConfigError("external robotics runs are diagnostic-only")
            assert runtime_spec.session_options is not None
            if runtime_spec.session_options.get("model") is None:
                raise ConfigError(
                    "external robotics requires an explicit model; "
                    "configured-default selection is supported only for Pi"
                )
            session = runtime_options.get("session", {})
            if runtime_options["agent"] == "pi" and not session.get("provider"):
                raise ConfigError("external Pi robotics requires session.provider")
            return spec
        if config.execution.scope != "diagnostic":
            raise ConfigError("configured-default Pi robotics runs are diagnostic-only")
        if runtime_options["agent"] != "pi":
            raise ConfigError("external robotics evaluation currently requires agent 'pi'")
        if not runtime_resources._uses_pi_configured_default(runtime_options):
            raise ConfigError(
                "external Pi robotics currently requires session.configured_default=true"
            )
        if runtime_options["model"] != _PI_CONFIGURED_DEFAULT_LABEL:
            raise ConfigError(
                "configured-default Pi robotics requires model 'pi-configured-default'"
            )
        if runtime_options.get("concurrency", 1) != 1:
            raise ConfigError("configured-default Pi robotics runtime concurrency must be 1")
        if runtime_options.get("workspace_root") is not None:
            raise ConfigError("configured-default Pi robotics cannot set a custom workspace_root")
        if runtime_options.get("keep_workspaces", False):
            raise ConfigError("configured-default Pi robotics cannot keep task workspaces")
        if runtime_options.get("reuse_workspace", False):
            raise ConfigError("configured-default Pi robotics cannot reuse task workspaces")
        if granted != _PI_CONFIGURED_DEFAULT_TOOLS:
            raise ConfigError(
                "configured-default Pi robotics requires exactly the tools ['vla_act', 'finish']"
            )
        if config.memory is not None:
            raise ConfigError("configured-default Pi robotics cannot configure Agent memory")
        coverage = config.execution.coverage
        assert coverage is not None
        if (
            not isinstance(coverage.tasks, tuple)
            or len(coverage.tasks) != 1
            or not isinstance(coverage.rollouts, tuple)
            or len(coverage.rollouts) != 1
        ):
            raise ConfigError(
                "configured-default Pi robotics requires exactly one task and one rollout"
            )
        session = _closed_options(
            runtime_options.get("session", {}),
            allowed={"configured_default", "image_history_messages", "timeout_s"},
            required={"configured_default", "image_history_messages", "timeout_s"},
            where=f"runtime {runtime_name!r}.options.session",
        )
        if session["configured_default"] is not True:
            raise ConfigError(
                "configured-default Pi robotics requires session.configured_default=true"
            )
        _positive_finite_number(
            session["timeout_s"],
            f"runtime {runtime_name!r}.options.session.timeout_s",
        )
        _positive_int(
            session["image_history_messages"],
            f"runtime {runtime_name!r}.options.session.image_history_messages",
        )
        if session["image_history_messages"] != 2:
            raise ConfigError(
                "configured-default Pi robotics requires session.image_history_messages=2"
            )
        return spec
    sampling = runtime_options.get("sampling", {})
    provider_options = sampling.get("provider_options", {})
    if provider_options:
        # Only non-secret, persisted reasoning controls are supported here.
        controls = _closed_options(
            provider_options,
            allowed={"reasoning_effort", "extra_body"},
            required=set(),
            where="robotics sampling.provider_options",
        )
        if controls.get("reasoning_effort") not in {None, "low", "medium", "high", "xhigh"}:
            raise ConfigError("robotics reasoning_effort is invalid")
        extra = _closed_options(
            controls.get("extra_body", {}),
            allowed={"chat_template_kwargs"},
            required=set(),
            where="robotics sampling.provider_options.extra_body",
        )
        template = _closed_options(
            extra.get("chat_template_kwargs", {}),
            allowed={"enable_thinking"},
            required=set(),
            where="robotics sampling.provider_options.extra_body.chat_template_kwargs",
        )
        if "enable_thinking" in template and type(template["enable_thinking"]) is not bool:
            raise ConfigError("enable_thinking must be a boolean")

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
            "locate_policy",
            "prompt_layers",
        },
        required={"max_turns"},
        where="driver.options",
    )
    _positive_int(options["max_turns"], "driver.options.max_turns")
    maximum, tool_timeout = _agent_limits(options)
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
    prompt_layers = None
    if "prompt_layers" in options:
        from alphaapollo.domains.robotics.prompt_layers import (
            check_skill_grant,
            enabled,
            normalize,
            system_prompt,
        )

        try:
            prompt_layers = normalize(options["prompt_layers"])
            check_skill_grant(prompt_layers, capabilities.tool_ids)
        except (ValueError, TypeError) as exc:
            raise ConfigError(str(exc)) from exc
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
    elif "read_robotics_skill" in capabilities.tool_ids:
        raise ConfigError("read_robotics_skill requires opt-in L4")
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


def _fake_evaluation_method_spec(resource: ResourceConfig) -> tuple[str, object]:
    """Parse and validate the fake method once at the composition boundary."""

    from alphaapollo.domains.robotics.planning import DriverDecision
    from alphaapollo.domains.robotics.runtime import RobotAction

    options = _closed_options(
        _thaw_json(resource.options),
        allowed={"actions", "stop_reason", "usage", "identity"},
        required={"identity"},
        where="driver.options",
    )
    identity = _non_empty_string_value(options["identity"], "driver.options.identity")
    raw_actions = options.get("actions", ())
    if isinstance(raw_actions, (str, bytes)) or not isinstance(raw_actions, Sequence):
        raise ConfigError("driver.options.actions must be a sequence")
    try:
        actions = tuple(
            RobotAction(
                kind=_non_empty_string_value(
                    item.get("kind"), f"driver.options.actions[{index}].kind"
                ),
                arguments=item.get("arguments", {}),
                provenance=item.get("provenance", {"provider": "fake-driver"}),
            )
            for index, item in enumerate(raw_actions)
            if isinstance(item, Mapping)
        )
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"invalid driver.options.actions: {exc}") from exc
    if len(actions) != len(raw_actions):
        raise ConfigError("driver.options.actions entries must be mappings")
    try:
        decision = DriverDecision(
            actions=actions,
            stop_reason=options.get("stop_reason"),
            usage=options.get("usage", {}),
        )
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"invalid driver.options: {exc}") from exc
    return identity, decision


class _FakeEvaluationMethod:
    def __init__(self, decision: object) -> None:
        self._decision = decision

    def decide(self, _request: object) -> object:
        return self._decision

    def close(self) -> None:
        return None


def _build_fake_evaluation_method(
    resource: ResourceConfig,
) -> tuple[RoboticsEvaluationMethod | InteractiveRoboticsEvaluationMethod, Mapping[str, Any]]:
    fixture_identity, decision = _fake_evaluation_method_spec(resource)
    evaluation_method = _FakeEvaluationMethod(decision)
    decision_identity = {
        "actions": [action.to_dict() for action in decision.actions],
        "stop_reason": (None if decision.stop_reason is None else decision.stop_reason.value),
        "usage": dict(decision.usage),
    }
    return evaluation_method, {
        "driver": "fake",
        "fixture": fixture_identity,
        "decision_sha256": hashlib.sha256(
            json.dumps(
                decision_identity,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
    }


def _replay_method_spec(resource: ResourceConfig) -> object:
    """Load and verify the replay file once at the composition boundary."""

    from alphaapollo.domains.robotics.planning.methods.replay import load_replay_actions

    options = _closed_options(
        _thaw_json(resource.options),
        allowed={"actions", "actions_sha256"},
        required={"actions", "actions_sha256"},
        where="driver.options",
    )
    path = _non_empty_string_value(options["actions"], "driver.options.actions")
    if not Path(path).is_absolute():
        raise ConfigError("driver.options.actions must be an absolute path")
    digest = options["actions_sha256"]
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ConfigError("driver.options.actions_sha256 must be a SHA-256 digest")
    try:
        return load_replay_actions(path, expected_sha256=digest)
    except (OSError, ValueError, TypeError) as exc:
        raise ConfigError(f"invalid replay actions: {exc}") from exc


def _build_replay_evaluation_method(
    replay: object,
) -> tuple[InteractiveRoboticsEvaluationMethod, Mapping[str, Any]]:
    from alphaapollo.domains.robotics.planning.methods.replay import ReplayEvaluationMethod

    return ReplayEvaluationMethod(replay), {"driver": "replay", **replay.identity()}


def _probe_agent_runtime(spec: _AgentMethodSpec | None) -> tuple[bool, str | None]:
    """Resolve configured Pi identity before policy or simulator acquisition."""

    pi_configured_default = False
    pi_runner_version: str | None = None
    if spec is not None and spec.pi_configured_default:
        from alphaapollo.reasoning.agents.external.agents.pi import (
            probe_pi_cli_version,
            probe_pi_configured_default,
        )

        pi_configured_default = True
        try:
            pi_runner_version = probe_pi_cli_version()
            validate_location_free_identity(
                pi_runner_version,
                path="$.method.generation_backend.runner_version",
            )
            default_identity = probe_pi_configured_default()
            if default_identity.provider == "openai-codex":
                raise ValueError("Pi's configured default provider cannot be openai-codex")
        except (RuntimeError, ValueError) as exc:
            raise ConfigError(
                "external Pi robotics could not validate Pi's configured default"
            ) from exc
    return pi_configured_default, pi_runner_version


def _build_evaluation_method(
    config: RoboticsRunConfig,
    *,
    method_spec: _WorkflowMethodSpec | None,
    root: Path | None,
    workflow_replica_index: int | None,
    verifier_specs: Mapping[str, verifier_resources._AgentVerifierSpec | None],
    adapter: Any,
    load_artifact: Callable[..., bytes],
    owned: list[object],
    pi_configured_default: bool,
    pi_runner_version: str | None,
) -> tuple[RoboticsEvaluationMethod | InteractiveRoboticsEvaluationMethod, Mapping[str, Any]]:
    """Assemble a method using already validated configuration and live policy."""

    assert config.driver is not None
    if config.driver.type == "replay":
        return _build_replay_evaluation_method(method_spec)
    if config.driver.type == "direct":
        from alphaapollo.domains.robotics.planning import DirectEvaluationMethod

        return DirectEvaluationMethod(adapter), {"driver": "direct"}
    assert isinstance(method_spec, _WorkflowMethodSpec)
    return _build_robotics_workflow_method(
        config,
        spec=method_spec,
        root=root,
        workflow_replica_index=workflow_replica_index,
        verifier_specs=verifier_specs,
        adapter=adapter,
        load_artifact=load_artifact,
        owned=owned,
        pi_configured_default=pi_configured_default,
        pi_runner_version=pi_runner_version,
    )


def _checks_locate_service(toolset: str | None) -> bool:
    """Whether a run checks its single-view locate service (/health, identity, faults).

    The v1 family does; v0 single view calls its service as on earlier methods.
    """

    from alphaapollo.domains.robotics.tools import default_toolset

    return toolset in default_toolset.V1_FAMILY_TOOLSET_IDS


def _agent_method_identity(
    config: RoboticsRunConfig,
    *,
    spec: _AgentMethodSpec,
    pi_configured_default: bool,
    pi_runner_version: str | None,
    locate_service_identity: Mapping[str, str] | None = None,
    vla_service_identity: Mapping[str, Any] | None = None,
) -> Mapping[str, Any]:
    """Record method-affecting options without deployment locations or credentials.

    ``locate_service_identity`` is what a single-view locate service reported at
    ``/health`` (model, weight and code digests); it is required with the locate
    service of a v1 single-view toolset (v0 single view records none, as before).
    ``vla_service_identity`` is what a shared VLA service reported at run start
    (checkpoint digest, policy config, serving code); it is required with a vla_act
    toolset on a shared (external) deployment.
    """

    runtime_resource = spec.runtime
    runtime_options = _thaw_json(spec.runtime_spec.options)
    raw_runtime_options = _thaw_json(runtime_resource.options)
    raw_session = raw_runtime_options.get("session", {})
    sampling = runtime_options.get("sampling", {})
    if pi_configured_default:
        if pi_runner_version is None:
            raise RuntimeError("external Pi runner version was not resolved")
        session = _thaw_json(spec.runtime_spec.session_options)
        generation_identity: dict[str, Any] = {
            "type": "external",
            "agent": "pi",
            "runner": "pi",
            "runner_version": pi_runner_version,
            "identity_verified": False,
            "model_selection": "pi_configured_default",
            "requested_model_label": runtime_options["model"],
            "config": {
                "session_timeout_s": session["timeout_s"],
                "post_termination_grace_s": runtime_options["post_termination_grace_s"],
                "reasoning": "provider_default",
            },
        }
        image_history_messages = session["image_history_messages"]
        sampling_identity = {
            "temperature": None,
            "max_tokens": None,
            "top_p": None,
            "seed": None,
            "tool_choice": None,
            "reasoning": "provider_default",
        }
    elif runtime_resource.type == "external":
        session = _thaw_json(spec.runtime_spec.session_options)
        generation_identity = {
            "type": "external",
            "agent": runtime_options["agent"],
            "model": session["model"],
            "provider": session.get("provider"),
            "identity_verified": False,
            "model_selection": "explicit",
            "config": {
                "session_timeout_s": session["timeout_s"],
                "post_termination_grace_s": runtime_options["post_termination_grace_s"],
                "thinking": session.get("thinking"),
                "context_limit": session.get("context_limit"),
                "compaction": session.get("compaction"),
                "sandbox": session["sandbox"] if runtime_options["agent"] == "codex" else None,
                "session_config_sha256": hashlib.sha256(
                    json.dumps(raw_session, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest(),
            },
        }
        image_history_messages = session.get("image_history_messages")
        sampling_identity = {
            "temperature": None,
            "max_tokens": None,
            "top_p": None,
            "seed": None,
            "tool_choice": None,
            "reasoning": raw_session.get("thinking", "provider_default"),
        }
        if runtime_options["agent"] in ("pi", "codex_via_pi"):
            sampling_identity.update(session.get("sampling") or {})
        if runtime_options["agent"] == "codex_app_server":
            generation_identity["config"].update(
                sandbox=session["sandbox"],
                reasoning_effort=session["reasoning_effort"],
                max_continuations=session["max_continuations"],
                network_retries=session["network_retries"],
                prompt_role="developer",
                observation_history="episode_files_v1",
            )
            sampling_identity["reasoning"] = session["reasoning_effort"]
        if runtime_options["agent"] in ("claude_code", "agy"):
            sampling_identity["reasoning"] = session.get("effort") or "provider_default"
    else:
        generation_backend = spec.runtime_spec.backend
        assert generation_backend is not None
        generation_options = generation_backend.options
        if generation_backend.type == "openai_compatible":
            generation_identity = {
                "type": "openai_compatible",
                "model": runtime_options["model"],
                "identity_verified": False,
                "config": {
                    "max_retries": generation_options["max_retries"],
                    "transient_retries": generation_options.get("transient_retries", 0),
                    "timeout": generation_options["timeout"],
                    "return_token_ids": generation_options["return_token_ids"],
                    **(
                        {"context_limit": generation_options["context_limit"]}
                        if generation_options.get("context_limit") is not None
                        else {}
                    ),
                },
            }
        elif generation_backend.type == "codex_subscription":
            generation_identity = {
                "type": "codex_subscription",
                "model": runtime_options["model"],
                "identity_verified": False,
                "config": {
                    "timeout_s": generation_options["timeout_s"],
                    "max_retries": generation_options["max_retries"],
                    "max_concurrency": generation_options["max_concurrency"],
                    "reasoning_effort": generation_options["reasoning_effort"],
                },
            }
        elif generation_backend.type == "fake":
            generation_identity = {
                "type": "fake",
                "model": runtime_options["model"],
                "identity_verified": True,
                "config": {
                    "fixture_sha256": hashlib.sha256(
                        json.dumps(
                            raw_runtime_options["backend"].get("options", {}),
                            sort_keys=True,
                            separators=(",", ":"),
                        ).encode("utf-8")
                    ).hexdigest(),
                },
            }
        else:
            raise ConfigError(
                "robotics method identity does not support generation backend "
                f"{generation_backend.type!r}"
            )
        image_history_messages = runtime_options.get("image_history_messages")
        sampling_identity = {
            "temperature": sampling["temperature"],
            "max_tokens": sampling["max_tokens"],
            "top_p": sampling["top_p"],
            "seed": sampling["seed"],
            "tool_choice": sampling["tool_choice"],
            **(
                {"provider_options": _thaw_json(sampling["provider_options"])}
                if sampling.get("provider_options")
                else {}
            ),
        }
    if runtime_resource.type == "external":
        # Top-level Runtime behavior is not covered by the raw session digest.
        # Keep workspace locations and retention policy out of method identity.
        generation_identity["config"].update(
            concurrency=runtime_options["concurrency"],
            reuse_workspace=runtime_options["reuse_workspace"],
            reuse_session=runtime_options["reuse_session"],
            environment_mode=runtime_options["environment_mode"],
            tool_result_feedback=runtime_options["tool_result_feedback"],
        )
    method_identity = {
        "driver": "agent",
        "runtime_type": runtime_resource.type,
        "model": runtime_options["model"],
        "system_prompt_digest": hashlib.sha256(spec.system_prompt.encode("utf-8")).hexdigest(),
        "tools": list(spec.capabilities.tool_ids),
        "max_turns": spec.runtime_max_turns,
        "max_vla_actions": spec.max_vla_actions,
        "tool_timeout_s": spec.tool_timeout_s,
        "image_history_messages": image_history_messages,
        "sampling": sampling_identity,
        "generation_backend": generation_identity,
    }
    if spec.min_vla_actions is not None:
        method_identity["min_vla_actions"] = spec.min_vla_actions
    if spec.idle_fallback is not None:
        method_identity["idle_fallback"] = {
            "protocol": "public_idle_vla_handoff.v1",
            "max_idle_turns": spec.idle_fallback.max_idle_turns,
            "min_steps_per_turn": spec.idle_fallback.min_steps_per_turn,
        }
    if spec.vla_stall_policy is not None:
        method_identity["vla_stall_policy"] = {
            "protocol": "public_ee_no_motion.v1",
            "window_replans": spec.vla_stall_policy.window_replans,
            "min_ee_motion_m": spec.vla_stall_policy.min_ee_motion_m,
        }
    if config.evaluation_profile.benchmark == "robodojo":
        from alphaapollo.domains.robotics.robodojo_requirements import RETRIEVED

        method_identity["planner_task_text"] = {
            "source": "official_detailed_instruction",
            "fallback_snapshot": RETRIEVED,
        }
    if spec.action_feedback:
        method_identity["action_feedback"] = {"protocol": "public_action_feedback.v1"}
    if spec.prompt_layers is not None:
        from alphaapollo.domains.robotics.prompt_layers import identity

        method_identity["prompt_layers"] = identity(spec.prompt_layers)
    if spec.require_original_vla_instruction:
        method_identity["require_original_vla_instruction"] = True
        if config.evaluation_profile.benchmark == "robodojo":
            method_identity["vla_task_text"] = "native_short_instruction_diagnostic"
    if spec.act_motion_policies:
        method_identity["act_motion_policies"] = True
    if spec.vla_action_receipts:
        method_identity["vla_action_receipts"] = True
    if spec.public_time_budget:
        method_identity["public_time_budget"] = True
    method_identity.update(_grounded_grasp_identity(spec.capabilities.tool_ids))
    if spec.toolset is not None:
        from alphaapollo.domains.robotics.tools.default_toolset import toolset_identity

        method_identity["toolset"] = toolset_identity(
            spec.toolset,
            general_tools=bool(spec.capabilities.workspace_tool_ids),
            skills=spec.toolset_skills,
        )
    if spec.model_image_format is not None:
        # How the toolset's images reach the model: part of what the model sees.
        method_identity["model_image_format"] = spec.model_image_format
    if spec.locate_service is not None and _checks_locate_service(spec.toolset):
        # The model and code that answer single-view locate, not where they run.
        if locate_service_identity is None:
            raise ValueError("a locate service needs the identity its /health reported")
        method_identity["locate_service"] = dict(locate_service_identity)
    if spec.toolset is not None:
        from alphaapollo.domains.robotics.tools import default_toolset

        vla_direct_routing = (
            spec.physical_form_routing is not None
            and spec.physical_form_routing.mode == "vla_direct"
        )
        if spec.toolset in default_toolset.VLA_TOOLSET_IDS:
            # The toolset's own vla_act bound, and the policy that answers it.
            method_identity["max_vla_actions"] = default_toolset.VLA_MAX_ACTIONS
            method_identity["vla_service"] = _vla_service_identity(config, vla_service_identity)
        elif vla_direct_routing and (
            vla_service_identity is not None
            or config.deployment is not None
            or config.policy is not None
        ):
            method_identity["vla_service"] = _vla_service_identity(config, vla_service_identity)
        elif vla_service_identity is not None:
            raise ValueError("a VLA service identity is only recorded with a vla_act toolset")
    if spec.workflow_control is not None:
        method_identity["workflow_control"] = spec.workflow_control.identity()
    if spec.physical_form_routing is not None:
        method_identity["physical_form_routing"] = spec.physical_form_routing.identity()
    if spec.task_requirements:
        method_identity["task_requirements"] = {
            name: list(lines) for name, lines in spec.task_requirements.items()
        }
    if spec.vla_review:
        method_identity["control_protocol"] = {
            "name": "gpt6_vla_review_v1",
            "candidate_horizon": config.evaluation_profile.prediction_horizon,
            "max_vla_steps": 15,
            "max_correction_steps": 5,
            "candidate_reuse": False,
            "preview": (
                "controller_targets_or_mobile_commands"
                if config.evaluation_profile.benchmark == "robocasa"
                else "controller_targets"
            ),
        }
    if config.deployment is None and config.policy is None:
        method_identity["max_vla_actions"] = None
        if "control_arm" in spec.capabilities.tool_ids:
            method_identity["policy_mode"] = "gpt_direct"
    if spec.image_frame is not None:
        method_identity["image_frame"] = spec.image_frame
    if spec.workspace is not None:
        # What the agent can read and write changes the method. Locations
        # (archive, interpreter path) do not; the image ID pins the interpreter.
        # The interface digest changes whenever the README or a tool spec does.
        aids = spec.workspace.get("memory_aids", [])
        pi_tools = workspace_pi_tools(spec.workspace)
        shell_tools = workspace_shell_tools(spec.workspace)
        robot_cli = None
        if spec.workspace.get("robot_cli") is not None:
            from alphaapollo.domains.robotics.environment.robot_relay import module_identity

            robot_cli = module_identity(**spec.workspace["robot_cli"])
        method_identity["workspace"] = {
            "layout": "episode_workspace_v1",
            "image": spec.workspace["image"],
            "tools": list(spec.capabilities.workspace_tool_ids),
            "interface_sha256": workspace_interface_sha256(
                spec.capabilities.workspace_tool_ids,
                pi_tools,
                facts_guide="facts_guide" in aids,
                compaction="compaction_guide" in aids,
                **({} if shell_tools is None else {"shell": shell_tools}),
                **({} if robot_cli is None else {"robot_cli": robot_cli}),
            ),
        }
        if aids:
            # Absent when none is enabled, so earlier identities stay unchanged.
            method_identity["workspace"]["memory_aids"] = list(aids)
        if pi_tools is not None:
            method_identity["workspace"]["file_tools"] = {"kind": "pi", **pi_tools.identity()}
        if shell_tools is not None:
            # Absent without the shell, so earlier identities stay unchanged.
            method_identity["workspace"]["shell"] = shell_tools.identity()
        if robot_cli is not None:
            # Programs can act on the robot: a different method from the same tools.
            method_identity["workspace"]["robot_cli"] = robot_cli
        if spec.workspace.get("skills"):
            # The mounted skill files and injection mode are part of the method.
            from alphaapollo.domains.robotics.skills import skills_identity

            skills_opt = spec.workspace["skills"]
            method_identity["workspace"]["skills"] = (
                skills_identity()
                if skills_opt is True
                else skills_identity(
                    names=skills_opt.get("names"),
                    mode=skills_opt.get("mode", "pull"),
                )
            )
    if pi_configured_default:
        method_identity.update(
            agent="pi",
            runner="pi",
            model_selection="pi_configured_default",
            requested_model_label=runtime_options["model"],
            identity_verified=False,
            session_timeout_s=session["timeout_s"],
        )
    # Memory changes what the model is shown, so two runs differing only
    # in it are not the same method. The key is added only when memory
    # is configured: before this route could reach memory at all, the
    # absent representation was no key, and every memory-off identity
    # has to keep it.
    # Perception changes what the model can see, so two runs differing
    # only in which service answered are not the same method. Recorded
    # location- and credential-free: the endpoint says where the run
    # happened, not what it was.
    if spec.capabilities.locate_policy is not None:
        method_identity["locate_policy"] = asdict(spec.capabilities.locate_policy)
    perception = spec.capabilities.perception
    perception_identity = perception.identity() if perception is not None else None
    if perception_identity is not None:
        method_identity["perception"] = perception_identity
    memory_identity = _robotics_memory_identity(config.memory)
    if memory_identity is not None:
        method_identity["memory"] = memory_identity
    return method_identity


def _shared_vla_deployment(config: RoboticsRunConfig) -> Mapping[str, Any] | None:
    """The options of an operator-owned shared RoboDojo policy service, if one is used."""

    deployment = config.deployment
    if (
        deployment is None
        or deployment.type != "robodojo_native"
        or deployment.options.get("lifecycle") != "external"
    ):
        return None
    return deployment.options


def _vla_service_identity(
    config: RoboticsRunConfig, reported: Mapping[str, Any] | None
) -> Mapping[str, Any]:
    """The checkpoint and serving code behind vla_act, never where they run."""

    if _shared_vla_deployment(config) is not None:
        if reported is None:
            raise ValueError("a shared VLA service needs the identity it reported at run start")
        return {"lifecycle": "external", **reported}
    if reported is not None:
        raise ValueError("only a shared (external) VLA service reports an identity at run start")
    deployment = config.deployment
    if deployment is not None and deployment.type == "robodojo_native":
        # A run-owned service per episode: the adapter checks this digest at every start.
        return {
            "lifecycle": "managed",
            "checkpoint_sha256": deployment.options["checkpoint_sha256"],
        }
    source = deployment if deployment is not None else config.policy
    return {"lifecycle": "other", "type": None if source is None else source.type}


def _build_robotics_workflow_method(
    config: RoboticsRunConfig,
    *,
    spec: _WorkflowMethodSpec,
    root: Path | None = None,
    workflow_replica_index: int | None = None,
    verifier_specs: Mapping[str, verifier_resources._AgentVerifierSpec | None],
    adapter: Any,
    load_artifact: Callable[..., bytes],
    owned: list[object],
    pi_configured_default: bool = False,
    pi_runner_version: str | None = None,
) -> tuple[RoboticsEvaluationMethod | InteractiveRoboticsEvaluationMethod, Mapping[str, Any]]:
    """Compose configured roles around one shared, controller-owned episode."""

    from alphaapollo.domains.robotics.planning.methods.agentic import (
        AgentEpisodeSession,
        WorkflowEpisodeSession,
    )
    from alphaapollo.workflows.setup.robotics.workflow import RoboticsWorkflowMethod

    assert config.driver is not None
    profile = config.evaluation_profile
    assert profile is not None
    workflow = spec.workflow
    capabilities = spec.capabilities
    tool_ids = capabilities.tool_ids
    perception = capabilities.perception
    perception_provider = perception.build() if perception is not None else None
    if perception_provider is not None:
        owned.append(perception_provider)
    single_agent = spec.single_agent
    session_type = AgentEpisodeSession if single_agent is not None else WorkflowEpisodeSession
    memory = build_robotics_episode_memory(config, root=root)
    if memory is not None:
        owned.append(memory)
    locate_service_identity = None
    if (
        single_agent is not None
        and single_agent.locate_service is not None
        and _checks_locate_service(single_agent.toolset)
    ):
        from alphaapollo.domains.robotics.tools.default_toolset import SingleViewClient

        # Before any episode: a run against a dead or malformed service does not start.
        locate_service_identity = SingleViewClient(single_agent.locate_service).health()
    vla_service = vla_service_identity = None
    shared_vla = _shared_vla_deployment(config)
    vla_direct_routing = (
        single_agent is not None
        and single_agent.physical_form_routing is not None
        and single_agent.physical_form_routing.mode == "vla_direct"
    )
    if (
        single_agent is not None
        and single_agent.toolset is not None
        and shared_vla is not None
        and ("vla_act" in tool_ids or vla_direct_routing)
    ):
        from alphaapollo.domains.robotics.policy.serving.robodojo import shared_policy_identity

        # Before any episode: a run against a dead or different VLA service does not start.
        vla_service_identity = shared_policy_identity(
            port=shared_vla["port"], checkpoint_sha256=shared_vla["checkpoint_sha256"]
        )
        if "vla_act" in tool_ids:
            vla_service = {
                "port": shared_vla["port"],
                "checkpoint_sha256": shared_vla["checkpoint_sha256"],
                "identity": vla_service_identity,
            }
    session = session_type(
        adapter=adapter,
        load_artifact=load_artifact,
        # Stage prompts are authored only by Workflow roles. This root prompt
        # is retained only in the aggregate task/evidence projection.
        system_prompt=(
            single_agent.system_prompt if single_agent is not None else "Robotics Workflow episode"
        ),
        image_frame=(single_agent.image_frame or "upright") if single_agent else "upright",
        identify_regions=_region_identifier(single_agent),
        vla_review=single_agent.vla_review if single_agent else False,
        require_original_vla_instruction=(
            single_agent.require_original_vla_instruction if single_agent else False
        ),
        task_requirements=single_agent.task_requirements if single_agent else None,
        toolset=single_agent.toolset if single_agent else None,
        locate_service=single_agent.locate_service if single_agent else None,
        model_image_format=single_agent.model_image_format if single_agent else None,
        locate_service_identity=locate_service_identity,
        **({"vla_service": vla_service} if vla_service is not None else {}),
        action_feedback=single_agent.action_feedback if single_agent else False,
        act_motion_policies=single_agent.act_motion_policies if single_agent else False,
        vla_action_receipts=single_agent.vla_action_receipts if single_agent else False,
        min_vla_actions=single_agent.min_vla_actions if single_agent else None,
        idle_fallback=single_agent.idle_fallback if single_agent else None,
        vla_stall_policy=single_agent.vla_stall_policy if single_agent else None,
        public_time_budget=single_agent.public_time_budget if single_agent else False,
        prediction_horizon=profile.prediction_horizon,
        replan_steps=profile.replan_steps,
        max_vla_actions=spec.max_vla_actions,
        tool_timeout_s=spec.tool_timeout_s,
        runtime_max_turns=spec.max_turns,
        quarantine=None if adapter is None else adapter.quarantine,
        memory=memory,
        tool_ids=tool_ids,
        perception_provider=perception_provider,
        perception_capabilities=(None if perception is None else perception.capabilities),
        perception_provider_identity=(None if perception is None else perception.identity()),
        arm_names=capabilities.arm_names,
        **(
            {"workspace": single_agent.workspace}
            if single_agent is not None and single_agent.workspace is not None
            else {}
        ),
        locate_policy=capabilities.locate_policy,
        **({"prompt_layers": spec.prompt_layers} if spec.prompt_layers is not None else {}),
    )
    specs = {spec.tool_id: spec for spec in session.tool_specs()}
    pi_tools = workspace_pi_tools(single_agent.workspace if single_agent is not None else None)
    shell_tools = workspace_shell_tools(
        single_agent.workspace if single_agent is not None else None
    )
    specs.update(
        (workspace_spec.tool_id, workspace_spec)
        for workspace_spec in (
            *(EPISODE_SPECS if pi_tools is None else pi_tools.specs),
            *(() if shell_tools is None else shell_tools.specs),
        )
        if workspace_spec.tool_id in capabilities.workspace_tool_ids
    )
    environment_factory = session.environment_factory
    if single_agent is not None and (
        single_agent.workflow_control is not None or single_agent.physical_form_routing is not None
    ):
        wf_control_cfg = single_agent.workflow_control
        pf_routing_cfg = single_agent.physical_form_routing
        vla_available = (
            adapter is not None
            if (pf_routing_cfg is not None and pf_routing_cfg.mode == "vla_direct")
            else (adapter is not None or "vla_act" in tool_ids)
        )

        def _configured_environment_factory(task: Any) -> Any:
            env = session.environment_factory(task)
            robot = _unwrap_robot_environment(env)
            if robot is not None:
                if wf_control_cfg is not None:
                    robot.configure_workflow_control(wf_control_cfg)
                if pf_routing_cfg is not None:
                    robot.configure_physical_form_routing(
                        pf_routing_cfg, vla_available=vla_available
                    )
            return env

        environment_factory = _configured_environment_factory
    runtimes: dict[str, Any] = {}
    formats = verifier_resources._fake_verifier_formats(verifier_specs)
    runtime_identities: dict[str, Any] = {}
    for name, selected in sorted(spec.runtime_tools.items()):
        runtime, backend = runtime_resources._build_runtime(
            _with_conversation_header(
                spec.runtimes[name], single_agent.toolset if single_agent else None
            ),
            environment_factory=environment_factory,
            verifier_formats=formats.get(name, {}),
            tools=tuple(specs[tool].to_openai_tool() for tool in selected),
        )
        owned.extend((backend, runtime))
        runtimes[name] = runtime
        runtime_config = _thaw_json(config.runtimes[name].options)
        external = config.runtimes[name].type == "external"
        if not external:
            generation = runtime_config["backend"]
            public_options = dict(generation.get("options", {}))
            for location in ("api_key", "base_url"):
                public_options.pop(location, None)
            runtime_config["backend"]["options"] = public_options
        runtime_identities[name] = {
            "type": config.runtimes[name].type,
            "model": runtime_config["model"],
            "identity_verified": not external and generation["type"] == "fake",
            "config_sha256": _robotics_workflow_digest(runtime_config),
            "tools": list(selected),
            "max_turns": None if external else spec.runtimes[name].options["max_turns"],
        }
        if external:
            session_options = spec.runtimes[name].session_options
            assert session_options is not None
            runtime_identities[name].update(
                agent=runtime_config["agent"],
                sampling_controlled_by="external_agent",
                session_timeout_s=session_options.get("timeout_s"),
                post_termination_grace_s=spec.runtimes[name].options["post_termination_grace_s"],
            )
            if runtime_config["agent"] in ("pi", "codex_via_pi") and session_options.get(
                "sampling"
            ):
                runtime_identities[name]["sampling"] = _thaw_json(session_options["sampling"])
    workflow_method = RoboticsWorkflowMethod(
        workflow,
        session,
        runtimes,
        branch_index=workflow_replica_index,
        single_agent=single_agent is not None,
        physical_form_routing=(
            single_agent.physical_form_routing if single_agent is not None else None
        ),
    )
    verifiers: dict[str, object] = {}
    for name, verifier_spec in verifier_specs.items():
        if verifier_spec is not None:
            effective_role = workflow.get_role(verifier_spec.role.id)
            verifier_spec = replace(
                verifier_spec, config=replace(verifier_spec.config, tools=effective_role.tools)
            )
        resource = config.verifiers[name]
        verifier, dependencies = verifier_resources._build_verifier(
            robotics_verification.agent_resource(resource), verifier_spec, workflow_method.runtimes
        )
        owned.extend((*dependencies, verifier))
        if resource.options.get("stop_review", False):
            from alphaapollo.domains.robotics.planning.verification import RoboticsStopVerifier

            verifier = RoboticsStopVerifier(verifier, read_state=session.stop_review_state)
        verifiers[name] = verifier
    workflow_method.bind_verifiers(verifiers)
    if single_agent is not None:
        method_identity = dict(
            _agent_method_identity(
                config,
                spec=single_agent,
                pi_configured_default=pi_configured_default,
                pi_runner_version=pi_runner_version,
                locate_service_identity=locate_service_identity,
                vla_service_identity=vla_service_identity,
            )
        )
        method_identity.update(
            orchestration="workflow",
            workflow={
                "name": workflow.name,
                "config_sha256": _robotics_workflow_digest(_jsonable(workflow.config)),
            },
            turn_budget_unit="agent_turns",
        )
        return workflow_method, method_identity
    method_identity: dict[str, Any] = {
        "driver": "agent",
        "orchestration": "workflow",
        "workflow": {
            "name": workflow.name,
            "config_sha256": _robotics_workflow_digest(_jsonable(workflow.config)),
        },
        "runtimes": runtime_identities,
        "verifiers_sha256": _robotics_workflow_digest(_jsonable(config.verifiers)),
        "max_turns": spec.max_turns,
        "turn_budget_unit": "environment_turns",
        "max_vla_actions": spec.max_vla_actions,
        "tool_timeout_s": spec.tool_timeout_s,
        "tools": list(tool_ids),
        **_grounded_grasp_identity(tool_ids),
    }
    if capabilities.locate_policy is not None:
        method_identity["locate_policy"] = asdict(capabilities.locate_policy)
    if spec.prompt_layers is not None:
        from alphaapollo.domains.robotics.prompt_layers import identity

        method_identity["prompt_layers"] = identity(spec.prompt_layers)
    perception_identity = perception.identity() if perception is not None else None
    if perception_identity is not None:
        method_identity["perception"] = perception_identity
    memory_identity = _robotics_memory_identity(config.memory)
    if memory_identity is not None:
        method_identity["memory"] = memory_identity
    if workflow_replica_index is not None:
        method_identity["ensemble_replica_index"] = workflow_replica_index
    return workflow_method, method_identity


def _robotics_workflow_digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _robotics_memory_identity(memory: object) -> dict[str, Any] | None:
    """Return the behavior-relevant memory identity for the run manifest.

    ``None`` when memory is absent, so a memory-off method identity carries no
    memory key at all. Persistent backend configuration is reduced to a digest:
    it holds credentials and machine-local paths, and the manifest is published
    evidence, but two different stores are still two different identities.
    """

    if memory is None:
        return None
    if not isinstance(memory, MemoryConfig):
        raise ConfigError("run.memory must be a MemoryConfig")
    identity: dict[str, Any] = {
        "outcome_projection": "controller_v1",
        "adapter": memory.adapter,
        "mode": memory.mode,
        "profile": memory.profile,
        "top_k": memory.top_k,
        "cross_run": memory.cross_run,
        "persistent_backend": memory.persistent_backend,
    }
    if memory.persistent_config is not None:
        identity["persistent_config_digest"] = hashlib.sha256(
            json.dumps(_jsonable(memory.persistent_config), sort_keys=True).encode("utf-8")
        ).hexdigest()
    return identity


def _unwrap_robot_environment(env: Any) -> Any:
    """Locate the underlying ``RobotEnvironment`` inside finish/idle wrappers."""

    current = env
    for _ in range(6):
        if current is None:
            return None
        if hasattr(current, "configure_workflow_control"):
            return current
        current = getattr(current, "_environment", None)
    return None


def _region_identifier(single_agent):
    options = single_agent.region_identification if single_agent is not None else None
    if options is None:
        return None
    from alphaapollo.domains.robotics.environment.region_identity import RegionIdentifier

    return RegionIdentifier.from_options(options)
