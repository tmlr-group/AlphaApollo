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

"""Validate and construct opt-in episode workspace, shell, skills, and robot CLI options."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from alphaapollo.tool_execution.tools.episode_workspace import (
    interface_sha256 as workspace_interface_sha256,
)
from alphaapollo.tool_execution.tools.pi_file_tools import PiFileTools
from alphaapollo.tool_execution.tools.pi_shell_tools import (
    SHELL_TOOL_IDS,
    PiShellTools,
    ShellOptions,
)
from alphaapollo.workflows.config import ConfigError, ResourceConfig, _closed_options
from alphaapollo.workflows.setup.robotics._methods.specs import (
    _AgentMethodSpec,
    _facade_override,
    _mapping_enabled,
    _require_bool,
)

# Opt-in in-episode memory aids, each switchable for ablations:
# image_pointers names the workspace copy of each new observation's frames;
# protect_key_frames removes the initial and note-cited frames last;
# facts_guide adds the same note-taking guide to the README for every task.
# compaction_guide summarizes a compaction as one episode, with a fixed robot focus.
WORKSPACE_MEMORY_AIDS = ("image_pointers", "protect_key_frames", "facts_guide", "compaction_guide")

# Skills are programs: they need the container shell to run and the robot entry to act.
WORKSPACE_SKILLS_REQUIRE = ("shell", "robot_cli")
WORKSPACE_SKILLS_MODES = ("pull", "inline")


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
    resolved: dict[str, Any] = {"image": image, "python": python, "timeout_s": timeout}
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
        pi_file_tools_cls = _facade_override("PiFileTools", PiFileTools)
        try:
            pi_file_tools_cls(options.get("node"), options.get("pi_package"))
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
    enabled = _require_bool(options["enabled"], f"{where}.enabled")
    limits = {key: item for key, item in options.items() if key != "enabled"}
    try:
        resolved = asdict(ShellOptions(**limits))
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{where}: {str(exc).removeprefix('shell.')}") from exc
    if not enabled:
        return None
    if file_tools != "pi":
        raise ConfigError(f"{where} requires driver.options.workspace.file_tools: pi")
    return resolved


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
    enabled = _require_bool(skills.get("enabled", False), "driver.options.workspace.skills.enabled")
    mode = skills.get("mode", "pull")
    if not isinstance(mode, str) or mode not in WORKSPACE_SKILLS_MODES:
        raise ConfigError(
            f"driver.options.workspace.skills.mode must be one of {list(WORKSPACE_SKILLS_MODES)}"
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
        if not _mapping_enabled(options, name):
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
    enabled = _require_bool(options["enabled"], f"{where}.enabled")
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
    stop_after_failure = _require_bool(
        options.get("stop_after_failure", False), f"{where}.stop_after_failure"
    )
    if not enabled:
        return None  # Off is the same method as leaving the option out.
    if not _mapping_enabled(workspace, "shell"):
        raise ConfigError(f"{where} requires driver.options.workspace.shell.enabled")
    resolved: dict[str, Any] = {"bash_timeout_s": timeout, "max_actions_per_call": actions}
    if stop_after_failure:
        # Absent when off, so earlier configurations resolve (and hash) exactly as before.
        resolved["stop_after_failure"] = True
    return resolved


def workspace_pi_tools(workspace: Mapping[str, Any] | None) -> PiFileTools | None:
    """The Pi file tools a validated workspace option selects, if any."""

    if workspace is None or workspace.get("file_tools") != "pi":
        return None
    pi_file_tools_cls = _facade_override("PiFileTools", PiFileTools)
    return pi_file_tools_cls(workspace["node"], workspace["pi_package"])


def workspace_shell_tools(workspace: Mapping[str, Any] | None) -> PiShellTools | None:
    """Pi's bash and edit, when a validated workspace option enables the shell."""

    pi_tools = workspace_pi_tools(workspace)
    if pi_tools is None or workspace.get("shell") is None:
        return None
    return PiShellTools(pi_tools, ShellOptions(**workspace["shell"]))


def _toolset_skills(workspace: Mapping[str, Any] | None) -> tuple[Any, ...] | None:
    """Skills passed to ``default_toolset.system_prompt`` for a validated workspace."""

    if workspace is None or not workspace.get("skills"):
        return None
    skills_opt = workspace["skills"]
    mode = "pull" if skills_opt is True else skills_opt.get("mode", "pull")
    names = None if skills_opt is True else skills_opt.get("names")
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
    if skills_opt is True:
        entries = discover_skills()
    else:
        try:
            entries = discover_skills(names=names)
        except ValueError as exc:
            raise ConfigError(f"driver.options.workspace.skills: {exc}") from exc
    return tuple((str(name), str(description)) for name, description in entries)


def _workspace_identity(spec: _AgentMethodSpec) -> dict[str, Any]:
    """Project the method-affecting episode workspace identity without host locations."""

    # What the agent can read and write changes the method. Locations
    # (archive, interpreter path) do not; the image ID pins the interpreter.
    # The interface digest changes whenever the README or a tool spec does.
    assert spec.workspace is not None
    aids = spec.workspace.get("memory_aids", [])
    pi_tools = workspace_pi_tools(spec.workspace)
    shell_tools = workspace_shell_tools(spec.workspace)
    robot_cli = None
    if spec.workspace.get("robot_cli") is not None:
        from alphaapollo.domains.robotics.environment.robot_relay import module_identity

        robot_cli = module_identity(**spec.workspace["robot_cli"])
    interface_digest = _facade_override("workspace_interface_sha256", workspace_interface_sha256)
    workspace_id: dict[str, Any] = {
        "layout": "episode_workspace_v1",
        "image": spec.workspace["image"],
        "tools": list(spec.capabilities.workspace_tool_ids),
        "interface_sha256": interface_digest(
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
        workspace_id["memory_aids"] = list(aids)
    if pi_tools is not None:
        workspace_id["file_tools"] = {"kind": "pi", **pi_tools.identity()}
    if shell_tools is not None:
        # Absent without the shell, so earlier identities stay unchanged.
        workspace_id["shell"] = shell_tools.identity()
    if robot_cli is not None:
        # Programs can act on the robot: a different method from the same tools.
        workspace_id["robot_cli"] = robot_cli
    if spec.workspace.get("skills"):
        # The mounted skill files and injection mode are part of the method.
        from alphaapollo.domains.robotics.skills import skills_identity

        skills_opt = spec.workspace["skills"]
        workspace_id["skills"] = (
            skills_identity()
            if skills_opt is True
            else skills_identity(
                names=skills_opt.get("names"),
                mode=skills_opt.get("mode", "pull"),
            )
        )
    return workspace_id
