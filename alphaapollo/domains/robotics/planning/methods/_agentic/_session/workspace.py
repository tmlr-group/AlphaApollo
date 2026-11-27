# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.


"""Per-episode Podman workspace, skill kit, and robot relay staging."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def build_episode_workspace(options: Mapping[str, Any] | None) -> dict[str, Any]:
    """Build one episode's own workspace; it is never shared between episodes."""

    if options is None:
        return {}

    from alphaapollo.tool_execution.tools.episode_workspace import (
        PodmanEpisodeWorkspaceExecutor,
        compaction_guide,
        workspace_readme,
    )
    from alphaapollo.tool_execution.tools.pi_file_tools import PiFileTools
    from alphaapollo.tool_execution.tools.pi_shell_tools import PiShellTools, ShellOptions

    aids = set(options.get("memory_aids", ()))
    pi_tools = (
        PiFileTools(options["node"], options["pi_package"])
        if options.get("file_tools") == "pi"
        else None
    )
    # Validated options: with the robot module, shell.robot_timeout_s is
    # robot_cli.bash_timeout_s (one value for the relay and the command limit).
    shell = (
        PiShellTools(pi_tools, ShellOptions(**options["shell"]))
        if options.get("shell") is not None
        else None
    )
    robot_cli = options.get("robot_cli")
    readme = workspace_readme(
        facts_guide="facts_guide" in aids,
        shell=shell,
        robot_cli=robot_cli is not None,
        robot_stop=bool(robot_cli and robot_cli.get("stop_after_failure")),
    )
    kit = Path(tempfile.mkdtemp(prefix="apollo-robokit-"))
    try:
        (kit / "robokit").mkdir()
        (kit / "robokit/README.md").write_text(readme, encoding="utf-8")
        files = {"robokit/README.md": readme}
        skills_opt = options.get("skills")
        if skills_opt:
            # Read-only at /workspace/skills, like the README beside it.
            from alphaapollo.domains.robotics.skills import skill_files

            selected_files = (
                skill_files() if skills_opt is True else skill_files(names=skills_opt.get("names"))
            )
            for name, text in selected_files.items():
                (kit / name).parent.mkdir(parents=True, exist_ok=True)
                (kit / name).write_text(text, encoding="utf-8")
                files[name] = text
        # The executor keeps the registered text; the directory is not needed after.
        workspace = PodmanEpisodeWorkspaceExecutor(
            str(kit),
            {name: hashlib.sha256(text.encode()).hexdigest() for name, text in files.items()},
            image=options["image"],
            python_executable=options.get("python", "/usr/local/bin/python"),
            timeout_s=options.get("timeout_s", 20),
            keep_key_frames="protect_key_frames" in aids,
            pi_tools=pi_tools,
            shell=shell,
        )
        if robot_cli is not None:
            # Programs run by the container bash reach the robot through this relay.
            from alphaapollo.domains.robotics.environment.robot_relay import RobotRelay

            workspace.attach_robot(RobotRelay(**robot_cli))
    finally:
        shutil.rmtree(kit)
    return {
        "workspace": workspace,
        "workspace_archive_dir": options.get("archive_dir"),
        "workspace_image_pointers": "image_pointers" in aids,
        "workspace_compaction_guide": (
            compaction_guide(facts_guide="facts_guide" in aids)
            if "compaction_guide" in aids
            else None
        ),
    }
