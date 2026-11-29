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

"""Construction-time configuration and batch-entry validation for ExternalAgentRuntime."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.agents._external_agent_runtime.contracts import (
    FINAL_RESPONSE_MODES,
    ExternalAgentSession,
    _validate_environment_mode,
)
from alphaapollo.reasoning.agents.agent_runtime import AgentTask
from alphaapollo.records.trajectory.recorder import ensure_safe_environment_input


def validate_runtime_init_args(
    *,
    session_factory: Callable[[], ExternalAgentSession],
    agent: str,
    model: str,
    keep_workspaces: bool,
    candidate_file: str | None,
    reuse_workspace: bool,
    reuse_session: bool,
    concurrency: int,
    environment_factory: Callable[[AgentTask], Any] | None,
    tool_bridge_factory: Callable[[Path], Any] | None,
    environment_mode: str,
    post_termination_grace_s: float,
    workspace_prepare: Callable[[AgentTask, Path], None] | None,
    workspace_observe: Callable[[AgentTask, Path], None] | None,
) -> None:
    """Validate ExternalAgentRuntime constructor arguments before acquiring state."""

    if not callable(session_factory):
        raise TypeError("session_factory must be callable")
    if environment_factory is not None and not callable(environment_factory):
        raise TypeError("environment_factory must be callable when provided")
    if tool_bridge_factory is not None:
        if not callable(tool_bridge_factory):
            raise TypeError("tool_bridge_factory must be callable when provided")
        if not (
            (environment_factory is None and environment_mode == "tool_loop")
            or (environment_factory is not None and environment_mode == "final_response_with_tools")
        ):
            raise ValueError(
                "workspace tools require tool_loop without Environment or final_response_with_tools"
            )
    _validate_environment_mode(environment_mode)
    if environment_mode in FINAL_RESPONSE_MODES and environment_factory is None:
        raise ValueError(f"{environment_mode} requires environment_factory")
    if environment_mode == "final_response_with_tools" and tool_bridge_factory is None:
        raise ValueError("final_response_with_tools requires tool_bridge_factory")
    for name, value in (("agent", agent), ("model", model)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
    if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1:
        raise ValueError("concurrency must be at least one")
    if not isinstance(keep_workspaces, bool):
        raise TypeError("keep_workspaces must be a bool")
    if not isinstance(reuse_workspace, bool):
        raise TypeError("reuse_workspace must be a bool")
    if (
        isinstance(post_termination_grace_s, bool)
        or not isinstance(post_termination_grace_s, (int, float))
        or not 0 <= post_termination_grace_s <= threading.TIMEOUT_MAX
        or not math.isfinite(post_termination_grace_s)
    ):
        raise ValueError(
            "post_termination_grace_s must be a finite number between 0 and "
            f"{threading.TIMEOUT_MAX}"
        )
    if not isinstance(reuse_session, bool):
        raise TypeError("reuse_session must be a bool")
    if reuse_session and not reuse_workspace:
        raise ValueError("reuse_session requires reuse_workspace")
    for name, hook in (
        ("workspace_prepare", workspace_prepare),
        ("workspace_observe", workspace_observe),
    ):
        if hook is not None and not callable(hook):
            raise TypeError(f"{name} must be callable when provided")
    if candidate_file is not None:
        if (
            not isinstance(candidate_file, str)
            or not candidate_file.strip()
            or candidate_file in {".", ".."}
            or Path(candidate_file).name != candidate_file
        ):
            raise ValueError("candidate_file must be a filename inside the agent workspace")
        if environment_factory is not None:
            raise ValueError("candidate_file requires an external runtime without an Environment")


def validate_batch_tasks(
    tasks: Sequence[AgentTask],
    *,
    model: str,
    environment_factory: Callable[[AgentTask], Any] | None,
    environment_mode: str,
) -> tuple[AgentTask, ...]:
    """Validate batch inputs, model compatibility, tool mode, and input safety."""

    if isinstance(tasks, (str, bytes)) or not isinstance(tasks, Sequence):
        raise TypeError("tasks must be a sequence of AgentTask")
    materialized = tuple(tasks)
    if any(not isinstance(task, AgentTask) for task in materialized):
        raise TypeError("tasks must contain AgentTask records")
    identities = [task.task_id for task in materialized]
    if len(set(identities)) != len(identities):
        raise ValueError("tasks must have unique task_id values")
    if not materialized:
        return ()
    if environment_factory is None and any(task.task_payload for task in materialized):
        raise ValueError(
            "task_payload requires environment_factory; an external agent session "
            "must not receive Environment-only input"
        )
    for task in materialized:
        if task.model is not None and task.model != model:
            raise ValueError(
                f"task.model ({task.model!r}) conflicts with the configured "
                f"external runtime model ({model!r})"
            )
        if environment_mode in FINAL_RESPONSE_MODES:
            if environment_mode == "final_response" and task.tools:
                raise ValueError("final_response does not accept AlphaApollo task tools")
            if environment_mode == "final_response_with_tools" and not task.tools:
                raise ValueError("final_response_with_tools requires AlphaApollo task tools")
        # The same gate DefaultEnvironment applies before a model sees an
        # observation. An external process is further from us, not closer,
        # so evaluator-only material must not reach it either.
        ensure_safe_environment_input(
            {"system": task.system, "prompt": task.prompt, "metadata": dict(task.metadata)}
        )
    return materialized
