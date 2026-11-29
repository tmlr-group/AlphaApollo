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

"""Workspace path identity, allocation, and candidate file snapshotting."""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path

from alphaapollo.reasoning.agents.agent_runtime import AgentResult, AgentTask

_PI_REASONING_ONLY_ERROR_FLAGS = (
    "returncode",
    "partial_stream",
    "cleanup_incomplete",
    "provider_error",
    "extension_error",
    "extension_errors",
    "compaction_error",
    "identity_error",
    "missing_agent_settled",
)


def _safe_directory_name(task_id: str, index: int) -> str:
    cleaned = "".join(char if char.isalnum() or char in "-_" else "-" for char in task_id)
    return f"{index:04d}-{cleaned[:80] or 'task'}"


def _safe_path_component(value: str, *, limit: int) -> str:
    cleaned = "".join(char if char.isalnum() or char in "-_" else "-" for char in value)
    return cleaned[:limit].strip("-")


def workflow_workspace_path(
    root: Path | str,
    *,
    workflow_name: str,
    input_id: str,
    branch_index: int,
) -> Path:
    """Return the stable isolated workspace for one Workflow input branch."""

    for name, value in (("workflow_name", workflow_name), ("input_id", input_id)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
    if isinstance(branch_index, bool) or not isinstance(branch_index, int) or branch_index < 0:
        raise ValueError("branch_index must be a non-negative int")
    identity = f"{workflow_name}\0{input_id}\0{branch_index}"
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]
    readable = "-".join(
        part
        for part in (
            _safe_path_component(workflow_name, limit=32),
            _safe_path_component(input_id, limit=48),
            f"branch-{branch_index}",
        )
        if part
    )
    return Path(root) / f"{readable}-{digest}"


def _workflow_workspace_identity(task: AgentTask) -> tuple[str, str, int]:
    metadata = task.metadata
    workflow_name = metadata.get("workflow_name")
    input_id = metadata.get("workflow_input_id")
    branch_index = metadata.get("branch_index")
    if not isinstance(workflow_name, str) or not workflow_name.strip():
        raise ValueError(
            "reuse_workspace requires AgentTask.metadata.workflow_name to be a non-empty string"
        )
    if not isinstance(input_id, str) or not input_id.strip():
        raise ValueError(
            "reuse_workspace requires AgentTask.metadata.workflow_input_id to be a non-empty string"
        )
    if isinstance(branch_index, bool) or not isinstance(branch_index, int) or branch_index < 0:
        raise ValueError(
            "reuse_workspace requires AgentTask.metadata.branch_index to be a non-negative int"
        )
    return workflow_name, input_id, branch_index


def allocate_workspace_base(workspace_root: Path | None) -> tuple[Path, Callable[[], None]]:
    """Return a parent workspace directory and its cleanup callback."""

    if workspace_root is not None:
        workspace_root.mkdir(parents=True, exist_ok=True)
        return workspace_root, lambda: None
    temporary = tempfile.mkdtemp(prefix="alphaapollo-external-")
    return Path(temporary), lambda: shutil.rmtree(temporary, ignore_errors=True)


def prepare_ephemeral_workspaces(
    tasks: Sequence[AgentTask],
    *,
    base_factory: Callable[[], tuple[Path, Callable[[], None]]],
    keep_workspaces: bool,
) -> tuple[list[Path], Callable[[], None]]:
    """Create one fresh workspace directory per task with rollback on failure."""

    root, cleanup_root = base_factory()
    workspaces: list[Path] = []
    try:
        for index, task in enumerate(tasks):
            prefix = f"{_safe_directory_name(task.task_id, index)}-"
            workspaces.append(Path(tempfile.mkdtemp(prefix=prefix, dir=root)))
    except BaseException:
        for workspace in workspaces:
            shutil.rmtree(workspace, ignore_errors=True)
        cleanup_root()
        raise

    def cleanup() -> None:
        if keep_workspaces:
            return
        for workspace in workspaces:
            shutil.rmtree(workspace, ignore_errors=True)
        cleanup_root()

    return workspaces, cleanup


def snapshot_candidate_file(
    result: AgentResult,
    workspace: Path,
    *,
    candidate_file: str,
    allow_reasoning_only: bool = False,
) -> AgentResult:
    """Freeze the submitted file before workspace cleanup or the next revision.

    Agent turns retain the actual reply. Only the candidate consumed by the
    workflow becomes file contents; no reply/file agreement is required.
    """

    path = workspace / candidate_file
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
        raise ValueError(
            f"candidate file {candidate_file!r} could not be opened as a regular file"
        ) from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"candidate file {candidate_file!r} must be a regular file")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            content = stream.read()
    finally:
        os.close(fd)
    source = content.decode("utf-8")
    if not source.strip():
        raise ValueError(f"candidate file {candidate_file!r} is empty")
    metadata = dict(result.metadata)
    termination_reason = result.termination_reason
    external = metadata.get("external", {})
    turn_budget = external.get("turn_budget", {}) if isinstance(external, Mapping) else {}
    if (
        allow_reasoning_only
        and termination_reason == "external_error"
        and isinstance(external, Mapping)
        and external.get("agent") == "pi"
        and external.get("settled_reasoning_only") is True
        and not any(external.get(flag) for flag in _PI_REASONING_ONLY_ERROR_FLAGS)
        and isinstance(turn_budget, Mapping)
        and not turn_budget.get("stopped")
    ):
        termination_reason = "workspace_submission"
        metadata["workspace_submission_reason"] = "pi_settled_reasoning_only"
    return replace(
        result,
        final_text=source,
        termination_reason=termination_reason,
        metadata={
            **metadata,
            "candidate_artifact": {
                "path": candidate_file,
                "sha256": hashlib.sha256(content).hexdigest(),
            },
        },
    )
