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

"Atomic per-step checkpoints for interrupted Workflow runs."

from __future__ import annotations

import os
import uuid
from pathlib import Path

from alphaapollo.reasoning.agents import AgentResult
from alphaapollo.records.persistence import (
    INCREMENTAL_STEP_SCHEMA_VERSION,
    _encode_json,
    _workflow_output_record,
    agent_trajectory_record,
)
from alphaapollo.records.workflow import StepResult
from alphaapollo.workflows.config import ConfigError


class IncrementalWorkflowRecorder:
    """Atomically retain each completed step before a later step can fail."""

    _PREFIX = "workflow-step-"
    _MARKER = ".alphaapollo-workflow-run"

    def __init__(self, directory: Path, *, resume: bool = False) -> None:
        if not isinstance(directory, Path):
            raise TypeError("directory must be a Path")
        if not isinstance(resume, bool):
            raise TypeError("resume must be a bool")
        if directory.exists():
            if not directory.is_dir():
                raise ConfigError(f"workflow output path is not a directory: {directory}")
            entries = tuple(directory.iterdir())
            if entries and not resume:
                raise ConfigError(
                    "workflow output directory already contains evidence; choose a new "
                    f"directory instead of overwriting {directory}"
                )
        else:
            directory.mkdir(parents=True)
            entries = ()
        marker = directory / self._MARKER
        if not resume:
            try:
                with marker.open("x", encoding="utf-8") as handle:
                    handle.write("1\n")
                    handle.flush()
                    os.fsync(handle.fileno())
            except FileExistsError as exc:
                raise ConfigError(
                    f"workflow output directory was claimed concurrently: {directory}"
                ) from exc
        elif not marker.exists():
            with marker.open("x", encoding="utf-8") as handle:
                handle.write("1\n")
                handle.flush()
                os.fsync(handle.fileno())
        self.directory = directory
        self._sequence = max(
            (
                number
                for path in entries
                if (number := self._checkpoint_number(path.name)) is not None
            ),
            default=0,
        )

    def record(self, step: StepResult) -> None:
        if not isinstance(step, StepResult):
            raise TypeError("step must be a StepResult")
        agent = step.output if isinstance(step.output, AgentResult) else step.output.agent_result
        payload = {
            "incremental_step_schema_version": INCREMENTAL_STEP_SCHEMA_VERSION,
            "sequence": self._sequence + 1,
            "step": {
                "input_id": step.input_id,
                "step_id": step.step_id,
                "role": step.role,
                "iteration": step.iteration,
                "branch_index": step.branch_index,
                "output": _workflow_output_record(step.output, True),
            },
            "agent_trajectory": None if agent is None else agent_trajectory_record(agent),
        }
        encoded = _encode_json(payload)
        sequence = self._sequence + 1
        path = self.directory / f"{self._PREFIX}{sequence:06d}.json"
        temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("x", encoding="utf-8") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        self._sequence = sequence

    @classmethod
    def _checkpoint_number(cls, name: str) -> int | None:
        if not name.startswith(cls._PREFIX) or not name.endswith(".json"):
            return None
        raw = name[len(cls._PREFIX) : -len(".json")]
        return int(raw) if raw.isdigit() else None


IncrementalWorkflowRecorder.__module__ = "alphaapollo.records.persistence"
