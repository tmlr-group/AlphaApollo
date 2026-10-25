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

"""Durable Workflow result and step-checkpoint persistence.

The persistence owner is deliberately small: it turns validated in-memory
records into the existing ``workflow_results`` and ``trajectories`` wire
shapes, and atomically records completed steps for recovery.  Input loading,
cell expansion, and trajectory projection remain in :mod:`data`; the public
``data.persist_results`` and ``data.IncrementalWorkflowRecorder`` names are
compatibility facades to this module.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.runtime import AgentResult
from alphaapollo.reasoning.runtime.evidence import (
    agent_trajectory_record as _runtime_agent_trajectory_record,
)
from alphaapollo.reasoning.runtime.evidence import json_mapping as _json_mapping
from alphaapollo.reasoning.runtime.evidence import json_value as _json_value
from alphaapollo.reasoning.verification import VerificationResult
from alphaapollo.workflows.config import ConfigError, RunConfig
from alphaapollo.workflows.records import StepResult, WorkflowResult

__all__ = [
    "IncrementalWorkflowRecorder",
    "agent_trajectory_record",
    "persist_results",
    "workflow_result_record",
]

WORKFLOW_RESULT_SCHEMA_VERSION = 1
INCREMENTAL_STEP_SCHEMA_VERSION = 1


def persist_results(
    config: RunConfig,
    results: Sequence[WorkflowResult],
    *,
    result_encoder: Any | None = None,
    trajectory_encoder: Any | None = None,
) -> None:
    """Write the stable orchestration index and canonical trajectories."""

    result_encoder = workflow_result_record if result_encoder is None else result_encoder
    result_records = [result_encoder(result) for result in results]
    encoder = _agent_trajectory_record if trajectory_encoder is None else trajectory_encoder
    trajectories = [encoder(result) for result in _trajectory_results(results)]
    if config.output.format == "jsonl":
        result_name = "workflow_results.jsonl"
        result_payload = _encode_jsonl(result_records)
    else:
        result_name = "workflow_results.json"
        result_payload = _encode_json(result_records)
    trajectory_payload = _encode_jsonl(trajectories)

    directory = config.output.directory
    directory.mkdir(parents=True, exist_ok=True)
    (directory / result_name).write_text(result_payload, encoding="utf-8")
    (directory / "trajectories.jsonl").write_text(trajectory_payload, encoding="utf-8")


def workflow_result_record(result: WorkflowResult) -> dict[str, Any]:
    """Project one in-process result onto the stable orchestration file shape."""

    return {
        "workflow_result_schema_version": WORKFLOW_RESULT_SCHEMA_VERSION,
        "input_id": result.input_id,
        "workflow_name": result.workflow_name,
        "status": result.status,
        "selected_step_id": result.selected_step_id,
        "selected_branch_index": result.selected_branch_index,
        "trajectory_refs": list(result.trajectory_refs),
        "output": None if result.output is None else _workflow_output_record(result.output, True),
        "steps": [_step_result_record(step) for step in result.steps],
    }


def _step_result_record(step: StepResult) -> dict[str, Any]:
    return {
        "input_id": step.input_id,
        "step_id": step.step_id,
        "role": step.role,
        "iteration": step.iteration,
        "branch_index": step.branch_index,
        "output": _workflow_output_record(step.output, False),
    }


def _workflow_output_record(
    output: AgentResult | VerificationResult,
    include_payload: bool,
) -> dict[str, Any]:
    if isinstance(output, AgentResult):
        record: dict[str, Any] = {
            "kind": "agent",
            "task_id": output.task_id,
            "trajectory_ref": output.task_id,
            "termination_reason": output.termination_reason,
        }
        if include_payload:
            record.update(
                {
                    "final_text": output.final_text,
                    "metadata": _json_mapping(output.metadata, where="AgentResult.metadata"),
                }
            )
        return record
    agent_ref = output.agent_result.task_id if output.agent_result is not None else None
    record = {
        "kind": "verification",
        "request_id": output.request_id,
        "verdict": output.verdict,
        "candidate_ref": output.candidate_ref,
        "candidate_sha256": output.candidate_sha256,
        "agent_trajectory_ref": agent_ref,
        "trust_level": output.trust_level,
        "false_positive_risk": output.false_positive_risk,
        "witness": _witness_record(output.witness),
        "certified": output.certified,
    }
    if include_payload:
        record.update(
            {
                "candidate": output.candidate,
                "feedback": output.feedback,
                "details": _json_mapping(output.details, where="VerificationResult.details"),
            }
        )
    return record


def _trajectory_results(results: Sequence[WorkflowResult]) -> list[AgentResult]:
    ordered: list[AgentResult] = []
    seen: set[str] = set()
    for workflow_result in results:
        for step in workflow_result.steps:
            agent_result = (
                step.output
                if isinstance(step.output, AgentResult)
                else step.output.agent_result
            )
            if agent_result is not None and agent_result.task_id not in seen:
                seen.add(agent_result.task_id)
                ordered.append(agent_result)
    return ordered


def agent_trajectory_record(result: AgentResult) -> dict[str, Any]:
    """Return the canonical durable projection for one Agent trajectory."""

    return _runtime_agent_trajectory_record(result)


def _agent_trajectory_record(result: AgentResult) -> dict[str, Any]:
    return agent_trajectory_record(result)


def _witness_record(witness: object | None) -> Any:
    if witness is None or isinstance(witness, (str, int, float, bool, Mapping, list, tuple)):
        return _json_value(witness)
    reference = getattr(witness, "reference", witness)
    reference_fields = {
        name: _json_value(getattr(reference, name, None))
        for name in (
            "id",
            "location",
            "version",
            "hash",
            "type",
            "created_by",
            "contamination_flags",
        )
    }
    if reference_fields["id"] is None:
        raise TypeError(f"cannot persist witness of type {type(witness).__name__}")
    return {
        "request_sha256": _json_value(getattr(witness, "request_sha256", None)),
        "checker_id": _json_value(getattr(witness, "checker_id", None)),
        "checker_version": _json_value(getattr(witness, "checker_version", None)),
        "reference": reference_fields,
    }


def _encode_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def _encode_jsonl(values: Sequence[object]) -> str:
    lines = [
        json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) for value in values
    ]
    return "\n".join(lines) + ("\n" if lines else "")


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
            "agent_trajectory": None if agent is None else _agent_trajectory_record(agent),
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
