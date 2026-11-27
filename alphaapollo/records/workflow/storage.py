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

"""Durable Workflow records and historical run read-back."""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from alphaapollo.reasoning.agents import AgentResult
from alphaapollo.reasoning.agents.evidence import (
    agent_trajectory_record as _runtime_agent_trajectory_record,
)
from alphaapollo.reasoning.agents.evidence import json_mapping as _json_mapping
from alphaapollo.reasoning.agents.evidence import json_value as _json_value
from alphaapollo.reasoning.verification import VerificationResult
from alphaapollo.records.trajectory.metrics import (
    METRICS_EVIDENCE_COMPLETE,
    METRICS_EVIDENCE_PARTIAL,
    METRICS_EVIDENCE_UNAVAILABLE,
    TrajectoryEvidenceError,
    materialize_trajectory_metrics,
    refresh_trajectory_metrics,
)
from alphaapollo.records.workflow.models import StepResult, WorkflowResult
from alphaapollo.records.workflow.summary import (
    RESULT_SCHEMA_VERSION,
    RunRecord,
)
from alphaapollo.workflows.config import RunConfig

if TYPE_CHECKING:
    from alphaapollo.workflows.data import Cell


def _record_payload(
    record: RunRecord,
    *,
    identity_digest: str,
    fingerprint: str,
) -> dict[str, Any]:
    return {
        **record.to_json(),
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "config_digest": identity_digest,
        "problem_fingerprint": fingerprint,
    }


def _write_result(
    path: Path,
    record: RunRecord,
    cell: Cell,
    expected_digest: str,
    fingerprint: str,
    *,
    error: str | None,
) -> None:
    payload = _record_payload(record, identity_digest=expected_digest, fingerprint=fingerprint)
    payload["gold_answer"] = cell.problem.gold_answer
    if error is not None:
        payload["error"] = error
    trajectory = Path(record.trajectory_location)
    if record.metrics_evidence_status == METRICS_EVIDENCE_UNAVAILABLE:
        payload["metrics_evidence_status"] = METRICS_EVIDENCE_UNAVAILABLE
    else:
        try:
            payload = materialize_trajectory_metrics(
                payload,
                trajectory,
                status=record.metrics_evidence_status,
            )
        except TrajectoryEvidenceError as exc:
            if error is None:
                raise
            payload["metrics_evidence_status"] = METRICS_EVIDENCE_UNAVAILABLE
            payload["metrics_evidence_error"] = str(exc)
    _write_json(path, payload)


def _write_json(path: Path, payload: Mapping[str, Any], *, indent: int | None = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(
                payload,
                indent=indent,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":") if indent is None else None,
            ),
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _record_schema_compatible(data: Mapping[str, Any]) -> bool:
    version = data.get("result_schema_version")
    if type(version) is not int:
        return False
    if version == RESULT_SCHEMA_VERSION:
        return True
    # Historical v4-v7 ordinary measurements remain readable. Main's v5 also
    # carries verification evidence; the reader retains it when present.
    return (
        version in {4, 5, 6, 7}
        and data.get("evaluation") is None
        and data.get("condition") != "robotics_evaluation"
        and data.get("evaluator_identity") is None
    )


def _load_record(
    path: Path,
    cell: Cell,
    expected_digest: str,
    fingerprint: str,
    traj_path: Path,
    expected_plan_mode: str | None = None,
) -> RunRecord | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, Mapping):
        return None
    if data.get("evaluation") is not None or data.get("condition") == "robotics_evaluation":
        return None  # Robotics must go through the Episode evidence reader.
    if data.get("problem_id") != cell.problem.id:
        return None
    if data.get("problem_index") != cell.problem_index:
        return None
    if data.get("config_digest") != expected_digest:
        return None
    if data.get("problem_fingerprint") != fingerprint:
        return None
    if data.get("plan_mode") != expected_plan_mode:
        return None
    if data.get("termination_reason") == "error":
        return None
    if not _record_schema_compatible(data):
        return None
    evidence_status = data.get("metrics_evidence_status")
    if evidence_status not in {None, METRICS_EVIDENCE_COMPLETE}:
        return None
    try:
        data, refreshed = refresh_trajectory_metrics(data, traj_path)
    except TrajectoryEvidenceError:
        return None
    if evidence_status is None:
        data["metrics_evidence_status"] = (
            METRICS_EVIDENCE_PARTIAL
            if data.get("metrics_evidence_gaps")
            else METRICS_EVIDENCE_COMPLETE
        )
        refreshed = True
    if data.get("metrics_evidence_status") != METRICS_EVIDENCE_COMPLETE:
        return None
    if refreshed:
        _write_json(path, data)
    try:
        return _run_record_from_data(data, resumed=True)
    except (KeyError, TypeError, ValueError):
        return None


def _run_record_from_data(data: Mapping[str, Any], *, resumed: bool) -> RunRecord:
    return RunRecord(
        problem_id=data["problem_id"],
        problem_index=data["problem_index"],
        condition=data["condition"],
        seed=data["seed"],
        final_answer=data["final_answer"],
        correct=data["correct"],
        verdict=data["verdict"],
        certified=data.get("certified", False),
        verification=data.get("verification"),
        rounds=data["rounds"],
        unreadable_verifier_outputs=data["unreadable_verifier_outputs"],
        repeated_steps=data["repeated_steps"],
        termination_reason=data["termination_reason"],
        output_truncated=data["output_truncated"],
        solver_tool_calls=data["solver_tool_calls"],
        verifier_tool_calls=data["verifier_tool_calls"],
        solver_tool_failures=data["solver_tool_failures"],
        verifier_tool_failures=data["verifier_tool_failures"],
        solver_python_tool_failures=data["solver_python_tool_failures"],
        verifier_python_tool_failures=data["verifier_python_tool_failures"],
        solver_python_tool_repairs=data["solver_python_tool_repairs"],
        verifier_python_tool_repairs=data["verifier_python_tool_repairs"],
        prompt_tokens=data["prompt_tokens"],
        completion_tokens=data["completion_tokens"],
        wall_seconds=data["wall_seconds"],
        trajectory_location=data["trajectory_location"],
        resumed=resumed,
        plan_mode=data.get("plan_mode"),
        n_branches=data.get("n_branches"),
        vote=data.get("vote"),
        retries_exhausted=(
            tuple(data["retries_exhausted"]) if data.get("retries_exhausted") else None
        ),
        metrics_evidence_status=data.get("metrics_evidence_status", METRICS_EVIDENCE_COMPLETE),
        metrics_evidence_gaps=tuple(data.get("metrics_evidence_gaps", ())),
    )


def load_run_record(
    path: Path,
    *,
    problem_id: str,
    identity_digest: str,
    fingerprint: str,
) -> RunRecord | None:
    """Read an ordinary historical result without importing Robotics schemas."""
    try:
        data = json.loads(path.read_bytes())
        if not isinstance(data, Mapping) or not _record_schema_compatible(data):
            return None
        if data.get("evaluation") is not None or data.get("condition") == "robotics_evaluation":
            return None
        if (
            data.get("problem_id") != problem_id
            or data.get("config_digest") != identity_digest
            or data.get("problem_fingerprint") != fingerprint
        ):
            return None
        return _run_record_from_data(data, resumed=True)
    except (OSError, ValueError, TypeError, KeyError):
        return None


WORKFLOW_RESULT_SCHEMA_VERSION = 1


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
    encoder = agent_trajectory_record if trajectory_encoder is None else trajectory_encoder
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
                step.output if isinstance(step.output, AgentResult) else step.output.agent_result
            )
            if agent_result is not None and agent_result.task_id not in seen:
                seen.add(agent_result.task_id)
                ordered.append(agent_result)
    return ordered


def agent_trajectory_record(result: AgentResult) -> dict[str, Any]:
    """Return the canonical durable projection for one Agent trajectory."""

    return _runtime_agent_trajectory_record(result)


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
