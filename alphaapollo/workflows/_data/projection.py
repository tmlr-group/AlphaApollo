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

"""Trajectory evidence projection from live WorkflowResults and incremental checkpoints."""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.agents import AgentResult
from alphaapollo.reasoning.agents.evidence import PartialAgentEvidence, wire_generation_tool_call
from alphaapollo.reasoning.verification import VerificationResult
from alphaapollo.records.trajectory.events import (
    TRAJECTORY_SCHEMA_VERSION,
    TrajectoryEventType,
)
from alphaapollo.records.trajectory.metrics import TrajectoryEvidenceError
from alphaapollo.records.workflow.checkpoints import (
    INCREMENTAL_STEP_SCHEMA_VERSION as _INCREMENTAL_STEP_SCHEMA_VERSION,
)
from alphaapollo.records.workflow.checkpoints import IncrementalWorkflowRecorder
from alphaapollo.records.workflow.models import WorkflowResult
from alphaapollo.workflows._data.tool_events import _tool_event_payloads
from alphaapollo.workflows.config import RunConfig

_TOKEN_COUNT_KEYS = {
    "prompt_tokens": ("prompt_tokens", "input_tokens", "input"),
    "completion_tokens": ("completion_tokens", "output_tokens", "output"),
}


def write_trajectory_projection(
    outcome: WorkflowResult,
    path: Path,
    *,
    session_id: str,
) -> None:
    """Project canonical child turns into the established metrics evidence shape."""

    events: list[dict[str, Any]] = []
    for step in outcome.steps:
        agent = step.output if isinstance(step.output, AgentResult) else step.output.agent_result
        if agent is None:
            continue
        turns = _metric_turns(agent)
        events.extend(
            _step_trajectory_events(
                task_id=agent.task_id,
                metadata=agent.metadata,
                turns=turns,
                step_id=step.step_id,
                branch_index=step.branch_index,
                iteration=step.iteration,
                role="verifier" if isinstance(step.output, VerificationResult) else "solver",
                session_id=session_id,
            )
        )
    if not events:
        raise TrajectoryEvidenceError("canonical WorkflowResult contains no model turns")
    _write_trajectory_events(events, path)


def _metric_turns(agent: AgentResult) -> list[dict[str, Any]]:
    # Read only the fields consumed by metrics. Complete durable trajectories
    # include prompts and observations, which are outside this projection.
    return [
        {
            "index": turn.index,
            "generation_response": {
                "usage": getattr(turn.generation_response, "usage", None),
                "backend_metadata": getattr(turn.generation_response, "backend_metadata", {}),
                "tool_calls": [
                    wire_generation_tool_call(call)
                    for call in (getattr(turn.generation_response, "tool_calls", ()) or ())
                ],
            },
            "environment_transition": {
                "metadata": getattr(turn.environment_transition, "metadata", {})
            },
        }
        for turn in agent.turns
    ]


def write_checkpoint_trajectory_projection(
    config: RunConfig,
    path: Path,
    *,
    input_id: str,
    session_id: str,
    failed_invocations: Sequence[PartialAgentEvidence] = (),
) -> bool:
    """Recover completed-step evidence from this cell's active attempt only.

    The scoring boundary archives the previous canonical directory before each
    attempt. Never search its siblings or ``attempts/``: invocation IDs repeat
    across retries and cannot establish attempt ownership by themselves.
    ``failed_invocations`` carries the turns of an invocation whose own failure
    ended the workflow; they are recorded after the completed steps and named
    in the failure gap, never as a completed step.
    """

    directory = config.output.directory
    checkpoints = (
        sorted(directory.glob(f"{IncrementalWorkflowRecorder._PREFIX}*.json"))
        if directory.is_dir()
        else []
    )
    if not checkpoints and not failed_invocations:
        return False
    if checkpoints:
        marker = directory / IncrementalWorkflowRecorder._MARKER
        try:
            if marker.read_text(encoding="utf-8") != "1\n":
                raise TrajectoryEvidenceError("unrecognized workflow attempt marker")
        except OSError as exc:
            raise TrajectoryEvidenceError(
                "completed checkpoints lack their attempt marker"
            ) from exc

    events: list[dict[str, Any]] = []
    gaps = ["workflow failed: in-flight model usage and tool activity are unknown"]
    seen: set[str] = set()
    for checkpoint in checkpoints:
        try:
            payload = json.loads(checkpoint.read_text(encoding="utf-8"))
            step, agent = _validated_checkpoint(payload, checkpoint.name, config, input_id)
            if agent is None:
                continue
            task_id = agent["task_id"]
            if task_id in seen:
                raise TrajectoryEvidenceError(f"duplicate completed invocation {task_id!r}")
            projected = _step_trajectory_events(
                task_id=task_id,
                metadata=agent["metadata"],
                turns=agent["turns"],
                step_id=step["step_id"],
                branch_index=step["branch_index"],
                iteration=step["iteration"],
                role="solver" if step["output"]["kind"] == "agent" else "verifier",
                session_id=session_id,
            )
            seen.add(task_id)
            events.extend(projected)
        except (OSError, UnicodeError, ValueError, TypeError, KeyError) as exc:
            gaps.append(f"checkpoint {checkpoint.name}: {exc}")
    for failed in failed_invocations:
        if not failed.result.turns:
            # Nothing was recorded before the error; claim no evidence and add no gap.
            continue
        try:
            projected = _failed_invocation_events(failed, seen, input_id, session_id)
        except (ValueError, TypeError, KeyError) as exc:
            gaps.append(f"failed invocation: {exc}")
            continue
        if projected:
            events.extend(projected)
            gaps.append(
                f"failed invocation {failed.result.task_id!r}: turns recorded before its error"
            )
    if not events:
        if len(gaps) > 1:
            raise TrajectoryEvidenceError("; ".join(gaps[1:]))
        return False
    events.append(
        _trajectory_event(
            session_id=session_id,
            branch_id="workflow",
            event_type=TrajectoryEventType.EVIDENCE_ADDED,
            payload={"capture_kind": "workflow_failure", "event_errors": gaps},
        )
    )
    _write_trajectory_events(events, path)
    return True


def _failed_invocation_events(
    failed: PartialAgentEvidence, seen: set[str], input_id: str, session_id: str
) -> list[dict[str, Any]]:
    """Project the completed turns of one failed Agent invocation of this input."""

    task, agent = failed.task, failed.result
    metadata = task.metadata
    if agent.task_id != task.task_id or metadata.get("workflow_input_id") != input_id:
        raise TrajectoryEvidenceError("failed invocation does not belong to this workflow input")
    if agent.task_id in seen:
        raise TrajectoryEvidenceError(f"failed invocation {agent.task_id!r} already completed")
    step_id, branch, iteration = (
        metadata["workflow_step_id"],
        metadata["branch_index"],
        metadata["iteration"],
    )
    if not isinstance(step_id, str) or type(branch) is not int or type(iteration) is not int:
        raise TrajectoryEvidenceError("failed invocation lacks workflow coordinates")
    seen.add(agent.task_id)
    return _step_trajectory_events(
        task_id=agent.task_id,
        metadata=agent.metadata,
        turns=_metric_turns(agent),
        step_id=step_id,
        branch_index=branch,
        iteration=iteration,
        role="solver",
        session_id=session_id,
    )


def _validated_checkpoint(
    payload: Any, name: str, config: RunConfig, input_id: str
) -> tuple[Mapping[str, Any], Mapping[str, Any] | None]:
    """Validate the checkpoint envelope and the evidence fields we consume."""

    if not isinstance(payload, Mapping):
        raise TrajectoryEvidenceError("checkpoint must be an object")
    version = payload.get("incremental_step_schema_version")
    number = IncrementalWorkflowRecorder._checkpoint_number(name)
    if type(version) is not int or version != _INCREMENTAL_STEP_SCHEMA_VERSION:
        raise TrajectoryEvidenceError("unsupported incremental checkpoint schema")
    if type(payload.get("sequence")) is not int or payload["sequence"] != number:
        raise TrajectoryEvidenceError("checkpoint sequence does not match its filename")
    step = payload["step"]
    configured = next((item for item in config.workflow.steps if item.id == step["step_id"]), None)
    if configured is None:
        raise TrajectoryEvidenceError("checkpoint refers to an unknown workflow step")
    branch, iteration = step["branch_index"], step["iteration"]
    replicas = config.workflow.ensemble.replicas if config.workflow.ensemble is not None else 1
    if (
        step["input_id"] != input_id
        or step["role"] != configured.role
        or type(branch) is not int
        or not 0 <= branch < replicas
        or type(iteration) is not int
        or iteration < 1
    ):
        raise TrajectoryEvidenceError("checkpoint coordinates do not match this workflow input")
    expected_id = f"{input_id}:branch-{branch}:{configured.id}:iteration-{iteration}"
    output = step["output"]
    identity_key = "task_id" if configured.kind == "agent" else "request_id"
    expected_kind = "agent" if configured.kind == "agent" else "verification"
    if output["kind"] != expected_kind or output[identity_key] != expected_id:
        raise TrajectoryEvidenceError("checkpoint output does not match its configured invocation")
    agent = payload["agent_trajectory"]
    if agent is None and configured.kind == "verifier":
        return step, None
    if (
        not isinstance(agent, Mapping)
        or type(agent.get("agent_trajectory_schema_version")) is not int
        or agent["agent_trajectory_schema_version"] != 1
        or agent["task_id"] != expected_id
        or not isinstance(agent["metadata"], Mapping)
        or not isinstance(agent["turns"], list)
    ):
        raise TrajectoryEvidenceError("checkpoint agent trajectory is malformed or mismatched")
    for index, turn in enumerate(agent["turns"]):
        if type(turn["index"]) is not int or turn["index"] != index:
            raise TrajectoryEvidenceError("checkpoint turns must have contiguous indices")
        response = turn["generation_response"]
        transition = turn["environment_transition"]
        if not isinstance(response, Mapping) or not isinstance(transition, Mapping):
            raise TrajectoryEvidenceError("checkpoint turn records must be objects")
        if not isinstance(transition["metadata"], Mapping):
            raise TrajectoryEvidenceError("checkpoint transition metadata must be an object")
        calls = response.get("tool_calls", [])
        if not isinstance(calls, list) or any(
            not isinstance(call, Mapping)
            or not isinstance(call.get("id"), str)
            or not call["id"]
            or not isinstance(call.get("function"), Mapping)
            or not isinstance(call["function"].get("name"), str)
            or not isinstance(call["function"].get("arguments"), str)
            for call in calls
        ):
            raise TrajectoryEvidenceError("checkpoint tool calls are malformed")
    return step, agent


def _step_trajectory_events(
    *,
    task_id: str,
    metadata: Mapping[str, Any],
    turns: Sequence[Mapping[str, Any]],
    step_id: str,
    branch_index: int,
    iteration: int,
    role: str,
    session_id: str,
) -> list[dict[str, Any]]:
    """Project the metrics fields shared by live results and durable checkpoints."""

    events: list[dict[str, Any]] = []
    branch_id = f"branch-{branch_index}"
    round_index = iteration - 1
    external_usage_once = metadata.get("policy_source") == "external_agent"
    for turn_position, turn in enumerate(turns):
        response = turn["generation_response"]
        raw_usage = response.get("usage")
        usage = raw_usage if isinstance(raw_usage, Mapping) else {}
        usage_expected = not (external_usage_once and turn_position < len(turns) - 1 and not usage)
        if usage_expected:
            prompt_tokens, prompt_error = _response_token_count(response, usage, "prompt_tokens")
            completion_tokens, completion_error = _response_token_count(
                response, usage, "completion_tokens"
            )
        else:
            prompt_tokens = completion_tokens = 0
            prompt_error = completion_error = None
        usage_errors = [error for error in (prompt_error, completion_error) if error is not None]
        if raw_usage is not None and not isinstance(raw_usage, Mapping):
            usage_errors.insert(0, "model_usage: provider usage is not a mapping")
        payload: dict[str, Any] = {
            "role": role,
            "round": round_index,
            "turn": turn["index"],
            "capture_kind": "model_interaction",
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "workflow_step_id": step_id,
            "task_id": task_id,
        }
        if usage_errors:
            # Counts remain conservative integer lower bounds for the current
            # report schema, while the durable gap prevents them from being
            # mistaken for provider-reported zero usage.
            payload["event_errors"] = usage_errors
        events.append(
            _trajectory_event(
                session_id=session_id,
                branch_id=branch_id,
                event_type=TrajectoryEventType.EVIDENCE_ADDED,
                payload=payload,
            )
        )
        tool_events = _tool_event_payloads(
            response,
            turn["environment_transition"],
            role=role,
            round_index=round_index,
            turn_index=turn["index"],
        )
        for event_type, tool_payload in tool_events:
            events.append(
                _trajectory_event(
                    session_id=session_id,
                    branch_id=branch_id,
                    event_type=event_type,
                    payload=tool_payload,
                )
            )
    return events


def _write_trajectory_events(events: Sequence[Mapping[str, Any]], path: Path) -> None:
    encoded = (
        "\n".join(
            json.dumps(event, ensure_ascii=False, sort_keys=True, allow_nan=False)
            for event in events
        )
        + "\n"
    )
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(encoded, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _trajectory_event(
    *,
    session_id: str,
    branch_id: str,
    event_type: TrajectoryEventType,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "type": event_type.value,
        "event_id": str(uuid.uuid4()),
        "session_id": session_id,
        "branch_id": branch_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "payload": dict(payload),
        "trajectory_schema_version": TRAJECTORY_SCHEMA_VERSION,
    }


def _response_token_count(
    response: Mapping[str, Any], usage: Mapping[str, Any], key: str
) -> tuple[int, str | None]:
    metadata = response.get("backend_metadata")
    if not isinstance(metadata, Mapping) or "usage_by_message" not in metadata:
        return _token_count(usage, key)
    messages = metadata["usage_by_message"]
    if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence) or not messages:
        return 0, f"model_usage.{key}: provider message usage is not a non-empty sequence"
    total = 0
    errors = []
    for index, message_usage in enumerate(messages):
        count, error = _token_count(message_usage, key)
        total += count
        if error is not None:
            errors.append(f"message[{index}]: {error}")
    return total, "; ".join(errors) or None


def _token_count(usage: object, key: str) -> tuple[int, str | None]:
    if not isinstance(usage, Mapping):
        return 0, f"model_usage.{key}: provider usage is not a mapping"
    candidates = _TOKEN_COUNT_KEYS.get(key, (key,))
    present = [(name, usage[name]) for name in candidates if name in usage]
    if not present:
        return 0, f"model_usage.{key}: provider did not report this count"
    invalid = [name for name, value in present if not _is_token_count(value)]
    if invalid:
        return 0, f"model_usage.{key}: provider returned invalid fields {invalid}"
    totals = []
    for name, value in present:
        # Anthropic and Pi report cache reads/writes separately from uncached
        # input; canonical prompt_tokens (and Codex input_tokens) already total
        # their input. Normalize each alias before checking they agree.
        cache_keys = ()
        if key == "prompt_tokens":
            if name == "input_tokens":
                cache_keys = ("cache_creation_input_tokens", "cache_read_input_tokens")
            elif name == "input":
                cache_keys = ("cacheWrite", "cacheRead")
        if any(field in usage for field in cache_keys):
            invalid_cache = [field for field in cache_keys if not _is_token_count(usage.get(field))]
            if invalid_cache:
                return (
                    0,
                    f"model_usage.{key}: provider returned missing or invalid "
                    f"fields {invalid_cache}",
                )
            value += sum(usage[field] for field in cache_keys)
        totals.append(value)
    values = set(totals)
    if len(values) != 1:
        names = [name for name, _ in present]
        return 0, f"model_usage.{key}: provider returned conflicting fields {names}"
    return values.pop(), None


def _is_token_count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0
