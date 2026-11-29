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

"""Environment-owned and external-agent tool event projection."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from alphaapollo.records.trajectory.events import TrajectoryEventType
from alphaapollo.records.trajectory.metrics import TrajectoryEvidenceError


def _tool_event_payloads(
    response: Mapping[str, Any],
    transition: Mapping[str, Any],
    *,
    role: str,
    round_index: int,
    turn_index: int,
) -> tuple[tuple[TrajectoryEventType, dict[str, Any]], ...]:
    """Project Environment-owned or external-Agent tool evidence without mixing them."""

    environment_events = _environment_tool_event_payloads(
        transition.get("metadata", {}),
        role=role,
        round_index=round_index,
        turn_index=turn_index,
    )
    if environment_events:
        return environment_events
    return _external_tool_event_payloads(
        response.get("tool_calls", ()),
        transition.get("metadata", {}),
        role=role,
        round_index=round_index,
        turn_index=turn_index,
    )


def _environment_tool_event_payloads(
    metadata: object,
    *,
    role: str,
    round_index: int,
    turn_index: int,
) -> tuple[tuple[TrajectoryEventType, dict[str, Any]], ...]:
    """One event per Environment-owned call, in declaration order.

    A v2 plural turn contributes one event per invocation row; each row carries
    the same singular fields, so per-call success is read from its own matched
    response instead of the absent top-level singular fields.
    """

    if not isinstance(metadata, Mapping):
        return ()
    if metadata.get("tool_invocations_schema_version") == 2:
        rows = metadata.get("tool_invocations")
        if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
            raise TrajectoryEvidenceError("tool_invocations must be a sequence of objects")
        if any(
            not isinstance(row, Mapping) or not isinstance(row.get("tool_request"), Mapping)
            for row in rows
        ):
            raise TrajectoryEvidenceError("tool_invocations rows must contain tool_request objects")
        return tuple(
            _singular_tool_event(row, role=role, round_index=round_index, turn_index=turn_index)
            for row in rows
        )
    event = _singular_tool_event(
        metadata, role=role, round_index=round_index, turn_index=turn_index
    )
    return () if event is None else (event,)


def _singular_tool_event(
    metadata: Mapping[str, Any],
    *,
    role: str,
    round_index: int,
    turn_index: int,
) -> tuple[TrajectoryEventType, dict[str, Any]] | None:
    request = metadata.get("tool_request")
    if not isinstance(request, Mapping):
        return None
    error = metadata.get("tool_error")
    response = metadata.get("tool_response")
    failed = isinstance(error, Mapping)
    if isinstance(response, Mapping):
        exit_code = response.get("exit_code")
        failed = failed or (
            isinstance(exit_code, int) and not isinstance(exit_code, bool) and exit_code != 0
        )
    payload: dict[str, Any] = {
        "role": role,
        "round": round_index,
        "turn": turn_index,
        "request": dict(request),
        "tool_id": request.get("tool_id"),
        "response": dict(response) if isinstance(response, Mapping) else None,
    }
    if isinstance(error, Mapping):
        payload.update(
            {
                "stage": error.get("stage"),
                "code": error.get("code"),
                "attempted": error.get("attempted"),
            }
        )
        if request.get("tool_id") is None and error.get("stage") == "parse":
            payload["canonicalization_status"] = "rejected_before_resolution"
    return (
        TrajectoryEventType.TOOL_FAILED if failed else TrajectoryEventType.TOOL_CALLED,
        payload,
    )


def _index_external_tool_results(
    calls: Sequence[Mapping[str, Any]],
    raw_results: object,
) -> dict[str, Mapping[str, Any]]:
    if isinstance(raw_results, (str, bytes)) or not isinstance(raw_results, Sequence):
        raise TrajectoryEvidenceError("external tool_result_events must be a sequence")

    results_by_call: dict[str, Mapping[str, Any]] = {}
    for result in raw_results:
        if not isinstance(result, Mapping):
            raise TrajectoryEvidenceError("external tool_result_events must contain objects")
        call_id = result.get("call_id")
        if not isinstance(call_id, str) or not call_id:
            raise TrajectoryEvidenceError("external tool result has no call_id")
        if call_id in results_by_call:
            raise TrajectoryEvidenceError(f"duplicate external tool result for {call_id!r}")
        results_by_call[call_id] = result

    call_ids = {call["id"] for call in calls}
    if len(call_ids) != len(calls):
        raise TrajectoryEvidenceError("external generation contains duplicate tool call ids")
    orphaned = sorted(set(results_by_call) - call_ids)
    if orphaned:
        raise TrajectoryEvidenceError(
            f"external tool results have no matching generation call: {orphaned}"
        )
    return results_by_call


def _decode_external_tool_result(
    *,
    call_id: str,
    name: str,
    tool_id: str,
    result: Mapping[str, Any] | None,
) -> tuple[dict[str, Any] | None, bool, Any, Any, bool | None]:
    if result is None:
        return None, True, "external_tool", "missing_tool_result", True

    failed_value = result.get("failed")
    if not isinstance(failed_value, bool):
        raise TrajectoryEvidenceError(f"external tool result {call_id!r} failed must be a bool")
    failed = failed_value
    content = result.get("content")
    if not isinstance(content, str):
        raise TrajectoryEvidenceError(f"external tool result {call_id!r} content must be a string")

    stage = code = None
    attempted: bool | None = None
    # Only the known AlphaApollo MCP namespace establishes this protocol.
    # Native/third-party JSON is application data, including unqualified
    # names that might also exist in our catalog (for example Pi bash).
    if not name.startswith(("alphaapollo.", "mcp__alphaapollo__")):
        return {"content": content}, failed, stage, code, attempted

    try:
        decoded = json.loads(content)
    except json.JSONDecodeError:
        response: dict[str, Any] = {"content": content}
    else:
        response = decoded if isinstance(decoded, dict) else {"content": decoded}
    response_tool_id = response.get("tool_id")
    if isinstance(response_tool_id, str) and _external_tool_id(response_tool_id) != tool_id:
        raise TrajectoryEvidenceError(
            f"external tool result {call_id!r} names {response_tool_id!r}, expected {tool_id!r}"
        )
    if response.get("ok") is False:
        failed = True
    error = response.get("error")
    if isinstance(error, Mapping):
        stage = error.get("stage")
        code = error.get("code")
        attempted_value = error.get("attempted")
        attempted = attempted_value if isinstance(attempted_value, bool) else None
    return response, failed, stage, code, attempted


def _external_tool_event_payloads(
    calls: Sequence[Mapping[str, Any]],
    metadata: object,
    *,
    role: str,
    round_index: int,
    turn_index: int,
) -> tuple[tuple[TrajectoryEventType, dict[str, Any]], ...]:
    """Bind normalized direct external-Agent results to their emitted calls."""

    external = metadata.get("external") if isinstance(metadata, Mapping) else None
    raw_results = external.get("tool_result_events", ()) if isinstance(external, Mapping) else ()
    if not calls and not raw_results:
        return ()

    results_by_call = _index_external_tool_results(calls, raw_results)
    projected: list[tuple[TrajectoryEventType, dict[str, Any]]] = []
    for call in calls:
        call_id = call["id"]
        function = call["function"]
        name = function["name"]
        tool_id = _external_tool_id(name)
        response, failed, stage, code, attempted = _decode_external_tool_result(
            call_id=call_id,
            name=name,
            tool_id=tool_id,
            result=results_by_call.get(call_id),
        )
        payload: dict[str, Any] = {
            "role": role,
            "round": round_index,
            "turn": turn_index,
            "request": {
                "call_id": call_id,
                "tool_id": tool_id,
                "arguments": function["arguments"],
                "source": "external_agent",
            },
            "tool_id": tool_id,
            "response": response,
        }
        if failed:
            payload.update(stage=stage, code=code, attempted=attempted)
        projected.append(
            (
                TrajectoryEventType.TOOL_FAILED if failed else TrajectoryEventType.TOOL_CALLED,
                payload,
            )
        )
    return tuple(projected)


def _external_tool_id(name: str) -> str:
    """Remove Codex/Claude MCP server prefixes while retaining the canonical id."""

    if name.startswith("mcp__alphaapollo__"):
        return name.removeprefix("mcp__alphaapollo__")
    if name.startswith("alphaapollo."):
        return name.removeprefix("alphaapollo.")
    return name
