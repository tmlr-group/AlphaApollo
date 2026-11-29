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

"""JSONL ``pi --mode json`` stream parsing, identity checks, and isolation markers."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.agents.external.agents._pi.config import (
    _IMAGE_ISOLATION_ERROR_DETAILS_KEY,
    _IMAGE_ISOLATION_STDERR_PREFIX,
    _PROVIDER_ERROR_LIMIT,
    EXTENSION_PATH,
)
from alphaapollo.reasoning.agents.external.agents._pi.events import (
    _aggregate_usage,
    _project_assistant,
    _tool_call_event,
    _tool_result_event,
)
from alphaapollo.reasoning.agents.external_agent_runtime import (
    ExternalEvent,
    ExternalRunOutcome,
)

_IGNORED_RECORD_TYPES = frozenset(
    {
        "agent_start",
        "turn_start",
        "turn_end",
        "message_start",
        "message_update",
        "tool_execution_update",
        "queue_update",
    }
)
_RETRY_OR_COMPACTION_TYPES = frozenset({"compaction_start", "auto_retry_start", "auto_retry_end"})


@dataclass
class _StreamState:
    events: list[ExternalEvent] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=lambda: {"agent": "pi"})
    extension_errors: list[dict[str, Any]] = field(default_factory=list)
    unhandled: list[str] = field(default_factory=list)
    usage_by_message: list[Any] = field(default_factory=list)
    seen_call_ids: set[str] = field(default_factory=set)
    final_text: str = ""
    settled: bool = False
    stop_sequence: list[tuple[str, bool]] = field(default_factory=list)
    attempted_retry_or_compaction: bool = False
    assistant_identities: list[tuple[str, str]] = field(default_factory=list)
    identity_errors: list[str] = field(default_factory=list)
    last_assistant_stop_reason: str | None = None
    last_provider_error: str | None = None
    image_isolation_errors: list[dict[str, Any]] = field(default_factory=list)
    compactions: list[dict[str, Any]] = field(default_factory=list)


def parse_mode_json(stdout: str) -> ExternalRunOutcome:
    """Normalize a ``pi --mode json`` stream into one outcome.

    Assistant content comes from the authoritative ``message_end`` record rather
    than by re-assembling ``message_update`` deltas, and tool activity comes from
    the ``tool_execution_*`` events, which carry the call id on both halves.

    pi announces one call twice -- as a ``toolCall`` block inside the assistant
    message and again as ``tool_execution_start`` -- so calls are de-duplicated
    by id, first announcement wins. Without that, every tool-using run would
    report twice the tool calls it made.
    """

    if not isinstance(stdout, str):
        raise TypeError("stdout must be a string")

    state = _StreamState()
    for number, line in _numbered_json_lines(stdout):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            record = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"pi json line {number} is not valid JSON: {exc}") from exc
        if not isinstance(record, Mapping):
            raise ValueError(f"pi json line {number} is not a JSON object")
        _handle_stream_record(state, record, number)

    return _build_stream_outcome(state)


def _handle_stream_record(state: _StreamState, record: Mapping[str, Any], number: int) -> None:
    record_type = record.get("type")
    if record_type == "session":
        state.metadata.update(session_id=record.get("id"), session_version=record.get("version"))
    elif record_type == "message_end":
        message = record.get("message")
        # `user` and `toolResult` roles repeat input we already have; only the
        # assistant record describes what the agent produced.
        if isinstance(message, Mapping) and message.get("role") == "assistant":
            _handle_assistant_message_end(state, message, number)
    elif record_type == "tool_execution_start":
        event = _tool_call_event(record)
        assert event.tool_call is not None  # guaranteed by ExternalEvent
        if event.tool_call.id not in state.seen_call_ids:
            state.seen_call_ids.add(event.tool_call.id)
            state.events.append(event)
    elif record_type == "tool_execution_end":
        state.events.append(_tool_result_event(record))
        image_isolation_error = _image_isolation_error(record, jsonl_line=number)
        if image_isolation_error is not None:
            state.image_isolation_errors.append(image_isolation_error)
    elif record_type == "compaction_end":
        state.compactions.append(dict(record))
    elif record_type in _RETRY_OR_COMPACTION_TYPES:
        state.attempted_retry_or_compaction = True
    elif record_type == "agent_end":
        state.stop_sequence.append(("agent_end", record.get("willRetry") is False))
    elif record_type in _IGNORED_RECORD_TYPES:
        return
    elif record_type == "agent_settled":
        state.settled = True
        state.stop_sequence.append(("agent_settled", record.get("aborted") is False))
    elif record_type == "extension_error":
        state.metadata["extension_error"] = str(record.get("message") or record.get("error") or "")
        state.extension_errors.append(dict(record))
    else:
        state.unhandled.append(str(record_type))


def _handle_assistant_message_end(
    state: _StreamState, message: Mapping[str, Any], number: int
) -> None:
    stop_reason = message.get("stopReason")
    blocks = message.get("content")
    state.stop_sequence.append(
        (
            "assistant",
            stop_reason == "stop"
            and message.get("rawStopReason") == "stop"
            and not message.get("errorMessage")
            and isinstance(blocks, list)
            and bool(blocks)
            and all(
                isinstance(block, Mapping) and block.get("type") == "thinking" for block in blocks
            ),
        )
    )
    state.last_assistant_stop_reason = (
        stop_reason.strip() if isinstance(stop_reason, str) and stop_reason.strip() else None
    )
    if state.last_assistant_stop_reason == "error":
        # Pi can exit zero after a provider rejection. Do not retain
        # text from the preceding tool-using turn as a final answer.
        state.final_text = ""
        error_message = message.get("errorMessage")
        state.last_provider_error = (
            error_message.strip()[:_PROVIDER_ERROR_LIMIT]
            if isinstance(error_message, str) and error_message.strip()
            else "Pi assistant stopped with an unspecified provider error"
        )
    else:
        # Every assistant turn is projected, but only a turn that
        # actually produced text replaces the answer. A closing turn
        # that holds nothing but a `finish` call must not erase the
        # rationale the agent gave in an earlier turn.
        text = _project_assistant(message, state.events, state.seen_call_ids)
        if text or state.last_assistant_stop_reason == "length":
            state.final_text = text
        state.last_provider_error = None
    state.usage_by_message.append(message.get("usage"))
    _record_assistant_identity(state, message, number)


def _record_assistant_identity(
    state: _StreamState, message: Mapping[str, Any], number: int
) -> None:
    provider = message.get("provider")
    model = message.get("model")
    if (
        not isinstance(provider, str)
        or not provider.strip()
        or not isinstance(model, str)
        or not model.strip()
    ):
        state.identity_errors.append(
            f"assistant message_end at JSONL line {number} omitted provider/model"
        )
        return
    identity = (provider.strip(), model.strip())
    state.assistant_identities.append(identity)
    if state.assistant_identities[0] != identity:
        state.identity_errors.append(
            "assistant message_end provider/model changed within the session"
        )


def _populate_stream_metadata(state: _StreamState) -> dict[str, Any]:
    metadata = state.metadata
    if state.usage_by_message:
        # Keep the original counts so journals and reducers can audit every paid
        # message, including missing fields that an aggregate cannot explain.
        metadata["usage_by_message"] = state.usage_by_message
    if not state.settled:
        metadata["missing_agent_settled"] = True
    if state.unhandled:
        metadata["unhandled_event_types"] = sorted(set(state.unhandled))
    if state.extension_errors:
        metadata["extension_errors"] = state.extension_errors
    if state.compactions:
        metadata["compactions"] = state.compactions
    if state.image_isolation_errors:
        metadata["image_isolation_errors"] = state.image_isolation_errors
    if state.assistant_identities:
        metadata["provider"], metadata["model"] = state.assistant_identities[0]
        metadata["assistant_message_end_count"] = len(state.assistant_identities)
    if state.identity_errors:
        metadata["identity_error"] = "; ".join(dict.fromkeys(state.identity_errors))
        metadata["identity_consistent"] = False
    elif state.assistant_identities:
        metadata["identity_consistent"] = True
    if state.last_assistant_stop_reason is not None:
        metadata["assistant_stop_reason"] = state.last_assistant_stop_reason
    if state.last_provider_error is not None:
        metadata["provider_error"] = state.last_provider_error
    return metadata


def _build_stream_outcome(state: _StreamState) -> ExternalRunOutcome:
    usage = _aggregate_usage(state.usage_by_message)
    metadata = _populate_stream_metadata(state)
    has_content = any(event.kind in {"message", "tool_call"} for event in state.events)
    length_limited = state.settled and state.last_assistant_stop_reason == "length"
    if length_limited and not (state.extension_errors or state.image_isolation_errors):
        if not has_content:
            metadata["empty_response"] = True
        return ExternalRunOutcome(
            final_text=state.final_text,
            events=tuple(state.events),
            termination_reason="truncated",
            usage=usage,
            provider_metadata=metadata,
        )
    if not has_content:
        # pi exits zero on provider rejection with an empty assistant message;
        # reporting that as a successful empty answer would hide the failure.
        metadata["empty_response"] = True
        output_tokens = usage.get("output")
        if (
            state.stop_sequence
            == [("assistant", True), ("agent_end", True), ("agent_settled", True)]
            and not state.attempted_retry_or_compaction
            and not (
                state.compactions
                or state.extension_errors
                or state.identity_errors
                or state.unhandled
            )
            and state.events
            and all(event.kind == "reasoning" and event.content.strip() for event in state.events)
            and type(output_tokens) is int
            and output_tokens > 0
        ):
            # A workflow may use a separately verified file as its submission.
            metadata["settled_reasoning_only"] = True
        return ExternalRunOutcome(
            final_text=state.final_text,
            events=tuple(state.events),
            termination_reason="external_error",
            usage=usage,
            provider_metadata=metadata,
        )
    return ExternalRunOutcome(
        final_text=state.final_text,
        events=tuple(state.events),
        termination_reason=(
            "final"
            if state.settled
            and state.last_assistant_stop_reason != "error"
            and not state.image_isolation_errors
            and not (length_limited and state.extension_errors)
            else "external_error"
        ),
        usage=usage,
        provider_metadata=metadata,
    )


def _verify_configured_default_identity(outcome: ExternalRunOutcome) -> ExternalRunOutcome:
    """Reject a configured-default stream that does not prove one non-Codex identity."""

    metadata = dict(outcome.provider_metadata)
    errors: list[str] = []
    parser_error = metadata.get("identity_error")
    if isinstance(parser_error, str) and parser_error:
        errors.append(parser_error)
    provider = metadata.get("provider")
    model = metadata.get("model")
    if not (isinstance(provider, str) and provider and isinstance(model, str) and model):
        errors.append("Pi reported no provider/model identity")
    if provider == "openai-codex":
        errors.append("Pi reported forbidden provider 'openai-codex'")

    # The JSONL proves what actually ran, not that Pi's mutable host default is
    # cryptographically tied to a requested model. Keep that distinction visible.
    metadata["identity_verified"] = False
    if errors:
        metadata["identity_error"] = "; ".join(dict.fromkeys(errors))
    return ExternalRunOutcome(
        final_text=outcome.final_text,
        events=outcome.events,
        termination_reason="external_error" if errors else outcome.termination_reason,
        usage=outcome.usage,
        provider_metadata=metadata,
    )


def _numbered_json_lines(value: str) -> Iterator[tuple[int, str]]:
    """Yield one line at a time without materializing a second full-size list."""

    start = 0
    number = 1
    while start < len(value):
        end = value.find("\n", start)
        if end < 0:
            line = value[start:]
            start = len(value)
        else:
            line = value[start:end]
            start = end + 1
        yield number, line.removesuffix("\r")
        number += 1


def _initial_observation_extension_failed(metadata: Mapping[str, Any]) -> bool:
    records = metadata.get("extension_errors")
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes, bytearray)):
        return False

    expected_path = os.path.normcase(str(EXTENSION_PATH.resolve()))
    for record in records:
        if not isinstance(record, Mapping) or record.get("event") != "before_agent_start":
            continue
        extension_path = record.get("extensionPath")
        if not isinstance(extension_path, str) or not extension_path:
            continue
        try:
            actual_path = os.path.normcase(str(Path(extension_path).resolve()))
        except (OSError, RuntimeError, ValueError):
            continue
        if actual_path == expected_path:
            return True
    return False


def _image_isolation_error(record: Mapping[str, Any], *, jsonl_line: int) -> dict[str, Any] | None:
    """Extract the bundled extension's fail-closed marker from its canonical event."""

    result = record.get("result")
    if not isinstance(result, Mapping):
        return None
    details = result.get("details")
    if not isinstance(details, Mapping) or _IMAGE_ISOLATION_ERROR_DETAILS_KEY not in details:
        return None
    raw_reason = details[_IMAGE_ISOLATION_ERROR_DETAILS_KEY]
    reason = raw_reason.strip() if isinstance(raw_reason, str) else ""
    if not reason:
        reason = "invalid_image_isolation_error_marker"
    return {
        "jsonl_line": jsonl_line,
        "tool_call_id": str(record.get("toolCallId") or ""),
        "tool_name": str(record.get("toolName") or ""),
        "reason": reason,
    }


def _image_isolation_failure_reason(metadata: Mapping[str, Any]) -> str | None:
    records = metadata.get("image_isolation_errors")
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes, bytearray)):
        return None
    for record in records:
        if not isinstance(record, Mapping):
            return "invalid_image_isolation_error_marker"
        reason = record.get("reason")
        if isinstance(reason, str) and reason:
            return reason
        return "invalid_image_isolation_error_marker"
    return None


def _image_isolation_stderr_reason(stderr: str) -> str | None:
    for line in stderr.splitlines():
        if not line.startswith(_IMAGE_ISOLATION_STDERR_PREFIX):
            continue
        reason = line.removeprefix(_IMAGE_ISOLATION_STDERR_PREFIX).strip()
        return reason or "invalid_image_isolation_error_marker"
    return None
